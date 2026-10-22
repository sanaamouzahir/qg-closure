"""ml3d/v3/data.py -- THE data lane of the 3-D generation (port of HOI ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/data.py):
one generating run per (setting, rung) writes everything the nets of steps 2 and 3 (and the Step-1 predictor) need.

The generating run: the exact three-step scheme integrators/scheme/rhem3.RHEM3 with the base options (BASE_OPTS:
stop_bound 'exact', picard_rate 0.9 -- the 1-D data-lane values; L_at 'iterate' = L re-formed at every iterate, as the 1-D
records were generated (the 3-D production rule is 'pred'; a decision for Sanaa)), the case's start rule (splits3d: half2, ramp4 on the hot
bump), constant dt = M dt_RK3, driven by integrators/scheme/march3.march (StepFail -> dt halved, restart, as production),
EVERY step's Picard loop run to |delta| <= tight (1 + |u|) (pass_tight, default 1e-12; the scheme caps it at 59 passes and
records the achieved floor ustar_res), so u* is the step's fixed point.  With `net=<name>` the same run has that N_2 in the
pass loop and writes to '<split>_loop'.
Written per run (ml3d/io3d.py layout), in <root>/<split>/<case>/<run_label>/:
  pass rows   float32 periodic crops (crop^3, ncrop per pass, origins drawn once per step) of u, dup, delta, corr, ustar, un,
              kappa (at the iterate), vel (= the SPEED field at the iterate, recomputed here with the run's Fields so it is
              the speed the scheme's pass net sees); scalars incl. the full-field scales of features3d.pass_scales; a pass row
              whose fixed-point floor ustar_res (1 + |u^(0)|_w) > 1e-3 theta e_prev (absolute vs absolute) is flagged
              floor_bad (the plan's rule, D10); a pass whose floor exceeds 1e-3 q |dup_k|_w (the size of its own target)
              is flagged floor_pass_bad; the trainer excludes per --floor-rule (default both)
              Time subsample: every step of the first `pass_first` regular steps, then 1 in `pass_every` (defaults 10, 4).
  step rows   scalars of EVERY accepted step (h, t, e_sharp, e_bound, the 9 N_3 features computed in-run by
              features3d.est_features, e_spec, the stop diagnostics, the predictor scales s, sQ, x_max) and the float32
              fields (un, um, uq, fn, fm, fq, uP, u1, alpha, upp, Jf1, kappa, vel) on 1 step in `field_every` (default 5)
  trace.npz   the pass trace of the stop rule (if the scheme keeps one)
  meta.json   setting, rung, dt, window, options, counters, ledger totals, the Fields constants, wall, device, code sha256,
              the loop net's manifest, record counts, finished flag (resumable: a finished run is skipped)
Context builder (ORCD GPU only): settings with an E31 case id (splits3d source 'e31') go through the production prelude of
integrators/tests/gpu/identity_3d.py (e31_run_x4r2_v3: REFMODE legacy off, recon UPWIND5, setup_process, make_ctx31,
forbid_rk3; Prob3D with norm_weights(Z, u0)); settings from P3 / P1 case folders or not yet built are REFUSED with that
reason (no builder exists yet: plan section 3.2).  Envelope: acoustic CFL of u0 > ACFL_MAX -> not run (recorded).

  python -B -m ml3d.v3.data generate <split> --root DIR [--cases tgv,kh] [--net NAME --models DIR] [--tight 1e-12]
                                       [--max-steps 40] [--limit K] [--crop 32 --ncrop 8]
  python -B -m ml3d.v3.data count <split> --root DIR
Run from the SI root (so that `integrators` and `ml3d` import).  Never on a login node (jax)."""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)

from ml3d import features3d as F3  # noqa: E402
from ml3d import io3d, splits3d  # noqa: E402

BASE_OPTS = dict(stop_bound='exact', picard_rate=0.9, L_at='iterate')   # L_at 'iterate': the 1-D nets' data (decision for Sanaa)
PASS_FIRST, PASS_EVERY, FIELD_EVERY = 10, 4, 5
EWOM = F3.EWOM_RHEM3


def code_hash():
    """sha256 (12 hex) of the scheme, the march, the features, the writer and this lane"""
    files = [os.path.join(SI, 'integrators', 'scheme', 'rhem3.py'), os.path.join(SI, 'integrators', 'scheme', 'march3.py'),
             os.path.join(SI, 'ml3d', 'features3d.py'), os.path.join(SI, 'ml3d', 'io3d.py'), os.path.abspath(__file__)]
    h = hashlib.sha256()
    for f in files:
        if os.path.exists(f):
            with open(f, 'rb') as fh:
                h.update(fh.read())
    return h.hexdigest()[:12]


def keep_passes(i, first=PASS_FIRST, every=PASS_EVERY):
    return i < first or (i % every) == 0


def keep_fields(i, every=FIELD_EVERY):
    return (i % every) == 0


# ------------------------------------------------------------------------------------------------ the case context
def make_problem(s, M, max_steps=40):
    """(prob, fields, u0, t0, dt, t_end, start rule, info) of one setting at rung M (ORCD GPU only)"""
    if s['source'] != 'e31':
        raise NotImplementedError('setting %s: source %r (%s) has no context builder in the integrators package yet '
                                  '(plan section 3.2); only E31 case ids run' % (s['physics'], s['source'], s['ref']))
    os.environ.setdefault('XLA_FLAGS', '--xla_gpu_deterministic_ops=true')
    from integrators.rhs import jaxfluids_heat as JH
    from ml3d.fields3d import Fields
    e31c = os.path.join(JH.experiments_dir(), 'E31_lock_scheme', 'code')
    if e31c not in sys.path:
        sys.path.insert(0, e31c)
    import importlib
    R31 = importlib.import_module('e31_run_x4r2_v3')
    R31.REFMODE['legacy'] = False
    R31.RUN['recon'] = 'UPWIND5'
    case = s['ref']
    if R31.setup_process(case) is None:
        raise RuntimeError('no GPU visible to JAX')
    cx = R31.make_ctx31(case)
    R31.forbid_rk3(cx)
    h, u0, t0 = cx.S.h_rk3, cx.S.u, cx.S.t
    dt = M * h
    c31 = R31.CASES31.get(case, {})
    K = c31.get('K')
    nint = c31.get('nint')
    n_win = int(K // M) if K else int(nint or 31)
    nsteps = max(4, min(n_win, int(max_steps)))
    t_end = t0 + nsteps * M * h
    acfl = JH.acoustic_cfl(R31.make_smax(cx), u0, dt, cx.ops.sc.dx)
    prob = JH.Prob3D(cx, JH.norm_weights(R31.Z, u0))
    fields = Fields.from_context(cx, prob.w)
    info = dict(case_id=case, h_rk3=float(h), t0=float(t0), M=M, dt=float(dt), nsteps=nsteps, t_end=float(t_end),
                acoustic_cfl_u0=float(acfl), acfl_max=JH.ACFL_MAX, window_K=K, nint=nint)
    if acfl > JH.ACFL_MAX:
        info['not_run'] = 'outside_envelope_acoustic_cfl'
    return prob, fields, u0, t0, dt, t_end, s['start'], info


def load_loop_net(net, models):
    from ml3d import models3d
    return models3d.load_net(os.path.join(models, net))


# ------------------------------------------------------------------------------------------------ one run
class _Lane:
    """the march callbacks: drain the scheme's record lists after each accepted step into the writer"""

    def __init__(self, W, fields, rec, prec, pass_first, pass_every, field_every):
        self.W, self.fields, self.rec, self.prec = W, fields, rec, prec
        self.i = 0
        self.pf, self.pe, self.fe = pass_first, pass_every, field_every
        self.n_floor_bad = 0
        self.n_floor_pass_bad = 0
        self.n_pass_dropped = 0

    def on_start(self, S, srecs):
        del self.rec[:]
        del self.prec[:]

    def on_fail(self, ex, info):
        del self.rec[:]
        del self.prec[:]

    def on_step(self, S, rec_, u_prev):
        fl, i = self.fields, self.i
        for r in list(self.rec):
            xp = F3.xp_of(r['alpha'])
            kap = r['kappa']
            feats, eb, es = F3.est_features(r['alpha'], r['h'], kap, fl.dx, fl.w, ewom=EWOM, xp=xp)
            spd = fl.speed(r['un'])
            ps = F3.pred_scales(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], r['h'], kap, spd, fl.dx, xp=xp)
            extra = dict(feats=np.asarray(feats), e_spec=float(es), s=np.asarray(ps['s']), sQ=np.asarray(ps['sQ']),
                         kmax=float(ps['kmax']), vmax=float(ps['vmax']), xmax=float(ps['xmax']), step_index=i, vel=spd)
            self.W.append_step(r, extra, keep_fields(i, self.fe))
        if keep_passes(i, self.pf, self.pe):
            p0 = [q for q in self.prec if int(q['k']) == 0]
            # ustar_res is RELATIVE (|delta| / (1 + |u^(0)|), the scheme's tight test); theta e_prev is ABSOLUTE: the floor
            # test compares absolute with absolute, |delta|_floor = ustar_res (1 + |u^(0)|_w)
            nu = 1.0 + float(F3.wnorm(p0[0]['u'], fl.w, F3.xp_of(p0[0]['u']))) if p0 else float('nan')
            for q in list(self.prec):
                spd = fl.speed(q['u'])                     # the speed the pass net sees at run time (at the iterate)
                q = dict(q, vel=spd)
                sc = F3.pass_scales(q['dup'], q['u'], q['un'], q['kappa'], spd, q['h'], fl.dx, rate=q['rate'])
                res, thr = q.get('ustar_res', float('nan')), q.get('thr', float('nan'))
                fabs = res * nu if (np.isfinite(res) and np.isfinite(nu)) else float('nan')
                dn = float(F3.wnorm(q['dup'], fl.w, F3.xp_of(q['dup'])))
                bad = bool(np.isfinite(fabs) and np.isfinite(thr) and fabs > 1e-3 * thr)
                pbad = bool(np.isfinite(fabs) and fabs > 1e-3 * max(float(q['rate']), 1e-3) * dn)
                self.n_floor_bad += int(bad)
                self.n_floor_pass_bad += int(pbad)
                self.W.append_pass(q, sc, i, bad, extra=dict(dup_norm=dn, floor_abs=fabs, floor_pass_bad=float(pbad)))
        else:
            self.n_pass_dropped += len(self.prec)
        del self.rec[:]
        del self.prec[:]
        self.i += 1


def generate_run(s, M, split, root, tight=1e-12, net=None, models=None, max_steps=40, crop=32, ncrop=8, seed=0,
                 pass_first=PASS_FIRST, pass_every=PASS_EVERY, field_every=FIELD_EVERY, verbose=True, problem=None,
                 netobj=None, scheme_opts=None):
    """one (setting, rung) run.  problem: a callable (s, M, max_steps) -> the make_problem tuple, to run a context other
    than the E31 builder (the 16^3 laptop context, the toy problem); netobj: an already-loaded loop net (else `net` is
    loaded from `models`); scheme_opts: extra RHEM3 options over BASE_OPTS (recorded)."""
    split_out = split if (net is None and netobj is None) or split.endswith('_loop') else split + '_loop'
    label = splits3d.run_label(s['case'], s['kappa0'], s['N'], M)
    d = os.path.join(root, split_out, s['case'], label)
    if io3d.is_finished(d):
        return d, 'skipped (finished)'
    prob, fields, u0, t0, dt, t_end, rule, info = (problem or make_problem)(s, M, max_steps)
    if netobj is None and net is not None:
        netobj = load_loop_net(net, models)
    return run_problem(d, dict(label=label, split=split_out, setting=s, rung=M, info=info), prob, fields, u0, t0, dt, t_end,
                       rule, tight=tight, netobj=netobj, crop=crop, ncrop=ncrop, seed=seed, pass_first=pass_first,
                       pass_every=pass_every, field_every=field_every, scheme_opts=scheme_opts, verbose=verbose)


def run_problem(d, meta0, prob, fields, u0, t0, dt, t_end, rule, tight=1e-12, netobj=None, crop=32, ncrop=8, seed=0,
                pass_first=PASS_FIRST, pass_every=PASS_EVERY, field_every=FIELD_EVERY, scheme_opts=None, verbose=True):
    """the generating run on a given problem: RHEM3 + march3, the records drained into the run folder d"""
    from integrators.scheme import march3, rhem3
    t0w = time.time()
    info = meta0.get('info', {})
    opts = dict(BASE_OPTS, **(scheme_opts or {}))
    W = io3d.RunWriter(d, crop=crop, ncrop=ncrop, seed=seed)
    meta = dict(meta0, scheme='rHEM3 (3-D, integrators/scheme/rhem3.py)',
                opts=dict(opts, pass_tight=tight, pass_net=None if netobj is None else netobj.meta.get('name'), start=rule),
                fields=fields.describe(), code_hash=code_hash(),
                subsample=dict(pass_first=pass_first, pass_every=pass_every, field_every=field_every),
                record_keys=dict(pass_field=io3d.PASS_FIELD_KEYS, pass_cell=io3d.PASS_CELL_KEYS, step_field=io3d.STEP_FIELD_KEYS))
    if 'not_run' in info:
        W.finalize(dict(meta, status=info['not_run'], wall=time.time() - t0w), finished=True)
        return d, info['not_run']
    rec, prec, trace = [], [], []
    sch = rhem3.RHEM3(prob, fields=fields, pass_net=netobj, record=rec, record_passes=prec, trace=trace, pass_tight=tight,
                      start=rule, **opts)
    lane = _Lane(W, fields, rec, prec, pass_first, pass_every, field_every)
    status, err, halv = 'error', '', None
    try:
        res = march3.march(sch, u0, t0, dt, t_end, start=rule, on_start=lane.on_start, on_step=lane.on_step,
                           on_fail=lane.on_fail)
        status = res['status']
        halv = res['halvings']
    except Exception as ex:                               # noqa: BLE001  recorded; the run is not finished
        err = '%s: %s' % (type(ex).__name__, str(ex)[:300])
    W.write_trace(trace)
    ok = status in ('ok', 'ok_halved')
    led = getattr(sch, 'led', None)
    meta.update(status=status, fail=err, halvings=halv, counters=dict(getattr(sch, 'cnt').d),
                ledger=led.totals_by_key() if led is not None and hasattr(led, 'totals_by_key') else None,
                n_floor_bad=lane.n_floor_bad, n_floor_pass_bad=lane.n_floor_pass_bad, n_pass_dropped_subsample=lane.n_pass_dropped,
                loop_net=None if netobj is None else netobj.meta, wall=time.time() - t0w, device=_device_kind(),
                dt=float(dt), t0=float(t0), t_end=float(t_end))
    W.finalize(meta, finished=ok)
    if verbose:
        print('  %s: %d pass / %d step / %d field records, status %s%s (%.0fs)' % (
            meta.get('label'), W.n_pass, W.n_step, W.n_field, status, (' ' + err) if err else '', time.time() - t0w),
            flush=True)
    return d, status


def _device_kind():
    try:
        import jax
        return str(jax.devices()[0].device_kind)
    except Exception:                                    # noqa: BLE001
        return None


def generate(split, root, cases=None, net=None, models=None, tight=1e-12, limit=None, **kw):
    R = [(s, M, lab) for s, M, lab in splits3d.runs_of(split) if not cases or s['case'] in cases]
    if limit:
        R = R[:int(limit)]
    print('%s%s: %d runs' % (split, '_loop (%s)' % net if net else '', len(R)), flush=True)
    out = []
    for s, M, lab in R:
        try:
            out.append(generate_run(s, M, split, root, tight, net, models, **kw))
        except NotImplementedError as ex:
            print('  %s: REFUSED: %s' % (lab, ex), flush=True)
            out.append((None, 'refused'))
    return out


def count(split, root):
    n = dict(runs=0, finished=0, pass_records=0, step_records=0, field_records=0, floor_bad=0)
    for case, lab, d, m in io3d.runs(root, split) or []:
        n['runs'] += 1
        n['finished'] += int(bool(m.get('finished')))
        n['pass_records'] += m.get('n_pass_records', 0)
        n['step_records'] += m.get('n_step_records', 0)
        n['field_records'] += m.get('n_field_records', 0)
        n['floor_bad'] += m.get('n_floor_bad', 0)
    return n


def _cli(a):
    cmd, split = a[0], a[1]

    def opt(k, d, f=str):
        return f(a[a.index(k) + 1]) if k in a else d
    root = opt('--root', os.environ.get('ML3D_DATA'))
    if not root:
        raise SystemExit('--root (or env ML3D_DATA) is required')
    if cmd == 'generate':
        cs = opt('--cases', None)
        generate(split, root, cs.split(',') if cs else None, net=opt('--net', None),
                 models=opt('--models', os.environ.get('ML3D_MODELS')), tight=opt('--tight', 1e-12, float),
                 limit=opt('--limit', None, int), max_steps=opt('--max-steps', 40, int), crop=opt('--crop', 32, int),
                 ncrop=opt('--ncrop', 8, int))
    elif cmd == 'count':
        print(json.dumps(count(split, root)))
    else:
        raise SystemExit('commands: generate | count')


if __name__ == '__main__':
    _cli(sys.argv[1:])
