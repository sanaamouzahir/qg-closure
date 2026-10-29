"""ml3d/g7/nn13_data.py -- the data lanes of the 3-D NN1 (learned starting iterate) and NN3 (learned error estimate)
under the g7 port (spec experiments/S5_3d/spec/NN1_NN3_3d_g7port_spec.md v1; design g7port/NN1_NN3_DESIGN.md sections
1-2).  Job 1's records hold neither net's inputs (design section 1), so the data are made here, by the scheme itself.

One run per (point, rung) of the g7 families (ml3d/g7/families.py, data.labels: the Job 1 case / design / rung plan), the
whole run from t = 0 with the ramp start, rules 'g7' + the 28 Oct NaN guard (rhem3 at HEAD), lanes (nn13_scheme):
  base    NO nets (the Job 1 scheme exactly) -> NN1 records + NN3 step rows (the out-of-loop data of both nets)
  n3loop  est 'ml' with NN3_out (est_check 1)                    -> NN3 step rows
  n1loop  pred 'nn1' with NN1_out                                -> NN1 records
  joint   pass net = the final NN2, pred 'nn1' NN1_in, est 'ml' NN3_in (est_check 1) -> NN1 records + NN3 step rows
NN3 step rows (every accepted formula step; scalars only): the scheme's `record` sink (StepSink, rhem3.py:1397-1404; rolled
  back by the scheme's own del rec[n0:] when a step is redone by sub-steps) reduces each step AT ONCE to the 9 features
  (features3d.est_features on the same alpha / kappa(u_n) / dx / w / ewom / xp as the scheme's est 'ml' call,
  rhem3.py:1356-1360), the feature bound eb (the 'e_b' of est_features: e = eb 10^min(0, y_hat) at run time), e_sharp and
  e_bound.  e_sharp is the EXACT estimate: under est 'exact' the record's own; under est 'ml' the est_check value appended
  to scheme.e_check right before the record (aligned by t_{n+1} and by e_est == the record's e_sharp, else the row is
  dropped and counted; the net's value is kept as e_sharp_net; the 1-D ExactRecList rule, nn23_lane.py:351-368).
NN1 records: candidates = every STORED macro step (families n_dt, as NN2) whose history S has e_prev (the steps on which
  pred 'nn1' runs: a first step is rational, rhem3.py:1196-1197), including steps then redone by sub-steps (formula_ok 0).
  The history is spooled in float64 during the march (record only).  After the march NN1_PER_RUN are drawn, stratified by
  time thirds (data.draw_thirds), generator default_rng([SEED, crc32(run key)]); for each drawn step, with the run's own
  scheme: u_R, u_Q = rhem3.rational_predictor(S, h) (the in-step rational_pred formulas), kappa(u_n), speed(u_n), and the
  target root u* = data.ustar_of (full-Jacobian Newton-Krylov to 1e-12, started from u_R only; no root -> no target key,
  L010, counted).  The spool is deleted after the targets.
Files per run <root>/<set>/<split>/<point>/<rung>/: meta.json; n1_<j>.npz (float64 uR, uQ, uq, um, un, fq, fm, fn,
  kappa, speed [, ustar] [, w] + _scalars); n3_steps.json.gz; n1_cand.json.gz (every NN1 candidate's scalars);
  steps.json.gz (the scheme's step records without arrays, as Job 1).
The ONE input-builder path: NN1 = ml3d/nn12.nn1_channels / nn1_raw (scheme rhem3._nn1_start, writer = the stored builder
inputs, trainer n1_record); NN3 = features3d.est_features (scheme, writer) + n3_input (the scheme's z formula, trainer).
  python -B -m ml3d.g7.nn13_data generate --lane L --split S --case C --root DIR [--n1 DIR] [--n3 DIR] [--n2 DIR]
  python -B -m ml3d.g7.nn13_data check  --lane L --split S --root DIR [--report F.json]   (the stage gate)
  python -B -m ml3d.g7.nn13_data report --lane L --split S --root DIR --out F.json
  python -B -m ml3d.g7.nn13_data crosscheck --split S --root DIR --job1-root DIR --out F.json   (base vs Job 1 steps)
Run from the SI root.  Never on a login node (jax)."""
import hashlib
import json
import math
import os
import shutil
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)

from ml3d.g7 import data as D  # noqa: E402  (sets and asserts S5_SOLVE_TOL = 1e-12 before the problem module)
from ml3d.g7 import nn13_scheme as NS  # noqa: E402

SETS = {'base': 'nn13_3d_base', 'n3loop': 'nn13_3d_n3loop1', 'n1loop': 'nn13_3d_n1loop1', 'joint': 'nn13_3d_joint'}
WRITES = {'base': ('n1', 'n3'), 'n3loop': ('n3',), 'n1loop': ('n1',), 'joint': ('n1', 'n3')}
SEED = 0
NN1_PER_RUN = 12                    # 4 per time third (design 4.2: disk; NN2 draws 18)
N3_PER_RUN = 42                     # drawn at LOAD, 14 per third (design 4.3; 1-D v3: 40 per run)
DRAW_RULE = 'nn13_v1_29oct'         # in every meta: a root drawn under another rule is refused
N1_ARRAYS = ('uR', 'uQ', 'uq', 'um', 'un', 'fq', 'fm', 'fn', 'kappa', 'speed', 'ustar', 'w')
HIST_KEYS = D.HIST_KEYS
_WIR = D._WIR


def sdir(root, lane, split):
    return os.path.join(root, SETS[lane], split)


def _sha_file(p):
    with open(p, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def code_hash():
    files = [os.path.join(SI, 'integrators', 'scheme', p) for p in ('rhem3.py', 'rhem2.py', 'march3.py')] + \
            [os.path.join(HERE, p) for p in ('data.py', 'nn13_data.py', 'nn13_scheme.py', 'families.py')] + \
            [os.path.join(SI, 'ml3d', p) for p in ('nn12.py', 'features3d.py', 'fields3d.py')]
    h = hashlib.sha256()
    for f in files:
        with open(f, 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ the shared builders
def n3_input(feats, mu, sd):
    """THE NN3 net input: z = (feats - mu) / sd in float64 (the scheme's formula, rhem3.py:1364: np.asarray(feats, dtype=
    float) - np.asarray(mu)) / np.asarray(sd)); the net casts it to float32 (models3d.Net3D.infer)"""
    return (np.asarray(feats, dtype=float) - np.asarray(mu)) / np.asarray(sd)


def n1_builder_inputs(r):
    """the arguments of nn12.nn1_raw / nn1_channels from an NN1 record, in the scheme's order (rhem3._nn1_start:
    nn1_channels(uR, uQ, uq, um, un, fq, fm, fn, h, kappa(u_n), speed(u_n), dx, w, crate_p))"""
    return (r['uR'], r['uQ'], r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], float(r['h']), r['kappa'], r['speed'],
            tuple(float(x) for x in r['dx']), r.get('w'), float(r['crate_p']))


# ------------------------------------------------------------------------------------------------ NN3: the step sink
class StepSink(list):
    """the scheme's `record` list (accepted formula steps): every record is reduced at once to the NN3 row (no field kept).
    est_ml: the lane runs est 'ml' with est_check 1 -> e_sharp := the exact estimate of scheme.e_check[-1] (aligned)."""

    def __init__(self, fields, est_ml):
        list.__init__(self)
        self.fields, self.est_ml = fields, bool(est_ml)
        self.sch = None
        self.n_drop_align = 0

    def append(self, r):
        from ml3d import features3d as F3
        from integrators.scheme import rhem3 as R3
        alpha, kap, h = r['alpha'], r['kappa'], float(r['h'])
        f, eb, es = F3.est_features(alpha, h, kap, self.fields.dx, self.fields.w, ewom=R3.HEM3['EWom'][0],
                                    xp=F3.xp_of(alpha))
        row = dict(t=float(r['t']), h=h, t1=float(r['t']) + h, feats=[float(v) for v in np.asarray(f)], eb=float(eb),
                   e_bound=float(r['e_bound']), e_prev_used=float(r['e_prev_used']), npass=r.get('npass'),
                   first=int(not math.isfinite(float(r['e_prev_used']))), e_src='exact')
        if self.est_ml:
            ec = self.sch.e_check[-1] if self.sch is not None and self.sch.e_check else None
            ok = ec is not None and float(ec[2]) == float(r['e_sharp']) and \
                abs(float(ec[0]) - (float(r['t']) + h)) <= 1e-12 * max(1.0, abs(float(ec[0])))
            if not ok:
                self.n_drop_align += 1
                return
            row.update(e_sharp=float(ec[1]), e_sharp_net=float(r['e_sharp']), e_src='est_check',
                       n3_call=int(getattr(self.sch.est_net, 'n_calls', 0)) - 1)    # the net call of this step (tests)
        else:
            row['e_sharp'] = float(r['e_sharp'])
        list.append(self, row)


# ------------------------------------------------------------------------------------------------ nets of a lane
def load_lane_nets(lane, dirs):
    """{'n1' | 'n3' | 'n2': (net, info)} for the lane (nn13_scheme.LANE_NETS); every net must be a complete model whose
    manifest names the sha256 of its weights file, and that sha must match the bytes (L026)"""
    need = NS.LANE_NETS[lane]
    dirs = {k: v for k, v in (dirs or {}).items() if v}
    if set(dirs) != set(need):
        raise SystemExit('REFUSED: lane %s needs --%s, got %s' % (lane, ' --'.join(need) if need else '(no net)',
                                                                  sorted(dirs)))
    out = {}
    for k in need:
        d = dirs[k]
        if not os.path.exists(os.path.join(d, 'manifest.json')):
            raise SystemExit('REFUSED: %s: no manifest (net %s not trained)' % (d, k))
        with open(os.path.join(d, 'manifest.json')) as fh:
            m = json.load(fh)
        sha = _sha_file(os.path.join(d, 'weights.pkl'))
        if m.get('complete') is not True or not m.get('weights_sha256') or m['weights_sha256'] != sha:
            raise SystemExit('REFUSED: %s is not a complete model with a matching weights_sha256 (%s vs %s)' % (
                d, m.get('weights_sha256'), sha))
        if k == 'n2':
            from ml3d.g7 import models as Mo
            if m.get('kind') != 'N2' or not (m.get('data') or {}).get('loop'):
                raise SystemExit('REFUSED: %s is not an in-loop g7 NN2 (the final NN2 of Job 2)' % d)
            net = Mo.load_net(d)
        else:
            from ml3d import models3d as M3
            want = {'n1': 'P1', 'n3': 'N3'}[k]
            if m.get('kind') != want or m.get('nn13_kind') != k:
                raise SystemExit('REFUSED: %s is kind %r / %r, lane %s needs an %s model' % (d, m.get('kind'),
                                                                                         m.get('nn13_kind'), lane, k))
            st = m.get('nn13_stage')
            ok_st = {'n3loop': ('oof',), 'n1loop': ('oof',), 'joint': ('loop',)}[lane]
            if st not in ok_st:
                raise SystemExit('REFUSED: %s is stage %r; lane %s needs %s (out of loop first, then in loop)' % (
                    d, st, lane, ok_st))
            if st == 'loop' and (m.get('selection') or {}).get('selected_weights_sha256') != sha:
                raise SystemExit('REFUSED: %s is not the SELECTED in-loop model of its stage (a _warm / _fresh sub-model, '
                                 'or a selection of other weights)' % d)
            norm_ok = m.get('consts') if k == 'n1' else (m.get('mu') is not None and m.get('sd') is not None)
            if not norm_ok:                              # the run time would silently feed raw constants (L026)
                raise SystemExit('REFUSED: %s has no input normaliser in its manifest' % d)
            net = M3.load_net(d)
        out[k] = (net, dict(dir=d, name=m.get('name'), weights_sha256=sha, stage=m.get('nn13_stage'),
                            variant=m.get('variant')))
    return out


# ------------------------------------------------------------------------------------------------ one run
def _q_geo(srec):
    rr = srec.get('rates') if srec.get('kind') == 'three_step' else srec.get('attempt_rates')
    v = [float(x) for x in (rr or []) if x is not None and math.isfinite(float(x)) and float(x) > 0.0]
    return float(math.exp(sum(math.log(x) for x in v) / len(v))) if v else None


def generate_run(root, lane, split, case, label, rung, net_dirs=None, ctx=None, verbose=True):
    """one (point, rung) run of a lane -> NN1 records and / or NN3 rows (resumable: a finished run is skipped)"""
    if lane not in SETS:
        raise SystemExit('--lane %r: one of %s' % (lane, sorted(SETS)))
    d = os.path.join(sdir(root, lane, split), case, label)
    mp = os.path.join(d, 'meta.json')
    key = '%s/%s' % (case, label)
    nets = load_lane_nets(lane, net_dirs)
    net_meta = {k: v[1] for k, v in nets.items()}
    if os.path.exists(mp):
        m = D._rjson(mp)
        if m.get('draw_rule') != DRAW_RULE or m.get('lane') != lane:
            raise RuntimeError('%s: drawn by lane %r rule %r, this is lane %r rule %r (move the old root aside)' % (
                d, m.get('lane'), m.get('draw_rule'), lane, DRAW_RULE))
        if {k: v.get('weights_sha256') for k, v in (m.get('nets') or {}).items()} != \
                {k: v['weights_sha256'] for k, v in net_meta.items()}:
            raise RuntimeError('%s: made with other nets %s (move it aside)' % (d, m.get('nets')))
        if m.get('finished') is not None:
            return m
    if os.path.isdir(d):                                 # a run interrupted before its meta: this run's own files only
        shutil.rmtree(d)
    os.makedirs(d)
    C = ctx if ctx is not None else D.make_case(case, root)
    prob, fields, u0, t0 = C['prob'], C['fields'], C['u0'], C['t0']
    R = C['plan']['rungs'][int(rung)]
    Nt, n_dt, dt = int(R['Nt']), int(R['n_dt']), float(R['dt'])
    T = t0 + Nt * dt
    T_end = t0 + float(C['plan']['T_end'])
    writes = WRITES[lane]
    sink = StepSink(fields, est_ml='n3' in NS.LANE_NETS[lane]) if 'n3' in writes else None
    sch = NS.make_scheme(prob, fields, lane, {k: v[0] for k, v in nets.items()}, record=sink)
    if sink is not None:
        sink.sch = sch
    spool = os.path.join(d, 'spool')
    os.makedirs(spool)
    xp = sch.p.xp
    from integrators.scheme import march3 as M3
    box = dict(S=None, meas=None, i=0)
    cand = []

    def on_start(S, recs):
        box['S'], box['meas'] = S, bool(sch._crate_measured)

    def on_step(S, srec, u_prev):
        Sh, keep = box['S'], box['i'] % n_dt == 0
        box['i'] += 1
        if 'n1' in writes and keep and Sh.get('e_prev') is not None:
            pos = len(cand)
            arrs = {k: np.asarray(Sh[k], dtype=np.float64) for k in HIST_KEYS if k != 't'}
            arrs.update(t=np.float64(Sh['t']), h=np.float64(dt), u_next=np.asarray(S['u'], dtype=np.float64))
            D._savez(os.path.join(spool, 'c_%07d.npz' % pos), **arrs)
            cand.append(dict(pos=pos, t_step=float(Sh['t']), h=dt, crate_p=float(Sh.get('crate_p', 1.0)),
                             crate_measured=int(box['meas']), formula_ok=int(srec.get('kind') == 'three_step'),
                             npass=srec.get('npass'), q_geo=_q_geo(srec), predictor=srec.get('predictor'),
                             third=D.third_of(float(Sh['t']), t0, T_end)))
        box['S'], box['meas'] = S, bool(sch._crate_measured)

    err, res = '', {'records': []}
    t1 = time.time()
    try:
        res = M3.march(sch, u0, t0, dt, T, start='ramp1d', on_start=on_start, on_step=on_step)
        ok = res['status'] == 'ok' and bool(prob.xp.all(prob.xp.isfinite(res['u'])))
        if not ok:
            err = str(res.get('fail_reason') or res['status'])[:200]
    except Exception as e:                               # noqa: BLE001  (as data.generate_run: any exception fails the run)
        ok, err = False, ('%s: %s' % (type(e).__name__, e))[:200]
    wall_run = time.time() - t1
    nonfin = sch.nonfinite_counts() if hasattr(sch, 'nonfinite_counts') else {'n_n3_nonfinite': 0, 'n_nn1_nonfinite': 0}
    counters = dict(sch.cnt.d)                           # AFTER nonfinite_counts (it writes them into cnt.d): one number
    counters.update(nonfin)                              # in both meta fields, every lane (base: no guard, 0)
    sel, stats = [], dict(drawn=0, with_target=0, no_root=0, target_error=0, crate_unmeasured=0, formula_fallback=0,
                          candidates_per_third=[0] * D.N_THIRDS, per_third=[0] * D.N_THIRDS, vs_accepted_max=0.0)
    for c in cand:
        stats['candidates_per_third'][c['third']] += 1
    t2 = time.time()
    try:
        if ok and cand and 'n1' in writes:
            assert sch._den == 'Q23', sch._den           # the three-step rational action (rhem3.einv)
            rng = np.random.default_rng([SEED, zlib.crc32(key.encode())])
            idx = D.draw_thirds(rng, np.zeros(len(cand), dtype=int), [c['t_step'] for c in cand], t0, T_end,
                                per_run=NN1_PER_RUN, kmax=0)
            cache = {}
            for j, i in enumerate(idx):
                c = cand[int(i)]
                with np.load(os.path.join(spool, 'c_%07d.npz' % c['pos'])) as zz:
                    z = {k: np.array(zz[k]) for k in zz.files}
                S = {k: xp.asarray(z[k]) for k in HIST_KEYS if k != 't'}
                S['t'] = float(z['t'])
                h = float(z['h'])
                uR, uQ = sch.rational_predictor(S, h)
                un = S['u']
                arrs = dict(uR=np.asarray(uR, np.float64), uQ=np.asarray(uQ, np.float64), uq=z['uq'], um=z['um'],
                            un=z['u'], fq=z['fq'], fm=z['fm'], fn=z['f'],
                            kappa=np.asarray(sch.kappa(un), np.float64), speed=np.asarray(sch.speed(un), np.float64))
                if fields.w is not None:
                    arrs['w'] = np.asarray(fields.w, np.float64)
                ctx3 = {k: z[k] for k in HIST_KEYS if k != 't'}
                ctx3.update(t=float(z['t']), h=h, kind='three', u_pred=arrs['uR'], u_next=z['u_next'])
                try:
                    ust, info = D.ustar_of(sch, ctx3, cache, c['pos'])
                except D.NUMERIC_ERRORS as e:
                    ust, info = None, dict(converged=False, error='%s: %s' % (type(e).__name__, str(e)[:160]))
                    stats['target_error'] += 1
                sc = dict(c, k=0, kind='three', dx=[float(x) for x in fields.dx], gamma=float(fields.g), lane=lane,
                          split=split, case=case, label=label, rung=int(rung), parent_dt=dt, has_target=int(ust is not None),
                          nk_its=info.get('its'), nk_res=info.get('res'), nk_vs_accepted=info.get('vs_accepted'),
                          nk_error=info.get('error'))
                if ust is not None:
                    arrs['ustar'] = np.asarray(ust, np.float64)
                    w_ = None if fields.w is None else xp.asarray(fields.w)
                    from ml3d import nn12 as N12
                    sc['uR_err'] = float(N12.wnorm(xp.asarray(arrs['uR']) - xp.asarray(ust), w_, xp))
                    stats['with_target'] += 1
                    va = info.get('vs_accepted')
                    if va is not None and math.isfinite(float(va)):
                        stats['vs_accepted_max'] = max(stats['vs_accepted_max'], float(va))
                else:
                    stats['no_root'] += 1
                arrs['_scalars'] = np.array(json.dumps(sc, default=D._jd))
                D._savez(os.path.join(d, 'n1_%d.npz' % j), **arrs)
                sel.append(int(i))
                stats['drawn'] += 1
                stats['per_third'][c['third']] += 1
                stats['crate_unmeasured'] += int(not c['crate_measured'])
                stats['formula_fallback'] += int(not c['formula_ok'])
    except D.NUMERIC_ERRORS as e:                        # a numerical failure outside the per-record guard: the run fails,
        ok, err = False, ('targets: %s: %s' % (type(e).__name__, e))[:200]      # its n1 files are removed
        for j in range(len(sel) + 1):
            fj = os.path.join(d, 'n1_%d.npz' % j)
            if os.path.exists(fj):
                os.remove(fj)
        sel = []
        stats.update(drawn=0, with_target=0, no_root=0, failed_in_targets=1)
    n3rows = list(sink) if (sink is not None and ok) else []     # a failed run contributes nothing (1-D rule, as NN1)
    n3_discarded = len(sink) if (sink is not None and not ok) else 0
    for r in n3rows:
        r['third'] = D.third_of(r['t'], t0, T_end)
    if 'n3' in writes:
        D._wjson(os.path.join(d, 'n3_steps.json.gz'), n3rows, gz=True)
    if 'n1' in writes:
        D._wjson(os.path.join(d, 'n1_cand.json.gz'), cand, gz=True)
    D._wjson(os.path.join(d, 'steps.json.gz'), D._strip(res.get('records', [])), gz=True)
    shutil.rmtree(spool, ignore_errors=True)
    meta = dict(label=label, key=key, split=split, case=case, lane=lane, set=SETS[lane], writes=list(writes),
                family=C['family'], params=C['params'], rung=R, Nt=Nt, dt=dt, n_dt=n_dt, t0=t0, T=T, T_end=T_end,
                tau=C['plan']['tau'], h_rk3=C['h_rk3'], rules='g7', opts={k: sch.o[k] for k in sorted(sch.o)
                                                                          if k != 'inloop_record'},
                finished=bool(ok), fail=err, nets=net_meta, draw_rule=DRAW_RULE, seed=SEED, nn1_per_run=NN1_PER_RUN,
                n1_candidates=len(cand), n1_selected=sel, n1_n_selected=len(sel), n1_stats=stats,
                n3_rows=len(n3rows), n3_dropped_align=(sink.n_drop_align if sink is not None else 0),
                n3_rows_discarded_failed_run=n3_discarded,
                nonfinite=nonfin, counters=counters, wall=wall_run, wall_targets=time.time() - t2,
                code_hash=code_hash(), info=C['info'], solve_tol=os.environ.get('S5_SOLVE_TOL'),
                nk=dict(tol=D.NK_TOL, maxit=D.NK_MAXIT, gmres_max=D.NEWTON_GMRES_MAX))
    D._wjson(mp, meta)
    if verbose:
        print('  %s %s %s: dt %.4g, %d steps to T %.4g (stored every %d): NN1 %d candidates, %d drawn (thirds %s), '
              '%d with target, %d no root; NN3 %d rows (%d dropped by alignment); non-finite nets %s%s (%.0fs + %.0fs)' % (
                  lane, split, key, dt, Nt, T, n_dt, len(cand), len(sel), stats['per_third'], stats['with_target'],
                  stats['no_root'], len(n3rows), meta['n3_dropped_align'], nonfin, '' if ok else ' (FAILED: %s)' % err,
                  wall_run, meta['wall_targets']), flush=True)
    return meta


def generate(root, lane, split, case, net_dirs=None):
    """every rung of one point of the split (one context per process)"""
    todo = [(c, l, n) for c, l, n in D.labels(split) if c == case]
    if not todo:
        raise SystemExit('case %s is not in split %s' % (case, split))
    ctx = None
    for c, l, n in todo:
        mp = os.path.join(sdir(root, lane, split), c, l, 'meta.json')
        if ctx is None and not (os.path.exists(mp) and D._rjson(mp).get('finished') is not None):
            ctx = D.make_case(case, root)
        generate_run(root, lane, split, c, l, n, net_dirs, ctx=ctx)


# ------------------------------------------------------------------------------------------------ loaders
def runs(root, lane, split):
    """(case, label, dir, meta) in the sorted (point, rung) order"""
    base = sdir(root, lane, split)
    if not os.path.isdir(base):
        return
    for case in sorted(x for x in os.listdir(base) if os.path.isdir(os.path.join(base, x))):
        for lab in sorted(os.listdir(os.path.join(base, case))):
            dd = os.path.join(base, case, lab)
            mp = os.path.join(dd, 'meta.json')
            if os.path.exists(mp):
                yield case, lab, dd, D._rjson(mp)


def _check_meta(dd, m, lane):
    if m.get('draw_rule') != DRAW_RULE or m.get('lane') != lane:
        raise ValueError('%s: drawn by lane %r rule %r, asked lane %r rule %r' % (dd, m.get('lane'), m.get('draw_rule'),
                                                                                  lane, DRAW_RULE))


def read_n1(f):
    with np.load(f, allow_pickle=False) as z:
        r = {k: np.array(z[k]) for k in z.keys() if k != '_scalars'}
        sc = json.loads(str(z['_scalars']))
    r.update(sc)
    return r


def iter_n1(root, lanes, split):
    """the drawn NN1 records of the lanes (list) and split, one dict at a time, runs in order, files in draw order"""
    for lane in lanes:
        for case, lab, dd, m in runs(root, lane, split) or []:
            _check_meta(dd, m, lane)
            if 'n1' not in m.get('writes', []):
                raise ValueError('%s: lane %s writes no NN1 records' % (dd, lane))
            for j in range(int(m.get('n1_n_selected', 0))):
                r = read_n1(os.path.join(dd, 'n1_%d.npz' % j))
                r.update(case=case, label=lab, split=split, lane=lane, run_dt=m['dt'], family=m.get('family'))
                yield r


def iter_n3(root, lanes, split, per_run=N3_PER_RUN, seed=SEED):
    """the NN3 rows of the lanes and split, per run the load-time draw: data.draw_thirds over the run's rows by
    default_rng(seed) per run (the 1-D v3 load_steps rule, data.py:165, stratified by thirds); per_run None = every row"""
    for lane in lanes:
        for case, lab, dd, m in runs(root, lane, split) or []:
            _check_meta(dd, m, lane)
            if 'n3' not in m.get('writes', []):
                raise ValueError('%s: lane %s writes no NN3 rows' % (dd, lane))
            p = os.path.join(dd, 'n3_steps.json.gz')
            rows = D._rjson(p) if os.path.exists(p) else []
            if per_run is not None and rows:
                idx = D.draw_thirds(np.random.default_rng(seed), np.zeros(len(rows), dtype=int), [r['t'] for r in rows],
                                    m['t0'], m['T_end'], per_run=per_run, kmax=0)
            else:
                idx = np.arange(len(rows))
            for i in idx:
                r = dict(rows[int(i)])
                r.update(case=case, label=lab, split=split, lane=lane, run_dt=m['dt'], family=m.get('family'), row=int(i))
                yield r


# ------------------------------------------------------------------------------------------------ gate and reports
def check(root, lane, split):
    """the stage gate of a lane x split: every run of the split's plan present with a meta of this lane and draw rule; the
    drawn NN1 files readable with finite arrays, a target key only with has_target 1 (L010); every point with NN1 target
    records (if the lane writes NN1) and NN3 rows (if it writes NN3); NN3 rows finite and aligned; non-finite net outputs
    counted (reported).  Failed runs are listed (reported, as data.check)."""
    rep = dict(lane=lane, split=split, set=SETS[lane], runs=0, finished=0, failed=0, n1_records=0, n1_with_target=0,
               n3_rows=0, n3_dropped_align=0, nonfinite={}, problems=[])
    want = ['%s/%s' % (c, l) for c, l, _ in D.labels(split)]
    seen = []
    per_point = {}
    for case, lab, dd, m in runs(root, lane, split) or []:
        seen.append('%s/%s' % (case, lab))
        rep['runs'] += 1
        try:
            _check_meta(dd, m, lane)
        except ValueError as e:
            rep['problems'].append(str(e))
            continue
        rep['finished' if m.get('finished') else 'failed'] += 1
        if not m.get('finished'):
            rep.setdefault('failed_runs', []).append('%s/%s: %s' % (case, lab, m.get('fail')))
        for k, v in (m.get('nonfinite') or {}).items():
            rep['nonfinite'][k] = rep['nonfinite'].get(k, 0) + int(v)
        pp = per_point.setdefault(case, dict(n1=0, n3=0))
        if 'n1' in m.get('writes', []):
            for j in range(int(m.get('n1_n_selected', 0))):
                f = os.path.join(dd, 'n1_%d.npz' % j)
                try:
                    r = read_n1(f)
                except Exception as e:                   # noqa: BLE001
                    rep['problems'].append('%s: unreadable (%s)' % (f, e))
                    continue
                rep['n1_records'] += 1
                for a in N1_ARRAYS:
                    if a in r and not np.all(np.isfinite(r[a])):
                        rep['problems'].append('%s: non-finite %s' % (f, a))
                if ('ustar' in r) != bool(r.get('has_target')):
                    rep['problems'].append('%s: ustar key %s but has_target %s (L010)' % (f, 'ustar' in r, r.get('has_target')))
                rep['n1_with_target'] += int('ustar' in r)
                pp['n1'] += int('ustar' in r)
        if 'n3' in m.get('writes', []):
            p = os.path.join(dd, 'n3_steps.json.gz')
            rows = D._rjson(p) if os.path.exists(p) else None
            if rows is None:
                rep['problems'].append('%s: no n3_steps.json.gz' % dd)
                continue
            if len(rows) != int(m.get('n3_rows', -1)):
                rep['problems'].append('%s: %d NN3 rows, meta says %s' % (dd, len(rows), m.get('n3_rows')))
            rep['n3_rows'] += len(rows)
            rep['n3_dropped_align'] += int(m.get('n3_dropped_align', 0))
            pp['n3'] += len(rows)
            for r in rows:
                vals = list(r.get('feats', [])) + [r.get('e_sharp'), r.get('eb'), r.get('e_bound')]
                if len(r.get('feats', [])) != 9:
                    rep['problems'].append('%s: an NN3 row without 9 features' % dd)
                    break
                if not all(v is not None and math.isfinite(float(v)) for v in vals) or \
                        not (r['e_sharp'] > 0 and r['eb'] > 0):
                    rep['problems'].append('%s: an NN3 row with non-finite / non-positive values (t %s)' % (dd, r.get('t')))
                    break
    missing = [k for k in want if k not in seen]
    if missing:
        rep['problems'].append('runs missing: %s' % missing)
    for case, pp in per_point.items():
        if 'n1' in WRITES[lane] and pp['n1'] == 0:
            rep['problems'].append('point %s: no NN1 record with a target in any rung' % case)
        if 'n3' in WRITES[lane] and pp['n3'] == 0:
            rep['problems'].append('point %s: no NN3 row in any rung' % case)
    return not rep['problems'], rep


def report(root, lane, split):
    """per (point, rung): NN1 candidates / drawn / with target / per third, crate unmeasured, fallback steps; NN3 rows per
    third, first steps, dropped by alignment; the run's non-finite net outputs and sub-step fallbacks"""
    rows = []
    for case, lab, dd, m in runs(root, lane, split) or []:
        st = m.get('n1_stats') or {}
        n3 = []
        p = os.path.join(dd, 'n3_steps.json.gz')
        if os.path.exists(p):
            n3 = D._rjson(p)
        rows.append(dict(case=case, rung=lab, dt=m.get('dt'), Nt=m.get('Nt'), n_dt=m.get('n_dt'), finished=m.get('finished'),
                         fail=m.get('fail'), n1_candidates=m.get('n1_candidates'), n1_drawn=st.get('drawn'),
                         n1_with_target=st.get('with_target'), n1_no_root=st.get('no_root'),
                         n1_candidates_per_third=st.get('candidates_per_third'), n1_drawn_per_third=st.get('per_third'),
                         n1_crate_unmeasured=st.get('crate_unmeasured'), n1_formula_fallback=st.get('formula_fallback'),
                         n3_rows=len(n3), n3_first=sum(int(r.get('first', 0)) for r in n3),
                         n3_rows_per_third=[sum(1 for r in n3 if r.get('third') == j) for j in range(D.N_THIRDS)],
                         n3_dropped_align=m.get('n3_dropped_align'), nonfinite=m.get('nonfinite'),
                         n_subfb=(m.get('counters') or {}).get('n_subfb'), wall=m.get('wall')))
    return rows


def crosscheck(root, split, job1_root):
    """base lane vs Job 1 (the same scheme, case, dt; record hooks only): per run, the accepted formula steps' (t, e_est,
    e_bound) bit for bit against Job 1's steps.json.gz (a consistency diagnostic, design section 1; not a gate)"""
    out = []
    for case, lab, dd, m in runs(root, 'base', split) or []:
        j1 = os.path.join(job1_root, 'n2_v3_3d_base', split, case, lab, 'steps.json.gz')
        a = [r for r in D._rjson(os.path.join(dd, 'steps.json.gz')) if isinstance(r, dict) and r.get('kind') == 'three_step']
        if not os.path.exists(j1):
            out.append(dict(case=case, rung=lab, job1=False))
            continue
        b = [r for r in D._rjson(j1) if isinstance(r, dict) and r.get('kind') == 'three_step']
        n = min(len(a), len(b))
        eq = sum(1 for x, y in zip(a, b) if (x.get('t'), x.get('e_est'), x.get('e_bound')) ==
                 (y.get('t'), y.get('e_est'), y.get('e_bound')))
        first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if (x.get('t'), x.get('e_est')) != (y.get('t'), y.get('e_est'))), None)
        out.append(dict(case=case, rung=lab, job1=True, n_base=len(a), n_job1=len(b), n_equal=eq, all_equal=(eq == n and
                        len(a) == len(b)), first_diff=first_diff))
    return out


def _cli(a):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('generate', 'check', 'report', 'crosscheck'))
    ap.add_argument('--lane', default='base', choices=sorted(SETS))
    ap.add_argument('--split', required=True)
    ap.add_argument('--case')
    ap.add_argument('--root', required=True)
    ap.add_argument('--n1')
    ap.add_argument('--n3')
    ap.add_argument('--n2')
    ap.add_argument('--job1-root')
    ap.add_argument('--report')
    ap.add_argument('--out')
    x = ap.parse_args(a)
    if x.cmd == 'generate':
        os.environ.setdefault('XLA_FLAGS', '--xla_gpu_deterministic_ops=true')
        generate(x.root, x.lane, x.split, x.case, dict(n1=x.n1, n3=x.n3, n2=x.n2))
        return 0
    if x.cmd == 'report':
        rows = report(x.root, x.lane, x.split)
        if x.out:
            D._wjson(x.out, rows)
        print(json.dumps(rows, indent=1, default=D._jd))
        return 0
    if x.cmd == 'crosscheck':
        rows = crosscheck(x.root, x.split, x.job1_root)
        if x.out:
            D._wjson(x.out, rows)
        print(json.dumps(rows, indent=1, default=D._jd))
        return 0
    ok, rep = check(x.root, x.lane, x.split)
    print(json.dumps(rep, indent=1, default=D._jd))
    if x.report:
        D._wjson(x.report, dict(rep, ok=ok))
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
