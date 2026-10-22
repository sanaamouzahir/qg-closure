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
  pass rows   FULL periodic float32 fields of every pass of a SAVED step: u, du = u - u_n, dstar = u* - u (float64-formed),
              dup, delta, corr (only with a net in the loop), kappa (at the iterate), vel (= the SPEED field at the iterate,
              recomputed here with the run's Fields so it is the speed the pass net sees); scalars incl. the full-field
              scales of features3d.pass_scales; a pass row
              whose fixed-point floor ustar_res (1 + |u^(0)|_w) > 1e-3 theta e_prev (absolute vs absolute) is flagged
              floor_bad (the plan's rule, D10); a pass whose floor exceeds 1e-3 q |dup_k|_w (the size of its own target)
              is flagged floor_pass_bad; the trainer excludes per --floor-rule (default both)
  step rows   scalars of EVERY accepted step (h, t, e_sharp, e_bound, the 9 N_3 features computed in-run by
              features3d.est_features, e_spec, the stop diagnostics, the predictor scales s, sQ, x_max) and, on the SAVED
              steps, the full float32 fields un, d_um, d_uq, d_uP, d_u1 (x - u_n, float64-formed), fn, fm, fq, alpha,
              upp (= Jf_n), Jf1, kappa (at u_n), vel (speed at u_n)
  SAVED steps --save-spacing strat:16 is the DEFAULT (Sanaa 2026-10-22, below); even:K: K steps evenly spaced over the whole window [t0, T] (the planned
              three-step steps 0 .. Nst-1, Nst = Nt - 2 after the two start intervals), with ALL passes of each saved step;
              early:F,E,FE = the old pattern (passes on the first F steps then 1 in E, fields on 1 in FE);
              strat:K (also --save-select strat:K; the DEFAULT, strat:16) = K saves chosen ON THE FLY by
              stratified quotas (time quarter x contraction-rate band, min spacing Nt / 2K, a disk spool of <= 4 candidates
              per cell): ml3d/v3/stratsave.py; the choice is recorded in meta.save_select
  steps_log   steps_log.jsonl: one JSON line of cheap scalars per accepted step (ALL steps, every save mode): t, step_index,
              npass, q (measured rate per pass), q_med, band, e_est, e_bound, nsubfb, nLrefresh, n_floor_bad,
              n_floor_pass_bad, substep_fallback, quarter, spooled, spool_size
  window      the case's S5 window: Nt = floor(c_end / M) steps of dt = M h_RK3 from t0 (splits3d.CEND); --max-steps caps it
  trace.npz   the pass trace of the stop rule (if the scheme keeps one)
  meta.json   setting, rung, dt, window, options, counters, ledger totals, the Fields constants, wall, device, code sha256,
              the loop net's manifest, record counts, finished flag (resumable: a finished run is skipped)
--fail-unconverged (switch, default OFF = the 1-D rule): a step whose tight pass loop ends at the scheme's pass cap without
converging (last update > FAIL_FACTOR x tight) raises StepFail instead of being accepted, so march3 halves dt and restarts
(the production restart rule); OFF: the step is accepted, recorded in meta.unconverged, its passes flagged by the floor rules.
Context builder (ORCD GPU only): settings with an E31 case id (splits3d source 'e31') go through the production prelude of
integrators/tests/gpu/identity_3d.py (e31_run_x4r2_v3: REFMODE legacy off, recon UPWIND5, setup_process, make_ctx31,
forbid_rk3; Prob3D with norm_weights(Z, u0)); settings from P3 / P1 case folders or not yet built are REFUSED with that
reason (no builder exists yet: plan section 3.2).  Envelope: acoustic CFL of u0 > ACFL_MAX -> not run (recorded).

  python -B -m ml3d.v3.data generate <split> --root DIR [--cases tgv,kh] [--net NAME --models DIR] [--tight 1e-12]
                                       [--problem e31|ctx16|toy] [--inprocess] [--run-timeout S]   (one process per run)
                                       [--fallback measured|predicted] [--newton-switch 0|1] [--L-at iterate|pred]
  python -B -m ml3d.v3.data one <split> --label RUN_LABEL --root DIR [...]                         (one run, this process)
                                       [--max-steps N] [--limit K] [--save-spacing even:16|strat:16|early:10,4,5]
                                       [--save-select strat:16] [--fail-unconverged]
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
from ml3d import io3d, splits3d, stepslog  # noqa: E402

# the 1-D data lane's base options (HOI v3 data.BASE_OPTS = picard_rate 0.9 + stop_bound 'exact', with the 1-D rhem3
# defaults they rely on): the MEASURED-rate rule (fallback 'measured': the pass rate is the measured ratio, the L refresh
# on a slow pass, no predicted-rho tangent per pass) and newton_switch False (a pass loop that does not contract fails the
# step -> StepFail -> dt halved, as the 1-D sub-step fallback); L re-formed at every iterate (L_at 'iterate', as the 1-D
# records; decision D-B2).  Without fallback='measured' the 3-D default 'predicted' rule would apply and picard_rate would
# be inert (Agent A's review, 2026-10-22).  Every option is recorded in meta.json (opts).
BASE_OPTS = dict(stop_bound='exact', picard_rate=0.9, L_at='iterate', fallback='measured', newton_switch=False)
# Sanaa's ruling (4), 2026-10-22: NO Newton anywhere, L re-formed once per Picard pass at the iterate -> the run options
# come from ml3d/schemeopts.base_opts() (newton='off' once rhem3 offers it; until then the emulation above, labelled);
# BASE_OPTS is kept as the documented fallback set
PASS_FIRST, PASS_EVERY, FIELD_EVERY = 10, 4, 5          # the old 'early' pattern
SAVE_SPACING = 'strat:16'        # Sanaa 2026-10-22: the stratified on-the-fly choice is the default (even:K selectable)
FAIL_FACTOR = 1e3      # a tight data loop counts as unconverged when its last update > FAIL_FACTOR x tight (1 + |u|)
EWOM = F3.EWOM_RHEM3
LAST_LANE = None       # the last run's lane (tests read its in-run copies; keep_inrun=True)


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


class SaveSpec:
    """which regular three-step steps (index i = 0, 1, ... after the start) keep their full fields and passes"""

    def __init__(self, spec=SAVE_SPACING, nst=None):
        self.spec = str(spec)
        kind, _, arg = self.spec.partition(':')
        self.kind = kind
        if kind == 'even':
            self.K = int(arg or 16)
            self.nst = None if nst is None else max(int(nst), 1)
            self.idx = set(even_indices(self.nst, self.K)) if self.nst else None
        elif kind == 'strat':                            # stratified on-the-fly choice (v3/stratsave.py; default OFF)
            self.K = int(arg or 16)
            self.nst = None if nst is None else max(int(nst), 1)
            self.idx = None
            self.every = self.nst is not None and self.nst <= self.K
        elif kind == 'none':                             # no fields, no passes (T_res: metrics only)
            self.K, self.nst, self.idx, self.every = 0, nst, set(), False
        elif kind == 'early':
            a = [int(x) for x in (arg or '10,4,5').split(',')]
            self.first, self.every, self.fevery = a[0], a[1], a[2]
        else:
            raise ValueError('save spacing %r: even:K, strat:K or early:F,E,FE' % spec)

    @property
    def deferred(self):
        """strat (and not every step): the lane spools candidates and the selector decides at each quarter's end"""
        return self.kind == 'strat' and not self.every

    def passes(self, i):
        if self.kind == 'none':
            return False
        if self.kind == 'strat':
            return self.every
        if self.kind == 'even':
            return self.idx is None or i in self.idx
        return i < self.first or (i % self.every) == 0

    def fields(self, i):
        if self.kind == 'none':
            return False
        if self.kind == 'strat':
            return self.every
        if self.kind == 'even':
            return self.idx is None or i in self.idx
        return (i % self.fevery) == 0

    def describe(self):
        d = dict(spec=self.spec)
        if self.kind == 'even':
            d.update(K=self.K, planned_steps=self.nst, saved=sorted(self.idx) if self.idx else None)
        elif self.kind == 'strat':
            d.update(K=self.K, planned_steps=self.nst, every_step=self.every)
        return d


def even_indices(nst, K):
    """K step indices evenly spaced over 0 .. nst - 1 (all of them when K >= nst)"""
    if K >= nst:
        return list(range(nst))
    return sorted({int(round(x)) for x in np.linspace(0, nst - 1, K)})


# ------------------------------------------------------------------------------------------------ the case context
# ---- case contexts and the adapter's compiled-kernel caches.  integrators/rhs/jaxfluids_heat.L3D caches the energy-row
# kernels by MODE only (closing over the FIRST context's heat residual) and x3_heatpc by dx only: a second context in the
# same process would solve the first context's (I - g dt L) (found 2026-10-22: predictor arm 3.3e-2 from base instead of
# 3.6e-8).  Two defences: ml3d/ctxguard.py empties those caches whenever a new context is built (fresh_context_caches) and
# asserts after each run that every cached kernel belongs to the current context (assert_caches_current); and generate /
# evaluate run every (setting, rung) in its own process by default.

def make_problem(s, M, max_steps=None):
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
    from ml3d import ctxguard
    ctxguard.fresh_context_caches(cx.ops)
    h, u0, t0 = cx.S.h_rk3, cx.S.u, cx.S.t
    c31 = R31.CASES31.get(case, {})
    K = c31.get('K')
    nint = c31.get('nint')
    if s.get('cend'):                                    # the FULL reference window (splits3d.CEND), landing exactly on T:
        cend = float(s['cend'])                          # Nt = round(c_end / M) equal steps of dt = c_end h / Nt (rule 7)
        n_win = max(1, int(round(cend / M)))
        dt = cend * h / n_win
    else:
        n_win = int(K // M) if K else int(nint or 31)
        dt = M * h
    nsteps = max(4, n_win if not max_steps else min(n_win, int(max_steps)))
    t_end = t0 + nsteps * dt
    acfl = JH.acoustic_cfl(R31.make_smax(cx), u0, dt, cx.ops.sc.dx)
    prob = JH.Prob3D(cx, JH.norm_weights(R31.Z, u0))
    fields = Fields.from_context(cx, prob.w)
    # Sanaa 2026-10-22: data MAY go beyond the acoustic CFL 1.6 envelope -- recorded, never refused
    info = dict(case_id=case, h_rk3=float(h), t0=float(t0), M=M, M_effective=float(dt / h), dt=float(dt), nsteps=nsteps,
                t_end=float(t_end), acoustic_cfl_u0=float(acfl), acfl_max=JH.ACFL_MAX,
                beyond_acoustic_envelope=bool(acfl > JH.ACFL_MAX), window_K=K, nint=nint, c_end=s.get('cend'))
    return prob, fields, u0, t0, dt, t_end, s['start'], info


def load_loop_net(net, models):
    from ml3d import models3d
    return models3d.load_net(os.path.join(models, net))


# ------------------------------------------------------------------------------------------------ one run
class _Lane:
    """the march callbacks: drain the scheme's record lists after each accepted step into the writer; log every step's cheap
    scalars to steps_log.jsonl; with --save-spacing strat:K spool the candidate saves and commit them per quarter"""

    def __init__(self, W, fields, rec, prec, save, fail_unconverged=False, tight=1e-12, selector=None, keep_inrun=False,
                 stats=None):
        self.W, self.fields, self.rec, self.prec = W, fields, rec, prec
        self.stats = stats                                # ml3d/stepslog.StepStats (the shared per-step log)
        self.fail_unconverged, self.tight = bool(fail_unconverged), float(tight)
        self.n_unconverged = 0
        self.unconverged = []
        self.i = 0
        self.save = save
        self.sel = selector
        self.n_floor_bad = 0
        self.n_floor_pass_bad = 0
        self.n_pass_dropped = 0
        self.log = open(os.path.join(W.d, STEPS_LOG), 'w', encoding='utf-8', newline='\n')
        self.inrun = {} if keep_inrun else None           # tests: in-run float32 copies of the saved arrays, by step

    def on_start(self, S, srecs):
        del self.rec[:]
        del self.prec[:]
        if self.stats is not None:
            self.stats.begin()

    def on_fail(self, ex, info):
        del self.rec[:]
        del self.prec[:]
        if self.stats is not None:
            self.stats.begin()

    def _passes(self, i):
        """the floor flags of every pass of this step: [(record, floor_bad, extra)] + the step's counts"""
        fl = self.fields
        p0 = [q for q in self.prec if int(q['k']) == 0]
        # ustar_res is RELATIVE (|delta| / (1 + |u^(0)|), the scheme's tight test); theta e_prev is ABSOLUTE: the floor test
        # compares absolute with absolute, |delta|_floor = ustar_res (1 + |u^(0)|_w)
        nu = 1.0 + float(F3.wnorm(p0[0]['u'], fl.w, F3.xp_of(p0[0]['u']))) if p0 else float('nan')
        rows, nb, npb = [], 0, 0
        for q in list(self.prec):
            res, thr = q.get('ustar_res', float('nan')), q.get('thr', float('nan'))
            fabs = res * nu if (np.isfinite(res) and np.isfinite(nu)) else float('nan')
            dn = float(F3.wnorm(q['dup'], fl.w, F3.xp_of(q['dup'])))
            bad = bool(np.isfinite(fabs) and np.isfinite(thr) and fabs > 1e-3 * thr)
            pbad = bool(np.isfinite(fabs) and fabs > 1e-3 * max(float(q['rate']), 1e-3) * dn)
            nb += int(bad)
            npb += int(pbad)
            rows.append((q, bad, dict(dup_norm=dn, floor_abs=fabs, floor_pass_bad=float(pbad))))
        return rows, nb, npb

    def _pass_row(self, q, bad, extra, i):
        """the full pass row (speed at the iterate, the full-field scales) as host float32 fields (du, dstar formed in
        float64 first): the arguments of RunWriter.append_pass"""
        fl = self.fields
        spd = fl.speed(q['u'])                     # the speed the pass net sees at run time (at the iterate)
        q = dict(q, vel=spd)
        sc = F3.pass_scales(q['dup'], q['u'], q['un'], q['kappa'], spd, q['h'], fl.dx, rate=q['rate'])
        return io3d.host_pass_row(q), {k: np.asarray(v) for k, v in sc.items()}, i, bad, extra

    def _step_rows(self, i):
        fl = self.fields
        out = []
        for r in list(self.rec):
            xp = F3.xp_of(r['alpha'])
            kap = r['kappa']
            feats, eb, es = F3.est_features(r['alpha'], r['h'], kap, fl.dx, fl.w, ewom=EWOM, xp=xp)
            spd = fl.speed(r['un'])
            ps = F3.pred_scales(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], r['h'], kap, spd, fl.dx, xp=xp)
            extra = dict(feats=np.asarray(feats), e_spec=float(es), s=np.asarray(ps['s']), sQ=np.asarray(ps['sQ']),
                         kmax=float(ps['kmax']), vmax=float(ps['vmax']), xmax=float(ps['xmax']), step_index=i, vel=spd)
            out.append((r, extra))
        return out

    def _keep(self, i, step_fields, prows):
        if self.inrun is not None:
            self.inrun[i] = dict(un=[np.array(f['un']) for f in step_fields], u=[np.array(r[0]['u']) for r in prows])

    def _commit(self, commits):
        """write the committed saves of a quarter (sorted by step index): the fields of each step row, then its passes"""
        for i, pay in commits:
            for srow, f in zip(pay['step_rows'], pay['step_fields']):
                self.W.set_field_row(srow, self.W.append_step_fields(f))
            for row in pay['passes']:
                self.W.append_pass(*row)

    def on_step(self, S, rec_, u_prev):
        i = self.i
        # the tight data loop of this step: converged to its fixed point (ustar_res <= FAIL_FACTOR x tight), or stopped at the
        # scheme's 59-pass cap without converging (the 1-D rule accepts and records it; decision D-B8)
        res = [float(q.get('ustar_res', float('nan'))) for q in self.prec]
        bad = [x for x in res if np.isfinite(x) and x > FAIL_FACTOR * self.tight]
        if bad:
            self.n_unconverged += 1
            self.unconverged.append(dict(step_index=i, t=float(S['t']), ustar_res=max(bad), npass=len(self.prec),
                                         rates_last=[float(q.get('rate', float('nan'))) for q in self.prec[-3:]]))
            if self.fail_unconverged:
                from integrators.scheme import rhem2 as R2
                del self.rec[:]
                del self.prec[:]
                raise R2.StepFail('data lane: tight pass loop not converged (ustar_res %.2e > %.0e x tight after %d passes)'
                                  % (max(bad), FAIL_FACTOR, len(res)))
        uP = self.rec[-1].get('uP') if self.rec else None
        lrow = self.stats.row(S, rec_, self.prec, i, uP=uP) if self.stats is not None else {}
        prows, nb, npb = self._passes(i)
        lrow.update(n_floor_bad=nb, n_floor_pass_bad=npb)
        q_med = lrow.get('q_med')
        q_med = float('nan') if q_med is None else q_med
        steps = self._step_rows(i)
        deferred = self.save.deferred
        keepf = self.save.fields(i)
        srows = []
        for r, extra in steps:
            srows.append(self.W.n_step)
            self.W.append_step(r, extra, keepf and not deferred)
        spooled = False
        if deferred:
            def payload():
                sf = [io3d.host_step_fields(r, extra) for r, extra in steps]
                pr = [self._pass_row(q, b_, ex, i) for q, b_, ex in prows]
                self._keep(i, sf, pr)
                return dict(step_rows=srows, step_fields=sf, passes=pr)
            spooled = self.sel.offer(i, q_med, payload) if (steps and prows) else False
            if not spooled:
                self.n_pass_dropped += len(self.prec)
        elif self.save.passes(i):
            pr = [self._pass_row(q, b_, ex, i) for q, b_, ex in prows]
            if self.inrun is not None:
                self._keep(i, [io3d.host_step_fields(r, extra) for r, extra in steps] if keepf else [], pr)
            for row in pr:
                self.W.append_pass(*row)
        else:
            self.n_pass_dropped += len(self.prec)
        self.n_floor_bad += nb
        self.n_floor_pass_bad += npb
        lrow.update(quarter=(self.sel.quarter(i) + 1) if self.sel is not None else None, spooled=bool(spooled),
                    spool_size=self.sel.spool_size() if self.sel is not None else None)
        stepslog.StepStats.write(self.log, lrow)
        if deferred and self.sel.last_of_quarter(i):
            self._commit(self.sel.close_quarter(self.sel.quarter(i)))
        del self.rec[:]
        del self.prec[:]
        self.i += 1
        if self.stats is not None:
            self.stats.end_of_lane_work()

    def finish(self):
        if self.save.deferred:
            self._commit(self.sel.finish())
        self.log.close()


STEPS_LOG = 'steps_log.jsonl'
STEPS_LOG_COLUMNS = stepslog.COLUMNS + ('quarter', 'spooled', 'spool_size')   # the shared section-2.1 log + the save choice


def generate_run(s, M, split, root, tight=1e-12, net=None, models=None, max_steps=None, save_spacing=SAVE_SPACING,
                 verbose=True, problem=None, netobj=None, scheme_opts=None, fail_unconverged=False, keep_inrun=False):
    """one (setting, rung) run.  problem: a callable (s, M, max_steps) -> the make_problem tuple, to run a context other
    than the E31 builder (the 16^3 laptop context, the toy problem); netobj: an already-loaded loop net (else `net` is
    loaded from `models`); scheme_opts: extra RHEM3 options over BASE_OPTS (recorded)."""
    loop = not ((net is None and netobj is None) or split.endswith('_loop'))
    split_out = splits3d.folder(split + ('_loop' if loop else ''))      # train | val | test | train_loop | val_loop
    if not splits3d.stores_fields(split):                # T_res (128^3): a-priori metrics only -> scalars + steps_log
        save_spacing = 'none'
    label = splits3d.run_label(s['case'], s['kappa0'], s['N'], M)
    d = os.path.join(root, split_out, s['case'], label)
    if io3d.is_finished(d):
        return d, 'skipped (finished)'
    prob, fields, u0, t0, dt, t_end, rule, info = (problem or make_problem)(s, M, max_steps)
    if netobj is None and net is not None:
        netobj = load_loop_net(net, models)
    return run_problem(d, dict(label=label, split=split_out, group=split, setting=s, rung=M, info=info), prob, fields, u0, t0, dt, t_end,
                       rule, tight=tight, netobj=netobj, save_spacing=save_spacing, scheme_opts=scheme_opts,
                       verbose=verbose, fail_unconverged=fail_unconverged, keep_inrun=keep_inrun)


def run_problem(d, meta0, prob, fields, u0, t0, dt, t_end, rule, tight=1e-12, netobj=None, save_spacing=SAVE_SPACING,
                scheme_opts=None, verbose=True, fail_unconverged=False, keep_inrun=False):
    """the generating run on a given problem: RHEM3 + march3, the records drained into the run folder d"""
    from integrators.scheme import march3, rhem3
    t0w = time.time()
    info = meta0.get('info', {})
    from ml3d import schemeopts
    base, start1d, newton_mode = schemeopts.base_opts()   # ruling (4): the 1-D data lane exactly (rules='1d', ramp1d)
    opts = dict(base, **(scheme_opts or {}))
    if start1d:
        rule = start1d
    # the planned three-step steps after the start: half2 / ramp4 cover 2 intervals, the 1-D ramp1d 3 (three levels)
    nst = int(round((t_end - t0) / dt)) - (3 if rule == 'ramp1d' else 2)
    save = SaveSpec(save_spacing, nst)
    W = io3d.RunWriter(d, store_corr=netobj is not None)
    sel = None                                           # after the writer (RunWriter clears an unfinished run's _spool)
    if save.kind == 'strat':
        from ml3d.v3 import stratsave
        sel = stratsave.StratSelector(save.K, nst, os.path.join(d, '_spool'), Nt=int(round((t_end - t0) / dt)))
    meta = dict(meta0, scheme='rHEM3 (3-D, integrators/scheme/rhem3.py)',
                opts=dict(opts, pass_tight=tight, pass_net=None if netobj is None else netobj.meta.get('name'), start=rule),
                newton_mode=newton_mode,
                fields=fields.describe(), code_hash=code_hash(),
                save=save.describe(),
                record_keys=dict(pass_field=io3d.PASS_FIELD_KEYS, pass_cell=io3d.PASS_CELL_KEYS, step_field=io3d.STEP_FIELD_KEYS))
    if 'not_run' in info:
        W.finalize(dict(meta, status=info['not_run'], wall=time.time() - t0w), finished=True)
        return d, info['not_run']
    rec, prec, trace = [], [], []
    sch = rhem3.RHEM3(prob, fields=fields, pass_net=netobj, record=rec, record_passes=prec, trace=trace, pass_tight=tight,
                      start=rule, **opts)
    stats = stepslog.StepStats(prob, fields, u0, t0, dt)
    lane = _Lane(W, fields, rec, prec, save, fail_unconverged, tight, selector=sel, keep_inrun=keep_inrun, stats=stats)
    global LAST_LANE
    LAST_LANE = lane
    status, err, halv, dt_final, fail_reason = 'error', '', None, float(dt), None
    try:
        res = march3.march(sch, u0, t0, dt, t_end, start=rule, on_start=lane.on_start, on_step=lane.on_step,
                           on_fail=lane.on_fail)
        status = res['status']
        halv = res['halvings']
        dt_final = float(res['dt_final'])
        fail_reason = res.get('fail_reason')             # rules '1d': a sub-step failing after 4 halvings -> 'failed_run'
    except Exception as ex:                               # noqa: BLE001  recorded; the run is not finished
        err = '%s: %s' % (type(ex).__name__, str(ex)[:300])
    lane.finish()
    W.write_trace(trace)
    if hasattr(prob, 'ops'):
        from ml3d import ctxguard
        ctxguard.assert_caches_current(prob.ops)
    ok = status in ('ok', 'ok_halved')
    led = getattr(sch, 'led', None)
    nsub = int(dict(getattr(sch, 'cnt').d).get('n_subfb', 0))
    meta.update(status=status, fail=err, fail_reason=fail_reason, halvings=halv, nsteps=lane.i, nsubfb=nsub,
                rejected_regime=rejected_regime(nsub, lane.i), counters=dict(getattr(sch, 'cnt').d),
                ledger=led.totals_by_key() if led is not None and hasattr(led, 'totals_by_key') else None,
                n_floor_bad=lane.n_floor_bad, n_floor_pass_bad=lane.n_floor_pass_bad,
                counters_1d=schemeopts.counters_1d(dict(getattr(sch, 'cnt').d)),
                n_unconverged_steps=lane.n_unconverged, unconverged=lane.unconverged,
                fail_unconverged=bool(fail_unconverged), n_pass_not_saved=lane.n_pass_dropped,
                save_select=sel.describe() if sel is not None else None, steps_log=STEPS_LOG,
                steps_log_columns=list(STEPS_LOG_COLUMNS),
                loop_net=None if netobj is None else netobj.meta, wall=time.time() - t0w, device=_device_kind(),
                dt=float(dt), t0=float(t0), t_end=float(t_end))
    # the rung the run ACTUALLY ran: a StepFail halves dt (the attempt leaves no records) and the march continues at
    # dt / 2^h; the folder keeps the planned label (resume key), the actual rung and label are recorded here
    if halv:
        dtf = dt_final
        M0 = float(meta0.get('rung') or 0.0)
        meta.update(rung_planned=meta0.get('rung'), rung_actual=M0 * dtf / float(dt), dt_final=float(dtf),
                    run_label_actual=meta0.get('label', '').rsplit('_M', 1)[0] + '_M%g' % (M0 * dtf / float(dt)))
    else:
        meta.update(rung_planned=meta0.get('rung'), rung_actual=meta0.get('rung'), dt_final=float(dt),
                    run_label_actual=meta0.get('label'))
    W.finalize(meta, finished=ok)
    if verbose:
        print('  %s: %d pass / %d step / %d field records, status %s%s (%.0fs)' % (
            meta.get('label'), W.n_pass, W.n_step, W.n_field, status, (' ' + err) if err else '', time.time() - t0w),
            flush=True)
    return d, status


def rejected_regime(nsubfb, nsteps):
    """the 1-D rejected-regime rule (HOI benchmark/protocols.py:76; Agent A's s5_run.rejected_regime, same formula):
    nsubfb > 0.5 max(nsteps, 1), nsteps = the post-start macro steps (a step redone by sub-steps included)"""
    return bool(float(nsubfb or 0) > 0.5 * max(int(nsteps or 0), 1))


def _device_kind():
    try:
        import jax
        return str(jax.devices()[0].device_kind)
    except Exception:                                    # noqa: BLE001
        return None


def factory(name):
    """the problem builder by name: 'e31' (make_problem, ORCD), 'ctx16' / 'toy' (ml3d/laptop.py)"""
    if name in (None, 'e31'):
        return make_problem
    from ml3d import laptop
    return {'ctx16': laptop.ctx16_factory, 'toy': laptop.toy_factory}[name]


def generate(split, root, cases=None, net=None, models=None, tight=1e-12, limit=None, problem='e31', isolate=True,
             timeout_s=None, **kw):
    """every run of a split; isolate=True (default): ONE process per (setting, rung) (`python -B -m ml3d.v3.data one ...`),
    the cache guard ml3d/ctxguard.py is active either way; isolate=False: every run in this process"""
    R = [(s, M, lab) for s, M, lab in splits3d.runs_of(split) if not cases or s['case'] in cases]
    if limit:
        R = R[:int(limit)]
    print('%s%s: %d runs%s' % (split, '_loop (%s)' % net if net else '', len(R), ' (one process each)' if isolate else ''),
          flush=True)
    out = []
    for s, M, lab in R:
        if isolate:
            out.append(_spawn_one(split, root, lab, net, models, tight, problem, timeout_s, **kw))
            continue
        try:
            out.append(generate_run(s, M, split, root, tight, net, models, problem=factory(problem), **kw))
        except NotImplementedError as ex:
            print('  %s: REFUSED: %s' % (lab, ex), flush=True)
            out.append((None, 'refused'))
    return out


_PASS_OPTS = ('max_steps', 'save_spacing')
_SCHEME_FLAGS = {'fallback': '--fallback', 'newton_switch': '--newton-switch', 'L_at': '--L-at'}


def _spawn_one(split, root, lab, net, models, tight, problem, timeout_s=None, fail_unconverged=False, **kw):
    import subprocess
    cmd = [sys.executable, '-B', '-m', 'ml3d.v3.data', 'one', split, '--root', root, '--label', lab, '--tight', repr(tight),
           '--problem', problem or 'e31']
    if net:
        cmd += ['--net', net, '--models', models]
    for k in _PASS_OPTS:
        if kw.get(k) is not None:
            cmd += ['--' + k.replace('_', '-'), str(kw[k])]
    if fail_unconverged:
        cmd.append('--fail-unconverged')
    for k, v in (kw.get('scheme_opts') or {}).items():
        cmd += [_SCHEME_FLAGS[k], ('1' if v else '0') if isinstance(v, bool) else str(v)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    try:
        p = subprocess.run(cmd, cwd=SI, env=env, timeout=timeout_s)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        rc = 'timeout'
    d = None
    for s, M, l2 in splits3d.runs_of(split):
        if l2 == lab:
            so = splits3d.folder(split if not net or split.endswith('_loop') else split + '_loop')
            d = os.path.join(root, so, s['case'], lab)
    print('  %s: process exit %s, finished %s' % (lab, rc, io3d.is_finished(d) if d else None), flush=True)
    return d, rc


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
    if not a or a[0] in ('-h', '--help') or '--help' in a:
        print(__doc__)
        raise SystemExit(0)
    cmd, split = a[0], a[1]

    def opt(k, d, f=str):
        return f(a[a.index(k) + 1]) if k in a else d
    root = opt('--root', os.environ.get('ML3D_DATA'))
    if not root:
        raise SystemExit('--root (or env ML3D_DATA) is required')
    so = {}
    if '--fallback' in a:
        so['fallback'] = opt('--fallback', 'measured')
    if '--newton-switch' in a:
        so['newton_switch'] = opt('--newton-switch', '0') in ('1', 'true', 'True', 'on')
    if '--L-at' in a:
        so['L_at'] = opt('--L-at', 'iterate')
    kw = dict(max_steps=opt('--max-steps', None, int),
              save_spacing=opt('--save-select', opt('--save-spacing', SAVE_SPACING)),
              scheme_opts=so or None, fail_unconverged='--fail-unconverged' in a)
    net, models = opt('--net', None), opt('--models', os.environ.get('ML3D_MODELS'))
    if cmd == 'generate':
        cs = opt('--cases', None)
        generate(split, root, cs.split(',') if cs else None, net=net, models=models, tight=opt('--tight', 1e-12, float),
                 limit=opt('--limit', None, int), problem=opt('--problem', 'e31'), isolate='--inprocess' not in a,
                 timeout_s=opt('--run-timeout', None, float), **kw)
    elif cmd == 'one':                                    # one (setting, rung) in THIS process (spawned by generate)
        lab = opt('--label', None)
        R = [(s, M) for s, M, l2 in splits3d.runs_of(split) if l2 == lab]
        if not R:
            raise SystemExit('one: no run %r in split %s' % (lab, split))
        s, M = R[0]
        try:
            d, st = generate_run(s, M, split, root, opt('--tight', 1e-12, float), net, models,
                                 problem=factory(opt('--problem', 'e31')), **kw)
        except NotImplementedError as ex:
            print('  %s: REFUSED: %s' % (lab, ex), flush=True)
            raise SystemExit(9)
        raise SystemExit(0 if st in ('ok', 'ok_halved', 'skipped (finished)') else 2)
    elif cmd == 'count':
        print(json.dumps(count(split, root)))
    else:
        raise SystemExit('commands: generate | one | count')


if __name__ == '__main__':
    _cli(sys.argv[1:])
