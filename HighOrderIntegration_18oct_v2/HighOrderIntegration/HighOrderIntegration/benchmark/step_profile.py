"""benchmark/step_profile.py -- the per-step cost profiler of the comparator campaign (Sanaa, 20 Oct): a MEASURED estimate
C(M, dt) of the cost of ONE step, for every scheme, at every M and every dt the comparator ladder ran. Self-contained: no other
module is changed; the timers are wrapped on the integrator INSTANCE here.

USAGE (from the bundle root, OMP/MKL/OPENBLAS_NUM_THREADS=1, HOI_RESULTS / HOI_REF_DIR / HOI_GIT_HASH as for the comparators)
  python3 -m HighOrderIntegration.benchmark.step_profile count-plan <plan file>
  python3 -m HighOrderIntegration.benchmark.step_profile run-plan   <plan file> <line k (1-based)> [--mmax M] [--repeats 10] [--warm 8]
  python3 -m HighOrderIntegration.benchmark.step_profile run "<plan line>"            [--mmax M] [--repeats 10] [--warm 8]
  python3 -m HighOrderIntegration.benchmark.step_profile run <group> <setting task|all> ["SCHEMES"] [--mmax M] [...]
  python3 -m HighOrderIntegration.benchmark.step_profile combine <group>
  A plan line is "GROUP|setting-task index|SCHEMES;..." (data/comparators/plans/m256.plan, m512.plan). The setting-task index
  is the one of `benchmark.group run-setting`: an index into group.setting_tasks(GROUP, SCHEMES, MMAX), so it depends on MMAX.
  run-plan infers MMAX from the file name (m256.plan -> 256, any other -> 4096, as scripts/submit_comparators.sh passes it);
  `run` defaults to --mmax 4096 for a plan line. Default SCHEMES = the comparator list (COMP; T7: COMP_T7).
  SANAA5-ML is added to every setting and profiled only when HOI_MODELS holds its nets; otherwise its CSV holds one line
  status 'skipped: nets absent (...)'.

WHAT IS MEASURED (cost = MEASURED only: per-call times x counts, normalised by the measured time of one f; no declared price)
  instrument(s) wraps, after make() and before the warm-up, every counted primitive of integrator s with an EXCLUSIVE-time
  perf_counter timer (a timed call inside another timed call is charged to itself only, never twice):
    f    s._f, s._fs (f_stiff is counted in nf)                       counter nf
    ft   s._ft                                                        counter nft
    J    s._jvp, s._jvps, s._jac (the tangents it evaluates) + the problem's hvp and jvp_stiff, which competitors/sanaa call
         directly with `self.c.nJ += 1` beside the call (exponential.py, sdirk.py, rhem2.py x3, rhem3.py, imex._jac_stiff):
         those are wrapped on the problem instance (restored by uninstall) and count one tangent per call (when not nested)
    L    s._Lv                                                        counter nL
    S    the shifted solves: lin.heat_solve, lin.rational_action, the ops of lin.inv_op / lin.rational_op (their apply; the
         construction = the factorisations, timed as S too), the GMRES preconditioners of lin._precond ('shiftL', 'poly'; the
         construction = the factorisation, timed as S) -- every place the back-end increments nS    counter nS
    SJ   'chordJ' preconditioner applications (counter nSJ, not nS)   lin   lin.lin_solve (counter nlin)
    phi  lin.phi_apply (+ lin.phi_matrices, building the operator)    counter nphi
    NN   s._nn                                                        counter nNN
    feat s._feat minus the core FFT time inside it; fft = the core's t_fft (counters nfft + nrfft)
  For every key the timer records the counter INCREMENT inside its outermost regions: n_timed[key]. coverage() checks that
  n_timed[key] equals the counter's increment over the same window for every key, i.e. that every counted call was timed.
  Untimed: GMRES/Arnoldi bookkeeping of newton_solve / shifted_solve, Newton/Picard vector algebra, the scheme's own
  arithmetic -> t_other = t_step - sum of the timed keys (t_step = perf_counter around the whole step).

PHI ACCOUNTING (gap 2; verified by reading integrators/linear/solvers.py and banded.py at dac63ece, and checked per step here)
  A phi-action (solvers._SIPhi.phi_apply, shared by KrylovRational and Banded) increments nphi by 1 and nkryphi by its Krylov
  vectors. Its shifted solves are CyclicBandedFactor.apply (banded.py) / _DenseShiftFactor.apply called directly in
  _arnoldi_si: they do NOT increment nS, and no L-application inside it increments nL (the docstring of _SIPhi says so and
  tests/test_comparator_lane.py asserts nS_in_phi == 0). So nS and nL hold ONLY the solves / L-applications outside the
  phi-actions, and the prototype's `nS - 5 nphi`, `nL - 5 nphi` would be wrong. Here: phi's internal solves and its factor
  are timed in t_phi only (they are inside the phi region and are not wrapped), the S timer sees only nS-counted solves, so
  us_per_S = t_S / n_timed[S] and t_phi / nphi never share a second. The profiler records nS_in_phi (the nS increment inside
  phi regions; 0 expected) on every line; a non-zero value would mean nested S regions, which exclusive time still keeps apart.

PROTOCOL (one rung)
  for each of REPEATS repeats (replay): make(name, p, backend=Banded) -> instrument -> warm-up advance(u0, h, W h,
  start='ramp') (the comparator start; W = min(warm, Nt - 1), so the state is after the ramp start plus a few constant steps
  and the profiled step never passes T) -> counters and timers before -> s.step(t_W, h) (T7: s.step_est) -> after.
  Replay instead of deepcopy: copy.deepcopy does not copy functions, so the instance wrappers and the back-end's op closures
  (inv_op/rational_op capture `cnt = self.c`) would keep pointing at the ORIGINAL integrator's counters; a replay from u0 is
  deterministic (the counts of the repeats are compared: counts_identical) and costs REPEATS (W + 1) steps.
  Reported: counts per step (mean over repeats), t_* per step in ms (mean and min), us per call of each key (mean and min),
  Cmeas = measured_cost(counts, per-call times) = sum_k n_k tau_k / tau_f over k in f ft J L S SJ lin phi NN feat fft (mean and
  from the min times), Cwall = t_step / tau_f.
  Rungs: the Nt whose row file data/comparators/testing/csv/rows/<group>/<label>__<scheme>.csv exists (the rungs the comparator
  ran); none at all -> the full ladder 4 .. 32768 (status says so). Unstable or rejected-regime rungs (row stable False /
  rejected_regime True) are written as skipped with the row's reason. A failure during the profile is a line with status failed.
  T7 (adaptive, no dt ladder): profiled at its TYPICAL ACCEPTED step: per tolerance, one untimed rerun of advance_adaptive
  records the accepted step sizes; h = their median (h_mean_row = T / nsteps of the row is recorded beside it); warm-up and
  step as above at constant h with W = min(warm, floor(T/h) - 1); the step profiled is step_est (what the adaptive run takes).
OUTPUT
  data/comparators/testing/csv/step_profile/<group>/<physics>__N<M>__<scheme>.csv  (one line per rung / tolerance)
  data/comparators/testing/csv/step_profile/<group>_C_M_dt.csv                       (combine: C(M, dt) per scheme, long form)
"""
import os, sys, csv, math, time, json, socket, hashlib, statistics
import numpy as np

COMP = ('ARK3', 'ARK3-NI', 'ETDRK4', 'EXPRB43', 'ROS3P', 'SDIRK3', 'BDF4', 'SSPRK3', 'rHEM3', 'SANAA5-num')
COMP_T7 = ('ARK3', 'ARK3-NI', 'ROS3P', 'rHEM3', 'SANAA5-num')
ML_ARM = 'SANAA5-ML'
KEYS = ('f', 'ft', 'J', 'L', 'S', 'SJ', 'lin', 'phi', 'NN', 'feat', 'fft')
COUNTER = dict(f='nf', ft='nft', J='nJ', L='nL', S='nS', SJ='nSJ', lin='nlin', phi='nphi', NN='nNN', feat='nfeat')   # fft: nfft + nrfft
COUNT_COLS = ('nf', 'nft', 'nJ', 'nL', 'nS', 'nphi', 'nkryphi', 'nnewton', 'nMAC', 'nfft', 'nrfft', 'nNN', 'nfeat', 'npicard', 'nkry',
              'nlin', 'nSJ', 'nsubfb', 'nswitch', 'nrampsteps')
TIME_KEYS = ('f', 'ft', 'J', 'L', 'S', 'phi', 'NN')          # the columns asked for; SJ, lin, feat, fft are in t_extra_ms
DEFAULT_REPEATS = 10; DEFAULT_WARM = 8

# ------------------------------------------------------------------ timers (importable) ------------------------------------
class Timers:
    """exclusive-time perf_counter timers over the counted primitives of one integrator; n[key] = the counter increment inside
    the outermost regions of that key (the counted calls that were timed), calls[key] = wrapped calls, t[key] = seconds"""
    def __init__(self, counters):
        self.c = counters; self.t = dict.fromkeys(KEYS, 0.0); self.n = dict.fromkeys(KEYS, 0); self.calls = dict.fromkeys(KEYS, 0)
        self._stack = []; self.nS_in_phi = 0; self._undo = []
    def wrap(self, fn, key, counter=None, per_call=0, phi=False):
        T = self; pc = time.perf_counter
        def timed(*a, **k):
            c = T.c; outer = any(e[0] == key for e in T._stack)
            c0 = getattr(c, counter) if (counter and not outer) else None
            s0 = c.nS if phi else 0; f0 = c.t_fft if key == 'feat' else 0.0
            T._stack.append([key, 0.0]); t0 = pc()
            try: return fn(*a, **k)
            finally:
                dt = pc() - t0; child = T._stack.pop()[1]; own = dt - child
                if key == 'feat':                                  # the core times the FFTs inside a feature build: 'fft', not 'feat'
                    d = c.t_fft - f0; own -= d; T.t['fft'] += d
                T.t[key] += own; T.calls[key] += 1
                if T._stack: T._stack[-1][1] += dt
                if c0 is not None: T.n[key] += getattr(c, counter) - c0
                elif per_call and not outer: T.n[key] += per_call
                if phi: T.nS_in_phi += c.nS - s0
        timed.__wrapped__ = fn
        return timed
    def snapshot(self):
        """(t, n) copies plus the fft count from the core counters (the FFTs are counted by the core, timed by it)"""
        n = dict(self.n); n['fft'] = int(self.c.nfft) + int(self.c.nrfft)
        return dict(self.t), n, self.nS_in_phi
    def uninstall(self):
        for obj, name, had, old in reversed(self._undo):
            if had: setattr(obj, name, old)
            else:
                try: delattr(obj, name)
                except AttributeError: pass
        self._undo = []

class _TimedOp:
    """an op returned by inv_op / rational_op with apply timed as a solve; every other attribute delegated"""
    def __init__(self, op, apply): self._op = op; self.apply = apply
    def __getattr__(self, k): return getattr(self._op, k)

def _set(T, obj, name, value):
    T._undo.append((obj, name, name in vars(obj), vars(obj).get(name))); setattr(obj, name, value)

def instrument(s):
    """wrap every counted primitive of integrator s (instance attributes only; the problem's hvp / jvp_stiff on the problem
    instance, undone by T.uninstall()) with exclusive-time timers; returns the Timers. Call it after make(), before advancing.
    Nothing a scheme computes or counts changes (only perf_counter calls are added)."""
    T = Timers(s.c); W = T.wrap
    for name, key in (('_f', 'f'), ('_fs', 'f'), ('_ft', 'ft'), ('_jvp', 'J'), ('_jvps', 'J'), ('_jac', 'J'), ('_Lv', 'L'),
                      ('_nn', 'NN'), ('_feat', 'feat')):
        if hasattr(s, name): _set(T, s, name, W(getattr(s, name), key, COUNTER[key]))
    p = s.p
    for name in ('hvp', 'jvp_stiff'):                     # called directly by the schemes beside `self.c.nJ += 1`: one tangent per call
        if hasattr(p, name): _set(T, p, name, W(getattr(p, name), 'J', per_call=1))
    lin = s.lin
    for name in ('heat_solve', 'rational_action'):
        if hasattr(lin, name): _set(T, lin, name, W(getattr(lin, name), 'S', 'nS'))
    if hasattr(lin, 'lin_solve'): _set(T, lin, 'lin_solve', W(lin.lin_solve, 'lin', 'nlin'))
    for name in ('inv_op', 'rational_op'):
        if hasattr(lin, name):
            orig = getattr(lin, name)
            def make(*a, _orig=orig, **k):
                op = _orig(*a, **k); return _TimedOp(op, W(op.apply, 'S', 'nS'))
            _set(T, lin, name, W(make, 'S', 'nS'))
    if hasattr(lin, '_precond'):
        from scipy.sparse.linalg import LinearOperator
        orig_pc = lin._precond
        def precond(spec, n, _orig=orig_pc):
            key, cnt = ('SJ', 'nSJ') if (spec is not None and spec[0] == 'chordJ') else ('S', 'nS')
            M = W(_orig, key, cnt)(spec, n)
            if M is None: return None
            return LinearOperator(M.shape, matvec=W(M.matvec, key, cnt), dtype=M.dtype)
        _set(T, lin, '_precond', precond)
    if hasattr(lin, 'phi_apply'): _set(T, lin, 'phi_apply', W(lin.phi_apply, 'phi', 'nphi', phi=True))
    if hasattr(lin, 'phi_matrices'): _set(T, lin, 'phi_matrices', W(lin.phi_matrices, 'phi', 'nphi', phi=True))
    return T

def counter_values(c):
    from ..integrators.base import Counters
    return {k: getattr(c, k) for k in Counters.FIELDS}

def coverage(n_timed_delta, count_delta):
    """[(key, timed, counted)] of every key whose timed count differs from the counter increment (empty = every counted call timed)"""
    bad = []
    for k in KEYS:
        want = (count_delta.get('nfft', 0) + count_delta.get('nrfft', 0)) if k == 'fft' else count_delta.get(COUNTER[k], 0)
        if int(n_timed_delta.get(k, 0)) != int(want): bad.append((k, int(n_timed_delta.get(k, 0)), int(want)))
    return bad

def per_call(times, counts):
    """seconds per counted call of each key (nan when the key made no counted call)"""
    out = {}
    for k in KEYS:
        n = (counts.get('nfft', 0) + counts.get('nrfft', 0)) if k == 'fft' else counts.get(COUNTER[k], 0)
        out[k] = times[k] / n if n else math.nan
    return out

def measured_cost(counts, times):
    """MEASURED cost in f-units: sum_k counts_k * times_k / times['f'] over the keys of KEYS, with counts = counter values (nf, nJ,
    nL, nS, nSJ, nlin, nphi, nNN, nfeat, nfft + nrfft, nft; any run length: one step, or a full-T simulation) and times =
    seconds per call of each key (per_call of a profile). A key with no count adds 0; a key with counts but no measured
    per-call time makes the cost nan (never a default)."""
    tf = times.get('f', math.nan)
    if not (tf and math.isfinite(tf) and tf > 0): return math.nan
    tot = 0.0
    for k in KEYS:
        n = (counts.get('nfft', 0) + counts.get('nrfft', 0)) if k == 'fft' else counts.get(COUNTER[k], 0)
        if not n: continue
        tk = times.get(k, math.nan)
        if not math.isfinite(tk): return math.nan
        tot += n * tk
    return tot / tf

# ------------------------------------------------------------------ one profiled step --------------------------------------
def _thread_vars():
    return {v: os.environ.get(v, '') for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}

def _make(name, eq):
    from ..integrators.registry import REGISTRY
    from ..integrators.linear.banded import Banded
    return REGISTRY[name](eq, backend=Banded)

def _needs_ref(s):
    from ..integrators.base import Integrator
    return s.nhist > 0 and type(s).practical_start is Integrator.practical_start      # exact history from the reference

def profile_once(name, eq, h, W, adaptive=False):
    """one replay: make -> instrument -> warm-up (ramp start + constant steps, W steps of h) -> one step; returns a dict"""
    s = _make(name, eq); T = instrument(s)
    try:
        c0 = counter_values(s.c); tt0, nn0, _ = T.snapshot()
        u = s.advance(eq.u0(), h, W * h, start='ramp')
        if u is None or not np.all(np.isfinite(u)): raise FloatingPointError('non-finite state during the warm-up')
        t = s.hist[-1][0]
        if t + h > eq.T * (1 + 1e-12): raise ValueError(f'warm-up ends at t = {t:.6g}: one more step passes T = {eq.T:g}')
        cw = counter_values(s.c); tw, nw, sw = T.snapshot()
        warm_bad = coverage({k: nw[k] - nn0[k] for k in KEYS}, {k: cw[k] - c0[k] for k in cw})
        tic = time.perf_counter()
        out = s.step_est(t, h)[0] if adaptive else s.step(t, h)
        t_step = time.perf_counter() - tic
        if out is None or not np.all(np.isfinite(out)): raise FloatingPointError('non-finite state in the profiled step')
        c1 = counter_values(s.c); t1, n1, s1 = T.snapshot()
        dc = {k: c1[k] - cw[k] for k in c1 if isinstance(c1[k], (int, float))}
        dt_ = {k: t1[k] - tw[k] for k in KEYS}; dn = {k: n1[k] - nw[k] for k in KEYS}
        return dict(counts=dc, times=dt_, n_timed=dn, t_step=t_step, bad=coverage(dn, dc) + [('warm:' + k, a, b) for k, a, b in warm_bad],
                    nS_in_phi=s1 - sw, t_state=t, u=out)
    finally: T.uninstall()

def profile_rung(name, eq, h, warm, repeats, adaptive=False, nt=None):
    """REPEATS replays at step h; the per-step means / mins and the measured costs (one CSV line without provenance)"""
    nsteps = int(nt) if nt else int(math.floor(eq.T / h + 1e-9))
    W = max(1, min(int(warm), nsteps - 1))
    reps = [profile_once(name, eq, h, W, adaptive) for _ in range(int(repeats))]
    cnt_keys = reps[0]['counts'].keys()
    identical = all(r['counts'] == reps[0]['counts'] for r in reps) and all(np.array_equal(r['u'], reps[0]['u']) for r in reps)
    cm = {k: statistics.fmean(float(r['counts'][k]) for r in reps) for k in cnt_keys}
    tmean = {k: statistics.fmean(r['times'][k] for r in reps) for k in KEYS}; tmin = {k: min(r['times'][k] for r in reps) for k in KEYS}
    step_mean = statistics.fmean(r['t_step'] for r in reps); step_min = min(r['t_step'] for r in reps)
    pc_mean = per_call(tmean, cm); pc_min = per_call(tmin, cm)
    row = dict(warm=W, t_state=reps[0]['t_state'])
    for k in COUNT_COLS: row[k] = cm.get(k, 0.0)
    for k in TIME_KEYS: row[f't_{k}_ms'] = 1e3 * tmean[k]; row[f't_{k}_min_ms'] = 1e3 * tmin[k]
    row['t_extra_ms'] = json.dumps({k: 1e3 * tmean[k] for k in ('SJ', 'lin', 'feat', 'fft')})
    row['t_step_ms'] = 1e3 * step_mean; row['t_step_min_ms'] = 1e3 * step_min
    row['t_other_ms'] = 1e3 * (step_mean - sum(tmean.values()))
    for k in ('f', 'ft', 'J', 'L', 'S', 'phi', 'NN'):
        row[f'us_per_{k}'] = 1e6 * pc_mean[k]; row[f'us_per_{k}_min'] = 1e6 * pc_min[k]
    row['Cmeas'] = measured_cost(cm, pc_mean); row['Cmeas_min'] = measured_cost(cm, pc_min)
    row['Cwall'] = step_mean / pc_mean['f'] if math.isfinite(pc_mean['f']) and pc_mean['f'] > 0 else math.nan
    row['Cwall_min'] = step_min / pc_min['f'] if math.isfinite(pc_min['f']) and pc_min['f'] > 0 else math.nan
    bad = sorted({b for r in reps for b in r['bad']})
    row['timer_coverage'] = 'ok' if not bad else 'MISMATCH ' + '; '.join(f'{k}: timed {a} counted {b}' for k, a, b in bad)
    row['nS_in_phi'] = statistics.fmean(r['nS_in_phi'] for r in reps)
    row['counts_identical'] = bool(identical)
    return row

# ------------------------------------------------------------------ rungs from the comparator rows -------------------------
def _read_row(path):
    with open(path, newline='') as fh: return next(csv.DictReader(fh))

def ladder_rungs(group, eq, scheme):
    """[(Nt, row or None)]: the rungs whose comparator row exists, else the full campaign ladder (rows missing)"""
    from .. import paths
    from ..io.naming import run_label
    from .group import campaign_ladder
    out = []
    for Nt in campaign_ladder():
        p = os.path.join(paths.rows_dir(group), f'{run_label(eq, Nt=Nt)}__{scheme}.csv')
        if os.path.exists(p): out.append((Nt, _read_row(p)))
    return (out, 'rows') if out else ([(Nt, None) for Nt in campaign_ladder()], 'rows missing: full ladder')

def accepted_steps(name, eq, tol):
    """the accepted step sizes of one (untimed) adaptive run at tol (protocols.run_adaptive's call)"""
    s = _make(name, eq); log = []
    orig = s.step_est
    def step_est(t, h):
        log.append((h, s.c.nsteps)); return orig(t, h)
    s.step_est = step_est
    u = s.advance_adaptive(eq.u0(), eq.T, tol)
    if u is None: raise RuntimeError('adaptive rerun failed')
    nfin = s.c.nsteps; acc = []
    for i, (h, n0) in enumerate(log):
        n1 = log[i + 1][1] if i + 1 < len(log) else nfin
        if n1 > n0: acc.append(h)
    return acc

def _unusable(row):
    if row is None: return ''
    st = row.get('stable') == 'True'; rj = row.get('rejected_regime') == 'True'
    if st and not rj: return ''
    return row.get('reason') or ('rejected regime' if rj else 'unstable')

# ------------------------------------------------------------------ a (group, setting, scheme) file -----------------------
_SHA = None
def _self_sha():
    global _SHA
    if _SHA is None:
        with open(os.path.abspath(__file__), 'rb') as fh: _SHA = hashlib.sha256(fh.read()).hexdigest()[:12]
    return _SHA

def _prov(repeats, warm_req):
    from . import instrument as ins
    tv = _thread_vars()
    return dict(node=socket.gethostname(), cpu_model=ins.cpu_model(), commit=ins.git_hash(), profiler_sha=_self_sha(),
                threads='/'.join(tv[v] or '-' for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
                repeats=int(repeats), warm_requested=int(warm_req))

def _write_csv(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = []
    for l in lines:
        for k in l:
            if k not in keys: keys.append(k)
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=''); w.writeheader()
        for l in lines: w.writerow(l)
    os.replace(tmp, path)

def out_path(group, eq, scheme):
    from .. import paths
    from ..io.naming import physics_label
    return os.path.join(paths.results_dir('testing', 'csv', 'step_profile', group), f"{physics_label(eq)}__N{int(getattr(eq, 'M', eq.n))}__{scheme}.csv")

def profile_scheme(group, eq, lad, scheme, repeats=DEFAULT_REPEATS, warm=DEFAULT_WARM, ref_state=None, verbose=True):
    """every rung (tolerance on T7) of one (setting, scheme) -> one CSV; returns its path"""
    from ..io.naming import physics_label
    M = int(getattr(eq, 'M', eq.n)); base = dict(group=group, physics=physics_label(eq), M=M, n=eq.n, T=eq.T, scheme=scheme)
    prov = _prov(repeats, warm); lines = []
    try: probe = _make(scheme, eq)
    except (FileNotFoundError, OSError) as e:
        lines.append(dict(base, Nt='', dt='', status=f'skipped: nets absent ({type(e).__name__}: {str(e)[:160]})', **prov))
        p = out_path(group, eq, scheme); _write_csv(p, lines)
        if verbose: print(f'  {scheme:12s} skipped (nets absent) -> {os.path.basename(p)}', flush=True)
        return p
    if _needs_ref(probe) and ref_state is not None and not ref_state.get('done'):
        from . import refcache
        refcache.prepare(eq); ref_state['done'] = True
    adaptive = bool(lad) and lad[0] == 'tol'
    if adaptive:
        from ..io.naming import run_label
        from .. import paths
        items = []
        for tol in lad[1:]:
            rp = os.path.join(paths.rows_dir(group), f'{run_label(eq, tol=tol)}__{scheme}.csv')
            items.append((tol, _read_row(rp) if os.path.exists(rp) else None))
        src = 'rows' if any(r is not None for _, r in items) else 'rows missing: all tolerances'
    else:
        items, src = ladder_rungs(group, eq, scheme)
    for key, row in items:
        line = dict(base); line.update(prov)
        if adaptive:
            line.update(tol=key, Nt='', source=src)
            ns = int(float(row['nsteps'])) if (row is not None and row.get('nsteps') not in (None, '', '0')) else 0
            line['h_mean_row'] = eq.T / ns if ns else math.nan
        else:
            line.update(Nt=key, dt=eq.T / key, source=src)
        why = _unusable(row)
        if why:
            line['status'] = f'skipped: unstable rung ({why})'; lines.append(line)
            if verbose: print(f'  {scheme:12s} {"tol" if adaptive else "Nt"}={key} skipped: {why[:80]}', flush=True)
            continue
        try:
            if adaptive:
                acc = accepted_steps(scheme, eq, key)
                if not acc: raise RuntimeError('no accepted step in the adaptive rerun')
                h = float(np.median(acc)); line.update(h=h, dt=h, n_accepted=len(acc), h_min_acc=min(acc), h_max_acc=max(acc))
                r = profile_rung(scheme, eq, h, warm, repeats, adaptive=True)
            else:
                h = eq.T / key; r = profile_rung(scheme, eq, h, warm, repeats, nt=key)
            line.update(r); line['status'] = 'ok' if r['timer_coverage'] == 'ok' and r['counts_identical'] else 'ok (see timer_coverage / counts_identical)'
        except Exception as e:
            line['status'] = f'failed: {type(e).__name__}: {str(e)[:160]}'
        lines.append(line)
        if verbose:
            print(f"  {scheme:12s} {'tol' if adaptive else 'Nt'}={key} Cmeas={line.get('Cmeas', float('nan')):.4g} "
                  f"t_step={line.get('t_step_ms', float('nan')):.3g} ms {line['status']}", flush=True)
    p = out_path(group, eq, scheme); _write_csv(p, lines)
    if verbose: print(f'  {scheme:12s} -> {p}', flush=True)
    return p

def profile_setting_task(group, k, schemes=None, mmax=None, repeats=DEFAULT_REPEATS, warm=DEFAULT_WARM, with_ml=True):
    """setting task k of benchmark.group.setting_tasks(group, schemes, mmax) -> one CSV per scheme (+ SANAA5-ML when present)"""
    from . import group as G
    from ..ml.training import splits
    schemes = list(schemes or (COMP_T7 if group == 'T7' else COMP))
    S = G.setting_tasks(group, schemes, mmax)
    if not 0 <= k < len(S): raise SystemExit(f'setting task {k} out of range: {group} has {len(S)} with these schemes (mmax {mmax})')
    i, (fam, kw, lad), ss = S[k]
    if with_ml and ML_ARM not in ss: ss = list(ss) + [ML_ARM]
    eq = splits.make_equation(fam, kw); print(f'step_profile {group} task {k}: setting {i} {fam} {kw} schemes [{" ".join(ss)}]', flush=True)
    ref_state = {}; paths_out = []
    for s in ss: paths_out.append(profile_scheme(group, eq, lad, s, repeats, warm, ref_state))
    return paths_out

def run_plan_line(line, mmax, **kw):
    out = []
    for e in [x for x in line.strip().split(';') if x.strip()]:
        g, i, sch = e.split('|'); out += profile_setting_task(g.strip(), int(i), sch.split(), mmax, **kw)
    return out

# ------------------------------------------------------------------ combine -------------------------------------------------
COMBINED = ('group', 'physics', 'M', 'n', 'T', 'scheme', 'Nt', 'tol', 'dt', 'Cmeas', 'Cmeas_min', 'Cwall', 'us_per_f', 'us_per_f_min',
            't_step_ms', 't_step_min_ms', 'nf', 'nJ', 'nL', 'nS', 'nphi', 'status', 'timer_coverage', 'node', 'cpu_model', 'commit')
def combine(group):
    from .. import paths
    d = paths.results_dir('testing', 'csv', 'step_profile', group); rows = []
    for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not fn.endswith('.csv'): continue
        with open(os.path.join(d, fn), newline='') as fh:
            for r in csv.DictReader(fh): rows.append({k: r.get(k, '') for k in COMBINED})
    out = os.path.join(paths.results_dir('testing', 'csv', 'step_profile'), f'{group}_C_M_dt.csv')
    _write_csv(out, rows or [dict.fromkeys(COMBINED, '')]); print(f'{len(rows)} lines -> {out}'); return out

# ------------------------------------------------------------------ CLI -----------------------------------------------------
def _opt(argv, name, default, cast):
    if name in argv:
        j = argv.index(name); v = argv[j + 1]; del argv[j:j + 2]; return cast(v)
    return default

def main(argv):
    argv = list(argv)
    if not argv: raise SystemExit(__doc__)
    reps = _opt(argv, '--repeats', DEFAULT_REPEATS, int); warm = _opt(argv, '--warm', DEFAULT_WARM, int)
    mmax = _opt(argv, '--mmax', None, lambda v: None if v in ('all', '') else int(v)); no_ml = '--no-ml' in argv
    if no_ml: argv.remove('--no-ml')
    any_threads = '--any-threads' in argv
    if any_threads: argv.remove('--any-threads')
    cmd = argv[0]
    if cmd == 'combine': combine(argv[1]); return
    if cmd == 'count-plan':
        with open(argv[1]) as fh: print(sum(1 for l in fh if l.strip())); return
    if cmd not in ('run', 'run-plan'): raise SystemExit(__doc__)
    tv = _thread_vars()
    if not any_threads and any(v != '1' for v in tv.values()):
        raise SystemExit(f'threads must be 1 as in the timed runs: {tv} (export OMP/MKL/OPENBLAS_NUM_THREADS=1, or --any-threads)')
    kw = dict(repeats=reps, warm=warm, with_ml=not no_ml)
    if cmd == 'run-plan':
        plan, k = argv[1], int(argv[2])
        with open(plan) as fh: lines = [l.rstrip('\r\n') for l in fh]
        if not 1 <= k <= len(lines): raise SystemExit(f'{plan} has no line {k}')
        if mmax is None: mmax = 256 if os.path.basename(plan).startswith('m256') else 4096
        run_plan_line(lines[k - 1], mmax, **kw); return
    if '|' in argv[1]: run_plan_line(argv[1], 4096 if mmax is None else mmax, **kw); return
    group, idx = argv[1], argv[2]; schemes = argv[3].split() if len(argv) > 3 else None
    from . import group as G
    if idx == 'all':
        n = len(G.setting_tasks(group, list(schemes or (COMP_T7 if group == 'T7' else COMP)), mmax))
        for k in range(n): profile_setting_task(group, k, schemes, mmax, **kw)
    else: profile_setting_task(group, int(idx), schemes, mmax, **kw)

if __name__ == '__main__': main(sys.argv[1:])
