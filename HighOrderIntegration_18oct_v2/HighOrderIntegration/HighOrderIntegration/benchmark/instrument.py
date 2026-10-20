"""benchmark/instrument.py — measurement around one benchmark run (comparator-lane spec, Sanaa 19 Oct night, §0 / §2 / §3).
Nothing here changes what a scheme computes or counts: the counted primitives are wrapped on the INSTANCE, after the
registry built it, by perf_counter timers (exclusive time: a primitive called inside another is charged to itself only).

  timers      the core (R13, v5 merge) already times f, the phi-actions and the network (row fields t_f, t_phi, t_NN and the
              priced w_phi, w_NN). This module adds t_ft, t_J (jvp, jvp_stiff, the Jacobian), t_L (L-applications) and t_S
              (shifted / heat / Newton / rational solves, their factorisations and the ops returned by inv_op / rational_op),
              in exclusive time (f, phi and network calls inside a solve are timed apart and not charged to it), + calls_*;
  weights     measured prices in f-units from the same run, t_f1 = t_f / nf (the core's f timer): w_J = (t_J / nJ) / t_f1,
              w_L = (t_L / nL) / t_f1, r_heat = (t_S / nS_out) / t_f1 (nS_out = shifted solves outside the phi-actions),
              w_ft_meas = (t_ft / nft) / t_f1. NaN when the primitive is not used (count 0): unmeasurable, never a default.
              Record only: the priced currencies are cost.PRICES (costm uses the core's measured w_phi, w_NN);
  overhead    timer_overhead_s (one wrapped call, measured in-process) and timer_overhead_frac = calls x overhead / wall;
  wall        advance() wall (c.wall), the start-up wall wall_start (advance entry -> the end of the start, where
              Integrator.advance snapshots start_counts) and wall_per_step = (wall - wall_start) / nsteps;
  provenance  git_hash (HOI_GIT_HASH, else DEPLOYED_COMMIT.txt, else git), node, slurm ids, thread settings, the net manifest
              hash (sha256 of every weights file the scheme loaded), seed (no stochastic element: 0);
  check_row   the §0 row checklist; raises RowCheckError listing every failed item."""
import os, time, socket, hashlib, json, subprocess, math, numpy as np

KEYS = ('f', 'ft', 'J', 'L', 'S', 'phi', 'NN')
THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
PHI_SCHEMES = ('ETDRK4', 'EXPRB43')
ARMS = ('SANAA5-num', 'SANAA5-mlPred', 'SANAA5-mlEst', 'SANAA5-ML', 'SANAA5-ML-only')   # R17: the five SANAA arms

class RowCheckError(RuntimeError):
    pass

class Timers:
    """exclusive-time perf_counter timers; wrap(fn, key) returns the timed function"""
    def __init__(self):
        self.t = dict.fromkeys(KEYS, 0.0); self.calls = dict.fromkeys(KEYS, 0); self._stack = []; self.nS_in_phi = 0
    def wrap(self, fn, key):
        T = self; pc = time.perf_counter
        def timed(*a, **k):
            T._stack.append(0.0); t0 = pc()
            try: return fn(*a, **k)
            finally:
                dt = pc() - t0; child = T._stack.pop(); T.t[key] += dt - child; T.calls[key] += 1
                if T._stack: T._stack[-1] += dt
        timed.__wrapped__ = fn
        return timed

class _TimedOp:
    """the object inv_op / rational_op returned, with apply timed as a solve; every other attribute delegated"""
    def __init__(self, op, apply): self._op = op; self.apply = apply
    def __getattr__(self, k): return getattr(self._op, k)

def install(s, T):
    """wrap the counted primitives of integrator s (instance attributes only) with the timers T; returns s"""
    for name, key in (('_f', 'f'), ('_fs', 'f'), ('_ft', 'ft'), ('_jvp', 'J'), ('_jvps', 'J'), ('_jac', 'J'), ('_Lv', 'L')):
        if hasattr(s, name): setattr(s, name, T.wrap(getattr(s, name), key))
    lin = s.lin
    for name in ('heat_solve', 'lin_solve', 'newton_solve', 'shifted_solve', 'rational_action'):
        if hasattr(lin, name): setattr(lin, name, T.wrap(getattr(lin, name), 'S'))
    for name in ('inv_op', 'rational_op'):
        if hasattr(lin, name):
            orig = getattr(lin, name)
            def make(*a, _orig=orig, **k):
                op = _orig(*a, **k); return _TimedOp(op, T.wrap(op.apply, 'S'))
            setattr(lin, name, T.wrap(make, 'S'))
    if hasattr(lin, 'phi_apply'):
        orig_phi = lin.phi_apply; c = s.c
        def phi(*a, **k):
            n0 = c.nS
            try: return orig_phi(*a, **k)
            finally: T.nS_in_phi += c.nS - n0
        lin.phi_apply = T.wrap(phi, 'phi')
    if hasattr(lin, 'phi_matrices'): lin.phi_matrices = T.wrap(lin.phi_matrices, 'phi')
    for attr in ('_ml_pred', '_ml_est'):
        if hasattr(s, attr):
            net = getattr(s, attr)[0]; net.forward = T.wrap(net.forward, 'NN')
    return s

def hook_wall(s, snapshot_times=None):
    """advance entry time, the end-of-start time (start_counts assignment), the final state and optional snapshots"""
    C = type(s.c)
    class _C(C):
        def __setattr__(self, k, v):
            if k == 'start_counts': object.__setattr__(self, '_t_start_end', time.perf_counter())
            C.__setattr__(self, k, v)
    s.c.__class__ = _C
    orig_adv = s.advance
    def advance(*a, **k):
        s._t_adv0 = time.perf_counter(); u = orig_adv(*a, **k); s._u_final = u; return u
    s.advance = advance
    if hasattr(s, 'advance_adaptive'):            # adaptive rows (T7): the same entry time and final state (20 Oct: the state .npz was empty)
        orig_ada = s.advance_adaptive
        def advance_adaptive(*a, **k):
            s._t_adv0 = time.perf_counter(); u = orig_ada(*a, **k); s._u_final = u; return u
        s.advance_adaptive = advance_adaptive
    if snapshot_times is not None:
        s._snaps = {}; tt = np.asarray(snapshot_times, float); orig_step = s.step
        def step(t, h):
            u = orig_step(t, h); te = t + h; k = int(np.argmin(np.abs(tt - te)))
            if abs(tt[k] - te) <= 1e-9 * max(1.0, abs(tt[-1])) and u is not None and np.all(np.isfinite(u)): s._snaps[float(tt[k])] = np.array(u, copy=True)
            return u
        s.step = step
    return s

_OVERHEAD = None
def timer_overhead(n=20000):
    """seconds added by one wrapped call (wrapped no-op minus plain no-op), measured once per process"""
    global _OVERHEAD
    if _OVERHEAD is None:
        f = lambda: None; g = Timers().wrap(f, 'f'); pc = time.perf_counter
        t0 = pc()
        for _ in range(n): f()
        t1 = pc()
        for _ in range(n): g()
        t2 = pc(); _OVERHEAD = max(((t2 - t1) - (t1 - t0)) / n, 0.0)
    return _OVERHEAD

def _div(a, b): return float(a) / float(b) if (b and np.isfinite(b) and b > 0) else math.nan

def timing_fields(s, T, row):
    """t_*, calls_*, the measured weights, the timer overhead and the wall split of one run"""
    OWN = ('ft', 'J', 'L', 'S')
    out = {f't_{k}': float(T.t[k]) for k in OWN}; out.update({f'calls_{k}': int(T.calls[k]) for k in KEYS})
    tf1 = _div(row.get('t_f', 0.0), row.get('nf', 0)); c = s.c
    nS_out = int(c.nS) - int(T.nS_in_phi); out['nS_in_phi'] = int(T.nS_in_phi); out['nS_out'] = nS_out
    out['w_J'] = _div(_div(T.t['J'], c.nJ), tf1); out['w_L'] = _div(_div(T.t['L'], c.nL), tf1); out['r_heat'] = _div(_div(T.t['S'], nS_out), tf1)
    out['w_ft_meas'] = _div(_div(T.t['ft'], c.nft), tf1); out['t_f1'] = tf1
    oh = timer_overhead(); ncalls = sum(T.calls.values()); wall = float(row.get('wall', c.wall) or 0.0)
    out['timer_overhead_s'] = oh; out['timer_overhead_frac'] = _div(ncalls * oh, wall)
    t0, t1 = getattr(s, '_t_adv0', None), getattr(c, '_t_start_end', None)
    out['wall_start'] = float(t1 - t0) if (t0 is not None and t1 is not None) else math.nan
    ns = int(c.nsteps); out['wall_per_step'] = _div(wall - out['wall_start'], ns) if np.isfinite(out['wall_start']) else math.nan
    return out

# ---------------- provenance ----------------
_GIT = None
def git_hash():
    global _GIT
    if _GIT is not None: return _GIT
    h = os.environ.get('HOI_GIT_HASH', '').strip()
    if not h:
        from .. import paths
        d = paths.PKG_ROOT
        for _ in range(4):
            p = os.path.join(d, 'DEPLOYED_COMMIT.txt')
            if os.path.exists(p):
                with open(p) as fh: first = fh.readline().split()
                h = first[0] if first else ''
                break
            d = os.path.dirname(d)
    if not h:
        try: h = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception: h = ''
    _GIT = h or 'unknown'; return _GIT

_CPU = None
def cpu_model():
    """the CPU model of this node (/proc/cpuinfo 'model name', else platform.processor()): wall times on mixed partitions
    (mit_normal + mit_preemptable, Sanaa 20 Oct) must be attributable per node and per CPU"""
    global _CPU
    if _CPU is None:
        m = ''
        try:
            with open('/proc/cpuinfo') as fh:
                for line in fh:
                    if line.lower().startswith('model name'): m = line.split(':', 1)[1].strip(); break
        except OSError: pass
        if not m:
            import platform; m = platform.processor() or platform.machine()
        _CPU = m or 'unknown'
    return _CPU

def env_fields():
    d = dict(git_hash=git_hash(), node=socket.gethostname(), slurm_job=os.environ.get('SLURM_JOB_ID', ''),
             slurm_task=os.environ.get('SLURM_ARRAY_JOB_ID', '') + ('_' + os.environ['SLURM_ARRAY_TASK_ID'] if 'SLURM_ARRAY_TASK_ID' in os.environ else ''), seed=0,
             net_map=os.environ.get('HOI_NET_MAP', ''), cpu_model=cpu_model())
    for v in THREAD_VARS: d['threads_' + v.split('_')[0].lower()] = os.environ.get(v, '')
    return d

def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def manifest_hash(paths_loaded):
    """sha256 over (basename of the model folder, sha256 of its weights) of every file the scheme loaded; 'none' without nets"""
    if not paths_loaded: return 'none'
    items = sorted((os.path.basename(os.path.dirname(p)), _sha(p)) for p in set(paths_loaded))
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()

# ---------------- the §0 row checklist ----------------
def check_row(row, expect_backend=None, expect_git=None, raise_on_fail=True):
    """the comparator-lane row checklist; returns the list of failed items (raises RowCheckError when any and raise_on_fail)"""
    bad = []; g = lambda k: row.get(k)
    exp_be = expect_backend or os.environ.get('HOI_EXPECT_BACKEND', 'banded')
    if g('backend') != exp_be: bad.append(f"backend {g('backend')!r} != {exp_be!r}")
    sch = g('scheme'); kry = g('nkryphi')
    if kry is None: bad.append('nkryphi missing')
    elif sch in PHI_SCHEMES and int(g('nsteps') or 0) > 0 and not kry > 0: bad.append(f'{sch}: nkryphi = {kry}, expected > 0')
    elif sch not in PHI_SCHEMES and kry != 0: bad.append(f'{sch}: nkryphi = {kry}, expected 0')
    if sch == 'EXPRB43' and int(g('nsteps') or 0) > 0 and g('nJ_per_step_expected') is not None:
        if not math.isclose(float(g('nJ_per_step')), float(g('nJ_per_step_expected'))):
            bad.append(f"EXPRB43 nJ per step {g('nJ_per_step')} != {g('nJ_per_step_expected')} (comb period / n)")
    used = dict(f=g('nf'), ft=g('nft'), J=g('nJ'), L=g('nL'), S=g('nS_out'), phi=g('nphi'), NN=g('nNN'))
    for k in KEYS:
        if f't_{k}' not in row: bad.append(f't_{k} missing'); continue
        if (used[k] or 0) > 0 and not float(row[f't_{k}']) > 0: bad.append(f't_{k} = 0 although the primitive is used ({used[k]})')
    for w, k in (('w_J', 'J'), ('w_L', 'L'), ('r_heat', 'S'), ('w_phi', 'phi'), ('w_NN', 'NN')):
        if w not in row: bad.append(f'{w} missing')
        elif (used[k] or 0) > 0 and not np.isfinite(float(row[w])): bad.append(f'{w} not finite although {k} is used')
    eg = expect_git or os.environ.get('HOI_EXPECT_GIT', '').strip()
    if g('git_hash') in (None, '', 'unknown'): bad.append('git hash unknown')
    elif eg and not str(g('git_hash')).startswith(eg[:8]): bad.append(f"git hash {g('git_hash')} != expected {eg}")
    for v in THREAD_VARS:
        key = 'threads_' + v.split('_')[0].lower()
        if str(g(key)) != '1': bad.append(f'{v} = {g(key)!r}, expected 1')
    for k in ('ref_kind', 'ref_path', 'ref_solver', 'ref_rtol', 'ref_floor', 'ref_hash', 'net_manifest', 'node', 'cpu_model', 'seed', 'q_loc', 'stable', 'reason', 'rejected_regime'):
        if k not in row: bad.append(f'{k} missing')
    if str(sch).startswith(('SANAA', 'rHEM')):        # the arm tables carry the guard counters per rung (R17)
        for k in ('npredfb', 'npredguard', 'nmloff', 'nsubfb'):
            if k not in row: bad.append(f'{k} missing (arm guard counter)')
    if 'ref_floor' in row and not (np.isfinite(float(row['ref_floor'])) and float(row['ref_floor']) >= 0): bad.append('ref_floor not finite')
    if row.get('stable') is False and not row.get('reason'): bad.append('unstable row without a reason')
    if row.get('repeat_counts_identical') is False: bad.append('counters differ between timing repeats')
    if bad and raise_on_fail: raise RowCheckError(f"{row.get('label')} {sch}: " + '; '.join(bad))
    return bad
