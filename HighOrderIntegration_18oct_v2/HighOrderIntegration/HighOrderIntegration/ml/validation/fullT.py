"""ml/validation/fullT.py -- full-time-T validation simulations (Sanaa, 20 Oct): the v2 ML arm against SANAA-5 exact, on the
FIRST validation setting of each family (splits.settings('val'): the validation data's own T, F4 T = 2), M = 512, constant step
dt = T / Nt, ramp start, v5 back-end (Banded, banded Jacobian, sparse phi), one thread. Everything MEASURED.

ARMS (registry keys; nothing else is set but picard_rate)
  ML     = SANAA5-ML-v2 : estimator3_v2 + predictor3_v2, theta (E1) = 0.2, L_at 'iterate', est_check 32, first_step 'estimate'
  exact  = rHEM3        : exact embedded estimate, rational predictor, theta = 0.1 (the scheme that generated the training data)
  picard_rate (the refresh rule: rhem3.py corrections(), `rho > picard_rate` -> L refreshed at the iterate) is passed through
  the integrator options (constructor keyword -> Integrator.opts -> rhem3 `self.opts.get('picard_rate', 0.5)`), the SAME value
  for both arms. stop_bound stays at its default 'q'. The same option (existing behaviour, review 20 Oct) also sets the ML arm's
  predictor-fallback threshold rho > max(picard_rate, 2 crate_p) (so npredfb depends on it) and, in the one-step member of the ramp
  start and of the substep fallback, when a substep is halved.

Nt RULE (probe): the smallest Nt of the validation ladder LADDER_ALL at which the ML arm, for EVERY refresh rule of
PICARD_RATES, (1) used the predictor net on >= 1 accepted step (pred_used > 0), (2) used the ML estimate (est_used > 0),
(3) is stable (finite state, error vs Radau <= 10, no failure, not a rejected regime: nsubfb <= nsteps / 2). One Nt per
family, shared by both arms and both refresh rules. NT_CHOICE holds the result of `probe` (20 Oct, laptop).

COST (benchmark/step_profile.py, the one source of the metric, L009). A freshly made integrator per run, instrument(s) before
advance(): exclusive perf_counter timers on f, ft, J, L, the shifted solves S (phi's internal solves are inside the phi region,
never counted in nS: no double counting), SJ, lin, phi, NN, feat, fft. Per-call time tau_k = t_k / count_k over the WHOLE run;
Cmeas = measured_cost(counts, tau) = sum_k count_k tau_k / tau_f. The start-up (ramp, to the end of practical_start) is priced
with the same tau: Cmeas_start = measured_cost(counts at the end of the start, tau), Cmeas_nostart = measured_cost(counts after
the start, tau) (additive: Cmeas_start + Cmeas_nostart = Cmeas). Cwall = wall / tau_f (whole run, and without the start).
timer_coverage = step_profile.coverage over the whole run ('ok' = every counted call was timed).

REPEATS (HOI_FULLT_REPEATS, default 5): one discarded warm-up run, then REPEATS instrumented runs (tau_k = sum of t_k over them /
(REPEATS x count_k); Cwall from their mean wall) and REPEATS UNinstrumented runs, each a freshly made integrator.
WALL (one core, uninstrumented runs): wall = median of advance() entry to end, wall_start = median of entry to the end of the
start, wall_nostart = median of (wall - wall_start); wall_min, wall_nostart_min = the minima; walls = all of them. Counters,
final state and pred_used must be identical in every run (same_as_instrumented).

ERROR at T: err_ML_vs_exact = ||u_ML(T) - u_exact(T)||_2 / ||u_exact(T)||_2, both arms at the same Nt and picard_rate (table).
Extra: err_vs_radau of each run = ||u(T) - u_ref(T)|| / ||u_ref(T)||, u_ref = scipy Radau rtol 1e-12, atol 1e-13 on the same
semi-discretisation (Equation.reference), computed once per setting (`ref`) and stored.

FINITENESS GUARD (L018): every accepted step and the start history are checked; a non-finite state stops the run at once
(stable False, reason 'non-finite state at t = ...').

  python -m HighOrderIntegration.ml.validation.fullT probe <family>                  Nt rule (prints, writes json/fullT/probe_<family>.json)
  python -m HighOrderIntegration.ml.validation.fullT ref <family>                    Radau reference at T (npz/fullT/ref__<family>.npz)
  python -m HighOrderIntegration.ml.validation.fullT run <family> <ML|exact> <picard_rate> [Nt=<n>] [M=<n> | --M <n>]
  python -m HighOrderIntegration.ml.validation.fullT table [M=<n>]
  (every command takes M=<n>, default 512; M != 512 writes to the folders fullT_M<n>, so the M = 512 results are untouched)
Outputs: results/validation/{csv,json}/fullT/<family>__<arm>__pr<rate>.{csv,json}, states results/validation/npz/fullT/,
table results/validation/{csv,json,md}/fullT/fullT_table.*"""
import os, sys, csv, json, math, time, socket, subprocess, numpy as np
from ..training import splits
from ...integrators.registry import REGISTRY
from ...integrators.base import Counters
from ...integrators.linear.banded import Banded
from ...equations.base import rel_err, Equation
from ...io.naming import physics_label
from ...benchmark import step_profile as SP
from ...benchmark import instrument as INS
from ... import paths

FAMILIES = ('F1', 'F2', 'F3', 'F4', 'F6')
M = 512                 # the grid of the runs (CLI M=<n> / --M <n>; Sanaa 20 Oct: 1024 as well). Default 512 = the original runs
VAL_M = 512             # the validation setting is looked up at this M; any other M = the same physics on that grid
ARMS = {'ML': 'SANAA5-ML-v2', 'exact': 'rHEM3'}
PICARD_RATES = (0.5, 0.9)
NT_CHOICE = {'F1': 6, 'F2': 6, 'F3': 24, 'F4': 48, 'F6': 12}       # probe, 20 Oct (laptop, 49a1d373 code + v2 nets)
NT_REJECTED = {      # why the smaller ladder Nt failed the rule (probe output, 20 Oct)
    'F1': {4: 'one constant step only (rational first step): pred_used 0'},
    'F2': {4: 'one constant step only (rational first step): pred_used 0'},
    'F3': {4: 'rejected regime, no ML step', 6: 'rejected regime, no ML step', 8: 'rejected regime, pred_used 0',
           12: 'pr 0.5: rejected regime, pred_used 0 (pr 0.9 passes)', 16: 'pr 0.5: pred_used 0 (7 fallbacks, ML off 2)'},
    'F4': {4: 'rejected regime', 6: 'rejected regime', 8: 'rejected regime', 12: 'rejected regime', 16: 'rejected regime, pred_used 0',
           24: 'pr 0.5: rejected regime, pred_used 0 (pr 0.9 passes)', 32: 'pr 0.5: pred_used 0 (11 fallbacks, ML off 16; pr 0.9 passes)'},
    'F6': {4: 'rejected regime, no ML step', 6: 'pr 0.5: rejected regime, pred_used 0 (pr 0.9 passes)', 8: 'pr 0.5: pred_used 0 (4 fallbacks; pr 0.9 passes)'}}
GUARDS = ('nsteps', 'nfail', 'nsubfb', 'npredfb', 'npredguard', 'nmloff', 'nrej', 'nstartrej', 'ninadm', 'nnewton', 'npicard',
          'nLrefresh', 'nswitch', 'nrampsteps', 'nfirstest', 'nfirstnewton')

class NonFiniteState(RuntimeError):
    pass

def setting(family):
    """(family, kwargs) of the FIRST validation setting of the family at VAL_M = 512 (splits.settings('val') order), on the
    grid M (M = 512: the setting itself; any other M: the same physics with only M changed)"""
    for fam, kw, _ in splits.settings('val'):
        if fam == family and kw.get('M') == VAL_M: return fam, dict(kw, M=M)
    raise KeyError(family)

def equation(family):
    fam, kw = setting(family); return splits.make_equation(fam, kw)

def make(arm, eq, picard_rate):
    """a fresh integrator of the arm on the v5 back-end; picard_rate is the ONLY option added to the registry entry"""
    return REGISTRY[ARMS[arm]](eq, backend=Banded, picard_rate=float(picard_rate))

def _dir(ext): return paths.results_dir('validation', ext, 'fullT' if M == 512 else f'fullT_M{M}')     # M = 512: unchanged folder
def _tag(family, arm, pr): return f'{family}__{arm}__pr{float(pr):g}'

def gpu_type():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True, timeout=20).stdout.strip()
        return out.replace('\n', '; ') or 'none'
    except Exception: return 'none'

def _hooks(s, prof=None):
    """instance hooks (record only, nothing a scheme computes or counts changes): end-of-start snapshot, finiteness guard,
    predictor-net use per accepted step, ML-estimate count. prof = the step_profile Timers (None: uninstrumented run)."""
    st = dict(pred_calls=0, est_calls=0, pred_used=0, t_start_end=None, c_start=None, tt_start=None, nn_start=None)
    if hasattr(s, '_ml_pred'):
        net = s._ml_pred[0]; f0 = net.forward
        def fp(x, _f=f0): st['pred_calls'] += 1; return _f(x)
        net.forward = fp
    if hasattr(s, '_ml_est'):
        net = s._ml_est[0]; f1 = net.forward
        def fe(x, _f=f1): st['est_calls'] += 1; return _f(x)
        net.forward = fe
    ps = s.practical_start
    def practical_start(*a, **k):
        h = ps(*a, **k)
        for t_, u_ in h:
            if not np.all(np.isfinite(u_)): raise NonFiniteState(f'non-finite state at t = {t_:.6g} (start)')
        st['t_start_end'] = time.perf_counter(); st['c_start'] = SP.counter_values(s.c)
        if prof is not None: st['tt_start'], st['nn_start'], _ = prof.snapshot()
        return h
    s.practical_start = practical_start
    stp = s.step
    def step(t, h):
        p0, fb0, sb0 = st['pred_calls'], s.c.npredfb, s.c.nsubfb
        u = stp(t, h)
        if u is None or not np.all(np.isfinite(u)): raise NonFiniteState(f'non-finite state at t = {t + h:.6g}')
        if st['pred_calls'] > p0 and s.c.npredfb == fb0 and s.c.nsubfb == sb0: st['pred_used'] += 1     # the corrections started from the net's prediction
        return u
    s.step = step
    return st

def simulate(arm, eq, Nt, picard_rate, instrumented):
    """one full-T run -> (u(T) or None, integrator, hook state, Timers or None, wall dict, failure text)"""
    s = make(arm, eq, picard_rate); T = SP.instrument(s) if instrumented else None
    st = _hooks(s, T); fail = ''
    tic = time.perf_counter()
    try:
        u = s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp')
        if u is None: fail = 'advance returned None (non-finite or blow-up guard)'
    except Exception as e:
        u = None; fail = f'{type(e).__name__}: {str(e)[:160]}'
    toc = time.perf_counter()
    w = dict(wall=toc - tic)
    w['wall_start'] = (st['t_start_end'] - tic) if st['t_start_end'] is not None else math.nan
    w['wall_nostart'] = w['wall'] - w['wall_start']
    if T is not None: T.uninstall()
    return u, s, st, T, w, fail

def _sub(a, b): return {k: a[k] - b.get(k, 0) for k in a if isinstance(a[k], (int, float))}

REPEATS = int(os.environ.get('HOI_FULLT_REPEATS', 5))     # timed repeats of each of the two runs (+ 1 discarded warm-up run)

def run(family, arm, picard_rate, Nt=None, write=True, repeats=None):
    """one discarded warm-up run, then REPEATS instrumented runs (counts, per-call times, measured cost; each a fresh integrator)
    and REPEATS uninstrumented runs (wall) of one case -> row. Counters, final state and pred_used must be identical across
    every run (same_as_instrumented). Per-call times tau_k = (sum over the instrumented repeats of t_k) / (repeats x count_k)."""
    eq = equation(family); Nt = int(Nt or NT_CHOICE[family]); pr = float(picard_rate); R = int(repeats or REPEATS)
    simulate(arm, eq, Nt, pr, False)                                   # warm-up (imports, caches, first-call effects): discarded
    I = [simulate(arm, eq, Nt, pr, True) for _ in range(R)]
    P = [simulate(arm, eq, Nt, pr, False) for _ in range(R)]
    u, s, st, T, w, fail = I[0]
    c = SP.counter_values(s.c); tt, nn, nS_phi = T.snapshot()
    for _, _, _, Tk, _, _ in I[1:]:
        tk, _, _ = Tk.snapshot(); tt = {k: tt[k] + tk[k] for k in tt}
    tt = {k: v / R for k, v in tt.items()}                            # mean seconds per run, per key
    tau = SP.per_call(tt, c)
    w = dict(wall=float(np.mean([x[4]['wall'] for x in I])), wall_start=float(np.mean([x[4]['wall_start'] for x in I])))
    w['wall_nostart'] = w['wall'] - w['wall_start']
    walls = [x[4]['wall'] for x in P]; wst = [x[4]['wall_start'] for x in P]; wns = [x[4]['wall_nostart'] for x in P]
    w2 = dict(wall=float(np.median(walls)), wall_start=float(np.median(wst)), wall_nostart=float(np.median(wns)),
              wall_min=float(np.min(walls)), wall_nostart_min=float(np.min(wns)), walls=walls)
    def same(x):
        ux = x[0]; return SP.counter_values(x[1].c) == c and x[2]['pred_used'] == st['pred_used'] and ((u is None and ux is None) or (u is not None and ux is not None and np.array_equal(u, ux)))
    all_same = all(same(x) for x in I[1:] + P)
    row = dict(family=family, arm=arm, scheme=ARMS[arm], physics=physics_label(eq), params=json.dumps(setting(family)[1]),
               M=M, n=eq.n, Nt=Nt, dt=eq.T / Nt, T=float(eq.T), picard_rate=pr, picard_rate_opt=s.opts.get('picard_rate'),
               theta=float(s.opts.get('E1', 0.1)), stop_bound=s.opts.get('stop_bound', 'q'), backend=s.lin.name,
               jac_bw=getattr(eq, 'jac_bw', None))
    finite = u is not None and bool(np.all(np.isfinite(u)))
    rr = s.c.nsubfb > 0.5 * max(s.c.nsteps, 1)
    row.update(finite=finite, rejected_regime=bool(rr), fail=fail)
    for k in GUARDS: row[k] = int(getattr(s.c, k))
    ns = max(int(s.c.nsteps), 1); cs = st['c_start'] or {}
    row['passes_per_step'] = (s.c.nnewton - cs.get('nnewton', 0)) / ns
    row['picard_per_step'] = (s.c.npicard - cs.get('npicard', 0)) / ns
    row['pred_calls'] = st['pred_calls']; row['pred_used'] = st['pred_used']; row['est_used'] = st['est_calls']
    row['ml_off_steps'] = int(s.c.nmloff)
    # counts, per-call times, measured cost (step_profile)
    for k in ('nf', 'nft', 'nJ', 'nL', 'nS', 'nSJ', 'nlin', 'nphi', 'nkryphi', 'nNN', 'nMAC', 'nfeat', 'nfft', 'nrfft'): row[k] = int(c[k])
    row['nS_in_phi'] = int(nS_phi)
    for k in SP.KEYS: row[f't_{k}_s'] = float(tt[k]); row[f'us_per_{k}'] = 1e6 * tau[k]
    tf = tau['f']
    row['Cmeas'] = SP.measured_cost(c, tau)
    if cs:
        row['Cmeas_start'] = SP.measured_cost(cs, tau); row['Cmeas_nostart'] = SP.measured_cost(_sub(c, cs), tau)
        for k in ('nf', 'nJ', 'nL', 'nS', 'nNN', 'nfeat', 'nfft', 'nrfft', 'nnewton'): row[f'{k}_start'] = int(cs[k])
    else: row['Cmeas_start'] = row['Cmeas_nostart'] = math.nan
    row['timer_coverage'] = 'ok' if not (bad := SP.coverage(nn, c)) else 'MISMATCH ' + '; '.join(f'{k}: timed {a} counted {b}' for k, a, b in bad)
    row['t_timed_s'] = float(sum(tt.values())); row['t_other_s'] = w['wall'] - row['t_timed_s']
    row['wall_instr'] = w['wall']; row['wall_instr_start'] = w['wall_start']; row['wall_instr_nostart'] = w['wall_nostart']
    row['Cwall'] = w['wall'] / tf if tf > 0 else math.nan
    row['Cwall_nostart'] = w['wall_nostart'] / tf if tf > 0 else math.nan
    row['wall'] = w2['wall']; row['wall_start'] = w2['wall_start']; row['wall_nostart'] = w2['wall_nostart']
    row['wall_min'] = w2['wall_min']; row['wall_nostart_min'] = w2['wall_nostart_min']; row['walls'] = json.dumps(w2['walls'])
    row['repeats'] = R
    row['same_as_instrumented'] = bool(all_same)
    # error vs Radau (stored reference, when present)
    rp = os.path.join(_dir('npz'), f'ref__{family}.npz')
    if os.path.exists(rp):
        ref = np.load(rp)
        if not (ref['M'] == M and float(ref['T']) == float(eq.T)): raise SystemExit(f'{rp}: reference for another setting')
        e = rel_err(u, ref['u']) if finite else math.inf
        row['err_vs_radau'] = float(e) if (np.isfinite(e) and e <= 10) else math.inf
    else: row['err_vs_radau'] = math.nan
    row['stable'] = bool(finite and not fail and s.c.nfail == 0 and not rr and (math.isnan(row['err_vs_radau']) or math.isfinite(row['err_vs_radau'])))
    row['reason'] = '' if row['stable'] else (fail or ('rejected regime' if rr else 'unstable'))
    if not all_same: row['reason'] = (row['reason'] + '; ' if row['reason'] else '') + 'counts/state differ between repeats: tau invalid'
    row.update(node=socket.gethostname(), cpu_model=INS.cpu_model(), gpu_type=gpu_type(), commit=INS.git_hash(),
               threads='/'.join(os.environ.get(v, '-') for v in INS.THREAD_VARS), slurm_job=os.environ.get('SLURM_JOB_ID', ''),
               net_map=os.environ.get('HOI_NET_MAP', ''), models=paths.MODELS)
    if write:
        for ext in ('csv', 'json', 'npz'): os.makedirs(_dir(ext), exist_ok=True)
        tag = _tag(family, arm, pr)
        np.savez_compressed(os.path.join(_dir('npz'), f'{tag}.npz'), u=(u if finite else np.zeros(0)), T=eq.T, Nt=Nt, M=M)
        with open(os.path.join(_dir('csv'), f'{tag}.csv'), 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=list(row)); wr.writeheader(); wr.writerow(row)
        with open(os.path.join(_dir('json'), f'{tag}.json'), 'w') as fh: json.dump(row, fh, indent=1, default=str)
    return row, u

def reference(family, write=True):
    """Radau (rtol 1e-12, atol 1e-13) at T on the same semi-discretisation; stored once per setting"""
    eq = equation(family); t0 = time.perf_counter(); sol = Equation.reference(eq, eq.T); w = time.perf_counter() - t0
    u = np.asarray(sol.sol(eq.T), float)
    if write:
        os.makedirs(_dir('npz'), exist_ok=True)
        np.savez_compressed(os.path.join(_dir('npz'), f'ref__{family}.npz'), u=u, T=eq.T, M=M, rtol=1e-12, atol=1e-13, wall=w,
                            nfev=sol.nfev if hasattr(sol, 'nfev') else -1, node=socket.gethostname())
    return u

def probe(family, write=True):
    """the Nt rule (module docstring) on the ascending ladder; returns (chosen Nt or None, log lines)"""
    eq = equation(family); uref = reference(family, write=False); log = []
    for Nt in splits.LADDER_ALL:
        ok_all = True
        for pr in PICARD_RATES:
            u, s, st, _, _, fail = simulate('ML', eq, Nt, pr, False)
            fin = u is not None and bool(np.all(np.isfinite(u))); e = rel_err(u, uref) if fin else math.inf
            stable = fin and e <= 10 and not fail and s.c.nfail == 0 and not (s.c.nsubfb > 0.5 * max(s.c.nsteps, 1))
            ok = stable and st['pred_used'] > 0 and st['est_calls'] > 0; ok_all &= ok
            log.append(dict(Nt=Nt, picard_rate=pr, stable=bool(stable), err_vs_radau=float(e), nsubfb=int(s.c.nsubfb), nsteps=int(s.c.nsteps),
                            npredfb=int(s.c.npredfb), nmloff=int(s.c.nmloff), pred_used=st['pred_used'], est_used=st['est_calls'], ok=bool(ok), fail=fail))
            print(log[-1], flush=True)
        if ok_all:
            if write:
                os.makedirs(_dir('json'), exist_ok=True)
                with open(os.path.join(_dir('json'), f'probe_{family}.json'), 'w') as fh: json.dump(dict(family=family, chosen=Nt, log=log), fh, indent=1)
            return Nt, log
    return None, log

def input_cost_nostart(r):
    """the measured cost of the ML INPUT BUILDING after the start (f-units): (feature constructions nfeat x tau_feat + transforms
    (nfft + nrfft) x tau_fft) / tau_f, the post-start counts, the run's own per-call times (the same tau as Cmeas). 0 for a run
    without features (the exact arm). Rows written before the *_start fft counters existed: the start's fft count is taken as 0
    (the ramp start builds no ML input: nfeat_start = 0 is checked)."""
    nfe = int(r['nfeat']) - int(r.get('nfeat_start', 0)); nft = int(r['nfft']) + int(r['nrfft']) - int(r.get('nfft_start', 0)) - int(r.get('nrfft_start', 0))
    if 'nfft_start' not in r and int(r.get('nfeat_start', 0)) != 0: return math.nan
    c = 0.0
    if nfe: c += nfe * float(r['us_per_feat'])
    if nft: c += nft * float(r['us_per_fft'])
    return c / float(r['us_per_f']) if c else 0.0

def ml_vs_exact(u_ml, u_ex):
    """||u_ML(T) - u_exact(T)||_2 / ||u_exact(T)||_2 (nan when either state is missing or non-finite)"""
    if u_ml is None or u_ex is None or u_ml.size == 0 or u_ex.size == 0 or not (np.all(np.isfinite(u_ml)) and np.all(np.isfinite(u_ex))): return math.nan
    return float(np.linalg.norm(u_ml - u_ex) / np.linalg.norm(u_ex))

TABLE_COLS = ('family', 'Nt', 'arm', 'scheme', 'picard_rate', 'theta', 'dt', 'T', 'err_ML_vs_exact', 'err_vs_radau', 'stable', 'reason',
              'Cmeas', 'Cmeas_start', 'Cmeas_nostart', 'Cmeas_input_nostart', 'Cmeas_nostart_noinput', 'Cwall', 'Cwall_nostart', 'wall', 'wall_start', 'wall_nostart', 'wall_min', 'wall_nostart_min',
              'wall_instr', 'passes_per_step', 'picard_per_step', 'npredfb', 'nmloff', 'nsubfb', 'nrej', 'nstartrej', 'ninadm', 'nfail',
              'pred_used', 'pred_calls', 'est_used', 'nsteps',
              'nf', 'nft', 'nJ', 'nL', 'nS', 'nSJ', 'nlin', 'nphi', 'nNN', 'nMAC', 'nfeat', 'nfft', 'nrfft', 'nS_in_phi',
              'nf_start', 'nJ_start', 'nL_start', 'nS_start', 'nNN_start', 'nfeat_start',
              'us_per_f', 'us_per_ft', 'us_per_J', 'us_per_L', 'us_per_S', 'us_per_SJ', 'us_per_lin', 'us_per_phi', 'us_per_NN', 'us_per_feat', 'us_per_fft',
              't_other_s', 'timer_coverage', 'same_as_instrumented', 'repeats', 'backend', 'jac_bw', 'stop_bound', 'threads', 'node', 'cpu_model', 'gpu_type', 'commit', 'slurm_job', 'params')

def _num(v):
    try: return float(v)
    except (TypeError, ValueError): return v

def table():
    rows = []
    for fam in FAMILIES:
        for pr in PICARD_RATES:
            st = {}
            for arm in ARMS:
                p = os.path.join(_dir('json'), f'{_tag(fam, arm, pr)}.json')
                if not os.path.exists(p): continue
                r = json.load(open(p)); z = np.load(os.path.join(_dir('npz'), f'{_tag(fam, arm, pr)}.npz')); st[arm] = (r, z['u'])
            if 'ML' in st and 'exact' in st:
                a, b = st['ML'][0], st['exact'][0]
                if int(a['Nt']) != int(b['Nt']) or float(a['T']) != float(b['T']) or int(a['M']) != int(b['M']):
                    raise SystemExit(f"{fam} pr {pr}: ML and exact rows differ in Nt/T/M ({a['Nt']}/{a['T']}/{a['M']} vs {b['Nt']}/{b['T']}/{b['M']})")
            e = ml_vs_exact(st['ML'][1], st['exact'][1]) if ('ML' in st and 'exact' in st) else math.nan
            rp = os.path.join(_dir('npz'), f'ref__{fam}.npz'); uref = None
            if os.path.exists(rp):
                z = np.load(rp); uref = z['u']
                for r_, _ in st.values():
                    if not (int(z['M']) == int(r_['M']) and float(z['T']) == float(r_['T'])): raise SystemExit(f'{rp}: reference M/T {int(z["M"])}/{float(z["T"])} != run {r_["M"]}/{r_["T"]}')
            for arm in ARMS:
                if arm not in st: continue
                r, u = st[arm]; r['err_ML_vs_exact'] = e
                r['Cmeas_input_nostart'] = input_cost_nostart(r); r['Cmeas_nostart_noinput'] = float(r['Cmeas_nostart']) - r['Cmeas_input_nostart']
                if r.get('rejected_regime') and r['stable']: r['stable'] = False; r['reason'] = r['reason'] or 'rejected regime'   # rows of d7c9ed07 (stable without rr)
                if not r.get('same_as_instrumented', True) and 'tau invalid' not in r['reason']: r['reason'] = (r['reason'] + '; ' if r['reason'] else '') + 'counts/state differ between repeats: tau invalid'
                if uref is not None:                       # recomputed from the stored states: the run order vs `ref` does not matter
                    er = rel_err(u, uref) if (u.size and np.all(np.isfinite(u))) else math.inf
                    r['err_vs_radau'] = float(er) if (np.isfinite(er) and er <= 10) else math.inf
                    if not math.isfinite(r['err_vs_radau']) and r['stable']: r['stable'] = False; r['reason'] = r['reason'] or 'error vs Radau > 10 or non-finite'
                rows.append(r)
    if not rows: raise SystemExit(f'no runs under {_dir("json")}')
    outs = {}
    for ext in ('csv', 'json', 'md'): os.makedirs(_dir(ext), exist_ok=True); outs[ext] = os.path.join(_dir(ext), f'fullT_table.{ext}')
    with open(outs['csv'], 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(TABLE_COLS), extrasaction='ignore', restval=''); w.writeheader(); w.writerows(rows)
    with open(outs['json'], 'w') as fh: json.dump(rows, fh, indent=1, default=str)
    def fmt(v):
        v = _num(v)
        if isinstance(v, float): return f'{v:.4g}'
        return str(v)
    with open(outs['md'], 'w', encoding='utf-8') as fh:
        fh.write('| ' + ' | '.join(TABLE_COLS) + ' |\n|' + '---|' * len(TABLE_COLS) + '\n')
        for r in rows: fh.write('| ' + ' | '.join(fmt(r.get(k, '')) for k in TABLE_COLS) + ' |\n')
    return outs

def main(argv):
    if not argv: raise SystemExit(__doc__)
    global M
    argv = list(argv)
    if '--M' in argv: j = argv.index('--M'); argv[j:j + 2] = [f'M={argv[j + 1]}']
    cmd = argv[0]; kv = dict(a.split('=', 1) for a in argv[1:] if '=' in a); pos = [a for a in argv[1:] if '=' not in a]
    if 'M' in kv: M = int(kv['M'])
    if cmd in ('run', 'probe') and any(os.environ.get(v, '') != '1' for v in INS.THREAD_VARS):
        raise SystemExit('threads must be 1: export OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1')
    if cmd == 'run':
        fam, arm, pr = pos[0], pos[1], float(pos[2])
        if fam not in FAMILIES or arm not in ARMS: raise SystemExit(f'family in {FAMILIES}, arm in {tuple(ARMS)}')
        r, _ = run(fam, arm, pr, kv.get('Nt'))
        print(f"{fam} {arm} pr={pr:g} Nt={r['Nt']} stable={r['stable']} err_radau={r['err_vs_radau']:.3e} Cmeas={r['Cmeas']:.1f} "
              f"(start {r['Cmeas_start']:.1f}) wall={r['wall']:.3f}s pred_used={r['pred_used']} est_used={r['est_used']} cov={r['timer_coverage']}", flush=True)
    elif cmd == 'ref': reference(pos[0]); print('ref', pos[0], 'done', flush=True)
    elif cmd == 'probe': print('CHOSEN', pos[0], probe(pos[0])[0])
    elif cmd == 'table': print(table())
    else: raise SystemExit(__doc__)

if __name__ == '__main__': main(sys.argv[1:])
