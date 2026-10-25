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
  python -m HighOrderIntegration.ml.validation.fullT trace <family> <arm> <picard_rate> [Nt=<n>] [M=<n>]   pass-by-pass trace (csv/fullT/trace/)
  python -m HighOrderIntegration.ml.validation.fullT trace-cells --arms SPEC --cells cells.json --out DIR [--workers N] [--rows-cells fullT_cells.json]   v3 stop-rule trace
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
ARMS = {'ML': 'SANAA5-ML-v2', 'exact': 'rHEM3',
        # attribution arms (Sanaa 20 Oct), theta 0.2 like the ML arm: mlPred = the v2 predictor + the exact embedded estimate;
        # mlEst = the v2 estimator + the QUINTIC action-free predictor (the registry's SANAA5-mlEst predictor; not the rational one)
        'mlPred': 'SANAA5-mlPred', 'mlEst': 'SANAA5-mlEst-v2',
        # the clean 2 x 2 at theta 0.2 on the RATIONAL base (Sanaa 20 Oct): noML = rational + exact estimate (the exact arm at the
        # ML theta); mlEstR = rational + the v2 estimator (SANAA5-noML with est='ml', est_model='estimator3_v2': ARM_OPTS);
        # with mlPred (net, falling back to rational) and ML. num = quintic + exact estimate (what the quintic base alone does).
        'noML': 'SANAA5-noML', 'mlEstR': 'SANAA5-noML', 'num': 'SANAA5-num'}
ARM_OPTS = {'mlEstR': dict(est='ml', est_model='estimator3_v2')}     # options an arm adds to its registry entry (besides picard_rate)
# SANAA5-mlPred names the 18 Oct predictor (pred_model 'small_h3'); its v2 net is selected HERE, at construction only (the
# HOI_NET_MAP mechanism, paths.NET_MAP, applied in-process and restored), so no environment variable can leak into other arms
ARM_NET_MAP = {'mlPred': {'predictor3_small_h3': 'predictor3_v2'}}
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
    """a fresh integrator of the arm on the v5 back-end; picard_rate is the ONLY option added to the registry entry (the nets of
    the arm: ARM_NET_MAP during construction, where rhem3 loads them)"""
    old = dict(paths.NET_MAP); paths.NET_MAP.update(ARM_NET_MAP.get(arm, {}))
    try: return REGISTRY[ARMS[arm]](eq, backend=Banded, picard_rate=float(picard_rate), **ARM_OPTS.get(arm, {}))
    finally: paths.NET_MAP.clear(); paths.NET_MAP.update(old)

def nets_of(arm, s):
    """the model folders the arm's integrator loaded ('' = none): estimator, predictor"""
    m = dict(paths.NET_MAP, **ARM_NET_MAP.get(arm, {}))
    est = m.get(s.opts['est_model'], s.opts['est_model']) if s.opts.get('est') == 'ml' else ''
    pm = f"predictor3_{s.opts.get('pred_model')}"
    pred = m.get(pm, pm) if s.opts.get('pred') == 'ml3' else ''
    return est, pred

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
    en, pn = nets_of(arm, s)
    row = dict(family=family, arm=arm, scheme=ARMS[arm], arm_opts=json.dumps(ARM_OPTS.get(arm, {})), predictor=s.opts.get('pred', 'rational'), estimator=s.opts.get('est', 'exact'), est_net=en, pred_net=pn, physics=physics_label(eq), params=json.dumps(setting(family)[1]),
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

# ------------------------------------------------------------------ pass-by-pass trace (diagnostic; OFF by default) ---------
STOP_TEST = "elif bound <= theta * self.e_prev or nd_t <= kw['tol'] * nu:"      # rhem3.py corrections(): the stop test of a pass
# (v3 round 2 rhem3: bound = fac * nd_t (+ the net term on the ML-N pass rules), nd_t = nd off those rules: the old
# `fac * nd <= theta * e_prev or nd <= tol * nu` exactly on every non-v3 arm; the trace reads bound / nd_t, diagnostic only)

def _stop_line():
    """(file, line) of the stop test in rhem3 corrections(), found in the source (no line number hard-coded)"""
    from ...integrators.sanaa import rhem3 as R3
    import inspect
    lines, start = inspect.getsourcelines(R3.RHEM3._step_core)
    hits = [start + i for i, l in enumerate(lines) if l.strip() == STOP_TEST]
    if len(hits) != 1: raise RuntimeError(f'stop test found {len(hits)} times in rhem3 _step_core (expected 1)')
    return R3.__file__, hits[0]

def trace(family, arm, picard_rate, Nt=None, write=True):
    """a SEPARATE, untimed run of one case with a pass-by-pass trace (run() and its outputs are untouched).
    sys.settrace on rhem3's corrections() reads, at the stop test of every pass k: rate_k (the contraction rate of the stop
    test: pass 0 = min(1, carried rate), then ||du_k|| / ||du_{k-1}||), rho_picard (the ratio of the refresh test
    `rho > picard_rate`, Picard mode), ||du_k||, the stop factor (= rate_k for stop_bound 'q'), theta * e_prev and the e_prev
    used, the Picard/Newton mode, the refreshes so far, whether the pass stopped. Per accepted step: the attempts
    (corrections() calls; 2 = the predictor fell back to rational), ||u_P - u_accepted|| / ||u_accepted - u_n|| of the first and
    last attempt, the events (predictor fallback, ML off, substep fallback, L refresh, Newton switch, guard), and the estimate e
    produced at the end of the step with, for an ML estimator, the exact e_sharp of the same step (est_check = 1 in this run
    only: the exact estimate is computed beside the ML one, the trajectory is unchanged; trace_same_traj compares the final
    state with an untraced run). Writes results/validation/csv/fullT/trace/<tag>__passes.csv, __steps.csv, __meta.json."""
    eq = equation(family); Nt = int(Nt or NT_CHOICE[family]); pr = float(picard_rate)
    u_ref_run = simulate(arm, eq, Nt, pr, False)[0]                     # untraced run of the same case (trajectory check)
    s = make(arm, eq, pr); ml_est = s.opts.get('est') == 'ml'
    if ml_est: s.opts['est_check'] = 1
    # 24 Oct (rules g7): the anchor is the per-pass line V3_PASS_LINE (reached on every pass under every rule set; the g7 stop
    # branch precedes STOP_TEST, which g7 never evaluates); the stop is the scheme's: bound <= theta e_prev or its floor_ok local
    # (== the old STOP_TEST on every arm this function traces: no pass_floor='net' block there). _stop_line() still guards STOP_TEST.
    _hooks(s); fname, _ = _stop_line(); fname = os.path.normcase(os.path.abspath(fname)); line = _v3_lines()[1]['pass']
    passes, steps = [], []; cur = dict(step=-1, attempts=[], t=None, h=None)
    def local(frame, event, arg):
        if event == 'line' and frame.f_lineno == line:
            L = frame.f_locals; ep = float(L['self'].e_prev)
            nd, fac, th = float(L['nd']), float(L['fac']), float(L['theta'])
            lhs, ndt = float(L['bound']), float(L['nd_t'])
            stop = lhs <= th * ep or (bool(L['floor_ok']) if 'floor_ok' in L else ndt <= L['kw']['tol'] * float(L['nu']))
            passes.append(dict(step=cur['step'], t=cur['t'], attempt=len(cur['attempts']) - 1, k=int(L['it']), mode=L['mode'],
                               rate_k=float(L['srate']), rho_picard=float(L['rho']) if 'rho' in L else math.nan, du_norm=nd, stop_factor=fac,
                               theta=th, e_prev_used=ep, threshold=th * ep, lhs=lhs, stopped=bool(stop),
                               stopped_by=('rate' if lhs <= th * ep else 'floor') if stop else '', refreshed_so_far=int(L['refreshed']),
                               picard_rate=float(L['picard_rate']), exception=''))
        elif event == 'exception' and passes and passes[-1]['step'] == cur['step']:
            passes[-1]['exception'] = getattr(arg[0], '__name__', str(arg[0]))
        return local
    def glob(frame, event, arg):
        if event == 'call' and frame.f_code.co_name == 'corrections' and os.path.normcase(os.path.abspath(frame.f_code.co_filename)) == fname:
            cur['attempts'].append(np.array(frame.f_locals['uP'], dtype=float, copy=True)); return local
        return None
    stp = s.step
    def step(t, h):
        cur['step'] += 1; cur['attempts'] = []; cur['t'] = float(t); cur['h'] = float(h)
        c0 = {k: int(getattr(s.c, k)) for k in ('npredfb', 'nmloff', 'nsubfb', 'nLrefresh', 'nswitch', 'npredguard')}; nl0 = len(s.e_log); nc0 = len(s.e_check)
        un = np.array(s.hist[-1][1], copy=True)
        u = stp(t, h)
        inc = float(np.linalg.norm(u - un)); d = [float(np.linalg.norm(a - u)) for a in cur['attempts']]
        ev = {k: int(getattr(s.c, k)) - c0[k] for k in c0}
        e_out = s.e_log[-1][1] if len(s.e_log) > nl0 else math.nan
        e_sh = (s.e_check[-1][1] if len(s.e_check) > nc0 else math.nan) if ml_est else e_out
        sp = [x for x in passes if x['step'] == cur['step']]
        steps.append(dict(step=cur['step'], t=cur['t'], h=cur['h'], n_attempts=len(d), n_passes=len(sp),
                          n_passes_last_attempt=sum(1 for x in sp if x['attempt'] == len(d) - 1),
                          stop_pass=(sp[-1]['k'] if sp and sp[-1]['stopped'] else -1), stop_by=(sp[-1]['stopped_by'] if sp else ''),
                          e_prev_used=(sp[0]['e_prev_used'] if sp else math.nan), threshold=(sp[0]['threshold'] if sp else math.nan),
                          pred_dist_first=(d[0] / inc if d and inc > 0 else math.nan), pred_dist_last=(d[-1] / inc if d and inc > 0 else math.nan),
                          pred_dist_first_abs=(d[0] if d else math.nan), inc_norm=inc, e_out=e_out, e_sharp_out=e_sh,
                          e_ratio=(e_out / e_sh if (math.isfinite(e_sh) and e_sh > 0) else math.nan),
                          ev_predfb=ev['npredfb'], ev_mloff=ev['nmloff'], ev_subfb=ev['nsubfb'], ev_Lrefresh=ev['nLrefresh'], ev_switch=ev['nswitch'], ev_guard=ev['npredguard']))
        return u
    s.step = step
    sys.settrace(glob)
    try: u = s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp'); fail = ''
    except Exception as e: u = None; fail = f'{type(e).__name__}: {str(e)[:120]}'
    finally: sys.settrace(None)
    same = bool(u is not None and u_ref_run is not None and np.array_equal(u, u_ref_run))
    meta = dict(family=family, arm=arm, scheme=ARMS[arm], predictor=s.opts.get('pred', 'rational'), estimator=s.opts.get('est', 'exact'), est_net=nets_of(arm, s)[0], pred_net=nets_of(arm, s)[1], Nt=Nt, M=M, T=float(eq.T),
                picard_rate=pr, theta=float(s.opts.get('E1', 0.1)), trace_same_traj=same, fail=fail, n_steps=len(steps), n_passes=len(passes),
                commit=INS.git_hash(), node=socket.gethostname())
    if write:
        d = os.path.join(_dir('csv'), 'trace'); os.makedirs(d, exist_ok=True); tag = _tag(family, arm, pr)
        for name, rows_ in (('passes', passes), ('steps', steps)):
            with open(os.path.join(d, f'{tag}__{name}.csv'), 'w', newline='') as fh:
                if rows_: w = csv.DictWriter(fh, fieldnames=list(rows_[0])); w.writeheader(); w.writerows(rows_)
        with open(os.path.join(d, f'{tag}__meta.json'), 'w') as fh: json.dump(meta, fh, indent=1)
    return meta, steps, passes

# ------------------------------------------------------------------ v3 stop-rule trace (traced re-run, 22 Oct; OFF by default) ---
# trace-cells: evaluate-style arms (evaluate.parse_arms) on cells given by (group, M, Nt, run label); per (arm, cell) ONE untraced
# run and ONE traced run of a fresh integrator (evaluate._advance, the ladder's own run path), compared bit for bit (final state
# and every counter: trace_same); error at T vs the cached Radau reference (evaluate._ref_guard: refcache read only, never built).
# The trace is sys.settrace on rhem3 corrections() at three source lines found by text (no line numbers, nothing in the scheme):
#   V3_PASS_LINE    every correction pass, after the update and the bound: |d_k| = |Phi(u_k) - u_k|, |c_k| = |s net_k|,
#                   |d_k + c_k| (the applied update), the stop rate q_stop (q_stop_is: phi_secant on the ML-N rules, D_rate on
#                   corrected_rate), the Phi-secant q_phi_secant and the D-rate q_drate under their own names, the residual ratio
#                   |d_k| / |d_{k-1}|, the corrected-iteration ratio |d_k + c_k| / |d_{k-1} + c_{k-1}|, fac, the base bound
#                   fac |d_k|, the NN2 bound fac |d_k| + |c_k|, theta e_prev, q_in, s, which test stops the pass
#   V3_RATE_LINE    the rate test rho > picard_rate (every pass with rho, incl. the failing one)
#   V3_REFRESH_LINE an L refresh at the iterate
# plus every exception raised in corrections() (type and message: the reason a step fell back), and per step: e_prev at entry,
# the first-step flag (nfirstest), attempts, fallbacks, refreshes. Record only: rows are built from frame locals.
V3_PASS_LINE = "if self.opts.get('record_passes') is not None and mode == 'picard' and self._pass_buf and 't_pass0' in self._pass_buf[-1]:"
V3_RATE_LINE = "if solver == 'hybrid' and rho > picard_rate:"
V3_REFRESH_PREFIX = 'refreshed += 1; self.c.nLrefresh += 1;'     # every refresh line (the pre-net rate test's and corrected_rate's after-net one)
V3_RATE_POST_LINE = "if not (solver == 'hybrid' and rhoD > picard_rate): break"   # pass_stop='corrected_rate': always the after-net rate test on |D_k| / |D_{k-1}| (cr_rate removed: refused)
V3_SLOW_PREFIX = 'slow += 1'      # rules_v g6 (rule 2): a counted slow pass, no refresh (pre-net and post-net rate tests: 2 lines)

_V3_LINES = []      # the anchors, snapshot ONCE per process from the imported module (an rhem3 edited mid-run cannot move them)

def _v3_lines():
    """(rhem3's file, {name: line}) of the anchors in rhem3 _step_core, snapshot once per process (first call, from the loaded
    module's source as linecache holds it); a count mismatch raises (never silently dropped rows)"""
    if not _V3_LINES: _V3_LINES.append(_v3_lines_now())
    return _V3_LINES[0]

def _v3_lines_now():
    from ...integrators.sanaa import rhem3 as R3
    import inspect
    lines, start = inspect.getsourcelines(R3.RHEM3._step_core); out = {}
    for name, test, nexp in (('pass', lambda l: l == V3_PASS_LINE, 1), ('rate', lambda l: l == V3_RATE_LINE, 1), ('rate_post', lambda l: l == V3_RATE_POST_LINE, 1),
                             ('refresh', lambda l: l.startswith(V3_REFRESH_PREFIX), 2), ('slow', lambda l: l.startswith(V3_SLOW_PREFIX), 2)):
        hits = [start + i for i, l in enumerate(lines) if test(l.strip())]
        if len(hits) != nexp: raise RuntimeError(f'trace anchor {name!r} found {len(hits)} times in rhem3 _step_core (expected {nexp})')
        out[name] = hits[0] if nexp == 1 else set(hits)
    return os.path.normcase(os.path.abspath(R3.__file__)), out

def _fnum(x):
    try: return float(x)
    except (TypeError, ValueError): return math.nan

SHADOW_TOL, SHADOW_MAX = 1e-13, 50          # the shadow u*: plain Picard (L at the iterate, no net) to |d| <= 1e-13 (1 + |v|)

def _shadow_ustar(L, v0):
    """the SHADOW converged solution of the step equation the pass solves, from v0, with corrections()'s own closures (frame
    locals L: self, S, setup, G): v <- v + d, d = -G(v), L refreshed at the iterate (the scheme's L_at 'iterate' rule), no net;
    stop at |d| <= SHADOW_TOL (1 + |v|), when stalled (|d| not below its value 3 passes earlier) or after SHADOW_MAX passes.
    NOTHING is kept: S[0], every numeric counter, the ledger counts (charges also suppressed) and the linear solver's tolerance
    state are restored, so the run and its cost are those of the untraced run (trace_unit checks this bit for bit).
    Returns (u* or None, status, passes, last |d|)."""
    from ...benchmark import ledger as LG
    me, S, setup, G = L['self'], L['S'], L['setup'], L['G']
    s0 = S[0]; num = {k: v for k, v in vars(me.c).items() if isinstance(v, (int, float))}
    fbox = _closure_cell(_closure_cell(G, 'G_'), 'Fbox'); fb0 = fbox[0] if fbox is not None else None   # G_'s f(u) box (restored)
    leds = [x for x in {id(me.c.led): me.c.led, id(LG.active()): LG.active()}.values() if x is not None]
    ledc = [dict(x.counts) for x in leds]; lin = {a: getattr(me.lin, a) for a in ('tol', 'atol', 'direct') if hasattr(me.lin, a)}
    v, status, i, nd = np.array(v0, dtype=float, copy=True), 'cap', 0, math.nan
    try:
        for x in leds: x._supp += 1
        hist = []
        for i in range(1, SHADOW_MAX + 1):
            S[0] = setup(me._L(v)); d = -G(v); nd = float(np.linalg.norm(d)); v = v + d; nv = float(np.linalg.norm(v))
            if not (np.all(np.isfinite(v)) and math.isfinite(nd) and math.isfinite(nv)): status = 'nonfinite'; v = None; break
            if nd <= SHADOW_TOL * (1.0 + nv): status = 'converged'; break
            hist.append(nd)
            if len(hist) >= 4 and nd >= hist[-4]: status = 'stalled'; break
    except Exception as e:
        status = f'error {type(e).__name__}: {str(e)[:60]}'; v = None
    finally:
        for x in leds: x._supp -= 1
        for x, c in zip(leds, ledc): x.counts.clear(); x.counts.update(c)
        for k, val in num.items(): setattr(me.c, k, val)
        for a, val in lin.items(): setattr(me.lin, a, val)
        S[0] = s0
        if fbox is not None: fbox[0] = fb0
    return v, status, i, nd

def reject_reason(msg):
    """the rejection class of an attempt-ending exception message (trace column reject): 'pass_cap' (g7 rule 7a), 'rate_gt1'
    (rule 6), 'slow_cap' (rule 2 / no refresh left), 'pred_fallback', else 'other'"""
    from ...integrators.sanaa.rhem3 import PASS_CAP_MSG
    if PASS_CAP_MSG in msg: return 'pass_cap'
    if 'rule 6' in msg: return 'rate_gt1'
    if 'do not contract' in msg: return 'slow_cap'
    if '_PredFallback' in msg: return 'pred_fallback'
    return 'other'

def _closure_cell(fn, name):
    """the value of the free variable `name` of function fn (None when fn is None or has no such free variable)"""
    if fn is None or not hasattr(fn, '__code__') or name not in fn.__code__.co_freevars: return None
    return fn.__closure__[fn.__code__.co_freevars.index(name)].cell_contents

def _shadow_fill(rows, cands, L, v0, why):
    """per-pass true errors of one attempt vs the shadow u* from v0: trace_err_base = |Phi(u_k) - u*|, trace_err_corr =
    |Phi(u_k) + c_k - u*| (absolute and relative to |u*|), whether each is below theta e_prev, and the shadow's provenance"""
    us, st, n, nd = _shadow_ustar(L, v0); nu = float(np.linalg.norm(us)) if us is not None else math.nan
    for r, (phi, cor) in zip(rows, cands):
        eb = float(np.linalg.norm(phi - us)) if (us is not None and phi is not None) else math.nan
        ec = float(np.linalg.norm(cor - us)) if (us is not None and cor is not None) else math.nan
        r.update(trace_ustar_status=st, trace_ustar_passes=n, trace_ustar_last_d=nd, trace_ustar_from=why, trace_ustar_norm=nu,
                 trace_err_base=eb, trace_err_corr=ec, trace_relerr_base=eb / nu if nu > 0 else math.nan, trace_relerr_corr=ec / nu if nu > 0 else math.nan,
                 trace_err_base_le_thr=bool(eb <= r['threshold']) if math.isfinite(eb) else '', trace_err_corr_le_thr=bool(ec <= r['threshold']) if math.isfinite(ec) else '')

def attach_v3_trace(s, shadow=True):
    """install the record-only trace on integrator s (an instance wrapper of s.step); returns (rec, start, stop): rec holds the
    lists passes / rates / steps; start() / stop() switch sys.settrace on and off around advance(). shadow: per attempt the
    shadow u* (_shadow_ustar) and the per-pass true errors of both candidates (stopping pass: from the accepted state; failing
    attempt: from the last Picard candidate, at the exception)"""
    fname, ln = _v3_lines(); rec = dict(passes=[], rates=[], steps=[]); cur = dict(step=-1, attempt=-1, exc=[], prev=None, first=None, rows=[], cands=[], done=False)
    tol_nu = lambda L: L['kw']['tol'] * float(L['nu'])
    def local(frame, event, arg):
        if event == 'line':
            n = frame.f_lineno
            if n == ln['pass']:
                L = frame.f_locals; me = L['self']; ep = me.e_prev; th = float(L['theta']); thr = th * float(ep) if ep is not None else math.nan
                mode = L['mode']; v3r = bool(L['v3r']); d = float(L['ndp']) if mode == 'picard' else math.nan
                c = float(np.linalg.norm(L['corr'])) if (mode == 'picard' and L.get('corr') is not None) else 0.0
                dc = float(L['nd']); fac = float(L['fac']); bb = fac * float(L['nd_t']); nb = float(L['bound']) if v3r else math.nan
                crate = bool(getattr(me, '_crate_rule', False)) and v3r; drb = math.nan
                if crate:      # corrected_rate: the scheme's bound is fac(q_D) |D_k|; base / NN2 bounds re-derived from the Phi secant
                    from ...integrators.sanaa.rhem3 import stop_factor as _sf
                    drb = float(L['bound']); fb_ = _sf(L['rate'], L['sbound'], L['qcap']); bb = fb_ * d; nb = bb + c
                p = cur['prev'] if (cur['prev'] is not None and cur['prev']['attempt'] == cur['attempt'] and cur['prev']['step'] == cur['step']) else None
                base_ok = bb <= thr; nn2_ok = (nb if crate else float(L['bound'])) <= thr
                # floor_ok = the scheme's own floor decision (rhem3 local floor_ok: the floor ACCEPTS this pass -- g6 pass_floor='net' blocks
                # it on a net pass, g7 tests |D_k|); before 24 Oct the trace re-derived |nd_t| <= tol nu and labelled 'floor' passes the
                # scheme did not accept (the D_k arms of job 1903873)
                floor_ok = bool(L['floor_ok']) if 'floor_ok' in L else float(L['nd_t']) <= tol_nu(L)
                drop = bool(getattr(me, '_drop_corr', False)) and v3r and base_ok and me.opts.get('pass_tight') is None
                pre = bool(L.get('pre_stop', False))
                if pre: by = 'base_prestop'
                elif crate: by = 'drate_bound' if drb <= thr else ('floor' if floor_ok else '')
                else: by = 'base_bound_drop_c' if drop else (('nn2_bound' if v3r else 'base_bound') if nn2_ok else ('floor' if floor_ok else ''))
                gate = getattr(me, '_gate', None)
                r = dict(step=cur['step'], attempt=cur['attempt'], k=int(L['it']), mode=mode, d_norm=d, c_norm=c, dc_norm=dc,
                         q_stop=_fnum(L['srate']), q_stop_is=('D_rate' if crate else 'phi_secant' if v3r else 'base_rate'),
                         # L010 (23 Oct): the Phi-secant and the D-rate under their own names; q_phi_secant was srate, i.e. the D-rate in
                         # corrected_rate arms. q_phi_secant = the scheme's Phi-secant of the pass (rhem3 local phi_secant when it has
                         # one, else rate: the secant the ML-N rules test); q_drate = |D_k| / |D_{k-1}| (local D_rate, else srate on
                         # corrected_rate, else from the traced norms)
                         q_phi_secant=(_fnum(L['phi_secant'] if 'phi_secant' in L else L['rate']) if (v3r and int(L['it']) > 0) else math.nan),
                         q_drate=(_fnum(L['D_rate'] if 'D_rate' in L else (L['srate'] if crate else (dc / p['dc_norm'] if p and p['dc_norm'] > 0 else math.nan)))
                                  if (v3r and int(L['it']) > 0) else math.nan),
                         q_resid=(d / p['d_norm'] if p and p['d_norm'] > 0 else math.nan), q_corrected=(dc / p['dc_norm'] if p and p['dc_norm'] > 0 else math.nan),
                         fac=fac, base_bound=bb, nn2_bound=nb, threshold=thr, theta=th, e_prev=_fnum(ep), base_ok=bool(base_ok), nn2_ok=bool(nn2_ok) if v3r else '',
                         floor_ok=bool(floor_ok), stopped=bool(by), stop_by=by, q_in=_fnum(L.get('q_in')), s=_fnum(L.get('sc')),
                         refreshed_so_far=int(L['refreshed']), first_step=cur['first'], exception='', reject='', floor_tol=tol_nu(L),
                         # g8 rule 8 (25 Oct): the net withdrawn for the rest of the step (rhem3 local wd); on the pass that withdrew it,
                         # fb_reason = the scheme's record ('net_withdrawn', k, rate, q_Phi, 'pre-net' | 'post-net')
                         net_withdrawn=(bool(L['wd'][0]) if isinstance(L.get('wd'), list) else ''),
                         fb_reason='')
                if r['net_withdrawn'] is True and cur.get('wd_step') != cur['step']:     # the first pass of the step with the net withdrawn
                    r['fb_reason'] = repr(getattr(me, '_fb_reason', None)); cur['wd_step'] = cur['step']
                # the step's accepted update under each rule: drop -> Phi(u_k) (|d_k|), else u_k + d_k + c_k
                r.update(trace_applied_norm=(d if drop else dc), trace_corrected_update_norm=dc, trace_rho_fallback=r['q_resid'], trace_q_phi_secant=r['q_phi_secant'], trace_q_drate=r['q_drate'], trace_q_stop_is=r['q_stop_is'],
                         trace_c_over_d=(c / d if d > 0 else math.nan), trace_q_in_pass0_source=(getattr(me, '_q_in_pass0_source', '') if int(L['it']) == 0 else ''), trace_drate_bound=drb, trace_drate_ok=(bool(drb <= thr) if crate else ''),
                         trace_gate_q=(_fnum(getattr(me, '_gate_q', math.nan)) if gate is not None else math.nan),
                         trace_gate_on=(bool(getattr(me, '_gate_on', False)) if gate is not None else ''),
                         trace_prestop=pre, trace_rerun_reused=bool(getattr(me, '_rerun_reused', False)),
                         # 23 Oct (global rules): the rule set, which pre-net skip fired (phi_first | floor_first | gate | ''), the
                         # rule-2 slow passes so far, the start of this attempt when it is a rejected-step retry, the rule's record-only info
                         trace_scheme_rules=str(getattr(me, 'rules_v', '')), trace_skip=str(L.get('skip', '')), trace_slow_so_far=int(L.get('slow', 0)),
                         trace_retry_start=(str(getattr(me, '_retry_start', '')) if L.get('att', ['main'])[0] == 'retry' else ''),
                         trace_stop_info=(json.dumps(L['stop_info'], default=str) if isinstance(L.get('stop_info'), dict) else ''))
                rec['passes'].append(r); cur['prev'] = r
                if shadow and mode == 'picard':
                    phi = L['u_k'] + L['dup']; cur['rows'].append(r); cur['cands'].append((phi, np.array(L['u'], dtype=float, copy=True)))
                    if by and not cur['done']:
                        cur['done'] = True; _shadow_fill(cur['rows'], cur['cands'], L, phi if drop else L['u'], 'accepted state')
                        cur['rows'], cur['cands'] = [], []
            elif n == ln['rate']:
                L = frame.f_locals
                rec['rates'].append(dict(step=cur['step'], attempt=cur['attempt'], k=int(L['it']), rho=_fnum(L['rho']), picard_rate=_fnum(L['picard_rate']),
                                         over=bool(_fnum(L['rho']) > _fnum(L['picard_rate'])), d_norm=_fnum(L['ndp']), d_prev=_fnum(L['nd_prev']),
                                         refreshed_so_far=int(L['refreshed']), outcome='ok' if not _fnum(L['rho']) > _fnum(L['picard_rate']) else 'over', exception='', first_step=cur['first']))
            elif n == ln['rate_post']:
                L = frame.f_locals; rho = _fnum(L['rhoD'])
                rec['rates'].append(dict(step=cur['step'], attempt=cur['attempt'], k=int(L['it']), rho=rho, picard_rate=_fnum(L['picard_rate']), over=bool(rho > _fnum(L['picard_rate'])),
                                         d_norm=_fnum(L['ndp']), d_prev=_fnum(L['nd_prev']), refreshed_so_far=int(L['refreshed']), outcome='ok' if not rho > _fnum(L['picard_rate']) else 'over',
                                         exception='', first_step=cur['first'], test='post-net |D_k|/|D_k-1|'))
            elif n in ln['refresh']:
                if rec['rates'] and rec['rates'][-1]['step'] == cur['step']: rec['rates'][-1]['outcome'] = 'refresh'
            elif n in ln['slow']:
                if rec['rates'] and rec['rates'][-1]['step'] == cur['step']: rec['rates'][-1]['outcome'] = 'slow_pass'
        elif event == 'exception':
            et, ev = arg[0], arg[1]; msg = f'{getattr(et, "__name__", str(et))}: {str(ev)[:120]}'
            if not cur['exc'] or cur['exc'][-1] != msg: cur['exc'].append(msg)
            if rec['rates'] and rec['rates'][-1]['step'] == cur['step'] and rec['rates'][-1]['outcome'] == 'over': rec['rates'][-1].update(outcome='raise', exception=msg)
            # 25 Oct: a _PredFallback carries no message; its cause is the scheme's own record self._fb_reason (('rate', pass, rho) or
            # ('exc', text)), set just before the raise (read only)
            fbr = repr(getattr(frame.f_locals.get('self'), '_fb_reason', None)) if getattr(et, '__name__', '') == '_PredFallback' else ''
            if rec['passes'] and rec['passes'][-1]['step'] == cur['step'] and not rec['passes'][-1]['exception']:
                rec['passes'][-1]['exception'] = msg; rec['passes'][-1]['reject'] = reject_reason(msg)     # the attempt's end: why it was rejected
                rec['passes'][-1]['fb_reason'] = fbr
            if shadow and cur['rows'] and not cur['done']:      # a failing attempt: the shadow from its last finite Picard candidate
                cur['done'] = True; v0 = next((c[0] for c in reversed(cur['cands']) if np.all(np.isfinite(c[0]))), None)
                if v0 is not None: _shadow_fill(cur['rows'], cur['cands'], frame.f_locals, v0, 'failed attempt: last finite Phi(u_k)')
                cur['rows'], cur['cands'] = [], []
        return local
    def glob(frame, event, arg):
        if event == 'call' and frame.f_code.co_name == 'corrections' and os.path.normcase(os.path.abspath(frame.f_code.co_filename)) == fname:
            cur['attempt'] += 1; cur['rows'], cur['cands'], cur['done'] = [], [], False; return local
        return None
    stp = s.step
    def step(t, h):
        cur['step'] += 1; cur['attempt'] = -1; cur['exc'] = []; cur['first'] = s.e_prev is None
        c0 = {k: int(getattr(s.c, k)) for k in ('nsubfb', 'nLrefresh', 'nfirstest', 'nnewton', 'npicard')}; ep0 = s.e_prev
        try: u = stp(t, h)
        finally:
            dv = {k: int(getattr(s.c, k)) - c0[k] for k in c0}; sp = [x for x in rec['passes'] if x['step'] == cur['step']]
            rec['steps'].append(dict(step=cur['step'], t=float(t), h=float(h), e_prev_in=_fnum(ep0), first_step=bool(cur['first']), first_est=dv['nfirstest'],
                                     attempts=cur['attempt'] + 1, passes=dv['nnewton'], picard=dv['npicard'], fallback=dv['nsubfb'], Lrefresh=dv['nLrefresh'],
                                     stop_pass=(sp[-1]['k'] if sp and sp[-1]['stopped'] else -1), stop_by=(sp[-1]['stop_by'] if sp else ''),
                                     penalty_passes=sum(1 for x in sp if x['base_ok'] and x['nn2_ok'] is False), exceptions=' | '.join(cur['exc']),
                                     rejects='|'.join(x['reject'] for x in sp if x.get('reject'))))
        return u
    s.step = step
    return rec, (lambda: sys.settrace(glob)), (lambda: sys.settrace(None))

def _cell_setting(c):
    """(family, kwargs) of a cell dict(group, M, Nt, label): the group's setting at M whose run label at Nt is the label"""
    from ..Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    from ...io.naming import run_label
    for f, kw, _ in E.group_settings(c['group'], int(c['M']), None, 'ladder'):
        if run_label(splits.make_equation(f, kw), Nt=int(c['Nt'])) == c['label']: return f, kw
    raise KeyError(f"cell {c['group']} M={c['M']} Nt={c['Nt']}: label {c['label']} not among the group's settings")

def trace_unit(key, scheme, opts, cell):
    """one (arm, cell): untraced run + traced run (fresh integrators) -> dict(run=row, passes, rates, steps)"""
    from ..Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    from ...benchmark import protocols as PR, group as BG
    f, kw = _cell_setting(cell); Nt = int(cell['Nt']); cid = cell_id(cell['group'], cell['label'])
    def build():
        eq = splits.make_equation(f, kw); st = E._ref_guard(eq)
        s = REGISTRY[scheme](eq, backend=PR.BACKEND, **dict(opts)); BG.torch_threads1(); return eq, s, st
    eq0, s0, _ = build(); u0, fail0, _ = E._advance(s0, eq0, 'ladder', Nt)
    eq, s, refst = build(); rec, on, off = attach_v3_trace(s)
    on()
    try: u, fail, _ = E._advance(s, eq, 'ladder', Nt)
    finally: off()
    c0, c1 = SP.counter_values(s0.c), SP.counter_values(s.c)
    if c1.get('npicard', 0) > 0 and not rec['passes']: raise RuntimeError('trace anchors matched no pass (rhem3 source changed under the run?): unit refused, no rows dropped silently')
    same = ((u is None and u0 is None) or (u is not None and u0 is not None and np.array_equal(u, u0))) and c0 == c1 and fail == fail0 and s0.c.led.counts == s.c.led.counts
    err, rs = math.nan, 'ok'
    if u is None: err = math.inf
    else:
        try: err = float(rel_err(u, PR.error_ref(eq, eq.T)))
        except E.NoReference: rs = 'no_ref'
    run = dict(cell=cid, group=cell['group'], label=cell['label'], family=f, M=int(cell['M']), Nt=Nt, arm=key, scheme=scheme, arm_opts=json.dumps(dict(opts)),
               err=err, ref_status=rs, ref_source=refst, stable=bool(u is not None and np.isfinite(err) if rs == 'ok' else u is not None), fail=fail, trace_same=bool(same),
               **{k: c1.get(k) for k in GUARDS if k in c1}, n_trace_passes=len(rec['passes']), n_trace_steps=len(rec['steps']),
               penalty_passes=sum(x['penalty_passes'] for x in rec['steps']), commit=INS.git_hash(), node=socket.gethostname())
    from ...benchmark import run_metrics as RM
    run.update(RM.fields(s0))      # the run metrics (benchmark/run_metrics.py, L009) of the UNtraced run; scheme_rules, code sha, options
    tag = dict(cell=cid, arm=key); ids = ('step', 'attempt', 'k')
    pre = lambda x: {(k if (k in ids or k.startswith('trace_')) else 'trace_' + k): v for k, v in x.items()}   # every logged field: trace_*
    return dict(run=run, **{k: [dict(tag, **pre(x)) for x in rec[k]] for k in ('passes', 'rates', 'steps')})

def _trace_unit_star(a):
    try: return trace_unit(*a)
    except Exception as e:
        key, scheme, opts, cell = a
        return dict(run=dict(cell=cell_id(cell['group'], cell['label']), group=cell['group'], label=cell['label'], M=cell.get('M'), Nt=cell.get('Nt'), arm=key,
                             scheme=scheme, arm_opts=json.dumps(dict(opts)), err=math.nan, ref_status='', stable=False, trace_same=False,
                             fail=f'UNIT ERROR {type(e).__name__}: {str(e)[:200]}'), passes=[], rates=[], steps=[])

def _write_rows(p, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols: cols.append(k)
    tmp = p + '.tmp'
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols or ['empty'], restval=''); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p)

def cell_id(group, label):
    """THE join key of a cell, shared by the trace (runs / passes / rates / steps column 'cell') and the full-T rows (evaluate
    _unit column 'cell'): '<group>__<run label>'"""
    return f'{group}__{label}'

def _load_cells(path):
    with open(path) as fh: cells = json.load(fh)
    return cells.get('cells', []) if isinstance(cells, dict) else cells

def cells_not_in_rows(cells, rows_cells):
    """the trace cells (list of dicts) whose (group, M, Nt, label) is not a full-T row cell of rows_cells (list of dicts): such a
    cell has per-pass trace rows but no full-T row to join (job 1903873: 117 of the 175 trace cells of trace_cells_20261023.json,
    sampled from the whole evaluate ladder, are not among the 234 cells of fullT_cells_20261022.json)"""
    have = {(c['group'], int(c['M']), int(c['Nt']), c['label']) for c in rows_cells}
    return [c for c in cells if (c['group'], int(c['M']), int(c['Nt']), c['label']) not in have]

def trace_cells(arms_spec, cells_path, out, workers=1, rows_cells=None):
    """every arm on every cell (json list of dict(group, M, Nt, label[, why])) -> <out>/csv/{runs,passes,rates,steps}.csv,
    <out>/json/meta.json. Returns the exit code: 0 ok, 3 a traced run differed from its untraced twin, 2 a unit failed to run.
    rows_cells: a full-T cell json (fullT_cells_*.json); when given, every trace cell must be one of its cells (else exit 2 before
    any run), so every traced cell joins its full-T row on 'cell' (cell_id)"""
    from ..Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    arms = E.parse_arms(arms_spec); _v3_lines()            # the anchors: snapshot (and checked) before any unit or worker
    with open(cells_path) as fh: cells = json.load(fh)
    if isinstance(cells, dict): cells = cells.get('cells', [])
    if not cells: raise SystemExit(f'trace-cells: no cell in {cells_path}')
    if rows_cells is not None:
        miss = cells_not_in_rows(cells, _load_cells(rows_cells))
        if miss:
            print(f'FAILED trace-cells: {len(miss)} of {len(cells)} trace cells are not full-T cells of {rows_cells} (no row to join), '
                  f'e.g. {miss[0]["group"]} {miss[0]["label"]}', flush=True); return 2
    try:
        for c in cells: _cell_setting(c)                   # every cell must resolve before any run
    except KeyError as e: print(f'FAILED trace-cells: {e}', flush=True); return 2
    units = [(k, sc, o, c) for c in cells for k, (sc, o) in arms.items()]
    print(f'trace-cells: {len(cells)} cells x {len(arms)} arms = {len(units)} units, workers {workers} -> {out}', flush=True)
    res = []
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for r in pool.imap_unordered(_trace_unit_star, units): res.append(r); _say(r)
    else:
        for u in units: r = _trace_unit_star(u); res.append(r); _say(r)
    os.makedirs(os.path.join(out, 'csv'), exist_ok=True); os.makedirs(os.path.join(out, 'json'), exist_ok=True)
    key = lambda r: (r['cell'], list(arms).index(r['arm']) if r['arm'] in arms else 99)
    runs = sorted([r['run'] for r in res], key=key)
    _write_rows(os.path.join(out, 'csv', 'runs.csv'), runs)
    for name in ('passes', 'rates', 'steps'):
        _write_rows(os.path.join(out, 'csv', f'{name}.csv'), [x for r in sorted(res, key=lambda r: key(r['run'])) for x in r[name]])
    bad_run = [r for r in runs if str(r.get('fail', '')).startswith('UNIT ERROR')]; bad_same = [r for r in runs if not r.get('trace_same') and r not in bad_run]
    meta = dict(arms=arms_spec, cells=cells_path, n_cells=len(cells), n_units=len(units), unit_errors=len(bad_run), trace_differs=len(bad_same),
                commit=INS.git_hash(), node=socket.gethostname(), anchors=dict(pass_line=V3_PASS_LINE, rate_line=V3_RATE_LINE, refresh_prefix=V3_REFRESH_PREFIX))
    with open(os.path.join(out, 'json', 'meta.json'), 'w') as fh: json.dump(meta, fh, indent=1)
    for r in bad_run: print(f"FAILED unit {r['arm']} {r['cell']}: {r['fail']}", flush=True)
    for r in bad_same: print(f"FAILED trace changed the run: {r['arm']} {r['cell']}", flush=True)
    print(f'trace-cells: {len(units)} units, {len(bad_run)} unit errors, {len(bad_same)} traced runs not identical to the untraced run -> {out}', flush=True)
    return 2 if bad_run else (3 if bad_same else 0)

def _say(r):
    x = r['run']; print(f"  {x['arm']:10s} {x['cell'][:90]} err={_fnum(x.get('err')):.3e} fb={x.get('nsubfb', '')} passes={x.get('nnewton', '')} same={x.get('trace_same')} {x.get('fail') or ''}", flush=True)

def ml_vs_exact(u_ml, u_ex):
    """||u_ML(T) - u_exact(T)||_2 / ||u_exact(T)||_2 (nan when either state is missing or non-finite)"""
    if u_ml is None or u_ex is None or u_ml.size == 0 or u_ex.size == 0 or not (np.all(np.isfinite(u_ml)) and np.all(np.isfinite(u_ex))): return math.nan
    return float(np.linalg.norm(u_ml - u_ex) / np.linalg.norm(u_ex))

TABLE_COLS = ('family', 'Nt', 'arm', 'scheme', 'arm_opts', 'predictor', 'estimator', 'picard_rate', 'theta', 'dt', 'T', 'err_ML_vs_exact', 'err_arm_vs_exact', 'err_vs_radau', 'stable', 'reason',
              'Cmeas', 'Cmeas_start', 'Cmeas_nostart', 'Cmeas_input_nostart', 'Cmeas_nostart_noinput', 'Cwall', 'Cwall_nostart', 'wall', 'wall_start', 'wall_nostart', 'wall_min', 'wall_nostart_min',
              'wall_instr', 'passes_per_step', 'picard_per_step', 'npredfb', 'nmloff', 'nsubfb', 'nrej', 'nstartrej', 'ninadm', 'nfail',
              'pred_used', 'pred_calls', 'est_used', 'nsteps',
              'nf', 'nft', 'nJ', 'nL', 'nS', 'nSJ', 'nlin', 'nphi', 'nNN', 'nMAC', 'nfeat', 'nfft', 'nrfft', 'nS_in_phi',
              'nf_start', 'nJ_start', 'nL_start', 'nS_start', 'nNN_start', 'nfeat_start',
              'us_per_f', 'us_per_ft', 'us_per_J', 'us_per_L', 'us_per_S', 'us_per_SJ', 'us_per_lin', 'us_per_phi', 'us_per_NN', 'us_per_feat', 'us_per_fft',
              't_other_s', 'timer_coverage', 'same_as_instrumented', 'repeats', 'est_net', 'pred_net', 'backend', 'jac_bw', 'stop_bound', 'threads', 'node', 'cpu_model', 'gpu_type', 'commit', 'slurm_job', 'params')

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
            if 'exact' in st:
                b = st['exact'][0]
                for an, (a, _) in st.items():
                    if int(a['Nt']) != int(b['Nt']) or float(a['T']) != float(b['T']) or int(a['M']) != int(b['M']):
                        raise SystemExit(f"{fam} pr {pr}: {an} and exact rows differ in Nt/T/M ({a['Nt']}/{a['T']}/{a['M']} vs {b['Nt']}/{b['T']}/{b['M']})")
            e = ml_vs_exact(st['ML'][1], st['exact'][1]) if ('ML' in st and 'exact' in st) else math.nan
            rp = os.path.join(_dir('npz'), f'ref__{fam}.npz'); uref = None
            if os.path.exists(rp):
                z = np.load(rp); uref = z['u']
                for r_, _ in st.values():
                    if not (int(z['M']) == int(r_['M']) and float(z['T']) == float(r_['T'])): raise SystemExit(f'{rp}: reference M/T {int(z["M"])}/{float(z["T"])} != run {r_["M"]}/{r_["T"]}')
            for arm in ARMS:
                if arm not in st: continue
                r, u = st[arm]; r['err_ML_vs_exact'] = e
                r['err_arm_vs_exact'] = ml_vs_exact(u, st['exact'][1]) if 'exact' in st else math.nan      # this row's arm vs the exact arm (0 on the exact row)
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
    if cmd in ('run', 'probe', 'trace', 'trace-cells') and any(os.environ.get(v, '') != '1' for v in INS.THREAD_VARS):
        raise SystemExit('threads must be 1: export OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1')
    if cmd == 'run':
        fam, arm, pr = pos[0], pos[1], float(pos[2])
        if fam not in FAMILIES or arm not in ARMS: raise SystemExit(f'family in {FAMILIES}, arm in {tuple(ARMS)}')
        r, _ = run(fam, arm, pr, kv.get('Nt'))
        print(f"{fam} {arm} pr={pr:g} Nt={r['Nt']} stable={r['stable']} err_radau={r['err_vs_radau']:.3e} Cmeas={r['Cmeas']:.1f} "
              f"(start {r['Cmeas_start']:.1f}) wall={r['wall']:.3f}s pred_used={r['pred_used']} est_used={r['est_used']} cov={r['timer_coverage']}", flush=True)
    elif cmd == 'trace':
        m = trace(pos[0], pos[1], float(pos[2]), kv.get('Nt'))[0]; print('trace', json.dumps(m), flush=True)
    elif cmd == 'trace-cells':     # the v3 stop-rule trace: --arms SPEC --cells JSON --out DIR [--workers N]
        o = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
        if not (o('--arms') and o('--cells') and o('--out')): raise SystemExit('trace-cells: --arms, --cells and --out are required')
        os.environ.setdefault('HOI_REF_NOBUILD', '1')
        raise SystemExit(trace_cells(o('--arms'), o('--cells'), os.path.abspath(o('--out')), int(o('--workers', 1)), rows_cells=o('--rows-cells')))
    elif cmd == 'ref': reference(pos[0]); print('ref', pos[0], 'done', flush=True)
    elif cmd == 'probe': print('CHOSEN', pos[0], probe(pos[0])[0])
    elif cmd == 'table': print(table())
    else: raise SystemExit(__doc__)

try: _v3_lines()            # snapshot the trace anchors at import, from the rhem3 just loaded (trace_cells re-checks; units hard-fail)
except Exception: pass

if __name__ == '__main__': main(sys.argv[1:])
