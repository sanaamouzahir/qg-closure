"""breakeven_job.py -- 1-D cost break-even: plain Picard vs Picard + NN2 vs Newton, per (case, dt, step) (spec
results/mseas_fetch_20261029/spec/COST_BREAKEVEN_1D_spec.md v1 + the supervisor's rulings of 29 Oct: Newton = the full-Jacobian
Newton-Krylov of the convergence plots only; the EXTENDED case set; several main steps per cell). CPU only, one mseas job.

REUSED, never re-implemented (L011): the cells, the record listener and the fit rule of ml/nn2_1d_iteration_convergence_plots
(itconv_job: gen_cells, C0_CELLS, listen_steps, _attempt0, asymptotic_fit), the recorder / step map / Newton-Krylov of g7rec_data
(make_scheme, Recorder, main_map, nk_root, _safe_nk, _gmres, _fd_jv), csc_check.advance / check_net, the cost convention of
benchmark/group.ledger_cost_fields (nofeat_nobk_arith_v1: Cmeas in f-equivalents, feature builds and bookkeeping excluded, the
net forward at its arithmetic price), benchmark/prices.append_missing (only on this job's COPY of the shared price tables).
The package is the itconv folder's pinned tree (721cff9d + patched rhem2.py): the scheme of the convergence plots.

STAGES (one `run`; each writes under the job's log folder work/, which is internal):
  select   the 70 generalisation cells, plain Picard (arm 'base', rules g7), recorded WITHOUT arrays. A cell is HIGH-q when
           (pre-registered, 29 Oct) plain Picard has an attempt rejected by a pass rate > 1 (n_reject_rate_gt1 > 0), or rejected
           at the 60-pass cap (n_reject_pass_cap > 0), or q_map >= Q_SELECT = 0.9, where q_map = median over main-step attempts
           of the median over passes k >= 1 of |d_k| / |d_{k-1}| (the q_map of results/mseas_fetch_20261027/PLOT_PLAN_q_gt_1.md).
           The 3 C0 cells of the convergence plots are always in. Every cell's values: SELECTION.md.
  record   the selected cells, Picard + NN2 arm (in-loop n2_v3_loop1, D_k stop, gate q_Phi > 0.2, rules g7), every pass array.
  measure  per selected cell, STEPS_PER_CELL = 4 main steps spread over the run (np.linspace(0, S - 1, 4), unique); on each step
           the history is the NN2 arm's own, so all three methods solve the SAME step map G (ml/nn2/stepmap, L rebuilt at the
           iterate, production's primitives on a private scheme) from the SAME start u_0 (the step's predictor = pass 0 of attempt 0):
             Picard          u_{k+1} = G(u_k), 60 passes (= production's plain-Picard pass; no stop / reject rule applied)
             Picard + NN2    production's recorded iterates of attempt 0, then its accepted state
             Newton          g7rec_data.nk_root iterates (iterate j = nk_root with NK_MAX_NEWTON = j: the convergence plots' series)
           u* = ONE root shared by all series: nk_root from 3-5 starts, >= 3 must converge and agree to 1e-8 (1 + |u*|).
           e_k = |u_k - u*|_2, raw units. Per-pass costs, COUNTED on the ledger of the private scheme (exact integer counts):
             c_P   one Picard pass = StepMap.d(u) (L(u) formed, E^-1 set up, r, G) + the update axpy production charges
             c_PN  c_P + the net pass: feature build (component feat: EXCLUDED, its amount shown) + net forward + scale + axpy
                   (the rhem3 v3-net pass lines, called here on the recorded inputs; the correction must equal the recorded c_k)
             c_N0, c_N,j   nk_root run once instrumented: c_N0 = the residual at u_0 (one map evaluation + F = u - G); iteration j =
                   GMRES (each Krylov vector = one forward-difference JVP = one map evaluation + norm, 2 axpy, scale; MGS
                   orthogonalisation dot / axpy, norm, scale, gmres_small[m] per Arnoldi step; x = V y) + its line-search map
                   evaluations (2 axpy each). nk_root's numpy vector algebra has no ledger: those charges are added here, one key per
                   operation it performs (documented in newton_instrumented). The trailing |G(u*) - u*| report evaluation is
                   bookkeeping: excluded, its amount shown. No Jacobian is assembled, nothing is factorised, nothing is reused.
           Wall (seconds): time.perf_counter, single thread (OMP/MKL/OPENBLAS 1, torch 1 thread), WALL_WARM warm-up calls then
           the median of WALL_REPS timed calls (Picard pass; net feature build; net forward); Newton: the instrumented run repeated
           NEWTON_REPS times, per iteration the median. Measured inside the worker processes of the pool (one per core).
  price    every count set priced with group.ledger_cost_fields against this job's copy of the shared price tables (missing
           primitive keys appended to the COPY by prices.append_missing; the shared tables are sha256-checked by the job script).
  report   BREAKEVEN.md (per (case, dt, step) + per (case, dt) summary), per_pass_costs.csv, breakeven.json, CAPTIONS.md, PNG.

  python breakeven_job.py preflight --root D --price-src DIR [--tiny]
  python breakeven_job.py run --root D --job-id ID --price-src DIR [--workers W] [--cells a,b] [--tiny]
  python breakeven_job.py report --root D --job-id ID --price-dir DIR [--tiny]      (re-price + re-plot an existing job's work/)
  python breakeven_job.py --report-only JOB_LOG_DIR --out OUT [--price-dir DIR]  (the same from a FETCHED job_<id>/ folder, read only;
        every output under OUT/{png,csv,json,log}; the re-priced costs are checked against the job's own ledger sidecars)
Exit: 0 every check PASS; 1 a check / item failed (the rest written, flagged); 2 refused."""
import os, sys, json, time, math, argparse, socket, datetime, traceback, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN = 'cost_breakeven_picard_vs_picard_nn2_vs_newton'
Q_SELECT = 0.9
STEPS_PER_CELL = 4
PICARD_PASSES = 60
WALL_WARM, WALL_REPS, NEWTON_REPS = 1, 5, 3
NET_MATCH = 1e-8            # recomputed net correction vs the recorded c_k: |a - b| <= NET_MATCH (1e-300 + |b|)
ROOT_UNIQUE, MIN_ROOTS = 1e-8, 3
NEWTON_SERIES_MATCH = 1e-12  # the instrumented nk_root iterates vs the NK_MAX_NEWTON = j series (deterministic: equal)

class Refused(Exception): pass

def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
def _nrm(v): return float(np.linalg.norm(v))
def _dump(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = p + '.tmp'
    with open(tmp, 'w') as f: json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, p)
def _load(p):
    with open(p) as f: return json.load(f)
def ck(counts):          # {(comp, key): n} -> json-safe {'comp|key': n}
    return {f'{c}|{k}': int(n) for (c, k), n in counts.items() if n}
def unck(d): return {tuple(k.split('|', 1)): int(n) for k, n in d.items()}
def delta(after, before): return {k: n - before.get(k, 0) for k, n in after.items() if n - before.get(k, 0)}
def add(a, b):
    out = dict(a)
    for k, n in b.items(): out[k] = out.get(k, 0) + n
    return out

def IJ():
    import itconv_job; return itconv_job

# ------------------------------------------------------------------------------------------------------------- layout
class Layout:
    """R = D/data/comparators/testing (memory hoi-output-tree): R/<png|csv|json>/<MODEL>/<CAMPAIGN>/<arm folder>/<run>/...,
    R/log/<MODEL>/<CAMPAIGN>/job_<id>/ (work/ = recorded runs, per-item measurements: internal)"""
    def __init__(self, root, job_id):
        from HighOrderIntegration.benchmark import arm_tree as AT
        self.AT = AT; self.D = os.path.abspath(root); self.R = os.path.join(self.D, 'data', 'comparators', 'testing')
        self.camp = AT.campaign_path(CAMPAIGN); self.job = str(job_id)
    def log(self): return self.AT.log_dir(self.R, self.camp, self.job)
    def work(self, *a): return os.path.join(self.log(), 'work', *a)
    def run_dir(self, cell, arm): return self.work('records', cell, arm)
    def item(self, cell, si): return self.work('measure', f'{cell}__step{int(si)}.json')
    def out(self, typ, run): return self.AT.arm_dir(self.R, typ, self.camp, IJ().ARM_KEY, run)
    def price_copy(self): return self.work('price_tables_copy')
    def wdir(self, *a): return self.work(*a)                     # where the price / report stages WRITE (sidecars, appended keys)
    def outputs_path(self): return os.path.join(self.log(), 'outputs.txt')

def long_path(p):
    """Windows: the \\\\?\\ prefix so paths over MAX_PATH (the fetched job tree) open; elsewhere p unchanged"""
    p = os.path.abspath(p)
    if os.name != 'nt' or p.startswith(chr(92) * 2): return p
    return chr(92) * 2 + '?' + chr(92) + p

class ReportLayout(Layout):
    """--report-only: an EXISTING job log folder (job_<id>/, holding work/) is only READ; every output and every file the price and
    report stages write (ledger sidecars, appended-key record, outputs.txt) goes under OUT: OUT/png/<kind>/*.png + OUT/png/CAPTIONS.md
    + OUT/png/BREAKEVEN.md, OUT/csv/ (BREAKEVEN.md, SELECTION.md, the three csv), OUT/json/breakeven.json, OUT/log/"""
    def __init__(self, log_dir, out_dir):
        self.AT = None; self.D = None; self._log = long_path(log_dir); self.OUT = os.path.abspath(out_dir)
        self.job = os.path.basename(os.path.normpath(log_dir)).replace('job_', '', 1); self.camp = None
    def log(self): return self._log
    def out(self, typ, run): return os.path.join(self.OUT, typ)
    def wdir(self, *a): return os.path.join(self.OUT, 'log', *a)
    def outputs_path(self): return self.wdir('outputs.txt')

# ------------------------------------------------------------------------------------------------------------- record
def record(args):
    """one (cell, arm) recorded run (itconv_job.record_one's recipe, written into THIS job's tree) -> (cell, arm, error text)"""
    c, arm, root, job_id, arrays = args; t0 = time.time()
    try:
        import torch; torch.set_num_threads(1)
        import g7rec_data as GD, csc_check as CSC
        from HighOrderIntegration.ml.training import splits
        from HighOrderIntegration.io.naming import run_label
        L = Layout(root, job_id); d = L.run_dir(c['cell'], arm)
        if os.path.exists(os.path.join(d, 'meta.json')): return c['cell'], arm, ''       # resumable
        eq = splits.make_equation(c['family'], c['kw']); net = IJ().NET if arm == 'net' else None
        prec = []; s, spec = GD.make_scheme(eq, IJ().RULE, net, prec)
        rec = GD.Recorder(s, store_kmax=None if arrays else -1, store_ramp=False); s.opts['nn2_recorder'] = rec; s.opts['ramp_recorder'] = rec
        steps = []; IJ().listen_steps(s, steps)
        u, t_end, fail = CSC.advance(s, eq, c['Nt']); rec.finish(); counts = rec.write(d); rs = s._rs
        meta = dict(cell=c['cell'], group=c['group'], family=c['family'], kw=c['kw'], M=c['M'], Nt=c['Nt'], arm=arm, spec=spec,
                    rules_v=s.rules_v, label=run_label(eq, Nt=c['Nt']), T=float(eq.T), dt=float(eq.T) / c['Nt'], t_end=t_end, fail=fail,
                    finished=u is not None, steps=steps, recorder=counts, **{k: int(getattr(rs, k)) for k in IJ().REJ_KEYS},
                    arrays=bool(arrays), tiny=bool(c.get('tiny')), host=socket.gethostname(), utc=utc(), wall_s=time.time() - t0)
        _dump(os.path.join(d, 'meta.json'), meta)
        return c['cell'], arm, ''
    except Exception as e:
        return c['cell'], arm, f'{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}'

def q_values(z, meta):
    """(q_map, rho_max, n_attempts) of a plain-Picard recording: q_map = median over main-step attempts of the median over k >= 1
    of rho_d = |d_k| / |d_{k-1}| (base: the applied update is d); rho_max = the largest rho_d of any main pass"""
    main = z['substep'] == 0; meds = []; allr = []
    keys = sorted({(int(a), int(b)) for a, b in zip(z['step'][main], z['attempt'][main])})
    for si, ai in keys:
        sel = main & (z['step'] == si) & (z['attempt'] == ai) & (z['k'] >= 1)
        r = [float(x) for x in z['rho_d'][sel] if np.isfinite(x)]
        if r: meds.append(float(np.median(r))); allr += r
    return (float(np.median(meds)) if meds else float('nan'), max(allr) if allr else float('nan'), len(keys))

def select_rule(meta, qmap):
    why = []
    if meta.get('n_reject_rate_gt1', 0) > 0: why.append(f"pass rate > 1 rejected {meta['n_reject_rate_gt1']} attempt(s)")
    if meta.get('n_reject_pass_cap', 0) > 0: why.append(f"60-pass cap rejected {meta['n_reject_pass_cap']} attempt(s)")
    if np.isfinite(qmap) and qmap >= Q_SELECT: why.append(f'q_map {qmap:.3f} >= {Q_SELECT}')
    return why

def steps_of(n_steps):
    if n_steps <= 0: return []
    return sorted({int(round(x)) for x in np.linspace(0, n_steps - 1, min(STEPS_PER_CELL, n_steps))})

# ------------------------------------------------------------------------------------------------------------- timing
def wall_median(fn, warm=WALL_WARM, reps=WALL_REPS):
    for _ in range(warm): fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), [float(t) for t in ts]

# ------------------------------------------------------------------------------------------------------------- Newton
def newton_instrumented(sm, u0, adm, n_vec, light=False):
    """g7rec_data.nk_root(sm.G, u0, adm) run ONCE with listeners on its two numpy kernels (_gmres, _fd_jv) and on the map:
    the iterates and arithmetic are untouched (the wrappers call the originals and only read the clock / add ledger charges).
    Charges ADDED for nk_root's own vector algebra (it has no ledger), in the private scheme's ledger:
      component 'newton': per JVP (_fd_jv order 1): norm(v), axpy (u + e v), axpy (G - Gu), scale (/ e), axpy (the matvec v - J v);
                          per map evaluation outside a JVP: axpy (F = u - G) and, after the first, axpy (u + lam dx)
      component 'gmres' : start norm + scale (V_0 = b / |b|); Arnoldi step k (k = 0 .. kk-1): (k + 1) dot + (k + 1) axpy (MGS),
                          norm + scale (V_{k+1}), gmres_small[m=k+1] (Givens); then kk axpy (x = V^T y). (The triangular solve is
                          not priced, as solvers.gmres_charges does not price scipy's.)
    light=True (the wall repeats): no ledger copies and no charges inside the timed intervals, only the clock (review 29 Oct: the
    copies would bias Newton's wall upward against Picard's); counts are then empty.
    Returns dict(u, its, ok, c0 counts, per-iteration counts, trailing (bookkeeping) counts, t0 wall, per-iteration walls)."""
    import g7rec_data as GD
    led = sm.s.c.led; key = lambda k: f'{k}[n={int(n_vec)}]'
    marks = []; calls = []; st = dict(jv=0, outside=0)
    og, oj = GD._gmres, GD._fd_jv
    def ch(comp, k, n=1):
        if n and not light:
            with led.component(comp): led.charge(k, int(n))
    def gm(matvec, b, rtol, maxit):
        marks.append((time.perf_counter(), {} if light else dict(led.counts)))
        x, kk, est = og(matvec, b, rtol, maxit)
        if not light and _nrm(b) > 0:
            ch('gmres', key('norm')); ch('gmres', key('scale'))
            for k in range(kk):
                ch('gmres', key('dot'), k + 1); ch('gmres', key('axpy'), k + 1); ch('gmres', key('norm')); ch('gmres', key('scale'))
                ch('gmres', f'gmres_small[m={k + 1}]')
            ch('gmres', key('axpy'), kk)
        return x, kk, est
    def jv(Gm, u, Gu, v, order):
        st['jv'] += 1
        try: out = oj(Gm, u, Gu, v, order)
        finally: st['jv'] -= 1
        ch('newton', key('norm')); ch('newton', key('axpy'), 3); ch('newton', key('scale'))
        return out
    def Gw(u):
        s0 = {} if light else dict(led.counts); t0 = time.perf_counter(); out = sm.G(u); t1 = time.perf_counter(); inside = st['jv'] > 0
        if not inside:
            ch('newton', key('axpy'), 1 if st['outside'] == 0 else 2); st['outside'] += 1
        if calls: calls.pop()                     # only the last call is ever needed (the trailing report evaluation)
        calls.append(dict(inside=inside, s0=s0, s1={} if light else dict(led.counts), t0=t0, t1=t1, after_mark=len(marks)))
        return out
    GD._gmres, GD._fd_jv = gm, jv
    s_start = {} if light else dict(led.counts); t_start = time.perf_counter()
    try: u, its, res, ok = GD.nk_root(Gw, u0, adm)
    finally: GD._gmres, GD._fd_jv = og, oj
    t_end = time.perf_counter(); s_end = {} if light else dict(led.counts)
    trail = {}; t_trail = 0.0
    if ok and calls and not calls[-1]['inside'] and calls[-1]['after_mark'] == len(marks):
        trail = delta(calls[-1]['s1'], calls[-1]['s0']); t_trail = calls[-1]['t1'] - calls[-1]['t0']
        s_end = _sub(s_end, trail)
        t_end -= t_trail
    pts = [(t_start, s_start)] + marks + [(t_end, s_end)]
    c0 = delta(pts[1][1], pts[0][1]); t0w = pts[1][0] - pts[0][0]
    per = [delta(pts[j + 1][1], pts[j][1]) for j in range(1, len(pts) - 1)]
    tw = [pts[j + 1][0] - pts[j][0] for j in range(1, len(pts) - 1)]
    return dict(u=np.array(u, float), its=int(its), ok=bool(ok), res=float(res), c0=c0, per=per, trail=trail, t0=t0w, tper=tw, t_trail=t_trail)

def _sub(a, b):
    return {k: a.get(k, 0) - b.get(k, 0) for k in set(a) | set(b) if a.get(k, 0) - b.get(k, 0)}

# ------------------------------------------------------------------------------------------------------------- measure
_NETS = {}

def net_scheme(c, eq):
    """a private Picard + NN2 scheme (never advanced) whose _feat / _nn_infer / ledger price the net pass"""
    import g7rec_data as GD
    k = c['cell']
    if k not in _NETS:
        s, _ = GD.make_scheme(eq, IJ().RULE, IJ().NET)
        if not getattr(s, '_v3_pass', False): raise RuntimeError(f'{IJ().NET}: not a v3 pass net in this package (the pass lines below are the v3 branch)')
        _NETS.clear(); _NETS[k] = s
    return _NETS[k]

def net_pass(s, u, d, d_prev, un, tn1, h, q):
    """the rhem3 v3-net pass lines (721cff9d rhem3.py 775-782, + the axpy / norm after them): the feature build in 'feat', the forward
    via _nn_infer, scale, du = d + c (axpy), |c| (bookkeeping). Returns the correction c."""
    from HighOrderIntegration.integrators.sanaa.rhem2 import _V
    from HighOrderIntegration.integrators.sanaa.rhem3 import _B
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.features import pass_channels as _pc_v3, velocity_field as _vf_v3
    from HighOrderIntegration.benchmark import ledger as LG
    net, meta = s._ml_pass
    with LG.activate(s.c.led):
        ch, sc = s._feat(lambda: _pc_v3(d, d_prev, u, un, s._diffusivity(u), _vf_v3(s.p, tn1, s.n), h, getattr(s.p, 'dx', 1.0), meta.get('consts'), rate=q))
        corr = sc * s._nn_infer(net, ch)[0]; _V('scale', u.size)
        du = d + corr; _V('axpy', u.size); _B('norm', u.size)
    return corr

def feat_only(s, u, d, d_prev, un, tn1, h, q):
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.features import pass_channels as _pc_v3, velocity_field as _vf_v3
    net, meta = s._ml_pass
    return _pc_v3(d, d_prev, u, un, s._diffusivity(u), _vf_v3(s.p, tn1, s.n), h, getattr(s.p, 'dx', 1.0), meta.get('consts'), rate=q)

def attempt0_arrays(z, si):
    """(idx, U, d, c, u_acc, accepted) of step si, attempt 0, main scheme (itconv_job._attempt0's rows): the iterates u_k, updates d_k,
    net corrections c_k, and the accepted state (None when attempt 0 was rejected or it is not finite)"""
    idx, arow = IJ()._attempt0(z, si)
    g = lambda k: [z[k][arow[int(i)]] for i in idx]
    if not len(idx): return idx, [], [], [], None, False
    acc = bool(z['accepted'][idx[0]]); u_acc = z['step_u_acc'][si] if acc else None
    if u_acc is not None and not np.all(np.isfinite(u_acc)): u_acc = None
    return idx, g('u'), g('d'), g('c'), u_acc, acc

def root_starts(z, si, U, u_acc):
    """the Newton-Krylov starts of the shared-root search, in order"""
    un, um = z['step_un'][si], z['step_um'][si]
    st = [('predictor u_0', U[0]), ('u_n', un), ('2 u_n - u_(n-1)', 2.0 * un - um), ('last Picard + NN2 iterate', U[-1])]
    if u_acc is not None: st.append(('Picard + NN2 accepted state', u_acc))
    return st

def same_start(starts):
    """per start, the index of the first EARLIER start with a bit-identical vector, else None. nk_root is deterministic, so two identical
    starts are one start: counting both would over-state the evidence for a unique root (job 1904679: at step 0 of the N_t = 4 Fisher-KPP
    cells the predictor u_0 IS u_n, bit for bit)"""
    out = []
    for i, (_, v) in enumerate(starts):
        out.append(next((j for j in range(i) if np.array_equal(np.asarray(starts[j][1]), np.asarray(v))), None))
    return out

def root_detail(it, L=None):
    """dict(text, n_starts, n_converged, n_distinct, spread, verdict) of the shared-root search of one measured item, from its 'roots'
    record. Items measured before same_as was recorded (job 1904679): the start vectors are rebuilt from the recorded run (read only)."""
    roots = it.get('roots')
    if roots is None: return None
    same = [r.get('same_as', '?') for r in roots]; src = 'recorded by the measure stage'
    if '?' in same:
        same = ['?'] * len(roots); src = 'not known (the recorded run is not available)'
        if L is not None:
            try:
                import g7rec_data as GD
                z = GD.load_run(L.run_dir(it['cell'], 'net')); _, U, _, _, u_acc, _ = attempt0_arrays(z, int(it['step']))
                st = root_starts(z, int(it['step']), U, u_acc)
                if [n for n, _ in st] == [r['start'] for r in roots]: same = same_start(st); src = 'rebuilt from the recorded run'
                else: src = 'not known (the rebuilt start list differs from the recorded one)'
            except Exception as e: src = f'not known ({type(e).__name__}: {e})'
    conv = [i for i, r in enumerate(roots) if r.get('ok')]
    n_dist = None if any(same[i] == '?' for i in conv) else sum(1 for i in conv if same[i] is None)
    spread = it.get('root_spread', float('nan')); fin = isinstance(spread, (int, float)) and math.isfinite(spread)
    if fin and spread > ROOT_UNIQUE: verdict = 'NOT UNIQUE: two converged starts reached roots farther apart than the tolerance (distinct roots)'
    elif n_dist is not None and n_dist >= MIN_ROOTS and fin: verdict = 'unique (verified)'
    else: verdict = (f'uniqueness NOT VERIFIED: fewer than {MIN_ROOTS} distinct converged starts. No second root was found; '
                     'the evidence for a single root is one independent Newton-Krylov solve')
    def one(i, r):
        s = f"{r['start']}: " + (f"converged in {r['iters']} iterations, residual |G(u*) - u*| {r['res']:.3g}" if r.get('ok') else
                                 (r.get('why') or f"not converged ({r.get('iters', '?')} iterations, residual {r.get('res', float('nan')):.3g})"))
        if same[i] not in (None, '?'): s += f" (bit-identical to the start '{roots[same[i]]['start']}')"
        return s
    text = (f"Root search: {len(roots)} starts; " + '; '.join(one(i, r) for i, r in enumerate(roots)) + '. '
            + f"Converged {len(conv)}, distinct start vectors among them {'unknown' if n_dist is None else n_dist} (identity {src}). "
            + f"Spread of the converged roots max |u*_i - u*_1|_2 / (1 + |u*_1|_2) = {spread:.3g} (tolerance {ROOT_UNIQUE:g}); |u*|_2 = {it.get('ustar_norm', float('nan')):.6g}. "
            + f"Verdict: {verdict}.")
    return dict(text=text, n_starts=len(roots), n_converged=len(conv), n_distinct=n_dist, spread=spread, verdict=verdict, same_as=same)

def measure_step(args):
    """one (cell, main step) -> work/measure/<cell>__step<si>.json (series, counted per-pass costs, walls, checks)"""
    c, si, root, job_id = args
    try:
        import torch; torch.set_num_threads(1)
        import g7rec_data as GD
        from HighOrderIntegration.ml.training import splits
        from HighOrderIntegration.integrators.sanaa.rhem2 import _V
        from HighOrderIntegration.benchmark import ledger as LG
        L = Layout(root, job_id); p_out = L.item(c['cell'], si)
        if os.path.exists(p_out): return c['cell'], si, ''
        eq = splits.make_equation(c['family'], c['kw'])
        z = GD.load_run(L.run_dir(c['cell'], 'net')); meta = _load(os.path.join(L.run_dir(c['cell'], 'net'), 'meta.json'))
        out = dict(cell=c['cell'], group=c['group'], family=c['family'], M=c['M'], Nt=c['Nt'], step=int(si), dt=float(eq.T) / c['Nt'],
                   t=float(z['step_t'][si]), h=float(z['step_h'][si]), label=meta['label'], rules=meta['rules_v'], tiny=bool(c.get('tiny')), checks={})
        idx, U, dd, cc, u_acc, acc = attempt0_arrays(z, si)
        if not len(idx): out['skip'] = 'no attempt-0 pass rows on this step'; _dump(p_out, out); return c['cell'], si, ''
        called = [int(max(z['net_called'][i], 0)) for i in idx]; qin = [float(z['q_in'][i]) for i in idx]
        out['net_attempt0_accepted'] = acc; out['net_reject'] = '' if acc else {v: k for k, v in GD.REJECT_CODES.items()}.get(int(z['reject_code'][idx[0]]), '?')
        sm = GD.main_map(eq, z, si); G = sm.G; adm = sm.p.admissible; n = U[0].size; led = sm.s.c.led
        mm = max(_nrm(G(u) - u - d) / max(_nrm(d), 1e-300) for u, d in zip(U, dd))
        out['map_relerr_max'] = mm; out['checks']['map_check'] = bool(mm <= GD.MAP_TOL)
        # ---- u*: one root from several starts
        starts = root_starts(z, si, U, u_acc); same = same_start(starts)
        roots = []
        for (name, u0), sa in zip(starts, same):
            if not (np.all(np.isfinite(u0)) and adm(u0)): roots.append(dict(start=name, ok=False, why='inadmissible', same_as=sa)); continue
            us, its, res, ok = GD._safe_nk(G, u0, adm); roots.append(dict(start=name, ok=bool(ok), iters=int(its), res=float(res), u=us if ok else None, same_as=sa))
        conv = [r for r in roots if r['ok']]
        n_distinct = sum(1 for r in conv if r['same_as'] is None)        # identical start vectors count once (job 1904679 review)
        if not conv: out['skip'] = 'no Newton-Krylov root from any start'; out['roots'] = [{k: v for k, v in r.items() if k != 'u'} for r in roots]; _dump(p_out, out); return c['cell'], si, ''
        ustar = conv[0]['u']
        spread = max([_nrm(r['u'] - ustar) / (1.0 + _nrm(ustar)) for r in conv[1:]], default=float('nan'))
        spread_abs = max([_nrm(r['u'] - ustar) for r in conv[1:]], default=0.0)
        out['checks']['root_unique'] = bool(n_distinct >= MIN_ROOTS and np.isfinite(spread) and spread <= ROOT_UNIQUE)
        out['root_n_distinct_converged'] = n_distinct
        out.update(root_spread=spread, e_floor=max(10.0 * GD.NK_TOL * (1.0 + _nrm(ustar)), 10.0 * spread_abs), ustar_norm=_nrm(ustar),
                   roots=[{k: v for k, v in r.items() if k != 'u'} for r in roots])
        E = lambda us: [_nrm(u - ustar) for u in us]
        # ---- Picard: the map iterated PICARD_PASSES passes from u_0
        Uc = [np.array(U[0], float)]; stop = f'{PICARD_PASSES} passes'
        with np.errstate(all='ignore'):
            for _ in range(PICARD_PASSES):
                try: v = G(Uc[-1])
                except Exception as ex: stop = f'map failed after {len(Uc) - 1} passes ({type(ex).__name__})'; break
                if not np.all(np.isfinite(v)): stop = f'non-finite after {len(Uc) - 1} passes'; break
                Uc.append(v)
        cm = max([_nrm(Uc[1] - (U[0] + dd[0])) / (1.0 + _nrm(Uc[1]))] if len(Uc) > 1 else [float('inf')])
        out['checks']['picard_first_pass_equals_production'] = bool(cm <= 1e-10)
        # ---- Picard + NN2: production's iterates + its accepted state
        Un = [np.array(u, float) for u in U] + ([np.array(u_acc, float)] if u_acc is not None else [])
        # ---- Newton: the convergence plots' series (iterate j = nk_root with NK_MAX_NEWTON = j)
        Uw = []; old = GD.NK_MAX_NEWTON; newton_ok = False
        try:
            for j in range(old + 1):
                GD.NK_MAX_NEWTON = j
                u, its, res, ok = GD.nk_root(G, U[0], adm)
                if not ok and its < j: break
                Uw.append(np.array(u, float))
                if ok: newton_ok = True; break
        finally: GD.NK_MAX_NEWTON = old
        out['checks']['newton_converged'] = newton_ok
        # ---- costs: Picard pass (counted on the private scheme's ledger; + the update axpy production charges in its pass)
        s0 = dict(led.counts); sm.d(U[0]); cG = delta(dict(led.counts), s0)
        s0 = dict(led.counts)
        with LG.activate(led): _V('axpy', n)
        cP = add(cG, delta(dict(led.counts), s0))
        s0 = dict(led.counts); sm.d(Uc[min(1, len(Uc) - 1)]); s1 = dict(led.counts)
        out['checks']['picard_pass_counts_iterate_independent'] = bool(delta(s1, s0) == cG)
        cyc = [0]
        def one_pass():
            u = Uc[cyc[0] % len(Uc)]; cyc[0] += 1; v = sm.d(u); return u + v
        wP, wP_all = wall_median(one_pass)
        # ---- net pass extra (feature build excluded later by the convention, shown separately)
        s_net = net_scheme(c, eq); nled = s_net.c.led; tn1 = out['t'] + out['h']; un_ = z['step_un'][si]
        cNet = None; cNet_k = -1; cNet_kept = None; nm = 0.0; n_called = 0; wF = wNN = float('nan'); wF_all = wNN_all = []
        for k, (u, d) in enumerate(zip(U, dd)):
            if not called[k]: continue
            dp = None if k == 0 else dd[k - 1]
            s0 = dict(nled.counts); corr = net_pass(s_net, u, d, dp, un_, tn1, out['h'], qin[k]); cnt = delta(dict(nled.counts), s0)
            kept = LG.split_cost(cnt)[0]           # the counted part (feature builds differ between pass 0 and k >= 1: excluded anyway)
            if cNet is None or (k > 0 and cNet_k == 0): cNet, cNet_k = cnt, k
            if cNet_kept is None: cNet_kept = kept
            elif kept != cNet_kept: out['checks']['net_pass_counts_identical'] = False
            nm = max(nm, _nrm(corr - cc[k]) / (1e-300 + _nrm(cc[k]))); n_called += 1
            if n_called == 1:
                net, meta_n = s_net._ml_pass
                chx, _ = feat_only(s_net, u, d, dp, un_, tn1, out['h'], qin[k])
                wF, wF_all = wall_median(lambda: feat_only(s_net, u, d, dp, un_, tn1, out['h'], qin[k]))
                wNN, wNN_all = wall_median(lambda: net.infer(chx))
        out['checks'].setdefault('net_pass_counts_identical', True)
        out['checks']['net_correction_equals_recorded'] = bool(n_called == 0 or nm <= NET_MATCH)
        out['net_correction_relerr_max'] = nm
        # ---- Newton instrumented (counts once; walls: NEWTON_REPS repeats, median per iteration)
        r0 = newton_instrumented(sm, U[0], adm, n); r1 = newton_instrumented(sm, U[0], adm, n)
        runs = [newton_instrumented(sm, U[0], adm, n, light=True) for _ in range(NEWTON_REPS)]     # wall: clock only
        out['checks']['newton_counts_repeatable'] = bool(r1['per'] == r0['per'] and r1['c0'] == r0['c0'] and all(len(r['tper']) == len(r0['tper']) for r in runs))
        k_inst = len(r0['per'])
        ser_ok = bool(r0['ok'] == newton_ok and len(Uw) == k_inst + 1 and _nrm(r0['u'] - Uw[-1]) <= NEWTON_SERIES_MATCH * (1.0 + _nrm(Uw[-1])))
        out['checks']['newton_instrumented_equals_series'] = ser_ok
        tN0 = float(np.median([r['t0'] for r in runs])); tNj = [float(np.median([r['tper'][j] for r in runs])) for j in range(k_inst)] if out['checks']['newton_counts_repeatable'] else r0['tper']
        Dn = lambda us: [_nrm(us[k + 1] - us[k]) for k in range(len(us) - 1)]
        out['series'] = dict(picard=dict(e=E(Uc), D=Dn(Uc), stop=stop), picard_nn2=dict(e=E(Un), net_called=called, accepted_state_appended=u_acc is not None,
                                                                              D=[_nrm(Un[k + 1] - Un[k]) for k in range(len(Un) - 1)],
                                                                              thr=[float(z['thr'][i]) for i in idx]),
                             newton=dict(e=E(Uw), D=Dn(Uw), converged=newton_ok, iterations=len(Uw) - 1))
        out['counts'] = dict(c_P=ck(cP), c_net=ck(cNet or {}), c_N0=ck(r0['c0']), c_N=[ck(x) for x in r0['per']], newton_trailing_report=ck(r0['trail']))
        out['wall'] = dict(c_P=wP, c_P_all=wP_all, feat=wF, feat_all=wF_all, nn_forward=wNN, nn_forward_all=wNN_all, c_N0=tN0, c_N=tNj,
                           newton_trailing_report=float(np.median([r['t_trail'] for r in runs])),
                           protocol=f'time.perf_counter, 1 thread, {WALL_WARM} warm-up + median of {WALL_REPS} (Picard pass, feature build, net forward); '
                                    f'Newton: median per iteration of {NEWTON_REPS} instrumented runs; CPU {socket.gethostname()}')
        out['n_vec'] = n; out['n_net_called'] = n_called
        _dump(p_out, out)
        return c['cell'], si, ''
    except Exception as e:
        return c['cell'], si, f'{type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}'

# ------------------------------------------------------------------------------------------------------------- price
def needed_keys(items):
    """{(family, M): set of every counted key} over every count set of every item (kept, feature-build and bookkeeping charges:
    all are priced, the excluded ones for their explicit columns; the nn keys also carry the timed price C_nn_timed reads)"""
    out = {}
    for it in items:
        if 'counts' not in it: continue
        cs = [it['counts']['c_P'], it['counts']['c_net'], it['counts']['c_N0'], it['counts']['newton_trailing_report']] + it['counts']['c_N']
        for d in cs: out.setdefault((it['family'], int(it['M'])), set()).update(k for (_, k) in unck(d))
    return out

def is_arm_key(k): return k.startswith('nn[') or k.startswith('feat[')

def missing_keys(need, price_dir):
    """({(family, M): [plain primitive keys absent]}, {(family, M): [net / feature keys absent]}, [(family, M) with no table])"""
    from HighOrderIntegration.benchmark import group as GR
    plain = {}; arm = {}; absent = []
    for (fam, M), keys in sorted(need.items()):
        try: tab, _, _ = GR.load_price_table(price_dir, fam, M)
        except GR.PricingError: absent.append((fam, M)); continue
        m = sorted(k for k in keys if k not in tab)
        if [k for k in m if not is_arm_key(k)]: plain[(fam, M)] = [k for k in m if not is_arm_key(k)]
        if [k for k in m if is_arm_key(k)]: arm[(fam, M)] = [k for k in m if is_arm_key(k)]
    return plain, arm, absent

def price_item(it, price_dir, sidecar):
    """per-pass costs of one item in f-equivalents (Cmeas, nofeat_nobk_arith_v1) and wall seconds"""
    from HighOrderIntegration.benchmark import group as GR
    fam, M = it['family'], int(it['M']); rid = f"{it['cell']}_step{it['step']}"
    def pr(d, wall, tag):
        r = GR.ledger_cost_fields(unck(d), fam, M, wall, f'{rid}_{tag}', sidecar, price_dir=price_dir)
        nf = sum(n for k, n in unck(d).items() if k[1] == 'f')
        return dict(f=float(r['Cmeas']), feat_excluded=float(r['C_feat_excluded']), bk_excluded=float(r['C_bookkeeping_excluded']),
                    nn_arith=float(r['C_nn_arith']), n_f=int(nf), coverage=float(r['coverage']), wall=float(wall) if wall is not None else float('nan'))
    w = it['wall']; cnt = it['counts']
    P = pr(cnt['c_P'], w['c_P'], 'picard_pass')
    NETx = pr(cnt['c_net'], (w['nn_forward'] if np.isfinite(w['nn_forward']) else None), 'net_extra') if cnt['c_net'] else None
    N0 = pr(cnt['c_N0'], w['c_N0'], 'newton_setup')
    NJ = [pr(d, tw, f'newton_iter{j}') for j, (d, tw) in enumerate(zip(cnt['c_N'], w['c_N']))]
    TR = pr(cnt['newton_trailing_report'], w['newton_trailing_report'], 'newton_trailing') if cnt['newton_trailing_report'] else None
    return dict(P=P, net=NETx, N0=N0, NJ=NJ, trail=TR, feat_wall=w['feat'])

def analyse(it, pc):
    """curves, k_conv, cost to converge, break-even for one priced item (both units)"""
    import breakeven_core as BC
    s = it['series']; e_t = s['picard_nn2']['e'][-1] if s['picard_nn2']['accepted_state_appended'] else float('nan')
    floor = it['e_floor']
    res = dict(e_target=e_t, e_floor=floor, units={})
    calls = s['picard_nn2']['net_called']
    for unit in ('f', 'wall'):
        cP = pc['P'][unit]; cnet = pc['net'][unit] if pc['net'] else 0.0
        cPN_pass = [cP + (cnet if x else 0.0) for x in calls]
        curves = dict(picard=(0.0, [cP] * (len(s['picard']['e']) - 1)), picard_nn2=(0.0, cPN_pass[:len(s['picard_nn2']['e']) - 1]),
                      newton=(pc['N0'][unit], [x[unit] for x in pc['NJ']][:len(s['newton']['e']) - 1]))
        u = {}
        for m, (c0, c) in curves.items():
            C = BC.cumulative(c0, c); e = s[m]['e'][:len(C)]; k = BC.k_conv(e, e_t)
            u[m] = dict(C=C, c0=c0, c=c, k_conv=k, cost=BC.cost_to_converge(C, k), lowest_e=min([x for x in e if np.isfinite(x)], default=float('nan')),
                        cost_at_target=BC.cost_at_error(e, C, e_t))
            u[m]['identity_ok'] = BC.identity_ok(C, c0, c, k, u[m]['cost'])
        be = BC.breakeven(u['newton']['C'], u['picard_nn2']['cost'])
        cpn_mean = cP + cnet                      # a pass with the net called
        u['breakeven'] = be; u['k_pn_star'] = BC.k_pn_star(u['newton']['cost'], cpn_mean)
        u['ratio_newton_over_pn'] = (u['newton']['cost'] / u['picard_nn2']['cost']) if (np.isfinite(u['newton']['cost']) and np.isfinite(u['picard_nn2']['cost']) and u['picard_nn2']['cost'] > 0) else float('nan')
        u['ratio_newton_over_picard'] = (u['newton']['cost'] / u['picard']['cost']) if (np.isfinite(u['newton']['cost']) and np.isfinite(u['picard']['cost']) and u['picard']['cost'] > 0) else float('nan')
        u['newton_cheaper'] = bool(np.isfinite(u['ratio_newton_over_pn']) and u['ratio_newton_over_pn'] < 1.0)
        res['units'][unit] = u
    ok, rf, rw = BC.same_ranking({m: res['units']['f'][m]['cost'] for m in ('picard', 'picard_nn2', 'newton')},
                                 {m: res['units']['wall'][m]['cost'] for m in ('picard', 'picard_nn2', 'newton')})
    res.update(same_ranking=ok, ranking_f=rf, ranking_wall=rw)
    return res

# ------------------------------------------------------------------------------------------------------------- preflight
def cells_all(tiny, names=None):
    return IJ().gen_cells(tiny, names)

def preflight(a):
    import g7rec_data as GD, csc_check as CSC
    from HighOrderIntegration.integrators.sanaa import rhem3 as R3
    ok = True
    def say(s): print('  ' + s, flush=True)
    L = Layout(a.root, a.job_id or 'DRYRUN')
    say(f'rules {IJ().RULE} = {GD.RULE_TAG[IJ().RULE]}; Picard arm = {GD.arm_spec(IJ().RULE)[2]}; Picard + NN2 arm = {GD.arm_spec(IJ().RULE, IJ().NET)[2]}')
    if GD.RULE_TAG[IJ().RULE] != R3.RULES_G7: say('REFUSE rule tag mismatch'); ok = False
    if not a.tiny:
        try: nt = CSC.check_net(CSC.Layout(a.root, 'x')); say(f'net {IJ().NET}: {nt["dir"]} weights sha256 {nt["sha256"]} = deployed')
        except CSC.Refused as e: say(f'REFUSE {e}'); ok = False
    try:
        cells = cells_all(a.tiny, a.cells.split(',') if a.cells else None)
        say(f'select stage: {len(cells)} generalisation cells (plain Picard, no arrays); always kept: {[x["cell"] for x in IJ().C0_CELLS]}')
        say(f'rule: n_reject_rate_gt1 > 0 or n_reject_pass_cap > 0 or q_map >= {Q_SELECT}; {STEPS_PER_CELL} main steps per selected cell')
    except Exception as e: say(f'REFUSE cells: {e}'); ok = False; cells = []
    src = getattr(a, 'price_src', None) or getattr(a, 'price_dir', None)
    if not a.tiny:
        if not src or not os.path.isdir(os.path.join(src, 'csv')): say(f'REFUSE price tables {src}/csv missing'); ok = False
        else:
            need = sorted({(c['family'], c['M']) for c in cells})
            for fam, M in need:
                p = os.path.join(src, 'csv', f'prices_{fam}_M{M}.csv')
                if not os.path.isfile(p): say(f'REFUSE price table missing: {p}'); ok = False
                elif not os.path.isfile(os.path.join(src, 'json', f'prices_{fam}_M{M}.json')): say(f'REFUSE price json missing for {fam} M{M} (append needs the protocol)'); ok = False
            say(f'price tables: {len(need)} (family, M) tables in {src} (copied into the job folder; missing keys appended to the COPY only)')
    if not os.path.isdir(L.R): say(f'REFUSE results tree {L.R} missing'); ok = False
    elif not os.access(L.R, os.W_OK): say(f'REFUSE {L.R} not writable'); ok = False
    if os.path.exists(L.log()) and a.cmd != 'report': say(f'REFUSE {L.log()} exists (a run of this job id)'); ok = False
    say(f'writes: {L.out("png", "run_<UTC date>_<HHMM>_rules_" + R3.RULES_G7)}/<kind>/*.png + CAPTIONS.md + BREAKEVEN.md')
    say(f'        {L.out("csv", "run_...")}/ (BREAKEVEN.md, SELECTION.md, per_pass_costs.csv), {L.out("json", "run_...")}/breakeven.json')
    say(f'        {L.log()}/ (job log; work/ = recorded runs, per-item measurements, price-table copy, ledger sidecars)')
    return ok

# ------------------------------------------------------------------------------------------------------------- stages
def pool_map(fn, jobs, workers):
    if workers > 1 and len(jobs) > 1:
        from multiprocessing import get_context
        with get_context('spawn').Pool(min(workers, len(jobs))) as pool: return pool.map(fn, jobs, chunksize=1)
    return [fn(j) for j in jobs]

def stage_select(a, L, cells, echo):
    jobs = [(c, 'base', a.root, a.job_id, False) for c in cells]
    jobs.sort(key=lambda j: -(j[0]['M'] * j[0]['Nt']))
    errs = {}
    for cell, arm, err in pool_map(record, jobs, a.workers):
        if err: errs[cell] = err; echo(f'  SELECT RUN FAILED {cell}: {err}')
    import g7rec_data as GD
    c0 = {x['cell'] for x in IJ().C0_CELLS}; rows = []
    for c in cells:
        if c['cell'] in errs: rows.append(dict(cell=c['cell'], c=c, selected=c['cell'] in c0, why=['run failed'], qmap=float('nan'), rho_max=float('nan'), meta={})); continue
        d = L.run_dir(c['cell'], 'base'); m = _load(os.path.join(d, 'meta.json')); z = GD.load_run(d)
        qm, rmax, natt = q_values(z, m); why = select_rule(m, qm)
        if c['cell'] in c0: why = why + ['convergence-plot cell']
        if c['cell'] in set(filter(None, getattr(a, 'also_select', '').split(','))): why = why + ['test selection']
        rows.append(dict(cell=c['cell'], c=c, selected=bool(why), why=why, qmap=qm, rho_max=rmax, n_attempts=natt,
                         meta={k: m.get(k) for k in ('n_reject_rate_gt1', 'n_reject_pass_cap', 'n_reject_slow_cap', 'n_reject_other', 'n_attempts_rejected', 'finished', 'label', 'dt')}))
    _dump(L.work('selection.json'), [{k: v for k, v in r.items() if k != 'c'} for r in rows])
    return [r['c'] for r in rows if r['selected']], rows, errs

def stage_record(a, L, sel, echo):
    errs = {}
    jobs = sorted([(c, 'net', a.root, a.job_id, True) for c in sel], key=lambda j: -(j[0]['M'] * j[0]['Nt']))
    for cell, arm, err in pool_map(record, jobs, a.workers):
        if err: errs[cell] = err; echo(f'  RECORD FAILED {cell}: {err}')
    return errs

def stage_measure(a, L, sel, rec_errs, echo, price_dir=None):
    import g7rec_data as GD
    jobs = []; plan = {}
    for c in sel:
        if c['cell'] in rec_errs: continue
        z = GD.load_run(L.run_dir(c['cell'], 'net')); S = len(z['step_t']); st = steps_of(S); plan[c['cell']] = dict(n_steps=S, steps=st)
        jobs += [(c, si, a.root, a.job_id) for si in st]
    _dump(L.work('measure_plan.json'), plan)
    jobs.sort(key=lambda j: (-(j[0]['M']), j[0]['cell'], j[1]))
    errs = {}
    if jobs and price_dir is not None:
        # PRICING SMOKE (review 29 Oct): one item of the largest M measured and PRICED first (missing keys appended to the copy now),
        # so a pricing failure stops the job within minutes, not after the whole measure stage
        first = jobs[0]; echo(f'== pricing smoke: {first[0]["cell"]} step {first[1]}')
        cell, si, err = measure_step(first)
        if err: errs[(cell, si)] = err; echo(f'  MEASURE FAILED {cell} step {si}: {err}')
        else:
            try: stage_price(a, L, price_dir, echo, only=[L.item(cell, si)]); echo('  pricing smoke PASS')
            except Exception as e: raise Refused(f'pricing smoke failed: {type(e).__name__}: {e}')
    echo(f'== measure {len(jobs)} (cell, step) items, {a.workers} worker(s), {utc()}')
    for cell, si, err in pool_map(measure_step, jobs, a.workers):
        if err: errs[(cell, si)] = err; echo(f'  MEASURE FAILED {cell} step {si}: {err}')
    return plan, errs

def stage_price(a, L, price_dir, echo, append=True, only=None):
    items = []
    paths = only if only is not None else [L.work('measure', f) for f in sorted(os.listdir(L.work('measure')))] if os.path.isdir(L.work('measure')) else []
    for p in paths:
        if p.endswith('.json'): items.append(_load(p))
    need = needed_keys(items); plain, arm, absent = missing_keys(need, price_dir)
    if absent: raise Refused(f'price tables missing for {absent} in {price_dir}')
    app = {}
    if (plain or arm) and not append: raise Refused(f'unpriced keys {plain} {arm}')
    if plain:
        from HighOrderIntegration.benchmark import prices as PRC
        for (fam, M), keys in plain.items():
            echo(f'  append to the COPY prices_{fam}_M{M}: {keys}')
            r = PRC.append_missing(fam, M, price_dir, keys=keys, reason=f'{CAMPAIGN} job {a.job_id}: keys counted by the Picard / Newton pass measurement')
            app[f'{fam}_M{M}'] = dict(added=r.get('added'), extrapolated=r.get('extrapolated'))
    if arm:
        import g7rec_data as GD
        from HighOrderIntegration.benchmark import group as GR
        from HighOrderIntegration.ml.training import splits
        name, opts, spec = GD.arm_spec(IJ().RULE, IJ().NET)
        for (fam, M), keys in arm.items():
            it = next(x for x in items if x['family'] == fam and int(x['M']) == M)
            c = next(x for x in cells_all(bool(it.get('tiny'))) if x['cell'] == it['cell'])
            echo(f'  net / feature keys appended to the COPY prices_{fam}_M{M} (group.price_arm_nets, arm {spec}): {keys}')
            added = GR.price_arm_nets(name, splits.make_equation(c['family'], c['kw']), GR.price_table_path(price_dir, fam, M), opts=opts)
            app.setdefault(f'{fam}_M{M}', {})['arm_keys_added'] = added
    p2, a2, _ = missing_keys(need, price_dir)
    if p2 or a2: raise Refused(f'still unpriced after the appends: {p2} {a2}')
    _dump(L.wdir('price_appended.json'), app)
    out = []
    for it in items:
        it['root_detail'] = root_detail(it, L)
        if 'counts' not in it: out.append(dict(item=it, priced=None, analysis=None)); continue
        pc = price_item(it, price_dir, L.wdir('ledger_sidecars'))
        out.append(dict(item=it, priced=pc, analysis=analyse(it, pc)))
    return out, app

# ------------------------------------------------------------------------------------------------------------- CLI
def run_folder(L):
    from HighOrderIntegration.integrators.sanaa import rhem3 as R3
    now = datetime.datetime.now(datetime.timezone.utc)
    return L.AT.run_folder(now.strftime('%Y-%m-%d'), R3.RULES_G7, now.strftime('%H%M'))

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('cmd', nargs='?', choices=('preflight', 'run', 'report'))
    ap.add_argument('--root', default=None); ap.add_argument('--job-id', default=None); ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--cells', default=None); ap.add_argument('--price-src', default=None); ap.add_argument('--price-dir', default=None)
    ap.add_argument('--report-only', default=None, metavar='JOB_LOG_DIR',
                    help='rebuild every output from an existing job_<id>/ log folder (its work/) WITHOUT measuring; writes only under --out')
    ap.add_argument('--out', default=None, help='--report-only: the output folder (png/, csv/, json/, log/); must not exist')
    ap.add_argument('--tiny', action='store_true', help=argparse.SUPPRESS)        # tests only: M = 32, no deployed-net check, no price-table check
    ap.add_argument('--stop-after', choices=('measure',), default=None, help=argparse.SUPPRESS)   # tests only
    ap.add_argument('--also-select', default='', help=argparse.SUPPRESS)                          # tests only: cells kept whatever the rule says
    a = ap.parse_args(argv)
    echo = lambda s: print(s, flush=True)
    if a.report_only:
        if a.cmd: print('--report-only takes no command', file=sys.stderr); return 2
        if not a.out: print('--report-only needs --out DIR', file=sys.stderr); return 2
        L = ReportLayout(a.report_only, a.out)
        if not os.path.isdir(L.work('measure')): print(f'no {L.work("measure")} (not a job log folder)', file=sys.stderr); return 2
        if os.path.exists(L.OUT): print(f'{L.OUT} exists (choose a new --out)', file=sys.stderr); return 2
        a.job_id = L.job; os.makedirs(L.wdir())
        echo(f'== report-only: reading {L.log()} (never written), writing {L.OUT}')
        return report(a, L, a.price_dir or L.price_copy(), echo, append=False)
    if not a.cmd: print('a command (preflight / run / report) or --report-only is required', file=sys.stderr); return 2
    if not a.root: print('--root required', file=sys.stderr); return 2
    if a.cmd == 'preflight':
        echo('== preflight (writes nothing)'); ok = preflight(a); echo('PREFLIGHT ' + ('PASS' if ok else 'REFUSED')); return 0 if ok else 2
    if not a.job_id: print('--job-id required', file=sys.stderr); return 2
    if a.cmd == 'report':
        L = Layout(a.root, a.job_id)
        if not os.path.isdir(L.work('measure')): print(f'no {L.work("measure")}', file=sys.stderr); return 2
        return report(a, L, a.price_dir or L.price_copy(), echo)
    if not preflight(a): echo('PREFLIGHT REFUSED: nothing runs'); return 2
    L = Layout(a.root, a.job_id); os.makedirs(L.log(), exist_ok=False); echo(f'LOGDIR {L.log()}')
    if a.price_src:
        shutil.copytree(a.price_src, L.price_copy())
        echo(f'price tables copied: {a.price_src} -> {L.price_copy()}')
    cells = cells_all(a.tiny, a.cells.split(',') if a.cells else None)
    t0 = time.time(); echo(f'== select: {len(cells)} cells, plain Picard, {utc()}')
    sel, rows, sel_errs = stage_select(a, L, cells, echo)
    echo(f'== selected {len(sel)} of {len(cells)} cells ({time.time() - t0:.0f} s): ' + ', '.join(c['cell'] for c in sel))
    t0 = time.time(); rec_errs = stage_record(a, L, sel, echo); echo(f'== record done ({time.time() - t0:.0f} s), {len(rec_errs)} failed')
    t0 = time.time()
    try: plan, m_errs = stage_measure(a, L, sel, rec_errs, echo, price_dir=(L.price_copy() if os.path.isdir(L.price_copy()) else None))
    except Refused as e: echo(f'REFUSED: {e}'); return 2
    echo(f'== measure done ({time.time() - t0:.0f} s), {len(m_errs)} failed')
    _dump(L.work('failures.json'), dict(select={k: v for k, v in sel_errs.items()}, record=rec_errs, measure={f'{k[0]}__step{k[1]}': v for k, v in m_errs.items()}))
    if a.stop_after == 'measure': return 0
    rc = report(a, L, L.price_copy(), echo)
    return 1 if (rc or sel_errs or rec_errs or m_errs) else 0

def sidecar_check(L):
    """--report-only, an independent check (L003): the costs re-priced here (same code, the job's own price-table copy) must equal the
    job's own ledger sidecars, key by key, and the counts must be the same. Returns (n compared, [mismatches], [sidecars on one side only])."""
    new_d, old_d = L.wdir('ledger_sidecars'), L.work('ledger_sidecars')
    new = sorted(f for f in os.listdir(new_d) if f.endswith('.json')) if os.path.isdir(new_d) else []
    old = sorted(f for f in os.listdir(old_d) if f.endswith('.json')) if os.path.isdir(old_d) else []
    keys = ('Cmeas', 'C_feat_excluded', 'C_bookkeeping_excluded', 'C_nn_arith', 'C_L_form')
    bad = []; n = 0
    for f in sorted(set(new) & set(old)):
        x_, y_ = _load(os.path.join(new_d, f)), _load(os.path.join(old_d, f)); n += 1
        for k in keys:
            x, y = x_.get(k), y_.get(k)
            if x is None and y is None: continue
            if x is None or y is None or not (x == y or abs(float(x) - float(y)) <= 1e-12 * max(abs(float(y)), 1e-300)): bad.append(f'{f} {k}: re-priced {x!r}, job {y!r}')
        if x_.get('counts_by_component') != y_.get('counts_by_component'): bad.append(f'{f} counts differ')
    return n, bad, sorted(set(new) ^ set(old))

def report(a, L, price_dir, echo, append=True):
    import breakeven_plots as BP
    t0 = time.time(); ro = isinstance(L, ReportLayout)
    try: priced, app = stage_price(a, L, price_dir, echo, append=append)
    except Refused as e: echo(f'PRICE REFUSED: {e}'); return 2
    run = 'report_only' if ro else run_folder(L)
    sel = _load(L.work('selection.json')) if os.path.exists(L.work('selection.json')) else []
    fails = _load(L.work('failures.json')) if os.path.exists(L.work('failures.json')) else {}
    source = extra = None; sc_bad = False
    if ro:
        n, bad, one_side = sidecar_check(L); sc_bad = bool(bad or one_side)
        nbadf = len({b.split(' ')[0] for b in bad})
        source = (f"Report-only render (breakeven_job.py --report-only) of job {L.job}: every number below comes from that job's measured work/ folder "
                  '(measure/, records/, its price-table copy); nothing was re-measured.')
        extra = ["Consistency check (report-only): the costs re-priced here with the job's own price-table copy equal the job's own ledger sidecars on "
                 f'{n - nbadf} of {n} count sets' + (f'; MISMATCHES: {"; ".join(bad)}' if bad else '')
                 + (f'; sidecars on one side only: {", ".join(one_side)}' if one_side else '') + '.']
        echo(extra[0])
    nbad, written = BP.write_all(L, run, priced, sel, fails, app, echo=echo, source=source, extra_md=extra)
    os.makedirs(os.path.dirname(L.outputs_path()), exist_ok=True)
    with open(L.outputs_path(), 'w') as f: f.write('\n'.join(written) + '\n')
    echo('== written:\n' + '\n'.join('  ' + w for w in written))
    echo(f'== report done ({time.time() - t0:.0f} s): {len(written)} files, {nbad} failed check(s)')
    return 1 if (nbad or sc_bad) else 0

if __name__ == '__main__':
    sys.path.insert(0, HERE)
    sys.exit(main())
