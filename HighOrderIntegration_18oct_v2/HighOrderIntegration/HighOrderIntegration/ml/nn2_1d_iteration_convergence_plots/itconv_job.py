"""itconv_job.py -- iteration-convergence figures, plain Picard vs the adopted net arm (1-D, CPU only; Sanaa approved the plot set
and the samples, 28 Oct 2026; plan results/mseas_fetch_20261027/PLOT_PLAN_q_gt_1.md).

ARMS (rules g7_20261024, Banded back-end, ramp start, dt = T / N_t; benchmark/arm_tree via g7rec_data.arm_spec, never retyped):
  base  plain Picard, no net (arm_tree 'base')
  net   the adopted in-loop arm (arm_tree 'N2loop_Drate_gate20': pass_net n2_v3_loop1, D_k stop, net only when q_Phi > 0.2)
STAGE record  every (cell, arm) of the 70 generalisation cells (groups G{BL,CUBIC,FKPP,TRAF,ZELD}[hiM], N_t 4 ... 128) with the g7rec
              recorder (listens only; g7rec_data.Recorder) + a per-step listener of the scheme's own counters (passes = nnewton
              delta, sub-step fallbacks, rejected attempts by reason). The 3 C0 cells keep every pass array and get an untraced twin
              run (recorded final state must equal it bit for bit).
STAGE replay  the C0 cells, first main step (the ramp start is identical for both arms, so u_n, u_{n-1}, u_{n-2}, the history
              values and the predictor u_0 are the SAME arrays in both recordings: checked bit for bit):
                rho > 1    Buckley-Leverett M 1024 N_t 6   base attempt 0 rejected by a pass rate > 1
                stall      Buckley-Leverett M 256  N_t 8   base attempt 0 rejected at the 60-pass cap
                contrast   Buckley-Leverett M 256  N_t 32  base attempt 0 accepted
              G = the step map of that step (ml/nn2/stepmap.StepMap built by g7rec_data.main_map from base's recorded history;
              map check against every recorded d_k of both arms). u* = ONE root shared by all series: g7rec_data.nk_root (full-
              Jacobian Newton-Krylov, |G(u)-u| <= 1e-12 (1+|u_0|)) from 3-5 starts; at least 3 must converge and agree to
              ROOT_UNIQUE (1+|u*|) (the spread check) or the cell is not drawn. Series, all against that u*:
                base        production's recorded iterates of attempt 0 (incl. the rejecting pass)
                base_cont   plain Picard continued past the reject: u_{k+1} = G(u_k) from u_0 for 60 passes (production never runs
                            these; the first passes must equal production's to MAP_TOL-level round-off)
                net         production's recorded iterates of attempt 0, then the accepted state
                newton      g7rec_data.nk_root's own iterates from u_0 (iterate j = nk_root with NK_MAX_NEWTON = j: the same code,
                            deterministic, not re-implemented)
              e_k = |u_k - u*|_2 (raw units), |D_k| = |u_{k+1} - u_k| (last pass: the recorded update), rho_k = |D_k| / |D_{k-1}|.
              Order p and rate q per series on the ASYMPTOTIC passes (rule fixed here, before any number): pairs (e_k, e_{k+1})
              with both above the root floor E_FLOOR = 10 NK_TOL (1 + |u*|) (below it e_k is the root's own error); tiers:
              (1) k >= 1 and e_k <= 1e-2 e_0, if >= 3 pairs: 'asymptotic'; (2) else k >= 1, the last max(2, half) pairs, if >= 2:
              'late passes'; (3) else every pair above the floor, if >= 2 (Newton: 2-3 iterations): 'every pass above the root
              floor'; else 'not estimable'. p = least-squares slope of log e_{k+1} on log e_k; q = geometric mean of
              e_{k+1} / e_k; n = pairs used (always printed with p and q).
STAGE plots   itconv_plots.py: PNG only (no csv): C0, C1 (one per C0 cell), C2 (one), S2 (one per unit of the pinned g7 ladders of
              job 1904010), S3 (switch --s3, off by default). Every figure is checked before it is saved; a failed check -> that
              figure is not written, the job exits 1.
  python itconv_job.py preflight --root D [--s3]
  python itconv_job.py run       --root D --job-id ID [--workers W] [--s3] [--cells g_Nt,...] [--tiny]
Exit: 0 every check PASS; 1 a check failed or a run failed (written figures are valid, the log names the rest); 2 refused."""
import os, sys, json, time, math, argparse, hashlib, socket, datetime, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN = 'iteration_convergence_q_above_one_and_base_fallback'
ARM_KEY = 'N2loop_Drate_gate20'
NET = 'n2_v3_loop1'
RULE = 'g7'
GEN_GROUPS = ('GBL', 'GBLhiM', 'GCUBIC', 'GCUBIChiM', 'GFKPP', 'GFKPPhiM', 'GTRAF', 'GTRAFhiM', 'GZELD', 'GZELDhiM')
C0_CELLS = (dict(cell='GBLhiM_Nt6', group='GBLhiM', Nt=6, role='rho_gt1', expect='rate_gt1', words='plain Picard rejected by a pass rate above 1'),
            dict(cell='GBL_Nt8', group='GBL', Nt=8, role='stall', expect='pass_cap', words='plain Picard rejected at the 60-pass cap'),
            dict(cell='GBL_Nt32', group='GBL', Nt=32, role='contrast', expect='', words='normal step: both arms accept'))
C0_LABELS = {'GBLhiM_Nt6': 'F8_buckleyleverett_a1_slo0.15_shi0.85_k6_kappa0.05T0_diff2_arith_Lexact_upw5__N1024_Nt6_t0.25',
             'GBL_Nt8': 'F8_buckleyleverett_a1_slo0.15_shi0.85_k6_kappa0.05T0_diff2_arith_Lexact_upw5__N256_Nt8_t0.25',
             'GBL_Nt32': 'F8_buckleyleverett_a1_slo0.15_shi0.85_k6_kappa0.05T0_diff2_arith_Lexact_upw5__N256_Nt32_t0.25'}
N_GEN_CELLS = 70
ROOT_UNIQUE = 1e-8        # every converged Newton-Krylov root within ROOT_UNIQUE (1 + |u*|) of u* (distinct roots differ by O(1);
                          # the root ERROR is ~ residual / (1 - q), so near q = 1 it exceeds the 1e-12 residual: review 28 Oct)
MIN_ROOTS = 3
CONT_PASSES = 60          # plain Picard continued to the pass cap
CONT_MATCH = 1e-8         # continued iterate k vs production's iterate k: |a - b| <= CONT_MATCH (1 + |b|)
REJ_KEYS = ('n_reject_rate_gt1', 'n_reject_slow_cap', 'n_reject_pass_cap', 'n_reject_other', 'n_first_step_reject', 'n_attempts_rejected')
S2_INPUT = 's2_ladders_g7_job1904010.json'
S3_REL = ('data', 'validation', 'csv', 'NN2_1d_coarse_step_check', 'job_1904116', 'coarse_step_check.csv')
S3_MD_REL = ('data', 'validation', 'md', 'NN2_1d_coarse_step_check', 'job_1904116', 'coarse_step_check.md')

class Refused(Exception): pass

def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
def _nrm(v): return float(np.linalg.norm(v))
def sha256_bytes(b): return hashlib.sha256(b).hexdigest()
def _dump(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = p + '.tmp'
    with open(tmp, 'w') as f: json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, p)

# ------------------------------------------------------------------------------------------------------------- layout
class Layout:
    """R = D/data/comparators/testing (memory hoi-output-tree): png R/png/<MODEL>/<CAMPAIGN>/<arm folder>/<run>/<kind>/,
    log R/log/<MODEL>/<CAMPAIGN>/job_<id>/ (its work/ holds the recorded runs and the replay json: internal, not results)"""
    def __init__(self, root, job_id):
        from HighOrderIntegration.benchmark import arm_tree as AT
        self.AT = AT; self.D = os.path.abspath(root); self.R = os.path.join(self.D, 'data', 'comparators', 'testing')
        self.camp = AT.campaign_path(CAMPAIGN); self.job = str(job_id)
    def log(self): return self.AT.log_dir(self.R, self.camp, self.job)
    def work(self, *a): return os.path.join(self.log(), 'work', *a)
    def run_dir(self, cell, arm): return self.work('records', cell, arm)
    def replay(self, cell): return self.work('replay', cell + '.json')
    def png_run(self, run): return self.AT.arm_dir(self.R, 'png', self.camp, ARM_KEY, run)

# ------------------------------------------------------------------------------------------------------------- cells
def gen_cells(tiny=False, names=None):
    """the 70 generalisation cells (group, family, kwargs, N_t); tiny (tests only): the same settings at M = 32"""
    from HighOrderIntegration.ml.training import splits
    out = []
    for g in GEN_GROUPS:
        S = splits.settings(g)
        if len(S) != 1: raise Refused(f'group {g}: {len(S)} settings (want 1)')
        fam, kw, lad = S[0]; kw = dict(kw)
        if tiny: kw['M'] = 32
        for Nt in lad: out.append(dict(cell=f'{g}_Nt{Nt}', group=g, family=fam, kw=kw, Nt=int(Nt), M=int(kw['M']), tiny=tiny))
    if not tiny and len(out) != N_GEN_CELLS: raise Refused(f'{len(out)} generalisation cells (want {N_GEN_CELLS})')
    if names:
        out = [c for c in out if c['cell'] in names]
        if len(out) != len(set(names)): raise Refused(f'unknown cell in {names}')
    return out

def c0_cells(cells):
    by = {c['cell']: c for c in cells}
    return [dict(by[x['cell']], **x) for x in C0_CELLS if x['cell'] in by]

def check_labels(cells):
    from HighOrderIntegration.ml.training import splits
    from HighOrderIntegration.io.naming import run_label
    for c in c0_cells(cells):
        if c.get('tiny'): continue
        lab = run_label(splits.make_equation(c['family'], c['kw']), Nt=c['Nt'])
        if lab != C0_LABELS[c['cell']]: raise Refused(f"{c['cell']}: run label {lab} != {C0_LABELS[c['cell']]} (the setting changed)")

# ------------------------------------------------------------------------------------------------------------- record
def listen_steps(s, log):
    """per MAIN step (after the start): t, h, passes (nnewton delta, sub-step fallback passes included), fallbacks, and the
    deltas of every reject counter (the scheme's own counters; record only)"""
    orig = s.step
    def step(t, h):
        main = hasattr(s.c, 'start_counts')
        if main: n0, fb0, r0 = s.c.nnewton, s.c.nsubfb, {k: getattr(s._rs, k) for k in REJ_KEYS}
        try: return orig(t, h)
        finally:
            if main:
                log.append(dict(t=float(t), h=float(h), passes=int(s.c.nnewton - n0), fb=int(s.c.nsubfb - fb0),
                                **{k: int(getattr(s._rs, k) - r0[k]) for k in REJ_KEYS}))
    s.step = step

def record_one(args):
    """one (cell, arm): recorded run -> work/records/<cell>/<arm>/{passes.npz, meta.json}; C0 cells: arrays + untraced twin"""
    c, arm, root, job_id, arrays = args
    t0 = time.time()
    try:
        import torch; torch.set_num_threads(1)
        import g7rec_data as GD, csc_check as CSC
        from HighOrderIntegration.ml.training import splits
        from HighOrderIntegration.io.naming import run_label
        L = Layout(root, job_id); d = L.run_dir(c['cell'], arm)
        if os.path.exists(os.path.join(d, 'meta.json')): raise RuntimeError(f'{d}/meta.json exists (a run of this job id)')
        eq = splits.make_equation(c['family'], c['kw']); net = NET if arm == 'net' else None
        prec = []; s, spec = GD.make_scheme(eq, RULE, net, prec)
        rec = GD.Recorder(s, store_kmax=None if arrays else -1, store_ramp=False); s.opts['nn2_recorder'] = rec; s.opts['ramp_recorder'] = rec
        steps = []; listen_steps(s, steps)
        u, t_end, fail = CSC.advance(s, eq, c['Nt']); rec.finish(); counts = rec.write(d)
        rs = s._rs
        meta = dict(cell=c['cell'], group=c['group'], family=c['family'], kw=c['kw'], M=c['M'], Nt=c['Nt'], arm=arm, spec=spec, rules_v=s.rules_v,
                    label=run_label(eq, Nt=c['Nt']), T=float(eq.T),
                    t_end=t_end, fail=fail, finished=u is not None, steps=steps, recorder=counts,
                    nnewton_start=None if rs.nnewton_start is None else int(rs.nnewton_start), nnewton_end=int(s.c.nnewton), nsubfb=int(s.c.nsubfb),
                    n_main_steps=int(rs.n_main_steps), net_calls=int(rs.n_net_calls_pass), **{k: int(getattr(rs, k)) for k in REJ_KEYS},
                    arrays=bool(arrays), tiny=bool(c.get('tiny')), host=socket.gethostname(), utc=utc())
        if arrays:                                   # the twin: the same arm, untraced (no recorder, no record_passes)
            e2 = splits.make_equation(c['family'], c['kw']); s2, _ = GD.make_scheme(e2, RULE, net)
            u2, t2, f2 = CSC.advance(s2, e2, c['Nt'])
            meta['twin_equal'] = bool((u is None and u2 is None) or (u is not None and u2 is not None and np.array_equal(u, u2)))
        meta['wall_s'] = time.time() - t0
        _dump(os.path.join(d, 'meta.json'), meta)
        return c['cell'], arm, ''
    except Exception as e:
        return c['cell'], arm, f'{type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}'

def load_meta(L, cell, arm):
    p = os.path.join(L.run_dir(cell, arm), 'meta.json')
    if not os.path.exists(p): return None
    with open(p) as f: return json.load(f)

# ------------------------------------------------------------------------------------------------------------- replay
def asymptotic_fit(e, floor):
    """(p, q, n, window) by the rule of the module docstring; e = [e_0, e_1, ...]"""
    e = [float(x) for x in e]
    ok = lambda a, b: np.isfinite(a) and np.isfinite(b) and a > floor and b > floor
    C = [(e[k], e[k + 1]) for k in range(0, len(e) - 1) if ok(e[k], e[k + 1])]               # every pair above the root floor
    P = [(e[k], e[k + 1]) for k in range(1, len(e) - 1) if ok(e[k], e[k + 1])]               # ... after the first pass
    A = [pq for pq in P if pq[0] <= 1e-2 * e[0]] if e and e[0] > 0 else []
    if len(A) >= 3: use, win = A, 'asymptotic: e_k <= 1e-2 e_0'
    elif len(P) >= 2: use, win = P[-max(2, len(P) // 2):], 'late passes: no asymptotic regime reached'
    elif len(C) >= 2: use, win = C, 'every pass above the root floor (fast convergence)'
    else: return float('nan'), float('nan'), len(C), 'not estimable'
    lx = np.log([a for a, _ in use]); ly = np.log([b for _, b in use])
    p = float(np.polyfit(lx, ly, 1)[0]) if np.ptp(lx) > 0 else float('nan')
    q = float(np.exp(np.mean(ly - lx)))
    return p, q, len(use), win

def _attempt0(z, si=0):
    """rows (indices into the scalar arrays) of step si, attempt 0, main scheme, ordered by k; arrays via array_row"""
    idx = np.nonzero((z['step'] == si) & (z['attempt'] == 0) & (z['substep'] == 0))[0]
    idx = idx[np.argsort(z['k'][idx], kind='stable')]
    arow = {int(r): j for j, r in enumerate(z['array_row'])}
    if any(int(i) not in arow for i in idx): raise RuntimeError('a pass row of the replay step has no stored arrays')
    return idx, arow

def replay_cell(c, L):
    """the C0 replay of one cell -> work/replay/<cell>.json (series, checks); raises on a failed precondition"""
    import g7rec_data as GD
    from HighOrderIntegration.ml.training import splits
    from HighOrderIntegration.integrators.sanaa import rhem3 as R3
    zb = GD.load_run(L.run_dir(c['cell'], 'base')); zn = GD.load_run(L.run_dir(c['cell'], 'net'))
    mb, mn = load_meta(L, c['cell'], 'base'), load_meta(L, c['cell'], 'net')
    checks = {'recorder_ok_both_arms': mb['recorder'].get('recorder_error') is None and mn['recorder'].get('recorder_error') is None}
    si = 0
    same_hist = True
    for k in ('un', 'um', 'uq', 'fn', 'fm', 'fq', 'Jfn'):
        same_hist &= bool(np.array_equal(zb['step_' + k][si], zn['step_' + k][si]))
    for k in ('t', 'h', 'tm', 'tq'):
        a, b = float(zb['step_' + k][si]), float(zn['step_' + k][si]); same_hist &= bool(a == b or (np.isnan(a) and np.isnan(b)))
    checks['same_step_history_both_arms'] = same_hist
    ib, ab = _attempt0(zb, si); inn, an = _attempt0(zn, si)
    Ub = [zb['u'][ab[int(i)]] for i in ib]; db = [zb['d'][ab[int(i)]] for i in ib]
    Un = [zn['u'][an[int(i)]] for i in inn]; dn = [zn['d'][an[int(i)]] for i in inn]; Dn = [zn['D'][an[int(i)]] for i in inn]
    checks['same_start_u0_both_arms'] = bool(len(Ub) and len(Un) and np.array_equal(Ub[0], Un[0]))
    reject_b = int(zb['reject_code'][ib[0]]) if len(ib) else -1
    acc_b = bool(zb['accepted'][ib[0]]) if len(ib) else False
    acc_n = bool(zn['accepted'][inn[0]]) if len(inn) else False
    code_name = {v: k for k, v in GD.REJECT_CODES.items()}
    role_ok = (acc_b if c['expect'] == '' else (not acc_b and code_name.get(reject_b) == c['expect'])) and acc_n
    checks['cell_role_' + c['role']] = bool(role_ok) if not c.get('tiny') else True
    eq = splits.make_equation(c['family'], c['kw'])
    sm = GD.main_map(eq, zb, si); G = sm.G; adm = sm.p.admissible
    mm = 0.0
    for U, Dd in ((Ub, db), (Un, dn)):
        for u, d in zip(U, Dd):
            mm = max(mm, _nrm(G(u) - u - d) / max(_nrm(d), 1e-300))
    checks['map_check_both_arms'] = bool(mm <= GD.MAP_TOL)
    u_acc_n = zn['step_u_acc'][si] if acc_n else None
    un, um = zb['step_un'][si], zb['step_um'][si]
    starts = [('predictor u_0', Ub[0]), ('u_n', un), ('2 u_n - u_(n-1)', 2.0 * un - um), ('last plain-Picard iterate', Ub[-1])]
    if u_acc_n is not None and np.all(np.isfinite(u_acc_n)): starts.append(('net accepted state', u_acc_n))
    roots = []
    for name, u0 in starts:
        if not (np.all(np.isfinite(u0)) and adm(u0)): roots.append(dict(start=name, ok=False, why='inadmissible')); continue
        us, its, res, ok = GD._safe_nk(G, u0, adm); roots.append(dict(start=name, ok=bool(ok), iters=int(its), res=float(res), u=us if ok else None))
    conv = [r for r in roots if r['ok']]
    if not conv: raise RuntimeError('no Newton-Krylov root from any start')
    ustar = conv[0]['u']
    spread = max([_nrm(r['u'] - ustar) / (1.0 + _nrm(ustar)) for r in conv[1:]], default=float('nan'))
    checks['root_unique'] = bool(len(conv) >= MIN_ROOTS and np.isfinite(spread) and spread <= ROOT_UNIQUE)
    ush = sha256_bytes(np.ascontiguousarray(ustar).tobytes())
    spread_abs = max([_nrm(r['u'] - ustar) for r in conv[1:]], default=0.0)
    floor = max(10.0 * GD.NK_TOL * (1.0 + _nrm(ustar)), 10.0 * spread_abs)      # below it e_k is u*'s own error (residual and spread)
    # base continued: u_{k+1} = G(u_k) from u_0, CONT_PASSES passes, no reject (record only)
    Uc = [np.array(Ub[0], float)]; cont_stop = f'{CONT_PASSES} passes'
    with np.errstate(all='ignore'):
        for _ in range(CONT_PASSES - 1):
            try: v = G(Uc[-1])
            except Exception as ex: cont_stop = f'map failed after {len(Uc)} passes ({type(ex).__name__})'; break
            if not np.all(np.isfinite(v)): cont_stop = f'non-finite after {len(Uc)} passes'; break
            Uc.append(v)
    cm = max([_nrm(Uc[k] - Ub[k]) / (1.0 + _nrm(Ub[k])) for k in range(min(len(Uc), len(Ub)))], default=float('inf'))
    checks['continued_picard_equals_production'] = bool(len(Uc) >= len(Ub) and cm <= CONT_MATCH)     # covers EVERY production iterate
    # Newton: nk_root's own iterates (NK_MAX_NEWTON = j)
    Uw = []; old = GD.NK_MAX_NEWTON; newton_ok = False
    try:
        for j in range(old + 1):
            GD.NK_MAX_NEWTON = j
            u, its, res, ok = GD.nk_root(G, Ub[0], adm)
            if not ok and its < j: break              # the line search stopped: the iterate repeats an earlier one (not appended)
            Uw.append(np.array(u, float))
            if ok: newton_ok = True; break
    finally: GD.NK_MAX_NEWTON = old
    checks['newton_reference_converged'] = newton_ok
    checks['newton_start_is_u0'] = bool(np.array_equal(Uw[0], Ub[0])) if Uw else False
    def series(U, extra=None):
        e = [_nrm(u - ustar) for u in U] + ([] if extra is None else [_nrm(extra - ustar)])
        return e
    u_acc_b = zb['step_u_acc'][si] if acc_b else None
    eb = series(Ub, u_acc_b); ec = series(Uc); en = series(Un, u_acc_n); ew = series(Uw)
    Db = [_nrm(d) for d in db]                       # plain Picard: the applied update is d_k
    Dn_ = [(_nrm(Un[k + 1] - Un[k]) if k + 1 < len(Un) else (_nrm(u_acc_n - Un[k]) if u_acc_n is not None else (_nrm(Dn[k]) if np.all(np.isfinite(Dn[k])) else float('nan'))))
           for k in range(len(Un))]
    def rho(D): return [float('nan')] + [D[k] / D[k - 1] if D[k - 1] > 0 else float('nan') for k in range(1, len(D))]
    calls = np.cumsum([max(int(zn['net_called'][i]), 0) for i in inn]).tolist()
    thr_n = [float(zn['thr'][i]) for i in inn if np.isfinite(zn['thr'][i])]
    thr_b = [float(zb['thr'][i]) for i in ib if np.isfinite(zb['thr'][i])]
    fits = {}
    for name, e in (('base', eb), ('base_cont', ec), ('net', en), ('newton', ew)):
        p, q, n, win = asymptotic_fit(e, floor); fits[name] = dict(p=p, q=q, n=n, window=win)
    checks['rules_g7_both_arms'] = bool(mb['rules_v'] == R3.RULES_G7 and mn['rules_v'] == R3.RULES_G7)
    checks['twin_recorded_equals_untraced'] = bool(mb.get('twin_equal') and mn.get('twin_equal'))
    out = dict(cell=c['cell'], role=c['role'], words=c['words'], group=c['group'], family=c['family'], kw=c['kw'], M=c['M'], Nt=c['Nt'],
               step=si, t=float(zb['step_t'][si]), h=float(zb['step_h'][si]), base_reject=code_name.get(reject_b, '') if not acc_b else '',
               net_accepted=acc_n, ustar_sha256=ush, ustar_norm=_nrm(ustar), e_floor=floor, root_spread=spread, root_spread_abs=spread_abs, production_base_passes=len(Ub),
               roots=[{k: v for k, v in r.items() if k != 'u'} for r in roots], map_relerr_max=mm, continued_match=cm,
               series=dict(base=dict(e=eb, D=Db, rho=rho(Db), ustar_sha256=ush, accepted_state_appended=u_acc_b is not None), base_cont=dict(e=ec, ustar_sha256=ush, stop=cont_stop),
                           net=dict(e=en, D=Dn_, rho=rho(Dn_), net_calls=calls, ustar_sha256=ush, accepted_state_appended=u_acc_n is not None),
                           newton=dict(e=ew, ustar_sha256=ush)),
               thr_net=thr_n[-1] if thr_n else float('nan'), thr_base=thr_b[-1] if thr_b else float('nan'),
               fits=fits, checks=checks, rules=mb['rules_v'], label=mb['label'], tiny=bool(c.get('tiny')))
    _dump(L.replay(c['cell']), out)
    return out

# ------------------------------------------------------------------------------------------------------------- preflight
def preflight(a):
    import g7rec_data as GD, csc_check as CSC
    from HighOrderIntegration.integrators.sanaa import rhem3 as R3
    ok = True
    def say(s): print('  ' + s, flush=True)
    L = Layout(a.root, a.job_id or 'DRYRUN')
    say(f'rules {RULE} = {GD.RULE_TAG[RULE]}; base = {GD.arm_spec(RULE)[2]}; net arm = {GD.arm_spec(RULE, NET)[2]}')
    if GD.RULE_TAG[RULE] != R3.RULES_G7: say('REFUSE rule tag mismatch'); ok = False
    if not a.tiny:
        try: n = CSC.check_net(CSC.Layout(a.root, 'x')); say(f'net {NET}: {n["dir"]} sha256 {n["sha256"][:16]}... = deployed')
        except CSC.Refused as e: say(f'REFUSE {e}'); ok = False
    try:
        cells = gen_cells(a.tiny, a.cells.split(',') if a.cells else None); check_labels(cells)
        say(f'cells: {len(cells)} generalisation cells x 2 arms; replay cells {[c["cell"] for c in c0_cells(cells)]}')
    except Refused as e: say(f'REFUSE {e}'); ok = False
    p = os.path.join(HERE, S2_INPUT)
    if not os.path.isfile(p): say(f'REFUSE {p} missing'); ok = False
    else:
        with open(p) as f: s2 = json.load(f)
        rr = sorted({r for u in s2['units'] for r in u['rules']})
        if rr != [R3.RULES_G7]: say(f'REFUSE S2 inputs carry rules {rr} (want only {R3.RULES_G7})'); ok = False
        say(f'S2 inputs: {len(s2["units"])} units, rules {rr}')
    if a.s3:
        for rel in (S3_REL, S3_MD_REL):
            q = os.path.join(L.D, *rel)
            if not os.path.isfile(q): say(f'REFUSE --s3: {q} missing'); ok = False
            else: say(f'S3 input {q} sha256 {CSC.sha256_file(q)[:16]}...')
    if not os.path.isdir(L.R): say(f'REFUSE results tree {L.R} missing'); ok = False
    elif not os.access(L.R, os.W_OK): say(f'REFUSE {L.R} not writable'); ok = False
    if os.path.exists(L.log()): say(f'REFUSE {L.log()} exists (a run of this job id)'); ok = False
    say(f'writes: {L.png_run("run_<UTC date>_<HHMM>_rules_" + R3.RULES_G7)}/<kind>/*.png (+ captions.txt per kind)')
    say(f'        {L.log()}/ (job log; work/ = recorded runs + replay json, internal)')
    return ok

# ------------------------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('cmd', choices=('preflight', 'run', 'replot'))
    ap.add_argument('--root', required=True); ap.add_argument('--job-id', default=None); ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--cells', default=None); ap.add_argument('--s3', action='store_true')
    ap.add_argument('--from-job', default=None, help='replot: the finished job whose log work/ is read (records/, replay/)')
    ap.add_argument('--tiny', action='store_true', help=argparse.SUPPRESS)        # tests only: M = 32, no deployed-net check
    a = ap.parse_args(argv)
    if a.cmd == 'replot':                       # 5 Nov 2026 (group-meeting plot fix): figures only, from a finished job's work/
        if not a.from_job: print('replot needs --from-job JOB_ID (the job whose log work/ holds records/ and replay/)', file=sys.stderr); return 2
        L = Layout(a.root, a.from_job)
        if not os.path.isdir(L.work()): print(f'replot: {L.work()} missing', file=sys.stderr); return 2
        cells = gen_cells(a.tiny, a.cells.split(',') if a.cells else None); reps = {}
        for c in c0_cells(cells):
            p = L.replay(c['cell'])
            if os.path.isfile(p):
                with open(p) as f: reps[c['cell']] = json.load(f)
            else: print(f'  replot: no replay {p}', flush=True)
        print(f'== replot from job {a.from_job}: {len(reps)} replayed steps, {len(cells)} cells; reads {L.work()} (never written)', flush=True)
        import itconv_plots as IP
        nfail, written = IP.make_all(L, cells, reps, s3=a.s3, tiny=a.tiny, echo=lambda s: print(s, flush=True))
        print('== PNG written:\n' + '\n'.join('  ' + w for w in written), flush=True)
        print(f'== {len(written)} PNG, {nfail} figure check(s) failed', flush=True)
        return 1 if nfail else 0
    if a.cmd == 'preflight':
        print('== preflight (writes nothing)', flush=True); ok = preflight(a); print('PREFLIGHT ' + ('PASS' if ok else 'REFUSED'), flush=True)
        return 0 if ok else 2
    if not a.job_id: print('--job-id required', file=sys.stderr); return 2
    if not preflight(a): print('PREFLIGHT REFUSED: nothing runs', flush=True); return 2
    L = Layout(a.root, a.job_id); os.makedirs(L.log(), exist_ok=False); print(f'LOGDIR {L.log()}', flush=True)
    cells = gen_cells(a.tiny, a.cells.split(',') if a.cells else None); c0 = {c['cell'] for c in c0_cells(cells)}
    jobs = [(c, arm, a.root, a.job_id, c['cell'] in c0) for c in cells for arm in ('base', 'net')]
    jobs.sort(key=lambda j: (-(j[0]['M'] * j[0]['Nt']), j[0]['cell'], j[1]))            # longest first
    print(f'== record {len(jobs)} runs, {a.workers} worker(s), {utc()}', flush=True); t0 = time.time(); errs = {}
    if a.workers > 1:
        from multiprocessing import get_context
        with get_context('spawn').Pool(min(a.workers, len(jobs))) as pool: res = pool.map(record_one, jobs, chunksize=1)
    else: res = [record_one(j) for j in jobs]
    for cell, arm, err in res:
        if err: errs[(cell, arm)] = err; print(f'  RUN FAILED {cell} {arm}: {err}', flush=True)
    print(f'== record done in {time.time() - t0:.0f} s; {len(errs)} failed', flush=True)
    reps = {}
    for c in c0_cells(cells):
        if (c['cell'], 'base') in errs or (c['cell'], 'net') in errs: continue
        try: reps[c['cell']] = replay_cell(c, L); print(f"  replay {c['cell']}: checks {reps[c['cell']]['checks']}; fits {reps[c['cell']]['fits']}", flush=True)
        except Exception as e: errs[(c['cell'], 'replay')] = f'{type(e).__name__}: {e}'; print(f"  REPLAY FAILED {c['cell']}: {e}\n{traceback.format_exc()[-1500:]}", flush=True)
    import itconv_plots as IP
    nfail, written = IP.make_all(L, cells, reps, s3=a.s3, tiny=a.tiny, echo=lambda s: print(s, flush=True))
    with open(os.path.join(L.log(), 'outputs.txt'), 'w') as f: f.write('\n'.join(written) + '\n')
    print('== PNG written:\n' + '\n'.join('  ' + w for w in written), flush=True)
    bad = nfail + len(errs)
    print(f'== {len(written)} PNG, {nfail} figure check(s) failed, {len(errs)} run/replay failure(s)', flush=True)
    return 1 if bad else 0

if __name__ == '__main__':
    sys.path.insert(0, HERE)
    sys.exit(main())
