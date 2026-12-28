"""p1_plan.py -- the cases, rungs and task list of the 1-D Part I runs (Sanaa's spec docs/SPEC_1D_PARTI_RUNS_20261223.md, v2,
binding; never edited). Pure: no run, no file written. Imports the pinned package only for the case rows (hermes_cases) and the
locked ladder rule (hl_driver.rungs_for).

BLOCK A (always): five paper cases x M 256 / 512 / 1024 / 2048, to the new final time T_f of the spec table.
  A1 HERM  = locked code of job 1906830 (commit 7131a955), all lock flags on, exit rule ON, B 19, piece tolerance 3e-10
             (Sanaa 23 Dec: series per case, PIECE_TOL below: ptol1e-7_B19 = the lab's switch off, hl_driver.build_scheme
             piece_tol=False, the series of the 7 Dec test-equation lane; ptol3e-10_B19 = switch on, viscous Burgers only); rungs = every N of the stored locked ladder (stored + fill-in rungs, hl_driver.rungs_for)
             mapped to the same dt: N_new = N_stored x T_f / T_stored; plus five extra rungs, equally spaced in log dt strictly
             between the stored brackets (last full step, first fallback) of the spec table; N = round(T_f / dt), dt = T_f / N.
  A2 comparators = job 1904765's hermes_core (ARK3, ARK3-NI, SDIRK3, SSPRK3, ROS3P, ETDRK4, EXPRB43, BDF4; EXPRB43 not on the
             low-Mach gas above M 512, as stored): doubling ladder at the stored dt (N0 = 4 x T_f / T_stored, doubling), cap
             N_max x T_f / T_stored (same smallest dt), then the exact integer equal-error search against the new HERM errors.
  A3 start-up = priced on both tables (columns, no run).
  Checks before the runs: references (Radau IIA rtol 1e-12, same grid, to T_f) -> evolution gate (|f(u)| at T_f / at T_stored,
             burnt / relaxed state) -> a stopped case runs nothing else.
BLOCK B1 (optional, PARTI_B1=1): advection-diffusion n = 0.7, A in {0.75, 1.5, 3} x kappa0 in {0.05, 0.1, 0.2}, M 256 / 1024,
  T_f 5, HERM only, 18 dt equally spaced in log dt from 0.25 to 0.002 (N = round(5 / dt)).
BLOCK B2 (always, tiny): per A cell at t = 0, T_stored, T_f: largest advective speed, smallest / largest diffusivity, spectral
  radius of L and of the remainder Jacobian J - L (dense eigenvalues)."""
import os, sys, math, json

HERE = os.path.dirname(os.path.abspath(__file__))
FULL_M = (256, 512, 1024, 2048)
BUDGET = 19
# Sanaa 23 Dec: the piece-tolerance switch per case (hl_driver.build_scheme piece_tol; False = 1e-7, True = 3e-10); else all locked
PIECE_TOL = {'F1_n1': False, 'F6_n0p7': False, 'F3_sindecay_n0': True, 'F9_zeldovich': False, 'F5_S10_k0p02_n1': False}


def series_of(key):
    return f"ptol{'3e-10' if PIECE_TOL[key] else '1e-7'}_B{BUDGET}"
STAMP = ('hermlocked-1d-20261118', '7131a955952589fe047eb7d6c9dd1c6721188c73')
NMIN_STORED = 4                               # hermes_core.NMIN: the stored comparator ladders start at N = 4
N_EXTRA = 5

# key -> (words, family, T_stored, T_f, brackets {M or None: (N_last_full, N_first_fallback) at T_stored}); spec table, binding.
CASES = {
    'F1_n1': ('heated rod, nonlinear conduction with a switched-on heater, n = 1', 'F1', 0.3, 1.5, None),
    'F6_n0p7': ('advection-diffusion of a passive scalar, n = 0.7', 'F6', 1.0, 5.0, {None: (16, 12)}),
    'F3_sindecay_n0': ('viscous Burgers, decaying sine', 'F3', 1.0, 5.0, {None: (48, 32)}),
    'F9_zeldovich': ('Zeldovich combustion front (r = 20)', 'F9', 0.5, 3.0, {None: (12, 8)}),   # T_f 3 (Sanaa 23 Dec; burnt by t 4.2 at T 5)
    'F5_S10_k0p02_n1': ('low-Mach heated gas, n = 1', 'F5', 0.5, 5.0, {None: (24, 16), 256: (8, 6)}),
}
ORDER = ('F1_n1', 'F6_n0p7', 'F3_sindecay_n0', 'F9_zeldovich', 'F5_S10_k0p02_n1')
# the spec's bracket table in dt (to check the N above against it)
SPEC_BRACKET_DT = {'F6_n0p7': {None: (0.0625, 0.0833)}, 'F3_sindecay_n0': {None: (0.0208, 0.0312)},
                   'F9_zeldovich': {None: (0.0417, 0.0625)}, 'F5_S10_k0p02_n1': {None: (0.0208, 0.0312), 256: (0.0625, 0.0833)}}
HEATED_ROD_TIMES = (0.3, 0.6, 0.9, 1.2, 1.5)  # spec: store the heated-rod error at these times

# B1
B1_KEY = 'F6_n0p7'; B1_A = (0.75, 1.5, 3.0); B1_K0 = (0.05, 0.1, 0.2); B1_M = (256, 1024); B1_TF = 5.0
B1_DT_HI, B1_DT_LO, B1_NDT = 0.25, 0.002, 18

# evolution gate (spec: "if a case is at a steady state or has become trivial ... stop and report; do not run it")
GATE_RATIO_MIN = 1e-3       # |f(u(T_f))| / |f(u(T_stored))| below this -> steady (assumption, README)
GATE_DEGENERATE = 1e-6      # burnt: max|u - 1| < 1e-6; relaxed: max|u - mean u| < 1e-6 (the 7 Dec T = 5 degeneracy criteria)


def gate_decision(ratio, burnt, relaxed, t_deg=None):
    """('run' | 'stop', [reasons]) of the evolution check (pure: the rule only)"""
    why = []
    if not (ratio >= GATE_RATIO_MIN): why.append(f'steady: |f(u(T_f))| / |f(u(T_stored))| = {ratio:.3e} < {GATE_RATIO_MIN:g}')
    if burnt: why.append(f'trivial: burnt (max|u - 1| < {GATE_DEGENERATE:g}) at T_f; first burnt / relaxed time {t_deg}')
    if relaxed: why.append(f'trivial: relaxed (max|u - mean| < {GATE_DEGENERATE:g}) at T_f; first time {t_deg}')
    return ('stop' if why else 'run'), why


def tf_overrides():
    """PARTI_TF='key=T[,key=T]' overrides T_f per case (default: the spec table); recorded in the plan"""
    out = {}
    for item in (os.environ.get('PARTI_TF', '') or '').split(','):
        if not item.strip(): continue
        k, v = item.split('='); k = k.strip()
        if k not in CASES: raise SystemExit(f'PARTI_TF: unknown case {k!r} (one of {sorted(CASES)})')
        out[k] = float(v)
    return out


def _mods():
    """(hermes_cases, hl_driver) of the IMPORTED pinned package"""
    import HighOrderIntegration as HOI
    pkg = os.path.dirname(os.path.abspath(HOI.__file__))
    for p in (os.path.join(pkg, 'ml', 'hermes_1d_rerun'), os.path.join(pkg, 'ml', 'hermlocked_1d')):
        if p not in sys.path: sys.path.insert(0, p)
    import hermes_cases as HC
    import hl_driver as D
    return HC, D


def tag_T(T):
    return (f'{T:g}').replace('.', 'p')


def case_row(key):
    HC, _ = _mods()
    for tab, part in ((HC.PART1, 1), (HC.PART2, 2)):
        for k, gw, fam, kw0, _Ms, lad in tab:
            if k == key: return dict(key=k, group_words=gw, family=fam, kw0=dict(kw0), ladder_stored=tuple(int(n) for n in lad), part=part)
    raise KeyError(key)


def make_case(key, M, T, kw_extra=None, case_id=None):
    """a case dict in the hermes_cases form (case_id, key, family, kw with M and T, M, ladder, setting)"""
    r = case_row(key)
    kw = dict(r['kw0'], **(kw_extra or {})); kw.update(M=int(M), T=float(T))
    cid = case_id or f'{key}_T{tag_T(T)}__M{int(M)}'
    return dict(case_id=cid, key=key, part=r['part'], group_words=r['group_words'], family=r['family'], kw=kw, M=int(M),
                ladder=r['ladder_stored'], setting=json.dumps(kw, sort_keys=True))


def scale_N(N_stored, T_stored, T_f):
    """N at T_f for the stored dt = T_stored / N_stored: (N_new, integral?)"""
    x = N_stored * T_f / T_stored; n = int(round(x))
    return n, abs(x - n) <= 1e-9 * x


def extra_rungs(T_stored, T_f, n_full, n_fb, ladder_new):
    """five dt equally spaced in log dt strictly between dt_full = T_stored / n_full and dt_fb = T_stored / n_fb; N = round(T_f / dt)
    (dt = T_f / N, so the run ends exactly at T_f). Returns [dict(N, dt, dt_target, k)]; raises if a rounded N leaves the open
    bracket, repeats, or hits a ladder rung."""
    dlo, dhi = T_stored / n_full, T_stored / n_fb
    out = []
    for k in range(1, N_EXTRA + 1):
        dt_t = dlo * (dhi / dlo) ** (k / (N_EXTRA + 1)); N = int(round(T_f / dt_t))
        out.append(dict(k=k, N=N, dt=T_f / N, dt_target=dt_t))
    Ns = [o['N'] for o in out]
    lo_N, hi_N = T_f / dhi, T_f / dlo
    if len(set(Ns)) != len(Ns): raise ValueError(f'extra rungs repeat after rounding: {Ns}')
    if any(not (lo_N < n < hi_N) for n in Ns): raise ValueError(f'extra rung outside the open bracket ({lo_N}, {hi_N}): {Ns}')
    if set(Ns) & set(ladder_new): raise ValueError(f'extra rung equals a ladder rung: {sorted(set(Ns) & set(ladder_new))}')
    return out


def cells(tf=None):
    """[cell dict]: one per (case, M) of block A"""
    tf = dict(tf_overrides() if tf is None else tf)
    _HC, D = _mods(); out = []
    for key in ORDER:
        words, fam, Ts, Tf0, br = CASES[key]; Tf = tf.get(key, Tf0)
        for M in FULL_M:
            c = make_case(key, M, Tf)
            st, fill = D.rungs_for(c['ladder'])
            lad = []
            for n in sorted(st + fill):
                nn, ok = scale_N(n, Ts, Tf)
                lad.append(dict(N=nn, N_stored=n, dt=Tf / nn, integral=ok, rung='stored' if n in st else 'fill_in'))
            extra = []
            if br:
                nf, nb = br.get(M, br[None])
                extra = [dict(e, rung=f'extra_{e["k"]}') for e in extra_rungs(Ts, Tf, nf, nb, [r['N'] for r in lad])]
            out.append(dict(cell=c['case_id'], key=key, words=words, family=fam, M=M, T_stored=Ts, T_f=Tf, T_f_overridden=key in tf,
                            case=c, stored_case=make_case(key, M, Ts, case_id=f'{key}__M{M}'), ladder=lad, extra=extra,
                            bracket=(br.get(M, br[None]) if br else None), cmp_N0=int(round(NMIN_STORED * Tf / Ts)),
                            cmp_scale=Tf / Ts))
    return out


def herm_rungs(cell):
    return sorted(cell['ladder'] + cell['extra'], key=lambda r: r['N'])


def b1_dts():
    """18 dt equally spaced in log dt from 0.25 to 0.002 -> sorted unique N = round(5 / dt)"""
    Ns = []
    for k in range(B1_NDT):
        dt = B1_DT_HI * (B1_DT_LO / B1_DT_HI) ** (k / (B1_NDT - 1)); Ns.append(int(round(B1_TF / dt)))
    return sorted(set(Ns))


def b1_cells():
    out = []
    for A in B1_A:
        for k0 in B1_K0:
            for M in B1_M:
                cid = f'B1_{B1_KEY}_A{tag_T(A)}_k{tag_T(k0)}_T{tag_T(B1_TF)}__M{M}'
                c = make_case(B1_KEY, M, B1_TF, kw_extra=dict(A=A, kappa0=k0), case_id=cid)
                out.append(dict(cell=cid, key=B1_KEY, family='F6', M=M, A=A, kappa0=k0, T_f=B1_TF, case=c,
                                ladder=[dict(N=n, dt=B1_TF / n, rung='b1') for n in b1_dts()]))
    return out


def comparators(cell):
    HC, _ = _mods()
    return tuple(HC.comparators_for(cell['case']))


# ------------------------------------------------------------------------------------------------ memory model (MB, first guess)
def mem_guess_mb(kind, family, M):
    """a first guess of one task's peak resident memory; replaced by the measured peaks (x 1.5) as tasks finish"""
    base = {256: 250, 512: 300, 1024: 400, 2048: 600}.get(int(M), 600)
    if family == 'F5':                                        # dense Jacobian / dense solves (global coupling)
        base += {256: 100, 512: 250, 1024: 700, 2048: 2200}.get(int(M), 2200)
    if kind in ('ref', 'b2'): base *= 2                       # Radau dense output / dense eigenvalues
    return base


def task_id(kind, cell_id, extra=''):
    return f'{kind}__{cell_id}' + (f'__{extra}' if extra else '')
