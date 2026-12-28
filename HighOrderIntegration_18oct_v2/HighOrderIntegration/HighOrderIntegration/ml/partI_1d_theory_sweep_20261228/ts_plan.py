"""ts_plan.py -- the cells, runs and task list of the Part I theory-check sweep, Part A (Sanaa's spec
HERM_partI_theory_checks_spec_20261228/SPEC_AS_PASTED.md, binding, never edited). Pure: no run, no file written.

A1 case   the viscous Burgers case of the Part I 1-D job (hermes_cases row 'F3_sindecay_n0': decaying sine, periodic on [0, 2 pi],
          diffusion in L (second-order central), convection in the remainder with upw5), pinned package commit 7131a955 (the Part I
          job's pinned tree, byte for byte). Only three case parameters change, all constructor arguments of
          equations/burgers.py BurgersConduction1D: mean (u0), kappa0 (kappa0), amp (the sine amplitude). Everything else is the
          row's kwargs (case='sindecay', n_exp=0) with M and T set as the Part I job sets them (p1_plan.make_case).
A2 sweep  u0 {0.5, 1, 2, 4} x kappa0 {0.02, 0.05, 0.15, 0.5} x amplitude {0.05 u0, 0.5 u0} x M {256, 1024} x 14 numbers
          dt u_max^2 / kappa0 x exit test {on, off}; T_f = 2; u_max = u0 + amplitude; dt_target = number kappa0 / u_max^2,
          N = round(T_f / dt_target), dt = T_f / N.  = 1,792 HERM runs + 64 Radau references (one per (u0, kappa0, amp, M)).
          HERM = hl_driver.run_one (unchanged), piece tolerance 3e-10 (series ptol3e-10_B19, the Part I job's Burgers series),
          B = 19, threshold 3e-10, theta 0.1, ramp start; exit 'on' = every lock flag on (the locked scheme, as in the Part I
          job); exit 'off' = the same flags with hermlocked's own flag 'exit_rule' = False (the pass loop then ends only by the
          accept tests, the rate test or the 60-pass cap of _step_core).
          Runs with N < NMIN (= 4, hermes_core.NMIN: the smallest N of every stored ladder; the ramp start alone takes 3 steps)
          are NOT run: they get a row with status 'not_run_N_below_4' (declared deviation, README).
B2-like   per (u0, kappa0, amp, M) at t = 0 and t = T_f: largest advective speed, spectral radius of L and of J - L (dense
          eigenvalues; the Part I job's b2 task code), for the A3 columns."""
import os, sys, math, json

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = 'F3_sindecay_n0'                   # hermes_cases PART1 row (the Part I job's viscous Burgers case)
FAMILY = 'F3'
U0 = (0.5, 1.0, 2.0, 4.0)
KAPPA0 = (0.02, 0.05, 0.15, 0.5)
AMP_FACTORS = (0.05, 0.5)                # amplitude = factor x u0
MS = (256, 1024)
NUMBERS = (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 1.8, 2.1, 2.4, 2.7, 3.2, 4.0, 5.6, 8.0)    # dt u_max^2 / kappa0
EXITS = ('on', 'off')
T_F = 2.0
NMIN = 4
PIECE_TOL = True                         # the Part I job's Burgers series: piece_tol switch on (3e-10)
BUDGET = 19
SERIES = 'ptol3e-10_B19'
STAMP = ('hermlocked-1d-20261118', '7131a955952589fe047eb7d6c9dd1c6721188c73')     # = p1_plan.STAMP (the pinned commit)
# the spec's theory numbers (HERM(3,1) predictions, NOT targets): carried into ANSWERS.md verbatim
THEORY = (('advective remainder with diffusion in L: largest iteration multiplier reaches 1 at dt u^2 / kappa', 2.445),
          ('same, half-step member HERM(1,2)', 2.656),
          ('remainder with L = 0 on the mode: limit on |z_N|, negative real', 1.397),
          ('stiff limit: convergence for every step when |z_N| <= (sqrt 2 - 1) |z_L|', 0.414))
# the paper case (the Part I job's Burgers row): mean 2.2, amplitude 1.1, kappa0 0.15
PAPER = dict(mean=2.2, amp=1.1, kappa0=0.15)
PAPER_PAIR = dict(u0=2.0, kappa0=0.15, amp_factor=0.5)


def _mods():
    """(hermes_cases, hl_driver) of the IMPORTED pinned package (same sys.path set-up as p1_plan._mods)"""
    import HighOrderIntegration as HOI
    pkg = os.path.dirname(os.path.abspath(HOI.__file__))
    for p in (os.path.join(pkg, 'ml', 'hermes_1d_rerun'), os.path.join(pkg, 'ml', 'hermlocked_1d')):
        if p not in sys.path: sys.path.insert(0, p)
    import hermes_cases as HC
    import hl_driver as D
    return HC, D


def tag(x):
    return (f'{x:g}').replace('.', 'p')


def case_row():
    """the hermes_cases row of KEY (kwargs without M)"""
    HC, _ = _mods()
    for k, gw, fam, kw0, _Ms, lad in HC.PART1:
        if k == KEY: return dict(key=k, group_words=gw, family=fam, kw0=dict(kw0), ladder_stored=tuple(int(n) for n in lad))
    raise KeyError(KEY)


def make_case(u0, kappa0, amp_factor, M, T=T_F):
    """a case dict in the hermes_cases form (as p1_plan.make_case): the row's kwargs, mean / amp / kappa0 replaced, M and T set"""
    r = case_row()
    amp = amp_factor * u0
    kw = dict(r['kw0'], mean=float(u0), amp=float(amp), kappa0=float(kappa0)); kw.update(M=int(M), T=float(T))
    cid = f'{KEY}_u{tag(u0)}_k{tag(kappa0)}_a{tag(amp_factor)}_T{tag(T)}__M{int(M)}'
    return dict(case_id=cid, key=KEY, part=1, group_words=r['group_words'], family=r['family'], kw=kw, M=int(M),
                ladder=r['ladder_stored'], setting=json.dumps(kw, sort_keys=True))


def n_for(number, kappa0, u_max, T=T_F):
    """(N, dt, dt_target, number_actual): dt_target = number kappa0 / u_max^2, N = round(T / dt_target), dt = T / N"""
    dt_t = number * kappa0 / u_max ** 2
    N = int(round(T / dt_t))
    dt = T / N if N > 0 else math.inf
    return N, dt, dt_t, (dt * u_max ** 2 / kappa0 if N > 0 else math.inf)


def cells():
    """[cell dict] one per (u0, kappa0, amp, M), with its 28 runs (14 numbers x exit on / off)"""
    out = []
    for u0 in U0:
        for k0 in KAPPA0:
            for af in AMP_FACTORS:
                for M in MS:
                    c = make_case(u0, k0, af, M)
                    um = u0 * (1.0 + af)
                    runs = []
                    seen = {}
                    for i, num in enumerate(NUMBERS):
                        N, dt, dt_t, num_a = n_for(num, k0, um)
                        for ex in EXITS:
                            dup = seen.get((N, ex))
                            runs.append(dict(i=i, number=num, N=N, dt=dt, dt_target=dt_t, number_actual=num_a, exit=ex,
                                             run=(N >= NMIN), duplicate_of_number=dup))
                            if N >= NMIN and dup is None: seen[(N, ex)] = num
                    out.append(dict(cell=c['case_id'], u0=u0, kappa0=k0, amp_factor=af, amp=af * u0, u_max=um, M=M, T_f=T_F,
                                    case=c, runs=runs))
    return out


def task_id(kind, cell_id, extra=''):
    return f'{kind}__{cell_id}' + (f'__{extra}' if extra else '')


def herm_tid(cell_id, r):
    return task_id('herm', cell_id, f"x{r['i']:02d}_n{tag(r['number'])}_N{r['N']:05d}_exit{r['exit']}")


# ------------------------------------------------------------------------------------------------ memory + wall model
def mem_guess_mb(kind, M):
    """first guess of one task's peak resident memory (MB); replaced by 1.5 x the measured peaks as tasks finish"""
    base = {256: 250, 1024: 400}.get(int(M), 600)
    return base * 2 if kind in ('ref', 'b2') else base


# wall model of ONE Burgers HERM run, least squares over the Part I job's 40 Burgers HERM rows at M 256 / 1024 (T 5, worker pool
# of 16 on ib.q; tables/all_runs.csv of the 26 Dec delivery): wall = c0 + c_step N + c_pass passes_after
WALL_FIT = {256: (4.121, 3.706e-3, 6.677e-4), 1024: (4.879, 3.037e-2, 2.326e-3)}
# passes per counted step of the Part I paper case (exit on) against its number dt (2.2 + 1.1)^2 / 0.15 (same rows, M 256)
PPS_PAPER = ((0.142, 1.0), (0.284, 1.5), (0.567, 3.0), (0.756, 4.0), (1.13, 5.4), (1.51, 6.8), (1.85, 9.2), (1.98, 10.5),
             (2.12, 12.7), (2.27, 15.7), (3.02, 23.0), (4.54, 40.0), (6.05, 100.0), (9.07, 133.0))
REF_WALL_S = {256: 30.0, 1024: 70.0}     # Part I Burgers references (T 5): 25 s (M 256), 55 s (M 1024); first guess


def pps_guess(number, exit_):
    xs = [p[0] for p in PPS_PAPER]; ys = [p[1] for p in PPS_PAPER]
    if number <= xs[0]: v = ys[0]
    elif number >= xs[-1]: v = ys[-1]
    else:
        j = next(i for i in range(1, len(xs)) if xs[i] >= number)
        w = (math.log(number) - math.log(xs[j - 1])) / (math.log(xs[j]) - math.log(xs[j - 1])); v = ys[j - 1] + w * (ys[j] - ys[j - 1])
    if exit_ == 'off' and number > 2.0: v = min(250.0, 2.0 * v)          # assumption: up to 60 passes + pieces per step
    return v


def wall_guess_s(M, N, number, exit_):
    c0, cs, cp = WALL_FIT[int(M)]
    return c0 + N * (cs + cp * pps_guess(number, exit_))
