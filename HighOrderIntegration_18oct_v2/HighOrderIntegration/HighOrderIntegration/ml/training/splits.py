"""ml/training/splits.py — THE single source of truth for what is trained on, validated on and tested on.
Every setting is an (equation constructor kwargs, step ladder) pair; its run labels (io/naming.py) are the keys that the
leak audit (ml/validation/leak_audit.py) checks for disjointness across train / val / test.

Design agreed 18 Oct (Sanaa + Claude), status PROPOSED GRIDS — the parameter values below are a first proposal to be
confirmed in specs/DECISIONS.md before data generation:
  families F1..F6 (equations/), transport exponents n in {0, 0.7, 1, 3}, kappa0 over two decades per family,
  resolutions M in {64, 128, 256, 512, 1024} for training, 2048 and 4096 held out; step ladders interleaved
  (Nt = 4, 8, ..., 64 and 6, 12, ..., 96) on the training grids; operator variants as equation parameters.
Test groups (one axis of generalisation each):
  T0 regression      the nine settings of the 18 Oct study (five benchmarks, S1-S4)
  T1 interpolation   new points strictly inside the hull of each training grid
  T2 extrapolation   stiffer / stronger than trained (kappa0, S, A, amplitude)
  T3 resolution      M = 2048, 4096 on trained physics
  T4 operator        a stencil not in training (diff4 + cen4 where training is diff2 + upw5, and the reverse)
  T5 equation        family F5 entirely held out of training
  T6 inexact L       L variants not in training ('frozen', 'lagged')
  T7 adaptive        constant-tolerance runs on T1-T3 settings (tolerances instead of ladders)
  T0campaign, T3sweep (18 Oct 18:55, the test campaign of specs/AGENT_SPEC.md §E): the T0 settings and the resolution
                     sweep M = 128 ... 4096 (F1, F2; F5 to 2048) with the FULL ladder Nt = 4 ... 2^15 to the error floor
Legacy splits ('legacy_train_small', ...) reproduce the 18 Oct data families exactly (for the regression tests only)."""
import itertools
from ...equations import FAMILIES
from ...io.naming import run_label

TRAIN_M = (64, 128, 256, 512, 1024)
TEST_M = (2048, 4096)
LADDER_A = (4, 8, 16, 32, 64); LADDER_B = (6, 12, 24, 48, 96); LADDER_ALL = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96)
EXPONENTS = (0.0, 0.7, 1.0, 3.0)
SWEEP_M = (128, 256, 512, 1024, 2048, 4096); CAMPAIGN_LADDER = (4, 2 ** 15)      # Nmin, Nmax: the ladder stops at the error floor (protocols.ladder)

def _grid(family, ladder, M_list, **axes):
    """Cartesian product of the axes -> list of (family, kwargs, ladder)"""
    keys = list(axes); out = []
    for vals in itertools.product(*[axes[k] for k in keys]):
        for M in M_list:
            kw = dict(zip(keys, vals)); kw['M'] = M; out.append((family, kw, ladder))
    return out

# The training / validation DATA keep the end time they were generated with on 673d8444 (frozen deploy): the F4 default T
# became 5 on 19 Oct (Sanaa: saturated two-plateau regime and fronts), so the F4 train / val settings PIN the data time
# T = 2 explicitly (labels, records and leak-audit keys unchanged: T is in the run label as _t2). simulation_settings()
# drops this data-only pin, so the a-posteriori validation simulations run the F4 val physics to the new default T = 5.
DATA_T = {'F4': 2.0}

# ------------------------------------------------------------------ training grids (PROPOSED) ------------------------------
def train_settings():
    S = []
    # F1 heater: two interleaved grids (outer / interior values), 2 x 2 x 2 x 2 x |n| and 3 x 2 x 2 x 3 x |n|
    S += _grid('F1', LADDER_A, TRAIN_M, S=(30.0, 110.0), tau=(0.03, 0.08), width=(0.3, 0.55), kappa0=(0.6, 3.0), n_exp=EXPONENTS)
    S += _grid('F1', LADDER_B, TRAIN_M, S=(40.0, 65.0, 90.0), tau=(0.04, 0.06), width=(0.35, 0.5), kappa0=(0.8, 1.3, 2.2), n_exp=EXPONENTS)
    # F2 hot spot
    S += _grid('F2', LADDER_A, TRAIN_M, A=(2.0, 6.0), width=(0.3, 0.55), kappa0=(0.6, 3.0), n_exp=EXPONENTS)
    S += _grid('F2', LADDER_B, TRAIN_M, A=(2.5, 3.5, 5.0), width=(0.35, 0.5), kappa0=(0.8, 1.3, 2.2), n_exp=EXPONENTS)
    # F3 Burgers-conduction: smooth, steep, sin-decay (Taylor-Green analogue)
    for case, grid in (('smooth', dict(mean=(1.3, 1.7), amp=(0.4, 0.6), kappa0=(0.1, 0.3))), ('steep', dict(mean=(1.1, 1.2), amp=(0.8, 0.95), steep=(2.5, 3.5), kappa0=(0.1, 0.3))),
                       ('sindecay', dict(mean=(2.0, 3.0), amp=(1.0, 1.5), kappa0=(0.1, 0.3)))):
        S += _grid('F3', LADDER_A, TRAIN_M, case=(case,), n_exp=EXPONENTS, **grid)
    S += _grid('F3', LADDER_B, TRAIN_M, case=('smooth',), mean=(1.5,), amp=(0.35, 0.65), kappa0=(0.015, 0.03, 0.05), n_exp=EXPONENTS)      # convection-dominated
    # F4 bistable Burgers (KH analogue): growth rate r (a-1)(2-a), viscosity, perturbation
    S += _grid('F4', LADDER_A, TRAIN_M, r=(2.0, 8.0), a=(1.3, 1.6), eps=(0.02, 0.1), kappa0=(0.02, 0.1), n_exp=(0.0, 1.0, 3.0), T=(DATA_T['F4'],))
    S += _grid('F4', LADDER_B, TRAIN_M, r=(4.0,), a=(1.4, 1.5), eps=(0.05,), kappa0=(0.05,), n_exp=(0.7,), T=(DATA_T['F4'],))
    # F6 advection by a decaying velocity (passive scalar in a Taylor-Green field)
    S += _grid('F6', LADDER_A, TRAIN_M, A=(0.5, 2.0), nu=(0.2, 1.0), b=(0.3, 0.6), kappa0=(0.02, 0.2), n_exp=EXPONENTS)
    # F5 is NOT in training (T5: equation transfer)
    return S

def val_settings():
    """interior points of every training family, in no training grid (checked by the leak audit)"""
    S = []
    for M in (128, 512):
        S += [('F1', dict(M=M, S=45.0, tau=0.045, width=0.42, kappa0=0.95, n_exp=n), LADDER_ALL) for n in (0.7, 3.0)]
        S += [('F1', dict(M=M, S=80.0, tau=0.07, width=0.38, kappa0=1.9, n_exp=1.0), LADDER_ALL)]
        S += [('F2', dict(M=M, A=2.8, width=0.42, kappa0=0.95, n_exp=n), LADDER_ALL) for n in (0.7, 3.0)]
        S += [('F2', dict(M=M, A=4.2, width=0.38, kappa0=1.9, n_exp=1.0), LADDER_ALL)]
        S += [('F3', dict(M=M, case='smooth', mean=1.4, amp=0.45, kappa0=0.15, n_exp=n), LADDER_ALL) for n in (0.0, 3.0)]
        S += [('F3', dict(M=M, case='steep', mean=1.15, amp=0.85, steep=2.8, kappa0=0.25, n_exp=1.0), LADDER_ALL)]
        S += [('F3', dict(M=M, case='sindecay', mean=2.5, amp=1.2, kappa0=0.2, n_exp=0.0), LADDER_ALL)]
        S += [('F4', dict(M=M, r=3.0, a=1.45, eps=0.07, kappa0=0.07, n_exp=1.0, T=DATA_T['F4']), LADDER_ALL)]
        S += [('F6', dict(M=M, A=1.0, nu=0.5, b=0.5, kappa0=0.05, n_exp=1.0), LADDER_ALL)]
    return S

# ------------------------------------------------------------------ test groups ---------------------------------------------
def test_settings():
    T = {}
    T['T0'] = [('F1', dict(M=128), LADDER_ALL + (128, 256, 512, 1024)), ('F2', dict(M=128), LADDER_ALL + (128, 256, 512, 1024)),
               ('F3', dict(M=128, case='smooth', kappa0=0.2), LADDER_ALL + (128, 256, 512, 1024)), ('F3', dict(M=128, case='steep', kappa0=0.2), LADDER_ALL + (128, 256, 512, 1024)),
               ('F3', dict(M=128, case='smooth', kappa0=0.02), LADDER_ALL + (128, 256, 512, 1024)),
               ('F1', dict(M=128, S=150.0), LADDER_ALL + (128, 256)), ('F1', dict(M=128, kappa0=10.0), LADDER_ALL + (128, 256)),
               ('F2', dict(M=128, A=5.0, kappa0=3.0), LADDER_ALL + (128, 256, 512, 1024)), ('F1', dict(M=256, kappa0=3.0), LADDER_ALL + (128, 256))]
    T['T1'] = [('F1', dict(M=M, S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=n), LADDER_ALL) for M in (128, 256) for n in EXPONENTS] + \
              [('F2', dict(M=M, A=3.2, width=0.45, kappa0=1.1, n_exp=n), LADDER_ALL) for M in (128, 256) for n in EXPONENTS] + \
              [('F3', dict(M=M, case='sindecay', mean=2.2, amp=1.1, kappa0=0.15, n_exp=n), LADDER_ALL) for M in (128, 256) for n in (0.0, 1.0)] + \
              [('F4', dict(M=M, r=5.0, a=1.35, eps=0.04, kappa0=0.04, n_exp=1.0), LADDER_ALL) for M in (128, 256)] + \
              [('F6', dict(M=M, A=1.5, nu=0.3, b=0.4, kappa0=0.1, n_exp=n), LADDER_ALL) for M in (128, 256) for n in (0.7, 3.0)]
    T['T2'] = [('F1', dict(M=128, S=200.0, n_exp=3.0), LADDER_ALL), ('F1', dict(M=128, kappa0=20.0, n_exp=3.0), LADDER_ALL), ('F2', dict(M=128, A=8.0, kappa0=5.0, n_exp=3.0), LADDER_ALL),
               ('F3', dict(M=128, case='sindecay', mean=2.0, amp=1.0, kappa0=0.05, n_exp=0.0), LADDER_ALL), ('F4', dict(M=128, r=16.0, a=1.3, eps=0.02, kappa0=0.02, n_exp=1.0), LADDER_ALL),
               ('F6', dict(M=128, A=4.0, nu=0.2, b=0.6, kappa0=0.01, n_exp=1.0), LADDER_ALL)]
    T['T3'] = [('F1', dict(M=M), LADDER_ALL + (128, 256)) for M in TEST_M] + [('F2', dict(M=M), LADDER_ALL + (128, 256)) for M in TEST_M] + \
              [('F3', dict(M=M, case='sindecay', mean=2.0, amp=1.0, kappa0=0.2, n_exp=0.0), LADDER_ALL + (128, 256)) for M in TEST_M]
    T['T4'] = [('F1', dict(M=128, diff='diff4'), LADDER_ALL), ('F2', dict(M=128, diff='diff4', kmode='harm'), LADDER_ALL),
               ('F3', dict(M=128, case='smooth', conv='cen4'), LADDER_ALL), ('F3', dict(M=128, case='sindecay', mean=2.0, amp=1.0, kappa0=0.2, n_exp=0.0, conv='cen4', diff='diff4'), LADDER_ALL),
               ('F6', dict(M=128, conv='cen4', diff='diff4'), LADDER_ALL)]
    T['T5'] = [('F5', dict(M=M, S=S, kappa0=k, n_exp=n), LADDER_ALL) for M in (128, 256) for S in (2.0, 5.0, 10.0) for k in (0.02, 0.05, 0.2) for n in (0.7, 1.0)]
    T['T6'] = [('F1', dict(M=128, Lvar=v), LADDER_ALL) for v in ('frozen', 'lagged')] + [('F2', dict(M=128, Lvar=v), LADDER_ALL) for v in ('frozen', 'lagged')] + \
              [('F3', dict(M=128, case='steep', Lvar='frozen'), LADDER_ALL), ('F6', dict(M=128, Lvar='frozen'), LADDER_ALL)]
    T['T0campaign'] = [(fam, kw, CAMPAIGN_LADDER) for fam, kw, _ in T['T0']]
    T['T3sweep'] = [('F1', dict(M=M), CAMPAIGN_LADDER) for M in SWEEP_M] + [('F2', dict(M=M), CAMPAIGN_LADDER) for M in SWEEP_M] + \
                   [('F1', dict(M=M, S=150.0), CAMPAIGN_LADDER) for M in SWEEP_M] + [('F2', dict(M=M, A=5.0, kappa0=3.0), CAMPAIGN_LADDER) for M in SWEEP_M] + \
                   [('F5', dict(M=M), CAMPAIGN_LADDER) for M in SWEEP_M if M <= 2048]
    T['T7'] = [('F1', dict(M=128, S=55.0, tau=0.055, width=0.45, kappa0=1.1), ('tol', 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9)),
               ('F2', dict(M=256, A=3.2, width=0.45, kappa0=1.1), ('tol', 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9)),
               ('F4', dict(M=128, r=5.0, a=1.35, eps=0.04, kappa0=0.04, n_exp=1.0), ('tol', 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8))]
    # T7 extended to M = 1024 (Sanaa R13 / comparator-lane spec §4, 19 Oct night): the same three physics at M = 512 and 1024
    T['T7'] += [(fam, dict(kw, M=M), lad) for fam, kw, lad in list(T['T7']) for M in (512, 1024)]
    # v3 round 2 (21 Oct): the T1 / T5 physics exactly (same kwargs, same exponents; their M = 128 duplicates collapsed) at
    # M = 512, 1024, 2048, on the CAMPAIGN ladder -- the ladder the existing T1 / T5 comparator rows ran (group.py runs
    # campaign_ladder() whatever the setting carries; evaluate.py uses it for every test group), so arms and comparators share Nt
    T['T1hiM'] = _hiM(T['T1']); T['T5hiM'] = _hiM(T['T5'])
    T.update(generalisation_groups())
    T.update(high_q_groups())
    return T

# NN2 generalisation test (Sanaa, 23 Oct 2026; NO retraining): five NEVER-SEEN local families (equations/reaction_transport.py,
# F7-F11; in no training / validation split), one setting each (the class defaults, chosen for high q at coarse N_t; estimate in
# benchmark/generalisation.py), at M = 256 (group G<name>) and M = 1024 (G<name>hiM, the T1 / T1hiM naming). Coarse rungs sit at
# q ~ 0.4 - 0.9; Nt = 4, 6 are expected above q = 1 (the rejected-step / fallback regime). F5 is parked (Sanaa, 23 Oct).
GEN_LADDER = (4, 6, 8, 12, 16, 32, 128)
GEN_CASES = (('GFKPP', 'F7', {}, GEN_LADDER), ('GZELD', 'F9', {}, GEN_LADDER), ('GBL', 'F8', {}, GEN_LADDER), ('GTRAF', 'F10', {}, GEN_LADDER),
             ('GCUBIC', 'F11', {}, GEN_LADDER))
GEN_M_LOW = 256; GEN_M_HIGH = (1024,)
def generalisation_groups():
    T = {}
    for g, fam, kw, lad in GEN_CASES:
        T[g] = [(fam, dict(kw, M=GEN_M_LOW), lad)]
        T[g + 'hiM'] = [(fam, dict(kw, M=M), lad) for M in GEN_M_HIGH]
    return T

# HIGH-q-THROUGHOUT campaign (Sanaa approved 26 Oct; plan PLAN_1D_HIGH_Q_THROUGHOUT_20261025): settings whose Picard contraction rate q
# stays >= ~0.4 on EVERY rung of the ladder and all through the run (transport damped by the implicit conduction, q ~ 0.6 sqrt(a^2 h /
# kappa), with fronts that persist). Groups Q<name> (M = 256, the resolution-check path) and Q<name>hiM (M >= 512); words, predicted q and
# drivers in benchmark/high_q_throughout.py. NO retraining; in no training / validation split.
HQ_CASES = (
    # (low group or None, high group or None, family, kwargs without M, M_low, M_high tuple, ladder)
    ('QBLA', 'QBLAhiM', 'F8', dict(), 256, (1024,), (8, 10, 12, 14, 16, 20, 24, 32, 40)),
    (None, 'QBLThiM', 'F8', dict(T=0.5), None, (1024,), (16, 20, 24, 32, 48, 64)),
    (None, 'QBLShiM', 'F8', dict(kappa0=0.02, k=12.0), None, (1024,), (24, 32, 40, 48, 64)),
    ('QBB', 'QBBhiM', 'F4', dict(r=8.0, a=1.5, eps=0.05, kappa0=0.05, n_exp=1.0, T=2.0, ic='fronts', fw=0.25), 256, (1024,), (48, 64, 80, 96, 128, 160, 192)),
    (None, 'QBBDhiM', 'F4', dict(r=8.0, a=1.5, eps=0.05, kappa0=0.1, n_exp=0.0, T=2.0, ic='fronts', fw=0.35), None, (1024,), (32, 48, 64, 96, 128)),
    (None, 'QBShiM', 'F3', dict(case='steep', mean=1.1, amp=0.9, steep=3.0, kappa0=0.1, n_exp=0.0), None, (512, 1024), (24, 32, 48, 64)),
    ('QZR', None, 'F9', dict(r=40.0), 256, (), (16, 20, 24, 32, 48)),
)
def high_q_groups():
    T = {}
    for lo, hi, fam, kw, mlo, mhi, lad in HQ_CASES:
        if lo: T[lo] = [(fam, dict(kw, M=mlo), lad)]
        if hi: T[hi] = [(fam, dict(kw, M=M), lad) for M in mhi]
    return T

HIM_M = (512, 1024, 2048)
def _hiM(group):
    """the distinct physics of a group (M dropped, first-seen order) at every M of HIM_M, campaign ladder"""
    phys = []
    for fam, kw, _ in group:
        p = (fam, {k: v for k, v in kw.items() if k != 'M'})
        if p not in phys: phys.append(p)
    return [(fam, dict(kw, M=M), CAMPAIGN_LADDER) for M in HIM_M for fam, kw in phys]

# ------------------------------------------------------------------ legacy (18 Oct data families, for the regression tests) ---
def legacy_settings(split):
    L = []
    if split == 'legacy_train_small':
        L += _grid('F1', (4, 8, 16, 32, 64), (128,), S=(30.0, 110.0), tau=(0.03, 0.08), width=(0.3, 0.55), kappa0=(0.6, 3.0))
        L += _grid('F2', (4, 8, 16, 32, 64), (128,), A=(2.0, 6.0), width=(0.3, 0.55), kappa0=(0.6, 3.0))
    elif split == 'legacy_train_small2':
        L += _grid('F1', (6, 12, 24, 48, 96), (128,), S=(40.0, 65.0, 90.0), tau=(0.04, 0.06), width=(0.35, 0.5), kappa0=(0.8, 1.3, 2.2))
        L += _grid('F2', (6, 12, 24, 48, 96), (128,), A=(2.5, 3.5, 5.0), width=(0.35, 0.5), kappa0=(0.8, 1.3, 2.2))
    elif split == 'legacy_burgers_small':
        for k0 in (0.1, 0.3):
            for m, a in ((1.3, 0.4), (1.7, 0.6)): L.append(('F3', dict(M=128, case='smooth', kappa0=k0, mean=m, amp=a), (4, 8, 16, 32, 64)))
        for k0 in (0.015, 0.03): L.append(('F3', dict(M=128, case='smooth', kappa0=k0, mean=1.5, amp=0.35), (4, 8, 16, 32, 64)))
        for k0 in (0.1, 0.3):
            for m, a, st in ((1.1, 0.8, 2.5), (1.2, 0.85, 3.0)): L.append(('F3', dict(M=128, case='steep', kappa0=k0, mean=m, amp=a, steep=st), (4, 8, 16, 32, 64)))
    elif split == 'legacy_val_clean':
        for S, tau, w, k0 in ((45.0, 0.045, 0.42, 0.95), (80.0, 0.07, 0.38, 1.9), (35.0, 0.035, 0.52, 2.6)): L.append(('F1', dict(M=128, S=S, tau=tau, width=w, kappa0=k0), LADDER_ALL))
        for A, w, k0 in ((2.8, 0.42, 0.95), (4.2, 0.38, 1.9), (5.5, 0.52, 0.7)): L.append(('F2', dict(M=128, A=A, width=w, kappa0=k0), LADDER_ALL))
    elif split == 'legacy_burgers_val':
        L += [('F3', dict(M=128, case='smooth', kappa0=0.15, mean=1.4, amp=0.45), LADDER_ALL), ('F3', dict(M=128, case='smooth', kappa0=0.025, mean=1.6, amp=0.55), LADDER_ALL),
              ('F3', dict(M=128, case='steep', kappa0=0.25, mean=1.15, amp=0.85, steep=2.8), LADDER_ALL)]
    else: raise KeyError(split)
    return L

SPLITS = {'train': train_settings, 'val': val_settings}
def simulation_settings(split):
    """the settings of a split for SIMULATIONS that are not its data (the a-posteriori validation lane): the data-only time
    pin DATA_T removed, so every family runs to its current default T (F4: 5). Data generation, loaders, QC and the leak
    audit keep settings(split)."""
    return [(f, {k: v for k, v in kw.items() if not (k == 'T' and f in DATA_T and v == DATA_T[f])}, lad) for f, kw, lad in settings(split)]
def settings(split):
    if split in SPLITS: return SPLITS[split]()
    if split.startswith('legacy_'): return legacy_settings(split)
    if split in test_settings(): return test_settings()[split]
    raise KeyError(split)

def make_equation(family, kw): return FAMILIES[family](**kw)

def labels(split):
    """all run labels of a split (physics + M + Nt) — the keys of the leak audit"""
    out = set()
    for fam, kw, ladder in settings(split):
        eq = make_equation(fam, kw)
        if ladder and ladder[0] == 'tol': out |= {run_label(eq, tol=t) for t in ladder[1:]}
        else: out |= {run_label(eq, Nt=N) for N in ladder}
    return out

def physics_labels(split):
    from ...io.naming import physics_label
    return {physics_label(make_equation(f, kw)) + f"__N{kw.get('M', 128)}" for f, kw, _ in settings(split)}

def size(split):
    return sum(len(l) if l[0] != 'tol' else len(l) - 1 for _, _, l in settings(split))
