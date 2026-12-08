"""hermes_cases.py -- THE case list of the 1-D HERMES rerun (spec experiments/spec/HERMES_1D_RERUN_spec_DRAFT.md + the 3 Nov brief).

Part 1 (the best plain-Picard cells of the inventory, PLAIN_PICARD_INVENTORY_20261103.md sections 4.2 / 4.3), every one at the
FULL grid ladder M = 256, 512, 1024, 2048 (the setting kwargs of splits T1 / T5, only M changed):
  F1 heater S=55, tau=0.055, w=0.45, kappa0=1.1, n = 0.7, 1, 3;  F2 hot spot A=3.2, w=0.45, kappa0=1.1, n=1;
  F3 Burgers sindecay m=2.2, a=1.1, kappa0=0.15, n=0;  F5 low-Mach S=10, kappa0=0.02, n = 1, 0.7;
  F6 advection A=1.5, nu=0.3, b=0.4, kappa0=0.1, n = 0.7, 3.
  HERMES ladder: Nt = 4, 8, ..., up to the largest Nt the job-1904010 cells of that setting ran (any M).
Part 2 (every 1-D case with no comparator rows under g7 / g8, inventory section 5), at the grids and ladders they ran
(splits GEN_CASES / HQ_CASES; the two ladders of a case that sits in both campaigns are merged):
  Buckley-Leverett (default, M 256 / 1024; T = 0.5 window and low-diffusion k=12 kappa0=0.02, M 1024), cubic flux (256 / 1024),
  Zeldovich (r=20, 256 / 1024; stiff r=40 control, 256), Fisher-KPP (256 / 1024), steep Burgers shock (512 / 1024),
  two-front bistable Burgers (256 / 1024; more diffusive variant, 1024).
Every setting is Lexact (exact L(u): ruling F8, checked by check_cases)."""
import json, re

COMPARATORS = ('ARK3', 'ARK3-NI', 'SDIRK3', 'SSPRK3', 'ETDRK4', 'EXPRB43', 'ROS3P', 'BDF4')   # the job-1904010 comparator set (inventory 1D-6), minus our own schemes
FULL_M = (256, 512, 1024, 2048)
EXPRB43_F5_MMAX = 512             # group.py docstring (v5, 19 Oct): EXPRB43 on F5 (dense Jacobian, global coupling) stays at M <= 512

def _pow2(lo, hi):
    out, n = [], lo
    while n <= hi: out.append(n); n *= 2
    return tuple(out)

GEN_LADDER = (4, 6, 8, 12, 16, 32, 128)
# (key, group words, family, kwargs without M, grids, HERMES ladder)
PART1 = (
    ('F1_n0p7', 'test_group_1', 'F1', dict(S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=0.7), FULL_M, _pow2(4, 256)),
    ('F1_n1',   'test_group_1', 'F1', dict(S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=1.0), FULL_M, _pow2(4, 256)),
    ('F1_n3',   'test_group_1', 'F1', dict(S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=3.0), FULL_M, _pow2(4, 256)),
    ('F2_n1',   'test_group_1', 'F2', dict(A=3.2, width=0.45, kappa0=1.1, n_exp=1.0), FULL_M, _pow2(4, 256)),
    ('F3_sindecay_n0', 'test_group_1', 'F3', dict(case='sindecay', mean=2.2, amp=1.1, kappa0=0.15, n_exp=0.0), FULL_M, _pow2(4, 512)),
    ('F5_S10_k0p02_n1',   'test_group_5', 'F5', dict(S=10.0, kappa0=0.02, n_exp=1.0), FULL_M, _pow2(4, 256)),
    ('F5_S10_k0p02_n0p7', 'test_group_5', 'F5', dict(S=10.0, kappa0=0.02, n_exp=0.7), FULL_M, _pow2(4, 256)),
    ('F6_n0p7', 'test_group_1', 'F6', dict(A=1.5, nu=0.3, b=0.4, kappa0=0.1, n_exp=0.7), FULL_M, _pow2(4, 128)),
    ('F6_n3',   'test_group_1', 'F6', dict(A=1.5, nu=0.3, b=0.4, kappa0=0.1, n_exp=3.0), FULL_M, _pow2(4, 256)),
)
PART2 = (
    ('F8_buckley_leverett', 'buckley_leverett', 'F8', dict(), (256, 1024), tuple(sorted(set(GEN_LADDER) | {8, 10, 12, 14, 16, 20, 24, 32, 40}))),
    ('F8_buckley_leverett_T0p5', 'buckley_leverett_longer_time_window_T0p5', 'F8', dict(T=0.5), (1024,), (16, 20, 24, 32, 48, 64)),
    ('F8_buckley_leverett_sharp', 'buckley_leverett_low_diffusion_sharp_fronts', 'F8', dict(kappa0=0.02, k=12.0), (1024,), (24, 32, 40, 48, 64)),
    ('F11_cubic_flux', 'cubic_flux_transport', 'F11', dict(), (256, 1024), GEN_LADDER),
    ('F9_zeldovich', 'zeldovich_combustion', 'F9', dict(), (256, 1024), GEN_LADDER),
    ('F9_zeldovich_stiff_r40', 'zeldovich_stiff_reaction_control', 'F9', dict(r=40.0), (256,), (16, 20, 24, 32, 48)),
    ('F7_fisher_kpp', 'fisher_kpp', 'F7', dict(), (256, 1024), GEN_LADDER),
    ('F3_steep_shock', 'burgers_steep_shock', 'F3', dict(case='steep', mean=1.1, amp=0.9, steep=3.0, kappa0=0.1, n_exp=0.0), (512, 1024), (24, 32, 48, 64)),
    ('F4_two_front', 'bistable_burgers_two_front_start', 'F4', dict(r=8.0, a=1.5, eps=0.05, kappa0=0.05, n_exp=1.0, T=2.0, ic='fronts', fw=0.25), (256, 1024), (48, 64, 80, 96, 128, 160, 192)),
    ('F4_two_front_diffusive', 'bistable_burgers_two_front_start_more_diffusive', 'F4', dict(r=8.0, a=1.5, eps=0.05, kappa0=0.1, n_exp=0.0, T=2.0, ic='fronts', fw=0.35), (1024,), (32, 48, 64, 96, 128)),
)


def all_cases(only=None):
    """[dict(case_id, key, part, group_words, family, kw (with M), M, ladder, setting json)], one per (setting, M); only = a set of
    case_ids or keys to keep (None = all)"""
    out = []
    for part, tab in ((1, PART1), (2, PART2)):
        for key, gw, fam, kw0, Ms, lad in tab:
            for M in Ms:
                kw = dict(kw0, M=int(M)); cid = f'{key}__M{int(M)}'
                if only and cid not in only and key not in only: continue
                out.append(dict(case_id=cid, key=key, part=part, group_words=gw, family=fam, kw=kw, M=int(M), ladder=tuple(int(n) for n in lad),
                                setting=json.dumps(kw, sort_keys=True)))
    return out


def comparators_for(case):
    return tuple(c for c in COMPARATORS if not (c == 'EXPRB43' and case['family'] == 'F5' and case['M'] > EXPRB43_F5_MMAX))


def make_eq(case):
    from HighOrderIntegration.ml.training import splits
    return splits.make_equation(case['family'], dict(case['kw']))


def case_stem(case):
    """'<group words>__<arm_tree.setting_words(equation name, kwargs)>' with '.' -> 'p' (schema: one stem across the M of a setting)"""
    from HighOrderIntegration.benchmark import arm_tree as AT
    from HighOrderIntegration.io.naming import physics_label
    eq = make_eq(case)
    s = AT.setting_words(physics_label(eq).split('_')[1], dict(case['kw']))
    s = f"{case['group_words']}__{s}".replace('.', 'p')
    s = re.sub(r'[^A-Za-z0-9_.-]', '_', s)
    return s


def check_cases(cases):
    """[problems]: every setting builds, is Lexact, its stem is unique per key and shared across its M"""
    from HighOrderIntegration.io.naming import physics_label
    bad = []; stems = {}
    for c in cases:
        try: eq = make_eq(c)
        except Exception as e: bad.append(f"{c['case_id']}: does not build ({type(e).__name__}: {e})"); continue
        if 'Lexact' not in physics_label(eq): bad.append(f"{c['case_id']}: not Lexact ({physics_label(eq)}): ruling F8")
        if int(getattr(eq, 'M', eq.n)) != c['M']: bad.append(f"{c['case_id']}: M {getattr(eq, 'M', eq.n)} != {c['M']}")
        st = case_stem(c); stems.setdefault(c['key'], set()).add(st)
    for k, s in stems.items():
        if len(s) != 1: bad.append(f'{k}: stems differ across M: {sorted(s)}')
    allst = [next(iter(s)) for s in stems.values()]
    if len(set(allst)) != len(allst): bad.append('two settings share a stem')
    return bad
