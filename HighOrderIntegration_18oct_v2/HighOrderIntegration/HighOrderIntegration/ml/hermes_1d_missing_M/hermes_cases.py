"""hermes_cases.py (missing-resolution lane, 9 Nov 2026) -- the (case, M) cells job 1904765 did NOT run, so that every case of the 1-D
HERMES rerun has M = 256, 512, 1024 and 2048. It shadows the rerun's hermes_cases.py for hermes_job.py (run through missing_job.py).

NOTHING is redefined: the settings (kwargs), group words, families, HERMES dt ladders, the comparator set, the EXPRB43 low-Mach limit,
make_eq, case_stem and check_cases are those of ../hermes_1d_rerun/hermes_cases.py, loaded from that file (byte-checked by the submit
script against the rerun manifest). Only the grid list of each setting changes: FULL_M minus the grids job 1904765 ran. The case dicts
are built by the rerun's own all_cases() on those grids, so case_id / stem / setting / ladder are exactly what job 1904765 would have
built at that M.

Tiers (HERMES_MISSING_TIER = lowq | highq), from the measured q of the stored job-1904765 HERMES runs of each setting (q_map, high q =
q >= 0.4, the project rule; runs with no recorded q not counted):
  lowq  = settings where at least half of the runs with a recorded q are low q: Fisher-KPP (8 low / 4 high), cubic flux (7 / 5),
          Zeldovich r = 20 (6 / 6), steep Burgers shock (4 / 4)
  highq = the rest: Buckley-Leverett T = 0.25 (5 / 15), T = 0.5 (0 / 6), sharp fronts (0 / 5), two-front bistable Burgers (6 / 8),
          its more diffusive variant (2 / 3), Zeldovich stiff r = 40 (2 / 3)
Part 1 settings (heated rod, hot spot, sine-decay Burgers, low-Mach gas, varying-velocity transport) already have all four M: none."""
import os, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
RERUN_DIR = os.environ.get('HERMES_RERUN_DIR') or os.path.join(os.path.dirname(HERE), 'hermes_1d_rerun')
_spec = importlib.util.spec_from_file_location('hermes_cases_rerun_1904765', os.path.join(RERUN_DIR, 'hermes_cases.py'))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

COMPARATORS = R.COMPARATORS
FULL_M = R.FULL_M
EXPRB43_F5_MMAX = R.EXPRB43_F5_MMAX
GEN_LADDER = R.GEN_LADDER
comparators_for = R.comparators_for
make_eq = R.make_eq
case_stem = R.case_stem
check_cases = R.check_cases

TIERS = {
    'lowq': ('F7_fisher_kpp', 'F11_cubic_flux', 'F9_zeldovich', 'F3_steep_shock'),
    'highq': ('F8_buckley_leverett', 'F8_buckley_leverett_T0p5', 'F8_buckley_leverett_sharp', 'F4_two_front', 'F4_two_front_diffusive',
              'F9_zeldovich_stiff_r40'),
}


def missing_grids():
    """{key: (M not run by job 1904765, in FULL_M order)} for every setting of the rerun (empty tuple = complete)"""
    return {k: tuple(M for M in FULL_M if M not in Ms) for tab in (R.PART1, R.PART2) for k, _g, _f, _kw, Ms, _l in tab}


def tier():
    t = os.environ.get('HERMES_MISSING_TIER', '')
    if t not in TIERS: raise SystemExit(f'HERMES_MISSING_TIER={t!r}: set it to one of {sorted(TIERS)} (the submit script does)')
    return t


def all_cases(only=None, which=None):
    """the missing (case, M) cells of tier `which` (default: HERMES_MISSING_TIER), built by the rerun's all_cases() on the missing
    grids only; only = a set of case_ids or keys (as the rerun)"""
    keep = set(TIERS[which or tier()]); miss = missing_grids()
    sub = lambda tab: tuple((k, g, f, kw, miss[k], lad) for k, g, f, kw, _Ms, lad in tab if k in keep and miss[k])
    saved = R.PART1, R.PART2
    try:
        R.PART1, R.PART2 = sub(saved[0]), sub(saved[1])
        return R.all_cases(only)
    finally:
        R.PART1, R.PART2 = saved
