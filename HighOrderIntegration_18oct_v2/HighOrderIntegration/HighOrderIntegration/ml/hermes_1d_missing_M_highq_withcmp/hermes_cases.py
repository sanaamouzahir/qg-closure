"""hermes_cases.py (HERMES + comparators lane, 10 Nov 2026) -- the four high-q (case, M) cells of the 1-D HERMES rerun that no job has
run: two-front bistable Burgers (F4_two_front) and Buckley-Leverett (F8_buckley_leverett, T = 0.25) at M = 512 and 2048. It shadows the
rerun's hermes_cases.py for hermes_job.py (run through withcmp_job.py). Plain Picard (HERMES) AND the 8 comparators of job 1904765
(ARK3, ARK3-NI, SDIRK3, SSPRK3, ETDRK4, EXPRB43, ROS3P, BDF4: the rerun's comparators_for, unchanged).

NOTHING is redefined: the settings (kwargs), group words, families, HERMES dt ladders, the comparator set, make_eq, case_stem and
check_cases are those of ../hermes_1d_rerun/hermes_cases.py, loaded from that file (byte-checked by the submit script against the rerun
manifest). Only the grid list changes. The case dicts are built by the rerun's own all_cases() on those grids, so case_id / stem /
setting / ladder are exactly what job 1904765 would have built at that M."""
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

CELLS = {'F4_two_front': (512, 2048), 'F8_buckley_leverett': (512, 2048)}     # (setting key: grids)
COMPARATORS_RUN = R.COMPARATORS                                              # all 8, as job 1904765 (comparators_for per case)


def all_cases(only=None):
    """the four cells, built by the rerun's all_cases() on these grids only; only = a set of case_ids or keys (as the rerun)"""
    sub = lambda tab: tuple((k, g, f, kw, CELLS[k], lad) for k, g, f, kw, _Ms, lad in tab if k in CELLS)
    saved = R.PART1, R.PART2
    try:
        R.PART1, R.PART2 = sub(saved[0]), sub(saved[1])
        return R.all_cases(only)
    finally:
        R.PART1, R.PART2 = saved
