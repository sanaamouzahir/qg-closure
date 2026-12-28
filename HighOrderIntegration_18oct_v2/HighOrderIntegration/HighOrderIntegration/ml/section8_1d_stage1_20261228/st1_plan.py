"""st1_plan.py -- cells, ladders and tasks of Stage 1 of SPEC "experiments of Section 8, HERM Part I" (28 Dec 2026), Section 4
(one dimension, mseas). Pure: no run, no file written.

Cases (spec 4): the four cases of the final 1-D job, unchanged = p1_plan.CASES rows F1_n1 (T_f 1.5), F6_n0p7 (5), F3_sindecay_n0 (5),
F9_zeldovich (3); the low-Mach case is not run. Grids M = 256, 512, 1024, 2048 (p1_plan.FULL_M). p1_plan.py is shipped byte for
byte from the final job's package (manifest c389061f) and is the only source of the cases, the HERM ladder and the piece-tolerance
series.
Schemes:
  HERM31new   the new HERM(3,1) of Sanaa 28 Dec (s8_herm31new, switch piece_exit ON), arm 'on', B 19, piece tolerance per case as in
              the final job (p1_plan.PIECE_TOL); rungs = the final job's HERM ladder (p1_plan.herm_rungs: stored + fill-in + extra).
  comparators ARK4, SBDF4, SBDF5, AdamsPade5 (+ ARK5 only with S8_WITH_ARK5=1: it failed the Stage 0 heat-equation slope check,
              spec 1.5 "a method that fails is not run further"; Sanaa decides). Start: HERM(1,2) ramp for the multistep methods
              (s8_methods, start_values 'herm_ramp'), the lab ramp protocol for the one-step ARK methods.
  Ladder (spec 4.5): the N of the HERM ladder of the cell, then N doubled from the largest of them until err_l2 < max(1e-11,
              3 x reference floor) or N = 2^20; a failed / non-finite run is kept as a row. Guards of the final job kept (declared):
              a run whose wall exceeds 3600 s ends the doubling; a (cell, scheme) unit stops after 24 h of compute.
  ETDRK4      not run: its rows of the final job are reused (reused/final_job_rows.csv).
References: the stored Radau references of the final job (read only; never recomputed): HOI_REF_DIR = that run's references/."""
import os, sys, math, json

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
_DEV = os.path.join(os.path.dirname(HERE), 'section8_1d_20261228')     # laptop branch layout (the package ships the s8 files flat)
if not os.path.isfile(os.path.join(HERE, 's8_methods.py')) and os.path.isdir(_DEV) and _DEV not in sys.path: sys.path.append(_DEV)
import p1_plan as P1

KEYS = ('F1_n1', 'F6_n0p7', 'F3_sindecay_n0', 'F9_zeldovich')
FULL_M = P1.FULL_M
BUDGET = P1.BUDGET
HERM = 'HERM31new'
CMP_DEFAULT = ('ARK4', 'SBDF4', 'SBDF5', 'AdamsPade5')
CMP_OPTIONAL = ('ARK5',)
REUSED = ('ETDRK4',)
NMAX = 2 ** 20
ERR_FLOOR_ABS = 1e-11
FLOOR_FACTOR = 3.0
RUN_WALL_CAP_S = 3600.0
UNIT_BUDGET_H = 24.0
ORDERS = {'HERM31new': 5, 'ARK4': 4, 'ARK5': 5, 'SBDF4': 4, 'SBDF5': 5, 'AdamsPade5': 5, 'ETDRK4': 4}
# identity gate (rule of Sanaa 28 Dec, built into the job): M 256; no fallback / fallbacks without and with rejected pieces
GATE_RUNS = (('F1_n1', 80), ('F3_sindecay_n0', 160), ('F3_sindecay_n0', 60))
GATE_M = 256
# Sanaa 28 Dec (DECISIONS_20261228): tol_p = 1e-7 in EVERY production run (hermlocked.PIECE_TOL, the lock's piece tolerance =
# piece_tol switch OFF); the full-step tolerance stays 3e-10. The final job ran F3 with the switch ON (tol_p 3e-10, p1_plan.PIECE_TOL),
# so the Stage-1 F3 HERM rows differ from the final job's F3 HERM rows in tol_p. The identity gate runs at the LOCKED tolerances
# (switch off, tol_p 1e-7): it tests the code change, not the setting.
PROD_PIECE_TOL = False
GATE_PIECE_TOL = False
PROD_SERIES = 'ptol1e-7_B19'
GATE_RUNS_RUN_ONE = (('F1_n1', 80), ('F3_sindecay_n0', 160))      # the same, through hl_driver.run_one (records on)


def comparators():
    return CMP_DEFAULT + (CMP_OPTIONAL if os.environ.get('S8_WITH_ARK5', '') == '1' else ())


def threshold(floor):
    f = float(floor) if floor is not None and math.isfinite(float(floor)) else 0.0
    return max(ERR_FLOOR_ABS, FLOOR_FACTOR * f)


def cells():
    """the p1_plan cells of the four cases (unchanged), M 256 .. 2048"""
    return [c for c in P1.cells(tf={}) if c['key'] in KEYS]


def herm_N(cell):
    return sorted({int(r['N']) for r in P1.herm_rungs(cell)})


def ladder_doubling(Ns, N):
    """the next N of the doubling stage after N (None at the cap)"""
    n = 2 * int(N)
    return n if n <= NMAX else None


def mem_guess_mb(kind, M):
    base = {256: 250, 512: 300, 1024: 400, 2048: 600}.get(int(M), 600)
    return base * (2 if kind == 'gate' else 1)


def task_id(kind, cell_id, extra=''):
    return f'{kind}__{cell_id}' + (f'__{extra}' if extra else '')
