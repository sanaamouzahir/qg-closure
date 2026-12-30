"""st3_plan.py -- cells, ladders and tasks of package v3 (SPEC_8 section 2 item 3, 29 Dec 2026; SPEC_9 section 2). Pure: no run.

Cases: the four 1-D cases of Part I = st1_plan.KEYS of package v2 (heated rod F1_n1 T_f 1.5, advection-diffusion F6_n0p7 T_f 5,
viscous Burgers F3_sindecay_n0 T_f 5, Zeldovich front F9_zeldovich T_f 3); NO low-Mach heated gas (SPEC_9 2). Grids M = 256, 512,
1024, 2048. Cells, HERM ladders, thresholds, doubling rule, guards: st1_plan / p1_plan of package v2, unchanged (imported).
HERM variants: the five members HERM(3,1), HERM(3,3), HERM(4,4), HERM(6,2), HERM(7,1) x the three rule sets RL, R1, R2 (SPEC_3_rev2
2.2) = 15 variants, each on the cell's HERM ladder (the final job's ladder, p1_plan.herm_rungs; the same N for every variant).
  HERM31/RL = the new HERM(3,1) of 28 Dec itself (s8_herm31new, piece exit ON) = the package v2 HERM run, scheme label 'HERM31new'.
  every other variant = s8_hermrp.build_scheme(member, rules) (the generic path; switch ON).
  All: B = 19, tol 3e-10, tol_p 1e-7 everywhere (piece_tol switch OFF), exit rule ON, plain fixed point.
Comparators (six, Section 8): ARK4, ARK5, SBDF4, SBDF5, AdamsPade5 (s8_methods, as v2) and ETDRK4 (the lab's registry scheme, RUN
  FRESH on the same ladder rule, not reused). Ladder (spec 4.5 of v2): the HERM N of the cell, then doubling until err_l2 < max(1e-11,
  3 x reference floor) or N = 2^20; guards 3600 s per run, 24 h per unit (v2).
References: the final 1-D job's stored Radau references, read only (as v2)."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
for _d in ('section8_1d_stage1_20261228', 'section8_1d_members_20261229', 'section8_1d_20261228'):     # laptop branch layout
    _p = os.path.join(os.path.dirname(HERE), _d)
    if not os.path.isfile(os.path.join(HERE, 'st1_plan.py')) and os.path.isdir(_p) and _p not in sys.path: sys.path.append(_p)
import st1_plan as S1          # noqa: E402  (package v2 plan: cells, ladders, thresholds)

P1 = S1.P1
KEYS = S1.KEYS
FULL_M = S1.FULL_M
BUDGET = S1.BUDGET
MEMBERS = ('HERM31', 'HERM33', 'HERM44', 'HERM62', 'HERM71')
RULES = ('RL', 'R1', 'R2')
COMPARATORS = ('AdamsPade5', 'SBDF4', 'SBDF5', 'ARK4', 'ARK5', 'ETDRK4')
NMAX = S1.NMAX
RUN_WALL_CAP_S = S1.RUN_WALL_CAP_S
UNIT_BUDGET_H = S1.UNIT_BUDGET_H
PROD_PIECE_TOL = False                 # tol_p 1e-7 everywhere (Sanaa 28 Dec)
PROD_SERIES = 'ptol1e-7_B19'
GATE_M = 256
GATE_RUNS = S1.GATE_RUNS               # the v2 identity gate of the new HERM(3,1), unchanged
GATE_GENERIC = (('F1_n1', 80), ('F3_sindecay_n0', 160))   # generic HERM31/RL vs the new HERM(3,1): bit-identical
ORDERS = {'HERM31': 5, 'HERM33': 7, 'HERM44': 9, 'HERM62': 9, 'HERM71': 9,   # design orders (s8_cheap_coef member tables)
          'ARK4': 4, 'ARK5': 5, 'SBDF4': 4, 'SBDF5': 5,
          'AdamsPade5': 5, 'ETDRK4': 4}
threshold = S1.threshold
ladder_doubling = S1.ladder_doubling


def variant(member, rules): return f'{member}_{rules}'


def variants():
    return [(m, r) for m in MEMBERS for r in RULES]


def label(member, rules):
    """scheme label in the tables: HERM31/RL = 'HERM31new' (the v2 label), else 'HERM33_R1' etc."""
    return 'HERM31new' if (member, rules) == ('HERM31', 'RL') else variant(member, rules)


def cells(): return S1.cells()
def herm_N(cell): return S1.herm_N(cell)


def mem_guess_mb(kind, M):
    base = {256: 250, 512: 300, 1024: 400, 2048: 600}.get(int(M), 600)
    return base * (2 if kind == 'gate' else 1)


def task_id(kind, cell_id, extra=''):
    return f'{kind}__{cell_id}' + (f'__{extra}' if extra else '')
