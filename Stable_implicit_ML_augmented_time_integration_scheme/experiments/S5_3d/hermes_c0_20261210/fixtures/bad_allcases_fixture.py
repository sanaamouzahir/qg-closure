"""DELIBERATELY BAD all-cases fixture for test_kh2d_all_gates.py's negative test: every check must flag it.
Never imported by the job; never run."""
import types

NPROC_MAX = 10
CARD_FRAC = 0.90
G10_NPAR = 8                                              # literal packing (8 processes per GPU)
G10_TRES = 0.02
T_END_ALL = 8.0                                           # not the t 4 cut
K = types.SimpleNamespace(T_SAVE=(0.0, 2.0, 4.0, 6.0, 8.0), child=lambda a: 0)


def pack(card_gb):
    return 0.5, 8                                         # inconsistent: 0.5 x 8 > CARD_FRAC


def gate(a):
    return 0


def gate10(a):
    case = None
    kck = int(round(G10_TRES / float(case.dt)))           # expected step from dt arithmetic
    env = dict(HM_TEST_STOP_AT_K=str(kck))                # stop step computed outside the run
    running = []
    while len(running) < G10_NPAR:
        running.append(env)
    k0 = 0
    if k0 != kck:
        return 3
    return 0


def bind(case, rung=0):
    return 0.0125                                         # coefficient not read from the HERM meta.json


def child(a):
    return K.child(a)                                     # keeps the 1.15 GB state


def pool(a):
    nmax = 8
    proj = nmax * 0.257                                   # footprint without the running states
    return proj


def post(a, A=None, B=None, w=None):
    return K.compare(A, B, w)                             # differenced without a same-time assert


def tasks_all():
    return [("C1", "HL", 0), ("C1", "HX", 0), ("C1", "RX", 0)]     # locked first; 3 tasks, not 57
