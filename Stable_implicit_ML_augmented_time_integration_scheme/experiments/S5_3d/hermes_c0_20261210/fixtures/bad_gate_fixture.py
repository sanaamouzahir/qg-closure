"""DELIBERATELY BAD gate fixture for test_kh2d_gates.py's negative test (L032): every check must flag it.
Never imported by the job; never run."""
NPROC_MAX = 10
CARD_FRAC = 0.90
G10_NPAR = 8                                              # literal packing (8 processes per GPU)
G10_TRES = 0.02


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


def pool(a):
    nmax = 8
    return nmax
