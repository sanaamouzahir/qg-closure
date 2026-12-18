"""DELIBERATELY BAD fixture for test_kh2d_all_oneproc.py: builds several cases in one process (the 33614779 failure).
Never imported by the job; never run."""
CASES = {"C1": None, "C2": None}
G_CASES = ("C5", "C1")


def g8_case(case):
    return PA.build(case, rung=0)                         # noqa: F821


def gate(a):
    for case in CASES:                                    # one process, every case: transport refuses the second
        g8_case(case)
    for case in G_CASES:
        PA.build(case, rung=0)                            # noqa: F821
    return 0


def gatecase(a):
    return 0                                              # no single-case binding
