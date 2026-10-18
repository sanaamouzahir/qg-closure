"""Test helpers: locate the ORIGINAL experiment code (imported read-only, never copied) and the package.

L008 / L011: every identity test compares the package against the production code path itself (the experiment modules
that ran the results), never against a re-implementation and never against the package itself.  The references:
  x4_rhem2_v2.py  11526ba5...  the step that produced the production round-1 / ceiling results (jobs 26097951 /
                               26101337, runner e31_run_x4r2.py 4387a0d5...)  = PRIMARY reference
  x4_rhem2_v3.py  f206955a...  the same numerics + attempt records (runner e31_run_x4r2_v3.py 4c8f919d..., the spec's
                               named production runner; laptop only so far)
  x4_re31_v2.py / x4_re31_v3.py  the 3-D drivers (their run() loop is the package march's reference)
The sha256 of each reference file is asserted before use (a changed file is not the reference any more).
"""
import hashlib
import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(TESTS)
ROOT = os.path.dirname(PKG)
EXP = os.path.join(ROOT, "experiments")
X4C = os.path.join(EXP, "X4_hem_novelty", "scheme", "code")
E27C = os.path.join(EXP, "E27_order4_recovery", "code")

SHA = {
    os.path.join(X4C, "x4_rhem2_v2.py"): "11526ba59b8a0c1d5004ace8a6a53a6f738287331d39c58555ca701b214eee42",
    os.path.join(X4C, "x4_rhem2_v3.py"): "f206955a4cf01cc6b640274637840f0e76a9537ed16f4cf38bcd369e216e0ceb",
    os.path.join(X4C, "x4_re31_v2.py"): "668a59603e2a3ac09bd67ed61e50ab56cf8cb109a02fe17500886b9cb943d8b7",
    os.path.join(X4C, "x4_re31_v3.py"): "ecd0eb36170e193214e0a5e36c888f85b39ddd208b9b41b3c5b2201a20207400",
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_refs():
    for p, want in SHA.items():
        got = sha256(p)
        assert got == want, ("reference file changed", p, got, want)


def path_setup():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    if X4C not in sys.path:
        sys.path.append(X4C)                     # appended: never shadows the package


def refs():
    """(R2, R3, A2, A3, B1, BV): reference steps v2 / v3, reference 3-D drivers v2 / v3, 1-D problem modules."""
    check_refs()
    path_setup()
    import x4_rhem2_v2 as R2
    import x4_rhem2_v3 as R3
    import x4_re31_v2 as A2
    import x4_re31_v3 as A3
    import x4_rbench1d as B1
    import x4_rbench1d_v2 as BV
    assert A2.R is R2 and A3.R is R3
    for m in (R2, R3, A2, A3):
        assert os.path.dirname(os.path.abspath(m.__file__)) == X4C, m.__file__
    return R2, R3, A2, A3, B1, BV


def package():
    path_setup()
    from integrators.scheme import rhem2 as P
    from integrators.scheme import march as PM
    from integrators.scheme import addons as PA
    assert os.path.dirname(os.path.dirname(os.path.abspath(P.__file__))) == PKG, P.__file__
    return P, PM, PA
