"""E28 T7/T8: force GCRO(true_check=True) in the T1-harness inner solve (this process only).  true_check verifies every
convergence claim with the true residual b - A delta (one extra A product) and continues from it on a mismatch
(e28_precond.GCRO, added by T1 after it found false convergences from kept-space drift across restart cycles).
Import this module before calling t7_sweep.run_cell; LAST holds the last solve's true-check record."""
import e28_precond as P

LAST = {}
_orig = P.Step28.inner_solve


def inner_solve(self, prec, tau, cap=100, b=None, kept=None, true_check=True):
    d, rec = _orig(self, prec, tau, cap=cap, b=b, kept=kept, true_check=True)
    LAST.clear()
    LAST.update({"true_restarts": rec.get("true_restarts", 0), "true_checks": rec.get("true_checks", [])})
    return d, rec


P.Step28.inner_solve = inner_solve
