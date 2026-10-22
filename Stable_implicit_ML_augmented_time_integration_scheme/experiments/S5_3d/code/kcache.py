"""kcache -- the guard against stale compiled energy-row kernels when one process builds more than one case context.

The defect it guards (rhs/jaxfluids_heat.py, not edited): L3D caches `_K['x4r_' + mode] = e6_core.Kernels(er)` keyed by the
mode only, and Kernels closes over the FIRST context's heat residual (ops.RG.f, through er._K).  A second context in the
same process then gets shifted solves that invert the first case's (I - g dt L) while L.apply is the second case's.
x3_heatpc._JK (the multigrid preconditioner kernels, keyed by dx only) has the same flaw; it only changes convergence.
Production and the S5 / cost jobs run one case per process, so they never meet it; laptop tests and any multi-case
process must call new_context(ops) right after building a context.

    new_context(ops)          clear both caches when ops is not the context the caches were built for; remember ops
    check(ops)                assert every cached Kernels entry closes over THIS ops' heat residual (AssertionError)
"""
import sys

_STATE = {"ops": None}


def _caches():
    out = []
    jh = sys.modules.get("integrators.rhs.jaxfluids_heat")
    if jh is not None:
        out.append(("jaxfluids_heat._K", jh._K))
    x3 = sys.modules.get("x3_heatpc")
    if x3 is not None and hasattr(x3, "_JK"):
        out.append(("x3_heatpc._JK", x3._JK))
    return out


def new_context(ops):
    """call right after a case context (its ops) is built; returns the names of the caches cleared"""
    cleared = []
    if _STATE["ops"] is not None and _STATE["ops"] is not ops:
        for name, c in _caches():
            if c:
                c.clear()
                cleared.append(name)
    _STATE["ops"] = ops
    return cleared


def _closes_over(fn, target, depth=0, seen=None):
    """True when fn (a function, a jitted function, a bound method) reaches `target` through closures / __self__"""
    if seen is None:
        seen = set()
    if fn is None or depth > 8 or id(fn) in seen:
        return False
    seen.add(id(fn))
    if fn is target:
        return True
    if getattr(fn, "__self__", None) is target:
        return True
    inner = getattr(fn, "__wrapped__", None)
    if inner is not None and _closes_over(inner, target, depth + 1, seen):
        return True
    for cell in (getattr(fn, "__closure__", None) or ()):
        try:
            v = cell.cell_contents
        except ValueError:
            continue
        if v is target or getattr(v, "__self__", None) is target:
            return True
        if callable(v) and _closes_over(v, target, depth + 1, seen):
            return True
    return False


def check(ops):
    """every cached e6_core.Kernels of jaxfluids_heat._K must close over ops.RG (the current heat residual)"""
    jh = sys.modules.get("integrators.rhs.jaxfluids_heat")
    if jh is None:
        return 0
    n = 0
    for key, kern in jh._K.items():
        ok = _closes_over(getattr(kern, "B", None), ops.RG) or _closes_over(getattr(kern, "q", None), ops.RG)
        assert ok, ("stale compiled energy-row kernels: jaxfluids_heat._K[%r] belongs to another case context" % key)
        n += 1
    return n
