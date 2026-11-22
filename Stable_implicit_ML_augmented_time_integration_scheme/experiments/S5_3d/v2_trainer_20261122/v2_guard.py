"""v2_guard.py -- the shared solver state an L3D construction / solve writes (equal-error lane's smoke failure, 22 Nov):
jaxfluids_heat.L3D.__init__ sets prob.ops.un = uP (EnergyRow('exact').coupling reads J_G at ops.un) and
force_exact_5field, re-points the cached Kernels' .er (module dict _K), and every solve appends to prob.solves and bumps
prob.n_heat_jvp_in_solves.  Any L the trainer builds (unroll solves, transposed solves, u* targets, d_tight) must leave
the problem exactly as it found it, so a live twin march is never shifted.
    with guarded(prob): ...     snapshot -> body -> restore (ops.un, ops.force_exact_5field, every _K kernel's er,
                                prob.solves length, prob.n_heat_jvp_in_solves).  ENABLED[0] False = no-op (the test's
                                negative control only)."""
import contextlib

ENABLED = [True]
_MISSING = object()


def _kernels():
    try:
        from integrators.rhs import jaxfluids_heat as JH
        return JH._K
    except Exception:                                    # noqa: BLE001
        return {}


@contextlib.contextmanager
def guarded(prob):
    if not ENABLED[0]:
        yield
        return
    ops = getattr(prob, "ops", None)
    snap = dict(un=getattr(ops, "un", _MISSING) if ops is not None else _MISSING,
                fx=getattr(ops, "force_exact_5field", _MISSING) if ops is not None else _MISSING,
                ker={k: getattr(v, "er", _MISSING) for k, v in _kernels().items()},
                ns=len(prob.solves) if isinstance(getattr(prob, "solves", None), list) else None,
                nh=getattr(prob, "n_heat_jvp_in_solves", _MISSING))
    try:
        yield
    finally:
        if ops is not None:
            for a, key in (("un", "un"), ("force_exact_5field", "fx")):
                if snap[key] is _MISSING:
                    if hasattr(ops, a):
                        try:
                            delattr(ops, a)
                        except AttributeError:
                            pass
                else:
                    setattr(ops, a, snap[key])
        K = _kernels()
        for k in list(K):
            if k in snap["ker"]:
                if snap["ker"][k] is not _MISSING:
                    K[k].er = snap["ker"][k]
            else:
                del K[k]                                 # a kernel set first built inside: not left behind
        if snap["ns"] is not None:
            del prob.solves[snap["ns"]:]
        if snap["nh"] is not _MISSING:
            prob.n_heat_jvp_in_solves = snap["nh"]


@contextlib.contextmanager
def scheme_guarded(sch, opts=None):
    """the scheme's own solves used OUTSIDE its march (u* targets, references): eq_passes' snapshot / restore of every
    record the scheme keeps (counters, ledger, warm store, f-cache, L, Lpoint, inexact tolerance, ...) + guarded(prob)
    + the given option overrides restored"""
    import os
    import sys
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eqerr_20261122")
    if d not in sys.path:
        sys.path.insert(1, d)
    import eq_passes as EP
    snap = EP._snapshot(sch)
    keep = {k: sch.o.get(k, _MISSING) for k in (opts or {})}
    hook, sch.pass_hook = sch.pass_hook, None
    try:
        with guarded(sch.prob_raw):
            for k, v in (opts or {}).items():
                sch.o[k] = v
            sch._itol = None
            with sch.led.suppress():
                yield
    finally:
        for k, v in keep.items():
            if v is _MISSING:
                sch.o.pop(k, None)
            else:
                sch.o[k] = v
        EP._restore(sch, snap)
        sch.pass_hook = hook
