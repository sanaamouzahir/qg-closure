"""E13 shared stop rule = the USER RULING of 2026-10-07 (binding for every E13 march from the ruling on).

    stop when ||G_k|| <= 1e-6 ||G0||                                   (unchanged 1e-6 clause)
    floor: registered at the first stall (||G_k|| >= 0.9 ||G_{k-1}||, k >= 1) as min over PASSES ONLY (k >= 1),
           never including ||G0||
    accept on the floor (||G_k|| <= 10 floor) ONLY IF floor <= 1e-3 ||G0||; if a stall registers a floor > 1e-3 ||G0||,
           the step FAILS and the march ends there
    caps unchanged (10 passes / 100 inner iterations): hitting the pass cap without a stop = cap_hit (as before)

Drop-in for c4_step.S0Rule: same constructor (g0, rel=1e-6, fac=10.0) and update(g) -> (stop, kind).
kind in {"S0_rel1e-6", "S0fix_10x_floor", "S0fix_FAIL_floor"}; on "S0fix_FAIL_floor" update returns (True, kind) so the
step loop exits; the march driver MUST check `rule.failed` (or kind) and end the march (status "failed_stop_rule").
Use: `import c4_step as CS; CS.S0Rule = stop_rule.RulingRule` (patches the class the base Step1D.run instantiates)."""
import numpy as np

STALL_RATIO = 0.9
FLOOR_ACCEPT_MAX = 1e-3


class RulingRule:
    def __init__(self, g0, rel=1e-6, fac=10.0):
        self.g0, self.rel, self.fac = float(g0), rel, fac
        self.hist = [float(g0)]
        self.passes = []          # ||G_k||, k >= 1
        self.floor = None
        self.failed = False

    def update(self, g):
        prev = self.hist[-1]
        self.hist.append(float(g))
        self.passes.append(float(g))
        if not np.isfinite(g):
            return False, None
        if g <= self.rel * self.g0:
            return True, "S0_rel1e-6"
        if self.floor is None and np.isfinite(prev) and g >= STALL_RATIO * prev:
            fin = [x for x in self.passes if np.isfinite(x)]
            self.floor = float(min(fin))
            assert len(self.passes) >= 1 and self.floor <= max(fin)   # floor never includes G0 by construction
        if self.floor is not None:
            if self.floor > FLOOR_ACCEPT_MAX * self.g0:
                self.failed = True
                return True, "S0fix_FAIL_floor"
            if g <= self.fac * self.floor:
                return True, "S0fix_10x_floor"
        return False, None


def _selftest():
    r = RulingRule(1.0)
    assert r.update(1.2) == (False, None) or r.failed      # first pass worse than G0: stall -> floor 1.2 > 1e-3 -> fail
    assert r.failed
    r = RulingRule(1.0)
    for g in (1e-2, 1e-4, 9.5e-5):
        st, k = r.update(g)
    assert st and k == "S0fix_10x_floor" and abs(r.floor - 9.5e-5) < 1e-20
    r = RulingRule(1.0)
    for g in (1e-2, 9.5e-3):
        st, k = r.update(g)
    assert st and k == "S0fix_FAIL_floor"
    r = RulingRule(1.0)
    st, k = r.update(5e-7)
    assert st and k == "S0_rel1e-6"
    return True


assert _selftest()
