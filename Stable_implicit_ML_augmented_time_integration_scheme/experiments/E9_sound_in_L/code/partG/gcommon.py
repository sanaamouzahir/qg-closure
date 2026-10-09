"""E9 Part G common: tight-solve configuration and predictor variants for the 1D prototype (Part F step classes).
Tight solve: tau_in 1e-9, inner cap 300, outer cap 15, stop ONLY on |G| <= 1e-8 |G0| (first attempt used 1e-11: unreachable,
every step stalled at |G|/|G0| ~ 1e-7..1e-8 = the production FD-slope round-off floor; v1 outputs kept). The S0 '10 x floor' clause is
disabled here, so a stalled solve is visible as a non-converged step instead of being accepted).
Predictors: 'tauP1e-3' / 'tauP1e-6' = the step's own (I - (2/3) dt L_tot) predictor (heat+acoustic implicit SBDF2,
FGMRES preconditioned by the elimination) at that tau_P;  'un' = u^P = u_n."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "partF"))
import stepF as SF  # noqa: E402

CS, EU, B = SF.CS, SF.EU, SF.B
SF.install_relaxed_weights()
TIGHT = dict(CS.CFG, tau_in=1e-9, inner_cap=300, outer_cap=15, tau_cg=1e-10, tau_cg_pred=1e-10)
TIGHT_REL = 1e-8
TIGHT_NAME = "tight_rel1e-8"
TAG = "v2"


class TightRule:
    def __init__(self, g0, rel=None, fac=10.0):
        self.g0, self.rel, self.floor = float(g0), TIGHT_REL if rel is None else rel, None
        self.hist = [float(g0)]

    def update(self, g):
        self.hist.append(float(g))
        if not np.isfinite(g):
            return False, None
        if g <= self.rel * self.g0:
            return True, TIGHT_NAME
        return False, None


_ORIG_RULE = CS.S0Rule


def use_tight(on=True):
    CS.S0Rule = TightRule if on else _ORIG_RULE


def with_predictor(StepCls, pred):
    """Subclass of a Part F step class with the predictor variant and tight cfg."""
    tau = {"tauP1e-3": 1e-3, "tauP1e-6": 1e-6}.get(pred)

    class P(StepCls):
        def __init__(self, *a, **k):
            k = dict(k)
            k["cfg"] = dict(TIGHT, tau_P=tau if tau is not None else 1e-3)
            super().__init__(*a, **k)

        def predictor(self, Nn, Nn1):
            if pred == "un":
                return self.un.copy(), {"fgmres_its": 0, "status": "u^P = u_n", "pc_cg_its": []}
            return super().predictor(Nn, Nn1)
    P.__name__ = "%s_%s" % (StepCls.__name__, pred)
    return P


RESIDUALS = {"full": lambda: SF.make_step("fd", 1e-7), "frozen_un": lambda: SF.make_step_g("un"),
             "lin_uP": lambda: SF.make_step_glin()}


def rk3_to(u, T, dx, smax, cfl=0.1):
    n = int(np.ceil(T / (cfl * dx / smax)))
    h = T / n
    for _ in range(n):
        u = EU.rk3(u, h, dx)
    return u
