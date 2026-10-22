"""integrators.baseline.ark3 -- the ARK3 comparator of the 1-D programme in 3-D: ARS(3,4,3) of Ascher, Ruuth and
Spiteri (1997), linearly implicit in the heat term.

Split (the 1-D _Split convention, HighOrderIntegration integrators/competitors/imex.py, class ARK3): L_n = the exact heat
Jacobian at u_n, frozen over the step (prob.Lmake(u_n)); N(u) = f(u) - L_n u explicit; L_n u implicit (SDIRK, gamma).
Stage i = 1..3:
    U_i = (I - gamma h L_n)^-1 [ u_n + h sum_{j<i} AE_ij N(U_j) + h sum_{1<=j<i} AI_ij L_n U_j ]
    u_{n+1} = u_n + h sum_i b_i (N(U_i) + L_n U_i)
One stage solve = one REAL shifted solve (I - g dt L) w = v with g = gamma, dt = h (the L3D.solve of the 3-D adapter:
MG-preconditioned GMRES on the energy row; dense on 1-D test problems).  Per step: 4 f, 1 L form, 8 L applications,
3 real shifted solves.  Embedded second-order estimate (step_est): bhat on the same stages (bhat_3 = 0), as 1-D.
Coefficients: the 1-D class's, digit for digit (the identity test tests/test_ark3_id1d.py compares the two codes).
Ledger keys (integrators/tools/ledger3d.py): f, L_form[3d], L_apply, solve_r, vector ops '<kind>[n=<n>]' with the 1-D
counting convention of imex.py (_rhs_ops: stage right-hand side; the final combination 9 axpy).
RHS only (prob interface of scheme/rhem2.py); numpy or jax.numpy arrays; pure python at import.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.dirname(HERE)) not in sys.path:
    sys.path.append(os.path.dirname(os.path.dirname(HERE)))
from integrators.tools import ledger3d as LG  # noqa: E402

G = 0.4358665215
B1 = -1.5 * G * G + 4 * G - 0.25
B2 = 1.5 * G * G - 5 * G + 1.25
AI = [[0, 0, 0, 0], [0, G, 0, 0], [0, (1 - G) / 2, G, 0], [0, B1, B2, G]]
AE = [[0, 0, 0, 0], [G, 0, 0, 0], [0.3212788860, 0.3966543747, 0, 0], [-0.105858296, 0.5529291479, 0.5529291479, 0]]
CN = [0, G, (1 + G) / 2, 1.0]
BW = [0, B1, B2, G]
ORDER = 3
F_PER_STEP = 4
SOLVES_PER_STEP = 3


def _size(v):
    s = getattr(v, "size", None)
    return int(s) if s is not None else len(v)


def _rhs_ops(i):
    """(axpy, vop) of the stage right-hand side (the 1-D imex._rhs_ops)"""
    ax = i + 1 + ((i - 1) + 1 if i > 1 else 0)
    return ax, (0 if i > 1 else 1)


class ARK3:
    """step(u, t, h) -> u_{n+1}; step_est(u, t, h) -> (u_{n+1}, |u_{n+1} - u_hat|).  Counters c (n_f, n_L, n_Lform,
    n_S_real, n_steps) and a ledger3d.Ledger (self.led) charged around every primitive."""
    name = "ARK3"
    order = ORDER

    def __init__(self, prob, ledger=None, timer=None):
        self.p = prob
        self.led = ledger if ledger is not None else LG.Ledger()
        self.timer = timer if timer is not None else LG.SyncTimer(False)
        self.c = {"n_f": 0, "n_L": 0, "n_Lform": 0, "n_S_real": 0, "n_steps": 0}

    # -- counted primitives
    def _f(self, u, t):
        self.c["n_f"] += 1
        with self.led.atomic("f"):
            return self.timer.time("f", self.p.f, u, t)

    def _Lform(self, u):
        self.c["n_Lform"] += 1
        with self.led.atomic("L_form[3d]"):
            return self.timer.time("L_form[3d]", self.p.Lmake, u)

    def _Lv(self, L, v):
        self.c["n_L"] += 1
        with self.led.atomic("L_apply"):
            return self.timer.time("L_apply", L.apply, v)

    def _solve(self, L, v, h):
        self.c["n_S_real"] += 1
        ss = getattr(self.p, "solves", None)
        n0 = len(ss) if isinstance(ss, list) else None
        with self.led.atomic("solve_r"):
            w, _ = self.timer.time("solve_r", L.solve, G, v, h)
        ss = getattr(self.p, "solves", None)
        if n0 is not None and isinstance(ss, list) and len(ss) > n0:
            self.led.info("vcycle_r", int(ss[-1].get("vcycles") or 0))
            self.led.info("gmres_it_r", int(ss[-1].get("vcycles") or 0) if not ss[-1].get("fixed") else 0)
        return w

    def _V(self, kind, n, k=1):
        if k:
            self.led.charge(LG.vkey(kind, n), int(k))

    def _N(self, L, u, t):
        self._V("axpy", _size(u))
        return self._f(u, t) - self._Lv(L, u)

    # -- the step
    def _stages(self, un, t, h):
        n = _size(un)
        L = self._Lform(un)
        NN = [self._N(L, un, t)]
        LU = [self._Lv(L, un)]
        for i in range(1, 4):
            rhs = un + h * sum(AE[i][j] * NN[j] for j in range(i)) + h * sum(AI[i][j] * LU[j] for j in range(1, i))
            ax, vo = _rhs_ops(i)
            self._V("axpy", n, ax)
            self._V("vop", n, vo)
            Ui = self._solve(L, rhs, h)
            NN.append(self._N(L, Ui, t + CN[i] * h))
            LU.append(self._Lv(L, Ui))
        return NN, LU

    def step(self, un, t, h):
        NN, LU = self._stages(un, t, h)
        self._V("axpy", _size(un), 9)
        self.c["n_steps"] += 1
        return un + h * sum(BW[i] * (NN[i] + LU[i]) for i in range(4))

    def step_est(self, un, t, h):
        NN, LU = self._stages(un, t, h)
        c1, c2 = CN[1], CN[2]
        bh2 = (0.5 - c1) / (c2 - c1)
        bhat = [0.0, 1.0 - bh2, bh2, 0.0]
        u1 = un + h * sum(BW[i] * (NN[i] + LU[i]) for i in range(4))
        u2 = un + h * sum(bhat[i] * (NN[i] + LU[i]) for i in range(4))
        self._V("axpy", _size(un), 19)
        self._V("norm", _size(un))
        self.c["n_steps"] += 1
        return u1, self.p.norm(u1 - u2)


def march(sch, u0, t0, h, nsteps, on_step=None, guard=1e6):
    """nsteps constant steps of size h; on_step(k, t, u).  Stops (status 'nonfinite' / 'inadmissible' / 'blowup')
    at the first bad state, as the 1-D advance guard.  Returns dict(status, u, t, steps)."""
    p = sch.p
    u, t = u0, t0
    n0 = p.norm(u0)
    for k in range(1, nsteps + 1):
        u1 = sch.step(u, t, h)
        nu = p.norm(u1)
        if not math.isfinite(nu):
            return {"status": "nonfinite", "u": u, "t": t, "steps": k - 1}
        if nu > guard * (1.0 + n0):
            return {"status": "blowup", "u": u, "t": t, "steps": k - 1}
        if not p.admissible(u1):
            return {"status": "inadmissible", "u": u, "t": t, "steps": k - 1}
        u, t = u1, t0 + k * h
        if on_step is not None:
            on_step(k, t, u)
    return {"status": "ok", "u": u, "t": t, "steps": nsteps}
