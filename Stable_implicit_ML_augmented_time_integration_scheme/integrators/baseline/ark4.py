"""integrators.baseline.ark4 -- ARK4(3)6L[2]SA of Kennedy and Carpenter, the fourth-order comparator of the 3-D lane,
with EXACTLY the split, shifted-solve path and ledger convention of integrators/baseline/ark3.py (ARS(3,4,3)).

Source of the coefficients: C. A. Kennedy and M. H. Carpenter, "Additive Runge-Kutta schemes for convection-diffusion-
reaction equations", Appl. Numer. Math. 44 (2003) 139-181, ARK4(3)6L[2]SA: the explicit (ERK) and implicit (ESDIRK,
gamma = 1/4, stiffly accurate, L-stable) tableaux and the weights b, bhat of its Tables (section 8 / appendix C, the
6-stage fourth-order pair), as also transcribed in SUNDIALS ARKODE (ARKODE_ARK436L2SA_ERK_6_3_4 /
ARKODE_ARK436L2SA_DIRK_6_3_4).  Every entry below is the published rational, kept exact (fractions.Fraction).
How they were verified (integrators/tests/test_rk4_ark4.py, recorded in experiments/S5_3d/fourth_order_cmp/LOG.md):
  (1) row sums: c_E = c_I = c (both tableaux share c);  (2) every order condition up to order 4 for each tableau AND
  the coupled additive conditions (b.c^3, b.(c*A^s c), b.A^s c^2, b.A^s A^t c for s, t in {E, I}) evaluated in exact
  rational arithmetic; the embedded bhat to order 3;  (3) the measured order on a linear split system with an exact
  matrix-exponential solution and on a nonlinear system (self-convergence), alongside ARK3 (order 3) as the control.

Split (identical to ark3.py, the 1-D _Split convention): L_n = the exact heat Jacobian at u_n, frozen over the step
(prob.Lmake(u_n)); N(u) = f(u) - L_n u explicit; L_n u implicit.  Since f = L_n u + N(u) exactly on the step, the
additive pair is applied to an exact split and keeps its order on nonlinear problems.  Stage 1 is explicit (U_1 = u_n);
stages i = 2..6:
    U_i = (I - gamma h L_n)^-1 [ u_n + h sum_{j<i} AE_ij N(U_j) + h sum_{j<i} AI_ij L_n U_j ]
    u_{n+1} = u_n + h sum_i b_i (N(U_i) + L_n U_i)
One stage solve = one REAL shifted solve (I - g dt L) w = v with g = gamma = 1/4, dt = h: the same L.solve as ARK3 (3-D:
MG-preconditioned GMRES on the energy row).  Per step: 6 f, 1 L form, 12 L applications (N and L U per stage, the ARK3
code structure kept verbatim, not fused), 5 real shifted solves.  Embedded third-order estimate (step_est): bhat on the
same stages.  Ledger keys as ark3.py: f, L_form[3d], L_apply, solve_r (+ the inner GMRES / set-up charges of
ledger3d.charge_solve_inner), vector ops '<kind>[n=<n>]' with the 1-D counting rule of imex._rhs_ops extended to a
first implicit column that is not zero (ESDIRK): stage i right-hand side = i explicit + i implicit terms -> 2 i + 2 axpy;
the final combination 2 * 6 + 1 = 13 axpy (ARK3: 2 * 4 + 1 = 9).
RHS only (prob interface of scheme/rhem2.py); numpy or jax.numpy arrays; pure python at import.
"""
import os
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.dirname(HERE)) not in sys.path:
    sys.path.append(os.path.dirname(os.path.dirname(HERE)))
from integrators.tools import ledger3d as LG  # noqa: E402
from integrators.baseline.ark3 import march  # noqa: E402,F401  (the same constant-step march + guards)

GAMMA_Q = Fr(1, 4)
C_Q = [Fr(0), Fr(1, 2), Fr(83, 250), Fr(31, 50), Fr(17, 20), Fr(1)]
B_Q = [Fr(82889, 524892), Fr(0), Fr(15625, 83664), Fr(69875, 102672), Fr(-2260, 8211), Fr(1, 4)]
BHAT_Q = [Fr(4586570599, 29645900160), Fr(0), Fr(178811875, 945068544), Fr(814220225, 1159782912),
          Fr(-3700637, 11593932), Fr(61727, 225920)]
AE_Q = [[Fr(0)] * 6,
        [Fr(1, 2), 0, 0, 0, 0, 0],
        [Fr(13861, 62500), Fr(6889, 62500), 0, 0, 0, 0],
        [Fr(-116923316275, 2393684061468), Fr(-2731218467317, 15368042101831), Fr(9408046702089, 11113171139209),
         0, 0, 0],
        [Fr(-451086348788, 2902428689909), Fr(-2682348792572, 7519795681897), Fr(12662868775082, 11960479115383),
         Fr(3355817975965, 11060851509271), 0, 0],
        [Fr(647845179188, 3216320057751), Fr(73281519250, 8382639484533), Fr(552539513391, 3454668386233),
         Fr(3354512671639, 8306763924573), Fr(4040, 17871), 0]]
AI_Q = [[Fr(0)] * 6,
        [Fr(1, 4), Fr(1, 4), 0, 0, 0, 0],
        [Fr(8611, 62500), Fr(-1743, 31250), Fr(1, 4), 0, 0, 0],
        [Fr(5012029, 34652500), Fr(-654441, 2922500), Fr(174375, 388108), Fr(1, 4), 0, 0],
        [Fr(15267082809, 155376265600), Fr(-71443401, 120774400), Fr(730878875, 902184768), Fr(2285395, 8070912),
         Fr(1, 4), 0],
        [Fr(82889, 524892), Fr(0), Fr(15625, 83664), Fr(69875, 102672), Fr(-2260, 8211), Fr(1, 4)]]
AE_Q = [[Fr(x) for x in r] for r in AE_Q]
AI_Q = [[Fr(x) for x in r] for r in AI_Q]

G = float(GAMMA_Q)
CN = [float(x) for x in C_Q]
BW = [float(x) for x in B_Q]
BHAT = [float(x) for x in BHAT_Q]
AE = [[float(x) for x in r] for r in AE_Q]
AI = [[float(x) for x in r] for r in AI_Q]
S = 6
ORDER = 4
ORDER_EST = 3
F_PER_STEP = 6
SOLVES_PER_STEP = 5
L_APPLY_PER_STEP = 12
FINAL_AXPY = 2 * S + 1


def _size(v):
    s = getattr(v, "size", None)
    return int(s) if s is not None else len(v)


def _rhs_ops(i):
    """(axpy, vop) of the stage right-hand side u_n + h sum_{j<i} AE_ij N_j + h sum_{j<i} AI_ij LU_j (i = 1..5,
    0-based stage index): i explicit + i implicit terms, one axpy per term plus one per sum (imex._rhs_ops' rule with
    the implicit first column present)"""
    return 2 * i + 2, 0


class ARK4:
    """step(u, t, h) -> u_{n+1}; step_est(u, t, h) -> (u_{n+1}, |u_{n+1} - u_hat|).  Counters c (n_f, n_L, n_Lform,
    n_S_real, n_steps) and a ledger3d.Ledger (self.led) charged around every primitive (the ARK3 class's)."""
    name = "ARK4"
    order = ORDER

    def __init__(self, prob, ledger=None, timer=None):
        self.p = prob
        self.led = ledger if ledger is not None else LG.Ledger()
        self.timer = timer if timer is not None else LG.SyncTimer(False)
        self.c = {"n_f": 0, "n_L": 0, "n_Lform": 0, "n_S_real": 0, "n_steps": 0}

    # -- counted primitives (ark3.ARK3's, verbatim apart from the shift G)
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
        fresh = LG.setup_is_fresh(L, G, h)
        with self.led.atomic("solve_r"):
            w, _ = self.timer.time("solve_r", L.solve, G, v, h)
        ss = getattr(self.p, "solves", None)
        rec = ss[-1] if (n0 is not None and isinstance(ss, list) and len(ss) > n0) else None
        LG.charge_solve_inner(self.led, "r", rec, fresh)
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
        for i in range(1, S):
            rhs = un + h * sum(AE[i][j] * NN[j] for j in range(i)) + h * sum(AI[i][j] * LU[j] for j in range(i))
            ax, vo = _rhs_ops(i)
            self._V("axpy", n, ax)
            self._V("vop", n, vo)
            Ui = self._solve(L, rhs, h)
            NN.append(self._N(L, Ui, t + CN[i] * h))
            LU.append(self._Lv(L, Ui))
        return NN, LU

    def step(self, un, t, h):
        NN, LU = self._stages(un, t, h)
        self._V("axpy", _size(un), FINAL_AXPY)
        self.c["n_steps"] += 1
        return un + h * sum(BW[i] * (NN[i] + LU[i]) for i in range(S))

    def step_est(self, un, t, h):
        NN, LU = self._stages(un, t, h)
        u1 = un + h * sum(BW[i] * (NN[i] + LU[i]) for i in range(S))
        u2 = un + h * sum(BHAT[i] * (NN[i] + LU[i]) for i in range(S))
        self._V("axpy", _size(un), 2 * FINAL_AXPY + 1)
        self._V("norm", _size(un))
        self.c["n_steps"] += 1
        return u1, self.p.norm(u1 - u2)


def warm_class(base_cls=None):
    """ARK4 with WARM-STARTED stage solves: stage i's shifted solve starts from the previous step's stage-i solution
    (L.solve_x0(g, v, dt, x0) with x0 = that solution's energy row y[4]: the guess kept only when |r0| < |b|; same operator, preconditioner, tolerance and cap) -- the rule of
    hfa.ark3_warm_class for ARK3 (beat_ark3_night R2 fairness), generalised from 3 to 5 implicit stages; its initial
    residual is charged as one more gmres_it_r (rhem3.solve's rule)"""
    base_cls = base_cls or ARK4

    class ARK4Warm(base_cls):
        _warm = True
        name = "ARK4_warm"
        x0_row = 4          # L3D.solve_x0 takes the guess of the ENERGY-row unknown (prev[4]), as hfa.ark3_warm_class

        def __init__(self, *a_, **k_):
            super().__init__(*a_, **k_)
            self._ws, self._si = {}, 0

        def _stages(self, un, t, h):
            self._si = 0
            return super()._stages(un, t, h)

        def _solve(self, L, v, h):
            self._si += 1
            self.c["n_S_real"] += 1
            ss = getattr(self.p, "solves", None)
            n0 = len(ss) if isinstance(ss, list) else None
            fresh = LG.setup_is_fresh(L, G, h)
            key = (self._si, float(h))
            prev = self._ws.get(key)
            with self.led.atomic("solve_r"):
                w, _ = self.timer.time("solve_r", L.solve_x0, G, v, h, None if prev is None else prev[self.x0_row])
            self._ws[key] = w
            ss = getattr(self.p, "solves", None)
            rec = ss[-1] if (n0 is not None and isinstance(ss, list) and len(ss) > n0) else None
            LG.charge_solve_inner(self.led, "r", rec, fresh)
            if rec is not None and rec.get("warm") and rec.get("nA_r0"):
                self.led.info("gmres_it_r", int(rec["nA_r0"]))
                self.led.info("warm_resid_r", int(rec["nA_r0"]))
            return w
    return ARK4Warm
