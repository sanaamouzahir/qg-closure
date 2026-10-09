"""E9 Part F: chord-matrix / norm variants for the 1D prototype step (WENO5-Z residual, relaxed weights, sound in L
at rest).  The residual G (and with it the converged answer) is ALWAYS the production one: full WENO5-Z f, slope by FD
with c = 1e-7.  Only the chord matrix A's two Jacobian products and the norm change:
  jmode 'fd'     : J_n v = (f(u_n + e v) - f_n)/e, e = c (1 + |u_n|)/|v|, c = epsA (production: 1e-7)
  jmode 'frozen' : same FD but through f with the WENO5-Z nonlinear weights FROZEN at u_n (linear in v up to the smooth
                   HLLC / eigenvector dependence) -- the 1D analogue of GPU 'lever 3a'
  jmode 'linear' : FD through the linear-weight (upwind-5) flux at u_n
  mfloor         : momentum scale of the norm floored at rho_bar c_bar (None = production norm)
Relaxed option-2 weights are installed by install_relaxed_weights() into the imported production weights module at
run time (no file edited)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PBC = HERE  # E13 copy: flat base folder
sys.path.insert(0, PBC)
import bc_common as B  # noqa: E402
import euler1d as EU  # noqa: E402
import c4_step as CS  # noqa: E402

GAM = EU.GAM


def install_relaxed_weights():
    p = os.path.join(HERE, "partE_res", "partE_b4_4_0.json")  # E13 copy of E9 results/partE
    co = json.load(open(p))["coeffs"]
    B.W.WNP1, B.W.WN, B.W.WNM1, B.W.WD = (tuple(co[k]) for k in ("n1", "nn", "nm", "nd"))
    return co


# ---------------------------------------------------------------- WENO5-Z with weights exposed / frozen
def _zweights(v0, v1, v2, v3, v4):
    b0 = 13.0 / 12.0 * (v0 - 2 * v1 + v2) ** 2 + 0.25 * (v0 - 4 * v1 + 3 * v2) ** 2
    b1 = 13.0 / 12.0 * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - v3) ** 2
    b2 = 13.0 / 12.0 * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (3 * v2 - 4 * v3 + v4) ** 2
    t5 = np.abs(b0 - b2)
    a = np.stack([0.1 * (1.0 + t5 / (b0 + EU.EPS_W)), 0.6 * (1.0 + t5 / (b1 + EU.EPS_W)),
                  0.3 * (1.0 + t5 / (b2 + EU.EPS_W))])
    return a / a.sum(axis=0)


def _combine(v0, v1, v2, v3, v4, w):
    q0 = (2 * v0 - 7 * v1 + 11 * v2) / 6.0
    q1 = (-v1 + 5 * v2 + 2 * v3) / 6.0
    q2 = (2 * v2 + 5 * v3 - v4) / 6.0
    return w[0] * q0 + w[1] * q1 + w[2] * q2


def _char_stencils(U):
    W = np.stack(EU.prim(U))
    Wf = 0.5 * (W + np.roll(W, -1, axis=1))
    Lm, Rm = EU._eig(Wf[0], Wf[1], Wf[2])
    ch = {k: np.einsum("abn,bn->an", Lm, np.roll(W, -k, axis=1)) for k in range(-2, 4)}
    return ch, Rm


def weights_at(U):
    ch, _ = _char_stencils(U)
    return (_zweights(ch[-2], ch[-1], ch[0], ch[1], ch[2]), _zweights(ch[3], ch[2], ch[1], ch[0], ch[-1]))


def f_frozen(U, dx, wts):
    ch, Rm = _char_stencils(U)
    wl, wr = wts
    cl = _combine(ch[-2], ch[-1], ch[0], ch[1], ch[2], wl)
    cr = _combine(ch[3], ch[2], ch[1], ch[0], ch[-1], wr)
    F = EU.hllc(np.einsum("abn,bn->an", Rm, cl), np.einsum("abn,bn->an", Rm, cr))
    return -(F - np.roll(F, 1, axis=1)) / dx


# ---------------------------------------------------------------- the step variant
class StepF(CS.Step1D):
    jmode = "fd"
    epsA = 1e-7

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if self.jmode == "frozen":
            self.wts = weights_at(self.un)
            self.fz_n = f_frozen(self.un, self.dx, self.wts)
        elif self.jmode == "linear":
            self.fl_n = EU.f_euler(self.un, self.dx, EU.linear5_left)
        self.nAf = 0

    def jfd_n(self, v):
        nv = np.linalg.norm(v)
        if nv == 0.0:
            return np.zeros_like(v)
        e = self.epsA * (1.0 + self.unl2) / nv
        self.nAf += 1
        if self.jmode == "fd":
            self.nf += 1
            return (EU.f_euler(self.un + e * v, self.dx, self.recon) - self.fn) / e
        if self.jmode == "frozen":
            return (f_frozen(self.un + e * v, self.dx, self.wts) - self.fz_n) / e
        return (EU.f_euler(self.un + e * v, self.dx, EU.linear5_left) - self.fl_n) / e


def make_step(jmode, epsA):
    return type("StepF_%s_%g" % (jmode, epsA), (StepF,), {"jmode": jmode, "epsA": epsA})


# ---------------------------------------------------------------- residual-side variant (changes G, hence the answer)
class StepFS(StepF):
    """As StepF, but the SLOPE inside G is computed with the WENO5-Z weights frozen at the current iterate u:
        Ndot(u) = (f_w(u)(u + e f(u)) - f(u))/e - L f(u),  f_w(u) = flux with weights of u held fixed
    f(u) itself stays full WENO5-Z.  For smooth u this is the Jacobian of f without the weight-derivative part
    (the WENO weights' own derivative is O(dx^k) on smooth data); it makes the slope linear in its direction.
    slope_eps sets c for this FD (production 1e-7)."""
    slope_eps = 1e-7

    def Geval(self, u, F):
        fu = self.f(u)
        nfu = np.linalg.norm(fu)
        e = self.slope_eps * (1.0 + np.linalg.norm(u)) / nfu if nfu > 0 else 0.0
        if e > 0:
            w = weights_at(u)
            Jfu = (f_frozen(u + e * fu, self.dx, w) - fu) / e
        else:
            Jfu = np.zeros_like(fu)
        N, Nd = CS.FM.NNd(self.L, u, fu, Jfu)
        return F - CS.FM.Lhs8(self.L, self.dt, u, N, Nd), fu


def make_step_s(jmode, epsA, slope_eps=1e-7):
    return type("StepFS_%s_%g" % (jmode, epsA), (StepFS,), {"jmode": jmode, "epsA": epsA, "slope_eps": slope_eps})


class StepFSn(StepF):
    """Slope inside G through the flux with WENO5-Z weights frozen at u_n (fixed for the whole step):
        Ndot(u) = (f_wn(u + e f(u)) - f_wn(u))/e - L f(u),   f_wn = flux with the weights of u_n,  f(u) full WENO5-Z.
    The slope is then a smooth function of u (no weight sensitivity), so the chord matrix's dropped f'' term is small.
    Changes G, hence the answer, by the weight-derivative part of J f (reported as the answer difference)."""
    slope_eps = 1e-7

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.wts_n = weights_at(self.un)

    def Geval(self, u, F):
        fu = self.f(u)
        nfu = np.linalg.norm(fu)
        e = self.slope_eps * (1.0 + np.linalg.norm(u)) / nfu if nfu > 0 else 0.0
        Jfu = ((f_frozen(u + e * fu, self.dx, self.wts_n) - f_frozen(u, self.dx, self.wts_n)) / e if e > 0
               else np.zeros_like(fu))
        N, Nd = CS.FM.NNd(self.L, u, fu, Jfu)
        return F - CS.FM.Lhs8(self.L, self.dt, u, N, Nd), fu


def make_step_sn(jmode, epsA, slope_eps=1e-7):
    return type("StepFSn_%s_%g" % (jmode, epsA), (StepFSn,), {"jmode": jmode, "epsA": epsA, "slope_eps": slope_eps})


class StepFG(StepF):
    """Residual-side fix (changes the converged answer): inside the step, f in G (and in the slope) is the WENO5-Z flux
    with its nonlinear weights FROZEN for the step -- at u_n (wfreeze='un') or at the predictor u^P (wfreeze='uP',
    set at the first residual evaluation, which is G(u^0 = u^P)).  The chord product uses the same frozen weights at
    u_n.  f_frozen(u_n) == f(u_n) exactly, so the history N_n is unchanged; after the step the FULL WENO5-Z f(u_{n+1})
    is returned for the next step's history (one extra f evaluation).  G is then a smooth function of u (HLLC +
    characteristic transform only), so the chord converges like the linear-weight case."""
    wfreeze = "un"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.wG = weights_at(self.un) if self.wfreeze == "un" else None

    def fG(self, u):
        self.nf += 1
        return f_frozen(u, self.dx, self.wG)

    def Geval(self, u, F):
        if self.wG is None:
            self.wG = weights_at(u)
        fu = self.fG(u)
        nfu = np.linalg.norm(fu)
        e = 1e-7 * (1.0 + np.linalg.norm(u)) / nfu if nfu > 0 else 0.0
        Jfu = (self.fG(u + e * fu) - fu) / e if e > 0 else np.zeros_like(fu)
        N, Nd = CS.FM.NNd(self.L, u, fu, Jfu)
        return F - CS.FM.Lhs8(self.L, self.dt, u, N, Nd), fu

    def jfd_n(self, v):
        nv = np.linalg.norm(v)
        if nv == 0.0:
            return np.zeros_like(v)
        if self.wG is None:
            self.wG = weights_at(self.un)
        e = self.epsA * (1.0 + self.unl2) / nv
        self.nAf += 1
        f0 = getattr(self, "_fGn", None)
        if f0 is None or getattr(self, "_fGn_w", None) is not self.wG:
            self._fGn, self._fGn_w = f_frozen(self.un, self.dx, self.wG), self.wG
        return (f_frozen(self.un + e * v, self.dx, self.wG) - self._fGn) / e

    def run(self, *a, **k):
        u1, fu, info = super().run(*a, **k)
        if np.all(np.isfinite(u1)):
            fu = EU.f_euler(u1, self.dx)        # full WENO5-Z f for the next step's history
            self.nf += 1
            info["n_f"] = self.nf
        return u1, fu, info


def make_step_g(wfreeze, epsA=1e-7):
    return type("StepFG_%s" % wfreeze, (StepFG,), {"jmode": "frozen", "epsA": epsA, "wfreeze": wfreeze})


class StepFGlin(StepF):
    """GPU-ready form of the residual-side fix: the LINEARISED frozen-weight residual about u* (u* = u^P, set at the
    first residual evaluation):
        f_G(u) = f(u*) + Jfz(u*) (u - u*),   Ndot uses Jfz(u*) f_G(u),
    Jfz = Jacobian of f with the WENO5-Z weights frozen at u* (on the GPU: the lever-3a custom-JVP residual).  Only
    f(u*) (one full WENO5-Z evaluation per step) and Jfz products are needed.  Chord product: Jfz(u*) as well.
    After the step the full f(u_{n+1}) is returned for the history."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.us = None

    def _setstar(self, u):
        self.us = u
        self.ws = weights_at(u)
        self.fs = f_frozen(u, self.dx, self.ws)       # == f(u*)
        self.nf += 1
        self.nus = float(np.linalg.norm(u))

    def Jfz(self, v):
        nv = np.linalg.norm(v)
        if nv == 0.0:
            return np.zeros_like(v)
        e = self.epsA * (1.0 + self.nus) / nv
        self.nAf += 1
        return (f_frozen(self.us + e * v, self.dx, self.ws) - self.fs) / e

    def Geval(self, u, F):
        if self.us is None:
            self._setstar(u)
        fu = self.fs + self.Jfz(u - self.us)
        Jfu = self.Jfz(fu)
        N, Nd = CS.FM.NNd(self.L, u, fu, Jfu)
        return F - CS.FM.Lhs8(self.L, self.dt, u, N, Nd), fu

    def jfd_n(self, v):
        if self.us is None:
            self._setstar(self.un)
        return self.Jfz(v)

    def run(self, *a, **k):
        u1, fu, info = super().run(*a, **k)
        if np.all(np.isfinite(u1)):
            fu = EU.f_euler(u1, self.dx)
            self.nf += 1
            info["n_f"] = self.nf
        return u1, fu, info


def make_step_glin(epsA=1e-7):
    return type("StepFGlin", (StepFGlin,), {"jmode": "frozen", "epsA": epsA})
