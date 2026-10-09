"""E27 Part A: the adopted heat-only implicit-slope step in 1D with LINEAR reconstruction weights and a switchable weight
set (rational running weights vs exact phi-weights), everything else unchanged.

Base: E18 stepA.StepA with ADOPTED cfg (imported read-only): L = exact heat Jacobian at u_n (sound OUT of L),
kappa' preconditioner 6c (five factors, frozen-kappa Jacobi-CG + one exact-L Richardson correction), chord frozen at u_n,
FD slope c = 1e-7, exact-L SBDF2 predictor (tau_P 1e-3), E1 stop with the ruled fail-safe, caps 10 passes / 100 inner,
tau_in 3e-2 (heat cases).  Declared deviation (as E18): FGMRES(10) instead of GCRO(10) with reuse items.
Changes made here (each is a cfg key, one at a time):
  recon    'linear' : f uses the linear (optimal-weight) WENO5 reconstruction omega_k = d_k = (1/10, 6/10, 3/10)
                      (euler1dh.linear5_left) inside the residual, the FD products and the reference.  [A-runs: always]
  guard    c = 1e-3 : E1 may accept only if |G_k| <= c |G0| (E25 amended guard, alone); else the ruled clauses.
  wmode    'rational' : production Horner forms (e8_formulas F8 / Lhs8 / A8, option-B weights)            [running]
           'rational_dense' : the same polynomials assembled as dense 3N x 3N matrices (implementation check)
           'exact'  : P -> E(X) e^X, EW_X -> E(X) W_X^exact(X), X = dt L dense, W_X^exact = int_0^1 e^{(1-s)X} b_X(s) ds
                      (cubic Hermite basis b_X, a1_exact_weights.py), phi_k(X) by scipy expm of the augmented
                      (5 n) x (5 n) block matrix.  The equation keeps its E-multiplied form, so the chord matrix, the
                      preconditioner (which approximates E) and the stop rule see the same structure; only the weights
                      change.  Dividing by E gives exactly u - dt W1 N - dt^2 Wd Ndot = e^X u_n + dt Wn N_n + dt Wm N_{n-1}.
           'exact_u' / 'rational_u' / 'krylov_u' : the UNMULTIPLIED form (the equation divided by E analytically):
                      u - dt W1 N(u) - dt^2 Wd Ndot(u) = R u_n + dt Wn N_n + dt Wm N_{n-1},  W = exact (dense phi),
                      rational (W = (EW)/E by a dense solve) or exact by the Krylov code e27_krylov (3D code path);
                      chord matrix A_u = I - dt W1 (J - L) - dt^2 Wd (J - L) J, right preconditioner M_u^-1 = M^-1 E(X)
                      (production M^-1 after one Horner application of E), so A_u M_u^-1 = E^-1 (A M^-1) E is similar to
                      the production preconditioned operator.  The residual |G_u| = |G/E| is what the stop rule sees.
                      Reason (declared): in the E-multiplied form an exact (transcendental) weight evaluated with
                      relative error delta enters G as E(X) delta, |E| ~ (1 + gamma |x|)^5 (1e11 at |x| = 600): Krylov at
                      1e-10 gives an O(1) floor in G (test_krylov.py); rational_u isolates the form change.
  tight    True : diagnostic solve (stop at |G| <= 1e-10 |G0|, or at the FD-noise floor of the true residual once it is
                  registered (first stall, floor <= 1e-5 |G0|, accept within 2 x floor); tau_in 1e-8 (as E26), caps 30/100) to
                  separate the solve error from the time error.  (1e-10 alone is unreachable: the FD slope floors |G| at
                  ~1e-7 |G0| in 1D, probe 2026-10-09.)
"""
import math
import os
import sys
import time

import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
EXP = os.path.dirname(E27)
sys.path.insert(0, os.path.join(EXP, "E18_candidate_A_acoustic_factor", "code"))
import stepA as SA  # noqa: E402  (read-only)

SE, EH, FM, B = SA.SE, SA.EH, SA.FM, SA.B
W8 = B.W
GAMMA = B.GAMMA_W
GUARD_C = 1e-3


# ------------------------------------------------------------------------------------------------ Hermite basis
def hermite_basis_coeffs():
    """Monomial coefficients (s^0..s^3) of the cubic Hermite basis on nodes s = -1 (N_{n-1}), 0 (N_n), 1 (N_{n+1}) and
    slope at s = 1 (dt Ndot_{n+1}); same construction as a1_exact_weights.py (checked there symbolically)."""
    A = np.array([[1, -1, 1, -1], [1, 0, 0, 0], [1, 1, 1, 1], [0, 1, 2, 3]], dtype=float)
    out = {}
    for name, rhs in (("Wnm1", (1, 0, 0, 0)), ("Wn", (0, 1, 0, 0)), ("Wnp1", (0, 0, 1, 0)), ("Wd", (0, 0, 0, 1))):
        out[name] = np.linalg.solve(A, np.array(rhs, dtype=float))
    return out


HB = hermite_basis_coeffs()


def phi_mats(X, kmax=4):
    """[e^X, phi_1(X), ..., phi_kmax(X)] by expm of the augmented block matrix (Saad 1992 / Sidje)."""
    n = X.shape[0]
    Z = np.zeros(((kmax + 1) * n, (kmax + 1) * n))
    Z[:n, :n] = X
    for k in range(kmax):
        Z[k * n:(k + 1) * n, (k + 1) * n:(k + 2) * n] = np.eye(n)
    Ez = sla.expm(Z)
    return [Ez[:n, k * n:(k + 1) * n] for k in range(kmax + 1)]


def phi_mats_block(X, kmax=4, ntop=None):
    """Same as phi_mats for X = [[0, 0], [C, D]] (zero top rows: the heat Jacobian acts on the energy row only):
    phi_k(X) = [[I/k!, 0], [phi_{k+1}(D) C, phi_k(D)]]  (block-triangular identity, phi_0 = exp), so only phi_0..phi_{kmax+1}
    of the n_E x n_E block D are needed (augmented expm of size (kmax+2) n_E instead of (kmax+1) n)."""
    n = X.shape[0]
    assert ntop is not None and not np.any(X[:ntop]), "phi_mats_block needs zero top rows"
    C, D = X[ntop:, :ntop], X[ntop:, ntop:]
    phD = phi_mats(D, kmax + 1)
    out = []
    for k in range(kmax + 1):
        M = np.zeros((n, n))
        M[:ntop, :ntop] = np.eye(ntop) / math.factorial(k)
        M[ntop:, :ntop] = phD[k + 1] @ C
        M[ntop:, ntop:] = phD[k]
        out.append(M)
    return out


def exact_weight_mats(X, ntop=None):
    ph = phi_mats(X, 4) if ntop is None else phi_mats_block(X, 4, ntop)
    W = {}
    for name, c in HB.items():
        acc = np.zeros_like(X)
        for k in range(4):
            acc = acc + c[k] * math.factorial(k) * ph[k + 1]       # int_0^1 e^{(1-s)X} s^k ds = k! phi_{k+1}(X)
        W[name] = acc
    return ph[0], W


def exact_weights_scalar(z):
    """Scalar exact weights (float, z < 0 or 0) by the same phi route, for the scalar model and checks."""
    ph = phi_mats(np.array([[float(z)]]), 4)
    e = float(ph[0][0, 0])
    W = {name: float(sum(c[k] * math.factorial(k) * ph[k + 1][0, 0] for k in range(4))) for name, c in HB.items()}
    return e, W


def polymat(cs, X):
    n = X.shape[0]
    acc = cs[-1] * np.eye(n)
    for c in cs[-2::-1]:
        acc = acc @ X + c * np.eye(n)
    return acc


# ------------------------------------------------------------------------------------------------ guarded E1 rule
class E1Guard1D(SA.E1Rule1D):
    """E18 E1Rule1D + the E25 amended guard: E1 accepts only if |G_k| <= c |G0| (c = 1e-3); else the ruled clauses."""
    TIGHT = False

    def __init__(self, g0, e0):
        super().__init__(g0, e0)
        self.refusals = 0

    def update(self, g, d, e):
        if E1Guard1D.TIGHT:
            prev = self.hist[-1]
            self.hist.append(float(g)); self.passes.append(float(g)); self.ds.append(float(d))
            if self.floor is None and math.isfinite(prev) and g >= 0.9 * prev:
                self.floor = float(min(x for x in self.passes if math.isfinite(x)))
            kind = None
            if g <= 1e-10 * self.g0:
                kind = "tight_1e-10"
            elif self.floor is not None and self.floor <= 1e-5 * self.g0 and g <= 2.0 * self.floor:
                kind = "tight_floor"                       # FD-noise floor of the true residual (~1e-7 |G0| in 1D)
            self.log.append({"pass": len(self.passes), "G_over_G0": g / self.g0, "clause": kind})
            return kind is not None, kind
        st, kind = super().update(g, d, e)
        if kind == "E1" and not (math.isfinite(g) and g <= GUARD_C * self.g0):
            self.refusals += 1
            kind = None
            if g <= self.rel0 * self.g0:
                kind = "S0_rel1e-6"
            elif self.floor is not None:
                if self.floor <= self.FLOOR_MAX * self.g0:
                    if g <= self.fac * self.floor:
                        kind = "S0_floor_passes"
                else:
                    kind = "FAIL_floor_gt_1e-3"
                    self.failed = True
            self.log[-1]["clause"] = kind
            self.log[-1]["guard_refused"] = True
            st = kind is not None
        return st, kind


SA.E1Rule1D = E1Guard1D          # StepA.run looks the rule up in its module namespace at call time


# ------------------------------------------------------------------------------------------------ the step
class Step27(SA.StepA):
    def __init__(self, un, un1, fn, fn1, dt, dx, kap0, cfg, un2=None, fn2=None):
        cfg = dict(cfg)
        self.wmode = cfg.pop("wmode", "rational")
        self.recon = EH.linear5_left if cfg.pop("recon", "linear") == "linear" else EH.weno5z_left
        self.tight = bool(cfg.pop("tight", False))
        if self.tight:
            cfg.update(tau_in=1e-8, outer_cap=30, inner_cap=100)
        super().__init__(un, un1, fn, fn1, dt, dx, kap0, cfg, un2=un2, fn2=fn2)
        self.shape = un.shape
        self.t_wbuild = 0.0
        if self.wmode != "rational":
            t0 = time.perf_counter()
            self.build_dense()
            self.t_wbuild = time.perf_counter() - t0

    def f(self, u):
        self.cnt["f"] += 1
        return EH.f_full(u, self.dx, self.kap0, self.recon)

    def build_dense(self):
        n = self.shape[0] * self.shape[1]
        Lm = np.zeros((n, n))
        for j in range(n):
            e = np.zeros(n); e[j] = 1.0
            Lm[:, j] = self.hj.apply(e.reshape(self.shape)).ravel()
        self.Lmat = Lm
        X = self.dt * Lm
        self.X = X
        self.Em = polymat(W8.ECO, X)
        if self.wmode == "rational_dense":
            self.Pm = polymat(W8.PCO, X)
            self.M1, self.Mn, self.Mm, self.Md = (polymat(c, X) for c in (W8.WNP1, W8.WN, W8.WNM1, W8.WD))
        elif self.wmode == "exact":
            eX, Wx = exact_weight_mats(X, ntop=2 * self.shape[1])
            self.Pm = self.Em @ eX
            self.M1, self.Mn, self.Mm, self.Md = (self.Em @ Wx[k] for k in ("Wnp1", "Wn", "Wnm1", "Wd"))
            self.eX, self.Wx = eX, Wx
        elif self.wmode in ("exact_u", "krylov_u"):
            eX, Wx = exact_weight_mats(X, ntop=2 * self.shape[1])
            self.Pm = eX
            self.M1, self.Mn, self.Mm, self.Md = (Wx[k] for k in ("Wnp1", "Wn", "Wnm1", "Wd"))
        elif self.wmode == "rational_u":
            self.Pm = np.linalg.solve(self.Em, polymat(W8.PCO, X))
            self.M1, self.Mn, self.Mm, self.Md = (np.linalg.solve(self.Em, polymat(c, X))
                                                  for c in (W8.WNP1, W8.WN, W8.WNM1, W8.WD))
        else:
            raise ValueError(self.wmode)
        if self.wmode.endswith("_u"):
            self.Em_lhs = np.eye(X.shape[0])                   # unmultiplied: the u coefficient is I
        else:
            self.Em_lhs = self.Em
        # spectrum of L at u_n (for |x|_max)
        self.xmax = float(np.max(np.abs(np.linalg.eigvals(X))))

    # dense replacements of the production Horner forms (same signatures)
    def _mv(self, M, v):
        return (M @ v.ravel()).reshape(self.shape)

    def _F8(self, L, dt, un, Nn, Nn1):
        return self._mv(self.Pm, un) + dt * self._mv(self.Mn, Nn) + dt * self._mv(self.Mm, Nn1)

    def _Lhs8(self, L, dt, u, Nu, Ndu):
        return self._mv(self.Em_lhs, u) - dt * self._mv(self.M1, Nu) - dt ** 2 * self._mv(self.Md, Ndu)

    def _A8(self, L, dt, v, Jv, JJv):
        h1 = Jv - L(v)
        h2 = JJv - L(Jv)
        return self._mv(self.Em_lhs, v) - dt * self._mv(self.M1, h1) - dt ** 2 * self._mv(self.Md, h2)

    def Minv(self, v):
        if self.wmode.endswith("_u"):
            v = self._mv(self.Em, v)                           # M_u^-1 = M^-1 E(X)
        return super().Minv(v)

    def run(self, wall_limit=None):
        E1Guard1D.TIGHT = self.tight
        if self.wmode == "rational":
            return super().run(wall_limit)
        saved = (FM.F8, FM.Lhs8, FM.A8)
        if self.wmode == "krylov_u":
            import e27_krylov as K
            w = self.norm.w
            FM.F8, FM.Lhs8, FM.A8 = K.make_exact_forms(None, lambda: w, unmultiplied=True)
        else:
            FM.F8, FM.Lhs8, FM.A8 = self._F8, self._Lhs8, self._A8
        try:
            return super().run(wall_limit)
        finally:
            FM.F8, FM.Lhs8, FM.A8 = saved


def rk3_lin(U, dt, dx, kap0, recon=EH.linear5_left):
    f = lambda V: EH.f_full(V, dx, kap0, recon)
    u1 = U + dt * f(U)
    u2 = 0.75 * U + 0.25 * (u1 + dt * f(u1))
    return U / 3.0 + 2.0 / 3.0 * (u2 + dt * f(u2))
