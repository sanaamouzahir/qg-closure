"""E27 Part B' lane O2 (laptop, 1D accuracy test only): the step with Ndot_n ADDED to the interpolation data.

Production (cubic Hermite): p(s) through N_{n-1} (s=-1), N_n (s=0), N_{n+1} (s=1) and the slope dt Ndot_{n+1} at s=1.
Variant 'h5' (quartic): the same plus the slope dt Ndot_n at s=0, i.e.
    u_{n+1} - dt W1(X) N(u) - dt^2 Wd(X) Ndot(u) = e^X u_n + dt Wn(X) N_n + dt Wm(X) N_{n-1} + dt^2 Wdn(X) Ndot_n
with the EXACT phi-weights of the quartic basis, W_X = sum_k c_k k! phi_{k+1}(X) (dense, unmultiplied form, as E27's
'exact_u').  Ndot_n = J(u_n) f_n - L f_n (FD, one extra f per step here; in production it is the previous step's slope
product q_n = J f(u_{n+1}) already stored by reuse item 5, so it would cost one L application).  Accuracy test only:
the stability and the rational form of such weights are lane O1's question.
"""
import math
import os

import numpy as np

import e27_step1d as S27


def quartic_basis():
    # rows: p(-1), p(0), p'(0), p(1), p'(1) for monomials s^0..s^4
    A = np.array([[1, -1, 1, -1, 1], [1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 1, 1, 1, 1], [0, 1, 2, 3, 4]], dtype=float)
    out = {}
    for name, i in (("Wnm1", 0), ("Wn", 1), ("Wdn", 2), ("Wnp1", 3), ("Wd", 4)):
        rhs = np.zeros(5)
        rhs[i] = 1.0
        out[name] = np.linalg.solve(A, rhs)
    return out


QB = quartic_basis()


THETA = float(os.environ.get("O2_H5_THETA", "1.0"))     # blend: THETA * quartic + (1 - THETA) * production cubic


def exact_weight_mats_h5(X, ntop):
    """Exact phi-weights of THETA * (quartic basis) + (1 - THETA) * (cubic Hermite basis, no Ndot_n term).  The blend
    is exact on cubic N for every THETA (4th order); THETA = 1 is the quartic; THETA <= 0.7 keeps rho <= 1 in the
    scalar model over the left half-plane to |zN| = 1000 (o2 stability map 2026-10-10)."""
    ph = S27.phi_mats_block(X, 5, ntop)
    W = {}
    for name, c in QB.items():
        cc = np.append(S27.HB[name], 0.0) if name in S27.HB else np.zeros(5)
        cb = THETA * np.asarray(c) + (1.0 - THETA) * cc
        acc = np.zeros_like(X)
        for k in range(5):
            acc = acc + cb[k] * math.factorial(k) * ph[k + 1]
        W[name] = acc
    return ph[0], W


class StepH5(S27.Step27):
    """Step27 in 'exact_u' mode with the quartic (Ndot_n) weights.  self.Ndn_ext must be set before run()."""

    def build_dense(self):
        super().build_dense()                              # L matrix, X, E, cubic weights (overwritten below)
        assert self.wmode == "exact_u", self.wmode
        eX, Wx = exact_weight_mats_h5(self.X, 2 * self.shape[1])
        self.Pm = eX
        self.M1, self.Mn, self.Mm, self.Md, self.Mdn = (Wx[k] for k in ("Wnp1", "Wn", "Wnm1", "Wd", "Wdn"))

    def _F8(self, L, dt, un, Nn, Nn1):
        out = super()._F8(L, dt, un, Nn, Nn1)
        return out + dt ** 2 * self._mv(self.Mdn, self.Ndn_ext)


def check_scalar(lam=-37.0, dt=0.3):
    """Machine check: for u' = lam u + N(t), N quartic in t, the h5 update is exact (scalar, phi by expm)."""
    X = np.array([[lam * dt]])
    ph = S27.phi_mats(X, 5)
    W = {k: sum(c[j] * math.factorial(j) * ph[j + 1][0, 0] for j in range(5)) for k, c in QB.items()}
    cN = np.array([0.3, -1.1, 0.7, 2.0, -0.5])           # N(t) = sum cN_k t^k, t_n = 0
    Nf = lambda t: sum(c * t ** k for k, c in enumerate(cN))
    Nd = lambda t: sum(k * c * t ** (k - 1) for k, c in enumerate(cN) if k)
    un = 1.7
    # exact: u(dt) = e^X un + int_0^dt e^{lam (dt - t)} N(t) dt, by fine Gauss-Legendre
    xs, ws = np.polynomial.legendre.leggauss(60)
    t = 0.5 * dt * (xs + 1)
    ex = math.exp(lam * dt) * un + 0.5 * dt * float(np.sum(ws * np.exp(lam * (dt - t)) * Nf(t)))
    sch = (ph[0][0, 0] * un + dt * (W["Wn"] * Nf(0) + W["Wnm1"] * Nf(-dt) + W["Wnp1"] * Nf(dt))
           + dt ** 2 * (W["Wd"] * Nd(dt) + W["Wdn"] * Nd(0)))
    return abs(sch - ex) / abs(ex)


if __name__ == "__main__":
    print("h5 scalar exactness on a quartic N:", check_scalar(), check_scalar(-0.01, 0.2), check_scalar(-600.0, 1.0))
