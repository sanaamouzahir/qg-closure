"""Laptop test (no jax) of o1_gpu.MHeatR2 algebra with numpy stand-ins for jnp / e6_core / the 6c base class.
Model: 5-field vector of n cells; energy row operator K (SPD-negative 1D conduction stencil, frozen), exact L = K_exact
(K times a smooth positive factor, + a coupling from row 0 into the energy row).  Checks:
 (1) partial-fraction vs product form (factor-only solves): round-off;
 (2) E(dt K) applied to M^-1 v (factor-only) returns v on the energy row;
 (3) with K_exact = K and no coupling, the 6c (Richardson) apply equals the factor-only apply;
 (4) with K_exact != K and coupling: error of the Route-2 6c apply against the dense E(dt L_exact)^-1 v, beside the
     same measure for the production structure (5 real factors gamma = running) -> the same order of quality.
Usage: python test_o1_prec.py <set json>"""
import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


class Arr(np.ndarray):
    @property
    def at(self):
        a = self

        class _I:
            def __getitem__(self, i):
                class _S:
                    def set(self_, v):
                        out = np.array(a, dtype=np.result_type(a.dtype, np.asarray(v).dtype)).view(Arr)
                        out[i] = v
                        return out
                return _S()
        return _I()


def A(x):
    return np.asarray(x).view(Arr)


fj = types.SimpleNamespace(
    iscomplexobj=np.iscomplexobj, complex128=np.complex128, real=lambda x: A(np.real(x)), imag=lambda x: A(np.imag(x)),
    asarray=lambda x: A(np.asarray(x)), zeros_like=lambda x: A(np.zeros_like(x)), linalg=np.linalg,
    sqrt=np.sqrt, sum=np.sum, all=np.all, isfinite=np.isfinite)

n = 64
dt = 1.0
lam = np.linspace(0, 1, n)
K = np.zeros((n, n))
for i in range(n):
    K[i, i] = -2.0
    K[i, (i + 1) % n] = 1.0
    K[i, (i - 1) % n] = 1.0
K *= 5.0                                                # |dt K| up to 20 -> |x|max 20 (TGV 20 h)
g = 1.0 + 0.3 * np.sin(2 * np.pi * lam)
Kex = (np.sqrt(g)[:, None] * K * np.sqrt(g)[None, :])
CPL = 0.5
MODE = {"exact_equal": False}


def polyB(c, M, w):
    acc = c[-1] * w
    for ck in c[-2::-1]:
        acc = ck * w + dt * (M @ acc)
    return acc


def polymat(c, M):
    I = np.eye(M.shape[0])
    acc = c[-1] * I
    for ck in c[-2::-1]:
        acc = ck * I + dt * (M @ acc)
    return acc


class Kern:
    def cg(self, Pm, c, dt_, b, y0, tol, maxit, dS, use_M):
        Bm = polymat(np.asarray(c), K)
        y = np.linalg.solve(Bm, np.asarray(b))           # D = 1
        return A(y), 3, 1e-14

    def B(self, Pm, c, dt_, w):
        return A(polyB(np.asarray(c), K, np.asarray(w)))


class Ops:
    def _jG(self, un, w):
        w = np.asarray(w)
        assert not np.iscomplexobj(w), "exact JVP called with a complex vector"
        out = np.zeros_like(w)
        Ke = K if MODE["exact_equal"] else Kex
        out[4] = Ke @ w[4] + (0.0 if MODE["exact_equal"] else CPL) * (K @ w[0])
        return A(out)


class Base:
    arm = ("6c", "richardson", None)

    def __init__(self, ops, un, dt_, tau):
        self.er = types.SimpleNamespace(params=None, D=A(np.ones(n)), dK=A(np.diag(K).copy()))
        self.kern = Kern()
        self.dt, self.tau = float(dt_), float(tau)
        self.log = []
        self.ops_, self.un_ = ops, un
        self.n_Lx = 0


fake_core = types.SimpleNamespace(jacobi_diag=lambda er, c, dt_: c[0] * er.D + c[1] * dt_ * er.dK, INNER_MAXIT=3000)
sys.modules["e6_core"] = fake_core
import o1_gpu as O  # noqa: E402

O.A4.Z.S6 = types.SimpleNamespace(f_=float)
O.A4.Z.jnp = fj
O.A4.Z.np = np


def dense_inv_E(e, v4, M):
    return np.linalg.solve(polymat(e, M), v4)


def full_exact(v):
    """Dense exact solve of E(dt L_exact) z = v on the 5-field system (L acts only into the energy row)."""
    N5 = 5 * n
    L = np.zeros((N5, N5))
    L[4 * n:, 4 * n:] = Kex
    L[4 * n:, 0:n] = CPL * K
    return L


def main(path):
    d = json.load(open(path))
    poles = [complex(a, b) for a, b in d["poles"]]
    e = np.array(d["E"])
    MH = O.make_mheat_r2(Base, poles)
    rng = np.random.default_rng(0)
    v = A(rng.standard_normal((5, n)))
    ok = True
    # (1), (2)
    MODE["exact_equal"] = True
    m = MH(Ops(), None, dt, 1e-12)
    m.rich = False
    m.form = "pf"
    zp = m.apply(v)
    m.form = "prod"
    zq = m.apply(v)
    r1 = np.linalg.norm(zp - zq) / np.linalg.norm(zp)
    r2 = np.linalg.norm(polyB(e, K, zp[4]) - v[4]) / np.linalg.norm(v[4])
    rows_same = np.array_equal(np.asarray(zp[:4]), np.asarray(v[:4]))
    print("(1) pf vs prod rel %.2e   (2) E(dtK) M^-1 v - v rel %.2e   rows 0-3 untouched %s   solves real %d cplx %d"
          % (r1, r2, rows_same, m.n_real, m.n_cplx))
    ok &= r1 < 1e-12 and r2 < 1e-12 and rows_same and not np.iscomplexobj(zp)
    # (3)
    m.form, m.rich = "pf", None
    z6 = m.apply(v)
    r3 = np.linalg.norm(z6 - zp) / np.linalg.norm(zp)
    print("(3) 6c == factor-only when L_exact = L_kappa: rel %.2e" % r3)
    ok &= r3 < 1e-12
    # (4)
    MODE["exact_equal"] = False
    m = MH(Ops(), None, dt, 1e-12)
    z6 = m.apply(v)
    Lfull = full_exact(v)
    Ef = polymat(e, Lfull)
    zt = np.linalg.solve(Ef, np.asarray(v).ravel()).reshape(5, n)
    r4 = np.linalg.norm(z6 - zt) / np.linalg.norm(zt)
    gam = 0.27775974331  # placeholder: replaced by the production gamma below if e8_weights importable
    try:
        sys.path.append(os.path.join(os.path.dirname(os.path.dirname(HERE)), "E8_implicit_slope_first_march", "code"))
        import e6_weights as W6
        gam = float(W6.GAMMA)
    except Exception:
        pass
    m5 = O.make_mheat_r2(Base, [complex(1.0 / gam, 0.0)] * 5)(Ops(), None, dt, 1e-12)
    z5 = m5.apply(v)
    e5 = np.poly1d([1.0])
    ecoef = np.array([1.0])
    for _ in range(5):
        ecoef = np.convolve(ecoef, [1.0, -gam])
    zt5 = np.linalg.solve(polymat(ecoef, Lfull), np.asarray(v).ravel()).reshape(5, n)
    r5 = np.linalg.norm(z5 - zt5) / np.linalg.norm(zt5)
    print("(4) 6c vs dense exact E(dt L_exact)^-1 v: Route-2 set %.2e (%d real + %d cplx solves), production 5 x gamma "
          "%.2e (%d real solves)" % (r4, m.n_real, m.n_cplx, r5, m5.n_real))
    print("TEST PASS" if ok else "TEST FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
