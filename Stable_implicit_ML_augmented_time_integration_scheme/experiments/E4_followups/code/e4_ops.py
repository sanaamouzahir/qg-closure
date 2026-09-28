"""E4 operators built from JVP applies (J_G, J_E, J_C) with jitted axpys.  Imports jax -> Slurm jobs only.

T4 factorization (E4_SPEC L1; COORDINATOR_DECISIONS item 0):
  p(x) = 1 + x + x^2/2 + x^3/6 + x^4/24 = (1/24) prod (x - x_i),  x_i roots of x^4 + 4x^3 + 12x^2 + 24x + 24,
  T4(-hL) = p(-hL) = prod_i (I - gamma_i h L),  gamma_i = -1/x_i  (prod(-x_i) = 24).
  Order of the four solves/products: gamma_1, conj(gamma_1), gamma_2, conj(gamma_2) with gamma_1 the root pair of
  smaller real part (0.04263 + 0.39463i) and gamma_2 = 0.45737 + 0.23510i (imaginary parts positive first).
Complex application of the REAL Jacobian J (decision 3): J(v) = J(Re v) + i J(Im v): 2 real JVPs per complex
matvec; "J_G applications" are counted in real JVPs.

Operators (B = -h J_G for T4, Horner as E2 M5 (c)):
  T4(v):      w = v; for k = 4, 3, 2, 1: w = v - (h/k) J_G(w)                        (4 J_G)
  F_i(v):     v - gamma_i h J_G(v)                                                    (1 J_G)
  D(w):       h [ 3/8 w + hL( -5/18 w + hL( 13/144 w + hL( -1/24 w ))) ],  hL = h J_G  (3 J_G, Horner)
  A0(v):      T4(v) - D(Jcal(v)),  Jcal = J_E (stable tangent)                         (1 J_E + 7 J_G)
D coefficients: D = h[I - dR2/2 + dR3/6 - dR4/24], dR2 = 11/6 I + hL, dR3 = 2I + 11/6 hL + (hL)^2,
dR4 = I + 2hL + 11/6 (hL)^2 + (hL)^3  ->  3/8, -5/18, 13/144, -1/24 (checked with fractions in d_coefficients()).
"""
from fractions import Fraction

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

_axpby = jax.jit(lambda a, x, c, y: a * x + c * y)
_scale = jax.jit(lambda a, x: a * x)
_real = jax.jit(lambda x: jnp.real(x))
_imag = jax.jit(lambda x: jnp.imag(x))
_cmplx = jax.jit(lambda a, b: a + 1j * b)
_tocplx = jax.jit(lambda x: x.astype(jnp.complex128))
_norm = jax.jit(lambda x: jnp.sqrt(jnp.real(jnp.vdot(x, x))))
_sub = jax.jit(lambda x, y: x - y)

T4_POLY = [1.0, 4.0, 12.0, 24.0, 24.0]          # x^4 + 4x^3 + 12x^2 + 24x + 24 = 24 p(x)


def t4_roots_gammas():
    """-> (x (4 complex, in solve order), gamma = -1/x (same order), info dict with the scalar checks)."""
    x = np.roots(T4_POLY)
    g = -1.0 / x
    # order: pair with the smaller Re(gamma) first, Im > 0 before its conjugate
    idx = sorted(range(4), key=lambda i: (round(float(g[i].real), 8), -float(g[i].imag)))
    x, g = x[idx], g[idx]
    info = {"x": [[float(z.real), float(z.imag)] for z in x], "gamma": [[float(z.real), float(z.imag)] for z in g],
            "sum_x": [float(np.sum(x).real), float(np.sum(x).imag)],
            "prod_x": [float(np.prod(x).real), float(np.prod(x).imag)]}
    chk = {}
    for z in (1.1, 5.49, 21.97):
        t4 = 1 + z + z ** 2 / 2 + z ** 3 / 6 + z ** 4 / 24
        pr = np.prod(1 + g * z)
        chk[str(z)] = {"T4": t4, "prod": [float(pr.real), float(pr.imag)], "rel": float(abs(pr - t4) / t4),
                       "factor_moduli": [float(abs(1 + gi * z)) for gi in g]}
    info["prod_vs_T4"] = chk
    return x, g, info


def d_coefficients():
    """Exact D coefficients from the rungs (fractions) -> (list of Fractions [I, hL, (hL)^2, (hL)^3], ok)."""
    F = Fraction
    dR2 = [F(11, 6), F(1), F(0), F(0)]
    dR3 = [F(2), F(11, 6), F(1), F(0)]
    dR4 = [F(1), F(2), F(11, 6), F(1)]
    I_ = [F(1), F(0), F(0), F(0)]
    c = [I_[k] - dR2[k] / 2 + dR3[k] / 6 - dR4[k] / 24 for k in range(4)]
    want = [F(3, 8), F(-5, 18), F(13, 144), F(-1, 24)]
    return c, c == want


D_COEF = (3.0 / 8.0, -5.0 / 18.0, 13.0 / 144.0, -1.0 / 24.0)


class Counter:
    def __init__(self):
        self.n = {}

    def add(self, k, m=1):
        self.n[k] = self.n.get(k, 0) + m

    def snapshot(self):
        return dict(self.n)


def cplx_apply(J, counter=None, tag="JG"):
    """Apply a real linear J to real or complex v (decision 3).  Counts REAL applications under `tag`."""
    def A(v):
        if v.dtype == jnp.complex128:
            if counter is not None:
                counter.add(tag, 2)
            return _cmplx(J(_real(v)), J(_imag(v)))
        if counter is not None:
            counter.add(tag, 1)
        return J(v)
    return A


def t4_op(JG, h):
    """T4(-h J_G) v by Horner (4 J_G applications), E2 M5 (c) recipe."""
    def T(v):
        w = v
        for k in (4.0, 3.0, 2.0, 1.0):
            w = _axpby(1.0, v, -h / k, JG(w))
        return w
    return T


def factor_op(JG, h, gamma):
    """(I - gamma h J_G) v (complex gamma; v complex)."""
    c = complex(-gamma * h)

    def F(v):
        return _axpby(1.0, v, c, JG(v))
    return F


def d_op(JG, h):
    """D(w) = h [3/8 w - 5/18 hL w + 13/144 (hL)^2 w - 1/24 (hL)^3 w], Horner, 3 J_G applications."""
    c0, c1, c2, c3 = D_COEF

    def D(w):
        t = _scale(c3, w)
        for ck in (c2, c1, c0):
            t = _axpby(ck, w, h, JG(t))          # t = ck w + hL t
        return _scale(h, t)
    return D


def a0_op(JG, JE, h):
    """A0 v = T4(-hL) v - D(Jcal v): 1 J_E + 7 J_G per application (J_E applied once, first)."""
    T = t4_op(JG, h)
    D = d_op(JG, h)

    def A(v):
        w = JE(v)
        return _sub(T(v), D(w))
    return A
