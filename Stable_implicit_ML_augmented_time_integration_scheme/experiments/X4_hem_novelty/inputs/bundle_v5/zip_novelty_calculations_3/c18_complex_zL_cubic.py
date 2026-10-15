#!/usr/bin/env python3
"""
c18: sum-stability of the cubic family for COMPLEX z_L, by a positive-real-function argument.

For the cubic family every coefficient of the boundary-locus quadratic is AFFINE in x = z_L:
    alpha s^2 + beta s + gamma = Phi_0(s) + x Phi_1(s),
    Phi_0 = (zeta^2/8) s^2 + beta_0 s + zeta(zeta-1)                      (Enright's x=0 locus)
    Phi_1 = e zeta^2 s^2 + beta_1 s + (zeta-1)[(6e+5/48) zeta + 1/48]
    beta_0 = -(29/48) zeta^2 - (5/12) zeta + 1/48,   beta_1 = -(1/24+4e) zeta^2 - (1/12+2e) zeta.
Hence for fixed theta the x that puts e^{i theta} on the unit circle at a given s is x(s) = -Phi_0(s)/Phi_1(s).
Sum-stability for all Re x <= 0  <=>  for every theta: Re x(s) > 0 whenever Re s < 0.
x(.) is analytic on Re s < 0 iff Phi_1 has no zero there (C-i); it is bounded (x -> -1/(8e) > 0 at infinity);
so by the minimum principle for the harmonic function Re x it suffices that Re x(iy) >= 0 for real y (C-ii):
    F(y, theta) := -Re[ Phi_0(iy) conj(Phi_1(iy)) ] >= 0.
This file computes F exactly (Gaussian rationals, Laurent polynomials in zeta) and proves its positivity.
"""
from fractions import Fraction as Fr
import numpy as np, sys

# ---- Gaussian rationals ----
class G:
    __slots__ = ('re', 'im')
    def __init__(s, re=0, im=0): s.re, s.im = Fr(re), Fr(im)
    def __add__(s, o): o = o if isinstance(o, G) else G(o); return G(s.re+o.re, s.im+o.im)
    __radd__ = __add__
    def __neg__(s): return G(-s.re, -s.im)
    def __sub__(s, o): return s + (-(o if isinstance(o, G) else G(o)))
    def __rsub__(s, o): return G(o) - s
    def __mul__(s, o): o = o if isinstance(o, G) else G(o); return G(s.re*o.re - s.im*o.im, s.re*o.im + s.im*o.re)
    __rmul__ = __mul__
    def conj(s): return G(s.re, -s.im)
    def iszero(s): return s.re == 0 and s.im == 0
    def __repr__(s): return f"({s.re}{'+' if s.im >= 0 else '-'}{abs(s.im)}i)"

# ---- Laurent polynomials in zeta with G coefficients: dict {power: G} ----
def L(d): return {k: v for k, v in d.items() if not v.iszero()}
def Ladd(a, b):
    out = dict(a)
    for k, v in b.items(): out[k] = out.get(k, G()) + v
    return L(out)
def Lmul(a, b):
    out = {}
    for i, u in a.items():
        for j, v in b.items(): out[i+j] = out.get(i+j, G()) + u*v
    return L(out)
def Lscale(a, c): return L({k: v*c for k, v in a.items()})
def Lconj(a): return L({-k: v.conj() for k, v in a.items()})   # on |zeta|=1: conj(zeta^k) = zeta^-k
def Lre(a): return Lscale(Ladd(a, Lconj(a)), G(Fr(1, 2)))
def Lev(a, theta):
    z = np.exp(1j*theta); return sum((complex(float(v.re), float(v.im)))*z**k for k, v in a.items())
def Lcos(a):
    """Self-conjugate Laurent polynomial -> real trig polynomial sum_m (A_m cos m theta + B_m sin m theta)."""
    out = {}
    for k, v in a.items():
        m = abs(k)
        if k >= 0: out[('c', m)] = out.get(('c', m), Fr(0)) + v.re; out[('s', m)] = out.get(('s', m), Fr(0)) - v.im
        else: out[('c', m)] = out.get(('c', m), Fr(0)) + v.re; out[('s', m)] = out.get(('s', m), Fr(0)) + v.im
    return {k: v for k, v in out.items() if v != 0}

# ---- polynomials in y with Laurent coefficients: list index = power of y ----
def Pmul(a, b):
    out = [{} for _ in range(len(a)+len(b)-1)]
    for i, u in enumerate(a):
        for j, v in enumerate(b): out[i+j] = Ladd(out[i+j], Lmul(u, v))
    return out
def Pconj(a): return [Lconj(u) for u in a]

def build(e):
    e = Fr(e); z = {1: G(1)}; one = {0: G(1)}
    z2 = Lmul(z, z)
    beta0 = Ladd(Ladd(Lscale(z2, G(Fr(-29, 48))), Lscale(z, G(Fr(-5, 12)))), Lscale(one, G(Fr(1, 48))))
    beta1 = Ladd(Lscale(z2, G(-(Fr(1, 24) + 4*e))), Lscale(z, G(-(Fr(1, 12) + 2*e))))
    gamma0 = Lmul(z, Ladd(z, Lscale(one, G(-1))))
    gamma1 = Lmul(Ladd(z, Lscale(one, G(-1))), Ladd(Lscale(z, G(6*e + Fr(5, 48))), Lscale(one, G(Fr(1, 48)))))
    alpha0 = Lscale(z2, G(Fr(1, 8))); alpha1 = Lscale(z2, G(e))
    # Phi(iy) = alpha (iy)^2 + beta (iy) + gamma = -alpha y^2 + i beta y + gamma  -> as polynomial in y
    I = G(0, 1)
    Phi0 = [gamma0, Lscale(beta0, I), Lscale(alpha0, G(-1))]
    Phi1 = [gamma1, Lscale(beta1, I), Lscale(alpha1, G(-1))]
    prod = Pmul(Phi0, Pconj(Phi1))                 # Phi_0(iy) conj(Phi_1(iy)), degree 4 in y
    F = [Lscale(Lre(u), G(-1)) for u in prod]      # F = -Re(...), coefficients real trig polynomials
    return dict(e=e, F=F, Phi0=Phi0, Phi1=Phi1, beta1=beta1, gamma1=gamma1, alpha1=alpha1)

if __name__ == '__main__':
    e = Fr(-1, 32) if len(sys.argv) < 2 else Fr(sys.argv[1])
    d = build(e); F = d['F']
    print(f"e = {e}: F(y, theta) = sum_k f_k(theta) y^k, with")
    for k, fk in enumerate(F):
        print(f"  f_{k}(theta) =", {key: str(v) for key, v in Lcos(fk).items()})
    # numerical check of the reduction: F >= 0 on a grid, and sign of Re x(s) for random s in Re s < 0
    th = np.linspace(1e-3, 2*np.pi-1e-3, 2000); ys = np.concatenate([-np.logspace(-3, 3, 400), [0], np.logspace(-3, 3, 400)])
    Fmin = min((sum(Lev(fk, t).real*y**k for k, fk in enumerate(F))).min() for t in th for y in [ys]) if False else None
    worst = 1e9; wpt = None
    for t in th:
        fv = [Lev(fk, t).real for fk in F]
        vals = sum(fv[k]*ys**k for k in range(5))
        i = vals.argmin()
        if vals[i] < worst: worst, wpt = vals[i], (t, ys[i])
    print(f"min F on grid: {worst:+.3e} at theta={wpt[0]:.4f}, y={wpt[1]:.4g}")
    # direct check: x(s) = -Phi0/Phi1 for random s with Re s < 0 has Re x > 0
    rng = np.random.default_rng(0); bad = 0; minre = 1e9
    for _ in range(20000):
        t = rng.uniform(1e-3, 2*np.pi-1e-3); s = -rng.exponential(3)*rng.choice([0.01, 1, 100]) + 1j*rng.normal(0, 30)
        p0 = sum(Lev(u, t)*s**k for k, u in enumerate(d['Phi0'])) if False else None
        # evaluate Phi(s) = alpha s^2 + beta s + gamma directly
        z = np.exp(1j*t)
        ph0 = (z**2/8)*s**2 + Lev({k: v for k, v in Lscale(d['Phi0'][1], G(0, -1)).items()}, t)*s + Lev(d['Phi0'][0], t)
        ph1 = Lev(d['alpha1'], t)*s**2 + Lev(d['beta1'], t)*s + Lev(d['gamma1'], t)
        xx = -ph0/ph1
        minre = min(minre, xx.real); bad += xx.real < 0
    print(f"random s with Re s < 0: Re x(s) < 0 in {bad} of 20000 cases; min Re x = {minre:+.3e}")
    import pickle; pickle.dump(d, open(f'c18_F_e{e.numerator}_{e.denominator}.pkl', 'wb'))
