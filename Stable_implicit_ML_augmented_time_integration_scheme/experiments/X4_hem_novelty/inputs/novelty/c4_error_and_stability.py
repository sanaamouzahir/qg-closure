"""C4: (a) principal error function C4(x): residual of the step on u = t^4 (h=1), divided by the implicit coefficient,
         for the exact-phi scheme and the rational scheme (current E), plus restricted-denominator E=(1-g x)^5 variants.
     (b) two-parameter stability: z_L real <= 0 in L, z_N complex in N: characteristic polynomial
         [E - zN*EW1 - zN*(zL+zN)*EWd] zeta^2 - [P + zN*EW0] zeta - zN*EWm = 0 ; A(alpha) angle in zN for each zL.
     (c) embedded error-estimator weight W_omega(x) = int_0^1 e^{x(1-s)} omega3(s) ds, omega3 = (s+1) s (s-1)^2."""
import numpy as np, math
from common import *
from c3_strict import solve_numerators_full

def step_residual_t4(x, W, h=1.0):
    """Residual of  u1 - h W1 N1 - h^2 Wd Nd1 - ex u0 - h W0 N0 - h Wm Nm  on u = t^4 (t_n = 0), lam = x/h."""
    lam = x / h
    u = lambda t: t ** 4; up = lambda t: 4 * t ** 3; upp = lambda t: 12 * t ** 2
    N = lambda t: up(t) - lam * u(t); Nd = lambda t: upp(t) - lam * up(t)
    return (u(h) - h * W['W_1'] * N(h) - h * h * W['W_d'] * Nd(h) - W['exp'] * u(0)
            - h * W['W_0'] * N(0) - h * W['W_m1'] * N(-h))

xs = -np.geomspace(1e-3, 1e4, 400)
print("=== (a) principal error on t^4 (h=1): residual r4(x); local error ~ r4(x) * h^4 u^(4)/4! ===")
Wex = exact_weights(xs); Wra = rational_weights(xs)
r_ex = np.real(step_residual_t4(xs, Wex)); r_ra = np.real(step_residual_t4(xs, Wra))
print("    x        exact r4     rational r4   ratio")
for xv in [-1e-3, -1e-2, -0.1, -1, -3, -10, -30, -100, -1e3, -1e4]:
    i = np.argmin(abs(xs - xv))
    print("  %8.0e   %10.3e   %10.3e   %7.4f" % (xs[i], r_ex[i], r_ra[i], r_ra[i] / r_ex[i]))
print("  asymptotics: exact r4 ~ 24*(omega''(1)/4!)/x^3... check r4*x^2 and r4*x^3 at x=-1e4: %.4f  %.4f" % (r_ex[-1] * xs[-1] ** 2, r_ex[-1] * xs[-1] ** 3))

# restricted denominators (1 - g x)^5
print("\n=== restricted denominator E = (1 - g x)^5: fit, stability and r4 for several g ===")
yy = np.linspace(0, 40, 40001)
for g in [0.20, 0.25, 0.2785, 0.30, 0.35]:
    E = [1.0]
    for _ in range(5): E = pmul(E, [1.0, -g])
    num = solve_numerators_full(E)[0]
    W = rational_weights(xs, E=E, num=num)
    r = np.real(step_residual_t4(xs, W))
    Rneg = np.real(pev(num['P'], xs) / pev(E, xs))
    Rim = np.abs(pev(num['P'], 1j * yy) / pev(E, 1j * yy))
    sup = np.max(np.abs(Rneg - np.exp(xs)))
    print("  g=%.4f  sup|P/E-e^x|=%.2e  max|P/E| on (-inf,0]=%.4f  max|P/E(iy)|=%.4f  r4/r4_exact at x=-1,-10,-100: %.3f %.3f %.3f"
          % (g, sup, np.max(np.abs(Rneg)), Rim.max(), r[np.argmin(abs(xs + 1))] / r_ex[np.argmin(abs(xs + 1))],
             r[np.argmin(abs(xs + 10))] / r_ex[np.argmin(abs(xs + 10))], r[np.argmin(abs(xs + 100))] / r_ex[np.argmin(abs(xs + 100))]))

# ---------------------------------------------------------------- (b) two-parameter stability
print("\n=== (b) stability in z_N for fixed real z_L (max root modulus over the left half-plane and along rays) ===")
num = numerators()
def roots_max(zL, zN):
    E = pev(E_C, zL); P = pev(num['P'], zL); W1 = pev(num['W1'], zL); W0 = pev(num['W0'], zL)
    Wm = pev(num['Wm'], zL); Wd = pev(num['Wd'], zL)
    a = E - zN * W1 - zN * (zL + zN) * Wd
    b = -(P + zN * W0)
    c = -zN * Wm
    disc = np.sqrt(b * b - 4 * a * c + 0j)
    r1 = (-b + disc) / (2 * a); r2 = (-b - disc) / (2 * a)
    return np.maximum(np.abs(r1), np.abs(r2))

angles = np.linspace(0, 90, 91)   # angle from the negative real axis
rad = np.geomspace(1e-3, 1e5, 400)
print("  z_L       A(alpha) in z_N   max|zeta| on imaginary z_N axis   max|zeta| over Re z_N<=0 grid")
for zL in [0.0, -0.1, -1.0, -3.0, -10.0, -30.0, -100.0, -1e3, -1e4]:
    alpha_ok = 90.0
    worst_ray = 0
    for ang in angles:
        th = math.radians(ang)
        zN = -rad * math.cos(th) + 1j * rad * math.sin(th)
        m = roots_max(zL, zN).max()
        if m > 1 + 1e-9:
            alpha_ok = ang - 1; break
    zNim = 1j * np.geomspace(1e-3, 1e5, 2000)
    mim = roots_max(zL, zNim).max()
    # full grid
    re = -np.geomspace(1e-3, 1e5, 150); im = np.concatenate([[0], np.geomspace(1e-3, 1e5, 150)])
    ZR, ZI = np.meshgrid(re, im); mg = roots_max(zL, ZR + 1j * ZI).max()
    print("  %-8.0e  %5.0f deg          %.6f                        %.6f" % (zL, alpha_ok, mim, mg))

# ---------------------------------------------------------------- (c) estimator weight
print("\n=== (c) embedded estimator weight W_omega(x) (exact), vs 7/60 at x=0 and -4/x^3 asymptotically ===")
om = [0.0, 1.0, -1.0, -1.0, 1.0]  # s^4 - s^3 - s^2 + s  (ascending)
def W_om(x):
    w = 0
    for k, c in enumerate(om):
        w = w + c * math.factorial(k) * phi(k + 1, x)
    return np.real(w)
for xv in [0.0, -0.1, -1, -10, -100, -1e3]:
    print("  x=%8.1f  W_omega=%.4e   7/60=%.4e   -4/x^3=%s" % (xv, W_om(xv), 7 / 60, ('%.3e' % (-4 / xv ** 3)) if xv else 'n/a'))
