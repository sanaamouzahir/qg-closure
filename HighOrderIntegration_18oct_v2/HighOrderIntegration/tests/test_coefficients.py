"""order conditions of the three-step member (exact rational arithmetic) and reproduction of the documented order-4 set"""
from fractions import Fraction as F
import numpy as np
from HighOrderIntegration.integrators.sanaa.coefficients import HEM3, ALPHA3, QUINTIC, two_step, E_DEG3_RATIONAL, estimator

def _padd(a, b): n = max(len(a), len(b)); return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]
def _pmul(a, b):
    r = [F(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b): r[i + j] += ai * bj
    return r
def _fr(c): return [F(x).limit_denominator(10 ** 6) for x in c]
def _upow(k, s): return F(s) ** k if k > 0 else F(1)
def residual(k):
    """R_k(x): the formula applied to u = t^k, N = u' - x u, h = 1, nodes -2, -1, 0, 1 (+ derivative at 1)"""
    E, P, EW1, EW0, EWm1, EWm2, EWd = (_fr(HEM3[key]) for key in ('E', 'P', 'EW1', 'EW0', 'EWm1', 'EWm2', 'EWd'))
    N = lambda s: [F(k) * _upow(k - 1, s) if k > 0 else F(0), -_upow(k, s)]
    Nd = lambda s: [F(k * (k - 1)) * _upow(k - 2, s) if k > 1 else F(0), -(F(k) * _upow(k - 1, s) if k > 0 else F(0))]
    lhs = [c * _upow(k, 1) for c in E]; rhs = [c * _upow(k, 0) for c in P]
    for W, v in ((EW1, N(1)), (EW0, N(0)), (EWm1, N(-1)), (EWm2, N(-2)), (EWd, Nd(1))): rhs = _padd(rhs, _pmul(W, v))
    r = _padd(lhs, [-c for c in rhs])
    while r and r[-1] == 0: r.pop()
    return r

def test_order_conditions_exact_in_x_through_degree_four():
    for k in range(5): assert residual(k) == [], k
def test_strict_order_four_classical_order_five():
    assert residual(5) == [F(0), F(-3, 10)]            # R_5(x) = -3/10 x : degree 5 only at x = 0
    assert residual(6) == [F(17, 10), F(1, 10)]        # leading local error 17/7200 h^6 u^(6) at L = 0
def test_alpha3_annihilates_degree_four_and_is_one_on_t5():
    a = [F(x).limit_denominator(10 ** 6) for x in ALPHA3]
    for k in range(7):
        val = a[0] * _upow(k, -2) + a[1] * _upow(k, -1) + a[2] * _upow(k, 0) + a[3] * (F(k) * _upow(k - 1, 0) if k > 0 else 0) + a[4] * _upow(k, 1) + a[5] * (F(k) * _upow(k - 1, 1) if k > 0 else 0)
        assert val == (0 if k < 5 else 1 if k == 5 else -1), (k, val)      # alpha = h^5 N^(5)/120 + O(h^6): NOT h^5 N^(5)
def test_pade_2_3():
    E, P = _fr(HEM3['E']), _fr(HEM3['P']); c = []; rem = P + [F(0)] * 8
    for i in range(8):
        ci = rem[i] / E[0]; c.append(ci)
        for j, ej in enumerate(E):
            if i + j < len(rem): rem[i + j] -= ci * ej
    import math
    assert all(c[i] == F(1, math.factorial(i)) for i in range(6)) and c[6] - F(1, 720) == F(1, 7200)
def test_quintic_predictor_exact_to_degree_five():
    for k in range(6):
        u = lambda s: s ** k; du = lambda s: k * s ** (k - 1) if k > 0 else 0.0
        val = QUINTIC[0] * u(-2) + QUINTIC[1] * du(-2) + QUINTIC[2] * u(-1) + QUINTIC[3] * du(-1) + QUINTIC[4] * u(0) + QUINTIC[5] * du(0)
        assert abs(val - u(1)) < 1e-12, k
def test_order4_member_reproduces_documented_set():
    num = two_step(E_DEG3_RATIONAL); ew = estimator(E_DEG3_RATIONAL, num)
    assert np.allclose(E_DEG3_RATIONAL, [1, -11 / 16, 5 / 24, -1 / 32]) and abs(ew[0] - 7 / 48) < 1e-12
