"""stability of the order-5 member on the split test equation u' = lambda_L u + lambda_N u (x = h lambda_L real <= 0,
s = h lambda_N complex, Re(x + s) < 0) — the CORRECTED certificate of 18 Oct: (a) stable for every x <= -0.1 when
Re s <= 0; (b) with Re s > 0 allowed (remainder nearly cancelling L) an unstable pocket reaches x ~ -1.8;
(c) stable for every admissible s once x <= -2; (d) the non-stiff oscillatory pocket at x = 0, s = i (Dahlquist)."""
import numpy as np
from HighOrderIntegration.integrators.sanaa.coefficients import HEM3
E, P, EW1, EW0, EWd = (np.array(HEM3[k]) for k in ('E', 'P', 'EW1', 'EW0', 'EWd')); EWm1, EWm2 = HEM3['EWm1'][0], HEM3['EWm2'][0]
pv = lambda c, x: sum(ci * x ** i for i, ci in enumerate(c))
def maxroot(x, s):
    a3 = pv(E, x) - s * pv(EW1, x) - s * (x + s) * pv(EWd, x); a2 = -(pv(P, x) + s * pv(EW0, x))
    return np.abs(np.roots([a3, a2, -s * EWm1, -s * EWm2])).max()
def test_stable_for_dissipative_remainder():
    for x in -np.logspace(-1, 4, 25):
        for re in np.linspace(-5, 0, 11):
            for mag in np.logspace(-3, 4, 40): assert maxroot(x, complex(re, mag)) < 1.0 + 1e-9, (x, re, mag)
def test_pocket_with_antidamping_remainder_exists_and_ends_before_x_minus_two():
    assert maxroot(-0.1, complex(0.0999, 2.58)) > 1.04
    for x in (-2.0, -3.0, -10.0, -100.0):
        for re in np.linspace(0, abs(x) * (1 - 1e-6), 40):
            for mag in np.logspace(-2, 2, 80): assert maxroot(x, complex(re, mag)) <= 1.0 + 1e-9, (x, re, mag)
def test_nonstiff_oscillatory_pocket():
    assert maxroot(0.0, 1j) > 1.0
def test_consistency_root_at_cancellation():
    assert abs(maxroot(-1.0, 1.0) - 1.0) < 1e-9        # s = -x: u' = 0, principal root 1 — the sup over the domain is 1, not 0.9875
def test_pade_A_stable():
    y = np.logspace(-3, 4, 200); assert np.all(np.abs(pv(P, 1j * y) / pv(E, 1j * y)) <= 1 + 1e-12)
