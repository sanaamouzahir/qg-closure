"""theory/stability_scan_hem3.py — the corrected (18 Oct) numerical certificate of the three-step order-5 member on the
split test equation u' = lambda_L u + lambda_N u, x = h lambda_L real <= 0, s = h lambda_N complex, Re(x + s) < 0:
characteristic polynomial [E - s EW1 - s (x + s) EWd] z^3 - [P + s EW0] z^2 - s EWm1 z - s EWm2.
Findings: (a) Re s <= 0: stable for all x <= -0.1 (max |z| 0.992 at x = -0.1); pocket only at |x| < 0.1, |s| ~ 2.6 i.
(b) Re s > 0 admitted (remainder nearly cancelling L, Re(x+s) -> 0-, Im s ~ 2 - 2.6): unstable pocket up to x ~ -1.8,
max |z| 1.057 at x = 0. (c) x <= -2: stable for every admissible s. (d) sup |z| over the domain is 1 (s -> -x), so a
grid maximum like 0.9875 is a statement about the grid, not the domain.   python theory/stability_scan_hem3.py"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from HighOrderIntegration.integrators.sanaa.coefficients import HEM3
E, P, EW1, EW0, EWd = (np.array(HEM3[k]) for k in ('E', 'P', 'EW1', 'EW0', 'EWd')); EWm1, EWm2 = HEM3['EWm1'][0], HEM3['EWm2'][0]
pv = lambda c, x: sum(ci * x ** i for i, ci in enumerate(c))
def maxroot(x, s):
    a3 = pv(E, x) - s * pv(EW1, x) - s * (x + s) * pv(EWd, x); a2 = -(pv(P, x) + s * pv(EW0, x))
    return np.abs(np.roots([a3, a2, -s * EWm1, -s * EWm2])).max()
if __name__ == '__main__':
    print('(a) Re s <= 0, x <= -0.1:'); 
    for x in (-0.1, -0.3, -1.0, -10.0, -1e3):
        print(f'   x={x:8}: max|z| = {max(maxroot(x, complex(re, mag)) for re in np.linspace(-5, 0, 41) for mag in np.logspace(-3, 4, 120)):.4f}')
    print('(b) Re s > 0 admitted, Re(x+s) < 0:')
    for x in (-0.05, -0.1, -0.5, -1.0, -1.5, -1.8, -2.0, -5.0):
        print(f'   x={x:8}: max|z| = {max(maxroot(x, complex(re, mag)) for re in np.linspace(0, abs(x) * (1 - 1e-6), 120) for mag in np.logspace(-2, 2, 200)):.5f}')
    print('(d) x=-1, s=1 (u\' = 0):', maxroot(-1.0, 1.0), '  x=0, s=i:', maxroot(0.0, 1j))
