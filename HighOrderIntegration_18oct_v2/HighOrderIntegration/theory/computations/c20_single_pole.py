"""c20_single_pole.py — the restricted-denominator (single real pole) degree-4 members E = (1 - g x)^4 of rHEM2:
construction, zero-stability, sum-stability scans (real axis and complex z_L), error constant. Scalar test:
u' = (zL + zN) u, L = zL: the two-step recurrence has the characteristic polynomial
   [E(x) - EW1(x) w - EWd(x) w (x + w)] z^2 - [P(x) + EW0(x) w] z - EWm(x) w = 0,  x = h zL, w = h zN."""
import numpy as np, sys, math, pickle
sys.path.insert(0, '/home/claude/novelty')
from hem_coefficients import two_step, estimator, E_DEG3_RATIONAL
def pv(c, x): return sum(ci * x ** i for i, ci in enumerate(c))
def amp(E, num, x, w):
    a = pv(E, x) - pv(num['EW1'], x) * w - pv(num['EWd'], x) * w * (x + w)
    b = -(pv(num['P'], x) + pv(num['EW0'], x) * w); c = -pv(num['EWm'], x) * w
    r = np.roots([a, b, c]); return max(abs(r))
def scans(E, num, label, nrand=20000, seed=0):
    rng = np.random.default_rng(seed); out = {}
    # real axis: x in [-1e4, 0), w real with x + w < 0 (w up to the boundary from both sides) and w < 0 far
    worst = 0.0; worst_pt = None
    for x in -np.logspace(-3, 4, 141):
        for c in np.concatenate([np.linspace(-4, 0.999, 80), [0.9999, 0.99999]]):   # w = -c x  (c<1: left of the boundary) ... w ranges over (-inf, -x)
            w = c * (-x) if c > 0 else c * abs(x) - 0  # c<0: w negative
            w = -x * c
            if x + w >= 0: continue
            a = amp(E, num, x, w)
            if a > worst: worst, worst_pt = a, (x, w)
    out['real_axis_max'] = (worst, worst_pt)
    # complex: zL = |z| e^{i th}, th in (90, 270) deg; zN complex with Re(zL + zN) < 0
    worst = 0.0; worst_pt = None
    for _ in range(nrand):
        r = 10 ** rng.uniform(-2, 4); th = rng.uniform(np.pi / 2, 3 * np.pi / 2); x = r * np.exp(1j * th)
        rw = 10 ** rng.uniform(-2, 4); phw = rng.uniform(0, 2 * np.pi); w = rw * np.exp(1j * phw)
        if (x + w).real >= 0: w = w - 1.0001 * (x + w).real   # push to the stable side
        a = amp(E, num, x, w)
        if a > worst: worst, worst_pt = a, (x, w)
    out['complex_max'] = (worst, worst_pt)
    # pure imaginary zN at zL = 0 (acoustics) and parasitic root P/E on the negative axis
    out['PE_max'] = max(abs(pv(num['P'], x) / pv(E, x)) for x in -np.logspace(-3, 5, 300))
    out['imag_zL0'] = [(y, amp(E, num, 0.0, 1j * y)) for y in (0.1, 1, 5, 50)]
    return out
if __name__ == '__main__':
    gam = np.sort(np.roots([1, -4, 3, -2/3, 1/24]).real)
    cands = {'E3 (e=-1/32)': E_DEG3_RATIONAL}
    for g in gam[:3]: cands[f'single pole gamma={g:.6f}'] = [1, -4 * g, 6 * g**2, -4 * g**3, g**4]
    res = {}
    for label, E in cands.items():
        num = two_step(E); ew = estimator(E, num)
        # sanity vs the scheme-based amplification for E3
        s = scans(E, num, label); res[label] = (E, num, ew, s)
        print(f"== {label}: EW_omega(0) = {ew[0]:.5f} (error constant ~ EW_omega(0)/24 h^5 N''''), parasitic |P/E| max = {s['PE_max']:.4f}")
        print(f"   real-axis sum-stability: max|zeta| = {s['real_axis_max'][0]:.6f} at (x, w) = {s['real_axis_max'][1]}")
        print(f"   complex zL, Re(zL+zN)<0: max|zeta| = {s['complex_max'][0]:.6f} at {s['complex_max'][1]}")
        print(f"   zL = 0, zN = iy: {[(y, round(a, 4)) for y, a in s['imag_zL0']]}", flush=True)
    pickle.dump(res, open('c20_single_pole.pkl', 'wb'))
