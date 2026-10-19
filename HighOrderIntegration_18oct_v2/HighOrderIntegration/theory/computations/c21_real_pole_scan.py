"""c21_real_pole_scan.py — degree-4 members with real poles only: E = (1-gx)^3 (1-dx)  and  E = (1-gx)^2 (1-dx)^2,
with d fixed by the degree-4 feasibility condition (4th Taylor coefficient of E e^x = 0). For each g: d, pole admissibility
(all poles in Re x > 0), quick sum-stability scan, error constant EW_omega(0)."""
import numpy as np, sys, math
sys.path.insert(0, '/home/claude/novelty')
from hem_coefficients import two_step, estimator
from c20_single_pole import amp, pv
def pmul(a, b):
    out = [0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b): out[i + j] += x * y
    return out
def tc(E, m): return sum(E[j] / math.factorial(m - j) for j in range(min(len(E), m + 1)))
def quick_scan(E, num):
    worst = 0.0
    for x in -np.logspace(-2, 4, 25):
        for c in np.linspace(-3, 0.999, 25):
            w = -x * c
            if x + w >= 0: continue
            worst = max(worst, amp(E, num, x, w))
    rng = np.random.default_rng(1)
    for _ in range(3000):
        r = 10 ** rng.uniform(-2, 4); th = rng.uniform(np.pi / 2, 3 * np.pi / 2); x = r * np.exp(1j * th)
        rw = 10 ** rng.uniform(-2, 4); w = rw * np.exp(1j * rng.uniform(0, 2 * np.pi))
        if (x + w).real >= 0: w = w - 1.0001 * (x + w).real
        worst = max(worst, amp(E, num, x, w))
    return worst
rows = []
for kind in ('3+1', '2+2'):
    for g in np.linspace(0.05, 3.0, 296):
        if kind == '3+1':
            A = pmul(pmul([1, -g], [1, -g]), [1, -g]); c3, c4 = tc(A, 3), tc(A, 4)
            # E = A (1 - d x): coefficient_4 = c4 - d c3 = 0
            if abs(c3) < 1e-14: continue
            d = c4 / c3; E = pmul(A, [1, -d]); poles = [1 / g] * 3 + [1 / d]
        else:
            A = pmul([1, -g], [1, -g]); c2, c3, c4 = tc(A, 2), tc(A, 3), tc(A, 4)
            # E = A (1 - d x)^2 = A (1 - 2 d x + d^2 x^2): coefficient_4 = c4 - 2 d c3 + d^2 c2 = 0
            disc = 4 * c3 ** 2 - 4 * c2 * c4
            if disc < 0 or abs(c2) < 1e-14: continue
            dd = [(2 * c3 + s * math.sqrt(disc)) / (2 * c2) for s in (+1, -1)]
            found = False
            for d in dd:
                if d <= 0: continue
                E = pmul(A, pmul([1, -d], [1, -d])); poles = [1 / g] * 2 + [1 / d] * 2; found = True; break
            if not found: continue
        if d <= 0: continue                       # a pole on the left half-axis: not allowed
        try: num = two_step(E)
        except ValueError: continue
        try: ew = estimator(E, num)[0]
        except AssertionError: continue
        w = quick_scan(E, num)
        rows.append((kind, g, d, ew, w))
        if False: print(f"  {kind}  g={g:.4f} d={d:.4f} poles {np.round(poles, 3)}  EW_omega(0)={ew:.4f}  max|zeta|={w:.6f}  STABLE", flush=True)
import pickle; pickle.dump(rows, open('c21_real_pole_scan.pkl', 'wb'))
st = [r for r in rows if r[4] <= 1 + 1e-6]
print(f"\n{len(rows)} feasible members scanned, {len(st)} pass the quick sum-stability scan")
for kind in ('3+1', '2+2'):
    stk = sorted([r for r in st if r[0] == kind], key=lambda r: abs(r[3]))
    print(f"{kind}: {len(stk)} stable members; smallest |EW_omega(0)|:")
    for r in stk[:5]: print(f"   g={r[1]:.4f} d={r[2]:.4f} EW_omega(0)={r[3]:.4f} max|zeta|={r[4]:.6f}")
    if stk: print(f"   stable g-range: {min(r[1] for r in stk):.3f} .. {max(r[1] for r in stk):.3f}")
