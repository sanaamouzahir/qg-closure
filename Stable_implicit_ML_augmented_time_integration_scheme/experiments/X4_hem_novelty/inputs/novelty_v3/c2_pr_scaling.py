"""C2: Prothero-Robinson-type scaling test.
   u' = lamL u + N(u,t),  N(u,t) = lamN (u - g(t)) + g'(t) - lamL g(t)   -> exact solution u = g(t).
   Stiffness lamL is in L (treated by the weights), stiffness lamN is in N (treated implicitly + Hermite).
Schemes (all with the exact phi-weights unless 'rational'):
   HER : 2-step Hermite (N_{n-1}, N_n, N_{n+1}, Ndot_{n+1})  = our scheme
   EAM4: 3-step exponential Adams-Moulton, cubic through N_{n-2..n+1}   (values only, same order 4)
   EAM3: 2-step exponential Adams-Moulton, quadratic through N_{n-1..n+1} (values only, order 3, same history length)
   RAT : our scheme with the rational pe_pfloor weights
All are linear in u_{n+1} here, so the implicit step is solved exactly.
"""
import numpy as np, math
from common import *

def g(t):   return np.cos(t) + 0.3 * np.sin(2 * t)
def gp(t):  return -np.sin(t) + 0.6 * np.cos(2 * t)
def gpp(t): return -np.cos(t) - 1.2 * np.sin(2 * t)


def eam_weights(x, nodes):
    """Exact VOC weights for the Lagrange interpolant through N at s in nodes (s = (t - t_n)/h)."""
    k = len(nodes)
    ws = []
    for j in range(k):
        # Lagrange basis polynomial coefficients
        c = [1.0]
        for m in range(k):
            if m == j: continue
            c = pmul(c, [-nodes[m], 1.0])
            c = pscale(c, 1.0 / (nodes[j] - nodes[m]))
        w = 0
        for p, cp in enumerate(c):
            w = w + cp * math.factorial(p) * phi(p + 1, x)
        ws.append(w)
    return ws


def run(scheme, lamL, lamN, h, T=2.0):
    x = h * lamL
    n = int(round(T / h))
    t = np.arange(n + 1) * h
    u = np.zeros(n + 1)
    # exact start on the manifold
    u[0] = g(t[0]); u[1] = g(t[1])
    if scheme == 'EAM4': u[2] = g(t[2])
    N = lambda uu, tt: lamN * (uu - g(tt)) + gp(tt) - lamL * g(tt)
    Nd = lambda uu, tt: lamN * ((lamL * uu + N(uu, tt)) - gp(tt)) + gpp(tt) - lamL * gp(tt)
    if scheme in ('HER', 'RAT'):
        W = exact_weights(x) if scheme == 'HER' else rational_weights(x)
        ex, Wm, W0, W1, Wd = [float(np.real(W[k])) for k in ('exp', 'W_m1', 'W_0', 'W_1', 'W_d')]
        start = 1
    elif scheme == 'EAM4':
        ex = float(np.real(phi(0, x))); ws = [float(np.real(w)) for w in eam_weights(x, [-2, -1, 0, 1])]
        start = 2
    elif scheme == 'EAM3':
        ex = float(np.real(phi(0, x))); ws = [float(np.real(w)) for w in eam_weights(x, [-1, 0, 1])]
        start = 1
    for i in range(start, n):
        tn, tp = t[i], t[i + 1]
        if scheme in ('HER', 'RAT'):
            # u_{n+1} - h W1 N(u_{n+1}) - h^2 Wd Ndot(u_{n+1}) = ex u_n + h W0 N_n + h Wm N_{n-1}
            # N and Ndot are affine in u_{n+1}: N = lamN u + a,  Ndot = lamN(lamL + lamN) u + b
            a = -lamN * g(tp) + gp(tp) - lamL * g(tp)
            b = lamN * (a - gp(tp)) + gpp(tp) - lamL * gp(tp)
            A = 1 - h * W1 * lamN - h * h * Wd * lamN * (lamL + lamN)
            rhs = ex * u[i] + h * W0 * N(u[i], tn) + h * Wm * N(u[i - 1], t[i - 1]) + h * W1 * a + h * h * Wd * b
            u[i + 1] = rhs / A
        else:
            a = -lamN * g(tp) + gp(tp) - lamL * g(tp)
            hist = [N(u[i - j], t[i - j]) for j in range(len(ws) - 2, -1, -1)]  # N_{n-k+1}..N_n
            A = 1 - h * ws[-1] * lamN
            rhs = ex * u[i] + h * sum(w * v for w, v in zip(ws[:-1], hist)) + h * ws[-1] * a
            u[i + 1] = rhs / A
    return abs(u[-1] - g(t[-1]))


if __name__ == '__main__':
    print("=== A. Stiffness in N only (lamL = 0): error at T=2 vs lamN, fixed h = 0.05 (eps = 1/(h|lamN|)) ===")
    h = 0.05
    print("  lamN        eps        HER         RAT         EAM4        EAM3")
    for lamN in [-1, -10, -1e2, -1e3, -1e4, -1e5, -1e6]:
        row = [run(s, 0.0, lamN, h) for s in ('HER', 'RAT', 'EAM4', 'EAM3')]
        print("  %-9.0e  %-9.1e  " % (lamN, 1 / (h * abs(lamN))) + "  ".join("%.3e" % v for v in row))
    print("\n=== B. Stiffness split: lamL = -1e4 in L, lamN varied in N, h = 0.05 ===")
    print("  lamN        HER         RAT         EAM4        EAM3")
    for lamN in [-1, -10, -1e2, -1e3, -1e4, -1e5]:
        row = [run(s, -1e4, lamN, h) for s in ('HER', 'RAT', 'EAM4', 'EAM3')]
        print("  %-9.0e  " % lamN + "  ".join("%.3e" % v for v in row))
    print("\n=== C. Order in h at fixed stiffness in N: lamN = -1e3, lamL = 0 ===")
    print("  h         HER       (order)   EAM4      (order)   EAM3      (order)   RAT       (order)")
    prev = None
    for h in [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625]:
        row = [run(s, 0.0, -1e3, h) for s in ('HER', 'EAM4', 'EAM3', 'RAT')]
        if prev:
            ords = [math.log2(p / r) if r > 0 else float('nan') for p, r in zip(prev, row)]
            print("  %-8.5f  " % h + "  ".join("%.2e  (%.2f)" % (v, o) for v, o in zip(row, ords)))
        else:
            print("  %-8.5f  " % h + "  ".join("%.2e  (    )" % v for v in row))
        prev = row
    print("\n=== D. Order in h, stiffness in L only: lamL = -1e3, lamN = 0 (interpolation of N; no stiffness in N) ===")
    prev = None
    for h in [0.2, 0.1, 0.05, 0.025, 0.0125]:
        row = [run(s, -1e3, 0.0, h) for s in ('HER', 'EAM4', 'EAM3', 'RAT')]
        if prev:
            ords = [math.log2(p / r) if r > 0 else float('nan') for p, r in zip(prev, row)]
            print("  %-8.5f  " % h + "  ".join("%.2e  (%.2f)" % (v, o) for v, o in zip(row, ords)))
        else:
            print("  %-8.5f  " % h + "  ".join("%.2e  (    )" % v for v in row))
        prev = row
