"""C10: (a) predictors on the nonlinear mirror: Newton iteration counts and initial residual for
         'un' (u_n), 'extrap' (2u_n - u_{n-1}), 'sbdf2' (the locked predictor), 'hermite' (explicit HEM predictor from
         quadratic Hermite extrapolation of N using N_{n-1}, N_n, Ndot_n);
     (b) HEM_3 (k=3): x=0 weights (Enright k=3), rational numerators with the locked E (degree pattern search),
         A(alpha) in z_N at z_L = 0 and the sum-stability check."""
import numpy as np, math
from scipy.linalg import solve
from common import *
import c6_nonlinear_1d as m
from scipy.integrate import solve_ivp

def newton_count(G, u0, tol=1e-11, maxit=40):
    u = u0.copy(); g = G(u); g0 = np.linalg.norm(g)
    for it in range(maxit):
        if np.linalg.norm(g) < tol * (1 + np.linalg.norm(u)): return u, it, g0
        Jg = np.zeros((m.M, m.M)); eps = 1e-7
        for j in range(m.M):
            up = u.copy(); up[j] += eps; Jg[:, j] = (G(up) - g) / eps
        u = u - solve(Jg, g); g = G(u)
    return u, maxit, g0

def run_pred(pred, h, T, uref):
    n = int(round(T / h)); us = [uref(0.0), uref(h)]
    counts, g0s = [], []
    Nd_prev = None
    for i in range(1, n):
        un, um = us[-1], us[-2]
        L = m.Lmat(un); X = h * L
        Nf = lambda v: m.f(v) - L @ v
        Ndf = lambda v: m.jac(v) @ m.f(v) - L @ m.f(v)
        W = m.weights_exact(X)
        Nn, Nm = Nf(un), Nf(um)
        rhs = W['exp'] @ un + h * (W['W_0'] @ Nn + W['W_m1'] @ Nm)
        G = lambda v: v - h * (W['W_1'] @ Nf(v)) - h * h * (W['W_d'] @ Ndf(v)) - rhs
        if pred == 'un': u0 = un
        elif pred == 'extrap': u0 = 2 * un - um
        elif pred == 'sbdf2':
            I = np.eye(m.M)
            u0 = solve(I - (2 / 3) * h * L, (2 / 3) * (2 * un - 0.5 * um + h * (2 * Nn - Nm)))
        elif pred == 'hermite':
            Ndn = Ndf(un)                      # free: the previous step's accepted Ndot (here recomputed)
            NP = Nm + 2 * h * Ndn              # q(1)
            NdP = (2 * Nm - 2 * Nn + 3 * h * Ndn) / h   # q'(1)/h
            u0 = rhs + h * (W['W_1'] @ NP) + h * h * (W['W_d'] @ NdP)
        unew, its, g0 = newton_count(G, u0)
        counts.append(its); g0s.append(g0)
        us.append(unew)
    return np.mean(counts), np.max(counts), np.median(g0s)

if __name__ == '__main__':
    u0 = 1.0 + 0.5 * np.sin(m.xg); T = 0.4
    sol = solve_ivp(lambda t, u: m.f(u), (0, T), u0, method='Radau', rtol=1e-11, atol=1e-13, dense_output=True)
    uref = lambda t: sol.sol(t)
    lam = np.abs(np.linalg.eigvals(m.Lmat(u0))).max()
    print("=== (a) predictors: mean/max Newton iterations to 1e-11, median initial residual ===")
    print(" h      h|lam|  " + "  ".join("%-22s" % p for p in ['un', 'extrap', 'sbdf2', 'hermite']))
    for h in [0.1, 0.05, 0.025]:
        row = []
        for p in ['un', 'extrap', 'sbdf2', 'hermite']:
            mean, mx, g0 = run_pred(p, h, T, uref)
            row.append("%4.2f/%d  g0=%.1e" % (mean, mx, g0))
        print(" %-6.4f %-6.1f  " % (h, h * lam) + "  ".join("%-22s" % r for r in row))

    print("\n=== (b) HEM_3: rational numerators with the locked E ===")
    from fractions import Fraction as Fr
    # degree pattern search for k=3: data N_{n-2}, N_{n-1}, N_n, N_{n+1}, Ndot_{n+1}; strict accuracy on quartics + order 5 at 0
    def system(E, degs):
        dP, d1, d0, dm, dm2, dd = degs
        sizes = [d + 1 for d in degs]; nunk = sum(sizes); D = len(E) + 3
        rows, rhs = [], []
        for k in range(6):
            def u(s): return [s ** k if k > 0 else 1.0]
            def N(s): return [(k * s ** (k - 1) if k >= 1 else 0.0), -(s ** k if k > 0 else 1.0)]
            def Nd(s): return [(k * (k - 1) * s ** (k - 2) if k >= 2 else 0.0), -(k * s ** (k - 1) if k >= 1 else 0.0)]
            def place(off, n, mult):
                Mx = np.zeros((D, nunk))
                for i in range(n):
                    for j, mj in enumerate(mult):
                        if i + j < D: Mx[i + j, off + i] += mj
                return Mx
            A = np.zeros((D, nunk)); off = 0
            for n_, mult in zip(sizes, [u(0), N(1), N(0), N(-1), N(-2), Nd(1)]):
                A -= place(off, n_, mult); off += n_
            b = np.zeros(D)
            for i, v in enumerate(pmul(E, u(1))): b[i] = -v
            if k < 5: rows.append(A); rhs.append(b)
            else: rows.append(A[:1]); rhs.append(b[:1])
        A = np.vstack(rows); b = np.concatenate(rhs)
        sol_, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
        return sol_, rank, nunk, np.linalg.norm(A @ sol_ - b), sizes
    found = None
    for degs in [(4, 4, 3, 2, 1, 3), (4, 4, 3, 2, 2, 3), (4, 4, 3, 3, 2, 3), (4, 4, 4, 3, 2, 3), (4, 4, 3, 3, 3, 3), (4, 4, 4, 3, 3, 3), (4, 4, 4, 4, 3, 3), (4, 4, 4, 4, 4, 4)]:
        s_, rank, nunk, resid, sizes = system(E_C, degs)
        tag = 'unique' if (resid < 1e-10 and rank == nunk) else ('family %d' % (nunk - rank) if resid < 1e-10 else 'infeasible')
        print("  pattern %s: unknowns %d rank %d resid %.1e -> %s" % (degs, nunk, rank, resid, tag))
        if found is None and resid < 1e-10 and rank == nunk: found = (degs, s_, sizes)
    if found:
        degs, s_, sizes = found; off = 0; num3 = {}
        for nm, n_ in zip(['P', 'W1', 'W0', 'Wm', 'Wm2', 'Wd'], sizes):
            num3[nm] = s_[off:off + n_]; off += n_
        print("  HEM_3 x=0 weights:", ['%.6f' % num3[k][0] for k in ['W1', 'W0', 'Wm', 'Wm2', 'Wd']], " (Enright k=3: 307/540=%.6f, 19/40=%.6f, -1/20, 7/1080=%.6f, -19/180=%.6f)" % (307/540, 19/40, 7/1080, -19/180))
        # stability in z_N at z_L = 0 and sum-stability: characteristic cubic
        def maxroot3(zL, zN):
            E = pev(E_C, zL); P = pev(num3['P'], zL); W1 = pev(num3['W1'], zL); W0 = pev(num3['W0'], zL)
            Wm = pev(num3['Wm'], zL); Wm2 = pev(num3['Wm2'], zL); Wd = pev(num3['Wd'], zL)
            c3 = E - zN * W1 - zN * (zL + zN) * Wd; c2 = -(P + zN * W0); c1 = -zN * Wm; c0 = -zN * Wm2
            return np.abs(np.roots([c3, c2, c1, c0])).max()
        for zL in [0.0, -1.0, -10.0, -100.0]:
            alpha = 90.0
            for ang in np.linspace(0, 90, 181):
                th = math.radians(ang); r = np.geomspace(1e-3, 1e5, 300)
                zN = -r * math.cos(th) + 1j * r * math.sin(th) + (-zL if zL else 0)  # shifted: test Re(zL+zN)<=0
                if max(maxroot3(zL, z) for z in zN) > 1 + 1e-9: alpha = ang - 0.5; break
            print("  HEM_3 z_L=%-5.0f: A(alpha) in the shifted variable z_N + z_L: alpha = %.1f deg" % (zL, alpha))
