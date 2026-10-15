"""C6: 1-D nonlinear conduction mirror  u_t = (u^3 u_x)_x + s(x)  (periodic, 48 cells, dense linear algebra).
L = exact Jacobian of the conduction term at u_n (rebuilt every step), N = f - L u, history re-formed with the current L.
Schemes (exact phi-functions via dense expm-type evaluation):
   HER  : 2-step Hermite (N_{n-1}, N_n, N_{n+1}, Ndot_{n+1}), Newton on the implicit step
   EAM4 : 3-step exponential Adams-Moulton (N_{n-2..n+1}), implicit, Newton
   RAT  : rational pe_pfloor realization of HER (partial fractions, complex solves)
Reference: scipy Radau at rtol=1e-11 on the same semi-discretization. Error: relative L2 at T.
"""
import numpy as np, math, sys
from scipy.linalg import expm, solve
from scipy.integrate import solve_ivp
from common import *

M = 48
Lx = 2 * np.pi
dx = Lx / M
xg = (np.arange(M) + 0.5) * dx
src = 0.3 * np.sin(2 * xg)

def f(u):
    kface = 0.5 * (u ** 3 + np.roll(u, -1) ** 3)          # kappa at i+1/2
    flux = kface * (np.roll(u, -1) - u) / dx
    return (flux - np.roll(flux, 1)) / dx + src

def jac(u, eps=1e-7):
    J = np.zeros((M, M)); f0 = f(u)
    for j in range(M):
        up = u.copy(); up[j] += eps
        J[:, j] = (f(up) - f0) / eps
    return J

def Lmat(u):  # exact Jacobian of the conduction term (here f minus the constant source => same as jac)
    return jac(u)

def phi_mat(k, A):
    """phi_k(A) for a dense matrix via augmented exponential (Sidje): exp([[A, I],[0,0]]) blocks."""
    n = A.shape[0]
    if k == 0: return expm(A)
    # build block matrix of size n*(k+1)
    B = np.zeros((n * (k + 1), n * (k + 1)))
    B[:n, :n] = A
    for j in range(k):
        B[j * n:(j + 1) * n, (j + 1) * n:(j + 2) * n] = np.eye(n)
    Eb = expm(B)
    return Eb[:n, k * n:(k + 1) * n]

def weights_exact(X):
    """Matrix weights W_j(X) = sum_k c_jk k! phi_{k+1}(X) for the Hermite basis, plus e^X."""
    b = hermite_basis()
    phis = [phi_mat(k, X) for k in range(5)]
    out = {'exp': phis[0]}
    for nm, c in zip(['W_m1', 'W_0', 'W_1', 'W_d'], b):
        W = np.zeros_like(X)
        for k, ck in enumerate(c):
            W += float(ck) * math.factorial(k) * phis[k + 1]
        out[nm] = W
    return out

def weights_eam4(X):
    nodes = [-2, -1, 0, 1]
    phis = [phi_mat(k, X) for k in range(5)]
    ws = []
    for j in range(4):
        c = [1.0]
        for m in range(4):
            if m == j: continue
            c = pscale(pmul(c, [-nodes[m], 1.0]), 1.0 / (nodes[j] - nodes[m]))
        W = np.zeros_like(X)
        for p, cp in enumerate(c): W += cp * math.factorial(p) * phis[p + 1]
        ws.append(W)
    return phis[0], ws

def weights_rational(X):
    num = numerators()
    I = np.eye(M)
    E = pev([c * I for c in E_C], X) if False else sum(c * np.linalg.matrix_power(X, i) for i, c in enumerate(E_C))
    Einv = np.linalg.inv(E)
    def R(c): return Einv @ sum(ci * np.linalg.matrix_power(X, i) for i, ci in enumerate(c))
    return {'exp': R(num['P']), 'W_m1': R(num['Wm']), 'W_0': R(num['W0']), 'W_1': R(num['W1']), 'W_d': R(num['Wd'])}

def newton(G, u0, tol=1e-12, maxit=30):
    u = u0.copy()
    for it in range(maxit):
        g = G(u)
        if np.linalg.norm(g) < tol * (1 + np.linalg.norm(u)): return u, it
        Jg = np.zeros((M, M)); eps = 1e-7
        for j in range(M):
            up = u.copy(); up[j] += eps
            Jg[:, j] = (G(up) - g) / eps
        u = u - solve(Jg, g)
    return u, maxit

def run(scheme, h, T, uref_fn):
    n = int(round(T / h)); t = 0.0
    u_prev = uref_fn(0.0); u_cur = uref_fn(h)        # exact-start from the reference
    hist = [uref_fn(0.0), uref_fn(h)]
    if scheme == 'EAM4':
        hist = [uref_fn(0.0), uref_fn(h), uref_fn(2 * h)]
    k0 = len(hist) - 1
    us = hist[:]
    for i in range(k0, n):
        un = us[-1]
        L = Lmat(un); X = h * L
        Nf = lambda v: f(v) - L @ v
        Ndf = lambda v: jac(v) @ f(v) - L @ f(v)
        if scheme in ('HER', 'RAT'):
            W = weights_exact(X) if scheme == 'HER' else weights_rational(X)
            rhs = W['exp'] @ un + h * (W['W_0'] @ Nf(un) + W['W_m1'] @ Nf(us[-2]))
            G = lambda v: v - h * (W['W_1'] @ Nf(v)) - h * h * (W['W_d'] @ Ndf(v)) - rhs
        else:
            ex, ws = weights_eam4(X)
            rhs = ex @ un + h * (ws[0] @ Nf(us[-3]) + ws[1] @ Nf(us[-2]) + ws[2] @ Nf(un))
            G = lambda v: v - h * (ws[3] @ Nf(v)) - rhs
        unew, its = newton(G, un)
        us.append(unew)
    return us[-1]

if __name__ == '__main__':
    u0 = 1.0 + 0.5 * np.sin(xg)
    T = 0.4
    sol = solve_ivp(lambda t, u: f(u), (0, T), u0, method='Radau', rtol=1e-11, atol=1e-13, dense_output=True)
    uref_fn = lambda t: sol.sol(t)
    uT = uref_fn(T)
    lam_max = np.abs(np.linalg.eigvals(Lmat(u0))).max()
    print(f"grid {M}, |lambda_max(L)| = {lam_max:.1f}, explicit dt limit ~ {2/lam_max:.2e}, T = {T}")
    print(" h        h|lam|      HER        (ord)    EAM4       (ord)    RAT        (ord)")
    prev = None
    for h in [0.1, 0.05, 0.025, 0.0125, 0.00625]:
        errs = []
        for s in ('HER', 'EAM4', 'RAT'):
            try:
                e = np.linalg.norm(run(s, h, T, uref_fn) - uT) / np.linalg.norm(uT)
            except Exception as ex:
                e = float('nan')
            errs.append(e)
        if prev:
            ords = [math.log2(p / e) if e > 0 and p > 0 else float('nan') for p, e in zip(prev, errs)]
            print(" %-8.5f %-9.1f  " % (h, h * lam_max) + "  ".join("%.3e (%5.2f)" % (e, o) for e, o in zip(errs, ords)))
        else:
            print(" %-8.5f %-9.1f  " % (h, h * lam_max) + "  ".join("%.3e (     )" % e for e in errs))
        prev = errs
