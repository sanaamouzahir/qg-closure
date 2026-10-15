#!/usr/bin/env python3
"""
c14: the degree-3 denominator family, exactly.
The strict-accuracy system  A_num * num = b(E)  has a right-hand side LINEAR in E, so the set of E for which
it is consistent is an AFFINE subspace: {E : N^T b(E) = 0}, N = left null space of A_num (independent of E).
We compute that subspace exactly, project the lane's floating E_DEG3 onto it, and snap to rationals.
"""
from fractions import Fraction as Fr
import numpy as np
from exact_hem import to_fr, pmul, padd, psub, pneg, pev, pstr, solve_exact, strict_numerators
from hem_coefficients import E_DEG3, DEG_PATTERNS

def system_matrix(deg, order=4):
    """Return (rows A as list of Fraction rows, rhs map: list of (row-index -> coefficient vector in E))."""
    dP, d1, d0, dm, dd = DEG_PATTERNS[deg]
    blocks = [('P', dP, 0, 'u'), ('EW1', d1, 1, 'N'), ('EW0', d0, 0, 'N'), ('EWm', dm, -1, 'N'), ('EWd', dd, 1, 'Nd')]
    sizes = [d+1 for _, d, _, _ in blocks]; nunk = sum(sizes)
    D = deg + 1 + 2
    rows, rhsE = [], []     # rhsE[r] = list of length deg+1: coefficient of e_j in the rhs of row r
    for k in range(order+1):
        def u(s): return [s**k if k > 0 else Fr(1)]
        def N(s): return [(k*s**(k-1) if k >= 1 else Fr(0)), -(s**k if k > 0 else Fr(1))]
        def Nd(s): return [(k*(k-1)*s**(k-2) if k >= 2 else Fr(0)), -(k*s**(k-1) if k >= 1 else Fr(0))]
        A = [[Fr(0)]*nunk for _ in range(D)]; off = 0
        for (name, d, s, kind), n in zip(blocks, sizes):
            mult = {'u': u, 'N': N, 'Nd': Nd}[kind](Fr(s))
            for i in range(n):
                for j, mj in enumerate(mult):
                    if i+j < D: A[i+j][off+i] -= mj
            off += n
        # rhs: b_i = -(E*u(1))_i = -e_i (u(1) = 1)
        bE = [[Fr(0)]*(deg+1) for _ in range(D)]
        for i in range(deg+1): bE[i][i] = Fr(-1)
        if k < order:
            rows += A; rhsE += bE
        else:
            rows.append(A[0]); rhsE.append(bE[0])
    return rows, rhsE, blocks, sizes

def left_nullspace(A):
    """Exact basis of {y : y^T A = 0} via row reduction of A^T."""
    m, n = len(A), len(A[0])
    At = [[A[i][j] for i in range(m)] for j in range(n)]       # n x m
    # reduce At to RREF, track pivots; null space of At (vectors y in R^m with At y = 0)
    M = [row[:] for row in At]; piv = []; r = 0
    for c in range(m):
        p = next((i for i in range(r, n) if M[i][c] != 0), None)
        if p is None: continue
        M[r], M[p] = M[p], M[r]
        inv = 1/M[r][c]; M[r] = [v*inv for v in M[r]]
        for i in range(n):
            if i != r and M[i][c] != 0:
                f = M[i][c]; M[i] = [vi - f*vr for vi, vr in zip(M[i], M[r])]
        piv.append(c); r += 1
        if r == n: break
    free = [c for c in range(m) if c not in piv]
    basis = []
    for fcol in free:
        y = [Fr(0)]*m; y[fcol] = Fr(1)
        for i, pc in enumerate(piv): y[pc] = -M[i][fcol]
        basis.append(y)
    return basis

if __name__ == '__main__':
    import sys
    deg = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    A, rhsE, blocks, sizes = system_matrix(deg)
    print(f"degree {deg}: {len(A)} equations, {len(A[0])} unknowns")
    NS = left_nullspace(A)
    print(f"left null space dimension: {len(NS)}")
    # consistency conditions: for each y in NS, sum_r y_r * b_r(E) = 0, b_r(E) = sum_j rhsE[r][j] e_j  -> linear in e
    conds = []
    for y in NS:
        coef = [sum(y[r]*rhsE[r][j] for r in range(len(A))) for j in range(deg+1)]
        if any(v != 0 for v in coef): conds.append(coef)
    # row-reduce the conditions (e_0 = 1 fixed)
    print("raw consistency conditions (coefficients on e0..e3):")
    for c in conds: print("  ", [str(v) for v in c])
    # reduce
    M = [c[:] for c in conds]; piv = []; r = 0
    for col in range(1, deg+1):
        p = next((i for i in range(r, len(M)) if M[i][col] != 0), None)
        if p is None: continue
        M[r], M[p] = M[p], M[r]; inv = 1/M[r][col]; M[r] = [v*inv for v in M[r]]
        for i in range(len(M)):
            if i != r and M[i][col] != 0:
                f = M[i][col]; M[i] = [vi - f*vr for vi, vr in zip(M[i], M[r])]
        piv.append(col); r += 1
    M = [row for row in M if any(v != 0 for v in row)]
    print("independent conditions:", len(M), " -> feasible E form an affine subspace of dimension", deg - len(M))
    for row in M: print("   ", ' + '.join(f"({v}) e{j}" for j, v in enumerate(row) if v != 0), "= 0")
    # the lane's E_DEG3: residual of the conditions
    from hem_coefficients import E_LOCKED
    E_ref = {3: E_DEG3, 5: E_LOCKED, 4: [1.0, -0.6, 0.15, -0.02, 0.001]}[deg]
    Ef = [Fr(repr(float(e))) for e in E_ref]
    print("lane E_DEG3 residuals:", [float(sum(v*e for v, e in zip(row, Ef))) for row in M])
    # project: solve for pivot coefficients from the free ones (keep the free ones as rationals rounded to 1e-12)
    free = [j for j in range(1, deg+1) if j not in piv]
    E_exact = [Fr(1)] + [None]*deg
    for j in free: E_exact[j] = Fr(round(float(E_ref[j]), 12)).limit_denominator(10**12)
    for row, pc in zip(M, piv):
        # row: e_pc + sum_{others} row_j e_j = 0 (row normalised with 1 at pc) -> e_pc = -sum others
        E_exact[pc] = -sum(row[j]*E_exact[j] for j in range(deg+1) if j != pc and row[j] != 0)
    print("exact E_deg3 (rational, on the feasible subspace):", [str(e) for e in E_exact])
    print("   as floats:", [float(e) for e in E_exact], "  vs reference:", E_ref)
    num = strict_numerators(E_exact, [(n, d, s, k) for (n, d, s, k) in blocks])
    for k, v in num.items(): print(f"  {k:4s}", [f"{float(c):.12g}" for c in v])
    print("x=0 weights:", [float(num[k][0]) for k in ['EW1', 'EW0', 'EWm', 'EWd']], " expected 29/48, 5/12, -1/48, -1/8")
    # poles of E_exact
    print("poles of exact E_deg3:", np.roots([float(e) for e in E_exact[::-1]]))
    import pickle; pickle.dump({'E': E_exact, 'num': num}, open(f'c14_E{deg}_exact.pkl', 'wb'))
