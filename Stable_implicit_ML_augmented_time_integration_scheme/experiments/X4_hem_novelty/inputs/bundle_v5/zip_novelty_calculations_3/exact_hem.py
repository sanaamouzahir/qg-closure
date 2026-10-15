#!/usr/bin/env python3
"""
exact_hem.py — exact (rational) numerators of the two-step rHEM member and small exact-polynomial tools.
Polynomials in x: lists of Fractions in ascending powers.
"""
from fractions import Fraction as Fr
import numpy as np
from hem_coefficients import E_LOCKED, E_DEG3, DEG_PATTERNS
E_DEG3_RATIONAL = [Fr(1), Fr(-11, 16), Fr(5, 24), Fr(-1, 32)]   # e = -1/32 on the feasible line (exact; the float copy in hem_coefficients is not binary-exact)

def to_fr(E):
    return [Fr(repr(float(e))) if not isinstance(e, Fr) else e for e in E]

def padd(a, b):
    n = max(len(a), len(b)); out = [Fr(0)]*n
    for i, v in enumerate(a): out[i] += v
    for i, v in enumerate(b): out[i] += v
    while len(out) > 1 and out[-1] == 0: out.pop()
    return out

def pscale(a, c): return [c*v for v in a]
def pneg(a): return [-v for v in a]
def psub(a, b): return padd(a, pneg(b))

def pmul(a, b):
    out = [Fr(0)]*(len(a)+len(b)-1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i+j] += ai*bj
    while len(out) > 1 and out[-1] == 0: out.pop()
    return out

def pev(a, x):
    r = Fr(0) if isinstance(x, Fr) else 0.0
    for v in reversed(a): r = r*x + (v if isinstance(x, Fr) else float(v))
    return r

def pder(a):
    return [i*a[i] for i in range(1, len(a))] or [Fr(0)]

def pstr(a, nd=12):
    return ' + '.join(f"({float(v):.{nd}g})x^{i}" for i, v in enumerate(a) if v != 0)

def solve_exact(A, b):
    """Gaussian elimination on an overdetermined but consistent system with Fraction entries. Returns x."""
    m, n = len(A), len(A[0])
    M = [row[:] + [bi] for row, bi in zip(A, b)]
    piv_cols = []
    r = 0
    for c in range(n):
        p = None
        for i in range(r, m):
            if M[i][c] != 0: p = i; break
        if p is None: continue
        M[r], M[p] = M[p], M[r]
        inv = 1/M[r][c]
        M[r] = [v*inv for v in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [vi - f*vr for vi, vr in zip(M[i], M[r])]
        piv_cols.append(c); r += 1
        if r == m: break
    # consistency
    for i in range(r, m):
        assert M[i][n] == 0, "inconsistent system"
    assert len(piv_cols) == n, f"rank {len(piv_cols)} < {n}"
    x = [Fr(0)]*n
    for i, c in enumerate(piv_cols): x[c] = M[i][n]
    return x

def strict_numerators(E, blocks, order=4, extra_order_at_zero=True):
    """Exact version of hem_coefficients._solve_strict."""
    E = to_fr(E)
    sizes = [d+1 for _, d, _, _ in blocks]
    nunk = sum(sizes)
    D = len(E) + 2
    rows, rhs = [], []
    kmax = order + 1 if extra_order_at_zero else order
    for k in range(kmax):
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
        b = [Fr(0)]*D
        for i, v in enumerate(pmul(E, u(Fr(1)))): b[i] = -v
        if k < order:
            rows += A; rhs += b
        else:
            rows.append(A[0]); rhs.append(b[0])
    sol = solve_exact(rows, rhs)
    out, off = {}, 0
    for (name, d, s, kind), n in zip(blocks, sizes):
        out[name] = sol[off:off+n]; off += n
    return out

def two_step_exact(E=E_LOCKED, omega=1):
    dP, d1, d0, dm, dd = DEG_PATTERNS[len(E)-1]
    blocks = [('P', dP, 0, 'u'), ('EW1', d1, 1, 'N'), ('EW0', d0, 0, 'N'), ('EWm', dm, -Fr(omega), 'N'), ('EWd', dd, 1, 'Nd')]
    return strict_numerators(E, blocks)

if __name__ == '__main__':
    # NOTE: E_DEG3 (the lane's 16-digit floats) lies on the feasible line only to ~4e-15, so the EXACT system is
    # inconsistent for it; use a rational point of the line (E_DEG3_RATIONAL above, as Fractions; 5/24 is not a binary float).
    try:
        two_step_exact(E_DEG3)
    except AssertionError:
        print("E_DEG3 (float): exact strict-accuracy system inconsistent (off the feasible line by ~4e-15) -> use E_DEG3_RATIONAL")
    for name, E in [('deg5', E_LOCKED), ('deg3 (e = -1/32)', E_DEG3_RATIONAL)]:
        num = two_step_exact(E)
        Ef = to_fr(E)
        print(name)
        for k, v in num.items():
            print(f"  {k:4s}", [f"{float(c):.12g}" for c in v])
        # identities: exactness on constants: E - P + x(EW1+EW0+EWm) = 0
        S = padd(padd(num['EW1'], num['EW0']), num['EWm'])
        id0 = padd(psub(Ef, num['P']), pmul([Fr(0), Fr(1)], S))
        print("  identity u=1 residual:", id0)
        # exactness on t: E - S + x(EW1 - EWm + EWd) = 0
        id1 = padd(psub(Ef, S), pmul([Fr(0), Fr(1)], padd(psub(num['EW1'], num['EWm']), num['EWd'])))
        print("  identity u=t residual:", id1)
