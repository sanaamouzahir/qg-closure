"""C3: strict accuracy construction. Given E (degree 5), find all numerator sets
   P (deg dP), EW1 (deg d1), EW0 (deg d0), EWm (deg dm), EWd (deg dd)
such that the step   E u1 - EW1 N1 - EWd Nd1 = P u0 + EW0 N0 + EWm Nm1   (h=1, t_n=0, scalar lam=x)
is exact for u = t^k, k=0..3, identically in x.  N = u' - x u,  Nd = u'' - x u'.
Reports the dimension of the solution space (uniqueness) and regenerates exact-to-double numerators."""
import numpy as np
from common import *

def build_system(E, degs):
    dP, d1, d0, dm, dd = degs
    nP, n1, n0, nm, nd = dP + 1, d1 + 1, d0 + 1, dm + 1, dd + 1
    nunk = nP + n1 + n0 + nm + nd
    rows, rhs = [], []
    maxdeg = len(E) - 1 + 1  # E*(k - x) has degree deg(E)+1 at most; we allow up to deg 7 safety
    for k in range(4):
        # polynomial-in-x coefficient vectors of u, N, Nd at s = 1, 0, -1
        def u(s): return [s ** k if k > 0 else 1.0]
        def N(s):  # k s^{k-1} - x s^k  -> [a0, a1]
            v = k * s ** (k - 1) if k >= 1 else 0.0
            return [v, -(s ** k if k > 0 else 1.0)]
        def Nd(s):
            v = k * (k - 1) * s ** (k - 2) if k >= 2 else 0.0
            w = k * s ** (k - 1) if k >= 1 else 0.0
            return [v, -w]
        # identity: E*u(1) - W1*N(1) - Wd*Nd(1) - P*u(0) - W0*N(0) - Wm*N(-1) = 0, all polynomials in x
        D = 8
        def place(block_start, nblock, mult):  # contribution of unknown block times polynomial mult, as matrix rows
            M = np.zeros((D, nunk))
            for i in range(nblock):
                for j, mj in enumerate(mult):
                    if i + j < D:
                        M[i + j, block_start + i] += mj
            return M
        A = np.zeros((D, nunk))
        off = 0
        A -= place(off, nP, u(0)); off += nP
        A -= place(off, n1, N(1)); off += n1
        A -= place(off, n0, N(0)); off += n0
        A -= place(off, nm, N(-1)); off += nm
        A -= place(off, nd, Nd(1)); off += nd
        b = np.zeros(D)
        Eu = pmul(E, u(1))
        for i, v in enumerate(Eu): b[i] = -v
        rows.append(A); rhs.append(b)
    return np.vstack(rows), np.concatenate(rhs), (nP, n1, n0, nm, nd)


def solve_numerators(E, degs=(4, 4, 3, 2, 3)):
    A, b, sizes = build_system(E, degs)
    sol, res, rank, sv = np.linalg.lstsq(A, b, rcond=None)
    resid = np.linalg.norm(A @ sol - b)
    nunk = A.shape[1]
    out = {}
    off = 0
    for nm, n in zip(['P', 'W1', 'W0', 'Wm', 'Wd'], sizes):
        out[nm] = list(sol[off:off + n]); off += n
    return out, rank, nunk, resid, sv


if __name__ == '__main__':
    print("Documented degree pattern (P4, W1 4, W0 3, Wm 2, Wd 3):")
    out, rank, nunk, resid, sv = solve_numerators(E_C)
    print(f"  unknowns {nunk}, rank {rank}, consistency residual {resid:.2e}, smallest singular value {sv[-1]:.2e}")
    print("  -> unique" if rank == nunk else f"  -> {nunk - rank}-parameter family")
    for nm, doc in [('P', P_C), ('W1', W1_C), ('W0', W0_C), ('Wm', WM_C), ('Wd', WD_C)]:
        print(f"  {nm:3s} regenerated: {['%.7g' % v for v in out[nm]]}")
        print(f"      documented : {['%.7g' % v for v in doc]}   max|diff| = {max(abs(a - b) for a, b in zip(out[nm], doc)):.1e}")
    np.save('numerators_exact.npy', out, allow_pickle=True)

    print("\nAll numerators allowed degree 5 (no stiff-decay restriction):")
    out5, rank5, nunk5, resid5, sv5 = solve_numerators(E_C, (5, 5, 5, 5, 5))
    print(f"  unknowns {nunk5}, rank {rank5}, residual {resid5:.2e} -> family dimension {nunk5 - rank5}")

    print("\nDegree pattern with P of degree 5 (P/E -> const, not L-stable-like):")
    outP5, rankP5, nunkP5, residP5, _ = solve_numerators(E_C, (5, 4, 3, 2, 3))
    print(f"  unknowns {nunkP5}, rank {rankP5}, residual {residP5:.2e} -> family dimension {nunkP5 - rankP5}")

    print("\nOne degree lower everywhere (P3, W1 3, W0 2, Wm 1, Wd 2): is strict accuracy still attainable?")
    outL, rankL, nunkL, residL, _ = solve_numerators(E_C, (3, 3, 2, 1, 2))
    print(f"  unknowns {nunkL}, rank {rankL}, residual {residL:.2e}  (nonzero residual = no solution)")

    # Taylor match of regenerated P/E to e^x
    P = out['P']
    x = np.array([1e-3, 1e-2, 1e-1])
    print("\nP/E - e^x at small x (regenerated):", ['%.2e' % v for v in (pev(P, x) / pev(E_C, x) - np.exp(x))])


def solve_numerators_full(E, degs=(4, 4, 3, 2, 3)):
    """Strict accuracy on cubics for every x  +  exactness on t^4 at x = 0 (order 4 at x=0)."""
    A, b, sizes = build_system(E, degs)
    nP, n1, n0, nm, nd = sizes
    nunk = A.shape[1]
    # k=4 identity, x^0 coefficient: E(0)*1 - W1(0)*N4(1) - Wd(0)*Nd4(1) - P(0)*0 - W0(0)*N4(0) - Wm(0)*N4(-1) = 0
    # with k=4: N(s) = 4 s^3 (x^0 part), Nd(s) = 12 s^2 (x^0 part)
    row = np.zeros(nunk); off = 0
    off += nP                      # P*u(0)=0 for k=4
    row[off] += -4.0; off += n1    # -W1(0)*4
    row[off] += -0.0; off += n0    # -W0(0)*0
    row[off] += -(-4.0); off += nm # -Wm(0)*(4*(-1)^3) = +4 Wm(0)
    row[off] += -12.0; off += nd   # -Wd(0)*12
    rhs = np.array([-E[0] * 1.0])
    A2 = np.vstack([A, row]); b2 = np.concatenate([b, rhs])
    sol, res, rank, sv = np.linalg.lstsq(A2, b2, rcond=None)
    out = {}; off = 0
    for nm_, n in zip(['P', 'W1', 'W0', 'Wm', 'Wd'], sizes):
        out[nm_] = list(sol[off:off + n]); off += n
    return out, rank, nunk, np.linalg.norm(A2 @ sol - b2)


if __name__ == '__main__':
    print("\n=== Strict accuracy + order 4 at x=0 ===")
    outF, rankF, nunkF, residF = solve_numerators_full(E_C)
    print(f"  unknowns {nunkF}, rank {rankF}, residual {residF:.2e} -> {'unique' if rankF == nunkF else 'not unique'}")
    for nm, doc in [('P', P_C), ('W1', W1_C), ('W0', W0_C), ('Wm', WM_C), ('Wd', WD_C)]:
        print(f"  {nm:3s} {['%.8g' % v for v in outF[nm]]}   max|diff vs documented| = {max(abs(a - b) for a, b in zip(outF[nm], doc)):.1e}")
    np.save('numerators_exact.npy', outF, allow_pickle=True)
    x = np.array([1e-2, 1e-1, 1.0])
    print("  P/E - e^x:", ['%.2e' % v for v in (pev(outF['P'], x) / pev(E_C, x) - np.exp(x))])
