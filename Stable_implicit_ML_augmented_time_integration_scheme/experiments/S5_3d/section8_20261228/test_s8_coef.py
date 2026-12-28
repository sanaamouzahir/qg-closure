"""test_s8_coef.py -- the coefficients of s8_coef.py against their primary sources and their order conditions, in EXACT
rational arithmetic (fractions), plus the float objects the integrators use.  Pure python + numpy, seconds.
    python -B test_s8_coef.py
(1) ARK5(4)8L[2]SA: every A^E, A^I, b, bhat, c entry == SUNDIALS ARK548L2SA (sundials_ark548l2sa.txt, parsed here);
    ESDIRK structure (a_11 = 0, diagonal 41/200, stiffly accurate, ERK strictly lower, c_E = c_I = row sums);
    EVERY additive order condition up to order 5 (all bicoloured rooted trees with <= 5 nodes, b shared), bhat up to
    order 4; the residuals are printed (K and C's coefficients are rational approximations of algebraic numbers:
    residual <= 1e-12 is the pass band).  Non-vacuous: one perturbed entry must break an order-5 condition.
(2) SBDF4 == Ascher-Ruuth-Wetton 1995 numbers; SBDF4 / SBDF5 consistency (BDF exact on degree-k polynomials, extrapolation
    exact on degree k-1).
(3) Enright k = 3: re-derived from the order conditions == Table 1 (gamma0 -19/180, beta 307/540 19/40 -1/20 7/1080);
    k = 1 == the Liniger-Willoughby a = b = 1/3 formula (Table 1, row 1).
(4) Adams-Pade: Example 3.1 of the paper (p = 3, Pade(1,2): P0 = 1 - z/6, P1 = 1/2 - z/6, P2 = 5/12 - z/6); for p = 5 both
    Thm 4.1 variants: P_k(0) = the Adams-Bashforth weights gamma_k(0), R - e^z = O(z^(mu+nu+1)), deg P_k = nu - 1, and the
    float pole / residue sets reproduce R(0) = 1 and gamma_k(0) to <= 1e-14."""
import os
import re
import sys
from fractions import Fraction as Fr
from itertools import product
from math import factorial

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s8_coef as K  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print("%-4s %s %s" % ("OK" if cond else "FAIL", name, info), flush=True)
    if not cond:
        FAILS.append(name)


# ------------------------------------------------------------------------------------------------ (1) ARK5
def parse_sundials(path):
    txt = open(path).read()
    out = {}
    for blk in re.split(r"ARK_BUTCHER_TABLE\(", txt)[1:]:
        name = blk.split(",")[0].strip()
        A = [[Fr(0)] * 8 for _ in range(8)]
        b, d, c = [Fr(0)] * 8, [Fr(0)] * 8, [Fr(0)] * 8
        num = r"SUN_RCONST\((-?[0-9.]+)\)(?:/SUN_RCONST\(([0-9.]+)\))?;"     # p/q or a plain p

        def val(p, q):
            return Fr(int(float(p))) / Fr(int(float(q)) if q else 1)
        for i, j, p, q in re.findall(r"B->A\[(\d)\]\[(\d)\] = " + num, blk):
            A[int(i)][int(j)] = val(p, q)
        for key, arr in (("b", b), ("d", d), ("c", c)):
            for i, p, q in re.findall(r"B->%s\[(\d)\] = " % key + num, blk):
                arr[int(i)] = val(p, q)
        out[name] = dict(A=A, b=b, d=d, c=c)
    return out


def trees(n):
    """rooted trees with n nodes as sorted tuples of child subtrees (canonical)"""
    if n == 1:
        return [()]
    res = set()

    def parts(rem, maxt):                       # multisets of subtrees with total size rem, non-increasing order
        if rem == 0:
            yield ()
            return
        for k in range(rem, 0, -1):
            for t in trees(k):
                key = (k, t)
                if maxt is not None and key > maxt:
                    continue
                for rest in parts(rem - k, key):
                    yield (t,) + rest
    for p in parts(n - 1, None):
        res.add(tuple(sorted(p)))
    return sorted(res)


def size(t):
    return 1 + sum(size(c) for c in t)


def gamma(t):
    g = size(t)
    for c in t:
        g *= gamma(c)
    return g


def colourings(t):
    """t with every NON-root node coloured E or I: nested tuples of (colour, subtree)"""
    if not t:
        return [()]
    opts = []
    for c in t:
        sub = colourings(c)
        opts.append([(col, s) for col in ("E", "I") for s in sub])
    return [tuple(x) for x in product(*opts)]


def g_vec(ct, A, s):
    """the stage vector of a coloured node: prod over children (A^col g_child)"""
    v = [Fr(1)] * s
    for col, sub in ct:
        gc = g_vec(sub, A, s)
        M = A[col]
        w = [sum(M[i][j] * gc[j] for j in range(s)) for i in range(s)]
        v = [x * y for x, y in zip(v, w)]
    return v


def ark_residuals(b, A, order):
    s = len(b)
    out = []
    for n in range(1, order + 1):
        for t in trees(n):
            for ct in colourings(t):
                gv = g_vec(ct, A, s)
                out.append((n, abs(sum(bi * gi for bi, gi in zip(b, gv)) - Fr(1, gamma(t)))))
    return out


def test_ark5():
    S = parse_sundials(os.path.join(HERE, "sundials_ark548l2sa.txt"))
    E, I = S["ARKODE_ARK548L2SA_ERK_8_4_5"], S["ARKODE_ARK548L2SA_DIRK_8_4_5"]
    diff = []
    for i in range(8):
        for j in range(8):
            diff.append(("AE", i, j, K.ARK5_AE[i][j] == E["A"][i][j]))
            diff.append(("AI", i, j, K.ARK5_AI[i][j] == I["A"][i][j]))
        for nm, mine, su in (("b", K.ARK5_B, E["b"]), ("bI", K.ARK5_B, I["b"]), ("bhat", K.ARK5_BHAT, E["d"]),
                             ("bhatI", K.ARK5_BHAT, I["d"]), ("cE", K.ARK5_C, E["c"]), ("cI", K.ARK5_C, I["c"])):
            diff.append((nm, i, -1, mine[i] == su[i]))
    bad = [d for d in diff if not d[3]]
    check("(1) ARK5: all %d entries == SUNDIALS ARK548L2SA (ERK_8_4_5, DIRK_8_4_5)" % len(diff), not bad, str(bad[:5]))
    AE, AI, c = K.ARK5_AE, K.ARK5_AI, K.ARK5_C
    check("(1) ARK5 ESDIRK: a11 = 0, diagonal 41/200, last row = b; ERK strictly lower",
          AI[0][0] == 0 and all(AI[i][i] == Fr(41, 200) for i in range(1, 8)) and AI[7] == K.ARK5_B and
          all(AE[i][j] == 0 for i in range(8) for j in range(i, 8)))
    rs = max(max(abs(sum(AE[i]) - c[i]), abs(sum(AI[i]) - c[i])) for i in range(8))
    check("(1) ARK5 row sums: c_E = c_I = c (max %.3g)" % float(rs), rs < Fr(1, 10 ** 12))
    A = {"E": AE, "I": AI}
    r5 = ark_residuals(K.ARK5_B, A, 5)
    worst = {n: max(float(r) for m, r in r5 if m == n) for n in range(1, 6)}
    check("(1) ARK5 b: all %d bicoloured order conditions up to 5 (worst per order %s)" % (
        len(r5), {k: "%.2g" % v for k, v in worst.items()}), max(worst.values()) <= 1e-12)
    r4 = ark_residuals(K.ARK5_BHAT, A, 4)
    w4 = max(float(r) for _, r in r4)
    r5h = max(float(r) for n, r in ark_residuals(K.ARK5_BHAT, A, 5) if n == 5)
    check("(1) ARK5 bhat: order conditions up to 4 (worst %.2g); NOT order 5 (worst order-5 residual %.2g)" % (w4, r5h),
          w4 <= 1e-12 and r5h > 1e-6)
    AEp = [row[:] for row in AE]
    AEp[4][3] += Fr(1, 10 ** 6)
    rp = max(float(r) for n, r in ark_residuals(K.ARK5_B, {"E": AEp, "I": AI}, 5) if n >= 3)
    check("(1) non-vacuous: a^E_54 + 1e-6 breaks a condition (worst %.2g)" % rp, rp > 1e-8)
    return len(r5), worst


# ------------------------------------------------------------------------------------------------ (2) SBDF
def test_sbdf():
    a, b = K.sbdf(4)
    check("(2) SBDF4 == ARW 1995 (25/12, -4, 3, -4/3, 1/4 ; 4, -6, 4, -1)", (a, b) == K.SBDF4_ARW)
    for k in (4, 5):
        a, b = K.sbdf(k)
        okb = all(sum(a[j] * Fr(1 - j) ** m for j in range(k + 1)) == (m * Fr(1) ** (m - 1) if m else 0)
                  for m in range(k + 1))
        oke = all(sum(b[j] * Fr(1 - j) ** m for j in range(1, k + 1)) == 1 for m in range(k))
        check("(2) SBDF%d: BDF exact on degree <= %d, extrapolation exact on degree <= %d; alpha %s beta %s" % (
            k, k, k - 1, [str(x) for x in a], [str(x) for x in b[1:]]), okb and oke)


# ------------------------------------------------------------------------------------------------ (3) Enright
def test_enright():
    d3 = K.enright_derive(3)
    check("(3) Enright k=3 derived == Table 1: gamma0 %s beta %s" % (d3["gamma0"], [str(x) for x in d3["beta"]]),
          d3 == K.ENRIGHT3_TABLE1)
    d1 = K.enright_derive(1)
    check("(3) Enright k=1 == Table 1 row 1 (Liniger-Willoughby a = b = 1/3): gamma0 -1/6, beta 2/3, 1/3",
          d1 == dict(gamma0=Fr(-1, 6), beta=[Fr(2, 3), Fr(1, 3)]))
    b, g = d3["beta"], d3["gamma0"]
    check("(3) Enright k=3 Newton factor 1 - b0 z - g0 z^2 has complex roots (b0^2 + 4 g0 = %.4f < 0)" %
          float(b[0] ** 2 + 4 * g), b[0] ** 2 + 4 * g < 0)


# ------------------------------------------------------------------------------------------------ (4) Adams-Pade
def test_adams_pade():
    P, Q, Pk = K.adams_pade(3, 1, 2)
    check("(4) Example 3.1 (p=3, Pade(1,2)): P0 = 1 - z/6, P1 = 1/2 - z/6, P2 = 5/12 - z/6",
          Pk == [[1, Fr(-1, 6)], [Fr(1, 2), Fr(-1, 6)], [Fr(5, 12), Fr(-1, 6)]] and P == [1, Fr(1, 3)] and
          Q == [1, Fr(-2, 3), Fr(1, 6)])
    import numpy as np
    import s8_methods as SM
    for v in ("i", "ii"):
        mu, nu = K.AP_VARIANTS[v](5)
        P, Q, Pk = K.adams_pade(5, mu, nu)
        # R - e^z = O(z^(mu+nu+1)): P - Q e^z has zero Taylor coefficients up to z^(mu+nu)
        ez = [Fr(1, factorial(j)) for j in range(mu + nu + 2)]
        QE = [sum(Q[i] * ez[j - i] for i in range(len(Q)) if 0 <= j - i) for j in range(mu + nu + 2)]
        okP = all((P[j] if j < len(P) else 0) - QE[j] == 0 for j in range(mu + nu + 1)) and \
            (P[mu + nu + 1] if mu + nu + 1 < len(P) else 0) - QE[mu + nu + 1] != 0
        g0 = [x[0] for x in Pk]
        check("(4) Adams-Pade p=5 variant %s = Pade(%d,%d): R - e^z = O(z^%d) exactly; P_k(0) = AB weights %s; "
              "deg P_k = %s" % (v, mu, nu, mu + nu + 1, [str(x) for x in g0], [len(x) - 1 for x in Pk]),
              okP and g0 == K.ADAMS_GAMMA[:5] and all(len(x) - 1 == nu - 1 for x in Pk))

        class _P:
            pass
        s = SM.AdamsPade(_P(), 5, v)
        cons = s.consistency
        check("(4) variant %s float poles (%s): |sum a - 1| = %.2g, max |sum b_k - gamma_k| = %.2g; poles %s" % (
            v, s.pole_precision, cons["R0"], max(cons["gamma"]),
            ["%s%s" % (("pair " if p["pair"] else "real "), np.round(1 / np.asarray(p["g"]), 4)) for p in s.poles]),
            cons["R0"] <= 1e-14 and max(cons["gamma"]) <= 1e-14)


if __name__ == "__main__":
    test_ark5()
    test_sbdf()
    test_enright()
    test_adams_pade()
    print("FAILS: %s" % FAILS if FAILS else "all OK")
    sys.exit(1 if FAILS else 0)
