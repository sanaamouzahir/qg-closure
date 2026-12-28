"""s8_coef.py -- exact coefficients of the NEW Section-8 comparators (spec HERM Part I Section 8, 28 Dec 2026, Stage 0).
Pure python (fractions only), no numpy / jax at import.  Every number is an exact rational; float copies are derived.

SOURCES (primary; every entry checked in test_s8_coef.py):
  SBDF4   Ascher, Ruuth, Wetton, SIAM J. Numer. Anal. 32 (1995) 797-823: BDF4 for the implicit part, 4th-order
          extrapolation of the explicit part:  (25/12 u+ - 4 u_n + 3 u_n-1 - 4/3 u_n-2 + 1/4 u_n-3)/h
                                               = L u+ + 4 N_n - 6 N_n-1 + 4 N_n-2 - N_n-3.
  SBDF5   Seibold, Shirokoff, Zhou (2019) SBDFk family, k = 5: BDF5 + 5th-order extrapolation (binomial weights).
          Both SBDF families are DERIVED here from their definition (Lagrange derivative at t_n+1 over k+1 nodes /
          Lagrange extrapolation from k nodes) and the test asserts the ARW-1995 SBDF4 numbers above.
  ARK5    ARK5(4)8L[2]SA, Kennedy and Carpenter.  Transcribed from the coefficient tables of the paper's NASA report
          version (NASA/TM-2001-211038, Appendix D, p. 49 of the file Kennedy_ApplNumerMath_2003.pdf in
          HERM_HERMES_references.zip), cross-checked entry by entry against SUNDIALS ARKODE ARK548L2SA (ERK_8_4_5 /
          DIRK_8_4_5, file sundials_ark548l2sa.txt here, parsed by the test).
  ADAMS-PADE  Auzinger and Lapinska, BIT 52 (2012) 3-20, eqs. (3.1)-(3.8), Thm. 4.1: p-step method
          Q(Z) u+ = P(Z) u_n + h sum_{k<p} P_k(Z) (nabla^k G)_n,  R = P/Q the Pade(mu, nu) approximant of e^z,
          gamma~_0 = (R - 1)/z, gamma~_k = z^-1 (sum_{j<k} gamma~_j/(k-j) - 1), P_k = Q gamma~_k (3.7).
          Thm. 4.1 allows TWO subdiagonal propagators: (i) Pade(p-2, p-1), (ii) Pade(p-1, p).  The spec names
          "a subdiagonal Pade propagator, Thm. 4.1" without choosing: BOTH are built (VARIANTS); the paper's own
          numerical example (Sect. 5) uses (i).  OPEN ITEM for Sanaa (spec rule 0.4: not run until chosen).
          The test reproduces the paper's Example 3.1 (p = 3, Pade(1,2): P0 = 1 - z/6, P1 = 1/2 - z/6, P2 = 5/12 - z/6).
  ENRIGHT k = 3  W. H. Enright, SIAM J. Numer. Anal. 11 (1974) 321-331, eq. (15) and Table 1:
          y_n+1 = y_n + h sum_{r=0}^{3} beta_r y'_n+1-r + h^2 gamma_0 y''_n+1, order k + 2 = 5,
          gamma_0 = -19/180, beta = (307/540, 19/40, -1/20, 7/1080).  The test re-derives them from the order
          conditions (the k + 2 unknowns are fixed uniquely) and asserts Table 1."""
from fractions import Fraction as Fr
from math import comb, factorial


# ------------------------------------------------------------------------------------------------ polynomials (low -> high)
def padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else Fr(0)) + (b[i] if i < len(b) else Fr(0)) for i in range(n)]


def pscale(a, s):
    return [x * s for x in a]


def pdivz(a):
    """a(z) / z, exact: a(0) must be 0"""
    if a and a[0] != 0:
        raise ArithmeticError("polynomial not divisible by z: a(0) = %s" % a[0])
    return list(a[1:]) or [Fr(0)]


def peval(a, z):
    s = 0
    for c in reversed(a):
        s = s * z + c
    return s


def trim(a):
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a


# ------------------------------------------------------------------------------------------------ SBDF
def lagrange_weights(nodes, x, deriv=0):
    """exact weights w_j with p(x) or p'(x) = sum_j w_j y_j for the interpolant through (nodes_j, y_j)"""
    nodes = [Fr(v) for v in nodes]
    x = Fr(x)
    out = []
    for j, xj in enumerate(nodes):
        others = [xm for m, xm in enumerate(nodes) if m != j]
        den = Fr(1)
        for xm in others:
            den *= (xj - xm)
        if deriv == 0:
            num = Fr(1)
            for xm in others:
                num *= (x - xm)
        else:                                            # d/dx prod (x - xm)
            num = Fr(0)
            for i in range(len(others)):
                t = Fr(1)
                for m, xm in enumerate(others):
                    if m != i:
                        t *= (x - xm)
                num += t
        out.append(num / den)
    return out


def sbdf(k):
    """SBDF-k on the unit grid: alpha[0..k] with sum_j alpha_j u_{n+1-j} = h (L u_{n+1} + sum_{j=1..k} beta_j N_{n+1-j}).
    alpha = BDF-k (derivative of the interpolant through t_{n+1}, ..., t_{n+1-k} at t_{n+1}); beta = extrapolation of N
    from t_n, ..., t_{n+1-k} to t_{n+1}."""
    alpha = lagrange_weights([1 - j for j in range(k + 1)], 1, deriv=1)
    beta = lagrange_weights([1 - j for j in range(1, k + 1)], 1, deriv=0)
    return alpha, [Fr(0)] + beta


SBDF4_ARW = ([Fr(25, 12), Fr(-4), Fr(3), Fr(-4, 3), Fr(1, 4)], [Fr(0), Fr(4), Fr(-6), Fr(4), Fr(-1)])

# ------------------------------------------------------------------------------------------------ ARK5(4)8L[2]SA
ARK5_GAMMA = Fr(41, 200)
ARK5_C = [Fr(0), Fr(41, 100), Fr(2935347310677, 11292855782101), Fr(1426016391358, 7196633302097), Fr(92, 100),
          Fr(24, 100), Fr(3, 5), Fr(1)]
ARK5_B = [Fr(-872700587467, 9133579230613), Fr(0), Fr(0), Fr(22348218063261, 9555858737531),
          Fr(-1143369518992, 8141816002931), Fr(-39379526789629, 19018526304540), Fr(32727382324388, 42900044865799),
          Fr(41, 200)]
ARK5_BHAT = [Fr(-975461918565, 9796059967033), Fr(0), Fr(0), Fr(78070527104295, 32432590147079),
             Fr(-548382580838, 3424219808633), Fr(-33438840321285, 15594753105479), Fr(3629800801594, 4656183773603),
             Fr(4035322873751, 18575991585200)]
_Z = Fr(0)
ARK5_AE = [
    [_Z] * 8,
    [Fr(41, 100)] + [_Z] * 7,
    [Fr(367902744464, 2072280473677), Fr(677623207551, 8224143866563)] + [_Z] * 6,
    [Fr(1268023523408, 10340822734521), _Z, Fr(1029933939417, 13636558850479)] + [_Z] * 5,
    [Fr(14463281900351, 6315353703477), _Z, Fr(66114435211212, 5879490589093), Fr(-54053170152839, 4284798021562)]
    + [_Z] * 4,
    [Fr(14090043504691, 34967701212078), _Z, Fr(15191511035443, 11219624916014), Fr(-18461159152457, 12425892160975),
     Fr(-281667163811, 9011619295870)] + [_Z] * 3,
    [Fr(19230459214898, 13134317526959), _Z, Fr(21275331358303, 2942455364971), Fr(-38145345988419, 4862620318723),
     Fr(-1, 8), Fr(-1, 8)] + [_Z] * 2,
    [Fr(-19977161125411, 11928030595625), _Z, Fr(-40795976796054, 6384907823539), Fr(177454434618887, 12078138498510),
     Fr(782672205425, 8267701900261), Fr(-69563011059811, 9646580694205), Fr(7356628210526, 4942186776405), _Z]]
_G = ARK5_GAMMA
ARK5_AI = [
    [_Z] * 8,
    [Fr(41, 200), _G] + [_Z] * 6,
    [Fr(41, 400), Fr(-567603406766, 11931857230679), _G] + [_Z] * 5,
    [Fr(683785636431, 9252920307686), _Z, Fr(-110385047103, 1367015193373), _G] + [_Z] * 4,
    [Fr(3016520224154, 10081342136671), _Z, Fr(30586259806659, 12414158314087), Fr(-22760509404356, 11113319521817),
     _G] + [_Z] * 3,
    [Fr(218866479029, 1489978393911), _Z, Fr(638256894668, 5436446318841), Fr(-1179710474555, 5321154724896),
     Fr(-60928119172, 8023461067671), _G] + [_Z] * 2,
    [Fr(1020004230633, 5715676835656), _Z, Fr(25762820946817, 25263940353407), Fr(-2161375909145, 9755907335909),
     Fr(-211217309593, 5846859502534), Fr(-4269925059573, 7827059040749), _G, _Z],
    list(ARK5_B)]


# ------------------------------------------------------------------------------------------------ Adams-Pade
def pade(mu, nu):
    """Pade(mu, nu) approximant of e^z: (P, Q) with P(0) = Q(0) = 1 (deg P = mu, deg Q = nu)"""
    n = mu + nu
    P = [Fr(factorial(n - j) * factorial(mu), factorial(n) * factorial(j) * factorial(mu - j)) for j in range(mu + 1)]
    Q = [Fr(factorial(n - j) * factorial(nu), factorial(n) * factorial(j) * factorial(nu - j)) * (-1) ** j
         for j in range(nu + 1)]
    return P, Q


def adams_pade(p, mu, nu):
    """(P, Q, [P_0 .. P_(p-1)]) of the p-step Adams-Pade method (3.7)-(3.8) with R = Pade(mu, nu).  P_k = Q gamma~_k, by the
    recursion (3.3)-(3.4) in polynomial form: P_0 = (P - Q)/z, P_k = (sum_{j<k} P_j / (k - j) - Q)/z (exact divisions)"""
    P, Q = pade(mu, nu)
    Pk = [trim(pdivz(padd(P, pscale(Q, -1))))]
    for k in range(1, p):
        acc = pscale(Q, -1)
        for j in range(k):
            acc = padd(acc, pscale(Pk[j], Fr(1, k - j)))
        Pk.append(trim(pdivz(acc)))
    return P, Q, Pk


AP_VARIANTS = {"i": lambda p: (p - 2, p - 1), "ii": lambda p: (p - 1, p)}     # Thm. 4.1 (i), (ii)
ADAMS_GAMMA = [Fr(1), Fr(1, 2), Fr(5, 12), Fr(3, 8), Fr(251, 720), Fr(95, 288)]  # gamma_k(0): Adams-Bashforth (nabla form)


# ------------------------------------------------------------------------------------------------ Enright
ENRIGHT3_TABLE1 = dict(gamma0=Fr(-19, 180), beta=[Fr(307, 540), Fr(19, 40), Fr(-1, 20), Fr(7, 1080)])


def enright_derive(k):
    """solve the order conditions of y_n+1 - y_n = h sum_{r=0}^{k} beta_r y'_{n+1-r} + h^2 g0 y''_{n+1} exactly:
    for y = t^m (m = 1 .. k + 2) on the unit grid with t_{n+1} = 0, t_{n+1-r} = -r -> (g0, beta)"""
    n = k + 2
    rows, rhs = [], []
    for m in range(1, n + 1):
        row = [Fr(m * (-r) ** (m - 1)) for r in range(k + 1)]       # y'(-r) = m (-r)^(m-1)  (0^0 = 1)
        g = Fr(2) if m == 2 else Fr(0)                               # y''(0) = m (m-1) 0^(m-2)
        rows.append(row + [g])
        rhs.append(-Fr(-1) ** m)                                     # y(0) - y(-1)
    A = [r[:] + [b] for r, b in zip(rows, rhs)]
    for c in range(n):                                    # Gauss-Jordan, exact
        piv = next(i for i in range(c, n) if A[i][c] != 0)
        A[c], A[piv] = A[piv], A[c]
        pv = A[c][c]
        A[c] = [x / pv for x in A[c]]
        for i in range(n):
            if i != c and A[i][c] != 0:
                fct = A[i][c]
                A[i] = [x - fct * y for x, y in zip(A[i], A[c])]
    sol = [A[i][n] for i in range(n)]
    return dict(gamma0=sol[k + 1], beta=sol[:k + 1])


def to_float(x):
    if isinstance(x, list):
        return [to_float(v) for v in x]
    return float(x)
