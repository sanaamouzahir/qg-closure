"""s8_coeffs.py -- the coefficients of the NEW 1-D comparators of Section 8 (spec HERM_partI_section8_spec_20261228, Sec. 1).
Pure: exact rationals (fractions.Fraction), no run, no import of the lab package.

ARK4  = ARK4(3)6L[2]SA, ARK5 = ARK5(4)8L[2]SA: Kennedy & Carpenter, "Additive Runge-Kutta schemes for convection-diffusion-
        reaction equations", Appl. Numer. Math. 44 (2003) 139-181 (NASA/TM-2001-211038). The numbers below are transcribed from
        SUNDIALS ARKODE src/arkode/arkode_butcher_erk.def / arkode_butcher_dirk.def (tables ARKODE_ARK436L2SA_{ERK,DIRK}_6_3_4 and
        ARKODE_ARK548L2SA_{ERK,DIRK}_8_4_5 -- the 2003 tables, NOT the 2019 'ARK548L2SAb'), github LLNL/sundials main at commit
        312fc0f3684f27209ca9dc9249d194436eb41a7a, and checked entry by entry against the independent copy in PETSc
        src/ts/impls/arkimex/arkimex.c (TSARKIMEX4, TSARKIMEX5, both citing kennedy_2003): identical (report: 1D_STAGE0_REPORT.md).
        The order conditions are asserted numerically in test_s8.py (bicoloured rooted trees, all couplings, to order 4 / 5).
SBDFr = semi-implicit BDF of order r (r = 4: Ascher, Ruuth, Wetton, SIAM J. Numer. Anal. 32 (1995) 797-823; r = 5: Seibold,
        Shirokoff, Zhou, J. Comput. Phys. 376 (2019) 295-321, Remark 1 with delta = 1): with z the shift,
            (1/h) sum_j a_j u_{n+1-r+j} = L u_{n+1} + sum_{j<r} b_j N_{n+1-r+j},
        a(z) = r-th order Taylor polynomial of ln(z) z^r about z = 1, c(z) = z^r (implicit part at the new level only),
        b(z) = z^r - (z - 1)^r (the order-r extrapolation of the explicit part).  For r = 4 this is ARW's SBDF4
        (25/12, -4, 3, -4/3, 1/4 | 4, -6, 4, -1), checked in test_s8.py.
ADAMS-PADE (p steps): Auzinger & Lapinska, BIT 52 (2012) 3-20, eq. (3.2)-(3.4), (3.7), Thm 4.1:
            u_{n+1} = R(Z) u_n + h sum_{k=0}^{p-1} gt_k(Z) (nabla^k G)_n,   Z = h A,  G_m = g(t_m, u_m),
        R = P/Q the Pade (mu, nu) approximant of e^z, gt_0 = (R - 1)/z, gt_k = (sum_{j<k} gt_j/(k - j) - 1)/z, i.e. gt_k = P_k/Q
        with P_0 = (P - Q)/z, P_k = (sum_{j<k} P_j/(k - j) - Q)/z (exact polynomial division; Lemma 3.1 / Cor. 3.1).
        Thm 4.1 covers (i) (mu, nu) = (p - 2, p - 1), p >= 3 and (ii) (p - 1, p), p >= 2 -- both subdiagonal; the paper's own
        computations (Sec. 5) use (i). Default here: (i), i.e. Pade(3, 4) for p = 5; (ii) = Pade(4, 5) behind the switch pade='ii'.
        Check: p = 3, Pade(1, 2) gives P_0 = 1 - z/6, P_1 = 1/2 - z/6, P_2 = 5/12 - z/6 (the paper's Example 3.1; test_s8.py)."""
from fractions import Fraction as Fr
from math import comb, factorial

SUNDIALS_COMMIT = '312fc0f3684f27209ca9dc9249d194436eb41a7a'


def _F(s):
    if isinstance(s, Fr): return s
    if '/' in str(s): a, b = str(s).split('/'); return Fr(int(a), int(b))
    return Fr(str(s))


def _table(s, entries):
    A = [[Fr(0)] * s for _ in range(s)]
    for (i, j), v in entries.items(): A[i][j] = _F(v)
    return A


# ------------------------------------------------------------------ ARK4(3)6L[2]SA (SUNDIALS ARKODE_ARK436L2SA_*_6_3_4)
ARK436_AE = _table(6, {
    (1, 0): '1/2',
    (2, 0): '13861/62500', (2, 1): '6889/62500',
    (3, 0): '-116923316275/2393684061468', (3, 1): '-2731218467317/15368042101831', (3, 2): '9408046702089/11113171139209',
    (4, 0): '-451086348788/2902428689909', (4, 1): '-2682348792572/7519795681897', (4, 2): '12662868775082/11960479115383',
    (4, 3): '3355817975965/11060851509271',
    (5, 0): '647845179188/3216320057751', (5, 1): '73281519250/8382639484533', (5, 2): '552539513391/3454668386233',
    (5, 3): '3354512671639/8306763924573', (5, 4): '4040/17871'})
ARK436_AI = _table(6, {
    (1, 0): '1/4', (1, 1): '1/4',
    (2, 0): '8611/62500', (2, 1): '-1743/31250', (2, 2): '1/4',
    (3, 0): '5012029/34652500', (3, 1): '-654441/2922500', (3, 2): '174375/388108', (3, 3): '1/4',
    (4, 0): '15267082809/155376265600', (4, 1): '-71443401/120774400', (4, 2): '730878875/902184768', (4, 3): '2285395/8070912',
    (4, 4): '1/4',
    (5, 0): '82889/524892', (5, 2): '15625/83664', (5, 3): '69875/102672', (5, 4): '-2260/8211', (5, 5): '1/4'})
ARK436_B = [_F(x) for x in ('82889/524892', '0', '15625/83664', '69875/102672', '-2260/8211', '1/4')]
ARK436_BHAT = [_F(x) for x in ('4586570599/29645900160', '0', '178811875/945068544', '814220225/1159782912', '-3700637/11593932',
                               '61727/225920')]
ARK436_C = [_F(x) for x in ('0', '1/2', '83/250', '31/50', '17/20', '1')]

# ------------------------------------------------------------------ ARK5(4)8L[2]SA (SUNDIALS ARKODE_ARK548L2SA_*_8_4_5, the 2003 table)
ARK548_AE = _table(8, {
    (1, 0): '41/100',
    (2, 0): '367902744464/2072280473677', (2, 1): '677623207551/8224143866563',
    (3, 0): '1268023523408/10340822734521', (3, 2): '1029933939417/13636558850479',
    (4, 0): '14463281900351/6315353703477', (4, 2): '66114435211212/5879490589093', (4, 3): '-54053170152839/4284798021562',
    (5, 0): '14090043504691/34967701212078', (5, 2): '15191511035443/11219624916014', (5, 3): '-18461159152457/12425892160975',
    (5, 4): '-281667163811/9011619295870',
    (6, 0): '19230459214898/13134317526959', (6, 2): '21275331358303/2942455364971', (6, 3): '-38145345988419/4862620318723',
    (6, 4): '-1/8', (6, 5): '-1/8',
    (7, 0): '-19977161125411/11928030595625', (7, 2): '-40795976796054/6384907823539', (7, 3): '177454434618887/12078138498510',
    (7, 4): '782672205425/8267701900261', (7, 5): '-69563011059811/9646580694205', (7, 6): '7356628210526/4942186776405'})
ARK548_AI = _table(8, {
    (1, 0): '41/200', (1, 1): '41/200',
    (2, 0): '41/400', (2, 1): '-567603406766/11931857230679', (2, 2): '41/200',
    (3, 0): '683785636431/9252920307686', (3, 2): '-110385047103/1367015193373', (3, 3): '41/200',
    (4, 0): '3016520224154/10081342136671', (4, 2): '30586259806659/12414158314087', (4, 3): '-22760509404356/11113319521817',
    (4, 4): '41/200',
    (5, 0): '218866479029/1489978393911', (5, 2): '638256894668/5436446318841', (5, 3): '-1179710474555/5321154724896',
    (5, 4): '-60928119172/8023461067671', (5, 5): '41/200',
    (6, 0): '1020004230633/5715676835656', (6, 2): '25762820946817/25263940353407', (6, 3): '-2161375909145/9755907335909',
    (6, 4): '-211217309593/5846859502534', (6, 5): '-4269925059573/7827059040749', (6, 6): '41/200',
    (7, 0): '-872700587467/9133579230613', (7, 3): '22348218063261/9555858737531', (7, 4): '-1143369518992/8141816002931',
    (7, 5): '-39379526789629/19018526304540', (7, 6): '32727382324388/42900044865799', (7, 7): '41/200'})
ARK548_B = [_F(x) for x in ('-872700587467/9133579230613', '0', '0', '22348218063261/9555858737531', '-1143369518992/8141816002931',
                            '-39379526789629/19018526304540', '32727382324388/42900044865799', '41/200')]
ARK548_BHAT = [_F(x) for x in ('-975461918565/9796059967033', '0', '0', '78070527104295/32432590147079', '-548382580838/3424219808633',
                               '-33438840321285/15594753105479', '3629800801594/4656183773603', '4035322873751/18575991585200')]
ARK548_C = [_F(x) for x in ('0', '41/100', '2935347310677/11292855782101', '1426016391358/7196633302097', '92/100', '24/100', '3/5', '1')]

ARK_TABLES = {
    'ARK4': dict(name='ARK4(3)6L[2]SA', AE=ARK436_AE, AI=ARK436_AI, b=ARK436_B, bhat=ARK436_BHAT, c=ARK436_C, order=4, order_emb=3,
                 sundials=('ARKODE_ARK436L2SA_ERK_6_3_4', 'ARKODE_ARK436L2SA_DIRK_6_3_4'), petsc='TSARKIMEX4'),
    'ARK5': dict(name='ARK5(4)8L[2]SA', AE=ARK548_AE, AI=ARK548_AI, b=ARK548_B, bhat=ARK548_BHAT, c=ARK548_C, order=5, order_emb=4,
                 sundials=('ARKODE_ARK548L2SA_ERK_8_4_5', 'ARKODE_ARK548L2SA_DIRK_8_4_5'), petsc='TSARKIMEX5'),
}


# ------------------------------------------------------------------ SBDF of order r (SSZ 2019 Remark 1, delta = 1)
def _poly_mul(a, b):
    out = [Fr(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b): out[i + j] += x * y
    return out


def _shift_to_monomial(cw):
    """coefficients in w = z - 1 -> coefficients in z"""
    out = [Fr(0)] * len(cw)
    for k, ck in enumerate(cw):
        for i in range(k + 1): out[i] += ck * comb(k, i) * (-1) ** (k - i)
    return out


def sbdf_coeffs(r):
    """(a, b): a[j] multiplies u_{n+1-r+j} (j = 0..r; a[r] the new level), b[j] multiplies N_{n+1-r+j} (j = 0..r-1)"""
    if not 1 <= r <= 6: raise ValueError(r)
    lnw = [Fr(0)] + [Fr((-1) ** (m + 1), m) for m in range(1, r + 1)]            # ln(1 + w), w = z - 1
    zr = [Fr(comb(r, k)) for k in range(r + 1)]                                    # z^r = (1 + w)^r
    aw = _poly_mul(lnw, zr)[:r + 1]                                                # Taylor polynomial of degree r
    a = _shift_to_monomial(aw)
    bz = [Fr(0)] * (r + 1); bz[r] += 1
    wr = _shift_to_monomial([Fr(0)] * r + [Fr(1)])                                 # (z - 1)^r in z
    b = [bz[i] - wr[i] for i in range(r + 1)]
    assert b[r] == 0
    return a, b[:r]


# ------------------------------------------------------------------ Adams-Pade (Auzinger & Lapinska 2012)
def pade(mu, nu):
    """(P, Q) coefficient lists (ascending) of the Pade (mu, nu) approximant of e^z, P(0) = Q(0) = 1"""
    P = [Fr(factorial(mu + nu - j) * factorial(mu), factorial(mu + nu) * factorial(j) * factorial(mu - j)) for j in range(mu + 1)]
    Q = [Fr(factorial(mu + nu - j) * factorial(nu), factorial(mu + nu) * factorial(j) * factorial(nu - j)) * (-1) ** j for j in range(nu + 1)]
    return P, Q


def _padd(a, b, sa=1, sb=1):
    n = max(len(a), len(b)); a = list(a) + [Fr(0)] * (n - len(a)); b = list(b) + [Fr(0)] * (n - len(b))
    return [sa * x + sb * y for x, y in zip(a, b)]


def _div_z(a):
    if a and a[0] != 0: raise ArithmeticError(f'not divisible by z: constant term {a[0]}')
    return list(a[1:]) or [Fr(0)]


def adams_pade_polys(p, pade_case='i'):
    """(P, Q, [P_0..P_{p-1}], (mu, nu)) of the p-step Adams-Pade method; pade_case 'i' = Pade(p-2, p-1), 'ii' = Pade(p-1, p)"""
    mu, nu = {'i': (p - 2, p - 1), 'ii': (p - 1, p)}[pade_case]
    if mu < 0: raise ValueError('p too small for this case')
    P, Q = pade(mu, nu)
    Pk = [_div_z(_padd(P, Q, 1, -1))]
    for k in range(1, p):
        acc = [Fr(0)]
        for j in range(k): acc = _padd(acc, [x / (k - j) for x in Pk[j]])
        Pk.append(_div_z(_padd(acc, Q, 1, -1)))
    return P, Q, Pk, (mu, nu)


def adams_pade_lagrange(p, pade_case='i'):
    """(P, Q, [N_0..N_{p-1}]): u_{n+1} = (P(Z) u_n + h sum_j N_j(Z) G_{n-j}) / Q(Z), N_j = sum_{k>=j} (-1)^j C(k, j) P_k
    (the backward differences of (3.2) written on the levels)"""
    P, Q, Pk, mn = adams_pade_polys(p, pade_case)
    N = []
    for j in range(p):
        acc = [Fr(0)]
        for k in range(j, p): acc = _padd(acc, [x * ((-1) ** j) * comb(k, j) for x in Pk[k]])
        N.append(acc)
    return P, Q, N, mn
