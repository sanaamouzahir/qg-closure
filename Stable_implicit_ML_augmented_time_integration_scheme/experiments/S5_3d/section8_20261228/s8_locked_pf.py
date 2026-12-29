"""s8_locked_pf.py -- SPEC_3_rev2 2.5 (HERM_partI_cheaper_20261229): the partial fractions of every rational weight of the
HERM(r,p) members over the zeros of E, to 30 digits (mpmath), for the members on the LOCKED linear part (L_lock, L_frozen),
where E^-1 can only be applied by shifted solves (I - g h L) y = b (GMRES + multigrid, s8_linear.LS8).  Also the Part I
predictor (2.2, rule set RL) of every member in exact rational arithmetic.  ADDITIVE: a new module, pure python + mpmath
(no numpy / jax), read by s8_locked.py only.

THE VECTOR FORM OF ONE STEP.  X = h L.  Member (s8_cheap_coef):  E u = P u_n + h sum_j EW_j N_j + h sum_j EWd_j D_j,
N_j = f_j - (X / h) u_j, D_j = h N'_j = h Jf_j - X f_j (Jf = J(u) f(u) + f_t, the locked finite difference).  Expanding,
every term is a polynomial of X times ONE stored vector, with a fixed power of h:
    atom (u, j):  h^0,  num = [P if j = 0] - X sum_(terms on N_j) Q
    atom (f, j):  h^1,  num = sum_(terms on N_j) Q - X sum_(terms on D_j) Q
    atom (J, j):  h^2,  num = sum_(terms on D_j) Q
so u_(n+1) = sum_atoms h^p (num / E)(X) atom.  deg num <= deg E for every member (checked), so
    num / E = c0 + sum_k c_k / (1 - g_k X),   g_k = 1 / rho_k, rho_k the zeros of E,
c0 = lead(num) / lead(E) when deg num = deg E (else 0), c_k = -A_k / rho_k, A_k = (num - c0 E)(rho_k) / E'(rho_k).
A complex-conjugate pair (rho, conj rho) of a real rational acts on real data as 2 Re[c (I - g h L)^-1 b]: ONE complex
shifted solve per pair, and the solve is shared by every atom: per action ONE right-hand side per pole
b_k = sum_atoms h^p c_(k, atom) atom.  Pade (2,3) HERM(3,1): 1 real + 1 pair; Pade (3,4) HERM(3,3): 2 pairs; Pade (4,5)
HERM(4,4), HERM(7,1): 1 real + 2 pairs (checked against the spec 2.5 counts).  No L application is needed (the f-form).
Contexts: 'pass' (new level = the iterate: atoms (u|f|J, 1)), 'pred_RL' (new-level N, D replaced by the Part I predictor
combination of the stored N, D), 'pred_3L' (SPEC.md 2.3 three-level predictor), 'est' (h E^-1 chi eta, SPEC.md 2.2),
'einv' (E^-1 alone: the A4 check).

CHECKS (check_all): on X = -0.1, -1, -10, -100 the float (complex128) partial-fraction form reproduces E^-1, E^-1 P, every
E^-1 EW_j, every E^-1 EWd_j, E^-1 chi, and every atom rational of every context (against the exact value in mpmath at 40
digits) to 1e-13 relative to the summed size of its terms (ok); the plain relative error |pf - exact| / |exact| is
recorded too (literal_ok): it can only fail where the terms cancel (at X = -100 1 / E is ~1e-6 while each term is ~1e-2,
and at a zero of a rational) -- a property of ANY float partial-fraction form, the locked rhem3 one included; the zeros satisfy |E(rho)| / sum |E_i rho^i| <= 1e-28; Re g_k > 0 (the shifted operators
I - g h L of a dissipative L are invertible); the solve counts per action are the spec's.  Part I predictor: for HERM(3,1)
the coefficients equal the locked rhem3 PRED3_N / PRED3_ND exactly (spec 2.2 check)."""
import json
import os
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import s8_cheap_coef as CF  # noqa: E402

DPS = 40                                   # working precision (digits); the records keep 30
DIGITS = 30
X_SAMPLES = (-0.1, -1.0, -10.0, -100.0)
REL_BAR = 1e-13
SPEC_SOLVES = {"HERM31": (1, 1), "HERM33": (0, 2), "HERM44": (1, 2), "HERM71": (1, 2), "HERM62": (1, 2)}   # (real, complex) per action
MEMBERS = ("HERM31", "HERM33", "HERM44", "HERM71", "HERM62")   # HERM62: SPEC_4
CONTEXTS = ("pass", "pred_RL", "pred_3L", "est", "einv")
HPOW = {"u": 0, "f": 1, "J": 2}


def _mp():
    import mpmath
    mpmath.mp.dps = DPS
    return mpmath


def herm62_spec4():
    """HERM(6,2), SPEC_4.md 2 (typed VERBATIM; used only while s8_cheap_coef has no HERM62 -- the cheaper-branch agent adds
    it there; when it does, check_member asserts the two are identical)"""
    _p = CF._poly
    return dict(name="HERM(6,2)", r=6, p=2, order=9, pade=(4, 5), P=list(CF.P45), E=list(CF.E45),
                EW={1: _p(F(2398441, 6048000), F(-3258869, 27216000), F(514091, 27216000), F(-5, 3024), F(1, 15120)),
                    0: _p(F(9852103, 18144000), F(1898083, 27216000), F(643, 75600), F(1, 3024)),
                    -1: _p(F(2309, 30240), F(-869, 120960), F(1, 2016)),
                    -2: _p(F(-2231, 108864), F(2, 945), F(-1, 6804)),
                    -3: _p(F(4001, 725760), F(-643, 1088640), F(1, 24192)),
                    -4: _p(F(-6241, 6048000), F(341, 3024000), F(-1, 126000)),
                    -5: _p(F(1279, 13608000), F(-283, 27216000), F(1, 1360800))},
                EWd={1: _p(F(-6031, 129600), F(2311, 226800), F(-181, 151200), F(1, 15120)),
                     0: _p(F(8563, 43200), F(-2669, 453600), F(17, 15120))},
                chi=_p(F(1579, 140), F(-829, 630), F(2, 21)),
                eta_N={1: F(-79, 28800), 0: F(-77, 7200), -1: F(11, 1152), -2: F(1, 216), -3: F(-1, 1152),
                       -4: F(1, 7200), -5: F(-1, 86400)},
                eta_D={1: F(1, 1440), 0: F(1, 120), -1: F(1, 96)}, source="SPEC_4 2 (s8_locked_pf copy)")


def member(name):
    if name == "HERM62" and "HERM62" not in CF.MEMBERS:
        return herm62_spec4()
    return CF.MEMBERS[name]()


def herm62_exact_checks():
    """SPEC_4 3 (exact): value weights sum to 1; integrates s^k, k = 0..8; eta annihilates s^k, k = 0..8, gives 1 on s^9;
    the copy here equals s8_cheap_coef's when that one exists"""
    m = member("HERM62")
    q = m["r"] + m["p"]
    out = dict(ok=True, why=[])
    if sum(Q[0] for Q in m["EW"].values()) != 1:
        out["ok"] = False
        out["why"].append("value weights do not sum to 1")
    for k in range(q + 1):
        g = (lambda j, k=k: F(j) ** k if k else F(1))
        dg = (lambda j, k=k: F(k) * F(j) ** (k - 1) if k >= 2 else (F(1) if k == 1 else F(0)))
        if CF.apply_rule(m, g, dg) != F(1, k + 1):
            out["ok"] = False
            out["why"].append("integration of s^%d wrong" % k)
    for k in range(q + 2):
        g = (lambda j, k=k: F(j) ** k if k else F(1))
        dg = (lambda j, k=k: F(k) * F(j) ** (k - 1) if k >= 2 else (F(1) if k == 1 else F(0)))
        v = sum(c * g(j) for j, c in m["eta_N"].items()) + sum(c * dg(j) for j, c in m["eta_D"].items())
        if v != (1 if k == q + 1 else 0):
            out["ok"] = False
            out["why"].append("eta on s^%d = %s" % (k, v))
    if "HERM62" in CF.MEMBERS:
        c = CF.MEMBERS["HERM62"]()
        same = all(c[k] == m[k] for k in ("P", "E", "EW", "EWd", "chi", "eta_N", "eta_D"))
        out["equals_s8_cheap_coef"] = same
        if not same:
            out["ok"] = False
            out["why"].append("s8_cheap_coef HERM62 differs from SPEC_4 as typed here")
    else:
        out["equals_s8_cheap_coef"] = None
    return out


# ------------------------------------------------------------------------------------------------ exact polynomials
def padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else F(0)) + (b[i] if i < len(b) else F(0)) for i in range(n)]


def pscale(a, c):
    return [c * x for x in a]


def pshift(a):
    """X * a"""
    return [F(0)] + list(a)


def ptrim(a):
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a


# ------------------------------------------------------------------------------------------------ Part I predictor (RL)
def _solve_exact(A, b):
    """Gauss-Jordan in Fractions: A x = b"""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        M[c] = [x / piv for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]


def partI_predictor(r):
    """spec 2.2 rule set RL: the polynomial p(s) of degree <= r through N_j = p(j), j = 0, -1, ..., 1 - r, and
    D_0 = p'(0) (s in units of dt, so p' = dt N').  N^P = p(1), dtN'^P = p'(1).  Returns ({('N', j): a, ('D', 0): a},
    {...}) in exact rationals: N^P = sum a ..., D^P = sum b ..."""
    r = int(r)
    rows = []                                              # data functionals on the monomial coefficients a_0 .. a_r
    keys = []
    for j in range(0, -r, -1):
        rows.append([F(j) ** i if not (i == 0 and j == 0) else F(1) for i in range(r + 1)])
        keys.append(("N", j))
    rows.append([F(0) if i == 0 else F(i) * (F(0) ** (i - 1) if i > 1 else F(1)) for i in range(r + 1)])
    keys.append(("D", 0))
    n = r + 1
    # N^P = sum_i a_i = e^T a with a = V^-1 data -> coefficients on the data = (V^-T e)
    VT = [[rows[k][i] for k in range(n)] for i in range(n)]
    cN = _solve_exact(VT, [F(1)] * n)                      # p(1)
    cD = _solve_exact(VT, [F(i) for i in range(n)])        # p'(1) = sum i a_i
    return dict(zip(keys, cN)), dict(zip(keys, cD))


def locked_pred3():
    """rhem3's PRED3_N / PRED3_ND (rhem3_Q23.json, exact): order (N_(n-2), N_(n-1), N_n, h Nd_n)"""
    d = json.load(open(CF.WFILE))["coefficients"]
    order = [("N", -2), ("N", -1), ("N", 0), ("D", 0)]
    return (dict(zip(order, [F(x) for x in d["PRED3_N"]])), dict(zip(order, [F(x) for x in d["PRED3_ND"]])))


def three_level_predictor():
    """SPEC.md 2.3 (rule sets R1, R2): values and derivatives at n, n-1, n-2"""
    out = []
    for P in (CF.PRED_N, CF.PRED_D):
        c = {("N", j): v for j, v in P["N"].items()}
        c.update({("D", j): v for j, v in P["D"].items()})
        out.append(c)
    return tuple(out)


# ------------------------------------------------------------------------------------------------ the atoms of a context
def expand(terms, Pu0=None):
    """terms: [(Q, combo)] meaning h Q(X) [sum_(kind, j) a combo_(kind, j) data_(kind, j)] with data N_j or D_j;
    Pu0: P (the P(X) u_n term) or None.  Returns {(atom kind, j): exact numerator over E}"""
    out = {}

    def add(key, poly):
        out[key] = padd(out.get(key, [F(0)]), poly)
    if Pu0 is not None:
        add(("u", 0), list(Pu0))
    for Q, combo in terms:
        for (kind, j), a in combo.items():
            if a == 0:
                continue
            if kind == "N":                                # h Q a (f_j - (X / h) u_j)
                add(("f", j), pscale(Q, a))
                add(("u", j), pscale(pshift(Q), -a))
            elif kind == "D":                              # h Q a (h Jf_j - X f_j)
                add(("J", j), pscale(Q, a))
                add(("f", j), pscale(pshift(Q), -a))
            else:
                raise ValueError(kind)
    return {k: ptrim(v) for k, v in out.items()}


def context_atoms(name, ctx):
    """exact numerators of the context ctx of member name"""
    m = member(name)
    if ctx == "einv":
        return {("v", 0): [F(1)]}
    if ctx == "est":
        combo = {("N", j): c for j, c in m["eta_N"].items()}
        combo.update({("D", j): c for j, c in m["eta_D"].items()})
        return expand([(m["chi"], combo)])
    if ctx == "pass":
        newN, newD = {("N", 1): F(1)}, {("D", 1): F(1)}
    elif ctx == "pred_RL":
        newN, newD = partI_predictor(m["r"])
    elif ctx == "pred_3L":
        newN, newD = three_level_predictor()
    else:
        raise ValueError(ctx)
    terms = []
    for j, Q in m["EW"].items():
        terms.append((Q, newN if j == 1 else {("N", j): F(1)}))
    for j, Q in m["EWd"].items():
        terms.append((Q, newD if j == 1 else {("D", j): F(1)}))
    return expand(terms, Pu0=m["P"])


# ------------------------------------------------------------------------------------------------ zeros, residues
def poles(E):
    """zeros of E (increasing-power Fractions) to DPS digits (mpmath.polyroots + Newton polish): [{kind 'r'|'c', rho, g}]
    with ONE entry per conjugate pair (the upper one), real first, then by |rho|"""
    mp = _mp()
    Em = [mp.mpf(c.numerator) / c.denominator for c in E]
    rts = mp.polyroots(list(reversed(Em)), maxsteps=800, extraprec=800)
    dE = [i * Em[i] for i in range(1, len(Em))]
    out = []
    for r in rts:
        r = mp.mpc(r)
        for _ in range(8):
            r = r - mp.polyval(list(reversed(Em)), r) / mp.polyval(list(reversed(dE)), r)
        if abs(r.imag) <= mp.mpf(10) ** (-DPS + 8) * abs(r):
            out.append(dict(kind="r", rho=mp.mpc(r.real, 0)))
        elif r.imag > 0:
            out.append(dict(kind="c", rho=r))
    out.sort(key=lambda d: (d["kind"] != "r", float(abs(d["rho"]))))
    for d in out:
        d["g"] = 1 / d["rho"]
    return out


def pf(num, E, pl):
    """num / E = c0 + sum_k c_k / (1 - g_k X) (+ conjugates): c0 exact (Fraction), c_k (mpmath) per entry of pl"""
    mp = _mp()
    n = len(E) - 1
    num = ptrim(num)
    if len(num) - 1 > n:
        raise ValueError("deg num %d > deg E %d" % (len(num) - 1, n))
    c0 = num[n] / E[n] if len(num) == n + 1 else F(0)
    rem = padd(num, pscale(E, -c0))
    remm = [mp.mpf(c.numerator) / c.denominator for c in rem]
    Em = [mp.mpf(c.numerator) / c.denominator for c in E]
    dE = [i * Em[i] for i in range(1, len(Em))]
    cs = []
    for d in pl:
        rho = d["rho"]
        A = mp.polyval(list(reversed(remm)), rho) / mp.polyval(list(reversed(dE)), rho)
        cs.append(-A / rho)
    return c0, cs


def mp_eval(num, E, X):
    mp = _mp()
    nm = sum((mp.mpf(c.numerator) / c.denominator) * mp.mpf(X) ** i for i, c in enumerate(num))
    ed = sum((mp.mpf(c.numerator) / c.denominator) * mp.mpf(X) ** i for i, c in enumerate(E))
    return nm / ed


def float_eval(c0, cs, pl, X):
    """the float (complex128) partial-fraction form at a real scalar X"""
    v = complex(float(c0))
    for c, d in zip(cs, pl):
        t = complex(c) / (1.0 - complex(d["g"]) * X)
        v += t if d["kind"] == "r" else 2.0 * t.real
    return v.real


def s30(x):
    mp = _mp()
    return mp.nstr(x, DIGITS)


# ------------------------------------------------------------------------------------------------ tables (runtime)
class Table:
    """float tables of one (member, context): poles [(kind, g complex)], atoms {key: (hpow, c0 float, [c_k complex])}"""

    def __init__(self, name, ctx):
        m = member(name)
        self.name, self.ctx, self.E = name, ctx, m["E"]
        pl = poles(m["E"])
        self.pl = pl
        self.poles = [(d["kind"], complex(d["g"])) for d in pl]
        self.atoms = {}
        for key, num in context_atoms(name, ctx).items():
            c0, cs = pf(num, m["E"], pl)
            hp = HPOW.get(key[0], 0)
            self.atoms[key] = (hp, float(c0), [complex(c) for c in cs])

    def n_solves(self):
        return (sum(1 for k, _ in self.poles if k == "r"), sum(1 for k, _ in self.poles if k == "c"))


_TABLES = {}


def table(name, ctx):
    k = (name, ctx)
    if k not in _TABLES:
        _TABLES[k] = Table(name, ctx)
    return _TABLES[k]


# ------------------------------------------------------------------------------------------------ checks
def check_member(name):
    """every check of the module docstring for one member -> record (ok, worst relative error, zeros to 30 digits)"""
    mp = _mp()
    m = member(name)
    E = m["E"]
    pl = poles(E)
    rec = dict(member=name, pade=m["pade"], deg_E=len(E) - 1, poles=[], checks=[], ok=True, why=[])
    Em = [mp.mpf(c.numerator) / c.denominator for c in E]
    for d in pl:
        rho = d["rho"]
        res = abs(mp.polyval(list(reversed(Em)), rho)) / sum(abs(c) * abs(rho) ** i for i, c in enumerate(Em))
        rec["poles"].append(dict(kind=d["kind"], rho_re=s30(rho.real), rho_im=s30(rho.imag), g_re=s30(d["g"].real),
                                 g_im=s30(d["g"].imag), rel_residual_E=float(res)))
        if res > 1e-28:
            rec["ok"] = False
            rec["why"].append("zero not converged: %s" % res)
        if not float(d["g"].real) > 0.0:
            rec["ok"] = False
            rec["why"].append("Re g <= 0: %s" % d["g"])
    nr = sum(1 for d in pl if d["kind"] == "r")
    nc = sum(1 for d in pl if d["kind"] == "c")
    rec["solves_per_action"] = dict(real=nr, complex=nc)
    if (nr, nc) != SPEC_SOLVES[name]:
        rec["ok"] = False
        rec["why"].append("solves per action (%d, %d) != spec %s" % (nr, nc, SPEC_SOLVES[name]))
    rats = [("E^-1", [F(1)]), ("E^-1 P", m["P"]), ("E^-1 chi", m["chi"])]
    rats += [("E^-1 EW_%d" % j, Q) for j, Q in m["EW"].items()]
    rats += [("E^-1 EWd_%d" % j, Q) for j, Q in m["EWd"].items()]
    for ctx in CONTEXTS:
        if ctx == "einv":
            continue
        for key, num in sorted(context_atoms(name, ctx).items(), key=lambda kv: (kv[0][0], -kv[0][1])):
            rats.append(("%s atom %s_%d" % (ctx, key[0], key[1]), num))
    worst, worst_lit, lit_fail = 0.0, 0.0, []
    for lab, num in rats:
        c0, cs = pf(num, E, pl)
        row = dict(rational=lab, deg_num=len(ptrim(num)) - 1, c0=str(c0),
                   residues=[dict(re=s30(c.real), im=s30(c.imag)) for c in cs], X=[])
        for X in X_SAMPLES:
            ex = float(mp_eval(num, E, X))
            fl = float_eval(c0, cs, pl, X)
            S = term_scale(c0, cs, pl, X)
            rel = abs(fl - ex) / S                         # relative to the size of the terms the float form adds
            lit = abs(fl - ex) / abs(ex) if ex != 0.0 else float("inf")      # relative to the exact value itself
            row["X"].append(dict(X=X, exact=ex, pf=fl, rel_scale=rel, rel=lit, term_scale=S))
            worst = max(worst, rel)
            worst_lit = max(worst_lit, lit)
            if not rel <= REL_BAR:
                rec["ok"] = False
                rec["why"].append("%s at X = %g: rel (term scale) %.3g > %g" % (lab, X, rel, REL_BAR))
            if not lit <= REL_BAR:
                lit_fail.append(dict(rational=lab, X=X, rel=lit, exact=ex, term_scale=S, cancellation=S / max(abs(ex), 1e-300)))
        rec["checks"].append(row)
    rec["worst_rel"] = worst
    rec["worst_rel_literal"] = worst_lit
    rec["literal_fail"] = lit_fail
    rec["literal_ok"] = not lit_fail
    rec["n_rationals"] = len(rats)
    return rec


def term_scale(c0, cs, pl, X):
    """|c0| + sum over poles of |each term| (a pair counted twice): the magnitude of what the float form sums"""
    return abs(float(c0)) + sum(abs(complex(c) / (1.0 - complex(d["g"]) * X)) * (1.0 if d["kind"] == "r" else 2.0)
                                for c, d in zip(cs, pl))


def check_predictor():
    """spec 2.2: RL predictor coefficients exact; HERM(3,1) = the locked PRED3_N / PRED3_ND"""
    out = dict(ok=True, why=[], members={})
    lN, lD = locked_pred3()
    for name in MEMBERS:
        m = member(name)
        cN, cD = partI_predictor(m["r"])
        vals = [v for (k, _j), v in cN.items() if k == "N"]
        ok_sum = sum(vals) == 1 and sum(v for (k, _j), v in cD.items() if k == "N") == 0
        out["members"][name] = dict(r=m["r"], NP={"%s%d" % k: str(v) for k, v in cN.items()},
                                    DP={"%s%d" % k: str(v) for k, v in cD.items()}, sums_ok=ok_sum)
        if not ok_sum:
            out["ok"] = False
            out["why"].append("%s: value sums wrong" % name)
        # exactness on polynomials of degree <= r: data of s^k, k = 0 .. r
        for k in range(m["r"] + 1):
            val = lambda j: F(j) ** k if not (k == 0) else F(1)                     # noqa: E731
            der = lambda j: F(k) * (F(j) ** (k - 1) if k > 1 else F(1)) if k >= 1 else F(0)   # noqa: E731
            NP = sum(a * (val(j) if kind == "N" else der(j)) for (kind, j), a in cN.items())
            DP = sum(a * (val(j) if kind == "N" else der(j)) for (kind, j), a in cD.items())
            if NP != 1 or DP != k:
                out["ok"] = False
                out["why"].append("%s: not exact on s^%d (%s, %s)" % (name, k, NP, DP))
    c31N, c31D = partI_predictor(3)
    same = all(c31N.get(k, 0) == v for k, v in lN.items()) and all(c31D.get(k, 0) == v for k, v in lD.items()) and \
        set(c31N) == set(lN) and set(c31D) == set(lD)
    out["herm31_equals_locked"] = same
    out["locked_PRED3_N"] = {"%s%d" % k: str(v) for k, v in lN.items()}
    out["locked_PRED3_ND"] = {"%s%d" % k: str(v) for k, v in lD.items()}
    if not same:
        out["ok"] = False
        out["why"].append("HERM(3,1) Part I predictor != locked PRED3")
    return out


def check_all():
    recs = [check_member(n) for n in MEMBERS]
    pr = check_predictor()
    h62 = herm62_exact_checks()
    pr["herm62_exact"] = h62
    ok = all(r["ok"] for r in recs) and pr["ok"] and h62["ok"]
    return dict(ok=ok, bar=REL_BAR, X=list(X_SAMPLES), digits=DIGITS, members=recs, predictor=pr,
                worst_rel=max(r["worst_rel"] for r in recs), literal_ok=all(r["literal_ok"] for r in recs),
                measure=("ok: |pf - exact| <= 1e-13 x (the summed magnitude of the pf terms) at every X; literal_ok: "
                         "|pf - exact| <= 1e-13 |exact| (fails only where the terms cancel: X = -100, or a zero of "
                         "the rational; the locked HERM(3,1) E^-1 itself gives 1.65e-13 at X = -100)"))


if __name__ == "__main__":
    res = check_all()
    if len(sys.argv) > 1:
        os.makedirs(os.path.dirname(os.path.abspath(sys.argv[1])), exist_ok=True)
        with open(sys.argv[1], "w") as fh:
            json.dump(res, fh, indent=1)
    for r in res["members"]:
        print("%s: ok %s, %d rationals, worst rel (term scale) %.3g, literal: %d cells above 1e-13 (worst %.3g), "
              "solves/action %s, zeros %s" % (
            r["member"], r["ok"], r["n_rationals"], r["worst_rel"], len(r["literal_fail"]), r["worst_rel_literal"],
            r["solves_per_action"],
            ["%s %s %si" % (p["kind"], p["rho_re"][:14], p["rho_im"][:14]) for p in r["poles"]]))
        for w in r["why"][:5]:
            print("   ", w)
    print("predictor: ok %s, HERM(3,1) == locked %s %s" % (res["predictor"]["ok"], res["predictor"]["herm31_equals_locked"],
                                                         res["predictor"]["why"]))
    print("ALL OK" if res["ok"] else "FAILED")
    sys.exit(0 if res["ok"] else 1)
