"""s8_cheap_coef.py -- exact rational coefficients of the HERM(r,p) members of SPEC HERM_partI_cheaper_20261229 (sections
2.1 - 2.3) and the T2 checks in exact rational arithmetic (fractions.Fraction; pure python, no numpy / jax).  ADDITIVE: a
new module; nothing imports it except the new s8_cheap*.py files.

Notation: X = dt L_ref.  A member is the step equation
    E(X) u_{n+1} = P(X) u_n + dt sum_j EW_j(X) N_{n+j} + dt sum_j EWd_j(X) (dt N'_{n+j}),
j = 1 (the new level), 0, -1, ...; polynomials are lists of coefficients in increasing powers of X.
HERM(3,1) is read from the LOCKED rhem3 weights file (integrators/weights/rhem3_Q23.json, sha256-checked by rhem3 itself; here
re-read as text so no jax is needed): E, P, EW1, EW0, EWm1, EWm2, EWd (derivative at n+1), EWom = chi = 3/10, ALPHA3 = eta.
HERM(3,3), HERM(4,4), HERM(7,1): typed from the spec (2.1, 2.2) VERBATIM.

T2 (spec 2.1 / 2.2 / 2.3), all exact:
  (a) value weights at X = 0 sum to 1;
  (b) at X = 0 the formula integrates s^k over [0, 1] exactly for k = 0 .. r+p (data at s = 1, 0, -1, ...; derivative of
      s^k is k s^(k-1));
  (c) eta annihilates s^k, k = 0 .. r+p, and gives 1 on s^(r+p+1);
  (d) HERM(3,1): eta from the same linear conditions = ALPHA3 of the lock; chi = 3/10 = EWom of the lock;
  (e) predictor 2.3: value coefficients of N^P sum to 1, of dtN'^P sum to 0, both exact for degree <= 5;
  (f) record-only, beyond the spec: P/E is a Pade approximant of e^X (E e^X - P = O(X^(deg P + deg E + 1))) and the
      X-dependent order conditions E(X) I_k(X) - sum EW_j(X) j^k - sum EWd_j(X) k j^(k-1) = O(X^(q - k)), q = the order,
      I_k(X) = int_0^1 e^(X(1-s)) s^k ds, for k = 0 .. q-1 (exact truncated series).  Also the leading error
      polynomial R_(r+p+1)(X) (series) beside the spec's chi, as a record (the spec's chi convention is not derivable
      here; see REPORT)."""
import json
import os
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
WFILE = os.path.join(SI, "integrators", "weights", "rhem3_Q23.json")


def _fr(s):
    return F(s)


def _poly(*cs):
    return [F(c) if not isinstance(c, F) else c for c in cs]


# ------------------------------------------------------------------------------------------------ the members
def herm31():
    d = json.load(open(WFILE))["coefficients"]
    c = {k: [F(x) for x in v] for k, v in d.items()}
    a = c["ALPHA3"]                       # (N_{n-2}, N_{n-1}, N_n, h Nd_n, N_{n+1}, h Nd_{n+1})
    return dict(name="HERM(3,1)", r=3, p=1, order=5, pade=(2, 3), P=c["P"], E=c["E"],
                EW={1: c["EW1"], 0: c["EW0"], -1: c["EWm1"], -2: c["EWm2"]}, EWd={1: c["EWd"]},
                chi=c["EWom"], eta_N={1: a[4], 0: a[2], -1: a[1], -2: a[0]}, eta_D={1: a[5], 0: a[3]},
                source="rhem3_Q23.json (locked)")


def herm33():
    return dict(name="HERM(3,3)", r=3, p=3, order=7, pade=(3, 4),
                P=_poly(1, F(3, 7), F(1, 14), F(1, 210)),
                E=_poly(1, F(-4, 7), F(1, 7), F(-2, 105), F(1, 840)),
                EW={1: _poly(F(6043, 15120), F(-1913, 15120), F(2, 105), F(-1, 840)),
                    0: _poly(F(18, 35), F(9, 140), F(1, 210)),
                    -1: _poly(F(47, 560), F(-1, 112)),
                    -2: _poly(F(2, 945), F(-1, 3780))},
                EWd={1: _poly(F(-241, 5040), F(1, 90), F(-1, 840)),
                     0: _poly(F(43, 210), F(-1, 105)),
                     -1: _poly(F(53, 1680), F(-1, 280))},
                chi=_poly(F(4, 21), F(-1, 35)),
                eta_N={1: F(-11, 108), 0: F(-1, 4), -1: F(1, 4), -2: F(11, 108)},
                eta_D={1: F(1, 36), 0: F(1, 4), -1: F(1, 4), -2: F(1, 36)}, source="SPEC 2.1 / 2.2")


P45 = _poly(1, F(4, 9), F(1, 12), F(1, 126), F(1, 3024))
E45 = _poly(1, F(-5, 9), F(5, 36), F(-5, 252), F(5, 3024), F(-1, 15120))


def herm44():
    return dict(name="HERM(4,4)", r=4, p=4, order=9, pade=(4, 5), P=list(P45), E=list(E45),
                EW={1: _poly(F(398869, 1088640), F(-3617, 31104), F(451, 24192), F(-5, 3024), F(1, 15120)),
                    0: _poly(F(5321, 12960), F(3307, 38880), F(1, 135), F(1, 3024)),
                    -1: _poly(F(103, 630), F(-19, 1120), F(1, 840)),
                    -2: _poly(F(15971, 272160), F(-1973, 272160), F(1, 1890)),
                    -3: _poly(F(313, 362880), F(-121, 1088640), F(1, 120960))},
                EWd={1: _poly(F(-221, 5670), F(47, 5040), F(-103, 90720), F(1, 15120)),
                     0: _poly(F(1273, 4320), F(-11, 648), F(29, 15120)),
                     -1: _poly(F(1433, 10080), F(-167, 10080), F(1, 840)),
                     -2: _poly(F(1741, 90720), F(-109, 45360), F(1, 5670))},
                chi=_poly(F(373, 210), F(-11, 45), F(2, 105)),
                eta_N={1: F(-25, 3456), 0: F(-5, 108), -1: F(0), -2: F(5, 108), -3: F(25, 3456)},
                eta_D={1: F(1, 576), 0: F(1, 36), -1: F(1, 16), -2: F(1, 36), -3: F(1, 576)}, source="SPEC 2.1 / 2.2")


def herm71():
    return dict(name="HERM(7,1)", r=7, p=1, order=9, pade=(4, 5), P=list(P45), E=list(E45),
                EW={1: _poly(F(1758023, 3528000), F(-81856051, 666792000), F(25960049, 1333584000), F(-5, 3024),
                             F(1, 15120)),
                    0: _poly(F(1147051, 1814400), F(13043, 194400), F(109, 12096), F(1, 3024)),
                    -1: _poly(F(-133643, 604800), F(331, 201600), F(-1, 840)),
                    -2: _poly(F(157513, 1088640), F(-1517, 544320), F(43, 54432)),
                    -3: _poly(F(-2797, 36288), F(1013, 544320), F(-31, 72576)),
                    -4: _poly(F(86791, 3024000), F(-97, 126000), F(9, 56000)),
                    -5: _poly(F(-35453, 5443200), F(337, 1814400), F(-1, 27216)),
                    -6: _poly(F(8563, 12700800), F(-2669, 133358400), F(17, 4445280))},
                EWd={1: _poly(F(-33953, 453600), F(35023, 3175200), F(-479, 352800), F(1, 15120))},
                chi=_poly(F(32339, 210), F(-583, 105), F(19, 21)),
                eta_N={1: F(-503, 705600), 0: F(-1, 1600), -1: F(1, 480), -2: F(-1, 864), -3: F(1, 1728),
                       -4: F(-1, 4800), -5: F(1, 21600), -6: F(-1, 211680)},
                eta_D={1: F(1, 5040), 0: F(1, 720)}, source="SPEC 2.1 / 2.2")


def herm62():
    """SPEC_4 section 2 (typed as given there)"""
    return dict(name="HERM(6,2)", r=6, p=2, order=9, pade=(4, 5), P=list(P45), E=list(E45),
                EW={1: _poly(F(2398441, 6048000), F(-3258869, 27216000), F(514091, 27216000), F(-5, 3024), F(1, 15120)),
                    0: _poly(F(9852103, 18144000), F(1898083, 27216000), F(643, 75600), F(1, 3024)),
                    -1: _poly(F(2309, 30240), F(-869, 120960), F(1, 2016)),
                    -2: _poly(F(-2231, 108864), F(2, 945), F(-1, 6804)),
                    -3: _poly(F(4001, 725760), F(-643, 1088640), F(1, 24192)),
                    -4: _poly(F(-6241, 6048000), F(341, 3024000), F(-1, 126000)),
                    -5: _poly(F(1279, 13608000), F(-283, 27216000), F(1, 1360800))},
                EWd={1: _poly(F(-6031, 129600), F(2311, 226800), F(-181, 151200), F(1, 15120)),
                     0: _poly(F(8563, 43200), F(-2669, 453600), F(17, 15120))},
                chi=_poly(F(1579, 140), F(-829, 630), F(2, 21)),
                eta_N={1: F(-79, 28800), 0: F(-77, 7200), -1: F(11, 1152), -2: F(1, 216), -3: F(-1, 1152),
                       -4: F(1, 7200), -5: F(-1, 86400)},
                eta_D={1: F(1, 1440), 0: F(1, 120), -1: F(1, 96)}, source="SPEC_4 2")


MEMBERS = {"HERM31": herm31, "HERM33": herm33, "HERM44": herm44, "HERM71": herm71, "HERM62": herm62}

# predictor 2.3 (data at s = 0, -1, -2; N^P at s = 1, dtN'^P = dt N'(1))
PRED_N = {"N": {0: F(-18), -1: F(9), -2: F(10)}, "D": {0: F(9), -1: F(18), -2: F(3)}}
PRED_D = {"N": {0: F(-57), -1: F(24), -2: F(33)}, "D": {0: F(24), -1: F(57), -2: F(10)}}


def pred_part1(r):
    """SPEC_3_rev2 2.2 rule set RL: Part I, Section 7.1 predictor of HERM(r, p): the polynomial P of degree <= r through the
    values N at s = 1-r, ..., 0 and the derivative dt N' at s = 0 (r + 1 conditions, exact rationals); N^P = P(1),
    dt N'^P = P'(1).  Returns {"N": {"N": {j: c}, "D": {0: c}}, "D": {...}} in the PRED_N / PRED_D layout."""
    nodes = list(range(1 - r, 1))
    n = r + 1
    A = [[F(s) ** k for k in range(n)] for s in nodes] + [[F(k) * F(0) ** (k - 1) if k >= 1 else F(0) for k in range(n)]]
    A[-1] = [F(1) if k == 1 else F(0) for k in range(n)]                # d/ds s^k at 0
    inv = _inv_exact(A)                                                 # coefficients a = inv @ data
    ev = [F(1)] * n                                                     # s^k at 1
    dv = [F(k) for k in range(n)]                                       # k s^(k-1) at 1
    cN = [sum(ev[k] * inv[k][i] for k in range(n)) for i in range(n)]
    cD = [sum(dv[k] * inv[k][i] for k in range(n)) for i in range(n)]
    return {"N": {"N": {j: cN[i] for i, j in enumerate(nodes)}, "D": {0: cN[-1]}},
            "D": {"N": {j: cD[i] for i, j in enumerate(nodes)}, "D": {0: cD[-1]}}}


def _inv_exact(A):
    n = len(A)
    M = [list(row) + [F(int(i == j)) for j in range(n)] for i, row in enumerate(A)]
    for c in range(n):
        piv = next(i for i in range(c, n) if M[i][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        M[c] = [x / pv for x in M[c]]
        for i in range(n):
            if i != c and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[c])]
    return [row[n:] for row in M]


def check_pred_part1():
    """HERM(3,1): (-1/2, 3, -3/2, 3) on (N_(n-2), N_(n-1), N_n, dt N'_n) and (-5/4, 7, -23/4, 11/2); plus exactness on
    polynomials of degree <= r for every member's r"""
    p = pred_part1(3)
    got = ([p["N"]["N"][j] for j in (-2, -1, 0)] + [p["N"]["D"][0]], [p["D"]["N"][j] for j in (-2, -1, 0)] + [p["D"]["D"][0]])
    want = ([F(-1, 2), F(3), F(-3, 2), F(3)], [F(-5, 4), F(7), F(-23, 4), F(11, 2)])
    ok = got == want
    ex = {}
    for r in (3, 4, 7):
        q = pred_part1(r)
        e_ok = True
        for k in range(r + 1):
            g = lambda s: F(s) ** k                                     # noqa: E731
            dg = (lambda s: F(k) * F(s) ** (k - 1)) if k else (lambda s: F(0))
            vN = sum(c * g(j) for j, c in q["N"]["N"].items()) + q["N"]["D"][0] * dg(0)
            vD = sum(c * g(j) for j, c in q["D"]["N"].items()) + q["D"]["D"][0] * dg(0)
            e_ok = e_ok and vN == g(1) and vD == dg(1)
        ex[r] = e_ok
    return dict(ok=ok and all(ex.values()), herm31=dict(got=[[str(x) for x in v] for v in got]), exact=ex,
                coeffs={r: {k: {kk: {str(j): str(c) for j, c in vv.items()} for kk, vv in v.items()}
                            for k, v in pred_part1(r).items()} for r in (3, 4, 7)})


def levels_needed(m):
    """history levels (n, n-1, ...) the member + its indicator + the predictor 2.3 read: the most negative j over all
    data, as a count of levels n .. n+jmin"""
    js = list(m["EW"]) + list(m["EWd"]) + list(m["eta_N"]) + list(m["eta_D"]) + [0, -1, -2]
    return 1 - min(js)


# ------------------------------------------------------------------------------------------------ exact helpers
def pval(p, x):
    out = F(0)
    for c in reversed(p):
        out = out * x + c
    return out


def pmul(a, b, n=None):
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out[:n] if n else out


def apply_rule(m, g, dg):
    """sum_j EW_j(0) g(j) + sum_j EWd_j(0) dg(j)"""
    return sum(c[0] * g(j) for j, c in m["EW"].items()) + sum(c[0] * dg(j) for j, c in m["EWd"].items())


def apply_eta(m, g, dg):
    return sum(c * g(j) for j, c in m["eta_N"].items()) + sum(c * dg(j) for j, c in m["eta_D"].items())


def mono(k):
    return (lambda s: F(s) ** k), (lambda s: k * F(s) ** (k - 1) if k > 0 else F(0))


def eta_solve(m):
    """eta from its linear conditions on the member's own eta support (exact Gauss): the unique eta that annihilates s^k,
    k = 0 .. r+p, and gives 1 on s^(r+p+1)"""
    keys = [("N", j) for j in sorted(m["eta_N"], reverse=True)] + [("D", j) for j in sorted(m["eta_D"], reverse=True)]
    K = m["r"] + m["p"] + 1
    A, b = [], []
    for k in range(K + 1):
        g, dg = mono(k)
        A.append([g(j) if t == "N" else dg(j) for t, j in keys])
        b.append(F(1) if k == K else F(0))
    n = len(keys)
    if len(A) != n:
        return None, "support size %d != conditions %d" % (n, len(A))
    M = [row[:] + [bb] for row, bb in zip(A, b)]
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        M[c] = [x / pv for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                fac = M[r][c]
                M[r] = [x - fac * y for x, y in zip(M[r], M[c])]
    return {keys[i]: M[i][n] for i in range(n)}, None


def exp_series(n, a=F(1)):
    """coefficients of e^(a X) up to X^(n-1)"""
    out, f = [], F(1)
    for i in range(n):
        out.append(a ** i / f)
        f *= (i + 1)
    return out


def I_series(k, n):
    """I_k(X) = int_0^1 e^(X (1-s)) s^k ds = sum_m X^m / m! int_0^1 (1-s)^m s^k ds = sum_m X^m k! / (m + k + 1)!"""
    import math
    return [F(math.factorial(k), math.factorial(m + k + 1)) for m in range(n)]


def order_residual(m, k, n):
    """series coefficients (X^0 .. X^(n-1)) of E(X) I_k(X) - sum_j EW_j(X) j^k - sum_j EWd_j(X) k j^(k-1)"""
    r = pmul(m["E"], I_series(k, n), n)
    r = r + [F(0)] * (n - len(r))
    for j, c in m["EW"].items():
        for i, x in enumerate(c):
            if i < n:
                r[i] -= x * F(j) ** k
    if k > 0:
        for j, c in m["EWd"].items():
            for i, x in enumerate(c):
                if i < n:
                    r[i] -= x * k * F(j) ** (k - 1)
    return r


def first_nonzero(r):
    for i, x in enumerate(r):
        if x != 0:
            return i
    return len(r)


# ------------------------------------------------------------------------------------------------ T2
def t2(name):
    m = MEMBERS[name]()
    rp = m["r"] + m["p"]
    q = m["order"]
    out = dict(member=m["name"], r=m["r"], p=m["p"], order=q, checks={})
    ck = out["checks"]
    s1 = sum(c[0] for c in m["EW"].values())
    ck["a_value_weights_sum_1"] = dict(ok=(s1 == 1), value=str(s1))
    rows = []
    for k in range(rp + 1):
        g, dg = mono(k)
        got = apply_rule(m, g, dg)
        rows.append(dict(k=k, got=str(got), want=str(F(1, k + 1)), ok=(got == F(1, k + 1))))
    ck["b_integrates_s^k_0..r+p"] = dict(ok=all(r["ok"] for r in rows), rows=rows)
    g, dg = mono(rp + 1)
    ck["b_record_first_inexact_k"] = dict(k=rp + 1, got=str(apply_rule(m, g, dg)), want=str(F(1, rp + 2)))
    rows = []
    for k in range(rp + 2):
        g, dg = mono(k)
        got = apply_eta(m, g, dg)
        want = F(1) if k == rp + 1 else F(0)
        rows.append(dict(k=k, got=str(got), want=str(want), ok=(got == want)))
    ck["c_eta_annihilates_and_normalised"] = dict(ok=all(r["ok"] for r in rows), rows=rows)
    sol, why = eta_solve(m)
    if sol is not None:
        same = all(sol[("N", j)] == c for j, c in m["eta_N"].items()) and all(sol[("D", j)] == c for j, c in
                                                                               m["eta_D"].items())
        ck["c_eta_unique_solution_equals_typed"] = dict(ok=same, solved={"%s%d" % kk: str(v) for kk, v in sol.items()})
    else:
        ck["c_eta_unique_solution_equals_typed"] = dict(ok=False, why=why)
    # (f) record only: Pade order of P/E and the X-dependent order conditions
    dP, dE = len(m["P"]) - 1, len(m["E"]) - 1
    nser = q + 3
    pe = pmul(m["E"], exp_series(nser), nser)
    for i, c in enumerate(m["P"]):
        pe[i] -= c
    fz = first_nonzero(pe)
    ck["f_pade_order"] = dict(ok=(fz >= dP + dE + 1), first_nonzero_power_of_E_eX_minus_P=fz, want_at_least=dP + dE + 1)
    rows = []
    for k in range(q):
        r = order_residual(m, k, nser)
        fzk = first_nonzero(r)
        rows.append(dict(k=k, first_nonzero_power=fzk, need_at_least=q - k, ok=(fzk >= q - k)))
    ck["f_order_conditions_X"] = dict(ok=all(r["ok"] for r in rows), rows=rows, record_only=True)
    rr = order_residual(m, rp + 1, 4)
    ck["f_record_R_rp1_series_vs_chi"] = dict(R_series=[str(x) for x in rr], chi=[str(x) for x in m["chi"]],
                                              record_only=True)
    out["levels_needed"] = levels_needed(m)
    out["ok"] = all(v.get("ok", True) for kk, v in ck.items() if not v.get("record_only") and "ok" in v)
    return out


def t2_herm31_lock():
    """(d): the same construction applied to HERM(3,1) gives chi = 3/10 (= EWom) and eta = ALPHA3 of the lock"""
    m = herm31()
    sol, why = eta_solve(m)
    same = sol is not None and all(sol[("N", j)] == c for j, c in m["eta_N"].items()) and \
        all(sol[("D", j)] == c for j, c in m["eta_D"].items())
    return dict(ok=bool(same and m["chi"] == [F(3, 10)]), chi=[str(x) for x in m["chi"]],
                eta_solved=({"%s%d" % k: str(v) for k, v in sol.items()} if sol else why))


def t2_predictor():
    rows = []
    sN = sum(PRED_N["N"].values())
    sD = sum(PRED_D["N"].values())
    for k in range(6):
        g, dg = mono(k)
        vN = sum(c * g(j) for j, c in PRED_N["N"].items()) + sum(c * dg(j) for j, c in PRED_N["D"].items())
        vD = sum(c * g(j) for j, c in PRED_D["N"].items()) + sum(c * dg(j) for j, c in PRED_D["D"].items())
        rows.append(dict(k=k, NP=str(vN), want_NP=str(g(1)), dNP=str(vD), want_dNP=str(dg(1)),
                         ok=(vN == g(1) and vD == dg(1))))
    g, dg = mono(6)
    rec6 = dict(NP=str(sum(c * g(j) for j, c in PRED_N["N"].items()) + sum(c * dg(j) for j, c in PRED_N["D"].items())),
                want=str(g(1)))
    return dict(ok=(sN == 1 and sD == 0 and all(r["ok"] for r in rows)), sum_values_NP=str(sN),
                sum_values_dNP=str(sD), rows=rows, record_degree6=rec6)


def t2_all():
    res = dict(members={n: t2(n) for n in MEMBERS}, herm31_construction=t2_herm31_lock(), predictor=t2_predictor())
    res["ok"] = all(v["ok"] for v in res["members"].values()) and res["herm31_construction"]["ok"] and \
        res["predictor"]["ok"]
    return res


def to_float(m):
    """float copy of a member (the step code's input)"""
    fl = lambda p: [float(x) for x in p]          # noqa: E731
    return dict(m, P=fl(m["P"]), E=fl(m["E"]), EW={j: fl(c) for j, c in m["EW"].items()},
                EWd={j: fl(c) for j, c in m["EWd"].items()}, chi=fl(m["chi"]),
                eta_N={j: float(c) for j, c in m["eta_N"].items()}, eta_D={j: float(c) for j, c in m["eta_D"].items()},
                levels=levels_needed(m))


if __name__ == "__main__":
    import sys
    r = t2_all()
    print(json.dumps(r, indent=1))
    sys.exit(0 if r["ok"] else 1)
