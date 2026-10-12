"""E31 Part F (lane L4; verified, extended and re-run by lane P 2026-10-12 under spec v2 sec. 8.2), laptop: quartic-data numerators on a fixed (E, P) and the theta-blend with the cubic set.

Step (dt = 1, s = t/dt, x = dt L):
  E u_{n+1} - EW1 N(u_{n+1}) - EWd Ndot(u_{n+1}) = P u_n + EWn N_n + EWm N_{n-1} + EWdn Ndot_n
For u(s) = s^J, N = u' - x u, Ndot = N' = u'' - x u', the step defect multiplied by E is
  E - [P d_J0 + n1 (J - x) + nd J(J-1-x) + nn (d_J1 - x d_J0) + nm (J(-1)^(J-1) - x(-1)^J) + ndn (2 d_J2 - x d_J1)]
and must vanish identically in x for J = 0..4 (quartic) -- a linear system in the numerator coefficients (E, P fixed,
read from E27 results/O1/sets/<set>.json).  Minimal degrees: exhaustive search over degree vectors (0..7 each), the
consistent vector with the smallest total degree (ties: lexicographic), rank and residual reported.  The x = 0 values
are NOT imposed (they follow from the J = 0..4 x^0 rows) and are checked against 1/120, 8/15, 7/60, 11/24, -1/15.
Cubic numerators: the stored set itself (EW^C_dn == 0), re-verified exact for J = 0..3 here.
Lane P additions (2026-10-12): theta = 0.8; a second, stricter exactness measure u1_rel_err (relative error of the
computed u1 = (sum of right-hand terms)/E against u(1), the measure used for the Hermite check); the coefficient
difference against the degrees+1 solution (uniqueness); the x = 0 identity (why pe_pfloor's quartic x = 0 values cannot be
the spec's): for u = e^{xs}, sum_{J>=5} x^J/J! E D_J(x) = P - E e^x, so E D_5(0)/5! = [P - E e^x]_5 (x^5 coefficient).
The quartic Hermite values (1/120, 8/15, 7/60, 11/24, -1/15) are the x = 0 quadrature exact on quartic N, i.e. D_5(0) = 0;
the J <= 4 identities fix only four x = 0 combinations, and the fifth is D_5(0) = 5! [P - E e^x]_5, zero for pe_run
(R_P = O(x^6)) and -4.06e-3 for pe_pfloor (R_P = O(x^5)).
Writes ../results/F/sets/quartic_<set>.json, blend_<set>_t0X.json and ../results/F/design.json.   Usage: python f_quartic_design.py
"""
import itertools
import json
import os
from fractions import Fraction as Fr

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(HERE)
EXP = os.path.dirname(E31)
SETS = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets")
OUT = os.path.join(E31, "results", "F")
os.makedirs(os.path.join(OUT, "sets"), exist_ok=True)
NAMES = ("Wnp1", "Wd", "Wn", "Wdn", "Wnm1")          # unknown blocks, in this order
X0Q = {"Wnm1": Fr(1, 120), "Wn": Fr(8, 15), "Wdn": Fr(7, 60), "Wnp1": Fr(11, 24), "Wd": Fr(-1, 15)}
X0C = {"Wnm1": Fr(-1, 48), "Wn": Fr(5, 12), "Wdn": Fr(0), "Wnp1": Fr(29, 48), "Wd": Fr(-1, 8)}
XCHK = (0.0, -1.0, -10.0, -100.0, -1000.0)


def load(name):
    d = json.load(open(os.path.join(SETS, name + ".json")))
    return d


def basis_polys(J):
    """Coefficient (in x, constant first) multiplying each block in the bracket, for u = s^J."""
    d0 = 1.0 if J == 0 else 0.0
    d1 = 1.0 if J == 1 else 0.0
    d2 = 1.0 if J == 2 else 0.0
    cm = (J * (-1.0) ** (J - 1)) if J > 0 else 0.0
    return {"Wnp1": [J, -1.0], "Wd": [J * (J - 1), -J], "Wn": [d1, -d0], "Wdn": [2 * d2, -d1],
            "Wnm1": [cm, -(-1.0) ** J]}, d0


def system(E, P, degs, Jmax=4):
    sizes = [d + 1 for d in degs]
    off = np.cumsum([0] + sizes)
    nz = int(off[-1])
    K = max(len(E), len(P), max(sizes) + 1)
    rows, rhs = [], []
    for J in range(Jmax + 1):
        bp, d0 = basis_polys(J)
        for k in range(K):
            r = np.zeros(nz)
            for b, nm in enumerate(NAMES):
                for i in range(sizes[b]):
                    for j, fj in enumerate(bp[nm]):
                        if i + j == k:
                            r[off[b] + i] += fj
            rows.append(r)
            ek = E[k] if k < len(E) else 0.0
            pk = P[k] if k < len(P) else 0.0
            rhs.append(ek - d0 * pk)
    return np.array(rows), np.array(rhs), off, sizes


def solve(E, P, degs, Jmax=4):
    A, b, off, sizes = system(E, P, degs, Jmax)
    z = np.linalg.lstsq(A, b, rcond=None)[0]
    for _ in range(2):
        z = z + np.linalg.lstsq(A, b - A @ z, rcond=None)[0]
    res = float(np.linalg.norm(A @ z - b))
    rank = int(np.linalg.matrix_rank(A))
    nums = {nm: [float(v) for v in z[off[i]:off[i] + sizes[i]]] for i, nm in enumerate(NAMES)}
    return nums, res, rank, A.shape


def min_degrees(E, P, top=7, tol=1e-12):
    """Smallest total degree first; within a total, lexicographic order; first consistent vector wins."""
    for tot in range(5 * top + 1):
        for degs in itertools.product(range(top + 1), repeat=5):
            if sum(degs) != tot:
                continue
            A, b, off, sizes = system(E, P, degs)
            z = np.linalg.lstsq(A, b, rcond=None)[0]
            if np.linalg.norm(A @ z - b) < 1e-9:
                nums, res, rank, shp = solve(E, P, degs)
                if res < tol:
                    return degs, nums, res, rank, shp
    return None


def pv(c, x):
    return np.polyval(np.asarray(c, dtype=float)[::-1], x)


def defect_ED(S, J, xs):
    """E * D_J(x) for a set S with keys E, P, Wnp1, Wd, Wn, Wdn (optional), Wnm1."""
    bp, d0 = basis_polys(J)
    out = pv(S["E"], xs) - d0 * pv(S["P"], xs)
    for nm in NAMES:
        if nm in S:
            out = out - pv(S[nm], xs) * pv(bp[nm], xs)
    return out


def poly_solution_exactness(S, xs=XCHK, Jmax=4, seed=1):
    """THE machine check of the spec: u(s) a random polynomial of degree Jmax, N = u' - x u (so N is quartic in s when
    Jmax = 4); the step (with the set's own P) must reproduce u(1) exactly for each x.  Relative defect reported."""
    rng = np.random.default_rng(seed)
    out = {}
    for x in xs:
        worst = 0.0
        for trial in range(20):
            c = rng.standard_normal(Jmax + 1)
            u = lambda s: sum(ck * s ** k for k, ck in enumerate(c))
            up = lambda s: sum(k * ck * s ** (k - 1) for k, ck in enumerate(c) if k)
            upp = lambda s: sum(k * (k - 1) * ck * s ** (k - 2) for k, ck in enumerate(c) if k > 1)
            N = lambda s: up(s) - x * u(s)
            Nd = lambda s: upp(s) - x * up(s)
            lhs = pv(S["E"], x) * u(1.0) - pv(S["Wnp1"], x) * N(1.0) - pv(S["Wd"], x) * Nd(1.0)
            rhs = (pv(S["P"], x) * u(0.0) + pv(S["Wn"], x) * N(0.0) + pv(S["Wnm1"], x) * N(-1.0)
                   + (pv(S["Wdn"], x) * Nd(0.0) if "Wdn" in S else 0.0))
            terms = [pv(S["E"], x) * u(1.0), pv(S["Wnp1"], x) * N(1.0), pv(S["Wd"], x) * Nd(1.0),
                     pv(S["P"], x) * u(0.0), pv(S["Wn"], x) * N(0.0), pv(S["Wnm1"], x) * N(-1.0),
                     (pv(S["Wdn"], x) * Nd(0.0) if "Wdn" in S else 0.0)]
            scale = max(sum(abs(t) for t in terms), 1e-300)        # relative to the sum of |terms| (round-off scale)
            worst = max(worst, abs(lhs - rhs) / scale)
        out[x] = worst
    return out


def u1_rel_err(S, xs=XCHK, Jmax=4, ntrial=20, seed=1):
    """|u1 - u(1)| / max(|u(1)|, max_k |c_k|): relative error of the computed u1 (lane P measure)."""
    rng = np.random.default_rng(seed)
    out = {}
    for x in xs:
        worst = 0.0
        for trial in range(ntrial):
            c = rng.standard_normal(Jmax + 1)
            u = lambda s: sum(ck * s ** k for k, ck in enumerate(c))
            up = lambda s: sum(k * ck * s ** (k - 1) for k, ck in enumerate(c) if k)
            upp = lambda s: sum(k * (k - 1) * ck * s ** (k - 2) for k, ck in enumerate(c) if k > 1)
            N = lambda s: up(s) - x * u(s)
            Nd = lambda s: upp(s) - x * up(s)
            terms = [pv(S["P"], x) * u(0.0), pv(S["Wn"], x) * N(0.0), pv(S["Wnm1"], x) * N(-1.0),
                     (pv(S["Wdn"], x) * Nd(0.0) if "Wdn" in S else 0.0), pv(S["Wnp1"], x) * N(1.0),
                     pv(S["Wd"], x) * Nd(1.0)]
            E = pv(S["E"], x)
            u1 = sum(terms) / E
            scale = max(abs(u(1.0)), float(np.max(np.abs(c))))   # guards u(1) ~ 0 (near-zero denominator)
            worst = max(worst, abs(u1 - u(1.0)) / scale)
        out[x] = worst
    return out


def blend(SQ, SC, theta):
    S = {"E": list(SQ["E"]), "P": list(SQ["P"])}
    for nm in NAMES:
        q = list(SQ.get(nm, [0.0]))
        c = list(SC.get(nm, [0.0]))
        n = max(len(q), len(c))
        q += [0.0] * (n - len(q))
        c += [0.0] * (n - len(c))
        S[nm] = [theta * a + (1.0 - theta) * b for a, b in zip(q, c)]
    return S


def main():
    report = {}
    for name in ("pe_pfloor", "pe_run"):
        d = load(name)
        E, P = d["E"], d["P"]
        SC = {k: d[k] for k in ("E", "P", "Wnp1", "Wn", "Wnm1", "Wd")}
        # cubic set re-verified: E D_J == 0 for J = 0..3 (coefficient identity, via the same system with Wdn absent)
        degs_c = (len(d["Wnp1"]) - 1, len(d["Wd"]) - 1, len(d["Wn"]) - 1, 0, len(d["Wnm1"]) - 1)
        A, b, off, sizes = system(E, P, degs_c, Jmax=3)
        zc = np.concatenate([d["Wnp1"], d["Wd"], d["Wn"], [0.0], d["Wnm1"]])
        cub_res = float(np.linalg.norm(A @ zc - b))
        best = min_degrees(E, P)
        degs, nums, res, rank, shp = best
        nz = sum(dd + 1 for dd in degs)
        # rank / residual at one degree above the minimum in every block (uniqueness check)
        nums_hi, res_hi, rank_hi, shp_hi = solve(E, P, tuple(dd + 1 for dd in degs))
        SQ = {"E": list(E), "P": list(P), **nums}
        x0 = {nm: nums[nm][0] for nm in NAMES}
        x0err = max(abs(x0[nm] - float(X0Q[nm])) for nm in NAMES)
        x0c = {nm: (SC[nm][0] if nm in SC else 0.0) for nm in NAMES}
        x0cerr = max(abs(x0c[nm] - float(X0C[nm])) for nm in NAMES)
        exQ = poly_solution_exactness(SQ, Jmax=4)
        uQ = u1_rel_err(SQ, Jmax=4)
        uC3 = u1_rel_err(SC, Jmax=3)
        dev_hi = max(abs(a - b) for nm in NAMES for a, b in itertools.zip_longest(nums[nm], nums_hi[nm], fillvalue=0.0))
        exC3 = poly_solution_exactness(SC, Jmax=3)
        exC4 = poly_solution_exactness(SC, Jmax=4)
        idQ = {x: [float(abs(defect_ED(SQ, J, np.array([x]))[0])) for J in range(5)] for x in XCHK}
        blends = {}
        for th in (0.5, 0.6, 0.7, 0.8):
            SB = blend(SQ, SC, th)
            exB3 = poly_solution_exactness(SB, Jmax=3)
            exB4 = poly_solution_exactness(SB, Jmax=4)
            uB3 = u1_rel_err(SB, Jmax=3)
            b0 = {nm: SB[nm][0] for nm in NAMES}
            b0want = {nm: float(th * X0Q[nm] + (1 - th) * X0C[nm]) for nm in NAMES}
            blends[str(th)] = {"set": SB, "x0": b0, "x0_err": max(abs(b0[k] - b0want[k]) for k in NAMES),
                               "cubic_exactness_max": max(exB3.values()),
                               "cubic_u1_rel_err_max": max(uB3.values()),
                               "quartic_defect_ratio_vs_cubic": {str(x): exB4[x] / exC4[x] for x in XCHK if exC4[x] > 0}}
            json.dump({"name": "blend_%s_theta%.1f" % (name, th), "theta": th, **SB},
                      open(os.path.join(OUT, "sets", "blend_%s_t%02d.json" % (name, int(round(10 * th)))), "w",
                           newline="\n"), indent=1)
        json.dump({"name": "quartic_" + name, "degrees_Wnp1_Wd_Wn_Wdn_Wnm1": list(degs), **SQ},
                  open(os.path.join(OUT, "sets", "quartic_%s.json" % name), "w", newline="\n"), indent=1)
        rep = {"cubic_identity_residual_J0_3": cub_res,
               "quartic_min_degrees_Wnp1_Wd_Wn_Wdn_Wnm1": list(degs), "unknowns": nz, "rows": list(shp),
               "rank": rank, "residual": res, "rank_at_degrees_plus1": rank_hi, "unknowns_plus1": int(
                   sum(dd + 2 for dd in degs)), "residual_plus1": res_hi, "max_coef_diff_vs_degrees_plus1": dev_hi,
               "quartic_u1_rel_err": {str(k): v for k, v in uQ.items()},
               "cubic_u1_rel_err_J3": {str(k): v for k, v in uC3.items()},
               "quartic_numerators": nums, "x0_quartic": x0, "x0_quartic_err": x0err, "x0_cubic": x0c,
               "x0_cubic_err": x0cerr,
               "quartic_exactness_rel": {str(k): v for k, v in exQ.items()},
               "quartic_identity_abs_ED_J0_4": {str(k): v for k, v in idQ.items()},
               "cubic_exactness_J3_rel": {str(k): v for k, v in exC3.items()},
               "cubic_defect_on_quartic_rel": {str(k): v for k, v in exC4.items()},
               "blends": {k: {kk: vv for kk, vv in v.items() if kk != "set"} for k, v in blends.items()}}
        ok = (res < 1e-13 and max(exQ.values()) <= 1e-13 and max(uQ.values()) <= 1e-13 and max(uC3.values()) <= 1e-13
              and max(exC3.values()) <= 1e-13 and all(v["cubic_exactness_max"] <= 1e-13 for v in blends.values()))
        rep["PASS_exactness"] = bool(ok)
        rep["PASS_x0_values"] = bool(x0err < 1e-14 and x0cerr < 1e-14)
        # explanation of an x0 miss: the J <= 4 identities fix only 4 of the 5 x = 0 values; the fifth is coupled to the
        # x^5 Taylor coefficient of P - E e^x (R_P = P/E - e^x = O(x^5) for pe_pfloor, O(x^6) for pe_run).  The x -> 0
        # local error constant of the quartic step on u = s^5/5! is then D_5(0)/5! (= that coefficient):
        import math
        Ee = [sum(E[i] / math.factorial(k - i) for i in range(min(k, len(E) - 1) + 1)) for k in range(7)]
        Pp = list(P) + [0.0] * 7
        rep["P_minus_Eexp_x5_x6"] = [Pp[5] - Ee[5], Pp[6] - Ee[6]]
        rep["local_const_D5_over_120_x0"] = {"cubic": float(defect_ED(SC, 5, np.array([0.0]))[0] / 120),
                                             "quartic": float(defect_ED(SQ, 5, np.array([0.0]))[0] / 120)}
        report[name] = rep
        print(name, "degs", degs, "rank %d/%d rows %s res %.2e | +1: rank %d/%d res %.2e" % (
            rank, nz, shp, res, rank_hi, sum(dd + 2 for dd in degs), res_hi))
        print("  x0 quartic", {k: "%.15g" % v for k, v in x0.items()}, "err %.1e; cubic err %.1e" % (x0err, x0cerr))
        print("  quartic exactness (rel) per x:", {k: "%.1e" % v for k, v in exQ.items()})
        print("  quartic u1 rel err per x:", {k: "%.1e" % v for k, v in uQ.items()}, " coef diff vs +1: %.1e" % dev_hi)
        print("  cubic on J<=3:", {k: "%.1e" % v for k, v in exC3.items()}, " cubic on quartic:",
              {k: "%.1e" % v for k, v in exC4.items()})
        for th, v in blends.items():
            print("  blend", th, "cubic exactness max %.1e x0err %.1e" % (v["cubic_exactness_max"], v["x0_err"]))
        print("  PASS exactness", ok, " PASS x0", rep["PASS_x0_values"], " P-Ee x^5,x^6", rep["P_minus_Eexp_x5_x6"],
              " D5(0)/120", rep["local_const_D5_over_120_x0"])
    json.dump(report, open(os.path.join(OUT, "design.json"), "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
