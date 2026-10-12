"""E31 lane P, item 1 (spec §5.2): Hermite one-step form for step 1, numerators for BOTH denominators.

Step (s = (t - t0)/dt, x = dt L):
  E u1 - dt EW1 N(u1) - dt^2 EWd Ndot(u1) = P u0 + dt EW0 N0 + dt^2 EWd0 Ndot0,
E, P = the adopted set's (E27 results/O1/sets/<set>.json, unchanged).  For u(s) = s^J, N = u' - x u, Ndot = u'' - x u':
  E D_J(x) = E - [P d_J0 + n1 (J - x) + nd (J(J-1) - x J) + n0 (d_J1 - x d_J0) + nd0 (2 d_J2 - x d_J1)]
must vanish IDENTICALLY in x for J = 0..3 (polynomial-exact construction: exact on every cubic-in-time solution, for
every x).  Linear system in the coefficients of (n1, nd, n0, nd0).  Minimal degrees: exhaustive search over degree
vectors (0..7 each), smallest total degree first (ties lexicographic), first CONSISTENT vector (residual < 1e-12);
rank / unknowns reported (and at degrees + 1, uniqueness).  If the minimal consistent system is rank deficient the
x = 0 values are added as rows (they are NOT imposed otherwise; they are checked against 1/2, 1/2, 1/12, -1/12).
Why the x = 0 values are forced: the J = 1..3 x^0 rows give three conditions; the fourth is D_4(0) = 0, which follows from
sum_{J>=4} x^J/J! E D_J(x) = P - E e^x = O(x^5) (u = e^{xs}); P = T_4(E e^x) for both sets, so D_4(0) = 0 is implied.

Machine checks (spec §5.2), all written to ../results/P/hermite/design.json:
  (a) exactness on cubic N: random cubic u (20 draws), N = u' - x u (cubic), the step solved for u1 (scalar, exact
      division by E) vs u(1): relative error <= 1e-14 at x in {0, -1, -10, -100, -1000}; also sup over a dense 1D grid of
      6001 x in [-2000, 0] (reported, not the binding number);
  (b) x = 0 values;
  (c) one-step amplification |g(zL, zN)| <= 1 + 1e-12, g = [P + n0 zN + nd0 zN (zL+zN)] / [E - n1 zN - nd zN (zL+zN)]
      (scalar model u' = (lamL + lamN) u, L = lamL in the weights, N = lamN u, Ndot = lamN (lamL+lamN) u), on
      zL in {0} U -logspace(-3, log10 2000, 401), zN = r e^{i th}, th 90..180 deg step 0.5, r in logspace(-2, 3, 1201),
      then Nelder-Mead refinement from the 5 worst grid points (clipped to the box);
  (d) the 1D order check is p_hermite_1d.py.
Writes ../results/P/hermite/hermite_<set>.json (numerators) and design.json.   Usage: python p_hermite_design.py
"""
import itertools
import json
import os
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(HERE)
EXP = os.path.dirname(E31)
SETS = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets")
OUT = os.path.join(E31, "results", "P", "hermite")
os.makedirs(OUT, exist_ok=True)
NAMES = ("W1", "Wd", "W0", "Wd0")
X0 = {"W1": 0.5, "Wd": -1.0 / 12.0, "W0": 0.5, "Wd0": 1.0 / 12.0}
XCHK = (0.0, -1.0, -10.0, -100.0, -1000.0)
TOL_EX, TOL_G = 1e-14, 1e-12


def load(name):
    return json.load(open(os.path.join(SETS, name + ".json")))


def basis_polys(J):
    d0, d1, d2 = float(J == 0), float(J == 1), float(J == 2)
    return {"W1": [J, -1.0], "Wd": [J * (J - 1), -J], "W0": [d1, -d0], "Wd0": [2 * d2, -d1]}, d0


def system(E, P, degs, Jmax=3, x0rows=False):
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
            rhs.append((E[k] if k < len(E) else 0.0) - d0 * (P[k] if k < len(P) else 0.0))
    if x0rows:
        for b, nm in enumerate(NAMES):
            r = np.zeros(nz)
            r[off[b]] = 1.0
            rows.append(r)
            rhs.append(X0[nm])
    return np.array(rows), np.array(rhs), off, sizes


def solve(E, P, degs, x0rows=False):
    A, b, off, sizes = system(E, P, degs, x0rows=x0rows)
    z = np.linalg.lstsq(A, b, rcond=None)[0]
    for _ in range(2):
        z = z + np.linalg.lstsq(A, b - A @ z, rcond=None)[0]
    return ({nm: [float(v) for v in z[off[i]:off[i] + sizes[i]]] for i, nm in enumerate(NAMES)},
            float(np.linalg.norm(A @ z - b)), int(np.linalg.matrix_rank(A)), A.shape)


def min_degrees(E, P, top=7):
    for tot in range(4 * top + 1):
        for degs in itertools.product(range(top + 1), repeat=4):
            if sum(degs) != tot:
                continue
            nums, res, rank, shp = solve(E, P, degs)
            if res < 1e-12:
                return degs, nums, res, rank, shp
    return None


def pv(c, x):
    return np.polyval(np.asarray(c, dtype=float)[::-1], x)


def exactness(S, xs, Jmax=3, ntrial=20, seed=1):
    """max over random degree-Jmax u (coefficients c ~ N(0,1)) of |u1_step - u(1)| / max(|u(1)|, max_k |c_k|) -- relative
    error of the computed u1; the max_k |c_k| floor only guards against u(1) ~ 0 (near-zero denominator)."""
    rng = np.random.default_rng(seed)
    xs = np.atleast_1d(np.asarray(xs, dtype=float))
    worst = np.zeros(len(xs))
    for _ in range(ntrial):
        c = rng.standard_normal(Jmax + 1)
        u = lambda s: sum(ck * s ** k for k, ck in enumerate(c))
        up = lambda s: sum(k * ck * s ** (k - 1) for k, ck in enumerate(c) if k)
        upp = lambda s: sum(k * (k - 1) * ck * s ** (k - 2) for k, ck in enumerate(c) if k > 1)
        N1, N0 = up(1.0) - xs * u(1.0), up(0.0) - xs * u(0.0)
        Nd1, Nd0 = upp(1.0) - xs * up(1.0), upp(0.0) - xs * up(0.0)
        E = pv(S["E"], xs)
        terms = [pv(S["P"], xs) * u(0.0), pv(S["W0"], xs) * N0, pv(S["Wd0"], xs) * Nd0, pv(S["W1"], xs) * N1,
                 pv(S["Wd"], xs) * Nd1]
        u1 = sum(terms) / E
        scale = np.maximum(abs(u(1.0)), float(np.max(np.abs(c))))      # guards u(1) ~ 0 (near-zero denominator)
        worst = np.maximum(worst, np.abs(u1 - u(1.0)) / scale)
    return worst


def coeffs(S):
    return {k: np.asarray(S[k], dtype=float)[::-1] for k in ("E", "P") + NAMES}


def gabs(C, zL, zN):
    p = lambda k: np.polyval(C[k], zL)
    zz = zN * (zL + zN)
    num = p("P") + p("W0") * zN + p("Wd0") * zz
    den = p("E") - p("W1") * zN - p("Wd") * zz
    return np.abs(num / den)


def amp_map(C, NL=401, NR=1201, DTH=0.5):
    zLs = np.concatenate([[0.0], -np.logspace(-3, np.log10(2000.0), NL)])
    th = np.deg2rad(np.arange(90.0, 180.0 + 1e-9, DTH))
    r = np.logspace(-2, 3, NR)
    zN = r[:, None] * np.exp(1j * th[None, :])
    top = []
    for zL in zLs:
        g = gabs(C, zL, zN)
        j = np.unravel_index(int(np.argmax(g)), g.shape)
        top.append((float(g[j]), float(zL), float(r[j[0]]), float(np.rad2deg(th[j[1]]))))
    top.sort(key=lambda t: -t[0])
    best = top[0]
    for st in top[:5]:
        g0, zL0, r0, th0 = st

        def unpack(v):
            zL = 0.0 if zL0 == 0.0 else -10 ** np.clip(v[0], -3, np.log10(2000.0))
            return zL, 10 ** np.clip(v[2], -2, 3), np.clip(v[1], 90.0, 180.0)

        def obj(v):
            zL, rr, thd = unpack(v)
            return -float(gabs(C, zL, rr * np.exp(1j * np.deg2rad(thd))))
        res = minimize(obj, [np.log10(-zL0) if zL0 else 0.0, th0, np.log10(r0)], method="Nelder-Mead",
                       options={"xatol": 1e-10, "fatol": 1e-16, "maxiter": 4000})
        zL, rr, thd = unpack(res.x)
        if -res.fun > best[0]:
            best = (-float(res.fun), float(zL), float(rr), float(thd))
    return top[0], best


def main():
    t0 = time.time()
    rep = {"doc": __doc__.split("\n")[0], "tol_exact": TOL_EX, "tol_g": TOL_G}
    xd = -np.linspace(0, 2000, 6001)
    for name in ("pe_pfloor", "pe_run"):
        d = load(name)
        E, P = d["E"], d["P"]
        degs, nums, res, rank, shp = min_degrees(E, P)
        nz = sum(k + 1 for k in degs)
        x0rows = rank < nz
        if x0rows:
            nums, res, rank, shp = solve(E, P, degs, x0rows=True)
        nums_hi, res_hi, rank_hi, shp_hi = solve(E, P, tuple(k + 1 for k in degs))
        dev_hi = max(abs(a - b) for nm in NAMES for a, b in itertools.zip_longest(nums[nm], nums_hi[nm], fillvalue=0.0))
        S = {"E": list(E), "P": list(P), **nums}
        x0 = {nm: nums[nm][0] for nm in NAMES}
        x0err = max(abs(x0[nm] - X0[nm]) for nm in NAMES)
        ex = exactness(S, XCHK)
        exd = exactness(S, xd)
        ex4 = exactness(S, XCHK, Jmax=4)                    # NOT required (one-step form is cubic-exact): reported
        # local-error constants at x = 0: E D_J(0)/J!  for J = 4, 5 (Hermite remainder: D_4 = 0, D_5/120 = 1/720)
        loc = {}
        for J in (4, 5):
            bp, d0 = basis_polys(J)
            v = pv(E, 0.0) - d0 * pv(P, 0.0) - sum(pv(nums[nm], 0.0) * pv(bp[nm], 0.0) for nm in NAMES)
            loc["D%d(0)/%d!" % (J, J)] = float(v / np.prod(range(1, J + 1)))
        C = coeffs(S)
        g_grid, g_ref = amp_map(C)
        g_imag0 = float(np.max(gabs(C, 0.0, 1j * np.logspace(-2, 3, 2001))))
        rec = {"min_degrees_W1_Wd_W0_Wd0": list(degs), "unknowns": nz, "rows_cols": list(shp), "rank": rank,
               "residual": res, "x0_rows_added": bool(x0rows), "rank_at_degrees_plus1": rank_hi,
               "unknowns_plus1": int(sum(k + 2 for k in degs)), "residual_plus1": res_hi,
               "max_coef_diff_vs_degrees_plus1": dev_hi, "numerators": nums, "x0": x0, "x0_err": x0err,
               "exact_cubic_rel": {str(x): float(v) for x, v in zip(XCHK, ex)},
               "exact_cubic_rel_dense_sup": float(exd.max()), "exact_cubic_rel_dense_argmax_x": float(xd[int(exd.argmax())]),
               "quartic_defect_rel_(not_required)": {str(x): float(v) for x, v in zip(XCHK, ex4)},
               "local_constants_x0": loc,
               "amp_max_grid": g_grid[0], "amp_at_grid": dict(zip(("zL", "absZN", "deg"), g_grid[1:])),
               "amp_max_refined": g_ref[0], "amp_at_refined": dict(zip(("zL", "absZN", "deg"), g_ref[1:])),
               "amp_max_zL0_imag_axis": g_imag0,
               "PASS_exact": bool(max(ex) <= TOL_EX), "PASS_x0": bool(x0err < 1e-14),
               "PASS_amp": bool(g_ref[0] <= 1 + TOL_G)}
        rep[name] = rec
        json.dump({"name": "hermite_" + name, "form": "E u1 - dt W1 N1 - dt^2 Wd Ndot1 = P u0 + dt W0 N0 + dt^2 Wd0 Ndot0",
                   **S}, open(os.path.join(OUT, "hermite_%s.json" % name), "w", newline="\n"), indent=1)
        print(name, "degs", degs, "rank %d/%d rows %d res %.1e x0rows %s | +1 rank %d/%d res %.1e maxdiff %.1e" % (
            rank, nz, shp[0], res, x0rows, rank_hi, sum(k + 2 for k in degs), res_hi, dev_hi))
        print("  x0", {k: "%.17g" % v for k, v in x0.items()}, "err %.1e" % x0err)
        print("  exact cubic rel", ["%.1e" % v for v in ex], "dense sup %.1e at x %.1f" % (exd.max(), xd[exd.argmax()]))
        print("  quartic defect (not required)", ["%.1e" % v for v in ex4], " local", loc)
        print("  |g| max grid %.16f at %s ; refined %.16f at %s ; zL=0 imag axis %.16f" % (
            g_grid[0], g_grid[1:], g_ref[0], g_ref[1:], g_imag0))
        print("  PASS exact %s x0 %s amp %s" % (rec["PASS_exact"], rec["PASS_x0"], rec["PASS_amp"]), flush=True)
    rep["sec"] = round(time.time() - t0, 1)
    json.dump(rep, open(os.path.join(OUT, "design.json"), "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
