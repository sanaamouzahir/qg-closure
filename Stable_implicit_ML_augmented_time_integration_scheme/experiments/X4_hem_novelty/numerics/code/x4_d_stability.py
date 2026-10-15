"""X4 numerics item (d): Theorem 3 (two-parameter stability) on the full grid (Opus lead, 2026-10-15).

Scalar test u' = lam_L u + lam_N u, z_L = h lam_L (in L, treated by the rational functions), z_N = h lam_N (in N, implicit
with the slope Ndot = lam_N (lam_L + lam_N) u). rHEM2 characteristic polynomial (history re-formed with the same L):
    a zeta^2 + b zeta + c = 0,  a = E - z_N EW1 - z_N (z_L + z_N) EWd,  b = -(P + z_N EW0),  c = -z_N EWm   (all at z_L).
A-stability in z_N for fixed z_L (maximum principle; the spectral radius of a holomorphic family is subharmonic):
    (i) a(z_N) has no zero in Re z_N <= 0  (quadratic in z_N: closed form),
    (ii) max |zeta| <= 1 on z_N = i y, y in R (both signs: z_L complex breaks the conjugate symmetry),
    (iii) z_N -> inf: zeta -> 0 provided EWd(z_L) != 0.
Independent check (L003): brute-force grid over the closed left half plane in z_N for a subset of z_L.
Near the origin |zeta| - 1 is below float64 resolution; there the sign is decided in mpmath (dps 50).
Coefficients: numerics/coef/rHEM2_locked_E_numerators_v1.json (float64, exact-rounded).
Run: python -I x4_d_stability.py     (RAM: < 300 MB)
"""
import json
import os
import sys

import numpy as np
import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_exact as X  # noqa: E402

OUT = os.path.join(X.NUM, "out")
COEF = os.path.join(X.NUM, "coef", "rHEM2_locked_E_numerators_v1.json")
TOL = 1e-12                        # float64 flag threshold for |zeta| > 1 (decided in mpmath when |zeta| - 1 < 1e-9)

S = json.load(open(COEF))
NAMES = ("E", "P", "W1", "W0", "Wm", "Wd")


def pv(c, z):
    r = np.zeros_like(z, dtype=complex) if isinstance(z, np.ndarray) else 0j
    for v in reversed(c):
        r = r * z + v
    return r


def coeffs_at(zL):
    return {k: pv(S[k], zL) for k in NAMES}


def roots_max(C, zL, zN):
    a = C["E"] - zN * C["W1"] - zN * (zL + zN) * C["Wd"]
    b = -(C["P"] + zN * C["W0"])
    c = -zN * C["Wm"]
    disc = np.sqrt(b * b - 4 * a * c + 0j)
    sg = np.where(np.real(np.conj(b) * disc) >= 0, 1.0, -1.0)
    q = -0.5 * (b + sg * disc)
    r1 = q / a
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(q != 0, c / q, 0.0)
    return np.maximum(np.abs(r1), np.abs(r2))


def a_zeros(C, zL):
    # a(zN) = -Wd zN^2 - (W1 + zL Wd) zN + E
    return np.roots([-C["Wd"], -(C["W1"] + zL * C["Wd"]), C["E"]])


YPOS = np.concatenate([[0.0], np.logspace(-6, 7, 6501)])
YALL = np.concatenate([-YPOS[::-1][:-1], YPOS])


def mp_rho(zL, zN, dps=50):
    with mp.workdps(dps):
        zL, zN = mp.mpc(zL), mp.mpc(zN)
        C = {k: X.pval([mp.mpf(v) for v in S[k]], zL) for k in NAMES}
        a = C["E"] - zN * C["W1"] - zN * (zL + zN) * C["Wd"]
        b = -(C["P"] + zN * C["W0"])
        c = -zN * C["Wm"]
        d = mp.sqrt(b * b - 4 * a * c)
        return max(abs((-b + d) / (2 * a)), abs((-b - d) / (2 * a)))


def scan(zL, ys=YALL):
    C = coeffs_at(zL)
    rho = roots_max(C, zL, 1j * ys)
    i = int(np.nanargmax(rho))
    za = a_zeros(C, zL)
    out = {"rho_im_max": float(rho[i]), "y_at_max": float(ys[i]),
           "a_zero_min_re": float(np.min(np.real(za))) if len(za) else None,
           "EWd": complex(C["Wd"]), "PE": complex(C["P"] / C["E"]), "finite": bool(np.all(np.isfinite(rho)))}
    # decide borderline points in mpmath
    bad = np.where(rho > 1 + TOL)[0]
    border = np.where((rho > 1 - 1e-9) & (rho <= 1 + TOL))[0]
    mp_viol = []
    for j in list(bad[:50]) + list(border[:: max(1, len(border) // 40)][:40]):
        r = mp_rho(zL, 1j * ys[j])
        if r > 1 + mp.mpf(10) ** -30 and ys[j] != 0:
            mp_viol.append((float(ys[j]), float(r - 1)))
    out["n_float_viol"] = int(len(bad))
    out["mp_viol"] = mp_viol[:10]
    out["n_mp_viol"] = len(mp_viol)
    return out


def lhp_grid_max(zL, n=140):
    re = np.concatenate([[0.0], -np.logspace(-4, 6, n)])
    im = np.concatenate([-np.logspace(-4, 6, n)[::-1], [0.0], np.logspace(-4, 6, n)])
    ZR, ZI = np.meshgrid(re, im)
    C = coeffs_at(zL)
    rho = roots_max(C, zL, ZR + 1j * ZI)
    return float(np.nanmax(rho))


def main():
    rep = {"version": "x4n-v1", "coef_file_sha256": X.sha256_file(COEF), "tol": TOL,
           "y_grid": "0 and +-logspace(-6,7,6501)"}
    # ---------------------------------------------------------------- real z_L
    zLr = np.concatenate([[0.0], -np.logspace(-6, 4, 801)])
    rows = []
    for zL in zLr:
        r = scan(zL)
        r["zL"] = float(zL)
        rows.append(r)
    rho = np.array([r["rho_im_max"] for r in rows])
    rep["real_zL"] = {
        "n": len(rows),
        "max_rho_over_all_zL_excluding_0": float(np.max(rho[1:])),
        "rho_at_0": float(rho[0]),
        "any_float_violation": int(sum(r["n_float_viol"] for r in rows)),
        "any_mp_violation": int(sum(r["n_mp_viol"] for r in rows)),
        "violations": [(r["zL"], r["mp_viol"]) for r in rows if r["n_mp_viol"]][:20],
        "a_zero_min_re_over_all": float(np.min([r["a_zero_min_re"] for r in rows])),
        "EWd_min_abs": float(np.min([abs(r["EWd"]) for r in rows])),
        "monotone_nonincreasing_in_|zL|": bool(np.all(np.diff(rho) <= 1e-13)),
        "max_increase": float(np.max(np.diff(rho))),
        "where_increase": [(float(zLr[i]), float(zLr[i + 1]), float(rho[i]), float(rho[i + 1]))
                           for i in np.where(np.diff(rho) > 1e-13)[0][:20]],
        "table": [(r["zL"], r["rho_im_max"], r["y_at_max"], abs(r["PE"])) for r in rows
                  if r["zL"] in (0.0,) or any(abs(r["zL"] - v) < 1e-9 * max(1, abs(v)) for v in
                                              (-0.1, -1.0, -3.0, -10.0, -30.0, -100.0, -1e3, -1e4))],
    }
    # plan's quoted table values at specific zL (exact points, not grid neighbours)
    plan_pts = [0.0, -0.1, -1.0, -3.0, -10.0, -30.0, -100.0, -1e3, -1e4]
    rep["real_zL_plan_points"] = []
    for zL in plan_pts:
        r = scan(zL)
        rep["real_zL_plan_points"].append({"zL": zL, "rho_im_max": r["rho_im_max"], "y_at_max": r["y_at_max"],
                                           "lhp_grid_max": lhp_grid_max(zL), "n_mp_viol": r["n_mp_viol"]})
    # near-origin sign at zL = 0 in mpmath: |zeta(iy)| - 1
    rep["zL0_small_y_mp_|zeta|-1"] = [(y, float(mp_rho(0, 1j * y) - 1)) for y in
                                      (1e-4, 1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0)]
    # independent LHP grid check on a subset
    sub = zLr[:: 40]
    gm = [(float(z), lhp_grid_max(z)) for z in sub]
    rep["lhp_grid_check"] = {"n": len(gm), "max_over_subset_excl_0": float(max(v for z, v in gm if z != 0)),
                             "consistent_with_axis_scan": bool(all(
                                 v <= rows[int(np.where(zLr == z)[0][0])]["rho_im_max"] + 1e-9 for z, v in gm))}
    # |P/E(zL)| monotonicity (the zN = 0 slice)
    pe = np.abs([r["PE"] for r in rows])
    rep["PE_abs_monotone"] = bool(np.all(np.diff(pe) <= 1e-15))
    i_neg = np.where(np.real([r["PE"] for r in rows]) < 0)[0]
    rep["PE_negative_range_zL"] = [float(zLr[i_neg[0]]), float(zLr[i_neg[-1]])] if len(i_neg) else None

    # ---------------------------------------------------------------- complex z_L in (and just beyond) the wedge
    angs = [0, 10, 20, 30, 40, 50, 60, 70, 75, 80, 85, 87, 88, 88.5, 88.8, 88.83, 89.0, 89.5, 90.0]
    rads = np.logspace(-6, 4, 201)
    cx = []
    for ang in angs:
        th = np.deg2rad(ang)
        rr = []
        for r in rads:
            zL = r * (-np.cos(th) + 1j * np.sin(th))
            s = scan(zL)
            rr.append((float(r), s["rho_im_max"], s["y_at_max"], s["n_mp_viol"], s["a_zero_min_re"], abs(s["PE"])))
        rhos = np.array([v[1] for v in rr])
        nz = rhos[1:]
        cx.append({"angle_deg_from_neg_real": ang, "max_rho": float(np.max(rhos)),
                   "argmax_r": rr[int(np.argmax(rhos))][0], "y_at_max": rr[int(np.argmax(rhos))][2],
                   "n_mp_viol_points": int(sum(1 for v in rr if v[3])),
                   "min_a_zero_re": float(min(v[4] for v in rr)),
                   "max_|PE|": float(max(v[5] for v in rr)),
                   "monotone_in_r": bool(np.all(np.diff(rhos) <= 1e-13)),
                   "max_increase": float(np.max(np.diff(rhos))),
                   "first_viol": next(((v[0], v[1], v[2]) for v in rr if v[3]), None),
                   "rows_sample": [(v[0], v[1]) for v in rr[::20]]})
    rep["complex_zL"] = cx
    with open(os.path.join(OUT, "x4_d_stability.json"), "w") as f:
        json.dump(rep, f, indent=1, default=str)
    # full real-axis rows for plotting (helper S2)
    with open(os.path.join(OUT, "x4_d_real_rows.json"), "w") as f:
        json.dump([{"zL": r["zL"], "rho": r["rho_im_max"], "y": r["y_at_max"], "absPE": abs(r["PE"])} for r in rows],
                  f)
    short = dict(rep)
    short["complex_zL"] = [{k: v for k, v in c.items() if k != "rows_sample"} for c in cx]
    print(json.dumps(short, indent=1, default=str))


if __name__ == "__main__":
    main()
