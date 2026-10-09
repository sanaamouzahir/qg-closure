"""E7b checks 2 and 3 plus the coordinator addendum (z_L = 0 claims), laptop CPU, numpy only.

    python e7b_weights.py   # check 1 (writes results/e7b_weights.json)
    python e7b_run.py       # everything else

Inputs: results/e7b_weights.json; results/inputs/E6b_W3b_entry_from_ORCD.json (E6b W3b gate entry, fetched read-only
from /orcd/pool/005/sanaamz/E6b/results/entries/W3b.json; it carries the measured spectra: per case, grid and
multiple the extreme heat eigenvalue z_L and the 10 largest Ritz values z_N of the flow Jacobian J_E, from the E2/E4
M4 entries or the E6b SPEC entry; 30x = 1.5 x 20x).
Population statement (lesson L001): every 'measured-spectra' number is over the mode family of the E6b gate,
{(s^2 z_L, s z_N,j): j = 1..10, s in 200 points of [0.005, 1]} for one case, grid and multiple, unless stated.
Stability criterion: rho <= 1 + 1e-6 (spec).  Window = largest r with rho <= 1 + 1e-6 on the whole segment [0, r]
along a ray z_N = r e^{i theta}, theta = 90 deg (imaginary axis) ... 180 deg (negative real axis = flow axis);
sector window = min over theta in [90, 180] deg.
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e7b_core as K   # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "results")
FIG = os.path.join(RES, "figs")
os.makedirs(FIG, exist_ok=True)
NUMS = K.numerators(json.load(open(os.path.join(RES, "e7b_weights.json"))))
W3B = json.load(open(os.path.join(RES, "inputs", "E6b_W3b_entry_from_ORCD.json")))["row"]
TOL = 1e-6
S_GRID = np.linspace(0.005, 1.0, 200)
MAP_SCHEMES = ("refitA", "optB", "exact", "runWd", "running")
OUT = {"population": __doc__}


def fin(v):
    v = float(v)
    assert np.isfinite(v), v
    return v


# ---------------------------------------------------------------------------------- consistency checks
def consistency():
    out = {}
    # (i) E6b W3b window map reproduced with the imported production step (tolerance 1e-9 as in E6b)
    def win(s, zL, tol, zmax=40.0, n=40001):
        res = []
        for ax in (1j, -1.0):
            zs = np.linspace(0.0, zmax, n)
            r = K.rho(s, np.full(n, zL), ax * zs, NUMS)
            bad = np.where(r > 1 + tol)[0]
            bad = bad[bad > 0]
            res.append(">%g" % zmax if bad.size == 0 else round(float(zs[bad[0] - 1]), 3))
        return res
    wrep = {}
    for k, v in W3B["c_window"].items():
        mine = win("running", float(k), 1e-9)
        stored = [x if isinstance(x, str) else round(x, 3) for x in v["new_imag_real"]]
        mine_old = win("e6base", float(k), 1e-9)
        stored_old = [x if isinstance(x, str) else round(x, 3) for x in v["old_imag_real"]]
        wrep[k] = {"mine": mine, "stored_E6b": stored, "mine_e6base": mine_old, "stored_E6b_old": stored_old}
        assert mine == stored and mine_old == stored_old, (k, mine, stored, mine_old, stored_old)
    out["E6b_window_map_reproduced"] = wrep
    # (ii) E6b measured-spectra mode-model rho reproduced (running = 'new', E6 baseline = 'old')
    worst = 0.0
    for key, rec in W3B["b_measured"].items():
        zL, zNs = rec["z_L"], [complex(a, b) for a, b in rec["z_N"]]
        for nm, sch in (("new", "running"), ("old", "e6base")):
            r = max(float(K.rho(sch, S_GRID ** 2 * zL, S_GRID * z, NUMS).max()) for z in zNs)
            worst = max(worst, abs(r / rec[nm]["rho_mode_model"] - 1))
    assert worst < 1e-9, worst
    out["E6b_measured_rho_reproduced_worst_rel"] = worst
    # (iii) the spec's 'rho ~ 18 at z_L = -22' with today's W_d in the checked scheme
    zN = -np.linspace(0, 50, 50001)
    r = K.rho("runWd", np.full(zN.size, -22.0), zN, NUMS)
    w1, wd = K.weights_over_E("runWd", np.array(-22.0), NUMS)
    mu = 1 - w1 * zN - wd * zN * (-22.0 + zN)
    i0 = int(np.where(np.diff(np.sign(mu)) != 0)[0][0])
    zc = zN[i0] - mu[i0] * (zN[i0 + 1] - zN[i0]) / (mu[i0 + 1] - mu[i0])
    out["rho18_check"] = {
        "W_{n+1}(-22)": fin(w1), "W_d(-22) today": fin(wd),
        "inner coefficient 1 - W_{n+1} z_N - W_d z_N (z_L + z_N) crosses zero at z_N": fin(zc),
        "rho at z_N = -9, -9.25, -9.5, -10, -12": [fin(K.rho("runWd", -22.0, z, NUMS)) for z in
                                                 (-9.0, -9.25, -9.5, -10.0, -12.0)],
        "max rho on z_N in [-50, 0], step 1e-3": fin(r.max()), "argmax z_N": fin(zN[r.argmax()]),
        "first z_N with rho > 1 (flow axis window)": fin(zN[np.where(r > 1 + TOL)[0][0]]),
        "note": "rho is unbounded at the zero crossing (pole of the step); the value '18' is reached on both sides "
                "of the crossing (e.g. z_N = -9.25), so it is a sampled value near the pole, not a plateau. E6b's "
                "measured-spectra entry heater 128^3 20x has rho = 18.12 for the E6 baseline step (AB2, old top rung), "
                "a different scheme with the same number.",
        "E6b heater_128_x20 old rho": W3B["b_measured"]["heater_Q1a_128_x20"]["old"]["rho_mode_model"]}
    # (iv) RK3 windows on its own stability polynomial (reference numbers for the addendum)
    R3 = lambda z: np.abs(1 + z + z * z / 2 + z ** 3 / 6)
    xs = np.linspace(0, 4, 400001)
    out["RK3_window"] = {"negative_real": fin(xs[np.where(R3(-xs) > 1 + 1e-12)[0][0] - 1]),
                         "imaginary": fin(xs[np.where(R3(1j * xs) > 1 + 1e-12)[0][0] - 1]),
                         "sqrt3": float(np.sqrt(3))}
    return out


# ---------------------------------------------------------------------------------- check 2: windows / maps
R_GRID = np.concatenate([np.arange(0, 5, 0.002), np.arange(5, 20, 0.01), np.arange(20, 100.0001, 0.05)])
TH = np.deg2rad(np.arange(90, 181, 1.0))
ZL_GRID = np.unique(np.concatenate([-np.arange(0, 101, 1.0), [-0.5, -5.5, -11.0, -22.0]]))[::-1]


def radius_map(s):
    """R[zL, theta] = largest r with rho <= 1 + TOL on [0, r] along the ray; R_GRID[-1] reported as '>100'."""
    R = np.zeros((ZL_GRID.size, TH.size))
    for i, zL in enumerate(ZL_GRID):
        Z = R_GRID[None, :] * np.exp(1j * TH)[:, None]
        r = K.rho(s, np.full(Z.shape, zL), Z, NUMS)
        bad = r > 1 + TOL
        bad[:, 0] = False
        first = np.where(bad.any(axis=1), bad.argmax(axis=1), R_GRID.size)
        R[i] = np.where(first < R_GRID.size, R_GRID[np.maximum(first - 1, 0)], np.inf)
    return R


def fmt_r(v):
    return ">100" if not np.isfinite(v) else round(float(v), 3)


def check2():
    out = {"radius_maps": {}, "windows": {}}
    maps = {}
    for s in MAP_SCHEMES:
        R = radius_map(s)
        maps[s] = R
        np.save(os.path.join(RES, "check2_radius_map_%s.npy" % s), R)
        out["windows"][s] = {}
        for zL in (0.0, -0.5, -1.0, -2.0, -5.0, -11.0, -22.0, -50.0, -100.0):
            i = int(np.argmin(abs(ZL_GRID - zL)))
            row = R[i]
            out["windows"][s]["%g" % zL] = {"flow_axis": fmt_r(row[-1]), "imaginary_axis": fmt_r(row[0]),
                                           "sector": fmt_r(row.min()),
                                           "sector_worst_angle_deg": float(np.rad2deg(TH[int(row.argmin())]))}
        out["radius_maps"][s] = {"min_over_all_zL_and_theta": fmt_r(R.min()),
                                 "fraction_of_(zL,theta)_cells_stable_to_100": float(np.isinf(R).mean())}
    np.save(os.path.join(RES, "check2_zL_grid.npy"), ZL_GRID)
    with open(os.path.join(RES, "check2_windows.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scheme", "z_L", "flow_axis", "imaginary_axis", "sector", "sector_worst_angle_deg"])
        for s, d in out["windows"].items():
            for zL, v in d.items():
                w.writerow([s, zL, v["flow_axis"], v["imaginary_axis"], v["sector"], v["sector_worst_angle_deg"]])
    # radius-map figure: log10 R (signed around R = 1), seismic; inf -> 100
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(MAP_SCHEMES), figsize=(4 * len(MAP_SCHEMES), 4), constrained_layout=True,
                            sharey=True)
    for ax, s in zip(axs, MAP_SCHEMES):
        im = ax.imshow(np.log10(np.minimum(maps[s], 100.0)).T, origin="lower", aspect="auto", cmap="seismic",
                       vmin=-2, vmax=2, extent=[ZL_GRID[0], ZL_GRID[-1], 90, 180], interpolation="gaussian")
        ax.set_xlabel("z_L")
    axs[0].set_ylabel("direction of z_N (deg)")
    fig.colorbar(im, ax=axs, label="log10 stable radius")
    fig.savefig(os.path.join(FIG, "check2_stable_radius_maps.png"), dpi=130)
    plt.close(fig)
    # rho maps in the z_N plane
    xr = np.linspace(-50, 2, 521)
    yi = np.linspace(0, 50, 501)
    Z = xr[None, :] + 1j * yi[:, None]
    for s in MAP_SCHEMES:
        fig, axs = plt.subplots(1, 4, figsize=(16, 4.3), constrained_layout=True, sharey=True)
        for ax, zL in zip(axs, (0.0, -5.0, -22.0, -100.0)):
            r = K.rho(s, np.full(Z.shape, zL), Z, NUMS)
            im = ax.imshow(np.log10(np.clip(r, 1e-3, 1e3)), origin="lower", cmap="seismic", vmin=-3, vmax=3,
                           extent=[xr[0], xr[-1], yi[0], yi[-1]], interpolation="gaussian")
            ax.contour(xr, yi, r, levels=[1 + TOL], colors="k", linewidths=0.7)
            ax.set_aspect("equal")
            ax.set_xlabel("Re z_N")
        axs[0].set_ylabel("Im z_N")
        fig.colorbar(im, ax=axs, label="log10 rho")
        fig.savefig(os.path.join(FIG, "check2_rho_zN_plane_%s.png" % s), dpi=110)
        plt.close(fig)
    # user claim on the exact-weight row
    claim = {}
    th_all = np.deg2rad(np.arange(0, 360, 0.5))
    rr = np.concatenate([np.arange(0, 100, 0.01), np.arange(100, 1000, 1.0)])
    Zr = rr[None, :] * np.exp(1j * th_all)[:, None]
    for s in ("exact", "refitA", "optB"):
        r0 = K.rho(s, np.zeros(Zr.shape), Zr, NUMS)
        lhp = np.cos(th_all) <= 1e-12
        claim[s] = {"zL=0: max rho over the closed left half z_N plane, |z_N| <= 1000": fin(r0[lhp].max()),
                    "zL=0: max rho over every direction, |z_N| <= 1000 (incl. right half plane)": fin(r0.max()),
                    "zL=0: rho <= 1 + 1e-6 in every left-half-plane direction": bool(r0[lhp].max() <= 1 + TOL)}
        rows = []
        xn = -np.linspace(0, 50, 5001)
        yn = np.linspace(-50, 50, 10001)
        for zL in np.concatenate([[0.0, -0.01, -0.05, -0.1, -0.5], -np.arange(1, 101, 1.0)]):
            rr_re = K.rho(s, np.full(xn.size, zL), xn, NUMS)
            rr_im = K.rho(s, np.full(yn.size, zL), 1j * yn, NUMS)
            rows.append({"z_L": float(zL), "max_rho_real_[-50,0]": fin(rr_re.max()),
                         "max_rho_imag_[-50i,50i]": fin(rr_im.max()),
                         "max_rho_real_|zN|>=1": fin(rr_re[xn <= -1].max()),
                         "max_rho_imag_|zN|>=1": fin(rr_im[abs(yn) >= 1].max()),
                         "e^{z_L}": float(np.exp(zL))})
        claim[s]["per_zL"] = rows
        claim[s]["worst_over_zL_in_[-100,-1]_real"] = max(r["max_rho_real_[-50,0]"] for r in rows if r["z_L"] <= -1)
        claim[s]["worst_over_zL_in_[-100,-1]_imag"] = max(r["max_rho_imag_[-50i,50i]"] for r in rows if r["z_L"] <= -1)
        claim[s]["zL_values_where_max_rho_>0.95"] = [r["z_L"] for r in rows if
                                                      max(r["max_rho_real_[-50,0]"], r["max_rho_imag_[-50i,50i]"]) > 0.95]
    out["claims_exact_row"] = claim
    return out


# ---------------------------------------------------------------------------------- measured spectra
def cases():
    for key, rec in W3B["b_measured"].items():
        yield key, rec["z_L"], [complex(a, b) for a, b in rec["z_N"]]


def check2_measured():
    rows = []
    for key, zL, zNs in cases():
        row = {"case": key, "z_L": zL, "max|z_N|": max(abs(z) for z in zNs)}
        for s in MAP_SCHEMES + ("e6base",):
            best, arg = -1, None
            for j, z in enumerate(zNs):
                r = K.rho(s, S_GRID ** 2 * zL, S_GRID * z, NUMS)
                i = int(r.argmax())
                if r[i] > best:
                    best, arg = float(r[i]), (j, float(S_GRID[i]))
            row[s] = fin(best)
            row[s + "_worst_mode"] = arg
        row["exact_solution_max|e^z|"] = max(float(np.abs(np.exp(S_GRID ** 2 * zL + S_GRID * z)).max()) for z in zNs)
        row["max Re z_N"] = max(z.real for z in zNs)
        rows.append(row)
    with open(os.path.join(RES, "check2_measured_spectra.csv"), "w", newline="") as fh:
        cols = ["case", "z_L", "max|z_N|", "max Re z_N", "exact_solution_max|e^z|"] + list(MAP_SCHEMES) + ["e6base"]
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])
    return rows


# ---------------------------------------------------------------------------------- GMRES on a normal operator
def gmres_iters(d, tol=1e-2, restart=None, cap=100, seed=0):
    """GMRES on diag(d) with b = random unit vector; returns iterations to ||r|| <= tol ||b|| (None if not reached
    within cap).  Restarted when restart is set (production: FGMRES(10), cap 100, tau_in 1e-2)."""
    rng = np.random.default_rng(seed)
    b = rng.standard_normal(d.size) + 1j * rng.standard_normal(d.size)
    b /= np.linalg.norm(b)
    x = np.zeros_like(b)
    it = 0
    hist = []
    m = restart or cap
    while it < cap:
        r = b - d * x
        beta = np.linalg.norm(r)
        V = [r / beta]
        H = np.zeros((m + 1, m), dtype=complex)
        for k in range(m):
            w = d * V[k]
            for jj in range(k + 1):
                H[jj, k] = np.vdot(V[jj], w)
                w = w - H[jj, k] * V[jj]
            for jj in range(k + 1):               # reorthogonalise
                c = np.vdot(V[jj], w)
                H[jj, k] += c
                w = w - c * V[jj]
            H[k + 1, k] = np.linalg.norm(w)
            e1 = np.zeros(k + 2, dtype=complex)
            e1[0] = beta
            y, *_ = np.linalg.lstsq(H[:k + 2, :k + 1], e1, rcond=None)
            res = np.linalg.norm(H[:k + 2, :k + 1] @ y - e1)
            it += 1
            hist.append(float(res))
            if res <= tol or it >= cap or H[k + 1, k] < 1e-14:
                x = x + np.array(V[:k + 1]).T @ y
                return (it if res <= tol else None), hist
            V.append(w / H[k + 1, k])
        x = x + np.array(V[:m]).T @ y
    return None, hist


def spectrum_stats(mu):
    ang = np.sort(np.angle(mu))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
    return {"Re_min": fin(mu.real.min()), "Re_max": fin(mu.real.max()), "Im_min": fin(mu.imag.min()),
            "Im_max": fin(mu.imag.max()), "abs_min": fin(np.abs(mu).min()), "abs_max": fin(np.abs(mu).max()),
            "in_open_half_plane_through_0": bool(gaps.max() > np.pi),
            "angular_span_deg": fin(np.rad2deg(2 * np.pi - gaps.max()))}


def check3():
    rows = []
    for key, zL, zNs in cases():
        c, st, g, mult = key.split("_")
        if c not in ("TGV", "blast") or mult not in ("x10", "x20"):
            continue
        zLs = np.concatenate([S_GRID ** 2 * zL for _ in zNs])
        zNf = np.concatenate([S_GRID * z for z in zNs])
        zNf = np.concatenate([zNf, np.conj(zNf)])     # real operator: conjugate pairs
        zLs = np.concatenate([zLs, zLs])
        row = {"case": key}
        w1, _ = K.weights_over_E("runWd", zLs, NUMS)
        mu_today = 1 - w1 * zNf
        row["today 1 - W_{n+1} z_N"] = spectrum_stats(mu_today)
        row["today_gmres10"], _ = gmres_iters(mu_today, restart=10)
        for s in ("refitA", "optB", "exact", "runWd"):
            w1, wd = K.weights_over_E(s, zLs, NUMS)
            mu = 1 - w1 * zNf - wd * zNf * (zLs + zNf)
            row[s] = spectrum_stats(mu)
            row[s + "_gmres10"], _ = gmres_iters(mu, restart=10)
            row[s + "_gmres_full"], _ = gmres_iters(mu, restart=None, cap=300)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------- addendum (z_L = 0)
def principal(a, b, zN):
    r1, r2 = K.roots(a, b)
    ez = np.exp(zN)
    return np.where(np.abs(r1 - ez) <= np.abs(r2 - ez), r1, r2)


def addendum():
    out = {}
    # (a) running version at z_L = 0
    y = np.array([1, 1.5, 2, 3, 5, 10, 20, 50.0])
    claim_a = [1.024, 1.23, 1.74, 4.1, 33, 1e3, 3e4, 3e6]
    out["a"] = {"|z_N|": y.tolist(), "claimed": claim_a}
    for s in ("running", "e6base"):
        zs = np.linspace(0, 10, 100001)
        rr = K.rho(s, np.zeros(zs.size), -zs, NUMS)
        ri = K.rho(s, np.zeros(zs.size), 1j * zs, NUMS)
        out["a"][s] = {"imag_axis_rho": [fin(v) for v in K.rho(s, 0 * y, 1j * y, NUMS)],
                       "dissipation_axis_window_tol1e-6": fin(zs[np.where(rr > 1 + TOL)[0][0] - 1]),
                       "advection_axis_window_tol1e-6": fin(zs[np.where(ri > 1 + TOL)[0][0] - 1]),
                       "advection_axis_window_tol1e-9": fin(zs[np.where(ri > 1 + 1e-9)[0][0] - 1])}
    # variant that reproduces the first claimed values: AB2 predictor, slope at u^P, NO top rung (manual model)
    def ab2_notop(zN, un, un1):
        uP = un + 1.5 * zN * un - 0.5 * zN * un1
        Nd = zN * zN * uP
        F = -Nd / 8 + un + 5 / 12 * zN * un - zN * un1 / 48
        return F / (1 - 29 / 48 * zN)
    a_, b_ = ab2_notop(1j * y, 1, 0), ab2_notop(1j * y, 0, 1)
    out["a"]["diagnostic_AB2_slope_at_uP_no_top_rung"] = [fin(v) for v in K.rho_ab(a_, b_)]
    # (b) checked scheme at z_L = 0 (all W_d variants share W_d(0) = -1/8, so one row)
    s = "optB"
    for sch in ("refitA", "exact", "runWd"):
        assert np.allclose(K.rho(sch, 0 * y, 1j * y, NUMS), K.rho(s, 0 * y, 1j * y, NUMS), rtol=1e-12)
    xd = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1, 1.5, 2, 3, 5, 10, 20, 50, 100, 1000.0])
    a, b = K.ab(s, 0 * xd, -xd, NUMS)
    out["b_dissipation"] = {"|z_N|": xd.tolist(), "rho": [fin(v) for v in K.rho_ab(a, b)],
                            "principal_root": [fin(v) for v in principal(a, b, -xd).real],
                            "e^{-x}": np.exp(-xd).tolist()}
    zs = np.linspace(1, 1e4, 2000001)
    out["b_dissipation"]["max rho for |z_N| >= 1 (to 1e4)"] = fin(K.rho(s, np.zeros(zs.size), -zs, NUMS).max())
    ya = np.array([0.5, 1, 1.5, 2, 3, 5, 10, 20, 50.0])
    a, b = K.ab(s, 0 * ya, 1j * ya, NUMS)
    p = principal(a, b, 1j * ya)
    out["b_advection"] = {"|z_N|": ya.tolist(), "rho": [fin(v) for v in K.rho_ab(a, b)],
                          "principal_|xi|": [fin(v) for v in np.abs(p)],
                          "phase_error_per_step_rad (arg xi - y)": [fin(v) for v in np.angle(p * np.exp(-1j * ya))],
                          "claimed_rho": [1.000, 1.000, 0.995, 0.979, 0.894, 0.67, 0.37, 0.19, 0.09],
                          "claimed_phase_0.5-3": [0, 0.004, 0.03, 0.10, 0.42]}
    # (c) inner operator on the advection axis
    yc = np.array([1, 2, 3, 5, 10, 20, 35.0])
    mu = 1 - (29 / 48) * (1j * yc) - (-1 / 8) * (1j * yc) * (1j * yc)
    out["c"] = {"y": yc.tolist(), "Re": mu.real.tolist(), "Im": mu.imag.tolist(), "abs": np.abs(mu).tolist(),
                "Re zero crossing y": float(np.sqrt(8.0)),
                "formula": "mu = 1 - W_{n+1}(0) z_N - W_d(0) z_N^2 with z_N = i y: 1 - y^2/8 - i (29/48) y"}
    gm = {}
    for ymax in (3.0, 5.0, 10.0, 20.0, 35.0):
        yy = np.linspace(-ymax, ymax, 1401)
        m_new = 1 - (29 / 48) * 1j * yy + yy ** 2 / 8 * (-1)
        m_old = 1 - (29 / 48) * 1j * yy
        it10, h10 = gmres_iters(m_new, restart=10, cap=100)
        itf, hf = gmres_iters(m_new, restart=None, cap=400)
        it10o, _ = gmres_iters(m_old, restart=10, cap=100)
        itfo, _ = gmres_iters(m_old, restart=None, cap=400)
        gm["%g" % ymax] = {"checked_gmres10_cap100": it10, "checked_rel_res_after_100": h10[-1],
                           "checked_full_gmres": itf, "today_gmres10": it10o, "today_full_gmres": itfo,
                           "checked_spectrum": spectrum_stats(m_new), "today_spectrum": spectrum_stats(m_old)}
    out["c_gmres"] = gm
    # (d) accumulated amplitude and phase over N steps
    d = {}
    for yv in (1.0, 1.5, 2.0):
        zN = 1j * yv
        rec = {}
        for sch in ("optB", "running", "e6base"):
            a, b = K.ab(sch, np.array(0.0), np.array(zN), NUMS)
            p = complex(principal(a, b, zN))
            u_prev, u = np.exp(-zN), 1.0 + 0j
            vals = {}
            for n in range(1, 101):
                u_prev, u = u, complex(a * u + b * u_prev)
                if n in (10, 50, 100):
                    vals[n] = {"|u_N|": abs(u), "phase_err_iterate_rad(wrapped)": float(np.angle(u * np.exp(-n * zN))),
                               "|xi_p|^N": abs(p) ** n, "N*phase_err_principal_rad": n * float(np.angle(p / np.exp(zN)))}
            rec[sch] = vals
        d["%g" % yv] = rec
    out["d"] = d
    return out


def main():
    OUT["consistency"] = consistency()
    print("consistency ok", flush=True)
    OUT["addendum"] = addendum()
    print("addendum ok", flush=True)
    OUT["check3"] = check3()
    print("check3 ok", flush=True)
    OUT["check2_measured"] = check2_measured()
    print("measured ok", flush=True)
    OUT["check2"] = check2()
    print("check2 ok", flush=True)
    with open(os.path.join(RES, "e7b_results.json"), "w", newline="\n") as fh:
        json.dump(OUT, fh, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())


if __name__ == "__main__":
    main()
