"""E9 Part B follow-up: where rho > 1.  The B2 scan found rho > 1 only for Im zN of the OPPOSITE sign to y_ac
(zN in the third quadrant with y_ac > 0, equivalently by conjugation zN in the second quadrant with y_ac < 0).
That pairing is physical: an acoustic wave travelling against the flow, z_L = +i k c dt, z_N ~ -i k |u| dt (Doppler),
with |zN| ~ Ma * y_ac.  This script maps the critical |zN| (smallest |zN| with rho > 1) against y_ac and x_h, on
the negative imaginary axis and over the third-quadrant sector, and the same for Re mu <= 0."""
import numpy as np

import bc_common as B


def coeffs(zL, zN):
    ww = B.weights(zL)
    return (1.0 - ww["Wnp1"] * zN - ww["Wd"] * zN * (zL + zN), ww["R"] + ww["Wn"] * zN, ww["Wnm1"] * zN)


def rho(zL, zN):
    a, b, c = coeffs(zL, zN)
    disc = np.sqrt(b * b + 4.0 * a * c)
    return np.maximum(np.abs((b + disc) / (2 * a)), np.abs((b - disc) / (2 * a)))


s = np.linspace(0.0, 3.0, 3001)[1:]
phis = np.linspace(np.pi, 1.5 * np.pi, 46)
ys = np.concatenate([np.linspace(0.05, 2.0, 40), np.linspace(2.1, 10.0, 80), np.linspace(10.5, 100.0, 180)])
out = {"note": __doc__, "rows": []}
for xh in (0.0, -0.5, -2.0, -5.0, -22.0, -100.0):
    for yv in ys:
        zL = xh + 1j * yv
        r_ax = rho(zL, -1j * s)
        bad_ax = np.where(r_ax > 1.0 + 1e-12)[0]
        sc_ax = float(s[bad_ax[0]]) if bad_ax.size else None
        zz = s[:, None] * np.exp(1j * phis[None, :])
        r_sec = rho(zL, zz)
        badm = (r_sec > 1.0 + 1e-12).any(axis=1)
        sc_sec = float(s[np.argmax(badm)]) if badm.any() else None
        a, _, _ = coeffs(zL, zz)
        mu_bad = (a.real <= 0).any(axis=1)
        smu = float(s[np.argmax(mu_bad)]) if mu_bad.any() else None
        out["rows"].append({"x_h": xh, "y_ac": float(yv), "scrit_imag_axis": sc_ax, "scrit_sector": sc_sec,
                            "max_rho_s3_axis": float(r_ax.max()), "smu_le0_sector": smu})
rows = out["rows"]
summ = {}
for xh in sorted(set(r["x_h"] for r in rows)):
    rr = [r for r in rows if r["x_h"] == xh]
    sc = [(r["y_ac"], r["scrit_sector"]) for r in rr if r["scrit_sector"] is not None]
    summ[str(xh)] = {"n_y_with_rho_gt1_within_absZN_le3": len(sc),
                     "min_scrit": min((v for _, v in sc), default=None),
                     "y_at_min_scrit": min(sc, key=lambda t: t[1])[0] if sc else None,
                     "min_ratio_scrit_over_y": min((v / y for y, v in sc), default=None),
                     "y_range_unstable": [min(y for y, _ in sc), max(y for y, _ in sc)] if sc else None}
out["summary"] = summ
# compact table at chosen y for the report (x_h = 0)
pick = [0.35, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 18.0, 30.0, 50.0, 100.0]
tab = []
for yv in pick:
    zL = 1j * yv
    r_ax = rho(zL, -1j * s)
    bad = np.where(r_ax > 1 + 1e-12)[0]
    zz = s[:, None] * np.exp(1j * phis[None, :])
    badm = (rho(zL, zz) > 1 + 1e-12).any(axis=1)
    tab.append({"y_ac": yv, "scrit_imag_axis": float(s[bad[0]]) if bad.size else None,
                "scrit_sector": float(s[np.argmax(badm)]) if badm.any() else None,
                "rho_at_zN=-0.3y_i (Mach 0.3 Doppler)": float(rho(zL, -0.3j * yv)) if 0.3 * yv <= 3 else None,
                "rho_at_zN=-1i": float(rho(zL, -1j)), "rho_at_zN=-2i": float(rho(zL, -2j))})
out["table_xh0"] = tab
B.dump("partB_region.json", out)
print(summ)
for t in tab:
    print(t)
