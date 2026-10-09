"""E9 Part B follow-up: B2/B3 statistics split by the sign of Im zN relative to y_ac >= 0.
  'same sign'     arg zN in [pi/2, pi]   (convective wave co-rotating with the acoustic one)
  'opposite sign' arg zN in [pi, 3pi/2]  (e.g. sound travelling against the flow: Doppler term of opposite sign)
For each half and |zN| <= 2 / <= 3: max rho, min Schur-Cohn margins (away from the origin), min |a|, fraction |a| < 1,
min Re mu.  Also for the real negative axis alone."""
import numpy as np

import bc_common as B


def coeffs(zL, zN):
    ww = B.weights(zL)
    return (1.0 - ww["Wnp1"] * zN - ww["Wd"] * zN * (zL + zN), ww["R"] + ww["Wn"] * zN, ww["Wnm1"] * zN)


xh = np.unique(np.concatenate([np.linspace(-100, 0, 101), -np.logspace(2, -3, 61), [0.0]]))
ya = np.unique(np.concatenate([np.linspace(0, 100, 101), np.logspace(-3, 2, 61), [0.0]]))
zL = (xh[None, :] + 1j * ya[:, None]).ravel()
r = np.concatenate([[1e-3, 1e-2, 0.05], np.linspace(0.1, 3.0, 30)])
sets = {"same_sign": np.linspace(np.pi / 2, np.pi, 19), "opposite_sign": np.linspace(np.pi, 1.5 * np.pi, 19),
        "real_negative_axis": np.array([np.pi]), "imag_axis_same": np.array([np.pi / 2]),
        "imag_axis_opposite": np.array([1.5 * np.pi])}
out = {}
for name, ph in sets.items():
    for rmax in (2.0, 3.0):
        rr = r[r <= rmax + 1e-12]
        zN = (rr[:, None] * np.exp(1j * ph[None, :])).ravel()
        a, b, c = coeffs(zL[:, None], zN[None, :])
        disc = np.sqrt(b * b + 4 * a * c)
        rho = np.maximum(np.abs((b + disc) / (2 * a)), np.abs((b - disc) / (2 * a)))
        A2 = np.abs(a) ** 2
        m1 = (A2 - np.abs(c) ** 2) / A2
        m2 = (A2 - np.abs(c) ** 2 - np.abs(np.conj(a) * b + c * np.conj(b))) / A2
        away = (np.abs(zL)[:, None] + np.abs(zN)[None, :]) > 1e-2

        def at(arr, fn):
            j = np.unravel_index(fn(arr), arr.shape)
            return {"value": float(arr[j]), "x_h": float(zL[j[0]].real), "y_ac": float(zL[j[0]].imag),
                    "zN": [round(float(zN[j[1]].real), 4), round(float(zN[j[1]].imag), 4)]}
        out["%s|zN|<=%g" % (name, rmax)] = {
            "max_rho": at(rho, np.argmax), "frac_rho_gt_1": float(np.mean(rho > 1 + 1e-12)),
            "min_SC_m1_away": at(np.where(away, m1, np.inf), np.argmin),
            "min_SC_m2_away": at(np.where(away, m2, np.inf), np.argmin),
            "min_abs_a": at(np.abs(a), np.argmin), "frac_abs_a_lt_1": float(np.mean(np.abs(a) < 1 - 1e-12)),
            "min_Re_mu": at(a.real, np.argmin)}
B.dump("partB_halves.json", out)
for k, v in out.items():
    print(k, {kk: (vv if not isinstance(vv, dict) else (round(vv["value"], 5), vv["x_h"], round(vv["y_ac"], 3),
                                                         vv["zN"])) for kk, vv in v.items()})
