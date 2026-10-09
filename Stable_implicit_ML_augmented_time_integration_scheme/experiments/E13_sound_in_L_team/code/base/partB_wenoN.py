"""E9 Part B extension (found while running C4): what N really carries for a sound wave once L_ac is in L.
With L_ac built from 6th-order central differences, J - L_ac on a sound wave of angle theta = 2 pi / n is WENO5's
dissipation: z_N = -Re G(theta) * CFL_ac (linear-weight limit, real, negative), while z_L = -i sigma6(theta) CFL_ac.
At the grid scale (n -> 2) Re G -> 16/15 and sigma6 -> 0, so |z_N| ~ 1.07 CFL_ac: acoustic-scale stiffness left in N,
outside the |zN| <= 3 range of B2/B3.  This scans, for CFL_ac in (0, 50], over all theta in (0, pi]:
min Re mu, min |a|, max rho, and the CFL_ac thresholds where Re mu <= 0 and rho > 1 first occur.
Also: the same with the measured nonlinear WENO5-Z symbols at n = 3, 4 (C2, amplitude 1e-4)."""
import json
import os

import numpy as np

import bc_common as B


def coeffs(zL, zN):
    ww = B.weights(zL)
    return (1.0 - ww["Wnp1"] * zN - ww["Wd"] * zN * (zL + zN), ww["R"] + ww["Wn"] * zN, ww["Wnm1"] * zN)


def rho(zL, zN):
    a, b, c = coeffs(zL, zN)
    d = np.sqrt(b * b + 4 * a * c)
    return np.maximum(np.abs((b + d) / (2 * a)), np.abs((b - d) / (2 * a)))


th = np.linspace(1e-4, np.pi, 40001)
s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
cst = {-2: 2 / 60, -1: -13 / 60, 0: 47 / 60, 1: 27 / 60, 2: -3 / 60}
G = sum(v * np.exp(1j * k * th) for k, v in cst.items()) * (1 - np.exp(-1j * th))
cfls = np.concatenate([np.linspace(0.1, 10, 991), np.linspace(10.05, 50, 800)])
rows = []
first_mu, first_rho = None, None
for C in cfls:
    zL = -1j * s6 * C
    zN = -G.real * C
    a, _, _ = coeffs(zL, zN)
    r = rho(zL, zN)
    i = int(np.argmin(a.real))
    j = int(np.argmax(r))
    rows.append({"CFL_ac": float(C), "min_Re_mu": float(a.real[i]), "theta_at_min": float(th[i]),
                 "n_at_min": float(2 * np.pi / th[i]), "zL_at_min": float(zL[i].imag), "zN_at_min": float(zN[i]),
                 "min_abs_a": float(np.abs(a).min()), "max_rho": float(r.max()), "n_at_max_rho": float(2 * np.pi / th[j])})
    if first_mu is None and a.real.min() <= 0:
        first_mu = float(C)
    if first_rho is None and r.max() > 1 + 1e-12:
        first_rho = float(C)
pick = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 46, 50]
tab = [min(rows, key=lambda q: abs(q["CFL_ac"] - p)) for p in pick]
# measured nonlinear WENO5-Z symbols (C2) at n = 3, 4, if present
meas = {}
p = os.path.join(B.RES, "partC_C1_C2_C3_C5.json")
if os.path.exists(p):
    c2 = {r["n"]: r for r in json.load(open(p))["C2"]["rows"]}
    for n in (3, 4, 5, 6):
        r = c2[n]
        out_n = []
        for C in (1, 2, 3, 5, 9, 18, 46):
            zL = -1j * r["sigma6"] * C
            zN = (r["f1d_wenoz_Re"] - 1j * (r["f1d_wenoz_Im"] - r["sigma6"])) * C
            a, _, _ = coeffs(np.array(zL), np.array(zN))
            out_n.append({"CFL_ac": C, "zN": [float(np.real(zN)), float(np.imag(zN))], "Re_mu": float(np.real(a)),
                          "rho": float(rho(np.array(zL), np.array(zN)))})
        meas[str(n)] = out_n
out = {"doc": __doc__, "first_CFL_ac_with_Re_mu_le_0": first_mu, "first_CFL_ac_with_rho_gt_1": first_rho,
       "table": tab, "measured_wenoz_n3_6": meas}
B.dump("partB_wenoN.json", out)
print("first Re mu <= 0 at CFL_ac", first_mu, "; first rho > 1 at CFL_ac", first_rho)
for t in tab:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()})
for n, v in meas.items():
    print(n, [(q["CFL_ac"], round(q["Re_mu"], 3), round(q["rho"], 4)) for q in v])
