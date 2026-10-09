"""E9 Part E-a, scalar model: L_euler (flux Jacobian WITH the local velocity, 6th-order central D) in L.
Each characteristic family (speed a in {u - c, u, u + c}) at angle theta = 2 pi / n, CFL_a = |a| dt / dx:
    z_L = x_h - i sign(a) sigma6(theta) CFL_a          (pure dispersion of the central D, plus heat x_h)
    z_N = -Re G(theta) CFL_a + delta                   (WENO5 linear-limit dissipation, real < 0, + remainder)
Production weights (option B) imported.  Grid: x_h in [-100, 0], y_L = sigma6 CFL_a in [-100, 100] (all theta),
remainder delta in {0} U {r e^{i phi}: r in {0.1, 0.3, 1}, 24 directions}.  Variant: the measured nonlinear WENO5-Z
symbols (n = 3..32, amplitude 1e-4, from the part-C dispersion run) in place of the linear limit.
Mach enters only through CFL_a = (|u| + c) dt/dx for the fastest family, so a boundary in CFL_a converts to acoustic
CFL as CFL_ac = CFL_a / (1 + Ma)."""
import json
import os

import numpy as np

import ewlib as L

B = L.B
RES = os.path.join(B.E9, "results", "partE")


def coeffs(zL, zN):
    w = B.weights(zL)
    return (1.0 - w["Wnp1"] * zN - w["Wd"] * zN * (zL + zN), w["R"] + w["Wn"] * zN, w["Wnm1"] * zN)


def rho_mu(zL, zN):
    a, b, c = coeffs(zL, zN)
    d = np.sqrt(b * b + 4 * a * c)
    return np.maximum(np.abs((b + d) / (2 * a)), np.abs((b - d) / (2 * a))), a


th = np.linspace(1e-3, np.pi, 1500)
s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
cst = {-2: 2 / 60, -1: -13 / 60, 0: 47 / 60, 1: 27 / 60, 2: -3 / 60}
ReG = (sum(v * np.exp(1j * k * th) for k, v in cst.items()) * (1 - np.exp(-1j * th))).real
XH = np.array([0, -0.1, -0.5, -1, -2, -5, -10, -22, -50, -100.0])
CFLS = np.concatenate([np.linspace(0.05, 12, 240), np.linspace(12.2, 64, 120)])
DELTAS = [0j] + [r * np.exp(1j * p) for r in (0.1, 0.3, 1.0) for p in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
out = {"doc": __doc__, "per_remainder": {}, "boundary": {}}
for r_lab, dset in (("delta=0", [0j]), ("|delta|<=0.1", [d for d in DELTAS if abs(d) <= 0.1 + 1e-12]),
                    ("|delta|<=0.3", [d for d in DELTAS if abs(d) <= 0.3 + 1e-12]),
                    ("|delta|<=1", DELTAS)):
    worst_rho, worst_mu, at_rho, at_mu = -1, np.inf, None, None
    bnd = {}
    for xh in XH:
        first = None
        for C in CFLS:
            for sgn in (+1, -1):
                zL = xh - 1j * sgn * s6 * C
                keep = np.abs(s6 * C) <= 100
                for d in dset:
                    zN = -ReG * C + d
                    r, a = rho_mu(zL[keep], zN[keep])
                    i, j = int(np.argmax(r)), int(np.argmin(a.real))
                    if r[i] > worst_rho:
                        worst_rho, at_rho = float(r[i]), {"x_h": xh, "CFL_a": C, "n": float(2 * np.pi / th[keep][i]),
                                                          "delta": [d.real, d.imag]}
                    if a.real[j] < worst_mu:
                        worst_mu, at_mu = float(a.real[j]), {"x_h": xh, "CFL_a": C, "n": float(2 * np.pi / th[keep][j]),
                                                             "delta": [d.real, d.imag]}
                    if first is None and a.real.min() <= 0:
                        first = float(C)
        bnd[str(xh)] = first
    out["per_remainder"][r_lab] = {"max_rho": worst_rho, "at": at_rho, "min_Re_mu": worst_mu, "at_mu": at_mu}
    out["boundary"][r_lab] = {"first_CFL_a_with_Re_mu_le_0_per_x_h": bnd,
                              "as_acoustic_CFL (x_h=0) for Ma=0/0.05/0.3/0.9":
                                  [bnd["0.0"] / (1 + m) if bnd["0.0"] else None for m in (0, 0.05, 0.3, 0.9)]}
    print(r_lab, out["per_remainder"][r_lab], out["boundary"][r_lab], flush=True)

# measured nonlinear WENO5-Z symbols (sound wave amplitude 1e-4, part C)
c2 = json.load(open(os.path.join(B.RES, "partC_C1_C2_C3_C5.json")))["C2"]["rows"]
meas = []
for r in c2:
    for C in (1, 2, 3, 5, 8, 9, 12, 18, 30, 46, 64):
        for xh in (0.0, -0.5, -2.0):
            zL = xh - 1j * r["sigma6"] * C
            zN = (r["f1d_wenoz_Re"] + 1j * (r["sigma6"] - r["f1d_wenoz_Im"])) * C
            rr, a = rho_mu(np.array([zL]), np.array([zN]))
            meas.append({"n": r["n"], "CFL_a": C, "x_h": xh, "rho": float(rr[0]), "Re_mu": float(a.real[0])})
mx = max(meas, key=lambda q: q["rho"])
mn = min(meas, key=lambda q: q["Re_mu"])
out["measured_wenoz"] = {"max_rho": mx, "min_Re_mu": mn,
                         "first_CFL_with_Re_mu_le_0": min((q["CFL_a"] for q in meas if q["Re_mu"] <= 0), default=None),
                         "rows_n3_n4_xh0": [q for q in meas if q["n"] in (3, 4) and q["x_h"] == 0.0]}
print("measured:", out["measured_wenoz"]["max_rho"], out["measured_wenoz"]["min_Re_mu"],
      out["measured_wenoz"]["first_CFL_with_Re_mu_le_0"])
json.dump(out, open(os.path.join(RES, "partE_a_scalar.json"), "w"), indent=1, default=str)
