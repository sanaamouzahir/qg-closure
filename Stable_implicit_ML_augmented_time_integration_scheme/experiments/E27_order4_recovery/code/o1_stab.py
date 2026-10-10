"""E27 O1: scalar stability map (option-B map extended to zL = -2000) and acoustic/imaginary direction for weight sets.
Model (chord converged): [E - (EW1) zN - (EWd) zN (zL + zN)] u_{n+1} = [P + (EWn) zN] u_n + (EWm) zN u_{n-1}.
Maps: (A) option-B map: zL in -[0, 0.5, 1..100, 150, 300, 600, 1000, 2000], zN = r e^{i th}, th 90..180 deg step 1,
r in [0, 100] (401 points); (B) imaginary direction: zN = i y, y in [0, 1000] (4001 points) for the same zL;
(C) fine scan near the origin |zL| <= 2, |zN| <= 2.  rho_max reported excluding the trivial root 1 at zL = zN = 0
(points with |zL| + |zN| < 1e-9).  Exact phi-weights evaluated where needed (o1_design.exact).
Usage: python o1_stab.py set1.json [set2.json ...]   (names 'running', 'exact' allowed)"""
import json
import sys

import numpy as np

import o1_design as D


def rho_set(S, zL, zN):
    if S == "exact":
        ex = D.exact(np.array([zL]) if zL != 0 else np.array([-1e-12]))
        R, W1, Wn, Wm, Wd = ex["ex"][0], ex["W"]["Wnp1"][0], ex["W"]["Wn"][0], ex["W"]["Wnm1"][0], ex["W"]["Wd"][0]
        e = 1.0
    else:
        e = D.pv(S["E"], zL)
        R, W1, Wn, Wm, Wd = (D.pv(S[k], zL) / e for k in ("P", "Wnp1", "Wn", "Wnm1", "Wd"))
    Dn = 1.0 - W1 * zN - Wd * zN * (zL + zN)
    a = (R + Wn * zN) / Dn
    b = Wm * zN / Dn
    disc = np.sqrt(a * a + 4 * b)
    return np.maximum(np.abs(0.5 * (a + disc)), np.abs(0.5 * (a - disc)))


def scan(S):
    zLs = -np.array([0, 0.5] + list(range(1, 101)) + [150, 300, 600, 1000, 2000], dtype=float)
    out = {}
    th = np.deg2rad(np.arange(90, 181, 1.0))
    r = np.linspace(0, 100, 401)
    zN = (r[:, None] * np.exp(1j * th[None, :])).ravel()
    best = (0, None)
    for zL in zLs:
        rh = rho_set(S, zL, zN)
        rh[np.abs(zN) + abs(zL) < 1e-9] = 0
        i = int(np.argmax(rh))
        if rh[i] > best[0]:
            best = (float(rh[i]), [float(zL), float(zN[i].real), float(zN[i].imag)])
    out["optionB_map"] = best
    y = np.linspace(0, 1000, 4001)
    best = (0, None)
    for zL in zLs:
        rh = rho_set(S, zL, 1j * y)
        rh[np.abs(y) + abs(zL) < 1e-9] = 0
        i = int(np.argmax(rh))
        if rh[i] > best[0]:
            best = (float(rh[i]), [float(zL), 0.0, float(y[i])])
    out["imaginary_zN"] = best
    best = (0, None)
    for zL in -np.linspace(0, 2, 81):
        zz = (np.linspace(0, 2, 201)[:, None] * np.exp(1j * th[None, :])).ravel()
        rh = rho_set(S, zL, zz)
        rh[np.abs(zz) + abs(zL) < 1e-9] = 0
        i = int(np.argmax(rh))
        if rh[i] > best[0]:
            best = (float(rh[i]), [float(zL), float(zz[i].real), float(zz[i].imag)])
    out["near_origin"] = best
    return out


if __name__ == "__main__":
    res = {}
    for a in sys.argv[1:]:
        if a == "running":
            S, n = D.running_set(), "running"
        elif a == "exact":
            S, n = "exact", "exact"
        else:
            d = json.load(open(a))
            S, n = d, d["name"]
        res[n] = scan(S)
        print(n, json.dumps(res[n]))
    json.dump(res, open(D.OUT + "/stability.json", "w", newline="\n"), indent=1)
