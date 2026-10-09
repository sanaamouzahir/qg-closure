"""E27 B3 laptop checks of the Route-2 candidates (results/B/route2_focus.json): x -> 0 values, poles, sup errors (dense
grid, from the search), the rho-map (scalar model of the step, chord converged: [E - (EW1) zN - (EWd) zN (zL + zN)] u_{n+1}
= [P + (EWn) zN] u_n + (EWm) zN u_{n-1}; rho <= 1 + 1e-6 on zL in -[0, 0.5, 1..100 step 1, 150, 300, 600, 1000, 2000],
theta in [90, 180] deg step 1, |zN| <= 100 (option-B map, zL extended to 2000)), and the scalar Prothero-Robinson model.
-> results/B/b3_checks.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_design as B
cands = json.load(open(os.path.join(B.OUT, "route2_focus.json")))
run = {"E": list(B.W8.ECO), "P": list(B.W8.PCO), "nums": {"Wnp1": list(B.W8.WNP1), "Wn": list(B.W8.WN),
       "Wnm1": list(B.W8.WNM1), "Wd": list(B.W8.WD)}, "degs": "running"}
zLs = -np.array([0, 0.5] + list(range(1, 101)) + [150, 300, 600, 1000, 2000], dtype=float)
th = np.deg2rad(np.arange(90, 181, 1.0))
r = np.linspace(0, 100, 401)
pv = lambda c, z: np.polyval(np.asarray(c, dtype=float)[::-1], z)
out = []
for c in [run] + cands:
    e, P, n = c["E"], c["P"], c["nums"]
    worst, where = 0.0, None
    for zL in zLs:
        zN = (r[:, None] * np.exp(1j * th[None, :])).ravel()
        D = pv(e, zL) - pv(n["Wnp1"], zL) * zN - pv(n["Wd"], zL) * zN * (zL + zN)
        a = (pv(P, zL) + pv(n["Wn"], zL) * zN) / D
        b = pv(n["Wnm1"], zL) * zN / D
        disc = np.sqrt(a * a + 4 * b)
        rho = np.maximum(abs(0.5 * (a + disc)), abs(0.5 * (a - disc)))
        i = int(np.argmax(rho))
        if rho[i] > worst:
            worst, where = float(rho[i]), [float(zL), complex(zN[i]).real, complex(zN[i]).imag]
    x0 = {k: float(v[0]) for k, v in n.items()}
    rec = {"degs": c["degs"], "x0_values": x0, "rho_max": worst, "rho_max_at_zL_zN": where,
           "stable_map": worst <= 1 + 1e-6, "S_dense": c.get("check", {}).get("S"), "poles": c.get("poles")}
    out.append(rec)
    print(rec, flush=True)
json.dump(out, open(os.path.join(B.OUT, "b3_checks.json"), "w"), indent=1)
