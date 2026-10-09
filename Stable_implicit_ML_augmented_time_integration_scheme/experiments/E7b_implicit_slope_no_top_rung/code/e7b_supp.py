"""E7b supplementary checks (laptop CPU, numpy): explains two findings of e7b_run.py.

1. Refit A's rho = 68 on the Taylor-Green 64^3 30x spectrum: locate the mode, show it is a pole of the step
   (inner coefficient 1 - W_{n+1} z_N - W_d z_N (z_L + z_N) = 0 for a right-half-plane, physically growing z_N), and
   test whether any c4 in the admissible range (c4 < c4_crit) avoids it.  Same for today's W_d on the blast 64^3 30x.
2. Inner-operator eigenvalue on the decoupled flow modes of the measured spectra (z_L = 0, z = each Ritz z_N), heat-only
   preconditioner: mu = 1 - W_{n+1}(0) z_N - W_d(0) z_N^2 vs today's 1 - W_{n+1}(0) z_N.
Writes results/e7b_supp.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e7b_core as K   # noqa: E402
from e7b_run import NUMS, W3B, S_GRID, spectrum_stats, gmres_iters, RES   # noqa: E402

out = {}
Wj = json.load(open(os.path.join(RES, "e7b_weights.json")))
c_run = [float(c) for c in Wj["running_Wd_numerator"]]
c4crit = float(Wj["c4_critical"])


def worst(rec, nums_key, nums):
    zL = rec["z_L"]
    best = (-1, None)
    for j, (a, b) in enumerate(rec["z_N"]):
        z = complex(a, b)
        r = K.rho_ab(*K.ab_implicit(S_GRID ** 2 * zL, S_GRID * z, nums))
        i = int(r.argmax())
        if r[i] > best[0]:
            zLs, zNs = S_GRID[i] ** 2 * zL, S_GRID[i] * z
            E = K.pv(K.W.ECO, zLs)
            mu = (E - K.pv(K.W.WNP1, zLs) * zNs - K.pv(nums, zLs) * zNs * (zLs + zNs)) / E
            best = (float(r[i]), {"ritz_index": j, "z_N_ritz": [a, b], "s": float(S_GRID[i]), "z_L_mode": float(zLs),
                                  "z_N_mode": [zNs.real, zNs.imag], "inner_coefficient_mu": [mu.real, mu.imag]})
    return best


for case, key in (("TGV_TGVr_64_x30", "refitA"), ("TGV_TGVr_64_x20", "refitA"), ("blast_B2_64_x30", "runWd")):
    rec = W3B["b_measured"].get(case)
    if rec is None:      # 30x = 1.5 x 20x (E5 D16), as in E6b
        base = W3B["b_measured"][case.replace("x30", "x20")]
        rec = {"z_L": 1.5 * base["z_L"], "z_N": [[1.5 * a, 1.5 * b] for a, b in base["z_N"]]}
    r, info = worst(rec, key, NUMS[key])
    # fine s grid around the worst mode
    out["%s_%s" % (case, key)] = {"rho_on_E6b_s_grid": r, "worst_mode": info}
    sweep = {}
    for c4 in (c4crit * 1.0001, c4crit * 1.1, -7e-4, -1e-3, -59 / 50000, -2e-3):
        sweep["%.6g" % c4] = worst(rec, None, tuple(c_run) + (c4,))[0]
    sweep["option_B"] = worst(rec, None, NUMS["optB"])[0]
    sweep["today_Wd"] = worst(rec, None, NUMS["runWd"])[0]
    out["%s_%s" % (case, key)]["rho_vs_c4"] = sweep

# fine s scan for TGV 64^3 30x, refit A: rho is unbounded at the crossing
base = W3B["b_measured"]["TGV_TGVr_64_x20"]
zL30 = 1.5 * base["z_L"]
j = out["TGV_TGVr_64_x30_refitA"]["worst_mode"]["ritz_index"]
z30 = 1.5 * complex(*base["z_N"][j])
s = np.linspace(0.005, 1, 200001)
r = K.rho_ab(*K.ab_implicit(s ** 2 * zL30, s * z30, NUMS["refitA"]))
out["TGV_TGVr_64_x30_refitA"]["fine_s_scan"] = {"max_rho": float(r.max()), "at_s": float(s[r.argmax()]),
                                                "s_range_rho>1": [float(s[r > 1 + 1e-6].min()),
                                                                  float(s[r > 1 + 1e-6].max())]
                                                if (r > 1 + 1e-6).any() else None,
                                                "exact_|e^z|_max_on_ray": float(np.abs(np.exp(s ** 2 * zL30 + s * z30)).max())}

# 2. decoupled flow modes, inner operator at z_L = 0
dec = {}
for case, rec in W3B["b_measured"].items():
    c, st, g, m = case.split("_")
    if c not in ("TGV", "blast") or m not in ("x10", "x20"):
        continue
    z = np.array([complex(a, b) for a, b in rec["z_N"]])
    z = np.concatenate([z, np.conj(z)])
    z = np.concatenate([sv * z for sv in S_GRID])
    mu_new = 1 - (29 / 48) * z + (1 / 8) * z * z
    mu_old = 1 - (29 / 48) * z
    dec[case] = {"checked": spectrum_stats(mu_new), "today": spectrum_stats(mu_old),
                 "checked_gmres10": gmres_iters(mu_new, restart=10)[0], "today_gmres10": gmres_iters(mu_old, restart=10)[0],
                 "max|Im z_N|": float(np.abs(z.imag).max())}
out["decoupled_flow_modes_zL0_inner_operator"] = dec
with open(os.path.join(RES, "e7b_supp.json"), "w", newline="\n") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))
