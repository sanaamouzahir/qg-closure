"""Part F answer check.  For every cell:
 (1) RK3 reference at the same final time (SSP-RK3, acoustic CFL 0.4, full WENO5-Z, same initial state at t = 0);
 (2) every variant's final state: error vs RK3 (relative to the reference perturbation |u_ref - u_bg|);
 (3) answer difference vs the best-converged variant of the SAME residual (chord/norm variants share G, so their
     converged answers must agree to the stopping tolerance), and vs the full-WENO5-Z residual where it converged;
 (4) the frozen-weight-residual variants vs each other (u_n vs predictor weights).
Writes results/partF/compare.json and tables.md (full per-cell tables of every combo)."""
import glob
import json
import os

import numpy as np

import stepF as SF

B, EU = SF.B, SF.EU
RES = os.path.join(B.E9, "results", "partF")
runs = {os.path.basename(p)[4:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "run_*.json")))}
src = open(os.path.join(SF.PBC, "partC4.py")).read().split("def march_wave")[0]
ns = {"__file__": os.path.join(SF.PBC, "partC4.py")}
exec(compile(src, "partC4.py", "exec"), ns)
wave_state = ns["wave_state"]
CELLS = ["rest_y0.35", "rest_y1", "rest_y2", "rest_y3.5", "rest_y7", "rest_y18", "flow_y1", "flow_y2", "flow_y3.5",
         "spot_c0.5", "spot_c1", "spot_c2"]


def init_and_T(cell):
    kind, val = cell.split("_")
    v = float(val[1:])
    if kind in ("rest", "flow"):
        N = 64; dx = 1.0 / N
        Uf = 0.3 if kind == "flow" else 0.0
        d = -1 if kind == "flow" else 1
        th = 2 * np.pi / 16
        s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
        dt = v / s6 * dx
        u0 = wave_state(N, dx, 0.0, Uf, d, 1e-4, 16)
        ubg = EU.cons(np.ones(N), Uf * np.ones(N), 0.6 * np.ones(N))
        smax = abs(Uf) + 1.0
    else:
        N = 128; dx = 1.0 / N
        x = (np.arange(N) + 0.5) * dx
        dt = v * dx / 0.3
        u0 = EU.cons(1 + 0.2 * np.exp(-(np.minimum(np.abs(x - 0.5), 1 - np.abs(x - 0.5)) / 0.05) ** 2),
                     0.3 * np.ones(N), 0.6 * np.ones(N))
        ubg = EU.cons(np.ones(N), 0.3 * np.ones(N), 0.6 * np.ones(N))
        smax = 1.3 * 1.2
    return u0, ubg, 20 * dt, dx, smax


def rk3_ref(u0, T, dx, smax):
    n = int(np.ceil(T / (0.4 * dx / smax)))
    h = T / n
    u = u0.copy()
    for _ in range(n):
        u = EU.rk3(u, h, dx)
    return u


out = {"doc": __doc__, "cells": {}}
for cell in CELLS:
    u0, ubg, T, dx, smax = init_and_T(cell)
    uref = rk3_ref(u0, T, dx, smax)
    scale = np.linalg.norm(uref - ubg)
    ent = {"rk3_ref_perturbation_norm": float(scale), "variants": {}}
    states = {}
    for c, r in runs.items():
        cr = r["cells"].get(cell)
        p = os.path.join(RES, "states", "%s__%s.npy" % (c, cell))
        if cr is None or not os.path.exists(p) or cr.get("status") != "ok":
            continue
        states[c] = (np.load(p), cr)
        ent["variants"][c] = {"PASS": cr["PASS"], "err_vs_RK3_rel": float(np.linalg.norm(states[c][0] - uref) / scale),
                              "final_G_over_G0_max": cr.get("final_G_over_G0_max")}
    full = {c: s for c, s in states.items() if not c.startswith("G-")}
    frz = {c: s for c, s in states.items() if c.startswith("G-")}
    for grp, d in (("full-WENO5-Z residual", full), ("frozen-weight residual", frz)):
        if not d:
            continue
        best = min(d, key=lambda c: (not d[c][1]["PASS"], d[c][1]["final_G_over_G0_max"] or 1e9))
        ent["best_" + grp] = best
        for c, (u, _) in d.items():
            ent["variants"][c]["answer_diff_vs_best_same_residual"] = float(np.linalg.norm(u - d[best][0]) / scale)
    if full and frz:
        bf = ent["best_full-WENO5-Z residual"]
        for c, (u, _) in frz.items():
            ent["variants"][c]["answer_diff_vs_best_full_residual"] = float(np.linalg.norm(u - full[bf][0]) / scale)
    for a, b in (("G-wn", "G-wP"), ("G-wn+floor", "G-wP+floor"), ("G-wn", "G-wn+floor"), ("G-wP", "G-wP+floor")):
        if a in states and b in states:
            ent["diff_%s_vs_%s" % (a, b)] = float(np.linalg.norm(states[a][0] - states[b][0]) / scale)
    out["cells"][cell] = ent
    print(cell, json.dumps({k: v for k, v in ent.items() if k != "variants"}), flush=True)
json.dump(out, open(os.path.join(RES, "compare.json"), "w"), indent=1, default=str)

# full tables
def f(x, d=4):
    if x is None: return "-"
    if isinstance(x, str): return x
    if isinstance(x, bool): return "PASS" if x else "fail"
    if isinstance(x, (int, np.integer)): return str(x)
    return ("%.2e" % x) if (x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e4)) else ("%." + str(d) + "g") % x


T = ["| combo | cell | outcome | PASS | amp. ratio | linear prediction | abs R(iy) | inner its/pass (max) | passes | capped | "
     "chord defect/pass median (max) | err vs RK3 | answer diff vs best (same residual) |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for c, r in runs.items():
    for cell in CELLS:
        cr = r["cells"].get(cell)
        if cr is None:
            continue
        v = out["cells"][cell]["variants"].get(c, {})
        T.append("| %s | %s | %s | %s | %s | %s | %s | %s (%s) | %s | %s | %s (%s) | %s | %s |" % (
            c, cell, cr.get("status"), f(cr.get("PASS")), f(cr.get("ratio_mean_6_20"), 6), f(cr.get("pred_ratio_mean_6_20"), 6),
            f(cr.get("absR_iy"), 6), f(cr.get("inner_its_per_pass_mean"), 3), cr.get("inner_its_per_pass_max"),
            f(cr.get("passes_mean"), 3), cr.get("capped_steps"), f(cr.get("chord_defect_per_pass_median"), 3),
            f(cr.get("chord_defect_per_pass_max"), 3), f(v.get("err_vs_RK3_rel"), 3),
            f(v.get("answer_diff_vs_best_same_residual"), 3)))
open(os.path.join(RES, "tables.md"), "w").write("\n".join(T) + "\n")
print("tables written")
