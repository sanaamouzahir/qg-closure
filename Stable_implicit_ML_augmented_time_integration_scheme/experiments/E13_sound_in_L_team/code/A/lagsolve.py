"""E13 PART_A: direct test of the lag theory (section 0) with solves, on the floored WENO5-Z operator, where the
full residual's root exists and is reached tightly.  One step from exact history, tight solves (as pred.py: tau_in 1e-7,
|G| <= 1e-8 |G0| or stall, 15 passes), floored norm, predictor tau_P 1e-3.
Arms (all '_fl<k>'): R0 (full residual = the reference root u0), R1, R1t (true slope only), R3-1, R2, R4-1/2/3.
Measured: delta_arm = u_arm - u0;  ratio = |delta_arm| / |delta_R1|;  cos = <delta_arm, delta_R1> / norms;
e1 = |u0 - u_ref| / |u_ref - u_n| (u_ref: fine RK3 on the same floored operator) to compare the lag with the error.
Theory: R1t ratio 29/23 = 1.26, cos +1; R3-1 and R2 ratio 6/23 = 0.26, cos -1; R4-k ratio ~ (C dt)^k.
Usage: python lagsolve.py <cell,cell,...> [eps exponent k, default 6]  -> results/A/lagsolve_fl<k>.json (checkpoint)."""
import json
import os
import sys
import time

import numpy as np

import cells as C
import flswitch as FS
import probs as P
import remedies as R

EU, G = R.EU, R.G
k = int(sys.argv[2]) if len(sys.argv) > 2 else 6
FS.install(10.0 ** -k)
R.use_tight_a(True)
CFGP = dict(G.TIGHT, tau_in=1e-7)
ARMS = ["R0", "R1", "R1t", "R3-1", "R2", "R4-1", "R4-2", "R4-3"]
E13 = os.path.abspath(os.path.join(R.HERE, "..", ".."))
fn = os.path.join(E13, "results", "A", "lagsolve_fl%d.json" % k)
res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "eps_rel": 10.0 ** -k, "cells": {}}
for cname in sys.argv[1].split(","):
    c = C.cell(cname)
    dt, dx = c["dt"], c["dx"]
    un2, un1, un = (c["state"](-j * dt) for j in (2, 1, 0))
    fn2, fn1, fnn = (EU.f_euler(v, dx) for v in (un2, un1, un))
    uref, eref = P.ref_to(un, dt, dx, c["smax"])
    dstep = float(np.linalg.norm(uref - un))
    sols, info = {}, {}
    for arm in ARMS:
        S = R.with_pred(R.ARMS[arm], "tauP1e-3", CFGP)
        t1 = time.time()
        u1, f1, inf = S(un, un1, fnn, fn1, dt, dx, mfloor=1.0, hist={"un2": un2, "fn2": fn2}).run()
        sols[arm] = u1
        info[arm] = {"stop": inf["stop"], "passes_total": inf["passes_total"], "f_equiv": inf["f_equiv"],
                     "final_G_over_G0": inf["outer"][-1]["G_over_G0"], "post_stop": inf["post"].get("stop"),
                     "post_G": inf["post"].get("Gtrue_over_G0"), "wall": round(time.time() - t1, 1),
                     "err_rel_step": float(np.linalg.norm(u1 - uref) / dstep)}
    d1 = sols["R1"] - sols["R0"]
    for arm in ARMS[1:]:
        d = sols[arm] - sols["R0"]
        info[arm]["ratio_to_R1"] = float(np.linalg.norm(d) / np.linalg.norm(d1))
        info[arm]["cos_to_R1"] = float(np.vdot(d, d1) / (np.linalg.norm(d) * np.linalg.norm(d1) + 1e-300))
        info[arm]["lag_over_e1"] = float(np.linalg.norm(d) / dstep / info["R0"]["err_rel_step"])
    res["cells"][cname] = {"dt": dt, "ref_self_err_rel_step": eref / dstep, "arms": info}
    print(cname, {a: (round(info[a].get("ratio_to_R1", 0), 4), round(info[a].get("cos_to_R1", 0), 4),
                      "%.2e" % info[a]["err_rel_step"], info[a]["stop"]) for a in ARMS}, flush=True)
    json.dump(res, open(fn, "w"), indent=1, default=str)
