"""PART_B: per-step records of chosen order-problem marches (the baseline files keep only per-M summaries).
Same set-up as march_rules.main_order (imported, unchanged), rules R (ruled) and S0 (old) on shared histories.
Also records, per step, the global error vs the RK3 reference at that time (so the effect of each accepted step is seen).
Usage: python order_detail.py <wave|spot> <form> <norm> <M> [M...] -> results/B/order_detail.json (merged)"""
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("RULESET", "R,S0")
import march_rules as MR  # noqa: E402

G, EU = MR.G, MR.EU
prob, form, norm = sys.argv[1], sys.argv[2], sys.argv[3]
Ms = [int(m) for m in sys.argv[4:]]
mf = 1.0 if norm == "floor" else None
StepCls = G.RESIDUALS[form]()
if prob == "wave":
    N = 64; dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    a = 1e-2
    ph = np.cos(2 * np.pi * 2 * x)
    u0 = EU.cons(1 + a * ph, a * ph, 0.6 + a * ph)
    ubg = EU.cons(np.ones(N), 0 * x, 0.6 * np.ones(N))
    smax, h = 1.0 + 2 * a, 0.5 * dx / 1.0
else:
    N = 128; dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    dd = np.minimum(np.abs(x - 0.5), 1 - np.abs(x - 0.5))
    u0 = EU.cons(1 + 0.2 * np.exp(-(dd / 0.05) ** 2), 0.3 * np.ones(N), 0.6 * np.ones(N))
    ubg = EU.cons(np.ones(N), 0.3 * np.ones(N), 0.6 * np.ones(N))
    smax, h = 1.3 * 1.2, 0.125 * dx / 0.3
T = 64 * h
fn = os.path.join(MR.RES, "order_detail.json")
out = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "runs": {}}
for M in Ms:
    T0 = time.time()
    dt = M * h
    nst = int(round(T / dt)) - 1
    refs = [u0.copy(), G.rk3_to(u0.copy(), dt, dx, smax, 0.1)]
    for _ in range(nst):
        refs.append(G.rk3_to(refs[-1].copy(), dt, dx, smax, 0.1))
    scale = np.linalg.norm(refs[-1] - ubg)
    # march starts from (u0, un = refs[1]); step n produces the state at t = (n+1) dt = refs[n+1]
    rec = MR.group_march(StepCls, mf, u0.copy(), refs[1].copy(), dt, dx, nst, ["R", "S0"], ref_states=refs[1:],
                         Ubg=ubg, do_tight=False, smax=smax, wall=3600, log=lambda m: None)
    run = {"prob": prob, "form": form, "norm": norm, "M": M, "dt": dt, "h": h, "dx": dx, "T": T, "steps": nst,
           "wall_s": time.time() - T0, "scale_note": "scheme_err = |u - u_RK3(t)| / |u_RK3(t) - u_bg| per step",
           "rules": {r: {"status": d["status"], "steps": d["steps"]} for r, d in rec.items()}}
    out["runs"]["%s_%s_%s_M%d" % (prob, form, norm, M)] = run
    json.dump(out, open(fn + ".tmp", "w"), indent=1, default=float)
    os.replace(fn + ".tmp", fn)
    for r, d in rec.items():
        print(prob, form, norm, "M", M, r, d["status"],
              [(s["step"], s["kind"][:12], "%.1e" % s["G_over_G0"], s["passes"], "%.1e" % s.get("scheme_err", -1))
               for s in d["steps"]], flush=True)
