"""Smoke: one step of each arm on each problem at a given multiple M of h_RK3 (history from RK3)."""
import sys
import time

import numpy as np

import stepE as SE
import problems as PB

EH = SE.EH
name, M = sys.argv[1], float(sys.argv[2])
arms = sys.argv[3].split(",") if len(sys.argv) > 3 else ["heatonly", "sil"]
P = PB.build(name, 128)
dt = M * P["h_rk3"]
U0, dx, k0 = P["U0"], P["dx"], P["kap0"]
ns = max(1, int(np.ceil(dt / (0.5 * P["h_rk3"]))))
u1 = U0.copy()
for _ in range(ns):
    u1 = EH.rk3_full(u1, dt / ns, dx, k0)
u2r = u1.copy()
for _ in range(ns):
    u2r = EH.rk3_full(u2r, dt / ns, dx, k0)
f0, f1 = EH.f_full(U0, dx, k0), EH.f_full(u1, dx, k0)
print(name, "M", M, "dt", dt, "acoustic CFL", dt * P["smax"] / dx, "h_rk3", P["h_rk3"], "kap0", k0)
for arm in arms:
    cfg = {"heatonly": SE.HEATONLY, "sil": SE.SIL}[arm.split("+")[0]]
    cfg = dict(cfg)
    for mod in arm.split("+")[1:]:
        k, v = mod.split("=")
        cfg[k] = v
    SE.set_weights(cfg["weights"])
    t0 = time.time()
    s = SE.StepE(u1, U0, f1, f0, dt, dx, k0, cfg)
    u2, f2, info = s.run()
    print(arm, info["status"], info["stop"], "passes", info["passes"], "inner", info["inner_its"], "pred", info["pred_its"],
          "cg", round(info["cg_its_mean"], 1), info["cnt"], "err1", PB.rel_err(u2, u2r), "G/G0", info["final_G_over_G0"],
          "wall %.2f" % (time.time() - t0))
