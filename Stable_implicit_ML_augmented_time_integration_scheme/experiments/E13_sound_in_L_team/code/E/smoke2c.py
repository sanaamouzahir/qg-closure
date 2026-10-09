import sys, time, numpy as np
import stepE as SE, problems as PB
SE.CS.EPS_C = 1e-9
EH = SE.EH
name, M, kfac = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
arms = sys.argv[4].split(",")
P = PB.build(name, 128)
dt = M * P["h_rk3"]; U0, dx = P["U0"], P["dx"]; k0 = P["kap0"] * kfac
ns = max(1, int(np.ceil(dt / (0.5 * P["h_rk3"]))))
u1 = U0.copy()
for _ in range(ns): u1 = EH.rk3_full(u1, dt / ns, dx, k0)
u2r = u1.copy()
for _ in range(ns): u2r = EH.rk3_full(u2r, dt / ns, dx, k0)
f0, f1 = EH.f_full(U0, dx, k0), EH.f_full(u1, dx, k0)
print(name, "M", M, "CFL", dt * P["smax"] / dx, "kap0", k0, "x_heat", dt * P["lambda_heat_max"] * kfac)
for arm in arms:
    base, *mods = arm.split("+")
    cfg = dict({"heatonly": SE.HEATONLY, "sil": SE.SIL}[base])
    for mod in mods:
        k, v = mod.split("="); cfg[k] = (float(v) if "." in v or "e" in v else int(v)) if k.startswith(("tau", "inner", "outer", "restart")) else v
    SE.set_weights(cfg["weights"])
    s = SE.StepE(u1, U0, f1, f0, dt, dx, k0, cfg); t0 = time.time()
    u2, f2, info = s.run(wall_limit=60)
    print(arm, info["status"], "fx %.1f" % info["fx_its_mean"], info["stop"], info["inner_its"], "pred", info["pred_its"], "cg %.1f" % info["cg_its_mean"],
          "err1 %.2e" % PB.rel_err(u2, u2r), "G/G0 %.1e" % info["final_G_over_G0"], "hist", ["%.1e" % g for g in info.get("Ghist", [])], "%.1fs" % (time.time() - t0), flush=True)
