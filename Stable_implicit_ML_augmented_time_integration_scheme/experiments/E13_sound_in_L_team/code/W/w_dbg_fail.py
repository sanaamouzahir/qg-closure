"""PART_W copy of PART_E code/E/dbg_fail.py (imports wE_*, output results/W).
Diagnose a march that failed by the stop rule: replay arm on problem at M to the failing step k, then examine that
step: G history, grid-scale share of u_n (k >= N/3 Fourier energy of each field's deviation), and reruns with FD step
c = 1e-5 and with the floored/production norm.  Usage: python dbg_fail.py <problem> <arm> <M>"""
import json, sys, os, numpy as np
import wE_stepE as SE, wE_problems as PB, wE_e4_march as EM
EH = SE.EH
prob, arm, M = sys.argv[1], sys.argv[2], float(sys.argv[3])
P = PB.build(prob, 128); T = EM.TEND[prob]; nst = int(round(T / (M * P["h_rk3"]))); dt = T / nst
dx, k0 = P["dx"], P["kap0"]
cfg = EM.ARMS[arm]; SE.set_weights(cfg["weights"])
u0 = P["U0"].copy(); u1, _ = EM.rk3_sub(u0.copy(), dt, P)
hist = (u0, u1, EH.f_full(u0, dx, k0), EH.f_full(u1, dx, k0))
def gs(u):
    d = u - u.mean(axis=1, keepdims=True); F = np.abs(np.fft.rfft(d, axis=1)) ** 2
    return [float(F[i, 43:].sum() / max(F[i].sum(), 1e-300)) for i in range(3)]
out = {"problem": prob, "arm": arm, "M": M, "steps": []}
for k in range(nst - 1):
    un1, un, fn1, fn = hist
    s = SE.StepE(un, un1, fn, fn1, dt, dx, k0, cfg); u, fu, info = s.run()
    out["steps"].append({"k": k + 1, "stop": info["stop"], "G0": info["G0"], "Ghist": info["Ghist"], "gridscale_un": gs(un)})
    if info["status"] != "ok":
        print("failed at", k + 1, info["stop"], info["Ghist"], "G0", info["G0"])
        for lab, c2, epsc in (("c=1e-5", cfg, 1e-5), ("prod norm", dict(cfg, norm="prod"), 1e-7), ("c=1e-9", cfg, 1e-9)):
            SE.CS.EPS_C = epsc
            s2 = SE.StepE(un, un1, fn, fn1, dt, dx, k0, c2); _, _, i2 = s2.run()
            SE.CS.EPS_C = 1e-7
            out["retry_" + lab] = {"status": i2["status"], "stop": i2["stop"], "Ghist": i2["Ghist"], "inner": i2["inner_its"]}
            print(lab, i2["status"], i2["stop"], ["%.1e" % g for g in i2["Ghist"]], i2["inner_its"])
        break
    hist = (un, u, fn, fu)
for st in out["steps"][-6:]:
    print(st["k"], st["stop"], "G0 %.2e" % st["G0"], ["%.1e" % g for g in st["Ghist"]], "gridscale", ["%.1e" % g for g in st["gridscale_un"]])
json.dump(out, open("../../results/W/dbg_fail_%s_%s%s_%g.json" % (prob, arm, ("_" + SE.W_NAME) if arm == "SxW" else "", M), "w"), indent=1)
