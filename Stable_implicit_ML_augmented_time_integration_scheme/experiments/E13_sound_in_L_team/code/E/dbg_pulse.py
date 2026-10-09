"""PART_E anomaly: smooth pressure pulse, heat-only steps fail by the stop rule at M = 4 (step 134) but not at M = 8.
Hypothesis test without replaying the march: take u_{n-1}, u_n from the RK3 reference trajectory (substeps h_RK3/2) at
t = (k-1) dt, k dt and run ONE step of the arm from that history, for k around the failing step.  If the failure is a
property of the state at t ~ 0.103 (an event in the solution), the RK3-history steps fail at the same k.  At the failing
k, also: rerun with frozen-at-u_n residual (Hxfz), FD step c = 1e-5 / 1e-9, a tight inner solve, and count switches of
the non-smooth parts of f between u_n and the stalled iterate (WENO5-Z weights, HLLC branch, min/max wave speeds).
Usage: python dbg_pulse.py <M> <k_lo> <k_hi> <arm>"""
import json
import sys

import numpy as np

import stepE as SE
import problems as PB
import e4_march as EM

EH, CS = SE.EH, SE.CS
EU = EH  # euler1dh re-exports prim/cons/_eig etc. from the euler1d copy
M, klo, khi, arm = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
P = PB.build("pulse", 128)
T = EM.TEND["pulse"]; nst = int(round(T / (M * P["h_rk3"]))); dt = T / nst
dx, k0 = P["dx"], P["kap0"]


def rk3_to(u, t0, t1):
    ns = max(1, int(np.ceil((t1 - t0) / (0.5 * P["h_rk3"]))))
    for _ in range(ns):
        u = EH.rk3_full(u, (t1 - t0) / ns, dx, k0)
    return u


def hllc_flags(U):
    import euler1d as E1
    WL, WR = E1.reconstruct(U)
    rL, uL, pL = WL; rR, uR, pR = WR
    cL = np.sqrt(E1.GAM * pL / rL); cR = np.sqrt(E1.GAM * pR / rR)
    sL, sR = np.sqrt(rL), np.sqrt(rR)
    ub = (sL * uL + sR * uR) / (sL + sR)
    eta2 = 0.5 * sL * sR / (sL + sR) ** 2
    db = np.sqrt((sL * cL * cL + sR * cR * cR) / (sL + sR) + eta2 * (uR - uL) ** 2)
    SL = np.minimum(uL - cL, ub - db); SR = np.maximum(uR + cR, ub + db)
    Ss = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR))
    return {"SLmin": (uL - cL) < (ub - db), "SRmax": (uR + cR) > (ub + db), "Ss": Ss >= 0, "Ss_val": Ss}


def nonsmooth_report(ua, ub):
    import stepF as SF
    wa, wb = SF.weights_at(ua), SF.weights_at(ub)
    dW = np.maximum(np.max(np.abs(wa[0] - wb[0]), axis=(0, 1)), np.max(np.abs(wa[1] - wb[1]), axis=(0, 1)))
    fa, fb = hllc_flags(ua), hllc_flags(ub)
    rep = {"max_dWENO_weight": float(dW.max()), "argmax_cell": int(dW.argmax())}
    for key in ("SLmin", "SRmax", "Ss"):
        flips = np.nonzero(fa[key] != fb[key])[0]
        rep["flips_" + key] = [int(i) for i in flips]
    rep["min_abs_Ss_un"] = float(np.min(np.abs(fa["Ss_val"])))
    return rep


cfg0 = EM.ARMS[arm]
SE.set_weights(cfg0["weights"])
u = P["U0"].copy(); t = 0.0
traj = {}
for k in range(1, khi + 2):
    u = rk3_to(u, t, k * dt); t = k * dt
    if k >= klo - 1:
        traj[k] = u.copy()
out = {"M": M, "dt": dt, "arm": arm, "rows": [], "note": "history from RK3 reference (substeps h_RK3/2)"}
fail_k = None
for k in range(klo, khi + 1):
    un1, un = traj[k - 1], traj[k]
    fn1, fn = EH.f_full(un1, dx, k0), EH.f_full(un, dx, k0)
    s = SE.StepE(un, un1, fn, fn1, dt, dx, k0, cfg0)
    uk, _, info = s.run()
    row = {"k": k, "t_n": k * dt, "status": info["status"], "stop": info["stop"], "G0": info["G0"],
           "Ghist": info["Ghist"], "inner": info["inner_its"]}
    print(k, "t=%.5f" % (k * dt), info["status"], info["stop"], "G0 %.3e" % info["G0"],
          ["%.1e" % g for g in info["Ghist"]], info["inner_its"], flush=True)
    if info["status"] != "ok" and fail_k is None:
        fail_k = k
        row["nonsmooth_un_vs_iterate"] = nonsmooth_report(un, uk)
        print("  nonsmooth:", row["nonsmooth_un_vs_iterate"], flush=True)
        variants = [("Hxfz (frozen residual)", dict(EM.ARMS["Hx"], resid="frozen_un"), 1e-7),
                    ("c=1e-5", cfg0, 1e-5), ("c=1e-9", cfg0, 1e-9),
                    ("tight inner 1e-8 cap 400", dict(cfg0, tau_in=1e-8, inner_cap=400), 1e-7)]
        row["variants"] = {}
        for lab, c2, ec in variants:
            CS.EPS_C = ec
            s2 = SE.StepE(un, un1, fn, fn1, dt, dx, k0, c2)
            _, _, i2 = s2.run()
            CS.EPS_C = 1e-7
            row["variants"][lab] = {"status": i2["status"], "stop": i2["stop"], "Ghist": i2["Ghist"], "inner": i2["inner_its"]}
            print("  ", lab, i2["status"], i2["stop"], ["%.1e" % g for g in i2["Ghist"]], i2["inner_its"], flush=True)
    out["rows"].append(row)
json.dump(out, open("../../results/E/dbg_pulse_%s_M%g_k%d_%d.json" % (arm, M, klo, khi), "w"), indent=1, default=str)
