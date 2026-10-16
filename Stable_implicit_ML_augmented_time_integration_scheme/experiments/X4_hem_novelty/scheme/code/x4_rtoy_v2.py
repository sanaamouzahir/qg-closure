"""X4R2 production-form rHEM2(E3) on the FULL E31 stack, laptop CPU, 8^3 E8b toy context (nonlinear heat
kappa = k T^3 + advection), through the versioned runner e31_run_x4r2.py (aliased as 'e31_run' for the E35 bootstrap)
and x4_re31_v2.run (the code path of RHEMP entries after the GPU prelude).  One fresh process per arm.  Copy of
x4_rtoy.py (v1) with the v2 modules and the v2 checks.

Checks
  T1  status ok; every converged shifted solve has TRUE relative residual <= 1e-10; V-cycle counts recorded
  T2  (L008) L3D.solve vs a DENSE direct solve assembled column by column from ops._jG (unchanged L3D: regression)
  T3  (L008) the W-form tangent J_G v vs the central difference of the W-form residual
  T4  self-convergence order on the toy (M = 40 / 20 / 10 / 5 / 2.5, half2 start)
  T5  Hessian mode (nested jvp expected on the toy)
  T6  [v2] production loop: regular steps take functional corrections (n_corr_func > 0), rho recorded per correction,
      the start has 2 records (half2) / 5 records (ramp4), unit_costs carry the measured tangent weight
  T7  [v2] production vs newtonk (Newton every correction): final states agree to the stop tolerance (relative
      difference <= 10 x the last e_est / |u|)
  The ruling-33 envelope guard is lifted on the toy (its acoustic CFL is not a case's): XR.ACFL_MAX = inf, recorded.
    <jax python> x4_rtoy_v2.py                         -> ../checks/x4r2/toy_rhem_v2.json (driver)
    <jax python> x4_rtoy_v2.py --one KAPPA M NINT ARM OUT.json   (child)
"""
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
CHK = os.path.join(HERE, "..", "checks", "x4r2")
CASE = "Q1a_128"                                         # H family (the heater configuration); the toy replaces f
RUNS = [  # (kappa_coef, M, nint, arm)
    (0.05, 20, 4, "base"), (5.0, 20, 4, "base"), (5.0, 20, 4, "nohess"), (5.0, 20, 4, "nopred"),
    (5.0, 20, 4, "embnd"), (5.0, 20, 4, "gstop"), (5.0, 20, 4, "newtonk"), (5.0, 20, 4, "ramp4"),
    (5.0, 40, 3, "conv"), (5.0, 20, 6, "conv"), (5.0, 10, 12, "conv"), (5.0, 5, 24, "conv"), (5.0, 2.5, 48, "conv"),
    (5.0, 40, 3, "convnk"), (5.0, 20, 6, "convnk"), (5.0, 10, 12, "convnk"), (5.0, 5, 24, "convnk"),
    (5.0, 2.5, 48, "convnk"),
]


def one(kappa, M, nint, arm, outp):
    sys.path.insert(0, os.path.join(EXP, "E35_robustness_cost_arms", "code"))
    import e35_common as C
    sys.path.insert(0, E31C)
    import importlib
    R4 = importlib.import_module("e31_run_x4r2")
    sys.modules["e31_run"] = R4
    R31 = C.bootstrap("x4r2_toy_%s_%d" % (arm, os.getpid()))
    assert R31 is R4
    sys.path.insert(0, os.path.join(EXP, "E8b_order_diagnosis", "code"))
    import e8b_toy as TOY
    import numpy as np
    import jax
    import jax.numpy as jnp
    cxo = TOY.FakeCtx(kappa)
    cxo.recon_info = {"flag": {"class": "TOY"}}
    cx, binfo = C.base_install(R31, CASE, "linear", cx_override=cxo)
    R31.ref_path = lambda case_, c: None
    sys.path.append(HERE)
    import x4_re31_v2 as XR
    import x4_rhem2_v2 as RR
    XR.ACFL_MAX = float("inf")                           # toy: the envelope guard is a case property, lifted here
    opts = [] if arm in ("base", "conv") else (["newtonk"] if arm == "convnk" else [arm])
    cfg = XR.parse_opts(opts)
    eid = "RHEMP|%s|x%s|n%d%s" % (CASE, R31.mtok(M), nint, "".join("+" + o for o in opts))
    t1 = time.perf_counter()
    row = XR.run(R31, cx, CASE, M, "n%d" % nint, cfg, eid)
    out = {"kappa": kappa, "M": M, "nint": nint, "arm": arm, "status": row["status"], "wall_s": time.perf_counter() - t1,
           "hess_mode": row["hess_mode"], "hess_err": row["hess_trace_error"], "halvings": row["halvings"],
           "per_step_regular": row.get("per_step_regular"), "totals": row.get("totals"),
           "steps": row["steps"], "unit_costs": row.get("unit_costs"), "tangent_weight_f": row.get("tangent_weight_f"),
           "production_form": row.get("production_form"), "acoustic_cfl_u0": row.get("acoustic_cfl_u0"),
           "vcycles_per_solve": row.get("vcycles_per_solve"), "n_regular_steps": row.get("n_regular_steps")}
    reg = [s for s in row["steps"] if s.get("n_S") is not None and not s.get("tight") and s.get("start") is None]
    nst = len([s for s in row["steps"] if s.get("start") is not None])
    want_st = {"ramp4": 5}.get(arm, 2)
    out["T6"] = {"func_corr_regular": sum(s.get("n_corr_func") or 0 for s in reg),
                 "newton_corr_regular": sum(s.get("n_corr_newton") or 0 for s in reg),
                 "rho_recorded": [s.get("rho") for s in reg], "start_records": nst, "start_records_expected": want_st,
                 "tangent_weight_f": row.get("tangent_weight_f")}
    out["T6_pass"] = (nst == want_st and isinstance(row.get("tangent_weight_f"), float) and
                      (arm in ("newtonk", "convnk") or out["T6"]["func_corr_regular"] > 0 or not reg))
    out["e_est_last"] = reg[-1].get("e_est") if reg else None
    # final state of the march (saved at the window end by run())
    st = [s for s in row["steps"]]
    sp = os.path.join(R31.STATES, eid.replace("|", "__"))
    files = sorted(f for f in os.listdir(sp) if f.startswith("u_")) if os.path.isdir(sp) else []
    out["final_state_file"] = os.path.join(sp, files[-1]) if files else None
    rel = [s["solves_summary"][k]["rel_true_max"] for s in st for k in ("r", "c")
           if (s.get("solves_summary") or {}).get(k, {}).get("rel_true_max") is not None]
    out["T1_solve_rel_true_max"] = max(rel) if rel else None
    out["T1_pass"] = row["status"] == "ok" and (max(rel) <= 1e-10 if rel else False)
    if arm == "base":
        # T2: dense direct solve vs L3D.solve at u0
        u0 = cx.S.u
        prob = XR.Prob3D(R31, cx, R31.Z.S6.Norm(u0).w)
        L = prob.Lmake(u0)
        n = int(np.prod(u0.shape[1:]))
        dt = M * cx.S.h_rk3
        cols = []
        for i in range(n):
            e = np.zeros(u0.shape)
            e.reshape(5, -1)[4, i] = 1.0
            cols.append(np.asarray(cx.ops._jG(u0, jnp.asarray(e)))[4].reshape(-1))
        LEE = np.stack(cols, axis=1)                         # energy-row block of J_G
        rng = np.random.default_rng(3)
        v = jnp.asarray(rng.standard_normal(u0.shape) / np.asarray(prob.w) * 1e-3)
        cpl = np.asarray(cx.ops._jG(u0, v.at[4].set(0.0)))[4].reshape(-1)     # L [v_rho, v_m, 0]_E
        t2 = {}
        for nm, g in (("g1", RR.G1), ("g2", RR.G2)):
            A = np.eye(n) - g * dt * LEE
            rhs = np.asarray(v)[4].reshape(-1) + g * dt * cpl
            yd = np.linalg.solve(A, rhs)
            y, its = L.solve(g, v, dt)
            ye = np.asarray(y)[4].reshape(-1)
            t2[nm] = {"rel_diff_vs_dense": float(np.linalg.norm(ye - yd) / np.linalg.norm(yd)), "vcycles": its,
                      "rows03_identity": float(np.max(np.abs(np.asarray(y)[:4] - np.asarray(v)[:4])))}
        out["T2"] = t2
        out["T2_pass"] = all(t2[k]["rel_diff_vs_dense"] <= 1e-9 for k in t2)
        # T3: tangent vs central difference of the residual (W-form, at u0, history = (u0, u0), L at u0)
        sch = RR.RHEM2(prob)
        sch.setL(u0)                                     # (same residual / tangent code as v1: regression)
        f0 = prob.f(u0, 0.0)
        Nn = f0 - sch.Lap(u0)
        r = sch.horner([(RR.C["P"], 1.0, u0), (RR.C["EW0"], dt, Nn), (RR.C["EWm"], dt, Nn)], dt)
        ub = u0 + dt * f0
        G, pc = sch.resid(ub, dt, dt, r, RR.C["EW1"], RR.C["EWd"])
        A = sch.tangent(ub, pc["fu"], dt, dt, RR.C["EW1"], RR.C["EWd"])
        d = jnp.asarray(rng.standard_normal(u0.shape)) / prob.w * 1e-2
        Av = A(d)
        res3 = {}
        for eps in (1e-3, 1e-4):
            Gp, _ = sch.resid(ub + eps * d, dt, dt, r, RR.C["EW1"], RR.C["EWd"])
            Gm, _ = sch.resid(ub - eps * d, dt, dt, r, RR.C["EW1"], RR.C["EWd"])
            fd = (Gp - Gm) / (2 * eps)
            res3["eps%g" % eps] = prob.norm(Av - fd) / prob.norm(Av)
        out["T3"] = res3
        out["T3_pass"] = min(res3.values()) <= 1e-6
    if out["final_state_file"]:
        out["final_u_npy"] = out["final_state_file"]
    with open(outp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)


def driver():
    os.makedirs(CHK, exist_ok=True)
    py = sys.executable
    res = []
    for kappa, M, nint, arm in RUNS:
        outp = os.path.join(CHK, "toy_%s_k%g_M%g.json" % (arm, kappa, M))
        t1 = time.perf_counter()
        p = subprocess.run([py, "-u", os.path.abspath(__file__), "--one", str(kappa), str(M), str(nint), arm, outp],
                           capture_output=True, text=True)
        ok = p.returncode == 0 and os.path.exists(outp)
        r = json.load(open(outp)) if ok else {"arm": arm, "M": M, "kappa": kappa, "error": p.stderr[-3000:]}
        r["child_wall_s"] = time.perf_counter() - t1
        res.append(r)
        print(arm, kappa, M, r.get("status"), r.get("T1_pass"), r.get("T2_pass"), r.get("T3_pass"), flush=True)
    # T4 self-convergence on the 'conv' runs (final states)
    import numpy as np
    t4 = {}
    for grp in ("conv", "convnk"):                      # production loop / Newton every correction (same start)
        conv = sorted([r for r in res if r.get("arm") == grp and r.get("final_u_npy")], key=lambda r: -r["M"])
        us = [np.load(r["final_u_npy"]) for r in conv]
        w = 1.0 / np.max(np.abs(us[-1].reshape(5, -1)), axis=1).reshape(5, 1, 1, 1)
        diffs = [float(np.sqrt(np.mean(((us[i] - us[i + 1]) * w) ** 2))) for i in range(len(us) - 1)]
        order = [math.log2(diffs[i] / diffs[i + 1]) for i in range(len(diffs) - 1) if diffs[i + 1] > 0]
        t4[grp] = {"M": [r["M"] for r in conv], "successive_diffs": diffs, "order": order}
    summ = {"T4": t4,
            "pass_T1": all(r.get("T1_pass") for r in res if r.get("arm") != "conv" or True),
            "pass_T2": all(r.get("T2_pass") for r in res if r.get("arm") == "base"),
            "pass_T3": all(r.get("T3_pass") for r in res if r.get("arm") == "base"),
            "pass_T6": all(r.get("T6_pass") for r in res if r.get("arm") not in ("conv", "convnk"))}
    b = next((r for r in res if r.get("arm") == "base" and r.get("kappa") == 5.0), None)
    nk = next((r for r in res if r.get("arm") == "newtonk"), None)
    if b and nk and b.get("final_u_npy") and nk.get("final_u_npy"):
        ub, un = np.load(b["final_u_npy"]), np.load(nk["final_u_npy"])
        ww = 1.0 / np.max(np.abs(ub.reshape(5, -1)), axis=1).reshape(5, 1, 1, 1)
        rd = float(np.sqrt(np.mean(((ub - un) * ww) ** 2)) / np.sqrt(np.mean((ub * ww) ** 2)))
        summ["T7"] = {"rel_diff_prod_vs_newtonk": rd, "e_est_last_prod": b.get("e_est_last")}
        summ["pass_T7"] = rd <= 10 * (b.get("e_est_last") or 0) / max(1e-300, float(np.sqrt(np.mean((ub * ww) ** 2)))) or rd <= 1e-6
    with open(os.path.join(CHK, "toy_rhem_v2.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summ, "runs": res}, fh, indent=1, default=str)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if "--one" in sys.argv:
        i = sys.argv.index("--one")
        one(float(sys.argv[i + 1]), float(sys.argv[i + 2]), int(sys.argv[i + 3]), sys.argv[i + 4], sys.argv[i + 5])
    else:
        driver()
