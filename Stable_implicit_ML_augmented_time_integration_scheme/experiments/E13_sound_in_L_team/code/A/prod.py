"""E13 PART_A measurement 4: production-setting 20-step marches of each residual form on the 12 at-rest-blocker cells
(E9 part F) and optional steep cells.  Production cfg (tau_P 1e-3, tau_in 1e-3, caps 10 passes / 100 inner, tau_cg 1e-3),
the RULED stop rule (USER RULING 2026-10-07, code/tools/stop_rule.py: floor over passes only, accepted only if <= 1e-3 G0, else the step fails and the march ends), floored norm, relaxed weights.
Usage: python prod.py <arm> [cells comma list]  -> results/A/prod/<arm>.json (checkpoint after every cell)
Pass (as part F): 20 finite steps, no capped step, and (waves) mean amplitude ratio over steps 6-20 within 2% of the
linear prediction of the same scheme on the Fourier symbols (companion matrix, full-WENO5-Z symbol).
History: exact states at t = -2dt, -dt, 0 (u_{n-2} only used for the S2 estimate of R5 and RX2s's first step).
Per-step counts: passes (solve + post), inner iterations (all FGMRES), f evaluations (full, frozen, captures)."""
import json
import os
import sys
import time

import numpy as np

import cells as C
import remedies as R

EU, B, CS = R.EU, R.B, R.CS
E13 = os.path.abspath(os.path.join(R.HERE, "..", ".."))
OUT = os.path.join(E13, "results", "A", "prod")
os.makedirs(os.path.join(OUT, "states"), exist_ok=True)
NSTEP, WALL = 20, 300
CELLS = ["rest_y0.35", "rest_y1", "rest_y2", "rest_y3.5", "rest_y7", "rest_y18", "flow_y1", "flow_y2", "flow_y3.5",
         "spot_c0.5", "spot_c1", "spot_c2"]


def march(Step, cname):
    c = C.cell(cname)
    dt, dx, kind = c["dt"], c["dx"], c["kind"]
    un2, un1, un = (c["state"](-k * dt) for k in (2, 1, 0))
    fn2, fn1, fn = (EU.f_euler(v, dx) for v in (un2, un1, un))
    wave = kind in ("rest", "flow", "wave6")
    if wave:
        N, n_per, amp, ubg = c["N"], c["n_per"], c["amp"], c["ubg"]
        kb = N // n_per
        rho, u, p = EU.prim(ubg)
        J, Lh = C.symbols(ubg, dx, kb, C.LA.Acoustic(C.LA.Background(rho, u, p, dx)), amp=amp, recon=EU.weno5z_left)
        Cm = C.companion(J, Lh, dt)
        vec = np.concatenate([np.fft.fft(un - ubg, axis=1)[:, kb], np.fft.fft(un1 - ubg, axis=1)[:, kb]])
        pa = [np.linalg.norm(vec[:3])]
        for _ in range(NSTEP):
            vec = Cm @ vec
            pa.append(np.linalg.norm(vec[:3]))
        pa = np.array(pa)
        amps = [np.linalg.norm(np.fft.fft(un - ubg, axis=1)[:, kb])]
    rows, status = [], "ok"
    hist = {"un2": un2, "fn2": fn2}
    prev_w = [None, None]
    t0 = time.time()
    for n in range(NSTEP):
        if time.time() - t0 > WALL:
            status = "wall limit after %d steps" % n
            break
        hist["w_nm1"], hist["w_nm2"] = prev_w
        s = Step(un, un1, fn, fn1, dt, dx, mfloor=1.0, hist=hist)
        u1, f1, info = s.run()
        rows.append(info)
        if info["status"] == "failed_stop_rule":
            status = "failed_stop_rule at step %d" % (n + 1)
            break
        if info["status"] == "nonfinite" or not np.all(np.isfinite(u1)):
            status = "nonfinite at step %d" % (n + 1)
            break
        if wave:
            amps.append(np.linalg.norm(np.fft.fft(u1 - ubg, axis=1)[:, kb]))
            if amps[-1] > 1e3 * amps[0]:
                status = "grew > 1e3x at step %d" % (n + 1)
                un = u1
                break
        prev_w = [info["w_n"], prev_w[0]]
        hist = {"un2": un1, "fn2": fn1}
        un1, fn1, un, fn = un, fn, u1, f1
    out = {"cell": cname, "dt": dt, "status": status, "steps_done": len(rows), "CFL_ac": c["cfl_ac"]}
    stops, pst = {}, {}
    for r in rows:
        stops[r["stop"]] = stops.get(r["stop"], 0) + 1
        ps = r["post"].get("stop")
        if ps is not None:
            pst[ps] = pst.get(ps, 0) + 1
    fl = [r["outer"][-1]["G_over_G0"] for r in rows if r["outer"]]
    out.update({"capped_steps": int(sum(r["capped"] for r in rows)), "stops": stops, "post_stops": pst,
                "passes_mean": float(np.mean([r["passes_total"] for r in rows])) if rows else None,
                "solve_passes_mean": float(np.mean([r["passes"] for r in rows])) if rows else None,
                "inner_per_step_mean": float(np.mean([r["inner_total"] for r in rows])) if rows else None,
                "f_full_per_step": float(np.mean([r["cnt"]["f_full"] for r in rows])) if rows else None,
                "f_frozen_per_step": float(np.mean([r["cnt"]["f_frozen"] for r in rows])) if rows else None,
                "captures_per_step": float(np.mean([r["cnt"]["captures"] for r in rows])) if rows else None,
                "f_equiv_per_step": float(np.mean([r["f_equiv"] for r in rows])) if rows else None,
                "final_G_over_G0_max": float(max(fl)) if fl else None,
                "r5_applied": int(sum(bool(r["post"].get("applied")) for r in rows)),
                "r5_lag_over_est": [r["post"].get("lag_over_est") for r in rows if "lag_over_est" in r["post"]],
                "post_final_G_over_G0_max": max([r["post"].get("final_Gtrue_over_G0", r["post"].get(
                    "final_G_over_G0", 0.0)) or 0.0 for r in rows]) if rows else None,
                "wall_s": round(time.time() - t0, 1)})
    if wave:
        rat = np.array(amps[1:]) / np.array(amps[:-1])
        prat = pa[1:] / pa[:-1]
        k0 = 5
        out["ratio_mean_6_20"] = float(np.mean(rat[k0:])) if len(rat) > k0 else None
        out["pred_ratio_mean_6_20"] = float(np.mean(prat[k0:len(rat)])) if len(rat) > k0 else None
        out["absR_iy"] = float(abs(B.weights(1j * c["y"])["R"]))
        out["ratio_vs_pred_rel"] = (out["ratio_mean_6_20"] / out["pred_ratio_mean_6_20"] - 1) if out["ratio_mean_6_20"] else None
        ok = (status == "ok" and out["capped_steps"] == 0 and out["ratio_vs_pred_rel"] is not None
              and abs(out["ratio_vs_pred_rel"]) <= 0.02)
    else:
        if status == "ok":
            ex = c["state"](NSTEP * dt)
            out["rho_err_rel"] = float(np.linalg.norm(un[0] - ex[0]) / np.linalg.norm(ex[0] - 1))
        ok = status == "ok" and out["capped_steps"] == 0
    out["PASS"] = bool(ok)
    return out, un


def flarm(arm):
    """arms named '<base>_fl6' run with the floored WENO5-Z smoothness parameter eps_rel = 1e-6 (code/A/flswitch.py)."""
    import flswitch
    base, eps = flswitch.flinstall(arm)
    if eps is not None:
        R.ARMS[arm] = R.ARMS[base]


def main():
    arm = sys.argv[1]
    flarm(arm)
    cl = CELLS if len(sys.argv) < 3 else sys.argv[2].split(",")
    R.use_tight_a(False)
    assert CS.S0Rule is R.stop_rule.RulingRule
    Step = R.with_pred(R.ARMS[arm], "tauP1e-3", CS.CFG)
    fn = os.path.join(OUT, "%s.json" % arm)
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "arm": arm, "cells": {}}
    T0 = time.time()
    for cname in cl:
        try:
            o, uf = march(Step, cname)
        except Exception as ex:
            o, uf = {"cell": cname, "status": "error: %r" % ex, "PASS": False}, None
        if uf is not None:
            np.save(os.path.join(OUT, "states", "%s__%s.npy" % (arm, cname)), uf)
        res["cells"][cname] = o
        print(arm, cname, o.get("status"), "PASS" if o.get("PASS") else "fail", o.get("ratio_mean_6_20"),
              o.get("pred_ratio_mean_6_20"), o.get("passes_mean"), o.get("inner_per_step_mean"),
              o.get("f_equiv_per_step"), o.get("capped_steps"), o.get("stops"), round(time.time() - T0), flush=True)
        json.dump(res, open(fn, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
