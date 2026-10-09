"""E9 Part F driver: one chord/norm combination over all cells.
Usage: python partF_run.py <combo name>   (combos below).  Writes results/partF/run_<combo>.json and the final state of
every cell to results/partF/states/<combo>__<cell>.npy (for the answer-difference comparison).
Cells (20 steps, kappa = 0, WENO5-Z residual, relaxed weights, L_ac at rest):
  rest_y{0.35,1,2,3.5,7,18}  : n = 16 sound wave at rest, amplitude 1e-4, N = 64
  flow_y{1,2,3.5}            : the same wave against a Mach-0.3 flow (Doppler |z_N| = 0.3 y)
  spot_c{0.5,1,2}            : entropy spot (amplitude 0.2) advected at Mach 0.3, N = 128, convective CFL c
Pass = 20 finite steps, no capped step, and (waves) mean amplitude ratio within 2% of the linear prediction of the
same scheme on the Fourier symbols (companion matrix)."""
import json
import os
import sys
import time

import numpy as np

import stepF as SF

B, EU = SF.B, SF.EU
SF.install_relaxed_weights()
PBC = SF.PBC
src = open(os.path.join(PBC, "partC4.py")).read().split("def march_wave")[0]
ns = {"__file__": os.path.join(PBC, "partC4.py")}
exec(compile(src, "partC4.py", "exec"), ns)
wave_state, symbols, companion, LA = ns["wave_state"], ns["symbols"], ns["companion"], ns["LA"]
assert ns["B"].W.WD == B.W.WD
RES = os.path.join(B.E9, "results", "partF")
os.makedirs(os.path.join(RES, "states"), exist_ok=True)
NSTEP, WALL = 20, 240
COMBOS = {
    "fd1e-7": ("fd", 1e-7, None), "fd1e-5": ("fd", 1e-5, None), "fd1e-4": ("fd", 1e-4, None),
    "frozen": ("frozen", 1e-7, None), "linear": ("linear", 1e-7, None),
    "fd1e-7+floor": ("fd", 1e-7, 1.0), "fd1e-5+floor": ("fd", 1e-5, 1.0), "fd1e-4+floor": ("fd", 1e-4, 1.0),
    "frozen+floor": ("frozen", 1e-7, 1.0), "linear+floor": ("linear", 1e-7, 1.0),
    # residual-side fix (changes the answer): WENO weights frozen for the step inside G
    "G-wn": ("G:un", 1e-7, None), "G-wn+floor": ("G:un", 1e-7, 1.0),
    "G-wP": ("G:uP", 1e-7, None), "G-wP+floor": ("G:uP", 1e-7, 1.0),
    # GPU-ready linearised form: f_G(u) = f(u^P) + Jfz(u^P)(u - u^P)
    "G-lin": ("Glin", 1e-7, None), "G-lin+floor": ("Glin", 1e-7, 1.0)}


def summarise(rows, status):
    inner = [i for r in rows for i in r["inner_its_per_pass"]]
    contr = []
    for r in rows:
        g = [1.0] + [o["G_over_G0"] for o in r["outer"]]
        contr += [g[k + 1] / g[k] for k in range(len(g) - 1) if g[k] > 0 and np.isfinite(g[k + 1])]
    return {"status": status, "steps_done": len(rows),
            "inner_its_per_pass_mean": float(np.mean(inner)) if inner else None,
            "inner_its_per_pass_max": int(max(inner)) if inner else None,
            "passes_mean": float(np.mean([r["passes"] for r in rows])) if rows else None,
            "capped_steps": int(sum(r["capped"] for r in rows)),
            "chord_defect_per_pass_median": float(np.median(contr)) if contr else None,
            "chord_defect_per_pass_max": float(np.max(contr)) if contr else None,
            "final_G_over_G0_max": float(max(r["outer"][-1]["G_over_G0"] for r in rows)) if rows else None,
            "f_evals_per_step": float(np.mean([r["n_f"] for r in rows])) if rows else None,
            "A_products_per_step": float(np.mean([r.get("nAf", 0) for r in rows])) if rows else None,
            "stops": sorted(set(r["stop"] for r in rows))}


def march(Step, mfloor, cell):
    kind, val = cell.split("_")
    v = float(val[1:])
    if kind in ("rest", "flow"):
        N, n_per, amp = 64, 16, 1e-4
        dx = 1.0 / N
        Uf = 0.3 if kind == "flow" else 0.0
        d = -1 if kind == "flow" else 1
        th = 2 * np.pi / n_per
        s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
        dt = v / s6 * dx
        Ubg = EU.cons(np.ones(N), Uf * np.ones(N), 0.6 * np.ones(N))
        un1, un = wave_state(N, dx, -dt, Uf, d, amp, n_per), wave_state(N, dx, 0.0, Uf, d, amp, n_per)
        rho, u, p = EU.prim(Ubg)
        J, Lh = symbols(Ubg, dx, N // n_per, LA.Acoustic(LA.Background(rho, u, p, dx)), amp=amp, recon=EU.weno5z_left)
        C = companion(J, Lh, dt)
        vec = np.concatenate([np.fft.fft(un - Ubg, axis=1)[:, N // n_per], np.fft.fft(un1 - Ubg, axis=1)[:, N // n_per]])
        pa = [np.linalg.norm(vec[:3])]
        for _ in range(NSTEP):
            vec = C @ vec
            pa.append(np.linalg.norm(vec[:3]))
        pa = np.array(pa)
        kb = N // n_per
    else:
        N, dx = 128, 1.0 / 128
        x = (np.arange(N) + 0.5) * dx
        U = 0.3
        dt = v * dx / U

        def st(t):
            xx = (x - U * t) % 1.0
            dd = np.minimum(np.abs(xx - 0.5), 1 - np.abs(xx - 0.5))
            return EU.cons(1 + 0.2 * np.exp(-(dd / 0.05) ** 2), U * np.ones(N), 0.6 * np.ones(N))
        un1, un = st(-dt), st(0.0)
    fn1, fn = EU.f_euler(un1, dx), EU.f_euler(un, dx)
    rows, amps, status = [], [], "ok"
    if kind != "spot":
        amps.append(np.linalg.norm(np.fft.fft(un - Ubg, axis=1)[:, kb]))
    t0 = time.time()
    for n in range(NSTEP):
        if time.time() - t0 > WALL:
            status = "wall limit after %d steps" % n
            break
        s = Step(un, un1, fn, fn1, dt, dx, mfloor=mfloor)
        u1, f1, info = s.run()
        info["nAf"] = s.nAf
        rows.append(info)
        if info["status"] == "nonfinite" or not np.all(np.isfinite(u1)):
            status = "nonfinite at step %d" % (n + 1)
            break
        if kind != "spot":
            amps.append(np.linalg.norm(np.fft.fft(u1 - Ubg, axis=1)[:, kb]))
            if amps[-1] > 1e3 * amps[0]:
                status = "grew > 1e3x at step %d" % (n + 1)
                un = u1
                break
        un1, fn1, un, fn = un, fn, u1, f1
    out = summarise(rows, status)
    out.update({"cell": cell, "dt": dt})
    if kind != "spot":
        rat = np.array(amps[1:]) / np.array(amps[:-1])
        prat = pa[1:] / pa[:-1]
        k0 = 5
        out["CFL_ac"] = v / s6
        out["absR_iy"] = float(abs(B.weights(1j * v)["R"]))
        out["ratio_mean_6_20"] = float(np.mean(rat[k0:])) if len(rat) > k0 else None
        out["pred_ratio_mean_6_20"] = float(np.mean(prat[k0:]))
        out["ratio_vs_pred_rel"] = (out["ratio_mean_6_20"] / out["pred_ratio_mean_6_20"] - 1) if out["ratio_mean_6_20"] else None
        ok = (status == "ok" and out["capped_steps"] == 0 and out["ratio_vs_pred_rel"] is not None
              and abs(out["ratio_vs_pred_rel"]) <= 0.02)
    else:
        out["CFL_ac"] = v / 0.3
        if status == "ok":
            ex = st(NSTEP * dt)
            r_, u_, p_ = EU.prim(un)
            out["rho_err_rel"] = float(np.linalg.norm(un[0] - ex[0]) / np.linalg.norm(ex[0] - 1))
            out["max_abs_p_minus_p0_over_p0"] = float(np.max(np.abs(p_ - 0.6)) / 0.6)
        ok = status == "ok" and out["capped_steps"] == 0
    out["PASS"] = bool(ok)
    return out, un


CELLS = ["rest_y0.35", "rest_y1", "rest_y2", "rest_y3.5", "rest_y7", "rest_y18", "flow_y1", "flow_y2", "flow_y3.5",
         "spot_c0.5", "spot_c1", "spot_c2"]
if __name__ == "__main__":
    combo = sys.argv[1]
    cells = CELLS if len(sys.argv) < 3 else sys.argv[2].split(",")
    jm, eps, mf = COMBOS[combo]
    Step = (SF.make_step_glin(eps) if jm == "Glin" else SF.make_step_g(jm[2:], eps) if jm.startswith("G:")
            else SF.make_step(jm, eps))
    res = {"doc": __doc__, "combo": combo, "jmode": jm, "epsA": eps, "mfloor": mf, "cells": {}}
    fn = os.path.join(RES, "run_%s.json" % combo)
    if os.path.exists(fn):
        res["cells"] = json.load(open(fn))["cells"]
    T0 = time.time()
    for c in cells:
        try:
            o, ufin = march(Step, mf, c)
        except Exception as ex:     # first step nonfinite etc.
            o, ufin = {"cell": c, "status": "error: %r" % ex, "PASS": False}, None
        if ufin is not None:
            np.save(os.path.join(RES, "states", "%s__%s.npy" % (combo, c)), ufin)
        res["cells"][c] = o
        print(combo, c, o.get("status"), "PASS" if o.get("PASS") else "fail", o.get("ratio_mean_6_20"),
              o.get("pred_ratio_mean_6_20"), o.get("inner_its_per_pass_mean"), o.get("passes_mean"),
              o.get("capped_steps"), o.get("chord_defect_per_pass_median"), round(time.time() - T0), flush=True)
        json.dump(res, open(fn, "w"), indent=1, default=str)
    print("done", time.time() - T0)
