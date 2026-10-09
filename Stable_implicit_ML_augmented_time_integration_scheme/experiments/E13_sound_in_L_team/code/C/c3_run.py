"""PART_C C3 driver: every factor solver of c3_ops on every background, against a direct sparse solve.
Backgrounds (as E9 partE_a_factor): uniform gas (rho 1, p 0.6, c 1) with u = Mach c; heater-like T profile
(T = 1e-3 + 0.5 exp(-((x-0.5)/0.08)^2), p = 6e-4, density contrast 500) with u = Mach x the cold sound speed, heat off
and on (kappa = 0.216 T^3, symmetrised).  Mach 0.05 / 0.3 / 0.9; theta CFL_ac (with c_max) 1 / 5 / 20 / 50; N given.
Per cell and solver: iterations, status, true residual, error vs direct, cost (c3_ops units) and cost / at-rest factor.
Adjoint test of L^T recorded per background.  Writes results/C/c3_factor_N<N>.json (checkpoint after every cell).
Usage: python c3_run.py <N> [methods comma] [backgrounds comma: uniform,heater,heater_heat]"""
import sys
import time

import numpy as np
import scipy.sparse.linalg as spla

import c3_ops as O
import c_common as C

N = int(sys.argv[1])
METHODS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["a_base", "a_full", "c_af", "d_lusgs", "e1_fft", "e2_char",
                                                            "e4_sne", "e4_sne_h"]
BGS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["uniform", "heater", "heater_heat"]
fn = "c3_factor_N%d.json" % N
p = C.os.path.join(C.RES, fn)
out = C.json.load(open(p)) if C.os.path.exists(p) else {"doc": __doc__ + "\n" + O.__doc__, "rows": []}
done = {(r["background"], r["Mach"], r["theta_CFL_ac"], r["method"]) for r in out["rows"]}
rng = np.random.default_rng(11)
T0 = time.time()
for bgk in BGS:
    kind, heat = ("heater", "sym") if bgk == "heater_heat" else (bgk, None)
    for Ma in (0.05, 0.3, 0.9):
        bg, cmax = O.background(kind, Ma, N, heat)
        for tc in (1.0, 5.0, 20.0, 50.0):
            g = tc * bg.dx / cmax
            F = O.Factor(bg, heat, g)
            r = rng.standard_normal((3, N))
            xd = spla.spsolve(F.full(), r.ravel()).reshape(3, N)
            v, w = rng.standard_normal((3, N)), rng.standard_normal((3, N))
            adj = abs(np.vdot(w, F.el.L(v)) - np.vdot(F.LT(w), v)) / abs(np.vdot(w, F.el.L(v)))
            c0 = O.atrest_cost(F, r)
            for m in METHODS:
                if (bgk, Ma, tc, m) in done:
                    continue
                t1 = time.time()
                try:
                    x, info = O.solve(m, F, r)
                    err = float(np.linalg.norm(x - xd) / np.linalg.norm(xd))
                except Exception as ex:
                    info, err = {"its": None, "status": "error %r" % ex, "cost": None, "true": None}, None
                row = {"background": bgk, "Mach": Ma, "theta_CFL_ac": tc, "method": m, "N": N,
                       "theta_CFL_conv_max": float(tc * abs(bg.u).max() / cmax), "its": info["its"],
                       "status": info["status"], "true_res": info.get("true"), "err_vs_direct": err,
                       "cost": info["cost"], "atrest_factor_cost": c0,
                       "cost_over_atrest": (info["cost"] / c0) if info["cost"] else None,
                       "cost_over_Lac": (info["cost"] / (3.0 + (1.0 if heat else 0.0))) if info["cost"] else None,
                       "counts": info.get("counts"), "adjoint_test": float(adj), "wall_s": time.time() - t1}
                out["rows"].append(row)
                print(bgk, Ma, tc, m, row["its"], row["status"], "err %s" % (None if err is None else "%.1e" % err),
                      "cost/atrest %s" % (None if row["cost_over_atrest"] is None else "%.1f" % row["cost_over_atrest"]),
                      "t %.1f" % row["wall_s"], flush=True)
                C.dump(fn, out)
print("done", time.time() - T0)
