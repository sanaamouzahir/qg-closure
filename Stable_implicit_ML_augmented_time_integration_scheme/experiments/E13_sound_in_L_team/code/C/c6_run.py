"""PART_C C6 driver: velocity-in-L factor solvers in d = 1 or 2 dims (c6_factor2d), every background x Mach x theta CFL.
Per cell: iterations, status, true residual, cost / at-rest factor, L applications, inner-solve counts, wall seconds,
and (N^d small enough) the error against a direct sparse solve.  Checkpoint after every cell; per-solve wall noted.
Usage: python c6_run.py <tag> <d> <N> <methods comma> <backgrounds comma: uniform,heater,heater_sym,heater_kp,vortex>
       [machs comma] [theta CFLs comma] [gradu_coupling 0|1]"""
import json, os, sys, time
import numpy as np
import scipy.sparse.linalg as spla
import c6_factor2d as F6
import c_common as C

tag, d, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
METHODS = sys.argv[4].split(",")
BGS = sys.argv[5].split(",")
MACHS = [float(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 else [0.05, 0.3, 0.9]
TCS = [float(x) for x in sys.argv[7].split(",")] if len(sys.argv) > 7 else [1.0, 5.0, 20.0, 50.0]
CPL = bool(int(sys.argv[8])) if len(sys.argv) > 8 else True
fn = "c6_%s.json" % tag
p = os.path.join(C.RES, fn)
out = json.load(open(p)) if os.path.exists(p) else {"doc": __doc__ + "\n" + F6.__doc__, "rows": []}
done = {(r["background"], r["Mach"], r["theta_CFL_ac"], r["method"]) for r in out["rows"]}
rng = np.random.default_rng(11)
T0 = time.time()
for bgk in BGS:
    kind, heat = {"heater_sym": ("heater", "sym"), "heater_kp": ("heater", "kp")}.get(bgk, (bgk, None))
    for Ma in MACHS:
        G = F6.Grid(d, N)
        bg = F6.Background(G, kind, Ma, heat)
        for tc in TCS:
            g = tc * G.dx / bg.cmax
            F = F6.Factor(bg, g, CPL)
            r = rng.standard_normal((bg.nf,) + G.shape)
            if all((bgk, Ma, tc, m) in done or (m.startswith("sneR") and heat is None) for m in METHODS):
                continue
            xd = spla.spsolve(bg.full_matrix(g), r.ravel()).reshape(r.shape) if bg.nf * G.n <= 20000 else None
            c0, w0 = F6.atrest_cost(F, r)
            gradu = float(g * np.abs(F.gradu).max())
            for m in METHODS:
                if (bgk, Ma, tc, m) in done or (m.startswith("sneR") and heat is None):
                    continue
                try:
                    x, info = F6.solve(m, F, r)
                    err = float(np.linalg.norm(x - xd) / np.linalg.norm(xd)) if xd is not None else None
                except Exception as ex:
                    info, err = {"its": None, "status": "error %r" % ex, "cost": None, "true": None, "wall_s": None,
                                 "counts": None, "inner": None}, None
                row = {"background": bgk, "Mach": Ma, "theta_CFL_ac": tc, "method": m, "d": d, "N": N,
                       "theta_CFL_conv_max": float(tc * np.sqrt((bg.vel ** 2).sum(0)).max() / bg.cmax),
                       "g_gradu_max": gradu, "its": info["its"], "status": info["status"], "true_res": info["true"],
                       "err_vs_direct": err, "cost": info["cost"], "atrest_cost": c0, "atrest_wall_s": w0,
                       "cost_over_atrest": info["cost"] / c0 if info["cost"] else None,
                       "wall_s": info["wall_s"], "wall_over_atrest": (info["wall_s"] / w0) if info["wall_s"] and w0 > 0 else None,
                       "counts": info["counts"], "inner": info["inner"], "gradu_coupling": CPL}
                out["rows"].append(row)
                print(bgk, Ma, tc, m, row["its"], row["status"], "cost/atrest %s" % (
                    None if row["cost_over_atrest"] is None else "%.1f" % row["cost_over_atrest"]),
                      "err %s" % err, "wall %.2f" % (row["wall_s"] or 0), flush=True)
                C.dump(fn, out)
print("done", time.time() - T0)
