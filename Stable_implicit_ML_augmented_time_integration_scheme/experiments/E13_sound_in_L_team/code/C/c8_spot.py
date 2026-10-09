"""PART_C C8b: is the entropy-spot limit of velocity in L (fails from acoustic CFL 5 at Mach 0.3 while the linear inner
limit is 6.6) set by the WENO5-Z weights?  Same spot march (amplitude 0.2, width 0.05, N = 128, Mach 0.3, 20 steps,
ruled stop rule, floored norm, production caps) with two residuals: 'frz' = WENO5-Z frozen at u_n (as C8) and
'lin5' = linear-weight (upwind-5) flux everywhere (residual, chord and history).  Operator and weights as given.
Usage: python c8_spot.py <weights B|relaxed> <tag> <operator none|euler_sne> <conv CFLs comma> [Mach]"""
import json, os, sys, time
import numpy as np
import c_common as C

ws, tag, opn = sys.argv[1], sys.argv[2], sys.argv[3]
cfls = [float(x) for x in sys.argv[4].split(",")]
Ma = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3
opf = None
if opn != "none":
    import c_ops_step as OS
    opf = OS.factory(opn)
C.set_weights(ws)
fn = "c8_spot_%s.json" % tag
p = os.path.join(C.RES, fn)
res = json.load(open(p)) if os.path.exists(p) else {"doc": __doc__, "cells": {}}
N, nstep, wall = 128, 20, 300
for cc in cfls:
    for var in ("lin5", "frz"):
        key = "%s_c%g" % (var, cc)
        if key in res["cells"]:
            continue
        dx = 1.0 / N; dt = cc * dx / Ma
        un1, un = C.spot_state(N, Ma, -dt), C.spot_state(N, Ma, 0.0)
        if var == "lin5":
            S = C.make_step(C.CS.Step1D, opf); kw = {"recon": C.EU.linear5_left}
            f = lambda U: C.EU.f_euler(U, dx, C.EU.linear5_left)
        else:
            S = C.make_step(C.step_frozen_un(), opf); kw = {}
            f = lambda U: C.EU.f_euler(U, dx)
        fn1, fn0 = f(un1), f(un)
        rows, status, t0 = [], "ok", time.time()
        for n in range(nstep):
            if time.time() - t0 > wall:
                status = "wall limit after %d steps" % n; break
            s = S(un, un1, fn0, fn1, dt, dx, mfloor=1.0, **kw)
            try:
                u1, f1, info = s.run()
            except Exception as ex:
                status = "error at step %d: %r" % (n + 1, ex); break
            info["nAf"] = int(getattr(s, "nAf", 0)); rows.append(info)
            if info["status"] == "nonfinite" or not np.all(np.isfinite(u1)):
                status = "nonfinite at step %d" % (n + 1); break
            if info["stop"] == "S0fix_FAIL_floor":
                status = "failed_stop_rule at step %d" % (n + 1); break
            un1, fn1, un, fn0 = un, fn0, u1, f1
        o = C.summarise(rows)
        o.update({"variant": var, "CFL_conv": cc, "CFL_ac": cc / Ma, "Mach": Ma, "dt": dt, "status": status,
                  "wall_s": time.time() - t0, "f_calls_total": int(sum(r["n_f"] + r.get("nAf", 0) for r in rows)),
                  "weights": C.CURRENT["name"], "operator": opn, "stop_rule": C.STOP_RULE})
        if status == "ok":
            ex = C.spot_state(N, Ma, nstep * dt)
            o["rho_err_rel"] = float(np.linalg.norm(un[0] - ex[0]) / np.linalg.norm(ex[0] - 1))
        o["PASS"] = bool(status == "ok" and o["capped_steps"] == 0)
        res["cells"][key] = o
        print(key, status, "PASS" if o["PASS"] else "fail", "capped", o["capped_steps"], "its/pass",
              o["inner_its_per_pass_mean"], "f/step", o["f_calls_per_step_incl_FD_products"], "wall %.0f" % o["wall_s"],
              "rho_err", o.get("rho_err_rel"), o["stops"], flush=True)
        C.dump(fn, res)
