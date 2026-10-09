"""Laptop smoke test of e9_h (CPU jax): the SAME h1 / timings / lockstep functions on the 1D-equivalent toy context of
e9_toy_g (its frozen primal built with the same e9_frozen_primal holder), M = 20, 2 steps.  Outputs go to
results/partH_smoke/ (never to the GPU result folders)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "partD_pilot"))
import e9_toy_g as TG                    # sets up E8 imports + jax (CPU)
sys.path.insert(0, HERE)
import e9_h as H
H.RES = os.path.join(H.E9, "results", "partH_smoke"); H.ENT = os.path.join(H.RES, "entries"); H.STEPS = os.path.join(H.RES, "steps")
G, FP = H._imports()
sys.path.insert(0, os.path.join(H.E9, "code", "partG"))
src = open(os.path.join(H.E9, "code", "partBC", "partC4.py")).read().split("def march_wave")[0]
ns = {"__file__": os.path.join(H.E9, "code", "partBC", "partC4.py")}
sys.path.insert(0, os.path.join(H.E9, "code", "partBC"))
exec(compile(src, "partC4.py", "exec"), ns)
U3 = ns["wave_state"](64, 1 / 64, 0.0, 0.0, 1, 1e-2, 16)
cx = TG.Ctx1D(U3)
cx.S.case["domain"] = {a: {"range": [0.0, 1.0], "cells": 64} for a in "xyz"}   # ScalarAny needs a cubic case; kappa = 0
cx.ops.sc = TG.C.ScalarAny(cx.S)
cx.ops.scalar_error = None
TG.C.install_temperature_jvp(cx.ops.sc)
fp = dict(cx.frozen_primal)
y, W = fp["capture"](cx.S.u)
import jax.numpy as jnp
fp["self_check"] = {"capture_equals_production_f_rel": float(jnp.linalg.norm(y - cx.ops._f(cx.S.u)) / jnp.linalg.norm(cx.ops._f(cx.S.u)))}
StepGwn = H.make_step_gwn(G, fp)
M = 20.0
hist0 = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, G.WK.nsub_of(M), cx.S.h_rk3))
out = {"H1": H.py(H.h1(G, FP, cx, hist0, fp))}
print("H1", json.dumps(out["H1"], default=str)[:900])
out["timings"] = H.py(H.timings(G, cx, fp, hist0["un"], W))
print("timings", out["timings"])
L = H.lockstep(G, cx, "SMOKE|toy", M, 2, StepGwn, fp, tight_first=True)
out["summary"] = H.py(L["summary"])
out["steps"] = H.py(L["steps"])
print("summary", json.dumps(out["summary"]))
for s in out["steps"]:
    print("step", s["step"], {k: (v["stop"], v["passes"], v["inner_cap_hits"], v["G_final_over_G0"], v["one_step_err"]) for k, v in s["arms"].items()},
          s.get("tight_full"), s.get("diff_Gwn_vs_prod_over_one_step_err"), s.get("weight_lag_over_one_step_err"))
os.makedirs(H.RES, exist_ok=True)
json.dump(out, open(os.path.join(H.RES, "smoke_toy.json"), "w"), indent=1, default=str)
