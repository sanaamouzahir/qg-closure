"""Laptop smoke of e14_gpu (CPU jax, venv C:/Users/mouza/u1venv): the SAME lockstep / StepE14 / arms code on the
1D-equivalent toy context of E9 Part G (e9_toy_g.Ctx1D, x-only 64 x 2 x 2 states, WENO5-Z + HLLC, its frozen primal
built with the same holder logic as the GPU wrapper), the heat term faked as E9 Part H's smoke did (ScalarAny, kappa=0).
M = 20, 2 steps.  Outputs: results/smoke_toy/ (never the GPU result folders).  Not a numerical result: a wiring check.
Usage: C:/Users/mouza/u1venv/Scripts/python.exe e14_smoke_toy.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KIND = os.environ.get("E14_TOY_KIND", "flow")
os.environ["E14_SUB"] = "smoke_toy" + ("" if KIND == "flow" else "_" + KIND)
os.environ["E14_POOL"] = os.path.join(os.path.dirname(HERE), "results", "smoke_toy_pool" + ("" if KIND == "flow" else "_" + KIND))
EXP = os.path.dirname(os.path.dirname(HERE))
E9 = os.path.join(EXP, "E9_sound_in_L")
sys.path.insert(0, os.path.join(E9, "code", "partD_pilot"))
import e9_toy_g as TG  # noqa: E402  (sets up E8 imports + CPU jax, x64)
sys.path.insert(0, HERE)
import e14_gpu as H  # noqa: E402

H._imports()
sys.path.insert(0, os.path.join(E9, "code", "partG"))
sys.path.insert(0, os.path.join(E9, "code", "partBC"))
src = open(os.path.join(E9, "code", "partBC", "partC4.py")).read().split("def march_wave")[0]
ns = {"__file__": os.path.join(E9, "code", "partBC", "partC4.py")}
exec(compile(src, "partC4.py", "exec"), ns)
U3 = ns["wave_state"](64, 1 / 64, 0.0, 0.0, 1, 1e-2, 16)
cx = TG.Ctx1D(U3)
cx.S.case["domain"] = {a: {"range": [0.0, 1.0], "cells": 64} for a in "xyz"}
cx.ops.sc = TG.C.ScalarAny(cx.S)
cx.ops.scalar_error = None
TG.C.install_temperature_jvp(cx.ops.sc)
fp = dict(cx.frozen_primal)
_, Wn = fp["capture"](cx.S.u)
tm = H.timings(cx, fp, cx.S.u, Wn)
rat = {"fwn": tm["t_fwn_over_tf"], "jvp": tm["t_jvp_frozen_over_tf"], "cap": tm["t_capture_over_tf"]}
print("timings", tm, flush=True)
StepE14 = H.make_step_class()
out = H.lockstep(cx, fp, "SMOKE_TOY|x20", 20.0, 2, StepE14, rat, kind=KIND)
print("lockstep", out, flush=True)
d = os.path.join(H.STEPS, "SMOKE_TOY__x20")
for f in sorted(os.listdir(d)):
    r = json.load(open(os.path.join(d, f)))
    A = r["arms"]
    print(f, "T", A["T"]["stop"], A["T"]["best_pass"], "%.2e" % A["T"]["G_final_true_over_G0"],
          "err %.3e" % A["T"]["one_step_err"], "rk3self %.1e" % r["rk3_self_err_est"], "e_est %.2e" % r["e_est_tight"])
    print("   repeat", r.get("tight_repeat"), "stepR", r.get("stepR_check"))
    p = A["P"]
    print("   P", p["stop"], p["stop_pass"], p.get("answer_ratio"), [(q["k"], "%.1e" % q["G_over_G0"], "%.1e" % q["s"],
                                                                     "%.1e" % q["e_est"]) for q in p["phases"][0]["passes"]])
    print("   stepC_V1235", A.get("stepC_V1235"))
    for a in ("a", "b", "c", "d", "e", "a2"):
        if a in A:
            o = A[a]
            print("   ", a, o["stop"], o.get("accepted"), [ph["n_passes"] for ph in o["phases"]], "Gtrue",
                  o.get("G_true_final_over_G0"), "ratio", o.get("answer_ratio"), "fcount %.1f" % o["cost_fcount"],
                  "wall %.2f" % o["cost"]["wall_s"], o.get("recaptures"), o.get("repeat_diff_over_err"))
