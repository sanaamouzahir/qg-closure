"""E28 T7 diagnostic (one change): heated states, the same forms with the heat block solved EXACTLY (heat CG to 1e-10
instead of the production 1e-3) - separates the inexact heat block from the acoustic factor beyond CFL 4.
Harness = t7_sweep.run_cell protocol (T1). Usage: python t7_exh_probe.py -> results/T7/T7_exh_probe.json"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e28_precond as P, t7_sweep as TS  # noqa
RES = os.path.join(os.path.dirname(HERE), "results", "T7"); fn = os.path.join(RES, "T7_exh_probe.json")
out = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "cells": {}}
ws = P.get_ws()
for name in ("wave_rest_h30", "wave_m03_h30"):
    st = P.build_state(name)
    for cfl in (4, 8, 16, 32):
        for fname in ("H", "F2", "F2a", "F3adA-k2-F2a"):
            for col in ("prod", "rnd"):
                key = "%s|%g|%s|%s" % (name, cfl, fname, col)
                if key in out["cells"]:
                    continue
                t0 = time.time()
                dt = P.dt_of_cfl(st, cfl); un1, un, _ = P.start_pair(st, dt)
                dx, k0 = st["dx"], st["kap0"]
                s = P.Step28(un, un1, P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0), dt, dx, k0, ws)
                G0, _, _ = s.first_residual()
                tau, cap = (st["tau_in"], 100) if col == "prod" else (1e-3, 400)
                if col == "rnd":
                    G0 = np.random.default_rng(7).standard_normal(G0.shape) / s.w
                prec = TS.make(s, fname)
                prec.tau_cg = 1e-10
                if prec.inner is not None:
                    prec.inner.tau_cg = 1e-10
                d, rec = s.inner_solve(prec, tau, cap=cap, b=G0)
                out["cells"][key] = {"its": rec["its"], "status": rec["status"], "ritz": P.ritz_extremes(rec["ritz"]),
                                     "dt": dt, "M_dt_rk3": dt / st["h_rk3"], "wall_s": time.time() - t0, "label": prec.label + "-exH"}
                json.dump(out, open(fn, "w"), indent=1, default=str)
                print(key, rec["its"], rec["status"], "%.0fs" % (time.time() - t0), flush=True)
