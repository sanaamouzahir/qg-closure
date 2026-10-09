"""E9 Part G item 1: predictor dependence of the converged answer.  One step from the same (u_{n-1}, u_n) with three
predictors (tau_P 1e-3, tau_P 1e-6, u^P = u_n), tight solves, for the residual forms
  frozen_un : G with WENO5-Z weights frozen at u_n (does not depend on u^P by construction)
  lin_uP    : G linearised about u^P with frozen weights at u^P (GPU form; depends on u^P)
  full      : production full WENO5-Z G (reference; may not converge -- reported)
Cells: rest wave y = 1, 2; counter-flow (Mach 0.3) wave y = 1, 2; entropy spot convective CFL 1 (Part F settings:
wave amplitude 1e-4, n = 16, N = 64; spot amplitude 0.2, N = 128).  Floored norm.
Metric: spread = max pairwise |u_a - u_b| over the predictors, divided by the one-step error |u - u_RK3| (fine RK3 from
the same u_n over dt, CFL 0.1, full WENO5-Z).  Writes results/partG/pred.json."""
import itertools
import json
import os
import time

import numpy as np

import gcommon as G

EU, B = G.EU, G.B
RES = os.path.join(B.E9, "results", "partG")
os.makedirs(RES, exist_ok=True)
src = open(os.path.join(G.SF.PBC, "partC4.py")).read().split("def march_wave")[0]
ns = {"__file__": os.path.join(G.SF.PBC, "partC4.py")}
exec(compile(src, "partC4.py", "exec"), ns)
wave_state = ns["wave_state"]


def cell_state(cell):
    kind, val = cell.split("_")
    v = float(val[1:])
    if kind in ("rest", "flow"):
        N = 64; dx = 1.0 / N
        Uf, d = (0.3, -1) if kind == "flow" else (0.0, 1)
        th = 2 * np.pi / 16
        s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
        dt = v / s6 * dx
        un1, un = wave_state(N, dx, -dt, Uf, d, 1e-4, 16), wave_state(N, dx, 0.0, Uf, d, 1e-4, 16)
        smax = 1.0 + Uf
    else:
        N = 128; dx = 1.0 / N
        x = (np.arange(N) + 0.5) * dx
        dt = v * dx / 0.3

        def st(t):
            xx = (x - 0.3 * t) % 1.0
            dd = np.minimum(np.abs(xx - 0.5), 1 - np.abs(xx - 0.5))
            return EU.cons(1 + 0.2 * np.exp(-(dd / 0.05) ** 2), 0.3 * np.ones(N), 0.6 * np.ones(N))
        un1, un = st(-dt), st(0.0)
        smax = 1.3 * 1.2
    return un1, un, dt, dx, smax


G.use_tight(True)
out = {"doc": __doc__, "cells": {}}
T0 = time.time()
for cell in ("rest_y1", "rest_y2", "flow_y1", "flow_y2", "spot_c1"):
    un1, un, dt, dx, smax = cell_state(cell)
    fn1, fn = EU.f_euler(un1, dx), EU.f_euler(un, dx)
    uref = G.rk3_to(un.copy(), dt, dx, smax)
    ent = {"dt": dt, "forms": {}}
    for form in ("frozen_un", "lin_uP", "full"):
        sols, info = {}, {}
        for pred in ("tauP1e-3", "tauP1e-6", "un"):
            S = G.with_predictor(G.RESIDUALS[form](), pred)
            st = S(un, un1, fn, fn1, dt, dx, mfloor=1.0)
            u1, f1, inf = st.run()
            sols[pred] = u1
            info[pred] = {"status": inf["status"], "stop": inf["stop"], "passes": inf["passes"],
                          "final_G_over_G0": inf["outer"][-1]["G_over_G0"] if inf["outer"] else None,
                          "inner": inf["inner_its_per_pass"], "uP_minus_un_rel": None,
                          "err_vs_rk3": float(np.linalg.norm(u1 - uref) / np.linalg.norm(uref - un))}
        e1 = np.mean([info[p]["err_vs_rk3"] for p in sols])
        pairs = {"%s|%s" % (a, b): float(np.linalg.norm(sols[a] - sols[b]) / np.linalg.norm(uref - un))
                 for a, b in itertools.combinations(sols, 2)}
        spread = max(pairs.values())
        ent["forms"][form] = {"runs": info, "pair_diffs_rel_to_step_change": pairs,
                              "one_step_error_rel_to_step_change": float(e1),
                              "spread_over_one_step_error": float(spread / e1) if e1 > 0 else None}
        print(cell, form, "spread/err %.3e" % (spread / e1), "err %.3e" % e1,
              {p: (info[p]["stop"], info[p]["passes"], "%.1e" % (info[p]["final_G_over_G0"] or -1)) for p in info},
              round(time.time() - T0), flush=True)
        json.dump(out | {"cells": out["cells"] | {cell: ent}}, open(os.path.join(RES, "pred_%s.json" % G.TAG), "w"), indent=1,
                  default=str)
    out["cells"][cell] = ent
json.dump(out, open(os.path.join(RES, "pred_%s.json" % G.TAG), "w"), indent=1, default=str)
print("done", time.time() - T0)
