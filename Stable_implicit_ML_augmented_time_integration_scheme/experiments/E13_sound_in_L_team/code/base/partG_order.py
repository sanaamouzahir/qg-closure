"""E9 Part G item 2: temporal order on SMOOTH problems, three residuals (full WENO5-Z G; G frozen at u_n; G linearised
about u^P), relaxed weights, sound in L at rest, tight solves (tau_in 1e-9, stop |G| <= 1e-8 |G0|, see gcommon), floored norm.
Problems (fixed grid; the reference is a fine RK3 on the same grid, so only the time error is measured):
  wave : finite-amplitude smooth sound wave, amplitude 1e-2, n = 32 cells per wavelength, N = 64, gas at rest,
         base step h = 0.5 dx / c  (M = 8 -> acoustic CFL 4)
  spot : entropy spot amplitude 0.2, width 0.05, Mach 0.3, N = 128, base step h = 0.125 dx / U (M = 8 -> convective 1)
dt = M h, M = 1, 2, 4, 8, end time T = 64 h.  History: u(0) and u(dt) from the fine RK3 (CFL 0.1).
Global error at T and one-step error (from the fine-RK3 states at 0 and dt, one step to 2 dt) vs fine RK3 (CFL 0.1);
reference self-error = |RK3(CFL 0.1) - RK3(CFL 0.05)|.  Errors relative to |u_ref - u_bg|.
Usage: python partG_order.py <wave|spot> <full|frozen_un|lin_uP>  -> results/partG/order_<prob>_<form>.json"""
import json
import os
import sys
import time

import numpy as np

import gcommon as G

EU, B = G.EU, G.B
RES = os.path.join(B.E9, "results", "partG")
os.makedirs(RES, exist_ok=True)
prob, form = sys.argv[1], sys.argv[2]
if prob == "wave":
    N = 64; dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    a = 1e-2
    ph = np.cos(2 * np.pi * 2 * x)
    u0 = EU.cons(1 + a * ph, a * ph, 0.6 + a * ph)            # right-going (c = 1, rho = 1)
    ubg = EU.cons(np.ones(N), 0 * x, 0.6 * np.ones(N))
    smax = 1.0 + 2 * a
    h = 0.5 * dx / 1.0
else:
    N = 128; dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    dd = np.minimum(np.abs(x - 0.5), 1 - np.abs(x - 0.5))
    u0 = EU.cons(1 + 0.2 * np.exp(-(dd / 0.05) ** 2), 0.3 * np.ones(N), 0.6 * np.ones(N))
    ubg = EU.cons(np.ones(N), 0.3 * np.ones(N), 0.6 * np.ones(N))
    smax = 1.3 * 1.2
    h = 0.125 * dx / 0.3
T = 64 * h
G.use_tight(True)
T0 = time.time()
uref = G.rk3_to(u0.copy(), T, dx, smax, 0.1)
uref2 = G.rk3_to(u0.copy(), T, dx, smax, 0.05)
scale = np.linalg.norm(uref - ubg)
out = {"doc": __doc__, "problem": prob, "form": form, "h": h, "T": T,
       "reference_self_error_rel": float(np.linalg.norm(uref - uref2) / scale), "rows": []}
Step = G.with_predictor(G.RESIDUALS[form](), "tauP1e-3")
for M in (1, 2, 4, 8):
    dt = M * h
    um1 = u0.copy()
    un = G.rk3_to(u0.copy(), dt, dx, smax, 0.1)
    fm1, fn = EU.f_euler(um1, dx), EU.f_euler(un, dx)
    # one-step error from the exact history
    u2ref = G.rk3_to(un.copy(), dt, dx, smax, 0.1)
    st = Step(un, um1, fn, fm1, dt, dx, mfloor=1.0)
    u2, f2, inf = st.run()
    e1 = float(np.linalg.norm(u2 - u2ref) / scale)
    # global march
    nst = int(round(T / dt)) - 1
    hist = (um1, un, fm1, fn)
    worst_G, notconv, passes = 0.0, 0, []
    status = "ok"
    for k in range(nst):
        a_, b_, c_, d_ = hist
        s = Step(b_, a_, d_, c_, dt, dx, mfloor=1.0)
        u1, f1, inf = s.run()
        if inf["status"] == "nonfinite" or not np.all(np.isfinite(u1)):
            status = "nonfinite at step %d" % (k + 1)
            break
        g = inf["outer"][-1]["G_over_G0"]
        worst_G = max(worst_G, g)
        notconv += int(inf["stop"] != G.TIGHT_NAME)
        passes.append(inf["passes"])
        hist = (b_, u1, d_, f1)
    eg = float(np.linalg.norm(hist[1] - uref) / scale) if status == "ok" else None
    row = {"M": M, "dt": dt, "one_step_err": e1, "one_step_stop": inf["stop"], "global_err": eg, "status": status,
           "steps": nst, "worst_final_G_over_G0": worst_G, "steps_not_converged_to_tight": notconv,
           "passes_mean": float(np.mean(passes)) if passes else None}
    out["rows"].append(row)
    print(prob, form, row, round(time.time() - T0), flush=True)
    json.dump(out, open(os.path.join(RES, "order_%s_%s_%s.json" % (prob, form, G.TAG)), "w"), indent=1, default=str)
r = out["rows"]
for key in ("global_err", "one_step_err"):
    out["slopes_" + key] = [float(np.log2(r[i + 1][key] / r[i][key])) if (r[i][key] and r[i + 1][key]) else None
                            for i in range(len(r) - 1)]
json.dump(out, open(os.path.join(RES, "order_%s_%s_%s.json" % (prob, form, G.TAG)), "w"), indent=1, default=str)
print("slopes", out["slopes_global_err"], out["slopes_one_step_err"], "ref self-error", out["reference_self_error_rel"])
