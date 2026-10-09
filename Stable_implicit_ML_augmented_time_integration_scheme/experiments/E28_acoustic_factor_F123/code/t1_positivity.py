"""E28 T1 positivity audit of the inner-solve states (no clipping anywhere): for every T1 state and CFL, min p and
min T of u_{n-1} = U0, u_n (SSP-RK3 start, linear-weight f) and of the predictor u^P (exact-L SBDF2), and whether G0
is finite.  A non-finite G0 would be reported in the T1 tables as 'nf(pred)', never as a converged/failed inner solve.
Usage: python t1_positivity.py -> results/T1/positivity__<ws>.json + printed table."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e28_precond as P  # noqa: E402
import t1_sweep as T  # noqa: E402


def pT(U):
    rho, u, p = P.EH.prim(U)
    return float(p.min()), float(P.EH.temperature(U).min()), float(rho.min())


ws = P.get_ws()
out = {"ws": ws.name, "cells": []}
print("| state | CFL | M = dt/h_RK3 | pmin u_n | Tmin u_n | pmin uP | Tmin uP | rhomin uP | G0 finite |")
for name in P.STATE_NAMES:
    st = P.build_state(name)
    for cfl in T.CFLS:
        dt = P.dt_of_cfl(st, cfl)
        un1, un, _ = P.start_pair(st, dt)
        dx, k0 = st["dx"], st["kap0"]
        s = P.Step28(un, un1, P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0), dt, dx, k0, ws)
        with np.errstate(all="ignore"):
            G0, uP, F = s.first_residual()
        a, b, _ = pT(un)
        c, d, e = pT(uP)
        fin = bool(np.all(np.isfinite(G0)))
        out["cells"].append({"state": name, "cfl": cfl, "M": dt / st["h_rk3"], "pmin_un": a, "Tmin_un": b, "pmin_uP": c,
                             "Tmin_uP": d, "rhomin_uP": e, "G0_finite": fin})
        print("| %s | %g | %.4g | %.3g | %.3g | %.3g | %.3g | %.3g | %s |" % (name, cfl, dt / st["h_rk3"], a, b, c, d, e, fin), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", "T1", "positivity__%s.json" % ws.name), "w"), indent=1)
