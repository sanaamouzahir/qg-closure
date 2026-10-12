"""E31 lane P, item 1 DIAGNOSTIC (attribution of the Hermite-vs-oracle end-error gap in p_hermite_1d.py).

Same 1D setting (O2-10 "nl", developed state u(t_dev), set weights, tight solve).  Per M in {16, 8, 4, 2}, one step each
from the exact reference data, error |(u - u_ref) w| against the RK4 h_RK3/32 reference at the step's end:
  herm   : the Hermite one-step form from u(t_dev) to t_dev + dt (as p_hermite_1d.py), FD constant eps_c in {1e-6, 1e-7, 1e-8};
  regular: one regular scheme step from the exact history u(t_dev), u(t_dev + dt) to t_dev + 2 dt (eps_c 1e-7).
Expected (non-stiff modes): local error ratio Hermite / regular = (1/720) / (7/1440) = 2/7 = 0.286.
If herm changes with eps_c, the FD product dominates the start error.
Usage: python p_hermite_1step.py <set>  ->  ../results/P/hermite/1step_<set>.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p_hermite_1d as H1  # noqa: E402

A2, SA, SE, EH = H1.A2, H1.SA, H1.SE, H1.EH


def main():
    name = sys.argv[1]
    S = json.load(open(os.path.join(H1.SETS, name + ".json")))
    Hs = json.load(open(os.path.join(H1.OUT, "hermite_%s.json" % name)))
    H1.StepSet.SET = S
    H1.StepHermite.SET = S
    H1.StepHermite.HSET = Hs
    SE.set_weights("B")
    P = A2.build_case("ewave")
    h, dx, k0 = P["h_rk3"], P["dx"], P["kap0"]
    f = lambda V: EH.f_full(V, dx, k0, EH.linear5_left)
    udev, _ = A2.rk4_to(P["U0"].copy(), H1.T_DEV * h, h / 32, P)
    w = SE.CS.Norm(udev).w
    cfg = dict(SA.ADOPTED, tau_in=3e-2, recon="linear", tight=True)
    eps0 = SA.CS.EPS_C
    out = {"doc": __doc__, "set": name, "cells": {}}
    for M in (16, 8, 4, 2):
        dt = M * h
        u1, _ = A2.rk4_to(udev.copy(), dt, h / 32, P)
        u2, _ = A2.rk4_to(u1.copy(), dt, h / 32, P)
        rec = {"M": M, "x_max": dt * P["lambda_max"]}
        for ec in (1e-6, 1e-7, 1e-8):
            SA.CS.EPS_C = ec
            f0 = f(udev)
            st = H1.StepHermite(udev, udev, f0, f0, dt, dx, k0, cfg)
            uh, _, info = st.run(wall_limit=600.0)
            rec["herm_eps%g" % ec] = float(np.linalg.norm((uh - u1) * w))
            rec["herm_eps%g_stop" % ec] = info["stop"]
        SA.CS.EPS_C = eps0
        st = H1.StepSet(u1, udev, f(u1), f(udev), dt, dx, k0, cfg)
        ur, _, info = st.run(wall_limit=600.0)
        rec["regular"] = float(np.linalg.norm((ur - u2) * w))
        rec["regular_stop"] = info["stop"]
        rec["ratio_herm_over_regular"] = rec["herm_eps1e-07"] / rec["regular"]
        out["cells"][str(M)] = rec
        print(name, rec, flush=True)
        json.dump(out, open(os.path.join(H1.OUT, "1step_%s.json" % name), "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
