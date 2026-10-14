"""E31 v2.4 section 5.0 / 5.2 machine check (1D order) of the new Stage-1 arm '+herm2' (two Hermite half-steps).

Setting, steps and reference = lane P's p_hermite_1d.py exactly (imported read-only: StepSet, StepHermite, the O2-10
'nl' entropy wave with conduction, N = 128, developed start at 100 h_RK3, fixed window 160 h_RK3, tight solve,
M in {16, 8, 4, 2}, the set's rational weights).  One start added:
  herm2: u_a by the Hermite one-step form from u(t_dev) over dt/2, u_1 by the Hermite one-step form from u_a over
         dt/2 (each with its own FD product for Ndot at its start state, implicit-Euler predictor, tight solve), then
         the same n - 1 scheme steps with the history u(t_dev), u_1 (nodes t_dev and t_dev + dt).
The oracle errors are read from lane P's 1d_<set>.json (same code, same CPU arithmetic); oracle M = 16 is recomputed
here as a determinism check (must agree to 1e-12 relative).
Read by the 5.4 rule (ruling 1): excess e_herm2 - e_oracle scales as dt^5 (p_start ~ 5) and is at most one regular
step's local error; expected excess ~ (2 (1/2)^5 / 720) / (1/720) = 1/16 of the Hermite one-step start's.
Usage: python p_herm2_1d.py <set>  ->  ../results/P/hermite/1d_herm2_<set>.json (resumable per cell)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p_hermite_1d as P1  # noqa: E402  (read-only)

A2, S27, SA, SE, EH = P1.A2, P1.S27, P1.SA, P1.SE, P1.EH


def main():
    name = sys.argv[1]
    S = json.load(open(os.path.join(P1.SETS, name + ".json")))
    H = json.load(open(os.path.join(P1.OUT, "hermite_%s.json" % name)))
    assert S["E"] == H["E"] and S["P"] == H["P"]
    P1.StepSet.SET = S
    P1.StepHermite.SET = S
    P1.StepHermite.HSET = H
    SE.set_weights("B")
    P = A2.build_case("ewave")
    h, dx, k0 = P["h_rk3"], P["dx"], P["kap0"]
    f = lambda V: EH.f_full(V, dx, k0, EH.linear5_left)
    old = json.load(open(os.path.join(P1.OUT, "1d_%s.json" % name)))
    fn = os.path.join(P1.OUT, "1d_herm2_%s.json" % name)
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "cells": {}}
    res.update(set=name, case="ewave", variant="nl", tight=True, h_rk3=h, T_dev_over_h=P1.T_DEV, T_w_over_h=P1.T_W,
               oracle_and_hermite_from="results/P/hermite/1d_%s.json" % name)
    udev, _ = A2.rk4_to(P["U0"].copy(), P1.T_DEV * h, h / 32, P)
    uend, _ = A2.rk4_to(udev.copy(), P1.T_W * h, h / 32, P)
    w = SE.CS.Norm(udev).w
    cfg = dict(SA.ADOPTED, tau_in=3e-2, recon="linear", tight=True)
    jobs = [(M, "herm2") for M in P1.MS] + [(16, "oracle_recheck")]
    for M, start in jobs:
        key = "%s_%d" % (start, M)
        if key in res["cells"]:
            continue
        dt = M * h
        n = int(round(P1.T_W / M))
        tw = time.perf_counter()
        fc, passes, stops, status, halves = 0, 0, {}, "ok", []
        if start == "oracle_recheck":
            u1, _ = A2.rk4_to(udev.copy(), dt, h / 32, P)
            f1, fu1 = f(udev), f(u1)
        else:
            ua = udev
            for k in range(2):
                fa = f(ua)
                fc += 1
                st = P1.StepHermite(ua, ua, fa, fa, 0.5 * dt, dx, k0, cfg)
                ub, fub, info = st.run(wall_limit=600.0)
                fc += info["cnt"]["f"]
                passes += info["passes"]
                stops[info["stop"]] = stops.get(info["stop"], 0) + 1
                if info["status"] != "ok":
                    status = "half-step %s %s" % ("ab"[k], info["stop"])
                uref, _ = A2.rk4_to(udev.copy(), (k + 1) * 0.5 * dt, h / 32, P)
                halves.append({"passes": info["passes"], "stop": info["stop"], "status": info["status"],
                               "f": info["cnt"]["f"] + 1, "err_vs_ref": float(np.linalg.norm((ub - uref) * w))})
                ua = ub
            u1, fu1 = ub, fub
            f1 = f(udev)
        hist = (None, udev, u1, None, f1, fu1)
        for k in range(n - 1):
            un2, un1, un, fn2, fn1, fnn = hist
            st = P1.StepSet(un, un1, fnn, fn1, dt, dx, k0, cfg, un2=un2, fn2=fn2)
            u, fu, info = st.run(wall_limit=600.0)
            fc += info["cnt"]["f"]
            passes += info["passes"]
            stops[info["stop"]] = stops.get(info["stop"], 0) + 1
            if info["status"] != "ok":
                status = "step %d %s" % (k + 2, info["stop"])
            hist = (un1, un, u, fn1, fnn, fu)
        e = float(np.linalg.norm((hist[2] - uend) * w))
        res["cells"][key] = {"start": start, "M": M, "dt": dt, "steps_after_start": n - 1, "err": e, "status": status,
                             "f_calls": fc, "passes": passes, "stops": stops, "half_steps": halves or None,
                             "wall_s": time.perf_counter() - tw}
        json.dump(res, open(fn, "w", newline="\n"), indent=1, default=str)
        print(name, start, "M", M, "err %.6e" % e, status, stops, "%.0fs" % (time.perf_counter() - tw), flush=True)
    C, O = res["cells"], old["cells"]
    eo = {M: O["oracle_%d" % M]["err"] for M in P1.MS}
    eh = {M: O["hermite_%d" % M]["err"] for M in P1.MS}
    e2 = {M: C["herm2_%d" % M]["err"] for M in P1.MS}
    res["oracle_recheck_rel"] = abs(C["oracle_recheck_16"]["err"] / eo[16] - 1.0)
    res["ratio_herm2_over_oracle"] = {str(M): e2[M] / eo[M] for M in P1.MS}
    res["ratio_hermite_over_oracle"] = {str(M): eh[M] / eo[M] for M in P1.MS}
    res["excess_herm2"] = {str(M): e2[M] - eo[M] for M in P1.MS}
    res["excess_hermite"] = {str(M): eh[M] - eo[M] for M in P1.MS}
    res["excess_ratio_herm2_over_hermite"] = {str(M): (e2[M] - eo[M]) / (eh[M] - eo[M]) for M in P1.MS}
    ps = {}
    for M in (2, 4, 8):
        a, b = e2[M] - eo[M], e2[2 * M] - eo[2 * M]
        ps["%d->%d" % (M, 2 * M)] = float(np.log2(b / a)) if (a > 0 and b > 0) else None
    res["p_start_herm2"] = ps
    res["orders_herm2"] = {"%d->%d" % (M, 2 * M): float(np.log2(e2[2 * M] / e2[M])) for M in (2, 4, 8)}
    res["orders_oracle"] = old.get("orders_oracle")
    res["determinism_ok"] = res["oracle_recheck_rel"] <= 1e-12
    json.dump(res, open(fn, "w", newline="\n"), indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("oracle_recheck_rel", "ratio_herm2_over_oracle", "ratio_hermite_over_oracle",
                                          "excess_ratio_herm2_over_hermite", "p_start_herm2", "orders_herm2",
                                          "orders_oracle")}, indent=1))


if __name__ == "__main__":
    main()
