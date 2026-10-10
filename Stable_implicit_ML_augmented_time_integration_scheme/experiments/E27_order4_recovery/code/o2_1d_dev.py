"""E27 Part B' lane O2, laptop mechanism check for hypothesis (d) (frozen kappa' in L) in the 1D mirror of A2.

Differences from a2_ladder (each declared): (1) DEVELOPED start: the reference integrator (classical RK4, h_RK3/32,
linear-weight f) marches the analytic initial state for T_DEV = 100 h_RK3 first, so the initial layer of the analytic
data (which spoiled the A2 1D orders) has decayed; (2) the scheme's start history u_{-1}, u_0 = reference states at
t_dev and t_dev + dt (exact); (3) a FIXED window T_W = 160 h_RK3 after t_dev for every M in {2, 4, 8, 16}
(|x|_max = M h_RK3 |lambda|_max), errors at the common end time.  Heat variants: 'nl' (kappa = kap0 T^3, production),
'kconst' (kappa frozen to kap0 Tc^3: heat linear in T), 'klin' (constant kappa and T = E/(rho0 c_v) in the heat term:
L exact, N = flow only).  Weights: wmode (exact_u = exact phi-weights, dense).  Solve: --tight (a2 definition).
Usage: python o2_1d_dev.py <case> <variant> <wmode> [--tight]  ->  ../results/O2_1d/<case>_<variant>_<wmode>[_tight].json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a2_ladder as A2  # noqa: E402  (read-only reuse: build_case, rk4_to, install_kconst / install_klin)

S27, SA, SE, EH, PB = A2.S27, A2.SA, A2.SE, A2.EH, A2.PB
RES = os.path.join(A2.E27, "results", "O2_1d")
os.makedirs(RES, exist_ok=True)
T_DEV, T_W = 100.0, 160.0
MS = (16, 8, 4, 2)
SAVE = {"on": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case"); ap.add_argument("variant"); ap.add_argument("wmode")
    ap.add_argument("--tight", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--lat", default="un", choices=("un", "xmid", "xend", "rmid", "rend"))
    ap.add_argument("--interp", default="h4", choices=("h4", "h5"))
    ap.add_argument("--fdc", type=float, default=None)
    a = ap.parse_args()
    SAVE["on"] = a.save
    if a.fdc is not None:                                 # DIAGNOSTIC: FD constant of every FD product (production 1e-7)
        SA.CS.EPS_C = float(a.fdc)
    SE.set_weights("B")
    U0, _, _, _ = PB._base(A2.CASEMAP[a.case], 128)
    if a.variant == "kconst":
        A2.install_kconst(float(EH.temperature(U0).max()))
    elif a.variant == "klin":
        A2.install_klin(float((U0[2] / EH.CV).max()))
    else:
        assert a.variant == "nl"
    P = A2.build_case(a.case)
    h = P["h_rk3"]
    dx, k0 = P["dx"], P["kap0"]
    f = lambda V: EH.f_full(V, dx, k0, EH.linear5_left)
    tag = ("%s_%s_%s%s%s" % (a.case, a.variant, a.wmode, "_tight" if a.tight else "", "_save" if a.save else "")
           + ("" if a.lat == "un" else "_L" + a.lat) + ("" if a.interp == "h4" else "_" + a.interp)
           + ("" if a.fdc is None else "_fdc%g" % a.fdc)
           + ("" if os.environ.get("O2_H5_THETA") in (None, "1", "1.0") else "_th" + os.environ["O2_H5_THETA"]))
    fn = os.path.join(RES, tag + ".json")      # (files written before 2026-10-10 13:15 EDT carry the suffix after ".json")
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "cells": {}}
    res.update(case=a.case, variant=a.variant, wmode=a.wmode, tight=a.tight, h_rk3=h, lambda_max=P["lambda_max"],
               kap0=k0, T_dev_over_h=T_DEV, T_w_over_h=T_W, kconst=dict(A2.KCONST))
    t0 = time.perf_counter()
    udev, _ = A2.rk4_to(P["U0"].copy(), T_DEV * h, h / 32, P)
    uend, _ = A2.rk4_to(udev.copy(), T_W * h, h / 32, P)
    uend16, _ = A2.rk4_to(udev.copy(), T_W * h, h / 16, P)
    w = SE.CS.Norm(udev).w
    res["ref_selferr"] = float(np.linalg.norm((uend - uend16) * w))
    res["ref_wall_s"] = time.perf_counter() - t0
    cfg = dict(SA.ADOPTED, tau_in=3e-2, wmode=a.wmode, recon="linear", tight=a.tight)
    for M in MS:
        key = str(M)
        if key in res["cells"]:
            continue
        dt = M * h
        n = int(round(T_W / M))
        u1, _ = A2.rk4_to(udev.copy(), dt, h / 32, P)
        hist = (None, udev, u1, None, f(udev), f(u1))
        tw = time.perf_counter()
        fc, stops, passes = 0, {}, 0
        status = "ok"
        rstate = {"t": dt, "u": u1}                        # reference marcher for the oracle L placements

        def ref_at(t):
            if t < rstate["t"] - 1e-15 * T_W * h:
                raise RuntimeError("reference marcher cannot go back")
            if t > rstate["t"] + 1e-15 * T_W * h:
                rstate["u"], _ = A2.rk4_to(rstate["u"].copy(), t - rstate["t"], h / 32, P)
                rstate["t"] = t
            return rstate["u"]
        for k in range(n - 1):
            un2, un1, un, fn2, fn1, fnn = hist
            tn = (k + 1) * dt                              # time of u_n after t_dev
            if a.lat == "un":
                Ls = None
            elif a.lat == "xmid":
                Ls = 1.5 * un - 0.5 * un1
            elif a.lat == "xend":
                Ls = 2.0 * un - un1
            elif a.lat == "rmid":
                Ls = ref_at(tn + 0.5 * dt).copy()
            else:
                Ls = ref_at(tn + dt).copy()
            cfgk = dict(cfg) if Ls is None else dict(cfg, L_at_state=Ls)
            if a.interp == "h5":
                import o2_h5
                st = o2_h5.StepH5(un, un1, fnn, fn1, dt, dx, k0, cfgk, un2=un2, fn2=fn2)
                ee = SA.CS.EPS_C * (1.0 + np.linalg.norm(un)) / np.linalg.norm(fnn)
                st.Ndn_ext = (f(un + ee * fnn) - fnn) / ee - st.L(fnn)
                fc += 1
            else:
                st = S27.Step27(un, un1, fnn, fn1, dt, dx, k0, cfgk, un2=un2, fn2=fn2)
            u, fu, info = st.run(wall_limit=600.0)
            fc += info["cnt"]["f"]
            passes += info["passes"]
            stops[info["stop"]] = stops.get(info["stop"], 0) + 1
            if info["status"] != "ok":
                status = "step %d %s" % (k + 1, info["stop"])
            hist = (un1, un, u, fn1, fnn, fu)
        u = hist[2]
        e = float(np.linalg.norm((u - uend) * w))
        if SAVE["on"]:
            np.savez(os.path.join(RES, "%s_%s_%s_M%d_end.npz" % (a.case, a.variant, a.wmode, M)), u=u, uref=uend, w=w,
                     dt=dt, lam_max=P["lambda_max"], dx=dx)
        res["lat"] = a.lat
        res["interp"] = a.interp
        res["fd_eps_c"] = SA.CS.EPS_C
        res["cells"][key] = {"M": M, "dt": dt, "x_max": dt * P["lambda_max"], "steps": n - 1, "err": e, "status": status,
                             "f_calls": fc, "passes": passes, "stops": stops, "wall_s": time.perf_counter() - tw}
        json.dump(res, open(fn, "w"), indent=1, default=str)
        print(a.case, a.variant, a.wmode, "M", M, "|x| %.1f" % (dt * P["lambda_max"]), "err %.3e" % e, status, stops,
              "%.0fs" % (time.perf_counter() - tw), flush=True)
    ks = sorted(res["cells"], key=int)
    res["orders"] = {"%s->%s" % (ks[i - 1], ks[i]): float(np.log2(res["cells"][ks[i]]["err"] / res["cells"][ks[i - 1]]["err"]))
                     for i in range(1, len(ks))}
    json.dump(res, open(fn, "w"), indent=1, default=str)
    print("orders", res["orders"], "ref_selferr %.1e" % res["ref_selferr"])


if __name__ == "__main__":
    main()
