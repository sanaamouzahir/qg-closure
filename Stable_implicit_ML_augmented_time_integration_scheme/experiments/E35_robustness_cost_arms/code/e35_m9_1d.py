"""E35 M9 (spec 1.5): 1D epsilon signature of the production scheme, to support or weaken E31 section 4.6(a) before its
cluster cells are read.  Also the 1D order check of M8 (--setfile, base arm only).

Setting = E27 O2-10 "nl" as E31 lane P runs it (E31 code/p_hermite_1d.py, imported read-only): entropy wave with
conduction, 1D periodic N = 128, kappa = kap0 T^3, linear-weight f, developed start (RK4 h_RK3/32 for 100 h_RK3), fixed
window 160 h_RK3, oracle start (u(t_dev), u(t_dev + dt) from the reference: zero start error), the SET's rational
weights in the unmultiplied dense form (p_hermite_1d.StepSet), tight solve (a2 definition: 1e-10 |G0| or the FD-noise
floor), M in {2, 4, 8, 16}, error |(u - u_ref) w| at the common end time.
The ONE change per arm: the slope of the TRUE residual (stepA.StepA.Geval2), e = eps (1 + |u|) / |f(u)| as in production:
  os<eps>  one-sided  Jf = [f(u + e f) - f(u)] / e          eps in {1e-6, 1e-7 (= production), 1e-8, 1e-9, 1e-10}
  c1e-5    central    Jf = [f(u + e f) - f(u - e f)] / (2 e)  eps = 1e-5
The chord's FD products (CS.EPS_C) and the step-1 history slope are unchanged (as E31 4.6(a): only the slope changes).
Identity: arm os1e-7 through the override must equal the un-overridden StepSet bit for bit (checked at M = 16, recorded).
Usage: python e35_m9_1d.py [--set pe_pfloor | --setfile <json>] [--arms os1e-7,os1e-8,...] [--Ms 16,8,4,2]
       -> results/m9/m9_<set>.json (resumable per cell)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E35 = os.path.dirname(HERE)
EXP = os.path.dirname(E35)
sys.path.insert(0, os.path.join(EXP, "E31_lock_scheme", "code"))
sys.path.insert(0, os.path.join(EXP, "E27_order4_recovery", "code"))
ARMS = {"os1e-6": ("one", 1e-6), "os1e-7": ("one", 1e-7), "os1e-8": ("one", 1e-8), "os1e-9": ("one", 1e-9),
        "os1e-10": ("one", 1e-10), "c1e-5": ("central", 1e-5)}
OUT = os.environ.get("E35_M9_OUT") or os.path.join(E35, "results", "m9")      # env: smoke tests only


def make_slope_step(PH, kind, er):
    SA, FM = PH.SA, PH.SA.FM

    class SlopeSet(PH.StepSet):
        def Geval2(self, u, F):
            ff = self.fG if self.c["resid"] == "frozen_un" else self.f
            fu = ff(u)
            nfu = np.linalg.norm(fu)
            e = er * (1.0 + np.linalg.norm(u)) / nfu if nfu > 0 else 0.0
            if e > 0 and kind == "one":
                Jfu = (ff(u + e * fu) - fu) / e
            elif e > 0:
                Jfu = (ff(u + e * fu) - ff(u - e * fu)) / (2.0 * e)
            else:
                Jfu = np.zeros_like(fu)
            N, Nd = FM.NNd(self.L, u, fu, Jfu)
            return F - FM.Lhs8(self.L, self.dt, u, N, Nd), fu, N, Nd
    return SlopeSet


def run_cell(PH, A2, P, udev, uend, w, cls, M, cfg):
    f = lambda V: PH.EH.f_full(V, P["dx"], P["kap0"], PH.EH.linear5_left)
    h = P["h_rk3"]
    dt = M * h
    n = int(round(PH.T_W / M))
    u1, _ = A2.rk4_to(udev.copy(), dt, h / 32, P)
    hist = (None, udev, u1, None, f(udev), f(u1))
    fc, passes, stops, status = 0, 0, {}, "ok"
    tw = time.perf_counter()
    for k in range(n - 1):
        un2, un1, un, fn2, fn1, fnn = hist
        st = cls(un, un1, fnn, fn1, dt, P["dx"], P["kap0"], cfg, un2=un2, fn2=fn2)
        u, fu, info = st.run(wall_limit=600.0)
        fc += info["cnt"]["f"]
        passes += info["passes"]
        stops[info["stop"]] = stops.get(info["stop"], 0) + 1
        if info["status"] != "ok":
            status = "step %d %s" % (k + 2, info["stop"])
        hist = (un1, un, u, fn1, fnn, fu)
    e = float(np.linalg.norm((hist[2] - uend) * w))
    return {"M": M, "dt": dt, "x_max": dt * P["lambda_max"], "steps": n - 1, "err": e, "status": status,
            "f_calls": fc, "passes": passes, "stops": stops, "wall_s": time.perf_counter() - tw}, hist[2]


def main():
    a = sys.argv[1:]
    import p_hermite_1d as PH          # read-only: StepSet, the O2-10 setting (imports a2_ladder)
    A2 = PH.A2
    if "--setfile" in a:
        sf = a[a.index("--setfile") + 1]
        S = json.load(open(sf))
        name = os.path.splitext(os.path.basename(sf))[0]
    else:
        name = a[a.index("--set") + 1] if "--set" in a else "pe_pfloor"
        S = json.load(open(os.path.join(PH.SETS, name + ".json")))
    arms = a[a.index("--arms") + 1].split(",") if "--arms" in a else list(ARMS)
    Ms = [int(x) for x in a[a.index("--Ms") + 1].split(",")] if "--Ms" in a else [16, 8, 4, 2]
    PH.StepSet.SET = S
    PH.SE.set_weights("B")
    P = A2.build_case("ewave")
    h = P["h_rk3"]
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, "m9_%s.json" % name)
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "cells": {}}
    res.update(set=name, case="ewave", variant="nl", tight=True, start="oracle", h_rk3=h, lambda_max=P["lambda_max"],
               kap0=P["kap0"], set_E=S["E"], set_poles=S.get("poles"))
    t0 = time.perf_counter()
    udev, _ = A2.rk4_to(P["U0"].copy(), PH.T_DEV * h, h / 32, P)
    uend, _ = A2.rk4_to(udev.copy(), PH.T_W * h, h / 32, P)
    uend16, _ = A2.rk4_to(udev.copy(), PH.T_W * h, h / 16, P)
    w = PH.SE.CS.Norm(udev).w
    res["ref_selferr"] = float(np.linalg.norm((uend - uend16) * w))
    res["ref_wall_s"] = time.perf_counter() - t0
    cfg = dict(PH.SA.ADOPTED, tau_in=3e-2, recon="linear", tight=True)
    for arm in arms:
        kind, er = ARMS[arm]
        cls = make_slope_step(PH, kind, er)
        for M in Ms:
            key = "%s_%d" % (arm, M)
            if key in res["cells"]:
                continue
            cell, uM = run_cell(PH, A2, P, udev, uend, w, cls, M, cfg)
            cell["arm"] = arm
            if arm == "os1e-7" and M == max(Ms) and "identity_os1e-7_vs_base" not in res:
                bcell, ub = run_cell(PH, A2, P, udev, uend, w, PH.StepSet, M, cfg)
                res["identity_os1e-7_vs_base"] = {"M": M, "bitwise": bool(np.array_equal(uM, ub)),
                                                  "err_override": cell["err"], "err_base": bcell["err"]}
            res["cells"][key] = cell
            json.dump(res, open(fn, "w", newline="\n"), indent=1, default=str)
            print(name, arm, "M", M, "err %.6e" % cell["err"], cell["status"], cell["stops"], "%.0fs" % cell["wall_s"],
                  flush=True)
    C = res["cells"]
    res["orders"] = {}
    for arm in arms:
        ms = sorted(int(k.split("_")[-1]) for k in C if k.rsplit("_", 1)[0] == arm)
        res["orders"][arm] = {"%d->%d" % (m, 2 * m): float(np.log2(C["%s_%d" % (arm, 2 * m)]["err"] /
                                                                    C["%s_%d" % (arm, m)]["err"]))
                              for m in ms if 2 * m in ms}
    json.dump(res, open(fn, "w", newline="\n"), indent=1, default=str)
    print("orders", json.dumps(res["orders"]), "ref_selferr %.1e" % res["ref_selferr"],
          "identity", res.get("identity_os1e-7_vs_base"))


if __name__ == "__main__":
    main()
