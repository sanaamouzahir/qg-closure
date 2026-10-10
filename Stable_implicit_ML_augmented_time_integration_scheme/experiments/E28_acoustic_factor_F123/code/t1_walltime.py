"""E28 T1: controlled MEASURED cost of one M^-1 application (the sweep's per-cell walls are contaminated by the
other streams' load and Python overhead and scatter by 10x; this script measures in one tight window).
For each (state, CFL) and form: build the preconditioner once, then R rounds of [one f(u_n) ; one M^-1 v_r] with
v_r = G0 + small random perturbation (fresh vector each round), perf_counter around each; ratio = median(M^-1 wall) /
median(f wall) measured in the SAME rounds (interleaved, so machine-load drifts cancel to first order).  Also the
counted cost per application with (a) the 1D-measured unit weights and (b) T4's recommended 3D weight w_S = 0.04
(scalar shifted matvec / f; T4 LOG entry) with the other 1D weights unchanged - labelled separately.
Usage: python t1_walltime.py [--states ...] [--cfls 1,4,8] [--rounds 15] -> results/T1/walltime__<ws>.json"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e28_precond as P  # noqa: E402
import t1_sweep as T  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "results", "T1")
FORMS = ("H", "H-exH", "F1", "F2", "F1-exH", "F2-exH", "F1-S3", "F2-S3", "F3ad-k1-F1", "F3ad-k2-F1", "F3ad-k3-F1",
         "F3ad-k1-F2", "F3ad-k2-F2", "F3ad-k3-F2", "F3k2-F1", "F3k2-F2", "F3ad-k2-F1-exH", "F3ad-k2-F2-exH")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="wave_rest_h30,spot_rest_h30,wave_m03_h30,spot_m03_h30,wave_m07_h30,wave_rest_h1000")
    ap.add_argument("--cfls", default="1,4,8")
    ap.add_argument("--rounds", type=int, default=15)
    a = ap.parse_args()
    ws = P.get_ws()
    fn = os.path.join(RES, "walltime__%s.json" % ws.name)
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "ws": ws.name, "cells": {}}
    rng = np.random.default_rng(7)
    for name in a.states.split(","):
        st = P.build_state(name)
        uc = P.unit_costs(st, reps=100)
        for cfl in [float(c) for c in a.cfls.split(",")]:
            dt = P.dt_of_cfl(st, cfl)
            un1, un, _ = P.start_pair(st, dt)
            dx, k0 = st["dx"], st["kap0"]
            fn_, fn1 = P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0)
            s0 = P.Step28(un, un1, fn_, fn1, dt, dx, k0, ws)
            G0, _, _ = s0.first_residual()
            for fname in FORMS:
                key = "%s|%g|%s" % (name, cfl, fname)
                if key in res["cells"]:
                    continue
                form, opts = T.FORMS[fname]
                s = P.Step28(un, un1, fn_, fn1, dt, dx, k0, ws)
                pr = s.make_prec(form, **opts)
                pr.apply(G0)                                   # warm-up (factorisations, caches)
                pr.n_apply, pr.m_wall, pr.m_cnt = 0, 0.0, {}
                tf, tm = [], []
                for r in range(a.rounds):
                    v = G0 * (1.0 + 1e-3 * rng.standard_normal(G0.shape))
                    t0 = time.perf_counter()
                    P.f_lin(un, dx, k0)
                    tf.append(time.perf_counter() - t0)
                    t0 = time.perf_counter()
                    pr.apply(v)
                    tm.append(time.perf_counter() - t0)
                mc = {k: v / pr.n_apply for k, v in pr.m_cnt.items() if v}
                uc3 = dict(uc, w_S=0.04)
                rec = {"state": name, "cfl": cfl, "form": fname, "label": pr.label, "dt": dt, "M_dt_rk3": dt / st["h_rk3"],
                       "wall_ratio_median": float(np.median(tm) / np.median(tf)), "t_f_median_s": float(np.median(tf)),
                       "t_minv_median_s": float(np.median(tm)), "t_minv_iqr_s": [float(np.percentile(tm, 25)), float(np.percentile(tm, 75))],
                       "cnt_per_apply": mc, "counted_1D": P.counted_cost(mc, uc), "counted_wS0.04": P.counted_cost(mc, uc3),
                       "unit_costs": uc, "ws": ws.name}
                res["cells"][key] = rec
                print(key, pr.label, "wall %.1f f  counted1D %.1f  counted(wS 0.04) %.1f" % (
                    rec["wall_ratio_median"], rec["counted_1D"], rec["counted_wS0.04"]), flush=True)
                json.dump(res, open(fn + ".tmp", "w"), indent=1)
                os.replace(fn + ".tmp", fn)


if __name__ == "__main__":
    main()
