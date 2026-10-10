"""E28 T1: measured cost of one M^-1 application, v2 (supersedes t1_walltime.py, whose per-form timing windows were
separated in time: machine-load drift between forms gave impossible ratios, e.g. F1 = H + mu^-1 cheaper than H).
Here, per (state, CFL): all preconditioners are built first; then R rounds, each round = one f(u_n) and one M^-1
application of EVERY form, in a shuffled order, on the same fresh vector; the cost of form X in that round =
wall(X) / wall(f of the round), and its ratio to heat-only = wall(X) / wall(H) (exH forms: / wall(H-exH)) IN THE SAME
ROUND; reported = median over rounds (and the 25/75 percentiles).  Counted cost per application alongside (1D unit
weights and T4's 3D w_S = 0.04).  Usage: python t1_walltime2.py [--rounds 11] -> results/T1/walltime2__<ws>.json"""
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
FORMS = ("H", "H-exH", "F1", "F2", "F1-exH", "F2-exH", "F3ad-k1-F1", "F3ad-k2-F1", "F3ad-k3-F1",
         "F3ad-k1-F2", "F3ad-k2-F2", "F3ad-k3-F2", "F3k2-F1", "F3k2-F2", "F3ad-k2-F2-exH")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="wave_rest_h30,spot_rest_h30,wave_m03_h30,spot_m03_h30,wave_m07_h30,wave_rest_h1000")
    ap.add_argument("--cfls", default="1,4,8")
    ap.add_argument("--rounds", type=int, default=11)
    a = ap.parse_args()
    ws = P.get_ws()
    fn = os.path.join(RES, "walltime2__%s.json" % ws.name)
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "ws": ws.name, "cells": {}}
    rng = np.random.default_rng(11)
    for name in a.states.split(","):
        st = P.build_state(name)
        uc = P.unit_costs(st, reps=100)
        uc3 = dict(uc, w_S=0.04)
        for cfl in [float(c) for c in a.cfls.split(",")]:
            if "%s|%g|H" % (name, cfl) in res["cells"]:
                continue
            dt = P.dt_of_cfl(st, cfl)
            un1, un, _ = P.start_pair(st, dt)
            dx, k0 = st["dx"], st["kap0"]
            fn_, fn1 = P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0)
            G0, _, _ = P.Step28(un, un1, fn_, fn1, dt, dx, k0, ws).first_residual()
            pr = {}
            for f in FORMS:
                form, opts = T.FORMS[f]
                s = P.Step28(un, un1, fn_, fn1, dt, dx, k0, ws)
                pr[f] = s.make_prec(form, **opts)
                pr[f].apply(G0)
                pr[f].n_apply, pr[f].m_wall, pr[f].m_cnt = 0, 0.0, {}
            tw = {f: [] for f in FORMS}
            tf = []
            for r in range(a.rounds):
                v = G0 * (1.0 + 1e-3 * rng.standard_normal(G0.shape))
                t0 = time.perf_counter()
                P.f_lin(un, dx, k0)
                tf.append(time.perf_counter() - t0)
                for f in rng.permutation(FORMS):
                    t0 = time.perf_counter()
                    pr[f].apply(v)
                    tw[f].append(time.perf_counter() - t0)
            tf = np.array(tf)
            for f in FORMS:
                h = "H-exH" if f.endswith("exH") else "H"
                x = np.array(tw[f])
                rr = x / np.array(tw[h])
                mc = {k: v / pr[f].n_apply for k, v in pr[f].m_cnt.items() if v}
                rec = {"state": name, "cfl": cfl, "form": f, "label": pr[f].label, "dt": dt, "M_dt_rk3": dt / st["h_rk3"],
                       "wall_f_median": float(np.median(x / tf)), "ratio_to_H_median": float(np.median(rr)),
                       "ratio_to_H_p25_p75": [float(np.percentile(rr, 25)), float(np.percentile(rr, 75))],
                       "cnt_per_apply": mc, "counted_1D": P.counted_cost(mc, uc), "counted_wS0.04": P.counted_cost(mc, uc3),
                       "rounds": a.rounds, "ws": ws.name}
                res["cells"]["%s|%g|%s" % (name, cfl, f)] = rec
                print(name, cfl, f, "wall %.1f f  ratio %.2f [%.2f, %.2f]  counted1D %.1f  wS0.04 %.1f" % (
                    rec["wall_f_median"], rec["ratio_to_H_median"], *rec["ratio_to_H_p25_p75"], rec["counted_1D"],
                    rec["counted_wS0.04"]), flush=True)
            json.dump(res, open(fn + ".tmp", "w"), indent=1)
            os.replace(fn + ".tmp", fn)


if __name__ == "__main__":
    main()
