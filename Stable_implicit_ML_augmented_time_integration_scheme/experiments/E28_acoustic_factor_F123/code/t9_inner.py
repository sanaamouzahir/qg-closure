"""E28 T9: isolated inner solves (T1 harness: state after one RK3 start, ONE GCRO(10) solve of A delta = G0 from an empty
kept space, production tau_in (3e-2 at rest, 3e-3 flowing), cap 100, TRUE-residual check on) for T9 arms, incl. the
portable F2(a) routes and the variable-velocity states of t9_f2a_portable.  Weights from E28_WEIGHTS.
Per cell: iterations, true residual, and the counters per top-level M^-1 application (shifted solves, B_a matvecs inside
shifted solves, block-FFT conditioner applications, heat Lx / E-row CG matvecs, A_lin products) + wall.
Usage: python t9_inner.py <state> <arm,arm,...> --cfls 1,2,4,8,16 -> results/T9/inner_<ws>.json (resumable)"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import t9_lib as L9  # noqa: E402
import e28_precond as P  # noqa: E402
import t9_f2a_portable as FP  # noqa: E402
RES = os.path.join(os.path.dirname(HERE), "results", "T9")


def get_state(name):
    if name.startswith("velsin"):
        m = int(name.split("_")[1][1:]) / 10.0
        h = int(name.split("_")[2][1:])
        return FP.vel_state(m, h)
    return P.build_state(name)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("state"); ap.add_argument("arms"); ap.add_argument("--cfls", default="1,2,4,8,16")
    a = ap.parse_args(); ws = P.get_ws(); st = get_state(a.state)
    fn = os.path.join(RES, "inner_%s.json" % ws.name)
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "cells": {}}
    for cfl in [float(c) for c in a.cfls.split(",")]:
        dt = P.dt_of_cfl(st, cfl)
        un1, un, _ = P.start_pair(st, dt)
        dx, k0 = st["dx"], st["kap0"]
        for arm in a.arms.split(","):
            key = "%s|%s|%g" % (a.state, arm, cfl)
            if key in res["cells"]:
                continue
            import t8_ramgate; t8_ramgate.wait()
            S = L9.step_class(arm)
            s = S(un, un1, P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0), dt, dx, k0, ws, cfg={"tau_in": st["tau_in"]})
            G0, uP, F = s.first_residual()
            t0 = time.perf_counter()
            prec = s.make_prec(arm)
            tb = time.perf_counter() - t0
            d, rec = s.inner_solve(prec, st["tau_in"], cap=100, b=G0, true_check=True)
            na = max(prec.n_apply, 1)
            per = {k: v / na for k, v in prec.m_cnt.items() if v}
            r = {"state": a.state, "arm": arm, "cfl": cfl, "dt": dt, "M": dt / st["h_rk3"], "tau": st["tau_in"], "its": rec["its"],
                 "status": rec["status"], "true_rel": rec["true_rel"], "true_restarts": rec.get("true_restarts", 0),
                 "per_Minv": per, "Minv_wall_s": prec.m_wall / na, "build_s": tb, "solve_wall_s": rec["wall_s"], "label": prec.label,
                 "ws": ws.name, "stamp": time.strftime("%Y-%m-%d %H:%M:%S")}
            res["cells"][key] = r
            json.dump(res, open(fn + ".tmp", "w"), indent=1); os.replace(fn + ".tmp", fn)
            print("%s its %d %s true %.1e | per M^-1: shift %.1f Bmv_sh %.1f fftc %.1f Sh %.0f Alin %.1f | %.3fs" % (
                key, r["its"], r["status"], r["true_rel"], per.get("shift", 0), per.get("Bmv_shift", 0), per.get("fftc", 0),
                per.get("Sh", 0), per.get("Alin", 0), r["Minv_wall_s"]), flush=True)


if __name__ == "__main__":
    main()
