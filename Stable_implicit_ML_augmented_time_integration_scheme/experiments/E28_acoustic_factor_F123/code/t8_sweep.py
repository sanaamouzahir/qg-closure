"""E28 T8: inner-solve iterations (T1 harness via t7_sweep.run_cell, read-only reuse) for the T8 arms (t8_arms.ARMS).
Cases: heated wave at rest / at Mach 0.3 (heat 30), CFL (c+|u|) {4, 8, 16, 32}; columns 'prod' (G0, production tau_in,
cap 100) and 'rnd' (white-noise right side, tau 1e-3, cap 400).  GCRO true_check=True on every solve (t7_truecheck). Records iterations, M^-1 wall per application, solve
wall, the M^-1 / H wall ratio (same cell), and raw f-calls of the solve (A products).
Usage: python t8_sweep.py <state> --arms a,b --cols prod,rnd --cfls 4,8 -> results/T8/cells_<state>__<ws>.json (resumable)"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e28_precond as P, t7_sweep as TS, t8_arms as A8, t7_truecheck as TCK  # noqa  (true_check=True on every solve)
TS.make = A8.make                                        # this process only: run_cell builds the T8 arms
TS.FIXED = ()                                            # no Arnoldi extras
RES = os.path.join(os.path.dirname(HERE), "results", "T8"); os.makedirs(RES, exist_ok=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("state"); ap.add_argument("--arms", default=",".join(A8.ARMS))
    ap.add_argument("--cols", default="prod,rnd"); ap.add_argument("--cfls", default="4,8,16,32")
    a = ap.parse_args(); ws = P.get_ws(); st = P.build_state(a.state)
    fn = os.path.join(RES, "cells_%s__%s.json" % (a.state, ws.name))
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__ + "\n" + A8.__doc__, "state": a.state, "ws": ws.name, "cells": {}}
    for cfl in [float(c) for c in a.cfls.split(",")]:
        for col in a.cols.split(","):
            for arm in a.arms.split(","):
                key = "%g|%s|%s" % (cfl, arm, col)
                if key in res["cells"]:
                    continue
                import t8_ramgate; t8_ramgate.wait()  # coordinator RAM rule: >= 1.5 GB free before each cell
                t0 = time.time()
                try:
                    r = TS.run_cell(st, cfl, arm, ws, col)
                    r["arm_change"] = A8.ARMS[arm][0]
                    r["true_check"] = True
                    r["true_restarts"] = TCK.LAST.get("true_restarts")
                except Exception as e:
                    r = {"error": repr(e), "cfl": cfl, "form": arm, "col": col}
                r["cell_wall_s"] = time.time() - t0
                res["cells"][key] = r
                json.dump(res, open(fn + ".tmp", "w"), indent=1, default=str); os.replace(fn + ".tmp", fn)
                print(a.state, key, r.get("its"), r.get("status"), "Minv/H", r.get("minv_over_H"), "solve %.1fs" % r.get("solve_wall_s", -1),
                      r.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
