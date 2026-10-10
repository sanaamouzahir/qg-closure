"""E28 T7 re-check: the T7 inner-solve cells re-run with GCRO true_check=True (t7_truecheck), written to
results/T7/recheck_<state>__<ws>.json (the original cells_*.json are kept unchanged).  Same harness and forms as
t7_sweep.  Usage: python t7_recheck.py <state> --forms ... --cols ... --cfls ..."""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e28_precond as P, t7_sweep as TS, t7_truecheck as TCK  # noqa
RES = os.path.join(os.path.dirname(HERE), "results", "T7")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("state"); ap.add_argument("--forms"); ap.add_argument("--cols", default="prod")
    ap.add_argument("--cfls", default="0.5,1,2,4,8,12,16,24,32")
    a = ap.parse_args(); ws = P.get_ws(); st = P.build_state(a.state)
    fn = os.path.join(RES, "recheck_%s__%s.json" % (a.state, ws.name))
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "state": a.state, "ws": ws.name, "cells": {}}
    for cfl in [float(c) for c in a.cfls.split(",")]:
        for col in a.cols.split(","):
            for f in a.forms.split(","):
                key = "%g|%s|%s" % (cfl, f, col)
                if key in res["cells"]:
                    continue
                import t8_ramgate; t8_ramgate.wait()  # coordinator RAM rule: >= 1.5 GB free before each cell
                t0 = time.time()
                try:
                    r = TS.run_cell(st, cfl, f, ws, col)
                    r["true_check"] = True
                    r["true_restarts"] = TCK.LAST.get("true_restarts")
                except Exception as e:
                    r = {"error": repr(e)}
                r["cell_wall_s"] = time.time() - t0
                res["cells"][key] = r
                json.dump(res, open(fn + ".tmp", "w"), indent=1, default=str); os.replace(fn + ".tmp", fn)
                print(a.state, key, r.get("its"), r.get("status"), "restarts", r.get("true_restarts"), "true_rel %.1e" % r.get("true_rel", -1), flush=True)


if __name__ == "__main__":
    main()
