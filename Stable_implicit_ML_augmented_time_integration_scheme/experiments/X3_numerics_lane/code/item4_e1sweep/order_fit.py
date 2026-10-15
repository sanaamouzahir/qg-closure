"""X3 item 4: observed temporal order of the strong-heater ladder per E1 acceptance factor F (spec 3.2).

Reads the E31 lane-R entries OURS|H1_128|x<M>|{base,ext}+e36[+<E1 token>] (F = 0.1 without a token; +e1f03 0.3,
+e1f1 1, +e1f001 0.01, +e1f0001 0.001).  Per F and window group (base: 9000 units, ext: 13000 units, never mixed):
  * pair orders between consecutive rungs, each at the LARGEST checkpoint unit both cells recorded;
  * a least-squares slope of log err vs log M over all rungs at the largest unit common to all of them (if any);
  * per cell: status, clause histogram (totals.clauses), passes / step, fraction of steps accepted by E1, wall.
    A cell with < 90 % E1 acceptances does not measure F (flagged; excluded from the fits, listed).
NaN-safe (L016): only finite positive errors enter a log; reductions over finite values only; 'at unit c' labels.
    python order_fit.py [--entries DIR] [--json out/order_fit.json]
"""
import argparse
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ENT = os.path.join(EXP, "E31_lock_scheme", "results", "R", "entries")
TOK = {None: 0.1, "e1f03": 0.3, "e1f1": 1.0, "e1f001": 0.01, "e1f0001": 0.001}
E1_MIN_FRAC = 0.90


def parse_name(path):
    b = os.path.basename(path)[:-5].split("__")
    if len(b) != 4 or b[0] != "OURS" or b[1] != "H1_128":
        return None
    M = int(b[2][1:])
    opts = b[3].split("+")
    mode, rest = opts[0], opts[1:]
    if mode not in ("base", "ext") or "e36" not in rest:
        return None
    rest = [o for o in rest if o != "e36"]
    e1 = [o for o in rest if o in TOK]
    if len(rest) != len(e1) or len(e1) > 1:          # any other option (fftpc, oracle, ...) is not this sweep
        return None
    return M, mode, TOK[e1[0] if e1 else None]


def fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def cell(path):
    d = json.load(open(path))
    r = d.get("row") or {}
    t = r.get("totals") or {}
    cl = dict(t.get("clauses") or {})
    nst = t.get("steps_done")
    e1 = cl.get("E1", 0)
    frac = (e1 / nst) if (fin(nst) and nst > 0) else float("nan")
    errs = {int(k): v for k, v in (r.get("errs") or {}).items() if fin(v) and v > 0}
    return {"status": r.get("status"), "clauses": cl, "steps_done": nst,
            "passes_per_step": (t.get("passes") / nst) if (fin(t.get("passes")) and fin(nst) and nst > 0) else None,
            "e1_frac": frac, "measures_F": bool(np.isfinite(frac) and frac >= E1_MIN_FRAC and r.get("status") == "ok"),
            "errs": errs, "end_units": r.get("end_units"), "wall_s": r.get("entry_wall_s")}


def fit(cells):
    """cells: {M: cell} (one F, one window group, measuring cells only)."""
    Ms = sorted(cells)
    pairs = []
    for a, b in zip(Ms, Ms[1:]):
        com = sorted(set(cells[a]["errs"]) & set(cells[b]["errs"]))
        if not com:
            pairs.append({"M": [a, b], "order": None, "why": "no common checkpoint"})
            continue
        c = com[-1]
        ea, eb = cells[a]["errs"][c], cells[b]["errs"][c]
        pairs.append({"M": [a, b], "at_unit": c, "err": [ea, eb], "order": math.log(eb / ea) / math.log(b / a)})
    ls = None
    if len(Ms) >= 2:
        com = set.intersection(*[set(cells[m]["errs"]) for m in Ms])
        if com:
            c = max(com)
            x = np.log(np.asarray(Ms, dtype=float))
            y = np.log(np.asarray([cells[m]["errs"][c] for m in Ms], dtype=float))
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 2:
                p = np.polyfit(x[ok], y[ok], 1)
                ls = {"at_unit": c, "slope": float(p[0]), "n": int(ok.sum()), "M": [m for m, k in zip(Ms, ok) if k]}
        else:
            ls = {"slope": None, "why": "no checkpoint common to all rungs"}
    return pairs, ls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default=ENT)
    ap.add_argument("--json", default=os.path.join(HERE, "out", "order_fit.json"))
    a = ap.parse_args()
    groups = {}
    for p in glob.glob(os.path.join(a.entries, "OURS__H1_128__x*__*.json")):
        k = parse_name(p)
        if k is None:
            continue
        M, mode, F = k
        groups.setdefault((F, mode), {})[M] = cell(p)
    out = {"entries_dir": a.entries, "E1_MIN_FRAC": E1_MIN_FRAC, "groups": []}
    for (F, mode) in sorted(groups, key=lambda k: (-k[0], k[1])):
        cs = groups[(F, mode)]
        meas = {M: c for M, c in cs.items() if c["measures_F"]}
        pairs, ls = fit(meas)
        g = {"F": F, "window": mode, "rungs": sorted(cs), "measuring": sorted(meas),
             "not_measuring": {M: {"status": c["status"], "e1_frac": c["e1_frac"], "clauses": c["clauses"]}
                               for M, c in cs.items() if not c["measures_F"]},
             "pairs": pairs, "ls": ls,
             "cells": {M: {k: c[k] for k in ("status", "clauses", "passes_per_step", "e1_frac", "end_units", "wall_s")}
                       for M, c in sorted(cs.items())}}
        out["groups"].append(g)
        po = ", ".join("%d->%d %s" % (q["M"][0], q["M"][1], ("%.3f" % q["order"]) if fin(q.get("order")) else "-")
                       for q in pairs)
        print("F=%-6g %-4s rungs %s | pair orders: %s | LS %s | not measuring: %s"
              % (F, mode, sorted(cs), po or "-", ("%.3f at unit %d" % (ls["slope"], ls["at_unit"]))
                 if (ls and fin(ls.get("slope"))) else "-", sorted(g["not_measuring"]) or "none"))
    os.makedirs(os.path.dirname(a.json), exist_ok=True)
    json.dump(out, open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
