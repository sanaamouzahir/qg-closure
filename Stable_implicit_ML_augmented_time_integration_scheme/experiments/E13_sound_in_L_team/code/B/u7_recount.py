"""E13 PART_B, item U7: recompute the two 'converged step' counts of E9 Part A2 from the raw entries (read-only on E9).
  strict (table 1a): e9aD_tables.conv_stats counts s['converged']; e8_worker sets converged = status ok AND not capped
                     AND not stalled, stalled = (stop by the 10*floor clause with floor > 1e-4 |G0|).
  1b ("met the S0 1e-6 stop"): s['stop_fired'] == 'S0_rel1e-6' (any capped flag).
Both ratio columns use e9aD_tables' rule: ratio_k = a_k / a_{k-1} over the steps in the set, a_{k-1} = previous step's
amplitude (whatever its status).  Also splits the strict set by stop clause and reports the floor/G0 of floor stops.
Usage: python u7_recount.py  -> results/B/u7_recount.json + printed table."""
import json
import os
import statistics

E13 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
E9 = os.path.join(os.path.dirname(E13), "E9_sound_in_L")
SRC = {"production caps": os.path.join(E9, "results", "partA", "entries", "A1__n%d__y%s.json"),
       "diagnostic caps": os.path.join(E9, "results", "partA_diag", "entries", "D__diag__n%d__y%s.json")}
CELLS = [(4, "0p5"), (4, "1"), (4, "1p5"), (4, "2"), (16, "0p5"), (16, "1"), (16, "1p5"), (16, "2"), (8, "1"), (8, "2"),
         (8, "3")]


def stats(row, pred):
    a_prev, rat, n = row.get("wave_amp0"), [], 0
    for s in row["steps"]:
        a = s.get("wave_amp")
        if pred(s):
            n += 1
            if a is not None and a_prev:
                rat.append(a / a_prev)
        if a is not None:
            a_prev = a
    return n, (statistics.mean(rat) if rat else None)


out = {"doc": __doc__, "cells": []}
print("| n | y | caps | strict n (ratio) | 1b n (ratio) | strict by clause rel/floor | floor-stop floor/G0 max | "
      "1b steps that were capped |")
for n, y in CELLS:
    for caps, pat in SRC.items():
        p = pat % (n, y)
        if not os.path.exists(p):
            continue
        row = json.load(open(p))["row"]
        if "steps" not in row:
            continue
        st = stats(row, lambda s: bool(s.get("converged")))
        b1 = stats(row, lambda s: s.get("stop_fired") == "S0_rel1e-6")
        # consistency: converged == ok & not capped & not stalled; stalled == floor stop & floor/G0 > 1e-4
        for s in row["steps"]:
            exp = s.get("status") == "ok" and not s.get("capped") and not s.get("stalled")
            assert bool(s.get("converged")) == exp, (p, s["step"])
            if s.get("stalled"):
                fl = s.get("floor"); assert s.get("stop_fired") == "S0_10x_floor" and (fl is None or fl > 1e-4 * s["G0_abs"]), (p, s["step"])
        conv = [s for s in row["steps"] if s.get("converged")]
        nrel = sum(1 for s in conv if s["stop_fired"] == "S0_rel1e-6")
        nfl = sum(1 for s in conv if s["stop_fired"] == "S0_10x_floor")
        flmax = max([s["G_final_over_G0"] for s in conv if s["stop_fired"] == "S0_10x_floor"], default=None)
        capmet = sum(1 for s in row["steps"] if s.get("stop_fired") == "S0_rel1e-6" and s.get("capped"))
        rec = {"n": n, "y": y.replace("p", "."), "caps": caps, "strict_n": st[0], "strict_ratio": st[1],
               "met1e-6_n": b1[0], "met1e-6_ratio": b1[1], "strict_by_rel": nrel, "strict_by_floor": nfl,
               "strict_floor_stop_G_over_G0_max": flmax, "met1e-6_but_capped": capmet}
        out["cells"].append(rec)
        f = lambda v: "%.4f" % v if v is not None else "none"
        print("| %d | %s | %s | %d (%s) | %d (%s) | %d / %d | %s | %d |" % (
            n, rec["y"], caps, st[0], f(st[1]), b1[0], f(b1[1]), nrel, nfl, "%.1e" % flmax if flmax else "-", capmet))
json.dump(out, open(os.path.join(E13, "results", "B", "u7_recount.json"), "w"), indent=1)
