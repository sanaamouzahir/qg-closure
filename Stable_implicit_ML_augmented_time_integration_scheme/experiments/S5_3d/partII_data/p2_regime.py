"""p2_regime.py -- Part II data spec (20 Nov 2026), job J10: one row per 3-D HERM run with its acoustic Peclet and Courant
numbers (from J3) and its rejection record (from the J5 run table).  Offline arithmetic and joins only (numpy / csv);
no fit is made here: no fitting procedure for CFL_a^(7/4) = 0.97 Pe_a exists in the code or the delivered folders, so
none is invented.

Inputs:  --runs   PartII_data_J5_<date>/runs.csv (the converted lock records: one row per run, with the Section 9
                  fields q_k_median_full_passes, steps_fell_back, full_rejected_*, full_att, full_acc, steps, predictor)
         --flow   the J3 output folder (flow_numbers.csv, cfl.csv of p2_flow_numbers.py)
Output:  regime.csv, README_columns.md in --out.  A run whose case or N has no J3 row is kept with those cells EMPTY
(listed in the README), never filled from another case or N.
    python -B p2_regime.py --runs RUNS --flow FLOW --out OUT [--arms herm_lock6,herm_rational,locked]"""
import argparse
import csv
import math
import os
import sys

HERM_ARMS = ("herm_lock6", "herm_rational", "locked")


def rd(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def build(runs, flow_rows, cfl_rows, arms):
    pe = {}
    for r in flow_rows:
        pe[(r["case"], r["which"])] = r
    cfl = {(r["case"], int(r["N"])): r for r in cfl_rows}
    out, missing = [], []
    for r in runs:
        if r["arm"] not in arms:
            continue
        case, N = r["case"], int(r["N"])
        a, b, c = pe.get((case, "t0")), pe.get((case, "T")), cfl.get((case, N))
        if a is None or b is None or c is None:
            missing.append("%s N %d (%s)" % (case, N, r["arm"]))
        steps, fb = f(r["steps"]), f(r["steps_fell_back"])
        att, acc = f(r["full_att"]), f(r["full_acc"])
        cap = f(r["full_rejected_pass_cap"])
        pea = [f(x["Pe_a"]) for x in (a, b) if x is not None]
        out.append(dict(
            case=case, lambda0=r["kappa0"], N=N, dt=r["dt"], arm=r["arm"], predictor=r["predictor"], rules=r["rules"],
            source=r["source"], completed=r["completed"],
            Pe_a_t0=(a or {}).get("Pe_a", ""), Pe_a_T=(b or {}).get("Pe_a", ""),
            Pe_a_min=(min(pea) if len(pea) == 2 else ""),
            CFL_a_t0=(c or {}).get("CFL_a_t0", ""), CFL_a_T=(c or {}).get("CFL_a_T", ""), CFL_a=(c or {}).get("CFL_a", ""),
            any_full_step_rejected=("" if att is None or acc is None else int(att - acc > 0)),
            n_full_steps_rejected=("" if att is None or acc is None else int(att - acc)),
            share_rejected=("" if not steps or fb is None else fb / steps),
            median_q=r["q_k_median_full_passes"],
            cap_60_reached=("" if cap is None else int(cap > 0)),
            max_passes_full_attempt=r["max_passes_full_attempt"]))
    return out, missing


DOC = """# regime.csv columns (p2_regime.py)
case, lambda0, N, dt, arm, predictor, rules, source, completed (from the J5 run table);
Pe_a_t0, Pe_a_T (J3 flow_numbers.csv at the window start and end), Pe_a_min (their min);
CFL_a_t0, CFL_a_T, CFL_a (J3 cfl.csv: max(|u| + c_s) dt / dx at t0, at T, their max);
any_full_step_rejected (0/1: full_att > full_acc), n_full_steps_rejected, share_rejected (steps_fell_back / steps: steps
redone in halves over counted steps), median_q (Section 9 q_k: median measured rate over full-step passes),
cap_60_reached (0/1: full_rejected_pass_cap > 0; under the lock the exit rule rejects by k = 19, so it is 0 by
construction for lock arms), max_passes_full_attempt.
No fit: the procedure behind CFL_a^(7/4) = 0.97 Pe_a was not found anywhere.
"""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--flow", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(HERM_ARMS))
    a = ap.parse_args(argv)
    out, missing = build(rd(a.runs), rd(os.path.join(a.flow, "flow_numbers.csv")),
                         rd(os.path.join(a.flow, "cfl.csv")), tuple(a.arms.split(",")))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "regime.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    with open(os.path.join(a.out, "README_columns.md"), "w") as fh:
        fh.write(DOC + "\nRuns with no J3 row (Pe_a / CFL_a empty): %d\n%s\n" % (len(missing), "\n".join(missing)))
    print("%d HERM runs, %d without a J3 row" % (len(out), len(missing)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
