"""j4_sx0.py -- S-X0 of TO_LANE_012 B2: a READER over the ladder's output (J2, NIGHT/j2r2; nothing is run, nothing is
written there).  The attempts of J2-fast's stencil arm (LIN ONE, gate 0.5) that FIRED and were then REJECTED (34 in
FROM_LANE_009_rate_trajectories_j2fast.csv: 26 for rate above 1, 8 for the pass budget), looked up at the same case,
rung and step under LIN ALT gate 0.5 and LIN ONE gates 0.4 and 0.6 (and, for context, HERM and Anderson depth 1):
accepted or not, passes, fires, stop reason, and the cost of that step (the run's hl_records_v2/step_costs.csv, written
by J2's own pricing: C_step = accepted attempt + rejected attempts + fallback pieces + the rest).
A run that is missing (the ladder still runs) or not priced yet is named, not guessed.
    python j4_sx0.py --night NIGHT [--j2 j2r2] --out DIR
Writes DIR/sx0_rejected_attempts.csv (one row per attempt and arm), DIR/sx0_summary.csv, DIR/sx0_info.json."""
import argparse
import json
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402

REF = "LIN_ONE_g0.5"
ARMS = ("LIN_ALT_g0.5", "LIN_ONE_g0.4", "LIN_ONE_g0.6", "HERM", "AA1")
RUNGS = (("TGVk0p2_64", (156, 165, 175)), ("KHr_64", (215, 226, 246)))
N_EXPECT = 34


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def rejected_after_fire(rows):
    """the attempts that fired and were rejected"""
    return [r for r in rows if int(_f(r["n_fires"])) >= 1 and r["ok"] != "True"]


def describe(r):
    fs = json.loads(r["fires"]) if r.get("fires") else []
    q = json.loads(r["q"]) if r.get("q") else []
    return dict(accepted=r["ok"] == "True", passes=int(_f(r["passes"])), reason=r["reason"], n_fires=int(_f(r["n_fires"])),
                fire_k="|".join(str(int(f["k"])) for f in fs), rate_at_first_fire=(fs[0]["q_gate"] if fs else None),
                max_rate=max([x for x in q if x is not None] or [math.nan]))


def table(ref_rows, arm_rows, costs):
    """ref_rows: rate-trajectory rows of the reference arm (all rungs); arm_rows: {arm: rows}; costs: {arm: {(case, N,
    step): step_costs row}} (the reference arm under its own name).  -> (rows, summary)"""
    rej = rejected_after_fire(ref_rows)
    out = []
    idx = {a: {(r["case"], int(_f(r["N"])), int(_f(r["step"]))): r for r in rows if r.get("step") not in ("", None)}
           for a, rows in arm_rows.items()}
    for r in sorted(rej, key=lambda x: (x["case"], int(_f(x["N"])), int(_f(x["step"])))):
        key = (r["case"], int(_f(r["N"])), int(_f(r["step"])))
        base = dict(case=key[0], N=key[1], step=key[2], ref_reason=r["reason"])
        for arm, src in [(REF, r)] + [(a, idx.get(a, {}).get(key)) for a in arm_rows]:
            row = dict(base, arm=arm)
            if src is None:
                row["status"] = "no attempt of this step in the run (run missing or not that far)"
            else:
                row.update(describe(src), status="found")
            c = (costs.get(arm) or {}).get(key)
            if c is not None:
                row.update(C_step=_f(c.get("C_step")), C_accepted_attempt=_f(c.get("C_accepted_attempt")),
                           C_rejected_attempts=_f(c.get("C_rejected_attempts")),
                           C_fallback_pieces=_f(c.get("C_fallback_pieces")), outcome=c.get("outcome"))
            else:
                row["cost_status"] = "no step cost (run not priced yet)"
            out.append(row)
    summ = []
    for arm in [REF] + list(arm_rows):
        for scope in ["all"] + sorted({(x["case"], x["N"]) for x in out}):
            g = [x for x in out if x["arm"] == arm and (scope == "all" or (x["case"], x["N"]) == scope)]
            f = [x for x in g if x.get("status") == "found"]
            cs = [x["C_step"] for x in f if x.get("C_step") is not None and math.isfinite(x["C_step"])]
            summ.append(dict(arm=arm, case="all" if scope == "all" else scope[0], N="" if scope == "all" else scope[1],
                             attempts=len(g), found=len(f), accepted=sum(1 for x in f if x["accepted"]),
                             rejected=sum(1 for x in f if not x["accepted"]),
                             rejected_rate_gt1=sum(1 for x in f if x["reason"] == "rate_gt1"),
                             rejected_pass_budget=sum(1 for x in f if x["reason"] == "pass_budget"),
                             passes_median=(float(np.median([x["passes"] for x in f])) if f else None),
                             fires_mean=(float(np.mean([x["n_fires"] for x in f])) if f else None),
                             steps_priced=len(cs), C_step_mean=(float(np.mean(cs)) if cs else None),
                             C_step_sum=(float(np.sum(cs)) if cs else None)))
    return out, summ, len(rej)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--night", required=True)
    p.add_argument("--j2", default="j2r2")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    import hn_inloop as HI                               # no jax; run folders by its own rule
    H = os.path.join(a.night, a.j2)
    missing, rows, costs = [], {}, {}
    for arm in (REF,) + ARMS:
        rows[arm], costs[arm] = [], {}
        for c, Ns in RUNGS:
            for N in Ns:
                d = HI.run_dir(os.path.join(H, "runs", HI.tag_of(arm, "on")), c, N)
                tp = d and os.path.join(d, "rate_trajectories.csv")
                if not tp or not os.path.exists(tp):
                    missing.append(dict(arm=arm, case=c, N=N, what="run / rate_trajectories.csv"))
                    continue
                rows[arm] += JC.read_csv(tp)
                sc = os.path.join(d, "hl_records_v2", "step_costs.csv")
                if not os.path.exists(sc):
                    missing.append(dict(arm=arm, case=c, N=N, what="hl_records_v2/step_costs.csv (not priced yet)"))
                    continue
                for r in JC.read_csv(sc):
                    costs[arm][(c, N, int(_f(r["step"])))] = r
    if not rows[REF]:
        raise SystemExit("j4_sx0: no rate_trajectories of %s under %s" % (REF, H))
    out, summ, n = table(rows[REF], {k: rows[k] for k in ARMS}, costs)
    os.makedirs(a.out, exist_ok=True)
    cols = ["case", "N", "step", "ref_reason", "arm", "status", "accepted", "passes", "reason", "n_fires", "fire_k",
            "rate_at_first_fire", "max_rate", "outcome", "C_step", "C_accepted_attempt", "C_rejected_attempts",
            "C_fallback_pieces", "cost_status"]
    JC.write_csv(os.path.join(a.out, "sx0_rejected_attempts.csv"), out, cols)
    JC.write_csv(os.path.join(a.out, "sx0_summary.csv"), summ)
    JC.wjson(os.path.join(a.out, "sx0_info.json"), dict(
        attempts_fired_then_rejected=n, expected=N_EXPECT, count_ok=n == N_EXPECT, missing=missing,
        complete=not missing, source=H, rule="reference = J2-fast LIN ONE gate 0.5, attempts with a fire and ok False"))
    JC.say("j4_sx0", "%d attempts fired then rejected (expected %d); missing %d run files" % (n, N_EXPECT, len(missing)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
