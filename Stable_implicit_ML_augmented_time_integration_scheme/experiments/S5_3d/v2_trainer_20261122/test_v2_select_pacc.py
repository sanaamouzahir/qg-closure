"""test_v2_select_pacc.py -- the P_acc selection rule (Sanaa 23 Nov) and the Anderson reporting on the REAL v2_scores
select / test, on the DELIVERED stored runs (Downloads/PartII_data_J5_20261120 + the eq lane's eq_runs_merged.csv, read
only).  Three synthetic checkpoints (test input only) built from the stored SELECT HERMES rows with their costs scaled
so that all three WIN equal error, passes per step 1 (no no-harm violation: only the P_acc rule decides), and a P_acc
column per rung:
  good      cost x 0.50, P_acc > 0 on every rung                    -> admissible, chosen
  accident  cost x 0.40 (the best S_eq), P_acc <= 0 at N 260        -> flagged "error accident", NOT chosen
  missing   cost x 0.45, no P_acc at N 184                          -> flagged "P_acc missing", NOT chosen
plus: the required rungs = {184, 260} + the HERMES envelope rungs; every candidate carries S_eq / S_acc / worst against
Anderson depth 1 and 2 in both norms; test() reports P_acc per rung and Anderson for the SELECT case, and names the
missing Anderson ladder for any other case.     python -B test_v2_select_pacc.py [J5 dir]"""
import argparse
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd  # noqa: E402
import v2_scores as V  # noqa: E402
J5 = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "Downloads", "PartII_data_J5_20261120")
EQ = os.path.join(os.path.dirname(J5), "hermes_equal_error_investigation_20261122", "t1d", "eq_runs_merged.csv")
NF = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def rows(h, tag, scale, pacc):
    return pd.DataFrame(dict(tag=tag, net="net_" + tag, net_sha256="sha_" + tag, case=h.case, N=h.N, C=h.cost * scale,
                             err_rel_l2=h.err_rl2, err_scheme_norm=h.err_scheme,
                             ok=h.completed.astype(str).str.startswith("yes"),
                             full_rejected_rate=h.full_att - h.full_acc, full_rejected_exit_rule=0,
                             steps_fell_back=h.steps_fell_back, passes_total=h.steps, counted_steps=h.steps,
                             v2_net_calls=h.net_calls, P_acc=[pacc(int(n)) for n in h.N], n_steps_both_accept=20))


def main():
    if not os.path.isfile(EQ):
        print("SKIP: %s not found" % EQ)
        return 1
    r = pd.read_csv(os.path.join(J5, "runs.csv"), low_memory=False)
    h = r[(r.case == "TGVk0p2_64") & (r.arm == "hermes_lock6")]
    d = tempfile.mkdtemp()
    v = pd.concat([rows(h, "good", 0.50, lambda n: 0.3),
                   rows(h, "accident", 0.40, lambda n: -0.1 if n == 260 else 0.3),
                   rows(h, "missing", 0.45, lambda n: None if n == 184 else 0.3)], ignore_index=True)
    p = os.path.join(d, "v2_runs_D.csv")
    v.to_csv(p, index=False)
    res = V.select(argparse.Namespace(runs=p, j5=J5, out=d, freeze=False, freeze_check=False, freeze_root=None,
                                      eq_runs=EQ, pacc_rungs=[184, 260]))
    c = {x["tag"]: x for x in res["candidates"]}
    check("all three win equal error vs HERM: %s" % {t: round(x["S_eq"], 3) for t, x in c.items()},
          all(x["S_eq"] < 1.0 for x in c.values()) and c["accident"]["S_eq"] < c["good"]["S_eq"])
    env = V.envelope_rungs(V.v2_runs(p).query("tag == 'good'"))
    check("required rungs = {184, 260} + envelope %s: %s" % (sorted(env), c["good"]["pacc_rungs"]),
          set(c["good"]["pacc_rungs"]) == {184, 260} | env and len(env) > 0)
    check("accident: P_acc <= 0 at 260 -> flags %s, admissible %s" % (c["accident"]["flags"], c["accident"]["admissible"]),
          c["accident"]["flags"] == ["error accident"] and not c["accident"]["admissible"]
          and c["accident"]["pacc_nonpos"] == [260])
    check("missing: no P_acc at 184 -> flags %s, admissible %s" % (c["missing"]["flags"], c["missing"]["admissible"]),
          "P_acc missing" in c["missing"]["flags"] and not c["missing"]["admissible"])
    check("chosen = good (not the lower-S_eq accident): %s; error_accidents %s"
          % ((res["chosen"] or {}).get("tag"), res["error_accidents"]),
          (res["chosen"] or {}).get("tag") == "good" and res["error_accidents"] == ["accident"])
    va = c["good"]["vs_anderson"]
    check("vs Anderson 1 and 2, both norms, S_eq/S_acc/worst: %s"
          % {k: round(va[k]["relative l2"]["S_eq"], 4) for k in va},
          set(va) == {"aa:1", "aa:2"} and all(set(va[k]) == {"relative l2", "scheme norm"} for k in va)
          and all(va[k][n]["S_eq"] is not None for k in va for n in va[k]))
    sc = pd.read_csv(os.path.join(d, "selection_scores.csv"))
    check("selection_scores.csv carries P_acc rows and Anderson rows",
          sc.norm.astype(str).str.startswith("P_acc").any() and set(sc.reference.dropna()) >= {"aa:1", "aa:2"})
    # test(): SELECT case (Anderson available) + one other case (named as unavailable)
    k = r[(r.case == "KHk0p0336_64") & (r.arm == "hermes_lock6")]
    vt = pd.concat([rows(h, "frozen", 0.5, lambda n: 0.3), rows(k, "frozen", 0.5, lambda n: 0.2)], ignore_index=True)
    pt = os.path.join(d, "v2_runs_E.csv")
    vt.to_csv(pt, index=False)
    out = V.test(argparse.Namespace(runs=pt, j5=J5, herm_extra=None, out=d, eq_runs=EQ))
    pc = out["per_case"]
    check("test: TGVk0p2 vs Anderson %s; KH named unavailable %s; P_acc per rung reported %s"
          % (sorted(pc["TGVk0p2_64"]["vs_anderson"]), isinstance(pc.get("KHk0p0336_64", {}).get("vs_anderson"), str),
             len(pc["TGVk0p2_64"]["P_acc_by_rung"])),
          set(pc["TGVk0p2_64"]["vs_anderson"]) == {"aa:1", "aa:2"}
          and isinstance(pc["KHk0p0336_64"]["vs_anderson"], str)
          and all(x == 0.3 for x in pc["TGVk0p2_64"]["P_acc_by_rung"].values())
          and "P_acc" in pd.read_csv(os.path.join(d, "passes_per_rung.csv")).columns)
    print(json.dumps(res["rule"]))
    print("%d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
