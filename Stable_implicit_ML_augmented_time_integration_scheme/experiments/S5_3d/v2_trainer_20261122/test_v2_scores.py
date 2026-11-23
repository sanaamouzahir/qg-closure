"""test_v2_scores.py -- v2_scores on the DELIVERED stored runs (Downloads/PartII_data_J5_20261120, read only): the stored
HERMES lock6 rows of SELECT (TGV kappa0 0.2) written as a v2_runs_D.csv must reproduce eq_tables' stored S_eq on SELECT
(1.276915 / 1.269802, the eqerr lane's consistency number) through v2_scores.select; cn_over_cp per case is finite and
equals net_price / median(cost / passes).   python -B test_v2_scores.py [J5 dir]"""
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
NF = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def main():
    r = pd.read_csv(os.path.join(J5, "runs.csv"), low_memory=False)
    h = r[(r.case == "TGVk0p2_64") & (r.arm == "hermes_lock6")]
    d = tempfile.mkdtemp()
    v = pd.DataFrame(dict(tag="stored_hermes", net="stored", net_sha256="-", case=h.case, N=h.N, C=h.cost,
                          err_rel_l2=h.err_rl2, err_scheme_norm=h.err_scheme,
                          ok=h.completed.astype(str).str.startswith("yes"),
                          full_rejected_rate=h.full_att - h.full_acc, full_rejected_exit_rule=0,
                          steps_fell_back=h.steps_fell_back, passes_total=h.passes, counted_steps=h.steps,
                          v2_net_calls=h.net_calls))
    p = os.path.join(d, "v2_runs_D.csv")
    v.to_csv(p, index=False)
    eq = os.path.join(d, "eq_runs.csv")                 # no eq rerun rows: the dense merge reduces to the stored ladder
    pd.DataFrame(columns=["track", "arm", "variant", "N", "C", "err_rel_l2", "err_scheme_norm", "ok",
                          "full_rejected_rate", "full_rejected_exit_rule", "steps_fell_back", "passes_total",
                          "counted_steps", "oracle_calls", "u0_calls", "aa_pass", "shadow_fail"]).to_csv(eq, index=False)
    try:
        V.select(V.argparse.Namespace(runs=p, j5=J5, out=d, freeze=False, freeze_check=False, freeze_root=None,
                                      eq_runs=None))
        refused = False
    except SystemExit:
        refused = True
    check("select refuses without the dense HERM ladder (--eq-runs)", refused)
    res = V.select(V.argparse.Namespace(runs=p, j5=J5, out=d, freeze=False, freeze_check=False, freeze_root=None,
                                        eq_runs=eq))
    c = res["candidates"][0]
    got = sorted([round(c["S_eq"], 6), round(c["S_eq_scheme"], 6)])
    check("select reproduces the stored S_eq on SELECT %s == [1.269802, 1.276915]" % got, got == [1.269802, 1.276915])
    # D26: the Anderson bar with the REAL eq_runs_merged.csv: aa:1 / aa:2 against the dense HERM reference through
    # v2_scores' own functions must reproduce the delivered anderson_baseline.csv (0.908890 / 0.900527)
    EQ = os.path.join(os.path.dirname(J5), "hermes_equal_error_investigation_20261122", "t1d", "eq_runs_merged.csv")
    if os.path.isfile(EQ):
        ns = V.argparse.Namespace(j5=J5, eq_runs=EQ)
        AA, ref = V.anderson_refs(ns)
        clean = set(ref[ref.clean & ref.ok].N)
        got = [round(V.ET.score(AA[v], ref, clean)["relative l2"]["S_eq"], 6) for v in ("aa:1", "aa:2")]
        check("D26 Anderson bar reproduces anderson_baseline.csv %s == [0.90889, 0.900527]" % got,
              got == [0.90889, 0.900527])
        res2 = V.select(V.argparse.Namespace(runs=p, j5=J5, out=d, freeze=False, freeze_check=False, freeze_root=None,
                                             eq_runs=EQ))
        c2 = res2["candidates"][0]
        check("D26 stored HERMES vs dense HERM %.4f, vs aa:1 %.4f, vs aa:2 %.4f (beats Anderson %s)" % (
            c2["S_eq"], c2["S_eq_vs_aa1"], c2["S_eq_vs_aa2"], c2["beats_anderson"]),
            c2["S_eq_vs_aa1"] is not None and c2["S_eq_vs_aa2"] is not None)
    cn = V.cn(V.argparse.Namespace(j5=J5, out=d, extra=None))
    ok = all(0 < x["cn_over_cp"] < 1 and abs(x["cn_over_cp"] - x["c_net"] / x["c_pass"]) < 1e-15 for x in cn.values())
    check("cn_over_cp for %d cases, all in (0, 1): TGVk0p2 %.5f" % (len(cn), cn["TGVk0p2_64"]["cn_over_cp"]), ok)
    print("%d failed" % NF[0])
    return NF[0]


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
