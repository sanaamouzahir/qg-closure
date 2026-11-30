"""test_j4b.py -- tiny CPU test of the J4b driver end to end with its real child processes (j4_train, j4_score, j4_shm),
on synthetic 10^3 records and REAL hn_train.py checkpoints (T1 / T2, seeds 0 and 1, made here by hn_train itself): the
copies of the J1 states (j1/ untouched), L-T4 resumed, the pair T1 seed 0 at step 1,000 / at its end, the seed-1 pair,
the rows that need J4a's LIN5 file, the report with the 'log numbers only (TO_LANE_013 ruling 1)' rows.
    python test_j4b.py      (JAX_PLATFORMS=cpu)"""
import hashlib
import json
import os
import shutil
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_cf as CF  # noqa: E402
import j4_synth as SY  # noqa: E402


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    rng = np.random.default_rng(0)
    root = tempfile.mkdtemp(prefix="j4b_test_")
    try:
        data, idx, sel, _ = SY.synth(root, rng)
        src = SY.sources(root, data, idx, sel, later_split="TGVk0p8_64")
        night = os.path.join(root, "night")
        os.makedirs(os.path.join(night, "j1"))
        os.makedirs(os.path.join(night, "j4a"))
        shutil.move(src["later"], os.path.join(night, "j1", "later"))
        shutil.move(src["later8"], os.path.join(night, "j4a", "later8"))
        later, later8 = os.path.join(night, "j1", "later"), os.path.join(night, "j4a", "later8")
        import lin_fit as LF
        assert LF.cli(["--data", data, "--plan", os.path.join(root, "plan.json"), "--sel", os.path.join(root, "sel.csv"),
                       "--test1", os.path.join(root, "t1.csv"), "--out", os.path.join(night, "lin"), "--workers", "0"]) == 0
        # J1's checkpoints and J1' T1 seed 0, by hn_train itself
        import hn_train as HT
        for tr, s in (("T1", 0), ("T2", 0), ("T1", 1), ("T2", 1)):
            assert HT.main(["--out", os.path.join(night, "j1", "train"), "--training", tr, "--seed", str(s), "--first",
                            src["first"], "--steps", "4", "--val-every", "2"]) == 0
        assert HT.main(["--out", os.path.join(night, "j1b", "train"), "--training", "T1", "--seed", "0", "--first",
                        src["first"], "--steps", "8", "--val-every", "4"]) == 0
        st0 = {k: sha(os.path.join(night, "j1", "train", k, "state.pkl")) for k in ("T1_s0", "T2_s0", "T1_s1", "T2_s1")}
        # J4a's closed-form fits (LIN5) -- the J4b rows on B wait for them
        cf = os.path.join(night, "j4a", "cf")
        sa = ["--src", src["first"] + "=first", "--src", later + "=later", "--src", later8 + "=later"]
        os.environ.update(J4_BENCH_N="1,2", J4_NO_MPS="1")
        import j4b
        args = ["--night", night, "--first", src["first"], "--shm-root", os.path.join(root, "shm"), "--reserve-gb", "0",
                "--bench-s", "1", "--test-steps", "8", "--test-names", "L-T4,L-T1,L-T7,L-T4s1E,L-T4s1log"]
        # without J4a's files: L-T4 and the seed-1 pair run, L-T1 is named as not started, no DONE (rc 9 in a real run)
        assert j4b.main(args + ["--sub", "j4b_early"]) == 0
        JE = os.path.join(night, "j4b_early")
        rows = JC.read_csv(os.path.join(JE, "report", "j4b_results.csv"))
        l1 = [r for r in rows if r["task"] == "L-T1"]
        assert len(l1) == 1 and "not started" in l1[0]["note"] and not os.path.exists(os.path.join(JE, "train", "L-T1"))
        sm = json.load(open(os.path.join(JE, "done", "smoke.json")))
        assert sm["ok"] and sm["lin5_stand_in"]
        assert CF.main(["fit"] + sa + ["--data", data, "--out", cf, "--workers", "0"]) == 0
        assert j4b.main(args) == 0
        J = os.path.join(night, "j4b")
        assert os.path.exists(os.path.join(J, "done", "DONE"))
        assert {k: sha(os.path.join(night, "j1", "train", k, "state.pkl")) for k in st0} == st0       # j1/ untouched
        rs = json.load(open(os.path.join(J, "report", "resumed_states.json")))
        assert all(v.startswith("copied from") for v in rs.values()) and set(rs) == {"L-T4", "L-T4s1E", "L-T4s1log"}
        pv = json.load(open(os.path.join(J, "train", "L-T4", "provenance.json")))
        assert pv["resumed_from_hn_step"] == 4 and pv["j4"]["loss"] == "E" and pv["store"] == "memmap"
        lg = JC.read_csv(os.path.join(J, "train", "L-T4", "train_log.csv"))
        assert [int(r["step"]) for r in lg] == [2, 4, 8] and lg[0]["training"] == "T2"
        assert json.load(open(os.path.join(J, "train", "L-T1", "provenance.json")))["store"] == "shm"
        assert os.path.exists(os.path.join(J, "train", "L-T4", "params_step8.pkl"))
        rows = JC.read_csv(os.path.join(J, "report", "j4b_results.csv"))
        tasks = {r["task"] for r in rows}
        assert {"T1_s0@1000", "T2_s0@1000", "T1_s0@end", "L-T4", "L-T1", "L-T4s1E", "L-T4s1log", "L-T4@5000", "L-T4@20000",
                "L-T2", "L-T5"} <= tasks, tasks
        pend = [r for r in rows if "log numbers only (TO_LANE_013 ruling 1)" in r["note"]]
        assert len(pend) == 3 and all(r["task"].startswith("T1 seed 0 at step") for r in pend)

        def cell(task, kb="all"):
            return [r for r in rows if r["task"] == task and r["set"] == "H" and r["case"] == "pooled" and r["iteration"] ==
                    "first" and r["band"] == "0.6-1" and r["k_bin"] == kb][0]
        a_, b_, c_ = cell("L-T4"), cell("L-T4s1E"), cell("T2_s0@1000")
        assert a_["reference"] == "T1_s0@end" and a_["rho_median"] and b_["reference"] == "L-T4s1log" and b_["rho_median"]
        assert c_["reference"] == "T1_s0@1000" and c_["rho_median"] and c_["step"] == "4"
        if 1 / 1.3 <= float(a_["rho_median"]) <= 1.3:
            assert "no conclusion from one seed" in a_["verdict_note"]
        assert "NOT the verdict row" in a_["verdict_note"]
        k2 = cell("L-T4", "k=2")
        assert (not k2["verdict"]) or "THE VERDICT ROW" in k2["verdict_note"]
        te = [r for r in rows if r["task"] == "T1_s0@end" and r["n"] not in ("", "0")]
        assert te and all(r["c_over_e_median"] != "" for r in te) and {r["k_bin"] for r in te} >= {"all", "k=2", "k=3"}
        l7 = cell("L-T7")
        assert l7["reference"] == "A-T0" and "A-T0 of J4a is not scored yet" in l7["note"]
        assert json.load(open(os.path.join(J, "train", "L-T7", "provenance.json")))["j4"]["net"] == "N2"
        v4 = {r["case"] for r in rows if r["task"] == "L-T4" and r["set"] == "V" and r["n"] not in ("", "0")}
        assert v4 and v4 <= set(JC.FIT4) | {"pooled"}                                       # V of the four old cases only
        l1 = cell("L-T1")
        assert l1["reference"] == "B_s0" and not l1["rho_median"] and "B seed 0 of J4a is not scored yet" in l1["note"]
        assert [r for r in rows if r["task"] == "L-T4@5000"][0]["note"].endswith("not scored (not finished or failed)")
        assert [r for r in rows if r["task"] == "L-T2"][0]["n"] == ""
        print("ok J4b driver end to end (tiny): J1 checkpoints copied (j1/ untouched), L-T4 resumed at once from memmaps, "
              "the rows on B wait for J4a's LIN5 and run from the RAM copy, pair and seed-1 pair scored, report with "
              "references, 'no conclusion from one seed', PENDING rows, DONE")
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
