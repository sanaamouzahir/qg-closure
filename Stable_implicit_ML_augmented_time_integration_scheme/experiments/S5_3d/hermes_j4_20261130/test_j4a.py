"""test_j4a.py -- tiny CPU tests of the J4a driver end to end (its real child processes: j4_cf, j4_train, j4_score,
j4_shm, j4_taskp), of the TGVk0p8_64 plan (j4_prep8, against t2_core) and of task P's maps, on synthetic 10^3 records.
The driver's test switches shorten it (4 steps, 5 trainings, 2 bench counts); the job script passes none of them.
    python test_j4a.py      (JAX_PLATFORMS=cpu)"""
import csv
import json
import os
import shutil
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_synth as SY  # noqa: E402
import j4_prep8 as P8  # noqa: E402
import j4_taskp as TP  # noqa: E402
import j4_tables as TB  # noqa: E402


def test_prep8(root, data):
    run = os.path.join(root, "later8_plan")
    sel = os.path.join(root, "sel.csv")
    assert P8.main(["--data", data, "--sel", sel, "--run", run, "--which", "later", "--max-gb", "1e-9"]) == P8.RC_SIZE
    assert os.path.exists(os.path.join(run, "size_report.json")) and not os.path.exists(os.path.join(run, "x19_fit.npy"))
    shutil.rmtree(run)
    assert P8.main(["--data", data, "--sel", sel, "--run", run, "--which", "later"]) == 0
    rows = JC.read_csv(os.path.join(run, "index.csv"))
    pl = json.load(open(os.path.join(run, "plan.json")))
    assert {r["case"] for r in rows} == {"TGVk0p8_64"} and all(int(r["k"]) == 3 for r in rows) and len(rows) == 10
    assert pl["n"] == {"fit": 8, "held": 2} and np.load(os.path.join(run, "x19_fit.npy"), mmap_mode="r").shape == (8, 19, 10, 10, 10)
    assert np.load(os.path.join(run, "t_held.npy"), mmap_mode="r").dtype == np.float64
    assert sorted(int(r["row"]) for r in rows if r["split"] == "fit") == list(range(8))
    try:
        P8.main(["--data", data, "--sel", sel, "--run", os.path.join(root, "x"), "--which", "later", "--case", "TGVk0p317_64"])
        raise AssertionError("sealed case planned")
    except SystemExit:
        pass
    os.rename(os.path.join(data, "recs", "TGVk0p8_64_3_3.npz"), os.path.join(data, "recs", "gone.npz"))
    try:
        P8.main(["--data", data, "--sel", sel, "--run", os.path.join(root, "y"), "--which", "later"])
        raise AssertionError("missing record file accepted")
    except SystemExit as ex:
        assert "TGVk0p8_64_3_3.npz" in str(ex)
    os.rename(os.path.join(data, "recs", "gone.npz"), os.path.join(data, "recs", "TGVk0p8_64_3_3.npz"))
    print("ok j4_prep8: size report first, above the limit nothing written (rc 7); plan in Test 2's layout; sealed case "
          "refused; a missing file is named")


def test_taskp(root):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import hn_inloop as HI
    rng = np.random.default_rng(1)
    d, dp = (jnp.asarray(rng.normal(size=(5, 9, 9, 9))) for _ in range(2))
    sig = jnp.asarray(rng.uniform(size=5))
    W = jnp.asarray(rng.normal(size=(5, 190)))
    ref = HI.lin_c_fn()(W, sig, d, dp)                    # the solver job's own stencil
    assert float(jnp.max(jnp.abs(TP.roll_fn(TP.offs_of((1, 4, 8)))(W, sig, d, dp) - ref))) < 1e-12
    for vals in ((1, 4, 8), (1,)):
        Wv = jnp.asarray(rng.normal(size=(5, 10 * (1 + 6 * len(vals)))))
        K, _ = TP.conv_kernels(np.asarray(Wv), vals)
        a_, b_ = TP.conv_fn(vals)(jnp.asarray(K), sig, d, dp), TP.roll_fn(TP.offs_of(vals))(Wv, sig, d, dp)
        assert float(jnp.max(jnp.abs(a_ - b_)) / jnp.max(jnp.abs(b_))) < 1e-12
    W6 = jnp.asarray(rng.normal(size=(5, 38)))
    Wf = np.zeros((5, 190))
    for f in range(5):
        Wf[f, f * 19:(f + 1) * 19] = np.asarray(W6)[f, :19]
        Wf[f, (5 + f) * 19:(6 + f) * 19] = np.asarray(W6)[f, 19:]
    assert float(jnp.max(jnp.abs(TP.roll_fn(TP.offs_of((1, 4, 8)), own=True)(W6, sig, d, dp) - HI.lin_c_fn()(
        jnp.asarray(Wf), sig, d, dp)))) < 1e-12
    out = os.path.join(root, "taskp")
    assert TP.main(["time", "--out", out, "--n", "8", "--warm", "1", "--reps", "2"]) == 0
    tm = json.load(open(os.path.join(out, "taskp_timing.json")))
    assert set(tm["seconds"]) == {"A-L0", "A-L1", "A-L2", "A-L3", "A-L4", "A-L5", "A-L6", "A-L3_conv", "A-L1_conv", "N2",
                                  "N2_w4", "N2_w16", "N2_d111", "LIN+N2", "A-L1+N2"}
    assert max(tm["conv_vs_roll_max_rel_dev"].values()) < 1e-10 and tm["ratio_to_N2"]["N2"] == 1.0
    P = {m: (10.0 * r + 0.5, r, 10.0, 0.5) for m, r in tm["ratio_to_N2"].items()}
    import j4_model as M
    assert TB.price_train(M.TRAININGS["B_s0"], P)[0] == P["LIN+N2"][0] and TB.price_train(M.TRAININGS["A-T0"], P)[0] == 10.5
    v, note = TB.price_train(M.TRAININGS["A-T1"], P)
    assert abs(v - ((P["A-L3"][1] + P["N2_w16"][1]) * 10.0 + 0.5)) < 1e-12 and "sum" in note
    assert TB.price_cf("A-L1", P)[0] == P["A-L1"][0] and TB.price_cf("I-G3", P)[0] == P["A-L3"][0] and TB.price_cf("I-L4", P)[0] == ""
    print("ok task P: roll stencil == hn_inloop.lin_c_fn; one-convolution-per-axis form == roll form (A-L3, A-L1); A-L6; "
          "15 maps timed; price rule")


def main():
    rng = np.random.default_rng(0)
    root = tempfile.mkdtemp(prefix="j4a_test_")
    try:
        data, idx, sel, _ = SY.synth(root, rng)
        test_prep8(root, data)
        test_taskp(root)
        src = SY.sources(root, data, idx, sel, later_split="TGVk0p8_64")
        night = os.path.join(root, "night")
        os.makedirs(os.path.join(night, "j1"))
        os.makedirs(os.path.join(night, "j4a"))
        shutil.move(src["later"], os.path.join(night, "j1", "later"))
        shutil.move(src["later8"], os.path.join(night, "j4a", "later8"))
        import lin_fit as LF
        assert LF.cli(["--data", data, "--plan", os.path.join(root, "plan.json"), "--sel", os.path.join(root, "sel.csv"),
                       "--test1", os.path.join(root, "t1.csv"), "--out", os.path.join(night, "lin"), "--workers", "0"]) == 0
        lg = os.path.join(night, "j1b", "train", "T3_s0")
        os.makedirs(lg)
        JC.write_csv(os.path.join(lg, "train_log.csv"), [dict(training="T3", seed=0, step=4000, val_n=296,
                                                              val_mean_ln_r=-3.3, val_median_r=0.033, wall_s=1.0)])
        os.environ.update(J4_BENCH_N="1,2", J4_NO_MPS="1")
        import j4a
        args = ["--night", night, "--first", src["first"], "--data", data, "--sel", os.path.join(root, "sel.csv"), "--config",
                "none", "--shm-root", os.path.join(root, "shm"), "--reserve-gb", "0", "--smoke-records", "30", "--bench-s",
                "1", "--test-steps", "4", "--test-no-prep", "--test-no-identity", "--test-no-wait", "--test-names",
                "B_s0,A-T0,S-T2,I-T5,A-T5,I-T6"]
        # smoke-only mode (TO_LANE_013): its own folder, the smoke results in one place, no training
        assert j4a.main(args + ["--smoke-only", "--sub", "j4a_smoke"]) == 0
        JS = os.path.join(night, "j4a_smoke")
        res = os.path.join(JS, "smoke", "results")
        for f in ("f1_shares.csv", "m2_table.csv", "peak_memory.csv", "SMOKE_SUMMARY.json"):
            assert os.path.exists(os.path.join(res, f)), f
        ss = json.load(open(os.path.join(res, "SMOKE_SUMMARY.json")))
        assert ss["smoke_ok"] and "f2" in ss["f4"] and ss["processes_chosen"] in (1, 2)
        assert os.listdir(os.path.join(JS, "train")) == [] and not os.path.exists(os.path.join(JS, "done", "DONE"))
        assert not os.path.exists(os.path.join(JS, "cf")) and not os.path.exists(os.path.join(JS, "later8"))
        assert j4a.main(args) == 0
        J = os.path.join(night, "j4a")
        assert os.path.exists(os.path.join(J, "done", "DONE")) and "TEST RUN" in open(os.path.join(J, "done", "DONE")).read()
        sm = json.load(open(os.path.join(J, "done", "smoke.json")))
        assert sm["ok"] and sm["f2"] and sm["f3"] and sm["nproc"] in (1, 2) and len(sm["m2"]["rows"]) == 2
        f1 = JC.read_csv(os.path.join(J, "report", "f1_shares.csv"))
        assert {r["training"] for r in f1} == {"A-T0", "B_s0"} and {r["part"] for r in f1} >= {"read", "to_device", "stencil",
                                                                                           "fwd_bwd", "optimiser", "logging"}
        with open(os.path.join(J, "report", "j4a_results.csv"), newline="") as fh:
            hdr = next(csv.reader(fh))
        assert hdr[:len(JC.A10_COLS)] == JC.A10_COLS
        rows = JC.read_csv(os.path.join(J, "report", "j4a_results.csv"))
        tasks = {r["task"] for r in rows}
        assert {"B_s0", "A-T0", "S-T2", "I-T5", "A-T5", "I-T6", "A-T0n", "I-L1", "I-L5", "A-L6", "S-L4", "L-L3", "D-L4later", "A-F", "A-AA",
                "LIN5", "LIN4b", "B_s1"} <= tasks
        bl = [r["block"] for r in rows]
        order = [TB.BLOCK_ORDER[b] for b in bl]
        assert order == sorted(order)
        b0 = [r for r in rows if r["task"] == "B_s0" and r["set"] == "H" and r["case"] == "pooled" and r["iteration"] == "first"
              and r["k_bin"] == "all"]
        assert {r["k_bin"] for r in rows if r["task"] == "B_s0"} == set(JC.K_BINS) and b0[0]["c_over_e_median"] != ""
        assert len(b0) == 4 and all(r["kind"] == "training" and r["tier"] == "1" for r in b0)
        it5 = [r for r in rows if r["task"] == "I-T5" and r["set"] == "H" and r["case"] == "pooled" and r["iteration"] ==
               "first" and r["band"] == "0.6-1" and r["k_bin"] == "all"][0]
        assert it5["rho_median"] and it5["verdict"] in ("better", "worse", "same") and it5["reference"] == "B_s0"
        assert it5["features_or_parameters"] == str(11 * 8 * 9 + 8 + 8 * 8 * 9 + 8 + 8 * 5 * 9 + 5)
        assert [r for r in rows if r["task"] == "B_s1"][0]["note"].endswith("not scored (not finished or failed)")
        old = [r for r in rows if r["task"].startswith("T3 seed 0")]
        assert len(old) == 1 and old[0]["r_median"] == "0.033" and old[0]["val_mean_ln_r"] == "-3.3" and "four FIT cases" in old[0]["note"]
        assert [r for r in rows if r["task"].startswith("T1 seed 0")][0]["note"].startswith("log missing")
        d1 = [r for r in rows if r["task"] == "D-L1-KHr_64" and r["n"] not in ("", "0")]
        assert d1 and {r["set"] for r in d1} == {"V"} and {r["case"] for r in d1} == {"KHr_64", "pooled"}
        assert os.path.exists(os.path.join(J, "report", "lin5_vs_lin4.csv")) and os.path.exists(
            os.path.join(J, "report", "m2_m3.json")) and os.path.exists(os.path.join(J, "taskp", "taskp_timing.json"))
        assert not os.path.exists(os.path.join(J, "train", "B_s1"))
        pv = json.load(open(os.path.join(J, "train", "B_s0", "provenance.json")))
        assert pv["store"] == "shm" and pv["wx"] and len(pv["sources"]) == 3
        assert os.path.exists(os.path.join(J, "train", "B_s0", "params_step2.pkl")) and os.path.exists(
            os.path.join(J, "train", "B_s0", "params_step4.pkl"))
        assert b0[0]["hw_quarter_share_left"] not in ("", None) and "hw_quarter_share_e" in hdr
        assert j4a.main(args) == 0                                  # done already
        print("ok J4a driver end to end (tiny): smoke (F1 first, closed forms, start identities, F2 / F3 / F4, M2 / M3), "
              "fits, task P timing, trainings in tier order from the RAM copy, scoring, A10 csv, DONE; resume = no-op")
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
