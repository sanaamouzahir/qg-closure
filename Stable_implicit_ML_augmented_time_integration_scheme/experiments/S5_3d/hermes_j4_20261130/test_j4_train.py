"""test_j4_train.py -- tiny CPU tests of the J4 trainer, scorer, F2 / F3 store against the real modules (hn_train.py,
hn_nets.py, ml3d.g7.models, t1_geom), synthetic 10^3 records (j4_synth).
    python test_j4_train.py      (JAX_PLATFORMS=cpu)"""
import json
import os
import pickle
import shutil
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_data as JD  # noqa: E402
import j4_cf as CF  # noqa: E402
import j4_model as M  # noqa: E402
import j4_synth as SY  # noqa: E402
import j4_train as TR  # noqa: E402
import j4_score as SC  # noqa: E402
import j4_shm as SH  # noqa: E402


def test_table():
    a = {k for k in M.TRAININGS if M.TRAININGS[k]["job"] == "j4a"}
    assert a == {"B_s0", "B_s1", "B_s2", "I-T1", "I-T2", "I-T3", "I-T4", "I-T5", "I-T6", "A-T0", "A-T0n", "A-T1", "A-T2",
                 "A-T3", "A-T4", "A-T5", "S-T1", "S-T2", "S-T3", "D-T1"}, a
    assert set(M.of_job("j4a", 1)) == {"B_s0", "B_s1", "I-T1", "I-T2", "I-T3", "I-T6", "A-T0", "A-T5", "S-T1"}
    assert "A-T0n" in M.of_job("j4a", 2) and M.TRAININGS["I-T6"]["nin"] == [i for i in range(26) if i != 23]
    assert M.TRAININGS["A-T0n"]["nin"] == M.TRAININGS["I-T6"]["nin"] and M.TRAININGS["A-T0n"]["net"] == "N2"
    l7, a0 = M.TRAININGS["L-T7"], M.TRAININGS["A-T0"]
    assert all(l7[k] == a0[k] for k in ("net", "nin", "fit", "records", "steps", "cos", "seed", "scale")) and l7["loss"] == "E"
    assert set(M.of_job("j4a", 3)) == {"S-T2", "S-T3"}
    assert set(M.of_job("j4b", 1)) == {"L-T4", "L-T1", "L-T2", "L-T3", "L-T7"}
    assert set(M.of_job("j4b", 2)) == {"L-T5", "L-T6", "L-T4s1E", "L-T4s1log"}
    T = M.TRAININGS
    assert [len(T[k]["nin"]) for k in ("I-T1", "I-T2", "I-T3", "I-T4", "I-T5")] == [10, 17, 19, 16, 11]
    assert T["I-T5"]["nin"][-1] == 22 and T["I-T4"]["nin"][0] == 10
    assert M.spec_of(T["B_s0"]) == [(26, 8, 1), (8, 8, 4), (8, 5, 8)]
    assert M.spec_of(T["A-T1"]) == [(26, 16, 1), (16, 16, 4), (16, 5, 8)] and M.spec_of(T["A-T3"])[2] == (8, 5, 1)
    assert all(v["steps"] == 4000 and v["cos"] == 4000 for k, v in T.items() if not v["init"])
    lt = T["L-T4"]
    assert (lt["steps"], lt["cos"], lt["fit"], lt["records"], lt["loss"], lt["net"], lt["ckpts"]) == (
        20000, 20000, list(JC.FIT4), "first", "E", "N2", [5000, 10000, 15000, 20000])
    import hn_nets as NN
    from ml3d.g7 import models as Mo
    assert M.spec_of(T["B_s0"]) == Mo.layer_spec("dil2t_w8", 26, 5)
    for a_, b_ in zip(M.init_n2(dict(T["B_s0"], seed=3)), NN.init_n2(3)):
        assert np.array_equal(a_[0], b_[0]) and np.array_equal(a_[1], b_[1])
    assert M.n_params(M.init_n2(T["B_s0"])) == 2829
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(2, 10, 6, 6, 6)), jnp.float32)
    W = jnp.asarray(rng.normal(size=(5, 190)), jnp.float32)
    assert np.allclose(M.lin_apply(W, x, SC.OFF19), NN.lin_apply(W, x), atol=1e-6)
    import j4_drv as DR
    sm = dict(nproc=16, m2=dict(peak_bytes_max=1.2e9, card_bytes=46e9, rows=[dict(processes=8, ok=True, total_steps_per_s=5.0),
                                                                             dict(processes=16, ok=True, total_steps_per_s=7.0)]))
    assert DR.together(sm, 18, cpus=32)[0] == 18 and DR.together(sm, 12, cpus=32)[0] == 16
    assert DR.together(sm, 20, cpus=16)[0] == 14 and "CPUs - 2" in DR.together(sm, 20, cpus=16)[1]     # TO_LANE_016
    sm["m2"]["rows"][1]["total_steps_per_s"] = 4.0
    assert DR.together(dict(sm, nproc=8), 18, cpus=32)[0] == 8
    sm["m2"]["rows"][1]["total_steps_per_s"] = 7.0
    assert DR.together(dict(sm, m2=dict(sm["m2"], peak_bytes_max=3e9)), 18, cpus=32)[0] == 16
    hm = dict(sm, m2=dict(sm["m2"], host=dict(ram_copy_bytes=100e9, rss_max_bytes=6e9, job_mem_bytes=193e9)))
    n, why, host = DR.together(hm, 20, cpus=16)          # 100 + n x 6 x 1.2 + 8 <= 193 -> n = 11
    assert n == 11 and "host-memory guard" in why and host["rss_max_bytes"] == 6e9 and host["job_mem_bytes"] == 193e9
    assert 100e9 + 11 * 6e9 * 1.2 + 8e9 <= 193e9 < 100e9 + 12 * 6e9 * 1.2 + 8e9
    assert DR.together(hm, 20, ram_copy=0.0, cpus=16)[0] == 14 and DR.host_cap(16, 0, 0, 1e9) == 16
    assert DR.host_cap(16, 190e9, 6e9, 193e9) == 1
    print("ok table of trainings (tiers, inputs, specs, L-T4), init == hn_nets.init_n2, lin_apply == hn_nets.lin_apply")


def main():
    test_table()
    rng = np.random.default_rng(0)
    root = tempfile.mkdtemp(prefix="j4_test_")
    try:
        data, idx, sel, Wtrue = SY.synth(root, rng)
        src = SY.sources(root, data, idx, sel, later_split="TGVk0p8_64")
        specs = [src["first"] + "=first", src["later"] + "=later", src["later8"] + "=later"]
        sa = []
        for s in specs:
            sa += ["--src", s]
        cf = os.path.join(root, "cf")
        assert CF.main(["fit"] + sa + ["--data", data, "--out", cf, "--workers", "0"]) == 0
        assert CF.main(["score"] + sa + ["--out", cf, "--workers", "0"]) == 0
        out = os.path.join(root, "tr")
        # ---- smoke identities: LIN+N2 at start == the closed-form fit's r; N2 alone at start gives r = 1
        for nm, wk in (("B_s0", "LIN5"), ("A-T5", "A-L1"), ("S-T1", "S-L4"), ("S-T2", "S-L2"), ("S-T3", "S-L3")):
            assert TR.main(["--out", out, "--training", nm, "--cf", cf, "--steps", "2", "--val-every", "2", "--smoke"] + sa) == 0
            iv = json.load(open(os.path.join(out, nm, "init_val.json")))
            lr = {r["rid"]: r["r"] for r in JC.read_recs(os.path.join(cf, "rec", "%s.csv" % wk))}
            dev = max(abs(x - lr[i]) for x, i in zip(iv["r"], iv["rids"]))
            assert iv["n"] > 3 and dev < 2e-4, (nm, dev)
        assert TR.main(["--out", out, "--training", "A-T0", "--steps", "2", "--val-every", "2", "--smoke"] + sa) == 0
        iv = json.load(open(os.path.join(out, "A-T0", "init_val.json")))
        assert max(abs(x - 1.0) for x in iv["r"]) < 1e-6
        print("ok start identities: B, A-T5, S-T1, S-T2, S-T3 at start == their closed-form fits (2e-4); A-T0 r == 1")
        # ---- every J4a / J4b row runs (3 steps), losses finite
        for nm in sorted(M.TRAININGS):
            if M.TRAININGS[nm]["init"]:
                continue
            assert TR.main(["--out", out, "--training", nm, "--cf", cf, "--steps", "3", "--val-every", "3", "--smoke"] + sa) == 0
            sm = json.load(open(os.path.join(out, nm, "smoke.json")))
            assert len(sm["losses"]) == 3 and all(np.isfinite(sm["losses"])), nm
        print("ok all rows without a J1 checkpoint: 3 steps + validation, finite")
        # ---- full run, resume == straight run (bit for bit), signal checkpoint
        o1, o2 = os.path.join(root, "r1"), os.path.join(root, "r2")
        assert TR.main(["--out", o1, "--training", "A-T4", "--cf", cf, "--steps", "6", "--val-every", "3"] + sa) == 0
        assert TR.main(["--out", o2, "--training", "A-T4", "--cf", cf, "--steps", "3", "--val-every", "3"] + sa) == 0
        os.remove(os.path.join(o2, "A-T4", "DONE.json"))
        shutil.rmtree(os.path.join(o2, "nets"))
        assert TR.main(["--out", o2, "--training", "A-T4", "--cf", cf, "--steps", "6", "--val-every", "3"] + sa) == 0
        s1, s2 = (pickle.load(open(os.path.join(o, "A-T4", "state.pkl"), "rb")) for o in (o1, o2))
        for k in (3, 6):                                     # parameters kept at every validation step, never rewritten
            pk = pickle.load(open(os.path.join(o1, "A-T4", "params_step%d.pkl" % k), "rb"))
            assert pk["step"] == k and "Wl" in pk["params"]
        assert np.array_equal(pickle.load(open(os.path.join(o1, "A-T4", "params_step6.pkl"), "rb"))["params"]["Wl"],
                              s1["P"]["Wl"])
        assert s1["step"] == s2["step"] == 6
        for a_, b_ in zip(s1["P"]["P"], s2["P"]["P"]):
            assert np.array_equal(a_[0], b_[0])
        assert np.array_equal(s1["P"]["Wl"], s2["P"]["Wl"]) and not np.array_equal(
            s1["P"]["Wl"], np.asarray(M.load_w(cf, "LIN5")[0], np.float32))
        m = json.load(open(os.path.join(o1, "nets", "A-T4", "manifest.json")))
        assert m["params_trained"] == 2829 + 950 and os.path.exists(os.path.join(o1, "nets", "A-T4", "W_lin.npy"))
        o3 = os.path.join(root, "r3")
        TR.STOP["flag"] = True
        assert TR.main(["--out", o3, "--training", "A-T4", "--cf", cf, "--steps", "6", "--val-every", "3"] + sa) == 0
        TR.STOP["flag"] = False
        assert pickle.load(open(os.path.join(o3, "A-T4", "state.pkl"), "rb"))["step"] == 0
        assert not os.path.exists(os.path.join(o3, "A-T4", "DONE.json"))
        assert TR.main(["--out", o3, "--training", "A-T4", "--cf", cf, "--steps", "6", "--val-every", "3"] + sa) == 0
        s3 = pickle.load(open(os.path.join(o3, "A-T4", "state.pkl"), "rb"))
        assert np.array_equal(s1["P"]["Wl"], s3["P"]["Wl"])
        print("ok resume == straight run bit for bit (after a validation checkpoint and after a signal checkpoint); "
              "A-T4 trains W (3,779 parameters)")
        # ---- L-T4: hn_train's own T2 state resumed here == resumed by hn_train itself
        import hn_train as HT
        ho = os.path.join(root, "hn")
        side = os.path.join(root, "state_step4.pkl")

        class Shim(object):
            load = staticmethod(pickle.load)

            @staticmethod
            def dump(obj, fh):
                pickle.dump(obj, fh)
                if isinstance(obj, dict) and obj.get("step") == 4 and "rng" in obj:
                    pickle.dump(obj, open(side, "wb"))
        HT.pickle = Shim
        try:
            assert HT.main(["--out", ho, "--training", "T2", "--seed", "0", "--first", src["first"], "--steps", "8",
                            "--val-every", "4"]) == 0
        finally:
            HT.pickle = pickle
        ho2 = os.path.join(root, "hn2")                        # hn_train's OWN resume of that checkpoint: the reference
        os.makedirs(os.path.join(ho2, "T2_s0"))
        shutil.copy2(side, os.path.join(ho2, "T2_s0", "state.pkl"))
        assert HT.main(["--out", ho2, "--training", "T2", "--seed", "0", "--first", src["first"], "--steps", "8",
                        "--val-every", "4"]) == 0
        hl = JC.read_csv(os.path.join(ho2, "T2_s0", "train_log.csv"))
        cfg = M.TRAININGS["L-T4"]
        keep = dict(cos=cfg["cos"], ckpts=cfg["ckpts"])
        cfg.update(cos=8, ckpts=[6, 8])
        try:
            ob = os.path.join(root, "j4b")
            os.makedirs(os.path.join(ob, "L-T4"))
            shutil.copy2(side, os.path.join(ob, "L-T4", "state.pkl"))
            assert TR.main(["--out", ob, "--training", "L-T4", "--steps", "8", "--val-every", "4"] + sa) == 0
        finally:
            cfg.update(keep)
        jl = JC.read_csv(os.path.join(ob, "L-T4", "train_log.csv"))
        assert [int(r["step"]) for r in jl] == [4, 8] and jl[0] == hl[0]
        d = abs(float(jl[1]["val_mean_ln_r"]) - float(hl[1]["val_mean_ln_r"]))
        assert d < 1e-5 and abs(float(jl[1]["train_loss_mean"]) / float(hl[1]["train_loss_mean"]) - 1) < 1e-5, d
        for k in (6, 8):
            assert os.path.exists(os.path.join(ob, "nets", "L-T4@%d" % k, "weights.pkl"))
        pv = json.load(open(os.path.join(ob, "L-T4", "provenance.json")))
        assert pv["resumed_from_hn_step"] == 4 and pv["n_train_by_case"].keys() == set(JC.FIT4)
        print("ok L-T4: hn_train's T2 checkpoint (step 4) resumed to 8 == hn_train's own resume to 8 (val mean ln r dev %.1e); "
              "fixed-step checkpoints kept" % d)
        # ---- scorer: j4 net, hn net, hn state; r and hw shares == numpy
        sc = os.path.join(root, "score")
        assert SC.main(["--out", sc, "--net", "A-T4=" + os.path.join(o1, "nets", "A-T4"), "--net",
                        "L-T4@8=" + os.path.join(ob, "nets", "L-T4@8"), "--net", "hnT2=" + os.path.join(ho, "nets", "T2_s0"),
                        "--state", "hnT2state=%s,%s" % (side, os.path.join(ho, "T2_s0", "provenance.json"))] + sa) == 0
        rr = {n: {r["rid"]: r for r in JC.read_recs(os.path.join(sc, "rec", "%s.csv" % n))} for n in
              ("A-T4", "L-T4@8", "hnT2", "hnT2state")}
        assert {r["set"] for r in rr["A-T4"].values()} == {"V", "H"} and len(rr["A-T4"]) == 60
        recs = [r for r in JD.load(JD.parse_sources(specs)) if r["set"] in ("V", "H")]
        st = JD.Store(JD.parse_sources(specs))
        P = pickle.load(open(os.path.join(o1, "nets", "A-T4", "weights.pkl"), "rb"))["params"]
        mm = json.load(open(os.path.join(o1, "nets", "A-T4", "manifest.json")))
        Wl = np.load(os.path.join(o1, "nets", "A-T4", "W_lin.npy"))
        import jax.numpy as jnp
        bt = M.Batcher(mm["j4"], st, mm, np.asarray(mm["sigma_N"]), np.asarray(mm["lin"]["sigma_L"]), 1.0, False)
        g = recs[:3]
        h = bt.host(g)
        c = np.asarray(M.correction(mm["j4"], [(jnp.asarray(a_), jnp.asarray(b_)) for a_, b_ in P], jnp.asarray(Wl, jnp.float32),
                                    [tuple(o) for o in mm["offs"]], {k: jnp.asarray(v) for k, v in h.items()}), np.float64)
        for j, r in enumerate(g):
            e = np.asarray(h["e"][j], np.float64)
            assert abs(JC.TG.nrm(e - c[j], r["w"]) / JC.TG.nrm(e, r["w"]) - rr["A-T4"][r["rid"]]["r"]) < 1e-5
            pf, tot = JC.hw_shares(e - c[j], r["w"])
            assert abs(tot - rr["A-T4"][r["rid"]]["hwl"]) < 1e-5 and abs(JC.hw_shares(e, r["w"])[1] -
                                                                         rr["A-T4"][r["rid"]]["hwe"]) < 1e-5
            assert abs(JC.hw_shares(e - c[j], r["w"], 0.25)[1] - rr["A-T4"][r["rid"]]["hwl8"]) < 1e-5 and abs(
                JC.hw_shares(e, r["w"], 0.25)[1] - rr["A-T4"][r["rid"]]["hwe8"]) < 1e-5
        print("ok scorer: j4 nets, hn net, hn state on V and H; r and hw shares == numpy (1e-5)")
        # ---- F2 / F3 store: the same losses (5 digits) with and without
        shm = os.path.join(root, "shm")
        assert SH.main(["build", "--shm", shm, "--reserve-gb", "0"] + sa) == 0
        assert SH.main(["wx", "--shm", shm, "--cf", cf, "--key", "LIN5"] + sa) == 0
        L = {}
        for tag, extra in (("plain", []), ("f2", ["--shm", shm, "--no-wx"]), ("f23", ["--shm", shm])):
            o = os.path.join(root, "f4_" + tag)
            assert TR.main(["--out", o, "--training", "B_s0", "--cf", cf, "--steps", "20", "--val-every", "20", "--smoke"]
                           + sa + extra) == 0
            L[tag] = json.load(open(os.path.join(o, "B_s0", "smoke.json")))
        assert L["f23"]["wx"] and L["f2"]["store"] == "shm" and L["plain"]["store"] == "memmap" and L["f23"]["shm_miss"] == 0
        for tag in ("f2", "f23"):
            d = max(abs(a_ - b_) / abs(a_) for a_, b_ in zip(L["plain"]["losses"], L[tag]["losses"]))
            assert d < 1e-5, (tag, d)
        assert SH.main(["build", "--shm", os.path.join(root, "shm2"), "--reserve-gb", "1e9"] + sa) == 3
        assert not os.path.exists(os.path.join(root, "shm2", "x19.npy"))
        print("ok F2 / F3: 20 steps of B with the RAM copy and the stored W x give the same losses to 5 digits; a copy "
              "that does not fit writes nothing (rc 3)")
        # ---- F1 profile and M2 bench modes
        assert TR.main(["--out", os.path.join(root, "f1"), "--training", "B_s0", "--cf", cf, "--profile", "3"] + sa) == 0
        f1 = json.load(open(os.path.join(root, "f1", "B_s0", "f1.json")))
        assert set(f1["shares"]) == {"read", "host", "to_device", "stencil", "fwd_bwd", "optimiser", "logging"}
        assert abs(sum(v for k, v in f1["shares"].items() if k != "stencil") - 1.0) < 1e-9
        assert TR.main(["--out", os.path.join(root, "bn"), "--training", "B_s0", "--cf", cf, "--bench", "2"] + sa) == 0
        assert json.load(open(os.path.join(root, "bn", "B_s0", "bench.json")))["steps_per_s"] > 0
        print("ok F1 profile (shares sum to 1) and M2 bench modes")
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
