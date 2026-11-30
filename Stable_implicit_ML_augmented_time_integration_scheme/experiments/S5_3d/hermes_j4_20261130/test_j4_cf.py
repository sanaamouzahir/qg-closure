"""test_j4_cf.py -- tiny CPU tests of the J4a closed-form code against the real modules (lin_fit.py, t1_geom.py, hn_*),
synthetic 10^3 records (j4_synth).  numpy only.
    python test_j4_cf.py"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_data as JD  # noqa: E402
import j4_cf as CF  # noqa: E402
import j4_synth as SY  # noqa: E402

TG = JC.TG


def test_common():
    assert JC.role_of("TGVk0p8_64") == "FIT" and JC.set_of("TGVk0p8_64", 10) == "V" and JC.set_of("KHr_64", 3) == "fit"
    assert JC.set_of("KHk0p0336_64", 5) == "H" and JC.is_sealed("HIT_64") and JC.is_sealed("TGVk0p317_64")
    assert JC.band8(0.39) == "0.2-0.4" and JC.band8(0.6) == "0.6-1" and JC.band8(1.0) == ">=1" and JC.band8(0.1) is None
    m = JC.hw_mask((64, 64, 64), 0.5)
    assert not m[16, 0, 0] and m[17, 0, 0] and m[12, 12, 0] and not m[11, 11, 0] and m[64 - 17, 0, 0]
    assert JC.hw_mask((64, 64, 64), 0.25)[9, 0, 0] and not JC.hw_mask((64, 64, 64), 0.25)[8, 0, 0]
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 8, 8, 8))
    w = rng.uniform(1, 2, size=5)
    pf, tot = JC.hw_shares(a, w)
    ah = JC.hw_filter(a)
    assert np.allclose(pf, np.sum(ah.reshape(5, -1) ** 2, axis=1) / np.sum(a.reshape(5, -1) ** 2, axis=1))
    assert abs(tot - TG.nrm(ah, w) ** 2 / TG.nrm(a, w) ** 2) < 1e-12
    assert JC.verdict(0.5, 0.89) == "better" and JC.verdict(1.11, 2) == "worse" and JC.verdict(0.8, 1.0) == "same"
    assert JC.task_verdict("better", "same") == "better" and JC.task_verdict("better", "worse").startswith("same")
    assert JC.task_verdict("worse", "better") == "worse" and JC.task_verdict("same", "better") == "same"
    assert JC.VERDICT_BANDS[0] == "0.4-0.6" and JC.task_verdict("", "better") == ""
    md, lo, hi = JC.boot_median([0.5] * 50)
    assert md == lo == hi == 0.5
    v = rng.uniform(size=200)
    assert JC.boot_median(v) == JC.boot_median(v)                    # fixed seed: the same interval twice
    assert abs(JC.sav_of(0.1, 0.99) - math.log(10) / math.log(1 / 0.95)) < 1e-12
    print("ok common: roles, bands, hw mask (|m| > N/4, N/8), hw shares, verdict, bootstrap, sav")


def test_feats(rng):
    F = rng.normal(size=(20, 6, 7, 8))
    X = CF.feats(F, np.arange(6 * 7 * 8))
    x10 = F[:10]
    assert np.array_equal(X[:, CF.L5COLS], TG.feats_at(x10, np.arange(6 * 7 * 8)))
    for ci in (3, 200, 320, 450):
        g, off = CF.COLS[ci]
        assert np.array_equal(X[:, ci], CF.shifted(F, g, off).reshape(-1))
    assert CF.NCOL == 500 and CF.N_BASE == 405
    e = rng.normal(size=(5, 6, 7, 8))
    for ncol, nch in ((CF.NCOL, 20), (CF.N_BASE, 15)):
        S, Xe, H = CF.gram_full(F[:nch], e, ncol)
        Xn = CF.feats(F[:nch], np.arange(6 * 7 * 8), ncol)
        pairs = [(S, Xn.T @ Xn), (Xe, e.reshape(5, -1) @ Xn)]
        for (Sh, Xeh), cut in zip(H, JC.HW_CUTS):
            Xh = CF.feats(JC.hw_filter(F[:nch], cut), np.arange(6 * 7 * 8), ncol)
            pairs += [(Sh, Xh.T @ Xh), (Xeh, JC.hw_filter(e, cut).reshape(5, -1) @ Xh)]
        assert len(H) == 2 and JC.HW_CUTS == (0.5, 0.25)
        for a_, b_ in pairs:
            assert np.max(np.abs(a_ - b_)) < 1e-10 * np.max(np.abs(b_)), np.max(np.abs(a_ - b_))
    print("ok feats == t1_geom.feats_at on LIN's 190 columns; shifts periodic; full-field Gram by FFT == X^T X (plain and "
          "high-pass filtered, odd grid sizes)")


def main():
    rng = np.random.default_rng(0)
    test_common()
    test_feats(rng)
    root = tempfile.mkdtemp(prefix="j4_test_")
    try:
        data, idx, sel, Wtrue = SY.synth(root, rng)
        src = SY.sources(root, data, idx, sel, later_split="TGVk0p8_64")
        specs = [src["first"] + "=first", src["later"] + "=later", src["later8"] + "=later"]
        recs = JD.load(JD.parse_sources(specs))
        assert not any(r["case"] == "TGVk0p317_64" for r in recs) and {r["case"] for r in recs} == set(JC.FIT5 + JC.HSET)
        part = JD.partners(recs)
        assert len(part) == sum(1 for r in recs if r["iteration"] == "later")
        try:
            JD.load(JD.parse_sources([src["first"] + "=first", src["first"] + "=first"]))
            raise AssertionError("duplicate source accepted")
        except SystemExit:
            pass
        # ---- the real lin_fit.py on the same data (it seals TGVk0p8_64): W_b is the identity's reference
        import lin_fit as LF
        lin = os.path.join(root, "lin")
        assert LF.cli(["--data", data, "--plan", os.path.join(root, "plan.json"), "--sel", os.path.join(root, "sel.csv"),
                       "--test1", os.path.join(root, "t1.csv"), "--out", lin, "--workers", "0"]) == 0
        out = os.path.join(root, "cf")
        rc = CF.main(["identity", "--src", specs[0], "--src", specs[1], "--data", data, "--lin", lin, "--out", out,
                      "--workers", "0"])
        idn = json.load(open(os.path.join(out, "identity.json")))
        assert rc == 6 and not idn["ok"]                       # synthetic medians are not 0.0632 / 0.0939: must STOP
        assert idn["max_abs_W_minus_lin_fit_W_b"] < 2e-4, idn["max_abs_W_minus_lin_fit_W_b"]
        dv = max(r["max_abs_dev_per_record_vs_lin_fit"] or 0.0 for r in idn["rows"])
        assert dv < 2e-5, dv
        print("ok identity: W == lin_fit W_b (max dev %.1e), per-record r == lin_fit r_lin_b (max dev %.1e), wrong "
              "medians stop the job (rc 6)" % (idn["max_abs_W_minus_lin_fit_W_b"], dv))
        # ---- all fits, all scores
        args = []
        for s in specs:
            args += ["--src", s]
        assert CF.main(["fit"] + args + ["--data", data, "--out", out, "--workers", "2"]) == 0
        assert CF.main(["score"] + args + ["--out", out, "--workers", "2"]) == 0
        info = json.load(open(os.path.join(out, "fit_info.json")))
        tj = json.load(open(os.path.join(out, "tasks.json")))
        names = [t["name"] for t in tj["tasks"]]
        for nm in ("LIN5", "LIN4b", "I-L1", "I-L2", "I-L3", "I-L4", "I-L5", "I-G1", "I-G2", "I-G3", "I-G4", "I-G5", "A-L0",
                   "A-L1", "A-L2", "A-L3", "A-L4", "A-L5", "A-L6", "A-F", "A-AA", "S-L1", "S-L2", "S-L3", "S-L4", "L-L1",
                   "L-L2", "L-L3", "L-L4", "D-L2tgv", "D-L2kh", "D-L3-10-0", "D-L3-50-2", "D-L3-100", "D-L4first",
                   "D-L4later") + tuple("D-L1-%s" % c for c in JC.FIT5):
            assert nm in names, nm
            assert os.path.exists(os.path.join(out, "rec", "%s.csv" % nm)), nm
        feat = {t["name"]: t["features"] for t in tj["tasks"]}
        assert (feat["I-L1"], feat["I-L3"], feat["I-L4"], feat["I-L5"], feat["A-L0"], feat["A-L1"], feat["A-L2"],
                feat["A-L4"], feat["A-L5"], feat["A-L6"]) == (95, 285, 950, 285, 10, 70, 130, 250, 250, 38)
        assert tj["il5"]["records_with_km1"] == len(part)
        Ls = [x["L"] for x in info["L-L3"]["irls"]]
        assert all(b <= a + 1e-12 for a, b in zip(Ls, Ls[1:])), Ls
        assert info["I-L4"]["bins"][0]["cond_max"] > 0 and "svd" in info["I-L4"]["bins"][0]
        # ---- quadratic-form scoring == direct application (r and the high-wavenumber share), on real records
        G = CF.G
        CF._init(specs, None, part, None, None, None)
        T = CF.tasks(recs, part)
        Wd = CF.load_fits(out, T)
        tb = {t["name"]: t for t in T}
        rows = {nm: {r["rid"]: r for r in JC.read_recs(os.path.join(out, "rec", "%s.csv" % nm))} for nm in names
                if os.path.exists(os.path.join(out, "rec", "%s.csv" % nm))}
        z5 = np.load(os.path.join(out, "W", "LIN5.npz"))
        n = 0
        for r in [x for x in recs if x["set"] in ("V", "H")][::7]:
            F, e, x, rms, hasp = CF._fields(r)
            sc = CF.scales(r, rms)
            w = r["w"]
            ne = TG.nrm(e, w)
            c = TG.apply_full(F[:10], z5["W"][0], z5["sigma"][0] * r["sd"])            # t1_geom's own application
            assert abs(TG.nrm(e - c, w) / ne - rows["LIN5"][r["rid"]]["r"]) < 1e-9
            for nm in ("S-L2", "S-L3", "S-L4", "A-L6", "A-L4", "I-L3", "I-L5", "I-L4", "L-L3"):
                t = tb[nm]
                if nm == "I-L5" and r["rid"] not in rows[nm]:
                    continue
                c = CF.apply_direct(t, Wd[nm][0], sc, F, x)
                row = rows[nm][r["rid"]]
                assert abs(TG.nrm(e - c, w) / ne - row["r"]) < 1e-9, (nm, TG.nrm(e - c, w) / ne, row["r"])
                pf, tot = JC.hw_shares(e - c, w)
                assert abs(tot - row["hwl"]) < 1e-8 and np.allclose(pf, [row["hwl_f%d" % i] for i in range(5)], atol=1e-8)
                pf8, tot8 = JC.hw_shares(e - c, w, 0.25)
                assert abs(tot8 - row["hwl8"]) < 1e-8 and np.allclose(pf8, [row["hwl8_f%d" % i] for i in range(5)], atol=1e-8)
                assert tot8 >= tot - 1e-12 and abs(JC.hw_shares(e, w, 0.25)[1] - row["hwe8"]) < 1e-8
            pf, tot = JC.hw_shares(e, w)
            assert abs(tot - rows["LIN5"][r["rid"]]["hwe"]) < 1e-10
            d, dp = F[:5] * r["sd"][:, None, None, None], F[5:10] * r["sd"][:, None, None, None]
            o = TG.quantities(e, d, dp, w.reshape(5, 1, 1, 1))
            assert abs(o["r_AA"] / rows["A-AA"][r["rid"]]["r"] - 1.0) < 1e-8
            q = r["q_k"]
            assert abs(TG.nrm(e + q / (1 + q) * d, w) / ne / rows["A-F"][r["rid"]]["r"] - 1.0) < 1e-8
            b = tb["I-G1"]["binf"](r)
            if b is None:
                assert r["rid"] not in rows["I-G1"] and JC.qtilde(r) < 0.4
            n += 1
        # the planted stencil is recovered: LIN5 on H far below Anderson
        md = lambda nm, st="H": float(np.median([v["r"] for v in rows[nm].values() if v["set"] == st]))   # noqa: E731
        assert md("LIN5") < 0.5 * md("A-AA"), (md("LIN5"), md("A-AA"))
        assert rows["I-L2"] == rows["LIN5"] and rows["D-L3-100"] == rows["LIN5"]
        print("ok fits + scores: %d records cross-checked (quadratic form == direct application, r and hw share; A-AA == "
              "t1_geom Q7; A-F; bins); L-L3 L_log non-increasing %s" % (n, ["%.4f" % x for x in Ls]))
        # ---- A10 rows
        ref = {k: v["r"] for k, v in rows["I-L2"].items()}
        cr = JC.cell_rows(dict(block="I", task="I-L1", kind="closed form", tier="", reference="I-L2"),
                          list(rows["I-L1"].values()), ref)
        v = [x for x in cr if x["set"] == "H" and x["case"] == "pooled" and x["iteration"] == "first"]
        assert len(v) == 16 and all(("verdict" in x) == (x["band"] in JC.VERDICT_BANDS and x["n"] > 0) for x in v)
        assert sum(x["n"] for x in cr if x["case"] == "pooled" and x["k_bin"] == "all") == sum(
            1 for x in rows["I-L1"].values() if JC.band8(x["q_k"]))
        for kb in ("k=2", "k=3"):                         # the k bins partition the records (the synthetic k are 2 and 3)
            assert sum(x["n"] for x in cr if x["case"] == "pooled" and x["k_bin"] == kb) == sum(
                1 for x in rows["I-L1"].values() if JC.band8(x["q_k"]) and int(x["k"]) == int(kb[-1]))
        assert sum(x["n"] for x in cr if x["k_bin"] == "k>=4") == 0 and JC.k_bin_of(7) == "k>=4"
        pr = [x for x in v if x["band"] == "0.4-0.6" and x["k_bin"] == "all"][0]
        se = [x for x in v if x["band"] == "0.6-1" and x["k_bin"] == "all"][0]
        assert pr["verdict_task"] == JC.task_verdict(pr["verdict"], se["verdict"]) and "verdict_task" not in se
        assert pr["verdict_note"].startswith("primary band (0.4-0.6)")
        one = [x for x in cr if x["set"] == "H" and x["case"] == "pooled" and x["iteration"] == "first" and
               x["band"] == "0.6-1" and x["k_bin"] == "all"][0]
        g = [x for x in rows["I-L1"].values() if x["set"] == "H" and x["iteration"] == "first" and
             JC.band8(x["q_k"]) == "0.6-1"]
        assert abs(one["r_median"] - np.median([x["r"] for x in g])) < 1e-15
        assert abs(one["rho_median"] - np.median([x["r"] / ref[x["rid"]] for x in g])) < 1e-15
        assert one["rho_lo"] <= one["rho_median"] <= one["rho_hi"]
        print("ok A10 rows: cells, rho vs reference, verdict only on H pooled first (0.6-1, 0.4-0.6)")
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
