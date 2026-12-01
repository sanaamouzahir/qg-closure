"""test_j4_cf2.py -- tiny CPU tests of task CF2 (j4_cf2.py) against the real modules (j4_cf, j4_common, j4_data, t1_geom),
on the synthetic 10^3 records of j4_synth.  numpy only.  The 'J4a' folder is made here by j4_cf's own fit and score.
    python test_j4_cf2.py"""
import json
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
import j4_cf2 as C2  # noqa: E402
import j4_synth as SY  # noqa: E402

TG = JC.TG


def main():
    rng = np.random.default_rng(0)
    root = tempfile.mkdtemp(prefix="j4_cf2_test_")
    try:
        data, idx, sel, _ = SY.synth(root, rng)
        src = SY.sources(root, data, idx, sel, later_split="TGVk0p8_64")
        specs = [src["first"] + "=first", src["later"] + "=later", src["later8"] + "=later"]
        args = sum((["--src", s] for s in specs), [])
        j4a = os.path.join(root, "j4a")
        cfj = os.path.join(j4a, "cf")
        assert CF.main(["fit"] + args + ["--data", data, "--out", cfj, "--workers", "0"]) == 0
        assert CF.main(["score"] + args + ["--out", cfj, "--workers", "0"]) == 0
        os.makedirs(os.path.join(j4a, "score", "rec"))
        bs = JC.read_csv(os.path.join(cfj, "rec", "LIN5.csv"))           # a stand-in for B seed 0: r x 0.9
        for r in bs:
            r["r"] = 0.9 * float(r["r"])
        JC.write_csv(os.path.join(j4a, "score", "rec", "B_s0.csv"), bs, JC.REC_COLS)
        out = os.path.join(root, "night", "af", "cf2")
        base = ["--night", os.path.join(root, "night"), "--j4a", j4a, "--data", data, "--workers", "2"] + args
        assert C2.main(base) == 0
        assert C2.main(base) == 0                                         # done already: no work
        chk = json.load(open(os.path.join(out, "report", "cf2_check.json")))
        assert chk["ok"] and chk["held_out_in_fit"] == []
        for nm in ("LIN5", "A-L1"):
            v = chk["refs_vs_j4a"][nm]
            assert v["n"] == v["n_j4a"] == v["n_here"] > 0 and v["max_abs_dev"] <= 1e-8, (nm, v)
        assert chk["keep_vs_fit_C-0_max_rel_dev"] < 1e-8, chk["keep_vs_fit_C-0_max_rel_dev"]
        assert chk["C-0_vs_j4a_A-L1_W_max_rel_dev"] < 1e-8, chk["C-0_vs_j4a_A-L1_W_max_rel_dev"]
        assert chk["I-G4_edges"]["max_abs_dev"] == 0.0
        print("ok checks: fit sets clean; J4a's LIN5 / A-L1 re-scored with the channel-filtered Gram == J4a's r (%s); "
              "kept Grams give C-0 (%.1e); C-0 == J4a's A-L1 W (%.1e); I-G4 edges equal" % (
                  {k: v["max_abs_dev"] for k, v in chk["refs_vs_j4a"].items()}, chk["keep_vs_fit_C-0_max_rel_dev"],
                  chk["C-0_vs_j4a_A-L1_W_max_rel_dev"]))
        # ---- the per-record scores against the direct application on the full field (unfiltered fields)
        recs = JD.load(JD.parse_sources(specs))
        part = JD.partners(recs)
        T, refs, _ = C2.cf2_tasks(recs, part)
        tb = {t["name"]: t for t in T}
        Wd = CF.load_fits(out, T)
        rows = {t["name"]: {r["rid"]: r for r in JC.read_recs(os.path.join(out, "rec", "%s.csv" % t["name"]))} for t in T}
        CF._init(specs, None, part, None, None, None)
        n = 0
        for r in [x for x in recs if x["set"] in ("V", "H")][::5]:
            F, e, x, rms, hasp = CF._fields(r)
            sc = CF.scales(r, rms)
            ne = TG.nrm(e, r["w"])
            for nm in ("C-1", "C-3", "C-4", "C-5", "C-6k2", "C-7a", "C-7b"):
                t = tb[nm]
                if t.get("only") is not None and not t["only"](r):
                    assert r["rid"] not in rows[nm]
                    continue
                b = 0 if t["binf"] is None else t["binf"](r)
                c = CF.apply_direct(t, Wd[nm][b], sc, F, x)
                row = rows[nm][r["rid"]]
                assert abs(TG.nrm(e - c, r["w"]) / ne - row["r"]) < 1e-9, (nm, TG.nrm(e - c, r["w"]) / ne, row["r"])
                assert abs(JC.hw_shares(e - c, r["w"])[1] - row["hwl"]) < 1e-8
            n += 1
        nh = sum(1 for r in recs if r["set"] in ("V", "H") and r["rid"] in part and r["iteration"] == "later")
        assert len(rows["C-7a"]) == len(rows["C-7b"]) == nh > 0
        assert len(rows["C-6k2"]) == len(rows["C-1"]) == sum(1 for r in recs if r["set"] in ("V", "H"))
        print("ok scores: %d records, quadratic form == direct application (C-1, C-3, C-4, C-5, C-6k2, C-7a, C-7b); C-7 "
              "only on records with a partner (%d)" % (n, nh))
        # ---- the L_log state is j4_cf.fit_chunk's own (same points): A-L1 block of its kept LIN5 Gram
        seeds = JD.seed_index(data)
        CF._init(specs, None, part, seeds, [], None, keep=True)
        fr = [r for r in recs if CF._fit()(r)][:3]
        _, kept, _, _ = CF.fit_chunk(fr)
        mine = C2.keep_chunk(fr)
        l5 = {c: i for i, c in enumerate(CF.L5COLS.tolist())}
        kp = {c: i for i, c in enumerate(C2.KEEP_COLS.tolist())}
        ia, ib = [l5[c] for c in C2.AL1.tolist()], [kp[c] for c in C2.AL1.tolist()]
        for k, m in zip(kept, mine):
            assert k["rid"] == m["rid"]
            assert np.allclose(k["G"][np.ix_(ia, ia)], m["S"][np.ix_(ib, ib)], rtol=1e-12, atol=0)
            assert np.allclose(k["Xe"][:, ia], m["Xe"][:, ib], rtol=1e-12, atol=0) and np.allclose(k["e2P"], m["e2P"])
        info = json.load(open(os.path.join(out, "fit_info.json")))
        for nm in ("C-2", "C-3", "C-5", "C-7b"):
            for lg in info[nm]["irls"]:
                Ls = [x["L"] for x in lg]
                assert all(b <= a + 1e-12 for a, b in zip(Ls, Ls[1:])), (nm, Ls)
        nb = [b["n_records"] for b in info["C-4"]["bins"]]
        assert len(nb) == 3 and min(nb) > 0 and [b["n_records"] for b in info["C-5"]["bins"]] == nb
        assert info["C-6k2"]["bins"][0]["n_records"] + info["C-6k3"]["bins"][0]["n_records"] == \
            info["C-0"]["bins"][0]["n_records"]
        print("ok fits: L_log state == j4_cf.fit_chunk's kept Gram (A-L1 block, same points); L_log non-increasing "
              "(C-2, C-3, C-5 per tercile, C-7b); tercile counts %s; k = 2 + k >= 3 = all" % nb)
        # ---- no held-out record in any fit: the check catches one
        bad, _ = C2.check_fit_sets(recs, [dict(name="bad", fit=lambda r: r["set"] in ("fit", "H"))])
        assert bad and all(b[2] == "H" for b in bad)
        # ---- A10 rows: three references, k-bins, rho against B seed 0
        res = JC.read_csv(os.path.join(out, "report", "cf2_results.csv"))
        for nm in ("C-1", "C-2", "C-3", "C-4", "C-5", "C-6k2", "C-6k3", "C-7a", "C-7b"):
            assert {r["reference"] for r in res if r["task"] == nm} == {"LIN5", "A-L1", "B_s0"}, nm
        assert {r["reference"] for r in res if r["task"] in ("LIN5", "A-L1")} == {"B_s0"}
        for kb in ("k=2", "k=3"):
            assert sum(int(r["n"]) for r in res if r["task"] == "C-6k2" and r["reference"] == "B_s0" and r["k_bin"] == kb
                       and r["set"] == "H" and r["case"] == "pooled") > 0
        one = [r for r in res if r["task"] == "C-1" and r["reference"] == "B_s0" and r["set"] == "H" and
               r["case"] == "pooled" and r["iteration"] == "first" and r["k_bin"] == "all" and int(r["n"]) > 0][0]
        bsr = {r["rid"]: 0.9 * float(r["r"]) for r in JC.read_csv(os.path.join(cfj, "rec", "LIN5.csv"))}
        g = [x for x in rows["C-1"].values() if x["set"] == "H" and x["iteration"] == "first" and
             JC.band8(x["q_k"]) == one["band"]]
        assert abs(float(one["rho_median"]) - np.median([x["r"] / bsr[x["rid"]] for x in g])) < 1e-8
        assert any(r.get("verdict") for r in res if r["task"] == "C-3" and r["reference"] == "A-L1")
        print("ok A10 rows: %d rows; rho against LIN5, A-L1 and B seed 0; k-bins; verdict cells" % len(res))
        # ---- a changed J4a number stops the job (exit 5, no table)
        p = os.path.join(cfj, "rec", "A-L1.csv")
        rr = JC.read_csv(p)
        rr[0]["r"] = float(rr[0]["r"]) * 1.001
        JC.write_csv(p, rr, JC.REC_COLS)
        out2 = os.path.join(root, "night2")
        assert C2.main(base + ["--out", out2]) == 5
        f = json.load(open(os.path.join(out2, "done", "cf2_check_FAILED.json")))
        assert not f["ok"] and "A-L1" in f["why"] and not os.path.exists(os.path.join(out2, "report", "cf2_results.csv"))
        print("ok stop: a changed J4a r -> exit 5, cf2_check_FAILED.json, no table")
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
