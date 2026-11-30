"""test_hn.py -- tiny CPU tests of the HERMES night J1 code against the real modules (synthetic 10^3 records).
    python test_hn.py      (JAX_PLATFORMS=cpu)"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import hn_common as H  # noqa: E402

TG = H.TG
NG = 10
CASES = list(H.FIT) + list(H.SELECT) + ["TGVk0p8_64"]


def synth(root, rng):
    """an arm-A-like data_r0 (record_index, steps/, recs/), a sel csv, a plan.json, a Test 1 csv (Q1..Q7 by t1_geom),
    and Test 2-layout sources (prep csv + memmaps) for first and later"""
    data = os.path.join(root, "data_r0")
    os.makedirs(os.path.join(data, "steps"))
    os.makedirs(os.path.join(data, "recs"))
    idx, sel, t1 = [], [], []
    sigma = [0.07, 0.069, 0.072, 0.073, 0.072]
    Wtrue = rng.normal(size=(5, 190)) * 0.05
    for c in CASES:
        for n in range(1, 11):
            w = rng.uniform(0.5, 2.0, size=(5, 1, 1, 1))
            us = rng.normal(size=(5, NG, NG, NG))
            np.savez(os.path.join(data, "steps", "%s_%d.npz" % (c, n)), ustar=us, w=w, S_u=us * 0.9, h=0.1, dt=0.01)
            for k, pk in ((2, "first"), (4, "random")):
                d = rng.normal(size=(5, NG, NG, NG))
                dp = -0.8 * d + 0.1 * rng.normal(size=(5, NG, NG, NG))
                sd = np.max(np.abs(d), axis=(1, 2, 3))
                e = TG.apply_full(TG.feat_fields(d, dp, sd), Wtrue, np.asarray(sigma) * sd) + 0.01 * rng.normal(
                    size=d.shape)
                u = us - d - e
                rid = "%s|%d|%d" % (c, n, k)
                np.savez(os.path.join(data, "recs", "%s_%d_%d.npz" % (c, n, k)), u=u, d_tight=d, d_prev=dp,
                         D_prev=dp)
                q = float(rng.uniform(0.45, 0.95))
                idx.append(dict(rid=rid, case=c, rung=150, n=n, k=k, q_phi=q, step_file="steps/%s_%d.npz" % (c, n),
                                rec_file="recs/%s_%d_%d.npz" % (c, n, k)))
                sel.append(dict(case=c, rung=150, n=n, k=k, pick=pk))
                o = TG.quantities(e, d, dp, w)
                t1.append(dict(rid=rid, norm_e=o["norm_e"], qhat=o["qhat"], r_AA=o["r_AA"], r_lin=0.05))
    H.write_csv(os.path.join(data, "record_index.csv"), idx)
    H.write_csv(os.path.join(root, "sel.csv"), sel)
    H.write_csv(os.path.join(root, "t1.csv"), t1)
    json.dump(dict(meta=dict(target_norm=dict(sigma=sigma))), open(os.path.join(root, "plan.json"), "w"))
    return data, idx, sel, Wtrue


def synth_sources(root, data, idx, sel):
    """prep csvs + memmaps the way t2_prep writes them (channels 10..18 random: not used by LIN)"""
    rng = np.random.default_rng(5)
    pick = {(s["case"], str(s["n"]), str(s["k"])): s["pick"] for s in sel}
    out = {}
    for it, pk in (("first", "first"), ("later", "random")):
        run = os.path.join(root, "src_" + it)
        os.makedirs(os.path.join(run, "prep"))
        rows = {"fit": [], "held": []}
        for r in idx:
            if pick[(r["case"], str(r["n"]), str(r["k"]))] != pk:
                continue
            rows["held" if r["n"] % 5 == 0 else "fit"].append(r)
        per = {}
        for sp, rs in rows.items():
            X = np.lib.format.open_memmap(os.path.join(run, "x19_%s.npy" % sp), "w+", np.float32, (len(rs), 19, NG, NG, NG))
            T = np.lib.format.open_memmap(os.path.join(run, "t_%s.npy" % sp), "w+", np.float64, (len(rs), 5, NG, NG, NG))
            for i, r in enumerate(rs):
                s = np.load(os.path.join(data, r["step_file"]))
                z = np.load(os.path.join(data, r["rec_file"]))
                d, dp, u, us, w = z["d_tight"], z["d_prev"], z["u"], s["ustar"], s["w"]
                sd = np.max(np.abs(d), axis=(1, 2, 3))
                e = us - u - d
                X[i, :10] = TG.feat_fields(d, dp, sd)
                X[i, 10:] = rng.normal(size=(9, NG, NG, NG))
                T[i] = e / sd[:, None, None, None]
                o = dict(rid=r["rid"], case=r["case"], N=150, step=r["n"], k=r["k"], split=sp, row=i, q_k=r["q_phi"],
                         nd=TG.nrm(d, w), ne=TG.nrm(e, w), qhat=TG.nrm(e, w) / TG.nrm(e + d, w), ncell=float(NG ** 3))
                for n_, v in (("sd", sd), ("w", w.reshape(-1)), ("ss", np.sum((e / sd[:, None, None, None]).reshape(5, -1)
                                                                              ** 2, axis=1)),
                              ("c4", rng.normal(size=4)), ("e3", np.array([r["k"], 0.0, 0.0]))):
                    for j, x in enumerate(v):
                        o["%s%d" % (n_, j)] = float(x)
                per.setdefault(r["case"], []).append(o)
            X.flush()
            T.flush()
        for c, rs in per.items():
            H.write_csv(os.path.join(run, "prep", "%s.csv" % c), rs)
        out[it] = run
    return out


def test_apply_many(rng):
    import lin_fit as LF
    x10 = rng.normal(size=(10, NG, NG, NG))
    Ws = {"a": rng.normal(size=(5, 190)), "b": rng.normal(size=(5, 190))}
    s = rng.uniform(size=5)
    cs = LF.apply_many(x10, Ws, s)
    for k, W in Ws.items():
        assert np.allclose(cs[k], TG.apply_full(x10, W, s), rtol=0, atol=1e-12)
    print("ok apply_many == t1_geom.apply_full")


def main():
    rng = np.random.default_rng(0)
    root = tempfile.mkdtemp(prefix="hn_test_")
    try:
        test_apply_many(rng)
        data, idx, sel, Wtrue = synth(root, rng)
        import lin_fit as LF
        lin = os.path.join(root, "lin")
        rc = LF.cli(["--data", data, "--plan", os.path.join(root, "plan.json"), "--sel", os.path.join(root, "sel.csv"),
                     "--test1", os.path.join(root, "t1.csv"), "--out", lin, "--workers", "0"])
        assert rc == 0, rc
        recs = H.read_csv(os.path.join(lin, "lin_records.csv"))
        assert not any(r["case"] == "TGVk0p8_64" for r in recs), "sealed case scored"
        ra = np.median([float(r["r_lin_a"]) for r in recs if r["split"] == "select"])
        assert ra < 0.3, ra                       # the planted stencil is recovered on held-out cases
        print("ok lin_fit: %d records, SELECT median r_lin_a %.3f" % (len(recs), ra))
        src = synth_sources(root, data, idx, sel)
        import hn_train as TR
        out = os.path.join(root, "train")
        rc = TR.main(["--out", out, "--training", "T3", "--seed", "0", "--first", src["first"], "--lin", lin,
                      "--steps", "4", "--val-every", "2", "--smoke"])
        assert rc == 0
        iv = json.load(open(os.path.join(out, "T3_s0", "init_val.json")))
        lr = {r["rid"]: float(r["r_lin_a"]) for r in recs}
        dev = max(abs(x - lr[i]) for x, i in zip(iv["r"], iv["rids"]))
        assert dev < 2e-4, dev
        print("ok T3 init == lin_fit r_lin_a (max dev %.1e)" % dev)
        rc = TR.main(["--out", out, "--training", "T1", "--seed", "1", "--first", src["first"], "--steps", "4",
                      "--val-every", "2", "--smoke"])
        iv = json.load(open(os.path.join(out, "T1_s1", "init_val.json")))
        assert max(abs(x - 1.0) for x in iv["r"]) < 1e-6
        print("ok T1 init r == 1")
        for tr in ("T6", "T7"):
            rc = TR.main(["--out", out, "--training", tr, "--seed", "0", "--first", src["first"], "--later",
                          src["later"], "--lin", lin, "--steps", "6", "--val-every", "3"])
            assert rc == 0 and os.path.exists(os.path.join(out, "%s_s0" % tr, "DONE.json"))
        # resume: a finished training is skipped
        assert TR.main(["--out", out, "--training", "T6", "--seed", "0", "--first", src["first"], "--later",
                        src["later"], "--lin", lin, "--steps", "6", "--val-every", "3"]) == 0
        print("ok T6 / T7 full (tiny) + skip when done")
        import hn_eval as EV
        rc = EV.main(["--out", out, "--first", src["first"], "--later", src["later"], "--lin", lin])
        assert rc == 0, rc
        bb = H.read_csv(os.path.join(out, "t2_r_by_band.csv"))
        trs = {r["training"] for r in bb}
        assert {"T6", "T7", "AA1", "LIN_a", "LIN_b"} <= trs, trs
        print("ok hn_eval: %d by-band rows, trainings %s" % (len(bb), sorted(trs)))
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
