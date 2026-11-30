"""j4_synth.py -- TEST DATA ONLY (tiny, synthetic; used by test_j4*.py on the laptop and by nothing else): an arm-A-like
data_r0 (record_index.csv, steps/, recs/), a sel csv, a plan.json, a Test 1 csv, and Test 2-layout sources (prep csv +
memmaps) for first / later, the way t2_prep writes them.  Cases: the five FIT cases and the two H cases of J4, plus one
sealed case (TGVk0p317_64) that nothing may read.  Records: k = 2 (pick 'first') and k = 3 (pick 'random') per step, so
every later record has its k - 1 partner (I-L5)."""
import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402

TG, H = JC.TG, JC.H
NG = 10
CASES = list(JC.FIT5) + list(JC.HSET) + ["TGVk0p317_64"]
SIGMA = [0.07, 0.069, 0.072, 0.073, 0.072]


def synth(root, rng, nsteps=10):
    data = os.path.join(root, "data_r0")
    os.makedirs(os.path.join(data, "steps"))
    os.makedirs(os.path.join(data, "recs"))
    idx, sel, t1 = [], [], []
    Wtrue = rng.normal(size=(5, 190)) * 0.05
    for c in CASES:
        for n in range(1, nsteps + 1):
            w = rng.uniform(0.5, 2.0, size=(5, 1, 1, 1))
            us = rng.normal(size=(5, NG, NG, NG))
            np.savez(os.path.join(data, "steps", "%s_%d.npz" % (c, n)), ustar=us, w=w, S_u=us * 0.9, h=0.1, dt=0.01)
            dp = 1e-3 * rng.normal(size=(5, NG, NG, NG))
            for k, pk in ((2, "first"), (3, "random")):
                d = -0.8 * dp + 1e-4 * rng.normal(size=(5, NG, NG, NG))
                sd = np.max(np.abs(d), axis=(1, 2, 3))
                e = TG.apply_full(TG.feat_fields(d, dp, sd), Wtrue, np.asarray(SIGMA) * sd) + 0.02 * sd[
                    :, None, None, None] * rng.normal(size=d.shape)
                u = us - d - e
                rid = "%s|%d|%d" % (c, n, k)
                np.savez(os.path.join(data, "recs", "%s_%d_%d.npz" % (c, n, k)), u=u, d_tight=d, d_prev=dp, D_prev=dp)
                q = float(rng.uniform(0.3, 1.1))
                idx.append(dict(rid=rid, case=c, rung=150, n=n, k=k, q_phi=q, step_file="steps/%s_%d.npz" % (c, n),
                                rec_file="recs/%s_%d_%d.npz" % (c, n, k), ch19=-1.0, ch20=0.5, ch21=0.1,
                                ch22=float(np.log10(q)), ch23=float(k), ch24=0.0, ch25=0.0))
                sel.append(dict(case=c, rung=150, n=n, k=k, pick=pk))
                o = TG.quantities(e, d, dp, w)
                t1.append(dict(rid=rid, norm_e=o["norm_e"], qhat=o["qhat"], r_AA=o["r_AA"], r_lin=0.05))
                dp = d
    H.write_csv(os.path.join(data, "record_index.csv"), idx)
    H.write_csv(os.path.join(root, "sel.csv"), sel)
    H.write_csv(os.path.join(root, "t1.csv"), t1)
    json.dump(dict(meta=dict(target_norm=dict(sigma=SIGMA))), open(os.path.join(root, "plan.json"), "w"))
    return data, idx, sel, Wtrue


def sources(root, data, idx, sel, later_split=None):
    """prep csvs + memmaps as t2_prep writes them.  later_split: a case whose LATER records go to a third run
    ('src_later8'), as TGVk0p8_64 does in J4a.  -> {'first': run, 'later': run[, 'later8': run]}"""
    rng = np.random.default_rng(5)
    pick = {(s["case"], str(s["n"]), str(s["k"])): s["pick"] for s in sel}
    out = {}
    plans = [("first", "first", lambda c: True), ("later", "random", lambda c: c != later_split)]
    if later_split:
        plans.append(("later8", "random", lambda c: c == later_split))
    for it, pk, keep in plans:
        run = os.path.join(root, "src_" + it)
        os.makedirs(os.path.join(run, "prep"))
        rows = {"fit": [], "held": []}
        for r in idx:
            if pick[(r["case"], str(r["n"]), str(r["k"]))] != pk or not keep(r["case"]):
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
                X[i, 10:15] = rng.uniform(-1, 1, size=(5, NG, NG, NG))
                X[i, 15:] = rng.uniform(0.1, 1, size=(4, NG, NG, NG))
                T[i] = e / sd[:, None, None, None]
                q = float(r["q_phi"])
                o = dict(rid=r["rid"], case=r["case"], N=150, step=r["n"], k=r["k"], split=sp, row=i, q_k=q,
                         nd=TG.nrm(d, w), ne=TG.nrm(e, w), qhat=TG.nrm(e, w) / TG.nrm(e + d, w), ncell=float(NG ** 3),
                         qg=q, q_in=q)
                c4 = np.concatenate([rng.normal(size=3), [np.log10(max(q, 1e-3))]])
                for n_, v in (("sd", sd), ("w", w.reshape(-1)), ("ss", np.sum((e / sd[:, None, None, None]).reshape(5, -1)
                                                                              ** 2, axis=1)),
                              ("c4", c4), ("e3", np.array([r["k"], 0.0, 0.0]))):
                    for j, x in enumerate(v):
                        o["%s%d" % (n_, j)] = float(x)
                per.setdefault(r["case"], []).append(o)
            X.flush()
            T.flush()
        for c, rs in per.items():
            H.write_csv(os.path.join(run, "prep", "%s.csv" % c), rs)
        out[it] = run
    return out
