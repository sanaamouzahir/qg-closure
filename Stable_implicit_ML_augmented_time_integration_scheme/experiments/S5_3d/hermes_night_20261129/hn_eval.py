"""hn_eval.py -- HERMES night J1 scoring: every kept network (and LIN through the same jax path) on every non-sealed record,
first gate-open and later, every case and split; then the delivered tables.  One GPU process.

Per record and network: r = |e - c|_S / |e|_S (c unprojected) and r_proj (zero-mean projection per field).
CONSISTENCY STOP (exit 7), two codes one quantity: |e|_S from the memmaps vs the prep csv's |e|_S (1e-5 relative,
float32 on the device), and r of LIN fit 'a' through the jax path vs lin_fit's numpy r_lin_a on the same record
(2e-4 absolute).
Outputs (under --out): t2_records_nets.csv, t2_r_by_band.csv (networks + AA1 + every LIN fit, from lin_fit's rows),
t2_train_log.csv, nets_sha256.txt.
    python hn_eval.py --out OUT --first RUN2 --later LATER --lin LINDIR [--t0 NAME=DIR ...]"""
import argparse
import glob
import hashlib
import json
import math
import os
import pickle
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hn_common as H  # noqa: E402
import hn_data as D  # noqa: E402
import hn_nets as NN  # noqa: E402

BATCH = 8
TOL_NE, TOL_LIN = 1e-5, 2e-4


def say(m):
    H.say("hn_eval", m)


def load_nets(out, t0):
    nets = {}
    for d in sorted(glob.glob(os.path.join(out, "nets", "*"))):
        m = json.load(open(os.path.join(d, "manifest.json")))
        P = pickle.load(open(os.path.join(d, "weights.pkl"), "rb"))["params"]
        Wl = np.load(os.path.join(d, "W_lin.npy")) if m["net"] == "LIN+N2" else np.zeros((5, 190))
        sigL = np.asarray(m["lin"]["sigma_L"]) if m.get("lin") else np.ones(5)
        nets[m["name"]] = dict(kind=m["net"], P=P, Wl=Wl, sigL=sigL, meta=m, training=m["training"], seed=m["seed"],
                               sha=m["weights_sha256"])
    for s in t0 or []:
        n, d = s.split("=", 1)
        m = json.load(open(os.path.join(d, "manifest.json")))
        P = pickle.load(open(os.path.join(d, "weights.pkl"), "rb"))["params"]
        nets[n] = dict(kind="N2", P=P, Wl=np.zeros((5, 190)), sigL=np.ones(5), meta=m, training="T0", seed=n,
                       sha=m.get("weights_sha256"))
    return nets


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--first", required=True)
    p.add_argument("--later")
    p.add_argument("--lin", required=True)
    p.add_argument("--t0", action="append")
    a = p.parse_args(argv)
    t0 = time.time()
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    sources = [D.Source(a.first, "first")] + ([D.Source(a.later, "later")] if a.later else [])
    recs = D.load(sources)
    nets = load_nets(a.out, a.t0)
    z = np.load(os.path.join(a.lin, "lin_W.npz"))
    nets["LINjax_a"] = dict(kind="LIN", P=NN.init_n2(0), Wl=np.asarray(z["W_a"]), sigL=np.asarray(z["sigma"]),
                            meta=dict(consts=[[0.0] * 4, [1.0] * 4], extra_inputs=dict(mu=[0.0] * 3, sd=[1.0] * 3),
                                      target_norm=dict(sigma=[1.0] * 5)), training="LINjax_a", seed="-", sha=None)
    say("records %d, nets %s" % (len(recs), sorted(nets)))
    fn = {}
    for n, N in nets.items():
        N["Pj"] = [(jnp.asarray(W, jnp.float32), jnp.asarray(b, jnp.float32)) for W, b in N["P"]]
        N["Wj"] = jnp.asarray(N["Wl"], jnp.float32)
        N["sigN"] = np.asarray(N["meta"]["target_norm"]["sigma"], np.float64)
        fn[n] = jax.jit(lambda P, Wl, x, sdN, sdL, e, w, kind=N["kind"]: NN.r_of(e, NN.correction(kind, P, Wl, x, sdN,
                                                                                                    sdL), w))
    bad = []
    for i0 in range(0, len(recs), BATCH):
        g = recs[i0:i0 + BATCH]
        x19, t = D.fetch(sources, g)
        sd = np.stack([r["sd"] for r in g])
        e = t * sd[:, :, None, None, None]
        w = np.stack([r["w"] for r in g])
        ne = np.sqrt(np.sum((w ** 2)[:, :, None, None, None] * e * e, axis=(1, 2, 3, 4)))
        for j, r in enumerate(g):
            if not abs(ne[j] / r["ne"] - 1.0) <= TOL_NE:
                bad.append((r["rid"], "ne %.10g vs prep %.10g" % (ne[j], r["ne"])))
        ej, wj = jnp.asarray(e, jnp.float32), jnp.asarray(w, jnp.float32)
        for n, N in nets.items():
            c7 = D.standardise(g, N["meta"])
            x = np.concatenate([x19, np.broadcast_to(c7[:, :, None, None, None], (len(g), 7) + x19.shape[2:])], axis=1)
            rr, rp = fn[n](N["Pj"], N["Wj"], jnp.asarray(x, jnp.float32), jnp.asarray(sd * N["sigN"], jnp.float32),
                           jnp.asarray(sd * N["sigL"], jnp.float32), ej, wj)
            rr, rp = np.asarray(rr, np.float64), np.asarray(rp, np.float64)
            for j, r in enumerate(g):
                r["r_" + n], r["r_%s_proj" % n] = float(rr[j]), float(rp[j])
        if (i0 // BATCH) % 50 == 0:
            say("%d / %d records (%.0f s)" % (i0 + len(g), len(recs), time.time() - t0))
    lr = {r["rid"]: r for r in H.read_csv(os.path.join(a.lin, "lin_records.csv"))}
    for r in recs:
        q = lr.get(r["rid"])
        if q is None:
            bad.append((r["rid"], "not in lin_records"))
            continue
        x = H.fnum(q["r_lin_a"])
        if not abs(r["r_LINjax_a"] - x) <= TOL_LIN:
            bad.append((r["rid"], "LIN a jax %.6g vs numpy %.6g" % (r["r_LINjax_a"], x)))
        r["r_AA"], r["r_lin_a"], r["r_lin_b"] = H.fnum(q["r_AA"]), x, H.fnum(q["r_lin_b"])
    cols = ["rid", "case", "N", "step", "k", "role", "split", "iteration", "q_k", "qhat", "ne", "nd", "r_AA", "r_lin_a",
            "r_lin_b"]
    for n in nets:
        cols += ["r_" + n, "r_%s_proj" % n]
    H.write_csv(os.path.join(a.out, "t2_records_nets.csv"), recs, cols)
    if bad:
        H.write_csv(os.path.join(a.out, "eval_consistency_failures.csv"), [dict(rid=x, why=y) for x, y in bad])
        say("CONSISTENCY FAILED on %d records (e.g. %s): STOP" % (len(bad), bad[:3]))
        return 7
    rows = []
    for n, N in nets.items():
        if n == "LINjax_a":
            continue
        rows += H.r_by_band_rows(recs, "r_" + n, N["training"], N["seed"])
        rows += H.r_by_band_rows(recs, "r_%s_proj" % n, N["training"] + "_proj", N["seed"])
    rows += H.read_csv(os.path.join(a.lin, "t2_r_by_band_lin.csv"))
    H.write_csv(os.path.join(a.out, "t2_r_by_band.csv"), rows, H.BY_BAND_COLS)
    logs = []
    for f in sorted(glob.glob(os.path.join(a.out, "T*_s*", "train_log.csv"))):
        logs += H.read_csv(f)
    if logs:
        H.write_csv(os.path.join(a.out, "t2_train_log.csv"), logs)
    with open(os.path.join(a.out, "nets_sha256.txt"), "w") as fh:
        for f in sorted(glob.glob(os.path.join(a.out, "nets", "*", "*"))):
            fh.write("%s  %s\n" % (hashlib.sha256(open(f, "rb").read()).hexdigest(), os.path.relpath(f, a.out)))
    say("done: %d records x %d nets in %.0f s; consistency OK" % (len(recs), len(nets), time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
