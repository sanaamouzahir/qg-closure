"""t2_eval.py -- Test 2 scoring (DRAFT spec SPEC_test2_net_first_gate_20261125, section 5).  One GPU process.

For every first gate-open record (FIT and held-out) and every network given (the present network P as it is, and each
trained (arm, seed) network, each SEPARATELY):
    y = net(26 channels)   float32 forward (ml3d.g7.models.forward through il_net.forward_split, the run time's)
    c = s_k (y - mean_f y), s_k = sigma_f(net) max|d_k|_f      (v2_unroll.correction: the run time's zero-mean projection)
    r_<net> = |e - c|_S / |e|_S, e = u* - u_k - d_k (float64, from the t memmap x max|d_k|); r_<net>_unproj without the
    projection; rho = r qhat; sav = ln(1/r) / ln(1/qhat)
Joined to Test 1's first gate-open rows by (case, N, step, k): r_1, r_10, r_AA, r_AA5, r_lin, r_lin_band.
CONSISTENCY STOP (exit 7): Test 2's |e|_S and qhat must equal Test 1's on every record to 1e-8 relative (two codes, one
quantity).  -> t2_records.csv.
    python t2_eval.py --run RUN --test1 T1CSV --net NAME=DIR [--net NAME=DIR ...]"""
import argparse
import math
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import t2_core as C  # noqa: E402

S5 = C.S5
for _d in (os.path.join(S5, "nn2_inloop1", "round2"),):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import il_train2 as I2  # noqa: E402

IN, Mo = I2.IN, I2.Mo
BATCH = 8
CONS_TOL = 1e-8


def say(m):
    C.say("t2_eval", m)


def load_net(d):
    m = Mo.load_manifest(d)
    P = Mo.load_params(d)
    for k in ("consts", "extra_inputs", "target_norm"):
        if k not in m:
            raise SystemExit("t2_eval: %s has no %s" % (d, k))
    if int(m["cin"]) != 26 or m["arch"] != "dil2t_w8" or m.get("form", "sep") != "sep":
        raise SystemExit("t2_eval: %s is not the present architecture" % d)
    return dict(P=P, spec=Mo.layer_spec(m["arch"], 26, 5), consts=m["consts"], extra=m["extra_inputs"],
                sigma=np.asarray(m["target_norm"]["sigma"], np.float64), sha=m.get("weights_sha256"), dir=d)


def residuals(e, c, w):
    """per record |e - c|_S (float64); e, c (B, 5, ...)"""
    w2 = (np.asarray(w, np.float64).reshape(-1, 5, 1, 1, 1)) ** 2
    return np.sqrt(np.sum(w2 * (e - c) ** 2, axis=(1, 2, 3, 4)))


def score(run, nets):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    IN.activate()
    fw = {}
    for n, N in nets.items():
        spec = N["spec"]
        fw[n] = jax.jit(lambda P, x, spec=spec: Mo.forward(P, x, spec, 3, "sep"))
        N["Pj"] = [(jnp.asarray(W, jnp.float32), jnp.asarray(b, jnp.float32)) for W, b in N["P"]]
    S = C.load_scalars(run)
    recs = []
    for sp in ("fit", "held"):
        rows, T = S[sp]
        X = np.load(os.path.join(run, "x19_%s.npy" % sp), mmap_mode="r")
        Tt = np.load(os.path.join(run, "t_%s.npy" % sp), mmap_mode="r")
        Cs = {n: C.standardise(T["c4"], T["e3"], N["consts"], N["extra"]) for n, N in nets.items()}
        t0 = time.time()
        for i0 in range(0, len(rows), BATCH):
            ix = np.arange(i0, min(i0 + BATCH, len(rows)))
            x19 = np.asarray(X[ix], np.float32)
            sd = T["sd"][ix]
            e = np.asarray(Tt[ix], np.float64) * sd[:, :, None, None, None]
            w = T["w"][ix]
            ne = residuals(e, np.zeros_like(e), w)
            out = {}
            for n, N in nets.items():
                c7 = Cs[n][ix]
                x = np.concatenate([x19, np.broadcast_to(c7[:, :, None, None, None], (len(ix), 7) + x19.shape[2:])],
                                   axis=1).astype(np.float32)
                y = np.asarray(fw[n](N["Pj"], jnp.asarray(x)), np.float64)
                s = (N["sigma"][None, :] * sd)[:, :, None, None, None]
                yp = y - np.mean(y.reshape(y.shape[0], y.shape[1], -1), axis=2)[:, :, None, None, None]
                out[n] = (residuals(e, s * yp, w) / ne, residuals(e, s * y, w) / ne)
            for j, i in enumerate(ix):
                r = rows[i]
                o = dict(rid=r["rid"], case=r["case"], N=int(r["N"]), step=int(r["step"]), k=int(r["k"]), split=sp,
                         q_k=T["q_k"][i], band=r["band"], qhat=T["qhat"][i], norm_e=float(ne[j]), norm_e_prep=T["ne"][i],
                         r_zm_floor=T["r_zm_floor"][i])
                for n in nets:
                    o["r_" + n], o["r_%s_unproj" % n] = float(out[n][0][j]), float(out[n][1][j])
                recs.append(o)
            if (i0 // BATCH) % 50 == 0:
                say("%s: %d / %d records (%.0f s)" % (sp, i0 + len(ix), len(rows), time.time() - t0))
    return recs


def join_t1(recs, t1csv, nets):
    t1 = {C.key_of(r): r for r in C.read_csv(t1csv) if r["first_gate_open"] == "True"}
    bad = []
    for r in recs:
        q = t1.get(C.key_of(r))
        if q is None:
            bad.append((r["rid"], "not in Test 1"))
            continue
        for c in ("r_1", "r_10", "r_AA", "r_AA5", "r_lin", "r_lin_band"):
            r[c] = C.fnum(q[c])
        r["qhat_t1"], r["norm_e_t1"] = C.fnum(q["qhat"]), C.fnum(q["norm_e"])
        for a, b in (("qhat", "qhat_t1"), ("norm_e", "norm_e_t1"), ("norm_e", "norm_e_prep")):
            if not abs(r[a] / r[b] - 1.0) <= CONS_TOL:
                bad.append((r["rid"], "%s %.12g vs %s %.12g" % (a, r[a], b, r[b])))
        if r["split"] == "held" and not math.isfinite(r["r_lin"]):
            bad.append((r["rid"], "held-out record without r_lin"))
        for n in nets:
            C.derived(r, n)
    return bad


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--test1", required=True)
    p.add_argument("--net", action="append", required=True, help="NAME=DIR")
    a = p.parse_args(argv)
    nets = {}
    for s in a.net:
        n, d = s.split("=", 1)
        nets[n] = load_net(d)
        say("net %s: %s (weights %s)" % (n, d, str(nets[n]["sha"])[:16]))
    t0 = time.time()
    recs = score(a.run, nets)
    bad = join_t1(recs, a.test1, nets)
    cols = ["rid", "case", "N", "step", "k", "split", "q_k", "band", "qhat", "qhat_t1", "norm_e", "norm_e_t1",
            "norm_e_prep", "r_zm_floor", "r_1", "r_10", "r_AA", "r_AA5", "r_lin", "r_lin_band"]
    for n in nets:
        cols += ["r_" + n, "r_%s_unproj" % n, "rho_" + n, "sav_" + n]
    C.write_csv(os.path.join(a.run, "t2_records.csv"), recs, cols)
    with open(os.path.join(a.run, "t2_nets.txt"), "w") as fh:
        for n, N in nets.items():
            fh.write("%s %s %s\n" % (n, N["dir"], N["sha"]))
    if bad:
        say("CONSISTENCY FAILED on %d records (e.g. %s): STOP" % (len(bad), bad[:3]))
        C.write_csv(os.path.join(a.run, "t2_consistency_failures.csv"), [dict(rid=x, why=y) for x, y in bad])
        return 7
    say("scored %d records x %d nets in %.0f s; Test 1 consistency OK (|e|_S, qhat to %g)" % (len(recs), len(nets),
                                                                                           time.time() - t0, CONS_TOL))
    return 0


if __name__ == "__main__":
    sys.exit(main())
