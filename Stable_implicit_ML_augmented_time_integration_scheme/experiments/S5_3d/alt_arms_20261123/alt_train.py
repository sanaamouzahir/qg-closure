"""alt_train.py -- the trainer of the starting-guess net (arm F, spec HERMES_autonomous_equal_error_spec_20261122.md
section 5): u0 = u_Q + sQ sigma_t net(X), trained FROM SCRATCH on the FIT records of alt_rec, selected on the SELECT
records.  TEST cases never enter (the job generates no TEST record).

  prep    one pass over the FIT records -> <data>/norm.json (alt_rec.norm_meta: constants' mean / sd, per-field rms of
          the target and of the memory channels); numpy only
  train   net = ml3d/g7/models dil2t_w8 'sep' (the pass net's shape and price class), cin = alt_rec.cin(kind), cout 5;
          init = the torch default rule (numpy default_rng(seed)), last layer x 0.01 (u0 ~ u_Q at the start, loss ~ 0);
          loss = mean over the batch of log rho, rho = |u* - u0|_S / |u* - u_Q|_S (spec arm F; eq_arms.loss_nn1);
          Adam (lr 2e-3, weight decay 1e-6 coupled, x 0.3 at each third of the epochs), batch 4, float32;
          a non-finite loss or gradient SKIPS the update (counted); more than 5 % skipped -> exit 3
  select  every epoch on SELECT: per-record f = 1 / rho; the kept checkpoint = the lowest SELECT mean log rho
  kill    spec section 5: SELECT median f < 1.5 -> killed (written in result.json; the job does not run a killed net)
Files in --out: manifest.json + weights.pkl (models.save_net: every run-time loader reads it; manifest 'alt_norm',
'alt_train'), log.csv (epoch, train loss, SELECT loss, median f, quartiles, skipped), val_f.csv (the kept checkpoint:
per SELECT record case, N, i, f of the net, f of the plain memory u_Q + e_prev for comparison), result.json.
    python -B alt_train.py prep  --data ROOT
    python -B alt_train.py train --data ROOT --kind F|Fm --seed 0 --out DIR [--epochs 30 --batch 4 --lr 2e-3]
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)                                   # ml3d.* from THIS tree first (test_tree_root_first)
if HERE not in sys.path:
    sys.path.insert(1, HERE)
import alt_rec as AR  # noqa: E402

FIT, SEL = "fit", "select"
KILL_F = 1.5
RC_NAN = 3


def say(m):
    print("[alt_train %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def prep(a):
    recs = [r for r in AR.index(a.data) if r["split"] == FIT]
    meta = AR.norm_meta("F", [r["path"] for r in recs])
    meta.pop("kind")
    meta["n_select"] = len([r for r in AR.index(a.data) if r["split"] == SEL])
    AR.wjson(os.path.join(a.data, "norm.json"), meta)
    say("prep: %d FIT records (%d with memory), %d SELECT" % (meta["n_fit"], meta["n_fit_mem"], meta["n_select"]))
    return 0 if (meta["n_fit"] > 0 and meta["n_select"] > 0) else 4


def batch_of(recs, meta):
    X, T, W = [], [], []
    for r in recs:
        d = AR.read(r["path"])
        x, t, ws = AR.sample(d, meta)
        ws = np.broadcast_to(ws.reshape((5,) + (1,) * (t.ndim - 1)) if ws.ndim == 1 else ws, t.shape)
        X.append(x)
        T.append(t)
        W.append((ws / max(float(np.max(ws)), 1e-300)).astype(np.float32))
    return np.stack(X), np.stack(T), np.stack(W)


def fresh(kind, seed):
    from ml3d.g7 import models as Mo
    sp = Mo.layer_spec(AR.ARCH, AR.cin(kind), AR.COUT)
    P = Mo.init_params(sp, 3, int(seed), AR.FORM)
    W, b = P[-1]
    P[-1] = (W * np.float32(0.01), b * np.float32(0.0))
    return P, sp


def log_rho_batch(y, T, W, jnp):
    """per sample log rho = 0.5 (log sum (W (T - y))^2 - log sum (W T)^2); jnp = jax.numpy (or numpy in the tests)"""
    ax = tuple(range(1, T.ndim))
    num = jnp.sum((W * (T - y)) ** 2, axis=ax)
    den = jnp.sum((W * T) ** 2, axis=ax)
    return 0.5 * (jnp.log(jnp.maximum(num, 1e-30)) - jnp.log(jnp.maximum(den, 1e-30)))


def train(a):
    import jax
    import jax.numpy as jnp
    from ml3d.g7 import models as Mo
    norm = json.load(open(os.path.join(a.data, "norm.json")))
    meta = dict(norm, kind=a.kind)
    recs = AR.index(a.data)
    fit = [r for r in recs if r["split"] == FIT]
    sel = [r for r in recs if r["split"] == SEL]
    if a.max_fit:
        fit = fit[::max(1, len(fit) // int(a.max_fit))][:int(a.max_fit)]
    if not fit or not sel:
        say("no records: fit %d select %d" % (len(fit), len(sel)))
        return 4
    if len(fit) < a.batch:                               # the smoke's handful of records: one full batch all the same
        fit = (fit * a.batch)[:a.batch]
    P, sp = fresh(a.kind, a.seed)
    P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in P]

    def loss(P, X, T, W):
        return jnp.mean(log_rho_batch(Mo.forward(P, X, sp, 3, AR.FORM), T, W, jnp))
    vg = jax.jit(jax.value_and_grad(loss))
    per = jax.jit(lambda P, X, T, W: log_rho_batch(Mo.forward(P, X, sp, 3, AR.FORM), T, W, jnp))
    b1, b2, eps, wd = 0.9, 0.999, 1e-8, 1e-6
    M = [(jnp.zeros_like(W), jnp.zeros_like(b)) for W, b in P]
    V = [(jnp.zeros_like(W), jnp.zeros_like(b)) for W, b in P]

    @jax.jit
    def adam(P, M, V, G, t, lr):
        out_p, out_m, out_v = [], [], []
        for (p2, m2, v2, g2) in zip(P, M, V, G):
            np_, nm_, nv_ = [], [], []
            for p_, m_, v_, g_ in zip(p2, m2, v2, g2):
                g_ = g_ + wd * p_
                m_ = b1 * m_ + (1 - b1) * g_
                v_ = b2 * v_ + (1 - b2) * g_ * g_
                p_ = (p_ - lr * (m_ / (1 - b1 ** t)) / (jnp.sqrt(v_ / (1 - b2 ** t)) + eps)).astype(p_.dtype)
                m_, v_ = m_.astype(p_.dtype), v_.astype(p_.dtype)      # float32 also when the job runs jax in x64
                np_.append(p_)
                nm_.append(m_)
                nv_.append(v_)
            out_p.append(tuple(np_))
            out_m.append(tuple(nm_))
            out_v.append(tuple(nv_))
        return out_p, out_m, out_v

    def evaluate(P):
        rows = []
        for i in range(0, len(sel), a.batch):
            rs = sel[i:i + a.batch]
            X, T, W = batch_of(rs, meta)
            lr_ = np.asarray(per(P, jnp.asarray(X), jnp.asarray(T), jnp.asarray(W)), np.float64)
            for r, v in zip(rs, lr_):
                rows.append(dict(case=r["case"], N=r["N"], i=r["i"], log_rho=float(v), f=float(math.exp(-v))))
        return rows

    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng([int(a.seed), 23])
    step = max(1, a.epochs // 3)
    t, skipped, updates, best, hist = 0, 0, 0, None, []
    rows0 = evaluate(P)
    say("%s seed %d: %d FIT, %d SELECT records; init SELECT mean log rho %.4f" % (
        a.kind, a.seed, len(fit), len(sel), float(np.mean([r["log_rho"] for r in rows0]))))
    for ep in range(a.epochs):
        lr = a.lr * (0.3 ** (ep // step))
        order = rng.permutation(len(fit))
        tl = []
        for i in range(0, len(order) - a.batch + 1, a.batch):
            X, T, W = batch_of([fit[j] for j in order[i:i + a.batch]], meta)
            v, G = vg(P, jnp.asarray(X), jnp.asarray(T), jnp.asarray(W))
            fin = bool(np.isfinite(float(v))) and all(bool(jnp.all(jnp.isfinite(g))) for gg in G for g in gg)
            updates += 1
            if not fin:
                skipped += 1
                continue
            t += 1
            P, M, V = adam(P, M, V, G, jnp.float32(t), jnp.float32(lr))
            tl.append(float(v))
        rows = evaluate(P)
        vl = float(np.mean([r["log_rho"] for r in rows]))
        fs = AR.f_stats([r["f"] for r in rows])
        hist.append(dict(epoch=ep, lr=lr, train_loss=(float(np.mean(tl)) if tl else float("nan")), select_loss=vl,
                         f_median=fs["median"], f_p25=fs["p25"], f_p75=fs["p75"], skipped=skipped))
        say("epoch %d lr %.1e train %.4f SELECT %.4f median f %.3f (skipped %d)" % (
            ep, lr, hist[-1]["train_loss"], vl, fs["median"] or float("nan"), skipped))
        if math.isfinite(vl) and (best is None or vl < best["select_loss"]):
            best = dict(epoch=ep, select_loss=vl, f=fs, rows=rows,
                        P=[(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in P])
        with open(os.path.join(a.out, "log.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(hist[0]))
            w.writeheader()
            w.writerows(hist)
    if best is None or skipped > 0.05 * max(updates, 1):
        say("STOP: no finite checkpoint or %d of %d updates skipped" % (skipped, updates))
        AR.wjson(os.path.join(a.out, "result.json"), dict(ok=False, skipped=skipped, updates=updates))
        return RC_NAN
    # the plain memory's f on the same SELECT records (no net): |u* - u_Q| / |u* - u_Q - e_prev|
    fmem = {}
    for r in sel:
        d = AR.read(r["path"])
        fmem[(r["case"], r["N"], r["i"])] = (float(d["e0"]) / float(d["e_mem"])) if (
            int(d["has_mem"]) and float(d["e_mem"]) > 0) else None
    with open(os.path.join(a.out, "val_f.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "N", "i", "log_rho", "f", "f_plain_memory"])
        w.writeheader()
        for r in best["rows"]:
            w.writerow(dict(r, f_plain_memory=fmem.get((r["case"], r["N"], r["i"]))))
    by = {}
    for r in best["rows"]:
        by.setdefault(r["N"], []).append(r["f"])
    killed = best["f"]["median"] < KILL_F
    try:
        peak = int(jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0)) or None
    except Exception:                                    # noqa: BLE001  (CPU backend: no statistics)
        peak = None
    name = os.path.basename(os.path.normpath(a.out))
    m = dict(kind="P1alt", arch=AR.ARCH, cin=AR.cin(a.kind), cout=AR.COUT, d=3, kernel=3, form=AR.FORM,
             features_version="P3-10-3d + alt_rec", macs_per_point=Mo.macs_per_point(sp, 3, AR.FORM), name=name,
             framework=Mo.FRAMEWORK, complete=True, alt_norm=meta,
             alt_train=dict(kind=a.kind, seed=a.seed, epochs=a.epochs, batch=a.batch, lr=a.lr, n_fit=len(fit),
                            n_select=len(sel), kept_epoch=best["epoch"], select_loss=best["select_loss"],
                            select_f=best["f"], skipped=skipped, updates=updates, killed=killed, kill_rule=KILL_F))
    Mo.save_net(a.out, Mo.Net(sp, best["P"], m, 3, AR.FORM), m)
    Mo.load_net(a.out)                                   # the run-time loader reads it back (shape + MAC check)
    AR.wjson(os.path.join(a.out, "result.json"), dict(
        ok=True, kind=a.kind, seed=a.seed, kept_epoch=best["epoch"], select_loss=best["select_loss"], f=best["f"],
        f_by_rung={str(k): AR.f_stats(v) for k, v in sorted(by.items())},
        f_plain_memory=AR.f_stats(list(fmem.values())), killed=killed, kill_rule="SELECT median f < %.1f" % KILL_F,
        skipped=skipped, updates=updates, macs_per_point=m["macs_per_point"], peak_bytes=peak))
    say("%s seed %d kept epoch %d: SELECT median f %.3f (%s)" % (a.kind, a.seed, best["epoch"], best["f"]["median"],
                                                                "KILLED" if killed else "alive"))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--data", required=True)
    t = sp.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--kind", required=True, choices=sorted(AR.KINDS))
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--max-fit", type=int, default=0)
    a = ap.parse_args(argv)
    return prep(a) if a.cmd == "prep" else train(a)


if __name__ == "__main__":
    sys.exit(main())
