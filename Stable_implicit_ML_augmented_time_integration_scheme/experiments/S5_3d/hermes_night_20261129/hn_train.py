"""hn_train.py -- HERMES night J1: ONE training (T1..T7 of spec v4.1 section 3) x ONE seed.  One GPU process.

Recipe (spec v4.1 section 2; ens_config_v4p1 'optimiser'): Adam (b1 0.9, b2 0.999, eps 1e-8, no weight decay), cosine
decay of the learning rate 2e-3 -> 2e-5 over 20,000 steps, batch = one record per FIT case (drawn uniformly from that
case's 'train' records of the training's set, numpy default_rng(seed)), N2 last layer zero at the start, validation every
500 steps on the FIT 'val' steps (n % 5 == 0) of the same record set in band 0.4-1; kept network = smallest mean ln r
there.  Stops at 20,000 steps or 6 h of training wall (summed over requeue segments).
Resumable: state.pkl after every validation (params, Adam moments, step, rng state, best, wall); a cut process restarts
from it.  DONE.json at the end.
    python hn_train.py --out OUT --training T1 --seed 0 --first RUN2 --later LATER --lin LINDIR
                       [--steps 20000 --val-every 500 --hours 6 --val-max 0 --smoke]"""
import argparse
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

TRAININGS = dict(T1=("N2", "L_log", "first"), T2=("N2", "L_E", "first"), T3=("LIN+N2", "L_log", "first"),
                 T4=("N2", "L_log", "all"), T5=("LIN+N2", "L_log", "all"), T6=("LIN+N2", "L_E", "all"),
                 T7=("LIN+N2", "L_sav", "all"))
LIN_KEY = dict(first="a", all="b")          # LIN+N2: W frozen = the LIN fit on the same record set
LR0, LR1 = 2.0e-3, 2.0e-5
B1, B2, EPS = 0.9, 0.999, 1e-8


def say(m):
    H.say("hn_train", m)


def wjson(p, o):
    t = p + ".tmp%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def write_prov(out, prov, step):
    """Write-once provenance (resume of a cancelled job must overwrite nothing): provenance.json is written only when
    absent; on a resume whose provenance differs, the new one goes beside it as provenance_resume_step<step>.json.
    Returns the path written, or None when the existing file already holds the same provenance."""
    p = os.path.join(out, "provenance.json")
    if not os.path.exists(p):
        wjson(p, prov)
        return p
    if json.load(open(p)) == json.loads(json.dumps(prov, default=str)):
        return None
    q = os.path.join(out, "provenance_resume_step%d.json" % step)
    if not os.path.exists(q):
        wjson(q, prov)
    return q


def lr_at(step, total):
    return LR1 + 0.5 * (LR0 - LR1) * (1.0 + math.cos(math.pi * min(step, total) / float(total)))


def record_sets(recs, rset):
    its = ("first",) if rset == "first" else ("first", "later")
    tr = [r for r in recs if r["role"] == "FIT" and r["split"] == "train" and r["iteration"] in its]
    va = [r for r in recs if r["role"] == "FIT" and r["split"] == "val" and r["iteration"] in its
          and H.in_band(r["q_k"], "0.4-1")]
    by = {c: [r for r in tr if r["case"] == c] for c in H.FIT}
    for c, g in by.items():
        if not g:
            raise SystemExit("hn_train: no train records of FIT case %s" % c)
    return by, tr, va


def load_lin(lindir, key):
    z = np.load(os.path.join(lindir, "lin_W.npz"))
    raw = open(os.path.join(lindir, "lin_W.npz"), "rb").read()
    return np.asarray(z["W_" + key], np.float64), np.asarray(z["sigma"], np.float64), hashlib.sha256(raw).hexdigest()


class Batcher(object):
    """device arrays of a list of records: x26, e = t max|d_k|, w, sdN, sdL, nd, w_q / wm, qhat"""

    def __init__(self, sources, meta, sigN, sigL, wm):
        self.sources, self.meta, self.sigN, self.sigL, self.wm = sources, meta, sigN, sigL, wm

    def host(self, recs):
        x19, t = D.fetch(self.sources, recs)
        c7 = D.standardise(recs, self.meta)
        x = np.concatenate([x19, np.broadcast_to(c7[:, :, None, None, None], (len(recs), 7) + x19.shape[2:])],
                           axis=1).astype(np.float32)
        sd = np.stack([r["sd"] for r in recs])
        e = (t * sd[:, :, None, None, None]).astype(np.float32)
        w = np.stack([r["w"] for r in recs]).astype(np.float32)
        wq = np.array([min(1.0, max(r["q_k"], 1e-2)) for r in recs]) / self.wm
        return dict(x=x, e=e, w=w, sdN=(sd * self.sigN).astype(np.float32), sdL=(sd * self.sigL).astype(np.float32),
                    nd=np.array([r["nd"] for r in recs], np.float32), wq=wq.astype(np.float32),
                    qhat=np.array([r["qhat"] for r in recs], np.float32))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--training", required=True, choices=sorted(TRAININGS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--first", required=True)
    p.add_argument("--later")
    p.add_argument("--lin")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--hours", type=float, default=6.0)
    p.add_argument("--val-max", type=int, default=0, help="smoke only: at most this many validation records")
    p.add_argument("--smoke", action="store_true", help="smoke: no DONE, writes smoke.json (peak memory, init check)")
    a = p.parse_args(argv)
    net, loss_kind, rset = TRAININGS[a.training]
    name = "%s_s%d" % (a.training, a.seed)
    out = os.path.join(a.out, name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "DONE.json")):
        say("%s: done already" % name)
        return 0
    sources = [D.Source(a.first, "first")]
    if rset == "all":
        if not a.later:
            raise SystemExit("hn_train: %s needs --later" % a.training)
        sources.append(D.Source(a.later, "later"))
    recs = D.load(sources)
    by, tr, va = record_sets(recs, rset)
    if a.val_max:
        va = va[:a.val_max]
    meta = D.fit_meta(tr)
    sigN = np.asarray(meta["target_norm"]["sigma"], np.float64)
    wm = float(np.mean([min(1.0, max(r["q_k"], 1e-2)) for r in tr]))
    lin = None
    if net == "LIN+N2":
        Wl, sigL, lsha = load_lin(a.lin, LIN_KEY[rset])
        lin = dict(key=LIN_KEY[rset], sha256_lin_W=lsha, sigma_L=sigL.tolist(), dir=os.path.abspath(a.lin))
    else:
        Wl, sigL = np.zeros((5, 190)), np.ones(5)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    P0 = NN.init_n2(a.seed)
    Bt = Batcher(sources, meta, sigN, sigL, wm)
    Wl_j = jnp.asarray(Wl, jnp.float32)

    def loss_of(P, bt):
        c = NN.correction(net, P, Wl_j, bt["x"], bt["sdN"], bt["sdL"])
        r, _ = NN.r_of(bt["e"], c, bt["w"])
        return NN.losses(loss_kind, r, bt["e"], c, bt["w"], bt["nd"], bt["wq"], bt["qhat"])

    @jax.jit
    def step_fn(P, m, v, t, lr, bt):
        L, g = jax.value_and_grad(loss_of)(P, bt)
        m = jax.tree_util.tree_map(lambda a_, b_: B1 * a_ + (1 - B1) * b_, m, g)
        v = jax.tree_util.tree_map(lambda a_, b_: B2 * a_ + (1 - B2) * b_ * b_, v, g)
        mh = jax.tree_util.tree_map(lambda a_: a_ / (1 - B1 ** t), m)
        vh = jax.tree_util.tree_map(lambda a_: a_ / (1 - B2 ** t), v)
        P = jax.tree_util.tree_map(lambda p_, a_, b_: p_ - lr * a_ / (jnp.sqrt(b_) + EPS), P, mh, vh)
        return P, m, v, L

    @jax.jit
    def r_fn(P, bt):
        c = NN.correction(net, P, Wl_j, bt["x"], bt["sdN"], bt["sdL"])
        return NN.r_of(bt["e"], c, bt["w"])

    def dev(h):
        return {k: jnp.asarray(v_) for k, v_ in h.items()}

    def validate(P, chunk=8):
        rs, rps = [], []
        for i in range(0, len(va), chunk):
            r, rp = r_fn(P, dev(Bt.host(va[i:i + chunk])))
            rs += np.asarray(r, np.float64).tolist()
            rps += np.asarray(rp, np.float64).tolist()
        return rs, rps

    sp = os.path.join(out, "state.pkl")
    if os.path.exists(sp):
        St = pickle.load(open(sp, "rb"))
        P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in St["P"]]
        m = [(jnp.asarray(W), jnp.asarray(b)) for W, b in St["m"]]
        v = [(jnp.asarray(W), jnp.asarray(b)) for W, b in St["v"]]
        rng = np.random.default_rng()
        rng.bit_generator.state = St["rng"]
        step, best, wall0, log = St["step"], St["best"], St["wall"], St["log"]
        say("%s: resumed at step %d (best %s)" % (name, step, best and best["val_mean_ln_r"]))
    else:
        P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in P0]
        m = jax.tree_util.tree_map(jnp.zeros_like, P)
        v = jax.tree_util.tree_map(jnp.zeros_like, P)
        rng = np.random.default_rng(a.seed)
        step, best, wall0, log = 0, None, 0.0, []
    prov = dict(training=a.training, seed=a.seed, net=net, loss=loss_kind, records=rset, n_train=len(tr),
                n_train_by_case={c: len(g) for c, g in by.items()}, n_val=len(va), wm=wm, meta=meta, lin=lin,
                params_n2=NN.n_params(P0), lr=[LR0, LR1], schedule="cosine over %d steps" % a.steps,
                adam=dict(b1=B1, b2=B2, eps=EPS, weight_decay=0.0), batch="one record per FIT case (4)",
                val="FIT val steps (n % 5 == 0), same record set, band 0.4-1; kept = smallest mean ln r",
                correction="c unprojected; r_proj = zero-mean projection per field reported beside",
                delta=H.DELTA, qhat_clip=list(H.QCLIP), steps=a.steps, hours=a.hours)
    write_prov(out, prov, step)
    say("%s: %s %s records=%s train %d val %d wm %.4g sigma_N %s lin %s" % (
        name, net, loss_kind, rset, len(tr), len(va), wm, np.round(sigN, 5).tolist(), lin and lin["key"]))
    if a.smoke or (step == 0 and best is None):
        r0, rp0 = validate(P)
        init = dict(val_mean_ln_r=float(np.mean(np.log(r0))), val_median_r=float(np.median(r0)), n=len(r0),
                    rids=[r["rid"] for r in va], r=r0, r_proj=rp0)
        wjson(os.path.join(out, "init_val.json"), init)
        say("%s: init val mean ln r %.4f median r %.4f" % (name, init["val_mean_ln_r"], init["val_median_r"]))
    ex = None
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(1)
    cases = list(H.FIT)

    def draw():
        return [by[c][int(rng.integers(len(by[c])))] for c in cases]

    t_seg = time.time()
    fut = ex.submit(Bt.host, draw())
    Ls = []
    while step < a.steps and (wall0 + time.time() - t_seg) < a.hours * 3600.0:
        bt = dev(fut.result())
        fut = ex.submit(Bt.host, draw())
        step += 1
        P, m, v, L = step_fn(P, m, v, jnp.asarray(float(step), jnp.float32),
                              jnp.asarray(lr_at(step - 1, a.steps), jnp.float32), bt)
        Ls.append(float(L))
        if not math.isfinite(Ls[-1]):
            raise SystemExit("hn_train: %s non-finite loss at step %d: STOP" % (name, step))
        if step % a.val_every == 0 or step == a.steps:
            rs, rps = validate(P)
            ml = float(np.mean(np.log(rs)))
            row = dict(training=a.training, seed=a.seed, step=step, lr=lr_at(step - 1, a.steps),
                       train_loss_mean=float(np.mean(Ls)), val_n=len(rs), val_mean_ln_r=ml,
                       val_median_r=float(np.median(rs)), val_median_r_proj=float(np.median(rps)),
                       wall_s=wall0 + time.time() - t_seg)
            Ls = []
            if best is None or ml < best["val_mean_ln_r"]:
                best = dict(step=step, val_mean_ln_r=ml, val_median_r=row["val_median_r"],
                            P=[(np.asarray(W), np.asarray(b)) for W, b in P])
            row["best_step"] = best["step"]
            log.append(row)
            say("%s: step %d lr %.3g train %.4g val mean ln r %.4f median r %.4f (best step %d)" % (
                name, step, row["lr"], row["train_loss_mean"], ml, row["val_median_r"], best["step"]))
            St = dict(P=[(np.asarray(W), np.asarray(b)) for W, b in P], m=[(np.asarray(W), np.asarray(b)) for W, b in m],
                      v=[(np.asarray(W), np.asarray(b)) for W, b in v], rng=rng.bit_generator.state, step=step,
                      best=best, wall=wall0 + time.time() - t_seg, log=log)
            tmp = sp + ".tmp"
            with open(tmp, "wb") as fh:
                pickle.dump(St, fh)
            os.replace(tmp, sp)
            H.write_csv(os.path.join(out, "train_log.csv"), log)
    ex.shutdown(wait=False)
    peak = None
    try:
        peak = int(jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0))
    except Exception:  # noqa: BLE001  (CPU backend has no memory_stats)
        peak = None
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except ImportError:                                  # laptop tests (Windows)
        rss = 0
    if a.smoke:
        wjson(os.path.join(out, "smoke.json"), dict(steps=step, peak_device_bytes=peak, max_rss_bytes=rss,
                                                    last=log[-1] if log else None))
        say("%s: smoke done, peak device %.2f GB, host rss %.2f GB" % (name, (peak or 0) / 1e9, rss / 1e9))
        return 0
    if best is None:
        raise SystemExit("hn_train: %s no validation was run" % name)
    nd_ = os.path.join(a.out, "nets", name)
    os.makedirs(nd_, exist_ok=True)
    with open(os.path.join(nd_, "weights.pkl"), "wb") as fh:
        pickle.dump(dict(params=[(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in best["P"]]), fh)
    wsha = hashlib.sha256(open(os.path.join(nd_, "weights.pkl"), "rb").read()).hexdigest()
    man = dict(prov, name=name, arch=NN.ARCH, cin=NN.CIN, cout=NN.COUT, form=NN.FORM, consts=meta["consts"],
               extra_inputs=meta["extra_inputs"], target_norm=meta["target_norm"], best_step=best["step"],
               best_val_mean_ln_r=best["val_mean_ln_r"], best_val_median_r=best["val_median_r"], weights_sha256=wsha,
               steps_done=step, wall_s=wall0 + time.time() - t_seg, peak_device_bytes=peak, max_rss_bytes=rss)
    if lin is not None:
        np.save(os.path.join(nd_, "W_lin.npy"), Wl)
        man["W_lin_sha256"] = hashlib.sha256(open(os.path.join(nd_, "W_lin.npy"), "rb").read()).hexdigest()
    wjson(os.path.join(nd_, "manifest.json"), man)
    wjson(os.path.join(out, "DONE.json"), dict(net=nd_, weights_sha256=wsha, best_step=best["step"],
                                              best_val_mean_ln_r=best["val_mean_ln_r"], steps=step))
    say("%s: done, %d steps, best step %d val mean ln r %.4f -> %s" % (name, step, best["step"], best["val_mean_ln_r"],
                                                                     nd_))
    return 0


if __name__ == "__main__":
    sys.exit(main())
