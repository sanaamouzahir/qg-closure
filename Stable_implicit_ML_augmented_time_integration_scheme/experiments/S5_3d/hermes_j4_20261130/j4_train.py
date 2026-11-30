"""j4_train.py -- J4: ONE training of j4_model.TRAININGS.  One GPU process.  hn_train.py's recipe (Adam b1 0.9, b2
0.999, eps 1e-8, no weight decay; cosine 2e-3 -> 2e-5; batch = one record per FIT case drawn uniformly, numpy
default_rng(seed); validation on the FIT 'V' steps of the same record set in band 0.4-1; kept network = smallest
validation mean ln r), with the changes of TO_LANE_012:
  - NO wall-time cap: only the step count ends a training
  - a SIGTERM / SIGUSR1 writes the checkpoint at the current step and exits 0 (the job requeues; the next segment resumes)
  - EVERY training keeps its parameters at EVERY validation step (TO_LANE_013 ruling 1): <name>/params_step<N>.pkl,
    new files, never overwritten (N2 parameters, and W when it is trained)
  - rows with `ckpts` (L-T4 and its pairs) also keep those steps as scorable net folders nets/<name>@<step>
  - rows with `init` resume a COPY of hn_train's state.pkl (the driver copies it; j1/ is never written)
  - F2 / F3: records and the frozen stencil's W x from the /dev/shm copy when --shm holds one (j4_data.ShmStore)
Modes: default (train to cfg steps); --smoke (no DONE; smoke.json: per-step losses, peak memory, init validation);
--profile N (F1: the parts of a step timed one by one, synchronous, alone on the card -> f1.json);
--bench S (M2: steps per second over S seconds after 3 warm-up steps -> bench.json).
    python j4_train.py --out OUT --training B_s0 --src RUN=first --src RUN=later --cf CFDIR [--shm DIR] [...]"""
import argparse
import hashlib
import math
import os
import pickle
import signal
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_data as JD  # noqa: E402
import j4_model as M  # noqa: E402

H = JC.H
STOP = {"flag": False}


def say(m):
    JC.say("j4_train", m)


def _on_term(sig, frm):
    STOP["flag"] = True


def lr_at(step, total):
    return M.LR1 + 0.5 * (M.LR0 - M.LR1) * (1.0 + math.cos(math.pi * min(step, total) / float(total)))


def record_sets(cfg, recs):
    its = ("first",) if cfg["records"] == "first" else ("first", "later")
    tr = [r for r in recs if r["case"] in cfg["fit"] and r["set"] == "fit" and r["iteration"] in its]
    va = [r for r in recs if r["case"] in cfg["fit"] and r["set"] == "V" and r["iteration"] in its
          and H.in_band(r["q_k"], "0.4-1")]
    by = {c: [r for r in tr if r["case"] == c] for c in cfg["fit"]}
    for c, g in by.items():
        if not g:
            raise SystemExit("j4_train: no training records of FIT case %s" % c)
    return by, tr, va


def np_tree(t):
    if isinstance(t, dict):
        return {k: np_tree(v) for k, v in t.items()}
    if isinstance(t, (list, tuple)):
        return [np_tree(v) for v in t]
    return np.asarray(t)


def save_net(d, cfg, prov, params, Wl, offs, extra):
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "manifest.json")):
        return JC.rjson(os.path.join(d, "manifest.json"))
    with open(os.path.join(d, "weights.pkl"), "wb") as fh:
        pickle.dump(dict(params=[(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in params["P"]]), fh)
    man = dict(prov, name=os.path.basename(d), form="sep", spec=M.spec_of(cfg),
               weights_sha256=hashlib.sha256(open(os.path.join(d, "weights.pkl"), "rb").read()).hexdigest(), **extra)
    if cfg["net"] == "LIN+N2":
        np.save(os.path.join(d, "W_lin.npy"), np.asarray(params.get("Wl", Wl), np.float64))
        man["W_lin_sha256"] = hashlib.sha256(open(os.path.join(d, "W_lin.npy"), "rb").read()).hexdigest()
        man["offs"] = [list(o) for o in offs]
    JC.wjson(os.path.join(d, "manifest.json"), man)
    return man


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--training", required=True, choices=sorted(M.TRAININGS))
    p.add_argument("--src", action="append", required=True)
    p.add_argument("--cf")
    p.add_argument("--shm")
    p.add_argument("--steps", type=int)
    p.add_argument("--val-every", type=int)
    p.add_argument("--val-max", type=int, default=0)
    p.add_argument("--val-rids")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--profile", type=int, default=0)
    p.add_argument("--bench", type=float, default=0.0)
    p.add_argument("--no-wx", action="store_true", help="F4: do not use the stored W x")
    a = p.parse_args(argv)
    cfg = dict(M.TRAININGS[a.training])
    steps = int(a.steps or cfg["steps"])
    val_every = int(a.val_every or cfg["val_every"])
    name = a.training
    out = os.path.join(a.out, name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "DONE.json")) and not (a.smoke or a.profile or a.bench):
        say("%s: done already" % name)
        return 0
    sources = JD.parse_sources(a.src)
    if cfg["records"] == "first":
        sources = [s for s in sources if s.it == "first"]
    recs = JD.load(sources, cfg["fit"])
    by, tr, va = record_sets(cfg, recs)
    if a.val_rids:
        keep = {r["rid"] for r in JC.read_csv(a.val_rids)}
        va = [r for r in va if r["rid"] in keep]
    if a.val_max:
        va = va[:a.val_max]
    store = JD.open_store(sources, a.shm)
    meta = JD.fit_meta(tr)
    extras = None
    if cfg["scale"] == "rms" and a.cf and os.path.exists(os.path.join(a.cf, "rec_extras.csv")):
        extras = {r["rid"]: np.array([JC.fnum(r["rms%d" % i]) for i in range(5)]) for r in
                  JC.read_csv(os.path.join(a.cf, "rec_extras.csv"))}
    sigN = M.sigma_n(cfg, tr, meta, extras, store, approx=bool(a.smoke or a.profile or a.bench))
    wm = float(np.mean([M.wq_of(r) for r in tr]))
    lin, Wl, sigL, offs = None, np.zeros((5, 190)), np.ones(5), []
    if cfg["net"] == "LIN+N2":
        Wl, sigL, offs, wsha = M.load_w(a.cf, cfg["wkey"])
        lin = dict(key=cfg["wkey"], sha256=wsha, sigma_L=sigL.tolist(), dir=os.path.abspath(a.cf), frozen=cfg["w_frozen"])
    for s_ in (signal.SIGTERM, getattr(signal, "SIGUSR1", signal.SIGTERM)):
        signal.signal(s_, _on_term)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    Bt = M.Batcher(cfg, store, meta, sigN, sigL, wm, use_wx=not a.no_wx)
    Wl_j = jnp.asarray(Wl, jnp.float32)
    train_w = cfg["net"] == "LIN+N2" and not cfg["w_frozen"]

    def corr(params, bt):
        return M.correction(cfg, params["P"], params["Wl"] if train_w else Wl_j, offs, bt)

    def loss_fn(params, bt):
        res2, ne2 = M.r2_of(bt["e"], corr(params, bt), bt["w"])
        return M.loss_of(cfg, res2, ne2, bt)

    def adam(params, m, v, g, t, lr):
        tm = jax.tree_util.tree_map
        m = tm(lambda a_, b_: M.B1 * a_ + (1 - M.B1) * b_, m, g)
        v = tm(lambda a_, b_: M.B2 * a_ + (1 - M.B2) * b_ * b_, v, g)
        mh = tm(lambda a_: a_ / (1 - M.B1 ** t), m)
        vh = tm(lambda a_: a_ / (1 - M.B2 ** t), v)
        return tm(lambda p_, a_, b_: p_ - lr * a_ / (jnp.sqrt(b_) + M.EPS), params, mh, vh), m, v

    @jax.jit
    def step_fn(params, m, v, t, lr, bt):
        L, g = jax.value_and_grad(loss_fn)(params, bt)
        params, m, v = adam(params, m, v, g, t, lr)
        return params, m, v, L

    @jax.jit
    def r_fn(params, bt):
        c = corr(params, bt)
        res2, ne2 = M.r2_of(bt["e"], c, bt["w"])
        cp = c - jnp.mean(c, axis=(2, 3, 4), keepdims=True)
        resp, _ = M.r2_of(bt["e"], cp, bt["w"])
        return jnp.sqrt(res2 / ne2), jnp.sqrt(resp / ne2)

    def dev(h):
        return {k: jnp.asarray(v_) for k, v_ in h.items()}

    def validate(params, chunk=8):
        rs, rps = [], []
        for i in range(0, len(va), chunk):
            r, rp = r_fn(params, dev(Bt.host(va[i:i + chunk])))
            rs += np.asarray(r, np.float64).tolist()
            rps += np.asarray(rp, np.float64).tolist()
        return rs, rps

    def to_dev(tree):
        return jax.tree_util.tree_map(jnp.asarray, tree)

    sp = os.path.join(out, "state.pkl")
    if os.path.exists(sp) and not (a.profile or a.bench):
        St = pickle.load(open(sp, "rb"))
        if St.get("fmt") != "j4":                      # hn_train's state (L-T4: the copy of j1's T2 / T1 checkpoint)
            St = dict(St, P=dict(P=St["P"]), m=dict(P=St["m"]), v=dict(P=St["v"]), fmt="j4",
                      resumed_from_hn_step=St["step"], wall=0.0, hn_wall=St.get("wall"))
            if St.get("best") is not None:
                St["best"] = dict(St["best"], P=dict(P=St["best"]["P"]))
        params, m, v = to_dev(St["P"]), to_dev(St["m"]), to_dev(St["v"])
        rng = np.random.default_rng()
        rng.bit_generator.state = St["rng"]
        step, best, wall0, log = St["step"], St["best"], St["wall"], St["log"]
        say("%s: resumed at step %d (best %s)" % (name, step, best and best["val_mean_ln_r"]))
    else:
        if cfg["init"] and not (a.smoke or a.profile or a.bench):
            say("%s: no checkpoint of %s was copied: starting at step 0 (TO_LANE_012 A6)" % (name, cfg["init"]))
        St = {}
        P0 = dict(P=M.init_n2(cfg))
        if train_w:
            P0["Wl"] = np.asarray(Wl, np.float32)
        params = to_dev(P0)
        m = jax.tree_util.tree_map(jnp.zeros_like, params)
        v = jax.tree_util.tree_map(jnp.zeros_like, params)
        rng = np.random.default_rng(cfg["seed"])
        step, best, wall0, log = 0, None, 0.0, []
    npar = M.n_params(np_tree(params)["P"]) + (int(np.size(Wl)) if train_w else 0)
    prov = dict(training=name, j4=cfg, n_train=len(tr), n_train_by_case={c: len(g) for c, g in by.items()}, n_val=len(va),
                wm=wm, consts=meta["consts"], extra_inputs=meta["extra_inputs"], sigma_N=sigN.tolist(), lin=lin,
                params_trained=npar, params_n2=M.n_params(np_tree(params)["P"]), lr=[M.LR0, M.LR1],
                schedule="cosine over %d steps" % cfg["cos"], adam=dict(b1=M.B1, b2=M.B2, eps=M.EPS, weight_decay=0.0),
                batch="one record per FIT case (%d)" % len(cfg["fit"]), steps=steps, store=store.kind,
                wx=bool(Bt.use_wx and store.kind == "shm"), resumed_from_hn_step=St.get("resumed_from_hn_step"),
                val="FIT V steps (n % 5 == 0), same record set, band 0.4-1; kept = smallest mean ln r",
                wall_cap="none (TO_LANE_012 A1)", sources=a.src)
    if not (a.profile or a.bench) and not os.path.exists(os.path.join(out, "provenance.json")):
        JC.wjson(os.path.join(out, "provenance.json"), prov)
    say("%s: %s loss %s scale %s records %s train %d val %d wm %.4g sigma_N %s W %s store %s" % (
        name, cfg["net"], cfg["loss"], cfg["scale"], cfg["records"], len(tr), len(va), wm, np.round(sigN, 5).tolist(),
        lin and lin["key"], store.kind))
    cases = list(cfg["fit"])

    def draw():
        return [by[c][int(rng.integers(len(by[c])))] for c in cases]

    def peak():
        try:
            return int(jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0))
        except Exception:  # noqa: BLE001  (CPU backend)
            return None

    # ------------------------------------------------------------------ F1: the parts of one step, one by one
    if a.profile:
        g_fn = jax.jit(jax.value_and_grad(loss_fn))
        a_fn = jax.jit(adam)
        l_fn = jax.jit(lambda W, x: M.lin_apply(W, x, offs)) if cfg["net"] == "LIN+N2" else None
        T = dict(read=0.0, host=0.0, to_device=0.0, stencil=0.0, fwd_bwd=0.0, optimiser=0.0, logging=0.0)
        warm, Ls = 3, []
        for i in range(a.profile + warm):
            if i == warm:
                T = {k: 0.0 for k in T}
                Bt.t = dict(read=0.0, host=0.0)
            h = Bt.host(draw())
            t0 = time.perf_counter()
            bt = dev(h)
            jax.block_until_ready(bt)
            t1 = time.perf_counter()
            if l_fn is not None:
                jax.block_until_ready(l_fn(Wl_j, bt["x"][:, :10]))
            t2 = time.perf_counter()
            L, g = g_fn(params, bt)
            jax.block_until_ready(g)
            t3 = time.perf_counter()
            params, m, v = a_fn(params, m, v, g, jnp.asarray(float(i + 1), jnp.float32),
                                jnp.asarray(lr_at(i, steps), jnp.float32))
            jax.block_until_ready(params)
            t4 = time.perf_counter()
            Ls.append(float(L))
            if i % 5 == 0:
                say("%s: profile step %d loss %.5f" % (name, i, Ls[-1]))
            t5 = time.perf_counter()
            for k, x in (("to_device", t1 - t0), ("stencil", t2 - t1), ("fwd_bwd", t3 - t2), ("optimiser", t4 - t3),
                         ("logging", t5 - t4)):
                T[k] += x
        T["read"], T["host"] = Bt.t["read"], Bt.t["host"]
        n = float(a.profile)
        per = {k: x / n for k, x in T.items()}
        tot = sum(x for k, x in per.items() if k != "stencil")
        res = dict(training=name, net=cfg["net"], steps=a.profile, store=store.kind, wx="wx" in h,
                   seconds_per_step=per, total_s_per_step=tot, shares={k: x / tot for k, x in per.items()},
                   note="stencil = the linear branch W x timed alone (forward); it is ALSO inside fwd_bwd unless the "
                        "stored W x is used, so it is not added to the total; host = standardise + concatenate + scale "
                        "on the host; read = records from the store", peak_device_bytes=peak(), device=str(jax.devices()[0]))
        JC.wjson(os.path.join(out, "f1.json"), res)
        say("%s: F1 %s" % (name, {k: round(x, 4) for k, x in per.items()}))
        return 0
    if a.smoke or (step == 0 and best is None and not a.bench):
        r0, rp0 = validate(params)
        init = dict(val_mean_ln_r=float(np.mean(np.log(r0))) if r0 else None, val_median_r=float(np.median(r0)) if r0 else
                    None, n=len(r0), rids=[r["rid"] for r in va], r=r0, r_proj=rp0)
        JC.wjson(os.path.join(out, "init_val.json"), init)
        say("%s: init val mean ln r %s median r %s" % (name, init["val_mean_ln_r"], init["val_median_r"]))
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(1)

    def save_state(rng_state):
        St_ = dict(fmt="j4", P=np_tree(params), m=np_tree(m), v=np_tree(v), rng=rng_state, step=step, best=best,
                   wall=wall0 + time.time() - t_seg, log=log, resumed_from_hn_step=St.get("resumed_from_hn_step"))
        tmp = sp + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(St_, fh)
        os.replace(tmp, sp)

    t_seg = time.time()
    rng_next = rng.bit_generator.state                  # the state from which the PENDING batch was drawn
    fut = ex.submit(Bt.host, draw())
    Ls, all_L, t_b0, n_b0 = [], [], None, 0
    while step < steps:
        if STOP["flag"]:
            fut.result()
            save_state(rng_next)
            say("%s: signal: checkpoint at step %d written, exit" % (name, step))
            ex.shutdown(wait=False)
            return 0
        bt = dev(fut.result())
        rng_next = rng.bit_generator.state
        fut = ex.submit(Bt.host, draw())
        step += 1
        params, m, v, L = step_fn(params, m, v, jnp.asarray(float(step), jnp.float32),
                                   jnp.asarray(lr_at(step - 1, cfg["cos"]), jnp.float32), bt)
        Ls.append(float(L))
        all_L.append(Ls[-1])
        if not math.isfinite(Ls[-1]):
            raise SystemExit("j4_train: %s non-finite loss at step %d: STOP" % (name, step))
        if a.bench:
            if n_b0 == 0 and len(all_L) == 3:
                t_b0, n_b0 = time.time(), len(all_L)
            if t_b0 is not None and time.time() - t_b0 >= a.bench:
                dt = time.time() - t_b0
                JC.wjson(os.path.join(out, "bench.json"), dict(training=name, steps=len(all_L) - n_b0, seconds=dt,
                         steps_per_s=(len(all_L) - n_b0) / dt, peak_device_bytes=peak(), store=store.kind))
                ex.shutdown(wait=False)
                return 0
            continue
        if step in cfg["ckpts"] and not a.smoke:
            save_net(os.path.join(a.out, "nets", "%s@%d" % (name, step)), cfg, prov, np_tree(params), Wl, offs,
                     dict(step=step, kind="checkpoint at a fixed step"))
        if step % val_every == 0 or step == steps:
            rs, rps = validate(params)
            ml = float(np.mean(np.log(rs)))
            row = dict(training=name, seed=cfg["seed"], step=step, lr=lr_at(step - 1, cfg["cos"]),
                       train_loss_mean=float(np.mean(Ls)), val_n=len(rs), val_mean_ln_r=ml,
                       val_median_r=float(np.median(rs)), val_median_r_proj=float(np.median(rps)),
                       wall_s=wall0 + time.time() - t_seg)
            Ls = []
            if best is None or ml < best["val_mean_ln_r"]:
                best = dict(step=step, val_mean_ln_r=ml, val_median_r=row["val_median_r"], P=np_tree(params))
            row["best_step"] = best["step"]
            log.append(row)
            say("%s: step %d lr %.3g train %.4g val mean ln r %.4f median r %.4f (best step %d)" % (
                name, step, row["lr"], row["train_loss_mean"], ml, row["val_median_r"], best["step"]))
            if not a.smoke:
                save_state(rng_next)
                H.write_csv(os.path.join(out, "train_log.csv"), log)
                pp = os.path.join(out, "params_step%d.pkl" % step)       # TO_LANE_013 ruling 1: kept at EVERY validation
                if not os.path.exists(pp):                              # step, a new file, never overwritten
                    with open(pp + ".tmp", "wb") as fh:
                        pickle.dump(dict(step=step, params=np_tree(params), val_mean_ln_r=ml,
                                         val_median_r=row["val_median_r"], training=name), fh)
                    os.replace(pp + ".tmp", pp)
    ex.shutdown(wait=False)
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except ImportError:
        rss = 0
    if a.smoke:
        JC.wjson(os.path.join(out, "smoke.json"), dict(steps=step, losses=all_L, peak_device_bytes=peak(),
                                                       max_rss_bytes=rss, last=log[-1] if log else None, store=store.kind,
                                                       wx=Bt.use_wx and store.kind == "shm", shm_miss=getattr(store, "miss", 0)))
        say("%s: smoke done, peak device %.2f GB, host rss %.2f GB" % (name, (peak() or 0) / 1e9, rss / 1e9))
        return 0
    if best is None:
        raise SystemExit("j4_train: %s no validation was run" % name)
    wall = wall0 + time.time() - t_seg
    extra = dict(best_step=best["step"], best_val_mean_ln_r=best["val_mean_ln_r"], best_val_median_r=best["val_median_r"],
                 steps_done=step, wall_s=wall, peak_device_bytes=peak(), max_rss_bytes=rss, step=best["step"],
                 kind="kept network (smallest validation mean ln r)")
    nd_ = os.path.join(a.out, "nets", name)
    man = save_net(nd_, cfg, prov, best["P"], Wl, offs, extra)
    JC.wjson(os.path.join(out, "DONE.json"), dict(net=nd_, weights_sha256=man["weights_sha256"], best_step=best["step"],
                                                  best_val_mean_ln_r=best["val_mean_ln_r"], steps=step, wall_s=wall))
    say("%s: done, %d steps, best step %d val mean ln r %.4f -> %s" % (name, step, best["step"], best["val_mean_ln_r"], nd_))
    return 0


if __name__ == "__main__":
    sys.exit(main())
