"""v2_train.py -- STAGE C driver of the HERMES 3-D training v2: one ROUND of training FROM SCRATCH (v1 10) on every record
collected so far, with the v2 losses on the unrolled locked loop (v2_unroll, K passes), arm switches from eq_arms.
SYNCHRONOUS DATA PARALLEL over P worker processes on ONE GPU (parallel-runs-one-gpu standard): one worker per case (its
own live scheme -- the case's problem, L, solves -- from a 1-step lock6 march, built once), each update = one sample per
worker, gradients averaged by the leader (worker 0), Adam on the leader, parameters broadcast through files.
    prep    (CPU) the plan: records of rounds <= r (index CSVs), FIT / SELECT per worker, the normalisation fitted on FIT
            (v2_net.norm_meta: 4 constants, sigma, extra inputs; wm = FIT mean w_q), the seed
    worker  --wid w: build the case scheme, calibrate (SELECT, init net: each term's mean -> weight 1 / mean, rulings v2 3),
            train for --epochs; leader: Adam, NaN guard (a non-finite gradient from any worker -> the update is SKIPPED,
            the last clean state kept, counted), checkpoint every epoch (v2_net.save + the v2 gate block), state every
            update (requeue resumes at the last completed update)
    dry     the plan printed, nothing run
Files: <out>/plan.json, weights.json, sync/ (g_<t>_<w>.npz, p_<t>.npz), state.npz, log.csv, ckpt/ep<NNN>/ (net dirs),
       val_ep<NNN>_<w>.json, nonfinite.json.  Exit: 0 done; 3 a worker timed out waiting; 4 calibration failed."""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
BN = os.path.join(S5, "nn2_inloop1", "benign_v1")
for _d in (os.path.join(S5, "nn2_inloop1", "code"), os.path.join(S5, "nn2_netonoff", "code"), BN, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import numpy as np  # noqa: E402
import v2_unroll as U  # noqa: E402  (sys.path: this tree first)

HIST = ("u", "um", "uq", "f", "fm", "fq", "Jf")
R_HIST = HIST
WAIT_S = 3600.0
WEIGHT_CAP = 1.0e12          # main 22 Nov: L_noharm's init mean ~4e-11 (absolute units, smoke 30118759) -> 1/mean ~2e10


def say(m):
    print("[v2_train %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    t = p + ".tmp%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def savez_atomic(p, **a):
    t = p + ".tmp%d.npz" % os.getpid()
    np.savez(t, **a)
    os.replace(t, p)


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------------------------------------ records
def records(datas):
    """[(data_dir, row)] of every record index under the given data dirs"""
    out = []
    for d in datas:
        for r in read_csv(os.path.join(d, "record_index.csv")):
            out.append((d, r))
    return out


def wq_of(r):
    q = float(r["q_phi"]) if r.get("q_phi") not in (None, "", "None") else 1.0
    return min(1.0, max(q, 1e-2))


def fit_norm(recs):
    """the FIT normalisation (v1 13) from the FIT records: raw constants ch19..22, extra (k, 0, log2), sigma = rms of the
    q-free target (u* - u_k - d_tight) / max|d_tight| per field; wm = mean w_q"""
    import v2_net as VN
    raw4, ex3, ss, n, wqs = [], [], np.zeros(5), 0, []
    for d, r in recs:
        if r["split"] != "FIT":
            continue
        raw4.append([float(r["ch%d" % c]) for c in (19, 20, 21, 22)])
        ex3.append([float(r["ch23"]), float(r["ch24"]), float(r["ch25"])])
        wqs.append(wq_of(r))
        z = np.load(os.path.join(d, r["rec_file"]))
        s = np.load(os.path.join(d, r["step_file"]))
        dt_ = z["d_tight"]
        sd = np.maximum(np.max(np.abs(dt_), axis=(1, 2, 3)), 1e-300)
        t = (s["ustar"] - z["u"] - dt_) / sd[:, None, None, None]
        ss += np.sum(t.reshape(5, -1) ** 2, axis=1)
        n += int(np.prod(t.shape[1:]))
    if not raw4:
        raise SystemExit("v2_train: no FIT records")
    meta = VN.norm_meta(np.array(raw4), np.sqrt(ss / n), np.array(ex3))
    return meta, float(np.mean(wqs)), len(raw4)


def prep(a):
    recs = records(a.data)
    cases = sorted({r["case"] for _, r in recs})
    if len(cases) > int(a.nw):
        raise SystemExit("v2_train: %d cases > %d workers (one case per worker)" % (len(cases), a.nw))
    meta, wm, nfit = fit_norm(recs)
    plan = dict(round=a.round, arm=a.arm, K=a.K, seed=a.seed, lr=a.lr, epochs=a.epochs, nw=len(cases), cases=cases,
                data=a.data, meta=meta, wm=wm, n_fit=nfit, cal_per_worker=a.cal, val_per_worker=a.val,
                band=dict(k0=int(a.band.split(":")[0]), lam=float(a.band.split(":")[1])),
                workers=[dict(wid=i, case=c,
                              fit=[(d, r["rid"]) for d, r in recs if r["case"] == c and r["split"] == "FIT"],
                              select=[(d, r["rid"]) for d, r in recs if r["case"] == c and r["split"] == "SELECT"])
                         for i, c in enumerate(cases)])
    import eq_arms as EA
    if EA.ARMS[a.arm].get("k_reweight"):                # arm C: passes k >= 3 carry half the FIT weight (eq_arms)
        fr = [(d, r) for d, r in recs if r["split"] == "FIT"]
        w = EA.pass_weights([int(r["k"]) for _, r in fr])
        plan["record_weight"] = {"%s|%s" % (d, r["rid"]): float(x) for (d, r), x in zip(fr, w)}
    os.makedirs(a.out, exist_ok=True)
    wjson(os.path.join(a.out, "plan.json"), plan)
    say("plan: %d workers %s, %d FIT records, wm %.4g" % (len(cases), cases, nfit, wm))
    return plan


# ------------------------------------------------------------------------------------------------ one worker
# every module the lock6 run can import that asserts `"jax" not in sys.modules` (the static import closure of the lock run,
# test_v2_jax_order (d) keeps this list complete).  Job 30271409: nnj (imported LAZILY by ljc.wire / sfc.patch inside the
# run) was missing, so every in-loop L1 task died on its assert after the net had loaded jax.
PRE_JAX = ("s5_run", "e31ctx", "nnj")


def pre_jax_solver():
    """import, BEFORE jax, every module of the lock6 run that asserts jax is not yet imported (PRE_JAX), the way the run
    itself does: hl_driver.code_paths, then ltj (-> sfc -> ... -> c3d -> s5_run -> e31ctx, XLA flags), then nnj (ljc.wire
    imports it 'FIRST (no jax before it)').  Then jax may be imported (in-loop generation loads the net before the twin
    run).  No-op when all are loaded; refuses if jax came first (jobs 30227300 / 30271409)"""
    if all(m in sys.modules for m in PRE_JAX):
        return
    if "jax" in sys.modules:
        raise RuntimeError("pre_jax_solver: jax already imported before %s (jobs 30227300 / 30271409)"
                           % [m for m in PRE_JAX if m not in sys.modules])
    import bn_lock_run  # noqa: F401                    # the run's own sys.path setup (this tree's integrators, hermlocked)
    import hl_driver as D
    D.code_paths()
    import ltj  # noqa: F401
    d = os.path.join(S5, "nn12_job", "code")
    if d not in sys.path:
        sys.path.insert(1, d)
    import nnj  # noqa: F401
    miss = [m for m in PRE_JAX if m not in sys.modules]
    if miss:
        raise RuntimeError("pre_jax_solver: %s still not imported" % miss)


def case_scheme(cfg, case, root):
    """a live lock6 scheme of the case (1-step march through bn_lock_run, unchanged) -> sch.  Call it BEFORE any jax
    import in the process (s5_run asserts jax is not yet imported; job 30227300 C0 workers and B_fdspot died on it)"""
    if "jax" in sys.modules:
        raise RuntimeError("v2_train.case_scheme: jax already imported in this process; build the scheme before jax "
                           "(s5_run's import-order assert, job 30227300)")
    import bn_aprime as BA
    BA.clean_parent_env()
    os.environ.update(BA.case_env(cfg, case))
    import nof_core as K
    import bn_herm as BH
    import bn_lock_run as BL
    import v2_stageb as SB                               # a fresh folder per build (requeue: hl_driver never overwrites)
    ns = argparse.Namespace(case=case, N=int(cfg["selection"]["ladder"][0]), out_root=SB.twin_root(root), max_steps=1)
    BL.run(ns, cfg)
    if BH.BOX["sch"] is None:
        raise SystemExit("v2_train: no scheme built for %s" % case)
    return BH.BOX["sch"]


def load_sample(d, r, wm):
    import jax.numpy as jnp
    s = np.load(os.path.join(d, r["step_file"]))
    z = np.load(os.path.join(d, r["rec_file"]))
    S = {k: jnp.asarray(s["S_" + k]) for k in HIST}
    S["t"] = float(s["S_t"])
    er = float(s["e_ref"])
    return U.Sample(S, float(s["h"]), float(s["dt"]), jnp.asarray(s["ustar"]), None if not math.isfinite(er) else er,
                    float(s["nu"]), k0=int(r["k"]), u0=jnp.asarray(z["u"]),
                    d_prev=jnp.asarray(z["d_prev"]) if "d_prev" in z.files else None,
                    D_prev=jnp.asarray(z["D_prev"]) if "D_prev" in z.files else None,
                    prev_net=str(r.get("net_prev")) in ("1", "True"), cls=r["twin_class"], wm=wm, rid=r["rid"])


def flat(tree):
    import jax
    return np.concatenate([np.ravel(np.asarray(x, np.float64)) for x in jax.tree_util.tree_leaves(tree)])


def unflat(v, like):
    import jax
    import jax.numpy as jnp
    leaves, td = jax.tree_util.tree_flatten(like)
    out, i = [], 0
    for x in leaves:
        n = int(np.prod(np.shape(x)))
        out.append(jnp.asarray(v[i:i + n].reshape(np.shape(x)), dtype=jnp.asarray(x).dtype))
        i += n
    return jax.tree_util.tree_unflatten(td, out)


STOP = [None]


def wait_for(p, timeout=WAIT_S):
    t0 = time.time()
    while not os.path.exists(p):
        if STOP[0] and os.path.exists(STOP[0]):
            raise SystemExit("v2_train: STOP file %s (the leader stopped the round)" % STOP[0])
        if time.time() - t0 > timeout:
            raise TimeoutError(p)
        time.sleep(0.2)


def sample_order(n, seed, wid, ep):
    return np.random.default_rng([int(seed), int(wid), int(ep)]).permutation(n)


def worker(a, cfg):
    plan = json.load(open(os.path.join(a.out, "plan.json")))
    W = plan["workers"][a.wid]
    sch = None
    if os.environ.get("V2_TOY") != "1":                  # job 30227300: the lock6 case build imports s5_run, which
        sch = case_scheme(cfg, W["case"], os.path.join(a.out, "casebuild", "w%d" % a.wid))   # asserts NO jax yet:
    import jax                                           # build the scheme FIRST, then import jax (gen's order)
    import v2_net as VN
    import v2_ops3d as O
    sync = os.path.join(a.out, "sync")
    os.makedirs(sync, exist_ok=True)
    STOP[0] = os.path.join(a.out, "STOP.json")
    os.makedirs(os.path.join(a.out, "ckpt"), exist_ok=True)
    nw = int(plan["nw"])
    leader = a.wid == 0
    if os.environ.get("V2_TOY") == "1":                  # laptop test only: the JAX toy's ops (v2_toy), no case build
        import v2_toy as VT
        ops = VT.ops_of(VT.make(adv=20.0))
    else:
        ops = O.Ops3D(sch)
    C = U.scheme_constants()
    idx = {}
    for d in plan["data"]:
        for r in read_csv(os.path.join(d, "record_index.csv")):
            idx[(d, r["rid"])] = r
    fit = [(d, idx[(d, rid)]) for d, rid in W["fit"]]
    sel = [(d, idx[(d, rid)]) for d, rid in W["select"]]
    import eq_arms as EA
    cfgL = dict(band=plan["band"], loss_rho=bool(EA.ARMS[plan["arm"]].get("loss_rho")))
    TERMS = U.LOSS_TERMS + (("L_rho",) if cfgL["loss_rho"] else ())
    P0, sp = VN.fresh(plan["seed"])
    net = VN.make(P0, sp, plan["meta"], U.head_init(plan["seed"]))
    like = (net.params, net.head)
    # ---- resume / init
    st_p = os.path.join(a.out, "state.npz")
    if leader and not os.path.exists(os.path.join(sync, "p_0.npz")):
        savez_atomic(os.path.join(sync, "p_0.npz"), v=flat(like))
    # ---- calibration (SELECT, init net)
    wpath = os.path.join(a.out, "weights.json")
    if not os.path.exists(wpath):
        tot, cnt = {t: 0.0 for t in TERMS}, {t: 0 for t in TERMS}
        for d, r in sel[:int(plan["cal_per_worker"])]:
            smp = load_sample(d, r, plan["wm"])
            tape, _ = U.forward(net, smp, ops, cfgL, arm=plan["arm"], K=plan["K"], C=C)
            U.mark_reject_star(smp, tape)
            for t, v in U.terms_value(net, smp, ops, cfgL, tape).items():
                if math.isfinite(v):
                    tot[t] += v
                    cnt[t] += 1
        wjson(os.path.join(sync, "cal_%d.json" % a.wid), dict(tot=tot, cnt=cnt))
        if leader:
            for w in range(nw):
                wait_for(os.path.join(sync, "cal_%d.json" % w))
            T, N = {t: 0.0 for t in TERMS}, {t: 0 for t in TERMS}
            for w in range(nw):
                c = json.load(open(os.path.join(sync, "cal_%d.json" % w)))
                for t in TERMS:
                    T[t] += c["tot"][t]
                    N[t] += c["cnt"][t]
            mean = {t: (T[t] / N[t] if N[t] else 0.0) for t in TERMS}
            wts = {t: (min(1.0 / mean[t], WEIGHT_CAP) if mean[t] > 0 else 1.0) for t in U.LOSS_TERMS}
            if "L_rho" in TERMS:                         # arm B: w L_rho ~ L_E at init, in the weighted units (eq_arms)
                wts["L_rho"] = wts["L_E"] * EA.calibrate(mean["L_E"], mean["L_rho"])
            wjson(wpath, dict(weights=wts, mean_at_init=mean, samples=N,
                              rule="each term's SELECT mean at the initial net -> weight 1/mean (rulings v2 3); a term "
                                   "that is 0 on SELECT at init keeps weight 1 (flagged)",
                              zero_terms=[t for t in U.LOSS_TERMS if not mean[t] > 0], arm=plan["arm"],
                              capped_terms=[t for t in U.LOSS_TERMS if mean[t] > 0 and 1.0 / mean[t] > WEIGHT_CAP],
                              weight_cap=WEIGHT_CAP,
                              cap_rule="a term whose SELECT mean at init is > 0 gets 1/mean, capped at WEIGHT_CAP (main, "
                                       "22 Nov: a ~0 term must not be blown up); a term that is exactly 0 keeps 1"))
        wait_for(wpath)
    weights = json.load(open(wpath))["weights"]
    if EA.ARMS[plan["arm"]].get("noharm_mu_factor", 1.0) != 1.0:
        weights["L_noharm"] *= float(EA.ARMS[plan["arm"]]["noharm_mu_factor"])
    # ---- the loop
    n_ep = max(len(w["fit"]) for w in plan["workers"])
    T_tot = n_ep * int(plan["epochs"])
    have = [int(os.path.basename(f)[2:-4]) for f in glob.glob(os.path.join(sync, "p_*.npz"))
            if os.path.basename(f)[2:-4].isdigit()]
    t0 = int(np.load(st_p)["t"]) if (leader and os.path.exists(st_p)) else (max(have) if have else 0)
    m = v = None
    if leader:
        if os.path.exists(st_p):
            z = np.load(st_p)
            m, v = z["m"], z["v"]
        else:
            n = flat(like).size
            m, v = np.zeros(n), np.zeros(n)
    b1, b2, eps, lr = 0.9, 0.999, 1e-8, float(plan["lr"])
    logp = os.path.join(a.out, "log.csv")
    for t in range(t0, T_tot):
        wait_for(os.path.join(sync, "p_%d.npz" % t))
        pv = np.load(os.path.join(sync, "p_%d.npz" % t))["v"]
        net.params, net.head = unflat(pv, like)
        ep = t // n_ep
        g = np.zeros_like(pv)
        info = dict(n=0, terms={}, nonfinite=False, rid=None, wall=None)
        if W["fit"]:
            order = sample_order(len(fit), plan["seed"], a.wid, ep)
            d, r = fit[int(order[t % len(fit)])]
            t1 = time.time()
            try:
                smp = load_sample(d, r, plan["wm"])
                tape, summ = U.forward(net, smp, ops, cfgL, arm=plan["arm"], K=plan["K"], C=C)
                U.mark_reject_star(smp, tape)
                rw = float((plan.get("record_weight") or {}).get("%s|%s" % (d, r["rid"]), 1.0))
                gP, gH, terms, hl = U.backward(net, smp, ops, cfgL, tape, {x: y * rw for x, y in weights.items()}, C=C)
                if gH is None:
                    gH = jax.tree_util.tree_map(lambda x: x * 0.0, net.head)
                g = flat((gP, gH))
                info.update(n=1, terms=dict(terms, L_head=hl), rid=r["rid"], passes=summ["n"],
                            net_passes=summ["net_passes"], peak_bytes=U.device_peak_bytes(),
                            card=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
            except Exception as ex:                      # noqa: BLE001  recorded; the update skips this worker
                info.update(error="%s: %s" % (type(ex).__name__, str(ex)[:300]), rid=r["rid"])
                g = np.zeros_like(pv)
            if not np.all(np.isfinite(g)):
                info.update(nonfinite=True, n=0)
                g = np.zeros_like(pv)
            info["wall"] = time.time() - t1
        savez_atomic(os.path.join(sync, "g_%d_%d.npz" % (t, a.wid)), g=g, info=json.dumps(info, default=str))
        if leader:
            G, n_ok, infos = np.zeros_like(pv), 0, []
            for w in range(nw):
                f = os.path.join(sync, "g_%d_%d.npz" % (t, w))
                wait_for(f)
                z = np.load(f)
                inf = json.loads(str(z["info"]))
                infos.append(inf)
                if inf.get("n"):
                    G += z["g"]
                    n_ok += 1
            if t == t0 and t == 0:                       # the round's memory smoke: every worker on ONE card
                pk = [i.get("peak_bytes") or 0 for i in infos]
                lim = float(cfg["job"]["card_frac"]) * float(cfg["job"]["card_gb"]) * 1024.0 ** 3
                per = {}
                for i, x in zip(infos, pk):
                    per[str(i.get("card", "0"))] = per.get(str(i.get("card", "0")), 0) + x
                mem = dict(peaks_gb=[x / 1024.0 ** 3 for x in pk], per_card_gb={k: v / 1024.0 ** 3 for k, v in per.items()},
                           limit_gb=lim / 1024.0 ** 3, K=plan["K"], workers=nw, ok=all(v <= lim for v in per.values()))
                wjson(os.path.join(a.out, "memory_first_update.json"), mem)
                if not mem["ok"]:
                    wjson(STOP[0], dict(why="memory: sum of worker peaks over card_frac x card", **mem))
                    raise SystemExit(6)
            skipped = n_ok == 0 or not np.all(np.isfinite(G))
            if not skipped:
                G /= n_ok
                m = b1 * m + (1 - b1) * G
                v = b2 * v + (1 - b2) * G * G
                mh = m / (1 - b1 ** (t + 1))
                vh = v / (1 - b2 ** (t + 1))
                pn = pv - lr * mh / (np.sqrt(vh) + eps)
            else:
                pn = pv
            savez_atomic(os.path.join(sync, "p_%d.npz" % (t + 1)), v=pn)
            savez_atomic(st_p, t=t + 1, m=m, v=v)
            nf = [i for i in infos if i.get("nonfinite") or i.get("error")]
            if nf:
                p = os.path.join(a.out, "nonfinite.json")
                old = json.load(open(p)) if os.path.exists(p) else []
                wjson(p, old + [dict(t=t, workers=nf, skipped=skipped)])
            row = dict(t=t, ep=ep, n_ok=n_ok, skipped=int(skipped),
                       **{k: np.mean([i["terms"].get(k, 0.0) for i in infos if i.get("n")]) if n_ok else ""
                          for k in list(U.LOSS_TERMS) + ["L_head"]},
                       wall_max=max([i["wall"] or 0 for i in infos]))
            new = not os.path.exists(logp)
            with open(logp, "a", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(row))
                if new:
                    wr.writeheader()
                wr.writerow(row)
            for old in glob.glob(os.path.join(sync, "g_%d_*.npz" % (t - 2))) + \
                    glob.glob(os.path.join(sync, "p_%d.npz" % (t - 2))):
                os.remove(old)                           # sync scratch only (two updates back): no data
            if (t + 1) % n_ep == 0:
                net.params, net.head = unflat(pn, like)
                VN.save(os.path.join(a.out, "ckpt", "ep%03d" % (ep + 1)), net,
                        dict(v2_train=dict(round=plan["round"], arm=plan["arm"], epoch=ep + 1, update=t + 1,
                                           weights=weights, K=plan["K"], wm=plan["wm"], seed=plan["seed"])))
        if (t + 1) % n_ep == 0 and sel:                  # validation on this worker's SELECT records (forward only)
            wait_for(os.path.join(sync, "p_%d.npz" % (t + 1)))
            net.params, net.head = unflat(np.load(os.path.join(sync, "p_%d.npz" % (t + 1)))["v"], like)
            tot = {x: 0.0 for x in TERMS}
            rho_rows = []
            for d, r in sel[:int(plan["val_per_worker"])]:
                smp = load_sample(d, r, plan["wm"])
                tape, _ = U.forward(net, smp, ops, cfgL, arm=plan["arm"], K=plan["K"], C=C)
                U.mark_reject_star(smp, tape)
                for x, y in U.terms_value(net, smp, ops, cfgL, tape).items():
                    tot[x] += y
                for e in tape:                           # per net pass: rho = |e - c|_S / |e|_S (arms' kill rules)
                    if e.get("net_on") and e.get("c") is not None:
                        ee = smp.ustar - e["u"] - e["d"]
                        ne = float(U.wnorm(ee, ops.w))
                        if ne > 0:
                            rho_rows.append(dict(rid=r["rid"], k=e["k"], q_gate=e["qg"],
                                                 rho=float(U.wnorm(ee - e["c"], ops.w)) / ne, head=e.get("head")))
            with open(os.path.join(a.out, "val_rho_ep%03d_%d.csv" % (ep + 1, a.wid)), "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=["rid", "k", "q_gate", "rho", "head"])
                wr.writeheader()
                wr.writerows(rho_rows)
            wjson(os.path.join(a.out, "val_ep%03d_%d.json" % (ep + 1, a.wid)), dict(
                n=min(len(sel), int(plan["val_per_worker"])), sums=tot,
                weighted=sum(weights[x] * tot[x] for x in tot)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "worker", "dry"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--arm", default="A")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--nw", type=int, default=9)
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--cal", type=int, default=16)
    ap.add_argument("--val", type=int, default=16)
    ap.add_argument("--band", default="8:64")
    a = ap.parse_args(argv)
    import hashlib
    raw = open(a.config, "rb").read()
    cfg = json.loads(raw.decode())
    cfg["_sha256"] = hashlib.sha256(raw).hexdigest()
    cfg["_path"] = a.config
    if a.cmd == "prep":
        prep(a)
        return 0
    if a.cmd == "dry":
        p = json.load(open(os.path.join(a.out, "plan.json")))
        for w in p["workers"]:
            print(w["wid"], w["case"], "FIT", len(w["fit"]), "SELECT", len(w["select"]))
        print("updates per epoch", max(len(w["fit"]) for w in p["workers"]), "epochs", p["epochs"])
        return 0
    try:
        return worker(a, cfg)
    except TimeoutError as ex:
        say("timed out waiting for %s" % ex)
        return 3


if __name__ == "__main__":
    sys.exit(main())
