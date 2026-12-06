"""b1_train.py -- N2 trained OUT OF THE LOOP on d = 1, 2, 3 together (order TO_LANE_BIG_TRAINING_STAGE1_20261203, section 8;
deliverable D4) and the per-record offline evaluation the tables read (section 9).  New file; numpy at import, jax inside.

  python b1_train.py manifest --run RUN --idx3 armA=<armA index csv> --idx3 d1=<D1 index csv>
                              [--idx d=1:<1-D record_index.csv>:<roles.json>] [--idx d=2:<...>:<roles.json>]
         -> RUN/b1_manifest.csv: every record of every d (role train / select / eval, split fit / V / select / eval,
            source, files, index sha256); roles.json maps case -> "train" | "select" | "eval" for d = 1, 2
  python b1_train.py all --run RUN --root armA=<data> --root d1=<data> [--root own1=<data>] [--root own2=<data>]
                         --r1 R-1_nn.npz --al1 A-L1.npz [--workers n] [--smoke]
         phases (each stamps RUN/done/<phase>.json, resumable): load (the training records in host RAM), sweep (short LR
         sweep, LS seed 0), train (arms x seeds; per-d-alone LS), eval (every model + R-1 + A-L1 + zero on every
         non-training record, full field), then b1_tables.py writes the tables.

WHAT IS FIXED BY THE ORDER (unchanged from NN-OOL / A-L1):
  inputs   per field: d_k / s_f, d_(k-1) / s_f, s_f = max_i |(d_k)_f| (b1_rec.xy); target T = e / s_f, e = u* - u_k - d_k
  loss     L_log, delta 0.02: mean over records of 1/2 ln(r^2 + delta^2), r^2 = |e - c|_S^2 / |e|_S^2 on the FULL FIELD
           (section 8.1: full fields, no point sampling); c = s * (base + N2) WITHOUT P_0 (as NN-OOL's loss and r);
           the deployed c = P_0(...) is evaluated beside it (r_P0)
  arms     LS = R-1 frozen + N2 (L_log); LE = R-1 frozen + N2 with L_E (paper eq 5.5): per record (omega_r / omega_bar)
           |e - c|_S^2 / |d_k|_S^2, omega_r = min(1, max(q_r, 1e-2)), omega_bar = mean over the training records (computed
           once, frozen; q_r = the record's q_Phi); LP = N2 alone (L_log).  No band term.
  N2       b1_n2 (281 parameters, float32 weights as NN-OOL), last layer zero at the start (LS / LE start exactly at R-1)
  optimiser Adam (0.9, 0.999, 1e-8), cosine LR0 -> LR0 / 100, 20,000 steps, ONE record per training case per step
CHOICES MADE HERE (the order leaves them open; all are reported in RUN/done/*.json and the tables):
  R-1 at d = 1, 2: R-1 is a 5-field 3-D map (70 -> 5); it does not exist at d = 1, 2.  Base = 0 there by default (so LS / LE
           = N2 alone at d = 1, 2); --base-low-d is the switch a ruling would flip.
  pooling  the step loss = the mean over d of the per-d mean over its records (each d weighs 1/3; --d-weight records = the
           plain mean over records instead); every loss is ALSO logged per d.
  split    train = role train, steps n % 5 != 0 (section 7's fit / V rule); the V steps of training cases are evaluated only;
           selection = the validation cases of 5.2 (never trained on).
  kept     per training: the last step (as NN-OOL).  Per arm: the best seed by the SELECTION score = mean over d of the median
           full-field r over that d's selection records (section 8.2 "best seed on the selection set").
  sweep    LR0 in (6e-4, 2e-3, 6e-3) for LS seed 0, 5,000 steps each; the main runs use the LR0 with the best selection
           score (2e-3 = NN-OOL's when tied within 1 %).
  table D  "per-d network trained alone": the LS arm on one d's training records only, seeds 0-2, same steps."""
import argparse
import hashlib
import json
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
import b1_n2 as N  # noqa: E402
import b1_rec as B  # noqa: E402
import b1_n2c as C  # noqa: E402  (stage 1c: the field-coupled N2 and the widened control)

CUR = {"arch": "n2"}           # the architecture of the model being trained / evaluated ('n2' = b1_n2, stages 1 and 1b)
ARCH_OF = {}                   # eval: model name -> arch (from its params_final.pkl)

DELTA = 0.02
SEEDS = (0, 1, 2)
STEPS = 20000
LR0, LR_DIV = 2.0e-3, 100.0
SWEEP_LR = (6.0e-4, 2.0e-3, 6.0e-3)
SWEEP_STEPS = 5000
B1, B2, EPS = 0.9, 0.999, 1e-8
CKPT_EVERY, LOG_EVERY, VAL_EVERY, VAL_PER_D = 1000, 100, 1000, 16
ARMS = (("LS", True, "log"), ("LE", True, "E"), ("LP", False, "log"))
SMOKE = dict(steps=12, sweep_steps=6, val_every=6, ckpt_every=6, log_every=2, val_per_d=2, seeds=(0,), sweep_lr=(2.0e-3,),
             sweep_lr_1b=(6.0e-3, 1.0e-2))
# ---- stage 1b (Sanaa 4 Dec ~12:20, FROM_LANE_108): the SAME target in every d -> N2 alone everywhere (no R-1 base).
# --plan 1b: PRIMARY = the shared network on d = 1, 2, 3 together, two losses; CONTROLS = the same arm on each single d.
# LR sweep per loss on the shared arm.  --plan 1 (default) is stage 1 unchanged.
ARMS_1B = (("LPlog", False, "log"), ("LPE", False, "E"))
SWEEP_LR_1B = (6.0e-3, 1.0e-2, 2.0e-2, 4.0e-2)
# ---- stage 1c (Sanaa 6 Dec): ONE change against stage 1b's shared LPlog = field coupling (b1_n2c 'n2c', 545 parameters);
# the one bundled control = the uncoupled N2 widened to 2 -> 12 -> 12 -> 1 ('n2w12', 565 parameters).  Both: N2 alone (no
# base), L_log delta 0.02, shared on d = 1, 2, 3, LR 2e-2 (stage 1b's chosen), 3 seeds.  LR check 1e-2 / 2e-2 / 4e-2 on the
# coupled arm (seed 0, sweep length): recorded only, the order fixes 2e-2.
ARMS_1C = (("LPC", "n2c"), ("LPW", "n2w12"))
LR_1C = 2.0e-2
LR_CHECK_1C = (1.0e-2, 2.0e-2, 4.0e-2)
BANDS = (("0.4-0.6", 0.4, 0.6), ("0.6-1", 0.6, 1.0), ("1-2.5", 1.0, 2.5))
STOP = {"flag": False}
EVAL_COLS = ("model", "d", "case", "role", "split", "rid", "rung", "n", "k", "pick", "level", "attempt", "twin_class",
             "q_phi", "band", "r", "r_P0", "ne", "nd", "label_res_over_e") + tuple("r_f%d" % i for i in range(5))


def say(m):
    print("[b1_train %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    t = p + ".tmp%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def rjson(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def band_of(q):
    for nm, lo, hi in BANDS:
        if lo < q <= hi:
            return nm
    return "other"


# ================================================================================================ manifest
def cmd_manifest(a):
    idx3 = {}
    for s in a.idx3 or []:
        src, p = s.split("=", 1)
        idx3[src] = B.read_csv(p)
    rows, skipped = B.manifest3(idx3)
    seen = {}
    for s in a.idx or []:
        dd, p, rj = s.split(":", 2) if s.count(":") >= 2 else (None, None, None)
        d = int(dd.split("=")[1])
        seen[d] = seen.get(d, 0) + 1                 # several folders per d (2-D: the train and validation jobs):
        src = "own%d" % d if seen[d] == 1 else "own%d_%d" % (d, seen[d])     # own2, own2_2, ... (= --root names)
        roles = {c: (v, src, None) for c, v in json.load(open(rj)).items()}
        m, sk = B.manifest_rows(d, B.read_csv(p), src, roles)
        rows += m
        skipped.update({"d%d:%s" % (d, k): v for k, v in sk.items()})
    os.makedirs(a.run, exist_ok=True)
    B.write_csv(os.path.join(a.run, "b1_manifest.csv"), rows, B.MAN_COLS)
    cnt = {}
    for r in rows:
        k = "d%s|%s|%s|%s" % (r["d"], r["role"], r["case"], r["split"])
        cnt[k] = cnt.get(k, 0) + 1
    wjson(os.path.join(a.run, "b1_manifest.json"), dict(n=len(rows), counts=cnt, skipped=skipped,
                                                         sha256=B.sha256_file(os.path.join(a.run, "b1_manifest.csv"))))
    say("manifest: %d records; skipped %s" % (len(rows), skipped))
    return 0


# ================================================================================================ loading
ROOTS = {}


def _init(roots):
    ROOTS.update(roots)


def _load_one(m):
    """manifest row -> (rid, X f32, T f64, om, ne, nd, q, label_res_over_e) or (rid, error)"""
    try:
        rec = B.load(ROOTS[m["source"]], m)
        q = B.xy(rec)
        return (m["rid"], q["X"], q["T"].astype(np.float64), q["om"], q["ne"], q["nd"], B.fnum(m["q_phi"]),
                q["label_res_over_e"], q["w"], q["s"])
    except Exception as ex:                              # noqa: BLE001  recorded; the phase stops on any
        return (m["rid"], "%s: %s" % (type(ex).__name__, str(ex)[:300]))


def load_set(rows, roots, workers):
    out, bad = {}, []
    it = None
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(workers, initializer=_init, initargs=(roots,))
        it = pool.imap_unordered(_load_one, rows, chunksize=4)
    else:
        _init(roots)
        pool = None
        it = map(_load_one, rows)
    try:
        for res in it:
            if isinstance(res[1], str):
                bad.append(dict(rid=res[0], why=res[1]))
            else:
                out[res[0]] = res[1:]
            if STOP["flag"]:
                raise SystemExit(0)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return out, bad


class TrainSet:
    """the training records in host RAM, grouped per (d, case) for the one-record-per-case draw and per shape for the
    compiled step"""

    def __init__(self, rows, data, wq_bar):
        self.cases = {}
        for m in rows:
            self.cases.setdefault((int(m["d"]), m["case"]), []).append(m["rid"])
        self.keys = sorted(self.cases)
        self.data = data
        self.wq_bar = wq_bar
        self.ds = sorted({k[0] for k in self.keys})

    def batch(self, rng):
        """one record per training case -> {shape: dict(d, X, T, om, aE)} host arrays"""
        g = {}
        for k in self.keys:
            rid = self.cases[k][int(rng.integers(len(self.cases[k])))]
            X, T, om, ne, nd, q, _lr, _w, _s = self.data[rid]
            key = (k[0],) + tuple(X.shape)
            e = g.setdefault(key, dict(d=k[0], X=[], T=[], om=[], aE=[]))
            e["X"].append(X)
            e["T"].append(T)
            e["om"].append(om)
            wq = min(1.0, max(q if math.isfinite(q) else 1.0, 1e-2))
            e["aE"].append((wq / self.wq_bar) * ne * ne / (nd * nd))
        return {k: dict(d=v["d"], X=np.stack(v["X"]), T=np.stack(v["T"]), om=np.stack(v["om"]), aE=np.asarray(v["aE"]))
                for k, v in sorted(g.items())}


# ================================================================================================ the map / loss (jax)
def jx():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    return jax, jnp


def y_of(P, X, W_R1, base):
    """X (B, n_f, 2, *g) -> y (B, n_f, *g) float64 = [R-1 (d = 3, base on)] + N2 per field (float32 compute)"""
    _, jnp = jx()
    Bn, nf = X.shape[0], X.shape[1]
    if CUR["arch"] == "n2":
        y = N.forward_jax(P, X.reshape((Bn * nf,) + X.shape[2:])).reshape((Bn, nf) + X.shape[3:]).astype(jnp.float64)
    else:                                                 # field-coupled / widened: all fields of a record together
        y = C.forward_jax(P, X).astype(jnp.float64)
    if base and W_R1 is not None:
        import b1_rec as BR
        y = y + BR.lin_apply_jax(W_R1, X)
    return y


def r2_of(P, g, d, W_R1, base):
    _, jnp = jx()
    y = y_of(P, g["X"], W_R1, base and d == 3)
    d2 = (g["T"] - y) ** 2
    return jnp.sum(g["om"] * jnp.sum(d2.reshape(d2.shape[:2] + (-1,)), axis=2), axis=1)   # (B,)


def make_loss(kind, base, W_R1, d_weight="equal"):
    _, jnp = jx()

    def loss(P, groups, ds):
        per_d = {}
        for g, d in zip(groups, ds):
            r2 = r2_of(P, g, d, W_R1, base)
            li = 0.5 * jnp.log(r2 + DELTA ** 2) if kind == "log" else g["aE"] * r2
            s, n = per_d.get(d, (0.0, 0))
            per_d[d] = (s + jnp.sum(li), n + r2.shape[0])
        if d_weight == "records":
            tot = sum(s for s, _ in per_d.values()) / sum(n for _, n in per_d.values())
        else:
            tot = sum(s / n for s, n in per_d.values()) / len(per_d)
        return tot, {d: s / n for d, (s, n) in per_d.items()}
    return loss


def make_step(loss):
    jax, jnp = jx()
    tm = jax.tree_util.tree_map

    def step_(P, m, v, t, lr, groups, ds):
        (L, Ld), G = jax.value_and_grad(loss, has_aux=True)(P, groups, ds)
        m = tm(lambda a, g: B1 * a + (1 - B1) * g, m, G)
        v = tm(lambda a, g: B2 * a + (1 - B2) * g * g, v, G)
        P = tm(lambda p_, a_, b_: p_ - (lr * (a_ / (1 - B1 ** t)) / (jnp.sqrt(b_ / (1 - B2 ** t)) + EPS)).astype(p_.dtype),
               P, m, v)
        return P, m, v, L, Ld
    return jax.jit(step_, static_argnums=(6,))


def lr_at(step, total, lr0):
    lr1 = lr0 / LR_DIV
    return lr1 + 0.5 * (lr0 - lr1) * (1.0 + math.cos(math.pi * min(step, total) / float(total)))


def to_groups(batch):
    """-> (device arrays per shape group, the static tuple of their d)"""
    jax, _ = jx()
    return ([dict(X=jax.device_put(v["X"]), T=jax.device_put(v["T"]), om=jax.device_put(v["om"]),
                  aE=jax.device_put(v["aE"])) for v in batch.values()], tuple(int(v["d"]) for v in batch.values()))


# ================================================================================================ training
def sha_params(P):
    h = hashlib.sha256()
    for layer in P:
        for x in layer:
            h.update(np.ascontiguousarray(np.asarray(x)).tobytes())
    return h.hexdigest()


def r_record(P, item, base, d):
    """full-field r, r with P_0, per-field r of one loaded record (host item tuple); base = a (5, 70) linear map applied at
    d = 3 (R-1 under LS / LE, or R-1 / A-L1 alone), None = none"""
    _, jnp = jx()
    X, T, om, ne, nd, q, lr, w, s = item
    if P is None:
        y = np.zeros(T.shape)
    elif CUR["arch"] == "n2":
        y = np.asarray(N.forward_jax(P, jnp.asarray(X)), np.float64)
    else:
        y = np.asarray(C.forward_jax(P, jnp.asarray(X[None])), np.float64)[0]
    if base is not None and d == 3:
        y = y + np.asarray(B.lin_apply_jax(base, jnp.asarray(X[None])))[0]
    sb = s.reshape((-1,) + (1,) * (T.ndim - 1))
    e, c = T * sb, y * sb
    r, rf = B.r_of(e, c, w)
    r0, _ = B.r_of(e, N.p0(c), w)
    return r, r0, rf


def sel_score(P, W_R1, base, val):
    """mean over d of the median r over the d's validation subset"""
    by = {}
    for d, item in val:
        by.setdefault(d, []).append(r_record(P, item, W_R1 if base else None, d)[0])
    meds = {d: float(np.median(v)) for d, v in by.items()}
    return (float(np.mean(list(meds.values()))) if meds else math.nan), meds


def train_one(run, name, ts, W_R1, base, kind, seed, steps, lr0, val, cfg, d_only=None):
    """one training (resumable) -> 'done' | 'stopped'"""
    jax, jnp = jx()
    d_ = os.path.join(run, "train", name)
    os.makedirs(d_, exist_ok=True)
    if os.path.exists(os.path.join(d_, "DONE.json")):
        return "done"
    tm = jax.tree_util.tree_map
    step_fn = make_step(make_loss(kind, base, None if W_R1 is None else jnp.asarray(W_R1), cfg["d_weight"]))
    sp = os.path.join(d_, "state.pkl")
    if os.path.exists(sp):
        St = pickle.load(open(sp, "rb"))
        P, m, v = ([tuple(jnp.asarray(x) for x in L) for L in St[k]] for k in ("P", "m", "v"))
        rng = np.random.default_rng()
        rng.bit_generator.state = St["rng"]
        step, log, vlog = St["step"], St["log"], St["vlog"]
        say("%s: resumed at step %d" % (name, step))
    else:
        P0 = N.init_params(seed) if CUR["arch"] == "n2" else C.init_params(seed, CUR["arch"])
        P = [tuple(jnp.asarray(x) for x in L) for L in P0]
        m, v = tm(jnp.zeros_like, P), tm(jnp.zeros_like, P)
        rng = np.random.default_rng([seed, 20261203, 11])
        step, log, vlog = 0, [], []
        sc, meds = sel_score(P, W_R1, base, val)
        vlog.append(dict(step=0, score=sc, **{"med_d%d" % k: x for k, x in meds.items()}))

    def save():
        St = dict(P=[tuple(np.asarray(x) for x in L) for L in P], m=[tuple(np.asarray(x) for x in L) for L in m],
                  v=[tuple(np.asarray(x) for x in L) for L in v], rng=rng.bit_generator.state, step=step, log=log,
                  vlog=vlog)
        t_ = sp + ".tmp"
        with open(t_, "wb") as fh:
            pickle.dump(St, fh)
        os.replace(t_, sp)
        B.write_csv(os.path.join(d_, "curve_train.csv"), log, ["step", "lr", "loss", "loss_d1", "loss_d2", "loss_d3",
                                                               "wall_s"])
        B.write_csv(os.path.join(d_, "curve_val.csv"), vlog, ["step", "score", "med_d1", "med_d2", "med_d3"])

    t0 = time.time()
    while step < steps:
        if STOP["flag"]:
            save()
            return "stopped"
        lr = lr_at(step, steps, lr0)
        P, m, v, L, Ld = step_fn(P, m, v, float(step + 1), lr, *to_groups(ts.batch(rng)))
        step += 1
        if step % cfg["log_every"] == 0 or step == 1:
            row = dict(step=step, lr=lr, loss=float(L), wall_s=time.time() - t0)
            row.update({"loss_d%d" % k: float(x) for k, x in Ld.items()})
            if not math.isfinite(row["loss"]):
                save()
                raise RuntimeError("%s: non-finite loss at step %d" % (name, step))
            log.append(row)
        if step % cfg["val_every"] == 0 or step == steps:
            sc, meds = sel_score(P, W_R1, base, val)
            vlog.append(dict(step=step, score=sc, **{"med_d%d" % k: x for k, x in meds.items()}))
            say("%s: step %d loss %.4e  selection score %.4f %s" % (name, step, float(L), sc, meds))
        if step % cfg["ckpt_every"] == 0:
            save()
    save()
    fp = os.path.join(d_, "params_final.pkl")
    Pn = [tuple(np.asarray(x) for x in L) for L in P]
    sdict = N.state_dict(Pn) if CUR["arch"] == "n2" else C.state_dict(Pn)
    pickle.dump(dict(state_dict=sdict, step=step, base=base, kind=kind, seed=seed, lr0=lr0, d_only=d_only,
                     arch=CUR["arch"]),
                open(fp, "wb"))
    wjson(os.path.join(d_, "DONE.json"), dict(name=name, base=base, kind=kind, seed=seed, steps=step, lr0=lr0,
                                              d_only=d_only, params=C.n_params(Pn), params_sha256=sha_params(Pn),
                                              arch=CUR["arch"],
                                              file_sha256=B.sha256_file(fp), last_val=vlog[-1],
                                              wall_s=time.time() - t0, kept="the last step"))
    say("%s: done (%d steps, %.0f s)" % (name, step, time.time() - t0))
    return "done"


def load_params(run, name):
    z = pickle.load(open(os.path.join(run, "train", name, "params_final.pkl"), "rb"))
    _, jnp = jx()
    arch = z.get("arch", "n2")
    L = N.from_state_dict(z["state_dict"]) if arch == "n2" else C.from_state_dict(z["state_dict"])
    return [tuple(jnp.asarray(x) for x in layer) for layer in L], z


# ================================================================================================ phases
def cfg_of(a):
    c = dict(steps=STEPS, sweep_steps=SWEEP_STEPS, val_every=VAL_EVERY, ckpt_every=CKPT_EVERY, log_every=LOG_EVERY,
             val_per_d=VAL_PER_D, seeds=SEEDS, sweep_lr=SWEEP_LR, d_weight=a.d_weight, base_low_d=a.base_low_d,
             sweep_lr_1b=SWEEP_LR_1B, plan=a.plan)
    if a.smoke:
        c.update(SMOKE)
    if a.steps:
        c["steps"] = int(a.steps)
    if a.seeds:
        c["seeds"] = tuple(int(x) for x in a.seeds.split(","))
    if a.sweep_steps is not None:
        c["sweep_steps"] = int(a.sweep_steps)
    c["alone"] = not a.no_alone
    c["eval_limit"] = int(a.eval_limit)
    return c


def roots_of(a):
    return dict(s.split("=", 1) for s in a.root)


def count_by(rows, key):
    c = {}
    for m in rows:
        c[key(m)] = c.get(key(m), 0) + 1
    return dict(sorted(c.items()))


def wq_bar_of(rows):
    q = [B.fnum(m["q_phi"]) for m in rows]
    return float(np.mean([min(1.0, max(x if math.isfinite(x) else 1.0, 1e-2)) for x in q]))


def val_subset(rows, per_d):
    """a fixed monitoring subset of the selection set: per d, `per_d` records spread over cases (sorted rid order)"""
    out = []
    for d in sorted({int(m["d"]) for m in rows}):
        rs = sorted((m for m in rows if int(m["d"]) == d), key=lambda m: m["rid"])
        if rs:
            idx = np.linspace(0, len(rs) - 1, min(per_d, len(rs))).round().astype(int)
            out += [rs[i] for i in sorted(set(idx.tolist()))]
    return out


def files_gate(run, man, roots, drop_cases=""):
    """BEFORE any load: every manifest record's rec and step file exists under its source root.  Missing files are
    counted per (d, case, role) into done/files_gate.json; any missing file in a case NOT named in --drop-cases stops the
    job (rc 5).  Why (job 31519141, 3 Dec): arm A's index lists 718 TGVk0p252_64 and 693 KHk0p0336_64 records whose raw
    files are absent from data_r0 (3,140 rec files for 4,551 index rows); the load failed on them after 2 minutes.
    Dropping a case is a ruling (--drop-cases), never a default."""
    drop = set(x for x in (drop_cases or "").split(",") if x)
    miss, n = {}, {}
    for m in man:
        k = "d%s|%s|%s" % (m["d"], m["case"], m["role"])
        n[k] = n.get(k, 0) + 1
        r = roots.get(m["source"])
        if r is None or not (os.path.exists(os.path.join(r, m["rec_file"])) and os.path.exists(os.path.join(r, m["step_file"]))):
            miss[k] = miss.get(k, 0) + 1
    bad = {k: v for k, v in miss.items() if k.split("|")[1] not in drop}
    rec = dict(ok=not bad, records=n, missing=miss, missing_not_dropped=bad, drop_cases=sorted(drop))
    wjson(os.path.join(run, "done", "files_gate.json"), rec)
    if bad:
        say("files gate: raw files missing %s (done/files_gate.json): STOP" % bad)
        return 5
    say("files gate: all raw files present%s" % (" (dropped by ruling: %s)" % sorted(drop) if drop else ""))
    return 0


CARD_BYTES = 46068 * 2 ** 20                              # one L40S
MEM_FRAC = 0.5


def mem_gate(run, ts, W_R1):
    """compile the training step of every arm at the REAL batch shapes (one record per training case) and read XLA's
    memory analysis: argument + output + temp - alias bytes <= MEM_FRAC x the card (GPU only; on CPU recorded, never a
    stop).  Also the measured wall of 20 steps of the LS step (after compilation) -> done/mem_gate.json.  rc 7 = too big"""
    p = os.path.join(run, "done", "mem_gate.json")
    if rjson(p):
        return 0
    jax, jnp = jx()
    rng = np.random.default_rng(0)
    groups, ds = to_groups(ts.batch(rng))
    P0 = N.init_params(0) if CUR["arch"] == "n2" else C.init_params(0, CUR["arch"])
    P = [tuple(jnp.asarray(x) for x in L) for L in P0]
    tm = jax.tree_util.tree_map
    m0 = tm(jnp.zeros_like, P)
    rec = dict(card_bytes=CARD_BYTES, frac=MEM_FRAC, platform=jax.devices()[0].platform, arms={},
               batch={str(k): list(np.shape(g["X"])) for k, g in zip(ds, groups)})
    worst = 0
    for arm, base, kind in ARMS:
        fn = make_step(make_loss(kind, base, jnp.asarray(W_R1), "equal"))
        try:
            ma = fn.lower(P, m0, m0, 1.0, 1e-3, groups, ds).compile().memory_analysis()
            b = int(ma.argument_size_in_bytes + ma.output_size_in_bytes + ma.temp_size_in_bytes - ma.alias_size_in_bytes)
        except Exception as ex:                          # noqa: BLE001  (CPU backends may not report)
            b = -1
            rec["arms"][arm + "_why"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
        rec["arms"][arm] = b
        worst = max(worst, b)
    fn = make_step(make_loss("log", True, jnp.asarray(W_R1), "equal"))
    Pq, mq, vq = P, m0, m0
    Pq, mq, vq, L, _ = fn(Pq, mq, vq, 1.0, 1e-3, groups, ds)
    float(L)
    t0 = time.time()
    for i in range(20):
        g2 = to_groups(ts.batch(rng))
        Pq, mq, vq, L, _ = fn(Pq, mq, vq, float(i + 2), 1e-3, *g2)
    float(L)
    rec["s_per_step_LS"] = (time.time() - t0) / 20.0
    rec["worst_bytes"] = worst
    rec["ok"] = rec["platform"] != "gpu" or worst <= MEM_FRAC * CARD_BYTES
    wjson(p, rec)
    say("memory gate: worst %.2f GB of %.2f GB allowed; %.3f s per LS step (%s)" % (
        worst / 1e9, MEM_FRAC * CARD_BYTES / 1e9, rec["s_per_step_LS"], rec["platform"]))
    if not rec["ok"]:
        os.replace(p, p.replace(".json", "_FAILED.json"))
        return 7
    return 0


def run_all(a):
    run = a.run
    for sub in ("done", "train", "eval", "log"):
        os.makedirs(os.path.join(run, sub), exist_ok=True)
    cfg = cfg_of(a)
    man = B.read_csv(os.path.join(run, "b1_manifest.csv"))
    roots = roots_of(a)
    W_R1 = B.lin_W(a.r1)
    W_AL1 = B.lin_W(a.al1)
    rc = files_gate(run, man, roots, a.drop_cases)
    if rc:
        return rc
    drop = set(x for x in (a.drop_cases or "").split(",") if x)
    man = [m for m in man if m["case"] not in drop]
    fit = [m for m in man if m["split"] == "fit"]
    sel = [m for m in man if m["role"] == "select"]
    if a.smoke:
        keep = {}
        for m in fit:
            keep.setdefault((m["d"], m["case"]), []).append(m)
        fit = [x for v in keep.values() for x in v[:2]]
    t0 = time.time()
    data, bad = load_set(fit, roots, a.workers)
    vrows = val_subset(sel, cfg["val_per_d"])
    vdata, vbad = load_set(vrows, roots, a.workers)
    info = dict(n_fit=len(fit), n_loaded=len(data), bad=bad + vbad, n_val=len(vdata), wall_s=time.time() - t0,
                bytes_host=int(sum(x[0].nbytes + x[1].nbytes for x in data.values())),
                per_d=count_by(fit, lambda m: "d%s" % m["d"]), cases=count_by(fit, lambda m: "d%s|%s" % (m["d"], m["case"])))
    wjson(os.path.join(run, "done", "load.json"), info)
    B.write_csv(os.path.join(run, "done", "load_records.csv"),
                [dict(rid=k, ne=v[3], nd=v[4], q_phi=v[5], label_res_over_e=v[6]) for k, v in sorted(data.items())],
                ["rid", "ne", "nd", "q_phi", "label_res_over_e"])
    if bad or vbad:
        say("load: %d records failed (done/load.json): STOP" % len(bad + vbad))
        return 6
    say("load: %d training records (%.1f GB host), %d monitoring records, %.0f s" % (
        len(data), info["bytes_host"] / 1e9, len(vdata), info["wall_s"]))
    wqb = wq_bar_of(fit)
    val = [(int(m["d"]), vdata[m["rid"]]) for m in vrows]
    ts_all = TrainSet(fit, data, wqb)
    if a.plan == "1c":
        return run_1c(a, run, cfg, man, roots, W_R1, W_AL1, fit, data, val, wqb, ts_all)
    if a.plan == "1b":
        return run_1b(a, run, cfg, man, roots, W_R1, W_AL1, fit, data, val, wqb, ts_all)
    # ---- sweep
    mg = mem_gate(run, ts_all, W_R1)
    if mg:
        return mg
    sw = rjson(os.path.join(run, "done", "sweep.json"))
    if sw is None and cfg["sweep_steps"] <= 0:
        sw = dict(scores={}, chosen_lr0=LR0, rule="no sweep (--sweep-steps 0): NN-OOL's LR0", steps=0)
        wjson(os.path.join(run, "done", "sweep.json"), sw)
    if sw is None:
        res = {}
        for lr0 in cfg["sweep_lr"]:
            nm = "sweep_LS_lr%g" % lr0
            if train_one(run, nm, ts_all, W_R1, True, "log", 0, cfg["sweep_steps"], lr0, val, cfg) == "stopped":
                return 0
            res[lr0] = rjson(os.path.join(run, "train", nm, "DONE.json"))["last_val"]["score"]
        best = min(res, key=res.get)
        if abs(res.get(LR0, math.inf) - res[best]) <= 0.01 * res[best]:
            best = LR0
        sw = dict(scores={str(k): v for k, v in res.items()}, chosen_lr0=best, rule="lowest selection score at the "
                  "sweep's last step; NN-OOL's 2e-3 when within 1 %%", steps=cfg["sweep_steps"])
        wjson(os.path.join(run, "done", "sweep.json"), sw)
    lr0 = float(sw["chosen_lr0"])
    # ---- main trainings
    names = []
    for arm, base, kind in ARMS:
        for s in cfg["seeds"]:
            names.append(("%s_s%d" % (arm, s), base, kind, s, None))
    for d in (ts_all.ds if cfg["alone"] else ()):
        for s in cfg["seeds"]:
            names.append(("LSalone_d%d_s%d" % (d, s), True, "log", s, d))
    for nm, base, kind, s, d_only in names:
        ts = ts_all if d_only is None else TrainSet([m for m in fit if int(m["d"]) == d_only], data, wqb)
        vv = val if d_only is None else [x for x in val if x[0] == d_only]
        if train_one(run, nm, ts, W_R1, base, kind, s, cfg["steps"], lr0, vv, cfg, d_only) == "stopped":
            return 0
    wjson(os.path.join(run, "done", "train.json"), dict(names=[n[0] for n in names], lr0=lr0, cfg=cfg, wq_bar=wqb))
    # ---- evaluation
    return eval_all(a, run, man, roots, W_R1, W_AL1, [n[0] for n in names], cfg)


def run_1c(a, run, cfg, man, roots, W_R1, W_AL1, fit, data, val, wqb, ts_all):
    """stage 1c: the coupled arm LPC and the widened uncoupled control LPW, both N2-alone L_log shared on d = 1, 2, 3 at
    LR 2e-2, 3 seeds; the LR check on LPC first; then the same evaluation (zero, R-1, A-L1 at d = 3)"""
    CUR["arch"] = "n2c"
    mg = mem_gate(run, ts_all, W_R1)
    if mg:
        return mg
    p = os.path.join(run, "done", "lrcheck_1c.json")
    if rjson(p) is None:
        res, why = {}, {}
        for lr0 in LR_CHECK_1C:
            nm = "lrcheck_LPC_lr%g" % lr0
            CUR["arch"] = "n2c"
            try:
                st = train_one(run, nm, ts_all, W_R1, False, "log", 0, cfg["sweep_steps"], lr0, val, cfg)
            except RuntimeError as ex:                   # non-finite loss: this LR diverged (recorded, not fatal)
                res[lr0], why[str(lr0)] = math.inf, str(ex)[:200]
                continue
            if st == "stopped":
                return 0
            res[lr0] = rjson(os.path.join(run, "train", nm, "DONE.json"))["last_val"]["score"]
        wjson(p, dict(scores={str(k): v for k, v in res.items()}, diverged=why, steps=cfg["sweep_steps"], used=LR_1C,
                      best=str(min(res, key=res.get)), rule="recorded only: the order fixes LR 2e-2 (stage 1b's chosen)"))
    names = [("%s_s%d" % (arm, s), arch, s) for arm, arch in ARMS_1C for s in cfg["seeds"]]
    for nm, arch, s in names:
        CUR["arch"] = arch
        if train_one(run, nm, ts_all, W_R1, False, "log", s, cfg["steps"], LR_1C, val, cfg) == "stopped":
            return 0
    wjson(os.path.join(run, "done", "train.json"), dict(plan="1c", names=[n[0] for n in names], lr0=LR_1C, cfg=cfg,
                                                        wq_bar=wqb, arch={n[0]: n[1] for n in names},
                                                        params={a_: C.n_params_of(a_) for _, a_ in ARMS_1C}))
    return eval_all(a, run, man, roots, W_R1, W_AL1, [n[0] for n in names], cfg)


def run_1b(a, run, cfg, man, roots, W_R1, W_AL1, fit, data, val, wqb, ts_all):
    """stage 1b: N2 alone (no base) at every d.  Sweep per loss on the shared arm (a diverging LR scores inf, recorded),
    then LPlog / LPE x seeds on d = 1, 2, 3 together, then each arm on each single d (controls), then the same eval"""
    mg = mem_gate(run, ts_all, W_R1)
    if mg:
        return mg
    p = os.path.join(run, "done", "sweep_1b.json")
    sw = rjson(p)
    if sw is None:
        res, why = {}, {}
        for arm, base, kind in ARMS_1B:
            res[arm] = {}
            for lr0 in cfg["sweep_lr_1b"]:
                nm = "sweep_%s_lr%g" % (arm, lr0)
                try:
                    st = train_one(run, nm, ts_all, W_R1, base, kind, 0, cfg["sweep_steps"], lr0, val, cfg)
                except RuntimeError as ex:               # non-finite loss: this LR diverged (recorded, not fatal)
                    res[arm][lr0], why["%s %g" % (arm, lr0)] = math.inf, str(ex)[:200]
                    continue
                if st == "stopped":
                    return 0
                res[arm][lr0] = rjson(os.path.join(run, "train", nm, "DONE.json"))["last_val"]["score"]
        top = max(cfg["sweep_lr_1b"])
        chosen = {arm: min(r, key=r.get) for arm, r in res.items()}
        sw = dict(scores={arm: {str(k): v for k, v in r.items()} for arm, r in res.items()}, chosen_lr0=chosen,
                  at_top_edge={arm: chosen[arm] == top for arm in chosen}, diverged=why, steps=cfg["sweep_steps"],
                  rule="per loss: lowest selection score (mean over d of the per-d median r, 16-record subsets) at the "
                       "sweep's last step on the shared arm; a diverged LR scores inf")
        wjson(p, sw)
    lrs = {arm: float(v) for arm, v in sw["chosen_lr0"].items()}
    names = []
    for arm, base, kind in ARMS_1B:
        for s in cfg["seeds"]:
            names.append(("%s_s%d" % (arm, s), base, kind, s, None, lrs[arm]))
    for arm, base, kind in (ARMS_1B if cfg["alone"] else ()):
        for d in ts_all.ds:
            for s in cfg["seeds"]:
                names.append(("%s_alone_d%d_s%d" % (arm, d, s), base, kind, s, d, lrs[arm]))
    for nm, base, kind, s, d_only, lr0 in names:
        ts = ts_all if d_only is None else TrainSet([m for m in fit if int(m["d"]) == d_only], data, wqb)
        vv = val if d_only is None else [x for x in val if x[0] == d_only]
        if train_one(run, nm, ts, W_R1, base, kind, s, cfg["steps"], lr0, vv, cfg, d_only) == "stopped":
            return 0
    wjson(os.path.join(run, "done", "train.json"), dict(plan="1b", names=[n[0] for n in names], lr0=lrs, cfg=cfg,
                                                        wq_bar=wqb))
    return eval_all(a, run, man, roots, W_R1, W_AL1, [n[0] for n in names], cfg)


def eval_all(a, run, man, roots, W_R1, W_AL1, names, cfg):
    if os.path.exists(os.path.join(run, "done", "eval.json")):
        return 0
    rows = [m for m in man if m["split"] != "fit"]
    if cfg["eval_limit"] > 0:
        keep = {}
        for m in rows:
            keep.setdefault((m["d"], m["case"]), []).append(m)
        rows = [x for v in keep.values() for x in v[:cfg["eval_limit"]]]
    if a.smoke:
        keep = {}
        for m in rows:
            keep.setdefault((m["d"], m["case"]), []).append(m)
        rows = [x for v in keep.values() for x in v[:2]]
    models = [("zero", None, None), ("R-1", None, W_R1), ("A-L1", None, W_AL1)]
    for nm in names:
        P, z = load_params(run, nm)
        ARCH_OF[nm] = z.get("arch", "n2")
        models.append((nm, P, W_R1 if z["base"] else None))
    out = {nm: [] for nm, _, _ in models}
    t0 = time.time()
    _init(roots)
    nbad = 0
    for i, m in enumerate(rows):
        res = _load_one(m)
        if isinstance(res[1], str):
            nbad += 1
            continue
        item = res[1:]
        d = int(m["d"])
        q = B.fnum(m["q_phi"])
        for nm, P, base in models:
            if base is not None and d != 3 and P is None:
                continue                                   # R-1 / A-L1 exist at d = 3 only
            CUR["arch"] = ARCH_OF.get(nm, "n2")
            r, r0, rf = r_record(P, item, base, d)
            row = dict(model=nm, d=d, case=m["case"], role=m["role"], split=m["split"], rid=m["rid"], rung=m["rung"],
                       n=m["n"], k=m["k"], pick=m["pick"], level=m["level"], attempt=m["attempt"],
                       twin_class=m["twin_class"], q_phi=m["q_phi"], band=band_of(q), r=r, r_P0=r0, ne=item[3],
                       nd=item[4], label_res_over_e=item[6])
            row.update({"r_f%d" % j: float(x) for j, x in enumerate(rf)})
            out[nm].append(row)
        if STOP["flag"]:
            return 0
        if (i + 1) % 200 == 0:
            say("eval: %d / %d records (%.0f s)" % (i + 1, len(rows), time.time() - t0))
    for nm, rr in out.items():
        B.write_csv(os.path.join(run, "eval", "%s.csv" % nm), rr, EVAL_COLS)
    wjson(os.path.join(run, "done", "eval.json"), dict(n=len(rows), failed=nbad, models=[x[0] for x in models],
                                                       wall_s=time.time() - t0))
    return 0 if nbad == 0 else 6


def _on_term(sig, frm):
    STOP["flag"] = True


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("manifest", "all"))
    p.add_argument("--run", required=True)
    p.add_argument("--idx3", action="append")
    p.add_argument("--idx", action="append")
    p.add_argument("--root", action="append", default=[])
    p.add_argument("--r1")
    p.add_argument("--al1")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--d-weight", default="equal", choices=("equal", "records"))
    p.add_argument("--base-low-d", default="zero", choices=("zero",))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seeds", default="")
    p.add_argument("--sweep-steps", type=int, default=None)
    p.add_argument("--no-alone", action="store_true")
    p.add_argument("--eval-limit", type=int, default=0, help="records per (d, case) evaluated (0 = all)")
    p.add_argument("--drop-cases", default="", help="comma list of cases left out BY RULING (files_gate)")
    p.add_argument("--plan", default="1", choices=("1", "1b", "1c"),
                   help="1 = stage 1 (LS / LE / LP); 1b = N2 alone everywhere; 1c = field-coupled N2 + widened control")
    a = p.parse_args(argv)
    signal.signal(signal.SIGTERM, _on_term)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _on_term)
    return cmd_manifest(a) if a.cmd == "manifest" else run_all(a)


if __name__ == "__main__":
    sys.exit(main())
