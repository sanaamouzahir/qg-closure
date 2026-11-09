"""n2v2_train.py -- training and the one explained-fraction function of NN2 training v2 (spec NN2_RETRAIN_V2 C3, C5, C6,
C7).  The optimiser, the loss, the resume state, the selection rule and the net are ml3d/g7's, imported and unchanged:
train.fit (Adam with torch semantics, StepLR, patience, per-epoch resume state; it takes any array with fancy indexing, so
float32 memmaps), train.record_weight, train.net_val_loss, train.select_after_fallback, models.build / save_net / load_net.
What is new here: the v2 record files (n2v2_data) -> float32 memmaps per split set (built once, resumable), the four
constant channels standardised over exactly the trained records, the on-policy (DAgger-style) round, and ev_table.
jax is imported lazily (training / evaluation only); the memmap builder, the constants and ev_sums are numpy."""
import hashlib
import json
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
if SI not in sys.path:
    sys.path.insert(0, SI)
if CODE not in sys.path:
    sys.path.insert(1, CODE)
from ml3d.g7 import features as F  # noqa: E402
from ml3d.g7 import models as Mo  # noqa: E402
import n2v2_data as V  # noqa: E402
import n2v2_names as NM  # noqa: E402


def usable(sc, column, kmax=NM.KMAX):
    """a trainable record: v2 format, usable (finite inputs, a fd root), the asked target column present, k <= kmax"""
    return (sc.get("format") == NM.FORMAT and int(sc.get("usable", 0)) == 1 and column in (sc.get("_arrays") or ())
            and int(sc["k"]) <= int(kmax))


def select(root, splits, column, cases=None):
    """[(path, scalars)] of the usable records of the splits, in iter_records order, and the counts read / kept"""
    out, n = [], 0
    for f, sc in V.iter_records(root, splits, cases):
        n += 1
        if usable(sc, column):
            out.append((f, sc))
    return out, n


def consts_of(recs):
    """(mu, sd) of the four raw constant channels over exactly these records (= train._consts_n2's rule: mean, std + 1e-12)"""
    C = []
    for f, _sc in recs:
        with np.load(f, allow_pickle=False) as z:
            C.append(np.asarray(z["raw4"], dtype=np.float64))
    C = np.array(C, dtype=np.float64)
    if not len(C):
        raise ValueError("no training records")
    return C.mean(0), C.std(0) + 1e-12


def x_of(z, consts):
    """the 23 input channels of one record (float32): the 19 stored field channels + the 4 standardised constants as
    constant fields -- exactly features.pass_channels(..., consts) cast to float32 (test)"""
    x19 = np.asarray(z["x19"], dtype=np.float32)
    c = (np.asarray(z["raw4"], dtype=np.float64) - np.asarray(consts[0])) / np.asarray(consts[1])
    cc = np.broadcast_to(c.astype(np.float64)[:, None, None, None], (4,) + x19.shape[1:]).astype(np.float32)
    return np.concatenate([x19, cc], axis=0)


def weight_of(sc):
    """the training weight before normalisation (train.record_weight: min(1, max(q, 1e-2)))"""
    q = float(sc["q_in"])
    return float(min(1.0, max(q, 1e-2)))


def ids_of(recs):
    """the identity of each record (split | case | rung | file | solve sha prefix): a memmap is reused only for the same list"""
    return ["%s|%s|%s|%s|%s" % (sc.get("split"), sc.get("case"), sc.get("N"), os.path.basename(f),
                                (sc.get("solve_sha") or "")[:12]) for f, sc in recs]


class X23:
    """the 23 input channels of a memmap set WITHOUT storing the 4 constant channels as fields (review 6): base (n, 19,
    N, N, N) float32 memmap + C (n, 4) float32 standardised constants, broadcast at indexing.  X23[idx] (an int, a slice
    or an index array) is exactly the float32 array x_of builds (test); train.fit only takes len() and [idx]."""

    def __init__(self, base, C):
        self.base, self.C = base, np.asarray(C, dtype=np.float32)
        self.shape = (len(base), 23) + tuple(base.shape[2:])
        self.dtype = np.dtype(np.float32)
        self.ndim = len(self.shape)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x = np.asarray(self.base[idx], dtype=np.float32)
        c = np.asarray(self.C[idx], dtype=np.float32)
        if x.ndim == self.ndim - 1:                               # one record
            return np.concatenate([x, np.broadcast_to(c[:, None, None, None], (4,) + x.shape[1:])], axis=0)
        return np.concatenate([x, np.broadcast_to(c[:, :, None, None, None], (len(x), 4) + x.shape[2:])], axis=1)


def digest_v2(G, Gv):
    """train._digest's byte stream with an X23 hashed by its two parts (base memmap, C), never materialised (review 6:
    the 23-channel array is not stored); used for fit's resume cfg in this study only (train.py unchanged)"""
    h = hashlib.sha256()
    for D_ in (G, Gv):
        for n, (a, b, w) in D_.items():
            parts = (a.base, a.C, b, w) if isinstance(a, X23) else (a, b, w)
            for x in parts:
                h.update(repr((np.shape(x), str(np.asarray(x).dtype) if not hasattr(x, "dtype") else str(x.dtype))).encode())
                x = np.ascontiguousarray(x)
                h.update(memoryview(x).cast("B") if (x.ndim and x.size) else x.tobytes())
    return h.hexdigest()


def build_memmap(dst, name, recs, consts, column):
    """X19 (n, 19, N, N, N) / Y (n, 5, N, N, N) float32 memmaps + C (n, 4) standardised constants + w (n,) of these
    records, written to <dst>/<name>.*; X = X23(X19, C).  Reused when <name>.json names the same records, constants and
    column (resumable: a kill leaves no json, the rerun rewrites).  Returns (X, Y, w), X19 / Y opened read-only."""
    os.makedirs(dst, exist_ok=True)
    ids = ids_of(recs)
    want = dict(ids_sha=hashlib.sha256("\n".join(ids).encode()).hexdigest(), n=len(ids), column=column,
                consts=[np.asarray(consts[0]).tolist(), np.asarray(consts[1]).tolist()])
    mp = os.path.join(dst, name + ".json")
    if os.path.exists(mp):
        with open(mp) as fh:
            have = json.load(fh)
        if {k: have.get(k) for k in want} == want:
            return open_memmap(dst, name, have)
        os.remove(mp)
    if not recs:
        raise ValueError("build_memmap %s: no records" % name)
    with np.load(recs[0][0], allow_pickle=False) as z:
        sh = tuple(z["x19"].shape[1:])
    X = np.lib.format.open_memmap(os.path.join(dst, name + ".X19.npy"), mode="w+", dtype=np.float32,
                                  shape=(len(recs), 19) + sh)
    C = np.zeros((len(recs), 4), dtype=np.float32)
    Y = np.lib.format.open_memmap(os.path.join(dst, name + ".Y.npy"), mode="w+", dtype=np.float32,
                                  shape=(len(recs), 5) + sh)
    w = np.zeros(len(recs), dtype=np.float32)
    kill = os.environ.get("N2V2_KILL_IN_MEMMAP")
    for i, (f, sc) in enumerate(recs):
        with np.load(f, allow_pickle=False) as z:
            X[i] = np.asarray(z["x19"], dtype=np.float32)
            C[i] = ((np.asarray(z["raw4"], dtype=np.float64) - np.asarray(consts[0])) / np.asarray(consts[1])).astype(np.float32)
            Y[i] = np.asarray(z[column], dtype=np.float32)
        w[i] = weight_of(sc)
        if kill and i + 1 >= int(kill) and i + 1 < len(recs):
            print("[n2v2] N2V2_KILL_IN_MEMMAP=%s: exit 137 mid-build (restart test)" % kill, flush=True)
            os._exit(137)
    X.flush()
    Y.flush()
    del X, Y
    np.save(os.path.join(dst, name + ".w.npy"), w)
    np.save(os.path.join(dst, name + ".C.npy"), C)
    tmp = mp + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(dict(want, ids=ids, shape=list(sh), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), fh)
    os.replace(tmp, mp)
    with open(mp) as fh:
        return open_memmap(dst, name, json.load(fh))


def open_memmap(dst, name, meta):
    X = X23(np.load(os.path.join(dst, name + ".X19.npy"), mmap_mode="r"), np.load(os.path.join(dst, name + ".C.npy")))
    Y = np.load(os.path.join(dst, name + ".Y.npy"), mmap_mode="r")
    w = np.load(os.path.join(dst, name + ".w.npy"))
    if len(X) != meta["n"] or len(Y) != meta["n"] or len(w) != meta["n"]:
        raise ValueError("memmap %s: sizes %d / %d / %d, meta %d" % (name, len(X), len(Y), len(w), meta["n"]))
    return X, Y, w


# ------------------------------------------------------------------------------------------------ C7: one EV function
def ev_sums(Y, P, w):
    """the sufficient sums of one batch: per field (5,) arrays of sum w t^2, sum w (t - p)^2, sum w t, sum w x cells;
    Y, P (n, 5, ...) target / prediction, w (n,)"""
    Y = np.asarray(Y, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    ax = tuple(range(2, Y.ndim))
    ncell = float(np.prod(Y.shape[2:]))
    tt = np.sum(w[:, None] * np.sum(Y * Y, axis=ax), axis=0)
    rr = np.sum(w[:, None] * np.sum((Y - P) ** 2, axis=ax), axis=0)
    t1 = np.sum(w[:, None] * np.sum(Y, axis=ax), axis=0)
    wn = np.sum(w) * ncell * np.ones(Y.shape[1])
    return dict(tt=tt, rr=rr, t1=t1, wn=wn, n=int(len(w)))


def ev_merge(a, b):
    if a is None:
        return {k: (np.array(v, dtype=np.float64) if k != "n" else v) for k, v in b.items()}
    return {k: (a[k] + b[k]) for k in a}


def ev_final(S):
    """EV0 = 1 - sum w|t-p|^2 / sum w|t|^2 (vs the zero net); EVm = 1 - sum w|t-p|^2 / sum w|t-m|^2, m = the weighted
    per-field mean of the set (sum w (t-m)^2 = sum w t^2 - (sum w t)^2 / sum w cells, per field); summed over fields"""
    if S is None or S["n"] == 0:
        return dict(n=0, EV0=None, EVm=None, mse=None, zero=None)
    rr, tt = float(np.sum(S["rr"])), float(np.sum(S["tt"]))
    ssm = float(np.sum(S["tt"] - S["t1"] ** 2 / np.maximum(S["wn"], 1e-300)))
    return dict(n=int(S["n"]), EV0=(1.0 - rr / tt) if tt > 0 else None, EVm=(1.0 - rr / ssm) if ssm > 0 else None,
                mse=rr / float(np.sum(S["wn"])), zero=tt / float(np.sum(S["wn"])))


def group_keys(sc):
    """never pooled (review): per (split, case, rung, third, kind) and per (split, case, rung, kind); no row pools rungs,
    cases or kinds"""
    sp, c = sc.get("split"), sc.get("case")
    kd = sc.get("v2kind")
    return ["%s|%s|N%04d|third%s|%s" % (sp, c, int(sc["N"]), sc.get("third"), kd),
            "%s|%s|N%04d|all_thirds|%s" % (sp, c, int(sc["N"]), kd)]


EV_RULE = ("EV0 = 1 - sum w|t-p|^2 / sum w|t|^2; EVm = 1 - sum w|t-p|^2 / sum w|t-m|^2 (m = the weighted per-field mean "
           "of the group); sums over cells and fields; weight_w: w = min(1, max(q_in, 1e-2)); weight_1: w = 1.  v1's "
           "explained fraction (1 - val / zero val) = EV0 weight_w on one grid size")


def ev_tables(nets, recs, columns, batch=8):
    """THE explained-fraction function (C7): every net {label: (predict, consts)} (predict(X float32 (b, 23, ...)) ->
    (b, 5, ...); each net with its OWN constants) on the same records [(path, scalars)] for every target column; each
    record file is read once.  Per (net, column, group): both weightings and EV0 / EVm (ev_final).  A record without a
    column (or not usable) is skipped for that column (counted)."""
    acc = {}
    skipped = {c: 0 for c in columns}
    buf = []

    def flush():
        if not buf:
            return
        for lab, (predict, consts) in nets.items():
            X = np.stack([x_of(b[0], consts) for b in buf])
            P = np.asarray(predict(X), dtype=np.float64)
            for i, (_z, ys, sc) in enumerate(buf):
                for col, y in ys.items():
                    for wk, wv in (("w", weight_of(sc)), ("1", 1.0)):
                        s_ = ev_sums(y[None], P[i:i + 1], np.array([wv]))
                        for g in group_keys(sc):
                            acc[(lab, col, g, wk)] = ev_merge(acc.get((lab, col, g, wk)), s_)
        buf.clear()
    for f, sc in recs:
        with np.load(f, allow_pickle=False) as z:
            ys = {}
            for col in columns:
                if col in z.files and int(sc.get("usable", 0)) == 1:
                    ys[col] = np.asarray(z[col], dtype=np.float32)
                else:
                    skipped[col] += 1
            if ys:
                buf.append(({"x19": np.array(z["x19"]), "raw4": np.array(z["raw4"])}, ys, sc))
        if len(buf) >= batch:
            flush()
    flush()
    out = {}
    for (lab, col, g, wk), S in sorted(acc.items()):
        out.setdefault(lab, {}).setdefault(col, {}).setdefault(g, {})["weight_" + wk] = ev_final(S)
    return dict(tables=out, skipped=skipped, rule=EV_RULE)


def ev_table(predict, consts, recs, column, batch=8):
    """ev_tables for one net and one column: {group: {weight_w, weight_1}}"""
    r = ev_tables({"net": (predict, consts)}, recs, [column], batch)
    return dict(groups=r["tables"].get("net", {}).get(column, {}), skipped=r["skipped"][column], column=column,
                rule=EV_RULE)


def predictor(net):
    """predict(X) for a models.Net: the float32 forward of the run time (models.forward, Precision.HIGHEST), batched"""
    import jax
    import jax.numpy as jnp
    P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in net.params]
    fn = jax.jit(lambda p, x: Mo.forward(p, x, net.spec, net.d, net.form))
    return lambda X: np.asarray(fn(P, jnp.asarray(X, jnp.float32)), dtype=np.float64)


# ------------------------------------------------------------------------------------------------ training
def zero_val(Gv, chunk=64):
    """train.zero_net_loss's value (mean over grid groups of the group's weighted mse at net output 0), in chunks (the
    unchunked original casts the whole target set to float64)"""
    per = []
    for _n, (_A, B, w) in Gv.items():
        tot, nel = 0.0, 0
        for i in range(0, len(B), chunk):
            b = np.asarray(B[i:i + chunk], dtype=np.float64)
            tot += float(np.sum(np.asarray(w[i:i + chunk], dtype=np.float64)[:, None] * b.reshape(len(b), -1) ** 2))
            nel += int(b.size)
        per.append(tot / max(nel, 1))
    return float(np.mean(per))


def model_dir(models, name):
    return os.path.join(models, name)


def train_stage(name, root, models, fit_splits, stop_splits, column, arch, epochs, lr, seed, init, parent=None,
                consts=None, log=sys.stdout, stop_after=None, extra=None):
    """one fit: records -> memmaps (train / stop sets) -> train.fit (unchanged) -> models.save_net.  init 'fresh' (build,
    seed) | 'warm' (parent = (params, consts, info): its weights and constants).  An existing complete model of the same
    name is returned as is.  Returns (net, manifest) or (None, None) when stop_after left the fit early."""
    from ml3d.g7 import train as T
    d = model_dir(models, name)
    if os.path.exists(os.path.join(d, "manifest.json")) and Mo.load_manifest(d).get("complete") is True:
        print("n2v2 %s: complete model exists; nothing to do" % name, file=log, flush=True)
        return Mo.load_net(d), Mo.load_manifest(d)
    tr, n_tr = select(root, fit_splits, column)
    va, n_va = select(root, stop_splits, column)
    if not tr:
        raise SystemExit("REFUSED: %s: no usable training records in %s (%d read)" % (name, fit_splits, n_tr))
    if not va:
        raise SystemExit("REFUSED: %s: no usable early-stopping records in %s (%d read)" % (name, stop_splits, n_va))
    own = consts_of(tr)
    if consts is None:
        consts = own
    mm = os.path.join(models, "_memmap", name)
    X, Y, w = build_memmap(mm, "fit", tr, consts, column)
    Xv, Yv, wv = build_memmap(mm, "stop", va, consts, column)
    wm = float(np.mean(w))
    G = {int(X.shape[-1]): (X, Y, (w / wm).astype(np.float32))}
    Gv = {int(Xv.shape[-1]): (Xv, Yv, (wv / wm).astype(np.float32))}
    net = Mo.build("N2", arch, 23, 5, d=3, seed=seed, name=name)
    if init == "warm":
        Pw = parent[0]
        if [tuple(np.shape(a)) for W_, b_ in Pw for a in (W_, b_)] != \
                [tuple(np.shape(a)) for W_, b_ in net.params for a in (W_, b_)]:
            raise SystemExit("REFUSED: %s: the parent has another shape" % name)
        net.set_params(Pw)
    pv0 = T.net_val_loss(net, Gv) if init == "warm" else None
    os.makedirs(os.path.join(d, "state"), exist_ok=True)
    print("n2v2 %s: %s, %d params, %d MAC/cell; fit %d records (%s, %d read), stop %d (%s, %d read); column %s; init %s; "
          "lr %g epochs %d" % (name, arch, net.meta["params"], net.macs_per_point(), len(tr), fit_splits, n_tr, len(va),
                               stop_splits, n_va, column, init, lr, epochs), file=log, flush=True)
    keep_digest = T._digest                                       # in-process, this call only (train.py unchanged)
    T._digest = digest_v2
    try:
        r = T.fit(net, G, Gv, epochs, lr=lr, seed=seed, log=log, state_path=os.path.join(d, "state", "fit_state.pkl"),
                  stop_after=stop_after, parent_sha=(parent[2]["weights_sha256"] if parent else None), init_kind=init)
    finally:
        T._digest = keep_digest
    if r is None:
        return None, None
    best, ep, hist = r
    zv = zero_val(Gv)
    meta = dict(kind="N2", arch=arch, cin=23, cout=5, features_version=F.FEATURES_VERSION, channels=F.N2_CHANNELS,
                consts=(np.asarray(consts[0]).tolist(), np.asarray(consts[1]).tolist()),
                consts_own=(own[0].tolist(), own[1].tolist()), macs_per_point=net.macs_per_point(), variant="picard",
                target=column + " (spec NN2_RETRAIN_V2 C2), s = max(q,1e-3) max|d_k| per field",
                loss="mse weighted by min(1, max(q,1e-2)), normalised by the fit set's mean",
                data=dict(root=root, fit=list(fit_splits), stop=list(stop_splits), n_fit=len(tr), n_stop=len(va),
                          n_read_fit=n_tr, n_read_stop=n_va, column=column, kmax=NM.KMAX,
                          loop=any(s.endswith("_loop") for s in fit_splits),
                          per_case_fit={c: sum(1 for _f, s in tr if s["case"] == c) for c in sorted(set(s["case"] for _f, s in tr))},
                          kinds_fit={k: sum(1 for _f, s in tr if s["v2kind"] == k) for k in V.KINDS}),
                best_val=best, best_epoch=ep, zero_net_val=zv, history=hist, epochs=epochs, seed=seed, init_kind=init,
                warm_start=(dict(parent[2], parent_val_epoch0=pv0) if parent else None),
                optimizer=dict(name="Adam (torch semantics, ml3d/g7/train.fit)", lr=lr, weight_decay=1e-6),
                schedule=dict(name="StepLR", step_size=max(epochs // 3, 1), gamma=T.GAMMA), batch=32, patience=40,
                names=dict(KMAX=NM.KMAX, ELIG_GATE=NM.ELIG_GATE, DROP_K=NM.DROP_K, TOL_FACTOR=NM.TOL_FACTOR,
                           ACCEPT_FACTOR=NM.ACCEPT_FACTOR, HOLDOUT=NM.HOLDOUT_RUNGS, N_WINDOWS=NM.N_WINDOWS),
                spec="NN2_RETRAIN_V2 v0.1", complete=True, date=time.strftime("%Y-%m-%d %H:%M"), **(extra or {}))
    Mo.save_net(d, net, meta)
    print("n2v2 %s: best val %.4e at epoch %d (zero net %.4e; EV0_w %.3f)%s; saved %s" % (
        name, best, ep, zv, 1 - best / zv if zv > 0 else float("nan"),
        "" if pv0 is None else "; parent at epoch 0 %.4e" % pv0, d), file=log, flush=True)
    return net, Mo.load_manifest(d)


def warm_parent(d):
    """(params, consts, info) of a complete model (its weights sha checked against its manifest)"""
    m = Mo.load_manifest(d)
    with open(os.path.join(d, "weights.pkl"), "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest()
    if m.get("complete") is not True or m.get("weights_sha256") != got:
        raise SystemExit("REFUSED: parent %s: complete %r, weights sha %s vs manifest %s" % (
            d, m.get("complete"), got, m.get("weights_sha256")))
    return Mo.load_params(d), (np.asarray(m["consts"][0]), np.asarray(m["consts"][1])), dict(
        parent=d, weights_sha256=got, parent_best_val=m.get("best_val"))


def train_out(root, models, name, column=NM.TARGET_COLUMN, arch=NM.ARCH, epochs=NM.EPOCHS, log=sys.stdout,
              stop_after=None):
    from ml3d.g7 import train as T
    return train_stage(name, root, models, [NM.FIT_SPLIT], [NM.STOP_SPLIT], column, arch, epochs, T.LR, NM.SEED, "fresh", log=log,
                       stop_after=stop_after, extra=dict(round="out of loop"))


def train_in(root, models, name, parent_dir, column=NM.TARGET_COLUMN, arch=NM.ARCH, epochs=NM.EPOCHS, log=sys.stdout,
             stop_after=None):
    """the round "data with the parent net in the loop, supervised" (A7; DAgger-style; C5: the unrolled variant is not
    built): fit = train + train_loop, stop = select + select_loop (never a test split); warm from the out-of-loop net with its constants, lr / 3, epochs / 2; the parent's epoch-0 val on the same
    stop set is recorded; warm best >= parent -> a fresh-init run (full recipe, own constants) and train.select_after_
    fallback (unchanged); the selected model is written as <name> with 'selection'."""
    from ml3d.g7 import train as T
    par = warm_parent(parent_dir)
    fit_s, stop_s = ["train", "train_loop"], ["select", "select_loop"]
    _, wm = train_stage(name + "_warm", root, models, fit_s, stop_s, column, arch, max(epochs // T.WARM_EPOCH_DIV, 1),
                        T.LR / T.WARM_LR_DIV, NM.SEED, "warm", parent=par, consts=par[1], log=log, stop_after=stop_after,
                        extra=dict(round="data with the parent net in the loop, supervised (warm)"))
    if wm is None:
        return None, None
    pv, bv = float(wm["warm_start"]["parent_val_epoch0"]), float(wm["best_val"])
    sel = dict(warm_model=name + "_warm", warm_best_val=bv, parent_val_epoch0=pv, warm_weights_sha256=wm["weights_sha256"],
               gate="warm best val >= parent val at epoch 0 -> fresh-init fallback (record only; v1's rule)")
    src = name + "_warm"
    if bv >= pv:
        _, fm = train_stage(name + "_fresh", root, models, fit_s, stop_s, column, arch, epochs, T.LR, NM.SEED, "fresh",
                            log=log, stop_after=stop_after, extra=dict(round="data with the parent net in the loop, supervised (fresh fallback)"))
        if fm is None:
            return None, None
        which, event, reason = T.select_after_fallback(pv, bv, float(fm["best_val"]))
        sel.update(event=event, selected=which, fresh_best_val=float(fm["best_val"]), reason=reason)
        src = name + ("_fresh" if which == "fresh" else "_warm")
    else:
        sel.update(event=None, selected="warm", reason="warm best val %.6g < parent %.6g" % (bv, pv))
    d = model_dir(models, name)
    sm = Mo.load_manifest(model_dir(models, src))
    sel["selected_weights_sha256"] = sm["weights_sha256"]
    if os.path.exists(os.path.join(d, "manifest.json")) and Mo.load_manifest(d).get("complete") is True:
        if (Mo.load_manifest(d).get("selection") or {}).get("selected_weights_sha256") != sel["selected_weights_sha256"]:
            raise SystemExit("REFUSED: %s exists with another selection (move it aside)" % d)
        return Mo.load_net(d), Mo.load_manifest(d)
    net = Mo.load_net(model_dir(models, src))
    meta = {k: v for k, v in sm.items() if k not in ("weights_sha256", "name")}
    meta.update(selection=sel, round="data with the parent net in the loop, supervised (DAgger-style); NOT unrolled (spec C5)")
    Mo.save_net(d, net, meta)
    print("n2v2 %s: selected %s (%s)" % (name, src, sel["reason"]), file=log, flush=True)
    return net, Mo.load_manifest(d)
