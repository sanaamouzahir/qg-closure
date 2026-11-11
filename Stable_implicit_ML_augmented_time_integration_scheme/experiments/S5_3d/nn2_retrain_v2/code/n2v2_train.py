"""n2v2_train.py -- training and the one explained-fraction function of NN2 training v2 (spec NN2_RETRAIN_V2 C3, C5, C6,
C7).  The optimiser, the loss, the resume state, the selection rule and the net are ml3d/g7's, imported and unchanged:
train.fit (Adam with torch semantics, StepLR, patience, per-epoch resume state; it takes any array with fancy indexing, so
float32 memmaps), train.record_weight, train.net_val_loss, train.select_after_fallback, models.build / save_net / load_net.
What is new here: the v2 record files (n2v2_data) -> float32 memmaps per split set (built once, resumable), the four
constant channels standardised over exactly the trained records, the on-policy (DAgger-style) round, and ev_table.
jax is imported lazily (training / evaluation only); the memmap builder, the constants and ev_sums are numpy."""
import hashlib
import json
import math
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


def usable_reason(sc, column, kmax=NM.KMAX):
    """(ok, reason): a trainable (and scored) record: v2.1 format, usable (finite inputs, a fd root), the asked target
    column present, k <= kmax, and n2v2_data.train_filter (items 2-5: a clean same-L q, the gate open on it, above the
    Picard-floor drop)"""
    if sc.get("format") != NM.FORMAT:
        return False, "format %s (want %s)" % (sc.get("format"), NM.FORMAT)
    if int(sc.get("usable", 0)) != 1 or column not in (sc.get("_arrays") or ()):
        return False, "no %s column" % column
    if int(sc["k"]) > int(kmax):
        return False, "k > kmax"
    return V.train_filter(sc)


def usable(sc, column, kmax=NM.KMAX):
    return usable_reason(sc, column, kmax)[0]


def select(root, splits, column, cases=None, tally=None):
    """[(path, scalars)] of the usable records of the splits, in iter_records order, and the count read; tally (a dict)
    receives the count per exclusion reason"""
    out, n = [], 0
    for f, sc in V.iter_records(root, splits, cases):
        n += 1
        ok, why = usable_reason(sc, column)
        if ok:
            out.append((f, sc))
        elif tally is not None:
            tk = "%s | %s | kband %s" % (why, sc.get("v2kind"), sc.get("k_band"))
            tally[tk] = tally.get(tk, 0) + 1
    return out, n


def kind_counts(recs):
    """{kind: {'n', 'per_k_band', 'per_L_index'}} of selected records: what the fit / stop sets hold per kind"""
    out = {k: dict(n=0, per_k_band={}, per_L_index={}) for k in V.KINDS}
    for _f, sc in recs:
        d_ = out.setdefault(sc.get("v2kind"), dict(n=0, per_k_band={}, per_L_index={}))
        d_["n"] += 1
        for key_, v_ in (("per_k_band", sc.get("k_band")), ("per_L_index", sc.get("L_index"))):
            d_[key_][str(v_)] = d_[key_].get(str(v_), 0) + 1
    return out


Q_INPUTS = ("clean", "legacy")


def raw_key(q_input):
    """item 3: the v2.1 nets are fed log10 of the CLEAN q (raw4_clean); nets A / B / v1 the q they see at run time
    today (raw4, the record's q_in)"""
    if q_input not in Q_INPUTS:
        raise ValueError("q_input %r: one of %s" % (q_input, Q_INPUTS))
    return "raw4_clean" if q_input == "clean" else "raw4"


def consts_of(recs, q_input="clean"):
    """(mu, sd) of the four raw constant channels over exactly these records (= train._consts_n2's rule: mean, std + 1e-12)"""
    C = []
    for f, _sc in recs:
        with np.load(f, allow_pickle=False) as z:
            C.append(np.asarray(z[raw_key(q_input)], dtype=np.float64))
    C = np.array(C, dtype=np.float64)
    if not len(C):
        raise ValueError("no training records")
    return C.mean(0), C.std(0) + 1e-12


def x_of(z, consts, q_input="clean"):
    """the 23 input channels of one record (float32): the 19 stored field channels + the 4 standardised constants as
    constant fields -- exactly features.pass_channels(..., consts, rate=q) cast to float32 (test), q = the clean q
    (q_input 'clean') or the record's q_in ('legacy')"""
    x19 = np.asarray(z["x19"], dtype=np.float32)
    c = (np.asarray(z[raw_key(q_input)], dtype=np.float64) - np.asarray(consts[0])) / np.asarray(consts[1])
    cc = np.broadcast_to(c.astype(np.float64)[:, None, None, None], (4,) + x19.shape[1:]).astype(np.float32)
    return np.concatenate([x19, cc], axis=0)


def weight_of(sc):
    """item 2: the training weight before normalisation, train.record_weight's rule min(1, max(q, 1e-2)) on the CLEAN
    q (a record without one is never here: usable_reason); q = n2v2_data.q_select (Sanaa 11 Nov: q_gate = q_Phi on in-loop
    records, q_clean out of loop)"""
    q = V.q_select(sc)
    if q is None:
        raise ValueError("weight_of: no clean q (the record should have been excluded)")
    return float(min(1.0, max(float(q), 1e-2)))


# ------------------------------------------------------------------------------------------------ loss E (11 Nov)
class LossRefused(SystemExit):
    """a loss-E input or record refused (the run stops; nothing is trained)"""


def loss_mode():
    """N2V2_LOSS (job input): 'A' (default; today's loss bit for bit) | 'E' (the solver's measure relative to |d_k|_S)"""
    v = (os.environ.get("N2V2_LOSS") or NM.LOSS_DEFAULT).strip().upper()
    if v not in NM.LOSS_MODES:
        raise LossRefused("REFUSED: N2V2_LOSS=%r: one of %s" % (v, NM.LOSS_MODES))
    return v


def solver_weights():
    """the solver's production norm weights per case (loss E): N2V2_SOLVER_WEIGHTS = a folder of norm_check_<case>.json
    written by nn2_highq_inv/hq_scheme.py from the production problem (sch.p.w of g10p.make_scheme, the norm the stop rule
    and the generator's nd read), N2V2_SOLVER_WEIGHTS_SHA256 = 'case=sha256,case=sha256' (every file pinned).  Refused
    unless every pinned file exists with its sha, names its case, was read from the production wrapper (norm_fn), has w
    of shape (5,1,1,1) constant within each field, and agrees with the independent least-squares weights to 1e-6.
    Never hard-coded.  Returns dict(w={case: (5,) float64}, files, sha256, sha256_all, source)."""
    d = (os.environ.get("N2V2_SOLVER_WEIGHTS") or "").strip()
    pins = (os.environ.get("N2V2_SOLVER_WEIGHTS_SHA256") or "").strip()
    if not d or not os.path.isdir(d):
        raise LossRefused("REFUSED: loss E: N2V2_SOLVER_WEIGHTS=%r is not a folder of norm_check_<case>.json" % d)
    pin = {}
    for item in [x for x in pins.split(",") if x.strip()]:
        if "=" not in item:
            raise LossRefused("REFUSED: loss E: N2V2_SOLVER_WEIGHTS_SHA256 entry %r is not case=sha256" % item)
        c, s = item.split("=", 1)
        s = s.strip().lower()
        if len(s) != 64 or any(ch not in "0123456789abcdef" for ch in s):
            raise LossRefused("REFUSED: loss E: pin %r is not a full sha256" % item)
        pin[c.strip()] = s
    if not pin:
        raise LossRefused("REFUSED: loss E: N2V2_SOLVER_WEIGHTS_SHA256 is not set (every weights file must be pinned)")
    out, files, shas = {}, {}, {}
    for c, s in sorted(pin.items()):
        p = os.path.join(d, "norm_check_%s.json" % c)
        if not os.path.isfile(p):
            raise LossRefused("REFUSED: loss E: no %s" % p)
        with open(p, "rb") as fh:
            raw = fh.read()
        got = hashlib.sha256(raw).hexdigest()
        if got != s:
            raise LossRefused("REFUSED: loss E: %s sha256 %s != pin %s" % (p, got[:16], s[:16]))
        j = json.loads(raw.decode())
        if set(j) != {c}:
            raise LossRefused("REFUSED: loss E: %s holds cases %s, want exactly %s" % (p, sorted(j), c))
        e = j[c]
        w = np.asarray(e.get("w_per_field"), dtype=np.float64)
        spread = np.asarray(e.get("w_spread_within_field"), dtype=np.float64)
        rel = np.asarray(e.get("rel_diff"), dtype=np.float64)
        why = []
        if e.get("norm_fn") != NM.SOLVER_NORM_FN:
            why.append("norm_fn %r != %r" % (e.get("norm_fn"), NM.SOLVER_NORM_FN))
        if list(e.get("w_shape") or []) != [5, 1, 1, 1]:
            why.append("w_shape %s" % e.get("w_shape"))
        if w.shape != (5,) or not np.all(np.isfinite(w)) or not np.all(w > 0):
            why.append("w_per_field %s" % (w.tolist(),))
        if spread.shape != (5,) or np.any(spread != 0.0):
            why.append("w not constant within a field (%s)" % (spread.tolist(),))
        if rel.shape != (5,) or not np.all(np.isfinite(rel)) or float(np.max(rel)) > NM.SOLVER_W_RELDIFF_MAX:
            why.append("production vs least-squares rel diff %s > %g" % (rel.tolist(), NM.SOLVER_W_RELDIFF_MAX))
        if why:
            raise LossRefused("REFUSED: loss E: %s: %s" % (p, "; ".join(why)))
        out[c], files[c], shas[c] = w, os.path.realpath(p), got
    allsha = hashlib.sha256("\n".join("%s=%s" % (c, shas[c]) for c in sorted(shas)).encode()).hexdigest()
    return dict(w=out, files=files, sha256=shas, sha256_all=allsha,
                source="hq_scheme.py norm_check_<case>.json: sch.p.w of the production g10p scheme (%s)" % NM.SOLVER_NORM_FN)


def loss_weights_of(sc, x19, sd, w_case, sigma):
    """loss E for one record: (kappa (5,) float64, nd_x, nd ratio).  |d_k|_S^2 = sum_f w_f^2 sd_f^2 sum_cells x19[f]^2
    (x19 channels 0-4 = d / max|d_f|) from the record's OWN d, never the scalar nd; on an out-of-loop record nd_x must equal
    the stored scalar nd (the generator's sch.p.norm(d)) to ND_CHECK_RTOL, an independent check of the weights (else
    REFUSED: the run stops).  kappa_f = 5N (w_f sigma_f sd_f)^2 / nd_x^2, N = cells, so (1/5N) sum_f kappa_f sum_cells
    (y_f - yhat_f)^2 = |e - c|_S^2 / |d_k|_S^2 for y = e / (sigma sd), c = sigma sd yhat."""
    dh = np.asarray(x19[0:5], dtype=np.float64)
    sd = np.asarray(sd, dtype=np.float64).reshape(5)
    w = np.asarray(w_case, dtype=np.float64).reshape(5)
    sg = np.asarray(sigma, dtype=np.float64).reshape(5)
    ncell = int(np.prod(dh.shape[1:]))
    sq = np.sum(dh.reshape(5, -1) ** 2, axis=1)
    nd2 = float(np.sum(w * w * sd * sd * sq))
    nd_x = float(np.sqrt(nd2)) if nd2 > 0 else 0.0
    if not (np.all(np.isfinite(sd)) and np.all(np.isfinite(sq)) and math.isfinite(nd2) and nd2 > 0):
        raise LossRefused("REFUSED: loss E: record %s: |d_k|_S^2 = %r not finite / not positive" % (_rid(sc), nd2))
    ratio = None
    if not V.is_loop(sc):
        nd = sc.get("nd")
        if nd is None or not (float(nd) > 0):
            raise LossRefused("REFUSED: loss E: out-of-loop record %s has no scalar nd" % _rid(sc))
        ratio = nd_x / float(nd)
        if abs(ratio - 1.0) > NM.ND_CHECK_RTOL:
            raise LossRefused("REFUSED: loss E: record %s: |d_k|_S from its own d %.9e != stored nd %.9e (ratio %.3e): "
                              "the weights are not the solver's for case %s" % (_rid(sc), nd_x, float(nd), ratio,
                                                                                 sc.get("case")))
    kap = 5.0 * ncell * (w * sg * sd) ** 2 / nd2
    if not (np.all(np.isfinite(kap)) and np.all(kap >= 0)):
        raise LossRefused("REFUSED: loss E: record %s: kappa %s not finite" % (_rid(sc), kap.tolist()))
    return kap, nd_x, ratio


def _rid(sc):
    return "%s|%s|N%s|%s|j%s|k%s" % (sc.get("split"), sc.get("case"), sc.get("N"), sc.get("v2kind"), sc.get("j"), sc.get("k"))


def loss_setup(mode=None):
    """None under A (nothing changes); under E dict(mode='E', weights=solver_weights())"""
    mode = mode or loss_mode()
    return None if mode == "A" else dict(mode="E", weights=solver_weights())


def sigma_of(recs, column):
    """item 1: sigma_f = the rms over the TRAINING records and cells of the q-free target column (u* - u_k - d) /
    max|d_k|, per field (floored at SIGMA_MIN); the trained target is column / sigma"""
    ss, n = None, 0
    for f, _sc in recs:
        with np.load(f, allow_pickle=False) as z:
            t = np.asarray(z[column], dtype=np.float64)
        a = np.sum(t.reshape(t.shape[0], -1) ** 2, axis=1)
        ss = a if ss is None else ss + a
        n += int(np.prod(t.shape[1:]))
    if ss is None:
        raise ValueError("sigma_of: no training records")
    return np.maximum(np.sqrt(ss / n), NM.SIGMA_MIN)


def target_norm_of(sigma):
    return {"rule": NM.TARGET_NORM_RULE, "sigma": [float(x) for x in np.asarray(sigma, dtype=np.float64)]}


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


def build_memmap(dst, name, recs, consts, column, sigma=None, loss=None):
    """X19 (n, 19, N, N, N) / Y (n, 5, N, N, N) float32 memmaps + C (n, 4) standardised constants + w (n,) of these
    records, written to <dst>/<name>.*; X = X23(X19, C).  Reused when <name>.json names the same records, constants and
    column (resumable: a kill leaves no json, the rerun rewrites).  Returns (X, Y, w), X19 / Y opened read-only."""
    os.makedirs(dst, exist_ok=True)
    if sigma is None:
        raise ValueError("build_memmap %s: the target needs its train-fitted sigma (item 1)" % name)
    ids = ids_of(recs)
    want = dict(ids_sha=hashlib.sha256("\n".join(ids).encode()).hexdigest(), n=len(ids), column=column,
                consts=[np.asarray(consts[0]).tolist(), np.asarray(consts[1]).tolist()],
                sigma=[float(x) for x in np.asarray(sigma, dtype=np.float64)], q_input="clean")
    if loss is not None:                                          # loss E: K (n, 5) too; A's identity keys unchanged
        want.update(loss_mode="E", loss_rule=NM.LOSS_E_RULE, solver_weights_sha256=loss["weights"]["sha256_all"])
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
    K = np.zeros((len(recs), 5), dtype=np.float64) if loss is not None else None
    ndr, nloop = [], 0
    kill = os.environ.get("N2V2_KILL_IN_MEMMAP")
    for i, (f, sc) in enumerate(recs):
        with np.load(f, allow_pickle=False) as z:
            X[i] = np.asarray(z["x19"], dtype=np.float32)
            C[i] = ((np.asarray(z["raw4_clean"], dtype=np.float64) - np.asarray(consts[0])) /
                    np.asarray(consts[1])).astype(np.float32)
            Y[i] = (np.asarray(z[column], dtype=np.float64) /
                    np.asarray(sigma, dtype=np.float64)[:, None, None, None]).astype(np.float32)
            if K is not None:
                c_ = sc.get("case")
                if c_ not in loss["weights"]["w"]:
                    raise LossRefused("REFUSED: loss E: no solver weights for case %r (record %s)" % (c_, _rid(sc)))
                K[i], _ndx, r_ = loss_weights_of(sc, z["x19"], z["sd"], loss["weights"]["w"][c_], sigma)
                if r_ is None:
                    nloop += 1
                else:
                    ndr.append(r_)
        w[i] = weight_of(sc)
        if kill and i + 1 >= int(kill) and i + 1 < len(recs):
            print("[n2v2] N2V2_KILL_IN_MEMMAP=%s: exit 137 mid-build (restart test)" % kill, flush=True)
            os._exit(137)
    X.flush()
    Y.flush()
    del X, Y
    np.save(os.path.join(dst, name + ".w.npy"), w)
    np.save(os.path.join(dst, name + ".C.npy"), C)
    extra = {}
    if K is not None:
        np.save(os.path.join(dst, name + ".K.npy"), K)
        extra = dict(kappa_stats=kappa_stats(K, [s_ for _f, s_ in recs]),
                     nd_check=dict(rule="|d_k|_S from the record's own d / the stored scalar nd, out-of-loop records; "
                                        "refused beyond %g" % NM.ND_CHECK_RTOL, n_checked=len(ndr), n_in_loop_unchecked=nloop,
                                   max_abs_dev=(float(np.max(np.abs(np.asarray(ndr) - 1.0))) if ndr else None)))
    tmp = mp + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(dict(want, ids=ids, shape=list(sh), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra), fh)
    os.replace(tmp, mp)
    with open(mp) as fh:
        return open_memmap(dst, name, json.load(fh))


def kappa_stats(K, scs):
    """per case and field: min / p1 / median / p99 / max of kappa (record only)"""
    out = {}
    cs = np.array([str(s_.get("case")) for s_ in scs])
    for c in sorted(set(cs.tolist())):
        k = K[cs == c]
        out[c] = {fn: dict(min=float(np.min(k[:, i])), p1=float(np.percentile(k[:, i], 1)),
                           median=float(np.median(k[:, i])), p99=float(np.percentile(k[:, i], 99)),
                           max=float(np.max(k[:, i]))) for i, fn in enumerate(("rho", "mx", "my", "mz", "E"))}
        out[c]["n"] = int(len(k))
    return out


def open_K(dst, name, n):
    """loss E: the (n, 5) float64 kappa of a memmap set"""
    K = np.load(os.path.join(dst, name + ".K.npy"))
    if K.shape != (n, 5) or not np.all(np.isfinite(K)):
        raise LossRefused("REFUSED: loss E: memmap %s: K shape %s / not finite" % (name, K.shape))
    return K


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
    """never pooled: per (split, case, rung, third, kind), per (split, case, rung, kind) and (item 10) per (split, case,
    rung, kind, clean-q band); no row pools rungs, cases or kinds"""
    sp, c = sc.get("split"), sc.get("case")
    kd = sc.get("v2kind")
    qb = NM.q_band(V.q_select(sc))                     # Sanaa 11 Nov: q_Phi on in-loop records
    return ["%s|%s|N%04d|third%s|%s" % (sp, c, int(sc["N"]), sc.get("third"), kd),
            "%s|%s|N%04d|all_thirds|%s" % (sp, c, int(sc["N"]), kd),
            "%s|%s|N%04d|all_thirds|%s|%s" % (sp, c, int(sc["N"]), kd, "q_none" if qb is None else NM.q_band_label(qb))]


EV_RULE = ("ONE score for every net, on the SAME records (n2v2_train.usable_reason: v2.1 records with a clean same-L q, "
           "the gate open on it, above the Picard-floor drop).  Unit: the q-free target t = (u* - u_k - d_k) / max|d_k| "
           "per field; each net's output y is put in that unit by ITS OWN scale: v2.1 nets p = sigma_f y (manifest "
           "target_norm), nets A / B / v1 p = (s / sd) y with s = max(q_in, 1e-3) max|d_k| their legacy scale (the "
           "record's s, written by features.pass_channels).  Inputs: v2.1 nets log10 of the clean q, nets A / B / v1 the "
           "record's q_in (what they are fed at run time today).  EV0 = 1 - sum w|t-p|^2 / sum w|t|^2 (uncentred); EVm = "
           "1 - sum w|t-p|^2 / sum w|t-m|^2 (centred, m = the weighted per-field mean of the group); sums over cells and "
           "fields; weight_w: w = min(1, max(q_clean, 1e-2)); weight_1: w = 1.")


def net_spec(predict, consts, q_input="legacy", target_norm=None):
    """one net for ev_tables: its predict, its OWN constants, the q it is fed ('clean' | 'legacy') and its output
    scale (target_norm {'rule': 'dmax', 'sigma'} for v2.1 nets; None = the legacy s = max(q_in, 1e-3) max|d_k|)"""
    if (target_norm is None) != (q_input == "legacy"):
        raise ValueError("net_spec: a v2.1 net has q_input 'clean' AND a target_norm; a legacy net neither")
    raw_key(q_input)
    return dict(predict=predict, consts=consts, q_input=q_input, target_norm=target_norm)


def net_spec_of_manifest(predict, m):
    """the net_spec of a models manifest: 'target_norm' present -> v2.1 (clean q in, sigma out), else legacy"""
    tn = m.get("target_norm")
    return net_spec(predict, (np.asarray(m["consts"][0]), np.asarray(m["consts"][1])),
                    "clean" if tn is not None else "legacy", tn)


def to_qfree(spec, y, z):
    """a net's raw output y (5, ...) -> the q-free unit of the score (and of the run-time correction c_k / max|d_k|)"""
    y = np.asarray(y, dtype=np.float64)
    if spec["target_norm"] is not None:
        f = np.asarray(spec["target_norm"]["sigma"], dtype=np.float64)
    else:
        f = np.asarray(z["s"], dtype=np.float64) / np.asarray(z["sd"], dtype=np.float64)
    return y * f[:, None, None, None]


def ev_tables(nets, recs, columns, batch=8):
    """THE explained-fraction function (C7, item 10): every net {label: net_spec} (predict(X float32 (b, 23, ...)) ->
    (b, 5, ...); each net with its OWN constants, its own q input and its own output scale, put in one unit by to_qfree)
    on the SAME records [(path, scalars)] for every target column; each record file is read once; a record outside the
    v2.1 population (usable_reason) is skipped for every net alike (counted per reason).  Per (net, column, group): both
    weightings and EV0 (uncentred) / EVm (centred) (ev_final)."""
    for lab, sp_ in nets.items():
        if not isinstance(sp_, dict) or set(sp_) != {"predict", "consts", "q_input", "target_norm"}:
            raise ValueError("ev_tables: net %s is not a net_spec" % lab)
    acc = {}
    skipped = {c: {} for c in columns}
    buf = []
    seen = set()

    def flush():
        if not buf:
            return
        for lab, spec in nets.items():
            X = np.stack([x_of(b[0], spec["consts"], spec["q_input"]) for b in buf])
            P = np.asarray(spec["predict"](X), dtype=np.float64)
            for i, (z_, ys, sc) in enumerate(buf):
                p_ = to_qfree(spec, P[i], z_)[None]
                for col, y in ys.items():
                    for wk, wv in (("w", weight_of(sc)), ("1", 1.0)):
                        s_ = ev_sums(y[None], p_, np.array([wv]))
                        for g in group_keys(sc):
                            acc[(lab, col, g, wk)] = ev_merge(acc.get((lab, col, g, wk)), s_)
        buf.clear()
    for f, sc in recs:
        seen.add((sc.get("split"), sc.get("case"), int(sc["N"]), sc.get("third")))
        ys = {}
        z_, zc = None, None
        for col in columns:
            ok, why = usable_reason(sc, col)
            if not ok:
                wk_ = "%s | %s" % (why, sc.get("v2kind"))
                skipped[col][wk_] = skipped[col].get(wk_, 0) + 1
                continue
            if z_ is None:
                with np.load(f, allow_pickle=False) as z:
                    z_ = {k: np.array(z[k]) for k in ("x19", "raw4", "raw4_clean", "s", "sd")}
                    zc = {c_: np.asarray(z[c_], dtype=np.float64) for c_ in columns if c_ in z.files}
            ys[col] = zc[col]
        if ys:
            buf.append((z_, ys, sc))
        if len(buf) >= batch:
            flush()
    flush()
    out = {}
    for (lab, col, g, wk), S in sorted(acc.items()):
        out.setdefault(lab, {}).setdefault(col, {}).setdefault(g, {})["weight_" + wk] = ev_final(S)
    empty = set()                                                 # every kind x band of every run seen: n = 0 rows
    for sp, c, N_, th in seen:
        for kd in V.KINDS:
            empty.add("%s|%s|N%04d|third%s|%s" % (sp, c, N_, th, kd))
            empty.add("%s|%s|N%04d|all_thirds|%s" % (sp, c, N_, kd))
            for i in range(len(NM.Q_BANDS)):
                empty.add("%s|%s|N%04d|all_thirds|%s|%s" % (sp, c, N_, kd, NM.q_band_label(i)))
    for lab in nets:
        for col in columns:
            tb = out.setdefault(lab, {}).setdefault(col, {})
            for g in empty:
                if g not in tb:
                    tb[g] = {"weight_w": ev_final(None), "weight_1": ev_final(None)}
            out[lab][col] = dict(sorted(tb.items()))
    return dict(tables=out, skipped=skipped, rule=EV_RULE)


def ev_table(spec, recs, column, batch=8):
    """ev_tables for one net_spec and one column: {group: {weight_w, weight_1}}"""
    r = ev_tables({"net": spec}, recs, [column], batch)
    return dict(groups=r["tables"].get("net", {}).get(column, {}), skipped=r["skipped"][column], column=column,
                rule=EV_RULE)


def loss_share(Y, P, w, scs, chunk=16):
    """item 11: the share of the weighted training loss per (kind, clean-q band) = sum over the group of w_i x the
    record's squared error / the whole set's.  Y (n, 5, ...) targets in training units, P the predictions (None = the
    zero net: the data's own loss share), w (n,) the normalised weights, scs the records' scalars.  Returns {group:
    dict(n, loss, share)}; a group never pools kinds."""
    per = {}
    tot = 0.0
    for i0 in range(0, len(scs), chunk):
        yb = np.asarray(Y[i0:i0 + chunk], dtype=np.float64)
        pb = 0.0 if P is None else np.asarray(P[i0:i0 + chunk], dtype=np.float64)
        wb = np.asarray(w[i0:i0 + chunk], dtype=np.float64)
        if wb.ndim == 1:                                          # loss A (unchanged)
            e = np.sum(((yb - pb) ** 2).reshape(len(yb), -1), axis=1) * wb
        else:                                                     # loss E: per-record per-field weights (n, 5)
            e = np.sum(wb * np.sum(((yb - pb) ** 2).reshape(len(yb), yb.shape[1], -1), axis=2), axis=1)
        for j, sc in enumerate(scs[i0:i0 + chunk]):
            qb = NM.q_band(V.q_select(sc))             # Sanaa 11 Nov: q_Phi on in-loop records
            g = "%s|%s" % (sc.get("v2kind"), "q_none" if qb is None else NM.q_band_label(qb))
            d_ = per.setdefault(g, dict(n=0, loss=0.0))
            d_["n"] += 1
            d_["loss"] += float(e[j])
            tot += float(e[j])
    for d_ in per.values():
        d_["share"] = d_["loss"] / tot if tot > 0 else None
    return dict(sorted(per.items()))


def field_rms(Y, P, scs):
    """{case: {field: dict(pred_rms, target_rms, ratio)}} over the records and cells (record only)"""
    out = {}
    cs = np.array([str(s_.get("case")) for s_ in scs])
    for c in sorted(set(cs.tolist())):
        ii = np.nonzero(cs == c)[0]
        yy = np.zeros(5)
        pp = np.zeros(5)
        n = 0
        for i in ii:
            y_ = np.asarray(Y[i], dtype=np.float64).reshape(5, -1)
            p_ = np.asarray(P[i], dtype=np.float64).reshape(5, -1)
            yy += np.sum(y_ * y_, axis=1)
            pp += np.sum(p_ * p_, axis=1)
            n += y_.shape[1]
        out[c] = {fn: dict(pred_rms=float(np.sqrt(pp[k] / n)), target_rms=float(np.sqrt(yy[k] / n)),
                           ratio=(float(np.sqrt(pp[k] / yy[k])) if yy[k] > 0 else None))
                  for k, fn in enumerate(("rho", "mx", "my", "mz", "E"))}
    return out


def predict_set(predict, X, chunk=16):
    """a net's predictions over an X23 / array set, in chunks (float64)"""
    return np.concatenate([np.asarray(predict(np.asarray(X[i:i + chunk])), dtype=np.float64)
                           for i in range(0, len(X), chunk)], axis=0)


def predictor(net):
    """predict(X) for a models.Net: the float32 forward of the run time (models.forward, Precision.HIGHEST), batched"""
    import jax
    import jax.numpy as jnp
    P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in net.params]
    fn = jax.jit(lambda p, x: Mo.forward(p, x, net.spec, net.d, net.form))
    return lambda X: np.asarray(fn(P, jnp.asarray(X, jnp.float32)), dtype=np.float64)


# ------------------------------------------------------------------------------------------------ fit with host overlap
# Speed fix B (10 Nov, Sanaa): train.fit's loop with the host work taken off the GPU's critical path.  The arithmetic
# and the batch order are train.fit's (same rng.permutation per group per epoch, same jitted value_and_grad and Adam
# step, same python-float64 accumulation of the train loss in the same order, same validation functional); only
# (1) where the 23 input channels are built: the 19 field channels go to the device and the 4 constants are broadcast
#     there (an exact copy, in its own jitted function, so the jitted loss / grad sees the same float32 array);
# (2) when the host gathers a batch: a background thread gathers and device_puts the next batches (queue depth
#     PREFETCH) while the GPU works;
# (3) when the loss is pulled: the per-step device scalars are kept and pulled once per epoch (no per-step sync); the
#     host never runs more than LAG steps ahead of the device (a lagged block_until_ready, memory only).
# With deterministic GPU ops ON, fit_overlap == train.fit bit for bit (test_n2v2_fit_overlap.py).
FIT_PATHS = ("overlap", "original")
PREFETCH = 2
LAG = 2


def fit_path():
    """N2V2_FIT_PATH: 'overlap' (default, speed fix B) | 'original' (ml3d/g7/train.fit, the reference)"""
    v = (os.environ.get("N2V2_FIT_PATH") or "overlap").strip().lower()
    if v not in FIT_PATHS:
        raise ValueError("N2V2_FIT_PATH=%r: one of %s" % (v, FIT_PATHS))
    return v


def xla_record():
    """the GPU determinism setting this process runs under (speed fix A): into the model manifest"""
    fl = os.environ.get("XLA_FLAGS") or ""
    return dict(N2V2_DETERMINISTIC=os.environ.get("N2V2_DETERMINISTIC"), XLA_FLAGS=fl,
                deterministic_ops="--xla_gpu_deterministic_ops=true" in fl.split(),
                bitwise_reproducible=("--xla_gpu_deterministic_ops=true" in fl.split()),
                note="deterministic ops off: results are not bit-for-bit reproducible and a resumed fit is not "
                     "exactly the uninterrupted one; losses agree within noise")


_CAT23 = {}


def _cat23():
    """the jitted exact build of the 23 channels on the device: concat(x19, broadcast(c)) -- X23.__getitem__'s bytes"""
    if "f" not in _CAT23:
        import jax
        import jax.numpy as jnp

        @jax.jit
        def cat(x19, c):
            return jnp.concatenate([x19, jnp.broadcast_to(c[:, :, None, None, None], (x19.shape[0], 4) + x19.shape[2:])],
                                   axis=1)
        _CAT23["f"] = cat
    return _CAT23["f"]


def _host_part(A, idx):
    """the host gather of one batch: (x19, c) float32 for an X23, else (the array rows, None)"""
    if isinstance(A, X23):
        return np.asarray(A.base[idx], dtype=np.float32), np.asarray(A.C[idx], dtype=np.float32)
    return np.asarray(A[idx]), None


def _to_dev(A, B, W, idx):
    """one batch on the device: (x23, b, w) -- the same float32 arrays train.fit hands to jnp.asarray"""
    import jax
    x, c = _host_part(A, idx)
    b = np.asarray(B[idx])
    w = np.asarray(W[idx])
    xd, bd, wd_ = jax.device_put(x), jax.device_put(b), jax.device_put(w)
    if c is not None:
        xd = _cat23()(xd, jax.device_put(c))
    return xd, bd, wd_


def _prefetch(A, B, W, idxs, depth=PREFETCH):
    """yields _to_dev(A, B, W, idx) for idx in idxs, IN ORDER, built by one background thread up to depth ahead"""
    import queue
    import threading
    if depth <= 0:
        for idx in idxs:
            yield _to_dev(A, B, W, idx)
        return
    q = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def work():
        try:
            for idx in idxs:
                if stop.is_set():
                    return
                q.put(("ok", _to_dev(A, B, W, idx)))
            q.put(("end", None))
        except BaseException as ex:                                # noqa: BLE001  re-raised in the consumer
            q.put(("err", ex))
    th = threading.Thread(target=work, daemon=True)
    th.start()
    try:
        while True:
            kind, v = q.get()
            if kind == "end":
                return
            if kind == "err":
                raise v
            yield v
    finally:
        stop.set()
        while th.is_alive():                                      # drain so a blocked put can finish
            try:
                q.get_nowait()
            except queue.Empty:
                th.join(0.05)


def _wexp(w, a):
    """loss E (design item d): the record weights broadcast against a (b, 5, N, N, N): w (b,) -> (b, 1, 1, 1, 1),
    w (b, 5) -> (b, 5, 1, 1, 1).  train.fit's w.reshape((-1,) + (1,) * (a.ndim - 1)) turns a (1, 5) chunk into
    (5, 1, 1, 1, 1), which broadcasts against (1, 5, ...) to (5, 5, ...) SILENTLY (batch of 1): never used under E."""
    return w.reshape(tuple(w.shape) + (1,) * (a.ndim - w.ndim))


_VSUM_W = {}


def _vsum_fn_w(spec, d, form):
    """loss E: train._vsum_fn with the per-field weight broadcast _wexp (ml3d/g7/train.py is not edited)"""
    key = (tuple(tuple(s) for s in spec), int(d), form)
    if key not in _VSUM_W:
        import jax
        import jax.numpy as jnp
        from ml3d.g7 import train as T

        @jax.jit
        def vsum(Pf, a, b, w):
            return jnp.sum(_wexp(w, a) * (Mo.forward(T._unflat(Pf), a, spec, d, form) - b) ** 2)
        _VSUM_W[key] = vsum
    return _VSUM_W[key]


def net_val_loss_w(net, Gv, vchunk=256):
    """loss E: train.net_val_loss with per-field weights (the warm parent's epoch-0 value)"""
    import jax.numpy as jnp
    from ml3d.g7 import train as T
    return val_loss_overlap([jnp.asarray(a, jnp.float32) for a in T._flat(net.params)], Gv, net.spec, net.d, net.form,
                            vchunk, loss_e=True)


def val_loss_overlap(Pf, Gv, spec, d, form, vchunk=256, loss_e=False):
    """train.val_loss with the device-built inputs and the prefetch: the same chunks, the same jitted vsum, the same
    python-float accumulation order.  loss_e: the per-field weights (n, 5) of loss E (_vsum_fn_w); the value is then
    mean over the set of (w_q / wm) |e - c|_S^2 / |d_k|_S^2 = the selection metric"""
    from ml3d.g7 import train as T
    vsum = _vsum_fn_w(spec, d, form) if loss_e else T._vsum_fn(spec, d, form)
    per = []
    for A, B, w in Gv.values():
        tot = 0.0
        nel = 0
        sl = [slice(i, i + vchunk) for i in range(0, len(A), vchunk)]
        for s_, (a, b, ww) in zip(sl, _prefetch(A, B, w, sl, depth=1)):
            tot += float(vsum(Pf, a, b, ww))
            nel += int(np.prod(np.shape(B[s_])))
        per.append(tot / max(nel, 1))
    return float(np.mean(per))


def fit_overlap(net, G, Gv, epochs, lr=2e-3, wd=1e-6, batch=32, patience=40, seed=0, log=sys.stdout, vchunk=256,
                state_path=None, stop_after=None, parent_sha=None, init_kind=None, family_exclude=(), digest=None,
                loss_e=False):
    """ml3d/g7/train.fit (same arguments, same returns, same resume state file and cfg) with speed fix B (above).
    digest: the data digest function of the resume cfg (default digest_v2, as train_stage patches train._digest).
    loss_e (11 Nov): the weights are per record AND field (n, 5) = (w_q / wm) kappa_f; broadcast by _wexp (any batch
    size, incl. 1); the resume cfg then carries loss_mode 'E'.  loss_e False = the code path of 1a020498, unchanged."""
    import jax
    import jax.numpy as jnp
    from ml3d.g7 import train as T
    import pickle
    if not G or not sum(len(v[0]) for v in G.values()):
        raise ValueError('fit: empty training set')
    if not Gv or not sum(len(v[0]) for v in Gv.values()):
        raise ValueError('fit: empty validation set (early stopping needs one)')
    rng = np.random.default_rng(seed)
    spec, d, form = net.spec, net.d, net.form

    def loss_fn(Pf, a, b, w):
        out = Mo.forward(T._unflat(Pf), a, spec, d, form)
        return jnp.mean(w.reshape((-1,) + (1,) * (a.ndim - 1)) * (out - b) ** 2)

    def loss_fn_e(Pf, a, b, w):                                   # loss E: (1/(b 5N)) sum W_rf (yhat - y)^2
        out = Mo.forward(T._unflat(Pf), a, spec, d, form)
        return jnp.mean(_wexp(w, a) * (out - b) ** 2)

    for _n, (_A, _B, W_) in list(G.items()) + list(Gv.items()):  # the weights' shape must match the loss
        if np.ndim(W_) != (2 if loss_e else 1):
            raise ValueError("fit_overlap: weights of ndim %d with loss_e=%s" % (np.ndim(W_), loss_e))
    vg = jax.jit(jax.value_and_grad(loss_fn_e if loss_e else loss_fn))
    upd = jax.jit(T._adam_step)

    Pf = [jnp.asarray(a, jnp.float32) for a in T._flat(net.params)]
    Mm = [jnp.zeros_like(a) for a in Pf]
    Vv = [jnp.zeros_like(a) for a in Pf]
    t = 0
    lr_cur = float(lr)
    step_size = max(epochs // 3, 1)
    best = (np.inf, -1, None)
    bad = 0
    hist = []
    ep0 = 0
    done = False
    cfg = dict(epochs=int(epochs), lr=float(lr), wd=float(wd), batch=int(batch), patience=int(patience), seed=int(seed),
               shapes=[list(np.shape(a)) for a in Pf], data=(digest or digest_v2)(G, Gv))
    if parent_sha is not None:
        cfg['parent_weights_sha256'] = str(parent_sha)
    if init_kind is not None:
        cfg['init_kind'] = str(init_kind)
    if family_exclude:
        cfg['family_exclude'] = sorted(map(str, family_exclude))
    if loss_e:                                                    # a loss-A state never resumes under E (and back)
        cfg['loss_mode'] = 'E'
    if state_path is not None and os.path.exists(state_path):
        with open(state_path, 'rb') as fh:
            S = pickle.load(fh)
        if S['cfg'] != cfg:
            raise RuntimeError('fit resume: %s was written under another configuration' % state_path)
        Pf = [jnp.asarray(a) for a in S['P']]
        Mm = [jnp.asarray(a) for a in S['M']]
        Vv = [jnp.asarray(a) for a in S['V']]
        t, lr_cur, bad, hist, ep0, done = S['t'], S['lr'], S['bad'], [tuple(h) for h in S['hist']], S['next_ep'], S['done']
        best = (S['best'][0], S['best'][1], None if S['best'][2] is None else [jnp.asarray(a) for a in S['best'][2]])
        rng.bit_generator.state = S['rng']
        print('  resumed %s at epoch %d (best %s at %d, patience counter %d)' % (state_path, ep0, best[0], best[1], bad),
              file=log, flush=True)

    def save_state(next_ep, fin):
        if state_path is None:
            return
        S = dict(cfg=cfg, P=[np.asarray(a) for a in Pf], M=[np.asarray(a) for a in Mm], V=[np.asarray(a) for a in Vv], t=t,
                 lr=lr_cur, bad=bad, hist=[list(h) for h in hist], next_ep=next_ep, done=fin,
                 best=(best[0], best[1], None if best[2] is None else [np.asarray(a) for a in best[2]]),
                 rng=rng.bit_generator.state)
        tmp = state_path + '.tmp'
        with open(tmp, 'wb') as fh:
            pickle.dump(S, fh, protocol=4)
        os.replace(tmp, state_path)

    for ep in range(ep0, epochs):
        if done:
            break
        t_ep = time.time()
        losses, ns = [], []
        for n, (A, B, W) in G.items():
            perm = rng.permutation(len(A))
            idxs = [perm[i:i + batch] for i in range(0, len(A), batch)]
            for idx, (a, b, w) in zip(idxs, _prefetch(A, B, W, idxs)):
                loss, gr = vg(Pf, a, b, w)
                t += 1
                ss, b2s = T.adam_scalars(t, lr_cur)
                Pf, Mm, Vv = upd(Pf, Mm, Vv, gr, jnp.float32(ss), jnp.float32(b2s), jnp.float32(wd))
                losses.append(loss)
                ns.append(len(idx))
                if len(losses) > LAG:                            # bound the run-ahead (memory); no value is read
                    losses[-1 - LAG].block_until_ready()
        tl = 0.0
        cnt = 0
        for lv, k in zip(jax.device_get(losses), ns):           # train.fit's accumulation, same order, python float64
            tl += float(lv) * k
            cnt += k
        t_tr = time.time() - t_ep
        if (ep + 1) % step_size == 0:
            lr_cur = lr_cur * T.GAMMA
        vl = val_loss_overlap(Pf, Gv, spec, d, form, vchunk, loss_e=loss_e)
        if loss_e and not (math.isfinite(vl) and math.isfinite(tl)):   # finite check (loss E): stop loud
            raise FloatingPointError("fit_overlap (loss E): non-finite loss at epoch %d (train %r, val %r)" % (ep, tl, vl))
        hist.append((ep, tl / max(cnt, 1), vl))
        stop = False
        if vl < best[0] - 1e-12:
            best = (vl, ep, [a for a in Pf])
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                stop = True
        save_state(ep + 1, stop or ep + 1 >= epochs)
        print('  epoch_time %4d %.1f s (train %.1f s, val %.1f s) train %.3e val %.3e' % (
            ep, time.time() - t_ep, t_tr, time.time() - t_ep - t_tr, tl / max(cnt, 1), vl), file=log, flush=True)
        if stop:
            break
        if ep % 10 == 0:
            print('  epoch %4d train %.3e val %.3e' % (ep, tl / max(cnt, 1), vl), file=log, flush=True)
        if stop_after is not None and ep >= stop_after:
            return None
    if best[2] is None:
        raise RuntimeError('fit: no finite validation loss in %d epochs (last: %s); nothing to save' % (len(hist), hist[-1] if hist else None))
    net.set_params(T._unflat([np.asarray(a) for a in best[2]]))
    return best[0], best[1], hist


# ------------------------------------------------------------------------------------------------ training
def zero_val(Gv, chunk=64):
    """train.zero_net_loss's value (mean over grid groups of the group's weighted mse at net output 0), in chunks (the
    unchunked original casts the whole target set to float64)"""
    per = []
    for _n, (_A, B, w) in Gv.items():
        tot, nel = 0.0, 0
        for i in range(0, len(B), chunk):
            b = np.asarray(B[i:i + chunk], dtype=np.float64)
            wb = np.asarray(w[i:i + chunk], dtype=np.float64)
            if wb.ndim == 1:                                      # loss A (unchanged)
                tot += float(np.sum(wb[:, None] * b.reshape(len(b), -1) ** 2))
            else:                                                 # loss E: (n, 5) per-field weights
                tot += float(np.sum(wb[:, :, None] * b.reshape(len(b), b.shape[1], -1) ** 2))
            nel += int(b.size)
        per.append(tot / max(nel, 1))
    return float(np.mean(per))


def model_dir(models, name):
    return os.path.join(models, name)


def train_stage(name, root, models, fit_splits, stop_splits, column, arch, epochs, lr, seed, init, parent=None,
                consts=None, log=sys.stdout, stop_after=None, extra=None, target_norm=None):
    """one fit: records -> memmaps (train / stop sets) -> train.fit (unchanged) -> models.save_net.  init 'fresh' (build,
    seed) | 'warm' (parent = (params, consts, info): its weights and constants).  An existing complete model of the same
    name is returned as is.  Returns (net, manifest) or (None, None) when stop_after left the fit early.
    v2.1: records filtered by usable_reason (clean q, gate on it, floor drop; counted per reason); the target column
    divided by sigma (item 1: fitted on the fit records, or the warm parent's target_norm); inputs with the clean q;
    weights from the clean q; the loss share per (kind, clean-q band) recorded (item 11)."""
    from ml3d.g7 import train as T
    d = model_dir(models, name)
    lmode = loss_mode()                                           # N2V2_LOSS: A (default) | E (refused otherwise)
    if os.path.exists(os.path.join(d, "manifest.json")) and Mo.load_manifest(d).get("complete") is True:
        have = (Mo.load_manifest(d).get("loss_E") or {}).get("mode", "A")
        if have != lmode:
            raise SystemExit("REFUSED: %s: a complete model trained under loss %s exists; this run asks loss %s (use a "
                             "new pool)" % (name, have, lmode))
        print("n2v2 %s: complete model exists; nothing to do" % name, file=log, flush=True)
        return Mo.load_net(d), Mo.load_manifest(d)
    fp = fit_path()
    if lmode == "E" and fp != "overlap":                          # design item f: train.fit's reshape mis-broadcasts
        raise SystemExit("REFUSED: %s: N2V2_FIT_PATH=%s under N2V2_LOSS=E: ml3d/g7/train.fit broadcasts per-field "
                         "weights of a 1-record chunk (1, 5) as (5, 1, 1, 1, 1) against (1, 5, N, N, N) into (5, 5, ...) "
                         "silently; only the overlap path (_wexp) is allowed" % (name, fp))
    lsetup = loss_setup(lmode)                                    # None under A
    ex_tr, ex_va = {}, {}
    tr, n_tr = select(root, fit_splits, column, tally=ex_tr)
    va, n_va = select(root, stop_splits, column, tally=ex_va)
    if not tr:
        raise SystemExit("REFUSED: %s: no usable training records in %s (%d read)" % (name, fit_splits, n_tr))
    if not va:
        raise SystemExit("REFUSED: %s: no usable early-stopping records in %s (%d read)" % (name, stop_splits, n_va))
    own = consts_of(tr)
    if consts is None:
        consts = own
    kc_fit, kc_stop = kind_counts(tr), kind_counts(va)
    for kd in V.KINDS:                                            # review BLOCKER: record only, loud, never a stop
        if kc_fit[kd]["n"] == 0:
            print("== WARN %s: NO %s record in the fit set (%s); the net is trained without them.  At run time a v2.1 "
                  "net acts only on same-L passes (rhem3._is_v21_net), so under L re-formed every full-step pass it "
                  "never acts on full steps; excluded %s" % (name, kd, fit_splits,
                                                              {k_: v_ for k_, v_ in ex_tr.items() if ("| %s |" % kd) in k_}),
                  file=log, flush=True)
    if target_norm is None:                                       # item 1: sigma from the TRAINING records only
        target_norm = target_norm_of(sigma_of(tr, column))
    sigma = np.asarray(target_norm["sigma"], dtype=np.float64)
    mm = os.path.join(models, "_memmap", name)
    X, Y, w = build_memmap(mm, "fit", tr, consts, column, sigma, loss=lsetup)
    Xv, Yv, wv = build_memmap(mm, "stop", va, consts, column, sigma, loss=lsetup)
    wm = float(np.mean(w))
    if lsetup is None:                                            # loss A: unchanged
        G = {int(X.shape[-1]): (X, Y, (w / wm).astype(np.float32))}
        Gv = {int(Xv.shape[-1]): (Xv, Yv, (wv / wm).astype(np.float32))}
    else:                                                         # loss E: W (n, 5) = (w_q / wm) kappa_f, same wm
        K, Kv = open_K(mm, "fit", len(w)), open_K(mm, "stop", len(wv))
        WE = ((np.asarray(w, dtype=np.float64) / wm)[:, None] * K).astype(np.float32)
        WEv = ((np.asarray(wv, dtype=np.float64) / wm)[:, None] * Kv).astype(np.float32)
        if not (np.all(np.isfinite(WE)) and np.all(np.isfinite(WEv))):
            raise SystemExit("REFUSED: %s: loss E weights not finite" % name)
        G = {int(X.shape[-1]): (X, Y, WE)}
        Gv = {int(Xv.shape[-1]): (Xv, Yv, WEv)}
        with open(os.path.join(mm, "fit.json")) as fh_:
            mfit = json.load(fh_)
        with open(os.path.join(mm, "stop.json")) as fh_:
            mstop = json.load(fh_)
    net = Mo.build("N2", arch, 23, 5, d=3, seed=seed, name=name)
    if init == "warm":
        Pw = parent[0]
        if [tuple(np.shape(a)) for W_, b_ in Pw for a in (W_, b_)] != \
                [tuple(np.shape(a)) for W_, b_ in net.params for a in (W_, b_)]:
            raise SystemExit("REFUSED: %s: the parent has another shape" % name)
        net.set_params(Pw)
    pv0 = (T.net_val_loss(net, Gv) if lsetup is None else net_val_loss_w(net, Gv)) if init == "warm" else None
    os.makedirs(os.path.join(d, "state"), exist_ok=True)
    print("n2v2 %s: %s, %d params, %d MAC/cell; fit %d records (%s, %d read), stop %d (%s, %d read); column %s; init %s; "
          "lr %g epochs %d" % (name, arch, net.meta["params"], net.macs_per_point(), len(tr), fit_splits, n_tr, len(va),
                               stop_splits, n_va, column, init, lr, epochs), file=log, flush=True)
    print("n2v2 %s: loss %s%s" % (name, lmode, "" if lsetup is None else " = %s (%s); solver weights %s sha %s; nd check %s" % (
        NM.LOSS_E_FORMULA, NM.LOSS_E_RULE, lsetup["weights"]["files"], lsetup["weights"]["sha256_all"][:16],
        mfit.get("nd_check"))), file=log, flush=True)
    xr = xla_record()
    print("n2v2 %s: fit path %s; deterministic GPU ops %s (N2V2_DETERMINISTIC=%s)" % (
        name, fp, "ON" if xr["deterministic_ops"] else "OFF", xr["N2V2_DETERMINISTIC"]), file=log, flush=True)
    fkw = dict(lr=lr, seed=seed, log=log, state_path=os.path.join(d, "state", "fit_state.pkl"), stop_after=stop_after,
               parent_sha=(parent[2]["weights_sha256"] if parent else None), init_kind=init)
    if fp == "overlap":                                           # speed fix B (10 Nov); same resume cfg as train.fit
        if lsetup is not None:
            fkw["loss_e"] = True
        r = fit_overlap(net, G, Gv, epochs, **fkw)
    else:
        keep_digest = T._digest                                   # in-process, this call only (train.py unchanged)
        T._digest = digest_v2
        try:
            r = T.fit(net, G, Gv, epochs, **fkw)
        finally:
            T._digest = keep_digest
    if r is None:
        return None, None
    best, ep, hist = r
    zv = zero_val(Gv)
    if lsetup is not None and not (math.isfinite(best) and math.isfinite(zv)):
        raise SystemExit("REFUSED: %s: loss E best val %r / zero val %r not finite; nothing saved" % (name, best, zv))
    wfit, wstop = G[int(X.shape[-1])][2], Gv[int(Xv.shape[-1])][2]
    shares = dict(rule="share of the weighted loss per (kind, clean-q band); zero = the targets' own (net output 0)",
                  fit_zero=loss_share(Y, None, wfit, [s_ for _f, s_ in tr]),
                  stop_zero=loss_share(Yv, None, wstop, [s_ for _f, s_ in va]))
    try:                                                          # the trained net's shares (jax; record only)
        pr = predictor(net)
        P_, Pv_ = predict_set(pr, X), predict_set(pr, Xv)
        shares["fit_net"] = loss_share(Y, P_, wfit, [s_ for _f, s_ in tr])
        shares["stop_net"] = loss_share(Yv, Pv_, wstop, [s_ for _f, s_ in va])
        shares["field_rms"] = dict(rule="per case and field: rms of the net output yhat and of the target y (training "
                                        "units); the design's watch on starved fields (loss E: KH rho / mx / E)",
                                   fit=field_rms(Y, P_, [s_ for _f, s_ in tr]), stop=field_rms(Yv, Pv_, [s_ for _f, s_ in va]))
    except Exception as ex:                                       # noqa: BLE001
        shares["net_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
    meta = dict(kind="N2", arch=arch, cin=23, cout=5, features_version=F.FEATURES_VERSION, channels=F.N2_CHANNELS,
                consts=(np.asarray(consts[0]).tolist(), np.asarray(consts[1]).tolist()),
                consts_own=(own[0].tolist(), own[1].tolist()), macs_per_point=net.macs_per_point(), variant="picard",
                target=column + " / sigma: (u* - u_k - d) / (sigma_f max|d_k|_f), q-free (spec NN2_RETRAIN_V2p1 item 1)",
                target_norm=target_norm, q_input="clean",
                q_input_rule="log10 max(q_in_clean, 1e-3): the gate secant of a SAME-L pass pair (items 2-3)",
                loss=("mse weighted by min(1, max(q,1e-2)), q = n2v2_data.q_select (q_clean; q_gate on in-loop records), "
                      "normalised by the fit set's mean (item 2)") if lsetup is None else (
                    "loss E (%s): per record and field (w_q / wm) kappa_f (y - yhat)^2, kappa_f = 5N (w_f sigma_f "
                    "max|d_f|)^2 / |d_k|_S^2, = %s / wm; w_q = min(1, max(q, 1e-2)), q = n2v2_data.q_select, wm = the fit "
                    "set's mean w_q; |d_k|_S from the record's own d; w_f the solver's production norm weights" % (
                        NM.LOSS_E_RULE, NM.LOSS_E_FORMULA)),
                loss_E=(dict(mode="A") if lsetup is None else dict(
                    mode="E", rule=NM.LOSS_E_RULE, formula=NM.LOSS_E_FORMULA, switch="N2V2_LOSS=E",
                    selection="best epoch = min over epochs of the same functional on the stop (select) set",
                    weights_source=lsetup["weights"]["source"], weights_files=lsetup["weights"]["files"],
                    weights_sha256=lsetup["weights"]["sha256"], weights_sha256_all=lsetup["weights"]["sha256_all"],
                    w_per_field={c: v.tolist() for c, v in lsetup["weights"]["w"].items()}, wm=wm,
                    kappa_stats_fit=mfit.get("kappa_stats"), kappa_stats_stop=mstop.get("kappa_stats"),
                    nd_check_fit=mfit.get("nd_check"), nd_check_stop=mstop.get("nd_check"),
                    fit_path_original_refused=True)),
                filters=dict(rule="clean q exists; min(1, q_clean) > %g; |d_k| / nu > %g x %g" % (
                    NM.CLEAN_GATE, NM.FLOOR_DROP_FACTOR, NM.PICARD_FLOOR), excluded_fit=ex_tr, excluded_stop=ex_va,
                    select_rate=dict(out=V.SELECT_RATE_OUT, loop=V.SELECT_RATE_LOOP, rule="Sanaa 11 Nov (settled): "
                                     "filter / weight / q bands on q_Phi (n2v2_data.q_select); the input stays "
                                     "raw4_clean")),
                loss_share=shares,
                data=dict(root=root, fit=list(fit_splits), stop=list(stop_splits), n_fit=len(tr), n_stop=len(va),
                          n_read_fit=n_tr, n_read_stop=n_va, column=column, kmax=NM.KMAX,
                          loop=any(s.endswith("_loop") for s in fit_splits),
                          per_case_fit={c: sum(1 for _f, s in tr if s["case"] == c) for c in sorted(set(s["case"] for _f, s in tr))},
                          kinds_fit={k: sum(1 for _f, s in tr if s["v2kind"] == k) for k in V.KINDS},
                          kind_counts_fit=kc_fit, kind_counts_stop=kc_stop),
                best_val=best, best_epoch=ep, zero_net_val=zv, history=hist, epochs=epochs, seed=seed, init_kind=init,
                warm_start=(dict(parent[2], parent_val_epoch0=pv0) if parent else None),
                optimizer=dict(name="Adam (torch semantics, ml3d/g7/train.fit)", lr=lr, weight_decay=1e-6),
                schedule=dict(name="StepLR", step_size=max(epochs // 3, 1), gamma=T.GAMMA), batch=32, patience=40,
                names=dict(KMAX=NM.KMAX, ELIG_GATE=NM.ELIG_GATE, DROP_K=NM.DROP_K, TOL_FACTOR=NM.TOL_FACTOR,
                           ACCEPT_FACTOR=NM.ACCEPT_FACTOR, HOLDOUT=NM.HOLDOUT_RUNGS, N_WINDOWS=NM.N_WINDOWS),
                fit_path=fp, gpu_determinism=xr,
                spec="NN2_RETRAIN_V2p1 v0.4", complete=True, date=time.strftime("%Y-%m-%d %H:%M"), **(extra or {}))
    Mo.save_net(d, net, meta)
    print("n2v2 %s: SELECTION ONLY (select set, not a result): best val %.4e at epoch %d (zero net %.4e; EV0_w %.3f)%s; "
          "saved %s" % (
        name, best, ep, zv, 1 - best / zv if zv > 0 else float("nan"),
        "" if pv0 is None else "; parent at epoch 0 %.4e" % pv0, d), file=log, flush=True)
    print("n2v2 %s: sigma %s; excluded fit %s / stop %s" % (name, [float("%.4g" % x) for x in sigma], ex_tr, ex_va),
          file=log, flush=True)
    for k_ in ("fit", "stop"):                                     # per-field output scale (design risk: starved fields)
        for c_, fv in ((shares.get("field_rms") or {}).get(k_) or {}).items():
            print("n2v2 %s: field rms %-4s %-8s %s" % (name, k_, c_, "  ".join(
                "%s yhat %.3g / y %.3g" % (fn, v["pred_rms"], v["target_rms"]) for fn, v in fv.items())), file=log, flush=True)
    for k_ in ("fit_zero", "fit_net", "stop_zero", "stop_net"):  # item 11: with every training run
        for g, v in (shares.get(k_) or {}).items():
            print("n2v2 %s: loss share %-9s %-28s n %5d share %s" % (
                name, k_, g, v["n"], "not recorded" if v["share"] is None else "%.4f" % v["share"]), file=log, flush=True)
    return net, Mo.load_manifest(d)


def warm_parent(d):
    """(params, consts, info) of a complete model (its weights sha checked against its manifest)"""
    m = Mo.load_manifest(d)
    with open(os.path.join(d, "weights.pkl"), "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest()
    if m.get("complete") is not True or m.get("weights_sha256") != got:
        raise SystemExit("REFUSED: parent %s: complete %r, weights sha %s vs manifest %s" % (
            d, m.get("complete"), got, m.get("weights_sha256")))
    if m.get("target_norm") is None:
        raise SystemExit("REFUSED: parent %s has no target_norm (not a v2.1 net)" % d)
    return Mo.load_params(d), (np.asarray(m["consts"][0]), np.asarray(m["consts"][1])), dict(
        parent=d, weights_sha256=got, parent_best_val=m.get("best_val"), target_norm=m["target_norm"])


def train_out(root, models, name, column=NM.TARGET_COLUMN, arch=NM.ARCH, epochs=NM.EPOCHS, log=sys.stdout,
              stop_after=None, extra=None):
    """extra (10 Nov): the job inputs (records root, data preset label, data manifest sha) into the model manifest"""
    from ml3d.g7 import train as T
    return train_stage(name, root, models, [NM.FIT_SPLIT], [NM.STOP_SPLIT], column, arch, epochs, T.LR, NM.SEED, "fresh", log=log,
                       stop_after=stop_after, extra=dict(extra or {}, round="out of loop"))


def train_in(root, models, name, parent_dir, column=NM.TARGET_COLUMN, arch=NM.ARCH, epochs=NM.EPOCHS, log=sys.stdout,
             stop_after=None, extra=None):
    """the round "data with the parent net in the loop, supervised" (A7; DAgger-style; C5: the unrolled variant is not
    built): fit = train + train_loop, stop = select + select_loop (never a test split); warm from the out-of-loop net with its constants, lr / 3, epochs / 2; the parent's epoch-0 val on the same
    stop set is recorded; warm best >= parent -> a fresh-init run (full recipe, own input constants) and train.select_after_
    fallback (unchanged); the selected model is written as <name> with 'selection'.  v2.1: warm AND fresh keep the
    parent's target_norm (sigma), so the parent's epoch-0 val and both best vals are in ONE unit (item 1)."""
    from ml3d.g7 import train as T
    par = warm_parent(parent_dir)
    fit_s, stop_s = ["train", "train_loop"], ["select", "select_loop"]
    _, wm = train_stage(name + "_warm", root, models, fit_s, stop_s, column, arch, max(epochs // T.WARM_EPOCH_DIV, 1),
                        T.LR / T.WARM_LR_DIV, NM.SEED, "warm", parent=par, consts=par[1], log=log, stop_after=stop_after,
                        target_norm=par[2]["target_norm"],
                        extra=dict(extra or {}, round="data with the parent net in the loop, supervised (warm)"))
    if wm is None:
        return None, None
    pv, bv = float(wm["warm_start"]["parent_val_epoch0"]), float(wm["best_val"])
    sel = dict(warm_model=name + "_warm", warm_best_val=bv, parent_val_epoch0=pv, warm_weights_sha256=wm["weights_sha256"],
               gate="warm best val >= parent val at epoch 0 -> fresh-init fallback (record only; v1's rule)")
    src = name + "_warm"
    if bv >= pv:
        _, fm = train_stage(name + "_fresh", root, models, fit_s, stop_s, column, arch, epochs, T.LR, NM.SEED, "fresh",
                            log=log, stop_after=stop_after, extra=dict(extra or {}, round="data with the parent net in the loop, supervised (fresh fallback)"),
                            target_norm=par[2]["target_norm"])   # the parent's sigma: the three val losses share units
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
