"""il_train.py -- in-loop round 1 (Sanaa 12 Nov, spec s5 / s8b-c / s9) trainer entry over n2v2_train (no n2v2* file is
edited; its functions are imported and, where a 4-constant assumption is hard-coded, wrapped in-process here).

Records (spec s5):
  * the in-loop records (one per gated net call, il_rec) of every root in IL_RECORDS_LOOP, all thirds of the window, AND
  * all 2,608 stored out-of-loop records (IL_RECORDS_OUT, every split folder incl. the old test / select ones and the
    late window).
  Records from different generating nets and from the net-off base set MERGE by design: each record keeps its net sha
  (net_sha_of; 'none' = net off), written per row into the memmap ids and counted per sha in the manifest.  No combine
  step, no mixed-net refusal.
Split (spec s5, s8b): by WHOLE STEP.  Step key = (case, N, step) -- every pass of a step (its full-step attempt and all
  its pieces) has the same key, so they land in one set.  Select set = steps with step % IL_SELECT_EVERY ==
  IL_SELECT_OFFSET (default every 5th step, offset 0), over the whole window; every other step = fit.  The old split
  labels (train / select / test_rung / test_both) are ignored (s8f: no held-out step count in round 1).
Eligibility (selection on inputs only, s4): structural only -- format n2v2-record-4, usable, the target column present,
  k <= KMAX, a q_phi (q_select) for the weight, the 3 extra inputs buildable exactly.  In-loop records: no other filter
  (the generator's gate is the selection).  Out-of-loop records: IL_OOL_FILTER round1 (default, Sanaa 12 Nov: plain floor pre-test + member q_phi caps; the
  relative pre-test is not applied: no e_ref stored) | none (structural only) |
  v21 (n2v2_data.train_filter: clean-q gate 0.2 + Picard-floor drop, the old rule).  Every exclusion is counted per reason.
Net: warm start from the EXTENDED unmarked net (il_net.extend of 8ddd6f83): its weights, its 4 constants and its sigma.
  The 3 extra channels are standardised by the mean / std + 1e-12 of the FIT records (the 4 constants' own rule);
  refused if a channel is constant over the fit set (its standardisation would be undefined at run time).
Loss: loss E (n2v2_train: w_q |e - c|_S^2 / |d_k|_S^2, the pinned production solver weights), training loss unchanged.
  SELECTION loss (early stopping, best epoch, parent epoch-0 value) = the same functional with the PROJECTION applied
  (each sample's per-field mean of the net output removed = nzm.remove_mean of c, since c_f = sigma_f max|d_f| yhat_f).
Output: <IL_OUT>/models/<IL_NAME> (unmarked, cin 26) and <IL_NAME>_zm (nzm.stamp_dir: the projected run-time copy).

Usage: python il_train.py train   (env: see ENV below)     python il_train.py list   (no jax: counts only)"""
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
for _p in (os.path.join(S5, "nn2_lock2", "code"), os.path.join(S5, "nn2_retrain_v2", "code"), SI, CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import il_net as IN  # noqa: E402
import n2v2_names as NM  # noqa: E402
import n2v2_data as V  # noqa: E402
import n2v2_train as TR  # noqa: E402
import nzm  # noqa: E402
from ml3d.g7 import models as Mo  # noqa: E402

ENV = ("IL_RECORDS_OUT", "IL_RECORDS_LOOP", "IL_PARENT", "IL_PARENT_SHA256", "IL_OUT", "IL_NAME", "IL_EPOCHS", "IL_LR",
       "IL_SELECT_EVERY", "IL_SELECT_OFFSET", "IL_OOL_FILTER", "IL_COLUMN", "N2V2_SOLVER_WEIGHTS",
       "N2V2_SOLVER_WEIGHTS_SHA256")
OOL_FILTERS = ("round1", "none", "v21")
# round 1 (Sanaa 12 Nov) on the STORED out-of-loop records: drop where a plain pre-test would have fired, apply the
# member q_phi caps of the generation gate.  Floors = rhem3.PRESETS['g10p'] newton_tol (full) / piece_floor (pieces)
# (test_il_train checks them against rhem3).  The RELATIVE pre-test (full steps, k >= 2, F(q_phi) |d_k| <= theta e_ref)
# is NOT applied: the stored records carry no e_ref (STOP, reported; never guessed).
R1_FLOOR = {"full": 3.0e-10, "piece": 3.0e-10}
R1_QCAP = {"full": (0.2, 2.5), "piece": (0.2, 1.1)}       # lo < q_phi <= hi
NC = 4 + IN.NEXTRA                                                # constant channels: the 4 + the 3 extra
SPLIT_RULE = ("by whole step: key (case, N, step); select iff step %% %d == %d, else fit; every pass of a step "
              "(full attempt + pieces) in one set; old split labels ignored")


class Refused(SystemExit):
    pass


def env(k, dflt=None):
    v = os.environ.get(k)
    return dflt if v in (None, "") else v


# ------------------------------------------------------------------------------------------------ records
def _idx(f):
    m = re.search(r"r_(\d+)\.npz$", f)
    return int(m.group(1)) if m else -1


def list_dir_records(root):
    """[(path, scalars)] of every record folder under root (any layout: a folder with meta.json and r_<i>.npz files),
    folders in sorted order, records by index"""
    out = []
    if not os.path.isdir(root):
        raise Refused("REFUSED: records root %s is not a folder" % root)
    for dp, dns, fns in os.walk(root):
        dns.sort()
        if "meta.json" not in fns and "DONE.json" not in fns:      # a finished folder (assembled run / in-loop solve)
            continue
        have = sorted((x for x in fns if re.match(r"r_\d+\.npz$", x)), key=_idx)
        if "DONE.json" in fns:                                     # an in-loop solve folder: its list is authoritative
            with open(os.path.join(dp, "DONE.json")) as fh:
                dj = json.load(fh)
            lst = [os.path.basename(str(x)) for x in (dj.get("records") or [])]
            if sorted(lst, key=_idx) != have or int(dj.get("n_records", len(lst))) != len(lst):
                raise Refused("REFUSED: %s: DONE.json lists %d records (n_records %s), folder holds %d" % (
                    dp, len(lst), dj.get("n_records"), len(have)))
        for f in have:
            p = os.path.join(dp, f)
            out.append((p, V.read_scalars(p)))
    return out


def net_sha_of(sc):
    """the generating net's weights sha256 of a record; 'none' = made with the net off (the out-of-loop base set)"""
    s = sc.get("net_weights_sha256")
    if s:
        return str(s)
    n = sc.get("net")
    if isinstance(n, dict) and n.get("net_weights_sha256"):
        return str(n["net_weights_sha256"])
    return "none"


def loopified(sc):
    """the scalars n2v2_train reads, with an in-loop record (a net sha) always seen as in-loop (phase 'in'), so the
    nd check (stored nd = |D| in the loop) and q_select (q_gate = q_phi) take their in-loop branch"""
    if net_sha_of(sc) != "none" and not V.is_loop(sc):
        return dict(sc, phase="in")
    return sc


def step_key(sc):
    if sc.get("case") is None or sc.get("N") is None or sc.get("step") is None:
        raise IN.ExtraRefused("record %s: no case / N / step scalar (the whole-step split needs them)" % IN._rid(sc))
    return (str(sc["case"]), int(sc["N"]), int(sc["step"]))


def in_select(sc, every, offset):
    return step_key(sc)[2] % int(every) == int(offset)


def eligible(sc, column, ool_filter):
    """(ok, reason): structural checks + the out-of-loop filter setting (see the module docstring)"""
    s2 = loopified(sc)
    if s2.get("format") != NM.FORMAT:
        return False, "format %s" % s2.get("format")
    if int(s2.get("usable", 0)) != 1 or column not in (s2.get("_arrays") or ()):
        return False, "no %s column" % column
    if int(s2["k"]) > int(NM.KMAX):
        return False, "k > kmax"
    if V.q_select(s2) is None:
        return False, "no q_phi"
    if not V.is_loop(s2) and ool_filter == "round1":
        why = round1_drop(s2)
        if why:
            return False, "round1: " + why
    if not V.is_loop(s2) and ool_filter == "v21":
        ok, why = V.train_filter(s2)
        if not ok:
            return False, "v21 filter: " + why
    try:
        step_key(s2)
        IN.extra_raw_of_scalars(s2)
    except IN.ExtraRefused as ex:
        return False, "extra inputs: %s" % str(ex).split(": ", 1)[-1][:80]
    return True, "ok"


def member_of(sc):
    return "full" if sc.get("v2kind") == "att" else "piece"


def round1_drop(sc):
    """the round-1 drop reason of a stored out-of-loop record ('' = kept): plain floor pre-test |d_k| <= floor nu (nd =
    the stored |d_k|, net off so d = D; nu = the stored 1 + |u^P|), member q_phi cap (q_phi = q_clean)"""
    m = member_of(sc)
    why = []
    nd, nu = sc.get("nd"), sc.get("nu")
    if nd is None or nu is None:
        raise Refused("REFUSED: round1 filter: record %s has no nd / nu" % IN._rid(sc))
    if float(nd) <= R1_FLOOR[m] * float(nu):
        why.append("floor pre-test")
    q = V.q_select(sc)
    lo, hi = R1_QCAP[m]
    if q is None or not (lo < float(q) <= hi):
        why.append("q_phi cap")
    return " + ".join(why)


def cell_of(sc):
    """the s6 cell: flow x member x size (dt, dt/2, ...) x pass (2, 3, >=4) x third of the window"""
    r = int(IN.extra_raw_of_scalars(sc)[2])
    k = int(sc["k"])
    return "%s|%s|%s|%s|third%s" % (sc.get("case"), member_of(sc), "dt" if r == 0 else "dt/%d" % (2 ** r),
                                     "k2" if k == 2 else ("k3" if k == 3 else "k>=4"), sc.get("third"))


def gather(roots_out, roots_loop, column, every=5, offset=0, ool_filter="round1"):
    """the merged record list and its split: dict(fit, stop, excluded, per_source, per_net, steps)"""
    if ool_filter not in OOL_FILTERS:
        raise Refused("REFUSED: IL_OOL_FILTER=%r: one of %s" % (ool_filter, OOL_FILTERS))
    allr = []
    for r in roots_out:
        allr += [(f, sc, "out_of_loop") for f, sc in list_dir_records(r)]
    for r in roots_loop:
        allr += [(f, sc, "in_loop") for f, sc in list_dir_records(r)]
    fit, stop, exc, dcell = [], [], {}, {}
    per_net, per_src = {}, {}
    steps = {"fit": set(), "stop": set()}
    for f, sc, src in allr:
        sha = net_sha_of(sc)
        if src == "out_of_loop" and sha != "none":
            raise Refused("REFUSED: %s under the out-of-loop root carries net sha %s" % (f, sha[:16]))
        if src == "in_loop" and sha == "none":
            raise Refused("REFUSED: %s under an in-loop root carries no net sha" % f)
        ok, why = eligible(sc, column, ool_filter)
        if not ok:
            k_ = "%s | %s" % (src, why)
            exc[k_] = exc.get(k_, 0) + 1
            if why.startswith("round1"):
                c_ = dcell.setdefault(cell_of(sc), {})
                c_[why] = c_.get(why, 0) + 1
            continue
        s2 = dict(loopified(sc), il_net_sha=sha, il_source=src)
        sel = in_select(s2, every, offset)
        (stop if sel else fit).append((f, s2))
        part = "stop" if sel else "fit"
        steps[part].add((src,) + step_key(s2))
        for d_, key in ((per_net, sha), (per_src, src)):
            e = d_.setdefault(key, dict(fit=0, stop=0))
            e[part] += 1
    return dict(fit=fit, stop=stop, excluded=exc, dropped_per_cell=dict(sorted(dcell.items())),
                round1_relative_pretest=("NOT applied: the stored out-of-loop records carry no e_ref (and no theta); "
                                         "STOP reported, not guessed") if ool_filter == "round1" else None,
                per_net=per_net, per_source=per_src, n_read=len(allr),
                n_steps=dict(fit=len(steps["fit"]), stop=len(steps["stop"])),
                split_rule=SPLIT_RULE % (int(every), int(offset)))


def check_split(fit, stop, every, offset):
    """the split invariants: no step key in both sets; every select record has step % every == offset; no fit one"""
    kf = set(step_key(s) for _f, s in fit)
    ks = set(step_key(s) for _f, s in stop)
    bad = []
    if kf & ks:
        bad.append("%d step keys in both sets" % len(kf & ks))
    if any(k[2] % every != offset for k in ks):
        bad.append("a select step off the rule")
    if any(k[2] % every == offset for k in kf):
        bad.append("a fit step on the select rule")
    return bad


# ------------------------------------------------------------------------------------------------ the extra constants
def extra_consts_of(recs):
    """(mu, sd) of the 3 raw extra inputs over these records (mean, std + 1e-12: the 4 constants' rule); refused if a
    channel is constant over the set"""
    R = np.array([IN.extra_raw_of_scalars(sc) for _f, sc in recs], dtype=np.float64)
    if not len(R):
        raise Refused("REFUSED: no fit records")
    mu, sd = R.mean(0), R.std(0)
    if np.any(sd < 1e-6):
        raise Refused("REFUSED: extra input(s) %s constant over the fit set (std %s): their standardisation is undefined"
                      % ([IN.EXTRA_NAMES[i] for i in np.nonzero(sd < 1e-6)[0]], sd.tolist()))
    return mu, sd + 1e-12


class X26(TR.X23):
    """the 26 input channels of a memmap set: base (n, 19, ...) float32 memmap + C (n, 7) standardised constants (the 4
    + the 3 extra), broadcast at indexing.  A subclass of X23 so n2v2_train's prefetch takes the device path (the
    device concat is made channel-count generic by _patch_tr) and digest_v2 hashes (base, C)."""

    def __init__(self, base, C):
        super().__init__(base, C)
        if self.C.shape[1:] != (NC,):
            raise ValueError("X26: C shape %s" % (self.C.shape,))
        self.shape = (len(base), 19 + NC) + tuple(base.shape[2:])

    def __getitem__(self, idx):
        x = np.asarray(self.base[idx], dtype=np.float32)
        c = np.asarray(self.C[idx], dtype=np.float32)
        if x.ndim == self.ndim - 1:
            return np.concatenate([x, np.broadcast_to(c[:, None, None, None], (NC,) + x.shape[1:])], axis=0)
        return np.concatenate([x, np.broadcast_to(c[:, :, None, None, None], (len(x), NC) + x.shape[2:])], axis=1)


# ------------------------------------------------------------------------------------------------ in-process patches
def _patch_tr():
    """(1) n2v2_train's device concat: channel-count generic (for C (n, 4) it is the original's exact op); (2) the
    selection functional (loss-E vsum, used by val_loss_overlap only) with the projection.  Idempotent."""
    import jax
    import jax.numpy as jnp
    if not TR._CAT23.get("il_generic"):
        @jax.jit
        def cat(x19, c):
            return jnp.concatenate([x19, jnp.broadcast_to(c[:, :, None, None, None], (x19.shape[0], c.shape[1]) +
                                                          x19.shape[2:])], axis=1)
        TR._CAT23["f"] = cat
        TR._CAT23["il_generic"] = True


def projected_vsum(spec, d, form):
    """loss-E vsum with the projection: sum W (P(yhat) - y)^2, P = minus each (sample, field)'s cell mean"""
    import jax
    import jax.numpy as jnp
    from ml3d.g7 import train as T

    @jax.jit
    def vsum(Pf, a, b, w):
        out = Mo.forward(T._unflat(Pf), a, spec, d, form)
        out = out - jnp.mean(out, axis=tuple(range(2, out.ndim)), keepdims=True)
        return jnp.sum(TR._wexp(w, a) * (out - b) ** 2)
    return vsum


def install_projected_selection(net):
    """n2v2_train.val_loss_overlap (loss E) -> the projected functional for this net's shape (cache key of
    _vsum_fn_w); fit_overlap's training loss is not touched"""
    key = (tuple(tuple(s) for s in net.spec), int(net.d), net.form)
    TR._VSUM_W[key] = projected_vsum(net.spec, net.d, net.form)
    return key


def vchunk_setting():
    """IL_VCHUNK (Sanaa 12 Nov, job 28873864 GPU OOM): the validation chunk of the selection sum (n2v2_train
    val_loss_overlap's vchunk); unset = 256, the n2v2_train default (behaviour unchanged).  Only how the sum is chunked
    changes, never its terms."""
    v = (os.environ.get("IL_VCHUNK") or "").strip()
    if not v:
        return 256
    if not v.isdigit() or int(v) < 1:
        raise Refused("REFUSED: IL_VCHUNK=%r: a positive integer" % v)
    return int(v)


# ------------------------------------------------------------------------------------------------ memmaps
def build_memmap(dst, name, recs, consts4, ex_spec, column, sigma, loss):
    """n2v2_train.build_memmap with C (n, 7) (the 4 constants + the 3 extra) and the per-row net sha in the ids;
    loss E only.  Reused when <name>.json names the same records / constants / column; returns (X26, Y, w, meta)"""
    os.makedirs(dst, exist_ok=True)
    ids = ["%s|%s" % (i_, s["il_net_sha"]) for i_, (_f, s) in zip(TR.ids_of(recs), recs)]
    want = dict(ids_sha=hashlib.sha256("\n".join(ids).encode()).hexdigest(), n=len(ids), column=column,
                consts=[np.asarray(consts4[0]).tolist(), np.asarray(consts4[1]).tolist()],
                extra=[list(ex_spec["mu"]), list(ex_spec["sd"])], sigma=[float(x) for x in sigma], q_input="clean",
                loss_mode="E", loss_rule=NM.LOSS_E_RULE, solver_weights_sha256=loss["weights"]["sha256_all"])
    mp = os.path.join(dst, name + ".json")
    if os.path.exists(mp):
        with open(mp) as fh:
            have = json.load(fh)
        if {k: have.get(k) for k in want} == want:
            return open_memmap(dst, name, have) + (have,)
        os.remove(mp)
    if not recs:
        raise Refused("REFUSED: memmap %s: no records" % name)
    with np.load(recs[0][0], allow_pickle=False) as z:
        sh = tuple(z["x19"].shape[1:])
    X = np.lib.format.open_memmap(os.path.join(dst, name + ".X19.npy"), mode="w+", dtype=np.float32,
                                  shape=(len(recs), 19) + sh)
    Y = np.lib.format.open_memmap(os.path.join(dst, name + ".Y.npy"), mode="w+", dtype=np.float32,
                                  shape=(len(recs), 5) + sh)
    C = np.zeros((len(recs), NC), dtype=np.float32)
    w = np.zeros(len(recs), dtype=np.float32)
    K = np.zeros((len(recs), 5), dtype=np.float64)
    ndr, nloop = [], 0
    for i, (f, sc) in enumerate(recs):
        with np.load(f, allow_pickle=False) as z:
            if tuple(z["x19"].shape[1:]) != sh:
                raise Refused("REFUSED: %s grid %s != %s (one grid per set)" % (f, z["x19"].shape[1:], sh))
            X[i] = np.asarray(z["x19"], dtype=np.float32)
            c4 = (np.asarray(z["raw4_clean"], dtype=np.float64) - np.asarray(consts4[0])) / np.asarray(consts4[1])
            C[i] = np.concatenate([c4, IN.standardise(IN.extra_raw_of_scalars(sc), ex_spec)]).astype(np.float32)
            Y[i] = (np.asarray(z[column], dtype=np.float64) / np.asarray(sigma, dtype=np.float64)[:, None, None, None]
                    ).astype(np.float32)
            c_ = sc.get("case")
            if c_ not in loss["weights"]["w"]:
                raise Refused("REFUSED: loss E: no solver weights for case %r" % c_)
            K[i], _ndx, r_ = TR.loss_weights_of(sc, z["x19"], z["sd"], loss["weights"]["w"][c_], sigma)
            if r_ is None:
                nloop += 1
            else:
                ndr.append(r_)
        w[i] = TR.weight_of(sc)
    X.flush()
    Y.flush()
    del X, Y
    np.save(os.path.join(dst, name + ".w.npy"), w)
    np.save(os.path.join(dst, name + ".C.npy"), C)
    np.save(os.path.join(dst, name + ".K.npy"), K)
    extra = dict(kappa_stats=TR.kappa_stats(K, [s_ for _f, s_ in recs]),
                 nd_check=dict(n_checked=len(ndr), n_in_loop_unchecked=nloop,
                               max_abs_dev=(float(np.max(np.abs(np.asarray(ndr) - 1.0))) if ndr else None)))
    tmp = mp + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(dict(want, ids=ids, shape=list(sh), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra), fh)
    os.replace(tmp, mp)
    with open(mp) as fh:
        meta = json.load(fh)
    return open_memmap(dst, name, meta) + (meta,)


def open_memmap(dst, name, meta):
    X = X26(np.load(os.path.join(dst, name + ".X19.npy"), mmap_mode="r"), np.load(os.path.join(dst, name + ".C.npy")))
    Y = np.load(os.path.join(dst, name + ".Y.npy"), mmap_mode="r")
    w = np.load(os.path.join(dst, name + ".w.npy"))
    if len(X) != meta["n"] or len(Y) != meta["n"] or len(w) != meta["n"]:
        raise ValueError("memmap %s: sizes %d / %d / %d, meta %d" % (name, len(X), len(Y), len(w), meta["n"]))
    return X, Y, w


# ------------------------------------------------------------------------------------------------ the parent
def parent_of(d, expect_sha=None):
    """the extended unmarked parent (il_net.extend): complete, weights sha = manifest (= expect_sha when given), cin 26,
    extra_inputs present, NOT zero-mean marked, the 3 extra first-layer weights zero"""
    m = Mo.load_manifest(d)
    with open(os.path.join(d, "weights.pkl"), "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest()
    why = []
    if m.get("complete") is not True or m.get("weights_sha256") != got:
        why.append("complete %r / weights sha %s vs manifest" % (m.get("complete"), got[:16]))
    if expect_sha and got != expect_sha.strip().lower():
        why.append("weights sha %s != pin %s" % (got[:16], expect_sha[:16]))
    if int(m.get("cin", 0)) != IN.CIN or m.get("extra_inputs") is None or m.get("il_extend") is None:
        why.append("not an il_net extended net (cin %s)" % m.get("cin"))
    if nzm.is_stamped(d) or m.get("net_zero_mean"):
        why.append("zero-mean marked (start from the UNMARKED extended net)")
    if m.get("target_norm") is None:
        why.append("no target_norm")
    P = Mo.load_params(d)
    if not why and np.any(IN.extra_weights(P) != 0):
        why.append("extra first-layer weights not zero")
    if why:
        raise Refused("REFUSED: parent %s: %s" % (d, "; ".join(why)))
    return P, (np.asarray(m["consts"][0]), np.asarray(m["consts"][1])), m, got


# ------------------------------------------------------------------------------------------------ training
def model_dir(out, name):
    """IL_MODEL_DIR (the job's stage4/model) when set, else <out>/models/<name>"""
    return env("IL_MODEL_DIR") or os.path.join(out, "models", name)


def ensure_zm(d):
    """<d>_zm = nzm.stamp_dir(<d>); a partial _zm (killed mid-stamp: not a stamped dir of THIS weights sha) is redone"""
    import shutil
    zd = d + "_zm"
    if os.path.exists(zd):
        ok = nzm.is_stamped(zd)
        if ok:
            zp = Mo.load_manifest(zd).get("zero_mean_parent") or {}
            ok = zp.get("weights_sha256") == Mo.load_manifest(d)["weights_sha256"]
        if ok:
            return zd
        shutil.rmtree(zd)
    nzm.stamp_dir(d, zd)
    return zd


def state_path(d):
    """the fit state: IL_STATE_DIR (shared by stages 4a and 4b) when set, else <model dir>/state"""
    return os.path.join(env("IL_STATE_DIR") or os.path.join(d, "state"), "fit_state.pkl")


def _next_ep(sp):
    """the next epoch of a fit state (0 = none); a finished (patience / all epochs) state counts as unlimited -> the
    fit is called and returns its best normally"""
    import pickle
    if not os.path.exists(sp):
        return 0
    with open(sp, "rb") as fh:
        S = pickle.load(fh)
    return -1 if S.get("done") else int(S["next_ep"])


def best_of_state(sp, net, epochs):
    """stage 4a: the fit stopped by stop_after; the BEST-selection checkpoint of the epochs run so far, from the fit
    state (fit_overlap keeps best = (val, epoch, params) every epoch); net gets those params.  Returns ((best, ep, hist),
    stage record)"""
    import pickle
    from ml3d.g7 import train as T
    with open(sp, "rb") as fh:
        S = pickle.load(fh)
    if S["best"][2] is None:
        raise Refused("REFUSED: %s holds no best checkpoint" % sp)
    net.set_params(T._unflat([np.asarray(a) for a in S["best"][2]]))
    hist = [tuple(h) for h in S["hist"]]
    return (float(S["best"][0]), int(S["best"][1]), hist), dict(
        epochs_run=int(S["next_ep"]), epochs_planned=int(epochs), state=sp,
        rule="best-selection checkpoint of epochs 0..%d of the %d-epoch fit (stage 4a); the fit resumes from this "
             "state to %d epochs (stage 4b)" % (int(S["next_ep"]) - 1, int(epochs), int(epochs)))


def train(roots_out, roots_loop, parent_dir, out, name, epochs, lr, every=5, offset=0, ool_filter="round1",
          column=NM.TARGET_COLUMN, parent_sha=None, seed=NM.SEED, log=sys.stdout, stop_after=None, snapshot=False):
    """the round-1 fit (see the module docstring); returns the saved manifest (None when stop_after left early)"""
    IN.activate()                                                 # bit-identical first layer of the cin-26 net
    _patch_tr()
    d = model_dir(out, name)
    if os.path.exists(os.path.join(d, "manifest.json")) and Mo.load_manifest(d).get("complete") is True:
        ensure_zm(d)                                              # a kill between save and stamp: stamp now
        print("il_train %s: complete model exists; nothing to do" % name, file=log, flush=True)
        return Mo.load_manifest(d)
    loss = TR.loss_setup("E")
    P0, consts4, pm, psha = parent_of(parent_dir, parent_sha)
    g = gather(roots_out, roots_loop, column, every, offset, ool_filter)
    bad = check_split(g["fit"], g["stop"], every, offset)
    if bad:
        raise Refused("REFUSED: split invariants: %s" % bad)
    if not g["fit"] or not g["stop"]:
        raise Refused("REFUSED: fit %d / select %d records" % (len(g["fit"]), len(g["stop"])))
    mu, sd = extra_consts_of(g["fit"])
    ex_spec = IN.extra_spec(mu, sd, how="mean / std + 1e-12 of the %d fit records (il_train)" % len(g["fit"]))
    sigma = np.asarray(pm["target_norm"]["sigma"], dtype=np.float64)
    mm = os.path.join(out, "_memmap", name)
    X, Y, w, mfit = build_memmap(mm, "fit", g["fit"], consts4, ex_spec, column, sigma, loss)
    Xv, Yv, wv, mstop = build_memmap(mm, "stop", g["stop"], consts4, ex_spec, column, sigma, loss)
    wm = float(np.mean(w))
    WE = ((np.asarray(w, dtype=np.float64) / wm)[:, None] * TR.open_K(mm, "fit", len(w))).astype(np.float32)
    WEv = ((np.asarray(wv, dtype=np.float64) / wm)[:, None] * TR.open_K(mm, "stop", len(wv))).astype(np.float32)
    if not (np.all(np.isfinite(WE)) and np.all(np.isfinite(WEv))):
        raise Refused("REFUSED: loss E weights not finite")
    G = {int(X.shape[-1]): (X, Y, WE)}
    Gv = {int(Xv.shape[-1]): (Xv, Yv, WEv)}
    net = Mo.load_net(parent_dir)
    net.set_params(P0)
    install_projected_selection(net)
    vchunk = vchunk_setting()
    pv0 = TR.net_val_loss_w(net, Gv, vchunk=vchunk)               # projected: the parent's epoch-0 selection value
    zv = TR.zero_val(Gv)
    print("il_train %s: parent %s (sha %s, cin %d); fit %d records / %d steps, select %d / %d (%s); per net %s; per "
          "source %s; excluded %s" % (name, parent_dir, psha[:16], IN.CIN, len(g["fit"]), g["n_steps"]["fit"],
                                      len(g["stop"]), g["n_steps"]["stop"], g["split_rule"], g["per_net"],
                                      g["per_source"], g["excluded"]), file=log, flush=True)
    print("il_train %s: extra inputs mu %s sd %s; loss E (training unprojected; selection projected); parent epoch-0 "
          "selection %.6e, zero net %.6e; lr %g epochs %d; vchunk %d" % (name, mu.tolist(), sd.tolist(), pv0, zv, lr,
                                                                         epochs, vchunk),
          file=log, flush=True)
    sp = state_path(d)
    os.makedirs(os.path.dirname(sp), exist_ok=True)
    r = None
    if snapshot and stop_after is not None and _next_ep(sp) > int(stop_after):
        print("il_train %s: the state already holds epochs 0..%d (>= the stage's %d): no further epoch" % (
            name, _next_ep(sp) - 1, int(stop_after)), file=log, flush=True)   # a requeued 4a never runs an extra epoch
    else:
        r = TR.fit_overlap(net, G, Gv, epochs, lr=lr, seed=seed, log=log, state_path=sp,
                           stop_after=stop_after, parent_sha=psha, init_kind="warm", loss_e=True, vchunk=vchunk)
    stage = None
    if r is None:                                                 # stop_after: the best of the epochs run so far
        if not snapshot:
            return None
        r, stage = best_of_state(sp, net, epochs)
    best, ep, hist = r
    if not (math.isfinite(best) and math.isfinite(zv)):
        raise Refused("REFUSED: best val %r / zero val %r not finite; nothing saved" % (best, zv))
    meta = {k: v for k, v in pm.items() if k not in ("weights_sha256", "name", "framework", "il_extend", "extra_inputs",
                                                     "history", "best_val", "best_epoch", "zero_net_val", "warm_start",
                                                     "selection", "loss_share", "data", "date")}
    meta.update(
        extra_inputs=ex_spec, il_parent=dict(dir=os.path.abspath(parent_dir), weights_sha256=psha,
                                             extend=pm.get("il_extend")),
        loss_E=dict(mode="E", rule=NM.LOSS_E_RULE, formula=NM.LOSS_E_FORMULA, weights_files=loss["weights"]["files"],
                    weights_sha256=loss["weights"]["sha256"], weights_sha256_all=loss["weights"]["sha256_all"],
                    training="loss E, unprojected (n2v2_train.fit_overlap, unchanged)",
                    selection="loss E with the projection (each sample's per-field mean of the output removed) on the "
                              "select set; best epoch = its minimum", wm=wm,
                    kappa_stats_fit=mfit.get("kappa_stats"), kappa_stats_stop=mstop.get("kappa_stats"),
                    nd_check_fit=mfit.get("nd_check"), nd_check_stop=mstop.get("nd_check")),
        data=dict(records_out=list(roots_out), records_loop=list(roots_loop), n_read=g["n_read"], n_fit=len(g["fit"]),
                  n_stop=len(g["stop"]), n_steps=g["n_steps"], split_rule=g["split_rule"], per_net=g["per_net"],
                  per_source=g["per_source"], excluded=g["excluded"], ool_filter=ool_filter, column=column,
                  dropped_per_cell=g["dropped_per_cell"], round1_relative_pretest=g["round1_relative_pretest"],
                  merge="records of different generating nets and of the net-off base set merged by design; each row's "
                        "net sha in the memmap ids"),
        il_stage=stage or dict(epochs_run=len(hist), epochs_planned=epochs, rule="the fit ended (all epochs or patience)",
                               state=sp),
        best_val=best, best_epoch=ep, zero_net_val=zv, parent_val_epoch0=pv0, history=hist, epochs=epochs, lr=lr,
        seed=seed, init_kind="warm", round="in-loop round 1 (il_train)", complete=True,
        date=time.strftime("%Y-%m-%d %H:%M"), gpu_determinism=TR.xla_record())
    Mo.save_net(d, net, meta)
    ensure_zm(d)
    print("il_train %s: SELECTION ONLY: best projected val %.4e at epoch %d (parent epoch 0 %.4e, zero net %.4e); saved "
          "%s and %s_zm" % (name, best, ep, pv0, zv, d, d), file=log, flush=True)
    return Mo.load_manifest(d)


def main(argv):
    from ml3d.g7 import train as T
    cmd = argv[1] if len(argv) > 1 else "train"
    ro = [x for x in (env("IL_RECORDS_OUT") or "").split() if x]
    rl = [x for x in (env("IL_RECORDS_LOOP") or "").split() if x]
    if not rl and env("IL_JOB"):                                  # default: the job's stage-2 records
        rl = [os.path.join(env("IL_JOB"), "stage2", "records")]
        os.environ["IL_RECORDS_LOOP"] = rl[0]
    every, offset = int(env("IL_SELECT_EVERY", 5)), int(env("IL_SELECT_OFFSET", 0))
    col, oolf = env("IL_COLUMN", NM.TARGET_COLUMN), env("IL_OOL_FILTER", "round1")
    if cmd == "list":
        g = gather(ro, rl, col, every, offset, oolf)
        print(json.dumps(dict(n_read=g["n_read"], n_fit=len(g["fit"]), n_stop=len(g["stop"]), n_steps=g["n_steps"],
                              per_net=g["per_net"], per_source=g["per_source"], excluded=g["excluded"],
                              dropped_per_cell=g["dropped_per_cell"],
                              round1_relative_pretest=g["round1_relative_pretest"], split_rule=g["split_rule"], split_bad=check_split(g["fit"], g["stop"], every, offset)),
                         indent=1))
        return 0
    if cmd != "train":
        raise SystemExit("usage: il_train.py train | list")
    for k in ("IL_RECORDS_OUT", "IL_RECORDS_LOOP", "IL_PARENT", "IL_PARENT_SHA256", "IL_OUT", "IL_NAME"):
        if not env(k):
            raise Refused("REFUSED: %s not set (a required job input)" % k)
    epochs = int(env("IL_EPOCHS", max(NM.EPOCHS // T.WARM_EPOCH_DIV, 1)))
    lr = float(env("IL_LR", T.LR / T.WARM_LR_DIV))
    so = env("IL_STOP_AFTER")
    wf = env("IL_WAIT_FOR")                                       # the previous stage's DONE marker (stage scripts)
    if wf:
        wait_done(wf, float(env("IL_WAIT_S", 0)))
    m = train(ro, rl, env("IL_PARENT"), env("IL_OUT"), env("IL_NAME"), epochs, lr, every, offset, oolf, col,
              parent_sha=env("IL_PARENT_SHA256"), stop_after=(int(so) if so else None), snapshot=bool(so))
    dp = env("IL_DONE")
    if m is not None and dp:                                      # the stage's DONE: written LAST (after the model dirs)
        d = model_dir(env("IL_OUT"), env("IL_NAME"))
        done = dict(model=d, model_zm=d + "_zm", weights_sha256=m["weights_sha256"],
                    weights_sha256_zm=Mo.load_manifest(d + "_zm")["weights_sha256"], best_val=m["best_val"],
                    best_epoch=m["best_epoch"], parent_val_epoch0=m["parent_val_epoch0"], zero_net_val=m["zero_net_val"],
                    il_stage=m.get("il_stage"), n_fit=m["data"]["n_fit"], n_stop=m["data"]["n_stop"],
                    per_net=m["data"]["per_net"], excluded=m["data"]["excluded"],
                    dropped_per_cell=m["data"].get("dropped_per_cell"),
                    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        os.makedirs(os.path.dirname(dp), exist_ok=True)
        with open(dp + ".tmp", "w") as fh:
            json.dump(done, fh, indent=1)
        os.replace(dp + ".tmp", dp)
    return 0


def wait_done(p, wait_s):
    """the previous stage's DONE marker: present -> go; absent -> poll up to wait_s seconds, then REFUSED"""
    t0 = time.time()
    while not os.path.isfile(p):
        if time.time() - t0 >= wait_s:
            raise Refused("REFUSED: %s absent (stage 3 not done)" % p)
        time.sleep(30)
    print("il_train: %s present" % p, flush=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
