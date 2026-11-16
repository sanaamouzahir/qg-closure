"""il_train2.py -- in-loop ROUND 2 trainer (Sanaa 13 Nov night order: warm start from the 60-epoch in-loop net).
NEW entry beside il_train.py (no existing file edited; il_train / n2v2_train functions imported and reused).

What differs from il_train.train (each a declared option; defaults = il_train's behaviour where one exists):
  1. WARM PARENT = the 60-epoch round-1 net (unmarked dir, cin 26, weights sha e74cd261..., its _zm copy 6791ddf5...).
     il_train.parent_of refuses it (its extra first-layer weights are not zero), so parent_warm() loads it with its own
     pins.  The extra-input standardisation (mu, sd) and the 4 constants are the PARENT'S (never refitted: the trained
     extra weights are only meaningful in the parent's units).  sigma = the parent's target_norm.
  2. RECORDS = il_train.gather over IL_RECORDS_OUT + IL_RECORDS_LOOP (round 1, the "base" group) and, optionally,
     IL2_RECORDS_NEW (round-2 records, the "new" group).  Same eligibility, same whole-step split rule.
  3. MEMMAPS: one folder per group; IL2_MEMMAP_REUSE = an existing base memmap folder opened READ ONLY (its json must
     match exactly: records, constants, extra spec, column, sigma, loss rule; a mismatch is REFUSED, never rebuilt or
     removed).  The fit set is the row-concatenation of the groups (RowCat, no copy).
  4. FIT WEIGHT RULE (IL2_WRULE, fit records only; the SELECTION weights stay w_q x kappa, unchanged):
       base                 multiplier 1 (= round 1)
       full:A               full-step records x A
       kge:K:A              records with pass index k >= K x A
       fullk:K:A            full-step records with k >= K x A
       qcap:C               w_q = min(C, max(q, 1e-2)) instead of min(1, ...)
       qflat                w_q = 1 for every record (the q weight removed from the FIT loss; ladder 14 Nov: the net is
                            used and accepted at q_phi 0.2-1, where min(1, q) down-weights it up to 5x)
       new:A                round-2 (new group) records x A
     terms joined by '+', applied in order (multiplicative); then normalised so the mean fit multiplier is 1 (the
     lr scale of round 1 is kept).  The weight shares per group before / after are logged and stored.
  5. SELECTION (IL2_SELECT): 'base' (default: the round-1 select set only, the same population as round 1's
     selection, comparable across variants and with the 60-epoch net's 3.588e-2) | 'all' (base + new select records).
     Functional unchanged: projected loss E (il_train.install_projected_selection).
  7. FIT LOSS (IL2_FIT_LOSS, round 3, 15 Nov): 'plain' (default: n2v2_train.fit_overlap's loss E on the raw output, =
     rounds 1-2) | 'projected': the fit loss sees the output with each sample's per-field mean removed -- the same
     projection the solver applies at run time (nzm, lock 2) and the selection functional already uses, so training,
     selection and run time optimise one functional.  Implemented by wrapping models.forward in this process only
     (out - mean over the cells, per sample and field); the selection's own mean removal is then a no-op.
  8. BAND LOSS (IL2_BAND = "K0:LAM", round 4, 15 Nov): the FIT loss gets an extra term LAM x the same loss-E weights on
     the low-wavenumber part of the leftover, P_K0 (yhat - y), P_K0 = keep the Fourier modes with integer |k| < K0 (per
     sample and field, over the 3 space axes).  Why: the round-2 per-field error at T shows the nets' extra error is
     smooth (|k| < 8-16) momentum error that grows linearly in time (weakly damped), while HERM's is high-k.
     Mechanism (this process only): models.forward returns [out, P_K0 out] (10 channels) and n2v2_train._to_dev appends
     P_K0 y to the target and LAM x w (fit set) or 0 x w (selection / report sets) to the weights, so the SELECTION
     functional and its normalisation (n2v2_train counts the stored 5-channel target) are unchanged; the saved net is
     the plain 5-channel net.
  6. REPORT: per group (case x member x pass bucket x source) projected selection loss of the parent and of the best
     checkpoint -> <model>/il2_groups.json; DONE json with shas.
Env: IL2_PARENT, IL2_PARENT_SHA256, IL2_PARENT_ZM_SHA256, IL_RECORDS_OUT, IL_RECORDS_LOOP, IL2_RECORDS_NEW (optional),
  IL2_MEMMAP (folder for built memmaps), IL2_MEMMAP_REUSE (optional), IL_OUT, IL_NAME, IL_EPOCHS, IL_LR, IL2_WRULE,
  IL2_SELECT, IL2_SEED, IL_VCHUNK, IL_SELECT_EVERY/OFFSET, IL_OOL_FILTER, IL_COLUMN, IL_DONE, N2V2_SOLVER_WEIGHTS(+_SHA256).
Commands:  python il_train2.py prep    build / verify the memmaps (run ONCE before parallel variants)
           python il_train2.py train   one variant (refuses to build a memmap: prep must have run)
           python il_train2.py list    counts only (no jax)"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE1 = os.path.join(os.path.dirname(HERE), "code")
if CODE1 not in sys.path:
    sys.path.insert(0, CODE1)
import il_train as IT  # noqa: E402  (puts nn2_lock2 / nn2_retrain_v2 / SI on sys.path)
import il_net as IN  # noqa: E402
import n2v2_names as NM  # noqa: E402
import n2v2_train as TR  # noqa: E402
import nzm  # noqa: E402
from ml3d.g7 import models as Mo  # noqa: E402

Refused = IT.Refused
env = IT.env
SELECTS = ("base", "all")


# ------------------------------------------------------------------------------------------------ the warm parent
def _sha_file(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def parent_warm(d, expect_sha, expect_zm_sha=None):
    """the round-1 trained net (unmarked, cin 26) as the warm start: (P, consts4, ex_spec, manifest, sha).  Refused
    unless complete, weights sha == manifest == pin, cin 26 with extra_inputs, not zero-mean marked, and (when given) its
    <d>_zm sibling is a stamped copy of THIS net with the pinned sha"""
    m = Mo.load_manifest(d)
    got = _sha_file(os.path.join(d, "weights.pkl"))
    why = []
    if m.get("complete") is not True or m.get("weights_sha256") != got:
        why.append("complete %r / weights sha %s vs manifest" % (m.get("complete"), got[:16]))
    if not expect_sha or got != expect_sha.strip().lower():
        why.append("weights sha %s != pin %s" % (got[:16], str(expect_sha)[:16]))
    if int(m.get("cin", 0)) != IN.CIN or not m.get("extra_inputs"):
        why.append("not a cin-26 net with extra_inputs (cin %s)" % m.get("cin"))
    if nzm.is_stamped(d) or m.get("net_zero_mean"):
        why.append("zero-mean marked (start from the UNMARKED dir)")
    if m.get("target_norm") is None:
        why.append("no target_norm")
    if expect_zm_sha:
        zd = d.rstrip("/") + "_zm"
        if not os.path.isdir(zd):
            why.append("no %s" % zd)
        else:
            zm = Mo.load_manifest(zd)
            zs = _sha_file(os.path.join(zd, "weights.pkl"))
            zp = zm.get("zero_mean_parent") or {}
            if zs != expect_zm_sha.strip().lower() or not nzm.is_stamped(zd) or zp.get("weights_sha256") != got:
                why.append("_zm sha %s (pin %s) / stamped %s / parent %s" % (zs[:16], expect_zm_sha[:16],
                                                                            nzm.is_stamped(zd), str(zp.get("weights_sha256"))[:16]))
    if why:
        raise Refused("REFUSED: warm parent %s: %s" % (d, "; ".join(why)))
    ex = m["extra_inputs"]
    ex_spec = IN.extra_spec(ex["mu"], ex["sd"], how=ex.get("standardise", "parent's"))
    if [float(x) for x in ex_spec["mu"]] != [float(x) for x in ex["mu"]]:
        raise Refused("REFUSED: extra spec round trip")
    return Mo.load_params(d), (np.asarray(m["consts"][0]), np.asarray(m["consts"][1])), ex_spec, m, got


# ------------------------------------------------------------------------------------------------ rows
class RowCat:
    """read-only row concatenation of arrays with the same trailing shape; [idx] for an int, a slice or an index array
    returns a fresh ndarray (rows in the requested order)"""

    def __init__(self, parts):
        self.parts = list(parts)
        if not self.parts:
            raise ValueError("RowCat: no parts")
        tail = {tuple(np.shape(p)[1:]) for p in self.parts}
        if len(tail) != 1:
            raise ValueError("RowCat: trailing shapes %s" % tail)
        self.n = [len(p) for p in self.parts]
        self.off = np.concatenate([[0], np.cumsum(self.n)]).astype(np.int64)
        self.shape = (int(self.off[-1]),) + tuple(np.shape(self.parts[0])[1:])
        self.dtype = np.dtype(self.parts[0].dtype)
        self.ndim = len(self.shape)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        if len(self.parts) == 1:
            return np.asarray(self.parts[0][idx])
        if isinstance(idx, (int, np.integer)):
            i = int(idx) + (len(self) if idx < 0 else 0)
            g = int(np.searchsorted(self.off, i, side="right") - 1)
            return np.asarray(self.parts[g][i - self.off[g]])
        if isinstance(idx, slice):
            idx = np.arange(len(self))[idx]
        idx = np.asarray(idx, dtype=np.int64)
        out = np.empty((len(idx),) + self.shape[1:], dtype=self.dtype)
        g = np.searchsorted(self.off, idx, side="right") - 1
        for j in np.unique(g):
            sel = np.nonzero(g == j)[0]
            loc = idx[sel] - self.off[j]
            o = np.argsort(loc, kind="stable")                    # sorted reads from a memmap, put back in order
            out[sel[o]] = np.asarray(self.parts[j][loc[o]])
        return out


def xcat(xs):
    """one X26 over several X26 sets (base rows concatenated; C stacked)"""
    if len(xs) == 1:
        return xs[0]
    return IT.X26(RowCat([x.base for x in xs]), np.concatenate([np.asarray(x.C) for x in xs], axis=0))


def digest_parts(G, Gv):
    """the resume-cfg digest WITHOUT reading the big arrays: shapes + the memmap jsons' record-id hashes + C + W"""
    h = hashlib.sha256()
    for D_ in (G, Gv):
        for n, (a, b, w) in D_.items():
            h.update(repr((n, np.shape(a), np.shape(b), np.shape(w))).encode())
            for x in (np.asarray(a.C), np.asarray(w)):
                x = np.ascontiguousarray(x)
                h.update(memoryview(x).cast("B"))
    h.update(json.dumps(DIGEST_IDS, sort_keys=True).encode())
    return h.hexdigest()


DIGEST_IDS = {}


# ------------------------------------------------------------------------------------------------ weight rules
def member_of(sc):
    return IT.member_of(sc)


def parse_rule(s):
    """IL2_WRULE -> [(kind, args)], refused on an unknown term"""
    out = []
    for t in [x.strip() for x in (s or "base").split("+") if x.strip()]:
        p = t.split(":")
        try:
            if p[0] == "base" and len(p) == 1:
                out.append(("base", ()))
            elif p[0] == "qflat" and len(p) == 1:
                out.append(("qflat", ()))
            elif p[0] in ("full", "new") and len(p) == 2:
                out.append((p[0], (float(p[1]),)))
            elif p[0] in ("kge", "fullk") and len(p) == 3:
                out.append((p[0], (int(p[1]), float(p[2]))))
            elif p[0] == "qcap" and len(p) == 2:
                out.append(("qcap", (float(p[1]),)))
            else:
                raise ValueError(t)
        except ValueError:
            raise Refused("REFUSED: IL2_WRULE term %r (base | full:A | kge:K:A | fullk:K:A | qcap:C | qflat | new:A)" % t)
        if out[-1][0] not in ("base", "qflat") and not all(math.isfinite(a) and a > 0 for a in out[-1][1]):
            raise Refused("REFUSED: IL2_WRULE term %r: factors must be finite and > 0" % t)
    return out


def multiplier(sc, rule, group):
    m = 1.0
    k = int(sc["k"])
    full = member_of(sc) == "full"
    for kind, a in rule:
        if kind == "full" and full:
            m *= a[0]
        elif kind == "kge" and k >= a[0]:
            m *= a[1]
        elif kind == "fullk" and full and k >= a[0]:
            m *= a[1]
        elif kind == "new" and group == "new":
            m *= a[0]
        elif kind == "qflat":
            m *= 1.0 / min(1.0, max(float(IT.V.q_select(sc)), 1e-2))
        elif kind == "qcap":
            q = float(IT.V.q_select(sc))
            m *= min(a[0], max(q, 1e-2)) / min(1.0, max(q, 1e-2))
    return m


def gkey(sc, group):
    k = int(sc["k"])
    return "%s|%s|%s|%s" % (sc.get("case"), member_of(sc), "k2" if k == 2 else ("k3" if k == 3 else "k>=4"), group)


def shares(keys, W):
    tot = float(np.sum(W))
    out = {}
    for k_, w_ in zip(keys, W):
        e = out.setdefault(k_, [0, 0.0])
        e[0] += 1
        e[1] += float(w_)
    return {k_: dict(n=v[0], share=v[1] / tot) for k_, v in sorted(out.items())}


# ------------------------------------------------------------------------------------------------ memmaps
def _want(recs, consts4, ex_spec, column, sigma, loss):
    ids = ["%s|%s" % (i_, s["il_net_sha"]) for i_, (_f, s) in zip(TR.ids_of(recs), recs)]
    return dict(ids_sha=hashlib.sha256("\n".join(ids).encode()).hexdigest(), n=len(ids), column=column,
                consts=[np.asarray(consts4[0]).tolist(), np.asarray(consts4[1]).tolist()],
                extra=[list(ex_spec["mu"]), list(ex_spec["sd"])], sigma=[float(x) for x in sigma], q_input="clean",
                loss_mode="E", loss_rule=NM.LOSS_E_RULE, solver_weights_sha256=loss["weights"]["sha256_all"])


def mm_open(dst, name, recs, consts4, ex_spec, column, sigma, loss, build, read_only):
    """(X26, Y, w, meta, folder).  A matching json -> opened read only.  read_only folder: any mismatch / absence is
    REFUSED.  Otherwise: absent -> built (only when build=True) via il_train.build_memmap in THIS folder; present but
    different -> REFUSED (never removed: rebuild by hand in a fresh folder)."""
    want = _want(recs, consts4, ex_spec, column, sigma, loss)
    mp = os.path.join(dst, name + ".json")
    if os.path.exists(mp):
        with open(mp) as fh:
            have = json.load(fh)
        diff = sorted(k for k in want if have.get(k) != want[k])
        if diff:
            raise Refused("REFUSED: memmap %s/%s exists with other %s (never removed or rebuilt here)" % (dst, name, diff))
        X, Y, w = IT.open_memmap(dst, name, have)
        DIGEST_IDS["%s/%s" % (dst, name)] = have["ids_sha"]
        return X, Y, w, have, dst
    if read_only:
        raise Refused("REFUSED: read-only memmap folder %s has no %s.json" % (dst, name))
    if not build:
        raise Refused("REFUSED: memmap %s/%s absent: run 'il_train2.py prep' first" % (dst, name))
    X, Y, w, meta = IT.build_memmap(dst, name, recs, consts4, ex_spec, column, sigma, loss)
    DIGEST_IDS["%s/%s" % (dst, name)] = meta["ids_sha"]
    return X, Y, w, meta, dst


def split_groups(g, new_roots):
    """records of il_train.gather -> {'base': (fit, stop), 'new': (fit, stop)} by root"""
    nr = [os.path.abspath(r).rstrip("/") + "/" for r in new_roots]

    def grp(f):
        return "new" if any(os.path.abspath(f).startswith(r) for r in nr) else "base"
    out = {"base": ([], []), "new": ([], [])}
    for i, part in enumerate(("fit", "stop")):
        for f, s in g[part]:
            out[grp(f)][i].append((f, s))
    return out


def load_sets(build):
    """gather + split + memmaps for every group: dict with the per-group (fit, stop) records and opened sets"""
    ro = [x for x in (env("IL_RECORDS_OUT") or "").split() if x]
    rl = [x for x in (env("IL_RECORDS_LOOP") or "").split() if x]
    rn = [x for x in (env("IL2_RECORDS_NEW") or "").split() if x]
    every, offset = int(env("IL_SELECT_EVERY", 5)), int(env("IL_SELECT_OFFSET", 0))
    col, oolf = env("IL_COLUMN", NM.TARGET_COLUMN), env("IL_OOL_FILTER", "round1")
    if not ro or not rl:
        raise Refused("REFUSED: IL_RECORDS_OUT and IL_RECORDS_LOOP are required (round 1's records)")
    P0, consts4, ex_spec, pm, psha = parent_warm(env("IL2_PARENT"), env("IL2_PARENT_SHA256"), env("IL2_PARENT_ZM_SHA256"))
    loss = TR.loss_setup("E")
    g = IT.gather(ro, rl + rn, col, every, offset, oolf)
    bad = IT.check_split(g["fit"], g["stop"], every, offset)
    if bad:
        raise Refused("REFUSED: split invariants: %s" % bad)
    grp = split_groups(g, rn)
    if rn and not grp["new"][0]:
        raise Refused("REFUSED: IL2_RECORDS_NEW given but no new fit records")
    sigma = np.asarray(pm["target_norm"]["sigma"], dtype=np.float64)
    sets = {}
    for gname in ("base", "new"):
        fit, stop = grp[gname]
        if not fit and not stop:
            continue
        reuse = env("IL2_MEMMAP_REUSE") if gname == "base" else None
        dst = reuse or os.path.join(env("IL2_MEMMAP") or "", gname)
        if not reuse and not env("IL2_MEMMAP"):
            raise Refused("REFUSED: IL2_MEMMAP not set")
        name_f, name_s = ("fit", "stop")
        sets[gname] = dict(
            fit=fit, stop=stop,
            F=mm_open(dst, name_f, fit, consts4, ex_spec, col, sigma, loss, build, bool(reuse)) if fit else None,
            S=mm_open(dst, name_s, stop, consts4, ex_spec, col, sigma, loss, build, bool(reuse)) if stop else None)
    return dict(P0=P0, consts4=consts4, ex_spec=ex_spec, pm=pm, psha=psha, loss=loss, g=g, sets=sets,
                roots=dict(out=ro, loop=rl, new=rn), every=every, offset=offset, column=col, ool_filter=oolf)


# ------------------------------------------------------------------------------------------------ group report
def group_vals(Pf, net, X, Y, W, keys, vchunk):
    """projected loss E per group key (sum / elements, val_loss_overlap's normalisation per group) and overall"""
    import jax.numpy as jnp
    vsum = TR._VSUM_W[(tuple(tuple(s) for s in net.spec), int(net.d), net.form)]
    keys = np.asarray(keys)
    out = {}
    for k_ in sorted(set(keys.tolist())):
        idx = np.nonzero(keys == k_)[0]
        tot, nel = 0.0, 0
        for i in range(0, len(idx), vchunk):
            j = idx[i:i + vchunk]
            a, b, w = TR._to_dev(X, Y, W, j)
            tot += float(vsum(Pf, a, b, w))
            nel += int(len(j) * np.prod(Y.shape[1:]))
        out[k_] = dict(n=int(len(idx)), val=tot / max(nel, 1))
    return out


# ------------------------------------------------------------------------------------------------ fit loss
FIT_LOSSES = ("plain", "projected")
_FWD = {}


def install_fit_loss(kind):
    """'plain': nothing; 'projected': models.forward -> its output minus the per-(sample, channel) mean over the cells
    (idempotent; wraps whatever forward is installed, i.e. il_net.forward_split after IN.activate)"""
    if kind not in FIT_LOSSES:
        raise Refused("REFUSED: IL2_FIT_LOSS=%r: one of %s" % (kind, FIT_LOSSES))
    if kind == "plain" or "inner" in _FWD:
        return kind
    import jax.numpy as jnp
    inner = Mo.forward
    _FWD["inner"] = inner

    def forward_projected(P, x, spec, d, form=Mo.DEFAULT_FORM):
        out = inner(P, x, spec, d, form)
        return out - jnp.mean(out, axis=tuple(range(2, out.ndim)), keepdims=True)
    forward_projected.il2_projected = True
    Mo.forward = forward_projected
    return kind


# ------------------------------------------------------------------------------------------------ band loss
def parse_band(s):
    """'' -> None; 'K0:LAM' -> (K0 int >= 1, LAM float > 0)"""
    if not s:
        return None
    try:
        k0, lam = s.split(":")
        k0, lam = int(k0), float(lam)
    except ValueError:
        raise Refused("REFUSED: IL2_BAND=%r: 'K0:LAM'" % s)
    if k0 < 1 or not (math.isfinite(lam) and lam > 0):
        raise Refused("REFUSED: IL2_BAND=%r: K0 >= 1, LAM > 0" % s)
    return k0, lam


_BAND = {}


def lowpass_fn(shape, k0):
    """jitted P_K0 over the last 3 axes of an array of spatial shape `shape`: keep |k| < k0 (integer wavenumbers)"""
    import jax
    import jax.numpy as jnp
    key = (tuple(shape), int(k0))
    if key not in _BAND:
        ks = [np.fft.fftfreq(n) * n for n in shape]
        K = np.sqrt(ks[0][:, None, None] ** 2 + ks[1][None, :, None] ** 2 + ks[2][None, None, :] ** 2)
        mask = jnp.asarray((K < k0).astype(np.float32))

        @jax.jit
        def lp(x):
            f = jnp.fft.fftn(x, axes=(-3, -2, -1))
            return jnp.real(jnp.fft.ifftn(f * mask, axes=(-3, -2, -1))).astype(x.dtype)
        _BAND[key] = lp
    return _BAND[key]


def install_band(band, fit_X):
    """the band term (module docstring item 8); fit_X = the fit set's X (its batches get LAM x w, every other set 0)"""
    if band is None:
        return None
    import jax.numpy as jnp
    k0, lam = band
    inner = Mo.forward

    def forward_band(P, x, spec, d, form=Mo.DEFAULT_FORM):
        out = inner(P, x, spec, d, form)
        return jnp.concatenate([out, lowpass_fn(out.shape[-3:], k0)(out)], axis=1)
    Mo.forward = forward_band
    to_dev0 = TR._to_dev

    def to_dev_band(A, B, W, idx):
        xd, bd, wd_ = to_dev0(A, B, W, idx)
        bd = jnp.concatenate([bd, lowpass_fn(bd.shape[-3:], k0)(bd)], axis=1)
        wd_ = jnp.concatenate([wd_, wd_ * (lam if A is fit_X else 0.0)], axis=1)
        return xd, bd, wd_
    TR._to_dev = to_dev_band
    return dict(k0=k0, lam=lam, rule="fit loss += LAM x loss-E weights on P_K0(yhat - y), |k| < K0; selection unchanged")


# ------------------------------------------------------------------------------------------------ checkpoints
def write_ckpt(d, sp, net, pm, ep_done, log, from_state=True):
    """<d>_ep<NN> (+ _zm, + DONE.json under <IL_OUT>/<name>_ep<NN>/) from the fit state's CURRENT params (= after epoch
    ep_done - 1); skipped when it exists (requeue).  The selection stage picks among these on the target metric."""
    import pickle
    from ml3d.g7 import train as T
    tag = "_ep%02d" % ep_done
    dst = d + tag
    done = os.path.join(env("IL_OUT"), env("IL_NAME") + tag, "DONE.json")
    if os.path.exists(done):
        return
    with open(sp, "rb") as fh:
        raw = fh.read()
    S = pickle.loads(raw)
    if int(S["next_ep"]) != int(ep_done):
        raise Refused("REFUSED: checkpoint %s: state next_ep %s != %s" % (tag, S["next_ep"], ep_done))
    import copy
    n2 = copy.copy(net)
    n2.set_params(T._unflat([np.asarray(x) for x in S["P"]]))
    last = [tuple(h) for h in S["hist"]][-1]
    meta = {k: v for k, v in pm.items() if k not in ("weights_sha256", "name", "framework", "history", "best_val",
                                                     "best_epoch", "date", "il_stage", "parent_val_epoch0")}
    meta.update(complete=True, best_val=float(last[2]), best_epoch=int(last[0]), date=time.strftime("%Y-%m-%d %H:%M"),
                il2_ckpt=dict(epoch_done=int(ep_done), state_sha256=hashlib.sha256(raw).hexdigest(),
                              wrule=env("IL2_WRULE", "base"), band=env("IL2_BAND", ""), fit_loss=env("IL2_FIT_LOSS", "plain"),
                              rule="params after epoch %d of the fit (checkpoint for target-metric selection)" % (ep_done - 1)))
    if os.path.exists(dst):
        import shutil
        shutil.rmtree(dst)                                    # a partial dir of THIS job (no DONE yet): redone
        if os.path.exists(dst + "_zm"):
            shutil.rmtree(dst + "_zm")
    Mo.save_net(dst, n2, meta)
    IT.ensure_zm(dst)
    os.makedirs(os.path.dirname(done), exist_ok=True)
    dd = dict(model=dst, model_zm=dst + "_zm", weights_sha256=Mo.load_manifest(dst)["weights_sha256"],
              weights_sha256_zm=Mo.load_manifest(dst + "_zm")["weights_sha256"], epoch_done=int(ep_done),
              val=float(last[2]), train=float(last[1]), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(done + ".tmp", "w") as fh:
        json.dump(dd, fh, indent=1)
    os.replace(done + ".tmp", done)
    print("il_train2 checkpoint %s: epoch %d val %.4e -> %s" % (tag, ep_done - 1, last[2], dst), file=log, flush=True)


def log_band(net, X, Y, WE, sub, band, ep_done, log, from_state_path=None):
    """the band term ON ITS OWN (round-5 order): on a fixed fit sub-sample, sum W (yhat - y)^2 over the 5 base channels
    and, with IL2_BAND, the LAM-weighted band channels, each / the base element count (the fit loss's normalisation)"""
    import pickle
    import jax.numpy as jnp
    from ml3d.g7 import train as T
    if from_state_path:
        with open(from_state_path, "rb") as fh:
            P = T._unflat([np.asarray(x) for x in pickle.load(fh)["P"]])
    else:
        P = net.params
    # FIX (job 29260398): in chunks of 8 rows -- one 128-row forward OOMed beside the fit at cap 0.45
    base = bnd = 0.0
    for i in range(0, len(sub), 8):
        xd, bd, wd_ = TR._to_dev(X, Y, WE, sub[i:i + 8])
        out = Mo.forward(P, xd, net.spec, net.d, net.form)
        r = TR._wexp(wd_, out) * (out - bd) ** 2
        base += float(jnp.sum(r[:, :5]))
        bnd += float(jnp.sum(r[:, 5:])) if r.shape[1] > 5 else 0.0
        del xd, bd, wd_, out, r
    nel = float(np.prod(np.shape(Y[sub[:1]])[1:])) * len(sub)
    base, bnd = base / nel, bnd / nel
    print("il_train2 band-term after epoch %d: base part %.6e, band part %.6e (band %s; %d fit rows)" % (
        ep_done - 1, base, bnd, band, len(sub)), file=log, flush=True)


# ------------------------------------------------------------------------------------------------ train
def train(log=sys.stdout):
    import jax.numpy as jnp
    from ml3d.g7 import train as T
    IN.activate()
    IT._patch_tr()
    fit_loss = install_fit_loss(env("IL2_FIT_LOSS", "plain"))
    band = parse_band(env("IL2_BAND", ""))
    out, name = env("IL_OUT"), env("IL_NAME")
    if not out or not name:
        raise Refused("REFUSED: IL_OUT / IL_NAME not set")
    d = env("IL_MODEL_DIR") or os.path.join(out, "models", name)
    if os.path.exists(os.path.join(d, "manifest.json")) and Mo.load_manifest(d).get("complete") is True:
        IT.ensure_zm(d)
        print("il_train2 %s: complete model exists; nothing to do" % name, file=log, flush=True)
        return Mo.load_manifest(d)
    rule_s = env("IL2_WRULE", "base")
    rule = parse_rule(rule_s)
    sel = env("IL2_SELECT", "base")
    if sel not in SELECTS:
        raise Refused("REFUSED: IL2_SELECT=%r: one of %s" % (sel, SELECTS))
    epochs = int(env("IL_EPOCHS", 30))
    lr = float(env("IL_LR", 2e-4))
    seed = int(env("IL2_SEED", NM.SEED))
    vchunk = IT.vchunk_setting()
    L = load_sets(build=False)
    sets = L["sets"]
    if "base" not in sets:
        raise Refused("REFUSED: no base records")
    # fit: every group; weights = (w_q / wm) kappa x multiplier (normalised to mean 1 over the fit rows)
    Xs, Ys, Ws, wq_all, mult, keys_f = [], [], [], [], [], []
    for gname in ("base", "new"):
        if gname not in sets or sets[gname]["F"] is None:
            continue
        X, Y, w, meta, dst = sets[gname]["F"]
        Xs.append(X)
        Ys.append(Y)
        K = TR.open_K(dst, "fit", len(w))
        Ws.append(K)
        wq_all.append(np.asarray(w, dtype=np.float64))
        for _f, sc in sets[gname]["fit"]:
            mult.append(multiplier(sc, rule, gname))
            keys_f.append(gkey(sc, gname))
    wq = np.concatenate(wq_all)
    wm = float(np.mean(wq))                                       # round 1's wm rule, over the whole fit set
    mult = np.asarray(mult, dtype=np.float64)
    mult = mult / float(np.mean(mult))
    K_f = np.concatenate(Ws, axis=0)
    WE = ((wq / wm * mult)[:, None] * K_f).astype(np.float32)
    X = xcat(Xs)
    Y = RowCat(Ys)
    # selection: base stop (+ new stop when 'all'); weights exactly round 1's form (w_q / wm) kappa, no multiplier
    Xv_, Yv_, Wv_, keys_v = [], [], [], []
    for gname in (("base",) if sel == "base" else ("base", "new")):
        if gname not in sets or sets[gname]["S"] is None:
            continue
        Xs_, Ys_, ws_, meta_s, dst_s = sets[gname]["S"]
        Xv_.append(Xs_)
        Yv_.append(Ys_)
        Wv_.append(((np.asarray(ws_, dtype=np.float64) / wm)[:, None] * TR.open_K(dst_s, "stop", len(ws_))))
        keys_v += [gkey(sc, gname) for _f, sc in sets[gname]["stop"]]
    Xv, Yv = xcat(Xv_), RowCat(Yv_)
    WEv = np.concatenate(Wv_, axis=0).astype(np.float32)
    if not (np.all(np.isfinite(WE)) and np.all(np.isfinite(WEv))):
        raise Refused("REFUSED: weights not finite")
    sh_before = shares(keys_f, (wq / wm) * K_f.sum(1))
    sh_after = shares(keys_f, WE.astype(np.float64).sum(1))
    band_rec = install_band(band, X)
    G = {int(X.shape[-1]): (X, Y, WE)}
    Gv = {int(Xv.shape[-1]): (Xv, Yv, WEv)}
    net = Mo.load_net(env("IL2_PARENT"))
    net.set_params(L["P0"])
    IT.install_projected_selection(net)
    Pf0 = [jnp.asarray(a, jnp.float32) for a in T._flat(net.params)]
    pv0 = TR.val_loss_overlap(Pf0, Gv, net.spec, net.d, net.form, vchunk, loss_e=True)
    gv0 = group_vals(Pf0, net, Xv, Yv, WEv, keys_v, vchunk)
    zv = TR.zero_val(Gv)
    print("il_train2 %s: warm parent %s (sha %s); fit %d rows %s; select %s %d rows; rule %s; fit loss %s; lr %g epochs %d "
          "seed %d vchunk %d; band %s" % (name, env("IL2_PARENT"), L["psha"][:16], len(X),
                                         {k: len(v["fit"]) for k, v in sets.items()}, sel, len(Xv), rule_s, fit_loss, lr,
                                         epochs, seed, vchunk, band_rec), file=log, flush=True)
    print("il_train2 %s: fit weight shares before %s" % (name, json.dumps(sh_before)), file=log, flush=True)
    print("il_train2 %s: fit weight shares after  %s" % (name, json.dumps(sh_after)), file=log, flush=True)
    print("il_train2 %s: parent epoch-0 projected selection %.6e (zero net %.6e); per group %s" % (
        name, pv0, zv, json.dumps(gv0)), file=log, flush=True)
    sp = IT.state_path(d)
    os.makedirs(os.path.dirname(sp), exist_ok=True)
    kw = dict(lr=lr, seed=seed, log=log, state_path=sp, parent_sha=L["psha"],
              init_kind="warm_round2" + ("" if fit_loss == "plain" else "_" + fit_loss) + (
                  "" if band is None else "_band%dx%g" % band), loss_e=True, vchunk=vchunk, digest=digest_parts)
    ck = int(env("IL2_CKPT_EVERY", 0) or 0)                   # round 5: checkpoints every ck epochs (+ the last)
    sub = np.arange(min(128, len(X)))                         # fixed fit sub-sample for the band-term log
    # machine check (2nd GPU-memory incident, 16 Nov): exercise the band-term log path at THIS process's allocator cap
    # before the long fit, so an OOM there fails in the first minute, not after hours of training
    log_band(net, X, Y, WE, sub[:8], band, 0, log)
    if ck > 0:
        for stop in range(ck - 1, epochs - 1, ck):
            if IT._next_ep(sp) in (-1,) or IT._next_ep(sp) > stop:
                pass                                          # already past this checkpoint (requeue)
            else:
                TR.fit_overlap(net, G, Gv, epochs, stop_after=stop, **kw)
            write_ckpt(d, sp, net, L["pm"], stop + 1, log)
            log_band(net, X, Y, WE, sub, band, stop + 1, log)
    best, ep, hist = TR.fit_overlap(net, G, Gv, epochs, **kw)
    if ck > 0:
        write_ckpt(d, sp, net, L["pm"], epochs, log, from_state=True)
        log_band(net, X, Y, WE, sub, band, epochs, log, from_state_path=sp)
    if not (math.isfinite(best) and math.isfinite(zv)):
        raise Refused("REFUSED: best val %r not finite; nothing saved" % best)
    Pf1 = [jnp.asarray(a, jnp.float32) for a in T._flat(net.params)]
    gv1 = group_vals(Pf1, net, Xv, Yv, WEv, keys_v, vchunk)
    pm = L["pm"]
    meta = {k: v for k, v in pm.items() if k not in ("weights_sha256", "name", "framework", "history", "best_val",
                                                     "best_epoch", "zero_net_val", "warm_start", "selection",
                                                     "loss_share", "data", "date", "il_stage", "parent_val_epoch0")}
    meta.update(
        il2=dict(round="in-loop round 2+ (il_train2)", fit_loss=fit_loss, band=band_rec, parent=dict(dir=os.path.abspath(env("IL2_PARENT")),
                                                                   weights_sha256=L["psha"],
                                                                   zm_sha256=env("IL2_PARENT_ZM_SHA256")),
                 wrule=rule_s, select=sel, shares_before=sh_before, shares_after=sh_after,
                 records=dict(roots=L["roots"], n_fit={k: len(v["fit"]) for k, v in sets.items()},
                              n_stop={k: len(v["stop"]) for k, v in sets.items()}, per_net=L["g"]["per_net"],
                              excluded=L["g"]["excluded"], split_rule=L["g"]["split_rule"]),
                 group_val_parent=gv0, group_val_best=gv1, extra_inputs="the parent's (not refitted)"),
        best_val=best, best_epoch=ep, zero_net_val=zv, parent_val_epoch0=pv0, history=hist, epochs=epochs, lr=lr,
        seed=seed, init_kind="warm_round2", complete=True, date=time.strftime("%Y-%m-%d %H:%M"),
        gpu_determinism=TR.xla_record())
    Mo.save_net(d, net, meta)
    IT.ensure_zm(d)
    with open(os.path.join(d, "il2_groups.json"), "w") as fh:
        json.dump(dict(parent=gv0, best=gv1, select=sel, rule=rule_s), fh, indent=1)
    m = Mo.load_manifest(d)
    dp = env("IL_DONE")
    if dp:
        done = dict(model=d, model_zm=d + "_zm", weights_sha256=m["weights_sha256"],
                    weights_sha256_zm=Mo.load_manifest(d + "_zm")["weights_sha256"], best_val=best, best_epoch=ep,
                    parent_val_epoch0=pv0, zero_net_val=zv, wrule=rule_s, select=sel, lr=lr, epochs=epochs, seed=seed,
                    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        os.makedirs(os.path.dirname(dp), exist_ok=True)
        with open(dp + ".tmp", "w") as fh:
            json.dump(done, fh, indent=1)
        os.replace(dp + ".tmp", dp)
    print("il_train2 %s: SELECTION (%s, projected loss E): best %.4e at epoch %d (parent %.4e, zero %.4e); saved %s(_zm)"
          % (name, sel, best, ep, pv0, zv, d), file=log, flush=True)
    return m


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "train"
    if cmd == "list":
        ro = [x for x in (env("IL_RECORDS_OUT") or "").split() if x]
        rl = [x for x in (env("IL_RECORDS_LOOP") or "").split() if x]
        rn = [x for x in (env("IL2_RECORDS_NEW") or "").split() if x]
        g = IT.gather(ro, rl + rn, env("IL_COLUMN", NM.TARGET_COLUMN), int(env("IL_SELECT_EVERY", 5)),
                      int(env("IL_SELECT_OFFSET", 0)), env("IL_OOL_FILTER", "round1"))
        grp = split_groups(g, rn)
        print(json.dumps(dict(n_read=g["n_read"], per_net=g["per_net"], excluded=g["excluded"],
                              groups={k: dict(fit=len(v[0]), stop=len(v[1])) for k, v in grp.items()}), indent=1))
        return 0
    if cmd == "prep":
        L = load_sets(build=True)
        print(json.dumps({k: dict(fit=len(v["fit"]), stop=len(v["stop"]),
                                  folder=(v["F"] or v["S"])[4]) for k, v in L["sets"].items()}, indent=1), flush=True)
        return 0
    if cmd == "train":
        train()
        return 0
    raise SystemExit("usage: il_train2.py list | prep | train")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
