"""j4_model.py -- J4 trainings (TO_LANE_012 A4, A6): the table of trainings and the maps.  No jax at import.

B (the baseline): c = s_k (W x + N2(x_k)); W = LIN5 frozen (5 x 190, sigma_L stored with it), N2 = 26 -> 8 -> 8 -> 5,
dilations 1, 4, 8, 'sep' kernels (ml3d.g7.models.forward with a layer spec built HERE: models.py is not edited), last
layer zero at the start; loss L_log = mean 1/2 ln(r^2 + delta^2), delta 0.02; first gate-open and later records; Adam;
batch = one record per FIT case; 4,000 steps, cosine 2e-3 -> 2e-5 over 4,000, validation and checkpoint every 500.
Every other training = B with the ONE change of its row (A6).

x26 channels: 0-4 d_k / max|d_k|, 5-9 d_(k-1) / max|d_k| (the 10 update channels), 10-14 (u - u_n) / max, 15
conductivity, 16-18 wave speeds (the 9 state channels), 19-25 the 7 standardised globals (22 = log10 q~_k).
Scalings (S block): 'max' s = max|d_k| per field; 'max_g' s = max|d_k| g_k, g_k = q_k / (1 + q_k) (q_k clipped to
[0.2, 2.5]); 'rms' inputs d / rms(d_k) per field, s = rms(d_k); 'S' inputs w_f d / |d_k|_S, s = |d_k|_S / w_f.  The
scale applies to both branches; sigma_N (rms of e / s over the training records) is refitted for the scaling.
Losses: 'log' (delta), 'sav' (L_sav, qhat clipped to [0.3, 0.95]), 'E' (Part II (5.5): mean (w_q / wm) |e - c|_S^2 /
|d_k|_S^2, w_q = min(1, max(q_k, 1e-2)), wm = mean w_q of the training records), 'r2' (mean r^2)."""
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402

UPD, STATE, GLOB = list(range(10)), list(range(10, 19)), list(range(19, 26))
PASS_K = 23                                       # the pass-index global (e3[0] = k): channel 19 + 4
NO_K = [i for i in range(26) if i != PASS_K]
LR0, LR1 = 2.0e-3, 2.0e-5
B1, B2, EPS = 0.9, 0.999, 1e-8
CKPT4 = (5000, 10000, 15000, 20000)

BASE = dict(net="LIN+N2", nin=list(range(26)), widths=[8, 8], dils=[1, 4, 8], wkey="LIN5", w_frozen=True, scale="max",
            loss="log", delta=0.02, records="all", fit=list(JC.FIT5), steps=4000, cos=4000, seed=0, val_every=500,
            ckpts=[], init=None, job="j4a", tier=1, block="-", ref=None, change="none")


def _t(**kw):
    o = dict(BASE)
    o.update(kw)
    return o


N2OLD = dict(net="N2", wkey=None, fit=list(JC.FIT4), records="first", steps=20000, cos=20000, ckpts=list(CKPT4), job="j4b",
             block="L")
TRAININGS = {
    # ---------------- J4a
    "B_s0": _t(seed=0), "B_s1": _t(seed=1), "B_s2": _t(seed=2, tier=2),
    "I-T1": _t(block="I", ref="B_s0", nin=UPD, change="N2 branch sees the 10 update channels only"),
    "I-T2": _t(block="I", ref="B_s0", nin=UPD + GLOB, change="N2 branch sees updates and the 7 globals"),
    "I-T3": _t(block="I", ref="B_s0", nin=UPD + STATE, change="N2 branch sees updates and the 9 state channels"),
    "A-T0": _t(block="A", ref="B_s0", net="N2", wkey=None, change="N2 alone, no linear branch"),
    "I-T6": _t(block="I", ref="B_s0", nin=NO_K, change="B without the pass-index channel (25 inputs) [TO_LANE_014]"),
    "A-T0n": _t(block="A", ref="A-T0", tier=2, net="N2", wkey=None, nin=NO_K,
                change="N2 alone (as A-T0) without the pass-index channel [TO_LANE_014]"),
    "A-T5": _t(block="A", ref="B_s0", wkey="A-L1", change="small stencil (A-L1, frozen) plus network"),
    "S-T1": _t(block="S", ref="B_s0", scale="max_g", wkey="S-L4", change="output scale times g_k, W = S-L4"),
    "I-T4": _t(block="I", ref="B_s0", tier=2, nin=STATE + GLOB, change="N2 branch sees states and globals only"),
    "I-T5": _t(block="I", ref="B_s0", tier=2, nin=UPD + [22], change="N2 branch sees updates and log q~_k only"),
    "A-T1": _t(block="A", ref="B_s0", tier=2, widths=[16, 16], change="N2 branch 26 -> 16 -> 16 -> 5"),
    "A-T2": _t(block="A", ref="B_s0", tier=2, widths=[4, 4], change="N2 branch 26 -> 4 -> 4 -> 5"),
    "A-T3": _t(block="A", ref="B_s0", tier=2, dils=[1, 1, 1], change="N2 branch with dilations 1, 1, 1"),
    "A-T4": _t(block="A", ref="B_s0", tier=2, w_frozen=False, change="W not frozen: starts at LIN5, trained"),
    "D-T1": _t(block="D", ref="B_s0", tier=2, records="first", change="first gate-open records only"),
    "S-T2": _t(block="S", ref="B_s0", tier=3, scale="rms", wkey="S-L2", change="scaling of S-L2, W = S-L2"),
    "S-T3": _t(block="S", ref="B_s0", tier=3, scale="S", wkey="S-L3", change="scaling of S-L3, W = S-L3"),
    # ---------------- J4b
    "L-T4": _t(ref="T1_s0", loss="E", init="T2_s0", seed=0, tier=1, change="N2 alone, L_E, four old FIT cases, first "
               "gate-open, cosine over 20,000: T2 seed 0 of J1 resumed from its checkpoint", **N2OLD),
    "L-T7": _t(block="L", ref="A-T0", job="j4b", net="N2", wkey=None, loss="E",
               change="N2 alone, L_E of Part II (5.5), records / cases / schedule of A-T0; its pair is A-T0 of J4a "
                      "[TO_LANE_014]"),
    "L-T1": _t(block="L", ref="B_s0", job="j4b", loss="E", change="B with L_E of Part II (5.5)"),
    "L-T2": _t(block="L", ref="B_s0", job="j4b", loss="r2", change="B with mean r^2"),
    "L-T3": _t(block="L", ref="B_s0", job="j4b", loss="sav", change="B with L_sav"),
    "L-T5": _t(block="L", ref="B_s0", job="j4b", tier=2, delta=0.005, change="B with L_log at delta 0.005"),
    "L-T6": _t(block="L", ref="B_s0", job="j4b", tier=2, delta=0.05, change="B with L_log at delta 0.05"),
    "L-T4s1E": _t(ref="L-T4s1log", loss="E", init="T2_s1", seed=1, tier=2, change="the pair with seed 1: T2 seed 1 of "
                  "J1 resumed (L_E)", **N2OLD),
    "L-T4s1log": _t(ref=None, loss="log", init="T1_s1", seed=1, tier=2, change="the pair with seed 1: T1 seed 1 of J1 "
                    "resumed (L_log)", **N2OLD),
}
for _k, _v in TRAININGS.items():
    _v["name"] = _k


def of_job(job, tier=None):
    return [k for k, v in TRAININGS.items() if v["job"] == job and (tier is None or v["tier"] == tier)]


def spec_of(cfg):
    """[(cin, cout, dil)] as ml3d.g7.models.layer_spec builds it for dil2t_w8, for this row's widths / dilations"""
    w, d = cfg["widths"], cfg["dils"]
    return [(len(cfg["nin"]), int(w[0]), int(d[0])), (int(w[0]), int(w[1]), int(d[1])), (int(w[1]), 5, int(d[2]))]


def init_n2(cfg):
    """torch's default rule drawn by numpy default_rng(seed) (ml3d.g7.models.init_params, as v2_net.fresh), last layer
    (weights and bias) zero.  For B this is hn_nets.init_n2(seed) exactly (tested)."""
    from ml3d.g7 import models as Mo
    P = [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in Mo.init_params(spec_of(cfg), 3, int(cfg["seed"]),
                                                                                         "sep")]
    W, b = P[-1]
    P[-1] = (np.zeros_like(W), np.zeros_like(b))
    return P


def n_params(P):
    return int(sum(np.size(W) + np.size(b) for W, b in P))


def lin_apply(W, x10, offs):
    """(B, 5, ...) = sum_j W[:, j] x_j, feature j = g * len(offs) + offset index, x_g(i + o e_ax) (hn_nets.lin_apply for
    LIN's 19 offsets; any offset list here)"""
    import jax.numpy as jnp
    out = 0.0
    j = 0
    for g in range(10):
        for ax, o in offs:
            xs = x10[:, g] if ax is None or ax < 0 else jnp.roll(x10[:, g], -int(o), axis=1 + int(ax))
            out = out + W[None, :, j, None, None, None] * xs[:, None]
            j += 1
    return out


def n2_apply(cfg, P, x26):
    import jax.numpy as jnp
    from ml3d.g7 import models as Mo
    x = x26 if len(cfg["nin"]) == 26 else x26[:, jnp.asarray(cfg["nin"])]
    return Mo.forward(P, x, spec_of(cfg), 3, "sep")


def correction(cfg, P, Wl, offs, bt):
    """c (B, 5, ...) float32.  bt: x (B, 26, ...), sdN = sigma_N s, sdL = sigma_L s (B, 5); wx (B, 5, ...) = the stored
    W x of a frozen stencil (F3) when present"""
    b = lambda a: a[:, :, None, None, None]  # noqa: E731
    c = 0.0
    if cfg["net"] == "LIN+N2":
        c = c + b(bt["sdL"]) * (bt["wx"] if "wx" in bt else lin_apply(Wl, bt["x"][:, :10], offs))
    return c + b(bt["sdN"]) * n2_apply(cfg, P, bt["x"])


def r2_of(e, c, w):
    """per record (|e - c|_S^2, |e|_S^2)"""
    import jax.numpy as jnp
    w2 = (w ** 2)[:, :, None, None, None]
    return jnp.sum(w2 * (e - c) ** 2, axis=(1, 2, 3, 4)), jnp.sum(w2 * e * e, axis=(1, 2, 3, 4))


def loss_of(cfg, res2, ne2, bt):
    import jax.numpy as jnp
    r2 = res2 / ne2
    k = cfg["loss"]
    if k == "log":
        return jnp.mean(0.5 * jnp.log(r2 + float(cfg["delta"]) ** 2))
    if k == "sav":
        qc = jnp.clip(bt["qhat"], JC.QCLIP[0], JC.QCLIP[1])
        return jnp.mean(0.5 * jnp.log(r2 + float(cfg["delta"]) ** 2) / jnp.log(1.0 / qc))
    if k == "E":
        return jnp.mean(bt["wq"] * res2 / (bt["nd"] * bt["nd"]))
    if k == "r2":
        return jnp.mean(r2)
    raise ValueError(k)


# ------------------------------------------------------------------------------------------------ host side
def wq_of(r):
    return min(1.0, max(r["q_k"], 1e-2))


def s_out(cfg, r, rms=None):
    """the record's output scale per field (5,) for this row's scaling"""
    k = cfg["scale"]
    if k == "max":
        return r["sd"]
    if k == "max_g":
        return r["sd"] * JC.g_of(r["q_k"])
    if k == "rms":
        return rms
    if k == "S":
        return r["nd"] / r["w"]
    raise ValueError(k)


def a_in(cfg, r, rms=None):
    """factor of the stored update channels (d / max|d_k|) per field for this row's input scaling"""
    k = cfg["scale"]
    if k in ("max", "max_g"):
        return None
    return (r["sd"] / rms) if k == "rms" else (r["w"] * r["sd"] / r["nd"])


def rms_of(r, x19):
    return r["sd"] * np.sqrt(np.mean(np.asarray(x19[:5], np.float64).reshape(5, -1) ** 2, axis=1))


class Batcher(object):
    """host arrays of a list of records (hn_train.Batcher's, with the row's scaling and the F2 / F3 store)"""

    def __init__(self, cfg, store, meta, sigN, sigL, wm, use_wx=True):
        self.cfg, self.store, self.meta, self.sigN, self.sigL, self.wm = cfg, store, meta, sigN, sigL, wm
        self.use_wx = bool(use_wx and cfg["net"] == "LIN+N2" and cfg["w_frozen"] and cfg["scale"] == "max")
        self.t = dict(read=0.0, host=0.0)

    def host(self, recs):
        import time
        import j4_data as JD
        t0 = time.perf_counter()
        x19, t = self.store.fetch(recs)
        wx = self.store.wx(self.cfg["wkey"], recs) if self.use_wx else None
        t1 = time.perf_counter()
        c7 = JD.standardise(recs, self.meta)
        x = np.concatenate([x19, np.broadcast_to(c7[:, :, None, None, None], (len(recs), 7) + x19.shape[2:])],
                           axis=1).astype(np.float32)
        sd = np.stack([r["sd"] for r in recs])
        rms = [rms_of(r, x19[i]) if self.cfg["scale"] == "rms" else None for i, r in enumerate(recs)]
        so = np.stack([s_out(self.cfg, r, rms[i]) for i, r in enumerate(recs)])
        if self.cfg["scale"] in ("rms", "S"):
            a = np.stack([a_in(self.cfg, r, rms[i]) for i, r in enumerate(recs)]).astype(np.float32)
            x[:, :5] *= a[:, :, None, None, None]
            x[:, 5:10] *= a[:, :, None, None, None]
        e = (t * sd[:, :, None, None, None]).astype(np.float32)
        out = dict(x=x, e=e, w=np.stack([r["w"] for r in recs]).astype(np.float32),
                   sdN=(so * self.sigN).astype(np.float32), sdL=(so * self.sigL).astype(np.float32),
                   nd=np.array([r["nd"] for r in recs], np.float32),
                   wq=(np.array([wq_of(r) for r in recs]) / self.wm).astype(np.float32),
                   qhat=np.array([r["qhat"] for r in recs], np.float32))
        if wx is not None:
            out["wx"] = wx
        self.t["read"] += t1 - t0
        self.t["host"] += time.perf_counter() - t1
        return out


def sigma_n(cfg, train_recs, meta, extras=None, store=None, approx=False):
    """sigma_N for this row's scaling: rms over the training records and cells of e / s.  'max': the meta's own
    (hn_data.fit_meta); else sum of ss (sd / s)^2 (ss = sum of (e / max|d_k|)^2 per field, from the prep csv)"""
    if cfg["scale"] == "max":
        return np.asarray(meta["target_norm"]["sigma"], np.float64)
    tot, n = np.zeros(5), 0.0
    if approx and cfg["scale"] == "rms":                 # smoke only: no pass over every record for rms(d_k)
        sub = [r for r in train_recs if r["rid"] in (extras or {})]
        train_recs = sub if sub else train_recs[:50]
    for r in train_recs:
        rms = None
        if cfg["scale"] == "rms":
            rms = (extras or {}).get(r["rid"])
            if rms is None:
                rms = rms_of(r, store.fetch([r])[0][0])
        tot += r["ss"] * (r["sd"] / s_out(cfg, r, rms)) ** 2
        n += r["ncell"]
    return np.maximum(np.sqrt(tot / n), 1e-12)


def load_w(cf_dir, key):
    """(W (5, 10 n_off), sigma_L (5,), offs [(ax or -1, o)], sha256) of a closed-form fit written by j4_cf.py"""
    import hashlib
    p = os.path.join(cf_dir, "W", "%s.npz" % key)
    z = np.load(p)
    offs = [(int(a), int(o)) for a, o in z["offs"]]
    W = np.asarray(z["W"][0], np.float64)
    if not offs or W.shape[1] != 10 * len(offs) or not np.all(np.isfinite(W)):
        raise SystemExit("j4_model: %s is not a d_k / d_(k-1) stencil over a list of offsets" % p)
    return W, np.asarray(z["sigma"][0], np.float64), offs, hashlib.sha256(open(p, "rb").read()).hexdigest()
