"""v2_net.py -- the v2 net objects: the round-5 champion's network shape (dil2t_w8, sep, cin 26 = 23 + 3 extra, cout 5)
trained FROM SCRATCH (v1 10: every round from scratch), its normalisation fitted on the FIT records (v1 13: the 4
constants' (mu, sd), sigma of the q-free target, the extra inputs' (mu, sd)), the saving head, and the checkpoint format
(ml3d.g7.models.save_net: weights.pkl + manifest.json, so every run-time loader reads it; the head and the v2 gate block
in the manifest; the zero-mean stamped copy by nzm.stamp_dir for the run time).
    fresh(seed) -> (params, spec)          init_params (torch default rule, numpy default_rng(seed)), as the champion
    norm_meta(rows) -> meta                consts / sigma / extra fitted on FIT rows (raw scalars from the record index)
    save(dir, net, extra_meta) / load(dir) -> v2_unroll.Net"""
import hashlib
import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import v2_unroll as U  # noqa: E402  (sys.path: this tree first)

ARCH = "dil2t_w8"
CIN, COUT, FORM = 26, 5, "sep"
FEATURES_VERSION = "A-N.2-g7port-3d"
SIGMA_MIN = 1e-12
SD_FLOOR = 1e-12


def fresh(seed=0):
    from ml3d.g7 import models as Mo
    sp = Mo.layer_spec(ARCH, CIN, COUT)
    return [(np.asarray(W), np.asarray(b)) for W, b in Mo.init_params(sp, 3, int(seed), FORM)], sp


def norm_meta(raw4, sig_rms, extra3):
    """raw4: (n, 4) raw constants of FIT passes; sig_rms: (5,) rms of (u* - u_k - d_k) / max|d_k| per field over FIT
    records (accumulated by the caller); extra3: (n, 3) raw extra inputs.  sd floored at SD_FLOOR (il_train's + 1e-12)"""
    raw4, extra3 = np.asarray(raw4, np.float64), np.asarray(extra3, np.float64)
    mu4, sd4 = raw4.mean(axis=0), raw4.std(axis=0) + SD_FLOOR
    mue, sde = extra3.mean(axis=0), extra3.std(axis=0) + SD_FLOOR
    sig = np.maximum(np.asarray(sig_rms, np.float64), SIGMA_MIN)
    return dict(consts=[mu4.tolist(), sd4.tolist()], target_norm=dict(rule="dmax", sigma=sig.tolist()),
                extra_inputs=dict(names=["pass_k", "member_flag", "log2_dt_over_h"], channels=[23, 24, 25],
                                  mu=mue.tolist(), sd=sde.tolist(), standardise="FIT mean / std + 1e-12 (v2 trainer)"))


def make(params, spec, meta, head):
    import jax.numpy as jnp
    return U.Net([(jnp.asarray(W), jnp.asarray(b)) for W, b in params], spec, dict(meta),
                 head=None if head is None else [(jnp.asarray(a), jnp.asarray(b)) for a, b in head])


def save(d, net, extra_meta=None):
    """weights.pkl + manifest.json in the g7 format (+ head.npz, its sha in the manifest)"""
    from ml3d.g7 import models as Mo
    os.makedirs(d, exist_ok=True)
    P = [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in net.params]
    meta = dict(kind="N2", arch=ARCH, cin=CIN, cout=COUT, d=3, kernel=3, form=FORM, features_version=FEATURES_VERSION,
                macs_per_point=Mo.macs_per_point(net.spec, 3, FORM),
                params=int(sum(a * b * Mo.taps(3, FORM) + b for a, b, _ in net.spec)), name=os.path.basename(d),
                framework=Mo.FRAMEWORK, q_input="clean", complete=True)
    meta.update({k: v for k, v in net.meta.items() if k in ("consts", "target_norm", "extra_inputs")})
    if net.head is not None:
        hp = os.path.join(d, "head.npz")
        np.savez(hp, **{"W%d" % i: np.asarray(a) for i, (a, _) in enumerate(net.head)},
                 **{"b%d" % i: np.asarray(b) for i, (_, b) in enumerate(net.head)})
        meta["v2_head"] = dict(file="head.npz", sha256=hashlib.sha256(open(hp, "rb").read()).hexdigest(),
                               inputs="7 standardised scalars (channels 19..25) + log10(|d_k| / (floor nu))",
                               label="s* = ln rho / ln q - 1 (passes saved by one corrected pass)",
                               fire="s_hat >= c_n / c_p (rulings v2 R2a)")
    meta.update(extra_meta or {})
    Mo.save_net(d, Mo.Net(net.spec, P, meta, 3, FORM), meta)
    return Mo.load_manifest(d)


def load(d):
    from ml3d.g7 import models as Mo
    m = Mo.load_manifest(d)
    P = Mo.load_params(d)
    head = None
    if m.get("v2_head"):
        z = np.load(os.path.join(d, m["v2_head"]["file"]))
        n = len([k for k in z.files if k.startswith("W")])
        head = [(z["W%d" % i], z["b%d" % i]) for i in range(n)]
    return make(P, Mo.layer_spec(m["arch"], int(m["cin"]), int(m["cout"])), m, head)


def params_np(net):
    return [(np.asarray(W), np.asarray(b)) for W, b in net.params]
