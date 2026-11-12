"""il_net.py -- in-loop round 1 (Sanaa 12 Nov, spec s9 "Inputs" ON): the NN2 net with 3 extra CONSTANT input channels
(pass k, member flag, log2(dt/h)) whose first-layer weights are ZERO, so the net's output is bit-identical to its parent
at the start of training.  No existing file is edited (ml3d/g7/models.py, nzm.py imported).

Channel layout of the extended net (cin 26): channels 0..22 = the parent's 23 channels exactly (19 field channels + 4
standardised constants, features.pass_channels / n2v2_train.x_of); channels 23, 24, 25 = EXTRA_NAMES, each a constant
field (x_raw - mu) / sd with (mu, sd) = manifest['extra_inputs'] (extend: identity, 0 / 1, provisional; il_train
replaces them by the mean / std + 1e-12 of the fit records, the 4 constants' own rule; the first-layer weights of the 3
channels are zero in extend, so the standardisation does not change the warm start).

Raw definitions (ONE function, extra_raw, for training records AND the run-time builder):
  pass_k          = k, the scheme's pass index of the record (record scalar 'k'; the index the reject rule, the pre-test
                    and the gate's 'pass >= 2' read)
  member_flag     = 0 for the full-step attempt, 1 for a piece (record scalar v2kind 'att' / 'piece')
  log2_dt_over_h  = log2(dt / h): dt the step, h the solve's own step (full step 0; piece at dt/2 -> 1, dt/4 -> 2 ...);
                    record scalars dt and h.  Refused unless it is an integer to 1e-9 and 0 exactly on full steps / >= 1
                    on pieces (on the stored n2d3 records log2(dt/h) = depth + 1 on pieces: checked when depth is present)

extend(src, out) -> dict(dir=<out>, dir_zm=<out>_zm, ...): <out> = the unmarked extended net (ml3d.g7 checkpoint, cin 26,
first layer W[:, 23:26] = 0, every other array byte-equal to the parent's), <out>_zm = nzm.stamp_dir(<out>) (the
zero-mean-marked copy for the projected run time).

RULE (bit identity): a single 26-channel first-layer convolution with W[:, 23:26] = 0 is NOT bit-identical to the
parent's 23-channel one (jax CPU: up to 1.8e-7).  EVERY entry point that loads or trains a cin-26 net (il_train, il_accept,
any later solver run of a round-1 net) calls il_net.activate() BEFORE its first forward; the first layer is then the
parent's exact op sequence plus a separate 3-channel term (forward_split), bit-identical while the extra weights are 0.

x_of(z, sc, consts, q_input, extra_spec): the 26 input channels of one stored record (offline scorers / il_train)."""
import hashlib
import json
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
LOCK2 = os.path.join(os.path.dirname(os.path.dirname(CODE)), "nn2_lock2", "code")
N2V2 = os.path.join(os.path.dirname(os.path.dirname(CODE)), "nn2_retrain_v2", "code")
for _p in (SI, LOCK2, N2V2):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from ml3d.g7 import models as Mo  # noqa: E402
import nzm  # noqa: E402

CIN0 = 23
EXTRA_NAMES = ("pass_k", "member_flag", "log2_dt_over_h")
NEXTRA = len(EXTRA_NAMES)
CIN = CIN0 + NEXTRA
MEMBER_FLAG = {"att": 0, "full": 0, "piece": 1}
LOG2_TOL = 1e-9
EXTRA_RULE = ("channels 23..25 = (x_raw - mu) / sd as constant fields; x_raw = [k, member flag (0 full step, 1 piece), "
              "log2(dt / h)] (il_net.extra_raw); (mu, sd) = manifest extra_inputs; first-layer weights start at zero")


class ExtraRefused(ValueError):
    """a record / call whose 3 extra inputs cannot be built exactly (no guessing)"""


def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ------------------------------------------------------------------------------------------------ the 3 raw inputs
def extra_raw(k, member, dt, h):
    """(3,) float64 [k, member flag, log2(dt/h)]; member 'att' | 'full' | 'piece' (or 0 / 1)"""
    if isinstance(member, str):
        if member not in MEMBER_FLAG:
            raise ExtraRefused("member %r: one of %s" % (member, sorted(MEMBER_FLAG)))
        mf = MEMBER_FLAG[member]
    else:
        mf = int(member)
        if mf not in (0, 1):
            raise ExtraRefused("member flag %r: 0 or 1" % member)
    k = int(k)
    if k < 0:
        raise ExtraRefused("pass k %d < 0" % k)
    dt, h = float(dt), float(h)
    if not (math.isfinite(dt) and math.isfinite(h) and dt > 0 and h > 0):
        raise ExtraRefused("dt %r / h %r not finite positive" % (dt, h))
    r = math.log2(dt / h)
    ri = round(r)
    if abs(r - ri) > LOG2_TOL:
        raise ExtraRefused("log2(dt/h) = %.12g is not an integer" % r)
    if mf == 0 and ri != 0:
        raise ExtraRefused("full step with log2(dt/h) = %d (h != dt)" % ri)
    if mf == 1 and ri < 1:
        raise ExtraRefused("piece with log2(dt/h) = %d < 1" % ri)
    return np.array([float(k), float(mf), float(ri)], dtype=np.float64)


def extra_raw_of_scalars(sc):
    """extra_raw from a record's scalars: k, v2kind (cross-checked against kind_v3 when present), dt, h; on pieces with a
    depth scalar, log2(dt/h) must equal depth + 1 (the n2d3 depth convention: depth 0 = the halves)"""
    for key in ("k", "v2kind", "dt", "h"):
        if sc.get(key) is None:
            raise ExtraRefused("record %s: no scalar %r" % (_rid(sc), key))
    kind = sc["v2kind"]
    kv = sc.get("kind_v3")
    if kv is not None and MEMBER_FLAG.get(kv) != MEMBER_FLAG.get(kind):
        raise ExtraRefused("record %s: v2kind %r vs kind_v3 %r" % (_rid(sc), kind, kv))
    try:
        x = extra_raw(sc["k"], kind, sc["dt"], sc["h"])
    except ExtraRefused as ex:
        raise ExtraRefused("record %s: %s" % (_rid(sc), ex))
    dep = sc.get("depth")
    if x[1] == 1 and dep is not None and int(x[2]) != int(dep) + 1:
        raise ExtraRefused("record %s: log2(dt/h) %d != depth %s + 1" % (_rid(sc), int(x[2]), dep))
    return x


def _rid(sc):
    return "%s|%s|N%s|step%s|%s|k%s" % (sc.get("split"), sc.get("case"), sc.get("N"), sc.get("step"), sc.get("v2kind"),
                                        sc.get("k"))


def x_of(z, sc, consts, q_input, extra_spec):
    """float32 (26, *grid) inputs of one stored record: n2v2_train.x_of(z, consts, q_input) (the 23 channels, unchanged)
    + the 3 extra constant fields standardise(extra_raw_of_scalars(sc), extra_spec); z = the record npz (or a dict of
    its arrays), sc = its scalars, extra_spec = the net manifest's extra_inputs"""
    import n2v2_train as TR
    x23 = TR.x_of(z, consts, q_input)
    e = standardise(extra_raw_of_scalars(sc), extra_spec).astype(np.float32)
    return np.concatenate([x23, np.broadcast_to(e[:, None, None, None], (NEXTRA,) + x23.shape[1:])], axis=0)


def standardise(raw, spec):
    """(3,) or (n, 3) raw -> standardised with spec = manifest extra_inputs (float64)"""
    mu = np.asarray(spec["mu"], dtype=np.float64)
    sd = np.asarray(spec["sd"], dtype=np.float64)
    return (np.asarray(raw, dtype=np.float64) - mu) / sd


def extra_fields(raw, spec, shape, xp=np, dtype=None):
    """the 3 constant input fields (3, *shape) of one sample (run-time builder): standardise, broadcast"""
    c = standardise(raw, spec)
    a = xp.asarray(c, dtype=dtype) if dtype is not None else xp.asarray(c)
    return xp.broadcast_to(a.reshape((NEXTRA,) + (1,) * len(shape)), (NEXTRA,) + tuple(shape))


def extra_spec(mu=(0.0, 0.0, 0.0), sd=(1.0, 1.0, 1.0), how="identity (extend: provisional; il_train fits them)"):
    return dict(names=list(EXTRA_NAMES), channels=list(range(CIN0, CIN)), raw="il_net.extra_raw: [k, member flag (0 full "
                "step, 1 piece), log2(dt / h)]", mu=[float(x) for x in mu], sd=[float(x) for x in sd], standardise=how,
                rule=EXTRA_RULE)


# ------------------------------------------------------------------------------------------------ the extended net
def extend_params(P):
    """the parent's params with 3 zero input columns appended to the FIRST layer's weight (axis 1); every other array
    the same bytes"""
    W0, b0 = P[0]
    W0 = np.asarray(W0, dtype=np.float32)
    if W0.shape[1] != CIN0:
        raise ValueError("extend: first layer has %d inputs, want %d" % (W0.shape[1], CIN0))
    z = np.zeros((W0.shape[0], NEXTRA) + W0.shape[2:], dtype=np.float32)
    out = [(np.ascontiguousarray(np.concatenate([W0, z], axis=1)), np.asarray(b0, dtype=np.float32))]
    out += [(np.asarray(W, dtype=np.float32), np.asarray(b, dtype=np.float32)) for W, b in P[1:]]
    return out


def extra_weights(P):
    """the first-layer weights of the 3 extra channels"""
    return np.asarray(P[0][0])[:, CIN0:CIN]


def extend(src, out, stamp=True):
    """the extended checkpoint of the UNMARKED net in <src> at <out> (refuses an existing <out>, a stamped source, a
    source whose weights sha is not its manifest's or whose cin is not 23); then nzm.stamp_dir(<out>, <out>_zm)."""
    src, out = os.path.abspath(src), os.path.abspath(out)
    m = Mo.load_manifest(src)
    if m.get("net_zero_mean") or nzm.is_stamped(src):
        raise ValueError("il_net.extend: %s is zero-mean marked; start from the UNMARKED net" % src)
    ws = _sha(os.path.join(src, "weights.pkl"))
    if m.get("weights_sha256") != ws:
        raise ValueError("il_net.extend: %s weights sha %s != manifest %s" % (src, ws[:16], str(m.get("weights_sha256"))[:16]))
    if int(m.get("cin", -1)) != CIN0 or m.get("extra_inputs") is not None:
        raise ValueError("il_net.extend: %s cin %s (want %d, no extra_inputs)" % (src, m.get("cin"), CIN0))
    if os.path.exists(out) or (stamp and os.path.exists(out + "_zm")):
        raise ValueError("il_net.extend: %s (or its _zm) exists" % out)
    net0 = Mo.load_net(src)
    P = extend_params(net0.params)
    d, form = net0.d, net0.form
    sp = Mo.layer_spec(m["arch"], CIN, int(m["cout"]))
    net = Mo.Net(sp, P, dict(net0.meta), d, form)
    macs = Mo.macs_per_point(sp, d, form)
    nparams = int(sum(a * b * Mo.taps(d, form) + b for a, b, _ in sp))
    meta = {k: v for k, v in m.items() if k not in ("weights_sha256", "name", "framework")}
    meta.update(cin=CIN, macs_per_point=macs, params=nparams, extra_inputs=extra_spec(),
                il_extend=dict(parent_dir=src, parent_weights_sha256=ws,
                               parent_manifest_sha256=_sha(os.path.join(src, "manifest.json")),
                               parent_cin=CIN0, parent_macs_per_point=int(m["macs_per_point"]),
                               parent_params=m.get("params"), rule="first layer W[:, 23:26] = 0 (float32), every other "
                               "array byte-equal to the parent's; output bit-identical at the start (test_il_train)"))
    Mo.save_net(out, net, meta)
    r = dict(dir=out, weights_sha256=Mo.load_manifest(out)["weights_sha256"], cin=CIN, macs_per_point=macs, params=nparams,
             parent_weights_sha256=ws)
    if stamp:
        nzm.stamp_dir(out, out + "_zm")
        r.update(dir_zm=out + "_zm", weights_sha256_zm=Mo.load_manifest(out + "_zm")["weights_sha256"])
    return r


# ------------------------------------------------------------------------------------------------ the split forward
# Measured (laptop, jax CPU): ONE 26-channel first-layer convolution with W[:, 23:26] = 0 is NOT bit-identical to the
# parent's 23-channel one (the channel reduction is blocked differently: up to 1.8e-7 abs on O(1) outputs).  So the
# extended net's first layer is evaluated as two convolutions with the parent's exact op sequence:
#     y = [conv(x[:23], W[:, :23]) + b]  +  conv(x[23:26], W[:, 23:26])
# the bracket = the parent's own first layer (same ops, same shapes -> same bits), the second term = exactly 0 while
# the extra weights are 0 (y + 0 = y), then tanh and the remaining layers = the parent's.  Mathematically it is the
# 26-channel convolution (a convolution is linear in its input channels), the trained net included.
_ACT = {}


def forward_split(P, x, spec, d, form=Mo.DEFAULT_FORM):
    """Mo.forward of an extended (cin 26) net, first layer split as above; any other net: the original Mo.forward"""
    f0 = _ACT.get("forward0", Mo.forward)
    if int(spec[0][0]) != CIN or tuple(P[0][0].shape)[1] != CIN:
        return f0(P, x, spec, d, form)
    import jax.numpy as jnp
    (W0, b0), (_, co, dil) = P[0], spec[0]
    y = f0([(W0[:, :CIN0], b0)], x[:, :CIN0], [(CIN0, co, dil)], d, form)
    y = y + f0([(W0[:, CIN0:], jnp.zeros_like(b0))], x[:, CIN0:], [(NEXTRA, co, dil)], d, form)
    if len(P) == 1:
        return y
    h = jnp.tanh(y)
    return f0(P[1:], h, [tuple(s) for s in spec[1:]], d, form)


def activate():
    """ENTRY POINTS ONLY (il_train, the run-time driver of an extended net): in this process ml3d.g7.models.forward ->
    forward_split (it calls the original for every net that is not cin 26, so those are unchanged bit for bit).
    Net.infer / apply_batch and n2v2_train's jitted loss / val / predictor look forward up at call time, so they all
    take it.  Idempotent; returns a record."""
    if "forward0" not in _ACT:
        _ACT["forward0"] = Mo.forward
        forward_split.il_net_split = True
        Mo.forward = forward_split
    return dict(forward="ml3d.g7.models.forward -> il_net.forward_split (cin 26 only; others: the original)")


def check_extended(d, parent):
    """(ok, why): <d> is <parent> extended: same arrays, W[:, 23:26] == 0 exactly"""
    P0, P = Mo.load_params(parent), Mo.load_params(d)
    if len(P0) != len(P):
        return False, "layer count"
    W, W0 = np.asarray(P[0][0]), np.asarray(P0[0][0])
    if not np.array_equal(W[:, :CIN0], W0) or np.any(W[:, CIN0:] != 0):
        return False, "first layer"
    for (a, b), (a0, b0) in zip(P, P0):
        if not np.array_equal(np.asarray(b), np.asarray(b0)):
            return False, "bias"
    for (a, _), (a0, _) in zip(P[1:], P0[1:]):
        if not np.array_equal(np.asarray(a), np.asarray(a0)):
            return False, "layer weights"
    return True, "ok"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="extend an unmarked NN2 net by 3 zero-weight constant input channels")
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--expect-sha", default=None, help="the source's weights sha256 (64 hex), refused on mismatch")
    a = ap.parse_args()
    if a.expect_sha and _sha(os.path.join(a.src, "weights.pkl")) != a.expect_sha.strip().lower():
        raise SystemExit("REFUSED: %s weights sha != --expect-sha" % a.src)
    print(json.dumps(extend(a.src, a.out), indent=1))
