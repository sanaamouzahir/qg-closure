"""ht_n2.py -- the stage-1c N2 corrector IN THE SOLVER, for d = 1, 2, 3 (HERMES-vs-HERM test job, Sanaa's order of 7 Dec
2026).  New file; numpy only at import (jax inside the jax functions).  NO re-implementation of the network: the forward is
b1_n2c.forward_jax / forward_np (stage 1c's own module), the inputs are b1_rec.xy's rule, the output is the trainer's
deployed form (b1_train header: c = s * N2(x); deployed c = P_0(c)).

  per field f of the case's network view (d = 1: n_f 1; d = 2: n_f 4; d = 3: n_f 5):
     s_f = max_i |(d_k)_f|;  X_f = (d_k,f / s_f, d_(k-1),f / s_f) formed in float64 then cast to float32 (b1_rec.xy, the
     'x19 rule'; s_f = 0 -> both channels 0);  y = N2(X) in float32 (b1_n2c.forward_jax with the float32 weights, all fields
     of the record together: the coupled arm reads the mean over fields);  c_f = s_f y_f (float64);  c = P_0(c) (minus the
     grid mean of each field).
  The solver's layout <-> the network's view (exactly b1_rec.view's rule for the training records):
     'd3'          (5, nx, ny, nz) as is
     'slab'        (5, nx, ny, nz) 2-D slab: z = 0 taken, field 3 (rho w) dropped -> (4, nx, ny); back: c broadcast over z,
                   rho w component 0   (b1_rec._slab_view with B1_SLAB_REL_TOL 1e-2, the ruling the network was trained under)
     'd1'          (M,) -> (1, M)
     'd1_p0slot'   (M + 1,) low-Mach heated gas [T_0..T_(M-1), p0]: the network acts on the T field; the p0 slot gets c = 0
                   (it is a global scalar, not a field on the grid; no 1-D training equation had one -- declared)
ARMS (the two kept stage-1c checkpoints, job 31988172, RUN big1/train_1c_1; sha256 = SHA256_outputs.txt = ORCD sha256sum):
  N2C  field-coupled N2, 545 parameters (LPC_s0)        N2W  uncoupled N2 widened 2-12-12-1, 565 parameters (LPW_s2)"""
import hashlib
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIG1 = os.path.join(os.path.dirname(HERE), "hermes_big1_20261203")
if BIG1 not in sys.path:
    sys.path.insert(0, BIG1)
import b1_n2c as C  # noqa: E402  (numpy at import)

ARMS = {
    "N2C": dict(name="LPC_s0", arch="n2c", params=545,
                sha256="c883e01a0a11d0e6b436a0ba351837ed62ccac7b27e9e16e9fa608e5e506b018",
                src="/orcd/scratch/orcd/010/sanaamz/big1/train_1c_1/train/LPC_s0/params_final.pkl"),
    "N2W": dict(name="LPW_s2", arch="n2w12", params=565,
                sha256="5817a175a4fa5601496048cd04baf0f8443a320251a9a4097d6abd4e57db459b",
                src="/orcd/scratch/orcd/010/sanaamz/big1/train_1c_1/train/LPW_s2/params_final.pkl"),
}
LAYOUTS = ("d3", "slab", "d1", "d1_p0slot")
RHOW = 3
NF = {"d3": 5, "slab": 4, "d1": 1, "d1_p0slot": 1}
DIM = {"d3": 3, "slab": 2, "d1": 1, "d1_p0slot": 1}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load(path, arm):
    """the pinned checkpoint -> list of float32 numpy layers (b1_n2c layout); refuses any other file (SystemExit 2)"""
    spec = ARMS[arm]
    got = sha256(path) if os.path.isfile(path) else None
    if got != spec["sha256"]:
        raise SystemExit("ht_n2: %s has sha256 %s; arm %s requires %s (%s)" % (path, got, arm, spec["sha256"], spec["src"]))
    z = pickle.load(open(path, "rb"))
    if z.get("arch") != spec["arch"]:
        raise SystemExit("ht_n2: %s arch %r, arm %s requires %r" % (path, z.get("arch"), arm, spec["arch"]))
    P = [tuple(np.asarray(x, np.float32) for x in layer) for layer in C.from_state_dict(z["state_dict"])]
    if C.n_params(P) != spec["params"] or C.n_params(P) != C.n_params_of(spec["arch"]):
        raise SystemExit("ht_n2: %s has %d parameters, arm %s requires %d" % (path, C.n_params(P), arm, spec["params"]))
    if not all(np.all(np.isfinite(x)) for layer in P for x in layer):
        raise SystemExit("ht_n2: non-finite weights in %s" % path)
    return P


# ------------------------------------------------------------------------------------------------ layout <-> view
def view(xp, a, layout):
    if layout == "d3":
        return a
    if layout == "slab":
        v = a[..., 0]
        return xp.concatenate([v[:RHOW], v[RHOW + 1:]], axis=0)
    if layout == "d1":
        return a.reshape(1, -1)
    if layout == "d1_p0slot":
        return a[:-1].reshape(1, -1)
    raise ValueError("ht_n2: layout %r" % layout)


def embed(xp, c, like, layout):
    if layout == "d3":
        return c
    if layout == "slab":
        z = xp.zeros_like(c[:1])
        c5 = xp.concatenate([c[:RHOW], z, c[RHOW:]], axis=0)
        return xp.broadcast_to(c5[..., None], like.shape) * xp.ones((), c.dtype)
    if layout == "d1":
        return c.reshape(like.shape)
    if layout == "d1_p0slot":
        return xp.concatenate([c.reshape(-1), xp.zeros((1,), c.dtype)])
    raise ValueError("ht_n2: layout %r" % layout)


# ------------------------------------------------------------------------------------------------ the fire
def _fire(xp, fwd, P, d, dp, layout):
    dk = view(xp, d, layout)
    dpv = xp.zeros_like(dk) if dp is None else view(xp, dp, layout)
    nf = dk.shape[0]
    s = xp.max(xp.abs(dk.reshape(nf, -1)), axis=1)
    bshape = (nf,) + (1,) * (dk.ndim - 1)
    inv = xp.where(s > 0, 1.0 / xp.where(s > 0, s, 1.0), 0.0).reshape(bshape)
    X = xp.stack([dk * inv, dpv * inv], axis=1).astype(xp.float32)          # b1_rec.xy: float64 division, then the cast
    y = fwd(P, X[None])[0].astype(xp.float64)
    c = s.reshape(bshape) * y
    m = c.reshape(nf, -1).mean(axis=1).reshape(bshape)                       # P_0 (b1_n2.p0)
    return embed(xp, c - m, d, layout)


def fire_np(P, d, dp, layout):
    """numpy reference (the same rule through b1_n2c.forward_np)"""
    return _fire(np, C.forward_np, P, np.asarray(d, np.float64), None if dp is None else np.asarray(dp, np.float64), layout)


def offline_c(P, dk_view, dp_view):
    """the OFFLINE evaluation path of stage 1c on the network's view (b1_rec.xy -> b1_train.r_record): X from b1_rec.xy,
    y = b1_n2c.forward_jax(jnp(P), jnp(X[None])) cast float64, c = s y, then the deployed P_0 (b1_n2.p0)"""
    import jax.numpy as jnp
    import b1_rec as BR
    import b1_n2 as N
    nf = dk_view.shape[0]
    rec = dict(dk=dk_view, dprev=dp_view, w=np.ones(nf), uk=np.zeros_like(dk_view), ustar=dk_view + 1.0,
               m=dict(rid="parity"), nu=float("nan"))
    q = BR.xy(rec)
    Pj = [tuple(jnp.asarray(x) for x in layer) for layer in P]
    y = np.asarray(C.forward_jax(Pj, jnp.asarray(q["X"][None])), np.float64)[0]
    return N.p0(y * q["s"].reshape((-1,) + (1,) * (dk_view.ndim - 1)))


def fire_fn(P, layout):
    """jitted f(d, dp) -> c in the solver's layout (float64); dp None -> zeros (d_(k-1) absent)"""
    import jax
    import jax.numpy as jnp
    Pj = [tuple(jnp.asarray(x, jnp.float32) for x in layer) for layer in P]

    @jax.jit
    def f(d, dp):
        return _fire(jnp, C.forward_jax, Pj, d, dp, layout)
    return f


def time_fire(f, shape, reps=30, warm=5, seed=0):
    """the fire timed ALONE (hn_inloop.time_lin's rule: 5 warm-ups, median of 30 blocked calls) on one state of `shape`"""
    import jax
    import jax.numpy as jnp
    rng = np.random.default_rng(seed)
    d = jnp.asarray(rng.normal(size=shape))
    dp = jnp.asarray(rng.normal(size=shape))
    for _ in range(warm):
        jax.block_until_ready(f(d, dp))
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(f(d, dp))
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), [float(x) for x in ts]
