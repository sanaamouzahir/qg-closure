"""b1_n2.py -- N2, the dimension-agnostic corrector of the big training, stage 1 (order TO_LANE_BIG_TRAINING_STAGE1_20261203,
sections 3 and 4; paper rev6b eq (5.1), Table 3).  New file; numpy only at import (jax imported inside the jax functions).

The shared layer (eq 5.1), periodic grid, d spatial axes, the SAME W^l along every axis:
    h^{l+1}_c(i) = sigma_l( b^l_c + (1/d) sum_a sum_c' sum_{j=-1..1} W^l_{c c' j} h^l_{c'}(i + j delta_l e_a) )
  The j = 0 term is the same on every axis, so (1/d) sum_a of it = W^l_{c c' 0} h(i) exactly; it is computed once.
  W^l has shape (C_{l+1}, C_l, 3), index j + 1 (0: offset -delta, 1: centre, 2: +delta).
N2 (Table 3): 3 layers, dilations 1, 4, 8, channels 2 -> 8 -> 8 -> 1, tanh, tanh, identity; 281 parameters for every d;
receptive field 1 + 2 (1 + 4 + 8) = 27 cells per axis.
Evaluation: ONCE PER FIELD with the same weights.  Field f's input = (d_k,f / s_f, d_(k-1),f / s_f), s_f = max_i |(d_k)_f|
(s_f = 0 -> both channels 0); output y_f; correction c_f = s_f y_f (deployment: c = P_0(s * y), P_0 = minus the grid mean of
each field).  d_(k-1) = 0 when there is no previous update.

Parameters: a list of 3 (W, b) pairs, float32 for training (as NN-OOL), any float dtype for the numpy reference.
State dict names: l0.W, l0.b, l1.W, l1.b, l2.W, l2.b (test T5)."""
import math

import numpy as np

DIL = (1, 4, 8)
CH = (2, 8, 8, 1)
ACT = ("tanh", "tanh", "identity")
N_PARAMS = sum(3 * CH[i] * CH[i + 1] + CH[i + 1] for i in range(3))
assert N_PARAMS == 281
RF = 1 + 2 * sum(DIL)                                   # 27
HALF = sum(DIL)                                         # 13


def n_params(P):
    return int(sum(np.size(W) + np.size(b) for W, b in P))


def state_dict(P):
    return {"l%d.%s" % (i, k): v for i, (W, b) in enumerate(P) for k, v in (("W", W), ("b", b))}


def from_state_dict(sd):
    return [(sd["l%d.W" % i], sd["l%d.b" % i]) for i in range(3)]


def init_params(seed, zero_last=True, dtype=np.float32):
    """He-style normal (std 1 / sqrt(3 C_in), the fan-in of one axis pass), biases 0; the LAST layer zero by default
    (step 0: N2 = 0, so an arm with a frozen base starts exactly at the base) -- NN-OOL's init rule (j4_nn.init_params)"""
    rng = np.random.default_rng([20261203, int(seed)])
    P = []
    for i in range(3):
        W = rng.normal(size=(CH[i + 1], CH[i], 3)) / math.sqrt(3 * CH[i])
        if zero_last and i == 2:
            W = np.zeros_like(W)
        P.append((W.astype(dtype), np.zeros(CH[i + 1], dtype)))
    return P


def random_params(seed, dtype=np.float64, scale=1.0):
    """fully random weights AND biases (tests only: every layer active)"""
    rng = np.random.default_rng([7, int(seed)])
    return [((scale * rng.normal(size=(CH[i + 1], CH[i], 3)) / math.sqrt(3 * CH[i])).astype(dtype),
             (0.3 * rng.normal(size=CH[i + 1])).astype(dtype)) for i in range(3)]


# ------------------------------------------------------------------------------------------------ numpy reference
def _act(name, x, xp):
    return xp.tanh(x) if name == "tanh" else x


def layer_pre_np(h, W, b, delta):
    """pre-activation of one shared layer; h (B, C_in, *grid) -> (B, C_out, *grid)"""
    nd = h.ndim - 2
    out = np.einsum("oc,bc...->bo...", W[:, :, 1], h)
    side = 0.0
    for a in range(nd):
        ax = 2 + a
        side = side + np.einsum("oc,bc...->bo...", W[:, :, 0], np.roll(h, delta, axis=ax))    # h(i - delta e_a)
        side = side + np.einsum("oc,bc...->bo...", W[:, :, 2], np.roll(h, -delta, axis=ax))   # h(i + delta e_a)
    return out + side / nd + b.reshape((1, -1) + (1,) * nd)


def forward_np(P, x):
    """x (B, 2, *grid) -> y (B, *grid)"""
    h = x
    for (W, b), dl, ac in zip(P, DIL, ACT):
        h = _act(ac, layer_pre_np(h, W, b, dl), np)
    return h[:, 0]


# ------------------------------------------------------------------------------------------------ jax
def forward_jax(P, x):
    """the same map in jax (jit-able); x (B, 2, *grid) -> (B, *grid); computes in x's dtype"""
    import jax.numpy as jnp
    nd = x.ndim - 2
    h = x
    for (W, b), dl, ac in zip(P, DIL, ACT):
        W = W.astype(h.dtype)
        out = jnp.einsum("oc,bc...->bo...", W[:, :, 1], h)
        side = 0.0
        for a in range(nd):
            ax = 2 + a
            side = side + jnp.einsum("oc,bc...->bo...", W[:, :, 0], jnp.roll(h, dl, axis=ax))
            side = side + jnp.einsum("oc,bc...->bo...", W[:, :, 2], jnp.roll(h, -dl, axis=ax))
        h = out + side / nd + b.astype(h.dtype).reshape((1, -1) + (1,) * nd)
        if ac == "tanh":
            h = jnp.tanh(h)
    return h[:, 0]


# ------------------------------------------------------------------------------------------------ inputs / correction
def scales(dk):
    """s_f = max_i |(d_k)_f|, dk (n_f, *grid) -> (n_f,)"""
    return np.max(np.abs(dk.reshape(dk.shape[0], -1)), axis=1)


def inputs(dk, dprev=None):
    """(X (n_f, 2, *grid) float64, s (n_f,)): per field (d_k / s, d_(k-1) / s); s = 0 -> zeros; d_(k-1) absent -> zeros"""
    s = scales(dk)
    inv = np.where(s > 0, 1.0 / np.where(s > 0, s, 1.0), 0.0)
    b = inv.reshape((-1,) + (1,) * (dk.ndim - 1))
    dp = np.zeros_like(dk) if dprev is None else dprev
    return np.stack([dk * b, dp * b], axis=1), s


def target(ustar, uk, dk, s=None):
    """y = (u* - u_k - d_k) / s per field (s = 0 -> 0), and e = u* - u_k - d_k"""
    s = scales(dk) if s is None else s
    e = ustar - uk - dk
    inv = np.where(s > 0, 1.0 / np.where(s > 0, s, 1.0), 0.0)
    return e * inv.reshape((-1,) + (1,) * (dk.ndim - 1)), e


def p0(c):
    """P_0: remove the grid mean of each field"""
    m = c.reshape(c.shape[0], -1).mean(axis=1)
    return c - m.reshape((-1,) + (1,) * (c.ndim - 1))


def correction_np(P, dk, dprev=None, base=None, project=True):
    """c_k = P_0(s * (base(x) + N2(x))) in numpy (base: callable X -> (n_f, *grid) or None)"""
    X, s = inputs(dk, dprev)
    y = forward_np(P, X)
    if base is not None:
        y = y + base(X)
    c = s.reshape((-1,) + (1,) * (dk.ndim - 1)) * y
    return p0(c) if project else c


# ------------------------------------------------------------------------------------------------ fold (T7)
def fold_layer0_d3(W0, offs7, n_f=5):
    """the first layer at d = 3 as an equivalent dense map on A-L1's 70 columns: (n_f, C1, 10 * len(offs7)) with column
    index g * len(offs7) + o_index (A-L1's order: g = 0..4 d_k of field g, 5..9 d_(k-1) of field g - 5; offs7 =
    j4_cf.offs_of((1,)) = [(None, 0), (ax, +1), (ax, -1), ...], value at i + o e_ax).  Field f's evaluation reads columns
    (f, o) through channel 0 and (5 + f, o) through channel 1; centre weight W[:, :, 1] (the (1/d) sum over d equal terms),
    off-centre (1/d) W[:, :, 2] for +1 and (1/d) W[:, :, 0] for -1."""
    W0 = np.asarray(W0, np.float64)
    no = len(offs7)
    D = np.zeros((n_f, W0.shape[0], 10 * no))
    for f in range(n_f):
        for ch, g in ((0, f), (1, 5 + f)):
            for oi, (ax, o) in enumerate(offs7):
                if ax is None:
                    D[f, :, g * no + oi] = W0[:, ch, 1]
                else:
                    D[f, :, g * no + oi] = W0[:, ch, 2 if o == 1 else 0] / 3.0
    return D


def reach_set(nd):
    """the cells N2 reads at d = nd: offsets sum_l o_l e_(a_l), o_l in {0, +-delta_l}, any axes a_l"""
    S = {tuple([0] * nd)}
    for dl in DIL:
        S2 = set()
        for v in S:
            S2.add(v)
            for a in range(nd):
                for sg in (1, -1):
                    w = list(v)
                    w[a] += sg * dl
                    S2.add(tuple(w))
        S = S2
    return S
