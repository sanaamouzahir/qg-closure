"""b1_n2c.py -- stage 1c (Sanaa 6 Dec): FIELD-COUPLED N2 and its parameter-matched uncoupled control.  New file beside
b1_n2.py (unchanged); numpy at import, jax inside the jax functions.

ONE change against N2: every layer also reads the MEAN OVER FIELDS of the previous layer (DeepSets-style, field-permutation
equivariant), through the same axis-shared dilated convolution (paper eq 5.1):
    h^{l+1}_f = sigma_l( b^l + A_{delta_l}[W^l_self](h^l_f) + A_{delta_l}[W^l_mix]( (1/n_f) sum_g h^l_g ) )
    A_delta[W](h)(i) = (1/d) sum_a sum_{j=-1..1} W_j h(i + j delta e_a)          (one W for every axis, as N2)
  Field f's input h^0_f = (d_k,f / s_f, d_(k-1),f / s_f); output y_f; correction c_f = s_f y_f (unchanged).
  The weights do not depend on d (axis-shared) nor on n_f (the mean is a fixed-size summary), so one set serves
  d = 1, 2, 3 with n_f = 1, 4, 5.  At n_f = 1 the mean IS h_f, so the layer is N2's with W = W_self + W_mix.
  Parameters: sum_l 2 * 3 C_l C_(l+1) + C_(l+1) = 2 x 264 + 17 = 545 (N2: 281).
CONTROL (the one bundled control, declared): N2 WIDENED, uncoupled, channels 2 -> 12 -> 12 -> 1:
  3 w^2 + 11 w + 1 = 565 parameters at w = 12 (closest width to 545; w = 11 gives 485), so coupling is not confounded
  with size.
Params: a list of 3 layers; a coupled layer = (W_self, W_mix, b), an uncoupled layer = (W, b); W (C_out, C_in, 3)."""
import math

import numpy as np

DIL = (1, 4, 8)
ACT = ("tanh", "tanh", "identity")
ARCHS = {"n2c": dict(ch=(2, 8, 8, 1), coupled=True), "n2w12": dict(ch=(2, 12, 12, 1), coupled=False),
         "n2": dict(ch=(2, 8, 8, 1), coupled=False)}


def n_params_of(arch):
    a = ARCHS[arch]
    ch, k = a["ch"], (2 if a["coupled"] else 1)
    return sum(k * 3 * ch[i] * ch[i + 1] + ch[i + 1] for i in range(3))


assert n_params_of("n2c") == 545 and n_params_of("n2w12") == 565 and n_params_of("n2") == 281


def n_params(P):
    return int(sum(np.size(x) for layer in P for x in layer))


def init_params(seed, arch, zero_last=True, dtype=np.float32):
    """N2's init rule (std 1 / sqrt(3 C_in) per conv; the mix conv the same; biases 0; last layer zero -> output 0)"""
    a = ARCHS[arch]
    ch = a["ch"]
    rng = np.random.default_rng([20261206, int(seed), len(arch)])
    P = []
    for i in range(3):
        Ws = [rng.normal(size=(ch[i + 1], ch[i], 3)) / math.sqrt(3 * ch[i]) for _ in range(2 if a["coupled"] else 1)]
        if zero_last and i == 2:
            Ws = [np.zeros_like(W) for W in Ws]
        P.append(tuple(W.astype(dtype) for W in Ws) + (np.zeros(ch[i + 1], dtype),))
    return P


def random_params(seed, arch, dtype=np.float64):
    """every weight and bias random (tests only)"""
    a = ARCHS[arch]
    ch = a["ch"]
    rng = np.random.default_rng([11, int(seed), len(arch)])
    P = []
    for i in range(3):
        Ws = [rng.normal(size=(ch[i + 1], ch[i], 3)) / math.sqrt(3 * ch[i]) for _ in range(2 if a["coupled"] else 1)]
        P.append(tuple(W.astype(dtype) for W in Ws) + ((0.3 * rng.normal(size=ch[i + 1])).astype(dtype),))
    return P


def state_dict(P):
    return {"l%d.%d" % (i, j): x for i, layer in enumerate(P) for j, x in enumerate(layer)}


def from_state_dict(sd):
    out = []
    for i in range(3):
        n = len([k for k in sd if k.startswith("l%d." % i)])
        out.append(tuple(sd["l%d.%d" % (i, j)] for j in range(n)))
    return out


# ------------------------------------------------------------------------------------------------ the axis-shared conv
def _conv(xp, h, W, delta, nd):
    """A_delta[W](h): h (..., C_in, *grid) with nd trailing grid axes -> (..., C_out, *grid)"""
    lead = h.ndim - nd - 1
    out = xp.einsum("oc,...c" + "xyz"[:nd] + "->...o" + "xyz"[:nd], W[:, :, 1], h)
    side = 0.0
    for a in range(nd):
        ax = lead + 1 + a
        side = side + xp.einsum("oc,...c" + "xyz"[:nd] + "->...o" + "xyz"[:nd], W[:, :, 0], xp.roll(h, delta, axis=ax))
        side = side + xp.einsum("oc,...c" + "xyz"[:nd] + "->...o" + "xyz"[:nd], W[:, :, 2], xp.roll(h, -delta, axis=ax))
    return out + side / nd


def _forward(xp, P, X):
    """X (B, n_f, 2, *grid) -> y (B, n_f, *grid); coupled layers read the mean over the field axis (axis 1)"""
    nd = X.ndim - 3
    h = X
    for layer, dl, ac in zip(P, DIL, ACT):
        b = layer[-1].astype(h.dtype).reshape((1, 1, -1) + (1,) * nd)
        pre = _conv(xp, h, layer[0].astype(h.dtype), dl, nd) + b
        if len(layer) == 3:
            m = xp.mean(h, axis=1, keepdims=True)
            pre = pre + _conv(xp, m, layer[1].astype(h.dtype), dl, nd)
        h = xp.tanh(pre) if ac == "tanh" else pre
    return h[:, :, 0]


def forward_np(P, X):
    return _forward(np, P, X)


def forward_jax(P, X):
    import jax.numpy as jnp
    return _forward(jnp, P, X)


def correction_np(P, dk, dprev=None, project=False):
    """c (n_f, *grid) = s * y for ONE record (dk (n_f, *grid)), through b1_n2.inputs (s = 0 -> inputs 0)"""
    import b1_n2 as N
    Xf, s = N.inputs(dk, dprev)
    y = forward_np(P, Xf[None])[0]
    c = s.reshape((-1,) + (1,) * (dk.ndim - 1)) * y
    return N.p0(c) if project else c
