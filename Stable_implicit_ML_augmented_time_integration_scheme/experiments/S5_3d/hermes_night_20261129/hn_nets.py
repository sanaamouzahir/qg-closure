"""hn_nets.py -- HERMES night J1: the three maps of spec v4.1 section 3, jax, batched.  No jax at import.

  N2      y = ml3d.g7.models.forward(P, x26, dil2t_w8 26 -> 8 -> 8 -> 5, sep, dilations 1, 4, 8) (2,829 parameters),
          c = (sigma_N max|d_k|) * y                      sigma_N = fitted on the training records (v2_net.norm_meta)
  LIN     c = (sigma_L max|d_k|) * (W x), x = channels 0..9 (d_k / max|d_k|, d_(k-1) / max|d_k|) at the centre and
          the offsets +-1, +-4, +-8 of each axis (t1_geom.offsets order), W (5, 190) from lin_fit (sigma_L stored with it)
  LIN+N2  c = LIN + N2 (W frozen, last layer of N2 zero at the start)
c is applied unprojected (Test 1's stencil convention); r_proj (the run time's zero-mean projection of c per field,
v2_unroll.correction) is reported beside r.
r = |e - c|_S / |e|_S, |a|_S^2 = sum_f w_f^2 sum_i a_f(i)^2."""
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hn_common as H  # noqa: E402

ARCH, CIN, COUT, FORM = "dil2t_w8", 26, 5, "sep"
NETS = ("N2", "LIN", "LIN+N2")


def spec():
    from ml3d.g7 import models as Mo
    return Mo.layer_spec(ARCH, CIN, COUT)


def init_n2(seed):
    """v2_net.fresh(seed) (torch default rule, numpy default_rng(seed)), last layer (weights and bias) zero"""
    sys.path.insert(0, os.path.join(H.S5, "v2_trainer_20261122"))
    import v2_net as VN
    P, _ = VN.fresh(int(seed))
    P = [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in P]
    W, b = P[-1]
    P[-1] = (np.zeros_like(W), np.zeros_like(b))
    return P


def n_params(P):
    return int(sum(np.size(W) + np.size(b) for W, b in P))


def lin_apply(W, x10):
    """(B, 5, ...) = sum_j W[:, j] x_j, x_j = x10[:, g] shifted: x_g(i + o e_ax) = roll(x_g, -o, ax)  (t1_geom.apply_full)"""
    import jax.numpy as jnp
    sys.path.insert(0, H.T1)
    import t1_geom as TG
    out = 0.0
    j = 0
    for g in range(10):
        for ax, o in TG.offsets():
            xs = x10[:, g] if ax is None else jnp.roll(x10[:, g], -o, axis=1 + ax)
            out = out + W[None, :, j, None, None, None] * xs[:, None]
            j += 1
    return out


def n2_apply(P, x26):
    from ml3d.g7 import models as Mo
    return Mo.forward(P, x26, spec(), 3, FORM)


def correction(kind, P, Wl, x26, sdN, sdL):
    """c (B, 5, ...) float32; sdN = sigma_N max|d_k| (B, 5), sdL = sigma_L max|d_k| (B, 5)"""
    b = lambda a: a[:, :, None, None, None]  # noqa: E731
    c = 0.0
    if kind in ("LIN", "LIN+N2"):
        c = c + b(sdL) * lin_apply(Wl, x26[:, :10])
    if kind in ("N2", "LIN+N2"):
        c = c + b(sdN) * n2_apply(P, x26)
    return c


def r_of(e, c, w):
    """per record |e - c|_S / |e|_S and the same with c projected to zero mean per field"""
    import jax.numpy as jnp
    w2 = (w ** 2)[:, :, None, None, None]
    ne2 = jnp.sum(w2 * e * e, axis=(1, 2, 3, 4))
    r = jnp.sqrt(jnp.sum(w2 * (e - c) ** 2, axis=(1, 2, 3, 4)) / ne2)
    cp = c - jnp.mean(c, axis=(2, 3, 4), keepdims=True)
    rp = jnp.sqrt(jnp.sum(w2 * (e - cp) ** 2, axis=(1, 2, 3, 4)) / ne2)
    return r, rp


def losses(kind_loss, r, e, c, w, nd, wq_over_wm, qhat):
    """per-batch scalar loss: L_log = mean 1/2 ln(r^2 + d^2); L_sav = mean 1/2 ln(r^2 + d^2) / ln(1/qhat_c);
    L_E = mean (w_q / wm) |e - c|_S^2 / |d_k|_S^2 (Part II (5.5) = t2_core loss E)"""
    import jax.numpy as jnp
    if kind_loss == "L_log":
        return jnp.mean(0.5 * jnp.log(r * r + H.DELTA ** 2))
    if kind_loss == "L_sav":
        qc = jnp.clip(qhat, H.QCLIP[0], H.QCLIP[1])
        return jnp.mean(0.5 * jnp.log(r * r + H.DELTA ** 2) / jnp.log(1.0 / qc))
    if kind_loss == "L_E":
        w2 = (w ** 2)[:, :, None, None, None]
        res2 = jnp.sum(w2 * (e - c) ** 2, axis=(1, 2, 3, 4))
        return jnp.mean(wq_over_wm * res2 / (nd * nd))
    raise ValueError(kind_loss)
