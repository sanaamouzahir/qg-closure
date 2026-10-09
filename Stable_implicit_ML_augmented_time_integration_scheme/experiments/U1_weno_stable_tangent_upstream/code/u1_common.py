"""U1 shared helpers: the patched WENO5Z (local branch u1-weno5z-stable-tangent, on sys.path as jaxfluids) and the
stock WENO5Z (stock_weno5z_819edcd.py = `git show main:` of the same file, class renamed StockWENO5Z only).

Precision is decided by the caller BEFORE importing this module (jax_enable_x64 read by jaxfluids' PrecisionConfig).
"""
import contextlib
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from jaxfluids.stencils.reconstruction.shock_capturing.weno.weno5_z import WENO5Z  # noqa: E402  (patched)
from jaxfluids.stencils.reconstruction.shock_capturing.weno import weno5_z as _w5z_module  # noqa: E402
from stock_weno5z_819edcd import StockWENO5Z  # noqa: E402

assert hasattr(_w5z_module, "_weno5z_cell_face"), "jaxfluids on sys.path is not the patched branch"


@contextlib.contextmanager
def stock_rule():
    """Class-level switch: WENO5Z.reconstruct_xi -> the stock method (for residuals built through JAX-Fluids).
    Everything traced inside the context uses the stock code path."""
    patched = WENO5Z.reconstruct_xi
    WENO5Z.reconstruct_xi = StockWENO5Z.reconstruct_xi
    try:
        yield
    finally:
        WENO5Z.reconstruct_xi = patched


def line_stencils(nh=3):
    """Patched and stock instances for a 1D line (x active, y/z inactive)."""
    return WENO5Z(nh=nh, inactive_axes=["y", "z"]), StockWENO5Z(nh=nh, inactive_axes=["y", "z"])


def faces_1d(rs):
    """f(u) for a 1D buffer u (length L, halos included): both faces (j=0,1) of the x reconstruction, flattened."""
    def f(u):
        b = u[:, None, None]
        return jnp.concatenate([rs.reconstruct_xi(b, 0, 0).ravel(), rs.reconstruct_xi(b, 0, 1).ravel()])
    return f


def faces_field(rs):
    """f(U) for a periodic-padded field buffer (C, N+2nh, N+2nh, N+2nh): all faces, 3 axes, both j, flattened."""
    def f(U):
        outs = []
        for ax in range(3):
            for j in (0, 1):
                outs.append(rs.reconstruct_xi(U, ax, j).ravel())
        return jnp.concatenate(outs)
    return f


def rel(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def unit(rng, shape, dtype):
    v = rng.standard_normal(shape)
    return jnp.asarray(v / np.linalg.norm(v), dtype=dtype)


def linearity(jv, v, w, alphas=(3.0,)):
    """jv: v -> J v.  additivity = ||J(v+w) - Jv - Jw|| / ||Jv + Jw||;  homogeneity(a) = ||J(a v) - a Jv|| / ||a Jv||;
    also the per-entry defect vector for face counting."""
    Jv, Jw, Jvw = jv(v), jv(w), jv(v + w)
    d = np.asarray(Jvw - Jv - Jw, dtype=np.float64)
    s = np.asarray(Jv + Jw, dtype=np.float64)
    out = {"additivity": float(np.linalg.norm(d) / max(np.linalg.norm(s), 1e-300))}
    for a in alphas:
        Ja = np.asarray(jv(a * v), dtype=np.float64)
        out["homogeneity_%g" % a] = float(np.linalg.norm(Ja - a * np.asarray(Jv)) /
                                          max(np.linalg.norm(a * np.asarray(Jv)), 1e-300))
    return out, np.abs(d), np.abs(s)


def bits_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return bool(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes())


def max_bit_diff(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = np.abs(a - b)
    k = int(np.argmax(d)) if d.size else 0
    return {"max_abs": float(d.max()) if d.size else 0.0, "n_diff": int(np.count_nonzero(a != b)),
            "argmax_flat": k}
