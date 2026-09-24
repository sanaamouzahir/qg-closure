"""E1 correctness checks (Section 5), all in double.  Shared by audit_jet.py and run_E1.py."""
import numpy as np
import jax.numpy as jnp


def rel_l2(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def cellwise(a, b, thresh=1e-8):
    """Per-cell discrepancy |a-b| / (|b| + eps*max|b|): max, and the fraction of cells above thresh.
    Distinguishes a spread rounding/cancellation error (many cells, small) from a branch
    disagreement at nonsmooth points (few cells, O(1))."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    scale = np.abs(b) + 1e-12 * np.abs(b).max()
    d = np.abs(a - b) / scale
    return {"max_cellwise": float(d.max()), "frac_above_%g" % thresh: float((d > thresh).mean()),
            "n_above": int((d > thresh).sum()), "n_cells": int(d.size)}


def check_d1_vs_fd(f, d1, u, v):
    """Spec check 1: central FD in direction v, eps = 1e-6 * ||u||_inf / ||v||_inf."""
    eps = 1e-6 * float(jnp.max(jnp.abs(u))) / float(jnp.max(jnp.abs(v)))
    fd = (f(u + eps * v) - f(u - eps * v)) / (2 * eps)
    ad = d1(u, v)
    return {"eps": eps, "rel_l2": rel_l2(fd, ad), **cellwise(fd, ad, 1e-6)}


def check_d2_symmetry(d2, u, v, w):
    """Spec check 2: f''(u)[v,w] == f''(u)[w,v]."""
    a, b = d2(u, v, w), d2(u, w, v)
    return {"rel_l2": rel_l2(a, b), **cellwise(a, b, 1e-10)}


def check_jet_vs_nested(jet_terms, nested_terms):
    """Spec check 3, per order: global rel-l2 plus the per-cell localisation."""
    return [{"order": k + 1, "rel_l2": rel_l2(j, n), **cellwise(j, n, 1e-8)}
            for k, (j, n) in enumerate(zip(jet_terms, nested_terms))]


def finite(x):
    return bool(np.isfinite(np.asarray(x)).all())
