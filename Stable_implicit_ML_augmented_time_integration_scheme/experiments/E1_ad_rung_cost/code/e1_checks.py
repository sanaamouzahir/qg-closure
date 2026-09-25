"""E1 correctness checks (Section 5), all in double.  Shared by audit_jet.py and run_E1.py."""
import numpy as np
import jax.numpy as jnp


def rel_l2(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


CELLWISE_METRIC_VERSION = 2   # L009: bumped when the per-cell metric definition changes


def cellwise(a, b, thresh=1e-8):
    """Per-cell discrepancy of a against the reference b, reported two ways.

    max_abs_over_maxref = max|a-b| / max|b|   (PRIMARY per-cell number: normalized absolute)
    max_rel_floored     = max |a-b| / (|b| + 1e-6 max|b|);  n_above / frac_above_<thresh>
                          count cells whose floored relative discrepancy exceeds thresh.

    Why (metric version 2): version 1 used |a-b| / (|b| + 1e-12 max|b|).  With that floor a
    cell where b crosses zero has a denominator ~1e-12 max|b|, so round-off-level |a-b| reads
    as O(1) relative error.  Observed: 0.37% of cells flagged in the smooth viscous-only term
    set (B) at 128^3, run 23614136 tasks 2 and 5.  Set B has is_convective_flux=false
    (results/production_23614136/configs/weno_B_128/numerical_setup.json), so the WENO/Riemann branches are not in its
    residual and branch disagreement is not the expected cause; zero-crossings of b are
    the hypothesis this version tests (not verified cell-by-cell in 23614136: compare
    max_abs_over_maxref against max_rel_floored on the rerun).  The normalized absolute number has no
    such pole; the 1e-6 floor keeps the relative view but caps the zero-crossing blow-up at
    1e6 x (|a-b| / max|b|).  Still separates spread round-off (many cells, small) from branch
    disagreement at nonsmooth points (few cells, O(1))."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    absd = np.abs(a - b)
    bmax = float(np.abs(b).max())
    rel = absd / (np.abs(b) + 1e-6 * bmax + 1e-300)
    return {"cellwise_metric_version": CELLWISE_METRIC_VERSION,
            "max_abs_over_maxref": float(absd.max() / max(bmax, 1e-300)),
            "max_rel_floored": float(rel.max()),
            "rel_floor": "1e-6*max|b|",
            "frac_above_%g" % thresh: float((rel > thresh).mean()),
            "n_above": int((rel > thresh).sum()), "n_cells": int(rel.size)}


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
