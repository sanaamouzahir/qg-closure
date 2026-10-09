"""E13 PART_A: what the floored WENO5-Z smoothness parameter changes (no solves).
For each cell state u_n: (1) operator change |f_eps(u) - f(u)| / |f(u)|; (2) FD non-additivity of the full-residual
slope product: |J(v1+v2) - J v1 - J v2| / |J v1 + J v2| with FD step 1e-7 (digest C1: 0.15 at the 1e-4 wave with
eps = 1e-40), for f and f_eps; (3) linear-weight share: fraction of faces x fields whose floored weights are within
1e-3 of the linear weights; (4) weight sensitivity: |w(u + d) - w(u)|_max for a random relative perturbation 1e-7.
Population: all 3 x N faces/unknowns of the cell's state at t = 0.  Usage: python diagfl.py [eps_rel]"""
import json
import os
import sys

import numpy as np

import cells as C
import flswitch as FS
import remedies as R

EU, SF = R.EU, R.SF
eps = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-6
sm = len(sys.argv) > 2 and sys.argv[2] == "smooth"      # also smooth |b0 - b2| (suffix _fs)
f0, z0 = FS._ORIG["f"], FS._ORIG["zw"]
_, f1, z1 = FS.make(eps, sm)


def wts(U, zw):
    ch, _ = SF._char_stencils(U)
    return np.concatenate([zw(ch[-2], ch[-1], ch[0], ch[1], ch[2]), zw(ch[3], ch[2], ch[1], ch[0], ch[-1])], axis=1)


def jfd(f, u, v, dx):
    e = 1e-7 * (1 + np.linalg.norm(u)) / np.linalg.norm(v)
    return (f(u + e * v, dx) - f(u, dx)) / e


out = {"eps_rel": eps, "smooth_abs": sm, "cells": {}}
rng = np.random.default_rng(3)
lin = np.array([0.1, 0.6, 0.3])[:, None, None]
for cn in ["rest_y1", "flow_y1", "spot_c1", "spot02_c1", "wave6_y1"]:
    c = C.cell(cn)
    u, dx = c["state"](0.0), c["dx"]
    fa, fb = f0(u, dx), f1(u, dx)
    v1, v2 = rng.standard_normal(u.shape), rng.standard_normal(u.shape)
    row = {"op_change_rel": float(np.linalg.norm(fb - fa) / np.linalg.norm(fa))}
    for nm, f in (("prod", f0), ("floored", f1)):
        a, b, ab = jfd(f, u, v1, dx), jfd(f, u, v2, dx), jfd(f, u, v1 + v2, dx)
        row["nonadd_" + nm] = float(np.linalg.norm(ab - a - b) / np.linalg.norm(a + b))
    d = 1e-7 * u * rng.standard_normal(u.shape)
    for nm, zw in (("prod", z0), ("floored", z1)):
        w, w2 = wts(u, zw), wts(u + d, zw)
        row["dw_max_" + nm] = float(np.max(np.abs(w2 - w)))
        row["lin_share_" + nm] = float(np.mean(np.all(np.abs(w - lin) < 1e-3, axis=0)))
    out["cells"][cn] = row
    print(cn, {k: "%.2e" % v for k, v in row.items()}, flush=True)
E13 = os.path.abspath(os.path.join(R.HERE, "..", ".."))
json.dump(out, open(os.path.join(E13, "results", "A", "diagfl_eps%g%s.json" % (eps, "_smooth" if sm else "")), "w"), indent=1)
