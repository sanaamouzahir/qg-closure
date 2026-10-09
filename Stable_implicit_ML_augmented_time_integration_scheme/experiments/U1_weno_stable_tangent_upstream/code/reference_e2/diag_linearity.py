"""Sub-agent 3 diagnostic (L003 stop): is the linearized operator linear and deterministic?  Slurm GPU only.
    sbatch -J e2_s3_lin -t 00:40:00 run_py_gpu.slurm diag_linearity.py --state H1 --grid 64
Trigger: dev job 23959660, M6|H1|64|C|on|am4_rand: GMRES Givens estimate 1e-13 but true residual 9e-5..2e-3
(ratio ~1e9, proportional to h) -- impossible for a linear operator unless ||A|| ~ 1e14 (Arnoldi H_fro of J_C is
3.7e5).  Per (term set, limiter setting) and per route (linearize_op / jvp_op) this prints, for random unit v1, v2:
  additivity  ||J(v1+v2) - J v1 - J v2|| / (||J v1|| + ||J v2||)
  homogeneity ||J(3 v1) - 3 J v1|| / (3 ||J v1||)
  oddness     ||J(-v1) + J v1|| / ||J v1||
  repeat      ||J v1 - J v1|| / ||J v1||          (same call twice: determinism)
  routes      ||J_lin v1 - J_jvp v1|| / ||J_jvp v1||
and, for the worst case, per component (rho, mom x/y/z, E) the additivity defect and the location of the max cell.
"""
import argparse
import json

import numpy as np

import e2_common as E
import jax
import jax.numpy as jnp

ap = argparse.ArgumentParser()
ap.add_argument("--state", default="H1")
ap.add_argument("--grid", type=int, default=64)
ap.add_argument("--sets", default="C:on,C:off,E:on,E:off,A:on,A:off,G:on,V:on")
a = ap.parse_args()
S = E.State(a.state, a.grid)
nrm = jax.jit(lambda x: jnp.sqrt(jnp.vdot(x, x)))
v1 = E.random_unit(S.u.shape, 7001)
v2 = E.random_unit(S.u.shape, 7002)
out = {}
for spec in a.sets.split(","):
    ts, lim = spec.split(":")
    if S.lane_limiters == "none":
        lim = "none"
    R = S.residual(ts, lim)
    res = {}
    for route in ("linearize_op", "jvp_op"):
        if route == "linearize_op":
            _, J, _fl = E.linearize_op(R.f, S.u)
        else:
            J = E.jvp_op(R.f, S.u)
        j1, j2 = J(v1), J(v2)
        n1, n2 = float(nrm(j1)), float(nrm(j2))
        d = J(v1 + v2) - j1 - j2
        r = {"norm_Jv1": n1, "norm_Jv2": n2,
             "additivity": float(nrm(d)) / (n1 + n2),
             "homogeneity": float(nrm(J(3.0 * v1) - 3.0 * j1)) / (3 * n1),
             "oddness": float(nrm(J(-v1) + j1)) / n1,
             "repeat": float(nrm(J(v1) - j1)) / n1,
             "finite": E.finite(j1)}
        dn = np.asarray(d)
        comp = {}
        for c, name in enumerate(("rho", "mx", "my", "mz", "E")):
            jc = np.asarray(j1[c]) + np.asarray(j2[c])
            comp[name] = {"defect_l2": float(np.linalg.norm(dn[c])), "Jv_l2": float(np.linalg.norm(jc)),
                          "argmax_cell": [int(i) for i in np.unravel_index(np.argmax(np.abs(dn[c])), dn[c].shape)],
                          "max_abs_defect": float(np.abs(dn[c]).max())}
        r["per_component"] = comp
        # number of cells whose defect exceeds 1e-8 of the component's max |Jv|
        r["n_cells_defect_gt_1e-8_of_max"] = int(sum(
            int((np.abs(dn[c]) > 1e-8 * max(np.abs(np.asarray(j1[c])).max(), 1e-300)).sum()) for c in range(5)))
        res[route] = r
        if route == "linearize_op":
            jl1 = j1
        else:
            res["routes_rel"] = float(nrm(jl1 - j1)) / n1
        del J
    out["%s:%s" % (ts, lim)] = res
    print("== %s:%s" % (ts, lim), json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "per_component"}
                                                 if isinstance(v, dict) else v) for k, v in res.items()}), flush=True)
    for route in ("linearize_op", "jvp_op"):
        print("   %s per component:" % route, json.dumps(res[route]["per_component"]), flush=True)
print("== JSON", json.dumps(out))
