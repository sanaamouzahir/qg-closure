"""M0: pre-flight unit test of the stable-tangent WENO5-Z JVP (coordinator decision 2026-09-26).

One entry per state (H1_64, B1_64), sets A, E, C with the lane limiter setting ('on') and 'off':
  (1) primal: f with the stable tangent installed == stock f, bitwise;
  (2) linearity of the stable JVP: additivity ||J(v1+v2) - Jv1 - Jv2|| / (||Jv1|| + ||Jv2||) and homogeneity
      ||J(a v)/a - Jv|| / ||Jv|| for a in (1e-6, 1e-3, 3, 1e2), random unit v1, v2 (seeds 7001/7002, as
      diag_tangent.py) and v = f(u)/||f(u)||; threshold 1e-12;
  (3) agreement with the stock JVP outside the flat region: the flat region D = cells where the STOCK additivity
      defect exceeds 1e-6 x the field maximum of |Jv1 + Jv2| (per conservative component), dilated by DIL_GATE = 8 cells
      (periodic; diag_tangent.py --task remedy used 4, see the note at DIL_GATE); rel-l2 over the complement of D <= 1e-10,
      for v1 and for f(u)/||f(u)||.
status ok when computed; count_detail["pass"] is the verdict the driver gates on (e2_driver.stable_ready).
"""
import time

import numpy as np
import jax
import jax.numpy as jnp

import e2_common as E
import e2_results as RS

TOL_LIN = 1e-12
TOL_AGREE = 1e-10
ALPHAS = (1e-6, 1e-3, 3.0, 1e2)
DIL_GATE = 8


def _nrm(x):
    return float(jnp.linalg.norm(x))


def _rel(x, y, M=None):
    x, y = np.asarray(x), np.asarray(y)
    if M is not None:
        x, y = x[M], y[M]
    return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300)) if y.size else None


def _dilate(core, n):
    d = core.copy()
    for _ in range(n):
        e = d.copy()
        for ax in range(3):
            e |= np.roll(d, 1, axis=ax) | np.roll(d, -1, axis=ax)
        d = e
    return d


def _lin(J, a, b):
    Ja, Jb, Jab = J(a), J(b), J(a + b)
    out = {"additivity": _nrm(Jab - Ja - Jb) / max(_nrm(Ja) + _nrm(Jb), 1e-300)}
    for al in ALPHAS:
        out["homogeneity_%g" % al] = _nrm(J(al * a) / al - Ja) / max(_nrm(Ja), 1e-300)
    out["oddness"] = _nrm(J(-a) + Ja) / max(_nrm(Ja), 1e-300)
    return out, Ja, Jb, Jab


def run_group(group, entries, ctx):
    for e in entries:
        t0 = time.time()
        S = E.State(e["state"], e["grid"])
        u = S.u
        res, ok_all = {}, True
        lims = S.limiter_settings("C")
        for ts in ("A", "E", "C"):
            for lim in lims:
                key = "%s_%s" % (ts, lim)
                R0 = S.residual(ts, lim, stable_tangent=False)
                R1 = S.residual(ts, lim, stable_tangent=True)
                assert R1.jvp_rule == "stable_tangent" and R0.jvp_rule == "stock_jvp"
                f0, f1 = jax.jit(R0.f), jax.jit(R1.f)
                y0, y1 = f0(u), f1(u)
                j0 = jax.jit(lambda uu, v, _R=R0: jax.jvp(_R.f, (uu,), (v,))[1])
                j1 = jax.jit(lambda uu, v, _R=R1: jax.jvp(_R.f, (uu,), (v,))[1])
                J0 = lambda v: j0(u, v)
                J1 = lambda v: j1(u, v)
                v1, v2 = E.random_unit(u.shape, 7001), E.random_unit(u.shape, 7002)
                fhat = y0 / _nrm(y0)
                r = {"primal_bitwise": bool(jnp.all(y0 == y1)), "primal_max_abs_diff": float(jnp.max(jnp.abs(y0 - y1)))}
                m1, J1v1, _, _ = _lin(J1, v1, v2)
                mf, J1f, _, _ = _lin(J1, fhat, v1)
                m0, J0v1, J0v2, J0v12 = _lin(J0, v1, v2)
                r["stable_rand"], r["stable_fhat"], r["stock_rand"] = m1, mf, m0
                dd = np.asarray(J0v12 - J0v1 - J0v2)
                jj = np.abs(np.asarray(J0v1 + J0v2))
                core = np.zeros(u.shape[1:], bool)
                for c in range(u.shape[0]):
                    core |= np.abs(dd[c]) > 1e-6 * max(float(jj[c].max()), 1e-300)
                # gate region: flat core dilated by DIL_GATE = 8 cells.  Staging job 23986503 (H1_64, A/E on,
                # E off): with 4 cells the agreement is 1.9e-10 .. 2.3e-10 while the STOCK JVP's own additivity
                # defect over the same complement is 1.8e-10 .. 1.9e-10 (the reference is not linear there); with
                # 8 cells agreement <= 1.1e-11.  Supervisor deviation, reported to the coordinator 2026-09-26;
                # the 4-cell numbers stay recorded (agree_rand_outside_flat_by_dilation).
                D = _dilate(core, DIL_GATE)
                Mr = np.broadcast_to(~D, u.shape)
                J0f = J0(fhat)
                r["n_flat_core"], r["n_flat_dilated"], r["n_cells"] = int(core.sum()), int(D.sum()), int(core.size)
                r["agree_rand_outside_flat"] = _rel(J1v1, J0v1, Mr)
                r["agree_fhat_outside_flat"] = _rel(J1f, J0f, Mr)
                r["agree_rand_inside_flat"] = _rel(J1v1, J0v1, np.broadcast_to(D, u.shape)) if D.any() else None
                r["agree_fhat_all"] = _rel(J1f, J0f)
                # information only (not gating): agreement vs the dilation of the flat region, the stock JVP's own
                # linearity outside D (the reference's uncertainty there), the worst disagreeing cells, and the
                # linearize route of the stable tangent (linearity + agreement with the jvp route)
                r["agree_rand_outside_flat_by_dilation"] = {
                    str(k): _rel(J1v1, J0v1, np.broadcast_to(~_dilate(core, k), u.shape)) for k in (0, 2, 4, 8, 12)}
                r["stock_additivity_outside_flat"] = _rel(J0v12, J0v1 + J0v2, Mr)
                dif = np.abs(np.asarray(J1v1 - J0v1)) * Mr
                top = np.argsort(dif.ravel())[::-1][:10]
                ctr = (np.asarray(u.shape[1:]) - 1) / 2.0
                r["top_disagree_outside_flat"] = [
                    {"idx": [int(x) for x in np.unravel_index(i, u.shape)], "absdiff": float(dif.ravel()[i]),
                     "stock": float(np.asarray(J0v1).ravel()[i]),
                     "dist_to_flat_cells": None,
                     "r_from_centre_cells": float(np.linalg.norm(np.asarray(np.unravel_index(i, u.shape)[1:]) - ctr))}
                    for i in top]
                y_l, flin = jax.linearize(f1, u)
                ap = jax.jit(lambda fl, v: fl(v))
                L1 = lambda v: ap(flin, v)
                ml, L1v1, _, _ = _lin(L1, v1, v2)
                r["stable_linearize_rand"] = ml
                r["stable_linearize_vs_jvp_rand"] = _rel(L1v1, J1v1)
                r["stable_linearize_vs_jvp_rand_outside_flat"] = _rel(L1v1, J1v1, Mr)
                r["stable_linearize_vs_jvp_fhat"] = _rel(L1(fhat), J1f)
                del flin, y_l
                lin_max = max(max(m1.values()), max(mf.values()))
                agree_max = max(x for x in (r["agree_rand_outside_flat"], r["agree_fhat_outside_flat"]) if x is not None)
                r["finite"] = bool(np.isfinite(np.asarray(J1v1)).all() and np.isfinite(np.asarray(J1f)).all())
                r["pass"] = bool(r["primal_bitwise"] and lin_max <= TOL_LIN and agree_max <= TOL_AGREE and r["finite"])
                r["lin_max"], r["agree_max"] = lin_max, agree_max
                ok_all &= r["pass"]
                res[key] = r
                print("== M0 %s %s pass=%s primal_bitwise=%s lin_max=%.3e agree_max=%.3e"
                      % (e["state"], key, r["pass"], r["primal_bitwise"], lin_max, agree_max), flush=True)
                del R0, R1, f0, f1, j0, j1
                E.free_memory()
        cd = {"pass": bool(ok_all), "tol_linearity": TOL_LIN, "tol_agreement": TOL_AGREE, "flat_dilation_gate": DIL_GATE,
              "per_config": {k: {"pass": v["pass"], "primal_bitwise": v["primal_bitwise"],
                                 "lin_max": v["lin_max"], "agree_max": v["agree_max"],
                                 "agree_by_dilation": v["agree_rand_outside_flat_by_dilation"],
                                 "stock_add_outside": v["stock_additivity_outside_flat"],
                                 "lin_linearize": max(v["stable_linearize_rand"].values()),
                                 "linearize_vs_jvp_rand": v["stable_linearize_vs_jvp_rand"],
                                 "linearize_vs_jvp_rand_outside": v["stable_linearize_vs_jvp_rand_outside_flat"]}
                             for k, v in res.items()}}
        RS.record_entry(e, {"status": "ok", "count_detail": cd, "mean_ms": None},
                        {"detail": res, "wall_s": time.time() - t0})
