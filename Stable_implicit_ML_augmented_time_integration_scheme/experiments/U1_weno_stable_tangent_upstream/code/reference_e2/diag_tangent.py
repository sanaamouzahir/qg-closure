"""Sub-agent 3: diagnosis of the tangent nonlinearity of the A/E/C JVP (supervisor order 2026-09-25).
Slurm only (imports jax).  CPU at 64^3 is fine:
    sbatch -J e2_s3_tan -c 16 --mem=96G -t 03:00:00 run_py_cpu.slurm diag_tangent.py --task maps --state H1
tasks:
  modules  (d) which E1 modules / jet rules are loaded in a worker-like E2 process
  maps     (a) linearity maps (alpha scan, additivity, rand + f/||f|| directions), defect localisation,
           masked tests, flatness, central-FD accuracy vs the JVP (several eps), CPU cost ratio
  jaxpr    (b) jaxpr of jax.jvp(f) (saved) and a tangent-dependency walk of the LINEARIZED jaxpr of set A:
           every equation acting on tangent values in a nonlinear / tangent-dependent way
  stages   (c) stage-by-stage JVP linearity (prefix u -> stage output, and each stage isolated with the prefix
           tangents at its input), plus the WENO5-Z cell analysis in float64 vs exact rationals (fractions)
Outputs: experiments/cost_step_count_run_stats/diag/tangent/<task>_<state>.json (+ jaxpr text files).
All arithmetic float64 (e2_common enables x64); the exact reference uses fractions.Fraction.
"""
import argparse
import json
import os
import sys
import time
from fractions import Fraction

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True, choices=["modules", "maps", "jaxpr", "stages", "remedy"])
ap.add_argument("--state", default="H1")
ap.add_argument("--grid", type=int, default=64)
ap.add_argument("--sets", default="A,E,C")
ap.add_argument("--gpu", action="store_true")
a = ap.parse_args()
if not a.gpu:
    os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np  # noqa: E402
import e2_common as E  # noqa: E402  (x64 first)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from e2_paths import E2  # noqa: E402

OUT = os.path.join(E2, "diag", "tangent")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*x):
    print("[%7.1f s]" % (time.time() - T0), *x, flush=True)


def dump(name, obj):
    p = os.path.join(OUT, name)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    log("wrote", p)


nrm = jax.jit(lambda x: jnp.sqrt(jnp.vdot(x, x)))


def tnorm(t):
    return float(np.sqrt(sum(float(jnp.vdot(x, x)) for x in jax.tree_util.tree_leaves(t))))


def tsub(x, y):
    return jax.tree_util.tree_map(lambda p, q: p - q, x, y)


def tadd(x, y):
    return jax.tree_util.tree_map(lambda p, q: p + q, x, y)


def tscale(x, s):
    return jax.tree_util.tree_map(lambda p: p * s, x)


def lin_metrics(J, v1, v2, alphas=(3.0,)):
    """additivity ||J(v1+v2)-Jv1-Jv2||/(||Jv1||+||Jv2||), homogeneity per alpha, oddness, repeat (pytrees ok)."""
    j1, j2 = J(v1), J(v2)
    n1, n2 = tnorm(j1), tnorm(j2)
    d = tsub(tsub(J(tadd(v1, v2)), j1), j2)
    r = {"norm_Jv1": n1, "norm_Jv2": n2, "additivity": tnorm(d) / max(n1 + n2, 1e-300),
         "oddness": tnorm(tadd(J(tscale(v1, -1.0)), j1)) / max(n1, 1e-300),
         "repeat": tnorm(tsub(J(v1), j1)) / max(n1, 1e-300)}
    for al in alphas:
        r["homog_%g" % al] = tnorm(tsub(tscale(J(tscale(v1, al)), 1.0 / al), j1)) / max(n1, 1e-300)
    return r, j1, j2, d


# ----------------------------------------------------------------------------------------------------------
if a.task == "modules":
    import e2_wrapper  # noqa: F401
    import e2_krylov  # noqa: F401
    import m_linalg  # noqa: F401
    S = E.State(a.state, a.grid)
    R = S.residual("A", S.lane_limiters)
    y = jax.jit(R.f)(S.u).block_until_ready()
    jv = jax.jit(lambda uu, v: jax.jvp(R.f, (uu,), (v,))[1])(S.u, S.u).block_until_ready()
    mods = sorted(m for m in sys.modules if m.startswith(("e1_", "e2_", "m_", "jax.experimental")))
    res = {"e1_ad_loaded": "e1_ad" in sys.modules, "e1_wrapper_loaded": "e1_wrapper" in sys.modules,
           "jet_loaded": "jax.experimental.jet" in sys.modules, "modules": mods,
           "e1_wrapper_file": getattr(sys.modules.get("e1_wrapper"), "__file__", None)}
    if res["jet_loaded"]:
        from jax.experimental import jet as J_
        from jax import lax
        res["jet_scatter_mul_rule"] = repr(J_.jet_rules.get(lax.scatter_mul_p))
        res["jet_min_rule_module"] = getattr(J_.jet_rules.get(lax.min_p), "__module__", None)
    log(json.dumps(res, indent=1))
    dump("modules_%s.json" % a.state, res)
    sys.exit(0)

# ----------------------------------------------------------------------------------------------------------
S = E.State(a.state, a.grid)
u = S.u
N = a.grid
lim_list = ["none"] if S.lane_limiters == "none" else ["on", "off"]
log("state", a.state, N, "t", S.t, "lane limiters", S.lane_limiters, "device", jax.devices()[0].device_kind)


def dilate(mask, w):
    m = mask.copy()
    for ax in range(3):
        acc = m.copy()
        for s in range(1, w + 1):
            acc |= np.roll(m, s, axis=ax) | np.roll(m, -s, axis=ax)
        m = acc
    return m


def flatness(uu):
    """per cell, per component: max over axes and offsets +-1,+-2 of |u(i+o)-u(i)| / max|u_c|  (5,N,N,N)."""
    x = np.asarray(uu)
    out = np.zeros_like(x)
    for ax in (1, 2, 3):
        for o in (-2, -1, 1, 2):
            out = np.maximum(out, np.abs(np.roll(x, o, axis=ax) - x))
    scale = np.abs(x).reshape(5, -1).max(axis=1).reshape(5, 1, 1, 1)
    return out / scale


def radius(shape):
    n = shape[-1]
    c = (np.arange(n) + 0.5) / n - 0.5
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    return np.sqrt(X * X + Y * Y + Z * Z)          # in box-length units (box = [0,1]^3 or [0,2pi]^3 scaled)


def qstats(x):
    x = np.asarray(x).ravel()
    if x.size == 0:
        return None
    return {"n": int(x.size), "min": float(x.min()), "median": float(np.median(x)), "max": float(x.max())}


# ----------------------------------------------------------------------------------------------------------
if a.task == "maps":
    res = {"state": a.state, "grid": N, "t": S.t}
    fl = flatness(u)
    rr = radius(u.shape)
    v1 = E.random_unit(u.shape, 7001)
    v2 = E.random_unit(u.shape, 7002)
    for ts in a.sets.split(","):
        for lim in lim_list:
            key = "%s:%s" % (ts, lim)
            log("== set", key)
            R = S.residual(ts, lim)
            fj = jax.jit(R.f)
            jv = jax.jit(lambda uu, v, _R=R: jax.jvp(_R.f, (uu,), (v,))[1])
            J = lambda v: jv(u, v)  # noqa: E731
            t0 = time.time()
            fu = fj(u).block_until_ready()
            J(v1).block_until_ready()
            comp_s = time.time() - t0
            tf, tj = [], []
            for _ in range(3):
                t0 = time.time(); fj(u).block_until_ready(); tf.append(time.time() - t0)
                t0 = time.time(); J(v1).block_until_ready(); tj.append(time.time() - t0)
            fhat = fu / nrm(fu)
            r = {"compile_s": comp_s, "cpu_t_f_s": float(np.mean(tf)), "cpu_t_jvp_s": float(np.mean(tj))}
            alphas = (1e-6, 1e-3, 1.0, 3.0, 1e2)
            for dn, v, w in (("rand", v1, v2), ("fhat", fhat, v1)):
                m, j1, j2, d = lin_metrics(J, v, w, alphas)
                r[dn] = m
                if dn == "rand":
                    dd, jj = np.asarray(d), np.abs(np.asarray(j1) + np.asarray(j2))
                    core = np.zeros(u.shape[1:], bool)
                    percomp = {}
                    for c, name in enumerate(("rho", "mx", "my", "mz", "E")):
                        mc = np.abs(dd[c]) > 1e-6 * max(jj[c].max(), 1e-300)
                        core |= mc
                        ij = np.unravel_index(np.argmax(np.abs(dd[c])), dd[c].shape)
                        percomp[name] = {"defect_l2": float(np.linalg.norm(dd[c])),
                                         "Jv_l2": float(np.linalg.norm(jj[c])),
                                         "n_cells_gt_1e-6_max": int(mc.sum()),
                                         "argmax": [int(i) for i in ij], "r_argmax": float(rr[ij])}
                    D = dilate(core, 4)
                    r["defect_map"] = {
                        "per_component": percomp, "n_core_cells": int(core.sum()),
                        "frac_core": float(core.mean()), "n_dilated4": int(D.sum()),
                        "r_core": qstats(rr[core]), "r_all_cells": qstats(rr),
                        "flat_rho_core": qstats(fl[0][core]), "flat_rho_rest": qstats(fl[0][~D]),
                        "flat_E_core": qstats(fl[4][core]), "flat_E_rest": qstats(fl[4][~D]),
                        "flat_mx_core": qstats(fl[1][core]),
                        "rho_core": qstats(np.asarray(u[0])[core]), "E_core": qstats(np.asarray(u[4])[core])}
                    Dj = jnp.asarray(np.broadcast_to(D, u.shape).astype(np.float64))
                    if core.any():
                        mD, _, _, _ = lin_metrics(J, v1 * Dj, v2 * Dj)
                        mN, _, _, _ = lin_metrics(J, v1 * (1 - Dj), v2 * (1 - Dj))
                        r["masked_v_defect_region"] = mD
                        r["masked_v_rest"] = mN
                    # central FD vs JVP (v1): overall, on the rest (~D) and on D (output cells)
                    Jv = j1
                    Mrest = np.broadcast_to(~D, u.shape)
                    fd = {}
                    un, vn = float(nrm(u)), float(nrm(v1))
                    uinf, vinf = float(jnp.max(jnp.abs(u))), float(jnp.max(jnp.abs(v1)))
                    for tag, e in (("l2_1e-4", 1e-4 * un / vn), ("l2_1e-6", 1e-6 * un / vn),
                                   ("l2_1e-8", 1e-8 * un / vn), ("inf_1e-6", 1e-6 * uinf / vinf)):
                        Jfd = (fj(u + e * v1) - fj(u - e * v1)) / (2 * e)
                        dif = np.asarray(Jfd - Jv)
                        Jn = np.asarray(Jv)
                        fd[tag] = {"eps": e,
                                   "rel_l2_all": float(np.linalg.norm(dif) / np.linalg.norm(Jn)),
                                   "rel_l2_rest": float(np.linalg.norm(dif[Mrest]) / max(np.linalg.norm(Jn[Mrest]), 1e-300)),
                                   "rel_l2_D": (float(np.linalg.norm(dif[~Mrest]) / max(np.linalg.norm(Jn[~Mrest]), 1e-300))
                                                if (~Mrest).any() else None)}
                        if tag == "l2_1e-6":
                            Jfd2 = (fj(u + e * v2) - fj(u - e * v2)) / (2 * e)
                            Jfd12 = (fj(u + e * (v1 + v2)) - fj(u - e * (v1 + v2))) / (2 * e)
                            dfd = np.asarray(Jfd12 - Jfd - Jfd2)
                            fd[tag]["fd_additivity"] = float(np.linalg.norm(dfd) / (
                                np.linalg.norm(np.asarray(Jfd)) + np.linalg.norm(np.asarray(Jfd2))))
                            fd[tag]["fd_additivity_rest"] = float(np.linalg.norm(dfd[Mrest]) / (
                                np.linalg.norm(np.asarray(Jfd)[Mrest]) + np.linalg.norm(np.asarray(Jfd2)[Mrest])))
                    # FD pair consistency: l2_1e-6 vs l2_1e-8 is inside fd via both vs JVP
                    r["fd_vs_jvp"] = fd
            res[key] = r
            log(key, json.dumps({k: (v if not isinstance(v, dict) else
                                     {kk: vv for kk, vv in v.items() if not isinstance(vv, dict)})
                                 for k, v in r.items() if k not in ("defect_map",)})[:3000])
            if "defect_map" in r:
                log(key, "defect_map", json.dumps(r["defect_map"])[:2500])
            dump("maps_%s.json" % a.state, res)

# ----------------------------------------------------------------------------------------------------------
if a.task == "jaxpr":
    from jax._src import source_info_util as siu
    ts = a.sets.split(",")[0]
    lim = S.lane_limiters
    R = S.residual(ts, lim)
    res = {"state": a.state, "set": ts, "limiters": lim}
    v = E.random_unit(u.shape, 7001)
    jx = jax.make_jaxpr(lambda uu, vv: jax.jvp(R.f, (uu,), (vv,)))(u, v)
    txt = str(jx)
    with open(os.path.join(OUT, "jaxpr_jvp_%s_%s_%s.txt" % (ts, lim, a.state)), "w") as fh:
        fh.write(txt)
    res["jvp_jaxpr_lines"] = txt.count("\n")
    for key in ("custom_jvp_call", "custom_vjp_call", "while[", "cond[", "sign ", "abs ", "max ", "min ",
                "select_n", "clamp", "stop_gradient", "integer_pow", "sqrt", "pow "):
        res.setdefault("jvp_jaxpr_text_counts", {})[key] = txt.count(key)
    log("jvp jaxpr lines", res["jvp_jaxpr_lines"], res["jvp_jaxpr_text_counts"])
    y, flin = jax.linearize(jax.jit(R.f), u)
    lj = jax.make_jaxpr(flin)(v)
    with open(os.path.join(OUT, "jaxpr_linear_%s_%s_%s.txt" % (ts, lim, a.state)), "w") as fh:
        fh.write(str(lj))

    LIN_UNARY = {"neg", "convert_element_type", "reshape", "broadcast_in_dim", "slice", "dynamic_slice", "squeeze",
                 "expand_dims", "transpose", "reduce_sum", "rev", "copy", "copy_p", "reduce_precision", "cumsum",
                 "gather", "real", "imag", "pad", "concatenate", "add", "sub", "add_any", "dynamic_update_slice",
                 "scatter-add", "scatter_add", "scatter", "select_and_scatter_add", "zeros_like", "mul", "div",
                 "dot_general", "select_n", "conj", "psum", "split", "stack", "unstack", "iota"}
    NONLIN = {"integer_pow", "pow", "exp", "log", "sqrt", "rsqrt", "abs", "sign", "max", "min", "clamp", "tanh",
              "logistic", "erf", "reduce_max", "reduce_min", "argmax", "argmin", "sort", "lt", "gt", "le", "ge",
              "eq", "ne", "floor", "ceil", "round", "exp2", "log1p", "expm1", "cbrt", "atan2", "sin", "cos",
              "square", "is_finite", "nextafter", "rem", "scatter-mul", "scatter_mul"}
    counts, flagged = {}, []

    def walk(jaxpr, tin):
        tv = set(v for v, t in zip(jaxpr.invars, tin) if t)
        for eqn in jaxpr.eqns:
            ft = [(not hasattr(x, "val")) and (x in tv) for x in eqn.invars]
            p = eqn.primitive.name
            if not any(ft):
                continue
            counts[p] = counts.get(p, 0) + 1
            sub = None
            if "jaxpr" in eqn.params and p in ("pjit", "jit", "closed_call", "core_call", "remat", "checkpoint",
                                                "custom_lin", "xla_call"):
                sub = eqn.params["jaxpr"]
            elif "call_jaxpr" in eqn.params:
                sub = eqn.params["call_jaxpr"]
            why = None
            if sub is not None:
                sj = getattr(sub, "jaxpr", sub)
                walk(sj, ft[-len(sj.invars):] if len(ft) >= len(sj.invars) else ft)
                if p.startswith("custom"):
                    why = "custom rule call with tangent operand"
            elif p in ("mul", "dot_general") and sum(ft) >= 2:
                why = "product of two tangent operands"
            elif p == "div" and ft[1]:
                why = "tangent in denominator"
            elif p == "select_n" and ft[0]:
                why = "tangent-dependent predicate"
            elif p in ("cond", "while", "scan"):
                why = "control flow with tangent operand (predicate check needed)"
                if p == "cond" and ft[0]:
                    why = "cond on tangent value"
            elif p in NONLIN:
                why = "nonlinear primitive on tangent"
            elif p not in LIN_UNARY:
                why = "unclassified primitive on tangent"
            if why:
                flagged.append({"prim": p, "why": why, "tangent_operands": ft,
                                "source": siu.summarize(eqn.source_info)})
            for o in eqn.outvars:
                tv.add(o)

    walk(lj.jaxpr, [True] * len(lj.jaxpr.invars))
    res["linear_jaxpr_tangent_prim_counts"] = counts
    res["flagged"] = flagged
    res["n_flagged"] = len(flagged)
    log("tangent-dependent primitive counts:", json.dumps(counts))
    log("flagged:", len(flagged))
    for f_ in flagged[:60]:
        log("   ", f_)
    dump("jaxpr_%s_%s.json" % (ts, a.state), res)

# ----------------------------------------------------------------------------------------------------------
if a.task == "stages":
    res = {"state": a.state, "grid": N}
    v1 = E.random_unit(u.shape, 7001)
    v2 = E.random_unit(u.shape, 7002)
    ax = 0
    for ts in a.sets.split(","):
        for lim in lim_list:
            key = "%s:%s" % (ts, lim)
            log("== stages", key)
            R = S.residual(ts, lim)
            nh = R.nh
            fe, fv = R.hm.fill_edge_halos_material, R.hm.fill_vertex_halos_material
            hog = R.ss.convective_flux_solver
            eig, rs, ph, rsol = hog.eigendecomposition, hog.reconstruction_stencil, hog.positivity_handler, hog.riemann_solver
            cs = R.ss.domain_information.get_device_cell_sizes()
            ilim = bool(hog.is_interpolation_limiter)
            flim = bool(R.ss.is_flux_limiter)

            def s_pad(uu):
                return jnp.pad(uu, ((0, 0), (nh, nh), (nh, nh), (nh, nh)), mode="wrap")

            def s_c2p(cons):
                return R.em.get_primitives_from_conservatives(cons)

            def s_halo(prim, cons):
                return R.hm.perform_halo_update_material(prim, R.t, fe, fv, cons, ml_setup=R.ml_setup)

            def s_char(prim):
                w = eig.get_stencil_window(prim, axis=ax)
                return eig.get_characteristics_from_primitives((w,), prim, None, ax)[0]

            def s_weno(char):
                return (rs.reconstruct_xi(char, ax, 0, dx=cs[ax]), rs.reconstruct_xi(char, ax, 1, dx=cs[ax]))

            def s_stencil(char):
                return tuple(char[s] for s in rs.s_[0][ax])

            def s_phys(cL, cR, prim):
                return tuple(eig.get_primitives_from_characteristics((cL, cR), prim, None, ax))

            def s_ilim(prim, pL, pR):
                if ilim:
                    cL, pL2, _ = ph.limit_interpolation_xi(primitives=prim, primitives_xi_j=pL, j=0, cell_sizes=cs,
                                                           axis=ax, apertures=None)
                    cR, pR2, _ = ph.limit_interpolation_xi(primitives=prim, primitives_xi_j=pR, j=1, cell_sizes=cs,
                                                           axis=ax, apertures=None)
                    return cL, cR, pL2, pR2
                return (R.em.get_conservatives_from_primitives(pL), R.em.get_conservatives_from_primitives(pR), pL, pR)

            def s_riem(pL, pR, cL, cR):
                fl_, uh, ah = rsol.solve_riemann_problem_xi(pL, pR, cL, cR, ax, curvature_L=None, curvature_R=None,
                                                            ml_setup=R.ml_setup)
                return fl_, uh, ah

            def s_flim(fl_, uh, ah, prim, cons):
                o = ph.compute_positivity_preserving_flux(fl_, uh, ah, prim, cons, None, None, None, None, None,
                                                          R.dt, ax, R.ml_setup)
                return o[0]

            # prefix functions u -> stage output (all float pytrees)
            def P_halo(uu):
                cons = s_pad(uu)
                return s_halo(s_c2p(cons), cons)

            def P_char(uu):
                prim, cons = P_halo(uu)
                return s_char(prim)

            def P_weno(uu):
                return s_weno(P_char(uu))

            def P_phys(uu):
                prim, cons = P_halo(uu)
                cL, cR = s_weno(s_char(prim))
                return s_phys(cL, cR, prim)

            def P_ilim(uu):
                prim, cons = P_halo(uu)
                pL, pR = s_phys(*s_weno(s_char(prim)), prim)
                return s_ilim(prim, pL, pR)

            def P_riem(uu):
                prim, cons = P_halo(uu)
                cL, cR, pL, pR = s_ilim(prim, *s_phys(*s_weno(s_char(prim)), prim))
                fl_, uh, ah = s_riem(pL, pR, cL, cR)
                return fl_

            def P_flim(uu):
                prim, cons = P_halo(uu)
                cL, cR, pL, pR = s_ilim(prim, *s_phys(*s_weno(s_char(prim)), prim))
                fl_, uh, ah = s_riem(pL, pR, cL, cR)
                return s_flim(fl_, uh, ah, prim, cons)

            prefixes = [("halo(pad,c2p,halo)", P_halo), ("char_transform", P_char), ("weno5z", P_weno),
                        ("to_physical", P_phys), ("interp_limiter" if ilim else "cons_from_prim", P_ilim),
                        ("riemann_hllc", P_riem)]
            if flim:
                prefixes.append(("flux_limiter", P_flim))
            prefixes.append(("full_f", R.f))
            r = {"interp_limiter_active": ilim, "flux_limiter_active": flim, "prefix": {}, "isolated": {}}
            for name, P in prefixes:
                jp = jax.jit(lambda uu, vv, _P=P: jax.jvp(_P, (uu,), (vv,))[1])
                m, _, _, _ = lin_metrics(lambda vv: jp(u, vv), v1, v2)
                r["prefix"][name] = m
                log(key, "prefix", name, json.dumps(m))
            # isolated stages at the base point with the prefix tangents (from v1, v2) at their inputs
            def pt(P, vv):
                return jax.jit(lambda uu, w, _P=P: jax.jvp(_P, (uu,), (w,)))(u, vv)

            (prim0, cons0), (dh1) = pt(P_halo, v1)
            _, dh2 = pt(P_halo, v2)
            cons_p0, dcp1 = pt(s_pad, v1)
            _, dcp2 = pt(s_pad, v2)
            char0 = jax.jit(s_char)(prim0)
            _, dch1 = jax.jit(lambda p, dp: jax.jvp(s_char, (p,), (dp,)))(prim0, dh1[0])
            _, dch2 = jax.jit(lambda p, dp: jax.jvp(s_char, (p,), (dp,)))(prim0, dh2[0])
            cLR0 = jax.jit(s_weno)(char0)
            _, dw1 = jax.jit(lambda c, dc: jax.jvp(s_weno, (c,), (dc,)))(char0, dch1)
            _, dw2 = jax.jit(lambda c, dc: jax.jvp(s_weno, (c,), (dc,)))(char0, dch2)
            pLR0 = jax.jit(s_phys)(cLR0[0], cLR0[1], prim0)
            _, dp1 = jax.jit(lambda x, y, z, dx, dy, dz: jax.jvp(s_phys, (x, y, z), (dx, dy, dz)))(
                cLR0[0], cLR0[1], prim0, dw1[0], dw1[1], dh1[0])
            _, dp2 = jax.jit(lambda x, y, z, dx, dy, dz: jax.jvp(s_phys, (x, y, z), (dx, dy, dz)))(
                cLR0[0], cLR0[1], prim0, dw2[0], dw2[1], dh2[0])
            il0 = jax.jit(s_ilim)(prim0, pLR0[0], pLR0[1])
            _, di1 = jax.jit(lambda x, y, z, dx, dy, dz: jax.jvp(s_ilim, (x, y, z), (dx, dy, dz)))(
                prim0, pLR0[0], pLR0[1], dh1[0], dp1[0], dp1[1])
            _, di2 = jax.jit(lambda x, y, z, dx, dy, dz: jax.jvp(s_ilim, (x, y, z), (dx, dy, dz)))(
                prim0, pLR0[0], pLR0[1], dh2[0], dp2[0], dp2[1])
            iso = [("c2p", s_c2p, (cons_p0,), (dcp1,), (dcp2,)),
                   ("halo_update", s_halo, (s_c2p(cons_p0), cons_p0), None, None),
                   ("char_transform", s_char, (prim0,), (dh1[0],), (dh2[0],)),
                   ("weno5z", s_weno, (char0,), (dch1,), (dch2,)),
                   ("to_physical", s_phys, (cLR0[0], cLR0[1], prim0), (dw1[0], dw1[1], dh1[0]),
                    (dw2[0], dw2[1], dh2[0])),
                   ("interp_limiter" if ilim else "cons_from_prim", s_ilim, (prim0, pLR0[0], pLR0[1]),
                    (dh1[0], dp1[0], dp1[1]), (dh2[0], dp2[0], dp2[1])),
                   ("riemann_hllc", s_riem, (il0[2], il0[3], il0[0], il0[1]), (di1[2], di1[3], di1[0], di1[1]),
                    (di2[2], di2[3], di2[0], di2[1]))]
            if flim:
                fr0 = jax.jit(s_riem)(il0[2], il0[3], il0[0], il0[1])
                _, dr1 = jax.jit(lambda *z: jax.jvp(s_riem, z[:4], z[4:]))(il0[2], il0[3], il0[0], il0[1],
                                                                          di1[2], di1[3], di1[0], di1[1])
                _, dr2 = jax.jit(lambda *z: jax.jvp(s_riem, z[:4], z[4:]))(il0[2], il0[3], il0[0], il0[1],
                                                                          di2[2], di2[3], di2[0], di2[1])
                fl_iso = lambda fl_, prim, cons, _uh=fr0[1], _ah=fr0[2]: s_flim(fl_, _uh, _ah, prim, cons)  # noqa
                iso.append(("flux_limiter(flux,prim,cons)", fl_iso, (fr0[0], prim0, cons0),
                            (dr1[0], dh1[0], dh1[1]), (dr2[0], dh2[0], dh2[1])))
            for name, F, x0, t1, t2 in iso:
                if t1 is None:
                    t1 = jax.tree_util.tree_map(lambda z: jax.random.normal(jax.random.PRNGKey(1), z.shape) * (jnp.abs(z) + 1e-300), x0)
                    t2 = jax.tree_util.tree_map(lambda z: jax.random.normal(jax.random.PRNGKey(2), z.shape) * (jnp.abs(z) + 1e-300), x0)
                jf = jax.jit(lambda xs, ts_, _F=F: jax.jvp(_F, xs, ts_)[1])
                m, j1, j2, d = lin_metrics(lambda tt: jf(x0, tt), t1, t2)
                r["isolated"][name] = m
                log(key, "isolated", name, json.dumps(m))
            # --- WENO5-Z cell analysis: top defect cells of the isolated WENO stage (char_L, all components)
            jw = jax.jit(lambda c, dc: jax.jvp(s_weno, (c,), (dc,))[1])
            wa, wb, wab = jw(char0, dch1), jw(char0, dch2), jw(char0, dch1 + dch2)
            dL = np.asarray(wab[0] - wa[0] - wb[0])
            scaleL = np.abs(np.asarray(wa[0])) + np.abs(np.asarray(wb[0]))
            st0 = [np.asarray(x) for x in jax.jit(s_stencil)(char0)]
            st1 = [np.asarray(x) for x in jax.jit(lambda c, dc: jax.jvp(s_stencil, (c,), (dc,))[1])(char0, dch1)]
            st2 = [np.asarray(x) for x in jax.jit(lambda c, dc: jax.jvp(s_stencil, (c,), (dc,))[1])(char0, dch2)]
            eps = float(rs.eps)
            flat_idx = np.argsort(-np.abs(dL).ravel())[:6]
            cells = []

            def weno_dual(c, dc, num):
                """WENO5-Z value + JVP in the arithmetic `num` (float or Fraction), JAX's operation order."""
                K = (lambda x: Fraction(x)) if num is Fraction else (lambda x: np.float64(x))
                c = [K(x) for x in c]
                dc = [K(x) for x in dc]
                a13, a14 = K(13.0 / 12.0), K(1.0 / 4.0)
                e = K(eps)
                dr = [K(1 / 10), K(6 / 10), K(3 / 10)]
                cr = [[K(1 / 3), K(-7 / 6), K(11 / 6)], [K(-1 / 6), K(5 / 6), K(1 / 3)], [K(1 / 3), K(5 / 6), K(-1 / 6)]]
                u0, u1, u2, u3, u4 = c
                d0, d1, d2, d3, d4 = dc
                A = [(u0 - 2 * u1 + u2, d0 - 2 * d1 + d2, u0 - 4 * u1 + 3 * u2, d0 - 4 * d1 + 3 * d2),
                     (u1 - 2 * u2 + u3, d1 - 2 * d2 + d3, u1 - u3, d1 - d3),
                     (u2 - 2 * u3 + u4, d2 - 2 * d3 + d4, 3 * u2 - 4 * u3 + u4, 3 * d2 - 4 * d3 + d4)]
                beta = [a13 * p * p + a14 * q * q for p, dp, q, dq in A]
                dbeta = [a13 * 2 * p * dp + a14 * 2 * q * dq for p, dp, q, dq in A]
                x = beta[0] - beta[2]
                sg = int(x > 0) - int(x < 0)
                tau, dtau = abs(x), sg * (dbeta[0] - dbeta[2])
                al = [dr[k] * (1 + tau / (beta[k] + e)) for k in range(3)]
                dal = [dr[k] * (dtau / (beta[k] + e) - tau * dbeta[k] / ((beta[k] + e) * (beta[k] + e))) for k in range(3)]
                s = al[0] + al[1] + al[2]
                ds = dal[0] + dal[1] + dal[2]
                one = 1 / s
                done = -ds / (s * s)
                om = [al[k] * one for k in range(3)]
                dom = [dal[k] * one + al[k] * done for k in range(3)]
                P = [cr[0][0] * u0 + cr[0][1] * u1 + cr[0][2] * u2, cr[1][0] * u1 + cr[1][1] * u2 + cr[1][2] * u3,
                     cr[2][0] * u2 + cr[2][1] * u3 + cr[2][2] * u4]
                dP = [cr[0][0] * d0 + cr[0][1] * d1 + cr[0][2] * d2, cr[1][0] * d1 + cr[1][1] * d2 + cr[1][2] * d3,
                      cr[2][0] * d2 + cr[2][1] * d3 + cr[2][2] * d4]
                val = om[0] * P[0] + om[1] * P[1] + om[2] * P[2]
                dval = (dom[0] * P[0] + dom[1] * P[1] + dom[2] * P[2]) + (om[0] * dP[0] + om[1] * dP[1] + om[2] * dP[2])
                # remedy formula (e2_weno_tangent): cancellation-free, same algebra
                dal_s = [dr[k] * (dtau - tau * dbeta[k] / (beta[k] + e)) / (beta[k] + e) for k in range(3)]
                ds_s = dal_s[0] + dal_s[1] + dal_s[2]
                om_s = [al[k] / s for k in range(3)]
                dom_s = [(dal_s[k] - om_s[k] * ds_s) / s for k in range(3)]
                q0 = (u0 - u3) / K(3.0) - (u1 - u2)
                q2 = (u1 - u4) / K(6.0) - (u2 - u3) / K(2.0)
                dval_s = dom_s[0] * q0 + dom_s[2] * q2 + (om_s[0] * dP[0] + om_s[1] * dP[1] + om_s[2] * dP[2])
                inter = {"beta": beta, "tau": tau, "alpha": al, "dalpha": dal, "domega": dom, "P": P,
                         "dval_stable": dval_s}
                return val, dval, inter

            for fi in flat_idx:
                idx = np.unravel_index(fi, dL.shape)
                c = [float(x[idx]) for x in st0]
                t1_ = [float(x[idx]) for x in st1]
                t2_ = [float(x[idx]) for x in st2]
                t12 = [p + q for p, q in zip(t1_, t2_)]
                _, df1, i1 = weno_dual(c, t1_, np.float64)
                _, df2, i2 = weno_dual(c, t2_, np.float64)
                _, df12, i12 = weno_dual(c, t12, np.float64)
                sf1, sf2, sf12 = i1["dval_stable"], i2["dval_stable"], i12["dval_stable"]
                _, dx1, ix = weno_dual(c, t1_, Fraction)
                _, dx2, _ = weno_dual(c, t2_, Fraction)
                _, dx12, _ = weno_dual(c, [Fraction(p) + Fraction(q) for p, q in zip(t1_, t2_)], Fraction)
                maxdom = max(abs(float(z)) for z in ix["domega"])
                cells.append({
                    "index": [int(i) for i in idx], "jax_defect": float(dL[idx]), "jax_scale": float(scaleL[idx]),
                    "stencil": c, "stencil_spread_abs": max(c) - min(c),
                    "stencil_spread_rel": (max(c) - min(c)) / max(max(abs(x) for x in c), 1e-300),
                    "beta": [float(z) for z in ix["beta"]], "tau": float(ix["tau"]), "eps": eps,
                    "max_abs_dcstencil": max(abs(x) for x in t1_),
                    "max_abs_dalpha_exact": max(abs(float(z)) for z in ix["dalpha"]),
                    "max_abs_domega_exact": maxdom,
                    "dout_exact": float(dx1), "dout_float64_manual": float(df1), "dout_jax": float(np.asarray(wa[0])[idx]),
                    "ratio_max_domega_over_dout": maxdom / max(abs(float(dx1)), 1e-300),
                    "ratio_max_domegaP_over_dout": max(abs(float(z * p)) for z, p in zip(ix["domega"], ix["P"])) / max(abs(float(dx1)), 1e-300),
                    "float64_rel_err_vs_exact": abs(float(df1) - float(dx1)) / max(abs(float(dx1)), 1e-300),
                    "float64_additivity_defect": abs(float(df12 - df1 - df2)) / max(abs(float(df1)) + abs(float(df2)), 1e-300),
                    "exact_additivity_defect": float(abs(dx12 - dx1 - dx2)),
                    "stable_float64_rel_err_vs_exact": abs(float(sf1) - float(dx1)) / max(abs(float(dx1)), 1e-300),
                    "stable_float64_additivity_defect": abs(float(sf12 - sf1 - sf2)) / max(abs(float(sf1)) + abs(float(sf2)), 1e-300),
                    "stable_exact_equals_exact": float(abs(ix["dval_stable"] - dx1)),
                    "stable_exact_minus_exact_rel": float(abs(ix["dval_stable"] - dx1)) / max(abs(float(dx1)), 1e-300),
                    "stable_float64_rel_err_vs_exact_stable": abs(float(sf1) - float(ix["dval_stable"])) / max(abs(float(ix["dval_stable"])), 1e-300),
                    "stock_float64_rel_err_vs_exact_stable": abs(float(df1) - float(ix["dval_stable"])) / max(abs(float(ix["dval_stable"])), 1e-300),
                    "jax_stock_rel_err_vs_exact": abs(float(np.asarray(wa[0])[idx]) - float(dx1)) / max(abs(float(dx1)), 1e-300),
                    "jax_vs_manual_float64": abs(float(np.asarray(wa[0])[idx]) - float(df1)) / max(abs(float(df1)), 1e-300)})
                log(key, "weno cell", json.dumps(cells[-1]))
            r["weno_cells"] = cells
            # global: WENO beta vs eps in the defect cells vs elsewhere
            b0 = 13 / 12 * (st0[0] - 2 * st0[1] + st0[2]) ** 2 + 0.25 * (st0[0] - 4 * st0[1] + 3 * st0[2]) ** 2
            big = np.abs(dL) > 1e-6 * scaleL.max()
            r["weno_defect_cells_n"] = int(big.sum())
            r["beta0_in_defect_cells"] = qstats(b0[big])
            r["beta0_elsewhere"] = qstats(b0[~big])
            res[key] = r
            dump("stages_%s.json" % a.state, res)
# ----------------------------------------------------------------------------------------------------------
if a.task == "remedy":
    from e2_weno_tangent import patch_weno5z_tangent
    res = {"state": a.state, "grid": N, "device": jax.devices()[0].device_kind}
    v1 = E.random_unit(u.shape, 7001)
    v2 = E.random_unit(u.shape, 7002)

    def rel(x, y, M=None):
        x, y = np.asarray(x), np.asarray(y)
        if M is not None:
            x, y = x[M], y[M]
        return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300)) if y.size else None

    def tmean(fn, n=5):
        fn().block_until_ready()
        ts_ = []
        for _ in range(n):
            t0 = time.time(); fn().block_until_ready(); ts_.append(time.time() - t0)
        return float(np.mean(ts_))

    for ts in a.sets.split(","):
        for lim in lim_list:
            key = "%s:%s" % (ts, lim)
            log("== remedy", key)
            R0 = S.residual(ts, lim)
            R1 = S.residual(ts, lim)
            patch_weno5z_tangent(R1.ss.convective_flux_solver.reconstruction_stencil)
            f0, f1 = jax.jit(R0.f), jax.jit(R1.f)
            j0 = jax.jit(lambda uu, v, _R=R0: jax.jvp(_R.f, (uu,), (v,))[1])
            j1 = jax.jit(lambda uu, v, _R=R1: jax.jvp(_R.f, (uu,), (v,))[1])
            y0, y1 = f0(u), f1(u)
            r = {"primal_max_abs_diff": float(jnp.max(jnp.abs(y0 - y1))),
                 "primal_bitwise": bool(jnp.all(y0 == y1))}
            fu = y0
            fhat = fu / nrm(fu)
            m0, a0, b0, d0 = lin_metrics(lambda v: j0(u, v), v1, v2)
            m1, _, _, _ = lin_metrics(lambda v: j1(u, v), v1, v2, (1e-6, 1e-3, 3.0, 1e2))
            mf, _, _, _ = lin_metrics(lambda v: j1(u, v), fhat, v1, (1e-6, 3.0))
            r["orig_rand"], r["patched_rand"], r["patched_fhat"] = m0, m1, mf
            dd, jj = np.asarray(d0), np.abs(np.asarray(a0) + np.asarray(b0))
            core = np.zeros(u.shape[1:], bool)
            for c in range(5):
                core |= np.abs(dd[c]) > 1e-6 * max(jj[c].max(), 1e-300)
            D = dilate(core, 4)
            Mr = np.broadcast_to(~D, u.shape)
            Md = np.broadcast_to(D, u.shape)
            r["n_core"], r["n_D"] = int(core.sum()), int(D.sum())
            J1v, J0v = j1(u, v1), a0
            J1f, J0f = j1(u, fhat), j0(u, fhat)
            r["patched_vs_orig"] = {"rand_all": rel(J1v, J0v), "rand_rest": rel(J1v, J0v, Mr),
                                    "rand_D": rel(J1v, J0v, Md) if D.any() else None,
                                    "fhat_all": rel(J1f, J0f), "fhat_rest": rel(J1f, J0f, Mr)}
            fd = {}
            for dn, v, Jref in (("rand", v1, J1v), ("fhat", fhat, J1f)):
                prev = None
                for c in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
                    e = c * float(nrm(u)) / float(nrm(v))
                    Jfd = (f0(u + e * v) - f0(u - e * v)) / (2 * e)
                    fd["%s_%g" % (dn, c)] = {"eps": e, "all": rel(Jfd, Jref), "rest": rel(Jfd, Jref, Mr),
                                             "D": rel(Jfd, Jref, Md) if D.any() else None,
                                             "vs_prev_eps_all": rel(Jfd, prev) if prev is not None else None}
                    prev = Jfd
            r["fd_vs_patched_jvp"] = fd
            r["time_s"] = {"f": tmean(lambda: f0(u)), "jvp_orig": tmean(lambda: j0(u, v1)),
                           "jvp_patched": tmean(lambda: j1(u, v1))}
            res[key] = r
            log(key, json.dumps(r))
            dump("remedy_%s_%s.json" % (a.state, "gpu" if a.gpu else "cpu"), res)
log("done")
