"""U1 laptop-CPU checks (K2 CPU part): 2.2 (1D line), C1-C7 on 1D + reproducer face (C4), C8 float32 (--f32),
section 5 (all reconstructions, flat-stencil additivity, stock code), section 6 (remaining cancellation).

    python u1_checks_local.py            -> results/local_f64.json
    python u1_checks_local.py --f32      -> results/local_f32.json   (separate process: x64 off before import)
"""
import json
import os
import platform
import sys
import time

F32 = "--f32" in sys.argv
import jax  # noqa: E402

jax.config.update("jax_enable_x64", not F32)
import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import u1_common as C  # noqa: E402

DT = jnp.float32 if F32 else jnp.float64
NDT = np.float32 if F32 else np.float64
OUT = os.path.join(os.path.dirname(C.HERE), "results", "local_f32.json" if F32 else "local_f64.json")
N = 256
SEEDS = range(10)
TOL = 1e-13
NOISE = 1e-7 if F32 else 1e-14     # flat-region noise relative to 0.4 (float32: at its rounding level)


def lines(seed=0):
    L = N + 6
    x = (np.arange(L) - 3 + 0.5) / N
    rng = np.random.default_rng(1000 + seed)
    bump = 0.4 + 0.2 * np.exp(-((x - 0.7) / 0.06) ** 2) + NOISE * 0.4 * rng.standard_normal(L)
    smooth = 0.4 + 0.2 * np.sin(2 * np.pi * x) + 0.05 * np.cos(6 * np.pi * x)
    return jnp.asarray(bump, DT), jnp.asarray(smooth, DT)


def jv_of(f, u):
    g = jax.jit(lambda uu, v: jax.jvp(f, (uu,), (v,))[1])
    return lambda v: g(u, v)


def main():
    res = {"precision": "float32" if F32 else "float64", "jax": jax.__version__, "host": platform.node(),
           "device": str(jax.devices()[0]), "N": N, "noise_rel": NOISE}
    rsP, rsS = C.line_stencils()
    fP, fS = C.faces_1d(rsP), C.faces_1d(rsS)
    ub, us = lines(0)

    # ---------------- C1 primal bitwise (1D; eager and jit; bump and smooth lines) ----------------
    c1 = {}
    for name, u in (("bump", ub), ("smooth", us)):
        c1[name] = {"eager": C.bits_equal(fP(u), fS(u)), "jit": C.bits_equal(jax.jit(fP)(u), jax.jit(fS)(u)),
                    "jit_vs_eager_patched": C.bits_equal(jax.jit(fP)(u), fP(u)),
                    "jit_vs_eager_stock": C.bits_equal(jax.jit(fS)(u), fS(u))}
    res["C1_1d"] = c1

    # ---------------- 2.2 (1D) stock vs stable linearity, fraction of faces affected; C2 (10 seeds) ----------------
    rng = np.random.default_rng(0)
    L = ub.shape[0]
    rows = {"stock": [], "stable": []}
    frac = {"stock": [], "stable": []}
    for s in SEEDS:
        ub_s, _ = lines(s)
        r = np.random.default_rng(s)
        v, w = C.unit(r, (L,), DT), C.unit(r, (L,), DT)
        for name, f in (("stock", fS), ("stable", fP)):
            lin, d, sm = C.linearity(jv_of(f, ub_s), v, w, alphas=(3.0, 1e-6, 1e-3, 1e2))
            rows[name].append(lin)
            frac[name].append(float(np.mean(d > 1e-6 * sm.max())))
    res["S2_2_1d"] = {k: {"additivity_min": min(x["additivity"] for x in rows[k]),
                          "additivity_max": max(x["additivity"] for x in rows[k]),
                          "homogeneity3_max": max(x["homogeneity_3"] for x in rows[k]),
                          "homogeneity_all_a_max": max(max(v_ for kk, v_ in x.items() if kk.startswith("homog"))
                                                       for x in rows[k]),
                          "fraction_faces_affected_min": min(frac[k]), "fraction_faces_affected_max": max(frac[k]),
                          "seed0": rows[k][0], "n_faces": int(fP(ub).size)} for k in rows}
    res["C2_1d"] = {"pass": bool(max(max(v_ for v_ in x.values()) for x in rows["stable"]) <= TOL),
                    "max_over_seeds_and_metrics": max(max(v_ for v_ in x.values()) for x in rows["stable"])}

    # ---------------- C3 agreement with the stock JVP on smooth non-flat stencils ----------------
    c3 = []
    for s in SEEDS:
        r = np.random.default_rng(100 + s)
        v = C.unit(r, (L,), DT)
        c3.append(C.rel(jv_of(fP, us)(v), jv_of(fS, us)(v)))
    res["C3_smooth"] = {"max_rel": max(c3), "min_rel": min(c3), "pass": bool(max(c3) <= TOL)}
    if not F32:
        res["C3_smooth"]["vs_ref60"] = c3_reference(fP, fS, us)

    # ---------------- C5 central finite differences on the smooth line ----------------
    if not F32:
        res["C5_fd_smooth"] = c5_fd(fP, fS, us, rsS)

    # ---------------- C6 reverse mode + dot-product test (1D bump and smooth, 10 seeds) ----------------
    c6 = {}
    for name, u in (("bump", ub), ("smooth", us)):
        out = {}
        for rule, f in (("stable", fP), ("stock", fS)):
            y, vjp = jax.vjp(f, u)
            vjpj = jax.jit(lambda ww, u=u, f=f: jax.vjp(f, u)[1](ww)[0])
            g = jax.grad(lambda uu, f=f: jnp.sum(f(uu) ** 2))(u)
            dots = []
            for s in SEEDS:
                r = np.random.default_rng(200 + s)
                v, w = C.unit(r, u.shape, DT), C.unit(r, y.shape, DT)
                a = float(jnp.vdot(w, jv_of(f, u)(v)))
                b = float(jnp.vdot(vjpj(w), v))
                nrm = float(jnp.linalg.norm(w) * jnp.linalg.norm(jv_of(f, u)(v)))
                dots.append({"rel_to_dot": abs(a - b) / max(abs(a), 1e-300), "rel_to_norms": abs(a - b) / nrm})
            out[rule] = {"vjp_runs": True, "grad_finite": bool(jnp.all(jnp.isfinite(g))),
                         "dot_rel_to_dot_max": max(d["rel_to_dot"] for d in dots),
                         "dot_rel_to_norms_max": max(d["rel_to_norms"] for d in dots)}
        c6[name] = out
    res["C6_1d"] = c6
    res["C6_1d"]["pass_stable_rel_to_dot"] = bool(max(c6[n]["stable"]["dot_rel_to_dot_max"] for n in ("bump", "smooth"))
                                                  <= TOL)
    res["C6_1d"]["pass_stable_rel_to_norms"] = bool(max(c6[n]["stable"]["dot_rel_to_norms_max"]
                                                    for n in ("bump", "smooth")) <= TOL)

    # ---------------- C7 jit, vmap, second order ----------------
    c7 = {}
    try:
        ub_s = ub[: 32 + 6]
        rsP2, rsS2 = C.line_stencils()
        for rule, f in (("stable", C.faces_1d(rsP2)), ("stock", C.faces_1d(rsS2))):
            o = {}
            o["jit_jvp_finite"] = bool(jnp.all(jnp.isfinite(jax.jit(lambda uu, vv: jax.jvp(f, (uu,), (vv,))[1])(
                ub, jnp.ones_like(ub)))))
            V = jnp.stack([C.unit(np.random.default_rng(300 + s), ub.shape, DT) for s in range(4)])
            Jb = jax.vmap(lambda vv: jax.jvp(f, (ub,), (vv,))[1])(V)
            Jl = jnp.stack([jax.jvp(f, (ub,), (V[i],))[1] for i in range(4)])
            o["vmap_finite"] = bool(jnp.all(jnp.isfinite(Jb)))
            o["vmap_vs_loop_rel"] = C.rel(Jb, Jl)
            U4 = jnp.stack([ub, us, ub[::-1], us[::-1]])
            o["vmap_primal_bitwise_vs_loop"] = C.bits_equal(jax.vmap(f)(U4), jnp.stack([f(x) for x in U4]))
            v1 = C.unit(np.random.default_rng(11), ub_s.shape, DT)
            v2 = C.unit(np.random.default_rng(12), ub_s.shape, DT)
            jj = jax.jvp(lambda uu: jax.jvp(f, (uu,), (v1,))[1], (ub_s,), (v2,))[1]
            o["jvp_of_jvp_finite"] = bool(jnp.all(jnp.isfinite(jj)))
            o["jvp_of_jvp_max_abs"] = float(jnp.max(jnp.abs(jj)))
            H = jax.hessian(lambda uu: jnp.sum(f(uu) ** 2))(ub_s)
            o["hessian_finite"] = bool(jnp.all(jnp.isfinite(H)))
            o["hessian_symmetry_rel"] = C.rel(H, H.T)
            o["hessian_max_abs"] = float(jnp.max(jnp.abs(H)))
            Hs = jax.hessian(lambda uu: jnp.sum(f(uu) ** 2))(us[: 32 + 6])
            o["hessian_smooth_finite"] = bool(jnp.all(jnp.isfinite(Hs)))
            c7[rule] = o
        c7["hessian_smooth_stable_vs_stock_rel"] = C.rel(
            jax.hessian(lambda uu: jnp.sum(C.faces_1d(rsP2)(uu) ** 2))(us[: 32 + 6]),
            jax.hessian(lambda uu: jnp.sum(C.faces_1d(rsS2)(uu) ** 2))(us[: 32 + 6]))
    except Exception as e:  # failures are results
        c7["error"] = repr(e)
    res["C7"] = c7

    if not F32:
        res["C4_reproducer_face"] = c4_reproducer(rsP, rsS)
        res["S5"] = section5()
        res["S6"] = section6()
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------
def stencils_1d(rs, u):
    """the 5 stencil values of every face, (faces, 5), in the order f returns faces (j=0 then j=1)."""
    b = u[:, None, None]
    out = []
    for j in (0, 1):
        sl = rs.s_[j][0]
        out.append(np.stack([np.asarray(b[sl[k]]).ravel() for k in range(5)], axis=1))
    return np.concatenate(out, axis=0)


def c3_reference(fP, fS, us):
    import u1_repro_standalone as R
    rsS = C.StockWENO5Z(nh=3, inactive_axes=["y", "z"])
    st = stencils_1d(rsS, us)
    out = []
    for s in range(2):
        r = np.random.default_rng(100 + s)
        v = C.unit(r, us.shape, jnp.float64)
        sv = stencils_1d(rsS, v)
        ref = np.array([float(R.ref_jvp(st[i], sv[i])[0]) for i in range(st.shape[0])])
        jP, jS = np.asarray(jv_of(fP, us)(v)), np.asarray(jv_of(fS, us)(v))
        out.append({"stable_vs_ref": C.rel(jP, ref), "stock_vs_ref": C.rel(jS, ref), "stable_vs_stock": C.rel(jP, jS)})
    return out


def _beta02_sign(rsS, uu):
    S_ = stencils_1d(rsS, uu)
    a0 = 13 / 12 * (S_[:, 0] - 2 * S_[:, 1] + S_[:, 2]) ** 2 + 0.25 * (S_[:, 0] - 4 * S_[:, 1] + 3 * S_[:, 2]) ** 2
    a2 = 13 / 12 * (S_[:, 2] - 2 * S_[:, 3] + S_[:, 4]) ** 2 + 0.25 * (3 * S_[:, 2] - 4 * S_[:, 3] + S_[:, 4]) ** 2
    return np.sign(a0 - a2)


def c5_fd(fP, fS, us, rsS):
    L = us.shape[0]
    x = (np.arange(L) - 3 + 0.5) / N
    cs = np.cos(2 * np.pi * 3 * x)
    dirs = {"random_unit": C.unit(np.random.default_rng(7), (L,), jnp.float64),
            "smooth_unit": jnp.asarray(cs / np.linalg.norm(cs))}
    out = {}
    for dn, v in dirs.items():
        Jst, Jsk = jv_of(fP, us)(v), jv_of(fS, us)(v)
        rows = []
        for e in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
            eps = e * float(jnp.max(jnp.abs(us))) / float(jnp.max(jnp.abs(v)))
            fd = (fP(us + eps * v) - fP(us - eps * v)) / (2 * eps)
            # faces whose tau = |beta0 - beta2| changes sign between u - eps v and u + eps v (kink of |.|)
            kink = _beta02_sign(rsS, us + eps * v) != _beta02_sign(rsS, us - eps * v)
            fdn, Jn = np.asarray(fd), np.asarray(Jst)
            rows.append({"eps_factor": e, "eps": eps, "rel_fd_vs_stable": C.rel(fdn, Jn),
                         "rel_fd_vs_stock": C.rel(fdn, Jsk), "n_kink_faces": int(kink.sum()),
                         "rel_fd_vs_stable_excl_kink": C.rel(fdn[~kink], Jn[~kink])})
        out[dn] = {"rows": rows,
                   "ratio_per_decade": [rows[i]["rel_fd_vs_stable"] / rows[i + 1]["rel_fd_vs_stable"]
                                        for i in range(len(rows) - 1)],
                   "ratio_per_decade_excl_kink": [rows[i]["rel_fd_vs_stable_excl_kink"] /
                                                  rows[i + 1]["rel_fd_vs_stable_excl_kink"]
                                                  for i in range(len(rows) - 1)]}
    out["note"] = "O(eps^2) => ratio 100 per decade until round-off (~1e-16/eps) dominates; spec eps = 1e-4..1e-6"
    return out


def c4_reproducer(rsP, rsS):
    """Section 2.1 face through the CLASSES (patched and stock): buffer = 5 stencil cells + 1 pad cell -> 1 face (j=0)."""
    import u1_repro_standalone as R
    u5 = 0.4 + np.array([2.0, -2.6, 0.4, -0.6, -0.5]) * 1e-14
    buf = jnp.asarray(np.r_[u5, 0.4])
    out = {}
    for s in range(10):
        r = np.random.default_rng(s)
        v5 = r.standard_normal(5); v5 /= np.linalg.norm(v5)
        vb = jnp.asarray(np.r_[v5, 0.0])
        ref, _, _, _ = R.ref_jvp(jnp.asarray(u5), jnp.asarray(v5))
        f = lambda rs: (lambda b: rs.reconstruct_xi(b[:, None, None], 0, 0).ravel()[0])
        jP = float(jax.jvp(f(rsP), (buf,), (vb,))[1])
        jS = float(jax.jvp(f(rsS), (buf,), (vb,))[1])
        jSA = float(jax.jvp(R.face, (jnp.asarray(u5),), (jnp.asarray(v5),))[1])
        out[s] = {"ref60": float(ref), "stable_class": jP, "stock_class": jS,
                  "stable_err_rel": abs(jP - float(ref)) / abs(float(ref)),
                  "stock_err_rel": abs(jS - float(ref)) / abs(float(ref)),
                  "stock_class_equals_standalone_stock": jS == jSA}
    return {"per_seed": out,
            "stable_err_max": max(o["stable_err_rel"] for o in out.values()),
            "stable_err_min": min(o["stable_err_rel"] for o in out.values()),
            "stock_err_max": max(o["stock_err_rel"] for o in out.values()),
            "stock_err_min": min(o["stock_err_rel"] for o in out.values())}


# ------------------------------------------------------------------------------------------------------------
def section5():
    """Stock additivity of every reconstruction class on a near-flat 1D line (flat-stencil test of 2.1 adapted:
    cells 0.4 + 1e-14 x noise, enough cells for every stencil width) and on a smooth control line.
    Runs THEIR classes (stock code; WENO5-Z = StockWENO5Z), 10 seeds of random unit v, w."""
    from jaxfluids.stencils.reconstruction import shock_capturing as SC  # noqa: F401
    from jaxfluids.stencils.reconstruction.shock_capturing.weno import WENO_DICT
    from jaxfluids.stencils.reconstruction.shock_capturing.teno import TENO_DICT
    from jaxfluids.stencils.reconstruction.shock_capturing.muscl import MUSCL_DICT
    import jaxfluids.stencils.reconstruction as RC
    reg = {}
    reg.update({k: v for k, v in WENO_DICT.items()})
    reg["WENO5-Z"] = C.StockWENO5Z
    reg.update(TENO_DICT)
    reg.update(MUSCL_DICT)
    try:
        from jaxfluids.stencils.reconstruction.shock_capturing.weno.weno_aldm import WENOALDM
        reg["WENO-ALDM"] = WENOALDM
    except Exception as e:
        reg["WENO-ALDM"] = repr(e)
    reg["hybrid.HybridReconstruction"] = ("not run: constructor needs EquationInformation and DomainInformation; "
                                          "its upwind part is WENO5Z (inherits the WENO5-Z result and the fix); "
                                          "not registered in any reconstruction dict at this commit")
    out = {}
    Ncells = 64
    for name, cls in sorted(reg.items()):
        if isinstance(cls, str):
            out[name] = {"status": "not_run" if cls.startswith("not run") else "import_failed", "error": cls}
            continue
        try:
            nh = max(int(getattr(cls, "required_halos", 0)), 5)
            kw = {}
            if getattr(cls, "is_for_adaptive_mesh", False):
                dxa = jnp.full((Ncells + 2 * nh, 1, 1), 1.0 / Ncells)
                kw = {"is_mesh_stretching": [False, False, False],
                      "cell_sizes": (dxa, jnp.ones((1, 1, 1)), jnp.ones((1, 1, 1)))}
            rs = cls(nh=nh, inactive_axes=["y", "z"], **kw)
            if hasattr(rs, "set_slices_stencil") and rs.s_ is None:
                rs.set_slices_stencil()
            L = Ncells + 2 * nh
            x = (np.arange(L) - nh + 0.5) / Ncells
            dx = 1.0 / Ncells

            def f(u, rs=rs):
                b = u[:, None, None]
                o = [rs.reconstruct_xi(b, 0, j, dx=dx) for j in (0, 1)]
                o = [oo[0] if isinstance(oo, tuple) else oo for oo in o]
                return jnp.concatenate([oo.ravel() for oo in o])
            adds, adds_s, fr = [], [], []
            for s in range(10):
                r = np.random.default_rng(5000 + s)
                uf = jnp.asarray(0.4 + 0.4e-14 * r.standard_normal(L))
                um = jnp.asarray(0.4 + 0.2 * np.sin(2 * np.pi * x) + 0.05 * np.cos(6 * np.pi * x))
                v, w = C.unit(r, (L,), jnp.float64), C.unit(r, (L,), jnp.float64)
                lin, d, sm = C.linearity(jv_of(f, uf), v, w)
                adds.append(lin["additivity"])
                fr.append(float(np.mean(d > 1e-6 * sm.max())))
                adds_s.append(C.linearity(jv_of(f, um), v, w)[0]["additivity"])
            out[name] = {"status": "ok", "nh": nh, "flat_additivity_max": max(adds),
                         "flat_additivity_min": min(adds), "flat_fraction_faces_affected_max": max(fr),
                         "smooth_additivity_max": max(adds_s), "class": cls.__module__ + "." + cls.__name__}
        except Exception as e:
            out[name] = {"status": "failed", "error": repr(e)[:300]}
    return out


# ------------------------------------------------------------------------------------------------------------
def section6():
    """Remaining cancellation in the stable tangent on the 2.1 face: stage errors vs exact, and alternative forms."""
    import mpmath as mp
    import u1_repro_standalone as R
    mp.mp.dps = 60
    u5 = 0.4 + np.array([2.0, -2.6, 0.4, -0.6, -0.5]) * 1e-14
    M = lambda x: mp.mpf(float(x))
    D = [M(x) for x in R.D]
    e = M(R.EPS)
    rows = []
    for s in range(10):
        r = np.random.default_rng(s)
        v5 = r.standard_normal(5); v5 /= np.linalg.norm(v5)
        U, V = [M(x) for x in u5], [M(x) for x in v5]

        def stage(U, V, num, pairwise=False):
            """the stable-tangent intermediates in arithmetic 'num' (mp: exact; np: float64)"""
            u0, u1, u2, u3, u4 = U
            d0, d1, d2, d3, d4 = V
            if pairwise:   # form D: second differences from first differences (each u_i - u_j exact, Sterbenz)
                e01, e12, e23, e34 = u0 - u1, u1 - u2, u2 - u3, u3 - u4
                A = ((e01 - e12, d0 - 2 * d1 + d2, e01 - 3 * e12, d0 - 4 * d1 + 3 * d2),
                     (e12 - e23, d1 - 2 * d2 + d3, e12 + e23, d1 - d3),
                     (e23 - e34, d2 - 2 * d3 + d4, 3 * e23 - e34, 3 * d2 - 4 * d3 + d4))
            else:
                A = ((u0 - 2 * u1 + u2, d0 - 2 * d1 + d2, u0 - 4 * u1 + 3 * u2, d0 - 4 * d1 + 3 * d2),
                     (u1 - 2 * u2 + u3, d1 - 2 * d2 + d3, u1 - u3, d1 - d3),
                     (u2 - 2 * u3 + u4, d2 - 2 * d3 + d4, 3 * u2 - 4 * u3 + u4, 3 * d2 - 4 * d3 + d4))
            c1, c2, c3, c4 = num(13.0 / 12.0), num(1.0 / 4.0), num(13.0 / 6.0), num(0.5)
            beta = [c1 * p * p + c2 * q * q for p, dp, q, dq in A]
            dbeta = [c3 * p * dp + c4 * q * dq for p, dp, q, dq in A]
            x = beta[0] - beta[2]
            tau = abs(x)
            dtau = (1 if x > 0 else -1) * (dbeta[0] - dbeta[2])
            den = [b + num(R.EPS) for b in beta]
            Dn = [num(d) for d in R.D]
            al = [Dn[k] * (1 + tau / den[k]) for k in range(3)]
            dal = [Dn[k] * (dtau - tau * dbeta[k] / den[k]) / den[k] for k in range(3)]
            S = al[0] + al[1] + al[2]
            dS = dal[0] + dal[1] + dal[2]
            om = [a / S for a in al]
            dom_A = [(dal[k] - om[k] * dS) / S for k in range(3)]                         # adopted form
            dom_B = [(dal[0] * (al[1] + al[2]) - al[0] * (dal[1] + dal[2])) / (S * S),     # quotient-rule pairs
                     None,
                     (dal[2] * (al[0] + al[1]) - al[2] * (dal[0] + dal[1])) / (S * S)]
            # form C: factor d_k/den_k out; omega_k = c_k / sum c, c_k = d_k (den_k + tau)/den_k, using
            # dalpha_k = d_k (dtau den_k - tau dbeta_k)/den_k^2 and the ratio r_k = tau/den_k computed once
            rr = [tau / den[k] for k in range(3)]
            dal_C = [Dn[k] * (dtau - rr[k] * dbeta[k]) / den[k] for k in range(3)]
            dS_C = dal_C[0] + dal_C[1] + dal_C[2]
            dom_C = [(dal_C[k] * (S - al[k]) - al[k] * (dS_C - dal_C[k])) / (S * S) for k in range(3)]
            q0 = (u0 - u3) / num(3.0) - (u1 - u2)
            q2 = (u1 - u4) / num(6.0) - (u2 - u3) / num(2.0)
            CR = [[num(c) for c in row] for row in R.CR]
            dp = [CR[0][0] * d0 + CR[0][1] * d1 + CR[0][2] * d2, CR[1][0] * d1 + CR[1][1] * d2 + CR[1][2] * d3,
                  CR[2][0] * d2 + CR[2][1] * d3 + CR[2][2] * d4]
            lin = om[0] * dp[0] + om[1] * dp[1] + om[2] * dp[2]
            return dict(dbeta=dbeta, dtau=dtau, dal=dal, dS=dS, om=om, domA=dom_A, domB=dom_B, domC=dom_C,
                        q0=q0, q2=q2, lin=lin)
        X = stage(U, V, M)
        Fv = stage([np.float64(x) for x in u5], [np.float64(x) for x in v5], np.float64)
        FvD = stage([np.float64(x) for x in u5], [np.float64(x) for x in v5], np.float64, pairwise=True)
        ref, _, _, _ = R.ref_jvp(jnp.asarray(u5), jnp.asarray(v5))
        exact_stable = X["domA"][0] * X["q0"] + X["domA"][2] * X["q2"] + X["lin"]
        er = lambda a, b: float(abs(M(a) - b) / max(abs(b), mp.mpf(1e-300)))

        def total(dom0, dom2, q0, q2, lin):
            return float(dom0) * float(q0) + float(dom2) * float(q2) + float(lin)
        row = {
            "ref60_coded_float_coeffs": float(ref),
            "exact_stable_form_vs_ref": er(float(exact_stable), ref),      # algebraic-form ambiguity (caveat)
            "float_stable_vs_ref": er(total(Fv["domA"][0], Fv["domA"][2], Fv["q0"], Fv["q2"], Fv["lin"]), ref),
            "stage_rel_err": {k: er(Fv[k], X[k]) for k in ("dtau", "dS", "q0", "q2", "lin")},
            "stage_rel_err_dbeta": [er(Fv["dbeta"][k], X["dbeta"][k]) for k in range(3)],
            "stage_rel_err_dalpha": [er(Fv["dal"][k], X["dal"][k]) for k in range(3)],
            "stage_rel_err_domega_A": [er(Fv["domA"][k], X["domA"][k]) for k in (0, 2)],
            "stage_rel_err_domega_B": [er(Fv["domB"][k], X["domB"][k]) for k in (0, 2)],
            "stage_rel_err_domega_C": [er(Fv["domC"][k], X["domC"][k]) for k in (0, 2)],
            # contribution of the domega error alone: exact everything except float domega
            "err_float_domega_only": er(total(Fv["domA"][0], Fv["domA"][2], X["q0"], X["q2"], X["lin"]),
                                        exact_stable),
            "err_float_domega_B_only": er(total(Fv["domB"][0], Fv["domB"][2], X["q0"], X["q2"], X["lin"]),
                                          exact_stable),
            "err_float_domega_C_only": er(total(Fv["domC"][0], Fv["domC"][2], X["q0"], X["q2"], X["lin"]),
                                          exact_stable),
            "err_float_rest_exact_domega": er(total(X["domA"][0], X["domA"][2], Fv["q0"], Fv["q2"], Fv["lin"]),
                                              exact_stable),
            "float_A_vs_exact_stable": er(total(Fv["domA"][0], Fv["domA"][2], Fv["q0"], Fv["q2"], Fv["lin"]),
                                          exact_stable),
            "float_B_vs_exact_stable": er(total(Fv["domB"][0], Fv["domB"][2], Fv["q0"], Fv["q2"], Fv["lin"]),
                                          exact_stable),
            "float_C_vs_exact_stable": er(total(Fv["domC"][0], Fv["domC"][2], Fv["q0"], Fv["q2"], Fv["lin"]),
                                          exact_stable),
            "D_pairwise_float_vs_exact_stable": er(total(FvD["domA"][0], FvD["domA"][2], FvD["q0"], FvD["q2"],
                                                         FvD["lin"]), exact_stable),
            "D_pairwise_float_vs_ref": er(total(FvD["domA"][0], FvD["domA"][2], FvD["q0"], FvD["q2"], FvD["lin"]), ref),
            "D_stage_rel_err_dbeta": [er(FvD["dbeta"][k], X["dbeta"][k]) for k in range(3)],
            "D_stage_rel_err_dalpha": [er(FvD["dal"][k], X["dal"][k]) for k in range(3)],
            "D_stage_rel_err_domega_A": [er(FvD["domA"][k], X["domA"][k]) for k in (0, 2)],
            "D_err_float_domega_only": er(total(FvD["domA"][0], FvD["domA"][2], X["q0"], X["q2"], X["lin"]),
                                          exact_stable),
            "D_err_float_domega_B_only": er(total(FvD["domB"][0], FvD["domB"][2], X["q0"], X["q2"], X["lin"]),
                                            exact_stable),
            "D_err_float_domega_C_only": er(total(FvD["domC"][0], FvD["domC"][2], X["q0"], X["q2"], X["lin"]),
                                            exact_stable),
            "max_abs_domega_exact": float(max(abs(X["domA"][0]), abs(X["domA"][2]))),
            "max_abs_dalpha_exact": float(max(abs(t) for t in X["dal"])),
        }
        rows.append(row)
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
    summ = {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in keys}
    return {"per_seed": rows, "range_min_max": summ}


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("wall_s", time.time() - t0)
