"""U1 GPU part (ORCD, K2: mit_preemptable L40S; Slurm job only, never the login node).

    python u1_gpu.py field3d  [--f32]   2.2-3D, C1/C2/C6 on 3D (class level), C4 worst-50 faces vs 60 digits; C8 3D (f32)
    python u1_gpu.py residual           C1 (residual level), linearity of f' (stock vs stable), 2.3 GMRES, 5.3 recon. vars
    python u1_gpu.py cost               C9: fresh JVP / VJP time, stock vs stable, H1 at 64^3 and 128^3 (L40S asserted)

jaxfluids on sys.path = the local branch u1-weno5z-stable-tangent (PYTHONPATH set by the Slurm script); stock rule =
StockWENO5Z (u1_common).  The 3D state is E2's verified H1_<N> (read-only: state.npy sha-checked against state.json).
The residual f is JAX-Fluids' own stage sequence (E1 Residual / E2Residual, imported read-only from the E2/E1 code
folders); the case's save_path is redirected into U1 (E2's tree is never written).
"""
import copy
import json
import os
import socket
import sys
import time

F32 = "--f32" in sys.argv
import jax  # noqa: E402

jax.config.update("jax_enable_x64", not F32)
import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import u1_common as C  # noqa: E402

U1 = os.path.dirname(C.HERE)
EXP = os.path.dirname(U1)
E2 = os.path.join(EXP, "cost_step_count_run_stats")
RES = os.path.join(U1, "results")
DT = jnp.float32 if F32 else jnp.float64
TOL = 1e-13


def env():
    import importlib.metadata as md
    d = jax.devices()[0]
    return {"jax": jax.__version__, "jaxlib": md.version("jaxlib"), "device_kind": d.device_kind,
            "platform": d.platform, "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "x64": bool(jax.config.read("jax_enable_x64")), "jaxfluids_file": C._w5z_module.__file__}


def dump(obj, name):
    p = os.path.join(RES, name)
    with open(p + ".tmp", "w", newline="\n") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(p + ".tmp", p)
    print("wrote", p, flush=True)


def load_state(grid):
    import hashlib
    d = os.path.join(E2, "states", "H1_%d" % grid)
    meta = json.load(open(os.path.join(d, "output", "state.json")))
    assert meta["verified"] is True
    h = hashlib.sha256(open(os.path.join(d, "output", "state.npy"), "rb").read()).hexdigest()
    assert h == meta["u_sha256"], (h, meta["u_sha256"])
    u = np.load(os.path.join(d, "output", "state.npy"))
    case = json.load(open(os.path.join(d, "setup", "case.json")))
    num = json.load(open(os.path.join(d, "setup", "numerical_setup.json")))
    case = copy.deepcopy(case)
    case["general"]["save_path"] = os.path.join(U1, "runs", "residual_save_path_H1_%d" % grid)
    return u, case, num, meta, h


# ------------------------------------------------------------------------------------------------------------
# field3d: the WENO5-Z class itself on the 3D heater state (primitive variables, periodic halo, 3 axes, j = 0, 1)
# ------------------------------------------------------------------------------------------------------------
def primitives(u, gamma):
    rho = u[0]
    vel = u[1:4] / rho
    p = (gamma - 1.0) * (u[4] - 0.5 * rho * np.sum(vel ** 2, axis=0))
    return np.concatenate([rho[None], vel, p[None]], axis=0)


def task_field3d():
    u, case, num, meta, sha = load_state(64)
    gamma = float(case["material_properties"]["equation_of_state"]["specific_heat_ratio"])
    W = primitives(u, gamma)
    nh = 3
    Wp = jnp.asarray(np.pad(W, ((0, 0), (nh, nh), (nh, nh), (nh, nh)), mode="wrap"), DT)
    rsP = C.WENO5Z(nh=nh, inactive_axes=[])
    rsS = C.StockWENO5Z(nh=nh, inactive_axes=[])
    fP, fS = C.faces_field(rsP), C.faces_field(rsS)
    out = {"env": env(), "state": "H1_64", "state_sha256": sha, "t": meta["t"], "field": "primitives rho,u,v,w,p",
           "n_faces": int(fP(Wp).size)}
    # C1
    out["C1_3d"] = {"eager": C.bits_equal(fP(Wp), fS(Wp)), "jit": C.bits_equal(jax.jit(fP)(Wp), jax.jit(fS)(Wp))}
    if not out["C1_3d"]["jit"]:
        out["C1_3d"]["jit_maxdiff"] = C.max_bit_diff(jax.jit(fP)(Wp), jax.jit(fS)(Wp))
    jP = jax.jit(lambda x, v: jax.jvp(fP, (x,), (v,))[1])
    jS = jax.jit(lambda x, v: jax.jvp(fS, (x,), (v,))[1])
    rows = {"stock": [], "stable": []}
    frac = {"stock": [], "stable": []}
    for s in range(10):
        r = np.random.default_rng(s)
        v, w = C.unit(r, Wp.shape, DT), C.unit(r, Wp.shape, DT)
        for name, jj in (("stock", jS), ("stable", jP)):
            lin, d, sm = C.linearity(lambda vv: jj(Wp, vv), v, w, alphas=(3.0, 1e-6, 1e2))
            rows[name].append(lin)
            frac[name].append(float(np.mean(d > 1e-6 * sm.max())))
    out["S2_2_3d"] = {k: {"additivity_min": min(x["additivity"] for x in rows[k]),
                          "additivity_max": max(x["additivity"] for x in rows[k]),
                          "homogeneity3_max": max(x["homogeneity_3"] for x in rows[k]),
                          "homogeneity_all_a_max": max(max(v_ for kk, v_ in x.items() if kk.startswith("hom"))
                                                       for x in rows[k]),
                          "fraction_faces_affected_min": min(frac[k]), "fraction_faces_affected_max": max(frac[k]),
                          "seed0": rows[k][0]} for k in rows}
    out["C2_3d"] = {"max_over_seeds_and_metrics": max(max(x.values()) for x in rows["stable"]),
                    "pass": bool(max(max(x.values()) for x in rows["stable"]) <= TOL)}
    # C6 3D
    c6 = {}
    for rule, f, jj in (("stable", fP, jP), ("stock", fS, jS)):
        vj = jax.jit(lambda ww, f=f: jax.vjp(f, Wp)[1](ww)[0])
        g = jax.grad(lambda x, f=f: jnp.sum(f(x) ** 2))(Wp)
        dd = []
        for s in range(10):
            r = np.random.default_rng(200 + s)
            v = C.unit(r, Wp.shape, DT)
            Jv = jj(Wp, v)
            w = C.unit(r, Jv.shape, DT)
            a, b = float(jnp.vdot(w, Jv)), float(jnp.vdot(vj(w), v))
            dd.append((abs(a - b) / max(abs(a), 1e-300), abs(a - b) / float(jnp.linalg.norm(w) * jnp.linalg.norm(Jv))))
        c6[rule] = {"vjp_runs": True, "grad_finite": bool(jnp.all(jnp.isfinite(g))),
                    "dot_rel_to_dot_max": max(x[0] for x in dd), "dot_rel_to_norms_max": max(x[1] for x in dd)}
    out["C6_3d"] = c6
    if not F32:
        out["C4_3d_worst50"] = c4_worst(Wp, rsS, jP, jS)
    dump(out, "gpu_field3d_f32.json" if F32 else "gpu_field3d_f64.json")


def face_stencils(rs, U):
    """(n_faces, 5) stencil values in the order faces_field returns faces."""
    blocks = []
    for ax in range(3):
        for j in (0, 1):
            sl = rs.s_[j][ax]
            blocks.append(np.stack([np.asarray(U[sl[k]]).ravel() for k in range(5)], axis=1))
    return np.concatenate(blocks, axis=0)


def c4_worst(Wp, rsS, jP, jS):
    import u1_repro_standalone as R
    r = np.random.default_rng(0)
    v = C.unit(r, Wp.shape, jnp.float64)
    a, b = np.asarray(jP(Wp, v)), np.asarray(jS(Wp, v))
    idx = np.argsort(-np.abs(a - b))[:50]
    st, sv = face_stencils(rsS, Wp), face_stencils(rsS, v)
    rows = []
    for i in idx:
        ref = float(R.ref_jvp(st[i], sv[i])[0])
        rows.append({"face": int(i), "ref60": ref, "stable": float(a[i]), "stock": float(b[i]),
                     "stable_abs_err": abs(a[i] - ref), "stock_abs_err": abs(b[i] - ref),
                     "stable_rel_err": abs(a[i] - ref) / max(abs(ref), 1e-300),
                     "stock_rel_err": abs(b[i] - ref) / max(abs(ref), 1e-300),
                     "stencil_spread": float(np.ptp(st[i])), "stencil_mean": float(np.mean(st[i]))})
    scale = float(np.max(np.abs(a)))
    return {"rows": rows, "max_abs_Jv_field": scale,
            "stable_rel_err_min_max": [min(x["stable_rel_err"] for x in rows), max(x["stable_rel_err"] for x in rows)],
            "stock_rel_err_min_max": [min(x["stock_rel_err"] for x in rows), max(x["stock_rel_err"] for x in rows)],
            "stable_abs_err_over_maxJv_max": max(x["stable_abs_err"] for x in rows) / scale,
            "stock_abs_err_over_maxJv_max": max(x["stock_abs_err"] for x in rows) / scale}


# ------------------------------------------------------------------------------------------------------------
# residual: JAX-Fluids' full f on H1_64
# ------------------------------------------------------------------------------------------------------------
def residuals(grid, term_set, limiters, heater, recon_var=None):
    sys.path.insert(0, os.path.join(E2, "code"))       # read-only imports (E2 wrapper -> E1 wrapper)
    from e2_wrapper import build_residual
    u, case, num, meta, sha = load_state(grid)
    if recon_var is not None:
        num = copy.deepcopy(num)
        num["conservatives"]["convective_fluxes"]["godunov"]["reconstruction_variable"] = recon_var
    with C.stock_rule():
        RS = build_residual(case, num, term_set, limiters, heater, meta["t"], meta["h_RK3"], stable_tangent=False)
        fS = jax.jit(RS.f)
        uu = jnp.asarray(u)
        yS = fS(uu)
        jS = jax.jit(lambda x, v: jax.jvp(RS.f, (x,), (v,))[1])
        _ = jS(uu, uu)                                  # trace + compile inside the stock context
    RP = build_residual(case, num, term_set, limiters, heater, meta["t"], meta["h_RK3"], stable_tangent=False)
    fP = jax.jit(RP.f)
    yP = fP(uu)
    jP = jax.jit(lambda x, v: jax.jvp(RP.f, (x,), (v,))[1])
    return dict(u=uu, meta=meta, sha=sha, RS=RS, RP=RP, fS=fS, fP=fP, yS=yS, yP=yP, jS=jS, jP=jP)


def lin_pair(R, seeds=(0, 1, 2)):
    out = {}
    for name in ("stock", "stable"):
        jj = R["jS"] if name == "stock" else R["jP"]
        ls, fr = [], []
        for s in seeds:
            r = np.random.default_rng(s)
            v, w = C.unit(r, R["u"].shape, jnp.float64), C.unit(r, R["u"].shape, jnp.float64)
            lin, d, sm = C.linearity(lambda vv: jj(R["u"], vv), v, w, alphas=(3.0,))
            ls.append(lin)
            fr.append(float(np.mean(d > 1e-6 * sm.max())))
        out[name] = {"additivity_max": max(x["additivity"] for x in ls), "additivity_min": min(x["additivity"] for x in ls),
                     "homogeneity3_max": max(x["homogeneity_3"] for x in ls),
                     "fraction_entries_affected_max": max(fr)}
    return out


def task_residual():
    import importlib.util
    spec = importlib.util.spec_from_file_location("e2_krylov_copy", os.path.join(C.HERE, "e2_krylov_copy.py"))
    K = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(K)
    out = {"env": env()}
    R = residuals(64, "C", "on", True)
    out["state_sha256"], out["t"], out["h_RK3"] = R["sha"], R["meta"]["t"], R["meta"]["h_RK3"]
    out["C1_residual_jit_bitwise"] = C.bits_equal(R["yS"], R["yP"])
    if not out["C1_residual_jit_bitwise"]:
        out["C1_residual_maxdiff"] = C.max_bit_diff(R["yS"], R["yP"])
    out["f_finite"] = bool(jnp.all(jnp.isfinite(R["yP"])))
    out["f_ref_rel"] = C.rel(R["yP"], np.load(os.path.join(E2, "states", "H1_64", "output", "f_C_lane.npy")))
    out["linearity_setC_heater"] = lin_pair(R)
    # 2.3 GMRES on A = I - gamma h J (AM4 gamma = 3/8), random unit RHS, restart 30, tol 1e-12
    gm = {}
    b = C.unit(np.random.default_rng(9001), R["u"].shape, jnp.float64)
    for hm in (1, 20):
        gh = 3.0 / 8.0 * hm * R["meta"]["h_RK3"]
        for name in ("stock", "stable"):
            jj = R["jS"] if name == "stock" else R["jP"]
            A = (lambda v, jj=jj, gh=gh: v - gh * jj(R["u"], v))
            x, rec = K.gmres(A, b, restart=30, tol=1e-12, maxiter=300, wall_limit_s=1200.0)
            tr = rec["true_residuals"]
            first = tr[1] if len(tr) > 1 else None
            # jax.scipy GMRES on the same operator (incremental, restart 30)
            from jax.scipy.sparse.linalg import gmres as jgmres
            xj, _ = jgmres(A, b, tol=1e-12, atol=0.0, restart=30, maxiter=10, solve_method="incremental")
            true_j = float(jnp.linalg.norm(b - A(xj)) / jnp.linalg.norm(b))
            gm["%s_h%d" % (name, hm)] = {
                "gamma_h": gh, "status": rec["status"], "its": rec["its"], "cycles": rec["cycles"],
                "first_cycle_end": {"its": first[0], "true": first[1], "givens_estimate": first[2]} if first else None,
                "true_residuals_per_cycle": tr[:12], "true_final": rec["true_final_residual"],
                "min_givens_estimate": min(rec["history"]) if rec["history"] else None,
                "jax_scipy_gmres_true_residual": true_j}
            print(name, hm, gm["%s_h%d" % (name, hm)]["first_cycle_end"], flush=True)
    out["S2_3_gmres"] = gm
    dump(out, "gpu_residual.json")
    del R
    # 5.3 reconstruction variables (set A = convective only, lane limiters on, no heater)
    s53 = {}
    for rv in ("CHAR-PRIMITIVE", "PRIMITIVE", "CONSERVATIVE", "CHAR-CONSERVATIVE"):
        try:
            Rv = residuals(64, "A", "on", False, recon_var=rv)
            s53[rv] = lin_pair(Rv)
            s53[rv]["primal_bitwise_stock_vs_patched"] = C.bits_equal(Rv["yS"], Rv["yP"])
            s53[rv]["f_finite"] = bool(jnp.all(jnp.isfinite(Rv["yP"])))
            del Rv
        except Exception as e:
            s53[rv] = {"error": repr(e)[:400]}
        print(rv, s53[rv], flush=True)
        out["S5_3_reconstruction_variable"] = s53
        dump(out, "gpu_residual.json")


# ------------------------------------------------------------------------------------------------------------
# cost (C9)
# ------------------------------------------------------------------------------------------------------------
def timeit(fn, args, n=10):
    r = fn(*args)
    jax.block_until_ready(r)                       # warm-up (trace + compile + first run), excluded
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    return {"mean_ms": float(ts.mean()), "std_ms": float(ts.std()), "min_ms": float(ts.min()), "n": n}


def task_cost():
    out = {"env": env()}
    kind = jax.devices()[0].device_kind
    assert "L40S" in kind, kind
    for grid in (64, 128):
        R = residuals(grid, "C", "on", True)
        v = C.unit(np.random.default_rng(3), R["u"].shape, jnp.float64)
        row = {}
        for name in ("stock", "stable"):
            Rx = R["RS"] if name == "stock" else R["RP"]
            ctx = C.stock_rule() if name == "stock" else _null()
            with ctx:
                jv = jax.jit(lambda x, vv, Rx=Rx: jax.jvp(Rx.f, (x,), (vv,))[1])
                vj = jax.jit(lambda x, ww, Rx=Rx: jax.vjp(Rx.f, x)[1](ww)[0])
                fo = jax.jit(Rx.f)
                try:
                    row[name] = {"f": timeit(fo, (R["u"],)), "jvp": timeit(jv, (R["u"], v))}
                except Exception as e:
                    row[name] = {"error": repr(e)[:300]}
                try:
                    row[name]["vjp"] = timeit(vj, (R["u"], v))
                except Exception as e:
                    row[name]["vjp"] = {"error": repr(e)[:300]}
        for k in ("jvp", "vjp", "f"):
            try:
                row["ratio_stable_over_stock_" + k] = row["stable"][k]["mean_ms"] / row["stock"][k]["mean_ms"]
            except Exception:
                row["ratio_stable_over_stock_" + k] = None
        out["H1_%d" % grid] = row
        print(grid, json.dumps(row), flush=True)
        dump(out, "gpu_cost.json")
        del R
        import gc
        gc.collect()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    task = sys.argv[1]
    t0 = time.time()
    {"field3d": task_field3d, "residual": task_residual, "cost": task_cost}[task]()
    print("wall_s", time.time() - t0)
