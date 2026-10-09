"""E9 Part A2 = DIAGNOSTIC arm (coordinator order 2026-10-07): is the new scheme's wave room real or solver pollution?
NOT a production rule change.  Same code (production e8_step.Step8, e8_paths.NEW), production norm, slope = FD (c = 1e-7);
only the solver caps differ in the 'diag' runs: outer_cap 50, inner_cap 300, FGMRES restart 30 (S0 tolerances unchanged).
Imports jax -> Slurm GPU jobs only, NEVER the login node (--remaining / --groups / --ready do not import jax).

Entries (results/partA_diag):
  D|diag|n<n>|y<y>   new scheme, diagnostic caps, 20 steps, per-step spectral projection
  D|prod|n4|y<y>     new scheme, production caps (Part A's cells re-marched with the projection; same start history)
  D|arn|n<n>         Arnoldi (k = 2, 4, 8) of h_RK3 (J - L) (FD, c = 1e-7) started from the seeded perturbation u - u_bg
Per step: converged (status ok, not capped, not stalled; = e8_worker.run_march), capped, stalled, passes, inner its per
pass, |G| history, final |G|/|G0|, min p, wave amplitude (e8_worker.wave_amp), and the projection of the scaled
perturbation (rho/rho0, m/(rho0 c0), E/(p0/(gamma-1)), mean removed) onto the seeded wavevectors (+-kw, 0, 0) vs the rest,
with the three largest non-seeded wavevectors.  Waves, states and y1 are Part A's (read-only).
"""
import argparse
import gc
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e9a_gpu as A  # noqa: E402

RES_D = os.path.join(A.E9, "results", "partA_diag")
ENT_D = os.path.join(RES_D, "entries")
LOGS_D = os.path.join(A.E9, "logs", "partA_diag")
X_STATES = (("TGVr", 128, (20, 30)), ("B2", 64, (5, 10)), ("B2", 128, (5, 10)))     # A2.5: deciding-run states / M
CELLS = {4: (0.5, 1.0, 1.5, 2.0), 16: (0.5, 1.0, 1.5, 2.0), 8: (1.0, 2.0, 3.0)}
ORDER = (4, 16, 8)
NSTEPS = 20
DIAG_CAPS = {"outer_cap": 50, "inner_cap": 300, "restart": 30}


def plan():
    out = []
    for n in ORDER:
        ents = ["D|arn|n%d" % n]
        if n == 4:
            ents += ["D|prod|n4|y%s" % A.ytag(y) for y in CELLS[4]]
        ents += ["D|diag|n%d|y%s" % (n, A.ytag(y)) for y in CELLS[n]]
        out.append(("D_n%d" % n, ents))
    xs = [("X_%s_%d" % (st, gr), ["X|%s_%d" % (st, gr)]) for st, gr, _ in X_STATES]
    return xs + out                                        # A2.5 first (cheap), then the marches


def epath(eid):
    return os.path.join(ENT_D, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def remaining():
    return sum(0 if done(e) else 1 for _, ents in plan() for e in ents)


def build_ok(n):
    return A.done("A1|build|n%d" % n) and A.load("A1|build|n%d" % n).get("status") == "ok"


def ready():
    return [g for g, ents in plan() if (g.startswith("X_") or build_ok(int(g[3:]))) and not all(done(e) for e in ents)]


def log(msg):
    os.makedirs(LOGS_D, exist_ok=True)
    with open(os.path.join(LOGS_D, "progress.log"), "a") as fh:
        fh.write("%s %s\n" % (A._now(), msg))
    print(msg, flush=True)


def write(eid, row):
    os.makedirs(ENT_D, exist_ok=True)
    rec = {"entry_id": eid, "row": A.WK._py(row), "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": A._now(),
           "arm": "DIAGNOSTIC (not a production rule change); production norm; slope = FD (c = 1e-7)"}
    p = epath(eid)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    log("recorded %s status=%s" % (eid, row.get("status")))


def background(b, g, shape):
    np = A.np
    rho0, p0 = b["rho0"], b["p0"]
    one = np.ones(shape[1:])
    return np.stack([rho0 * one, 0 * one, 0 * one, 0 * one, p0 / (g - 1.0) * one])


def project(u, b, g, kw):
    np = A.np
    x = np.asarray(u, dtype=np.float64)
    x = x - x.reshape(5, -1).mean(axis=1).reshape(5, 1, 1, 1)
    w = np.array([1 / b["rho0"], 1 / (b["rho0"] * b["c0"]), 1 / (b["rho0"] * b["c0"]), 1 / (b["rho0"] * b["c0"]),
                  (g - 1.0) / b["p0"]]).reshape(5, 1, 1, 1)
    F = np.fft.fftn(x * w, axes=(1, 2, 3)) / x[0].size
    Ek = (np.abs(F) ** 2).sum(axis=0)
    N = Ek.shape[0]
    seed = Ek[kw % N, 0, 0] + Ek[(-kw) % N, 0, 0]
    tot = float(Ek.sum())
    rest = tot - float(seed)
    Ek2 = Ek.copy()
    Ek2[kw % N, 0, 0] = 0.0
    Ek2[(-kw) % N, 0, 0] = 0.0
    idx = np.argsort(Ek2.reshape(-1))[::-1][:3]
    top = []
    for i in idx:
        kv = [int(t) for t in np.unravel_index(int(i), Ek.shape)]
        kv = [k if k <= N // 2 else k - N for k in kv]
        top.append({"k": kv, "amp": float(math.sqrt(Ek2.reshape(-1)[i])),
                    "cells_per_wavelength": N / math.sqrt(sum(k * k for k in kv)) if any(kv) else None})
    return {"a_seed": float(math.sqrt(seed)), "a_rest": float(math.sqrt(max(rest, 0.0))), "top_rest": top}


def march(cx, n, y, cfg):
    WK, S6 = A.WK, A.S6
    b = A.load("A1|build|n%d" % n)
    g, R = cx.gas
    M = y / b["y1_arnoldi"]
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    kw = int(cx.S.meta["wave_kx"])
    un1 = cx.S.u
    hist = cx.start_hist(un1, cx.march_rk3(un1, ns, dt / ns))
    e = {"entry_id": "D-run", "cfg": cfg}
    p0 = project(hist["un"], b, g, kw)
    a0 = WK.wave_amp(hist["un"], kw)
    steps, status = [], "ok"
    t0 = time.perf_counter()
    for k in range(1, NSTEPS + 1):
        u1, f1, info, nrm, st = WK.step_once(cx, e, hist, dt)
        fin = bool(S6._isfin(u1)) and info["status"] != "nonfinite"
        ph = info.get("phys_u_next") or {}
        g0 = info["G0"]
        rec = {"step": k, "finite": fin, "status": info["status"], "stop_fired": info["stop_fired"],
               "converged": bool(info["status"] == "ok" and not info.get("capped") and not info.get("stalled")),
               "capped": bool(info.get("capped")), "capped_pass_cap": info.get("capped_pass_cap"),
               "capped_inner_any": info.get("capped_inner_any"), "stalled": bool(info.get("stalled")),
               "passes": info["m_outer"], "inner_its_per_pass": [o.get("fgmres_its") for o in info["outer"]],
               "G0": g0, "G_norms": info["G_norms"],
               "G_final_over_G0": (info["G_norms"][-1] / g0) if (g0 and math.isfinite(g0)) else None,
               "S0_floor_over_G0": info.get("S0_floor_over_G0"),
               "min_p": ph.get("min_p") if isinstance(ph, dict) else None, "t_step_s": info["t_step_s"]}
        if fin:
            rec["wave_amp"] = WK.wave_amp(u1, kw)
            rec["proj"] = project(u1, b, g, kw)
        steps.append(rec)
        log("   n=%d y=%g step %d conv=%s passes=%d G/G0=%s amp=%s" % (n, y, k, rec["converged"], rec["passes"],
                                                                     rec["G_final_over_G0"], rec.get("wave_amp")))
        if not fin:
            status = "nonfinite"
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u1, "fn": f1}
        gc.collect()
    return {"status": status, "n": n, "y_target": y, "M": M, "dt": dt, "h_rk3": h, "cfg_used": cfg, "wave_kx": kw,
            "wave_amp0": a0, "proj0": p0, "steps": steps, "n_converged": sum(s["converged"] for s in steps),
            "wall_s": time.perf_counter() - t0, "t_f_ms": cx.t_f}


def run_arn(cx, n):
    np, jnp, WK, S6, C = A.np, A.jnp, A.WK, A.S6, A.C
    b = A.load("A1|build|n%d" % n)
    g, R = cx.gas
    u, ops, h = cx.S.u, cx.ops, cx.S.h_rk3
    unl2 = A.f_(A._n2(u))
    f0, g0 = S6.sync(ops._f(u)), S6.sync(ops._fG(u))
    Aop = lambda v: h * (WK.fd_prod(ops._f, u, f0, v, unl2) - WK.fd_prod(ops._fG, u, g0, v, unl2))
    d0 = jnp.asarray(np.asarray(u) - background(b, g, u.shape))
    out = {}
    z1 = complex(*b["z1_arnoldi"])
    for k in (2, 4, 8):
        H, info = C.K2.arnoldi(Aop, d0, k)
        kk = int(info["steps"])
        Hn = np.asarray(H)
        th, Y = np.linalg.eig(Hn[:kk, :kk])
        beta = abs(Hn[kk, kk - 1]) if kk < Hn.shape[0] else 0.0
        res = beta * np.abs(Y[kk - 1, :]) / np.maximum(np.linalg.norm(Y, axis=0), 1e-300)
        i = int(np.argmin(np.abs(th - z1)))
        out[str(k)] = {"steps": kk, "ritz": [[float(z.real), float(z.imag)] for z in th],
                       "ritz_residual": [float(r) for r in res], "seeded": [float(th[i].real), float(abs(th[i].imag))],
                       "seeded_residual": float(res[i]), "beta": float(beta)}
    return {"status": "ok", "n": n, "h_rk3": h, "start": "u - u_bg (the seeded perturbation)", "arnoldi": out,
            "z1_build_2vec": b["z1_arnoldi"]}


def arn_from(cx, Aop, v0, k=40):
    """40-vector Arnoldi from v0 (as e9a_gpu.arnoldi_route, explicit start vector): largest |lambda|, |Re|, |Im| with
    Ritz residuals and the cell region of each Ritz vector."""
    np = A.np
    u = cx.S.u
    H, info, V = A.C.K2.arnoldi(Aop, v0, k, return_basis=True)
    kk = int(info["steps"])
    Hn = np.asarray(H)
    th, Y = np.linalg.eig(Hn[:kk, :kk])
    beta = abs(Hn[kk, kk - 1]) if kk < Hn.shape[0] else 0.0
    res = beta * np.abs(Y[kk - 1, :]) / np.maximum(np.linalg.norm(Y, axis=0), 1e-300)
    out = {"steps": kk, "orth_loss": info.get("orth_loss"), "ritz": [[float(z.real), float(z.imag)] for z in th],
           "ritz_residual": [float(r) for r in res]}
    for nm, i in (("max_abs", int(np.argmax(np.abs(th)))), ("max_re", int(np.argmax(np.abs(th.real)))),
                  ("max_im", int(np.argmax(np.abs(th.imag))))):
        d = {"lambda": [float(th[i].real), float(th[i].imag)], "abs": float(abs(th[i])), "residual": float(res[i]),
             "rel_residual": float(res[i] / max(abs(th[i]), 1e-300))}
        try:
            d["region"] = A.region(V, kk, Y[:, i], u, cx)
        except Exception as ex:
            d["region"] = {"error": A.E.short_error(ex)}
        out[nm] = d
    del V
    gc.collect()
    return out


def run_X(cx, Ms):
    """A2.5: Arnoldi on h_RK3 (J - L) from (a) a random start (seed 9001) and (b) checkerboard + noise; acoustic CFL of
    h_RK3 per direction and diagonal; y_max = M max|Im| at the deciding-run multiples."""
    np, jnp, WK, S6 = A.np, A.jnp, A.WK, A.S6
    u, ops, h = cx.S.u, cx.ops, cx.S.h_rk3
    g, R = cx.gas
    unl2 = A.f_(A._n2(u))
    f0, g0 = S6.sync(ops._f(u)), S6.sync(ops._fG(u))
    Aop = lambda v: h * (WK.fd_prod(ops._f, u, f0, v, unl2) - WK.fd_prod(ops._fG, u, g0, v, unl2))
    N = u.shape[1]
    ii = np.indices((N, N, N)).sum(axis=0)
    cb = np.where(ii % 2 == 0, 1.0, -1.0)
    sc = np.asarray(jnp.max(jnp.abs(u.reshape(5, -1)), axis=1))
    sc = np.where(sc == 0, 1.0, sc)
    v_cb = np.stack([cb * s for s in sc]) * (1.0 / math.sqrt(5.0 * N ** 3))
    rnd = np.asarray(A.E.random_unit(u.shape, 9002))
    v_cb = v_cb / np.linalg.norm(v_cb) + 1e-2 * rnd / np.linalg.norm(rnd)
    starts = {"random_seed9001": A.E.random_unit(u.shape, 9001), "checkerboard_plus_1e-2_noise_seed9002":
              jnp.asarray(v_cb / np.linalg.norm(v_cb))}
    arn = {nm: arn_from(cx, Aop, v0) for nm, v0 in starts.items()}
    rho, vel, p, T = A._prims_j(u, g, R)
    c = jnp.sqrt(g * p / rho)
    dxs = [A.WK._centers(cx.S.case, ax, N)[1] for ax in ("x", "y", "z")]
    per_dir = [A.f_(jnp.max(jnp.abs(vel[d]) + c)) * h / dxs[d] for d in range(3)]
    diag = A.f_(jnp.max(sum((jnp.abs(vel[d]) + c) / dxs[d] for d in range(3)))) * h
    mim = max(abs(a["max_im"]["lambda"][1]) for a in arn.values())
    ymax = {str(M): M * mim for M in Ms}
    return {"status": "ok", "state": cx.state, "grid": cx.grid, "h_rk3": h, "arnoldi": arn,
            "acoustic_CFL_per_direction": per_dir, "acoustic_CFL_diagonal_sum": diag, "dx": dxs,
            "max_abs_im_over_starts": mim, "y_max_at_M": ymax, "two_sqrt2": 2 * math.sqrt(2),
            "exceeds_2sqrt2": {k: v > 2 * math.sqrt(2) for k, v in ymax.items()}, "t_f_ms": cx.t_f}


def run_group(g):
    ents = dict(plan())[g]
    if g.startswith("X_"):
        return run_group_X(g, ents)
    n = int(g[3:])
    if all(done(e) for e in ents) or not build_ok(n):
        return
    guard = float(os.environ.get("E9AD_GUARD_S", "19800"))
    tj = float(os.environ.get("E9AD_JOB_T0", time.time()))
    A._jax_imports()
    P = A.P
    for k, v in (("RESULTS_DIR", RES_D), ("ENTRIES_DIR", os.path.join(RES_D, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(RES_D, "histories")), ("STEPS_DIR", os.path.join(RES_D, "steps")),
                 ("ATTEMPTS_DIR", os.path.join(RES_D, "attempts")), ("CLAIMS_DIR", os.path.join(RES_D, "claims")),
                 ("LOGS_DIR", LOGS_D), ("PROGRESS_LOG", os.path.join(LOGS_D, "e8_redirect.log")),
                 ("STOP_FILE", os.path.join(RES_D, "STOP"))):
        setattr(P, k, v)
    A.E.assert_l40s()
    try:
        cx = A.make_ctx("WAVEn%d" % n, A.GRID)
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        for e in ents:
            if not done(e):
                write(e, {"status": "error:context:%s" % type(ex).__name__, "error": A.E.short_error(ex),
                          "traceback": tb[-3000:]})
        return
    for e in ents:
        if done(e):
            continue
        if time.time() - tj > guard:
            log("guard reached before %s: leaving it to the successor job" % e)
            return
        log("start %s" % e)
        p = e.split("|")
        if p[1] == "arn":
            row = A.guarded(run_arn, cx, n)
        else:
            y = float(p[3][1:].replace("p", "."))
            cfg = P.cfg(P.NEW) if p[1] == "prod" else P.cfg(P.NEW, **DIAG_CAPS)
            row = A.guarded(march, cx, n, y, cfg)
            row["caps"] = "production (10 passes / 100 inner, restart 10)" if p[1] == "prod" else \
                "DIAGNOSTIC (50 passes / 300 inner, restart 30)"
        row.setdefault("unit", cx.unit)
        write(e, row)
        gc.collect()


def run_group_X(g, ents):
    if all(done(e) for e in ents):
        return
    st, gr = g[2:].rsplit("_", 1)
    Ms = dict(("%s_%d" % (s, q), m) for s, q, m in X_STATES)["%s_%s" % (st, gr)]
    A._jax_imports()
    P = A.P
    for k, v in (("RESULTS_DIR", RES_D), ("STEPS_DIR", os.path.join(RES_D, "steps")), ("LOGS_DIR", LOGS_D),
                 ("PROGRESS_LOG", os.path.join(LOGS_D, "e8_redirect.log")), ("STOP_FILE", os.path.join(RES_D, "STOP"))):
        setattr(P, k, v)
    A.E.assert_l40s()
    try:
        cx = A.make_ctx(st, int(gr))
        row = A.guarded(run_X, cx, Ms)
        row.setdefault("unit", cx.unit)
    except Exception as ex:
        row = {"status": "error:context:%s" % type(ex).__name__, "error": A.E.short_error(ex),
               "traceback": traceback.format_exc()[-3000:]}
    write(ents[0], row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group")
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--groups", action="store_true")
    ap.add_argument("--ready", action="store_true")
    a = ap.parse_args()
    if a.remaining:
        print(remaining())
    elif a.groups:
        print(" ".join(g for g, _ in plan()))
    elif a.ready:
        print(" ".join(ready()))
    else:
        run_group(a.group)


if __name__ == "__main__":
    main()
