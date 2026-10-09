set -e; mkdir -p /orcd/pool/005/sanaamz/E9/partA_diag/entries; mkdir -p ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/code/partA ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/logs/partA_diag/slurm; [ -e ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results/partA_diag ] || ln -s /orcd/pool/005/sanaamz/E9/partA_diag ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results/partA_diag; [ -L ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results/partA_diag ] || { echo results-not-a-symlink >&2; exit 4; }; cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L
mkdir -p code/partA; cat > code/partA/e9aD_gpu.py.deploytmp <<'__EOF_E9AD__'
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
__EOF_E9AD__
mv -f code/partA/e9aD_gpu.py.deploytmp code/partA/e9aD_gpu.py
mkdir -p code/partA; cat > code/partA/e9aD_tables.py.deploytmp <<'__EOF_E9AD__'
"""E9 Part A2 (DIAGNOSTIC arm) + A2.5 tables.  Pure python + numpy (no jax).
    python e9aD_tables.py [partA_entries] [partA_diag_entries] [out.md]
Converged step = status ok, not capped, not stalled (e8_worker.run_march definition).  Amplitude ratio of step k =
a_k / a_{k-1} (e8_worker.wave_amp), averaged over CONVERGED steps only.  Scalar rho = max |root| of the new scheme's
scalar model e8_formulas.scalar_roots(z_L = 0, z_N = z) (read-only import).  Slope = FD (c = 1e-7) everywhere.
"""
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.dirname(os.path.dirname(HERE))
EXPS = os.path.dirname(E9)
sys.path.insert(0, HERE)
from e9a_gpu import ytag  # noqa: E402
from e9aD_gpu import CELLS, ORDER, X_STATES  # noqa: E402

ENT_A = sys.argv[1] if len(sys.argv) > 1 else os.path.join(E9, "results", "partA", "entries")
ENT_D = sys.argv[2] if len(sys.argv) > 2 else os.path.join(E9, "results", "partA_diag", "entries")
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(E9, "results", "partA_diag", "tables_diag.md")
sys.path.insert(0, os.path.join(EXPS, "E8_implicit_slope_first_march", "code"))
try:
    import e8_formulas as FM

    def rho(z):
        return float(max(abs(r) for r in FM.scalar_roots(0.0, z)))
except Exception as ex:                                     # noqa: BLE001
    print("scalar model unavailable: %s" % ex)

    def rho(z):
        return float("nan")


def ld(d, eid):
    p = os.path.join(d, eid.replace("|", "__") + ".json")
    return json.load(open(p))["row"] if os.path.exists(p) else None


def conv_stats(row):
    if row is None:
        return None
    if "steps" not in row:
        return {"status": row.get("status")}
    a_prev = row.get("wave_amp0")
    rat, gf = [], []
    for s in row["steps"]:
        a = s.get("wave_amp")
        if s.get("converged") and a is not None and a_prev:
            rat.append(a / a_prev)
        if s.get("G_final_over_G0") is not None:
            gf.append(s["G_final_over_G0"])
        if a is not None:
            a_prev = a
    return {"n_conv": sum(1 for s in row["steps"] if s.get("converged")), "done": len(row["steps"]),
            "ratio": (statistics.mean(rat), min(rat), max(rat)) if rat else None,
            "gf_med": statistics.median(gf) if gf else None, "gf_max": max(gf) if gf else None,
            "status": row.get("status")}


def fmt(s):
    if s is None:
        return "missing", "-", "-"
    if "n_conv" not in s:
        return str(s.get("status")), "-", "-"
    r = "%.4f [%.4f, %.4f]" % s["ratio"] if s["ratio"] else "none converged"
    c = "%d/%d%s" % (s["n_conv"], 20, "" if s["done"] == 20 else " (%d done, %s)" % (s["done"], s["status"]))
    g = "%.1e / %.1e" % (s["gf_med"], s["gf_max"]) if s["gf_med"] is not None else "-"
    return r, c, g


L = ["# E9 Part A2: DIAGNOSTIC arm (not a production rule change) and A2.5", "",
     "Slope = FD (c = 1e-7); production norm; new scheme = E8 production configuration.  Diagnostic caps: 50 passes / "
     "300 inner iterations, FGMRES restart 30, S0 tolerances unchanged.  Production caps: 10 / 100, restart 10.", "",
     "## 1. Amplitude ratio over converged steps only: production caps vs diagnostic caps", "",
     "| n | y | M | production: ratio (converged steps) | production: converged | production: final abs(G)/abs(G0) "
     "median / max | diagnostic: ratio (converged steps) | diagnostic: converged | diagnostic: final abs(G)/abs(G0) "
     "median / max | RK3 reference ratio (mean) |", "|---|---|---|---|---|---|---|---|---|---|"]
for n in ORDER:
    for y in CELLS[n]:
        pa = ld(ENT_A, "A1|n%d|y%s" % (n, ytag(y)))
        di = ld(ENT_D, "D|diag|n%d|y%s" % (n, ytag(y)))
        rr = [s["amp_ratio_ref"] for s in (pa or {}).get("per_step", []) if s.get("amp_ratio_ref") is not None]
        M = (pa or di or {}).get("M")
        L.append("| %d | %g | %s | %s | %s | %s | %s | %s | %s | %s |" % ((n, y, "%.3f" % M if M else "-") + fmt(conv_stats(pa))
                                                                      + fmt(conv_stats(di)) + (
            "%.4f" % statistics.mean(rr) if rr else "-",)))
L.append("")
L.append("4-cell wave, production caps re-marched in this job with the projection (same start history; check against "
         "Part A):\n")
L.append("| y | ratio (converged steps) | converged | final abs(G)/abs(G0) median / max |")
L.append("|---|---|---|---|")
for y in CELLS[4]:
    L.append("| %g | %s | %s | %s |" % ((y,) + fmt(conv_stats(ld(ENT_D, "D|prod|n4|y%s" % ytag(y))))))
L.append("")

# ------------------------------------------------------------------------------------------------ 2
L += ["## 2. Scalar prediction from the actual operator eigenvalue of the seeded mode", "",
      "z = M * z1, z1 = Ritz value of h_RK3 (J - L) closest to the seeded mode (Arnoldi from the seeded perturbation, "
      "real part included); rho = new scheme's scalar rho at z (z_L = 0).", "",
      "| n | k (Arnoldi vectors) | z1 (Re, Im) | Ritz residual |", "|---|---|---|---|"]
z1s = {}
for n in ORDER:
    r = ld(ENT_D, "D|arn|n%d" % n)
    b = ld(ENT_A, "A1|build|n%d" % n)
    if b:
        z1s[n] = {"2 (Part A build)": complex(*b["z1_arnoldi"])}
        L.append("| %d | 2 (Part A build) | (%.5f, %.5f) | %.1e |" % (n, b["z1_arnoldi"][0], b["z1_arnoldi"][1],
                                                                    b["arnoldi_residual"]))
    if r and "arnoldi" in r:
        for k, d in r["arnoldi"].items():
            z1s.setdefault(n, {})[k] = complex(*d["seeded"])
            L.append("| %d | %s | (%.5f, %.5f) | %.1e |" % (n, k, d["seeded"][0], d["seeded"][1], d["seeded_residual"]))
L.append("")
L.append("| n | y | M | rho at z = i M y1_lin (formula) | rho at z = M z1 (2 vec) | rho at z = M z1 (8 vec) | measured, "
         "diagnostic, converged steps | measured, production, converged steps | RK3 reference |")
L.append("|---|---|---|---|---|---|---|---|---|")
for n in ORDER:
    b = ld(ENT_A, "A1|build|n%d" % n)
    for y in CELLS[n]:
        pa = ld(ENT_A, "A1|n%d|y%s" % (n, ytag(y)))
        if not b or not pa:
            continue
        M = pa["M"]
        zs = z1s.get(n, {})
        r8 = rho(M * zs["8"]) if "8" in zs else float("nan")
        rr = [s["amp_ratio_ref"] for s in pa.get("per_step", []) if s.get("amp_ratio_ref") is not None]
        sd, sp = conv_stats(ld(ENT_D, "D|diag|n%d|y%s" % (n, ytag(y)))), conv_stats(pa)
        L.append("| %d | %g | %.3f | %.4f | %.4f | %.4f | %s | %s | %s |" % (
            n, y, M, rho(1j * M * b["y1_lin"]), rho(M * complex(*b["z1_arnoldi"])), r8,
            fmt(sd)[0], fmt(sp)[0], "%.4f" % statistics.mean(rr) if rr else "-"))
L.append("")

# ------------------------------------------------------------------------------------------------ 3
L += ["## 3. Where the growth lives: projection on the seeded wavevector (+-kx, 0, 0) vs the rest", "",
      "Scaled perturbation (rho/rho0, m/(rho0 c0), E/(p0/(gamma-1)), mean removed), Fourier energy.  a_seed, a_rest = "
      "root energies; ratios per step.", ""]
for tag, eid in (("production caps", "D|prod|n4|y2"), ("diagnostic caps", "D|diag|n4|y2"),
                 ("production caps", "D|prod|n4|y1p5"), ("diagnostic caps", "D|diag|n4|y1p5")):
    r = ld(ENT_D, eid)
    L.append("### 4-cell wave, y = %s, %s\n" % (eid.split("|y")[1].replace("p", "."), tag))
    if not r or "steps" not in r:
        L.append("%s\n" % ("missing" if r is None else r.get("status")))
        continue
    L.append("| step | converged | passes | final abs(G)/abs(G0) | a_seed | a_seed ratio | a_rest | a_rest ratio | "
             "a_rest / a_seed | largest non-seeded wavevector (cells/wavelength, amp) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    pv = r["proj0"]
    L.append("| 0 | - | - | - | %.3e | - | %.3e | - | %.3e | %s |" % (pv["a_seed"], pv["a_rest"], pv["a_rest"] / pv["a_seed"],
                                                                     pv["top_rest"][0]["k"]))
    for s in r["steps"]:
        pj = s.get("proj")
        if not pj:
            L.append("| %d | %s | %d | %s | non-finite | | | | | |" % (s["step"], s["converged"], s["passes"],
                                                                       s["G_final_over_G0"]))
            break
        t = pj["top_rest"][0]
        L.append("| %d | %s | %d | %s | %.3e | %.3f | %.3e | %.3f | %.3e | %s (%s, %.2e) |" % (
            s["step"], "yes" if s["converged"] else ("capped" if s["capped"] else ("stalled" if s["stalled"] else "no")),
            s["passes"], "%.1e" % s["G_final_over_G0"] if s["G_final_over_G0"] is not None else "-", pj["a_seed"],
            pj["a_seed"] / pv["a_seed"], pj["a_rest"], pj["a_rest"] / max(pv["a_rest"], 1e-300),
            pj["a_rest"] / max(pj["a_seed"], 1e-300), t["k"], "%.2f" % t["cells_per_wavelength"]
            if t["cells_per_wavelength"] else "-", t["amp"]))
        pv = pj
    L.append("")

# ------------------------------------------------------------------------------------------------ 4
L += ["## 4. Cap check: M_cap = 2 sqrt2 / max|Im| (pure imaginary) and Re a(M z_d) = 0 (real part included)", "",
      "a(z) = 1 - (29/48) z + z^2/8 (inner operator of the new scheme's scalar model at z_L = 0); z_d = largest-abs(Im) "
      "Ritz value of h_RK3 (J - L) on the wave state (Part A acoustic-extremes entry, 40 vectors, random start).", "",
      "| n | z_d (Re, Im) | Ritz rel. residual | M where Re a = 0, pure imaginary | M where Re a = 0, real part included "
      "| measured: first M with > 50 inner its | measured: first M with > 50 inner its on >= half the steps |",
      "|---|---|---|---|---|---|---|"]
for n in (16, 8, 4):
    r = ld(ENT_A, "A3|WAVEn%d_64" % n)
    if not r or "routes" not in r:
        continue
    d = r["routes"]["FD"]["max_im"]
    x, yv = d["lambda"][0], abs(d["lambda"][1])
    m_im = 2 * math.sqrt(2) / yv
    qa, qb, qc = (x * x - yv * yv) / 8.0, -(29.0 / 48.0) * x, 1.0      # Re a(M z) = qa M^2 + qb M + qc
    disc = qb * qb - 4 * qa * qc
    roots = sorted(m for m in ((-qb + s * math.sqrt(disc)) / (2 * qa) for s in (1, -1)) if m > 0) if disc >= 0 and qa != 0 else []
    first, half = None, None
    for y in sorted(set([0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])):
        pa = ld(ENT_A, "A1|n%d|y%s" % (n, ytag(y)))
        if not pa or "per_step" not in pa:
            continue
        k = sum(1 for p in pa["per_step"] if p["over50"])
        if k and first is None:
            first = pa["M"]
        if k >= 0.5 * len(pa["per_step"]) and half is None:
            half = pa["M"]
    L.append("| %d | (%.3f, %.3f) | %.2f | %.3f | %s | %s | %s |" % (n, x, yv, d["rel_residual"], m_im,
                                                                 "%.3f" % roots[0] if roots else "none",
                                                                 "%.3f" % first if first else "-",
                                                                 "%.3f" % half if half else "-"))
L.append("")

# ------------------------------------------------------------------------------------------------ A2.5
L += ["## A2.5. Deciding-run states: Arnoldi from a random and a checkerboard start; acoustic CFL of h_RK3", "",
      "| state | start | largest abs(Im) (Re, Im) | rel. res. | largest abs(Re) (Re, Im) | rel. res. | largest abs(lambda) | "
      "rel. res. |", "|---|---|---|---|---|---|---|---|"]
for st, gr, Ms in X_STATES:
    r = ld(ENT_D, "X|%s_%d" % (st, gr))
    if not r or "arnoldi" not in r:
        L.append("| %s_%d | %s | | | | | | |" % (st, gr, "missing" if r is None else r.get("status")))
        continue
    for nm, a in r["arnoldi"].items():
        L.append("| %s_%d | %s | (%.4g, %.4g) | %.2e | (%.4g, %.4g) | %.2e | %.4g | %.2e |" % (
            st, gr, nm, a["max_im"]["lambda"][0], a["max_im"]["lambda"][1], a["max_im"]["rel_residual"],
            a["max_re"]["lambda"][0], a["max_re"]["lambda"][1], a["max_re"]["rel_residual"], a["max_abs"]["abs"],
            a["max_abs"]["rel_residual"]))
L.append("")
L.append("| state | h_RK3 | acoustic CFL per direction (x, y, z) | diagonal (sum over directions) | max abs(Im) over "
         "starts (incl. Part A) | y_max = M max abs(Im) | > 2 sqrt2 = 2.828? |")
L.append("|---|---|---|---|---|---|---|")
for st, gr, Ms in X_STATES:
    r = ld(ENT_D, "X|%s_%d" % (st, gr))
    if not r or "arnoldi" not in r:
        continue
    a3 = ld(ENT_A, "A3|%s_%d" % (st, gr))
    mim = r["max_abs_im_over_starts"]
    if a3 and "routes" in a3:
        mim = max([mim] + [abs(v["max_im"]["lambda"][1]) for v in a3["routes"].values()])
    L.append("| %s_%d | %.4g | %s | %.3f | %.4g | %s | %s |" % (
        st, gr, r["h_rk3"], ", ".join("%.3f" % c for c in r["acoustic_CFL_per_direction"]), r["acoustic_CFL_diagonal_sum"],
        mim, ", ".join("M=%d: %.3f" % (M, M * mim) for M in Ms),
        ", ".join("M=%d: %s" % (M, "yes" if M * mim > 2 * math.sqrt(2) else "no") for M in Ms)))
L.append("")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT + ".tmp", "w", newline="\n") as fh:
    fh.write("\n".join(L) + "\n")
os.replace(OUT + ".tmp", OUT)
print("wrote %s" % OUT)
__EOF_E9AD__
mv -f code/partA/e9aD_tables.py.deploytmp code/partA/e9aD_tables.py
mkdir -p code/partA; cat > code/partA/e9aD_chain.slurm.deploytmp <<'__EOF_E9AD__'
#!/bin/bash
#SBATCH -J e9aD_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/logs/partA_diag/slurm/%x.%j.log
# E9 Part A, Part A2 DIAGNOSTIC arm + A2.5 (copy of e9aO_chain.slurm, names changed).  Submit FROM code/partA:
#   sbatch e9aD_chain.slurm
# Needs Part A's wave states (built by the Part A chain's first group).  If entries remain at start, queues ONE successor
# (afterany; delayed 20 min when no wave state is built yet); generations capped at 15.  Stop: touch
# ../../results/partA_diag/STOP.  Never touches the Part A chain, E8 / E8b / E10 files or jobs, or PAUSE_J10.
set -u
export E9AD_JOB_T0=$(date +%s)
export E9AD_GEN=${E9AD_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E9=$D/experiments/E9_sound_in_L
cd $E9/code/partA
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e9aD_chain}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  name ${NAME}  generation ${E9AD_GEN}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance: sha256 of the E9 Part A payload and the read-only E8 / E6b imports"
sha256sum *.py *.slurm *.sh PROVENANCE*.txt 2>/dev/null
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
sha256sum $D/experiments/E6b_stabilised_step/code/e6b_cpu.py 2>/dev/null
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
STOP=$E9/results/partA_diag/STOP
N=$($PY e9aD_gpu.py --remaining)
R=$($PY e9aD_gpu.py --ready)
echo "== unfinished entries: $N   ready groups: ${R:-none}"
if [ ! -e "$STOP" ] && [ "${N:-0}" -gt 0 ] && [ "$E9AD_GEN" -lt 15 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    if [ -n "$R" ]; then BEGIN=""; else BEGIN="--begin=now+20minutes"; fi
    j=$(sbatch --parsable -J $NAME $BEGIN --export=ALL,E9AD_GEN=$((E9AD_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e9aD_chain.slurm) \
      && echo "== successor submitted: $j $BEGIN" && echo "$j gen $((E9AD_GEN+1)) $BEGIN $(date)" >> $E9/results/partA_diag/CHAIN_JOBS
  fi
fi
for g in $R; do
  [ -e "$STOP" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E9AD_JOB_T0 ))
  if [ $el -gt ${E9AD_GUARD_S:-19800} ]; then echo "== guard reached before group $g"; break; fi
  echo "== group $g  $(date)"
  $PY e9aD_gpu.py --group $g
  echo "== group $g exit $?  $(date)"
done
$PY e9aD_tables.py || true
N=$($PY e9aD_gpu.py --remaining)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j && echo "== cancelled queued successor $j"; done
  date > $E9/results/partA_diag/ALL_DONE
fi
exit 0
__EOF_E9AD__
mv -f code/partA/e9aD_chain.slurm.deploytmp code/partA/e9aD_chain.slurm
mkdir -p code/partA; cat > code/partA/deploy_e9aD.sh.deploytmp <<'__EOF_E9AD__'
#!/bin/bash
# Deploy E9 Part A Part A2 diagnostic files (copy of deploy_e9aD.sh, names changed to partA_diag) laptop ->
# ORCD by sha256-checked transfer (LF only).  Usage:  bash deploy_e9aD.sh
# Refuses files with CR bytes or control characters.  Sends heredocs through the WSL socket (orcdw), compares remote
# vs local sha256 of every sent file, exits 1 on mismatch.  Writes each file to a temp name and mv's it into place.
# Never touches anything outside ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/
# {code/partA (diagnostic files only), logs/partA_diag, results/partA_diag} and the pool folder /orcd/pool/005/sanaamz/E9/partA_diag.
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "$L/../.." && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L'
cd "$E"
FILES=(code/partA/e9aD_gpu.py code/partA/e9aD_tables.py code/partA/e9aD_chain.slurm code/partA/deploy_e9aD.sh code/partA/PROVENANCE_D.txt)
P="$L/.deploy_payload_D.sh"
MARK='__EOF_E9AD__'
{
  echo "set -e; mkdir -p /orcd/pool/005/sanaamz/E9/partA_diag/entries; mkdir -p $R/code/partA $R/results $R/logs/partA_diag/slurm; [ -e $R/results/partA_diag ] || ln -s /orcd/pool/005/sanaamz/E9/partA_diag $R/results/partA_diag; [ -L $R/results/partA_diag ] || { echo results-not-a-symlink >&2; exit 4; }; cd $R"
  for f in "${FILES[@]}"; do
    if grep -U -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi
    if LC_ALL=C grep -U -q -P '[\x00-\x08\x0b-\x1f]' "$f"; then echo "control characters in $f" >&2; exit 3; fi
    [ -n "$(tail -c1 "$f")" ] && { echo "no trailing LF in $f" >&2; exit 3; }
    printf 'mkdir -p %s; cat > %s.deploytmp <<%s\n' "$(dirname "$f")" "$f" "'$MARK'"
    cat "$f"
    printf '%s\nmv -f %s.deploytmp %s\n' "$MARK" "$f" "$f"
  done
  echo "chmod +x code/partA/*.sh code/partA/*.slurm 2>/dev/null || true"
  echo "sha256sum ${FILES[*]}"
} > "$P"
LOCAL=$(sha256sum "${FILES[@]}" | sed 's# [*]#  #' | sort)
WP=$(to_wsl_path "$P")
REMOTE=$(wsl.exe -e bash -c "ssh orcdw bash -s < '$WP'" | tr -d '\r' | sort)
if [ "$LOCAL" == "$REMOTE" ]; then
  echo "DEPLOY OK: $(echo "$LOCAL" | wc -l) files, sha256 equal both sides"
else
  echo "DEPLOY SHA MISMATCH"; echo "--- local"; echo "$LOCAL"; echo "--- remote"; echo "$REMOTE"; exit 1
fi
__EOF_E9AD__
mv -f code/partA/deploy_e9aD.sh.deploytmp code/partA/deploy_e9aD.sh
mkdir -p code/partA; cat > code/partA/PROVENANCE_D.txt.deploytmp <<'__EOF_E9AD__'
E9 Part A2 DIAGNOSTIC arm + A2.5 provenance (2026-10-07; UNCOMMITTED).  LOCAL_GIT_HEAD 8e1cbba97d588e8ec5a6155ffd5a1108a662b62b
Diagnostic only, not a production rule change: e8_paths.cfg(NEW, outer_cap=50, inner_cap=300, restart=30); production norm; slope = FD (c = 1e-7). A2.5: Arnoldi from random (seed 9001) and checkerboard+noise starts, acoustic CFL of h_RK3.
Deployed payload (laptop sha256, LF only; this file excluded):
ed6dc796b6f56dcd60ed9f7edf2d6849793e59b1671865a4394199828828b404 e9aD_gpu.py
bbbf1424fcf756633a79b7efc6a5538c5ebcfd763764ac177a9641cd751c98ad e9aD_tables.py
c9455f01b0e90f81bdf0cba8a31d372528f922df3729016986a8032bf31b4164 e9aD_chain.slurm
7c559dbce66c53cfeb0fa3d3243c15d4783860ac92b542d8ecb43aa954453256 deploy_e9aD.sh
Imported from the Part A payload (deployed earlier, unchanged):
4781f6dda05cce37e0da762c1722e7f1be4042acbfbe88e25e5d2c8e1f22bd01 e9a_gpu.py
Read-only E8 imports (laptop sha256 at deploy time):
12055aac1f0c1ab643dd7360765a1641bd5278a88f0468ce91a78fee508e242f e6_core.py
a9f20ad93ca3050c276af2c66fbc7df62546a661a91322c18e1ba0c9391cbfc9 e6_m7.py
386346e5b4d75b04d7e137549cbf0ccb5b933ac29c834c0aeea8c123b572950d e6_state.py
da5c2d393389a9f38f6076c5119a022a923068b8aa06e53ef2e354925fcc87c6 e6_weights.py
48ba6aa15708502e32e4094e665648f1397ad9252a750378c13382ecd1997c3b e8_compare.py
a784a1cb7f92f8ad250fd7e681ed79f46988b2748cfd080778c4e8769932fe76 e8_driver.py
5e4517fb92055df6cca07269e3a04c7973fd592760882f3bc41efa2abc760da2 e8_formulas.py
23913cdb043ed8264db20ac71d0fc351f76c33ce815b555375b6b1110c16cdae e8_gate.py
02ce026a41c41edce62dbc38c4913865f2981603f390aed436ba0aaf5ff7dd58 e8_localcheck.py
5e6e4110fa3c0d96fde27e3700ce1aea4255c7c06eed2e3b7b09b175fd04e50a e8_paths.py
1e4e55a3c3c829dbaaaabcbf5faf826a8a9775469380444e97329fc9a25d38fe e8_report.py
b6956562a9290e8c68579297f98f9eb7cbdd1d420eb02d1502e13d564d807329 e8_scheme.py
96b83e2bc411fc82c7c15d51caf7b32231f596fd1685fcc251117a0aba1b25b6 e8_step.py
f5d7a35c5bf7520f8740271c1970496612f3fdf01f542010bb6ffff7a0e4b3fa e8_weights.py
ed5fddc5c077ee64ba91e8ab0a3a63b43c3ccdf23a82a1d8717f2a88ff07c477 e8_worker.py
631524c3a7179194a2cfe7242e4c47baab632e0d1d08d300cd95ef81d0d32734 e6_weights.json
90f79a75c97a45e982d2e022afc98ff686b7426c084fed05d081db2f61be78dc e7b_joint_weights.json
__EOF_E9AD__
mv -f code/partA/PROVENANCE_D.txt.deploytmp code/partA/PROVENANCE_D.txt
chmod +x code/partA/*.sh code/partA/*.slurm 2>/dev/null || true
sha256sum code/partA/e9aD_gpu.py code/partA/e9aD_tables.py code/partA/e9aD_chain.slurm code/partA/deploy_e9aD.sh code/partA/PROVENANCE_D.txt
