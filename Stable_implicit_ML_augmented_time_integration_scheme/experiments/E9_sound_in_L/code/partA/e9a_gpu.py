"""E9 Part A GPU job (spec/SPEC.md, Part A: measure the present scheme's sound cap; NO scheme change).
Imports jax -> Slurm GPU jobs only, NEVER the login node (--remaining / --groups do not import jax).
    python e9a_gpu.py --group <G>        run every unrecorded entry of group G (one Ctx per state)
    python e9a_gpu.py --remaining        number of unrecorded entries
    python e9a_gpu.py --groups           group names in run order

Slope = FD (c = 1e-7): the production e8_step.Step8 is used UNCHANGED (e8_step.py:186-188).
E8 code is imported READ-ONLY from ../../../E8_implicit_slope_first_march/code.  E8's module-level output paths are
redirected IN MEMORY to E9 Part A (nothing is ever written into E8's folders); E8's own entries/states are only read.

A1  sound waves, n = 16, 8, 4 cells per wavelength (E8's synthetic-wave builder, e8_worker.build_one 'WAVE' branch,
    copied with kw = grid // n instead of grid // 16).  y1 measured by E8's 2-vector Arnoldi on h_RK3 (J - L) from the
    wave perturbation, and y1_lin = (2 sin3t - 18 sin2t + 90 sint)/60 * CFL_ac,RK3 (t = 2 pi / n).  M = y / y1_arnoldi.
    20 steps each, the present scheme = e8_paths.NEW (S0 stop, exact-L predictor, heat-only preconditioner, caps 10/100),
    marched by e8_worker.run_march (per-step log: inner its per pass, passes, capped, wave amplitude, min p, |G| history).
A2  Taylor-Green 64^3, M = 2, 3, 4, 6, 10 steps each, same scheme and march driver.
A3  40-vector Arnoldi on h_RK3 (J - L) (FD products, c = 1e-7; AD route added for Taylor-Green) at the stored states,
    start vector E.random_unit(seed 7001) = the E8 gate's, with the Ritz basis kept so the extreme modes can be located:
    largest |lambda|, largest |Re|, largest |Im|, each with its Ritz residual and the cell region of its Ritz vector.
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))                 # E9_sound_in_L/code/partA
E9 = os.path.dirname(os.path.dirname(HERE))
EXPS = os.path.dirname(E9)
E8_CODE = os.path.join(EXPS, "E8_implicit_slope_first_march", "code")
E8_ENT = os.path.join(EXPS, "E8_implicit_slope_first_march", "results", "entries")
RES = os.path.join(E9, "results", "partA")
ENT = os.path.join(RES, "entries")
STATES = os.path.join(RES, "states")
LOGS = os.path.join(E9, "logs", "partA")

NS = (16, 8, 4)
Y_SPEC = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
Y_EXTRA = (0.05, 0.1, 0.2, 0.3)          # deviation: E8's 16-cell wave already capped at y = 0.35 (M = 1)
A1_STEPS = 20
A2_M = (2, 3, 4, 6)
A2_STEPS = 10
A3_STATES = (("TGVr", 64), ("TGVr", 128), ("B2", 64), ("B2", 128), ("Q1a", 64), ("Q1a", 128), ("H1", 128),
             ("COND", 64), ("WAVEn16", 64), ("WAVEn8", 64), ("WAVEn4", 64))
GRID = 64
AMP = 1e-4


def ytag(y):
    return ("%g" % y).replace(".", "p")


def plan():
    g = [("A1_build", ["A1|build|n%d" % n for n in NS])]
    for n in NS:
        g.append(("A1_n%d" % n, ["A1|n%d|y%s" % (n, ytag(y)) for y in sorted(Y_EXTRA + Y_SPEC)]))
    g.append(("A2", ["A2|TGVr_64|M%d" % m for m in A2_M]))
    for st, gr in A3_STATES:
        g.append(("A3_%s_%d" % (st, gr), ["A3|%s_%d" % (st, gr)]))
    return g


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def load(eid):
    return json.load(open(epath(eid)))["row"]


def remaining():
    return sum(0 if done(e) else 1 for _, ents in plan() for e in ents)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress.log"), "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))
    print(msg, flush=True)


def y1_lin_of(n, cfl):
    t = 2.0 * math.pi / n
    return (2.0 * math.sin(3 * t) - 18.0 * math.sin(2 * t) + 90.0 * math.sin(t)) / 60.0 * cfl


# ================================================================================================ jax part
def _jax_imports():
    global np, P, C, ST, S6, S8, WK, E, jax, jnp, f_, _n2, E8_STATES_ORIG
    sys.path.insert(0, E8_CODE)
    import numpy as np
    import e8_paths as P
    E8_STATES_ORIG = P.E8_STATES
    for k, v in (("RESULTS_DIR", RES), ("ENTRIES_DIR", os.path.join(RES, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(RES, "histories")), ("STEPS_DIR", os.path.join(RES, "steps")),
                 ("ATTEMPTS_DIR", os.path.join(RES, "attempts")), ("CLAIMS_DIR", os.path.join(RES, "claims")),
                 ("LOGS_DIR", LOGS), ("PROGRESS_LOG", os.path.join(LOGS, "e8_redirect.log")),
                 ("REPORT_DIR", os.path.join(E9, "report")), ("STOP_FILE", os.path.join(RES, "STOP")),
                 ("E8_STATES", STATES)):
        setattr(P, k, v)                                   # in-memory redirect: E8 files never written
    import e6_core as C
    import e6_state as ST
    for n in NS:                                           # in-memory registry entries for the E9 waves
        ST.STATES["WAVEn%d" % n] = {"source": "e8", "limiters": "on", "heater": False}
    import e8_scheme as S6
    import e8_step as S8
    import e8_worker as WK
    from e8_scheme import f_, _n2
    import jax
    import jax.numpy as jnp
    E = C.E
    assert S8.EPS_C == 1e-7, S8.EPS_C                     # slope = FD (c = 1e-7), production


def use_states_of(state):
    """E9 waves live in results/partA/states; COND is E8's synthetic state (read-only)."""
    P.E8_STATES = E8_STATES_ORIG if state == "COND" else STATES


def write(eid, row):
    os.makedirs(ENT, exist_ok=True)
    rec = {"entry_id": eid, "row": WK._py(row), "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": _now(),
           "slope": "FD (c = 1e-7), production e8_step.Step8 unchanged"}
    p = epath(eid)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    log("recorded %s status=%s" % (eid, row.get("status")))


# ------------------------------------------------------------------------------------------------ A1 build
def build_wave(n):
    """Copy of e8_worker.build_one, 'WAVE' branch (sha of e8_worker.py in PROVENANCE), with kw = grid // n and the
    state written once with its final meta (E8 writes it twice only because its COND branch needs ops for h)."""
    use_states_of("WAVEn%d" % n)
    name, base, grid = "WAVEn%d" % n, "TGVr", GRID
    assert grid % n == 0
    B = ST.State(base, grid)
    case, num = copy.deepcopy(B.case), copy.deepcopy(B.num)
    eos = case["material_properties"]["equation_of_state"]
    g, R = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
    ub = np.asarray(B.u)
    rho_b, _, p_b, T_b = (np.asarray(x) for x in WK._prims(ub, g, R))
    xs, dxs, Ls = zip(*[WK._centers(case, ax, grid) for ax in ("x", "y", "z")])
    X = xs[0][:, None, None] * np.ones((1, grid, grid))
    changes = {}
    tc = case["material_properties"]["transport"]["thermal_conductivity"]
    changes["thermal_conductivity_original"] = copy.deepcopy(tc)
    case["material_properties"]["transport"]["thermal_conductivity"] = {"model": "CUSTOM", "value": "lambda T: 0.0*T"}
    rho0, p0 = float(rho_b.mean()), float(p_b.mean())
    c0 = math.sqrt(g * p0 / rho0)
    kw = grid // n
    k = 2.0 * math.pi * kw / Ls[0]
    s = np.sin(k * X)
    rho = rho0 * (1.0 + AMP * s)
    vx = c0 * AMP * s
    p = p0 * (1.0 + g * AMP * s)
    u = np.stack([rho, rho * vx, 0 * rho, 0 * rho, p / (g - 1.0) + 0.5 * rho * vx ** 2])
    ubg = np.stack([rho0 + 0 * rho, 0 * rho, 0 * rho, 0 * rho, p0 / (g - 1.0) + 0 * rho])
    desc = {"rho0": rho0, "p0": p0, "c0": c0, "amplitude": AMP, "wave_kx": kw, "k": k, "cells_per_wavelength": n,
            "background_from": "%s_%d means" % (base, grid)}
    rho_, vel_, p_, T_ = WK._prims(u, g, R)
    cmax = float(np.max(np.sqrt(g * p_ / rho_) + np.max(np.abs(vel_), axis=0)))
    h_ac = 0.9 * min(dxs) / cmax
    meta = {"t": 0.0, "h_RK3": h_ac, "lane_limiters": B.meta.get("lane_limiters"), "synthetic": "WAVE (E9, n=%d)" % n,
            "base_state": "%s_%d" % (base, grid), "desc": desc, "changes": changes, "wave_kx": kw,
            "h_RK3_sources": {"acoustic_CFL0.9": h_ac, "cmax": cmax}}
    WK._write_state(name, grid, u, case, num, meta)
    S = ST.State(name, grid)
    ops = C.Ops(S)
    assert ops.sc is not None, ops.scalar_error
    uj = S.u
    fC = S6.sync(ops._f(uj))
    d = ST.state_dir(name, grid)
    pf = os.path.join(d, "output", "f_C_lane.npy")
    tmp = pf + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, np.asarray(fC))
    os.replace(tmp, pf)
    unl2 = f_(_n2(uj))                                     # E8's z of the wave at 1x: 2-vector Arnoldi from u - ubg
    g0 = S6.sync(ops._fG(uj))
    h = h_ac
    A = lambda v: h * (WK.fd_prod(ops._f, uj, fC, v, unl2) - WK.fd_prod(ops._fG, uj, g0, v, unl2))
    H, info = C.K2.arnoldi(A, jnp.asarray(u - ubg), 2)
    th = np.linalg.eigvals(np.asarray(H)[:2, :2])
    i = int(np.argmax(np.abs(th.imag)))
    dx = float(min(dxs))
    cfl = c0 * h / dx
    y1a = abs(float(th[i].imag))
    y1l = y1_lin_of(n, cfl)
    meta2 = dict(meta, wave_z1x=[float(th[i].real), float(th[i].imag)],
                 wave_z1x_all=[[float(z.real), float(z.imag)] for z in th],
                 wave_arnoldi_residual=float(abs(np.asarray(H)[2, 1])), CFL_ac_RK3=cfl, y1_lin=y1l)
    WK._atomic_json(os.path.join(d, "output", "state.json"),
                    dict(meta2, u_sha256=E.sha256_file(os.path.join(d, "output", "state.npy")), verified=True))
    e8w = None
    try:                                                    # consistency: n = 16 must equal E8's WAVE_64
        m8 = json.load(open(os.path.join(E8_STATES_ORIG, "WAVE_64", "output", "state.json")))
        e8w = {"E8_WAVE_64_u_sha256": m8.get("u_sha256"), "E9_u_sha256": E.sha256_file(os.path.join(d, "output",
               "state.npy")), "E8_wave_z1x": m8.get("wave_z1x"), "E8_h_RK3": m8.get("h_RK3")}
        e8w["identical_u"] = e8w["E8_WAVE_64_u_sha256"] == e8w["E9_u_sha256"]
    except Exception as ex:
        e8w = {"unavailable": str(ex)}
    return {"status": "ok", "state": name, "grid": grid, "n": n, "wave_kx": kw, "theta": 2 * math.pi / n,
            "h_RK3": h, "dx": dx, "c0": c0, "rho0": rho0, "p0": p0, "CFL_ac_RK3": cfl,
            "y1_arnoldi": y1a, "z1_arnoldi": [float(th[i].real), float(th[i].imag)],
            "z1_all": [[float(z.real), float(z.imag)] for z in th], "arnoldi_residual": float(abs(np.asarray(H)[2, 1])),
            "y1_lin": y1l, "y1_rel_diff": (y1a - y1l) / y1l, "desc": desc, "changes": changes,
            "e8_wave_comparison": e8w if n == 16 else None}


# ------------------------------------------------------------------------------------------------ marches
def summarise_march(row, p0=None):
    steps = row.get("steps") or []
    a_prev = row.get("wave_amp0")
    out = []
    for s in steps:
        its = [x for x in (s.get("inner_its_per_pass") or []) if x is not None]
        a = s.get("wave_amp")
        ph = s.get("phys_u_next") or {}
        mp = ph.get("min_p") if isinstance(ph, dict) else None
        out.append({"step": s["step"], "finite": s["finite"], "passes": s["passes"], "inner_its_per_pass": its,
                    "max_inner": max(its) if its else None, "capped": s.get("capped"),
                    "over50": bool(its and max(its) > 50), "stop": s.get("stop_fired"),
                    "amp_ratio": (a / a_prev) if (a is not None and a_prev) else None,
                    "amp_ratio_ref": None, "min_p": mp, "min_p_over_p0": (mp / p0) if (mp is not None and p0) else None,
                    "G_norms": s.get("G_norms"), "G_final_over_G0": s.get("G_final_over_G0"),
                    "step_err": s.get("step_err"), "fgmres_its_total": s.get("fgmres_its_total")})
        if a is not None:
            a_prev = a
    ar = None
    ra = row.get("wave_amp0")
    for s, o in zip(steps, out):                            # RK3 reference amplitude ratio (same per-step convention)
        r = s.get("wave_amp_ref")
        if r is not None and ra:
            o["amp_ratio_ref"] = r / ra
        ra = r if r is not None else ra
    return out


def run_A1(cx, n, y):
    b = load("A1|build|n%d" % n)
    y1, y1l, cfl = b["y1_arnoldi"], b["y1_lin"], b["CFL_ac_RK3"]
    M = y / y1
    eid = "A1|n%d|y%s" % (n, ytag(y))
    e = {"entry_id": eid, "kind": "MARCH", "h_mult": M, "cfg": P.cfg(P.NEW), "nsteps": A1_STEPS, "wave": True,
         "section": "E9 A1", "label": "sound wave n=%d y=%g" % (n, y)}
    row, extra = WK.run_march(cx, e)
    per = summarise_march(row, b["p0"])
    row.update({"n": n, "y_target": y, "y1_arnoldi": y1, "y1_lin": y1l, "M": M, "y_lin": M * y1l,
                "CFL_ac": M * cfl, "CFL_ac_RK3": cfl, "per_step": per, "extra": extra,
                "fail_flag": bool(any(p["capped"] or p["over50"] or not p["finite"] for p in per)
                                  or len(per) < A1_STEPS)})
    return row


def run_A2(cx, M):
    eid = "A2|TGVr_64|M%d" % M
    e = {"entry_id": eid, "kind": "MARCH", "h_mult": float(M), "cfg": P.cfg(P.NEW), "nsteps": A2_STEPS,
         "section": "E9 A2", "label": "Taylor-Green 64^3 M=%d" % M}
    row, extra = WK.run_march(cx, e)
    row.update({"M": M, "per_step": summarise_march(row), "extra": extra})
    return row


# ------------------------------------------------------------------------------------------------ A3
def _prims_j(u, g, R):
    rho = u[0]
    vel = u[1:4] / rho
    p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
    return rho, vel, p, p / (rho * R)


def _pdist(a, b, N):
    d = [min(abs(x - y), N - abs(x - y)) for x, y in zip(a, b)]
    return float(math.sqrt(sum(t * t for t in d)))


def region(V, kk, yvec, u, cx):
    """Cell region of the Ritz vector x = V_k y (complex).  Fields scaled by physical scales (rho: max rho; momentum:
    max rho * max c; energy: max E) so a rest gas does not inflate momentum; cell weight = sum over fields of |x_f|^2."""
    g, R = cx.gas
    N = u.shape[1]
    yr = jnp.asarray(np.real(yvec)[:kk])
    yi = jnp.asarray(np.imag(yvec)[:kk])
    Vk = V[:kk]
    xr = jnp.tensordot(yr, Vk, axes=1)
    xi = jnp.tensordot(yi, Vk, axes=1)
    rho, vel, p, T = _prims_j(u, g, R)
    c = jnp.sqrt(g * p / rho)
    s_rho = f_(jnp.max(jnp.abs(rho)))
    s_m = s_rho * f_(jnp.max(c))
    s_E = f_(jnp.max(jnp.abs(u[4])))
    w = jnp.asarray([1 / s_rho, 1 / s_m, 1 / s_m, 1 / s_m, 1 / s_E]).reshape(5, 1, 1, 1)
    ef = (xr * w) ** 2 + (xi * w) ** 2
    e = jnp.sum(ef, axis=0)
    et = f_(jnp.sum(e))
    share = [f_(jnp.sum(ef[i])) / et for i in range(5)]
    ia = [int(t) for t in np.unravel_index(int(jnp.argmax(e)), e.shape)]
    idx = [(np.arange(-4, 5) + ia[d]) % N for d in range(3)]
    en = np.asarray(e)
    cube = float(en[np.ix_(idx[0], idx[1], idx[2])].sum() / et)
    srt = np.sort(en.reshape(-1))[::-1]
    cs = np.cumsum(srt) / et
    n50 = int(np.searchsorted(cs, 0.5) + 1)
    n90 = int(np.searchsorted(cs, 0.9) + 1)
    top1 = float(cs[max(int(0.01 * srt.size) - 1, 0)])
    fd = int(np.argmax(share))                             # dominant wavevector of the dominant field
    F = np.abs(np.fft.fftn(np.asarray(xr[fd])) ) ** 2 + np.abs(np.fft.fftn(np.asarray(xi[fd]))) ** 2
    kv = [int(t) for t in np.unravel_index(int(np.argmax(F)), F.shape)]
    kv = [k if k <= N // 2 else k - N for k in kv]
    kmag = math.sqrt(sum(k * k for k in kv))
    loc = tuple(ia)
    sp = jnp.sqrt(jnp.sum(vel ** 2, axis=0))
    gp = jnp.sqrt(sum(((jnp.roll(p, -1, a) - jnp.roll(p, 1, a)) * 0.5) ** 2 for a in range(3)))
    iT = [int(t) for t in np.unravel_index(int(jnp.argmax(T)), T.shape)]
    igp = [int(t) for t in np.unravel_index(int(jnp.argmax(gp)), gp.shape)]
    medT, medp, medr = (float(np.median(np.asarray(a))) for a in (T, p, rho))
    lc = {"rho": f_(rho[loc]), "p": f_(p[loc]), "T": f_(T[loc]), "speed": f_(sp[loc]), "c": f_(c[loc]),
          "mach": f_(sp[loc] / c[loc]), "T_over_median": f_(T[loc]) / medT, "p_over_median": f_(p[loc]) / medp,
          "rho_over_median": f_(rho[loc]) / medr, "c_over_max_c": f_(c[loc]) / f_(jnp.max(c)),
          "gradp_over_max": f_(gp[loc]) / max(f_(jnp.max(gp)), 1e-300)}
    xs = [WK._centers(cx.S.case, ax, N)[0] for ax in ("x", "y", "z")]
    return {"argmax_cell": ia, "argmax_xyz": [float(xs[d][ia[d]]) for d in range(3)],
            "energy_in_9cube": cube, "energy_top1pct_cells": top1, "cells_for_50pct": n50, "cells_for_90pct": n90,
            "frac_cells_for_50pct": n50 / en.size, "field_share": share, "dominant_field": fd,
            "dominant_wavevector": kv, "dominant_cells_per_wavelength": (N / kmag) if kmag > 0 else None,
            "local": lc, "hottest_cell": iT, "dist_to_hottest_cells": _pdist(ia, iT, N), "max_gradp_cell": igp,
            "dist_to_max_gradp_cells": _pdist(ia, igp, N), "scales": [s_rho, s_m, s_E]}


def arnoldi_route(cx, A, k=40, seed=7001):
    u = cx.S.u
    H, info, V = C.K2.arnoldi(A, E.random_unit(u.shape, seed), k, return_basis=True)
    kk = int(info["steps"])
    Hn = np.asarray(H)
    th, Y = np.linalg.eig(Hn[:kk, :kk])
    beta = abs(Hn[kk, kk - 1]) if kk < Hn.shape[0] else 0.0
    res = beta * np.abs(Y[kk - 1, :]) / np.maximum(np.linalg.norm(Y, axis=0), 1e-300)
    out = {"steps": kk, "orth_loss": info.get("orth_loss"), "breakdown": info.get("breakdown"),
           "ritz": [[float(z.real), float(z.imag)] for z in th], "ritz_residual": [float(r) for r in res]}
    for nm, i in (("max_abs", int(np.argmax(np.abs(th)))), ("max_re", int(np.argmax(np.abs(th.real)))),
                  ("max_im", int(np.argmax(np.abs(th.imag))))):
        d = {"index": i, "lambda": [float(th[i].real), float(th[i].imag)], "abs": float(abs(th[i])),
             "residual": float(res[i]), "rel_residual": float(res[i] / max(abs(th[i]), 1e-300))}
        try:
            d["region"] = region(V, kk, Y[:, i], u, cx)
        except Exception as ex:
            d["region"] = {"error": E.short_error(ex), "traceback": traceback.format_exc()[-1500:]}
        out[nm] = d
    del V
    gc.collect()
    return out


def run_A3(cx):
    u, ops, h = cx.S.u, cx.ops, cx.S.h_rk3
    unl2 = f_(_n2(u))
    f0, g0 = S6.sync(ops._f(u)), S6.sync(ops._fG(u))
    routes = {"FD": arnoldi_route(cx, lambda v: h * (WK.fd_prod(ops._f, u, f0, v, unl2)
                                                     - WK.fd_prod(ops._fG, u, g0, v, unl2)))}
    if cx.state == "TGVr":
        routes["AD"] = arnoldi_route(cx, lambda v: h * (ops._jC(u, v) - ops._jG(u, v)))
    e8 = None
    p8 = os.path.join(E8_ENT, "E8G__arn__%s_%d.json" % (cx.state, cx.grid))
    if os.path.exists(p8):                                 # E8 gate (same seed, same operator): reuse + consistency
        r8 = json.load(open(p8))["row"]["routes"]
        e8 = {}
        for rt in r8:
            if rt in routes:
                ex8 = r8[rt]["extreme"]
                ex9 = routes[rt]["max_abs"]["lambda"]
                e8[rt] = {"E8_extreme": ex8, "E8_extreme_rel_residual": r8[rt].get("extreme_rel_residual"),
                          "E9_extreme": ex9, "abs_diff": math.hypot(ex8[0] - ex9[0], ex8[1] - ex9[1])}
    return {"status": "ok", "state": cx.state, "grid": cx.grid, "h_rk3": h, "routes": routes, "E8_gate_comparison": e8,
            "operator": "h_RK3 (J - L), L = J_G (heat Jacobian); FD products c = 1e-7 (1 + |u|)/|v|", "t_f_ms": cx.t_f}


# ------------------------------------------------------------------------------------------------ groups
def guarded(fn, *a):
    t0 = time.perf_counter()
    try:
        row = fn(*a)
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        row = {"status": "OOM" if E.classify(ex) == "OOM" else "error:%s" % type(ex).__name__,
               "error": E.short_error(ex), "traceback": tb[-3000:]}
        gc.collect()
    row.setdefault("entry_wall_s", time.perf_counter() - t0)
    return row


def make_ctx(state, grid):
    use_states_of(state)
    return WK.Ctx(state, grid)


def run_group(g):
    ents = dict(plan())[g]
    if all(done(e) for e in ents):
        return
    guard = float(os.environ.get("E9A_GUARD_S", "19800"))
    tj = float(os.environ.get("E9A_JOB_T0", time.time()))
    _jax_imports()
    E.assert_l40s()
    cx = None
    if g.startswith("A1_n"):
        n = int(g[4:])
        if not done("A1|build|n%d" % n) or load("A1|build|n%d" % n).get("status") != "ok":
            for e in ents:
                if not done(e):
                    write(e, {"status": "not_run:build_missing"})
            return
    try:
        if g.startswith("A1_n"):
            cx = make_ctx("WAVEn%d" % int(g[4:]), GRID)
        elif g == "A2":
            cx = make_ctx("TGVr", 64)
        elif g.startswith("A3_"):
            st, gr = g[3:].rsplit("_", 1)
            cx = make_ctx(st, int(gr))
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        for e in ents:
            if not done(e):
                write(e, {"status": "error:context:%s" % type(ex).__name__, "error": E.short_error(ex),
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
        if p[0] == "A1" and p[1] == "build":
            row = guarded(build_wave, int(p[2][1:]))
        elif p[0] == "A1":
            row = guarded(run_A1, cx, int(p[1][1:]), float(p[2][1:].replace("p", ".")))
        elif p[0] == "A2":
            row = guarded(run_A2, cx, int(p[2][1:]))
        elif p[0] == "A3":
            row = guarded(run_A3, cx)
        else:
            raise ValueError(e)
        if cx is not None:
            row.setdefault("unit", cx.unit)
        write(e, row)
        gc.collect()


def provenance():
    out = {}
    for d in (HERE, E8_CODE):
        for f in sorted(os.listdir(d)):
            if f.endswith((".py", ".json", ".slurm", ".sh")):
                out[os.path.relpath(os.path.join(d, f), EXPS)] = hashlib.sha256(
                    open(os.path.join(d, f), "rb").read()).hexdigest()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group")
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--groups", action="store_true")
    a = ap.parse_args()
    if a.remaining:
        print(remaining())
        return
    if a.groups:
        print(" ".join(g for g, _ in plan()))
        return
    run_group(a.group)


if __name__ == "__main__":
    main()
