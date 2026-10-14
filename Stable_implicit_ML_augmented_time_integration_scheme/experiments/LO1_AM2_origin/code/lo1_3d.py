"""L-O1 3D driver: converged solve, oracle start, pe_pfloor base, M = 2, 5, 10, 20 on the Taylor-Green copies
16^3 kappa x 8 and 32^3 kappa x 4 (L-A2's states; laptop CPU, deterministic, float64).

Base step = L-A2's run_step with arm H (LA_acoustic_diagnostics/code/a2_march.py, imported read-only): E29 Step29
production pieces (FD chord frozen at u_n, FD slope eps 1e-7, exact-L SBDF2 predictor, GCRO(10) kept space, tau_in 3e-3,
heat-only temperature-form preconditioner = the S-family Table-1 configuration), the production E-multiplied Horner forms
F8w / Lhs8w / A8w with the pe_pfloor coefficients; guarded E1 with stall2g, floor band OFF (a2_march.install_rules).
Converged-solve rule (E31 ruling 8): e31_run.make_dconv_rule wrapped around that rule (imported, verbatim), pass cap 50
(the ONE cfg change E31 makes in conv mode: e29_step.Step29 is given outer_cap 50 through a process-local subclass).
Oracle start (E31 ruling 5): u(t0), u(t0 + dt) from the reference, f of both and the production FD slope at t0 + dt
(e = EPS_C (1 + |u|) / |f|), march from j = 2.  Window T_W = 60 h_RK3 (common end time; laptop budget, declared), the
copy's own h_RK3 (base kappa) for every kappa factor.  One-step error from exact history at ts = t0 + 20 h_RK3.
Reference: classical RK4 on the same f (ops._f) at h_RK3/16 (stored marks only); self-error vs h_RK3/8 at the end.
Error: e29/e8 Norm of the reference state (a2_march / E31 err_at convention): all cells, all 5 fields.

Arms (one change each):
  base   pe_pfloor; kappa factor 0.3 / 1 / 3 = arm (b): the SAME developed state u0 and h_RK3, only kappa's scale in the
         case JSON changes (e29_jxf.LapState(..., kappa_scale = ks x factor)); its own reference.
  phi    arm (a): the exact phi weights by Krylov (E27 e27_krylov.make_exact_forms, the 3D code path of E27 A4, imported;
         phi_comb's a-posteriori estimate tolerance bound to 1e-13 instead of E27's 1e-10, the value that delivers the spec's
         1e-12: measured 7.4e-13 against the dense phi on random vectors at the study's largest |x|, lo1_checks): F8x = E(X)[e^X u_n + dt Wn N_n
         + dt Wm N_{n-1}], Lhs8x = E(X)[u - dt W1 N - dt^2 Wd Ndot], A8x likewise -- the E-multiplied production structure
         (same chord, same preconditioner, same rule); only the weights change.
Instruments (free; outside every solve, diagnostic f not in n_f): kink counts per step (lo1_kink.Faces3D: E31's HLLC
hook + eigenvalue signs), the f-law per step  n_f = 2 (n_p + 1) + 2 n_K + 2 n_true  (n_K = new Krylov vectors, n_true =
true-residual checks, each one chord product of 2 f), Krylov phi counters per step on the phi arm.
Usage: python lo1_3d.py <N> <arm> <kfac> [--Ms 2,5,10,20]  -> results/3d/N<N>__<arm>__k<kfac>.json (resumable per M)
"""
import argparse
import functools
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lo1_common as C  # noqa: E402

sys.path.insert(0, C.E31C)
import e31_run as E31  # noqa: E402  (before jax: sets the deterministic XLA flag; pure python at import)

sys.path.insert(0, os.path.join(C.EXP, "LA_acoustic_diagnostics", "code"))
sys.path.insert(0, os.path.join(C.EXP, "E27_order4_recovery", "code"))
import numpy as np  # noqa: E402
import a2_march as A2M  # noqa: E402  (read-only: run_step, install_rules, Arm; imports a1_lib -> E29 code, jax)
import e27_krylov as K  # noqa: E402  (read-only)
import lo1_kink as KK  # noqa: E402

AL, ST, O = A2M.AL, A2M.ST, A2M.O
S8, S6 = ST.S8, ST.S6
jnp = A2M.jnp
COPIES = {16: 8.0, 32: 4.0}                    # Taylor-Green 16^3 kappa x 8, 32^3 kappa x 4
ARMS = ("base", "phi")
T_W, TS_ONE = 60.0, 20.0
CAP = 50
PHI_TOL = 1e-13                  # estimate tol; delivers <= 1e-12 measured vs dense (lo1_checks krylov_vs_dense)
OUT = os.path.join(C.RES, "3d")
REF = os.path.join(C.RES, "ref3d")
SCR = os.path.join(C.RES, "jxf_scratch")
CUR = {"w": None}
PHI = {"on": False, "forms": None, "orig": None}
_ORIG_PHI_COMB = K.phi_comb


# ------------------------------------------------------------------------------------------------ installs
class Step29Cap(ST.Step29):
    """Step29 with the converged-solve pass cap (E31 conv mode: outer_cap 50, nothing else)."""

    def __init__(self, cx, hist, dt, ws, state_key, cfg=None):
        super().__init__(cx, hist, dt, ws, state_key, dict(cfg or {}, outer_cap=CAP))


def install_conv():
    F_ = A2M.install_rules()                      # guarded E1 (band OFF) + stall2g, once
    if F_.E1Rule.__name__ != "DconvRule":
        F_.E1Rule = E31.make_dconv_rule(F_.E1Rule)
        F_.CONVERGED = tuple(getattr(F_, "CONVERGED", ())) + ("S0_dconv_diag",)
    ST.Step29 = Step29Cap
    return F_


def install_phi(on, ws):
    """Arm (a) switch.  On: e29_step's F8w / Lhs8w / A8w (looked up at call time by a2_march.run_step and Step29) are
    replaced by E27's exact-weight Krylov forms at PHI_TOL; off: the production functions (bitwise base)."""
    if PHI["orig"] is None:
        PHI["orig"] = (ST.F8w, ST.Lhs8w, ST.A8w)
    if not on:
        ST.F8w, ST.Lhs8w, ST.A8w = PHI["orig"]
        K.phi_comb = _ORIG_PHI_COMB
        PHI["on"] = False
        return
    K.phi_comb = functools.partial(_ORIG_PHI_COMB, tol=PHI_TOL)
    F8x, Lhs8x, A8x = K.make_exact_forms(list(ws.E), scale_fn=lambda: CUR["w"], unmultiplied=False)
    ST.F8w = lambda ws_, L, dt, un, Nn, Nn1: F8x(L, dt, un, Nn, Nn1)          # noqa: E731
    ST.Lhs8w = lambda ws_, L, dt, u, Nu, Ndu: Lhs8x(L, dt, u, Nu, Ndu)         # noqa: E731
    ST.A8w = lambda ws_, L, dt, v, Jv, JJv: A8x(L, dt, v, Jv, JJv)             # noqa: E731
    PHI.update(on=True, forms=(F8x, Lhs8x, A8x))


# ------------------------------------------------------------------------------------------------ states
def base_state(N):
    ks = COPIES[N]
    os.makedirs(SCR, exist_ok=True)
    AL.JX.SCR = SCR                               # JAX-Fluids scratch of every LapState built here: this study only
    own = os.path.join(AL.RES, "states", "TGV_%d_ks%g_t1.2.npz" % (N, ks))
    if os.path.exists(own):
        S = AL.JX.developed_state("TGV", N, ks)
    else:
        S = A2M._e29_state(N, ks)
    return S


def scaled_state(S, N, kfac):
    """Same u0, t0 and h_RK3; kappa scale ks x kfac (kfac = 1 returns the base state object itself)."""
    if kfac == 1.0:
        return S
    AL.JX.SCR = SCR
    return AL.JX.LapState("TGV", N, u=np.asarray(S.u), t=S.t, h_rk3=S.h_rk3, kappa_scale=COPIES[N] * kfac)


def rk4(f, u, h, n):
    for _ in range(n):
        k1 = f(u)
        k2 = f(u + 0.5 * h * k1)
        k3 = f(u + 0.5 * h * k2)
        k4 = f(u + h * k3)
        u = u + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return u


def ref_marks():
    s = {T_W}
    for M in C.MS:
        s |= {float(M), TS_ONE - M, TS_ONE, TS_ONE + M}
    return sorted(x for x in s if x > 0)


def reference(N, kfac, S, ops):
    os.makedirs(REF, exist_ok=True)
    fn = os.path.join(REF, "TGV_%d__k%s.npz" % (N, C.kfac_tag(kfac)))
    marks = ref_marks()
    if os.path.exists(fn):
        with np.load(fn) as z:                       # read fully and close (Windows: an open npz blocks os.replace)
            d = {k: z[k] for k in z.files}
        if list(d["marks"]) == marks:
            out = {float(m): jnp.asarray(d["u_%d" % i]) for i, m in enumerate(marks)}
            out[0.0] = S.u
            return out, {"selferr_end": float(d["selferr"]), "cached": True, "sub": int(d["sub"])}
    h = S.h_rk3
    sub = 16
    f = ops._f
    t0 = time.perf_counter()
    out, u, t = {0.0: S.u}, S.u, 0.0
    for m in marks:
        n = int(round((m - t) * sub))
        u = rk4(f, u, h / sub, n)
        t = m
        out[m] = u
    u4 = rk4(f, S.u, h / 8, int(round(T_W * 8)))
    selferr = float(S6.Norm(out[T_W])(u4 - out[T_W]))
    tmp = fn + ".tmp%d.npz" % os.getpid()
    np.savez(tmp, marks=np.array(marks), selferr=selferr, sub=sub,
             **{"u_%d" % i: np.asarray(out[m]) for i, m in enumerate(marks)})
    os.replace(tmp, fn)
    return out, {"selferr_end": selferr, "selferr_what": "RK4 h/8 vs h/16 at the window end (~16x the h/16 error)",
                 "cached": False, "sub": sub, "wall_s": time.perf_counter() - t0}


def fd_slope(ops, u, fu):
    """The production FD slope quotient (Step29.Geval / a2_march start: e = EPS_C (1 + |u|) / |f|)."""
    e = S8.EPS_C * (1.0 + S6.f_(S6._n2(u))) / S6.f_(S6._n2(fu))
    return (ops._f(u + e * fu) - fu) / e


# ------------------------------------------------------------------------------------------------ one step + records
def step(cx, hist, dt, ws, gas, F_):
    CUR["w"] = S6.Norm(hist["un"]).w
    k0 = dict(K.STATS)
    t0 = dict(O.TRUE_RES, log=None)
    u, fu, q, info = A2M.run_step(cx, hist, dt, ws, "H", gas, F_)
    ntrue = O.TRUE_RES["claims_outer"] - t0["claims_outer"]
    pred = 2 * (info["passes"] + 1) + 2 * info["inner_total"] + 2 * ntrue
    info["f_law"] = {"law": "2 (n_p + 1) + 2 n_K + 2 n_true", "n_true": ntrue, "pred": pred, "n_f": info["n_f"],
                     "ok": info["n_f"] == pred}
    if PHI["on"]:
        info["krylov"] = {k: K.STATS[k] - k0[k] for k in ("calls", "L", "substeps", "breakdowns")}
        info["krylov"]["m_max"], info["krylov"]["est_max_rel"] = K.STATS["m_max"], K.STATS["est_max_rel"]
    info["d_last"] = None
    return u, fu, q, info


def slim(info):
    keep = ("status", "stop", "passes", "inner_its", "inner_total", "n_f", "f_law", "G_over_G0", "wall_s", "krylov",
            "pred_its")
    return {k: info.get(k) for k in keep}


def march(cx, ops, S, ref, M, ws, gas, F_, faces):
    h = S.h_rk3
    dt = M * h
    nint = int(round(T_W / M))
    u0, u1 = S.u, ref[float(M)]
    f0, f1 = ops._f(u0), ops._f(u1)
    hist = {"un1": u0, "fn1": f0, "un": u1, "fn": f1, "Jfn": fd_slope(ops, u1, f1)}
    rows, status, kinks = [], "ok", []
    cprev = faces.codes(u1)
    t0 = time.perf_counter()
    u = u1
    for j in range(2, nint + 1):
        prev = hist
        u, fu, q, info = step(cx, hist, dt, ws, gas, F_)
        r = slim(info)
        r["j"] = j
        fin = bool(np.all(np.isfinite(np.asarray(u))))
        if fin:
            cn = faces.codes(u)
            r["kinks"] = KK.counts(cprev, cn)
            kinks.append(r["kinks"])
            cprev = cn
        rows.append(r)
        print("  M %g j=%d %s passes %d inner %s nf %d law %s" % (M, j, info["stop"], info["passes"],
                                                                info["inner_its"], info["n_f"], info["f_law"]["ok"]),
              flush=True)
        if info["status"] != "ok" or not fin:
            status = "failed_step %d (%s)" % (j, info["stop"])
            break
        hist = {"un2": prev["un1"], "fn2": prev["fn1"], "un1": prev["un"], "fn1": prev["fn"], "un": u, "fn": fu}
    err = float(S6.Norm(ref[T_W])(u - ref[T_W])) if status == "ok" else None
    return {"M": M, "dt": dt, "n_intervals": nint, "steps_after_oracle": nint - 1, "status": status, "err": err,
            "passes_total": sum(r["passes"] for r in rows), "f_total": sum(int(r["n_f"]) for r in rows),
            "f_law_held": sum(1 for r in rows if r["f_law"]["ok"]), "f_law_checked": len(rows),
            "stops": {s: sum(1 for r in rows if r["stop"] == s) for s in set(r["stop"] for r in rows)},
            "kinks": kink_summary(kinks, M), "steps": rows, "wall_s": time.perf_counter() - t0}


def kink_summary(ks, M):
    if not ks:
        return None
    out = {}
    for key in ("hllc_or_sstar", "hllc_branch", "sstar_sign", "eig_sign"):
        v = [k[key] for k in ks]
        out[key] = {"per_step": v, "mean_per_step": float(np.mean(v)), "total": int(np.sum(v)),
                    "per_unit_h": float(np.sum(v)) / (len(v) * M)}
    out["faces"] = ks[0]["faces"]
    return out


def one_step_cell(cx, ops, S, ref, M, ws, gas, F_, faces):
    dt = M * S.h_rk3
    un1 = ref[TS_ONE - M] if TS_ONE - M > 0 else S.u
    un, uend = ref[TS_ONE], ref[TS_ONE + M]
    fn, fn1 = ops._f(un), ops._f(un1)
    hist = {"un1": un1, "fn1": fn1, "un": un, "fn": fn, "Jfn": fd_slope(ops, un, fn)}
    c0 = faces.codes(un)
    u, fu, q, info = step(cx, hist, dt, ws, gas, F_)
    r = slim(info)
    fin = bool(np.all(np.isfinite(np.asarray(u))))
    r["err_one_step"] = float(S6.Norm(uend)(u - uend)) if (fin and info["status"] == "ok") else None
    if fin:
        r["kinks"] = KK.counts(c0, faces.codes(u))
    r["ts_over_h"] = TS_ONE
    return r


def setup(N, kfac):
    S0 = base_state(N)
    S = scaled_state(S0, N, kfac)
    ops = AL.JX.make_ops(S)
    cx = ST.Cx(S, ops)
    gas = O.Gas(*cx.gas)
    return S0, S, ops, cx, gas


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int, choices=sorted(COPIES))
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("kfac", type=float)
    ap.add_argument("--Ms", default="2,5,10,20")
    ap.add_argument("--lo1tag", default=None)
    a = ap.parse_args(argv)
    assert a.kfac in C.KFACS, a.kfac
    assert a.arm == "base" or a.kfac == 1.0, "arm (a) runs at kappa x 1 (one change)"
    pol = C.set_cpu_policy()
    F_ = install_conv()
    ws = AL.weights(C.SETNAME)
    S0, S, ops, cx, gas = setup(a.N, a.kfac)
    install_phi(a.arm == "phi", ws)
    faces = KK.Faces3D(cx, gas)
    fn = os.path.join(OUT, "N%d__%s__k%s.json" % (a.N, a.arm, C.kfac_tag(a.kfac)))
    res = C.load_json(fn, {"doc": __doc__, "cells": {}, "one_step": {}})
    ref, rinfo = reference(a.N, a.kfac, S, ops)
    cfl_h, _ = ST.acoustic_cfl(cx.gas, S.u, S.h_rk3)
    res.update(N=a.N, ks_base=COPIES[a.N], kfac=a.kfac, kappa_scale=COPIES[a.N] * a.kfac, arm=a.arm, t0=S.t,
               h_rk3=S.h_rk3, acoustic_cfl_of_h=cfl_h, T_w_over_h=T_W, ts_one_over_h=TS_ONE, ref=rinfo,
               set=C.SETNAME, rule={"cap": CAP, "class": F_.E1Rule.__name__}, phi_tol=PHI_TOL if a.arm == "phi" else None,
               hllc_hook=faces.info, cpu=pol, code_shas=C.code_shas())
    for M in [int(x) for x in a.Ms.split(",")]:
        key = str(M)
        if key not in res["cells"]:
            res["cells"][key] = march(cx, ops, S, ref, M, ws, gas, F_, faces)
            C.atomic_json(fn, res)
            c = res["cells"][key]
            print(a.N, a.arm, a.kfac, "M", M, "err", c["err"], c["status"], c["stops"], "f-law %d/%d" % (
                c["f_law_held"], c["f_law_checked"]), "%.0fs" % c["wall_s"], flush=True)
        if key not in res["one_step"]:
            res["one_step"][key] = one_step_cell(cx, ops, S, ref, M, ws, gas, F_, faces)
            C.atomic_json(fn, res)
            print(a.N, a.arm, a.kfac, "M", M, "one-step", res["one_step"][key]["err_one_step"], flush=True)
    errs = {int(k): v["err"] for k, v in res["cells"].items()}
    res["errs"] = errs
    res["orders"] = C.pair_orders(errs)
    res["fit"] = C.fit_AB(errs)
    res["one_step_errs"] = {int(k): v["err_one_step"] for k, v in res["one_step"].items()}
    res["one_step_orders"] = C.pair_orders(res["one_step_errs"])
    res["ref_limited"] = {int(k): (v is not None and v < 10 * rinfo["selferr_end"] / 16.0) for k, v in errs.items()}
    res["peak_rss_gb"] = C.peak_rss_gb()
    C.atomic_json(fn, res)
    print("ORDERS", a.N, a.arm, a.kfac, res["orders"], "fit", res["fit"] and res["fit"]["rel"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
