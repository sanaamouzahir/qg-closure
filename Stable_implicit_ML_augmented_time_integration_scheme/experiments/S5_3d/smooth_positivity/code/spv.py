"""spv.py -- the validation job of the smooth positivity treatment on the heaters (spec
experiments/S5_3d/spec/SMOOTH_POSITIVITY_HEATERS_spec.md v1; formulas, arms and pass rules: ../PLAN.md, written before
the run).  Record only, nothing priced.  Reuses the order-loss job 3 machinery unchanged (order_loss/code/ol.py h3,
ol3.install_flux, ol.install_smooth_flux) and spos.py (the treatment).

Arms (flux variant + treatment), installed once per process at the run's start state:
  soft_prod   Rusanov with the smooth local wave speed (ol3 'lfsoft', d = 0.1 x mean c at the start state)
              + the PRODUCTION interpolation limiter (the flux-only ablation)
  lf0_prod    Lax-Friedrichs, alpha0 frozen at the start state (ol.install_smooth_flux) + production limiter
  soft_sp     soft + smooth positivity sigma 0.5          lf0_sp   lf0 + smooth positivity sigma 0.5
  soft_sp25   soft + smooth positivity sigma 0.25 (sensitivity, evidence only: order marches)
  soft_sp100  soft + smooth positivity sigma 1.0 (sensitivity, evidence only: order marches + positivity run)
Commands (every one writes OUT/<cmd>/json/... and skips when complete):
  aux    --case C --flux soft|lf0   margin census, rel change of f, smoothness of f along a line (prod vs sp)
  march  --case C --arm A           ol.h3 order study (c0 100, lead 24, window 48 h_RK3; env of ol) on the arm's f;
                                    every error record also carries finite / min rho / min p of the run's end state
  pos    --case C --arm A           RK3 h_RK3/4 from the stored u0 over 48 + window h_RK3: finite, min rho, min p,
                                    interpolation / flux-limiter counters at every h_RK3; state at c = window saved,
                                    compared with the stored production reference; mid-plane slices saved
  ladder --case C --arm A           the g10 plain Picard options (hfa.expected_options(ARMS['g10_plain'])), halves,
                                    over the whole window at N 8 from the stored u0 (march3, the case's start rule):
                                    status, every step end state finite with rho, p > 0
    <jax python> -B spv.py aux|march|pos|ladder --case C [--arm A | --flux F] --out OUT
Exit 0 ok, 1 failed."""
import argparse
import json
import math
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
OLC = os.path.join(S5, "order_loss", "code")
for _d in (OLC, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import ol  # noqa: E402  (env OL_LEAD / OL_WIN / OL_M / OL_M_RK3 / OL_ERR_MIN apply, as in job 28030008)
import ol3  # noqa: E402
import spos as SP  # noqa: E402

CASES = ("H1_64", "Q1a_64")
WINDOW = {"H1_64": 3393, "Q1a_64": 1010}         # the full job's windows (lowq.CASES)
LADDER_N = 8                                     # the coarsest rung of both heaters in the full job
WARM_H = 48                                      # the chains' warm-up (sfc.WARM_H)
C0 = 100                                         # order window start (ol3.C0_OF of the heaters)
ARMS = {"soft_prod": ("soft", None), "lf0_prod": ("lf0", None), "soft_sp": ("soft", 0.5), "lf0_sp": ("lf0", 0.5),
        "soft_sp25": ("soft", 0.25), "soft_sp100": ("soft", 1.0)}
SIGMAS_AUX = (0.5, 0.25, 1.0)
CENSUS = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)
LINE_C = 8                                       # the smoothness line spans u_c -> u_{c+8} (h_RK3), 128 + 1 points
LINE_N = 512                                     # finest spacing 1/512; levels 1, 2, 4, 8 x
ORIG_LF0 = ol.install_smooth_flux                # frozen alpha0 at the given state (saved before any hook)
SAVE = {"gamma": None}


def say(msg):
    print("[spv %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def install_arm(case, jax, u_at, arm):
    import jax.numpy as jnp
    flux, sig = ARMS[arm]
    info = dict(arm=arm, flux_variant=flux)
    info["flux"] = ol3.install_flux(case, jax, u_at, "lfsoft") if flux == "soft" else ORIG_LF0(case, jax, u_at)
    info["positivity"] = (SP.install(case, jax, jnp, sig, u_at=u_at) if sig is not None else
                          "production interpolation limiter (0/1 mask at rho 1e-12, p 1e-10)")
    SAVE["gamma"] = float(case.cx.gas[0])
    return info


def pos_rec(u):
    """finite, min rho, min p of a conserved state (device reductions)"""
    import jax.numpy as jnp
    g = SAVE["gamma"]
    rho = u[0]
    p = (g - 1.0) * (u[4] - 0.5 * jnp.sum(u[1:4] * u[1:4], axis=0) / rho)
    return dict(finite=bool(jnp.all(jnp.isfinite(u))), rho_min=float(jnp.min(rho)), p_min=float(jnp.min(p)))


def pos_ok(r):
    return bool(r and r.get("finite") and r.get("rho_min", -1) > 0 and r.get("p_min", -1) > 0)


# ------------------------------------------------------------------------------------------------ march (order)
def march(a):
    import fs as FS                                   # the hfa chain first (no jax), as ol.wire
    er = FS.err_rec

    def err_rec_pos(u, ur, rf, own=None):
        out = er(u, ur, rf, own)
        if out is not None and u is not None:
            try:
                out["end_state"] = pos_rec(u)
            except Exception as ex:                   # noqa: BLE001
                out["end_state"] = dict(error=str(ex)[:200])
        return out
    FS.err_rec = err_rec_pos
    ol.C0 = C0
    ol.install_smooth_flux = lambda case, jax, u_at: install_arm(case, jax, u_at, a.arm)
    return ol.h3(argparse.Namespace(case=a.case, flux="smooth", out=os.path.join(a.out, "march", a.arm)))


# ------------------------------------------------------------------------------------------------ pos (positivity)
def planes(u, np):
    """mid-plane slices (x, y, z) of rho and p of a conserved state (numpy)"""
    a = np.asarray(u)
    g = SAVE["gamma"]
    rho = a[0]
    p = (g - 1.0) * (a[4] - 0.5 * np.sum(a[1:4] ** 2, axis=0) / rho)
    n = a.shape[1] // 2
    return dict(rho_x=rho[n], rho_y=rho[:, n], rho_z=rho[:, :, n], p_x=p[n], p_y=p[:, n], p_z=p[:, :, n])


def pos(a):
    fp = os.path.join(a.out, "pos", "json", "pos_%s_%s.json" % (a.case, a.arm))
    if ol.done(fp):
        say("pos %s %s: done" % (a.case, a.arm))
        return 0
    FS, NJ, jax, case, RF = ol.wire(a.case)
    import jax.numpy as jnp
    import numpy as np
    from integrators.baseline import rk3 as RK
    win = WINDOW[a.case]
    total = WARM_H + win
    u0 = case.u0
    out = dict(case=a.case, arm=a.arm, window=win, warm_h=WARM_H, total_h=total, h_rk3=case.h, commit=ol.git_commit(),
               job=os.environ.get("SLURM_JOB_ID"), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               start="the stored u0 (c 0 of the E31 reference)", rule="RK3 at h_RK3/4; checks at every h_RK3")
    out["install"] = install_arm(case, jax, u0, a.arm)
    Z = case.R31.Z
    if getattr(Z.L, "jnp", None) is None:             # the E31 runner's own guard (as ol.limiter_census)
        Z.L.jnp = Z.jnp
    fc = jax.jit(Z.L.make_counted(case.cx.ops.RC))
    out["counted_f_vs_prob_f"] = float(jnp.max(jnp.abs(fc(u0)[0] - case.prob._f(u0))))
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    ser = []
    u = u0
    h = case.h
    wdir = os.path.join(a.out, "pos", "work")
    os.makedirs(wdir, exist_ok=True)
    t1 = time.perf_counter()
    first_bad = None
    for c in range(0, total + 1):
        if c:
            for _ in range(4):
                u = step(u, h / 4)
        r = pos_rec(u)
        _, cnt = fc(u)
        row = [c, r["finite"], r["rho_min"], r["p_min"], float(cnt[0]), float(cnt[1])]
        ser.append(row)
        if not pos_ok(r):
            first_bad = row
            say("pos %s %s: NOT positive / finite at c %d: %s" % (a.case, a.arm, c, row))
            break
        if c == win:
            np.save(os.path.join(wdir, "%s_%s_c%06d.npy" % (a.case, a.arm, c)), np.asarray(u))
            ur = case.ref_state(win)
            if ur is not None:
                out["vs_stored_production_at_window"] = FS.err_rec(u, ur, RF, case.prob.norm)
                pr = {"prod_" + k: v for k, v in planes(ur, np).items()}
            else:
                out["vs_stored_production_at_window"] = None
                pr = {}
            np.savez(os.path.join(wdir, "planes_%s_%s.npz" % (a.case, a.arm)),
                     gas=np.asarray([float(x) for x in case.cx.gas]), c=c, **planes(u, np), **pr)
        if c % 200 == 0:
            out.update(series_tail=ser[-3:], wall_s=time.perf_counter() - t1)
            ol.wjson(fp, out)
    out["wall_s"] = time.perf_counter() - t1
    out["series"] = ser
    out["first_bad"] = first_bad
    out["all_positive"] = first_bad is None and len(ser) == total + 1
    out["rho_min"] = min(x[2] for x in ser)
    out["p_min"] = min(x[3] for x in ser)
    out["max_interp_count"] = max(x[4] for x in ser)
    out["max_flux_limiter_sum"] = max(x[5] for x in ser)
    out["complete"] = True
    ol.wjson(fp, out)
    say("pos %s %s: all positive %s, rho_min %.3g, p_min %.3g, interp count max %g, flux-limiter max %g, wall %.0f s" % (
        a.case, a.arm, out["all_positive"], out["rho_min"], out["p_min"], out["max_interp_count"],
        out["max_flux_limiter_sum"], out["wall_s"]))
    return 0


# ------------------------------------------------------------------------------------------------ ladder
def ladder(a):
    fp = os.path.join(a.out, "ladder", "json", "ladder_%s_%s.json" % (a.case, a.arm))
    if ol.done(fp):
        say("ladder %s %s: done" % (a.case, a.arm))
        return 0
    FS, NJ, jax, case, RF = ol.wire(a.case)
    from integrators.scheme import march3 as M3
    win = WINDOW[a.case]
    out = dict(case=a.case, arm=a.arm, window=win, N=LADDER_N, commit=ol.git_commit(), job=os.environ.get("SLURM_JOB_ID"),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    out["install"] = install_arm(case, jax, case.u0, a.arm)
    opts = FS.H.expected_options(FS.H.ARMS["g10_plain"])
    out["opts"] = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else repr(v)) for k, v in opts.items()}
    sch = NJ.scheme(case, opts=dict(opts))
    dt = win * case.h / LADDER_N
    steps = []

    def on_step(S, rec, u_prev):
        r = pos_rec(S["u"])
        r["t_over_h"] = (float(S["t"]) - case.t0) / case.h
        r["kind"] = rec.get("kind") if isinstance(rec, dict) else None
        steps.append(r)
    start = (getattr(case, "spec", None) or {}).get("start", "half2")
    t1 = time.perf_counter()
    try:
        res = M3.march(sch, case.u0, case.t0, dt, case.t0 + win * case.h, start=start, on_step=on_step)
        case.prob.take()
        out.update(status=res["status"], t_end_over_h=(float(res["t"]) - case.t0) / case.h,
                   halvings=len(res["halvings"]), end_state=pos_rec(res["u"]))
        ur = case.ref_state(win)
        out["err_vs_stored_production"] = FS.err_rec(res["u"], ur, RF, case.prob.norm) if ur is not None else None
    except Exception as ex:                           # noqa: BLE001
        out["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:400])
        out["tb"] = traceback.format_exc()[-1500:]
    out.update(start=start, dt_over_h=win / float(LADDER_N), steps=steps, wall_s=time.perf_counter() - t1,
               all_steps_positive=bool(steps) and all(pos_ok(s) for s in steps))
    out["complete"] = True
    ol.wjson(fp, out)
    say("ladder %s %s: status %s, %d steps, all positive %s, wall %.0f s" % (
        a.case, a.arm, out.get("status"), len(steps), out["all_steps_positive"], out["wall_s"]))
    return 0


# ------------------------------------------------------------------------------------------------ aux
def line_smoothness(f, ua, ub, norm, n=LINE_N, levels=(1, 2, 4, 8)):
    """f along u(lam) = ua + lam (ub - ua), lam = k / n (streamed: at most 3 max(levels) + 1 f values held): the max over
    k of the third difference |D3 f| / (h^3 |f|) at the spacings h = l / n, l in levels.  The ratio max(h) / max(2h): a
    smooth f tends to 1 as h -> 0 (from above, pre-asymptotic first), a jump gives ~8 and grows, a kink ~4"""
    du = ub - ua
    L = 3 * max(levels) + 1
    buf, mx = [], {l_: 0.0 for l_ in levels}
    for k in range(n + 1):
        buf.append(f(ua + (k / float(n)) * du))
        if len(buf) > L:
            buf.pop(0)
        for l_ in levels:
            if k >= 3 * l_ and k % l_ == 0:
                f0, f1, f2, f3 = buf[-1 - 3 * l_], buf[-1 - 2 * l_], buf[-1 - l_], buf[-1]
                hh = l_ / float(n)
                mx[l_] = max(mx[l_], norm(f3 - 3.0 * f2 + 3.0 * f1 - f0) / (hh ** 3 * norm(f0)))
    lv = sorted(levels)
    ratios = {"%d/%d" % (a_, b_): (mx[a_] / mx[b_] if mx[b_] > 0 else None) for a_, b_ in zip(lv[:-1], lv[1:])}
    return dict(max_d3={"h=%d/%d" % (l_, n): mx[l_] for l_ in lv}, ratio_h_over_2h=ratios,
                ratio_finest=ratios["%d/%d" % (lv[0], lv[1])],
                rule="u(lam) = u_c + lam (u_{c+%d} - u_c); max_k |D3 f| / (h^3 |f|) at h = l/%d, l in %s" % (
                    LINE_C, n, list(lv)))


def aux(a):
    fp = os.path.join(a.out, "aux", "json", "aux_%s_%s.json" % (a.case, a.flux))
    if ol.done(fp):
        say("aux %s %s: done" % (a.case, a.flux))
        return 0
    FS, NJ, jax, case, RF = ol.wire(a.case)
    import jax.numpy as jnp
    from integrators.baseline import rk3 as RK
    out = dict(case=a.case, flux_variant=a.flux, commit=ol.git_commit(), job=os.environ.get("SLURM_JOB_ID"),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), census_thresholds=list(CENSUS))
    uc = case.ref_state(C0)
    states = {"c0": case.u0, "c100": uc}
    arm = "%s_prod" % a.flux
    out["install_flux"] = install_arm(case, jax, uc, arm)
    step0 = RK.make_rk3(case.prob._f, jit=jax.jit)     # the arm's flux + production limiter: the line end u_{c+8}
    ue = uc
    for _ in range(4 * LINE_C):
        ue = step0(ue, case.h / 4)
    Z = case.R31.Z
    if getattr(Z.L, "jnp", None) is None:
        Z.L.jnp = Z.jnp
    fc = jax.jit(Z.L.make_counted(case.cx.ops.RC))
    f = case.prob._f
    nrm = lambda x: float(jnp.linalg.norm(x))                                  # noqa: E731
    fprod = {k: f(v) for k, v in states.items()}
    out["production"] = {k: dict(interp_count=float(fc(v)[1][0]), flux_limiter_sum=float(fc(v)[1][1]))
                         for k, v in states.items()}
    out["line_production"] = line_smoothness(f, uc, ue, nrm)
    say("aux %s %s production: %s; line %s" % (a.case, a.flux, out["production"], out["line_production"]))
    ol.wjson(fp, out)
    out["sp"] = {}
    for i, sig in enumerate(SIGMAS_AUX):
        if i == 0:
            out["install_sp"] = SP.install(case, jax, jnp, sig, u_at=uc)
        else:
            SP.reset(case, jax, jnp, sigma=sig)
        r = dict(sigma=sig)
        for k, v in states.items():
            fv = f(v)
            r[k] = dict(rel_change_of_f=float(jnp.linalg.norm(fv - fprod[k]) / jnp.linalg.norm(fprod[k])),
                        finite=bool(jnp.all(jnp.isfinite(fv))), count_theta_lt_1=float(fc(v)[1][0]),
                        flux_limiter_sum=float(fc(v)[1][1]))
        r["line"] = line_smoothness(f, uc, ue, nrm)
        out["sp"][repr(sig)] = r
        say("aux %s %s sigma %g: %s" % (a.case, a.flux, sig, json.dumps(r)[:500]))
        ol.wjson(fp, out)
    cen = {}
    for thr in CENSUS:
        SP.reset(case, jax, jnp, sigma=0.5, census=thr)
        cen[repr(thr)] = {k: float(fc(v)[1][0]) for k, v in states.items()}
    out["census_faces_min_margin_below"] = cen
    out["n_face_values"] = int(2 * 3 * uc[0].size)
    out["complete"] = True
    ol.wjson(fp, out)
    say("aux %s %s census: %s" % (a.case, a.flux, cen))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("aux", "march", "pos", "ladder"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--case", required=True, choices=CASES)
    ap.add_argument("--arm", default=None, choices=sorted(ARMS))
    ap.add_argument("--flux", default=None, choices=("soft", "lf0"))
    a = ap.parse_args(argv)
    if a.cmd == "aux" and not a.flux:
        ap.error("aux needs --flux")
    if a.cmd != "aux" and not a.arm:
        ap.error("%s needs --arm" % a.cmd)
    try:
        return {"aux": aux, "march": march, "pos": pos, "ladder": ladder}[a.cmd](a)
    except Exception as ex:                           # noqa: BLE001
        print("FAILED %s: %s\n%s" % (a.cmd, ex, traceback.format_exc()), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
