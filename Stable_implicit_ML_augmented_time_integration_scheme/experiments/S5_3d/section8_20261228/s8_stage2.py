"""s8_stage2.py -- Section 8 spec (28 Dec 2026), STAGE 2 (spec section 5): calibration at t = 0 for d = 2 and d = 3, and the
d = 2 pilot (5.1).  ONE GPU job (s8_stage2_job.slurm); ADDITIVE (new file; every numerical piece is an existing function:
pa_ctx_s8 -> pa_ctx / pa_spec / lk_ctx / e6_core, s8_linear, s8_herm31new, pa_run.scheme_checked, march3, ts_spec).

CASES  the viscous Taylor-Green family of the Johnsen A case (pa_ctx_s8): d = 3 64^3 on [0, 2 pi)^3, d = 2 64^2 on the slab.
CALIBRATION (5.3, 5.4)  at u(0), per unit coefficient (the Jacobians are linear in lambda0 and in mu: K = lambda0 (T/T0)^3,
       constant mu), by ts_spec.power_ritz2 (the Part B spectral records' rule: power iteration with the 2-vector
       Rayleigh-Ritz estimate, stop at relative residual <= 1e-6) + Arnoldi m = 60 (max |theta|) as a cross-check + the
       60-iteration plain power value (pa_ctx.rho_heat's rule, the A family's D measurement) as a record.
         rho(L_lambda0) / lambda0  : L_lambda0 v = ops._jG(u0, v) (the locked L3D's apply), context at lambda0 = 1
         rho(L_mu) / mu            : L_mu v = jvp of the viscous-only residual (s8_linear.LinOps.V), context at mu = 1
         d = 2: the start vector is z-uniform (the slab's state and every tangent stay z-uniform); the full-space value is
         recorded beside it.  d = 3 also: the constant-law conduction row of Table 6(b) (K = lambda0 constant).
       dt_max = the step at Courant number 0.3165, Courant = dt max(|u| + c)(u0) / dx (5.2): dt_max = 0.3165 dx / s0.
       Viscous family: mu(D) = D / (dt_max rho(L_mu)/mu), D in {0.01, 2, 10, 50}; the FIXED lambda0 of the family is
       the conduction family's level D = 10 value (Table 6(b): 4.72 = the conduction D = 10 coefficient for d = 3; 7.08
       = 3/2 x 4.72 for d = 2): lambda0_fix = 10 / (dt_max rho(L_lambda0)/lambda0) -- the inferred rule, declared.
       Conduction family (d = 3, no new runs): lambda0(D) = D / (dt_max rho(L_lambda0)/lambda0); constant law D = 10.
       Every coefficient is compared with Table 6(b); |rel diff| > 2 % is flagged (report and continue: the calibrated
       values are used).
       t_f = min(8, 1/(d nu)), nu = mu / rho0 (rho0 = 1).  Rungs (5.2): Courant 0.6 ... 0.028; N = ceil(t_f s0 / (dx C)),
       dt = t_f / N (lands on t_f exactly; the rung's Courant <= C); a rung with N < 20 is not run (not_run_N_below_20).
SOLVE COST (spec 2, on the L40S)  c_f = one f; one shifted solve (I - g dt L) y = b per part (lambda0, mu, lambda0+mu), real
       g = 0.3 and complex g = 0.2 + 0.15 i, dt = dt_max and 10 dt_max, at the D = 0.01 viscous coefficients: wall, c_k
       = wall / c_f, GMRES iterations (momentum, energy), true relative residual of the full operator.
PILOT (5.1)  d = 2, viscous level D = 0.01, HERM(3,1) NEW version (s8_herm31new piece rule switch ON) with L = L_lambda0 +
       L_mu (pa_ctx_s8.herm_scheme_s8 via pa_run.scheme_checked: production-options check, live lock settings, the
       hermlocked_rec recorder), t 0 -> t_f, start 'ramp1d' (march3), at the THREE COARSEST rungs (Courant 0.6, 0.45,
       0.3165 = dt_max; the steps where a temporal error is largest -- declared choice).
       Reference: SSP-RK3 (pa_run.rk3_stepper) at h = min(dt_finest/4, 0.8 sqrt 3 / lambda_max(J(u0))) (pa_run's rule;
       dt_finest = the Courant 0.028 rung) on the t_f grid, and at h/2; floor = (8/7) |u_h - u_h/2| / |u_h/2| (RK3 order 3).
       Errors: relative l2 and l-infinity of the full state at t_f against u_h/2, and the floor.
       VERDICT (spec 5.1): 'at the floor' at a step when err_l2 <= 3 x floor_l2 (the spec's own '3 x reference floor'
       margin, 4.5); at the floor at all three -> STOP (reported in report/pilot_verdict.json).
Phases:  <py> -B s8_stage2.py stage|pool|table|errors --out RUN           (parent / CPU)
         <py> -B s8_stage2.py calib|solvecost|herm|ref --out RUN --task T   (children)
Test switches (laptop only; refused inside Slurm): S8_TEST_NSCALE (grid factor), S8_TEST_TEND (t_f), S8_TEST_MAXIT."""
import argparse
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
PAD = os.path.join(S5, "paper_anchored_herm_20261206")
for _d in (os.path.join(SI, "integrators", "rhs"), os.path.join(S5, "hermlocked"), os.path.join(S5, "lecoanet_kh2d"),
           os.path.join(S5, "code"), PAD, HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
if SI not in sys.path:
    sys.path.insert(0, SI)

PY = sys.executable
COURANT = (0.6, 0.45, 0.3165, 0.22, 0.158, 0.11, 0.079, 0.056, 0.04, 0.028)
C_MAX = 0.3165
LEVELS = (0.01, 2.0, 10.0, 50.0)
MIN_STEPS = 20
PILOT_RUNGS = (0, 1, 2)
PILOT_LEVEL = 0.01
PILOT_PART = "lambda0+mu"
FLOOR_FACTOR = 3.0
PAPER = {  # Table 6(b) (spec 5.4)
    ("viscous", 3): dict(mu=(2.36e-3, 0.472, 2.36, 11.8), lambda0=4.72),
    ("viscous", 2): dict(mu=(3.54e-3, 0.708, 3.54, 17.7), lambda0=7.08),
    ("conduction", 3): dict(lambda0=(4.72e-3, 0.944, 4.72, 23.6)),
    ("conduction_const", 3): dict(lambda0=4.71),
}
REL_FLAG = 0.02
CALIB_TASKS = ("2:R", "3:R", "3:C")
STEP_KEYS = ("t", "h", "npass", "passes_step", "substep_fallback", "fallback_reason", "stop", "status", "kind", "q",
             "rate", "nsub", "depth", "start", "n_f", "n_J", "n_H", "n_L", "n_S", "n_S_real", "n_S_cplx", "cost_C",
             "n_rampsteps", "wall_s", "exit_acted", "attempt_skipped")


def say(m):
    print("[s8_stage2 %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(o, fh, indent=1, default=lambda v: (float(v) if hasattr(v, "__float__") else str(v)))
    os.replace(tmp, p)


def rjson(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def _test(name, cast, default):
    v = os.environ.get(name)
    if v and os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("s8_stage2: %s is a laptop-test switch; refused inside Slurm" % name)
    return cast(v) if v else default


N_SCALE = _test("S8_TEST_NSCALE", float, 1.0)
T_TEST = _test("S8_TEST_TEND", float, None)
MAXIT = _test("S8_TEST_MAXIT", int, 4000)
TOL = 1e-6
DEADLINE = float(os.environ.get("S8_DEADLINE", "0") or 0)    # epoch s: children stop cleanly (status wall_limit)


class WallLimit(Exception):
    pass


def _deadline():
    if DEADLINE and time.time() > DEADLINE:
        raise WallLimit("job deadline reached (S8_DEADLINE)")


def t_final(d, mu):
    t = min(8.0, 1.0 / (int(d) * float(mu)))
    return T_TEST if T_TEST else t


def rungs(d, mu, s0, dx):
    tf = t_final(d, mu)
    out = []
    for i, c in enumerate(COURANT):
        nom = tf * s0 / (dx * c)
        n = int(math.ceil(nom - 1e-9))
        dt = tf / n
        out.append(dict(i=i, courant=c, N=n, N_nominal=nom, dt=dt, courant_actual=dt * s0 / dx, t_f=tf,
                        status=("run" if n >= MIN_STEPS else "not_run_N_below_20")))
    return out


# ------------------------------------------------------------------------------------------------ stage (CPU)
def stage(a):
    import lk_valid as LV
    res = dict(ok=True, why=[])
    ho = LV.herm_opts_record(os.environ.get("PA_HERM_OPTS_SRC", LV.HERM_OPTS_SRC))
    if not ho and not os.environ.get("PA_TEST_NO_OPTS"):
        res["ok"] = False
        res["why"].append("no production locked-HERM scheme_options record")
    elif ho:
        wjson(os.path.join(a.out, "inputs", "herm_scheme_options.json"), ho)
    wjson(os.path.join(a.out, "checks", "stage.json"), res)
    say("stage %s %s" % ("OK" if res["ok"] else "REFUSED", res["why"]))
    if res["ok"]:
        wjson(os.path.join(a.out, "done", "phase_stage.json"), dict(ok=True))
    return 0 if res["ok"] else 2


# ------------------------------------------------------------------------------------------------ calibration child
def _dot(jnp):
    return lambda x, y: float(jnp.real(jnp.vdot(x, y)))


def _rvec(np, jnp, shape, seed, zuniform):
    v = np.random.default_rng(seed).standard_normal(shape)
    if zuniform:
        v = np.repeat(v[..., :1], shape[-1], axis=-1)
    return jnp.asarray(v)


def _est(TS, np, jnp, A, shape, seed, zu, maxit):
    dot = _dot(jnp)
    Ac = TS.Counted(A, "A")
    t1 = time.time()
    p = TS.power_ritz2(Ac, _rvec(np, jnp, shape, seed, zu), dot, maxit, TOL)
    ar = TS.arnoldi(Ac, _rvec(np, jnp, shape, seed + 1, zu), 60, dot)
    mx = max(abs(complex(z)) for z in ar["ritz"])
    v = _rvec(np, jnp, shape, seed + 2, zu)
    lam = 0.0
    for _ in range(60):                                   # pa_ctx.rho_heat's plain 60-iteration rule (record)
        w = Ac(v)
        nw = float(jnp.linalg.norm(w))
        lam = nw / float(jnp.linalg.norm(v))
        v = w / nw
    return dict(rho=p["rho"], theta_re=p["theta_re"], theta_im=p["theta_im"], iters=p["iters"], relres=p["relres"],
                converged=p["converged"], arnoldi_max_abs=mx, power_over_arnoldi=(p["rho"] / mx if mx else None),
                plain60=lam, matvecs=Ac.n, wall_s=time.time() - t1, z_uniform=bool(zu), seed=seed, tol=TOL,
                maxit=maxit, history=p["history"][-6:])


def calib(a):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import pa_ctx_s8 as X8
    import s8_linear as SL
    import ts_spec as TS
    d, law = a.task.split(":")
    d = int(d)
    w0 = time.time()
    lam0, mu = 1.0, 1.0
    cx = X8.make_ctx(d, lam0, mu, h=1.0, n_scale=N_SCALE, law=law)
    u0 = cx.S.u
    s0 = X8.smax0(cx)
    dx = X8.dx_min(cx)
    rec = dict(task=a.task, d=d, law=law, per_unit_at=dict(lambda0=lam0, mu=mu), s0=s0, dx=dx,
               dt_max=C_MAX * dx / s0, ic_check=X8.ic_check(np, cx), grid=cx.info["grid"], dxs=cx.info["dx"],
               K=cx.info["K"], mu_rule=cx.info["mu_rule"], build_s=time.time() - w0, n_scale=N_SCALE)
    rec["ic_ok"] = all(v <= 1e-12 for v in rec["ic_check"].values())
    prob = SL.make_prob(cx, "lambda0")
    lin = SL.LinOps(prob)
    G = lambda v: lin.G(u0, v)                                                           # noqa: E731
    V = lambda v: lin.V(u0, v)                                                           # noqa: E731
    jax.block_until_ready(G(u0))
    jax.block_until_ready(V(u0))
    zu = d == 2
    rec["L_lambda0"] = _est(TS, np, jnp, G, u0.shape, 7101, zu, MAXIT)
    if law == "R":
        rec["L_mu"] = _est(TS, np, jnp, V, u0.shape, 7201, zu, MAXIT)
    if d == 2:
        rec["L_lambda0_fullspace"] = _est(TS, np, jnp, G, u0.shape, 7301, False, MAXIT)
        if law == "R":
            rec["L_mu_fullspace"] = _est(TS, np, jnp, V, u0.shape, 7401, False, MAXIT)
    rec["rho_lambda0_per_unit"] = rec["L_lambda0"]["rho"] / lam0
    rec["rho_mu_per_unit"] = rec["L_mu"]["rho"] / mu if law == "R" else None
    rec["wall_s"] = time.time() - w0
    rec["device"] = str(jax.devices()[0])
    wjson(os.path.join(a.out, "calib", "calib_d%d_%s.json" % (d, law)), rec)
    say("calib %s: s0 %.6g dx %.6g dt_max %.6g rho_l0 %.6g (conv %s) rho_mu %s" % (
        a.task, s0, dx, rec["dt_max"], rec["rho_lambda0_per_unit"], rec["L_lambda0"]["converged"],
        rec["rho_mu_per_unit"]))
    return 0 if rec["ic_ok"] else 3


# ------------------------------------------------------------------------------------------------ table (CPU)
def _flag(val, paper):
    rd = val / paper - 1.0
    return dict(calibrated=val, paper=paper, rel_diff=rd, flag_gt_2pct=bool(abs(rd) > REL_FLAG))


def table(a):
    out = dict(rows=[], rungs=[], flags=[], rule_lambda0_fixed="lambda0_fix = 10 / (dt_max rho(L_lambda0)/lambda0) "
               "(the conduction level D = 10; inferred from Table 6(b), declared)")
    cal = {t: rjson(os.path.join(a.out, "calib", "calib_d%s_%s.json" % tuple(t.split(":")))) for t in CALIB_TASKS}
    miss = [t for t, v in cal.items() if not v]
    if miss:
        wjson(os.path.join(a.out, "report", "coefficients.json"), dict(ok=False, missing=miss))
        return 4
    coef = {}
    for d in (3, 2):
        c = cal["%d:R" % d]
        dtm, rl, rm = c["dt_max"], c["rho_lambda0_per_unit"], c["rho_mu_per_unit"]
        pv = PAPER[("viscous", d)]
        lam_fix = 10.0 / (dtm * rl)
        f = _flag(lam_fix, pv["lambda0"])
        out["rows"].append(dict(family="viscous", d=d, coefficient="lambda0 (fixed)", D="10 (conduction rule)", **f))
        if f["flag_gt_2pct"]:
            out["flags"].append("viscous d=%d lambda0 fixed: %.4g vs paper %.4g (%+.2f %%)" % (
                d, lam_fix, pv["lambda0"], 100 * f["rel_diff"]))
        for D, mp in zip(LEVELS, pv["mu"]):
            mu = D / (dtm * rm)
            f = _flag(mu, mp)
            tf = t_final(d, mu)
            out["rows"].append(dict(family="viscous", d=d, coefficient="mu", D=D, t_f=tf,
                                    t_f_paper=min(8.0, 1.0 / (d * mp)), **f))
            if f["flag_gt_2pct"]:
                out["flags"].append("viscous d=%d D=%g mu: %.4g vs paper %.4g (%+.2f %%)" % (d, D, mu, mp,
                                                                                         100 * f["rel_diff"]))
            coef["%d:%g" % (d, D)] = dict(d=d, D=D, mu=mu, lambda0=lam_fix, t_f=tf, dt_max=dtm)
            for r in rungs(d, mu, c["s0"], c["dx"]):
                out["rungs"].append(dict(d=d, D=D, mu=mu, **r))
    c3 = cal["3:R"]
    for D, lp in zip(LEVELS, PAPER[("conduction", 3)]["lambda0"]):
        lam = D / (c3["dt_max"] * c3["rho_lambda0_per_unit"])
        f = _flag(lam, lp)
        out["rows"].append(dict(family="conduction (T/T0)^3", d=3, coefficient="lambda0", D=D, **f))
        if f["flag_gt_2pct"]:
            out["flags"].append("conduction d=3 D=%g lambda0: %.4g vs paper %.4g (%+.2f %%)" % (D, lam, lp,
                                                                                            100 * f["rel_diff"]))
    cc = cal["3:C"]
    lam = 10.0 / (cc["dt_max"] * cc["rho_lambda0_per_unit"])
    f = _flag(lam, PAPER[("conduction_const", 3)]["lambda0"])
    out["rows"].append(dict(family="conduction constant", d=3, coefficient="lambda0", D=10.0, **f))
    if f["flag_gt_2pct"]:
        out["flags"].append("conduction constant d=3 D=10 lambda0: %.4g vs paper 4.71 (%+.2f %%)" % (
            lam, 100 * f["rel_diff"]))
    kept = {}
    for r in out["rungs"]:
        k = "d=%d D=%g" % (r["d"], r["D"])
        kept[k] = kept.get(k, 0) + int(r["status"] == "run")
    out["rungs_kept"] = kept
    out["calib"] = {t: {k: v for k, v in cal[t].items() if k in ("s0", "dx", "dt_max", "rho_lambda0_per_unit",
                                                                 "rho_mu_per_unit", "grid", "ic_ok")} for t in cal}
    out["coefficients"] = coef
    out["ok"] = True
    wjson(os.path.join(a.out, "report", "coefficients.json"), out)
    import csv
    with open(os.path.join(a.out, "report", "rungs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out["rungs"][0].keys()))
        w.writeheader()
        w.writerows(out["rungs"])
    say("table: flags %s; rungs kept %s" % (out["flags"], kept))
    return 0


def coefs(out, d, D):
    c = (rjson(os.path.join(out, "report", "coefficients.json"), {}) or {}).get("coefficients", {}).get("%d:%g" % (d, D))
    if not c:
        raise SystemExit("s8_stage2: no calibrated coefficients for d=%d D=%g (table phase first)" % (d, D))
    return c


# ------------------------------------------------------------------------------------------------ solve cost child
def solvecost(a):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import pa_ctx_s8 as X8
    import s8_linear as SL
    d = int(a.task)
    c = coefs(a.out, d, PILOT_LEVEL)
    cx = X8.make_ctx(d, c["lambda0"], c["mu"], n_scale=N_SCALE)
    u0 = cx.S.u
    dtm = C_MAX * X8.dx_min(cx) / X8.smax0(cx)
    v = jnp.asarray(np.random.default_rng(3).standard_normal(u0.shape)) * jnp.asarray(cx.norm_weights) ** -1 * 1e-3
    if d == 2:
        v = jnp.repeat(v[..., :1], u0.shape[-1], axis=-1)
    probs = {p: SL.make_prob(cx, p) for p in SL.LINEAR_PARTS}
    Ls = {p: probs[p].Lmake(u0) for p in SL.LINEAR_PARTS}
    lin = SL.LinOps(probs["lambda0"])
    full = {"lambda0": lambda w: lin.G(u0, w), "mu": lambda w: lin.V(u0, w),
            "lambda0+mu": lambda w: lin.G(u0, w) + lin.V(u0, w)}
    pf = probs["lambda0"]
    jax.block_until_ready(pf.f(u0, 0.0))
    tf = []
    for _ in range(21):
        t1 = time.perf_counter()
        jax.block_until_ready(pf.f(u0, 0.0))
        tf.append(time.perf_counter() - t1)
    c_f = sorted(tf)[10]
    rows = []
    for dtf in (1.0, 10.0):
        dt = dtf * dtm
        for gname, g in (("real", 0.3), ("complex", complex(0.2, 0.15))):
            for p in SL.LINEAR_PARTS:
                L, pr = Ls[p], probs[p]
                L.solve(g, v, dt)
                pr.solves = []
                walls = []
                for _ in range(5):
                    t1 = time.perf_counter()
                    y, its = L.solve(g, v, dt)
                    jax.block_until_ready(y)
                    walls.append(time.perf_counter() - t1)
                r = pr.solves[-1]
                res = (y - g * dt * full[p](y)) - v
                rel = float(jnp.linalg.norm(res) / jnp.linalg.norm(v))
                rows.append(dict(dt_over_dtmax=dtf, g=gname, part=p, wall_s=sorted(walls)[2], c_k=sorted(walls)[2] / c_f,
                                 its_total=int(its), mom_its=r.get("mom_its"), energy_its=r.get("energy_its",
                                                                                                 r.get("vcycles")),
                                 rel_residual_full=rel))
    for r in rows:
        b = [x for x in rows if x["dt_over_dtmax"] == r["dt_over_dtmax"] and x["g"] == r["g"] and x["part"] == "lambda0"][0]
        r["ratio_to_lambda0"] = r["wall_s"] / b["wall_s"]
    import jaxfluids_heat as JH
    wjson(os.path.join(a.out, "calib", "solvecost_d%d.json" % d), dict(
        d=d, coef=c, dt_max=dtm, c_f_s=c_f, rows=rows, solve_tol=JH.SOLVE_TOL, device=str(jax.devices()[0])))
    say("solvecost d=%d: c_f %.4g s; %s" % (d, c_f, [(r["part"], r["g"], r["dt_over_dtmax"], round(r["c_k"], 1),
                                                     r["its_total"]) for r in rows]))
    return 0 if all(r["rel_residual_full"] <= 1e-9 for r in rows) else 3


# ------------------------------------------------------------------------------------------------ pilot children
def tdir(out, t):
    k, x = t.split(":")
    return os.path.join(out, "pilot", ("herm_rung%s" % x) if k == "herm" else ("ref_%s" % x))


def _pilot_ctx(a, h=None, flux_d=None):
    import pa_ctx_s8 as X8
    c = coefs(a.out, 2, PILOT_LEVEL)
    cx = X8.make_ctx(2, c["lambda0"], c["mu"], n_scale=N_SCALE, h=h, flux_d=flux_d)
    return cx, c


def _diag(jnp, U, g):
    rho = U[0]
    vx, vy, vz = U[1] / rho, U[2] / rho, U[3] / rho
    p = (g - 1.0) * (U[4] - 0.5 * rho * (vx * vx + vy * vy + vz * vz))
    out = dict(rho_min=float(jnp.min(rho)), p_min=float(jnp.min(p)), finite=bool(jnp.all(jnp.isfinite(U))),
               ke_mean=float(jnp.mean(0.5 * rho * (vx * vx + vy * vy + vz * vz))))
    out["admissible"] = bool(out["finite"] and out["rho_min"] > 0 and out["p_min"] > 0)
    return out


def child_herm(a, x, d):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import pa_ctx_s8 as X8
    import pa_run as PR
    from integrators.scheme import march3
    cx, c = _pilot_ctx(a)
    s0, dx = X8.smax0(cx), X8.dx_min(cx)
    rg = rungs(2, c["mu"], s0, dx)[int(x)]
    hook = X8.install_pa_run_hook(PILOT_PART, piece_exit=True)
    sch, prob, diff, live = PR.scheme_checked(a, cx)
    meta = dict(task="herm:%s" % x, case=cx.cid, d=2, D=PILOT_LEVEL, coef=c, rung=rg, s0=s0, dx=dx, part=PILOT_PART,
                piece_exit=dict(sch.s8_piece), hook=hook, options_diff=diff, live=live, info=cx.info,
                ic_check=X8.ic_check(np, cx), h_rk3=float(cx.S.h_rk3), flux_d=cx.flux_d,
                scheme="HERM(3,1) NEW (locked lock 6 + piece exit test ON), exit rule ON on full steps",
                metric_version=PR.metric_version())
    wjson(os.path.join(d, "meta.json"), meta)
    if diff:
        wjson(os.path.join(d, "fail.json"), dict(why="scheme options differ from the production record", diff=diff))
        return 2
    if not live.get("ok"):
        wjson(os.path.join(d, "fail.json"), dict(why="live lock settings wrong", live=live))
        return 7
    if not sch.s8_piece.get("on"):
        wjson(os.path.join(d, "fail.json"), dict(why="piece exit switch not on"))
        return 2
    dt, tf = float(rg["dt"]), float(rg["t_f"])
    g = float(cx.gas[0])
    steps_f = open(os.path.join(d, "steps.jsonl"), "a", buffering=1)
    series = open(os.path.join(d, "series.jsonl"), "a", buffering=1)
    box = dict(n=0, every=max(1, int(rg["N"]) // 80))
    w0 = time.time()

    def on_start(S, srecs):
        for r_ in srecs:
            steps_f.write(json.dumps({k: r_.get(k) for k in STEP_KEYS}, default=str) + "\n")

    def on_step(S, rec, u_prev):
        steps_f.write(json.dumps({k: rec.get(k) for k in STEP_KEYS}, default=str) + "\n")
        box["n"] += 1
        _deadline()
        if box["n"] % box["every"] == 0:
            r = dict(t=float(S["t"]), n=box["n"], wall=time.time() - w0, **_diag(jnp, S["u"], g))
            series.write(json.dumps(r) + "\n")
            if not r["admissible"]:
                raise RuntimeError("inadmissible state at t %.5f: %s" % (r["t"], r))
    status, res, err = "running", None, None
    try:
        res = march3.march(sch, cx.S.u, 0.0, dt, tf, start="ramp1d", on_start=on_start, on_step=on_step)
        status = res["status"]
    except WallLimit as ex:
        status, err = "wall_limit", str(ex)
    except RuntimeError as ex:
        status, err = "failed", "%s: %s" % (type(ex).__name__, ex)
    steps_f.close()
    series.close()
    wall = time.time() - w0
    if res is not None and status in ("ok", "ok_halved"):
        np.save(os.path.join(d, "state_tf.npy"), np.asarray(res["u"]))
    rec_ok = _records(sch, d, status, cx, meta)
    steps = [json.loads(l) for l in open(os.path.join(d, "steps.jsonl"))]
    full = [s for s in steps if not s.get("start")]
    summ = dict(n_records=len(steps), n_full_steps=len(full),
                mean_passes=(sum(float(s.get("npass") or 0) for s in full) / len(full)) if full else None,
                n_fallback=sum(1 for s in full if s.get("substep_fallback")),
                max_depth=max([int(s.get("depth") or 0) for s in full] or [0]),
                totals={k: sum(float(s.get(k) or 0) for s in steps) for k in ("n_f", "n_J", "n_H", "n_L", "n_S",
                                                                                "n_S_real", "n_S_cplx", "cost_C")})
    end = dict(status=status, err=err, t_reached=(res or {}).get("t"), dt=dt, N=rg["N"], t_f=tf, wall_s=wall,
               fail_reason=(res or {}).get("fail_reason"), halvings=(res or {}).get("halvings"),
               s8_piece=dict(sch.s8_piece), s8_piece_log_n=len(sch.s8_piece_log), records_written=rec_ok,
               counters=dict(getattr(sch.cnt, "d", {}) or {}), summary=summ, peak_bytes=PR.peak_bytes(),
               utc=time.strftime("%FT%TZ", time.gmtime()), exit_rule="ON", piece_exit="ON")
    with open(os.path.join(d, "piece_exit_log.jsonl"), "w") as fh:
        for r in sch.s8_piece_log:
            fh.write(json.dumps(r, default=str) + "\n")
    wjson(os.path.join(d, "end.json"), end)
    say("herm %s: %s t %s wall %.0f s piece %s" % (x, status, end["t_reached"], wall, end["s8_piece"]))
    return 0 if status in ("ok", "ok_halved") else 4


def _records(sch, d, status, cx, meta):
    """the hermlocked_rec tables of the run (hl_tables formats = pa_run.write_records', with this case's fields)"""
    try:
        import hl_tables as T
        import pa_run as PR
        hd = os.path.join(d, "hl_records")
        os.makedirs(hd, exist_ok=True)
        m = dict(run="%s_rung%s" % (cx.cid, meta["rung"]["i"]), counted_steps=None,
                 run_fields=dict(case_code="PA_%s" % cx.cid, dimension="2d slab", grid="x".join(
                     str(v) for v in cx.info["grid"]), arm="herm31new_%s" % PILOT_PART, exit_rule="on",
                     status=status, metric_version=PR.metric_version()))
        with open(os.path.join(hd, "hl_rec.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(meta=m, rec=T.export(sch.hl_rec)), fh, default=str)
        T.write(hd, T.build(sch.hl_rec, m, None), extra_json=dict(status=status, priced="no",
                                                                  metric_version=PR.metric_version()))
        return True
    except Exception as ex:  # noqa: BLE001
        with open(os.path.join(d, "records_error.txt"), "w") as fh:
            fh.write("%s: %s\n" % (type(ex).__name__, ex))
        return False


def child_ref(a, leg, d):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import pa_ctx_s8 as X8
    import pa_run as PR
    import lk_ctx as LC
    cx, c = _pilot_ctx(a)
    s0, dx = X8.smax0(cx), X8.dx_min(cx)
    rg = rungs(2, c["mu"], s0, dx)
    tf = rg[0]["t_f"]
    h = min(rg[-1]["dt"] / 4.0, 0.8 * math.sqrt(3.0) / float(cx.lambda_max))
    n = int(math.ceil(tf / h - 1e-9)) * (2 if leg == "h2" else 1)
    dt = tf / n
    meta = dict(task="ref:%s" % leg, leg=leg, dt=dt, n_steps=n, t_f=tf, lambda_max=cx.lambda_max, coef=c,
                rule="h = min(dt_finest/4, 0.8 sqrt 3 / lambda_max(J(u0))) on the t_f grid; h2 = h/2 (pa_run's rule)",
                scheme="SSP-RK3 (pa_run.rk3_stepper)", info=cx.info, ic_check=X8.ic_check(np, cx))
    wjson(os.path.join(d, "meta.json"), meta)
    step = PR.rk3_stepper(jax, jnp, cx, dt, False)
    U = cx.S.u
    g = float(cx.gas[0])
    w0 = time.time()
    for k in range(1, n + 1):
        U = step(U)
        if k % 500 == 0 and DEADLINE and time.time() > DEADLINE:
            wjson(os.path.join(d, "fail.json"), dict(k=k, why="wall_limit (S8_DEADLINE)"))
            return 4
        if k % 2000 == 0:
            lam = LC.lambda_max(cx.ops, U, npower=20)
            with open(os.path.join(d, "lambda.jsonl"), "a") as fh:
                fh.write(json.dumps(dict(k=k, t=k * dt, lam=lam, cfl=dt * lam / math.sqrt(3.0))) + "\n")
            if dt * lam / math.sqrt(3.0) > 1.0:
                wjson(os.path.join(d, "fail.json"), dict(k=k, why="dt lambda_max / sqrt 3 = %.3f > 1" %
                                                         (dt * lam / math.sqrt(3.0))))
                return 4
        if k % max(1, n // 80) == 0 or k == n:
            r = dict(k=k, t=k * dt, wall=time.time() - w0, **_diag(jnp, U, g))
            with open(os.path.join(d, "series.jsonl"), "a") as fh:
                fh.write(json.dumps(r) + "\n")
            if not r["admissible"]:
                wjson(os.path.join(d, "fail.json"), dict(k=k, why="inadmissible", rec=r))
                return 4
    jax.block_until_ready(U)
    np.save(os.path.join(d, "state_tf.npy"), np.asarray(U))
    wjson(os.path.join(d, "end.json"), dict(status="ok", k=n, t=n * dt, wall_s=time.time() - w0,
                                            peak_bytes=PR.peak_bytes()))
    say("ref %s: %d steps dt %.4g wall %.0f s" % (leg, n, dt, time.time() - w0))
    return 0


def child(a):
    import lk_ctx as LC
    LC.enable_x64()
    k, x = a.task.split(":")
    d = tdir(a.out, a.task)
    os.makedirs(d, exist_ok=True)
    if os.path.isfile(os.path.join(d, "end.json")):
        return 0
    return child_herm(a, x, d) if k == "herm" else child_ref(a, x, d)


# ------------------------------------------------------------------------------------------------ errors (CPU)
def errors(a):
    import numpy as np
    pr = os.path.join(tdir(a.out, "ref:h2"), "state_tf.npy")
    ph = os.path.join(tdir(a.out, "ref:h"), "state_tf.npy")
    out = dict(rows=[], floor_factor=FLOOR_FACTOR)
    if not (os.path.isfile(pr) and os.path.isfile(ph)):
        out.update(ok=False, why="reference state missing")
        wjson(os.path.join(a.out, "report", "pilot_verdict.json"), out)
        return 4
    R = np.load(pr)[:5]
    Rh = np.load(ph)[:5]
    nr, ni = float(np.linalg.norm(R)), float(np.max(np.abs(R)))
    fl2 = (8.0 / 7.0) * float(np.linalg.norm(Rh - R)) / nr
    fli = (8.0 / 7.0) * float(np.max(np.abs(Rh - R))) / ni
    out.update(floor_l2=fl2, floor_linf=fli)
    at = []
    for i in PILOT_RUNGS:
        d = tdir(a.out, "herm:%d" % i)
        e = rjson(os.path.join(d, "end.json"), {}) or {}
        m = rjson(os.path.join(d, "meta.json"), {}) or {}
        p = os.path.join(d, "state_tf.npy")
        row = dict(rung=i, courant=(m.get("rung") or {}).get("courant"), dt=(m.get("rung") or {}).get("dt"),
                   N=(m.get("rung") or {}).get("N"), status=e.get("status", "missing"), s8_piece=e.get("s8_piece"),
                   mean_passes=(e.get("summary") or {}).get("mean_passes"),
                   n_fallback=(e.get("summary") or {}).get("n_fallback"), wall_s=e.get("wall_s"))
        if os.path.isfile(p):
            U = np.load(p)[:5]
            row.update(err_l2=float(np.linalg.norm(U - R)) / nr, err_linf=float(np.max(np.abs(U - R))) / ni)
            row["err_over_floor"] = row["err_l2"] / fl2 if fl2 > 0 else None
            row["at_floor"] = bool(row["err_l2"] <= FLOOR_FACTOR * fl2)
            at.append(row["at_floor"])
        else:
            row["at_floor"] = None
        out["rows"].append(row)
    out["all_three_at_floor"] = bool(len(at) == len(PILOT_RUNGS) and all(at))
    out["verdict"] = ("STOP (spec 5.1): the temporal error is at the reference floor at all three steps" if
                      out["all_three_at_floor"] else "not at the floor at every step (or a run missing): see rows")
    out["ok"] = True
    wjson(os.path.join(a.out, "report", "pilot_verdict.json"), out)
    say("errors: floor %.3e; %s; %s" % (fl2, [(r["rung"], r.get("err_l2"), r["at_floor"]) for r in out["rows"]],
                                         out["verdict"]))
    return 0


# ------------------------------------------------------------------------------------------------ pool (GPU parent)
def _launch(a, phase, task, frac, logname):
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % frac)
    log = os.path.join(a.out, "log", logname)
    os.makedirs(os.path.dirname(log), exist_ok=True)
    fh = open(log, "a")
    p = subprocess.Popen([PY, "-B", os.path.abspath(__file__), phase, "--task", task, "--out", a.out], env=env,
                         stdout=fh, stderr=subprocess.STDOUT, cwd=SI)
    return p, fh


def _wait_all(a, procs, tag):
    rcs = {}
    for t, (p, fh) in procs.items():
        rcs[t] = p.wait()
        fh.close()
    with open(os.path.join(a.out, "log", "children_rc.jsonl"), "a") as fh:
        fh.write(json.dumps(dict(group=tag, rc=rcs, utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")
    say("%s: %s" % (tag, rcs))
    return rcs


def pool(a):
    if not (rjson(os.path.join(a.out, "done", "phase_stage.json"), {}) or {}).get("ok"):
        if stage(a) != 0:
            return 2
    ser = os.environ.get("S8_SERIAL") == "1"                   # laptop: one light run at a time
    if not os.path.isfile(os.path.join(a.out, "report", "coefficients.json")):
        rc = {}
        procs = {}
        for t in CALIB_TASKS:
            procs[t] = _launch(a, "calib", t, 0.30, "calib_%s.log" % t.replace(":", "_"))
            if ser:
                rc.update(_wait_all(a, procs, "calib %s" % t))
                procs = {}
        rc.update(_wait_all(a, procs, "calib"))
        if any(v != 0 for v in rc.values()):
            return 3
        if table(a) != 0:
            return 3
    procs, rcs = {}, {}
    for dd in ("2", "3"):
        if not os.path.isfile(os.path.join(a.out, "calib", "solvecost_d%s.json" % dd)):
            procs[dd] = _launch(a, "solvecost", dd, 0.30, "solvecost_d%s.log" % dd)
            if ser:
                rcs.update(_wait_all(a, procs, "solvecost %s" % dd))
                procs = {}
    rcs.update(_wait_all(a, procs, "solvecost"))
    procs, prc = {}, {}
    pilots = ["herm:%d" % i for i in PILOT_RUNGS] + ["ref:h", "ref:h2"]
    for t in pilots:
        procs[t] = _launch(a, "child", t, 0.15, "pilot_%s.log" % t.replace(":", "_"))
        if ser:
            prc.update(_wait_all(a, procs, "pilot %s" % t))
            procs = {}
    prc.update(_wait_all(a, procs, "pilot"))
    erc = errors(a)
    ok = erc == 0 and all(v == 0 for v in prc.values())
    wjson(os.path.join(a.out, "done", "phase_pool.json"), dict(ok=ok, solvecost_rc=rcs, pilot_rc=prc, errors_rc=erc))
    return 0 if ok else 4


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("stage", "pool", "calib", "table", "solvecost", "child", "errors"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    return dict(stage=stage, pool=pool, calib=calib, table=table, solvecost=solvecost, child=child,
                errors=errors)[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
