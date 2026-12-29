"""s8_stage3.py -- Section 8 spec (28 Dec 2026), STAGE 3 (spec section 6, d = 2 production), with Sanaa's decisions of 28 Dec
(DECISIONS_20261228_AS_PASTED.md, NEW_HERM31_AND_STARTUP_AS_PASTED.md).  ADDITIVE (new file); every numerical piece is an
existing function: pa_ctx_s8 (the viscous Taylor-Green family, d = 2 slab 64^2), s8_linear (L_lambda0, L_lambda0 + L_mu),
s8_herm31new (the new HERM(3,1) piece rule, Section 7.4; the HERM(1,2) start-up ramp levels), s8_methods (SBDF4, SBDF5,
Adams-Pade 5 variant i), integrators.baseline.ark4 (ARK4), pa_run (scheme_checked, rk3_stepper), prices3d (c_k), ts_spec
(power_ritz2), s8_stage2 (rungs, t_f, records helpers).

ONE JOB PER LINEAR PART (env S8_PART = 'lambda0' | 'lambda0+mu'; each job its own OUT).  Cases: d = 2 viscous family, D = 2,
10, 50 (D = 0.01 DROPPED in 2-D, Sanaa 28 Dec), constant mu from the Stage 2 calibration (report/coefficients.json of job
35030090, staged with its sha256), lambda0 = 7.08 (decision), t_f = min(8, 1/(2 nu)).  Rungs: Courant 0.6 ... 0.028 (spec
5.2), N = ceil(t_f s0 / (dx C)), dt = t_f / N; N < 20 -> row not_run_N_below_20.
Methods: HERM(3,1) NEW (lock 6 + Section 7.4 piece rule, switch ON, tol_p = 1e-7 by the preset's own override, full step
3e-10, exit rule ON, B = 19), Adams-Pade 5 (i) = Pade(3,4), SBDF4, SBDF5, ARK4.  ARK5: DROPPED (failed the spec 1.5(b)
1-D heat slope test; rule 1.5: not run further) -> rows not_run_failed_verification.  The multistep methods start from the
HERM(1,2) ramp (s8_herm31new.ramp_levels on the locked scheme of the SAME linear part; one ramp per (case, rung, part),
saved, shared by SBDF4 / SBDF5 / Adams-Pade); start-up work outside C.  Implicit stages: GMRES + HERM's multigrid (energy
row) / the momentum-block FFT preconditioner (s8_linear), tolerance S5_SOLVE_TOL = 1e-12 (checked by the job script).
Reference per case: SSP-RK3 at h = min(dt_finest/4, 0.8 sqrt 3 / lambda_max(J(u0))) and h/2 (Stage 2's rule); floor =
(8/7) |u_h - u_h/2| / |u_h/2|.
c_k (spec 0.6): prices3d.build_price_table on THIS node, ALONE on the card before any run starts, at u(0) of the case and
dt = dt_max, with the run's linear part: one warm call, 3 rounds x 11 synchronised calls, median of round medians; solves
split t = a + b k (a = per-solve overhead, b = one GMRES iteration) by least squares over dt x 0.25, 1, 4, 16 at the
real shift G1 and the complex shift G2; set-up of a new shift on a new L timed apart.  C = sum_k n_k c_k / c_f from the
run's ledger (start component excluded), aliases f_fd, f_fd_base -> f, fdnorm -> norm (the V2 rule) -- s8_st3_post.
Phases:  <py> -B s8_stage3.py stage --out OUT [--coef PATH]     (CPU: options record, coefficients, plan.json)
         <py> -B s8_stage3.py pool --out OUT                    (GPU parent: price tasks ALONE, then the run pool, post)
         <py> -B s8_stage3.py child --out OUT --task T          (one task: price:D | ref:D:h | ref:D:h2 | herm:D:i |
                                                                  ark4:D:i | ms:D:i)
         <py> -B s8_stage3.py post --out OUT                    (CPU: s8_st3_post tables)
         <py> -B s8_stage3.py dry --out OUT                     (plan, task list, estimate)
RESUME: a run is finished when runs/<row id>/end.json exists (written only for a terminal status); every attempt writes
into runs/<row id>/a<k>/ (nothing is overwritten or deleted); a task whose runs are all finished is skipped.  A wall-limit
stop or a crash leaves no end.json (the run is redone in a new attempt folder on resubmit).
Test switches (laptop only; refused inside Slurm): S8_TEST_NSCALE, S8_TEST_TEND (s8_stage2's), S8_TEST_MAXSTEPS,
S8_TEST_ONLY (task ids separated by ';')."""
import argparse
import hashlib
import json
import math
import os
import shutil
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
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)                                     # tree root first (incident 28 Dec: stale integrators package)

import s8_stage2 as S2  # noqa: E402  (pure python at import)
import s8_decisions_20261228 as D8  # noqa: E402

PY = sys.executable
D_LEVELS = (2.0, 10.0, 50.0)                               # D = 0.01 dropped in 2-D (Sanaa 28 Dec)
DIM = 2
PARTS = ("lambda0", "lambda0+mu")
PKEY = {"lambda0": "L0", "lambda0+mu": "L0mu"}
METHODS = ("HERM31", "AdamsPade5_i", "SBDF4", "SBDF5", "ARK4", "ARK5")
DROPPED = {"ARK5": "not_run_failed_verification"}         # spec rule 1.5 (b) failed (1-D heat slope test)
MS_METHODS = ("SBDF4", "SBDF5", "AdamsPade5_i")
N_LEVELS_RAMP = 5                                          # the most any multistep method needs (SBDF5, Adams-Pade 5)
RHO_MAXIT_T0, RHO_MAXIT_TF, RHO_TOL = 4000, 300, 1e-6
NPROC = int(os.environ.get("S8_NPROC", "12"))                # packed: 12 children share the L40S (Sanaa 28 Dec: as many
MEM_FRAC = float(os.environ.get("S8_MEM_FRAC", "0.06"))      # as memory allows; Stage 2 peak 4.0 GB for 5 d = 2 children
# + 3-D calibration, i.e. < 0.8 GB each; 0.06 x 46 GB = 2.8 GB cap each, 12 x 2.8 = 33 GB = 72 % of the card)
STEP_KEYS = S2.STEP_KEYS
ALLOWED_OPT_DIFF = ("preset_override", "piece_floor")      # tol_p = 1e-7 through the preset's own override (decision 4)
# card seconds per step (estimate from the Stage 2 pilot, job 35030090: HERM ~0.41 s/step of card time at 4.6 passes,
# one L_lambda0 solve pair ~ 90 ms; L_lambda0 + L_mu at D >= 2 taken 1.8 x per solve; HERM with L_lambda0 at D >= 2 taken
# fallback-heavy (pilot Courant 0.6: 1.4 s/step shared))
# EST_S: WALL seconds per step of one child while S8_NPROC = 5 children share the L40S (Stage 2 pilot: HERM 0.89-1.42 s;
# GPU at 100 %), so pool wall ~ sum(est_s) / 5 and sum(est_s) is the upper bound if the children ran one after another
EST_S = {("HERM31", "lambda0"): 2.5, ("HERM31", "lambda0+mu"): 1.2, ("ARK4", "lambda0"): 0.27,
         ("ARK4", "lambda0+mu"): 0.44, ("ms", "lambda0"): 0.25, ("ms", "lambda0+mu"): 0.36}
EST_START_S = 90.0                                          # per child: context + compile + prob build


def say(m):
    print("[s8_stage3 %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


wjson, rjson = S2.wjson, S2.rjson


def _test(name, cast, default):
    v = os.environ.get(name)
    if v and os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("s8_stage3: %s is a laptop-test switch; refused inside Slurm" % name)
    return cast(v) if v else default


MAXSTEPS = _test("S8_TEST_MAXSTEPS", int, 0)              # laptop smoke: stop each run after this many steps (0 = off)
ONLY = _test("S8_TEST_ONLY", str, "")                    # laptop smoke: comma-free list 'a;b;c' of task ids (pool)
DEADLINE = float(os.environ.get("S8_DEADLINE", "0") or 0)


class WallLimit(Exception):
    pass


def _deadline():
    if DEADLINE and time.time() > DEADLINE:
        raise WallLimit("job deadline reached (S8_DEADLINE)")


def part_of_env():
    p = os.environ.get("S8_PART", "")
    if p not in PARTS:
        raise SystemExit("s8_stage3: S8_PART must be one of %s (got %r)" % (PARTS, p))
    return p


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def row_id(D, part, method, i):
    return "D%g_%s_%s_r%d" % (D, PKEY[part], method, i)


def case_tag(D, part):
    return "S8V2_D%g_%s" % (D, PKEY[part])


# ------------------------------------------------------------------------------------------------ plan (pure)
def build_plan(coef, calib, part, n_scale=1.0):
    """rows (every case x rung x method of this part, incl. the not-run rows) and tasks; pure python"""
    s0, dx = float(calib["s0"]), float(calib["dx"]) / float(n_scale)
    lam0 = float(D8.LAMBDA0_FIXED[DIM])
    cases, rows, tasks = {}, [], []
    for D in D_LEVELS:
        c = coef["%d:%g" % (DIM, D)]
        mu = float(c["mu"])
        rg = S2.rungs(DIM, mu, s0, dx)
        cases["%g" % D] = dict(D=D, mu=mu, lambda0=lam0, t_f=rg[0]["t_f"], s0=s0, dx=dx, rungs=rg,
                               dt_max=S2.C_MAX * dx / s0, nu=mu / 1.0)
        for m in METHODS:
            for r in rg:
                st = DROPPED.get(m) or r["status"]
                rows.append(dict(id=row_id(D, part, m, r["i"]), D=D, part=part, method=m, rung=r["i"], courant=r["courant"],
                                 courant_actual=r["courant_actual"], N=r["N"], dt=r["dt"], t_f=r["t_f"], mu=mu,
                                 lambda0=lam0, plan_status=st))
        kept = [r for r in rg if r["status"] == "run"]
        for leg in ("h", "h2"):
            tasks.append(dict(task="ref:%g:%s" % (D, leg), kind="ref", D=D, rows=[], est_s=EST_START_S + 60.0))
        for r in kept:
            i, N = r["i"], r["N"]
            tasks.append(dict(task="herm:%g:%d" % (D, i), kind="herm", D=D, rung=i, rows=[row_id(D, part, "HERM31", i)],
                              est_s=EST_START_S + N * EST_S[("HERM31", part)]))
            tasks.append(dict(task="ark4:%g:%d" % (D, i), kind="ark4", D=D, rung=i, rows=[row_id(D, part, "ARK4", i)],
                              est_s=EST_START_S + N * EST_S[("ARK4", part)]))
            tasks.append(dict(task="ms:%g:%d" % (D, i), kind="ms", D=D, rung=i,
                              rows=[row_id(D, part, m, i) for m in MS_METHODS],
                              est_s=EST_START_S + 30.0 + N * EST_S[("ms", part)]))
    price = [dict(task="price:%g" % D, kind="price", D=D, rows=[], est_s=EST_START_S + 150.0) for D in D_LEVELS]
    n_run = sum(1 for r in rows if r["plan_status"] == "run")
    est = dict(price_alone_s=sum(t["est_s"] for t in price), pool_card_s=sum(t["est_s"] for t in tasks))
    return dict(part=part, dim=DIM, cases=cases, rows=rows, price_tasks=price, tasks=tasks, n_rows=len(rows),
                n_run=n_run, n_tasks=len(tasks), estimate=est,
                counts={m: sum(1 for r in rows if r["method"] == m and r["plan_status"] == "run") for m in METHODS})


def finished(out, rid):
    return os.path.isfile(os.path.join(out, "runs", rid, "end.json"))


def task_done(out, t):
    if t["kind"] == "ref":
        return os.path.isfile(os.path.join(out, "ref", "D%g_%s" % (t["D"], t["task"].split(":")[2]), "end.json"))
    if t["kind"] == "price":
        return os.path.isfile(os.path.join(out, "price", "D%g.json" % t["D"]))
    return all(finished(out, r) for r in t["rows"])


def new_attempt(out, rid):
    """runs/<rid>/a<k>: k = 1 + the attempts already there (nothing is overwritten)"""
    base = os.path.join(out, "runs", rid)
    os.makedirs(base, exist_ok=True)
    k = 1 + sum(1 for x in os.listdir(base) if x.startswith("a") and x[1:].isdigit())
    d = os.path.join(base, "a%d" % k)
    os.makedirs(d)
    return d, k


def finish(out, rid, k, end):
    wjson(os.path.join(out, "runs", rid, "end.json"), dict(end, attempt=k, attempt_dir="a%d" % k,
                                                           wall_measured_on="shared card (pool of %d children; C uses the alone-timed prices)"
                                                           % (1 if os.environ.get("S8_SERIAL") == "1" else NPROC),
                                                           pool_nproc=(1 if os.environ.get("S8_SERIAL") == "1" else NPROC),
                                                           mem_frac=MEM_FRAC))


TERMINAL = ("ok", "ok_halved", "failed_step", "failed_run", "nonfinite", "blowup", "inadmissible", "step_failed")


# ------------------------------------------------------------------------------------------------ stage (CPU)
def stage(a):
    import lk_valid as LV
    part = part_of_env()
    res = dict(ok=True, why=[], part=part)
    ho = LV.herm_opts_record(os.environ.get("PA_HERM_OPTS_SRC", LV.HERM_OPTS_SRC))
    if not ho and not os.environ.get("PA_TEST_NO_OPTS"):
        res["ok"] = False
        res["why"].append("no production locked-HERM scheme_options record")
    elif ho:
        wjson(os.path.join(a.out, "inputs", "herm_scheme_options.json"), ho)
    src = a.coef or os.environ.get("S8_COEF_SRC")
    if not src or not os.path.isfile(src):
        res["ok"] = False
        res["why"].append("Stage 2 coefficients.json missing: %r" % src)
    else:
        dst = os.path.join(a.out, "inputs", "coefficients_stage2.json")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.isfile(dst):
            shutil.copyfile(src, dst)
        res["coef_src"], res["coef_sha256"] = src, sha256(dst)
        if sha256(src) != res["coef_sha256"]:
            res["ok"] = False
            res["why"].append("staged coefficients differ from the source")
        want = os.environ.get("S8_COEF_SHA256")
        if want and want != res["coef_sha256"]:
            res["ok"] = False
            res["why"].append("coefficients sha256 %s != S8_COEF_SHA256 %s" % (res["coef_sha256"], want))
        co = rjson(dst, {}) or {}
        chk = D8.check_mu(co.get("coefficients", {}))
        res["mu_check"] = chk
        if not all(x[-1] for x in chk):
            res["ok"] = False
            res["why"].append("calibrated mu != Sanaa's quoted values")
        cal = (co.get("calib") or {}).get("%d:R" % DIM)
        if not cal:
            res["ok"] = False
            res["why"].append("no d = %d calibration in coefficients.json" % DIM)
        else:
            plan = build_plan(co["coefficients"], cal, part, n_scale=S2.N_SCALE)
            plan.update(coef_sha256=res["coef_sha256"], n_scale=S2.N_SCALE, t_test=S2.T_TEST, maxsteps=MAXSTEPS,
                        decisions=dict(lambda0=D8.LAMBDA0_FIXED[DIM], tol_p=D8.TOL_P, tol_full=D8.TOL_FULL,
                                       adams_pade=D8.ADAMS_PADE_DEFAULT, dropped=DROPPED, levels=D_LEVELS))
            old = rjson(os.path.join(a.out, "plan.json"))
            if old is not None and old.get("rows") != plan["rows"]:
                res["ok"] = False
                res["why"].append("plan.json exists and differs (resume needs the same plan)")
            elif old is None:
                wjson(os.path.join(a.out, "plan.json"), plan)
            res.update(n_rows=plan["n_rows"], n_run=plan["n_run"], n_tasks=plan["n_tasks"], counts=plan["counts"])
    wjson(os.path.join(a.out, "checks", "stage.json"), res)
    say("stage %s %s" % ("OK" if res["ok"] else "REFUSED", res["why"]))
    if res["ok"]:
        wjson(os.path.join(a.out, "done", "phase_stage.json"), dict(ok=True))
    return 0 if res["ok"] else 2


def plan_of(out):
    p = rjson(os.path.join(out, "plan.json"))
    if not p:
        raise SystemExit("s8_stage3: no plan.json (stage phase first)")
    if p["part"] != part_of_env():
        raise SystemExit("s8_stage3: plan part %s != S8_PART %s" % (p["part"], part_of_env()))
    return p


# ------------------------------------------------------------------------------------------------ jax helpers (children)
def make_ctx(plan, D):
    import pa_ctx_s8 as X8
    c = plan["cases"]["%g" % D]
    cx = X8.make_ctx(DIM, c["lambda0"], c["mu"], n_scale=S2.N_SCALE)
    s0, dx = X8.smax0(cx), X8.dx_min(cx)
    rg = S2.rungs(DIM, c["mu"], s0, dx)
    if [r["N"] for r in rg] != [r["N"] for r in c["rungs"]]:
        raise SystemExit("s8_stage3: the context's rungs %s != the plan's %s" % ([r["N"] for r in rg],
                                                                                 [r["N"] for r in c["rungs"]]))
    return cx, c, rg


def herm_scheme_st3(cx, part, piece_exit=True):
    """pa_ctx_s8.herm_scheme_s8 with ONE addition: tol_p = 1e-7 through the g10p preset's own override (decision 4,
    s8_decisions_20261228.herm_tol_opts()); full step 3e-10, start_tol 3e-10 unchanged"""
    from integrators.scheme import rhem3 as R3
    from integrators.scheme import hermlocked as HL
    from ml3d.fields3d import Fields
    import s8_linear as SL
    import s8_herm31new as HN
    prob = SL.make_prob(cx, part)
    o = dict(R3.RULES_G7)
    o["warm_start"] = "on"
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(preset="g10p", **D8.herm_tol_opts())
    sch = R3.RHEM3(prob, fields=Fields.from_context(cx, prob.w), **o)
    HL.install(sch, HL.FLAGS_LOCK6)
    HN.install_piece_exit(sch, on=bool(piece_exit))
    sch.s8_linear_part = part
    return sch, prob


def herm_build(a, cx, part):
    """the HERM(3,1) NEW scheme through pa_run.scheme_checked (production-options check, live lock settings, the
    hermlocked_rec recorder); the options may differ from the production record ONLY in the tol_p override"""
    import lk_valid as LV
    import pa_run as PR
    LV.herm_scheme = lambda c_: herm_scheme_st3(c_, part, piece_exit=True)
    sch, prob, diff, live = PR.scheme_checked(a, cx)
    why = []
    if diff:
        extra = sorted(set(diff) - set(ALLOWED_OPT_DIFF))
        if extra:
            why.append("options differ from the production record beyond the tol_p override: %s" % extra)
    if float(sch.floor_knobs["piece_floor"]) != D8.TOL_P:
        why.append("piece floor %r != tol_p %r" % (sch.floor_knobs["piece_floor"], D8.TOL_P))
    if float(sch.o["newton_tol"]) != D8.TOL_FULL or float(sch.floor_knobs["start_tol"]) != 3.0e-10:
        why.append("full-step / start tolerance changed: %r %r" % (sch.o["newton_tol"], sch.floor_knobs["start_tol"]))
    if not live.get("ok"):
        why.append("live lock settings wrong: %s" % live)
    pc = getattr(sch, "s8_piece", {}) or {}
    if not (pc.get("on") and pc.get("rule") == "sec74" and pc.get("target") == "min1q"):
        why.append("piece rule not Section 7.4 / switch off: %s" % pc)
    chk = dict(options_diff=diff, live=live, piece=dict(pc), floor_knobs=dict(sch.floor_knobs),
               preset_record=getattr(sch, "preset_record", None), ok=not why, why=why)
    return sch, prob, chk


def _ic(np, cx):
    import pa_ctx_s8 as X8
    return X8.ic_check(np, cx)


def _rvec_zu(np, jnp, shape, seed):
    return S2._rvec(np, jnp, shape, seed, DIM == 2)


def spectra(cx, part, U, maxit, seed=8101):
    """rho(L), rho(J - L), rho(L_mu) at the state U (power_ritz2, z-uniform start vectors on the slab); L = the run's
    linear part formed at U"""
    import numpy as np
    import jax.numpy as jnp
    import s8_linear as SL
    import ts_spec as TS
    prob = SL.make_prob(cx, part)
    L = prob.Lmake(U)
    lin = SL.LinOps(prob)
    dot = S2._dot(jnp)
    ops = {"L": L.apply, "JmL": lambda v: prob.jvp(U, v) - L.apply(v), "Lmu": lambda v: lin.V(U, v)}
    out = {}
    for j, (k, A) in enumerate(ops.items()):
        t1 = time.time()
        Ac = TS.Counted(A, k)
        try:
            p = TS.power_ritz2(Ac, _rvec_zu(np, jnp, U.shape, seed + j), dot, maxit, RHO_TOL)
            out[k] = dict(rho=float(p["rho"]), converged=bool(p["converged"]), relres=float(p["relres"]),
                          iters=int(p["iters"]), theta_re=float(p["theta_re"]), theta_im=float(p["theta_im"]),
                          matvecs=Ac.n, wall_s=time.time() - t1)
        except Exception as ex:                                  # noqa: BLE001  (a diagnostic; recorded, never fatal)
            out[k] = dict(rho=None, error="%s: %s" % (type(ex).__name__, ex))
    out.update(maxit=int(maxit), tol=RHO_TOL, part=part)
    return out


def courant_of(cx, U, dt):
    import ctx16
    import pa_ctx_s8 as X8
    return float(ctx16.smax_fn(cx)(U)) * float(dt) / X8.dx_min(cx)


def diag(jnp, U, g):
    return S2._diag(jnp, U, g)


class GStats:
    """GMRES statistics of the comparators' solves from prob.solves (cleared after each step)"""

    def __init__(self, tol):
        self.tol = float(tol)
        self.n = dict(r=0, c=0)
        self.its = dict(r=0, c=0)
        self.mx = dict(r=0, c=0)
        self.mom = 0
        self.en = 0
        self.notconv = 0
        self.worst = 0.0

    def take(self, prob):
        s = prob.solves
        prob.solves = []
        for r in s:
            k = "c" if r.get("g") == "c" else "r"
            it = int(r.get("vcycles") or 0)
            self.n[k] += 1
            self.its[k] += it
            self.mx[k] = max(self.mx[k], it)
            self.mom += int(r.get("mom_its") or 0)
            self.en += int(r.get("energy_its") if r.get("energy_its") is not None else (r.get("vcycles") or 0))
            rel = r.get("rel_true")
            if rel is not None and math.isfinite(float(rel)):
                self.worst = max(self.worst, float(rel))
                if float(rel) > 10.0 * self.tol:
                    self.notconv += 1

    def rec(self):
        n = self.n["r"] + self.n["c"]
        return dict(n_solves_real=self.n["r"], n_solves_cplx=self.n["c"], gmres_its_real=self.its["r"],
                    gmres_its_cplx=self.its["c"], gmres_max_real=self.mx["r"], gmres_max_cplx=self.mx["c"],
                    gmres_mean_per_solve=((self.its["r"] + self.its["c"]) / n if n else None),
                    mom_its=self.mom, energy_its=self.en, n_not_converged=self.notconv, worst_rel_true=self.worst,
                    not_converged_rule="rel_true > 10 x S5_SOLVE_TOL (%g)" % self.tol)


def led_counts(led):
    return {"%s|%s" % ck: int(n) for ck, n in sorted(led.counts.items())}


def _common_end(cx, part, rr, U, ok, dt, t_reached):
    out = dict(courant_t0=courant_of(cx, cx.S.u, dt))
    if ok:
        out["courant_tf"] = courant_of(cx, U, dt)
        out["spectra_tf"] = spectra(cx, part, U, RHO_MAXIT_TF)
    return out


# ------------------------------------------------------------------------------------------------ price child (ALONE)
class _PriceProb:
    """prices3d.solve_prices times Lf._setup(g, dt) on a fresh L: L_lambda0 (L3D) has it; the L_mu parts' set-up is the
    momentum preconditioner's inverse symbol at (g, dt) + the energy row's L3D set-up -- added here, nothing else"""

    def __init__(self, prob):
        self._p = prob

    def __getattr__(self, k):
        return getattr(self._p, k)

    def Lmake(self, u):
        L = self._p.Lmake(u)
        if not hasattr(L, "_setup"):
            def _setup(g, dt, _L=L):
                y = _L._minv(g, dt)
                return (y, _L.LG._setup(g, dt)) if getattr(_L, "LG", None) is not None else y
            L._setup = _setup
        return L


def child_price(a, plan, D):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.tools import prices3d as PZ
    from integrators.tools import ledger3d as LG
    from integrators.scheme import rhem3 as R3
    import s8_linear as SL
    import jaxfluids_heat as JH
    part = plan["part"]
    w0 = time.time()
    cx, c, rg = make_ctx(plan, D)
    u0 = cx.S.u
    prob = SL.make_prob(cx, part)
    dt = float(c["dt_max"])
    n = int(u0.size)
    f0 = prob.f(u0, 0.0)
    fc = (f0 + 0.0j).astype(jnp.complex128)
    uc = (u0 + 0.0j).astype(jnp.complex128)
    extra = {LG.vkey("caxpy", n): lambda: uc + complex(0.3, 0.1) * fc}
    path, prices = PZ.build_price_table(_PriceProb(prob), u0, dt, case_tag(D, part), cx.N,
                                        os.path.join(a.out, "price", "tables"), extra=extra, poles=(R3.G1, R3.G2),
                                        note="s8 stage 3, part %s, D %g, u(0), dt = dt_max" % (part, D))
    sp = spectra(cx, part, u0, RHO_MAXIT_T0)
    rec = dict(D=D, part=part, table=os.path.relpath(path, a.out), table_sha256=sha256(path), prices=prices,
               c_f_s=prices.get("f"), dt_price=dt, spectra_t0=sp, mu=c["mu"], lambda0=c["lambda0"], N=cx.N,
               device=str(jax.devices()[0]), solve_tol=JH.SOLVE_TOL, wall_s=time.time() - w0, alone=True,
               node=os.uname().nodename if hasattr(os, "uname") else None)
    wjson(os.path.join(a.out, "price", "D%g.json" % D), rec)
    say("price D=%g %s: c_f %.4g s, rho(L) %s, rho(J-L) %s, rho(L_mu) %s (%.0f s)" % (
        D, part, prices.get("f"), sp["L"].get("rho"), sp["JmL"].get("rho"), sp["Lmu"].get("rho"), rec["wall_s"]))
    return 0


# ------------------------------------------------------------------------------------------------ reference child
def child_ref(a, plan, D, leg):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import pa_run as PR
    d = os.path.join(a.out, "ref", "D%g_%s" % (D, leg))
    os.makedirs(d, exist_ok=True)
    if os.path.isfile(os.path.join(d, "end.json")):
        return 0
    cx, c, rg = make_ctx(plan, D)
    tf = rg[0]["t_f"]
    h = min(rg[-1]["dt"] / 4.0, 0.8 * math.sqrt(3.0) / float(cx.lambda_max))
    n = int(math.ceil(tf / h - 1e-9)) * (2 if leg == "h2" else 1)
    dt = tf / n
    wjson(os.path.join(d, "meta.json"), dict(task="ref:%g:%s" % (D, leg), dt=dt, n_steps=n, t_f=tf,
                                             lambda_max=cx.lambda_max, coef=c, scheme="SSP-RK3 (pa_run.rk3_stepper)",
                                             rule="h = min(dt_finest/4, 0.8 sqrt 3 / lambda_max(J(u0))); h2 = h/2"))
    step = PR.rk3_stepper(jax, jnp, cx, dt, False)
    U = cx.S.u
    g = float(cx.gas[0])
    w0 = time.time()
    for k in range(1, n + 1):
        U = step(U)
        if k % 500 == 0:
            _deadline()
        if k % max(1, n // 40) == 0 or k == n:
            r = dict(k=k, t=k * dt, wall=time.time() - w0, **diag(jnp, U, g))
            with open(os.path.join(d, "series.jsonl"), "a") as fh:
                fh.write(json.dumps(r) + "\n")
            if not r["admissible"]:
                wjson(os.path.join(d, "fail.json"), dict(k=k, why="inadmissible", rec=r))
                return 4
    jax.block_until_ready(U)
    np.save(os.path.join(d, "state_tf.npy"), np.asarray(U))
    wjson(os.path.join(d, "end.json"), dict(status="ok", k=n, t=n * dt, dt=dt, wall_s=time.time() - w0,
                                            peak_bytes=PR.peak_bytes()))
    say("ref D=%g %s: %d steps dt %.4g wall %.0f s" % (D, leg, n, dt, time.time() - w0))
    return 0


# ------------------------------------------------------------------------------------------------ HERM child
class ShareHook:
    """sch.pass_hook (record only, numerics never read it): for every REJECTED full-step attempt, the share of the last
    update's squared scheme norm |d|_w^2 in density, momentum (x, y, z) and energy"""

    def __init__(self, jnp, w, t_of):
        self.jnp, self.w2, self.t_of = jnp, None if w is None else (w * w), t_of
        self.last = None
        self.rows = []
        self.n_pass_full = 0

    def __call__(self, ev):
        if ev.get("kind") != "full":
            return
        e = ev.get("ev")
        if e == "begin":
            self.last = None
            self.h = ev.get("h")
            self.t1 = ev.get("t1")
        elif e == "pass":
            self.last = (ev.get("k"), ev.get("d"), ev.get("nd"), ev.get("q"))
            self.n_pass_full += 1
        elif e == "end" and not ev.get("ok"):
            row = dict(t1=self.t1, h=self.h, reason=ev.get("reason"))
            if self.last is not None and self.last[1] is not None:
                jnp = self.jnp
                d = self.last[1]
                w2 = jnp.broadcast_to(self.w2, d.shape) if self.w2 is not None else 1.0
                s = jnp.sum(w2 * jnp.real(d) * jnp.real(d), axis=tuple(range(1, d.ndim)))
                s = [float(x) for x in s]
                tot = sum(s)
                row["maxabs_d"] = [float(x) for x in jnp.max(jnp.abs(d), axis=tuple(range(1, d.ndim)))]
                row.update(k_last=self.last[0], nd_last=self.last[2], q_last=self.last[3],
                           share_rho=(s[0] / tot if tot > 0 else None),
                           share_mom=((s[1] + s[2] + s[3]) / tot if tot > 0 else None),
                           share_mom_xyz=[(x / tot if tot > 0 else None) for x in s[1:4]],
                           share_E=(s[4] / tot if tot > 0 else None))
            self.rows.append(row)
            self.last = None


def _hl_records(sch, d, status, cx, rid, part, counted=None):
    try:
        import hl_tables as T
        import pa_run as PR
        hd = os.path.join(d, "hl_records")
        os.makedirs(hd, exist_ok=True)
        m = dict(run=rid, counted_steps=counted,
                 run_fields=dict(case_code="PA_%s" % cx.cid, dimension="2d slab", grid="x".join(
                     str(v) for v in cx.info["grid"]), arm="herm31new_%s" % part, exit_rule="on",
                     status=status, metric_version=PR.metric_version()))
        with open(os.path.join(hd, "hl_rec.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(meta=m, rec=T.export(sch.hl_rec)), fh, default=str)
        T.write(hd, T.build(sch.hl_rec, m, None), extra_json=dict(status=status, priced="no",
                                                                  metric_version=PR.metric_version()))
        return True, None
    except Exception as ex:  # noqa: BLE001
        return False, "%s: %s" % (type(ex).__name__, ex)


def herm_summary(hd):
    """from the hl_records tables: steps kept / halved, deepest level, passes per counted step, full-step pass rates"""
    import csv
    out = {}
    try:
        with open(os.path.join(hd, "runs.csv"), newline="") as fh:
            r = list(csv.DictReader(fh))[0]
        for k in ("full_steps_accepted", "steps_fell_back", "deepest_level", "Nbar_k", "passes_total", "passes_pieces",
                  "passes_start", "counted_steps",
                  "passes_rejected_attempts", "full_rejected_rate", "full_rejected_exit_rule", "full_rejected_nonfinite",
                  "exit_tests", "exit_rejects", "max_passes_full_attempt", "pieces_attempted_by_depth",
                  "pieces_rejected_by_depth", "q_k"):
            out[k] = r.get(k)
        qs, gr, gc, gcap = [], [], [], 0
        with open(os.path.join(hd, "passes.csv"), newline="") as fh:
            for p in csv.DictReader(fh):
                if p.get("kind") == "full" and p.get("q") not in (None, ""):
                    q = float(p["q"])
                    if math.isfinite(q):
                        qs.append(q)
                for key, lst in (("gmres_its_real", gr), ("gmres_its_complex", gc)):
                    v = p.get(key)
                    if v not in (None, ""):
                        try:
                            lst.append(int(float(v)))
                        except ValueError:
                            pass
                if p.get("gmres_at_cap") not in (None, "", "0"):
                    gcap += 1
        qs.sort()
        if qs:
            out.update(q_full_median=qs[len(qs) // 2], q_full_p90=qs[min(len(qs) - 1, int(0.9 * (len(qs) - 1) + 0.5))],
                       q_full_max=qs[-1], q_full_n=len(qs))
        out.update(gmres_pass_real_max=max(gr) if gr else None, gmres_pass_cplx_max=max(gc) if gc else None,
                   passes_with_gmres_at_cap=gcap)
    except Exception as ex:  # noqa: BLE001
        out["error"] = "%s: %s" % (type(ex).__name__, ex)
    return out


def child_herm(a, plan, D, i):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import pa_run as PR
    from integrators.scheme import march3
    part = plan["part"]
    rid = row_id(D, part, "HERM31", i)
    if finished(a.out, rid):
        return 0
    cx, c, rg = make_ctx(plan, D)
    r = rg[i]
    sch, prob, chk = herm_build(a, cx, part)
    d, k = new_attempt(a.out, rid)
    meta = dict(task="herm:%g:%d" % (D, i), row=rid, case=cx.cid, d=DIM, D=D, coef=c, rung=r, part=part,
                check=chk, info=cx.info, ic_check=_ic(np, cx),
                scheme="HERM(3,1) NEW (lock 6 + Section 7.4 piece rule ON, tol_p 1e-7), exit rule ON on full steps",
                metric_version=PR.metric_version())
    wjson(os.path.join(d, "meta.json"), meta)
    if not chk["ok"]:
        wjson(os.path.join(d, "refused.json"), chk)
        return 2
    hook = ShareHook(jnp, getattr(prob, "w", None), None)
    sch.pass_hook = hook
    dt, tf = float(r["dt"]), float(r["t_f"])
    if MAXSTEPS:
        tf = min(tf, (3 + MAXSTEPS) * dt)
    g = float(cx.gas[0])
    steps_f = open(os.path.join(d, "steps.jsonl"), "a", buffering=1)
    series = open(os.path.join(d, "series.jsonl"), "a", buffering=1)
    box = dict(n=0, every=max(1, int(r["N"]) // 40))
    w0 = time.time()

    def on_start(S, srecs):
        for r_ in srecs:
            steps_f.write(json.dumps({kk: r_.get(kk) for kk in STEP_KEYS}, default=str) + "\n")

    def on_step(S, rec, u_prev):
        steps_f.write(json.dumps({kk: rec.get(kk) for kk in STEP_KEYS}, default=str) + "\n")
        box["n"] += 1
        _deadline()
        if box["n"] % box["every"] == 0:
            rr = dict(t=float(S["t"]), n=box["n"], wall=time.time() - w0, **diag(jnp, S["u"], g))
            series.write(json.dumps(rr) + "\n")
            if not rr["admissible"]:
                raise RuntimeError("inadmissible state at t %.5f: %s" % (rr["t"], rr))
    status, res, err, crash = "running", None, None, None
    try:
        res = march3.march(sch, cx.S.u, 0.0, dt, tf, start="ramp1d", on_start=on_start, on_step=on_step)
        status = res["status"]
    except WallLimit as ex:
        status, err = "wall_limit", str(ex)
    except RuntimeError as ex:
        status, err = "inadmissible", "%s: %s" % (type(ex).__name__, ex)
    except Exception as ex:                                       # noqa: BLE001  (a crash: no end.json, redone)
        import traceback
        status, crash = "crash", "%s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc())
    steps_f.close()
    series.close()
    wall = time.time() - w0
    ok = res is not None and status in ("ok", "ok_halved")
    if ok:
        np.save(os.path.join(d, "state_tf.npy"), np.asarray(res["u"]))
    rec_ok, rec_err = _hl_records(sch, d, status, cx, rid, part, counted=(int(r["N"]) - 3 if ok and not MAXSTEPS else None))
    with open(os.path.join(d, "piece_exit_log.jsonl"), "w") as fh:
        for x in sch.s8_piece_log:
            fh.write(json.dumps(x, default=str) + "\n")
    with open(os.path.join(d, "rejected_full_shares.jsonl"), "w") as fh:
        for x in hook.rows:
            fh.write(json.dumps(x, default=str) + "\n")
    hs = herm_summary(os.path.join(d, "hl_records")) if rec_ok else dict(error=rec_err)
    end = dict(row=rid, method="HERM31", status=status, err=err, t_reached=(res or {}).get("t"), dt=dt, N=r["N"],
               t_f=tf, wall_s=wall, fail_reason=(res or {}).get("fail_reason"), halvings=(res or {}).get("halvings"),
               s8_piece=dict(sch.s8_piece), records_written=rec_ok, records_error=rec_err,
               counters=dict(getattr(sch.cnt, "d", {}) or {}), ledger=led_counts(sch.led), herm=hs,
               n_rejected_full=len(hook.rows), peak_bytes=PR.peak_bytes(), utc=time.strftime("%FT%TZ", time.gmtime()),
               exit_rule="ON", piece_exit="ON (Section 7.4)", tol_p=float(sch.floor_knobs["piece_floor"]),
               end_cause=_end_cause_herm(status, res, sch), smoke_maxsteps=MAXSTEPS or None)
    if status != "crash":
        end.update(_common_end(cx, part, r, res["u"] if ok else None, ok, dt, end["t_reached"]))
    wjson(os.path.join(d, "end_attempt.json"), dict(end, crash=crash))
    if status in TERMINAL:
        finish(a.out, rid, k, end)
    say("herm D=%g r%d %s: %s t %s wall %.0f s piece %s" % (D, i, part, status, end["t_reached"], wall, end["s8_piece"]))
    return 0 if status in TERMINAL else 4


def _end_cause_herm(status, res, sch):
    if status in ("ok", "ok_halved"):
        return "completed" + (" (march halvings)" if status == "ok_halved" else "")
    pc = getattr(sch, "s8_piece", {}) or {}
    if pc.get("end_dt32"):
        return "piece failed at dt/32" + (" (exit rejections alone)" if pc.get("end_dt32_exit_only") else "")
    return "%s: %s" % (status, (res or {}).get("fail_reason"))


# ------------------------------------------------------------------------------------------------ comparator children
def _march_fixed(m, prob, step_fn, u, t0, h, k0, nsteps, d, jnp, g, gs, guard=1e6):
    """the constant-step march of s8_methods.march_onestep / march_multistep (same guards: non-finite, blow-up
    norm > 1e6 (1 + |u0|), inadmissible; Enright-type StepFailed -> step_failed) + deadline + per-step records"""
    import s8_methods as SM
    n0 = prob.norm(u)
    t = t0 + k0 * h
    every = max(1, nsteps // 40)
    w0 = time.time()
    with open(os.path.join(d, "series.jsonl"), "a", buffering=1) as series:
        for k in range(k0 + 1, nsteps + 1):
            try:
                u1 = step_fn(u, t, h)
            except SM.StepFailed as ex:
                gs.take(prob)
                return dict(status="step_failed", reason=str(ex), u=u, t=t, steps=k - 1)
            gs.take(prob)
            nu = prob.norm(u1)
            if not math.isfinite(nu):
                return dict(status="nonfinite", u=u, t=t, steps=k - 1)
            if nu > guard * (1.0 + n0):
                return dict(status="blowup", u=u, t=t, steps=k - 1)
            if not prob.admissible(u1):
                return dict(status="inadmissible", u=u, t=t, steps=k - 1)
            u, t = u1, t0 + k * h
            if k % every == 0 or k == nsteps:
                series.write(json.dumps(dict(k=k, t=float(t), wall=time.time() - w0, **diag(jnp, u, g))) + "\n")
            _deadline()
            if MAXSTEPS and k - k0 >= MAXSTEPS:
                return dict(status="ok", u=u, t=t, steps=k, smoke_stop=True)
    return dict(status="ok", u=u, t=t, steps=nsteps)


def _run_comparator(a, plan, cx, c, r, method, part, make, start_levels=None, ramp_rec=None):
    import numpy as np
    import jax.numpy as jnp
    import pa_run as PR
    import jaxfluids_heat as JH
    import s8_linear as SL
    D, i = c["D"], r["i"]
    rid = row_id(D, part, method, i)
    if finished(a.out, rid):
        return 0
    d, k = new_attempt(a.out, rid)
    prob = SL.make_prob(cx, part)
    m = make(prob)
    dt, N = float(r["dt"]), int(r["N"])
    g = float(cx.gas[0])
    gs = GStats(JH.SOLVE_TOL)
    meta = dict(task=a.task, row=rid, method=method, scheme_name=getattr(m, "name", method), part=part, D=D, rung=r,
                coef=c, info=cx.info, solve_tol=JH.SOLVE_TOL, solve_maxit=JH.SOLVE_MAXIT,
                start=("HERM(1,2) ramp levels (s8_herm31new.ramp_levels, start_tol 3e-10), shared per (case, rung, part)"
                       if start_levels is not None else "one-step: u(0)"),
                warm_start="cold stage solves (s8_methods / ark4 L.solve)", metric_version=PR.metric_version())
    if hasattr(m, "poles"):
        meta["poles"] = [dict(g=str(p["g"]), pair=p["pair"]) for p in m.poles]
        meta["consistency"] = getattr(m, "consistency", None)
        meta["pole_precision"] = getattr(m, "pole_precision", None)
    wjson(os.path.join(d, "meta.json"), meta)
    w0 = time.time()
    status, res, err, crash = "running", None, None, None
    c_start = None
    try:
        if start_levels is not None:
            lv = start_levels[:m.steps_needed]
            t, u = m.init_history(lv)
            c_start = dict(m.c_start)
            k0 = m.steps_needed - 1
            res = _march_fixed(m, prob, lambda u_, t_, h_: m.step(h_), u, lv[0][0], dt, k0, N, d, jnp, g, gs)
        else:
            res = _march_fixed(m, prob, m.step, cx.S.u, 0.0, dt, 0, N, d, jnp, g, gs)
        status = res["status"]
    except WallLimit as ex:
        status, err = "wall_limit", str(ex)
    except Exception as ex:                                       # noqa: BLE001
        import traceback
        status, crash = "crash", "%s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc())
    wall = time.time() - w0
    ok = res is not None and status == "ok"
    if ok:
        np.save(os.path.join(d, "state_tf.npy"), np.asarray(res["u"]))
    end = dict(row=rid, method=method, status=status, err=err, reason=(res or {}).get("reason"),
               t_reached=(res or {}).get("t"), steps_done=(res or {}).get("steps"), dt=dt, N=N, t_f=r["t_f"], wall_s=wall,
               counters=dict(m.c), c_start=c_start, ledger=led_counts(m.led), gmres=gs.rec(), ramp=ramp_rec,
               peak_bytes=PR.peak_bytes(), utc=time.strftime("%FT%TZ", time.gmtime()),
               end_cause=("completed" if ok else "%s%s" % (status, (": " + str((res or {}).get("reason"))) if (res or {}).get("reason") else "")),
               smoke_maxsteps=MAXSTEPS or None)
    if status != "crash":
        end.update(_common_end(cx, part, r, res["u"] if ok else None, ok, dt, end["t_reached"]))
    wjson(os.path.join(d, "end_attempt.json"), dict(end, crash=crash))
    if status in TERMINAL:
        finish(a.out, rid, k, end)
    say("%s D=%g r%d %s: %s steps %s wall %.0f s gmres %s" % (method, D, i, part, status, end["steps_done"], wall,
                                                             gs.rec()["gmres_mean_per_solve"]))
    return 0 if status in TERMINAL else 4


def child_ark4(a, plan, D, i):
    from integrators.baseline import ark4 as A4
    part = plan["part"]
    if finished(a.out, row_id(D, part, "ARK4", i)):
        return 0
    cx, c, rg = make_ctx(plan, D)
    c = dict(c, D=D)
    return _run_comparator(a, plan, cx, c, rg[i], "ARK4", part, lambda p: A4.ARK4(p))


def ramp(a, plan, cx, c, r, part):
    """the HERM(1,2) start-up levels of (case, rung, part): computed once (s8_herm31new.ramp_levels on the locked scheme
    of this part), saved; a later process loads them (sha256 checked)"""
    import numpy as np
    import jax.numpy as jnp
    import s8_herm31new as HN
    d = os.path.join(a.out, "ramp", "D%g_r%d" % (c["D"], r["i"]))
    p, pj = os.path.join(d, "levels.npy"), os.path.join(d, "ramp.json")
    if os.path.isfile(p) and os.path.isfile(pj):
        rec = rjson(pj)
        if rec and rec.get("sha256") == sha256(p):
            arr = np.load(p)
            return [(float(t), jnp.asarray(arr[j])) for j, t in enumerate(rec["t_levels"])], dict(rec, loaded=True)
    sch, prob, chk = herm_build(a, cx, part)
    if not chk["ok"]:
        raise SystemExit("s8_stage3: ramp scheme refused: %s" % chk["why"])
    levels, rec = HN.ramp_levels(sch, cx.S.u, 0.0, float(r["dt"]), N_LEVELS_RAMP)
    os.makedirs(d, exist_ok=True)
    tmp = p + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, np.stack([np.asarray(u) for _, u in levels]))
    os.replace(tmp, p)
    rec = dict(rec, sha256=sha256(p), ledger_start=led_counts(sch.led), part=part, D=c["D"], rung=r["i"],
               counts={kk: (float(v) if isinstance(v, (int, float)) else str(v)) for kk, v in (rec.get("counts") or {}).items()},
               check=dict(ok=chk["ok"], options_diff=chk["options_diff"]))
    wjson(pj, rec)
    return levels, dict(rec, loaded=False)


def child_ms(a, plan, D, i):
    import s8_methods as SM
    part = plan["part"]
    rows = [row_id(D, part, m, i) for m in MS_METHODS]
    if all(finished(a.out, x) for x in rows):
        return 0
    cx, c, rg = make_ctx(plan, D)
    c = dict(c, D=D)
    r = rg[i]
    try:
        levels, rrec = ramp(a, plan, cx, c, r, part)
    except WallLimit:
        return 4
    rr = dict(t_levels=rrec.get("t_levels"), sha256=rrec.get("sha256"), ledger_start=rrec.get("ledger_start"),
              wall_s=rrec.get("wall_s"), loaded=rrec.get("loaded"))
    rc = 0
    for m in MS_METHODS:
        rc = max(rc, _run_comparator(a, plan, cx, c, r, m, part, lambda p, _m=m: SM.make(_m, p), start_levels=levels,
                                     ramp_rec=rr))
    return rc


def child(a):
    import lk_ctx as LC
    LC.enable_x64()
    plan = plan_of(a.out)
    f = a.task.split(":")
    kind, D = f[0], float(f[1])
    try:
        if kind == "price":
            return child_price(a, plan, D)
        if kind == "ref":
            return child_ref(a, plan, D, f[2])
        if kind == "herm":
            return child_herm(a, plan, D, int(f[2]))
        if kind == "ark4":
            return child_ark4(a, plan, D, int(f[2]))
        if kind == "ms":
            return child_ms(a, plan, D, int(f[2]))
    except WallLimit as ex:
        say("task %s: %s" % (a.task, ex))
        return 4
    raise SystemExit("s8_stage3: unknown task %s" % a.task)


# ------------------------------------------------------------------------------------------------ pool (GPU parent)
def _launch(a, task, frac):
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % frac)
    log = os.path.join(a.out, "log", "task_%s.log" % task.replace(":", "_").replace(".", "p"))
    os.makedirs(os.path.dirname(log), exist_ok=True)
    fh = open(log, "a")
    p = subprocess.Popen([PY, "-B", os.path.abspath(__file__), "child", "--task", task, "--out", a.out], env=env,
                         stdout=fh, stderr=subprocess.STDOUT, cwd=SI)
    return p, fh


def _rclog(a, task, rc, t0):
    with open(os.path.join(a.out, "log", "children_rc.jsonl"), "a") as fh:
        fh.write(json.dumps(dict(task=task, rc=rc, wall_s=time.time() - t0, utc=time.strftime("%FT%TZ", time.gmtime())))
                 + "\n")


def pool(a):
    if not (rjson(os.path.join(a.out, "done", "phase_stage.json"), {}) or {}).get("ok"):
        if stage(a) != 0:
            return 2
    plan = plan_of(a.out)
    nproc = 1 if os.environ.get("S8_SERIAL") == "1" else NPROC
    # 1. prices + t = 0 spectra: ALONE on the card, one at a time (c_k measured on this node with nothing else running)
    only = set(x for x in ONLY.split(";") if x)
    for t in plan["price_tasks"]:
        if task_done(a.out, t) or (only and t["task"] not in only):
            continue
        t0 = time.time()
        p, fh = _launch(a, t["task"], 0.5)
        rc = p.wait()
        fh.close()
        _rclog(a, t["task"], rc, t0)
        if rc != 0:
            say("price task %s rc %d: STOP (no run without its c_k)" % (t["task"], rc))
            return 3
    # 2. the pool: references first, then the longest tasks first
    todo = [t for t in plan["tasks"] if not task_done(a.out, t) and (not only or t["task"] in only)]
    todo.sort(key=lambda t: (t["kind"] != "ref", -t["est_s"]))
    say("pool: %d of %d tasks to do, %d workers" % (len(todo), len(plan["tasks"]), nproc))
    run, rcs = {}, {}
    seg0 = time.time()                               # in the first 10 min of a segment every task may start (longest first)
    while todo or run:
        while todo and len(run) < nproc:
            if DEADLINE and time.time() > DEADLINE - 120:
                say("deadline near: no new task (%d left)" % len(todo))
                todo = []
                break
            if DEADLINE:                             # a task that would not end before the deadline waits for the next
                fit = [x for x in todo if time.time() < seg0 + 600 or
                       time.time() + 1.5 * x.get("fit_s", x["est_s"]) * max(1.0, nproc / 5.0) < DEADLINE - 120]   # young segment: any   # segment (est_s = wall
                if not fit:
                    if not run:
                        say("deadline: %d tasks left for the next segment" % len(todo))
                        todo = []
                    break
                t = fit[0]
                todo.remove(t)
            else:
                t = todo.pop(0)
            run[t["task"]] = (_launch(a, t["task"], MEM_FRAC), time.time())
        time.sleep(5)
        for k in list(run):
            (p, fh), t0 = run[k]
            rc = p.poll()
            if rc is not None:
                fh.close()
                rcs[k] = rc
                _rclog(a, k, rc, t0)
                del run[k]
    left = [t["task"] for t in plan["tasks"] if not task_done(a.out, t)]
    prc = post(a)
    ok = not left and prc == 0
    wjson(os.path.join(a.out, "done", "phase_pool_%s.json" % os.environ.get("SLURM_JOB_ID", "local")),
          dict(ok=ok, rc=rcs, not_done=left, post_rc=prc, utc=time.strftime("%FT%TZ", time.gmtime())))
    say("pool end: %d tasks not done %s; post rc %d" % (len(left), left[:10], prc))
    return 0 if ok else 4


def post(a):
    import s8_st3_post as P
    return P.main(["part", "--out", a.out])


def dry(a):
    plan = plan_of(a.out)
    print(json.dumps(dict(part=plan["part"], n_rows=plan["n_rows"], n_run=plan["n_run"], n_tasks=plan["n_tasks"],
                          counts=plan["counts"], estimate=plan["estimate"],
                          rungs={k: [r["N"] for r in v["rungs"]] for k, v in plan["cases"].items()},
                          todo=[t["task"] for t in plan["tasks"] if not task_done(a.out, t)]), indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("stage", "pool", "child", "post", "dry"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default=None)
    ap.add_argument("--coef", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    return dict(stage=stage, pool=pool, child=child, post=post, dry=dry)[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
