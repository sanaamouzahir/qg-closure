"""pa_ark.py -- ARK3 and ARK4 comparators on the PAPER-ANCHORED cases, beside the locked-HERM runs (Sanaa 14 Dec).
ADDITIVE: new folder; the HERM campaign folders are read only; every numerical piece is an existing, unchanged function.

Comparator settings = the six-KH comparator job (kh_six_comparators_20261124, job 30281041, tree 45ca03be):
  ARK3  ARS(3,4,3), integrators/baseline/ark3.py, WARM-started stage solves = hfa.ark3_warm_class (its source is read from
        halves_fullT_vs_ark3/code/hfa.py and executed alone: importing hfa would pull a3c's XLA / env set-up into the run;
        the sha256 of the executed source is recorded in every run)
  ARK4  ARK4(3)6L[2]SA (Kennedy & Carpenter 2003), integrators/baseline/ark4.py, warm = ark4.warm_class()
  both  linearly implicit heat (exact heat Jacobian frozen per step), MG-preconditioned GMRES, tolerance S5_SOLVE_TOL and cap
        jaxfluids_heat.SOLVE_MAXIT, the job environment of the HERM campaign (il2_env.sh: S5_SOLVE_TOL 1e-12, the same
        file the six-KH job sourced); constant dt = the HERM rung's dt (read from the HERM run, bit for bit).
  break a run is a RESULT, not an error: non-finite, |u| > 1e6 (1 + |u0|) (ark3.march), not admissible (rho or p <= 0),
        or any field's max |.| above 10 x its value at t 0 (cmp20_cmp's absolute guard) -> end.json status 'broke:<why>',
        rc 0, the time reached recorded.  19 Dec: the t 0 value is pa_guard.guard_ref (momentum rows share one scale,
        floor 1e-3 x max; job 33655024's false 'broke' on the seeded KH rho v), recorded in meta.json.
Problem: the HERM run's own context, pinned: pa_ctx.make_ctx(case, coef, h = its h_RK3, flux_d = its d) with the case's
rescaled coefficient (the campaign's scaled.json), the norm weights of the campaign's ref_h leg (sha-checked), and the
built u(0) compared BIT FOR BIT with the campaign's saved state_t0 (refused otherwise).  States saved at pa_spec.T_SAVE
(flow rows only: the dye is not carried by the comparators); one rolling checkpoint (resume = cold stage-solve guesses
for the first step after the resume, recorded).
Phases (each resumable from its markers):
  stage   plan.json: the tasks of the job (JOB=2: the completed HERM cases; JOB=1: family B cut, pab_spec)
  smoke   per (case, scheme): build + 1 compile step + SMOKE_STEPS timed steps at the coarsest rung -> peak, s/step
  pool    LPT (longest estimated first) over every task; memory fraction = MEM_MARGIN x the smoke peak of (case, scheme)
          + MEM_PAD_MIB, sum <= CARD_FRAC, <= NPROC_MAX processes; per-task exit codes -> log/pool_ark.jsonl;
          FAILED_TASKS.json at the end (rc not 0 / 75, or no end.json).  TERM -> children TERM -> rc 75 (requeue).
  errors  rel L2 (flow rows) of every ARK run and the matching HERM run against the campaign's ref_h2 at T_EARLY and t_end;
          the reference's own error (8/7)|u_h - u_h2| / |u_h2| (SSP-RK3, order 3) beside them; REF_CHECK.json: the
          reference is CONVERGED at a time when its error <= REF_RATIO x the smallest compared error there (ruling 8 Dec:
          the reference floor at least 10x below what it measures).  JOB=1: a failing case gets ONE finer leg (ref4:
          SSP-RK3 at h/4, pa_run.rk3_stepper) and the check is redone with (8/7)|u_h2 - u_h4| (+ the observed ratio
          |u_h - u_h2| / |u_h2 - u_h4|, 8 for order 3).
    <jax py> -B pa_ark.py stage|smoke|pool|errors|ref4pool --out RUN
    <jax py> -B pa_ark.py child|measure --out RUN --task T
Exit: 0 ok; 2 refused; 3 smoke failed; 4 a task failed (infrastructure); 75 stopped on TERM (requeue).

18 Dec (Sanaa GO, Job 2b; folder paa_comparators_20261218, copy of paa_deploy_20261214 + these changes only):
  - JOB2 adds C1 rungs 1-3 (campaign_2d_5, t 4: the cut copies of campaign_2d_2's C1 rungs; reference campaign_2d_5
    runs/C1/ref_h2).  44 -> 47 rows, 94 tasks.
  - stage refuses (rc 2) any JOB 2 task whose comparator dt (campaign ref_h meta rungs[r][1]) is not repr-equal to the
    HERM run's meta.json dt, or whose HERM coef / flux_d differ (the same test child_ark makes per task, made up front).
  - smoke records the card (nvidia-smi name, card MiB) in smoke_ark/smoke_ark.json and prints one SMOKE_PACE line per
    (case, scheme) into log/smoke_ark.log."""
import argparse
import ast
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SROOT = os.environ.get("S5_CODE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
PA = os.path.join(SROOT, "experiments", "S5_3d", "paper_anchored_herm_20261206")
HFA = os.path.join(SROOT, "experiments", "S5_3d", "halves_fullT_vs_ark3", "code", "hfa.py")
for _d in (PA, HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
# 18 Dec fix (job 33650012, smoke rc 3): the tree root goes FIRST, before any `integrators` import.  measure() and
# child_ark() imported integrators.rhs before build() imported pa_ctx (the module that puts the tree root first), so
# `integrators` bound to the venv's jax_fvm_parent.pth copy (the stale home folder: no ark4.py) -> ImportError ark4;
# ARK3 and jaxfluids_heat would have run from that copy too.  Guard: `integrators` must resolve inside SROOT.
while SROOT in sys.path:
    sys.path.remove(SROOT)
sys.path.insert(0, SROOT)
import integrators as _INTEG  # noqa: E402
if os.path.realpath(os.path.dirname(_INTEG.__file__)) != os.path.realpath(os.path.join(SROOT, "integrators")):
    raise SystemExit("pa_ark: STOP integrators from %s, not the tree %s" % (os.path.dirname(_INTEG.__file__), SROOT))
import pa_spec as P  # noqa: E402
import pab_spec as B  # noqa: E402
import pa_guard as PG  # noqa: E402
if B.ACTIVE:
    B.apply(P)
import pa_run as R  # noqa: E402

PY = sys.executable
SRC_ROOT = os.environ.get("PAA_SRC_ROOT", "/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm")
SCHEMES = ("ark3", "ark4")
SMOKE_STEPS = 4
MEM_MARGIN = 2.0          # = pa_run.MEM_MARGIN (job 32017670: 1.1 x peak + 512 MiB OOM-thrashed); >= the 1.3 x order
MEM_PAD_MIB = 1024.0
CARD_FRAC = 0.90
NPROC_MAX = 9
CKPT_S = 900.0
GROWTH = 10.0             # cmp20_cmp ABS_GROWTH
BLOWUP = 1e6              # ark3.march guard
REF_RATIO = 0.1           # ruling 8 Dec: reference floor >= 10x below the compared error
STOP = {"flag": False}

# JOB 2: ARK3 + ARK4 on the completed HERM cases (Sanaa 14 Dec), each against the campaign's own ref_h / ref_h2.
#   (campaign folder, case, rungs, t_end); A0 = ARK only (no conduction: the sanity run, dt of the A ladder)
JOB2 = (("campaign_3d_2", "A0", (0, 1, 2, 3), 8.0),) + tuple(
    ("campaign_3d_2", c, (0, 1, 2, 3), 8.0) for c in ("A1", "A2", "A3", "A4", "A5")) + (
    ("campaign_2d_2", "C0", (0, 1, 2, 3), 8.0),
    ("campaign_2d_5", "C1", (0, 1, 2, 3), 4.0),
    ("campaign_2d_5", "C2", (0, 1, 2), 4.0), ("campaign_2d_5", "C3", (0, 1, 2), 4.0),
    ("campaign_2d_5", "V1", (0, 1, 2), 4.0),
    ("campaign_2d_6", "C4", (0, 1, 2), 4.0), ("campaign_2d_6", "C5", (0, 1, 2), 4.0))


def _term(*_a):
    STOP["flag"] = True


say, wjson, rjson, sha = R.say, R.wjson, R.rjson, R.sha


def job():
    j = os.environ.get("PAA_JOB", "")
    if j not in ("1", "2"):
        raise SystemExit("pa_ark: PAA_JOB must be 1 or 2")
    if (j == "1") != B.ACTIVE:
        raise SystemExit("pa_ark: PAA_JOB=1 needs PAB_CUT=1 and JOB 2 must not have it")
    return j


def plan_rows(out):
    """[(src RUN, case, rung, t_end)]: JOB 2 the campaign folders; JOB 1 this RUN itself (its HERM + refs ran first)"""
    if job() == "2":
        return [(os.path.join(SRC_ROOT, s), c, i, te) for s, c, rr, te in JOB2 for i in rr]
    return [(out, c, i, B.T_END) for c in B.CASES if c != "B0" for i in range(B.n_rungs(P, "B"))]


def tid(scheme, cid, rung):
    return "%s:%s:%d" % (scheme, cid, rung)


def tparse(t):
    s, c, x = t.split(":")
    return s, c, x


def tdir(out, t):
    s, c, x = tparse(t)
    if s == "ref4":
        return os.path.join(out, "runs", c, "ref_h4")
    return os.path.join(out, "runs", c, "%s_rung%s" % (s, x))


def plan(out):
    p = rjson(os.path.join(out, "plan.json"))
    if not p:
        raise SystemExit("pa_ark: no plan.json (stage first)")
    return p


# ------------------------------------------------------------------------------------------------ the ARK3 warm class
def ark3_warm_source():
    """the source of hfa.ark3_warm_class, cut from hfa.py by its AST (the function alone, byte for byte)"""
    src = open(HFA, encoding="utf-8").read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == "ark3_warm_class":
            lines = src.splitlines(True)
            return "".join(lines[node.lineno - 1:node.end_lineno])
    raise SystemExit("pa_ark: hfa.ark3_warm_class not found in %s" % HFA)


def make_scheme(scheme, prob):
    from integrators.baseline import ark3 as A3
    from integrators.baseline import ark4 as A4
    if scheme == "ark3":
        src = ark3_warm_source()
        ns = {}
        exec(compile(src, HFA + ":ark3_warm_class", "exec"), ns)       # noqa: S102  (the tree's own code, sha recorded)
        sch = ns["ark3_warm_class"](A3.ARK3)(prob)
        return sch, dict(scheme="ARK3 = ARS(3,4,3), warm stage solves (hfa.ark3_warm_class)",
                         warm_src_sha256=hashlib.sha256(src.encode()).hexdigest(), hfa_sha256=sha(HFA))
    sch = A4.warm_class()(prob)
    return sch, dict(scheme="ARK4(3)6L[2]SA (Kennedy & Carpenter 2003), warm stage solves (ark4.warm_class)")


# ------------------------------------------------------------------------------------------------ stage (CPU)
def stage(a):
    rows, why = [], []
    for src, cid, rung, te in plan_rows(a.out):
        if not os.path.isdir(src):
            why.append("no source campaign %s" % src)
            continue
        sc = (rjson(os.path.join(src, "scaled.json"), {}) or {}).get(cid)
        if not sc:
            why.append("%s: no scaled.json entry in %s" % (cid, src))
        hm = os.path.join(src, "runs", cid, "rung%d" % rung, "meta.json")
        if cid in P.HERM_CASES and job() == "2" and not os.path.isfile(hm):
            why.append("%s rung %d: no HERM run meta in %s" % (cid, rung, src))
        elif cid in P.HERM_CASES and job() == "2":
            why += dt_check(src, cid, rung, hm)
        for s in SCHEMES:
            rows.append(dict(task=tid(s, cid, rung), src=src, case=cid, rung=rung, t_end=te, scheme=s))
    res = dict(ok=not why, why=why, job=job(), n_tasks=len(rows), tasks=rows, cut=getattr(P, "_pab_applied", None),
               solve_tol=os.environ.get("S5_SOLVE_TOL"))
    wjson(os.path.join(a.out, "checks", "stage_ark.json"), res)
    if res["ok"]:
        wjson(os.path.join(a.out, "plan.json"), dict(job=job(), tasks=rows, cut=res["cut"]))
        wjson(os.path.join(a.out, "done", "phase_stage_ark.json"), dict(ok=True))
    say("stage ark: %d tasks %s" % (len(rows), why or "ok"))
    return 0 if res["ok"] else 2


def dt_check(src, cid, rung, hm):
    """JOB 2, up front: the comparator dt (ref_h meta rungs[rung][1]) == the HERM run's meta dt (repr), coef, flux_d"""
    rm = rjson(os.path.join(src, "runs", cid, "ref_h", "meta.json"), {}) or {}
    h = rjson(hm, {}) or {}
    rg = rm.get("rungs") or []
    if rung >= len(rg):
        return ["%s rung %d: not in the ref_h meta rungs of %s" % (cid, rung, src)]
    out = []
    if repr(float(rg[rung][1])) != repr(float(h.get("dt", "nan"))):
        out.append("%s rung %d: comparator dt %r != HERM meta dt %r" % (cid, rung, float(rg[rung][1]), h.get("dt")))
    if "flux_d" in rm and float(h.get("flux_d", "nan")) != float(rm["flux_d"]):
        out.append("%s rung %d: HERM flux_d %r != ref_h flux_d %r" % (cid, rung, h.get("flux_d"), rm["flux_d"]))
    sc = (rjson(os.path.join(src, "scaled.json"), {}) or {}).get(cid) or {}
    if sc and float(h.get("coef", "nan")) != float(sc["coef_final"]):
        out.append("%s rung %d: HERM coef %r != scaled.json coef_final %r" % (cid, rung, h.get("coef"), sc["coef_final"]))
    return out


# ------------------------------------------------------------------------------------------------ the pinned context
def build(row, out):
    """(cx, prob-free context check, U0, dt, n_out, meta): the HERM run's context pinned to the campaign's ref_h leg"""
    import numpy as np
    import jax.numpy as jnp
    import pa_ctx as X
    src, cid, rung = row["src"], row["case"], int(row["rung"])
    fam = P.case(cid)["fam"]
    sc = rjson(os.path.join(src, "scaled.json"))[cid]
    coef, nu = float(sc["coef_final"]), float(sc["nu_final"])
    rdir = os.path.join(src, "runs", cid, "ref_h")
    rmeta = rjson(os.path.join(rdir, "meta.json"))
    if not rmeta:
        raise SystemExit("pa_ark: no ref_h meta for %s in %s" % (cid, src))
    hmeta = rjson(os.path.join(src, "runs", cid, "rung%d" % rung, "meta.json"), {}) or {}
    cx = X.make_ctx(cid, coef, h=float(rmeta["h_rk3"]), flux_d=float(rmeta["flux_d"]))
    pw = os.path.join(rdir, "norm_w.npy")
    if sha(pw) != rmeta["norm_w_sha256"]:
        raise SystemExit("pa_ark: ref_h norm weights sha mismatch (%s)" % pw)
    cx.norm_weights = jnp.asarray(np.load(pw))
    s0 = np.load(os.path.join(rdir, "state_t0.npy"))[:5]
    u0 = np.asarray(cx.S.u)
    same_u0 = bool(u0.shape == s0.shape and np.array_equal(u0, s0))
    rg = rmeta["rungs"]                       # the case's ladder as the campaign computed it (measured s0)
    dt = float(rg[rung][1])
    n_out = int(rg[rung][2])
    checks = dict(u0_bitwise_equal_campaign_t0=same_u0, coef=coef, nu=nu, flux_d=cx.flux_d, h_rk3=float(cx.S.h_rk3),
                  dt_from="campaign ref_h meta rungs[%d]" % rung, dt=dt, dt_repr=repr(dt), n_per_out=n_out)
    if hmeta:
        checks.update(herm_dt_equal=(repr(float(hmeta["dt"])) == repr(dt)),
                      herm_flux_d_equal=(float(hmeta["flux_d"]) == cx.flux_d), herm_coef_equal=(float(hmeta["coef"]) == coef))
    ok = same_u0 and all(v for k, v in checks.items() if k.startswith("herm_"))
    if abs(P.DT_OUT / dt - n_out) > 1e-9 * n_out:
        ok = False
        checks["n_out_not_integer"] = True
    meta = dict(task=row["task"], case=cid, family=fam, rung=rung, src=src, t_end=float(row["t_end"]),
                t_save=[x for x in P.T_SAVE[fam] if x <= float(row["t_end"]) + 1e-12], checks=checks, ok=ok,
                cut=getattr(P, "_pab_applied", None), solve_tol=os.environ.get("S5_SOLVE_TOL"),
                norm_w_sha256=rmeta["norm_w_sha256"], info=cx.info)
    return cx, jnp.asarray(u0), dt, n_out, meta


def rowmax(np, U):
    return [float(v) for v in np.max(np.abs(np.asarray(U)), axis=tuple(range(1, np.ndim(U))))]


# ------------------------------------------------------------------------------------------------ child (GPU)
def child(a):
    import lk_ctx as LC
    LC.enable_x64()
    signal.signal(signal.SIGTERM, _term)
    row = [r for r in plan(a.out)["tasks"] if r["task"] == a.task]
    if not row:
        raise SystemExit("pa_ark: task %s not in plan.json" % a.task)
    row = row[0]
    d = tdir(a.out, a.task)
    os.makedirs(d, exist_ok=True)
    if os.path.isfile(os.path.join(d, "end.json")):
        return 0
    if tparse(a.task)[0] == "ref4":
        return child_ref4(a, row, d)
    return child_ark(a, row, d)


def child_ark(a, row, d):
    import glob
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.rhs import jaxfluids_heat as JH
    cx, U, dt, n_out, meta = build(row, a.out)
    if not meta["ok"]:
        wjson(os.path.join(d, "fail.json"), dict(why="context differs from the HERM campaign's", checks=meta["checks"]))
        return 2
    m0 = os.path.join(d, "meta.json")
    if not os.path.isfile(m0):
        meta["rowmax_t0"] = rowmax(np, U)
        meta["n0_norm"] = None
        wjson(m0, meta)
        R.save_state(np, d, 0.0, U)
    meta = rjson(m0)
    prob = JH.make_problem(cx, cx.norm_weights)
    sch, sinfo = make_scheme(row["scheme"], prob)
    t0, k0, resumed = 0.0, 0, False
    ck = rjson(os.path.join(d, "ckpt.json"))
    if ck:
        p = os.path.join(d, "ckpt.npy")
        if sha(p) != ck["sha256"]:
            raise SystemExit("pa_ark: checkpoint sha mismatch in %s" % d)
        U, t0, k0, resumed = jnp.asarray(np.load(p)), float(ck["t"]), int(ck["k"]), True
    n0 = prob.norm(jnp.asarray(np.load(os.path.join(d, "state_t0.npy"))))
    # 19 Dec (job 33655024 false 'broke'): the growth guard divides by pa_guard.guard_ref (momentum rows share one
    # scale, floor 1e-3 x max), not by each row's own t 0 max; checked here, recorded in meta.json (resumed runs too)
    gref, changed = PG.apply_to_meta(meta)
    if changed:
        wjson(m0, meta)
    m0max = np.asarray(gref)
    segs = sorted(glob.glob(os.path.join(d, "seg_*")))
    seg = os.path.join(d, "seg_%02d" % len(segs))
    os.makedirs(seg, exist_ok=True)
    wjson(os.path.join(seg, "start.json"), dict(t0=t0, k0=k0, resumed=resumed, warm_guesses="cold at the first step of "
                                                "a resumed segment" if resumed else "warm from step 2",
                                                job=os.environ.get("SLURM_JOB_ID"), restart=os.environ.get(
                                                    "SLURM_RESTART_COUNT"), scheme=sinfo))
    g = float(cx.gas[0])
    fam = meta["family"]
    n_total = int(round(meta["t_end"] / dt))
    k, t, status, why = k0, t0, "running", None
    nsolve, its_sum, its_max, warm_used = 0, 0, 0, 0
    last_ck, w0 = time.time(), time.time()
    try:
        while k < n_total:
            u1 = sch.step(U, t, dt)
            for s in prob.take():
                nsolve += 1
                it = int(s.get("vcycles") or 0)
                its_sum += it
                its_max = max(its_max, it)
                warm_used += int(bool(s.get("warm_used")))
            nu1 = prob.norm(u1)
            if not math.isfinite(nu1):
                status, why = "broke", "nonfinite"
            elif nu1 > BLOWUP * (1.0 + n0):
                status, why = "broke", "blowup |u| > 1e6 (1 + |u0|)"
            elif not prob.admissible(u1):
                status, why = "broke", "inadmissible (rho or p <= 0)"
            if status == "broke":
                break
            U, k = u1, k + 1
            t = k * dt
            if k % n_out == 0:
                r = dict(k=k, t=t, wall=time.time() - w0, seg=os.path.basename(seg), **R.diag(jnp, U, g))
                gm = np.asarray(rowmax(np, U))
                r["growth_max"] = float(np.max(gm / np.maximum(m0max, 1e-300)))
                with open(os.path.join(d, "series.jsonl"), "a") as fh:
                    fh.write(json.dumps(r) + "\n")
                if r["growth_max"] > GROWTH:
                    status, why = "broke", "field max grew %.3g x its guard reference (pa_guard; > %g)" % (
                        r["growth_max"], GROWTH)
                    break
                hit = R.on_grid(t, meta["t_save"], dt)
                if hit:
                    R.save_state(np, d, hit[0], U)
                if time.time() - last_ck > CKPT_S:
                    R.save_ckpt(np, d, U, t, k, dict(at="grid", seg=os.path.basename(seg)))
                    last_ck = time.time()
            if STOP["flag"]:
                R.save_ckpt(np, d, U, t, k, dict(at="term", seg=os.path.basename(seg)))
                status = "term"
                break
        else:
            status = "ok"
    except RuntimeError as ex:               # solver / infrastructure exception (not a stability verdict)
        status, why = "failed", "%s: %s" % (type(ex).__name__, str(ex)[:500])
    jax.block_until_ready(U)
    led = dict(ledger=sch.led.totals_by_key(), counters=dict(sch.c), solves=dict(n=nsolve, vcycles_sum=its_sum,
                                                                                  vcycles_max=its_max, warm_used=warm_used))
    end = dict(status=status, why=why, t_reached=t, k=k, n_steps_total=n_total, wall_segment_s=time.time() - w0,
               peak_bytes=R.peak_bytes(), utc=time.strftime("%FT%TZ", time.gmtime()), **led)
    wjson(os.path.join(seg, "end.json"), end)
    if status == "term":
        return 75
    if status == "failed":
        wjson(os.path.join(d, "fail.json"), end)
        return 4
    R.save_ckpt(np, d, U, t, k, dict(at="end"))
    wjson(os.path.join(d, "end.json"), dict(end, rc=0, result=("completed" if status == "ok" else "broke: " + why)))
    return 0


def child_ref4(a, row, d):
    """JOB 1 only: SSP-RK3 at h/4 (pa_run.rk3_stepper, the ref legs' code), the ONE finer leg of a failed check"""
    import numpy as np
    import jax
    import jax.numpy as jnp
    import pa_ctx as X
    cid, src = row["case"], row["src"]
    rmeta = rjson(os.path.join(src, "runs", cid, "ref_h", "meta.json"))
    m0 = os.path.join(d, "meta.json")
    meta = rjson(m0)
    sc = rjson(os.path.join(src, "scaled.json"))[cid]
    cx = X.make_ctx(cid, float(sc["coef_final"]), h=float(rmeta["h_rk3"]), flux_d=float(rmeta["flux_d"]))
    k, t = 0, 0.0
    U = cx.S.u
    if not meta:
        n_out = int(rmeta["n_per_out"]) * 4
        dt = P.DT_OUT / n_out
        meta = dict(case=cid, leg="h4", dt=dt, dt_repr=repr(dt), n_per_out=n_out, t_end=float(row["t_end"]),
                    scheme="SSP-RK3 (explicit), h/4 (ref_h meta dt / 4)", t_save=list(P.T_SAVE[P.case(cid)["fam"]]))
        wjson(m0, meta)
        R.save_state(np, d, 0.0, U)
    ck = rjson(os.path.join(d, "ckpt.json"))
    if ck:
        U, t, k = jnp.asarray(np.load(os.path.join(d, "ckpt.npy"))), float(ck["t"]), int(ck["k"])
    dt, n_out = float(meta["dt"]), int(meta["n_per_out"])
    step = R.rk3_stepper(jax, jnp, cx, dt, False)
    n_total = int(round(meta["t_end"] / dt))
    last_ck, w0 = time.time(), time.time()
    while k < n_total:
        U = step(U)
        k += 1
        t = k * dt
        if k % n_out == 0:
            hit = R.on_grid(t, meta["t_save"], dt)
            if hit:
                R.save_state(np, d, hit[0], U)
        if STOP["flag"] or (time.time() - last_ck > CKPT_S and k % n_out == 0):
            R.save_ckpt(np, d, U, t, k, dict(at="term" if STOP["flag"] else "grid"))
            last_ck = time.time()
            if STOP["flag"]:
                return 75
    jax.block_until_ready(U)
    wjson(os.path.join(d, "end.json"), dict(rc=0, t=t, k=k, wall_segment_s=time.time() - w0, peak_bytes=R.peak_bytes()))
    return 0


# ------------------------------------------------------------------------------------------------ smoke (GPU)
def measure(a):
    """one (case, scheme): build, 1 compile step, SMOKE_STEPS timed steps at the coarsest planned rung of the case"""
    import numpy as np
    import jax
    from integrators.rhs import jaxfluids_heat as JH
    cid, s = a.task.split(":")
    rows = [r for r in plan(a.out)["tasks"] if r["case"] == cid and r["scheme"] == s]
    row = sorted(rows, key=lambda r: r["rung"])[0]
    w0 = time.time()
    cx, U, dt, n_out, meta = build(row, a.out)
    prob = JH.make_problem(cx, cx.norm_weights)
    sch, sinfo = make_scheme(s, prob)
    U = sch.step(U, 0.0, dt)
    jax.block_until_ready(U)
    t1 = time.time()
    for i in range(SMOKE_STEPS):
        U = sch.step(U, (i + 1) * dt, dt)
    jax.block_until_ready(U)
    sps = (time.time() - t1) / SMOKE_STEPS
    nsl = prob.take()
    rec = dict(case=cid, scheme=s, rung=row["rung"], dt=dt, s_per_step=sps, build_s=t1 - w0,
               finite=bool(np.all(np.isfinite(np.asarray(U)))), admissible=prob.admissible(U), peak_bytes=R.peak_bytes(),
               n_solves=len(nsl), vcycles=[int(x.get("vcycles") or 0) for x in nsl][:40], checks=meta["checks"],
               ctx_ok=meta["ok"], scheme_info=sinfo)
    rec["ok"] = bool(meta["ok"] and rec["finite"])
    wjson(os.path.join(a.out, "smoke_ark", "%s_%s.json" % (cid, s)), rec)
    say("measure %s %s: %.3f s/step peak %s ok %s" % (cid, s, sps, rec["peak_bytes"], rec["ok"]))
    return 0 if rec["ok"] else 3


def smoke(a):
    p = plan(a.out)
    pairs = sorted({(r["case"], r["scheme"]) for r in p["tasks"]})
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.90")
    res, ok = {}, True
    for cid, s in pairs:
        f = os.path.join(a.out, "smoke_ark", "%s_%s.json" % (cid, s))
        if not (rjson(f, {}) or {}).get("ok"):
            log = os.path.join(a.out, "log", "smoke_ark_%s_%s.log" % (cid, s))
            os.makedirs(os.path.dirname(log), exist_ok=True)
            with open(log, "a") as fh:
                subprocess.call([PY, "-B", os.path.abspath(__file__), "measure", "--task", "%s:%s" % (cid, s), "--out",
                                 a.out], env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=SROOT)
        r = rjson(f, {}) or {}
        res["%s:%s" % (cid, s)] = dict(ok=r.get("ok"), s_per_step=r.get("s_per_step"), peak_bytes=r.get("peak_bytes"),
                                       ctx_ok=r.get("ctx_ok"))
        ok = ok and bool(r.get("ok"))
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=60).stdout.strip()
    except Exception as ex:                       # noqa: BLE001  (record-only)
        gpu = "unknown (%s)" % type(ex).__name__
    try:
        card = R.card_mib()
    except Exception:                             # noqa: BLE001  (record-only)
        card = None
    wjson(os.path.join(a.out, "smoke_ark", "smoke_ark.json"), dict(ok=ok, gpu=gpu, card_mib=card,
                                                                   job=os.environ.get("SLURM_JOB_ID"), pairs=res))
    for k, v in sorted(res.items()):
        say("SMOKE_PACE %s s_per_step %s peak_bytes %s ok %s gpu %s" % (k, v.get("s_per_step"), v.get("peak_bytes"),
                                                                        v.get("ok"), gpu))
    if ok:
        wjson(os.path.join(a.out, "done", "phase_smoke_ark.json"), dict(ok=True))
    say("smoke ark %s" % ("OK" if ok else "FAILED"))
    return 0 if ok else 3


# ------------------------------------------------------------------------------------------------ pool (GPU)
def est_s(out, row):
    sm = rjson(os.path.join(out, "smoke_ark", "%s_%s.json" % (row["case"], row["scheme"])), {}) or {}
    rm = rjson(os.path.join(row["src"], "runs", row["case"], "ref_h", "meta.json"), {}) or {}
    dt = float(rm["rungs"][int(row["rung"])][1]) if rm.get("rungs") else 1e-3
    return float(sm.get("s_per_step") or 1.0) * row["t_end"] / dt


def frac_of(out, row, card):
    if row["scheme"] == "ref4":
        pk = (rjson(os.path.join(row["src"], "runs", row["case"], "ref_h", "end.json"), {}) or {}).get("peak_bytes")
    else:
        pk = (rjson(os.path.join(out, "smoke_ark", "%s_%s.json" % (row["case"], row["scheme"])), {}) or {}).get(
            "peak_bytes")
    if not pk:
        raise SystemExit("pa_ark: no measured peak for %s" % row["task"])
    return min(CARD_FRAC, MEM_MARGIN * float(pk) / (card * 2 ** 20) + MEM_PAD_MIB / card), float(pk)


def run_pool(a, rows, name):
    card = R.card_mib()
    rows = sorted(rows, key=lambda r: -est_s(a.out, r) if r["scheme"] != "ref4" else -1e18)     # LPT
    todo = [r for r in rows if not os.path.isfile(os.path.join(tdir(a.out, r["task"]), "end.json"))]
    signal.signal(signal.SIGTERM, _term)
    running, launched = {}, []
    logp = os.path.join(a.out, "log", "pool_%s.jsonl" % name)
    os.makedirs(os.path.dirname(logp), exist_ok=True)
    while todo or running:
        for t, (p, fr, fh) in list(running.items()):
            rc = p.poll()
            if rc is not None:
                fh.close()
                del running[t]
                with open(logp, "a") as f2:
                    f2.write(json.dumps(dict(task=t, rc=rc, utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")
        if STOP["flag"]:
            for t, (p, fr, fh) in running.items():
                p.send_signal(signal.SIGTERM)
            for t, (p, fr, fh) in running.items():
                p.wait()
            return 75
        used = sum(fr for _, fr, _ in running.values())
        for r in list(todo):
            fr, pk = frac_of(a.out, r, card)
            if len(running) >= NPROC_MAX:
                break
            if used + fr > CARD_FRAC:
                break                                  # LPT: the longest waiting task is not overtaken
            env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % fr)
            log = os.path.join(a.out, "log", "task_%s.log" % r["task"].replace(":", "_"))
            fh = open(log, "a")
            p = subprocess.Popen([PY, "-B", os.path.abspath(__file__), "child", "--task", r["task"], "--out", a.out],
                                 env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=SROOT)
            running[r["task"]] = (p, fr, fh)
            used += fr
            todo.remove(r)
            launched.append(dict(task=r["task"], frac=fr, peak_bytes=pk, est_s=est_s(a.out, r) if r["scheme"] != "ref4"
                                 else None, utc=time.strftime("%FT%TZ", time.gmtime())))
            wjson(os.path.join(a.out, "log", "packing_%s.json" % name), dict(card_mib=card, margin=MEM_MARGIN,
                                                                             pad_mib=MEM_PAD_MIB, launched=launched))
        time.sleep(10)
    rcs = {}
    for ln in open(logp):
        x = json.loads(ln)
        rcs[x["task"]] = x["rc"]
    failed = [dict(task=r["task"], last_rc=rcs.get(r["task"]), fail=rjson(os.path.join(tdir(a.out, r["task"]),
                                                                                       "fail.json")))
              for r in rows if not os.path.isfile(os.path.join(tdir(a.out, r["task"]), "end.json"))]
    wjson(os.path.join(a.out, "FAILED_TASKS%s.json" % ("" if name == "ark" else "_" + name)), failed)
    wjson(os.path.join(a.out, "done", "phase_pool_%s.json" % name), dict(ok=not failed, n_failed=len(failed)))
    return 0 if not failed else 4


def pool(a):
    if not (rjson(os.path.join(a.out, "done", "phase_smoke_ark.json"), {}) or {}).get("ok"):
        raise SystemExit("pa_ark: smoke not ok")
    return run_pool(a, plan(a.out)["tasks"], "ark")


# ------------------------------------------------------------------------------------------------ errors (CPU)
def _state(d, tt):
    import numpy as np
    p = os.path.join(d, "state_t%s.npy" % (("%g" % tt).replace(".", "p")))
    return np.load(p)[:5] if os.path.isfile(p) else None


def errors(a):
    import numpy as np
    p = plan(a.out)
    rows, check = [], []
    cases = sorted({(r["src"], r["case"], r["t_end"]) for r in p["tasks"] if r["scheme"] in SCHEMES})
    for src, cid, te in cases:
        fam = P.case(cid)["fam"]
        rdir = os.path.join(src, "runs", cid)
        for tt in sorted({P.T_EARLY[fam], te}):
            if tt > te + 1e-12:
                continue
            Rh2, Rh, Rh4 = _state(os.path.join(rdir, "ref_h2"), tt), _state(os.path.join(rdir, "ref_h"), tt), \
                _state(tdir(a.out, "ref4:%s:0" % cid), tt)
            if Rh2 is None or Rh is None:
                rows.append(dict(case=cid, t=tt, note="reference state missing"))
                continue
            if Rh4 is not None:
                ref, nr = Rh4, float(np.linalg.norm(Rh4))
                floor = (8.0 / 7.0) * float(np.linalg.norm(Rh2 - Rh4)) / nr
                ratio = float(np.linalg.norm(Rh - Rh2) / max(np.linalg.norm(Rh2 - Rh4), 1e-300))
                legs = "h2 vs h4"
            else:
                ref, nr = Rh2, float(np.linalg.norm(Rh2))
                floor = (8.0 / 7.0) * float(np.linalg.norm(Rh - Rh2)) / nr
                ratio, legs = None, "h vs h2"
            errs = []
            for r in [x for x in p["tasks"] if x["case"] == cid and x["src"] == src and x["scheme"] in SCHEMES]:
                for meth, d in ((r["scheme"], tdir(a.out, r["task"])),
                                ("herm", os.path.join(rdir, "rung%d" % int(r["rung"])))):
                    if meth == "herm" and r["scheme"] != "ark3":
                        continue                              # one HERM row per rung
                    e = rjson(os.path.join(d, "end.json"), {}) or {}
                    s = _state(d, tt)
                    row = dict(case=cid, t=tt, rung=int(r["rung"]), method=meth, status=e.get("status"),
                               result=e.get("result"), t_reached=e.get("t_reached", e.get("t")),
                               rel_l2=(float(np.linalg.norm(s - ref)) / nr) if s is not None else None,
                               ref_floor=floor, ref_legs=legs, src=src)
                    rows.append(row)
                    if row["rel_l2"] is not None:
                        errs.append(row["rel_l2"])
            m = min(errs) if errs else None
            check.append(dict(case=cid, t=tt, ref_floor=floor, legs=legs, min_compared_error=m,
                              ratio_floor_over_min=(floor / m) if m else None, observed_ratio_h_h2_over_h2_h4=ratio,
                              converged=(m is not None and floor <= REF_RATIO * m)))
    wjson(os.path.join(a.out, "report", "errors_ark.json"), rows)
    wjson(os.path.join(a.out, "REF_CHECK.json"), dict(rule="reference error <= %g x the smallest compared error at the "
                                                           "same time (ruling 8 Dec)" % REF_RATIO, rows=check))
    with open(os.path.join(a.out, "report", "errors_ark.csv"), "w") as fh:
        keys = ("case", "t", "rung", "method", "status", "result", "t_reached", "rel_l2", "ref_floor", "ref_legs")
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + "\n")
    bad = sorted({c["case"] for c in check if not c["converged"]})
    wjson(os.path.join(a.out, "done", "phase_errors_ark.json"), dict(ok=True, ref_not_converged=bad))
    say("errors ark: %d rows; reference not converged: %s" % (len(rows), bad))
    return 0


def ref4pool(a):
    """JOB 1: ONE finer leg (h/4) for each case whose reference check failed; then the check is redone (errors)"""
    if job() != "1":
        raise SystemExit("pa_ark: ref4 legs are JOB 1 only (JOB 2 uses the campaigns' references as they are)")
    bad = (rjson(os.path.join(a.out, "done", "phase_errors_ark.json"), {}) or {}).get("ref_not_converged") or []
    rows = [dict(task="ref4:%s:0" % c, src=a.out, case=c, rung=0, t_end=B.T_END, scheme="ref4") for c in bad]
    p = plan(a.out)
    if rows:
        p["ref4"] = rows
        p["tasks"] = p["tasks"] + [r for r in rows if r["task"] not in {x["task"] for x in p["tasks"]}]
        wjson(os.path.join(a.out, "plan.json"), p)
    return run_pool(a, rows, "ref4") if rows else 0


def hermfailed(a):
    """JOB 1: FAILED_TASKS_herm.json from pa_run's pool log (last rc per task) and its end/fail markers"""
    import pab_run  # noqa: F401  (the cut + pa_run.tasks with the case's rung count)
    rcs = {}
    lp = os.path.join(a.out, "log", "pool_3d.jsonl")
    if os.path.isfile(lp):
        for ln in open(lp):
            x = json.loads(ln)
            rcs[x["task"]] = x["rc"]
    failed = [dict(task=t, last_rc=rcs.get(t), fail=rjson(os.path.join(R.tdir(a.out, t), "fail.json")))
              for t in R.tasks("3d") if not os.path.isfile(os.path.join(R.tdir(a.out, t), "end.json"))]
    wjson(os.path.join(a.out, "FAILED_TASKS_herm.json"), dict(per_task_rc=rcs, failed=failed))
    say("herm/ref tasks failed: %d" % len(failed))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("stage", "smoke", "measure", "pool", "child", "errors", "ref4pool", "hermfailed"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    return dict(stage=stage, smoke=smoke, measure=measure, pool=pool, child=child, errors=errors,
                ref4pool=ref4pool, hermfailed=hermfailed)[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
