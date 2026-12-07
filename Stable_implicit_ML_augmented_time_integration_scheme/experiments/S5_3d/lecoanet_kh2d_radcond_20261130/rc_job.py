"""rc_job.py -- ONE grid stage (64 | 128 | 256 | 512) of the radiative-conduction slab sweep (K = lambda T^3 / rho,
lambda 0.01 .. 0.05), built on lecoanet_kh2d/lk_job.py UNCHANGED on disk: lk_job is imported after rc_chain.apply()
and the names below are re-pointed in memory.  Rulings: TO_LANE_2D_001 .. 004 (lecoanet_2d_vapor_sweep_plan_20261130).
Phases (RUN/done/phase_<p>.json, resumable):
  gate      rc_valid (9 checks of the law's discretisation, N = min(grid, 64)); replaces phase V's verdict (the paper
            validated K = chi rho at chi 2e-5; this law is not the paper's)
  stage     lk_job.stage unchanged (config == build_config(), lock code shas, sweep10 manifest, x3 sha, ladder)
  build     lk_job.build: setup (u(0) -> ARK3 spin-up to t0 2, ruling 1; h_RK3, W never shortened, ruling 6) -> ref (sfc's
            smooth flux + 48 h_RK3 warm-up, then rc_legs' ARK4 legs A / B / C, TO_LANE_2D_002; the price-table states
            along leg B, ruling 5) -> samples (already there) ; prices
  expected  rc_expected: the T^3 numbers against ref_2d_T3_expected_values.csv (TO_LANE_2D_001 section 3); a 'stop' check
            ends the stage before any run.  One child process per lambda (the law install is process-wide); exit 2 =
            a T^3 stop verdict, exit 6 = a child crashed (no verdict) (FROM_LANE_2D_014)
  plan      HERM at the acoustic-CFL rungs (rc_phys.CFL_TARGETS, from each case's own start state; refused above 0.70);
            ARK3 / ARK4 at their existing ladders (lk_job.ark_ladder) + at HERM's four N (ruling 7); RK3 / RK4 only on
            64^2, lambda 0.01 (ruling 3); their 0.7 h_est FALLBACK runs DROPPED 3 Dec (rc fix5 ruling 3): drop_rk_cold
            moves them to plan.rc.rk_cold_dropped
  rc fix5 (3 Dec): the lk_job self-call tasks (hermext / armext / rkfallback) run through rc_job.py
            (reroute_self_calls); the table child's arith net price is 'unavailable' on a non-positive axpy slope
            (rc_arith via rc_chain); a RUN may continue on a new tree only with RC_CONTINUE_FROM / RC_CONTINUE_TO
            (rc_resume.py, rc_job.slurm)
  smoke     HERM at the CFL 0.65 rung, 10 steps, every case (+ the exit-off arm on the stiffest); comparator dry runs;
            dry ARK table; per-kind peaks -> per-kind caps (1.8 x peak); RATE GUARD (ruling 8 + remark b of
            TO_LANE_2D_005): median deciding-pass rate of full steps at the 0.65 rung for lambda 0.01 and 0.05 > 0.9,
            OR full_accepted / full_attempts < 0.5 for any lambda (which condition fired is recorded per lambda) ->
            that rung dropped on this grid, a CFL 0.18 rung added, ARK3 / ARK4 tasks added at its N; then the remark-c
            check (leg_a_check, also at the end of plan): HERM's finest N == a reference leg's N (A or A_guard) and an
            ARK4 task at that N, else STOP (each leg's N and identity read from its own checkpoint, ref_legs; the plan
            phase also restores |A_guard - B| at T from the two checkpoints, guard_diff, FROM_LANE_2D_020); RESTART identity (TO_LANE_2D_004): one HERM run killed after a few steps and rerun ==
            the uninterrupted run (ms_ident); RECORDER identity: recorder ON == OFF (ms_ident); LEG identity: an ARK3
            and an ARK4 leg stopped and resumed == uninterrupted, bit for bit (rc_selftest); the field-sample storage
            projection (cap 60 GB in total, TO_LANE_2D_001 section 4)
  vtable / runs / cmptable / price / deliver   lk_job's, with: the memory-aware pool (rc_pool, per-kind caps, <= 9);
            runs shortest first (TO_LANE_2D_004 guard 1); a run restarted 3 times without finishing is not restarted
            again (guard 3, recorded); HERM through rc_rec (every pass recorded; field samples on the exit-ON arm at the
            rungs whose smoke rate is >= 0.4)
  ratelog   rc_ratelog over every HERM run (per level: rate, passes, accepted / rejected, exit rule)
RC_SMOKE_ONLY=1 (the job): phases up to smoke, then stop (TO_LANE_2D_001 section 5: allowed before the CLEARED file).
    python -B rc_job.py <phase>|config|dry --grid N --out RUN"""
import argparse
import csv
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
LKD = os.path.join(S5, "lecoanet_kh2d")
for _d in (LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import rc_chain as RCH  # noqa: E402
RCH.apply()
import rc_phys as RP  # noqa: E402
import lk_phys as PH  # noqa: E402
import lk_chain as LKC  # noqa: E402
import lk_job as LJ  # noqa: E402

CHAIN = os.path.join(HERE, "rc_chain.py")
CONFIG = os.path.join(HERE, "rc_config.json")
REC = os.path.join(HERE, "rc_rec.py")
LK_CONFIG = os.path.join(LKD, "lk_config.json")
SMOKE_STEPS = 10
RATE_GUARD = 0.9
RATE_GUARD_CFL = RP.RATE_GUARD_CFL       # 0.18 (rc_phys: the same rung rc_legs builds leg A_guard at)
ACCEPT_GUARD = 0.5                       # remark b (TO_LANE_2D_005): full_accepted / full_attempts < 0.5, any lambda
SAMPLE_RATE_MIN = 0.4
SAMPLE_CAP_BYTES = 60e9
SAMPLES_PER_GRID = {64: (20, 20), 128: (20, 20), 256: (20, 20), 512: (10, 10)}
RESTART_MAX = 3
WALL = dict(herm_s_per_pass=0.6, herm_passes_per_step=4.0, ark3=1.36, ark4=1.17, rk3=0.21, rk4=0.26)
GRID_EXTRA = {64: dict(build_nproc=8, mf=0.08, table=0.85, nproc_max=9)}
ALL_GRIDS = (64, 128, 256, 512)
LAUNCH_GRIDS = (64, 128, 256)          # TO_LANE_2D_003: 512 built, never in a launch line without Sanaa's go

_orig_build_config = LJ.build_config


def say(m):
    print("[rc_job %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


# ------------------------------------------------------------------------------------------------ config / cases
def build_config():
    c = _orig_build_config()
    c["lkr"] = dict(
        _doc=("Radiative-conduction slab sweep (constant opacity): K = lambda T^3 / rho (Gastine & Dintrans 2008 eq. 23), "
              "lambda in LAMS, everything else as 'lkh'.  Rulings TO_LANE_2D_001..004.  ARK3 spin-up, ARK4 reference "
              "legs A/B/C, HERM at acoustic-CFL rungs, ARK3/ARK4 ladders + at HERM's N, RK3/RK4 on 64^2 lambda 0.01."),
        law=RP.LAW, lams=list(RP.LAMS), grids=list(ALL_GRIDS), launch_grids=list(LAUNCH_GRIDS),
        cfl_targets=list(RP.CFL_TARGETS), cfl_cap=RP.CFL_CAP, rate_fit=RP.RATE_FIT, rate_guard=RATE_GUARD,
        rate_guard_cfl=RATE_GUARD_CFL, spin=dict(scheme="ARK3 warm", cfl=0.6, smax_plan=5.485),
        reference=dict(scheme="ARK4 warm (ARK3 fallback, ruling 2b)", legs="A dt_min, B dt_min/2 (reference), C dt_min/4 "
                       "(64, 128; on demand elsewhere)", p_window=[3.5, 4.5], p_reduced=1.8),
        samples=dict(arm="herm_lock6 (exit on)", rate_min=SAMPLE_RATE_MIN, per_grid={str(k): v for k, v in
                                                                                    SAMPLES_PER_GRID.items()},
                     cap_bytes=SAMPLE_CAP_BYTES),
        restart_max=RESTART_MAX, expected_csv="ref_2d_T3_expected_values.csv")
    return c


def grid_cases(N):
    return [(LKC.label(N, lam), float(lam)) for lam in RP.LAMS]


def lam_subset():
    v = os.environ.get("RC_LAM_SUBSET", "").strip()
    if not v:
        return None
    out = [float(x) for x in v.split(",") if x.strip()]
    bad = [x for x in out if x not in RP.LAMS]
    if bad:
        raise SystemExit("rc_job: RC_LAM_SUBSET %s not in %s" % (bad, RP.LAMS))
    return out


def w_est(N, lam):
    """the planning model of W = 1 / h_RK3 (PLAN.md section 3): lambda_max = sqrt(lam_ac^2 + (4.97 kappa_cv Sigma)^2)"""
    k = RP.kappa_cv(RP.T0, RP.RHO0, lam)
    lmax = math.sqrt((16.59 * N) ** 2 + (4.97 * k * RP.sigma_inv_dx2(N)) ** 2)
    return lmax / (0.9 * 2.51)


def est_build(a, c):
    k = LKC.case_of_label(c)
    return w_est(k["N"], k["lam"]) * LKC.cells_of(c) * 1e-6


LJ.CHAIN = CHAIN
LJ.CONFIG = CONFIG
LJ.GRID.update(GRID_EXTRA)
LJ.build_config = build_config
LJ.grid_cases = grid_cases
LJ.chi_subset = lam_subset
LJ.est_build = est_build


def ensure_config():
    txt = LJ.config_text(build_config())
    if not os.path.isfile(CONFIG) or open(CONFIG, newline="").read() != txt:
        raise SystemExit("rc_job: %s != build_config() (python -B rc_job.py config --grid 64 --out X)" % CONFIG)


# ------------------------------------------------------------------------------------------------ gate
def child(out, tid, cmd, mf="0.5", extra=None):
    cmd = [str(x) for x in cmd]
    e = dict(os.environ, **LJ.case_env(out, tid))
    e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=mf, **(extra or {}))
    with open(os.path.join(out, "log", tid + ".log"), "a") as lf:
        return subprocess.call(cmd, env=e, cwd=LJ.SI, stdout=lf, stderr=subprocess.STDOUT)


def gate(a, cfg):
    n = min(int(a.grid), 64)
    p = os.path.join(a.out, "checks", "rc_valid_%d.json" % n)
    rc = child(a.out, "rc_valid", LJ.entry(os.path.join(HERE, "rc_valid.py"), "--N", n, "--out", p))
    v = LJ.rjson(p, {}) or {}
    g = dict(ok=bool(rc == 0 and v.get("ok")), file=p, sha256=(LJ.sha(p) if os.path.isfile(p) else None),
             why=None if rc == 0 else "rc_valid rc %s failed %s" % (rc, v.get("failed")), accepted=None,
             rule="radiative law: rc_valid (9 checks) replaces phase V (the paper validated K = chi rho)")
    LJ.wjson(os.path.join(a.out, "checks", "gate.json"), g)
    say("gate (rc_valid N %d): %s" % (n, "OK" if g["ok"] else g["why"]))
    if g["ok"]:
        LJ.done_phase(a.out, "gate", dict(ok=True, v_verdict=p, v_verdict_sha256=g["sha256"]))
    return 0 if g["ok"] else 5


EXPECTED_STOP = 2          # a T^3 'stop' rule failed (a verdict)
EXPECTED_CRASH = 6         # a child crashed / left no fresh part: NO verdict (rc_job.slurm reports it as a crash)


def expected(a, cfg):
    """ONE child process per case (= per lambda; FROM_LANE_2D_014: make_ctx installs the law process-wide and rc_patch
    refuses a second lambda in one process).  Each child writes RUN/checks/expected/<case>.json with this attempt's
    token; rc_expected.merge joins them into checks/expected_check.json.  Returns 0 ok, EXPECTED_STOP (2) only for a
    T^3 stop verdict, EXPECTED_CRASH (6) when any child crashed (rc not 0 / 2, or no fresh part)."""
    LJ.need(a.out, "stage", "build")
    import rc_expected as RE
    cases = LJ.built_cases(a.out, a)
    pdir = os.path.join(a.out, "checks", "expected")
    os.makedirs(pdir, exist_ok=True)
    token = "%s-%s-%d" % (os.environ.get("SLURM_JOB_ID", "x"), os.environ.get("SLURM_RESTART_COUNT", "0"),
                          time.time_ns())
    parts = []
    for c in cases:
        p = os.path.join(pdir, c + ".json")
        rc = child(a.out, "rc_expected_" + c, LJ.entry(os.path.join(HERE, "rc_expected.py"), "--run", a.out, "--cases",
                                                       c, "--out", p, "--token", token), mf="0.3")
        say("expected %s: child rc %s" % (c, rc))
        parts.append((c, rc, p))
    r, verdict = RE.merge(a.out, parts, token)
    say("expected: verdict %s, all ok %s, stops %s, crashed %s" % (verdict, r.get("ok"), r.get("stops"),
                                                                   r.get("crashed")))
    if verdict == "ok":
        LJ.done_phase(a.out, "expected", dict(ok=True, all_checks_ok=r.get("ok"), one_lambda_per_process=True))
        return 0
    if verdict == "crash":
        say("expected: CRASH (no T^3 verdict for %s; logs %s)" % (sorted(r["crashed"]),
                                                                  os.path.join(a.out, "log", "rc_expected_<case>.log")))
        return EXPECTED_CRASH
    return EXPECTED_STOP


# ------------------------------------------------------------------------------------------------ plan
def case_info(out, c):
    s = LJ.case_summary(out, c)
    su = LJ.rjson(os.path.join(LJ.P(out)["cases"], c, "setup.json"), {}) or {}
    k = LKC.case_of_label(c)
    Tw = float(su["window_rule"]["T_window"])
    kcv = float(su.get("kappa_max_cv_start") or RP.kappa_cv(RP.T0, RP.RHO0, k["lam"]))
    return dict(W=s["W"], h=s["h_rk3"], lam_ac=s["lambda_ac"], floor_rel_l2=s["floor_rel_l2"],
                floor_scheme=s["floor_scheme"], chi=k["lam"], lam=k["lam"], N=k["N"], T_window=Tw,
                acfl_per_dt=float(su["acfl_per_dt"]), kappa_sigma=kcv * RP.sigma_inv_dx2(k["N"]),
                herm=[dict(N=n, dt=dt, acoustic_cfl=cf, heat_r_cv=dt * kcv * RP.sigma_inv_dx2(k["N"]),
                           q_pred=RP.q_pred(cf), q_pred_stiff=RP.q_pred(cf, RP.RATE_FIT["stiff_offset_dex"]))
                      for (n, dt, cf) in _unique_n(RP.herm_rungs(Tw, float(su["acfl_per_dt"])))])


def _unique_n(rungs):
    """distinct N, largest dt first (a short laptop window can map two CFL targets onto one N)"""
    out, seen = [], set()
    for r in rungs:
        if r[0] not in seen:
            seen.add(r[0])
            out.append(r)
    return out


def herm_wall(n):
    return n * WALL["herm_passes_per_step"] * WALL["herm_s_per_pass"]


def ark_at_herm(tasks, c, herm_rows, variant):
    """ruling 7: ARK3 / ARK4 rung tasks at every HERM N of case c that has none yet (appended to tasks); the ids added"""
    have = {(t["scheme"], t["N"]) for t in tasks if t["case"] == c and "N" in t}
    added = []
    for sch in ("ark3", "ark4"):
        for r in herm_rows:
            if (sch, r["N"]) in have:
                continue
            have.add((sch, r["N"]))
            tasks.append(dict(id="%s_%s__%s__N%05d" % (sch, variant, c, r["N"]), kind="rung", case=c,
                              scheme=sch, variant=variant, N=r["N"], est_steps=r["N"],
                              est_wall_s=r["N"] * WALL[sch], at_herm_N=True,
                              rule="TO_LANE_2D_001 ruling 7: ARK at HERM's N (acoustic CFL %.3f)" % r["acoustic_cfl"]))
            added.append(tasks[-1]["id"])
    return added


class LegAError(Exception):
    pass


def ref_record(out, c):
    """the reference record, from its one exact path (the path deliver and rc_selftest read)"""
    p = os.path.join(LJ.P(out)["ref_out"], "json", LJ.CAMP, "reference", c + ".json")
    return p, (LJ.rjson(p, {}) or {})


def ckpt_dir(out, c, scheme, leg):
    """rc_legs' checkpoint folder of one reference leg: RUN/rc_ref/<case>/<scheme>_<leg> (rc_legs.install_ref)"""
    return os.path.join(out, "rc_ref", c, "%s_%s" % (scheme, leg))


def ref_legs(out, c):
    """the reference legs of case c FROM THEIR OWN CHECKPOINT FILES (rc_ckpt.save: ckpt.json + ckpt.npz), the artifact
    rc_legs actually writes.  The reference record (sfc.py) keeps only named keys of rc_legs' output and never holds
    rc_legs / leg_A_guard (FROM_LANE_2D_020: job 31349861 read rec['rc_legs'], found none, STOP).  From the record only
    keys sfc writes: window, h_rk3, self_convergence.scheme.  Expected legs = rc_legs.leg_list of the same inputs
    (setup.json acfl_per_dt, T = window x h_rk3).  Per leg the checkpoint must exist and be COMPLETE and be this leg:
    key.label / leg / scheme / n / W / dt == expected, k == n, extra.final, sha256(ckpt.npz) == ckpt.json sha256; all legs
    of a case share key.u0_sha.  Returns (legs {leg: n}, info); any failure -> LegAError (fail loudly; no fallback)."""
    import rc_legs as RLG
    rp, ref = ref_record(out, c)
    why = []
    sc = ref.get("self_convergence") or {}
    scheme, W, h = sc.get("scheme"), ref.get("window"), ref.get("h_rk3")
    su = LJ.rjson(os.path.join(LJ.P(out)["cases"], c, "setup.json"), {}) or {}
    if not (ref.get("complete") and scheme in ("ark4", "ark3") and W and h):
        raise LegAError("%s: no complete reference record with self_convergence.scheme / window / h_rk3 (%s)" % (c, rp))
    if su.get("acfl_per_dt") is None:
        raise LegAError("%s: no setup.json acfl_per_dt (%s)" % (c, os.path.join(LJ.P(out)["cases"], c, "setup.json")))
    W = int(W)
    T = W * float(h)
    want = RLG.leg_list(RLG.herm_n_min(su, T), RLG.guard_n(su, T), LKC.case_of_label(c)["N"])
    legs, files, u0s = {}, {}, set()
    for leg, n in want:
        d = ckpt_dir(out, c, scheme, leg)
        pj, pz = os.path.join(d, "ckpt.json"), os.path.join(d, "ckpt.npz")
        if not (os.path.isfile(pj) and os.path.isfile(pz)):
            why.append("leg %s (n %d): checkpoint missing (%s)" % (leg, n, d))
            continue
        m = LJ.rjson(pj, {}) or {}
        k = m.get("key") or {}
        exp = dict(label=c, leg=leg, scheme=scheme, n=int(n), W=W, dt=repr(T / n))
        diff = {x: (k.get(x), v) for x, v in exp.items() if k.get(x) != v}
        if diff:
            why.append("leg %s: checkpoint key != this leg %s (%s)" % (leg, diff, pj))
            continue
        if not (int(m.get("k", -1)) == int(n) and (m.get("extra") or {}).get("final")):
            why.append("leg %s: checkpoint INCOMPLETE (k %s of n %d, final %s; %s)" % (
                leg, m.get("k"), n, (m.get("extra") or {}).get("final"), pj))
            continue
        if LJ.sha(pz) != m.get("sha256"):
            why.append("leg %s: ckpt.npz sha256 != ckpt.json sha256 (%s)" % (leg, pz))
            continue
        legs[leg] = int(k["n"])
        u0s.add(k.get("u0_sha"))
        files[leg] = dict(dir=d, k=int(m["k"]), dt=k["dt"], u0_sha=k.get("u0_sha"), npz_sha256=m.get("sha256"))
    if len(u0s) > 1:
        why.append("legs start from different states (u0_sha %s)" % sorted(u0s))
    if why:
        raise LegAError("%s: %s" % (c, "; ".join(why)))
    return legs, dict(scheme=scheme, W=W, T=T, record=rp, expected={k: v for k, v in want}, ckpt=files,
                      source="each leg's own checkpoint (RUN/rc_ref/<case>/<scheme>_<leg>/ckpt.json + .npz)")


def guard_diff(out, c):
    """|A_guard - B| at T (relative L2), restored from the two saved checkpoints (rc_legs computed it in memory, the
    record dropped it: FROM_LANE_2D_020).  The production norm: ft3d.rel_l2(u_B, u_leg), the call sfc's norms() makes
    (sfc.py: norms(u4, uo) = rel_l2(u4, uo) with u4 = load(W) = leg B).  Consistency (one independent number): |A - B|
    from the checkpoints with the same call must equal the record's self_convergence.h2_vs_h4_at_T.rel_l2 (rel 1e-12),
    else the checkpoints are not the record's arrays -> LegAError."""
    import numpy as np
    legs, info = ref_legs(out, c)
    old = list(sys.path)
    try:
        sys.path.insert(0, os.path.join(S5, "fullT_group_meeting_plots_3d", "code"))
        import ft3d as FT
    finally:
        sys.path[:] = old

    def u_of(leg):
        with np.load(os.path.join(info["ckpt"][leg]["dir"], "ckpt.npz")) as z:
            return np.array(z["u"])
    _r, ref = ref_record(out, c)
    uB = u_of("B")
    dAB = FT.rel_l2(uB, u_of("A"))
    rAB = (((ref.get("self_convergence") or {}).get("h2_vs_h4_at_T")) or {}).get("rel_l2")
    cons = bool(rAB is not None and math.isfinite(dAB) and abs(dAB - float(rAB)) <= 1e-12 * abs(float(rAB)))
    r = dict(case=c, scheme=info["scheme"], A_vs_B_rel_l2_ckpt=dAB, A_vs_B_rel_l2_record=rAB, consistent=cons,
             A_guard=None, rule="rel_l2(u_B, u_leg) = |u_B - u_leg|_2 / |u_leg|_2 at T (ft3d.rel_l2, sfc's call order); "
                                "consistency: |A - B| from the checkpoints == the record's h2_vs_h4_at_T rel_l2")
    if "A_guard" in legs:
        r["A_guard"] = dict(n=legs["A_guard"], dt=info["ckpt"]["A_guard"]["dt"],
                            diff_vs_B_at_T_rel_l2=FT.rel_l2(uB, u_of("A_guard")))
    if not cons:
        raise LegAError("%s: |A - B| from the checkpoints %r != the record's %r (%s): the checkpoints are not the "
                        "record's arrays" % (c, dAB, rAB, info["record"]))
    return r


def leg_a_check(out, plan, guard_ready=False):
    """remark c (TO_LANE_2D_005): leg A = the ARK4 arm at HERM's finest N, BY CONSTRUCTION, after any guard rewrite.
    Per case: HERM's finest N (max of plan.herm.ladder) must equal the n of a reference leg (A, or A_guard after the
    rate guard) AND an ARK4 rung task at that N must be in plan.tasks.  guard_ready (plan phase): a leg must also exist
    at the guard's rung (rc_phys.guard_rung of the plan's T_window, acfl_per_dt), so a later guard rewrite cannot break
    the identity.  The legs' n come from their own checkpoints (ref_legs), never from the record.  Any failure ->
    LegAError naming every case (fail loudly; no fallback)."""
    res, bad = {}, []
    for c in sorted(plan["herm"]["ladder"]):
        fin = max(int(n) for n in plan["herm"]["ladder"][c])
        try:
            legs, linfo = ref_legs(out, c)
            rp = linfo["record"]
        except LegAError as ex:
            bad.append(str(ex))
            res[c] = dict(ok=False, error=str(ex))
            continue
        match = [k for k in ("A", "A_guard") if legs.get(k) == fin]
        ark4 = [t["id"] for t in plan["tasks"] if t.get("case") == c and t.get("scheme") == "ark4" and
                t.get("kind") == "rung" and int(t.get("N", -1)) == fin]
        r = dict(herm_finest_N=fin, leg=(match[0] if match else None), leg_N=(legs.get(match[0]) if match else None),
                 ref_legs=legs, ark4_task=(ark4[0] if ark4 else None), record=rp, legs_from=linfo["source"],
                 scheme=linfo["scheme"])
        why = []
        if not match:
            why.append("no reference leg at HERM's finest N %d (legs %s, from the checkpoints under %s)" % (
                fin, legs or "none", os.path.join(out, "rc_ref", c)))
        if not ark4:
            why.append("no ARK4 rung task at HERM's finest N %d" % fin)
        if guard_ready:
            v = plan["cases"][c]
            ng = RP.guard_rung(v["T_window"], v["acfl_per_dt"])[0]
            r["guard_N"] = ng
            if legs.get("A_guard") != ng and legs.get("A") != ng:
                why.append("no reference leg at the rate guard's rung N %d (legs %s)" % (ng, legs or "none"))
        r["ok"] = not why
        if why:
            bad.append("%s: %s" % (c, "; ".join(why)))
        res[c] = r
    if bad:
        raise LegAError("leg A != the ARK4 arm at HERM's finest N (TO_LANE_2D_005 remark c): " + " | ".join(bad))
    return res


def rate_guard_decide(cases, herm):
    """ruling 8 + remark b (TO_LANE_2D_005).  The guard fires when EITHER
      rate    the median deciding-pass rate of full steps at the 0.65 rung > RATE_GUARD for lambda 0.01 or 0.05 (as ruled)
      accept  full_accepted / full_attempts < ACCEPT_GUARD for ANY lambda (smoke 31262213: 1 / 10 at every lambda)
    cases = plan['cases'] (chi = lambda), herm = smoke res['herm'].  Which condition fired is recorded per lambda."""
    per, rates = {}, {}
    for c in sorted(herm):
        lam = float(cases[c]["chi"])
        h = herm[c]
        q, acc, att = h.get("rate_full_median"), int(h.get("full_accepted") or 0), int(h.get("full_attempts") or 0)
        measured = abs(lam - 0.01) < 1e-12 or abs(lam - 0.05) < 1e-12
        if measured:
            rates[c] = q
        frac = (float(acc) / att) if att else None
        rf = bool(measured and q is not None and q > RATE_GUARD)
        af = bool(frac is not None and frac < ACCEPT_GUARD)
        per[c] = dict(lam=lam, rate_full_median=q, full_accepted=acc, full_attempts=att, accept_frac=frac,
                      rate_measured=measured, rate_fired=rf, accept_fired=af,
                      fired_by=[k for k, f in (("rate", rf), ("accept", af)) if f])
    fired_by = sorted(set(k for v in per.values() for k in v["fired_by"]))
    return dict(rates=rates, threshold=RATE_GUARD, accept_threshold=ACCEPT_GUARD, fired=bool(fired_by),
                fired_by=fired_by, measured_on=sorted(rates), per_lambda=per,
                rule="TO_LANE_2D_001 ruling 8 (median rate > %g, lambda 0.01 / 0.05) + TO_LANE_2D_005 remark b "
                     "(full_accepted / full_attempts < %g, any lambda)" % (RATE_GUARD, ACCEPT_GUARD))


def guard_rewrite(plan, variant):
    """the guard's ladder rewrite (ruling 8): per case drop the largest-CFL rung, add the CFL RATE_GUARD_CFL rung
    (rc_phys.guard_rung), and add ARK3 / ARK4 rung tasks at the new N (ruling 7, remark c: the ARK4 arm runs at HERM's
    new finest N).  In place; returns {case: added task ids}."""
    added = {}
    for c in sorted(plan["cases"]):
        v = plan["cases"][c]
        lad = [r for r in v["herm"] if abs(r["acoustic_cfl"] - max(x["acoustic_cfl"] for x in v["herm"])) > 1e-12]
        n, dt, cf = RP.guard_rung(v["T_window"], v["acfl_per_dt"])
        lad.append(dict(N=n, dt=dt, acoustic_cfl=cf, heat_r_cv=dt * v["kappa_sigma"], q_pred=RP.q_pred(RATE_GUARD_CFL),
                        added_by_rate_guard=True))
        v["herm"] = lad
        plan["herm"]["ladder"][c] = [r["N"] for r in lad]
        added[c] = ark_at_herm(plan["tasks"], c, lad, variant)
    cases = sorted(plan["cases"])
    plan["herm"]["tasks"] = [dict(id="herm__%s__N%04d" % (c, n), case=c, N=n, est_wall_s=herm_wall(n))
                             for c in cases for n in plan["herm"]["ladder"][c]]
    plan["herm_extra"]["tasks"] = [dict(id="herm_lock6_noexit__%s__N%04d" % (c, n), arm="herm_lock6_noexit", case=c,
                                        N=n, est_wall_s=herm_wall(n)) for c in cases for n in plan["herm"]["ladder"][c]]
    return added


def plan_phase(a, cfg):
    LJ.need(a.out, "stage", "build", "expected")
    import cmp20_plan as CPL
    info = {c: case_info(a.out, c) for c in LJ.built_cases(a.out, a)}
    bad = [(c, r["N"], r["acoustic_cfl"]) for c, v in info.items() for r in v["herm"] if r["acoustic_cfl"] > RP.CFL_CAP]
    if bad:
        say("plan: REFUSED, HERM rungs above acoustic CFL %g: %s" % (RP.CFL_CAP, bad))
        return 2
    plan = LJ.make_plan(info)
    keep = []
    for t in plan["tasks"]:
        v = plan["cases"][t["case"]]
        if t["scheme"] in ("rk3", "rk4") and not (int(v["N"]) == 64 and abs(v["chi"] - 0.01) < 1e-12):
            continue                                               # ruling 3: RK3 / RK4 on 64^2, lambda 0.01 only
        keep.append(t)
    for c, v in info.items():                                       # ruling 7: ARK3 / ARK4 at HERM's four N
        ark_at_herm(keep, c, v["herm"], CPL.VARIANT_NEW)
        for t in keep:
            if t["case"] == c and t.get("kind") == "rung":
                t["est_wall_s"] = t["N"] * WALL.get(t["scheme"], 1.0)
    for t in keep:                                                  # ext tasks: deps only on kept rungs of the case
        if t.get("kind") == "extend":
            t["deps"] = [d for d in t["deps"] if any(k["id"] == d for k in keep)]
    plan["tasks"] = keep
    for c, v in info.items():
        plan["cases"][c].update(T_window=v["T_window"], acfl_per_dt=v["acfl_per_dt"], kappa_sigma=v["kappa_sigma"],
                                lam=v["lam"], herm=v["herm"])
    plan["herm"] = dict(ladder={c: [r["N"] for r in v["herm"]] for c, v in info.items()}, cases=sorted(info),
                        tasks=[dict(id="herm__%s__N%04d" % (c, r["N"]), case=c, N=r["N"], est_wall_s=herm_wall(r["N"]),
                                    acoustic_cfl=r["acoustic_cfl"]) for c, v in info.items() for r in v["herm"]])
    plan["herm_extra"] = dict(arms=list(LJ.EXTRA_ARMS), labels=LJ.ARM_LABEL,
                              tasks=[dict(id="%s__%s__N%04d" % (arm, c, r["N"]), arm=arm, case=c, N=r["N"],
                                          est_wall_s=herm_wall(r["N"])) for arm in LJ.EXTRA_ARMS
                                     for c, v in info.items() for r in v["herm"]])
    plan["rc"] = dict(cfl_rule=RP.CFL_RULE, rate_guard=None, samples=None,
                      rulings="TO_LANE_2D_001 (3, 7, 8), 002, 003, 004")
    drop_rk_cold(plan)                           # rc fix5 ruling 3 (3 Dec): no RK3 / RK4 cold fallback in the plan
    try:                                       # remark c: leg A = the ARK4 arm at HERM's finest N (+ the guard's rung)
        plan["rc"]["leg_A"] = leg_a_check(a.out, plan, guard_ready=True)
    except LegAError as ex:
        LJ.wjson(os.path.join(a.out, "checks", "leg_A.json"), dict(ok=False, phase="plan", error=str(ex)))
        say("plan: STOP: %s" % ex)
        return 2
    LJ.wjson(os.path.join(a.out, "checks", "leg_A.json"), dict(ok=True, phase="plan", cases=plan["rc"]["leg_A"]))
    # |A_guard - B| at T from the two checkpoints (FROM_LANE_2D_020: computed by rc_legs, dropped by the record)
    gd, gbad = {}, []
    for c in sorted(info):
        try:
            gd[c] = guard_diff(a.out, c)
        except LegAError as ex:
            gbad.append(str(ex))
            gd[c] = dict(case=c, consistent=False, error=str(ex))
    LJ.wjson(os.path.join(a.out, "checks", "leg_A_guard_diff.json"), dict(ok=not gbad, cases=gd))
    say("plan: |A_guard - B| rel L2 at T (from the checkpoints): %s; |A - B| == record: %s" % (
        {c: (v.get("A_guard") or {}).get("diff_vs_B_at_T_rel_l2") for c, v in gd.items()},
        {c: v.get("consistent") for c, v in gd.items()}))
    if gbad:
        say("plan: STOP: %s" % " | ".join(gbad))
        return 2
    plan["rc"]["leg_A_guard_diff"] = gd
    LJ.wjson(LJ.P(a.out)["plan"], plan)
    rows = []
    for c, v in info.items():
        for r in v["herm"]:
            rows.append(dict(case=c, grid=v["N"], lam=v["lam"], W=v["W"], h_rk3=v["h"], T_window=v["T_window"], **r))
    LJ.wcsv(os.path.join(a.out, "report", "planned_herm_rungs_measured.csv"), rows)
    say("plan: %d comparator tasks, %d HERM (exit on), %d HERM (exit off), %d cases" % (
        len(plan["tasks"]), len(plan["herm"]["tasks"]), len(plan["herm_extra"]["tasks"]), len(info)))
    LJ.done_phase(a.out, "plan", dict(ok=bool(info), n_tasks=len(plan["tasks"]), n_herm=len(plan["herm"]["tasks"])))
    return 0 if info else 4


def herm_ladder_union(out=None):
    p = LJ.rjson(os.path.join(out or os.environ.get("RC_RUN", ""), "plan.json"), {}) or {}
    lad = (p.get("herm") or {}).get("ladder") or {}
    return sorted(set(n for v in lad.values() for n in v)) if isinstance(lad, dict) else list(lad)


# ------------------------------------------------------------------------------------------------ HERM commands
def rec_dir(out, arm, case, N, smoke=False):
    return os.path.join(out, "rec" + ("_smoke" if smoke else ""), arm, case, "N%04d" % int(N))


def sampled(out, case, N):
    p = LJ.rjson(LJ.P(out)["plan"], {}) or {}
    s = ((p.get("rc") or {}).get("samples") or {})
    return [case, int(N)] in [list(x) for x in s.get("runs", [])]


def herm_cmd(cfg, out, case, N, root, max_steps=None, samples=None, arm="on", rec=True, rec_root=None):
    smoke = root == LJ.P(out)["smoke"]
    armn = "herm_lock6" if arm == "on" else "herm_lock6_noexit"
    rd = rec_dir(out, armn, case, N, smoke) if rec_root is None else os.path.join(rec_root, armn, case, "N%04d" % int(N))
    cmd = LJ.entry(REC, "run", "--arm", arm, "--config", cfg["_path"] if isinstance(cfg, dict) else cfg, "--case", case,
                   "--N", int(N), "--out-root", root, "--rec", rd,
                   *(["--max-steps", int(max_steps)] if max_steps else []))
    if not rec:
        cmd += ["--no-rec"]
    smp = sampled(out, case, N) if samples is None else samples
    if smp and arm == "on" and not smoke:
        acc, rej = SAMPLES_PER_GRID.get(LKC.case_of_label(case)["N"], (10, 10))
        f = (LJ.rjson(LJ.P(out)["plan"], {}) or {}).get("rc", {}).get("samples", {}).get("factor", 1.0)
        na, nr = int(max(1, acc * f)), int(max(1, rej * f))
        import rc_rec as RR
        cap = 1.5 * RR.size_estimate(LKC.case_of_label(case)["N"], na + nr, 8)
        cmd += ["--samples", "--acc-max", na, "--rej-max", nr, "--max-bytes", "%.4g" % cap]
    return [str(x) for x in cmd]


def extra_cmd(out, arm, case, N, root, max_steps=None, cfgp=None):
    return herm_cmd(cfgp or CONFIG, out, case, N, root, max_steps, arm="off")


LJ.herm_cmd = herm_cmd
LJ.extra_cmd = extra_cmd


def restarts(d):
    return len(glob.glob(d + ".partial_*"))


# ------------------------------------------------------------------------------------------------ smoke
def smoke(a, cfg):
    LJ.need(a.out, "stage", "build", "expected", "plan")
    import bn_aprime as AP
    import cs9
    import hl_job as J
    LJ.clean_parent_env()
    p = LJ.P(a.out)
    plan = LJ.rjson(p["plan"])
    res = dict(herm={}, cmp=[], peaks={})
    cases = sorted(plan["cases"])
    top = {c: plan["herm"]["ladder"][c][0] for c in cases}
    # (1) HERM at the CFL 0.65 rung, SMOKE_STEPS steps, every case (alone: real peaks)
    T = []
    for c in cases:
        tid = "smoke_herm_%s" % c
        d = LJ.herm_dir(a.out, c, top[c], smoke=True)
        T.append(LJ._task(tid, herm_cmd(cfg, a.out, c, top[c], p["smoke"], SMOKE_STEPS),
                          dict(LJ.case_env(a.out, tid), BN_FINAL_MARK=os.path.join(a.out, "done", tid + ".final"),
                               BN_KHK_FRESH_DIR=d, XLA_PYTHON_CLIENT_MEM_FRACTION=repr(LJ.ALONE_CAP)), "solver",
                          done=lambda d=d: os.path.isfile(os.path.join(d, "bn_lock.json"))))
    import rc_pool as RPL
    os.environ["RC_NPROC_MAX"] = "1"
    RPL.run_dag(a.out, T, "HERM smoke (CFL 0.65 rung, %d steps), %d cases" % (SMOKE_STEPS, len(T)))
    os.environ.pop("RC_NPROC_MAX", None)
    import rc_ratelog as RL
    for c in cases:
        d = LJ.herm_dir(a.out, c, top[c], smoke=True)
        o, r = AP.run_checks(d, cfg, True) if os.path.isfile(os.path.join(d, "bn_lock.json")) else (False, {})
        lv = []
        if os.path.isfile(os.path.join(d, "passes.csv")):
            lv, _pk = RL.log_run(d, "herm_lock6", c, top[c])
        full = [x for x in lv if x["level"] == "full"]
        res["herm"][c] = dict(ok=bool(o), N=top[c], peak_bytes=r.get("peak_bytes"),
                              rate_full_median=(full[0]["q_med"] if full else None),
                              full_attempts=(full[0]["attempts"] if full else 0),
                              full_accepted=(full[0]["accepted"] if full else 0))
    pk_h = [v["peak_bytes"] for v in res["herm"].values() if v.get("peak_bytes")]
    # (2) the exit-off arm on the stiffest case
    stiff = max(cases, key=lambda c: plan["cases"][c]["chi"])
    mild = min(cases, key=lambda c: plan["cases"][c]["chi"])
    d = LJ.arm_dir(a.out, "herm_lock6_noexit", stiff, top[stiff], smoke=True)
    if not LJ.arm_done(d):
        child(a.out, "smoke_herm_off_%s" % stiff, extra_cmd(a.out, "off", stiff, top[stiff], p["smoke"], SMOKE_STEPS),
              mf=repr(LJ.ALONE_CAP), extra=dict(BN_KHK_FRESH_DIR=d))
    la = LJ.rjson(os.path.join(d, "bn_lock.json"), {}) or {}
    pk = ((LJ.rjson(os.path.join(d, "row.json"), {}) or {}).get("peak_memory") or {}).get("peak_bytes_in_use")
    res["herm_off"] = dict(case=stiff, ok=bool(la.get("ok")) and LJ.arm_done(d), peak_bytes=pk)
    if pk:
        pk_h.append(int(pk))
    # (3) comparator dry runs at their finest planned rung (+ RK on 64^2 lambda 0.01)
    pk_c = []
    for case in (stiff, mild):
        for scheme in ("ark3", "ark4", "rk3", "rk4"):
            Ns = [t["N"] for t in plan["tasks"] if t["case"] == case and t["scheme"] == scheme and t["kind"] == "rung"]
            if not Ns:
                continue
            tid = "smoke_cmp_%s_%s" % (scheme, case)
            variant = "cold" if scheme.startswith("rk") else "warm"
            rc = child(a.out, tid, LJ.entry(os.path.join(LJ.CMP20, "cmp20_cmp.py"), "dry", "--plan", p["plan"], "--case",
                                            case, "--scheme", scheme, "--variant", variant, "--N", max(Ns), "--steps",
                                            LJ.CMP_SMOKE_STEPS, "--out", p["smoke"]), mf=repr(LJ.ALONE_CAP))
            dj = LJ.rjson(os.path.join(p["smoke"], "dry", "cmp_%s_%s_%s.json" % (scheme, variant, case)), {}) or {}
            pkc = (dj.get("peak_memory_process") or {}).get("peak_bytes_in_use")
            res["cmp"].append(dict(case=case, scheme=scheme, N=max(Ns), rc=rc, ok=bool(rc == 0 and dj.get("ok")),
                                   peak_bytes=pkc, wall_per_step_s=dj.get("wall_per_step_s")))
            if pkc:
                pk_c.append(int(pkc))
    # (4) rate guard (ruling 8 + remark b): median rate > 0.9 (lambda 0.01 / 0.05) OR accepted / attempts < 0.5 (any)
    res["rate_guard"] = rate_guard_decide(plan["cases"], res["herm"])
    if res["rate_guard"]["fired"]:
        import cmp20_plan as CPL
        res["rate_guard"]["ark_added"] = guard_rewrite(plan, CPL.VARIANT_NEW)
    say("rate guard: fired %s by %s; per lambda %s" % (
        res["rate_guard"]["fired"], res["rate_guard"]["fired_by"],
        {c: (v["rate_full_median"], "%d/%d" % (v["full_accepted"], v["full_attempts"]), v["fired_by"])
         for c, v in res["rate_guard"]["per_lambda"].items()}))
    # remark c: leg A = the ARK4 arm at HERM's finest N after the rewrite; else STOP before the plan is written
    try:
        res["leg_A"] = dict(ok=True, cases=leg_a_check(a.out, plan))
    except LegAError as ex:
        res["leg_A"] = dict(ok=False, error=str(ex))
        res["ok"] = False
        LJ.wjson(os.path.join(a.out, "checks", "leg_A.json"), dict(res["leg_A"], phase="smoke"))
        LJ.wjson(os.path.join(a.out, "done", "smoke.json"), res)
        say("smoke STOP: %s (plan.json not rewritten)" % ex)
        return 3
    LJ.wjson(os.path.join(a.out, "checks", "leg_A.json"), dict(res["leg_A"], phase="smoke"))
    # (5) field samples: rungs whose predicted rate (anchored on the smoke's measured 0.65-rung rate) is >= 0.4
    runs_s = []
    for c in cases:
        q65 = res["herm"][c]["rate_full_median"]
        for r in plan["cases"][c]["herm"]:
            qr = (q65 * (r["acoustic_cfl"] / plan["cases"][c]["herm"][0]["acoustic_cfl"]) ** RP.RATE_FIT["b"]
                  if q65 is not None else r["q_pred"])
            if qr >= SAMPLE_RATE_MIN:
                runs_s.append([c, r["N"]])
    import rc_rec as RR
    acc, rej = SAMPLES_PER_GRID.get(int(a.grid), (10, 10))
    est = sum(RR.size_estimate(int(a.grid), acc + rej, 5) for _ in runs_s)
    factor = 1.0
    while est * factor > SAMPLE_CAP_BYTES / 3.0 and factor > 0.05:   # a third of the 60 GB cap per launched stage
        factor *= 0.5
    plan["rc"]["samples"] = dict(runs=runs_s, per_run=[acc, rej], factor=factor, projected_bytes=est * factor,
                                 rule="exit-ON arm; rungs with rate >= %g; per run %d acc + %d rej (x factor); a third "
                                      "of the 60 GB cap per stage" % (SAMPLE_RATE_MIN, acc, rej))
    plan["rc"]["rate_guard"] = res["rate_guard"]
    plan["rc"]["leg_A"] = res["leg_A"]["cases"]
    LJ.wjson(p["plan"], plan)
    res["samples"] = plan["rc"]["samples"]
    # (6) restart identity (TO_LANE_2D_004): uninterrupted vs killed-and-rerun, same case / rung / steps
    res["restart_identity"] = restart_identity(a, cfg, mild, top[mild])
    # (7) recorder identity: rc_rec ON vs OFF
    res["recorder_identity"] = recorder_identity(a, cfg, mild, top[mild])
    # (8) the own legs' checkpoint identity (ARK3, ARK4: stopped + resumed == uninterrupted)
    pj = os.path.join(a.out, "checks", "leg_identity.json")
    rc = child(a.out, "rc_selftest", LJ.entry(os.path.join(HERE, "rc_selftest.py"), "--run", a.out, "--case", mild,
                                              "--out", pj), mf="0.4")
    res["leg_identity"] = dict(rc=rc, **(LJ.rjson(pj, {}) or {}))
    # (9) caps per kind: 1.8 x the measured peak (hl_job.caps), packed by rc_pool
    card = cs9.card_mib()
    caps = {}
    for kind, pks in (("herm", pk_h), ("cmp", pk_c)):
        if not pks:
            caps[kind] = dict(mf=LJ.ALONE_CAP, why="no measured peak: alone at 0.90")
            continue
        try:
            mf, n = J.caps(max(pks), card)
        except SystemExit as ex:
            mf, n = LJ.ALONE_CAP, 1
        caps[kind] = dict(mf=mf, per_card=n, peak_bytes=max(pks))
    res["caps"] = caps
    ok = (all(v["ok"] for v in res["herm"].values()) and res["herm_off"]["ok"] and all(r["ok"] for r in res["cmp"]) and
          res["restart_identity"].get("ok") and res["recorder_identity"].get("ok") and res["leg_identity"].get("ok")
          and res["leg_A"].get("ok"))
    res["ok"] = bool(ok)
    LJ.wjson(os.path.join(a.out, "done", "smoke.json"), res)
    say("smoke %s: HERM %s; rate guard %s; restart %s; recorder %s; legs %s; caps %s" % (
        "OK" if ok else "STOP", {c: (v["ok"], v["rate_full_median"]) for c, v in res["herm"].items()},
        res["rate_guard"], res["restart_identity"].get("ok"), res["recorder_identity"].get("ok"),
        res["leg_identity"].get("ok"), caps))
    if ok:
        LJ.done_phase(a.out, "smoke", dict(ok=True, caps=caps))
    return 0 if ok else 3


def _ident(new, stored, out):
    sys.path.insert(1, os.path.join(S5, "lk_mode_sign_20261130"))
    import ms_ident as MI
    res, rc = MI.check(new, stored)
    LJ.wjson(out, res)
    return dict(ok=rc == 0, rc=rc, file=out)


def restart_identity(a, cfg, case, N):
    root = os.path.join(a.out, "smoke_restart")
    da = os.path.join(root, "uninterrupted")
    db = os.path.join(root, "restarted")
    steps = 6
    for d in (da, db):
        os.makedirs(d, exist_ok=True)
    dA = os.path.join(da, "runs", "herm_lock6", case, "N%04d" % int(N), "plain_smoke")
    if not os.path.isfile(os.path.join(dA, "summary.json")):
        child(a.out, "restart_A", herm_cmd(cfg, a.out, case, N, os.path.join(da, "runs"), steps, rec=False),
              mf=repr(LJ.ALONE_CAP), extra=dict(BN_KHK_FRESH_DIR=dA))
    dB = os.path.join(db, "runs", "herm_lock6", case, "N%04d" % int(N), "plain_smoke")
    wall = float((LJ.rjson(os.path.join(dA, "summary.json"), {}) or {}).get("wall_s") or 120.0)
    if not os.path.isfile(os.path.join(dB, "summary.json")):
        e = dict(os.environ, **LJ.case_env(a.out, "restart_B"))
        e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=repr(LJ.ALONE_CAP),
                 BN_KHK_FRESH_DIR=dB)
        cmd = [str(x) for x in herm_cmd(cfg, a.out, case, N, os.path.join(db, "runs"), steps, rec=False)]
        with open(os.path.join(a.out, "log", "restart_B.log"), "a") as lf:
            pr = subprocess.Popen(cmd, env=e, cwd=LJ.SI, stdout=lf, stderr=subprocess.STDOUT)
            try:
                pr.wait(timeout=max(30.0, 0.5 * wall))
            except subprocess.TimeoutExpired:
                pr.terminate()
                pr.wait(timeout=120)
            killed = pr.returncode
        child(a.out, "restart_B", cmd, mf=repr(LJ.ALONE_CAP), extra=dict(BN_KHK_FRESH_DIR=dB))
    else:
        killed = None
    r = _ident(dB, dA, os.path.join(a.out, "checks", "restart_identity.json"))
    r.update(killed_rc=killed, partials=restarts(dB), steps=steps, case=case, N=N)
    return r


def recorder_identity(a, cfg, case, N):
    root = os.path.join(a.out, "smoke_recorder")
    d_on = os.path.join(root, "on", "runs", "herm_lock6", case, "N%04d" % int(N), "plain_smoke")
    d_off = os.path.join(root, "off", "runs", "herm_lock6", case, "N%04d" % int(N), "plain_smoke")
    for tag, d, rec in (("rec_on", d_on, True), ("rec_off", d_off, False)):
        if not os.path.isfile(os.path.join(d, "summary.json")):
            cmd = herm_cmd(cfg, a.out, case, N, os.path.join(root, tag.split("_")[1], "runs"), SMOKE_STEPS, rec=rec,
                           samples=False, rec_root=os.path.join(root, "rec"))
            if rec:
                cmd += ["--samples", "--acc-max", 2, "--rej-max", 2]
            child(a.out, "recident_" + tag, cmd, mf=repr(LJ.ALONE_CAP), extra=dict(BN_KHK_FRESH_DIR=d))
    return _ident(d_on, d_off, os.path.join(a.out, "checks", "recorder_identity.json"))


# ------------------------------------------------------------------------------------------------ runs
SELF = os.path.abspath(__file__)
RK_DROP_RULING = ("Sanaa 3 Dec 2026 ~11:50 (rc fix5, ruling 3): the RK3 / RK4 cold FALLBACK runs (the conditional 0.7 "
                  "h_est rungs, lk_job rkfallback) are dropped from the radiative plan; the RK3 / RK4 primaries stay; the "
                  "dropped tasks are kept here, never run")


def drop_rk_cold(plan):
    """ruling 3 of 3 Dec (rc fix5): every RK3 / RK4 FALLBACK task (t['fallback'] true: the conditional 0.7 h_est run of
    lk_job.rkfallback) leaves plan['tasks'] and is recorded under plan['rc']['rk_cold_dropped'] (ruling, the task dicts,
    when); deps on them are removed.  The primaries (0.9 h_est) and the other RK rungs stay.  In place; the dropped ids
    (empty when there is none left, so it is idempotent)."""
    drop = [t for t in plan.get("tasks", []) if t.get("scheme") in ("rk3", "rk4") and t.get("fallback")]
    if not drop:
        return []
    ids = {t["id"] for t in drop}
    plan["tasks"] = [t for t in plan["tasks"] if t["id"] not in ids]
    for t in plan["tasks"]:
        if t.get("deps"):
            t["deps"] = [d for d in t["deps"] if d not in ids]
    rec = plan.setdefault("rc", {}).setdefault("rk_cold_dropped", dict(ruling=RK_DROP_RULING, tasks=[], events=[]))
    rec["tasks"].extend(drop)
    rec["events"].append(dict(utc=time.strftime("%FT%TZ", time.gmtime()), job=os.environ.get("SLURM_JOB_ID"),
                              tree=os.environ.get("RC_TREE"), ids=sorted(ids)))
    return sorted(ids)


def reroute_self_calls(T):
    """rc fix5 (b): lk_job.run_tasks builds the hermext / armext / rkfallback tasks as `python -B lk_job.py <phase> ...
    --config rc_config.json` (os.path.abspath(lk_job.__file__)): a plain lk_job child, without rc_job's in-memory
    patches, refuses the radiative config (config_ok, rc 2: job 31385907, hermext__LKHr1em2_64).  Every such task is
    pointed at rc_job.py instead (rc_job.PHASES holds lk_job's hermext / armext / rkfallback; rc_job.main applies every
    patch: build_config + 'lkr', CHAIN, herm_cmd -> rc_rec, extra_cmd, herm_ladder, pool), the same arguments.  The
    config refusal itself is unchanged in both mains.  In place; the ids rerouted."""
    lk = os.path.realpath(os.path.splitext(LJ.__file__)[0] + ".py")
    done = []
    for t in T:
        cmd = list(t.cmd)
        hit = [i for i, x in enumerate(cmd) if str(x).endswith(".py") and os.path.realpath(str(x)) == lk]
        if hit:
            for i in hit:
                cmd[i] = SELF
            t.cmd = cmd
            done.append(t.id)
    return done


def run_tasks(a, cfg, out):
    sm = LJ.rjson(os.path.join(out, "done", "smoke.json"), {}) or {}
    caps = sm.get("caps") or {}
    T = LJ.run_tasks(a, cfg, out)
    rr = reroute_self_calls(T)
    if rr:
        say("runs: %d lk_job self-call task(s) routed through rc_job.py (rc fix5 b): %s" % (len(rr), rr))
    plan = LJ.rjson(LJ.P(out)["plan"])
    herm_ids = {h["id"]: h for h in plan["herm"]["tasks"]}
    herm_ids.update({h["id"]: h for h in (plan.get("herm_extra") or {}).get("tasks", [])})
    for t in T:
        kind = "herm" if (t.id.startswith("herm") or t.id.startswith("armext") or t.id.startswith("hermext")) else "cmp"
        t.env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "%.3f" % float((caps.get(kind) or {}).get("mf", LJ.ALONE_CAP))
        t.est = -float(t.est)                                       # guard 1: shortest first
        if t.id in herm_ids:
            h = herm_ids[t.id]
            d = (LJ.herm_dir(out, h["case"], h["N"]) if t.id.startswith("herm__")
                 else LJ.arm_dir(out, h.get("arm", "herm_lock6_noexit"), h["case"], h["N"]))
            n = restarts(d)
            fm = os.path.join(out, "done", t.id + ".final")
            if n >= RESTART_MAX and not os.path.exists(fm):        # guard 3
                with open(fm, "w") as fh:
                    fh.write("%s: restarted %d times without finishing -- not restarted again (TO_LANE_2D_004 guard 3)\n"
                             % (time.strftime("%F %T"), n))
    return T


def runs(a, cfg):
    LJ.need(a.out, "stage", "build", "plan", "smoke")
    LJ.clean_parent_env()
    import rc_pool as RPL
    pp = LJ.P(a.out)["plan"]
    plan = LJ.rjson(pp)
    dropped = drop_rk_cold(plan)                                   # ruling 3 (3 Dec): RK3 / RK4 fallbacks out of the plan
    if dropped:
        keep = pp + ".pre_rk_drop"
        if not os.path.exists(keep):
            shutil.copyfile(pp, keep)                              # the plan as it was (kept, never deleted)
        LJ.wjson(pp, plan)
        LJ.wjson(os.path.join(a.out, "checks", "rk_cold_dropped.json"), plan["rc"]["rk_cold_dropped"])
        say("runs: RK3 / RK4 cold fallbacks dropped from the plan (%s): %s; old plan kept as %s" % (RK_DROP_RULING,
                                                                                                 dropped, keep))
    T = run_tasks(a, cfg, a.out)
    rc = RPL.run_dag(a.out, T, "radiative slab N %d: HERM (rc_rec) + comparators, %d tasks" % (a.grid, len(T)))
    fl = [x for x in LJ.failed_tasks(a.out, tasks=T) if x["id"] in {t.id for t in T}]
    rs = {}
    for d in glob.glob(os.path.join(a.out, "runs", "herm_lock6*", "*", "N*", "plain")):
        rs[d] = restarts(d)
    LJ.wjson(os.path.join(a.out, "report", "restart_counts.json"), dict(counts=rs, rule="TO_LANE_2D_004 guard 2"))
    LJ.done_phase(a.out, "runs", dict(ok=True, clean=not fl and rc == 0, rc=rc, n=len(T), failed=fl))
    return 0 if (rc == 0 and not fl) else 4


def pool(out, tasks, label, nproc):
    """lk_job.pool -> rc_pool (memory-aware); nproc caps the count (alone tables: 1)"""
    import rc_pool as RPL
    old = os.environ.get("RC_NPROC_MAX")
    os.environ["RC_NPROC_MAX"] = str(int(nproc))
    try:
        rc = RPL.run_dag(out, tasks, label)
    finally:
        if old is None:
            os.environ.pop("RC_NPROC_MAX", None)
        else:
            os.environ["RC_NPROC_MAX"] = old
    import cs
    bad = [t.id for t in tasks if not cs.ok(out, t)]
    if bad:
        with open(os.path.join(out, "done", "pool_failures.jsonl"), "a") as fh:
            for b in bad:
                fh.write(json.dumps(dict(id=b, label=label, utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")
    return 1 if (rc or bad) else 0


LJ.pool = pool


def ratelog(a, cfg):
    LJ.need(a.out, "runs")
    import rc_ratelog as RL
    r = RL.sweep(a.out)
    LJ.done_phase(a.out, "ratelog", dict(ok=r["ok"], n_rows=r["n_rows"]))
    return 0 if r["ok"] else 6


def deliver(a, cfg):
    rc = LJ.deliver(a, cfg)
    dst = (LJ.rjson(os.path.join(a.out, "done", "phase_deliver.json"), {}) or {}).get("dst")
    if dst:
        for f in ("checks/expected_check.json", "checks/restart_identity.json", "checks/recorder_identity.json",
                  "checks/leg_identity.json", "report/restart_counts.json", "report/planned_herm_rungs_measured.csv",
                  "ratelog/summary_levels.csv", "done/smoke.json"):
            s = os.path.join(a.out, f)
            if os.path.isfile(s):
                shutil.copyfile(s, os.path.join(dst, os.path.basename(f)))
        refs = []
        pl = LJ.rjson(LJ.P(a.out)["plan"], {}) or {}
        for c in pl.get("cases", {}):
            refs.append(reference_legs_row(a.out, c, (pl.get("rc") or {}).get("leg_A_guard_diff", {}).get(c)))
        LJ.wcsv(os.path.join(dst, "reference_legs.csv"), refs)
        bad = [r["case"] for r in refs if r.get("legs_error")]
        if bad:
            say("deliver: reference legs FAILED for %s (reference_legs.csv legs_error)" % bad)
            rc = rc or 7
    return rc


def reference_legs_row(out, c, gd=None):
    """one reference_legs.csv row: the record's self_convergence + the legs' n from their own checkpoints (ref_legs);
    a missing / incomplete checkpoint -> legs_error filled (deliver returns non-zero), never an empty legs column"""
    _p, r = ref_record(out, c)
    sc = r.get("self_convergence") or {}
    row = dict(case=c, scheme=sc.get("scheme"), verdict=sc.get("verdict"), p=sc.get("order_at_T"),
               p_used=sc.get("p_used"), E=sc.get("richardson_err_h4_at_T"), legs=None, legs_error=None,
               A_guard_vs_B_rel_l2=((gd or {}).get("A_guard") or {}).get("diff_vs_B_at_T_rel_l2"))
    try:
        row["legs"] = json.dumps(ref_legs(out, c)[0], sort_keys=True)
    except LegAError as ex:
        row["legs_error"] = str(ex)
    return row


PHASES = dict(LJ.PHASES, gate=gate, expected=expected, plan=plan_phase, smoke=smoke, runs=runs, ratelog=ratelog,
              deliver=deliver)
PHASES.pop("resumeaudit", None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=tuple(PHASES) + ("config",))
    ap.add_argument("--grid", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--v-run", default=None)
    ap.add_argument("--date", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--arm", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "config":
        with open(a.config, "w", newline="") as fh:
            fh.write(LJ.config_text(build_config()))
        print("wrote %s" % a.config)
        return 0
    if int(a.grid) not in ALL_GRIDS and int(a.grid) not in LJ.test_grid():
        raise SystemExit("rc_job: grid %d not in %s" % (a.grid, ALL_GRIDS))
    os.environ["RC_RUN"] = a.out
    LJ.herm_ladder = lambda: herm_ladder_union(a.out)
    os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "log"), exist_ok=True)
    cfg = LJ.load_cfg(a.config)
    if a.cmd not in ("dry",):
        okc, why = LJ.config_ok(cfg)
        if not okc:
            say("REFUSED: config %s" % why)
            return 2
    return PHASES[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
