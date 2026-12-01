"""lk_job.py -- ONE grid of the Lecoanet slab sweep (N x 2N x 5, N = 128 | 256 | 512; chi = lk_phys.CHIS, 6 cases) through
the SAME production chain as the 3-D TGV sweep and the six KH conductions.  ONE ORCD GPU job per grid (lk_job.slurm,
mit_normal_gpu, one L40S, requeue + resume).  No jax in this process: every GPU step is a child launched through
`lk_chain.py entry` (the slab labels registered in memory, lk_chain's header) and packed by cs.py's pool under cs9's card
check.  Every phase is resumable (RUN/done/phase_<p>.json; inside a phase the pool's task markers, the spin-up / reference
checkpoints, the run folders).  ADDITIVE: every step is an existing entry, unchanged:
  gate     (CPU) phase V's verdict: RUN_V/V_VERDICT.json must say V_PASS true (lk_sweep.gate; only V_PASS is read --
           Sanaa 23 Nov: V carries no HERM tasks, no H field is consulted).  Not passed -> exit 5, nothing else runs
  stage    (CPU) config == build_config() (bn_khk.build_config() = bn_config_v2.json + khk, + the 'lkh' block); the lock
           code == the config's lock_code_sha256 AND every file of sweep10's CODE_SHA256_hl.txt has the same sha in this
           tree; x3_heatpc.py sha (the x-y MG's base); the ladder == hl_job10.LADDER_KH; the labels
  build    (GPU pool) per case: setup (lk_chain setup: u(0) -> RK3 spin-up to t0 2 -> h_RK3, W) -> ref (cs_ltj ref = sfc's
           smooth flux d, 48 h_RK3 warm-up, RK3 at h/4 over W, h/8 + h/2 legs, Richardson) -> samples (cs_samples);
           prices (cs_prices).  Longest first (the reference of the stiffest case spans segments, checkpointed)
  plan     (CPU) the comparator plan in cmp20's format (group cs16): RK3 / RK4 stability search + band + ladder
           (cmp20_plan.DT_LIM_GUESS, FLOOR_STOP); ARK3 / ARK4 6 warm rungs + the extension task (see ark_ladder)
  smoke    (GPU) one locked-HERM rung (N 160, 3 steps, bn_lock_run, live lock settings asserted) per case; cmp20_cmp dry
           (6 steps) RK3 / RK4 / ARK3 / ARK4 on the stiffest case + ARK3 / ARK4 on the mildest; a dry ARK table on the
           stiffest.  Peaks -> caps (hl_job.caps, <= nproc_max, cs9 packing)
  vtable   (GPU) each case's V2 price table ALONE on the card (cs_table, cs.table_tasks' 3 HERMES dts)
  runs     (GPU pool) locked HERM at hl_job10.LADDER_KH (19 rungs x 6 cases, bn_lock_run, NaN guard) + every comparator
           task of the plan (cmp20_cmp run), longest first, packed
  cmptable (GPU) per case ALONE: the ARK3 / ARK4 families at every completed ARK rung (cmp20_table)
  price    (CPU) the HERM runs priced per solve by sweep10's pricers (hl_price10i + the hl_price10kb cross-check) through
           bn_khk_price's steps, pointed at this grid's cases in memory
  deliver  (CPU) RUN/deliver/lecoanet_slab_<N>_<date>/: cases.csv, runs_all_methods.csv, targets.csv,
           cost_at_targets.csv (kc_tables' rows / targets / envelope reading, unchanged), checks.json (kc_tables' checks
           + the HERM lock audit of this job's runs + the slab identity check across ALL methods), provenance.json,
           README.md
  dry      (laptop / login) the plan from the lk_sweep estimates, counts, wall / memory estimate; nothing launched
    python -B lk_job.py gate|stage|build|plan|smoke|vtable|runs|cmptable|price|deliver|dry|config --grid N --out RUN
Exit: 0 ok; 2 refused; 3 smoke failed; 4 a pool / table failed; 5 V not passed; 6 a delivery check failed."""
import argparse
import csv
import json
import math
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
CS16 = os.path.join(S5, "nn2_inloop1", "cs16")
WP16 = os.path.join(S5, "nn2_inloop1", "wp16")
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
CMP20 = os.path.join(S5, "cmp20")
HLD = os.path.join(S5, "hermlocked")
KC = os.path.join(S5, "khk6_cmp")
LTJ = os.path.join(S5, "lean_two_jobs", "code")
for _d in (LTJ, HLD, CS16, WP16, CMP20, BNV, KC, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import lk_phys as PH  # noqa: E402
import lk_chain as LKC  # noqa: E402

PY = sys.executable
CHAIN = os.path.join(HERE, "lk_chain.py")
ARM = "herm_lock6"
CAMP = "halves_fullT_vs_ark3_3d"
CONFIG = os.path.join(HERE, "lk_config.json")
SWEEP10 = "/orcd/scratch/orcd/010/sanaamz/hermlocked3d/sweep10"
LADDER = (6, 8, 10, 14, 20, 24, 28, 34, 40, 57, 70, 80, 90, 113, 160, 320, 640, 1280, 1810)   # hl_job10.LADDER_KH
SMOKE_N, SMOKE_STEPS, CMP_SMOKE_STEPS = 160, 3, 6
# RK3 / RK4 (Sanaa 24 Nov: no stability search, no ladder): the estimated stability step h_est = 0.9 x C / |lambda_max|
# at t0 (the setup record's measurement, ljc's power iteration), C = the real-axis stability bound of the method: RK3
# 2.51 (ljc.H_FAC's), RK4 2.785 (= 2.51 x cmp20_plan.DT_LIM_GUESS['rk4'] 1.11, the measured RK4 / RK3 limit ratio);
# so h_est(RK3) = h_RK3 and h_est(RK4) = (2.785 / 2.51) h_RK3.  Runs at dt = 0.9 h_est and h_est / 2 (N = ceil(T /
# dt)); if the 0.9 h_est run is not stable (cmp20_cmp.is_stable: completed, rel l2 <= 0.1; the NaN / growth guards
# count as not stable) ONE fallback at 0.7 h_est, recorded; nothing else
RK_C = {"rk3": 2.51, "rk4": 2.785}
RK_FACS = (0.9, 0.5)                  # Sanaa 24 Nov: h_est / 4 dropped
RK_FALLBACK = 0.7
# HERM ladder extension (main's ruling 23 Nov, Q5): beyond the finest LADDER_KH rung, finer rungs N x 1.4 (ceil) while a
# norm of the finest completed rung is above HERM_EXT_STOP (the RK ladders' cmp20_plan.FLOOR_STOP), capped at N = 4 W
HERM_EXT_FAC, HERM_EXT_STOP, HERM_EXT_CAP_W = 1.4, 5e-10, 4
# Sanaa 24 Nov (final): a second HERM arm, the exit rule OFF (lk_herm_arm.py), on the SAME cases / rungs; no HERMES
EXTRA_ARMS = ("herm_lock6_noexit",)
ARM_LABEL = {"herm_lock6": "HERM locked (exit rule on)", "herm_lock6_noexit": "HERM locked (exit rule off)"}
ALL_ARMS = ("herm_lock6",) + EXTRA_ARMS
EXTRA_RUN = os.path.join(HERE, "lk_herm_arm.py")
# every completed run of every arm stores these (sweep10 / khk6_1's files), non-empty (deliver check run_storage)
STORE_ALL = ("passes.csv", "pieces.csv", "steps.csv", "solves.csv", "solves_k.csv", "solves_k_check.json", "row.json",
             "summary.json", "errors.csv", "hl_records/hl_rec.json", "hl_records/passes.csv", "hl_records/pieces.csv",
             "hl_records/steps.csv", "hl_records/runs.csv", "hl_records/start.csv", "hl_records/ledger_by_step.json")
STORE_ARM = {"herm_lock6": ("bn_lock.json", "bn_herm.json", "bn_scalars.csv"),
             "herm_lock6_noexit": ("bn_lock.json", "bn_herm.json", "bn_scalars.csv")}
DECLARED = dict(
    scheme_norm=("slab rule (main's ruling 23 Nov, Q1): the scheme norm treats the z momentum as a ZERO field (scale 1, "
                 "e6_scheme.Norm's own rule for s = 0) -- it is zero by symmetry on the z-uniform slab but carries "
                 "round-off (5.1e-16 / 5.6e-16 max |rho w| at the laptop slab's spun-up / warmed start, which weighted it "
                 "~1e15 x and made the reference self-convergence FLAG); identical for every method, the solves' weights "
                 "and every error (lk_chain.S6Slab); per-case magnitude in cases.csv (rho_w_max_start)"),
    abs_guard=("slab rule (Q2): cmp20's absolute instability guard takes the z-momentum start value by the same rule "
               "(scale 1; it fired a false BREAK on ARK3 when the 5e-16 round-off grew 10x); every other field and the "
               "density / pressure checks unchanged (lk_chain.reg_cmp20)"),
    spinup_flux=("production procedure (Q3): RK3 spin-up t 0 -> 2 on the production HLLC flux, then sfc's ref stage sets "
                 "d = 0.1 x mean sound speed at t0 and warms up 48 h_RK3 on the smooth flux (as the KH six); d per case "
                 "in cases.csv (smooth_flux_d)"),
    ark_ladder=("ARK3 / ARK4 rungs (Q4): cmp20_plan's KH kappa0 0.006 ladder span (dt 10.2 .. 0.6 / 15.7 .. 2.0 h_RK3) "
                "taken in acoustic steps h_ac = 0.9 x 2.51 / lambda_ac, 6 geometric rungs, + cmp20's extension task"),
    herm_ladder=("locked HERM (Q5): hl_job10.LADDER_KH, then finer rungs x 1.4 beyond its finest while either norm of the "
                 "finest completed rung is above 5e-10, capped at N = 4 W; also stopped once that rung is within 5 x the "
                 "reference's own Richardson error in both norms (kc_tables' usable-target floor: finer rungs cannot be "
                 "measured; laptop slab: the extension ran to the cap on a 4e-7 floor; ACCEPTED by main 23 Nov), the 4 W cap the "
                 "outer bound; the stop that fired per case = stop_rule in the record (extension recorded per case: "
                 "runs/herm_lock6/<case>/herm_extension.json)"),
    comparator_search=("RK3 / RK4 (Sanaa 24 Nov, supersedes Q7): NO stability search and no ladder -- each method at "
                       "dt = 0.9 h_est and h_est / 2 (h_est / 4 dropped, Sanaa 24 Nov) with h_est = 0.9 x C / |lambda_max| at t0 (C = 2.51 RK3, "
                       "2.785 RK4); ONE fallback at 0.7 h_est only if the 0.9 h_est run is not stable; estimate, dts and "
                       "outcomes in rk_runs.csv"),
    herm_arms=("Sanaa 24 Nov: two locked-HERM arms on the same cases and rungs (the ladder + each case's extension "
               "rungs, decided by the exit-rule-on arm): 'HERM locked (exit rule on)' = herm_lock6 through bn_lock_run; "
               "'HERM locked (exit rule off)' = the lock6 flags with ONLY exit_rule false, through the same path "
               "(lk_herm_arm.py: hl_job10.run_cs, the same recorder / guard / records).  No HERMES arm (a new HERMES "
               "will be retrained separately).  Comparators RK3 / RK4 / ARK3 / ARK4 unchanged (ARK solve tol 1e-12)"))

# ARK ladders (cmp20_plan's KH rule transferred, see ark_ladder): the KH six's least heat-dominated case (kappa0 0.006)
# spans dt = 10.2 .. 0.6 h_RK3 (ARK3) and 15.7 .. 2.0 h_RK3 (ARK4) in 6 geometric rungs; on the slab the same span is
# taken in ACOUSTIC steps h_ac = 0.9 x 2.51 / lambda_ac (lambda_ac = the power iteration on J - J_G at the start, the setup
# record's stiffness_start), so a conduction-stiff case gets the coarse ARK rungs its implicit heat allows
ARK_SPAN = {"ark3": (10.2, 0.6), "ark4": (15.7, 2.0)}
# per-grid scheduling: build processes and caps (cs9 rule nproc (cap card + 512 MiB) <= 0.9 card, 46068 MiB L40S),
# memory scales with cells = 10 N^2 (64^3 = 262144: KH build peaks <= 4.3 GB per process)
GRID = {128: dict(build_nproc=6, mf=0.12, table=0.85, nproc_max=9),
        256: dict(build_nproc=5, mf=0.15, table=0.85, nproc_max=9),
        512: dict(build_nproc=3, mf=0.25, table=0.90, nproc_max=9)}
# wall model (s per step alone on the L40S, RK3): 1.05e-7 x cells (lk_sweep: cmp20 RK3 64^3 alone); HERM step ~ 6 RK3
# steps, ARK ~ 10 (lk_sweep's model; the smoke measures the real ones)
RK3_S_PER_CELL = (0.11 / 4.0) / 64 ** 3
STEP_X = {"rk3": 1.0, "rk4": 4.0 / 3.0, "ark3": 10.0, "ark4": 12.0, "herm": 6.0}


def say(m):
    print("[lk_job %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def rjson(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wcsv(p, rows, cols=None):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cols = cols or (list(rows[0].keys()) if rows else ["empty"])
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------------------------------ cases / config
def grid_cases(N):
    return [(LKC.label(N, c), float(c)) for c in PH.CHIS]


def test_grid():
    """laptop tests: LK_CHAIN_TEST_GRIDS makes the small grids legal here too (refused inside Slurm by lk_chain)"""
    return [int(x) for x in os.environ.get("LK_CHAIN_TEST_GRIDS", "").split(",") if x]


def build_config():
    import bn_khk as BK
    c = BK.build_config()
    c["lkh"] = dict(
        _doc=("Lecoanet 2016 KH slab sweep (lk_phys / lk_patch / lk_chain): grids N x 2N x 5 (dz = 4 dx), chi = "
              "lk_phys.CHIS, nu = 2e-5, mu = nu rho, K = chi rho, x-y multigrid, the KH numerical setup (upwind-5, "
              "positivity limiters), the sfc smooth flux after the 48 h_RK3 warm-up; locked HERM (herm_lock6 = quintic "
              "lock6, exit rule B 19, start tol 3e-10, no NN1) through bn_lock_run UNCHANGED; comparators through cmp20 "
              "UNCHANGED.  ONE job per grid; run only after phase V passed (V_VERDICT.json V_PASS true)."),
        grids=list(PH.GRIDS_SWEEP), chis=list(PH.CHIS), t0=LKC.T0, T_phys=LKC.T_PHYS,
        labels={str(N): [lab for lab, _c in grid_cases(N)] for N in PH.GRIDS_SWEEP},
        herm_ladder=list(LADDER), herm_ladder_doc="= hl_job10.LADDER_KH (checked at stage)",
        rung_smoke=dict(N=SMOKE_N, max_steps=SMOKE_STEPS), cmp_smoke_steps=CMP_SMOKE_STEPS,
        ark_span=ARK_SPAN, grid=GRID, nproc_max=9, sweep10_code_manifest=SWEEP10 + "/CODE_SHA256_hl.txt",
        gate="RUN_V/V_VERDICT.json V_PASS true (only that key; V has no HERM tasks)",
        pricing="hl_price10i per solve (decisions 13-15) + hl_price10kb cross-check, each case's own V2 table")
    return c


def config_text(c):
    return json.dumps(c, indent=1)


def load_cfg(p=CONFIG):
    import hashlib
    c = json.load(open(p))
    c["_path"] = p
    c["_sha256"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return c


def config_ok(cfg):
    why = []
    if open(cfg["_path"], newline="").read() != config_text(build_config()):
        why.append("lk_config.json != lk_job.build_config()")
    if cfg.get("use_nn1") is not False:
        why.append("use_nn1 not false")
    if cfg["twin"].get("predictor") != "quintic_lock6" or cfg["a_prime"].get("flagset") != "lock6":
        why.append("twin not quintic lock6")
    if int(cfg["lkh"]["nproc_max"]) > 9:
        why.append("more than 9 processes per card")
    return (not why), why


def _test_switch(name):
    """laptop tests only (refused inside Slurm): LK_TEST_CASES = 'label,..' (case subset), LK_TEST_LADDER = 'n,..' (HERM
    rung subset), LK_TEST_TASKS = 'id,..' (comparator task subset of the plan)"""
    v = os.environ.get(name)
    if v and os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("lk_job: %s is a laptop-test switch; refused inside Slurm" % name)
    return [x for x in (v or "").split(",") if x]


def cases_of(a):
    N = int(a.grid)
    if N not in PH.GRIDS_SWEEP and N not in test_grid():
        raise SystemExit("lk_job: grid %d is not one of %s" % (N, PH.GRIDS_SWEEP))
    sub = _test_switch("LK_TEST_CASES")
    chis = chi_subset()
    return [x for x in grid_cases(N) if (not sub or x[0] in sub) and (chis is None or x[1] in chis)]


def chi_subset():
    """LK_CHI_SUBSET = 'chi,..' (a PRODUCTION switch, allowed in Slurm, recorded in provenance): only those conductions of
    the grid run; default (unset): all six.  Every value must be one of lk_phys.CHIS"""
    v = os.environ.get("LK_CHI_SUBSET", "").strip()
    if not v:
        return None
    out = [float(x) for x in v.split(",") if x.strip()]
    bad = [x for x in out if x not in PH.CHIS]
    if bad:
        raise SystemExit("lk_job: LK_CHI_SUBSET %s not in lk_phys.CHIS %s" % (bad, PH.CHIS))
    return out


def herm_ladder():
    sub = [int(x) for x in _test_switch("LK_TEST_LADDER")]
    return [n for n in LADDER if not sub or n in sub]


def gcfg(a):
    return GRID.get(int(a.grid)) or GRID[128]


# ------------------------------------------------------------------------------------------------ child commands
def entry(script, *args):
    return [PY, "-B", CHAIN, "entry", script] + [str(x) for x in args]


def P(out):
    return dict(cases=os.path.join(out, "cases"), ref_out=os.path.join(out, "ref_out"),
                ref_work=os.path.join(out, "ref_work"), prices=os.path.join(out, "prices"), work=os.path.join(out, "work"),
                runs=os.path.join(out, "runs"), cmp=os.path.join(out, "cmp"), tables=os.path.join(out, "tables"),
                smoke=os.path.join(out, "smoke"), plan=os.path.join(out, "plan.json"), checks=os.path.join(out, "checks"),
                identity=os.path.join(out, "identity"))


def case_env(out, tid):
    p = P(out)
    return dict(LTJ_CASE_ROOT=p["cases"], G10P_SRC_OUT=p["ref_out"], G10P_SRC_WORK=p["ref_work"], IL_REC_OFF="1",
                LK_IDENTITY_DIR=p["identity"], LK_TASK=tid)


def clean_parent_env():
    for k in ("G10P_PRICE_ROOT", "LTJ_CASE_ROOT", "HL_PRICE_TABLE", "LTJ_DUMP", "LTJ_MON", "FOC_LASTFIELD", "LTJ_JOB",
              "G10P_SRC_OUT", "G10P_SRC_WORK", "BN_FINAL_MARK", "BN_KHK_FRESH_DIR", "LK_TASK"):
        os.environ.pop(k, None)


def done_phase(out, name, rec):
    wjson(os.path.join(out, "done", "phase_%s.json" % name), dict(rec, utc=time.strftime("%FT%TZ", time.gmtime()),
                                                                 job=os.environ.get("SLURM_JOB_ID"),
                                                                 tree=os.environ.get("LK_TREE")))


def phase_ok(out, name):
    return bool((rjson(os.path.join(out, "done", "phase_%s.json" % name), {}) or {}).get("ok"))


def need(out, *names):
    miss = [n for n in names if not phase_ok(out, n)]
    if miss:
        raise SystemExit("lk_job: REFUSED: phase(s) %s not ok" % miss)


def pool(out, tasks, label, nproc):
    """cs.run_dag under cs9 (packing check, OOM-aware retries); afterwards every task that did not finish is recorded
    (done/pool_failures.jsonl: id, state, attempts, OOM seen) and printed; the return code is non-zero then (V_3
    lesson, 24 Nov: OOM-killed tasks must never leave a phase at rc 0)"""
    LKC.install_hooks()
    import cs
    import cs9  # noqa: F401  (packing check vs the card + OOM-aware retries, patches cs)
    nproc = max(1, min(int(nproc), len(tasks) or 1))
    rc = cs.run_dag(out, tasks, nproc, label)
    bad = []
    for t in tasks:
        if cs.ok(out, t):
            continue
        at = cs9.attempts(out, t.id)
        bad.append(dict(id=t.id, state="given up" if cs.given_up(out, t) else "not run / skipped",
                        attempts=[list(x) for x in at], oom=any(o for _rc, o in at), label=label,
                        utc=time.strftime("%FT%TZ", time.gmtime())))
    if bad:
        with open(os.path.join(out, "done", "pool_failures.jsonl"), "a") as fh:
            for b in bad:
                fh.write(json.dumps(b) + "\n")
        say("POOL FAILURES (%s): %d task(s) did not finish: %s" % (label, len(bad), [
            (b["id"], b["state"], "OOM" if b["oom"] else "") for b in bad]))
    return 1 if (rc or bad) else 0


def failed_tasks(out, skip_prefix=("smoke_",), tasks=()):
    """every task of the job's pools that has not finished for good: rc lines without a 0 and given up under cs9's rule
    (hard tries / OOM attempts exhausted) or a .final mark (skipped / reported); OOM from the attempts' log segments"""
    LKC.install_hooks()
    import cs
    import cs9  # noqa: F401
    d = os.path.join(out, "done")
    ids = set()
    for f in os.listdir(d) if os.path.isdir(d) else []:
        if f.endswith(".rc"):
            ids.add(f[:-3])
        elif f.endswith(".final"):
            ids.add(f[:-6])
    res = []
    known = {t.id: t for t in tasks}
    for tid in sorted(ids):
        if tid.startswith(skip_prefix):
            continue
        if tid in known and cs.ok(out, known[tid]):      # its own done rule (a HERM rung whose solver did not
            continue                                    # complete is a RESULT, recorded in its folder, not a failure)
        t = cs.Task(tid, [], {}, "x")
        if any(x[0] == "0" for x in cs.rc_lines(out, tid)):
            continue
        if cs.given_up(out, t):
            at = cs9.attempts(out, tid)
            res.append(dict(id=tid, attempts=[list(x) for x in at], oom=any(o for _rc, o in at),
                            final=os.path.exists(os.path.join(d, tid + ".final"))))
    return res


def herm_dir(out, case, N, smoke=False):
    return os.path.join(P(out)["runs"] if not smoke else P(out)["smoke"], ARM, case, "N%04d" % int(N),
                        "plain" + ("_smoke" if smoke else ""))


def arm_dir(out, arm, case, N, smoke=False):
    if arm == "herm_lock6":
        return herm_dir(out, case, N, smoke)
    root = P(out)["runs"] if not smoke else P(out)["smoke"]
    return os.path.join(root, arm, case, "N%04d" % int(N), "plain" + ("_smoke" if smoke else ""))


def extra_env(out, tid):
    return case_env(out, tid)


def extra_cmd(out, arm, case, N, root, max_steps=None, cfgp=CONFIG):
    assert arm == "herm_lock6_noexit", arm
    return entry(EXTRA_RUN, "run", "--config", cfgp, "--case", case, "--N", int(N), "--out-root", root,
                 *(["--max-steps", int(max_steps)] if max_steps else []))


def arm_done(d):
    return os.path.isfile(os.path.join(d, "summary.json")) and os.path.isfile(os.path.join(d, "bn_lock.json"))


def herm_cmd(cfg, out, case, N, root, max_steps=None):
    return entry(os.path.join(BNV, "bn_lock_run.py"), "run", "--config", cfg["_path"], "--case", case, "--N", int(N),
                 "--out-root", root, *(["--max-steps", int(max_steps)] if max_steps else []))


# ------------------------------------------------------------------------------------------------ gate / stage
ACCEPT_KEYS = ("accepted_by", "date", "ruling", "v_verdict_sha256", "failed_criteria_accepted")


def failed_criteria(v):
    """the failed criteria of a V verdict: 'P<i>@t=<t>' per failed row of P1 / P2 / P3, 'P<i>' when the criterion
    failed without a failed row (P4 is report-only)"""
    out = []
    for k in ("P1", "P2", "P3"):
        x = v.get(k) or {}
        rows = [r for r in x.get("rows") or [] if r.get("ok") is False]
        out += ["%s@t=%g" % (k, float(r["t"])) for r in rows]
        if x.get("ok") is False and not rows:
            out.append(k)
    return sorted(out)


def gate_v(v_run, accept=None):
    """the sweep gate: V_PASS true; OR V_PASS false with an ACCEPTANCE file (Sanaa's ruling, auditable): a JSON with
    exactly ACCEPT_KEYS, its v_verdict_sha256 == the sha256 of V_VERDICT.json on disk, and the verdict's failed criteria
    == failed_criteria_accepted exactly (anything else failing -> refused).  V_VERDICT.json is only read"""
    import lk_sweep as SW
    g = SW.gate(v_run)
    rec = dict(ok=bool(g["ok"]), why=g.get("why"), file=g.get("file"), sha256=g.get("sha256"), accepted=None,
               rule="V_VERDICT.json V_PASS true, or V_PASS false + an acceptance file (LK_V_ACCEPT) matching the "
                    "verdict's sha256 and exactly its failed criteria")
    if g["ok"] or not g.get("file") or not os.path.isfile(g["file"]):
        return rec
    v = rjson(g["file"], {}) or {}
    rec["failed_criteria"] = failed_criteria(v)
    if not accept:
        rec["why"] = "V did not pass (failed %s) and no acceptance file (LK_V_ACCEPT)" % rec["failed_criteria"]
        return rec
    if not os.path.isfile(accept):
        rec["why"] = "acceptance file %s missing" % accept
        return rec
    acc = rjson(accept)
    why = []
    if not isinstance(acc, dict) or sorted(acc) != sorted(ACCEPT_KEYS):
        why.append("acceptance file keys %s != %s" % (sorted(acc or {}) if isinstance(acc, dict) else acc,
                                                       sorted(ACCEPT_KEYS)))
    else:
        if acc["v_verdict_sha256"] != g["sha256"]:
            why.append("acceptance sha256 %s != V_VERDICT.json %s" % (acc["v_verdict_sha256"], g["sha256"]))
        if sorted(acc["failed_criteria_accepted"]) != rec["failed_criteria"]:
            why.append("failed criteria %s != accepted %s" % (rec["failed_criteria"], acc["failed_criteria_accepted"]))
    if why:
        rec["why"] = "; ".join(why)
        return rec
    rec.update(ok=True, why=None, accepted=dict(acc, file=accept, sha256=sha(accept),
                                                label="validation accepted by ruling with %s failed" %
                                                      ", ".join(rec["failed_criteria"])))
    return rec


def gate(a, cfg):
    g = gate_v(a.v_run or os.environ.get("LK_V_RUN"), os.environ.get("LK_V_ACCEPT"))
    wjson(os.path.join(P(a.out)["checks"], "gate.json"), g)
    say("gate: %s" % g)
    if g["ok"]:
        done_phase(a.out, "gate", dict(ok=True, v_verdict=g["file"], v_verdict_sha256=g["sha256"],
                                       accepted=g.get("accepted"), failed_criteria=g.get("failed_criteria")))
    return 0 if g["ok"] else 5


def v_label(out):
    """the validation status for provenance / README / every delivery"""
    g = rjson(os.path.join(out, "checks", "gate.json"), {}) or {}
    acc = g.get("accepted")
    return dict(label=(acc or {}).get("label") or ("validation passed (V_PASS true)" if g.get("ok") else "not gated"),
                v_verdict=g.get("file"), v_verdict_sha256=g.get("sha256"), failed_criteria=g.get("failed_criteria"),
                acceptance_file=(acc or {}).get("file"), acceptance_sha256=(acc or {}).get("sha256"),
                ruling=(acc or {}).get("ruling"), accepted_by=(acc or {}).get("accepted_by"), date=(acc or {}).get("date"))


def manifest_rows(path):
    import bn_khk as BK
    return BK.manifest_rows(path, SI) if os.path.isfile(path) else []


def stage(a, cfg):
    import bn_aprime as AP
    import hl_job10 as H10
    import lk_mg
    okc, why = config_ok(cfg)
    okl, rows = AP.lock_code_ok(cfg)
    man = os.environ.get("LK_SWEEP10_MANIFEST", cfg["lkh"]["sweep10_code_manifest"])
    mrows = manifest_rows(man)
    okm = bool(mrows) and all(r["ok"] for r in mrows)
    lad_ok = tuple(cfg["lkh"]["herm_ladder"]) == tuple(H10.LADDER_KH) == LADDER
    x3 = sha(os.path.join(lk_mg.X3D, "x3_heatpc.py"))
    labs = [dict(case=c, chi=k, N=int(a.grid), lk_phys_label=PH.label(a.grid, k)) for c, k in cases_of(a)]
    ok = okc and okl and okm and lad_ok and x3 == lk_mg.X3_SHA
    rec = dict(config_ok=okc, config_why=why, lock_code_ok=okl, lock_code=rows, sweep10_manifest=man,
               sweep10_manifest_ok=okm, sweep10_files=len(mrows), sweep10_bad=[r for r in mrows if not r["ok"]],
               ladder_eq_hl_job10=lad_ok, x3_heatpc_sha256=x3, x3_ok=x3 == lk_mg.X3_SHA, labels=labs,
               grid=int(a.grid), utc=time.strftime("%FT%TZ", time.gmtime()), tree=os.environ.get("S5_CODE_ROOT"),
               job=os.environ.get("SLURM_JOB_ID"), ok=bool(ok))
    wjson(os.path.join(P(a.out)["checks"], "stage.json"), rec)
    wjson(os.path.join(a.out, "provenance.json"), provenance(a, cfg))
    say("stage: config %s %s; lock code %s; sweep10 manifest %s (%d files); ladder %s; x3 %s -> %s" % (
        okc, why, okl, okm, len(mrows), lad_ok, x3 == lk_mg.X3_SHA, "OK" if ok else "REFUSED"))
    if ok:
        done_phase(a.out, "stage", dict(ok=True))
    return 0 if ok else 2


def provenance(a, cfg, extra=None):
    return dict(job_kind="Lecoanet slab sweep, grid %d x %d x %d (one grid per job)" % (int(a.grid), 2 * int(a.grid),
                                                                                       PH.NZ),
                config=cfg["_path"], config_sha256=cfg["_sha256"], tree=os.environ.get("S5_CODE_ROOT"),
                tree_commit=os.environ.get("LK_TREE"), job=os.environ.get("SLURM_JOB_ID"),
                written=time.strftime("%F %T"), cases=[dict(case=c, chi=k) for c, k in cases_of(a)],
                herm_ladder=list(LADDER), twin=dict(rules=cfg["twin"]["rules"], predictor=cfg["twin"]["predictor"],
                                                    arm=ARM, pass_cap=cfg["twin"]["pass_cap"]),
                use_nn1=cfg["use_nn1"], declared_rules=DECLARED, chi_subset=chi_subset(),
                validation=v_label(a.out),
                **(extra or {}))


# ------------------------------------------------------------------------------------------------ build
def set_caps(a):
    g = gcfg(a)
    os.environ.update(CS_MF_SETUP=repr(g["mf"]), CS_MF_REF=repr(g["mf"]), CS_MF_PRICES=repr(g["mf"]),
                      CS_MF_TABLE=repr(g["table"]))


def est_build(a, c):
    """longest-first weight of a case's build tasks: W x cells (W from lk_sweep's estimate)"""
    import lk_sweep as SW
    k = LKC.case_of_label(c)
    lam, _h = SW.lam_est(k["N"], k["chi"])
    return (SW.H_FAC / lam) ** -1 * LKC.cells_of(c)


def build_tasks(a, out):
    LKC.install_hooks()
    import cs
    cs_ = [c for c, _k in cases_of(a)]
    T = [t for t in cs.build_tasks(out, cs_, 0) if t.id.split(":")[0] in ("setup", "ref", "prices", "samples")]
    for t in T:
        kind, c = t.id.split(":", 1)
        w = est_build(a, c)
        t.est = {"setup": 0.3 * w, "ref": 14.0 * w, "samples": 3.0 * w, "prices": 1.0}[kind]
        if kind == "setup":
            t.cmd = [PY, "-B", CHAIN, "setup", "--case", c, "--root", P(out)["cases"]]
            t.env.update(BN_FINAL_MARK=os.path.join(out, "done", t.id + ".final"), BN_FINAL_ON_RC="2")
        else:
            t.cmd = [PY, "-B", CHAIN, "entry"] + list(t.cmd[2:])
        t.env.update(LK_IDENTITY_DIR=P(out)["identity"], LK_TASK=t.id)
    return T


def case_summary(out, lab):
    p = P(out)
    su = rjson(os.path.join(p["cases"], lab, "setup.json"), {}) or {}
    rf = rjson(os.path.join(p["ref_out"], "json", CAMP, "reference", lab + ".json"), {}) or {}
    sc = rf.get("self_convergence") or {}
    st = su.get("stiffness_start") or {}
    k = LKC.case_of_label(lab)
    fl = sc.get("richardson_err_h4_extrapolated_to_T") or sc.get("richardson_err_h4_at_T") or {}
    s = dict(case=lab, lk_phys_label=k["lk_phys_label"], N=k["N"], Ny=2 * k["N"], Nz=PH.NZ, cells=LKC.cells_of(lab),
             dx=1.0 / k["N"], dz_over_dx=PH.DZ_FAC, chi=k["chi"], Pr=PH.prandtl(k["chi"]), Pe=PH.peclet(k["N"], k["chi"]),
             nu=PH.NU, setup_complete=bool(su.get("complete")), t0_spinup=su.get("t0"), h_rk3=su.get("h_rk3"),
             W=su.get("window"), T_window=(su.get("window_rule") or {}).get("T_window"),
             lambda_max=su.get("lambda_max"), lambda_ac=st.get("lambda_ac"), lambda_diff=st.get("lambda_diff"),
             ratio_diff_over_ac=st.get("ratio_diff_over_ac"),
             spinup_steps=(su.get("spinup") or {}).get("n"), spinup_wall_s=(su.get("spinup") or {}).get("wall_s"),
             ref_complete=bool(rf.get("complete")), ref_t0=rf.get("t0"), ref_T=rf.get("T"),
             smooth_flux_d=(rf.get("smooth_flux") or {}).get("d_repr"), ref_self_convergence=sc.get("verdict"),
             ref_order_at_T=sc.get("order_at_T"), floor_rel_l2=fl.get("rel_l2"), floor_scheme=fl.get("scheme_norm"),
             floor_rule=("Richardson (8/7)|h4 - h8| extrapolated to T" if sc.get("richardson_err_h4_extrapolated_to_T")
                         else "Richardson (8/7)|h4 - h8| at T"),
             ref_walls=dict(h4=rf.get("wall_h4_s"), h8=rf.get("wall_h8_s"), h2=rf.get("wall_h2_s")))
    for key, path in (("rho_w_max_start", (su.get("start") or {}).get("path")),
                      ("rho_w_max_warmed", (rf.get("start") or {}).get("path"))):
        try:
            import numpy as np
            s[key] = float(np.max(np.abs(np.load(path)[3])))
        except Exception:                                    # noqa: BLE001  record only
            s[key] = None
    ext = rjson(os.path.join(p["runs"], ARM, lab, "herm_extension.json"), {}) or {}
    s["herm_extension"] = "; ".join("N %d rc %s" % (x["N"], x["rc"]) for x in ext.get("steps", [])) or "none"
    s["herm_extension_stop"] = ext.get("stop")
    s["herm_extension_stop_rule"] = ext.get("stop_rule")
    wjson(os.path.join(out, "report", "%s_case.json" % lab), s)
    return s


PRICES_MARGIN = 1.5                  # the price-table build holds more operators than the spin-up step (cap x 1.5)
ALONE_CAP = 0.90                     # cs9's alone rule


def build_caps(a, cfg):
    """the build's per-process caps MEASURED (V_3 lesson: fixed fractions OOMed at 256 / 512): the stiffest case's
    spin-up smoke (lk_chain spinsmoke: the case built from u(0), 20 RK3 spin-up steps with the h re-measurement and the
    high-k guard), ALONE at cap 0.90; its XLA peak -> hl_job.caps (1.8 x peak); prices at x PRICES_MARGIN; nproc = the
    most processes with every kind packed under cs9's rule, <= the grid's build_nproc.  One process does not fit ->
    every build task ALONE at cap 0.90 (recorded).  done/buildcaps.json (reused on resume)"""
    import subprocess
    import cs9
    import hl_job as J
    p = os.path.join(a.out, "done", "buildcaps.json")
    rec = rjson(p)
    if rec and rec.get("ok"):
        return rec
    stiff = max(cases_of(a), key=lambda x: x[1])[0]
    tid = "buildsmoke_%s" % stiff
    lg = os.path.join(a.out, "log", tid + ".log")
    e = dict(os.environ, **case_env(a.out, tid))
    e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=repr(ALONE_CAP))
    with open(lg, "a") as lf:
        rc = subprocess.call([PY, "-B", CHAIN, "spinsmoke", "--case", stiff, "--root", os.path.join(a.out, "smoke_spin"),
                              "--steps", "20"], env=e, cwd=SI, stdout=lf, stderr=subprocess.STDOUT)
    peak = None
    for ln in open(lg, errors="replace"):
        if ln.startswith("[cs_peak]") and "peak_bytes_in_use" in ln:
            try:
                peak = int(ln.split("peak_bytes_in_use")[1].split()[0])
            except ValueError:
                pass
    tp = _test_switch("LK_TEST_PEAK")
    rec = dict(case=stiff, rc=rc, peak_bytes=peak, test_peak=None)
    if peak is None and tp:
        rec["peak_bytes"], rec["test_peak"] = int(tp[0]), True
    if rc != 0 or not rec["peak_bytes"]:
        rec.update(ok=False, why="spin-up smoke rc %s, peak %s (log %s)" % (rc, peak, lg))
        wjson(p, rec)
        return rec
    card = cs9.card_mib()
    os.environ["HL_NPROC_MAX"] = str(int(gcfg(a)["build_nproc"]))
    try:
        mf, n = J.caps(rec["peak_bytes"], card)
        mfp = min(ALONE_CAP, round(PRICES_MARGIN * mf, 3))
        n = min(n, int(gcfg(a)["build_nproc"]), *[int(x) for x in _test_switch("LK_TEST_NPROC")])
        while n > 1 and not cs9.packing_ok(n, max(mf, mfp), card)[0]:
            n -= 1
        alone = None
    except SystemExit as ex:
        mf, mfp, n, alone = ALONE_CAP, ALONE_CAP, 1, "hl_job.caps refused (%s): every build task ALONE at 0.90" % ex
    rec.update(ok=True, card_mib=card, mf=mf, mf_prices=mfp, nproc=n, alone=alone,
               rule="cap = 1.8 x the spin-up smoke peak / card (hl_job.caps); prices x %g; nproc packed under cs9" %
                    PRICES_MARGIN)
    wjson(p, rec)
    say("build caps: peak %s -> setup / ref / samples cap %s, prices %s, %d process(es)%s" % (
        rec["peak_bytes"], mf, mfp, n, " (%s)" % alone if alone else ""))
    return rec


def build(a, cfg):
    set_caps(a)
    bc = build_caps(a, cfg)
    if not bc.get("ok"):
        say("build: REFUSED -- no measured build cap (%s)" % bc.get("why"))
        return 4
    os.environ.update(CS_MF_SETUP=repr(bc["mf"]), CS_MF_REF=repr(bc["mf_prices"]),   # ref: sfc's flux check holds
                      CS_MF_PRICES=repr(bc["mf_prices"]))                         # J v / H v too -> the prices margin
    T = build_tasks(a, a.out)
    rc = pool(a.out, T, "build of %d slab cases at N %d (setup -> ref -> samples ; prices)" % (len(cases_of(a)), a.grid),
              bc["nproc"])
    res = dict(pool_rc=rc, cases={})
    for c, _k in cases_of(a):
        s = case_summary(a.out, c)
        res["cases"][c] = dict(built=bool(s["setup_complete"] and s["ref_complete"]), W=s["W"], h_rk3=s["h_rk3"],
                               self_convergence=s["ref_self_convergence"])
    ok = all(v["built"] for v in res["cases"].values()) and rc == 0
    res["failed_tasks"] = [x for x in failed_tasks(a.out) if x["id"].split(":")[0] in ("setup", "ref", "samples", "prices")]
    wjson(os.path.join(a.out, "done", "build.json"), res)
    say("build: pool rc %d; %s%s" % (rc, {c: (v["built"], v["W"]) for c, v in res["cases"].items()},
                                     "" if ok else "; FAILED tasks %s" % [(x["id"], "OOM" if x["oom"] else "")
                                                                         for x in res["failed_tasks"]]))
    done_phase(a.out, "build", dict(ok=ok, all_built=ok, failed=res["failed_tasks"]))
    return 0 if ok else 4


def built_cases(out, a):
    r = (rjson(os.path.join(out, "done", "build.json"), {}) or {}).get("cases", {})
    return [c for c, _k in cases_of(a) if (r.get(c) or {}).get("built")]


# ------------------------------------------------------------------------------------------------ plan
def ark_ladder(W, h, lam_ac, scheme, ncap, n=6):
    """6 geometric rungs from dt = ARK_SPAN[0] h_ac to ARK_SPAN[1] h_ac, h_ac = 0.9 x 2.51 / lambda_ac; N = ceil(T / dt),
    T = W h; capped at ncap"""
    import ljc
    h_ac = ljc.H_FAC / float(lam_ac)
    T = W * h
    c0, c1 = ARK_SPAN[scheme]
    r = (c1 / c0) ** (1.0 / (n - 1))
    Ns = sorted(set(min(int(ncap), max(3, int(math.ceil(T / (c0 * r ** k * h_ac))))) for k in range(n)))
    return Ns, dict(h_ac=h_ac, h_ac_over_h=h_ac / h, span_h_ac=ARK_SPAN[scheme], T=T,
                    rule="cmp20_plan's KH ladder of kappa0 0.006 (dt / h_RK3 %s) taken in acoustic steps h_ac" %
                         (ARK_SPAN[scheme],))


def make_plan(info):
    """info: {case: dict(W, h, lam_ac, floor_rel_l2, floor_scheme, chi, N)} -> cmp20-format plan (group cs16)"""
    import cmp20_plan as CPL
    cases, tasks = {}, []
    for c, v in info.items():
        fr, fs = v.get("floor_rel_l2"), v.get("floor_scheme")
        flo = max(x for x in (fr, fs) if x is not None) if (fr is not None or fs is not None) else None
        cases[c] = dict(group="cs16", flow=LKC.FLOW, kappa0=v["chi"], chi=v["chi"], N=v["N"], W=int(v["W"]),
                        h=float(v["h"]), lam_ac=v["lam_ac"], floor=flo, floor_rel_l2=fr, floor_scheme=fs)
        step = RK3_S_PER_CELL * LKC.cells_of(c)
        for sch in ("rk3", "rk4"):
            ratio = RK_C[sch] / RK_C["rk3"]                   # h_est / h_RK3
            Ns = []
            for f in RK_FACS + (RK_FALLBACK,):
                n = int(math.ceil(v["W"] / (f * ratio)))
                tid = "%s_cold__%s__N%05d" % (sch, c, n)
                fb = f == RK_FALLBACK
                if n in Ns:
                    continue
                Ns.append(n)
                tasks.append(dict(id=tid, kind="rung", case=c, scheme=sch, variant="cold", N=n, est_steps=n,
                                  est_wall_s=n * step * STEP_X[sch], dt_over_h_est=f, h_est_over_h_rk3=ratio,
                                  fallback=fb, deps=(["%s_cold__%s__N%05d" % (sch, c, int(math.ceil(v["W"] / (0.9 * ratio))))]
                                                     if fb else []),
                                  rule=("ONE fallback at 0.7 h_est, run only if the 0.9 h_est run is not stable" if fb else
                                        "fixed dt = %g h_est, h_est = 0.9 x %g / |lambda_max| at t0 (no search, no ladder; "
                                        "Sanaa 24 Nov)" % (f, RK_C[sch]))))
        for sch in ("ark3", "ark4"):
            Ns, mi = ark_ladder(v["W"], v["h"], v["lam_ac"], sch, CPL.NCAP[sch])
            for n in Ns:
                tasks.append(dict(id="%s_%s__%s__N%05d" % (sch, CPL.VARIANT_NEW, c, n), kind="rung", case=c, scheme=sch,
                                  variant=CPL.VARIANT_NEW, N=n, est_steps=n, est_wall_s=n * step * STEP_X[sch], model=mi))
            tasks.append(dict(id="ext_%s_%s__%s" % (sch, CPL.VARIANT_NEW, c), kind="extend", case=c, scheme=sch,
                              variant=CPL.VARIANT_NEW, deps=["%s_%s__%s__N%05d" % (sch, CPL.VARIANT_NEW, c, n) for n in Ns],
                              est_steps=0, est_wall_s=0.0, ncap=CPL.NCAP[sch],
                              rule="finer x1.4 (max 2) while a target is unreached at the fine end; coarser /1.3 (max 2) "
                                   "while the coarsest completed rung is below 1e-6 and no coarser rung broke"))
    return dict(targets=list(CPL.TARGETS), floor_stop=CPL.FLOOR_STOP, variant_new=CPL.VARIANT_NEW, ncap=CPL.NCAP,
                cases=cases, tasks=tasks, ark_span=ARK_SPAN, dt_lim_guess=CPL.DT_LIM_GUESS,
                note="Lecoanet slab comparator plan (cmp20 format, group cs16; explicit rule = cmp20_plan's; ARK ladders "
                     "in acoustic steps, see lk_job.ark_ladder)")


def plan_phase(a, cfg):
    need(a.out, "stage", "build")
    info = {}
    for c in built_cases(a.out, a):
        s = case_summary(a.out, c)
        info[c] = dict(W=s["W"], h=s["h_rk3"], lam_ac=s["lambda_ac"], floor_rel_l2=s["floor_rel_l2"],
                       floor_scheme=s["floor_scheme"], chi=s["chi"], N=s["N"])
    plan = make_plan(info)
    sub = _test_switch("LK_TEST_TASKS")
    if sub:
        plan["tasks"] = [t for t in plan["tasks"] if t["id"] in sub]
        plan["test_subset"] = sub
    plan["herm"] = dict(ladder=herm_ladder(), cases=sorted(info),
                        tasks=[dict(id="herm__%s__N%04d" % (c, n), case=c, N=n,
                                    est_wall_s=min(n, 10 ** 9) * RK3_S_PER_CELL * LKC.cells_of(c) * STEP_X["herm"])
                               for c in sorted(info) for n in herm_ladder()])
    plan["herm_extra"] = dict(arms=list(EXTRA_ARMS), labels=ARM_LABEL,
                              tasks=[dict(id="%s__%s__N%04d" % (arm, c, n), arm=arm, case=c, N=n,
                                          est_wall_s=n * RK3_S_PER_CELL * LKC.cells_of(c) * STEP_X["herm"])
                                     for arm in EXTRA_ARMS for c in sorted(info) for n in herm_ladder()])
    wjson(P(a.out)["plan"], plan)
    say("plan: %d comparator tasks + %d HERM (exit on) + %d HERM (exit off) runs over %d cases" % (
        len(plan["tasks"]), len(plan["herm"]["tasks"]), len(plan["herm_extra"]["tasks"]), len(info)))
    done_phase(a.out, "plan", dict(ok=bool(info), n_tasks=len(plan["tasks"]), n_herm=len(plan["herm"]["tasks"])))
    return 0 if info else 4


# ------------------------------------------------------------------------------------------------ smoke
def stiff_mild(plan):
    cs_ = sorted(plan["cases"], key=lambda c: plan["cases"][c]["chi"])
    return cs_[-1], cs_[0]


def smoke(a, cfg):
    need(a.out, "stage", "build", "plan")
    import subprocess
    import bn_aprime as AP
    import bn_census_join as BJ
    import cs9
    import hl_job as J
    import kc_job as KJ
    clean_parent_env()
    p = P(a.out)
    plan = rjson(p["plan"])
    res, peaks = dict(herm={}, cmp=[]), []
    # (1) one locked-HERM rung per case
    T = []
    for c in plan["cases"]:
        tid = "smoke_herm_%s" % c
        d = herm_dir(a.out, c, SMOKE_N, smoke=True)
        T.append(_task(tid, herm_cmd(cfg, a.out, c, SMOKE_N, p["smoke"], SMOKE_STEPS),
                       dict(case_env(a.out, tid), BN_FINAL_MARK=os.path.join(a.out, "done", tid + ".final"),
                            BN_KHK_FRESH_DIR=d), "solver",
                       done=lambda d=d: os.path.isfile(os.path.join(d, "bn_lock.json")) and
                       os.path.isfile(os.path.join(d, "summary.json"))))
    os.environ["CS_MF_SOLVER"] = repr(float(os.environ.get("LK_SMOKE_MF", repr(ALONE_CAP))))     # alone, real peaks
    rc = pool(a.out, T, "HERM rung smoke (N %d, %d steps), %d cases" % (SMOKE_N, SMOKE_STEPS, len(T)),
              int(os.environ.get("LK_SMOKE_NPROC", "1")))
    for c in plan["cases"]:
        o, r = AP.run_checks(herm_dir(a.out, c, SMOKE_N, smoke=True), cfg, True)
        try:
            r["joined_rows"] = BJ.join_one(herm_dir(a.out, c, SMOKE_N, smoke=True),
                                           os.path.join(a.out, "smoke_joined", c, "N%04d" % SMOKE_N, "plain"))
            r["join_ok"] = r["joined_rows"] == r["n_scalar_rows"]
        except (ValueError, OSError, KeyError) as ex:
            r["join_ok"], r["join_err"] = False, str(ex)
        r["ok"] = bool(o and r["join_ok"])
        res["herm"][c] = r
        if r.get("peak_bytes"):
            peaks.append(int(r["peak_bytes"]))
    res["herm_pool_rc"] = rc
    res["herm_extra"] = {}
    stiff_c = max(plan["cases"], key=lambda c: plan["cases"][c]["chi"])
    for arm in EXTRA_ARMS:
        tid = "smoke_%s_%s" % (arm, stiff_c)
        d = arm_dir(a.out, arm, stiff_c, SMOKE_N, smoke=True)
        e = dict(os.environ, **extra_env(a.out, tid))
        e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=repr(ALONE_CAP),
                 BN_KHK_FRESH_DIR=d)
        if not arm_done(d):
            with open(os.path.join(a.out, "log", tid + ".log"), "a") as lf:
                subprocess.call(extra_cmd(a.out, arm, stiff_c, SMOKE_N, p["smoke"], SMOKE_STEPS, cfgp=cfg["_path"]),
                                env=e, cwd=SI, stdout=lf, stderr=subprocess.STDOUT)
        la = rjson(os.path.join(d, "bn_lock.json"), {}) or {}
        pk = ((rjson(os.path.join(d, "row.json"), {}) or {}).get("peak_memory") or {}).get("peak_bytes_in_use")
        res["herm_extra"][arm] = dict(case=stiff_c, live_ok=bool(la.get("ok")), exit_installed=la.get("exit_installed"),
                                      flags_are_lock6_noexit=la.get("flags_are_lock6_noexit"), peak_bytes=pk,
                                      ok=bool(la.get("ok")) and arm_done(d))
        if pk:
            peaks.append(int(pk))
    # (2) comparator dry runs (ARK at its FINEST planned rung: the smoke tests the wiring, not the stability limit of a
    # ladder transferred from KH -- kc_job's middle rung broke ARK4 on the laptop slab) + (3) a dry ARK table
    stiff, mild = stiff_mild(plan)
    for case, scheme, variant in ((stiff, "rk3", "cold"), (stiff, "rk4", "cold"), (stiff, "ark3", "warm"),
                                  (stiff, "ark4", "warm"), (mild, "ark3", "warm"), (mild, "ark4", "warm")):
        Ns = [t["N"] for t in plan["tasks"] if t["case"] == case and t["scheme"] == scheme and t["kind"] == "rung"]
        N = max(Ns) if Ns else [t["N_first"] for t in plan["tasks"] if t["case"] == case and
                                                 t["scheme"] == scheme and t["kind"] == "explicit"][0]
        tid = "smoke_cmp_%s_%s_%s" % (scheme, variant, case)
        cmd = entry(os.path.join(CMP20, "cmp20_cmp.py"), "dry", "--plan", p["plan"], "--case", case, "--scheme", scheme,
                    "--variant", variant, "--N", N, "--steps", CMP_SMOKE_STEPS, "--out", p["smoke"])
        e = dict(os.environ, **case_env(a.out, tid))
        e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false",
                 XLA_PYTHON_CLIENT_MEM_FRACTION=os.environ.get("LK_SMOKE_MF", repr(ALONE_CAP)))
        with open(os.path.join(a.out, "log", tid + ".log"), "a") as lf:
            rc = subprocess.call(cmd, env=e, cwd=SI, stdout=lf, stderr=subprocess.STDOUT)
        d = rjson(os.path.join(p["smoke"], "dry", "cmp_%s_%s_%s.json" % (scheme, variant, case)), {}) or {}
        g = rjson(os.path.join(p["smoke"], "dry", "guard_%s_%s_%s.json" % (scheme, variant, case)), {}) or {}
        led = ((d.get("reps") or [{}])[-1] or {}).get("ledger") or {}
        pk = (d.get("peak_memory_process") or {}).get("peak_bytes_in_use")
        gl = bool(g.get("installed")) and int(g.get("n_obs") or 0) >= 2 * CMP_SMOKE_STEPS
        r = dict(case=case, scheme=scheme, variant=variant, N=N, rc=rc, dry_ok=d.get("ok"), ledger=bool(led),
                 guard_live=gl, peak_bytes=pk, wall_per_step_s=d.get("wall_per_step_s"),
                 ok=bool(rc == 0 and d.get("ok") and led and gl))
        res["cmp"].append(r)
        if pk:
            peaks.append(int(pk))
    n3 = sorted(t["N"] for t in plan["tasks"] if t["case"] == stiff and t["scheme"] == "ark3" and t["kind"] == "rung")
    n4 = sorted(t["N"] for t in plan["tasks"] if t["case"] == stiff and t["scheme"] == "ark4" and t["kind"] == "rung")
    d3, d4 = "ark3:%d" % n3[len(n3) // 2], "ark4:%d" % n4[len(n4) // 2]
    tid = "smoke_table_%s" % stiff
    cmd = entry(os.path.join(CMP20, "cmp20_table.py"), "--plan", p["plan"], "--case", stiff, "--", "dry", "--case", stiff,
                "--out", p["smoke"], "--work", p["work"], "--dts", d3, d4, "--tag", "dry")
    e = dict(os.environ, **case_env(a.out, tid))
    e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=os.environ.get("LK_TABLE_MF", "0.45"))
    with open(os.path.join(a.out, "log", tid + ".log"), "a") as lf:
        rc = subprocess.call(cmd, env=e, cwd=SI, stdout=lf, stderr=subprocess.STDOUT)
    Tt = rjson(os.path.join(p["smoke"], "tables", "%s__dry.json" % stiff), {}) or {}
    fams = sorted(((Tt.get("summary") or {}).get("fams") or {}).keys())
    want = ["ark3_r@N%s" % d3.split(":")[1], "ark4_r@N%s" % d4.split(":")[1]]
    res["table"] = dict(rc=rc, fams=fams, want=want, ok=(rc == 0 and all(w in fams for w in want)))
    ok = (any(r["ok"] for r in res["herm"].values()) and all(r["ok"] for r in res["cmp"]) and res["table"]["ok"] and
          all(r["ok"] for r in res["herm_extra"].values()))
    res["peak_bytes"] = max(peaks) if peaks else None
    nopeak = ([c for c, r in res["herm"].items() if not r.get("peak_bytes")] +
              ["%s/%s" % (r["case"], r["scheme"]) for r in res["cmp"] if not r.get("peak_bytes")] +
              [arm for arm, r in res["herm_extra"].items() if not r.get("peak_bytes")])
    res["missing_peaks"] = nopeak
    res["failed_parts"] = ([c for c, r in res["herm"].items() if not r["ok"]] +
                           ["%s/%s" % (r["case"], r["scheme"]) for r in res["cmp"] if not r["ok"]] +
                           [arm for arm, r in res["herm_extra"].items() if not r["ok"]] +
                           ([] if res["table"]["ok"] else ["ARK dry table"]))
    tp = _test_switch("LK_TEST_PEAK")                         # laptop (CPU: no XLA peak): a stated peak, recorded
    if res["peak_bytes"] is None and tp:
        res["peak_bytes"], res["peak_from_test_switch"] = int(tp[0]), True
    if ok and nopeak and not tp:
        ok = False
        res["why"] = "no measured peak for %s: the packing cannot be set (refused, not packed blind)" % nopeak
    if ok and res["peak_bytes"]:
        os.environ["HL_NPROC_MAX"] = str(int(cfg["lkh"]["nproc_max"]))
        card = cs9.card_mib()
        try:
            mf, nproc = J.caps(res["peak_bytes"], card)
            res["alone_fallback"] = None
        except SystemExit as ex:              # 1.8 x peak > 0.9 card: one process at a time, cap 0.90 (the tables' rule)
            mf, nproc = 0.90, 1
            res["alone_fallback"] = "hl_job.caps refused (%s): runs ONE at a time at cap 0.90 (cs9's alone rule)" % ex
        nproc = min(nproc, int(cfg["lkh"]["nproc_max"]), *[int(x) for x in _test_switch("LK_TEST_NPROC")])
        pk, need_, lim = cs9.packing_ok(nproc, mf, card)
        res.update(card_mib=card, mf=mf, nproc=nproc, packing=dict(ok=pk, need_mib=need_, limit_mib=lim),
                   rule="hl_job.caps on the largest smoke peak (HERM rung + comparator dry): cap = 1.8 x peak / card; "
                        "nproc = the most with nproc (cap card + 512 MiB) <= 0.9 card, at most %d" % cfg["lkh"]["nproc_max"])
        ok = ok and pk
    else:
        ok = False
    res["ok"] = bool(ok)
    if not ok and not res.get("why"):
        res["why"] = "failed: %s; missing peaks: %s" % (res["failed_parts"], nopeak)
    wjson(os.path.join(a.out, "done", "smoke.json"), res)
    if not ok:
        say("smoke REFUSED: %s" % res["why"])
    say("smoke %s: HERM %s; cmp %s; table %s; peak %s -> %s x %s" % (
        "OK" if ok else "STOP", {c: r["ok"] for c, r in res["herm"].items()},
        [(r["case"], r["scheme"], r["ok"]) for r in res["cmp"]], res["table"]["ok"], res["peak_bytes"], res.get("nproc"),
        res.get("mf")))
    if ok:
        done_phase(a.out, "smoke", dict(ok=True, mf=res["mf"], nproc=res["nproc"]))
    _ = KJ
    return 0 if ok else 3


def _task(tid, cmd, env, kind, deps=(), est=1.0, done=None):
    LKC.install_hooks()
    import cs
    return cs.Task(tid, cmd, env, kind, deps, est, done=done)


# ------------------------------------------------------------------------------------------------ vtable
def vtable(a, cfg):
    need(a.out, "stage", "build")
    LKC.install_hooks()
    import cs
    set_caps(a)
    cases = built_cases(a.out, a)
    T = cs.table_tasks(a.out, cases)
    for t in T:
        t.cmd = [PY, "-B", CHAIN, "entry"] + list(t.cmd[2:])
        t.env.update(LK_IDENTITY_DIR=P(a.out)["identity"], LK_TASK=t.id)
    rc = pool(a.out, T, "V2 price tables, ALONE on the card (%d cases)" % len(T), 1)
    res = {c: dict(table=os.path.join(a.out, "tables", "%s__main.json" % c),
                   complete=bool((rjson(os.path.join(a.out, "tables", "%s__main.json" % c), {}) or {}).get("complete")))
           for c in cases}
    ok = all(v["complete"] for v in res.values())
    wjson(os.path.join(a.out, "done", "vtable.json"), dict(pool_rc=rc, cases=res))
    done_phase(a.out, "vtable", dict(ok=ok))
    return 0 if ok else 4


# ------------------------------------------------------------------------------------------------ runs
def run_tasks(a, cfg, out):
    import kc_job as KJ
    plan = rjson(P(out)["plan"])
    T = []
    for h in plan["herm"]["tasks"]:
        d = herm_dir(out, h["case"], h["N"])
        T.append(_task(h["id"], herm_cmd(cfg, out, h["case"], h["N"], P(out)["runs"]),
                       dict(case_env(out, h["id"]), BN_FINAL_MARK=os.path.join(out, "done", h["id"] + ".final"),
                            BN_KHK_FRESH_DIR=d), "solver", (), float(h["est_wall_s"]),
                       done=lambda d=d: os.path.isfile(os.path.join(d, "bn_lock.json")) and
                       os.path.isfile(os.path.join(d, "summary.json"))))
    for h in (plan.get("herm_extra") or {}).get("tasks", []):
        d = arm_dir(out, h["arm"], h["case"], h["N"])
        T.append(_task(h["id"], extra_cmd(out, h["arm"], h["case"], h["N"], P(out)["runs"], cfgp=cfg["_path"]),
                       dict(extra_env(out, h["id"]), BN_FINAL_MARK=os.path.join(out, "done", h["id"] + ".final"),
                            BN_KHK_FRESH_DIR=d), "solver", (), float(h["est_wall_s"]), done=lambda d=d: arm_done(d)))
    for arm in (plan.get("herm_extra") or {}).get("arms", []):
        for c in plan["herm"]["cases"]:
            ej = os.path.join(P(out)["runs"], arm, c, "arm_extension.json")
            T.append(_task("armext__%s__%s" % (arm, c),
                           [PY, "-B", os.path.abspath(__file__), "armext", "--grid", str(a.grid), "--out", out,
                            "--config", cfg["_path"], "--case", c, "--arm", arm],
                           dict(extra_env(out, "armext__%s__%s" % (arm, c))), "solver", ["hermext__%s" % c], 1.0,
                           done=lambda ej=ej: bool((rjson(ej, {}) or {}).get("done"))))
    for c in plan["herm"]["cases"]:
        ids = [h["id"] for h in plan["herm"]["tasks"] if h["case"] == c]
        ej = os.path.join(P(out)["runs"], ARM, c, "herm_extension.json")
        T.append(_task("hermext__%s" % c, [PY, "-B", os.path.abspath(__file__), "hermext", "--grid", str(a.grid),
                                           "--out", out, "--config", cfg["_path"], "--case", c],
                       dict(case_env(out, "hermext__%s" % c)), "solver", ids, 1.0,
                       done=lambda ej=ej: bool((rjson(ej, {}) or {}).get("done"))))
    _p0 = KJ.P
    KJ.P = P                                                  # kc_job.task_dir reads P(out)['cmp'] (same layout)
    try:
        for t in plan["tasks"]:
            d = KJ.task_dir(out, t)
            cmd = entry(os.path.join(CMP20, "cmp20_cmp.py"), "run", "--plan", P(out)["plan"], "--task", t["id"], "--out", out)
            if t.get("fallback"):                                        # conditional: lk_job decides, then runs it
                cmd = [PY, "-B", os.path.abspath(__file__), "rkfallback", "--grid", str(a.grid), "--out", out,
                       "--config", cfg["_path"], "--case", t["id"]]
            T.append(_task(t["id"], cmd, case_env(out, t["id"]), "solver", t.get("deps", ()), float(t["est_wall_s"]),
                           done=lambda d=d, i=t["id"]: (rjson(os.path.join(d, "%s.end.json" % i), {}) or {}).get("rc") == 0))
    finally:
        KJ.P = _p0
    return T


def runs(a, cfg):
    need(a.out, "stage", "build", "plan", "smoke")
    sm = rjson(os.path.join(a.out, "done", "smoke.json"), {}) or {}
    clean_parent_env()
    os.environ["CS_MF_SOLVER"] = "%.3f" % float(sm["mf"])
    T = run_tasks(a, cfg, a.out)
    rc = pool(a.out, T, "slab N %d: locked HERM + comparators, %d tasks" % (a.grid, len(T)), int(sm["nproc"]))
    fl = [x for x in failed_tasks(a.out, tasks=T) if x["id"] in {t.id for t in T}]
    # the phase is FINISHED (resume does not rerun finished runs) but not clean: rc 4 + the failed list (deliver's
    # check no_failed_tasks fails on it)
    done_phase(a.out, "runs", dict(ok=True, clean=not fl and rc == 0, rc=rc, n=len(T), failed=fl))
    return 0 if (rc == 0 and not fl) else 4


def herm_rungs(out, c):
    """every HERM rung of case c that has a run folder (the ladder + its extension)"""
    d = os.path.join(P(out)["runs"], ARM, c)
    return sorted(int(n[1:]) for n in (os.listdir(d) if os.path.isdir(d) else [])
                  if n.startswith("N") and n[1:].isdigit() and os.path.isdir(os.path.join(d, n, "plain")))


def herm_err(out, c, n):
    rw = rjson(os.path.join(herm_dir(out, c, n), "row.json"), {}) or {}
    sm = rjson(os.path.join(herm_dir(out, c, n), "summary.json"), {}) or {}
    return rw.get("err_T_rel_l2"), rw.get("err_T_scheme_norm"), bool(sm) and os.path.isfile(
        os.path.join(herm_dir(out, c, n), "bn_lock.json"))


def hermext(a, cfg):
    """the HERM ladder extension of one case (DECLARED['herm_ladder']): sequential bn_lock_run children, resumable
    (a finished rung is never rerun; an interrupted one is moved aside by bn_khk.fresh_dir in its child)"""
    import subprocess
    c, out = a.case, a.out
    W = int((rjson(os.path.join(P(out)["cases"], c, "setup.json"), {}) or {})["window"])
    cap = HERM_EXT_CAP_W * W
    ej = os.path.join(P(out)["runs"], ARM, c, "herm_extension.json")
    rec = rjson(ej, {}) or dict(case=c, W=W, cap=cap, steps=[], rule=DECLARED["herm_ladder"])
    for _ in range(64):
        done_ = [(n,) + herm_err(out, c, n) for n in herm_rungs(out, c)]
        fin = [x for x in done_ if x[3] and x[1] is not None and x[2] is not None]
        if not fin:
            rec.update(done=True, stop_rule="no_rung", stop="no completed HERM rung: no extension")
            break
        nmax = max(x[0] for x in done_)
        last = max(fin, key=lambda x: x[0])
        fl = case_summary(out, c)
        fr, fs = fl.get("floor_rel_l2"), fl.get("floor_scheme")
        if fr is not None and fs is not None and last[1] <= 5.0 * fr and last[2] <= 5.0 * fs:
            rec.update(done=True, stop_rule="reference_floor_5x", stop="at the reference floor: N %d errors (%.3g, %.3g) <= 5 x the reference's own "
                                       "error (%.3g, %.3g) -- a finer rung cannot be measured" % (
                                           last[0], last[1], last[2], fr, fs))
            break
        if max(last[1], last[2]) <= HERM_EXT_STOP:
            rec.update(done=True, stop_rule="target_5e-10", stop="both norms <= %g at N %d (%.3g, %.3g)" % (HERM_EXT_STOP, last[0], last[1],
                                                                                 last[2]))
            break
        N = int(math.ceil(HERM_EXT_FAC * nmax))
        if N > cap:
            rec.update(done=True, stop_rule="cap_4W", stop="next N %d > cap 4 W = %d (finest completed N %d: %.3g, %.3g)" % (
                N, cap, last[0], last[1], last[2]))
            break
        tid = "herm__%s__N%04d" % (c, N)
        e = dict(os.environ, **case_env(out, tid))
        e.update(BN_FINAL_MARK=os.path.join(out, "done", tid + ".final"), BN_KHK_FRESH_DIR=herm_dir(out, c, N))
        with open(os.path.join(out, "log", tid + ".log"), "a") as lf:
            rc = subprocess.call(herm_cmd(cfg, out, c, N, P(out)["runs"]), env=e, cwd=SI, stdout=lf,
                                 stderr=subprocess.STDOUT)
        rec["steps"].append(dict(N=N, rc=rc, err=list(herm_err(out, c, N)[:2]),
                                 utc=time.strftime("%FT%TZ", time.gmtime())))
        wjson(ej, rec)
        if not herm_err(out, c, N)[2]:
            rec.update(done=True, stop_rule="rung_failed", stop="rung N %d did not complete (rc %s): extension stopped, recorded" % (N, rc))
            break
    wjson(ej, rec)
    say("hermext %s: %s" % (c, rec.get("stop")))
    return 0


def armext(a, cfg):
    """the exit-rule-off arm at the extension rungs of case c (the same rungs as the exit-rule-on arm: every rung beyond
    the ladder that the exit-on extension ran), sequential children, resumable (a finished rung is never rerun)"""
    import subprocess
    c, out, arm = a.case, a.out, a.arm
    ej = os.path.join(P(out)["runs"], arm, c, "arm_extension.json")
    rec = rjson(ej, {}) or dict(case=c, arm=arm, steps=[])
    for N in [n for n in herm_rungs(out, c) if n not in herm_ladder()]:
        d = arm_dir(out, arm, c, N)
        if arm_done(d):
            continue
        tid = "%s__%s__N%04d" % (arm, c, N)
        e = dict(os.environ, **extra_env(out, tid))
        e.update(BN_FINAL_MARK=os.path.join(out, "done", tid + ".final"), BN_KHK_FRESH_DIR=d)
        with open(os.path.join(out, "log", tid + ".log"), "a") as lf:
            rc = subprocess.call(extra_cmd(out, arm, c, N, P(out)["runs"], cfgp=cfg["_path"]), env=e, cwd=SI, stdout=lf,
                                 stderr=subprocess.STDOUT)
        rec["steps"].append(dict(N=N, rc=rc, done=arm_done(d), utc=time.strftime("%FT%TZ", time.gmtime())))
        wjson(ej, rec)
    rec.update(done=True, rungs=[n for n in herm_rungs(out, c) if n not in herm_ladder()])
    wjson(ej, rec)
    say("armext %s %s: %d extension rung(s)" % (arm, c, len(rec["rungs"])))
    return 0


def rkfallback(a, cfg):
    """the ONE RK fallback (0.7 h_est) of an RK3 / RK4 case: run only when the 0.9 h_est run is not stable
    (cmp20_cmp.is_stable); else a skip record (<task>.end.json rc 0, skipped True).  --case carries the task id"""
    import subprocess
    import cmp20_cmp as CM
    import kc_job as KJ
    plan = rjson(P(a.out)["plan"])
    t = [x for x in plan["tasks"] if x["id"] == a.case][0]
    p0 = KJ.P
    KJ.P = P
    try:
        d = KJ.task_dir(a.out, t)
    finally:
        KJ.P = p0
    n09 = int(t["deps"][0].rsplit("__N", 1)[1])
    r09 = rjson(os.path.join(d, "N%05d.json" % n09), {}) or {}
    st = CM.is_stable(r09)
    rec = dict(task=t["id"], primary_N=n09, primary_stable=st, primary_completed=r09.get("completed"),
               primary_err_rel_l2=r09.get("err_T_rel_l2"), primary_status=r09.get("status"))
    if st:
        rec.update(rc=0, skipped=True, why="the 0.9 h_est run is stable: no fallback")
        wjson(os.path.join(d, "%s.end.json" % t["id"]), rec)
        say("rkfallback %s: skipped (0.9 h_est stable)" % t["id"])
        return 0
    e = dict(os.environ, **case_env(a.out, t["id"]))
    with open(os.path.join(a.out, "log", t["id"] + ".run.log"), "a") as lf:
        rc = subprocess.call(entry(os.path.join(CMP20, "cmp20_cmp.py"), "run", "--plan", P(a.out)["plan"], "--task",
                                   t["id"], "--out", a.out), env=e, cwd=SI, stdout=lf, stderr=subprocess.STDOUT)
    end = rjson(os.path.join(d, "%s.end.json" % t["id"]), {}) or {}
    end.update(fallback_run=True, **{k: v for k, v in rec.items() if k != "task"})
    wjson(os.path.join(d, "%s.end.json" % t["id"]), end)
    say("rkfallback %s: 0.9 h_est not stable (%s) -> fallback N %d rc %s" % (t["id"], r09.get("status"), t["N"], rc))
    return rc


def rk_rows(out, plan):
    """per case and method: h_RK3, h_est, every planned dt, whether it ran, completed, stable, the fallback outcome"""
    import cmp20_cmp as CM
    import kc_job as KJ
    rows = []
    p0 = KJ.P
    KJ.P = P
    try:
        for t in plan["tasks"]:
            if t["scheme"] not in ("rk3", "rk4"):
                continue
            v = plan["cases"][t["case"]]
            d = KJ.task_dir(out, t)
            r = rjson(os.path.join(d, "N%05d.json" % t["N"]))
            end = rjson(os.path.join(d, "%s.end.json" % t["id"]), {}) or {}
            rows.append(dict(case=t["case"], chi=v["chi"], method=t["scheme"].upper(), h_rk3=v["h"],
                             h_est=v["h"] * t["h_est_over_h_rk3"], dt_over_h_est=t["dt_over_h_est"], N=t["N"],
                             dt=v["W"] * v["h"] / t["N"], fallback=t.get("fallback", False),
                             ran=r is not None, skipped=bool(end.get("skipped")), completed=(r or {}).get("completed"),
                             stable=CM.is_stable(r) if r is not None else None, status=(r or {}).get("status"),
                             err_rel_l2=(r or {}).get("err_T_rel_l2"), err_scheme=(r or {}).get("err_T_scheme_norm")))
    finally:
        KJ.P = p0
    return rows


# ------------------------------------------------------------------------------------------------ cmptable
def completed_ark(out, c, scheme, variant="warm"):
    d = os.path.join(P(out)["cmp"], "%s__%s" % (scheme, variant), c)
    return sorted(int(f[1:-5]) for f in (sorted(os.listdir(d)) if os.path.isdir(d) else [])
                  if f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit() and
                  (rjson(os.path.join(d, f), {}) or {}).get("completed"))


def cmptable(a, cfg):
    need(a.out, "stage", "plan", "smoke", "runs")
    clean_parent_env()
    os.environ["CS_MF_TABLE"] = repr(gcfg(a)["table"])
    p = P(a.out)
    res = {}
    for c in rjson(p["plan"])["cases"]:
        dts = ["%s:%s" % (s, ",".join(str(n) for n in completed_ark(a.out, c, s))) for s in ("ark3", "ark4")
               if completed_ark(a.out, c, s)]
        if not dts:
            res[c] = dict(dts=[], ok=True, note="no completed ARK rung: no table needed")
            continue
        tj = os.path.join(p["tables"], "%s__cmp20.json" % c)
        tid = "table_cmp20_%s" % c
        T = [_task(tid, entry(os.path.join(CMP20, "cmp20_table.py"), "--plan", p["plan"], "--case", c, "--", "table",
                              "--case", c, "--out", a.out, "--work", p["work"], "--dts", *(dts + ["--tag", "cmp20"])),
                   case_env(a.out, tid), "table", (), 1.0, done=lambda tj=tj: bool((rjson(tj, {}) or {}).get("complete")))]
        rc = pool(a.out, T, "ARK price table of %s (alone on the card)" % c, 1)
        res[c] = dict(dts=dts, rc=rc, ok=bool((rjson(tj, {}) or {}).get("complete")))
    ok = all(v["ok"] for v in res.values())
    wjson(os.path.join(a.out, "done", "cmptable.json"), res)
    done_phase(a.out, "cmptable", dict(ok=ok, cases=res))
    return 0 if ok else 4


# ------------------------------------------------------------------------------------------------ price (HERM)
class _Shim(object):
    """bn_khk_price reads KK.new_cases() / KK.build_config(): pointed at this grid's cases (in memory)"""

    def __init__(self, cases):
        self._c = list(cases)

    def new_cases(self):
        return list(self._c)


def price(a, cfg):
    need(a.out, "stage", "runs", "vtable")
    import bn_khk_price as BP
    cases = [c for c in rjson(P(a.out)["plan"])["cases"]]
    chis = dict(cases_of(a))
    BP.KK = _Shim([(c, chis[c]) for c in cases])
    rungs = {c: tuple(herm_rungs(a.out, c)) for c in cases}
    import hl_driver as D                            # the exit-rule-off arm known to hl_driver (run_folder), no jax
    D.ARMS7.setdefault("herm_lock6_noexit", ("HERM", "lock6_noexit"))
    BP.LADDER = tuple(sorted(set(n for v in rungs.values() for n in v)))
    BP.JOB = "lkh%d" % int(a.grid)

    def wire(cs_):
        import hl_job8 as J8
        import hl_job10 as J10
        for c in list(J10.CASES10):
            J10.CASES10.pop(c)
        for c in cs_:
            J10.CASES10[c] = dict(words="Lecoanet KH slab %d x %d x %d, chi %r" % (a.grid, 2 * a.grid, PH.NZ, chis[c]),
                                  job=BP.JOB, tables=("%s__main.json" % c,), rungs=rungs[c])
            J8.CASES8[c] = J10.CASES10[c]
        J10.ARMS10 = ALL_ARMS
        return J8, J10
    BP.wire = wire
    BP.post = lambda hl, cs_: post_arms(hl, cs_, chis)
    pk = LKC.slab_price_keys(a.grid)                 # hl_v2price / wp_report state-length keys for the slab
    wjson(os.path.join(P(a.out)["checks"], "price_keys.json"), pk)
    hl = os.path.join(a.out, "price_hl")
    rc = BP.main(["all", "--run", a.out, "--hl", hl])
    done_phase(a.out, "price", dict(ok=(rc == 0), rc=rc))
    return rc


def post_arms(hl, cases, chis):
    """bn_khk_price.post for SEVERAL arms (its rows are keyed by (case, N) only): the same columns + the arm and its
    label; cross-checks 1 / 2 exactly as bn_khk_price (headline per-solve vs the kbar pricer's per-solve; the second
    column vs its mean count); envelope per arm"""
    import bn_khk_price as BP
    f = BP.f
    rd = lambda p: list(csv.DictReader(open(p)))                                 # noqa: E731
    ld = {(r["arm"], r["case"], int(r["N"])): r for r in rd(os.path.join(hl, "price10_ld13", "runs10_ld13.csv"))}
    kb = {(r["arm"], r["case"], int(r["N"])): r for r in rd(os.path.join(hl, "price10_fallback_kbar",
                                                                          "runs10_fallback_kbar.csv"))}
    acc = {k: r for k, r in ld.items() if r["nof_accepted"] == "1"}
    clean = {k: r for k, r in acc.items() if r["n_unrecorded_rejected_solves"] == "0"}
    short = {k: r for k, r in acc.items() if r["n_unrecorded_rejected_solves"] not in ("0", "")}
    c1 = [(k, f(r["C"]), f(kb[k]["C"])) for k, r in clean.items() if k not in kb or f(r["C"]) != f(kb[k]["C"])]
    c2 = [(k, f(r["C_other_convention"]), f(kb[k]["C"])) for k, r in short.items()
          if k not in kb or f(r["C_other_convention"]) != f(kb[k]["C"])]
    cross = dict(n_accepted=len(acc), n_clean=len(clean), n_short=len(short),
                 check1_exact_headline_vs_kbar_per_solve=dict(ok=not c1, fails=[str(x) for x in c1[:20]]),
                 check2_exact_second_column_vs_kbar_mean_count=dict(ok=not c2, fails=[str(x) for x in c2[:20]]))
    wjson(os.path.join(hl, "khk_priced", "cross_checks.json"), cross)
    runs_ = []
    for (arm, c, n), r in sorted(ld.items()):
        k = kb.get((arm, c, n), {})
        done = r.get("nof_accepted") == "1"
        runs_.append(dict(arm=arm, method=ARM_LABEL.get(arm, arm), case_code=c, kappa0=chis.get(c), N=n, dt=r.get("dt"),
                          completed="yes" if done else "no", cost_feq=r.get("C") if done else None,
                          cost_other_convention_feq=r.get("C_other_convention") if done else None,
                          cost_fallback_kbar_crosscheck_feq=k.get("C") if done else None,
                          n_unrecorded_rejected_solves=r.get("n_unrecorded_rejected_solves"),
                          cost_is_lower_bound=r.get("cost_is_lower_bound"), note=r.get("note"),
                          err_rel_l2=r.get("err_rel_l2") or k.get("err_rel_l2"),
                          err_scheme_norm=r.get("err_scheme_norm") or k.get("err_scheme_norm"),
                          passes_total=r.get("passes_total") or k.get("passes_total"),
                          net_calls=k.get("net_calls"), net_fire_share=k.get("net_fire_share"),
                          counted_steps=r.get("counted_steps"), steps_fell_back=r.get("steps_fell_back"),
                          solves_matched_to_steps=r.get("solves_attributed")))
    wcsv(os.path.join(hl, "khk_priced", "runs_by_rung.csv"), runs_)
    ok = cross["check1_exact_headline_vs_kbar_per_solve"]["ok"] and \
        cross["check2_exact_second_column_vs_kbar_mean_count"]["ok"]
    say("post (arms %s): %d accepted; check1 %s check2 %s" % (sorted(set(k[0] for k in ld)), len(acc), not c1, not c2))
    return ok, cross


def arm_rows(out, plan):
    """the HERM rows of both arms (the priced table, per arm) in kc_tables' run columns + the net counters"""
    import kc_tables as KT
    rows = []
    for r in KT.rcsv(os.path.join(out, "inputs", "herm", "runs_by_rung.csv")):
        c = r["case_code"]
        if c not in plan["cases"]:
            continue
        W, N = plan["cases"][c]["W"], int(float(r["N"]))
        comp = r.get("completed", "").startswith("yes")
        d = arm_dir(out, r["arm"], c, N)
        flags = []
        if r.get("cost_is_lower_bound") in ("1", "True", "true"):
            flags.append("lower bound")
        cs_, fb = KT.fnum(r.get("counted_steps")), KT.fnum(r.get("steps_fell_back"))
        if comp and cs_ and fb is not None and fb >= cs_:
            flags.append("all-fallback")
        rows.append(dict(case="slab %s, chi %r" % (plan["cases"][c].get("N"), plan["cases"][c]["chi"]), case_code=c,
                         method=ARM_LABEL.get(r["arm"], r["arm"]), variant=r["arm"], N=N, dt=KT.fnum(r.get("dt")),
                         dt_over_h_rk3=W / float(N), steps=r.get("counted_steps"), completed=comp,
                         status="ok" if comp else r.get("completed"), run_flag="; ".join(flags),
                         eps_scheme=KT.fnum(r.get("err_scheme_norm")), eps_rel_l2=KT.fnum(r.get("err_rel_l2")),
                         cost=KT.fnum(r.get("cost_feq")) if comp else None,
                         pricer="case V2 table, hl_price10i (per solve, decisions 13-15; net at its measured price)",
                         cost_other=KT.fnum(r.get("cost_other_convention_feq")) if comp else None,
                         other_convention="mean GMRES count (C_v2_kbar)",
                         solves_check=(r.get("solves_matched_to_steps") == "1") if comp else None,
                         source="this job (%s)" % r["arm"]))
    return rows


def run_storage(out, plan):
    """every completed run of every arm holds the stored files (STORE_ALL + STORE_ARM), each non-empty"""
    bad, n = [], 0
    for arm in ALL_ARMS:
        for c in plan["cases"]:
            for N in herm_rungs(out, c):
                d = arm_dir(out, arm, c, N)
                if not arm_done(d):
                    continue
                n += 1
                miss = [f for f in STORE_ALL + STORE_ARM[arm] if not (os.path.isfile(os.path.join(d, f)) and
                                                                     os.path.getsize(os.path.join(d, f)) > 0)]
                if miss:
                    bad.append(dict(arm=arm, case=c, N=N, missing=miss))
    return dict(ok=n > 0 and not bad, n_runs=n, bad=bad, files=list(STORE_ALL), per_arm=STORE_ARM,
                rule="every completed run of every arm: passes / pieces / steps / solves (+ GMRES iterations per solve, "
                     "pieces included: solves_k) / row / summary / errors + hl_records (per-pass, per-piece, per-step, "
                     "start, ledger by step, hl_rec) + bn_lock / bn_herm / bn_scalars non-empty")


# ------------------------------------------------------------------------------------------------ deliver
CASE_COLS = ("case", "lk_phys_label", "N", "Ny", "Nz", "cells", "dx", "dz_over_dx", "chi", "Pr", "Pe", "nu", "t0_spinup",
             "h_rk3", "W", "T_window", "lambda_max", "lambda_ac", "lambda_diff", "ratio_diff_over_ac", "spinup_steps",
             "smooth_flux_d", "ref_t0", "ref_T", "ref_self_convergence", "floor_rel_l2", "floor_scheme", "floor_rule",
             "setup_complete", "ref_complete", "rho_w_max_start", "rho_w_max_warmed", "herm_extension",
             "herm_extension_stop_rule", "herm_extension_stop")


def lock_audit(out, cases):
    import kc_job as KJ
    c0, n0 = KJ.CASES, KJ.HERM_N_RUNS
    KJ.CASES = tuple(cases)
    KJ.HERM_N_RUNS = sum(1 for c in cases for n in herm_rungs(out, c) if os.path.isfile(os.path.join(herm_dir(out, c, n),
                                                                                          "bn_lock.json")))
    try:
        la = KJ.lock_audit(root=out)
    finally:
        KJ.CASES, KJ.HERM_N_RUNS = c0, n0
    la["n_planned_ladder"] = len(cases) * len(herm_ladder())
    hm = []
    for arm in EXTRA_ARMS:
        for c in cases:
            for N in herm_rungs(out, c):
                r = rjson(os.path.join(arm_dir(out, arm, c, N), "bn_lock.json"))
                if r is not None:
                    hm.append(dict(arm=arm, case=c, N=N, ok=bool(r.get("ok")), exit_installed=r.get("exit_installed"),
                                   flags_are_lock6_noexit=r.get("flags_are_lock6_noexit")))
    la["exit_off_live"] = dict(n=len(hm), n_ok=sum(1 for x in hm if x["ok"]), bad=[x for x in hm if not x["ok"]],
                               rule="lock6 flags with exit_rule false, exit rule NOT installed, quintic, no net")
    la["ok"] = bool(la.get("ok") and not la["exit_off_live"]["bad"])
    la["n_extension"] = {c: len([n for n in herm_rungs(out, c) if n not in herm_ladder()]) for c in cases}
    return la


def deliver(a, cfg):
    need(a.out, "stage", "plan", "runs")
    import kc_job as KJ
    import kc_tables as KT
    out = a.out
    p = P(out)
    plan = rjson(p["plan"])
    cases = list(plan["cases"])
    date = a.date or time.strftime("%Y%m%d", time.gmtime())
    dst = os.path.join(out, "deliver", "lecoanet_slab_%d_%s" % (int(a.grid), date))
    # kc_tables' inputs in its layout (copies, sha-checked)
    for c in cases:
        s = os.path.join(p["tables"], "%s__main.json" % c)
        if os.path.isfile(s):
            KJ.copy_checked(s, os.path.join(out, "inputs", "tables", "%s__main.json" % c))
    priced = os.path.join(out, "price_hl", "khk_priced", "runs_by_rung.csv")
    if os.path.isfile(priced):
        KJ.copy_checked(priced, os.path.join(out, "inputs", "herm", "runs_by_rung.csv"))
    wjson(os.path.join(p["checks"], "herm_lock_audit.json"), lock_audit(out, cases))
    chis = {c: v["chi"] for c, v in plan["cases"].items()}
    LKC.slab_price_keys(a.grid)                      # the comparator pricing (cmp20_price -> wp_report) too
    w0 = KT.words
    KT.words = lambda c, plan_=None: "slab %d, chi %r" % (int(a.grid), chis.get(c))
    KT.HERM_SOURCE = "this job's locked HERM runs (bn_lock_run), priced by hl_price10i (price_hl/khk_priced)"
    p0 = KJ.P
    KJ.P = P
    try:
        m0 = KT.METHODS
        KT.METHODS = tuple(ARM_LABEL[x] for x in ALL_ARMS) + ("RK3", "RK4", "ARK3", "ARK4")
        rows = arm_rows(out, plan) + KT.cmp_rows(out, plan)
        order = {m: i for i, m in enumerate(KT.METHODS)}
        rows.sort(key=lambda r: (r["case_code"], order[r["method"]], int(r["N"])))
        tgts = target_rows(rows, plan, KT)
        cats = KT.cat_rows(rows, plan)
        ck = KT.checks(out, rows, cats, plan)
    finally:
        KT.words, KJ.P, KT.METHODS = w0, p0, m0
    ck.pop("khk6_untouched", None)                     # the six-KH job's read-only input audit: not this job's
    ck["run_storage"] = run_storage(out, plan)
    ck["validation"] = dict(v_label(out), ok=bool((rjson(os.path.join(p["checks"], "gate.json"), {}) or {}).get("ok")))
    ck["slab_identity"] = LKC.identity_check(p["identity"])
    ck["slab_identity"].pop("common", None)
    meth = {}
    for t in os.listdir(p["identity"]) if os.path.isdir(p["identity"]) else []:
        tid = t[:-5]
        k = ("HERM exit off" if "herm_lock6_noexit" in tid else
             "HERM" if tid.startswith("herm__") or tid.startswith("smoke_herm") else
             "RK3/RK4/ARK3/ARK4" if (tid.split("_")[0] in ("rk3", "rk4", "ark3", "ark4", "ext") or "cmp" in tid) else
             "build / tables")
        meth.setdefault(k, 0)
        meth[k] += 1
    ck["slab_identity"]["records_by_kind"] = meth
    ck["slab_identity"]["all_methods_present"] = all(meth.get(k) for k in ("HERM", "HERM exit off",
                                                                          "RK3/RK4/ARK3/ARK4"))
    if not ck["slab_identity"]["all_methods_present"]:
        ck["slab_identity"]["ok"] = False
    ft = failed_tasks(out, tasks=run_tasks(a, cfg, out) + build_tasks(a, out))
    ck["no_failed_tasks"] = dict(ok=not ft, failed=ft, n_oom=sum(1 for x in ft if x["oom"]),
                                 rule="every pool task of build / vtable / runs / cmptable finished (rc 0); a task given "
                                      "up (OOM or hard failures) or skipped is listed here")
    pr = rjson(os.path.join(out, "price_hl", "khk_priced", "done.json"), {}) or {}
    ck["herm_priced"] = dict(ok=bool(pr.get("ok")), cross_ok=pr.get("cross_ok"),
                             rule="hl_price10i (decisions 13-15) done, hl_price10kb cross-checks 1 and 2 exact")
    ck["ok"] = all(v.get("ok") is not False for v in ck.values() if isinstance(v, dict))
    crow = [case_summary(out, c) for c in cases]
    wcsv(os.path.join(dst, "cases.csv"), crow, list(CASE_COLS))
    wcsv(os.path.join(dst, "W_per_case.csv"), [dict(case=r["case"], chi=r["chi"], N=r["N"], h_rk3=r["h_rk3"], W=r["W"],
                                                     T_window=r["T_window"], t0=r["ref_t0"], T=r["ref_T"]) for r in crow])
    wcsv(os.path.join(dst, "runs_all_methods.csv"), rows, list(KT.RUN_COLS))
    wcsv(os.path.join(dst, "rk_runs.csv"), rk_rows(out, plan))

    wcsv(os.path.join(dst, "targets.csv"), tgts)
    wcsv(os.path.join(dst, "cost_at_targets.csv"), cats, list(KT.CAT_COLS))
    wjson(os.path.join(dst, "checks.json"), ck)
    import glob
    failed = sorted(os.path.basename(x)[:-6] for x in glob.glob(os.path.join(out, "done", "*.final")))
    prov = provenance(a, cfg, dict(date=date, run=out, failed_tasks=failed,
                                   smoke=rjson(os.path.join(out, "done", "smoke.json"), {}),
                                   v_gate=rjson(os.path.join(p["checks"], "gate.json"), {}),
                                   main_tables={c: (sha(os.path.join(p["tables"], "%s__main.json" % c))
                                                    if os.path.isfile(os.path.join(p["tables"], "%s__main.json" % c))
                                                    else None) for c in cases},
                                   ark_tables={c: (sha(os.path.join(p["tables"], "%s__cmp20.json" % c))
                                                   if os.path.isfile(os.path.join(p["tables"], "%s__cmp20.json" % c))
                                                   else None) for c in cases}))
    wjson(os.path.join(dst, "provenance.json"), prov)
    with open(os.path.join(dst, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(readme(a, plan, crow, rows, tgts, ck))
    say("deliver: %d rows, %d target rows, %d envelope cells -> %s; checks %s" % (
        len(rows), len(tgts), len(cats), dst, "OK" if ck["ok"] else "FAILED %s" % [
            k for k, v in ck.items() if isinstance(v, dict) and v.get("ok") is False]))
    done_phase(out, "deliver", dict(ok=ck["ok"], dst=dst))
    return 0 if ck["ok"] else 6


def target_rows(rows, plan, KT):
    """kc_tables.target_rows' rule (cheapest completed priced run per method at or below the target; a target below 5 x
    the reference's own error marked) with one column per method of KT.METHODS"""
    out = []
    for c, v in plan["cases"].items():
        for ek, enm in KT.NORMS:
            ref = v.get("floor_rel_l2") if ek == "eps_rel_l2" else v.get("floor_scheme")
            for t in plan["targets"]:
                r = dict(case_code=c, chi=v["chi"], norm=enm, target=t, reference_error=ref,
                         floor_5x=(5.0 * ref if ref is not None else None))
                if ref is not None and t < 5.0 * ref:
                    r["status"] = "below reference floor"
                    out.append(r)
                    continue
                r["status"] = "usable" if ref is not None else "no reference error recorded"
                best = {}
                for m in KT.METHODS:
                    b = KT.cheapest([x for x in rows if x["case_code"] == c and x["method"] == m], ek, t)
                    r["cheapest " + m] = KT.cell(b)
                    if b is not None:
                        best[m] = KT.fnum(b["cost"])
                r["cheapest_method"] = min(best, key=best.get) if best else ""
                out.append(r)
    return out


def _f(x):
    try:
        return "%.3g" % float(x)
    except (TypeError, ValueError):
        return "-"


def readme(a, plan, crow, rows, tgts, ck):
    N = int(a.grid)
    L = ["# Lecoanet KH slab, grid %d x %d x %d: locked HERM vs RK3, RK4, ARK3, ARK4" % (N, 2 * N, PH.NZ), "",
         "What ran: the Lecoanet et al. 2016 Kelvin-Helmholtz case (Re 1e5, uniform density) on a thin periodic slab "
         "with %d x %d x %d cells (dz = 4 dx).  Viscosity mu = nu rho with nu = 2e-5; conduction K = chi rho with six "
         "values of chi.  Every method uses the same right-hand side, the same smooth flux, the same x-y multigrid and "
         "the same slab (checked: see checks.json, slab_identity)." % (N, 2 * N, PH.NZ), "",
         "Each case starts from the paper's initial state, is run by RK3 to t0 = 2, then 48 RK3 steps of warm-up on "
         "the smooth flux; the window is one time unit (W steps of h_RK3).  The reference is RK3 at h_RK3 / 4; its own "
         "error (Richardson) is the floor.", "", "## Cases", "",
         "| case | chi | Pr | cell Peclet | h_RK3 | W | reference floor (rel l2) | self-convergence |",
         "|---|---|---|---|---|---|---|---|"]
    for r in crow:
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (r["case"], _f(r["chi"]), _f(r["Pr"]), _f(r["Pe"]),
                                                               _f(r["h_rk3"]), r["W"], _f(r["floor_rel_l2"]),
                                                               r["ref_self_convergence"]))
    vl = v_label(a.out)
    L += ["", "**Validation:** %s (V verdict %s, sha256 %s%s)." % (
        vl["label"], vl["v_verdict"], vl["v_verdict_sha256"],
        "; acceptance file %s, sha256 %s, ruling by %s on %s: \"%s\"" % (vl["acceptance_file"], vl["acceptance_sha256"],
                                                                         vl["accepted_by"], vl["date"], vl["ruling"])
        if vl["acceptance_file"] else "")]
    L += ["", "## Declared rules", ""] + ["- %s: %s" % (k, v) for k, v in DECLARED.items()]
    L += ["", "## Runs", ""]
    for m in tuple(ARM_LABEL[x] for x in ALL_ARMS) + ("RK3", "RK4", "ARK3", "ARK4"):
        rs = [r for r in rows if r["method"] == m]
        L.append("- %s: %d runs, %d completed." % (m, len(rs), sum(1 for r in rs if r.get("completed"))))
    L += ["", "Files: runs_all_methods.csv (every run, error at T in both norms, cost in f-evaluation equivalents), "
          "targets.csv (cheapest run per method at each target 1e-6 .. 1e-9), cost_at_targets.csv (envelope reading), "
          "cases.csv and W_per_case.csv (case numbers), checks.json, provenance.json.", "",
          "## Checks", ""]
    for k, v in ck.items():
        if isinstance(v, dict):
            L.append("- %s: %s" % (k, {True: "ok", False: "FAILED", None: "not checkable here"}.get(v.get("ok"))))
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ dry
def dry(a, cfg):
    """the plan from lk_sweep's h / W estimates (no run read), counts, walls (lk_sweep's model) and memory guesses"""
    import lk_sweep as SW
    import cs9
    info = {}
    for c, chi in cases_of(a):
        N = int(a.grid)
        lam, heat = SW.lam_est(N, chi)
        h = 0.9 * 2.51 / lam
        info[c] = dict(W=int(round(LKC.T_PHYS / h)), h=h, lam_ac=lam - heat, floor_rel_l2=1e-10, floor_scheme=1e-10,
                       chi=chi, N=N)
    plan = make_plan(info)
    cells = 10 * int(a.grid) ** 2
    s = RK3_S_PER_CELL * cells
    rep = []
    for c, v in info.items():
        spin = 2.0 / (v["h"] * math.sqrt(3.0) / 2.51)
        ref = (4 * v["W"] + 10 * min(2000, v["W"]) + 4 * 48) * 4.0 / 3.0   # cs_ref legs; + ltj's per-step probe f
        herm = sum(LADDER) * STEP_X["herm"] + 2 * 4 * 48                   # + the warm-up each run repeats
        herm += len(EXTRA_ARMS) * (sum(LADDER) * STEP_X["herm"] + 2 * 4 * 48)   # the exit-rule-off HERM arm
        cmpw = sum(t["est_wall_s"] for t in plan["tasks"] if t["case"] == c) / s
        rep.append(dict(case=c, chi=v["chi"], W=v["W"], h=v["h"], spin_steps=int(spin),
                        build_h=(spin + ref) * s / 3600.0, herm_h=herm * s / 3600.0, cmp_h=cmpw * s / 3600.0,
                        ark3=[t["N"] for t in plan["tasks"] if t["case"] == c and t["scheme"] == "ark3" and
                              t["kind"] == "rung"],
                        ark4=[t["N"] for t in plan["tasks"] if t["case"] == c and t["scheme"] == "ark4" and
                              t["kind"] == "rung"]))
        say("%-15s chi %-7g W %6d h %.3g spin %6d steps; build ~%.1f h, HERM ~%.1f h, cmp ~%.1f h (process, alone); "
            "ARK3 %s ARK4 %s" % (c, v["chi"], v["W"], v["h"], spin, rep[-1]["build_h"], rep[-1]["herm_h"],
                                 rep[-1]["cmp_h"], rep[-1]["ark3"], rep[-1]["ark4"]))
    g = gcfg(a)
    card = float(os.environ.get("CS_CARD_MIB", "46068"))
    pk, need_, lim = cs9.packing_ok(g["build_nproc"], g["mf"], card)
    n_herm = len(info) * len(LADDER)
    n_cmp = len(plan["tasks"])
    tot = sum(r["build_h"] + r["herm_h"] + r["cmp_h"] for r in rep)
    longest = max(r["build_h"] for r in rep)
    est = dict(grid=int(a.grid), cells=cells, n_cases=len(info), n_herm_runs=n_herm, n_cmp_tasks=n_cmp,
               n_ark_rungs=sum(1 for t in plan["tasks"] if t["kind"] == "rung" and t["scheme"].startswith("ark")),
               n_rk_runs_planned=sum(1 for t in plan["tasks"] if t["scheme"] in ("rk3", "rk4") and not t.get("fallback")),
               process_hours_alone=tot, longest_build_chain_h=longest,
               build_packing=dict(nproc=g["build_nproc"], mf=g["mf"], ok=pk, need_mib=need_, limit_mib=lim),
               mem_guess_gb_per_process=round(4.3 * cells / 262144.0, 1),
               rule="RK3 s/step alone = 1.05e-7 x cells; HERM ~6, ARK ~10-12 RK3 steps; the shared-card slowdown and "
                    "the real packing come from the smoke")
    say("dry: %s" % json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in est.items()}))
    wjson(os.path.join(a.out, "dry_plan_%d.json" % int(a.grid)), dict(plan=plan, cases=rep, estimate=est))
    return 0 if pk else 2


# the declared resume rule (job 30414884): a RUN started on tree OLD may continue on tree NEW only when every file of
# the job's code list is byte-identical except these, each with its reason; recorded in RUN/checks/resume_<old>_<new>.json
RESUME_ALLOWED = {
    "experiments/S5_3d/lecoanet_kh2d/lk_herm_arm.py": "exit-rule-off arm: stamped tree first on sys.path + hard tree "
                                                      "assert (it never ran before the failure: smoke died on import)",
    "experiments/S5_3d/lecoanet_kh2d/lk_chain.py": "entry: stamped tree first + tree guard (refuses only; registrations, "
                                                   "case build and numerics unchanged)",
    "experiments/S5_3d/lecoanet_kh2d/lk_job.py": "smoke packing refuses on a missing peak; the resume audit itself",
    "experiments/S5_3d/lecoanet_kh2d/lk_job.slurm": "the resume rule (LK_RESUME_FROM)",
}
RESUME_PHASES_OK = ("gate", "stage", "build", "plan")          # only these may have run on the old tree


def resumeaudit(a, cfg):
    """LK_RESUME_FROM = the RUN's TREE_lk.txt commit: byte-compare every file of the NEW code list (sha256 under
    S5_CODE_ROOT) with the RUN's CODE_SHA256_lk.txt; refuse unless the changed files are a subset of RESUME_ALLOWED
    and no phase beyond RESUME_PHASES_OK finished; on success the old manifest / tree pin are kept beside (renamed,
    never deleted) and the new ones written"""
    old = open(os.path.join(a.out, "TREE_lk.txt")).read().strip()
    new = os.environ.get("LK_TREE")
    root = os.environ.get("S5_CODE_ROOT")
    want = os.environ.get("LK_RESUME_FROM")
    rec = dict(old_tree=old, new_tree=new, resume_from=want, root=root, allowed=RESUME_ALLOWED,
               utc=time.strftime("%FT%TZ", time.gmtime()))
    why = []
    if not (want and old == want and new and root):
        why.append("LK_RESUME_FROM %r != TREE_lk.txt %r (or LK_TREE / S5_CODE_ROOT unset)" % (want, old))
    oldman = {}
    for ln in open(os.path.join(a.out, "CODE_SHA256_lk.txt")):
        if ln.strip():
            h, f = ln.split(None, 1)
            oldman[f.strip().lstrip("*")] = h
    lst = [x.strip() for x in open(os.path.join(root or SI, "experiments", "S5_3d", "lecoanet_kh2d",
                                                "lk_chain_code_files.txt")) if x.strip() and not x.startswith("#")]
    rows = []
    for f in sorted(set(lst) | set(oldman)):
        pth = os.path.join(root or SI, *f.split("/"))
        h = sha(pth) if os.path.isfile(pth) else None
        rows.append(dict(file=f, old=oldman.get(f), new=h, same=(h == oldman.get(f)),
                         in_new_list=f in lst))
    changed = [r["file"] for r in rows if not r["same"]]
    bad = [f for f in changed if f not in RESUME_ALLOWED]
    if bad:
        why.append("changed outside the allowed set: %s" % bad)
    done_ph = sorted(f[6:-5] for f in os.listdir(os.path.join(a.out, "done")) if f.startswith("phase_") and
                     f.endswith(".json") and (rjson(os.path.join(a.out, "done", f), {}) or {}).get("ok"))
    late = [x for x in done_ph if x not in RESUME_PHASES_OK]
    if late:
        why.append("phases beyond %s finished on the old tree: %s" % (RESUME_PHASES_OK, late))
    rec.update(files=rows, changed=changed, changed_reasons={f: RESUME_ALLOWED.get(f) for f in changed},
               phases_done=done_ph, ok=not why, why=why)
    wjson(os.path.join(a.out, "checks", "resume_%s_%s.json" % ((old or "x")[:8], (new or "x")[:8])), rec)
    if why:
        say("resumeaudit: REFUSED %s" % why)
        return 2
    for nm in ("CODE_SHA256_lk.txt", "TREE_lk.txt"):
        os.replace(os.path.join(a.out, nm), os.path.join(a.out, "%s.%s" % (nm, old[:8])))
    with open(os.path.join(a.out, "CODE_SHA256_lk.txt"), "w") as fh:
        for f in lst:
            fh.write("%s  %s\n" % (sha(os.path.join(root, *f.split("/"))), f))
    with open(os.path.join(a.out, "TREE_lk.txt"), "w") as fh:
        fh.write(new + "\n")
    say("resumeaudit: OK -- %d files byte-identical, changed %s (declared); old pin kept as *.%s" % (
        sum(1 for r in rows if r["same"]), changed, old[:8]))
    return 0


PHASES = dict(resumeaudit=resumeaudit, hermext=hermext, armext=armext, rkfallback=rkfallback, gate=gate, stage=stage, build=build, plan=plan_phase, smoke=smoke, vtable=vtable, runs=runs,
              cmptable=cmptable, price=price, deliver=deliver, dry=dry)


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
            fh.write(config_text(build_config()))
        print("wrote %s" % a.config)
        return 0
    os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "log"), exist_ok=True)
    cfg = load_cfg(a.config)
    if a.cmd not in ("dry",):
        okc, why = config_ok(cfg)
        if not okc:
            say("REFUSED: config %s" % why)
            return 2
    return PHASES[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
