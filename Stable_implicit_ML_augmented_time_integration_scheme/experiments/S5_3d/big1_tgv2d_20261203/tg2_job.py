"""tg2_job.py -- the 2-D TGV march + record path of big training stage 1 (TO_LANE_BIG_TRAINING_STAGE1_20261203 sections 5,
6.3, 7; format: BIG1_RECORD_FORMAT).  ADDITIVE: new files only; every GPU step is an existing entry, unchanged, launched
as a CHILD through `tg2_chain.py entry` (lk_chain.entry after tg2_chain.apply(): the TG2 labels, the N x N x 5 slab, the
3-D TGV law).  numpy only in this process (no jax).  Every path written goes through W() (refused unless under RUN).
  guard    refuse (rc 2): RUN outside the scratch root (inside Slurm), under a stored / pool root, or RUN/done/guard.json
           present; the committed config != tg2_config.build_config(); the lock code shas (bn_aprime.lock_code_ok);
           the x3 MG file sha; the twin keys (bn_lock_run.check_config); the TGV and KH numerical setups differ (the
           chain reads the KH one).  Writes RUN/tg2_config_run.json = the committed bytes with @RUN@ -> RUN
  build    (GPU pool) per case: lk_chain setup (u(0) -> RK3 spin-up to t0 1.2 -> h_RK3, W) -> cs_ltj ref (sfc's smooth
           flux + 48 h_RK3 warm-up + RK3 reference; the HERM start); caps = lk_job.build_caps (spin-up smoke of the
           stiffest case); lk_job.pool; the slab identity check over RUN/identity.  lk_job.build's samples / prices
           tasks are NOT run (not read by the census or the records; in-run pricing off)
  march    (GPU pool) plain HERM = bn_lock_run (herm_lock6: quintic lock6, exit rule ON, no NN1) at every census rung
           of every case (smoke: max_steps steps) = the census runs, packed by lk_job.pool (cs9 card check)
  census   (CPU) bn_census_join.join_one per run -> RUN/census_joined, bn_census.tables -> RUN/census/steps.csv
  select   (CPU) v2_stageb.select (class_v2 -> bn_select.select_steps + netoff_passes; section 7 byte for byte)
  size     (CPU, before any array) step + record bytes from the selection; above the mode's cap: rc 7; else
           v2_budget.set_budget(RUN, cap) so gen's own byte guard holds RUN/data* to it
  gen      (GPU children in parallel, one per (case, rung)) v2_stageb.py gen -> RUN/data_tg2 (arm A's raw store)
  index    (CPU child) v2_stageb.py index -> record_index.csv, quotas_case_class.csv, checks_stageB.json
  records  (CPU) BIG1 columns appended to record_index.csv (d, attempt, pick, part, n_f, label_res_over_e, ne,
           rec_sha256; v2_stageb's own file kept as record_index_v2stageb.csv) + MANIFEST.csv (path, bytes, sha256)
  gates    (CPU) per record: identity |d_k| / floor vs census (1e-5) + gen_stat identity_bad empty; |e|_S from the
           arrays (t2_core.nrm) == the index ne (1e-8); every array finite (e_ref exempt) -> rc 6 on a failure;
           z-uniformity and rho w (state arrays and update arrays separately, against the in-plane momenta; rho w == 0
           BITWISE per array) measured in every (5, N, N, 5) array and gated only when tg2.gates.z_rhow_gate is true
           (false as committed: the laptop march breaks both at the solve level, see the config doc) ->
           report/gates.csv, gates.json, z_uniformity.csv
  reports  (CPU; never a stop) realised records per (case, part, class) vs quota with short cells flagged; the label
           residual distribution per case; records / bytes per case
  all      the steps in order; RUN/done/<step>.json each, RUN/done/rc.txt at the end.  march and gen are SOFT (a failed
           rung or gen task is recorded and the rest goes on); every other failure stops the steps after it, except
           gates and reports, which always run once select has run
    python -B tg2_job.py <step>|all --run RUN --mode smoke|full [--config CFG] [--grid 64]
Exit: 0 ok; 2 refused; 4 a child failed; 6 a gate or check failed; 7 size."""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
LK = os.path.join(S5, "lecoanet_kh2d")
V2 = os.path.join(S5, "v2_trainer_20261122")
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
T2 = os.path.join(S5, "test2_net_first_gate_20261125")
for _d in (T2, V2, BNV, LK, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import tg2_chain as TCH  # noqa: E402
TCH.apply()
import tg2_phys as TP  # noqa: E402
import tg2_config as TC  # noqa: E402
import lk_phys as PH  # noqa: E402
import lk_chain as LKC  # noqa: E402
import lk_job as LJ  # noqa: E402  (no jax)
import bn_aprime as BA  # noqa: E402
import bn_census as BN  # noqa: E402
import bn_census_join as BJ  # noqa: E402
import bn_select as BS  # noqa: E402
import v2_budget as VB  # noqa: E402
import v2_job as VJ  # noqa: E402
import v2_stageb as SB  # noqa: E402  (numpy only at import)
import t2_core as C  # noqa: E402

PY = sys.executable
CHAIN = os.path.join(HERE, "tg2_chain.py")
RC_REFUSED, RC_CHILD, RC_GATE, RC_SIZE = 2, 4, 6, 7
STEPS = ("guard", "build", "march", "census", "select", "size", "gen", "index", "records", "gates", "reports")
SOFT = ("march", "gen")
ALWAYS = ("gates", "reports")
STEP_ARRAYS = 9                        # S_u, S_um, S_uq, S_f, S_fm, S_fq, S_Jf, u0, ustar (v2_stageb gen's step file)
STEP_NPZ_OVERHEAD = 3676               # 3-D measured (rec2d): 94,375,516 B at 64^3 = 9 arrays + this
REC_NPZ_OVERHEAD = 1232                # 3-D measured (rec2d): 52,430,032 B at 64^3 = 5 arrays + this
FINITE_EXEMPT = ("e_ref",)
APPEND_COLS = ("d", "attempt", "pick", "part", "n_f", "label_res_over_e", "ne", "rec_sha256")
GATE_COLS = ("rid", "case", "N", "n", "k", "class", "d_over_floor", "census_d_over_floor", "identity_rel", "identity_ok",
             "ne_index", "ne_arrays", "ne_rel", "ne_ok", "nonfinite", "finite", "z_max", "z_ok", "rhow_rel_state",
             "rhow_rel_update", "rhow_rel_max", "rhow_ok", "rhow_bitwise_all", "rhow_nonzero_arrays", "ok", "why")
Z_COLS = ("file", "array", "field", "value", "rhow_bitwise_zero")

# the 2-D chain, in this process: our chain file, our config, the 64^2 build packing (rc_job's 64 row)
LJ.CHAIN = CHAIN
LJ.CONFIG = TC.CONFIG
LJ.GRID.setdefault(64, dict(build_nproc=5, mf=0.08, table=0.85, nproc_max=9))
LJ.chi_subset = lambda: None
MODE = {"kappas": list(TP.KAPPAS)}


def _grid_cases(N):
    return [(TP.label(N, k), float(k)) for k in MODE["kappas"]]


def _est_build(a, c):
    """longest-first weight: the stiffer the conduction the smaller h_RK3 (3-D TGVk0p8_64: W 18472)"""
    k = LKC.case_of_label(c)
    return (1.0 + 10.0 * float(k["kappa0"])) * TP.cells_of_N(k["N"]) * 1e-6


LJ.grid_cases = _grid_cases
LJ.est_build = _est_build


def say(m):
    print("[tg2_job %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ paths / guard
def under(p, root):
    a, b = (os.path.normcase(os.path.realpath(x)) for x in (p, root))
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)


def W(run, p):
    """the ONE write helper: p, if it is RUN or lies under it; else refused"""
    if not under(p, run):
        raise RuntimeError("tg2_job: %s is not under RUN %s: never written" % (p, run))
    return p


def R(run):
    j = lambda *x: os.path.join(run, *x)                                 # noqa: E731
    return dict(done=j("done"), log=j("log"), runcfg=j("tg2_config_run.json"), joined=j("census_joined"),
                census=j("census", "steps.csv"), sel=j("sel"), data=j("data_tg2"), report=j("report"),
                identity=j("identity"), size=j("size_report.json"), runs=j("runs"))


def wjson(run, p, o):
    os.makedirs(os.path.dirname(W(run, p)), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(p + ".tmp", p)


def wcsv(run, p, rows, cols):
    os.makedirs(os.path.dirname(W(run, p)), exist_ok=True)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def rcsv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def in_slurm():
    return bool(os.environ.get("SLURM_JOB_ID"))


def test_grid_ok(grid):
    return int(grid) == TP.N_GRID or (not in_slurm() and str(int(grid)) in
                                      os.environ.get("LK_CHAIN_TEST_GRIDS", "").split(","))


def test_switches():
    """laptop tests only (refused inside Slurm): TG2_TEST_RUNGS = 'n,..', TG2_TEST_MAX_STEPS = 'k' (the dry window of
    CS_DRY_W is far shorter than the real one, so the real rungs would be trivial there)"""
    v = {k: os.environ.get(k) for k in ("TG2_TEST_RUNGS", "TG2_TEST_MAX_STEPS") if os.environ.get(k)}
    if v and in_slurm():
        raise SystemExit("tg2_job: %s are laptop-test switches; refused inside Slurm" % sorted(v))
    return v


def select_kappas(M, spec):
    """M with kappas restricted to `spec` (comma list; '' = unchanged).  Refused (SystemExit 2): smoke mode, a kappa0 not
    in the mode's list, an empty or duplicated result"""
    if not spec:
        return M
    if M["mode"] != "full":
        raise SystemExit("tg2_job: --kappas is for the full mode only")
    want = [float(x) for x in spec.split(",") if x.strip()]
    have = [float(k) for k in M["kappas"]]
    bad = [k for k in want if k not in have]
    if bad or not want or len(set(want)) != len(want):
        raise SystemExit("tg2_job: --kappas %s not a subset of %s" % (spec, have))
    M = dict(M)
    M["kappas"] = [k for k in have if k in want]
    M["kappas_subset"] = spec
    return M


def mode_of(cfg, mode, grid):
    M = _mode_of(cfg, mode, grid)
    t = test_switches()
    if t.get("TG2_TEST_RUNGS"):
        M["rungs"] = [int(x) for x in t["TG2_TEST_RUNGS"].split(",")]
    if t.get("TG2_TEST_MAX_STEPS"):
        M["max_steps"] = int(t["TG2_TEST_MAX_STEPS"])
    M["test_switches"] = t
    return M


def _mode_of(cfg, mode, grid):
    g = cfg["tg2"]
    if mode == "smoke":
        s = g["smoke"]
        return dict(mode="smoke", kappas=[float(s["kappa0"])], rungs=[int(x) for x in s["rungs"]],
                    max_steps=int(s["max_steps"]), size_cap=float(s["size_cap_bytes"]), march_nproc=int(s["march_nproc"]),
                    gen_nproc=int(s["gen_nproc"]), grid=int(grid))
    f = g["full"]
    return dict(mode="full", kappas=[float(x) for x in g["kappas_train"] + g["kappas_val"]],
                rungs=[int(x) for x in g["census_rungs"]], max_steps=None, size_cap=float(f["size_cap_bytes"]),
                march_nproc=int(f["march_nproc"]), gen_nproc=int(f["gen_nproc"]), grid=int(grid))


def labels_of(M):
    return [TP.label(M["grid"], k) for k in M["kappas"]]


def location_why(run, cfg):
    why = []
    if in_slurm() and not (under(run, cfg["tg2"]["scratch_root"]) and not under(cfg["tg2"]["scratch_root"], run)):
        why.append("RUN %s is not a new folder under %s" % (run, cfg["tg2"]["scratch_root"]))
    for root in cfg["tg2"]["refuse_run_under"]:
        if under(run, root) or under(root, run):
            why.append("RUN under / holding %s" % root)
    return why


def run_config_text(run, committed_path, grid, M=None):
    """the committed bytes with @RUN@ -> RUN; a laptop test grid builds the same text at its grid (and, with
    TG2_TEST_RUNGS, those rungs as the census ladder: bn_census.tables reads the config's ladder)"""
    if int(grid) != TP.N_GRID:
        c = TC.build_config(run.replace(os.sep, "/"), int(grid))
        rule = "laptop test grid %d: build_config(RUN, %d)" % (grid, grid)
        if M and (M.get("test_switches") or {}).get("TG2_TEST_RUNGS"):
            c["ladders"][TP.FLOW] = list(M["rungs"])
            rule += " + ladders = TG2_TEST_RUNGS %s" % M["rungs"]
        return TC.text(c), rule
    if M and M.get("test_switches"):
        raise SystemExit("tg2_job: test switches need a laptop test grid")
    return TC.run_text(run, open(committed_path, "rb").read()), "committed bytes, @RUN@ -> RUN"


def guard(a, cfg):
    import bn_lock_run as BL
    import lk_mg
    import lk_ctx as LC
    why = location_why(a.run, cfg)
    if os.path.exists(os.path.join(a.run, "done", "guard.json")):
        why.append("%s exists (a RUN is never reused)" % os.path.join(a.run, "done", "guard.json"))
    if not test_grid_ok(a.grid):
        why.append("grid %s (64 only; a test grid needs LK_CHAIN_TEST_GRIDS outside Slurm)" % a.grid)
    committed_ok = open(cfg["_path"], "rb").read() == TC.text(TC.build_config()).encode("utf-8")
    if not committed_ok:
        why.append("%s != tg2_config.build_config()" % cfg["_path"])
    okl, lrows = BA.lock_code_ok(cfg)
    if not okl:
        why.append("lock code sha differs: %s" % [r["file"] for r in lrows if not r["ok"]])
    x3 = sha(os.path.join(lk_mg.X3D, "x3_heatpc.py"))
    if x3 != lk_mg.X3_SHA:
        why.append("x3_heatpc sha %s" % x3)
    okc, whyc = BL.check_config(cfg)
    if not okc:
        why += whyc
    tgv_num = os.path.join(os.path.dirname(os.path.dirname(S5)), "experiments", "P3_physics_variety", "cases",
                           "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", "runs", "N64_t4.5", "setup",
                           "numerical_setup.json")
    num_same = json.load(open(tgv_num)) == json.load(open(LC.KH_NUM))
    if not num_same:
        why.append("the TGV and KH numerical setups differ (the chain reads the KH one)")
    rec = dict(why=why, run=a.run, mode=a.mode, grid=a.grid, config=cfg["_path"], config_sha256=cfg["_sha256"],
               committed_config_ok=committed_ok, lock_code_ok=okl, x3_sha=x3, twin_ok=okc, numerical_setup_same=num_same,
               labels=labels_of(a.M), rungs=a.M["rungs"], max_steps=a.M["max_steps"], tree=os.environ.get("TG2_TREE"))
    if why:
        return RC_REFUSED, rec
    txt, rule = run_config_text(a.run, cfg["_path"], a.grid, a.M)
    os.makedirs(W(a.run, R(a.run)["done"]), exist_ok=True)
    os.makedirs(W(a.run, R(a.run)["log"]), exist_ok=True)
    with open(W(a.run, R(a.run)["runcfg"]), "w", newline="\n", encoding="utf-8") as fh:
        fh.write(txt)
    rec.update(run_config=R(a.run)["runcfg"], run_config_sha256=sha(R(a.run)["runcfg"]), run_config_rule=rule)
    return 0, rec


def mark(run, name, rc, rec, t0):
    wjson(run, os.path.join(R(run)["done"], "%s.json" % name),
          dict(rec, ok=rc == 0, rc=rc, wall_s=time.time() - t0, utc=time.strftime("%FT%TZ", time.gmtime()),
               job=os.environ.get("SLURM_JOB_ID"), tree=os.environ.get("TG2_TREE")))


def run_cfg(run):
    return LJ.load_cfg(R(run)["runcfg"])


# ------------------------------------------------------------------------------------------------ build
def case_record(out, lab):
    p = LJ.P(out)
    su = LJ.rjson(os.path.join(p["cases"], lab, "setup.json"), {}) or {}
    rf = LJ.rjson(os.path.join(p["ref_out"], "json", LJ.CAMP, "reference", lab + ".json"), {}) or {}
    sc = rf.get("self_convergence") or {}
    st = su.get("stiffness_start") or {}
    return dict(case=lab, setup_complete=bool(su.get("complete")), t0=su.get("t0"), h_rk3=su.get("h_rk3"),
                W=su.get("window"), T_window=(su.get("window_rule") or {}).get("T_window"),
                lambda_max=su.get("lambda_max"), ratio_diff_over_ac=st.get("ratio_diff_over_ac"),
                spinup_steps=(su.get("spinup") or {}).get("n"), spinup_wall_s=(su.get("spinup") or {}).get("wall_s"),
                ref_complete=bool(rf.get("complete")), ref_t0=rf.get("t0"), ref_T=rf.get("T"),
                smooth_flux_d=(rf.get("smooth_flux") or {}).get("d_repr"), ref_self_convergence=sc.get("verdict"),
                ref_walls=dict(h4=rf.get("wall_h4_s"), h8=rf.get("wall_h8_s"), h2=rf.get("wall_h2_s")))


def build(a, cfg):
    LJ.clean_parent_env()
    LJ.set_caps(a)
    bc = LJ.build_caps(a, cfg)
    if not bc.get("ok"):
        return RC_CHILD, dict(why="no measured build cap: %s" % bc.get("why"), caps=bc)
    os.environ.update(CS_MF_SETUP=repr(bc["mf"]), CS_MF_REF=repr(bc["mf_prices"]))
    T = [t for t in LJ.build_tasks(a, a.out) if t.id.split(":")[0] in ("setup", "ref")]
    rc = LJ.pool(a.out, T, "tg2 build (setup -> ref) of %d case(s)" % len(labels_of(a.M)), bc["nproc"])
    cases = {lab: case_record(a.out, lab) for lab in labels_of(a.M)}
    idc = LKC.identity_check(R(a.run)["identity"])
    ok = rc == 0 and all(c["setup_complete"] and c["ref_complete"] for c in cases.values()) and idc["ok"]
    wcsv(a.run, os.path.join(R(a.run)["report"], "cases.csv"), list(cases.values()),
         list(next(iter(cases.values())).keys()))
    return (0 if ok else RC_CHILD), dict(pool_rc=rc, caps=bc, cases=cases, identity_ok=idc["ok"],
                                         identity_bad=idc.get("bad"), identity_tg2_bad=idc.get("tg2_bad"),
                                         identity_differ=idc.get("differ"), tasks=[t.id for t in T])


# ------------------------------------------------------------------------------------------------ march
def run_dir(run, lab, N, max_steps):
    return os.path.join(R(run)["runs"], LJ.ARM, lab, "N%04d" % int(N), "plain" + ("_smoke" if max_steps else ""))


def march_tasks(a, cfg):
    T = []
    for lab in labels_of(a.M):
        for N in a.M["rungs"]:
            tid = "march_%s_N%04d" % (lab, N)
            d = run_dir(a.run, lab, N, a.M["max_steps"])
            cmd = LJ.entry(os.path.join(BNV, "bn_lock_run.py"), "run", "--config", cfg["_path"], "--case", lab, "--N",
                           int(N), "--out-root", W(a.run, R(a.run)["runs"]),
                           *(["--max-steps", int(a.M["max_steps"])] if a.M["max_steps"] else []))
            env = dict(LJ.case_env(a.run, tid), BN_FINAL_MARK=W(a.run, os.path.join(R(a.run)["done"], tid + ".final")),
                       BN_KHK_FRESH_DIR=W(a.run, d))
            T.append(LJ._task(tid, cmd, env, "solver", (), float(N),
                              done=lambda d=d: os.path.isfile(os.path.join(d, "bn_lock.json")) and
                              os.path.isfile(os.path.join(d, "summary.json"))))
    return T


def march(a, cfg):
    LJ.clean_parent_env()
    os.environ["CS_MF_SOLVER"] = "%.3f" % float(cfg["tg2"]["mf"]["march"])
    T = march_tasks(a, cfg)
    rc = LJ.pool(a.out, T, "tg2 march: plain HERM lock6 (exit ON), %d runs" % len(T), a.M["march_nproc"])
    rows = []
    for lab in labels_of(a.M):
        for N in a.M["rungs"]:
            d = run_dir(a.run, lab, N, a.M["max_steps"])
            sm = LJ.rjson(os.path.join(d, "summary.json"), {}) or {}
            bl = LJ.rjson(os.path.join(d, "bn_lock.json"), {}) or {}
            bh = LJ.rjson(os.path.join(d, "bn_herm.json"), {}) or {}
            rows.append(dict(case=lab, N=N, dir=d, done=bool(sm and bl), lock_ok=bl.get("ok"), exit_installed=bl.get(
                "exit_installed"), flags_are_lock6=bl.get("flags_are_lock6"), nn1_used=bl.get("nn1_used"),
                status=sm.get("status"), rc=bh.get("rc"), wall_s=bh.get("wall_s"), n_scalar_rows=bh.get("n_scalar_rows")))
    wcsv(a.run, os.path.join(R(a.run)["report"], "march_runs.csv"), rows, list(rows[0].keys()) if rows else ["case"])
    bad = [r for r in rows if not r["done"] or not r["lock_ok"]]
    return (0 if rc == 0 and not bad else RC_CHILD), dict(pool_rc=rc, runs=len(rows), not_done_or_lock_bad=bad)


# ------------------------------------------------------------------------------------------------ census
def census(a, cfg):
    P = R(a.run)
    joined, missing = {}, []
    for lab in labels_of(a.M):
        for N in a.M["rungs"]:
            src = run_dir(a.run, lab, N, a.M["max_steps"])
            dst = W(a.run, os.path.join(P["joined"], lab, "N%04d" % N, "plain"))
            if not all(os.path.isfile(os.path.join(src, f)) for f in ("solves.csv", "steps.csv", "bn_scalars.csv")):
                missing.append("%s N %d" % (lab, N))
                continue
            joined["%s|%d" % (lab, N)] = BJ.join_one(src, dst)
    if not joined:
        return RC_CHILD, dict(why="no run to join", missing=missing)
    W(a.run, P["census"])
    BN.tables(argparse.Namespace(out=a.run, solver_root=P["joined"]), BA.table_cfg(cfg))
    rows = rcsv(P["census"])
    cnt = {}
    for r in rows:
        cnt["%s|%s|%s" % (r["case"], r["rung"], SB.class_v2(r, cfg, "index"))] = cnt.get(
            "%s|%s|%s" % (r["case"], r["rung"], SB.class_v2(r, cfg, "index")), 0) + 1
    return 0, dict(runs=len(joined), joined_rows=joined, missing=missing, steps=len(rows), class_v2_counts=cnt,
                   steps_csv_sha256=sha(P["census"]))


# ------------------------------------------------------------------------------------------------ select / size
def select(a, cfg):
    P = R(a.run)
    os.makedirs(W(a.run, P["sel"]), exist_ok=True)
    sel, ps, flags = SB.select(cfg, P["census"], P["sel"])
    return 0, dict(n_steps=len(sel), n_passes=len(ps), flags=flags, firsts=sum(p["pick"] == "first" for p in ps),
                   randoms=sum(p["pick"] == "random" for p in ps))


def elements(lab):
    return 5 * int(np.prod(PH.shape_of(LKC.case_of_label(lab)["N"])))


def size_bytes(steps, passes):
    per, tot = {}, 0
    for kind, rows in (("step", steps), ("record", passes)):
        for r in rows:
            E = elements(r["case"])
            b = (STEP_ARRAYS * E * 8 + STEP_NPZ_OVERHEAD) if kind == "step" else (SB.REC_ARRAYS * E * 8 + REC_NPZ_OVERHEAD)
            per[kind] = per.get(kind, 0) + b
            tot += b
    return tot, per


def size(a, cfg):
    P = R(a.run)
    passes = rcsv(os.path.join(P["sel"], "selected_passes_netoff.csv"))
    have = {(p["case"], p["rung"], p["n"]) for p in passes}
    steps = [s for s in rcsv(os.path.join(P["sel"], "selected_steps.csv")) if (s["case"], s["rung"], s["n"]) in have]
    tot, per = size_bytes(steps, passes)
    cap = float(a.M["size_cap"])
    rec = dict(steps_with_records=len(steps), records=len(passes), bytes=tot, gb=tot / 1e9, bytes_by_kind=per,
               cap_bytes=cap, ok=tot <= cap, data=P["data"], data_exists=os.path.exists(P["data"]),
               rule="steps x (9 E 8 + 3676) + records x (5 E 8 + 1232), E = 5 x N x N x 5 (3-D measured npz overheads)")
    if not rec["ok"] or rec["data_exists"]:
        rec["why"] = "above the cap: nothing written" if not rec["ok"] else "%s exists already" % P["data"]
        wjson(a.run, P["size"], rec)
        return (RC_SIZE if not rec["ok"] else RC_REFUSED), rec
    W(a.run, os.path.join(a.run, VB.BUDGET_FILE))
    rec["budget"] = VB.set_budget(a.run, free_gb=cap / 1e9, margin_gb=0.0)
    wjson(a.run, P["size"], rec)
    return 0, rec


# ------------------------------------------------------------------------------------------------ gen / index
def child_env(run, tid, mf):
    LJ.clean_parent_env()
    e = dict(os.environ)
    e.update(LJ.case_env(run, tid))
    e["LK_IDENTITY_DIR"] = W(run, R(run)["identity"])
    e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % float(mf),
             JAX_ENABLE_X64="1")
    return e


def gen_tasks(a, cfg):
    P = R(a.run)
    out = []
    for case, rung, _mx, _ns, _np in SB.tasks(P["sel"]):
        tid = "gen_%s_N%04d" % (case, rung)
        cmd = LJ.entry(os.path.join(V2, "v2_stageb.py"), "gen", "--config", cfg["_path"], "--sel", P["sel"], "--case",
                       case, "--rung", rung, "--data", W(a.run, P["data"]), "--out",
                       W(a.run, os.path.join(P["data"], "twin")), "--census", P["census"])
        out.append((tid, case, rung, cmd, child_env(a.run, tid, cfg["tg2"]["mf"]["gen"])))
    return out


def run_parallel(run, tasks, nproc):
    """[(tid, rc, wall_s)]: at most nproc children at a time, in the given order (no retries)"""
    os.makedirs(W(run, R(run)["log"]), exist_ok=True)
    todo, live, done = list(tasks), [], []
    while todo or live:
        while todo and len(live) < max(1, int(nproc)):
            t = todo.pop(0)
            fh = open(W(run, os.path.join(R(run)["log"], "%s.log" % t[0])), "ab")
            say("start %s" % t[0])
            live.append((t, subprocess.Popen(t[3], env=t[4], stdout=fh, stderr=subprocess.STDOUT), fh, time.time()))
        for x in list(live):
            rc = x[1].poll()
            if rc is not None:
                x[2].close()
                live.remove(x)
                done.append((x[0][0], rc, time.time() - x[3]))
                say("%s rc %d" % (x[0][0], rc))
        if live:
            time.sleep(2.0)
    return done


def gen(a, cfg):
    P = R(a.run)
    T = gen_tasks(a, cfg)
    res = {tid: (rc, w) for tid, rc, w in run_parallel(a.run, T, a.M["gen_nproc"])}
    out = []
    for tid, case, rung, _c, _e in T:
        sp = os.path.join(P["data"], "gen_stat", "%s_N%04d.json" % (case, rung))
        st = LJ.rjson(sp, {}) or {}
        out.append(dict(task=tid, case=case, rung=rung, rc=res[tid][0], wall_s=res[tid][1], stat_ok=bool(VJ.stat_ok(sp)),
                        identity_bad=st.get("identity_bad"), n_records=st.get("n_records"),
                        want_steps=st.get("want_steps"), got_steps=st.get("got_steps"),
                        target_fail=len(st.get("target_fail") or []), wall_twin_s=st.get("wall_twin_s"),
                        peak_bytes=st.get("peak_bytes"), budget_stop=st.get("budget_stop"), raised=st.get("raised"),
                        why=st.get("why")))
    wcsv(a.run, os.path.join(P["report"], "gen_tasks.csv"), out, list(out[0].keys()) if out else ["task"])
    ok = bool(out) and all(t["stat_ok"] and t["rc"] == 0 for t in out)
    return (0 if ok else RC_CHILD), dict(tasks=out)


def index(a, cfg):
    P = R(a.run)
    T = [("index", "", 0, [PY, "-B", os.path.join(V2, "v2_stageb.py"), "index", "--config", cfg["_path"], "--sel",
                           P["sel"], "--data", W(a.run, P["data"])], dict(os.environ, JAX_PLATFORMS="cpu"))]
    rc = run_parallel(a.run, T, 1)[0][1]
    chk = LJ.rjson(os.path.join(P["data"], "checks_stageB.json"), {}) or {}
    rec = dict(rc_index=rc, n_records=chk.get("n_records"), stageB_ok=chk.get("ok"), C8_ok=chk.get("C8_ok"),
               C8_cells_off=len(chk.get("C8_cells_off") or []), C9_excluded_present=chk.get("C9_excluded_present"),
               C10=chk.get("C10"), C6_max_residual_over_nu=chk.get("C6_max_residual_over_nu"),
               C8_note="index's quota of a SELECT case uses selection.case (one label, '' here): its C8 rows for the two "
                       "SELECT cases read the tail quota -- reports/realised_per_cell.csv has the right quotas")
    return (0 if rc == 0 and chk.get("ok") else (RC_GATE if rc == 6 else RC_CHILD)), rec


# ------------------------------------------------------------------------------------------------ records
def wshape(w, a):
    w = np.asarray(w, np.float64)
    if w.ndim == 1 and w.size == a.shape[0]:
        w = w.reshape((-1,) + (1,) * (a.ndim - 1))
    return w


def ne_solver(e, w):
    """|e|_S by the solver's formula (v2_unroll.wnorm: sqrt(sum (w a)^2)), in numpy"""
    ww = wshape(w, e)
    return float(np.sqrt(max(float(np.sum((ww * ww) * e * e)), 0.0)))


def part_of(step):
    if step["split"] == "FIT":
        return "FIT"
    return "SELECT_case" if str(step.get("select_case")) == "1" else "SELECT_tail"


def records(a, cfg):
    P = R(a.run)
    ip = os.path.join(P["data"], "record_index.csv")
    rows = rcsv(ip)
    cols = list(SB.INDEX_COLS)
    shutil.copyfile(ip, W(a.run, os.path.join(P["data"], "record_index_v2stageb.csv")))
    picks = {(p["case"], p["rung"], p["n"], p["k"]): p for p in rcsv(os.path.join(P["sel"], "selected_passes_netoff.csv"))}
    steps = {(s["case"], s["rung"], s["n"]): s for s in rcsv(os.path.join(P["sel"], "selected_steps.csv"))}
    bad = []
    for r in rows:
        s = np.load(os.path.join(P["data"], r["step_file"]))
        z = np.load(os.path.join(P["data"], r["rec_file"]))
        e = np.asarray(s["ustar"], np.float64) - np.asarray(z["u"], np.float64) - np.asarray(z["d_tight"], np.float64)
        ne = ne_solver(e, s["w"])
        nu = float(s["nu"])
        res = C.fnum(r["ustar_residual_over_nu"]) * nu
        pk = picks.get((r["case"], str(r["rung"]), str(r["n"]), str(r["k"])))
        st = steps.get((r["case"], str(r["rung"]), str(r["n"])))
        if pk is None or st is None:
            bad.append(r["rid"])
        r.update(d=2, attempt=("rejected" if r["twin_class"] in SB.REJECT_CLASSES else "accepted"),
                 pick=(pk or {}).get("pick", ""), part=part_of(st) if st else "", n_f=int(cfg["tg2"]["n_f"]),
                 label_res_over_e=(res / ne if ne > 0 else math.nan), ne=ne,
                 rec_sha256=sha(os.path.join(P["data"], r["rec_file"])))
    wcsv(a.run, ip, rows, cols + list(APPEND_COLS))
    man = []
    for f in sorted(glob.glob(os.path.join(P["data"], "**", "*"), recursive=True)):
        if os.path.isfile(f) and os.path.basename(f) != "MANIFEST.csv":
            man.append(dict(path=os.path.relpath(f, P["data"]).replace(os.sep, "/"), bytes=os.path.getsize(f),
                            sha256=sha(f)))
    wcsv(a.run, os.path.join(P["data"], "MANIFEST.csv"), man, ("path", "bytes", "sha256"))
    return (0 if not bad else RC_GATE), dict(records=len(rows), appended=list(APPEND_COLS), manifest_files=len(man),
                                             no_pick_or_step=bad)


# ------------------------------------------------------------------------------------------------ gates
def nonfinite(z, tag):
    return ["%s:%s" % (tag, k) for k in z.files if k not in FINITE_EXEMPT
            and not np.all(np.isfinite(np.asarray(z[k], np.float64)))]


def z_rows(name, key, a):
    """per field: max_z |a(., ., z) - a(., ., z0)|_inf / |a|_inf ('zero field' when |a| = 0); rho w == 0 bitwise"""
    rz = bool(np.all(a[3] == 0))
    out = []
    for f in range(a.shape[0]):
        top = float(np.max(np.abs(a[f])))
        v = "zero field" if top == 0 else float(np.max(np.abs(a[f] - a[f][:, :, :1]))) / top
        out.append(dict(file=name, array=key, field=f, value=v, rhow_bitwise_zero=rz))
    return out


STATE_ARRAYS = ("S_u", "S_um", "S_uq", "u0", "ustar", "u")   # states; the rest (S_f*, S_Jf, d_*, D_prev) are updates


def rhow_rel(a):
    """max |a_3| / max(|a_1|, |a_2|): the z momentum against the in-plane momenta of the same array (0 when both 0)"""
    top = float(max(np.max(np.abs(a[1])), np.max(np.abs(a[2]))))
    m = float(np.max(np.abs(a[3])))
    return 0.0 if m == 0 else (m / top if top > 0 else math.inf)


def slab_arrays(z):
    """the stored (5, N, N, 5) field arrays (the stop-norm weights w, shape (5, 1, 1, 1), are not fields)"""
    out = []
    for k in z.files:
        a = np.asarray(z[k])
        if a.ndim == 4 and a.shape[0] == 5 and min(a.shape[1:]) > 1:
            out.append((k, a))
    return out


def gate_one(r, s, z, cen_ok, gcfg, data):
    o = dict(rid=r["rid"], case=r["case"], N=r["rung"], n=r["n"], k=r["k"], why=[], **{"class": r["twin_class"]})
    got, ref = C.fnum(r["d_over_floor"]), C.fnum(r["census_d_over_floor"])
    rel = abs(got - ref) / max(abs(ref), 1e-300)
    o.update(d_over_floor=got, census_d_over_floor=ref, identity_rel=rel,
             identity_ok=bool(rel <= float(gcfg["identity_tol"]) and cen_ok))
    if not cen_ok:
        o["why"].append("gen_stat identity_bad not empty")
    w = np.asarray(s["w"], np.float64)
    e = np.asarray(s["ustar"], np.float64) - np.asarray(z["u"], np.float64) - np.asarray(z["d_tight"], np.float64)
    ne_a, ne_i = C.nrm(e, w), C.fnum(r["ne"])
    o.update(ne_index=ne_i, ne_arrays=ne_a, ne_rel=abs(ne_a / ne_i - 1.0) if ne_i else math.inf)
    o["ne_ok"] = bool(o["ne_rel"] <= float(gcfg["ne_tol"]))
    bad = nonfinite(s, "step") + nonfinite(z, "rec")
    o.update(nonfinite=";".join(bad), finite=not bad)
    zr = []
    for tag, f, zz in (("step", r["step_file"], s), ("rec", r["rec_file"], z)):
        for k, arr in slab_arrays(zz):
            zr += z_rows(f, k, arr)
    vals = [x["value"] for x in zr if x["value"] != "zero field" and x["field"] != 3]   # field 3 = rho w: rhow_* below
    o["z_max"] = max(vals) if vals else 0.0
    o["z_ok"] = bool(o["z_max"] <= float(gcfg["z_uniform_tol"]))
    nz = sorted({"%s:%s" % (x["file"], x["array"]) for x in zr if not x["rhow_bitwise_zero"]})
    st = [rhow_rel(arr) for zz in (s, z) for k, arr in slab_arrays(zz) if k in STATE_ARRAYS]
    up = [rhow_rel(arr) for zz in (s, z) for k, arr in slab_arrays(zz) if k not in STATE_ARRAYS]
    o.update(rhow_nonzero_arrays=";".join(nz), rhow_bitwise_all=not nz, rhow_rel_state=max(st) if st else 0.0,
             rhow_rel_update=max(up) if up else 0.0)
    o["rhow_rel_max"] = max(o["rhow_rel_state"], o["rhow_rel_update"])
    o["rhow_ok"] = bool(o["rhow_rel_max"] <= float(gcfg["rhow_tol"]))
    hard = o["identity_ok"] and o["ne_ok"] and o["finite"]
    o["ok"] = bool(hard and (o["z_ok"] and o["rhow_ok"] or not gcfg.get("z_rhow_gate", True)))
    o["why"] = "; ".join(o["why"])
    return o, zr


def gates(a, cfg):
    P = R(a.run)
    gcfg = cfg["tg2"]["gates"]
    idx = rcsv(os.path.join(P["data"], "record_index.csv"))
    stat_bad = {}
    for f in sorted(glob.glob(os.path.join(P["data"], "gen_stat", "*.json"))):
        st = LJ.rjson(f, {}) or {}
        stat_bad[(st.get("case"), str(st.get("rung")))] = st.get("identity_bad", "no identity_bad key")
    rows, zall, seen = [], [], set()
    for r in idx:
        s = np.load(os.path.join(P["data"], r["step_file"]))
        z = np.load(os.path.join(P["data"], r["rec_file"]))
        o, zr = gate_one(r, s, z, not stat_bad.get((r["case"], str(r["rung"])), "no gen_stat"), gcfg, P["data"])
        rows.append(o)
        zall += [x for x in zr if (x["file"], x["array"], x["field"]) not in seen]
        seen |= {(x["file"], x["array"], x["field"]) for x in zr}
    wcsv(a.run, os.path.join(P["report"], "gates.csv"), rows, GATE_COLS)
    wcsv(a.run, os.path.join(P["report"], "z_uniformity.csv"), zall, Z_COLS)
    rec = dict(ok=bool(rows) and all(o["ok"] for o in rows), records=len(rows),
               z_rhow_gated=bool(gcfg.get("z_rhow_gate", True)),
               identity_failed=[o["rid"] for o in rows if not o["identity_ok"]],
               ne_failed=[o["rid"] for o in rows if not o["ne_ok"]],
               nonfinite=[o["rid"] for o in rows if not o["finite"]],
               z_failed=[o["rid"] for o in rows if not o["z_ok"]], rhow_failed=[o["rid"] for o in rows if not o["rhow_ok"]],
               z_max_all=max([o["z_max"] for o in rows] or [None]),
               rhow_rel_max_all=max([o["rhow_rel_max"] for o in rows] or [None]),
               rhow_rel_state_max=max([o["rhow_rel_state"] for o in rows] or [None]),
               rhow_rel_update_max=max([o["rhow_rel_update"] for o in rows] or [None]),
               rhow_bitwise_zero_records=sum(bool(o["rhow_bitwise_all"]) for o in rows), gates=gcfg,
               gen_stat_identity_bad={"%s|%s" % k: v for k, v in stat_bad.items()})
    wjson(a.run, os.path.join(P["report"], "gates.json"), rec)
    return (0 if rec["ok"] else RC_GATE), rec


# ------------------------------------------------------------------------------------------------ reports
def quantiles(v):
    v = sorted(x for x in v if x == x)
    if not v:
        return dict(n=0)
    q = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]          # noqa: E731
    return dict(n=len(v), min=v[0], p10=q(0.1), p50=q(0.5), p90=q(0.9), max=v[-1])


def realised(a, cfg):
    P = R(a.run)
    dc = json.load(open(os.path.join(P["sel"], "cfg_v2_stageb.json")))
    steps = rcsv(os.path.join(P["sel"], "selected_steps.csv"))
    passes = rcsv(os.path.join(P["sel"], "selected_passes_netoff.csv"))
    ip = os.path.join(P["data"], "record_index.csv")
    idx = rcsv(ip) if os.path.isfile(ip) else []
    flags = (LJ.rjson(os.path.join(P["sel"], "select_summary.json"), {}) or {}).get("flags") or []
    cells = {}
    for s in steps:
        key = (s["case"], part_of(s), s["class"])
        c = cells.setdefault(key, dict(case=key[0], part=key[1], **{"class": key[2]}, quota=int(s["quota"]),
                                        steps_drawn=0, records_selected=0, first=0, random=0, records_written=0))
        c["steps_drawn"] += 1
    sk = {(s["case"], s["rung"], s["n"]): s for s in steps}
    for p in passes:
        s = sk[(p["case"], p["rung"], p["n"])]
        c = cells[(s["case"], part_of(s), s["class"])]
        c["records_selected"] += 1
        c[p["pick"]] += 1
    for r in idx:
        s = sk.get((r["case"], r["rung"], r["n"]))
        if s:
            cells[(s["case"], part_of(s), s["class"])]["records_written"] += 1
    rate = int(dc["stage_c"]["netoff_max_per_step"])
    need_min = int(dc["stage_b"]["min_distinct_steps_per_cell"])
    for (case, part, cls), c in cells.items():
        need = -(-c["quota"] // rate)
        c["steps_need"] = max(need, need_min) if part == "FIT" else need
        f = [x for x in flags if x["case"] == case and x["cls"] == cls and
             x["split"] == ("FIT" if part == "FIT" else "SELECT")]
        c["steps_available"] = f[0]["available"] if f else ""
        c["short"] = bool(c["records_written"] < c["quota"] or c["steps_drawn"] < c["steps_need"])
    out = sorted(cells.values(), key=lambda x: (x["case"], x["part"], x["class"]))
    wcsv(a.run, os.path.join(P["report"], "realised_per_cell.csv"), out,
         ("case", "part", "class", "quota", "steps_need", "steps_available", "steps_drawn", "records_selected", "first",
          "random", "records_written", "short"))
    return dict(cells=len(out), short=[(c["case"], c["part"], c["class"]) for c in out if c["short"]])


def reports(a, cfg):
    P = R(a.run)
    rec = {}
    for name, fn in (("realised", lambda: realised(a, cfg)), ("label_residual", lambda: label_residual(a)),
                     ("by_case", lambda: by_case(a))):
        try:
            rec[name] = fn()
        except (Exception, SystemExit) as ex:            # noqa: BLE001  a report never stops the job
            rec[name] = dict(failed="%s: %s" % (type(ex).__name__, str(ex)[:300]))
    wjson(a.run, os.path.join(P["report"], "reports.json"), rec)
    return 0, rec


def label_residual(a):
    P = R(a.run)
    idx = rcsv(os.path.join(P["data"], "record_index.csv"))
    out = []
    for case in sorted({r["case"] for r in idx}):
        v = [C.fnum(r["label_res_over_e"]) for r in idx if r["case"] == case]
        out.append(dict(case=case, **quantiles(v)))
    wcsv(a.run, os.path.join(P["report"], "label_residual_by_case.csv"), out,
         ("case", "n", "min", "p10", "p50", "p90", "max"))
    return out


def by_case(a):
    P = R(a.run)
    idx = rcsv(os.path.join(P["data"], "record_index.csv"))
    out = []
    for case in sorted({r["case"] for r in idx}):
        rs = [r for r in idx if r["case"] == case]
        sf = {r["step_file"] for r in rs}
        b = sum(os.path.getsize(os.path.join(P["data"], f)) for f in sf) + sum(
            os.path.getsize(os.path.join(P["data"], r["rec_file"])) for r in rs)
        out.append(dict(case=case, records=len(rs), steps=len(sf), bytes=b,
                        first=sum(r["pick"] == "first" for r in rs), random=sum(r["pick"] == "random" for r in rs),
                        fit=sum(int(r["n"]) % 5 != 0 for r in rs), v=sum(int(r["n"]) % 5 == 0 for r in rs)))
    wcsv(a.run, os.path.join(P["report"], "records_by_case.csv"), out,
         ("case", "records", "steps", "bytes", "first", "random", "fit", "v"))
    return out


# ------------------------------------------------------------------------------------------------ main
FN = dict(build=build, march=march, census=census, select=select, size=size, gen=gen, index=index, records=records,
          gates=gates, reports=reports)


def one(name, a):
    t0 = time.time()
    os.makedirs(W(a.run, R(a.run)["log"]), exist_ok=True)
    try:
        cfg = run_cfg(a.run)
        rc, rec = FN[name](a, cfg)
    except (Exception, SystemExit) as ex:                # noqa: BLE001  the done file is always written
        import traceback
        rc, rec = RC_CHILD, dict(raised="%s: %s" % (type(ex).__name__, str(ex)[:500]),
                                 traceback=traceback.format_exc()[-3000:])
    mark(a.run, name, rc, rec, t0)
    say("%s rc %d%s" % (name, rc, (" (%s)" % rec.get("why")) if rc and rec.get("why") else ""))
    return rc


def run_all(a, cfg):
    t0 = time.time()
    rc, rec = guard(a, cfg)
    if rc:
        say("guard REFUSED: %s" % rec["why"])
        return rc
    mark(a.run, "guard", 0, rec, t0)
    rcs, stop = {"guard": 0}, False
    for name in STEPS[1:]:
        if stop and not (name in ALWAYS and "select" in rcs and rcs["select"] == 0 and os.path.isfile(
                os.path.join(R(a.run)["data"], "record_index.csv"))):
            continue
        rcs[name] = one(name, a)
        if rcs[name] and name not in SOFT and name not in ALWAYS:
            stop = True
    final = next((v for v in rcs.values() if v), 0)
    with open(W(a.run, os.path.join(R(a.run)["done"], "rc.txt")), "w") as fh:
        fh.write("%d\n%s\n" % (final, json.dumps(rcs)))
    say("all: rc %d %s" % (final, rcs))
    return final


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=STEPS + ("all",))
    ap.add_argument("--run", required=True)
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--config", default=TC.CONFIG)
    ap.add_argument("--grid", type=int, default=TP.N_GRID)
    ap.add_argument("--kappas", default="", help="full mode only: comma list, a subset of the mode's kappa0 (the order's "
                    "split into a train job and a validation job, Sanaa 3 Dec ~19:50); empty = all")
    a = ap.parse_args(argv)
    a.run = os.path.abspath(a.run)
    a.out = a.run
    return a


def main(argv=None):
    a = parse(argv)
    cfg = LJ.load_cfg(a.config)
    a.M = select_kappas(mode_of(cfg, a.mode, a.grid), a.kappas)
    MODE["kappas"] = list(a.M["kappas"])
    if a.cmd == "all":
        return run_all(a, cfg)
    if a.cmd == "guard":
        rc, rec = guard(a, cfg)
        print(json.dumps(rec, indent=1, default=str))
        if rc == 0:
            mark(a.run, "guard", 0, rec, time.time())
        return rc
    if not os.path.isfile(R(a.run)["runcfg"]):
        say("REFUSED: no %s (run guard first)" % R(a.run)["runcfg"])
        return RC_REFUSED
    return one(a.cmd, a)


if __name__ == "__main__":
    sys.exit(main())
