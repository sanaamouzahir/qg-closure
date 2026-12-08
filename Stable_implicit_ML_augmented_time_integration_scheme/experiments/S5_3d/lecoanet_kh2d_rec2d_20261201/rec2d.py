"""rec2d.py -- the 2-D record path (TO_LANE_2D_008 section 3, rows b / d / e / f / g / h): stage-B records and Test 2's
memmaps of the stored Lecoanet slab runs (sweep_256_1), as a SMOKE of at most 12 steps.  ADDITIVE: new files only; every
step is an existing entry, unchanged.  numpy only in this process (no jax); every GPU step is a CHILD launched through
`lk_chain.py entry` (lk_job.entry) with the 2-D environment lk_job.case_env(SWEEP, task), ONE key changed:
LK_IDENTITY_DIR = RUN/identity (lk_job.case_env points it at SWEEP/identity: a write into the stored folder).
The stored sweep folder is READ ONLY; every path this driver writes, or hands to a child as an output, goes through W()
(refused unless under RUN).
  guard    refuse (rc 2) a RUN under SWEEP / the night folder / v2_trainer / on /orcd/pool, or a RUN/done that exists
  census   (CPU) COPY solves / steps / bn_scalars.csv of the 15 stored runs SWEEP/runs/herm_lock6/<case>/N<NNNN>/plain
           into RUN/census_src (sha256 of every source before and after the copy: equal or STOP), bn_census_join.join_one
           -> RUN/census_joined, bn_census.tables (bn_aprime.table_cfg) -> RUN/census/steps.csv
  select   (CPU) class_v2 = v2_stageb.class_v2(row, cfg, 'index'); candidates by bn_select.netoff_passes (pick 'first':
           the first gate-open pass with |d_k| >= 2 floors) on the pool n >= 5; the smoke rule of the config (one case;
           per (rung, class) the 3 smallest n) -> RUN/sel (cfg_v2_stageb.json, selected_steps.csv,
           selected_passes_netoff.csv, picks.json, eligible.csv).  Picks != the config's expected picks -> rc 5
  size     (CPU, before any array) the bytes of the step files + record files + memmaps; above the cap: rc 7, no data
           folder; else v2_budget.set_budget(RUN, cap, 0) so that gen's own byte guard holds RUN/data* to the cap too
  gen      (GPU children, one per (case, rung), in PARALLEL on the card) v2_stageb.py gen -> RUN/data_rec2d
  index    (CPU child) v2_stageb.py index -> record_index.csv, checks_stageB.json (C8 cells off: reported; C9 / C10 stop)
  prep     j4_prep8.py --which first (the plan WITHOUT t2_prep.plan's Test-1 join), then the child t2_prep.py case
  gates    (CPU; row f) 1 gen's identity (|d_k| / floor vs the census, 1e-5) per record; 2 |e|_S from the stored arrays
           (e = u* - u_k - d_tight_k, t2_core.nrm, the step file's w) and from the memmap row (t sd) == the prep csv's ne
           to 1e-8; 3 every array finite.  RUN/report/gates.csv + gates.json; a failed gate: rc 6
  reports  (CPU; row g; never a stop) 1 uniformity in z of every stored array, per field, and whether rho w is 0 bitwise
           (z_uniformity.csv + z_uniformity_summary.csv); 2 r of J4a's A-L1.npz at the fire per record (afg.Corrector ->
           j4_cf.apply_direct; sha256 checked first) -> r_AL1.csv
  readonly `find SWEEP -newer RUN/start_marker` (120 s, first 20 lines) -> RUN/report/sweep_untouched.json; a listed
           file (or no answer) = a failed check, rc 6
  all      the steps in this order; RUN/done/<step>.json per step, RUN/done/rc.txt at the end.  A failed step stops the
           steps after it, except reports and readonly, which always run
    python -B rec2d.py <cmd> --run RUN [--sweep SWEEP] [--config CFG] [--al1 PATH]
Exit: 0 ok; 2 refused / an input missing; 4 a child failed; 5 the picks differ; 6 a gate or check failed; 7 size."""
import argparse
import glob
import hashlib
import json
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
J4 = os.path.join(S5, "hermes_j4_20261130")
T2 = os.path.join(S5, "test2_net_first_gate_20261125")
AFG = os.path.join(S5, "hermes_afg_20261201")
for _d in (T2, V2, BNV, LK, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import rec2d_config as RC  # noqa: E402
import lk_job as LJ  # noqa: E402  (no jax)
import lk_chain as LKC  # noqa: E402
import lk_phys as PH  # noqa: E402
import bn_aprime as BA  # noqa: E402
import bn_census as BN  # noqa: E402
import bn_census_join as BJ  # noqa: E402
import bn_select as BS  # noqa: E402
import v2_budget as VB  # noqa: E402
import v2_job as VJ  # noqa: E402
import v2_stageb as SB  # noqa: E402  (numpy only at import)
import t2_core as C  # noqa: E402

PY = sys.executable
RC_REFUSED, RC_CHILD, RC_PICKS, RC_GATE, RC_SIZE = 2, 4, 5, 6, 7
STEP_ARRAYS = 9                        # S_u, S_um, S_uq, S_f, S_fm, S_fq, S_Jf, u0, ustar (v2_stageb gen's step file)
STEP_NPZ_OVERHEAD = 3676               # 3-D measured: 94,375,516 B at 64^3 = 9 arrays + this
REC_NPZ_OVERHEAD = 1232                # 3-D measured: 52,430,032 B at 64^3 = 5 arrays + this
MEMMAP_BYTES_PER_CELL = 19 * 4 + 5 * 8  # x19 float32 + t float64 (j4_prep8 / t2_prep.plan)
ID_TOL = 1e-5                          # v2_stageb gen's identity (the census keeps 6 digits)
NE_TOL = 1e-8                          # row f 2 (= j4_cf.NE_TOL)
FINITE_EXEMPT = ("e_ref",)             # the step file's scalar e_ref: NaN = "no reference" (v2_stageb gen), not a defect
XLA = dict(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.4", JAX_ENABLE_X64="1")
FIND_TIMEOUT_S, FIND_LINES = 600, 20       # review: 600 s (sweep_256_1 holds many run folders)
STEPS = ("guard", "census", "select", "size", "gen", "index", "prep", "gates", "reports", "readonly")
GATE_COLS = ("rid", "case", "N", "n", "k", "d_over_floor", "census_d_over_floor", "identity_rel", "identity_ok", "ne_csv",
             "ne_arrays", "ne_arrays_rel", "ne_memmap", "ne_memmap_rel", "ne_ok", "nonfinite", "finite", "ok", "why")
Z_COLS = ("file", "array", "field", "value", "rhow_bitwise_zero")
R_COLS = ("rid", "case", "N", "n", "k", "q_k", "band", "class", "r_AL1", "nd", "ne", "qhat")


def say(m):
    print("[rec2d %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


# ------------------------------------------------------------------------------------------------ paths / guard
def under(p, root):
    a, b = (os.path.normcase(os.path.realpath(x)) for x in (p, root))
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)


def W(run, p):
    """the ONE write helper: p, if it lies under RUN; else refused"""
    if not under(p, run) or under(run, p):
        raise RuntimeError("rec2d: %s is not under RUN %s: never written" % (p, run))
    return p


def R(run):
    j = lambda *x: os.path.join(run, *x)                                 # noqa: E731
    return dict(done=j("done"), log=j("log"), marker=j("start_marker"), src=j("census_src"), joined=j("census_joined"),
                census=j("census", "steps.csv"), sel=j("sel"), data=j("data_rec2d"), prep=j("prep"), report=j("report"),
                identity=j("identity"), size=j("size_report.json"))


def wjson(run, p, o):
    LJ.wjson(W(run, p), o)


def wcsv(run, p, rows, cols):
    LJ.wcsv(W(run, p), rows, cols)


def refused_why(run, sweep, cfg):
    """[] or the reasons RUN may not be used (the location rule; applied by every command)"""
    why = []
    if sweep != cfg["rec2d"]["sweep_root"]:
        why.append("--sweep %s != the config's sweep root %s (the case roots of the config)" % (
            sweep, cfg["rec2d"]["sweep_root"]))
    for root in [sweep] + list(cfg["rec2d"]["refuse_run_under"]):
        if under(run, root):
            why.append("RUN under %s" % root)
        elif under(root, run):
            why.append("RUN holds %s" % root)
    return sorted(set(why))


def guard(a, cfg):
    why = refused_why(a.run, a.sweep, cfg)
    if os.path.exists(os.path.join(a.run, "done")):
        why.append("%s exists (never overwritten)" % os.path.join(a.run, "done"))
    return (RC_REFUSED if why else 0), dict(why=why, run=a.run, sweep=a.sweep, config=cfg["_path"],
                                            config_sha256=cfg["_sha256"], al1=a.al1)


def mark(run, name, rc, rec, t0):
    wjson(run, os.path.join(R(run)["done"], "%s.json" % name),
          dict(rec, ok=rc == 0, rc=rc, wall_s=time.time() - t0, utc=time.strftime("%FT%TZ", time.gmtime()),
               job=os.environ.get("SLURM_JOB_ID"), tree=os.environ.get("REC2D_TREE")))


# ------------------------------------------------------------------------------------------------ census
def census_runs(cfg):
    return [(lab, n) for lab, flow, _k, _s, _b in BN.cases_of(cfg) for n in BN.rungs_of(cfg, flow)]


def census(run, cfg, src_root):
    """copies -> join -> tables; (rc, rec).  src_root = SWEEP/runs/<arm> (read only)"""
    P = R(run)
    rows, bad = [], []
    for lab, n in census_runs(cfg):
        rel = os.path.join(lab, "N%04d" % n, "plain")
        s, d, j = os.path.join(src_root, rel), W(run, os.path.join(P["src"], rel)), W(run, os.path.join(P["joined"], rel))
        os.makedirs(d, exist_ok=True)
        for f in cfg["rec2d"]["census_files"]:
            sp = os.path.join(s, f)
            if not os.path.isfile(sp):
                return RC_REFUSED, dict(why="%s missing" % sp)
            h0 = LJ.sha(sp)
            shutil.copyfile(sp, W(run, os.path.join(d, f)))
            h1, hc = LJ.sha(sp), LJ.sha(os.path.join(d, f))
            rows.append(dict(case=lab, rung=n, file=f, sha256_before=h0, sha256_after=h1, sha256_copy=hc,
                             bytes=os.path.getsize(sp)))
            if not h0 == h1 == hc:
                bad.append(sp)
        if bad:
            return RC_GATE, dict(why="source sha before / after / copy differ", bad=bad, files=rows)
    joined = {}
    for lab, n in census_runs(cfg):
        rel = os.path.join(lab, "N%04d" % n, "plain")
        joined["%s|%d" % (lab, n)] = BJ.join_one(os.path.join(P["src"], rel), os.path.join(P["joined"], rel))
    W(run, P["census"])
    BN.tables(argparse.Namespace(out=run, solver_root=P["joined"]), BA.table_cfg(cfg))
    return 0, dict(runs=len(joined), joined_rows=joined, files=rows, steps_csv=P["census"],
                   steps_csv_sha256=LJ.sha(P["census"]))


# ------------------------------------------------------------------------------------------------ select
def _sel_row(r, cls, seed, order, quota):
    return dict(case=r["case"], flow=r["flow"], kappa0=r["kappa0"], rung=r["rung"], n=r["n"], **{"class": cls},
                third=r["third"], t_mid=r["t_mid"], split="FIT", seed=BS.sub_seed(seed, r["case"], "FIT", cls),
                draw_order=order, quota=quota, select_case=0)


def candidates(cfg, rows):
    """(dc, firsts): the derived stage-B config and, for every pool step (n >= drop, class_v2 eligible), its first
    candidate pass as bn_select.netoff_passes gives it (pick 'first'); class_v2 is written into the rows"""
    dc = SB.derived_config(cfg)
    drop, seed = int(cfg["stage_b"]["drop_first_steps"]), int(cfg["stage_b"]["seed"])
    for r in rows:
        r["class_v2"] = SB.class_v2(r, cfg, "index")
    pool = [r for r in rows if int(r["n"]) >= drop and r["class_v2"] in dc["classes"]["eligible"]]
    sel = [_sel_row(r, r["class_v2"], seed, i, len(pool)) for i, r in enumerate(pool)]
    return dc, [p for p in BS.netoff_passes(dc, sel, rows) if p["pick"] == "first"]


def eligible_counts(firsts):
    cnt = {}
    for p in firsts:
        key = (p["case"], int(p["rung"]), p["class"])
        cnt[key] = cnt.get(key, 0) + 1
    return cnt


def smoke_picks(cfg, rows):
    """(dc, steps, passes, firsts) by the config's smoke rule: per (rung, class) the per_cell smallest n with a candidate"""
    sm = cfg["rec2d"]["smoke"]
    dc, firsts = candidates(cfg, rows)
    by = {(r["case"], int(r["rung"]), int(r["n"])): r for r in rows}
    seed, steps = int(cfg["stage_b"]["seed"]), []
    for rung, cls in sm["cells"]:
        ns = sorted(int(p["n"]) for p in firsts if p["case"] == sm["case"] and int(p["rung"]) == int(rung)
                    and p["class"] == cls)[:int(sm["per_cell"])]
        for n in ns:
            steps.append(_sel_row(by[(sm["case"], int(rung), n)], cls, seed, len(steps),
                                  BS.cell_quota(dc, "FIT", False, cls)))
    passes = [p for p in BS.netoff_passes(dc, steps, rows) if p["pick"] == sm["pick"]]
    return dc, steps, passes, firsts


def picks_of(passes):
    out = {}
    for p in passes:
        out.setdefault("%d|%s" % (int(p["rung"]), p["class"]), []).append(int(p["n"]))
    return {k: sorted(v) for k, v in out.items()}


def select(run, cfg):
    P = R(run)
    sm = cfg["rec2d"]["smoke"]
    dc, steps, passes, firsts = smoke_picks(cfg, SB.read_csv(P["census"]))
    got = picks_of(passes)
    want = {"%d|%s" % (int(r), c): sorted(int(x) for x in ns) for r, c, ns in sm["expected"]}
    ks = sorted({int(p["k"]) for p in passes})
    rec = dict(n_steps=len(steps), n_records=len(passes), picks=got, expected=want, ks=ks,
               passes=[{k: p[k] for k in ("case", "rung", "n", "class", "k", "d_over_floor", "q_phi")} for p in passes],
               eligible={"%s|%d|%s" % k: v for k, v in sorted(eligible_counts(firsts).items())})
    if len(steps) > int(sm["max_steps"]) or len(passes) != len(steps):
        return RC_REFUSED, dict(rec, why="%d steps / %d records: more than %s steps, or not one record per step" % (
            len(steps), len(passes), sm["max_steps"]))
    os.makedirs(W(run, P["sel"]), exist_ok=True)
    with open(W(run, os.path.join(P["sel"], "cfg_v2_stageb.json")), "w") as fh:        # as v2_stageb.select writes it
        json.dump(dc, fh, indent=1)
    BS.write_csv(W(run, os.path.join(P["sel"], "selected_steps.csv")), steps, BS.SEL_COLS)
    BS.write_csv(W(run, os.path.join(P["sel"], "selected_passes_netoff.csv")), passes, BS.PASS_COLS)
    wcsv(run, os.path.join(P["sel"], "eligible.csv"),
         [dict(case=k[0], rung=k[1], **{"class": k[2]}, eligible_with_first_candidate=v)
          for k, v in sorted(eligible_counts(firsts).items())], ("case", "rung", "class", "eligible_with_first_candidate"))
    rec["same_as_expected"] = bool(got == want and ks == [int(sm["expected_k"])])
    wjson(run, os.path.join(P["sel"], "picks.json"), rec)
    if not rec["same_as_expected"]:
        return RC_PICKS, dict(rec, why="the picks differ from the config's expected picks (sel/picks.json): STOP")
    return 0, rec


# ------------------------------------------------------------------------------------------------ size
def size_bytes(steps, passes):
    """bytes of the step files + record files + Test 2 memmaps, from the selection lists (before any array)"""
    tot, per = 0, {}
    for kind, rows in (("step", steps), ("record", passes)):
        for r in rows:
            E = 5 * int(np.prod(PH.shape_of(LKC.case_of_label(r["case"])["N"])))
            b = (STEP_ARRAYS * E * 8 + STEP_NPZ_OVERHEAD) if kind == "step" else (
                SB.REC_ARRAYS * E * 8 + REC_NPZ_OVERHEAD + (E // 5) * MEMMAP_BYTES_PER_CELL)
            per[kind] = per.get(kind, 0) + b
            tot += b
    return tot, per


def size(run, cfg):
    P = R(run)
    steps = SB.read_csv(os.path.join(P["sel"], "selected_steps.csv"))
    passes = SB.read_csv(os.path.join(P["sel"], "selected_passes_netoff.csv"))
    cap = float(cfg["rec2d"]["size_cap_bytes"])
    tot, per = size_bytes(steps, passes)
    rec = dict(steps=len(steps), records=len(passes), bytes=tot, gb=tot / 1e9, bytes_by_kind=per, cap_bytes=cap,
               ok=tot <= cap, data=P["data"], data_exists=os.path.exists(P["data"]))
    if not rec["ok"] or rec["data_exists"]:
        rec["why"] = "above the cap: nothing written" if not rec["ok"] else "%s exists already" % P["data"]
        wjson(run, P["size"], rec)
        return (RC_SIZE if not rec["ok"] else RC_REFUSED), rec
    W(run, os.path.join(run, VB.BUDGET_FILE))
    rec["budget"] = VB.set_budget(run, free_gb=cap / 1e9, margin_gb=0.0)
    wjson(run, P["size"], rec)
    return 0, rec


# ------------------------------------------------------------------------------------------------ children
def child_env(run, sweep, tid):
    """os.environ minus lk_job.clean_parent_env's keys + lk_job.case_env(SWEEP, tid), LK_IDENTITY_DIR moved under RUN"""
    LJ.clean_parent_env()
    e = dict(os.environ)
    e.update(LJ.case_env(sweep, tid))
    e["LK_IDENTITY_DIR"] = W(run, R(run)["identity"])
    e.update(XLA)
    return e


def gen_tasks(run, sweep, config):
    """[(tid, case, rung, cmd, env)] one per (case, rung) of the selection (v2_job.gen_cmd's arguments)"""
    P = R(run)
    out = []
    for case, rung, _mx, _ns, _np in SB.tasks(P["sel"]):
        tid = "rec2d_gen_%s_N%d" % (case, rung)
        cmd = LJ.entry(os.path.join(V2, "v2_stageb.py"), "gen", "--config", config, "--sel", P["sel"], "--case", case,
                       "--rung", rung, "--data", W(run, P["data"]), "--out", W(run, os.path.join(P["data"], "twin")),
                       "--census", P["census"])
        out.append((tid, case, rung, cmd, child_env(run, sweep, tid)))
    return out


def prep_cmds(run, sweep, config, case, cap_bytes):
    """(plan cmd, case cmd, case env): j4_prep8 --which first (CPU), then t2_prep case through lk_chain entry"""
    P = R(run)
    plan = [PY, "-B", os.path.join(J4, "j4_prep8.py"), "--data", P["data"], "--sel",
            os.path.join(P["sel"], "selected_passes_netoff.csv"), "--run", W(run, P["prep"]), "--case", case, "--which",
            "first", "--max-gb", "%g" % (float(cap_bytes) / 1e9), "--other-bytes", str(VB.run_bytes(run))]
    tid = "rec2d_prep_%s" % case
    cmd = LJ.entry(os.path.join(T2, "t2_prep.py"), "case", "--config", config, "--data", P["data"], "--run",
                   W(run, P["prep"]), "--case", case)
    return plan, cmd, child_env(run, sweep, tid)


def start(run, tid, cmd, env):
    os.makedirs(W(run, R(run)["log"]), exist_ok=True)
    fh = open(W(run, os.path.join(R(run)["log"], "%s.log" % tid)), "ab")
    say("start %s" % tid)
    return subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT), fh


def call(run, tid, cmd, env):
    p, fh = start(run, tid, cmd, env)
    rc = p.wait()
    fh.close()
    say("%s rc %d" % (tid, rc))
    return rc


def gen(run, cfg, sweep):
    P = R(run)
    procs = [(t, start(run, t[0], t[3], t[4])) for t in gen_tasks(run, sweep, cfg["_path"])]
    out = []
    for (tid, case, rung, _cmd, _env), (p, fh) in procs:
        rc = p.wait()
        fh.close()
        sp = os.path.join(P["data"], "gen_stat", "%s_N%04d.json" % (case, rung))
        st = LJ.rjson(sp, {}) or {}
        out.append(dict(task=tid, case=case, rung=rung, rc=rc, stat_ok=bool(VJ.stat_ok(sp)), gen_stat=sp,
                        identity_bad=st.get("identity_bad"), n_records=st.get("n_records"),
                        want_steps=st.get("want_steps"), got_steps=st.get("got_steps"),
                        target_fail=len(st.get("target_fail") or []), budget_stop=st.get("budget_stop"),
                        raised=st.get("raised"), why=st.get("why")))
        say("%s rc %d stat_ok %s" % (tid, rc, out[-1]["stat_ok"]))
    ok = bool(out) and all(t["stat_ok"] and t["rc"] == 0 for t in out)
    return (0 if ok else RC_CHILD), dict(tasks=out)


def index(run, cfg):
    P = R(run)
    rc = call(run, "rec2d_index", [PY, "-B", os.path.join(V2, "v2_stageb.py"), "index", "--config", cfg["_path"],
                                   "--sel", P["sel"], "--data", W(run, P["data"])], dict(os.environ, JAX_PLATFORMS="cpu"))
    chk = LJ.rjson(os.path.join(P["data"], "checks_stageB.json"), {}) or {}
    rec = dict(rc_index=rc, n_records=chk.get("n_records"), stageB_ok=chk.get("ok"), C8_ok=chk.get("C8_ok"),
               C8_cells_off=chk.get("C8_cells_off"), C9_excluded_present=chk.get("C9_excluded_present"),
               C10=chk.get("C10"), C8_note="cells off are expected for a smoke of 3 steps per cell: reported, not a stop")
    return (0 if rc == 0 and chk.get("ok") else (RC_GATE if rc == 6 else RC_CHILD)), rec


def prep(run, cfg, sweep):
    case = cfg["rec2d"]["smoke"]["case"]
    plan, cmd, env = prep_cmds(run, sweep, cfg["_path"], case, cfg["rec2d"]["size_cap_bytes"])
    rc = call(run, "rec2d_plan_%s" % case, plan, dict(os.environ, JAX_PLATFORMS="cpu"))
    if rc:
        return (RC_SIZE if rc == RC_SIZE else RC_CHILD), dict(rc_plan=rc, plan=plan)
    rc2 = call(run, "rec2d_prep_%s" % case, cmd, env)
    P = R(run)
    return (0 if rc2 == 0 else RC_CHILD), dict(rc_plan=rc, rc_case=rc2, case=case,
                                               prep_json=LJ.rjson(os.path.join(P["prep"], "prep", "%s.json" % case), {}))


# ------------------------------------------------------------------------------------------------ gates (row f)
def nonfinite(z, tag):
    """the non-finite arrays of one npz (e_ref excepted: v2_stageb gen stores NaN there when the step has no reference)"""
    return ["%s:%s" % (tag, k) for k in z.files if k not in FINITE_EXEMPT
            and not np.all(np.isfinite(np.asarray(z[k], np.float64)))]


def gate_arrays(s, z, t_row, x_row, sd, ne_csv):
    """row f 2 + 3 on one record: s / z the step and record npz, t_row / x_row its memmap rows, sd / ne_csv the prep csv's"""
    w = np.asarray(s["w"], np.float64)
    e = np.asarray(s["ustar"], np.float64) - np.asarray(z["u"], np.float64) - np.asarray(z["d_tight"], np.float64)
    ne_a = C.nrm(e, w)
    with np.errstate(invalid="ignore"):
        ne_m = C.nrm(np.asarray(t_row, np.float64) * np.asarray(sd, np.float64)[:, None, None, None], w)
    bad = nonfinite(s, "step") + nonfinite(z, "rec")
    bad += [n for n, a in (("memmap:t", t_row), ("memmap:x19", x_row)) if not np.all(np.isfinite(np.asarray(a)))]
    ra, rm = abs(ne_a / ne_csv - 1.0), abs(ne_m / ne_csv - 1.0)
    return dict(ne_csv=ne_csv, ne_arrays=ne_a, ne_arrays_rel=ra, ne_memmap=ne_m, ne_memmap_rel=rm,
                ne_ok=bool(ra <= NE_TOL and rm <= NE_TOL), nonfinite=";".join(bad), finite=not bad)


def gate_identity(r):
    """row f 1 on one record_index row: gen's |d_k| / floor against the census value (v2_stageb gen's rule, 1e-5)"""
    got, ref = C.fnum(r["d_over_floor"]), C.fnum(r["census_d_over_floor"])
    rel = abs(got - ref) / max(abs(ref), 1e-300)
    return dict(d_over_floor=got, census_d_over_floor=ref, identity_rel=rel, identity_ok=bool(rel <= ID_TOL))


def prep_records(run):
    """the prepared records: [(prep csv row, scalars, memmap split, memmap row, plan row)] by t2_core.load_scalars"""
    P = R(run)
    plan = {r["rid"]: r for r in C.read_csv(os.path.join(P["prep"], "index.csv"))}
    out = []
    for sp, (rs, S) in C.load_scalars(P["prep"]).items():
        for i, p in enumerate(rs):
            out.append((p, {k: S[k][i] for k in ("sd", "w", "nd", "ne", "q_k", "qhat")}, sp, int(S["row"][i]),
                        plan[p["rid"]]))
    return out


def memmaps(run):
    P = R(run)
    return {sp: (np.load(os.path.join(P["prep"], "x19_%s.npy" % sp), mmap_mode="r"),
                 np.load(os.path.join(P["prep"], "t_%s.npy" % sp), mmap_mode="r")) for sp in ("fit", "held")}


def gates(run, cfg):
    P = R(run)
    idx = C.read_csv(os.path.join(P["data"], "record_index.csv"))
    stat_bad = {}
    for f in sorted(glob.glob(os.path.join(P["data"], "gen_stat", "*.json"))):
        st = LJ.rjson(f, {}) or {}
        stat_bad[(st.get("case"), str(st.get("rung")))] = st.get("identity_bad", "gen_stat has no identity_bad")
    recs = {p["rid"]: (p, S, sp, row, pl) for p, S, sp, row, pl in prep_records(run)}
    mm = memmaps(run)
    rows = []
    for r in idx:
        o = dict(rid=r["rid"], case=r["case"], N=r["rung"], n=r["n"], k=r["k"], why=[])
        o.update(gate_identity(r))
        sb = stat_bad.get((r["case"], str(r["rung"])), "no gen_stat")
        if sb:
            o["identity_ok"] = False
            o["why"].append("gen_stat identity_bad: %s" % (sb,))
        if r["rid"] not in recs:
            o.update(ne_ok=False, finite=False)
            o["why"].append("no prepared row")
        else:
            p, S, sp, row, _pl = recs[r["rid"]]
            o.update(gate_arrays(np.load(os.path.join(P["data"], r["step_file"])),
                                 np.load(os.path.join(P["data"], r["rec_file"])), mm[sp][1][row], mm[sp][0][row],
                                 S["sd"], float(S["ne"])))
        o["ok"] = bool(o["identity_ok"] and o["ne_ok"] and o["finite"])
        o["why"] = "; ".join(o["why"])
        rows.append(o)
    wcsv(run, os.path.join(P["report"], "gates.csv"), rows, GATE_COLS)
    rec = dict(ok=bool(rows) and all(o["ok"] for o in rows), records=len(rows), prepared=len(recs),
               identity_failed=[o["rid"] for o in rows if not o["identity_ok"]],
               ne_failed=[o["rid"] for o in rows if not o["ne_ok"]],
               nonfinite=[o["rid"] for o in rows if not o["finite"]], identity_tol=ID_TOL, ne_tol=NE_TOL,
               gen_stat_identity_bad={"%s|%s" % k: v for k, v in stat_bad.items()})
    wjson(run, os.path.join(P["report"], "gates.json"), rec)
    return (0 if rec["ok"] else RC_GATE), rec


# ------------------------------------------------------------------------------------------------ reports (row g)
def z_rows(name, key, a):
    """row g 1 on one (5, nx, ny, nz) array: per field max_z |a(.,.,z) - a(.,.,0)|_inf / |a|_inf; rho w == 0 bitwise"""
    rz = bool(np.all(a[3] == 0))
    out = []
    for f in range(a.shape[0]):
        top = float(np.max(np.abs(a[f])))
        v = "zero field" if top == 0 else float(np.max(np.abs(a[f] - a[f][:, :, :1]))) / top
        out.append(dict(file=name, array=key, field=f, value=v, rhow_bitwise_zero=rz))
    return out


def z_uniformity(run):
    P = R(run)
    rows = []
    for f in sorted(glob.glob(os.path.join(P["data"], "steps", "*.npz")) + glob.glob(os.path.join(P["data"], "recs",
                                                                                                "*.npz"))):
        z = np.load(f)
        for k in z.files:
            a = z[k]
            if a.ndim == 4 and a.shape[0] == 5:
                rows += z_rows(os.path.relpath(f, P["data"]).replace(os.sep, "/"), k, a)
    wcsv(run, os.path.join(P["report"], "z_uniformity.csv"), rows, Z_COLS)
    summ = {}
    for r in rows:
        s = summ.setdefault(r["array"], dict(array=r["array"], files=set(), max_value=None, zero_fields=0,
                                             rhow_bitwise_zero_all=True))
        s["files"].add(r["file"])
        s["rhow_bitwise_zero_all"] = s["rhow_bitwise_zero_all"] and r["rhow_bitwise_zero"]
        if r["value"] == "zero field":
            s["zero_fields"] += 1
        elif s["max_value"] is None or not r["value"] <= s["max_value"]:
            s["max_value"] = r["value"]
    srows = [dict(s, files=len(s["files"])) for _k, s in sorted(summ.items())]
    wcsv(run, os.path.join(P["report"], "z_uniformity_summary.csv"), srows,
         ("array", "files", "max_value", "zero_fields", "rhow_bitwise_zero_all"))
    return dict(rows=len(rows), arrays=srows)


def r_al1_one(corr, x_row, t_row, S, w_step):
    """row g 2 on one record: r = |e - c|_S / |e|_S, e = t sd (memmap), c = the corrector on the stored channels 0..14"""
    sd = np.asarray(S["sd"], np.float64)
    e = np.asarray(t_row, np.float64) * sd[:, None, None, None]
    c = corr.apply(np.asarray(x_row[0:15]), sd, np.asarray(S["w"], np.float64), float(S["nd"]), float(S["q_k"]))
    return C.nrm(e - c, w_step) / C.nrm(e, w_step)


def r_al1(run, al1, want_sha):
    P = R(run)
    out = os.path.join(P["report"], "r_AL1.json")
    if not os.path.isfile(al1):
        wjson(run, out, dict(skipped=True, why="%s missing" % al1))
        return dict(skipped=True, why="A-L1 file missing")
    got = LJ.sha(al1)
    if got != want_sha:
        wjson(run, out, dict(skipped=True, why="sha256 %s != %s" % (got, want_sha), al1=al1))
        return dict(skipped=True, why="A-L1 sha256 differs")
    if AFG not in sys.path:
        sys.path.insert(1, AFG)
    import afg                                           # numpy only at import (j4_common, j4_cf, t2_core)
    corr = afg.Corrector(al1)
    cls = {r["rid"]: r["twin_class"] for r in C.read_csv(os.path.join(P["data"], "record_index.csv"))}
    mm = memmaps(run)
    rows = []
    for p, S, sp, row, pl in prep_records(run):
        w = np.asarray(np.load(os.path.join(P["data"], pl["step_file"]))["w"], np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = r_al1_one(corr, mm[sp][0][row], mm[sp][1][row], S, w)
        rows.append(dict(rid=p["rid"], case=p["case"], N=p["N"], n=p["step"], k=p["k"], q_k=float(S["q_k"]),
                         band=p["band"], **{"class": cls.get(p["rid"], "")}, r_AL1=r, nd=float(S["nd"]),
                         ne=float(S["ne"]), qhat=float(S["qhat"])))
    wcsv(run, os.path.join(P["report"], "r_AL1.csv"), rows, R_COLS)
    wjson(run, out, dict(skipped=False, al1=al1, sha256=got, records=len(rows), corrector=corr.name, channels=corr.nch,
                         a_in=corr.t["a_in"], s_out=corr.t["s_out"]))
    return dict(skipped=False, records=len(rows))


def reports(run, cfg, al1):
    """never a stop: a report that cannot be made writes its reason"""
    rec = {}
    for name, fn in (("z_uniformity", lambda: z_uniformity(run)),
                     ("r_AL1", lambda: r_al1(run, al1, cfg["rec2d"]["al1_sha256"]))):
        try:
            rec[name] = fn()
        except (Exception, SystemExit) as ex:            # noqa: BLE001  a report never stops the job
            rec[name] = dict(failed="%s: %s" % (type(ex).__name__, str(ex)[:300]))
    return 0, rec


# ------------------------------------------------------------------------------------------------ read-only check
def readonly(run, sweep):
    P = R(run)
    if not os.path.isfile(P["marker"]):
        return RC_REFUSED, dict(why="%s missing" % P["marker"])
    cmd = ["find", sweep, "-newer", P["marker"], "-print"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=FIND_TIMEOUT_S)
        lines, rcf, tmo = p.stdout.splitlines(), p.returncode, False
    except subprocess.TimeoutExpired as ex:
        o = ex.stdout or ""
        lines, rcf, tmo = (o if isinstance(o, str) else o.decode(errors="replace")).splitlines(), None, True
    rec = dict(cmd=cmd, timeout_s=FIND_TIMEOUT_S, timed_out=tmo, rc_find=rcf, n_listed=len(lines),
               listed=lines[:FIND_LINES], ok=bool(not tmo and rcf == 0 and not lines))
    wjson(run, os.path.join(P["report"], "sweep_untouched.json"), rec)
    return (0 if rec["ok"] else RC_GATE), rec


# ------------------------------------------------------------------------------------------------ main
def run_step(name, a, cfg):
    if name == "census":
        return census(a.run, cfg, os.path.join(a.sweep, "runs", cfg["rec2d"]["arm"]))
    if name == "select":
        return select(a.run, cfg)
    if name == "size":
        return size(a.run, cfg)
    if name == "gen":
        return gen(a.run, cfg, a.sweep)
    if name == "index":
        return index(a.run, cfg)
    if name == "prep":
        return prep(a.run, cfg, a.sweep)
    if name == "gates":
        return gates(a.run, cfg)
    if name == "reports":
        return reports(a.run, cfg, a.al1)
    return readonly(a.run, a.sweep)


def one(name, a, cfg):
    t0 = time.time()
    try:
        rc, rec = run_step(name, a, cfg)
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
    os.makedirs(W(a.run, R(a.run)["done"]))
    with open(W(a.run, R(a.run)["marker"]), "w") as fh:
        fh.write("%s\n" % time.strftime("%FT%TZ", time.gmtime()))
    mark(a.run, "guard", 0, rec, t0)
    rcs = {"guard": 0}
    for name in STEPS[1:-2]:
        rcs[name] = one(name, a, cfg)
        if rcs[name]:
            break
    for name in STEPS[-2:]:
        rcs[name] = one(name, a, cfg)
    final = next((v for v in rcs.values() if v), 0)
    with open(W(a.run, os.path.join(R(a.run)["done"], "rc.txt")), "w") as fh:
        fh.write("%d\n%s\n" % (final, json.dumps(rcs)))
    say("all: rc %d %s" % (final, rcs))
    return final


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=STEPS + ("all",))
    ap.add_argument("--run", required=True)
    ap.add_argument("--sweep", default=None)
    ap.add_argument("--config", default=RC.CONFIG)
    ap.add_argument("--al1", default=None)
    a = ap.parse_args(argv)
    cfg = RC.load_cfg(a.config)
    a.run = os.path.abspath(a.run)
    a.sweep = a.sweep or cfg["rec2d"]["sweep_root"]
    a.al1 = a.al1 or cfg["rec2d"]["al1"]
    if a.cmd == "all":
        return run_all(a, cfg)
    if a.cmd == "guard":
        rc, rec = guard(a, cfg)
        print(json.dumps(rec, indent=1))
        return rc
    why = refused_why(a.run, a.sweep, cfg)
    if why:
        say("REFUSED: %s" % why)
        return RC_REFUSED
    return one(a.cmd, a, cfg)


if __name__ == "__main__":
    sys.exit(main())
