"""hp_herm.py -- HERM on the 15 TGV training cases of the comparator job 34485223 (tgv_train_cmp_1), scored against the
comparator's OWN reference and priced with V2 (Sanaa 28 Dec, job 1).  ADDITIVE (new folder); every number comes from an
existing, unchanged function.

What HERM data exists (checked 28 Dec, recorded per run by `score`):
  * the 3 big1 cases: big1/tg2_A_train/runs/herm_lock6/<case>/N####/plain (tg2 census, 3 Dec, tree 46b248fe)
  * the 12 step-probe v2 cases: herm_step_probe/<v2 build>/runs/<registry case>/herm_lock6/<case>/N####/plain
    (v2_A_1 / v2_B_1 / v2_D_2, 8-10 Dec)
  Every rung of each case's herm_hermes yaml steps_ladder (herm_ladders.json, 150 runs) exists there: HERM-locked
  (lock6, quintic, exit rule ON, B 19), started at the comparator's start t0_warm, ended at its T_end, reference record
  sha256 == the comparator plan's.  So NO HERM run is repeated: the existing runs are scored and priced.
Phases (each writes OUT/done/<phase>.json; a rerun skips a done phase / a complete table):
  stage   (CPU) the comparator's staged inputs (stage/**, plan.json: STAGED_SHA256.txt of TC_OUT, every sha checked after
          the copy) and its V2 sample states (work/samples/<case>/*.npy, sha == source) copied into OUT, so the table
          children of this job see the same setup / reference / states and write only under OUT
  score   (CPU, numpy) every HERM run of the ladder: lock / exit / budget, completed, t0 == t0_warm, T == T_end, the
          reference record sha == plan, the error at c = W (errors.csv: the run's own hook = hfa's err: ft3d.rel_l2 over
          every field and cell against rf.state(W), and the scheme norm); for the v2 runs (end_state.npy saved) the rel l2
          is RECOMPUTED here with ft3d.rel_l2 against the staged reference file h4_<W>.npy (sha-checked): must equal the
          recorded value (L003 consistency check).  The big1 runs saved no end state: recorded value only (stated).
  tables  (GPU, ALONE) per case: the HERM solve families (hermes_r G1, hermes_c G2) at every ladder N -- wp16 wp_table
          through cmp20_table through tgv_price_fix_20261228/tcp_table.py (axpy-slope fallback declared), launched by the
          case's chain exactly as the comparator's tables were, same V2 protocol, same sample states; OUT/tables/
          <case>__hermfam.json.  WHY: the 12 existing comparator tables hold ARK families only (ark3_r / ark4_r at the ARK
          rungs); HERM's shifted solves (G1 dt, G2 dt at HERM's dt) have no fit there.
  price   (CPU) every HERM run by wp_report.price_run('hermes') -- wp_report.new_rows' HERM rule: row.json ledger minus
          ledger_by_comp['start'], per-solve GMRES counts from solves_k.csv when solves_k_check ok -- with the NON-solve
          keys from the EXISTING comparator table (TC_OUT/tables/<case>__cmp20.json; for the 3 cases whose table is made by
          job 34991423: used when present, else this job's hermfam table, flagged) and the hermes family fits from the
          hermfam table.  Check price: the same run with the hermfam table's own keys; key-by-key f-eq ratio of the two
          tables recorded (agreement check).  2-D state-length keys: tc_job.state_len_keys (unchanged).
  cells   (CPU) when TC_OUT/report/runs_priced.csv exists (job 34991423's pricing): every HERM run against the cheapest
          ARK3 / ARK4 / RK3 run at least as accurate (rel l2), V2 ratio; else written as not done (laptop later).
  dry     print the plan: runs, dirs, every table child command; nothing run
    python -B hp_herm.py stage|score|tables|price|cells|all|dry --out OUT
Env: HP_TC_OUT (default the comparator OUT), HP_PP_ROOT (deployed tree 4e9226de: pp_table's alone-on-card check),
HP_SCR (default /orcd/scratch/orcd/010/sanaamz; tests remap the ORCD roots).  Exit 0 ok; 2 refused; 4 failed."""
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
TC = os.path.join(S5, "tgv_train_cmp_20261222")
FIX = os.path.join(S5, "tgv_price_fix_20261228")
for _d in (os.path.join(S5, "lean_two_jobs", "code"), os.path.join(S5, "nn2_inloop1", "cs16"),
           os.path.join(S5, "nn2_inloop1", "wp16"), os.path.join(S5, "cmp20"),
           os.path.join(S5, "fullT_group_meeting_plots_3d", "code"), TC, FIX, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)

ORCD_SCR = "/orcd/scratch/orcd/010/sanaamz"
SCR = os.environ.get("HP_SCR", ORCD_SCR)
TC_OUT = os.environ.get("HP_TC_OUT", os.path.join(ORCD_SCR, "paper_anchored_herm", "tgv_train_cmp_1"))
TC_TREE = "3ab2ae40b347d773f8c2a2a9f0f81729902226bf"     # the tree job 34485223 ran (TC_OUT/TREE_tc.txt)
LADDERS = os.path.join(HERE, "herm_ladders.json")
TCP_TABLE = os.path.join(FIX, "tcp_table.py")
TAG = "hermfam"
FLOOR_X = 3.0
BUDGET = 19
REC_TOL = 1e-9                          # |recomputed - recorded| / recorded (same arrays, same function: ~1e-16 expected)
KEY_RATIO_BAND = (2.0 / 3.0, 1.5)       # existing table vs hermfam table, per-key f-eq ratio: outside -> flagged
PHASES = ("stage", "score", "tables", "price", "cells")


def say(m):
    print("[hp_herm %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def rjson(p, default=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, sort_keys=True, default=str)
    os.replace(t, p)


def wcsv(p, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols or ["none"])
        w.writeheader()
        w.writerows(rows)


def sha(p):
    import tc_plan as TP
    return TP.sha_file(p)


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def remap(p):
    """an ORCD scratch path of the plan under HP_SCR (identity on ORCD)"""
    return SCR + p[len(ORCD_SCR):] if p.startswith(ORCD_SCR) and SCR != ORCD_SCR else p


def done(out, name, rec):
    wjson(os.path.join(out, "done", "%s.json" % name), dict(rec, utc=time.strftime("%FT%TZ", time.gmtime()),
                                                           job=os.environ.get("SLURM_JOB_ID"),
                                                           tree=os.environ.get("HP_TREE")))


def phase_ok(out, name):
    return bool((rjson(os.path.join(out, "done", "%s.json" % name), {}) or {}).get("ok"))


def plan_of(out):
    p = rjson(os.path.join(out, "plan.json"))
    if p is None:
        raise SystemExit("hp_herm: REFUSED: no OUT/plan.json (stage first)")
    return p


def ladders():
    L = rjson(LADDERS)
    if not L:
        raise SystemExit("hp_herm: no herm_ladders.json")
    return L


# ------------------------------------------------------------------------------------------------ pure helpers (tested)
def herm_dir(c, lab, N):
    """the HERM run folder of (case, N): big1 -> <src_root>/runs/herm_lock6/<lab>/N####/plain; step-probe v2 ->
    <build parent>/runs/<registry case>/herm_lock6/<lab>/N####/plain"""
    if c["src"] == "big1":
        base = os.path.join(remap(c["src_root"]), "runs")
    else:
        base = os.path.join(os.path.dirname(remap(c["src_root"])), "runs", c["registry"]["case"])
    return os.path.join(base, "herm_lock6", lab, "N%04d" % int(N), "plain")


def errors_at(path, W):
    """(scheme_norm, rel_l2, t) of errors.csv at c == W, or (None, None, None)"""
    if not os.path.exists(path):
        return None, None, None
    for r in csv.DictReader(open(path, newline="")):
        try:
            if int(r["c"]) == int(W):
                return fnum(r.get("scheme_norm")), fnum(r.get("rel_l2")), fnum(r.get("t"))
        except (TypeError, ValueError):
            continue
    return None, None, None


def staged_shas(path):
    out = {}
    for ln in open(path):
        ln = ln.rstrip("\n")
        if ln.strip():
            h, rel = ln.split("  ", 1)
            out[rel] = h
    return out


def ref_rel(lab, W):
    return "stage/ref_work/reference/%s/h4_%06d.npy" % (lab, int(W))


def score_run(c, lab, N, out, ref_sha_want):
    """one HERM run's record (dict) + the list of failed checks"""
    import numpy as np
    import ft3d as FT
    d = herm_dir(c, lab, N)
    r = dict(case=lab, dim=c["dim"], grid=c["grid"], N=int(N), dir=d, src=c["src"])
    why = []
    sm = rjson(os.path.join(d, "summary.json"))
    lk = rjson(os.path.join(d, "bn_lock.json"))
    if not sm:
        return dict(r, ok=False, why=["no summary.json"]), ["no summary.json"]
    W, h = int(c["W"]), float(c["h"])
    meta = rjson(os.path.join(d, "meta.json"), {}) or {}
    es, er, et = errors_at(os.path.join(d, "errors.csv"), W)
    r.update(dt=W * h / int(N), dt_over_h_rk3=W / float(N), t0=sm.get("t0"), T=et, t0_plan=c["t0_warm"], T_plan=c["T_end"],
             completed=sm.get("completed"), status=sm.get("status"), rc=sm.get("rc"), n_steps=sm.get("n_steps"),
             n_steps_planned=sm.get("n_steps_planned"), eps_rel_l2=er, eps_scheme=es,
             eps_rel_l2_summary=sm.get("err_T_rel_l2"), floor_rel_l2=c["floor_rel_l2"], floor_scheme=c["floor_scheme"],
             floor_limited=bool(fin(er) and er <= FLOOR_X * c["floor_rel_l2"]),
             reference_record_sha256=sm.get("reference_record_sha256"), ref_sha_plan=c["ref_record_sha256"],
             passes_total=sm.get("passes_total"), passes_per_step=sm.get("passes_per_step"),
             steps_fell_back=sm.get("steps_fell_back"), n_pieces=sm.get("n_pieces"),
             full_attempts_rejected=sm.get("full_attempts_rejected"), tree=sm.get("tree_commit") or meta.get("tree"),
             wall_s=meta.get("wall_s"), job=meta.get("job"))
    if lk:
        r.update(lock6=lk.get("flags_are_lock6"), exit_rule=(lk.get("flags") or {}).get("exit_rule"),
                 exit_installed=lk.get("exit_installed"), budget=lk.get("budget"), pred=lk.get("pred"),
                 lock_ok=lk.get("ok"), nn1_used=lk.get("nn1_used"))
        if not (lk.get("flags_are_lock6") and lk.get("exit_installed") and (lk.get("flags") or {}).get("exit_rule")
                and int(lk.get("budget") or -1) == BUDGET and lk.get("ok") and not lk.get("nn1_used")):
            why.append("lock: not lock6 / exit ON / B %d / no net" % BUDGET)
    else:
        why.append("no bn_lock.json")
    if not (sm.get("completed") is True and str(sm.get("status")) == "ok"):
        why.append("not completed ok (%s)" % sm.get("status"))
    if sm.get("reference_record_sha256") != c["ref_record_sha256"]:
        why.append("reference record sha %s != plan" % sm.get("reference_record_sha256"))
    if not (fin(sm.get("t0")) and abs(float(sm["t0"]) - c["t0_warm"]) <= 1e-12):
        why.append("t0 %r != t0_warm %r" % (sm.get("t0"), c["t0_warm"]))
    if not (fin(et) and abs(et - c["T_end"]) <= 1e-12):
        why.append("errors.csv t at c=W %r != T_end %r" % (et, c["T_end"]))
    if int(sm.get("N", -1)) != int(N):
        why.append("summary N %s != %d" % (sm.get("N"), N))
    if not fin(er):
        why.append("no finite rel l2 at c = W")
    elif fin(sm.get("err_T_rel_l2")) and sm["err_T_rel_l2"] != er:
        why.append("errors.csv rel l2 %r != summary %r" % (er, sm["err_T_rel_l2"]))
    es_p = os.path.join(d, "end_state.npy")
    if os.path.exists(es_p):
        rp = os.path.join(out, ref_rel(lab, W))
        rs = sha(rp)
        r.update(end_state_sha256=sha(es_p), end_state_sha256_meta=meta.get("end_state_sha256"), ref_file=rp,
                 ref_file_sha256=rs)
        if rs != ref_sha_want:
            why.append("staged reference file sha %s != the comparator's staged %s" % (rs, ref_sha_want))
        if meta.get("end_state_sha256") and meta["end_state_sha256"] != r["end_state_sha256"]:
            why.append("end_state sha != meta")
        u, ur = np.load(es_p), np.load(rp)
        if u.shape != ur.shape:
            why.append("end state shape %s != reference %s" % (u.shape, ur.shape))
            rec = None
        else:
            rec = FT.rel_l2(u, ur)
        r.update(eps_rel_l2_recomputed=rec, recompute_rule="ft3d.rel_l2(end_state.npy, staged h4_%06d.npy): every "
                 "field and cell" % W)
        if fin(rec) and fin(er):
            r["recompute_rel_diff"] = abs(rec - er) / er if er > 0 else abs(rec - er)
            if r["recompute_rel_diff"] > REC_TOL:
                why.append("recomputed rel l2 %r != recorded %r" % (rec, er))
        else:
            why.append("recomputed rel l2 not finite")
    else:
        r.update(eps_rel_l2_recomputed=None, recompute_rule="no end state saved by this run (big1 census): the error "
                 "is the run's own record at c = W against the same reference record (sha checked)")
    r.update(ok=not why, why="; ".join(why))
    return r, why


# ------------------------------------------------------------------------------------------------ stage
def copy_checked(src, dst, want=None):
    if not (os.path.exists(dst) and sha(dst) == (want or sha(src))):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    got = sha(dst)
    return got == (want or sha(src)), got


def stage(a):
    out = a.out
    if open(os.path.join(TC_OUT, "TREE_tc.txt")).read().strip() != TC_TREE:
        raise SystemExit("hp_herm: REFUSED: %s/TREE_tc.txt != %s" % (TC_OUT, TC_TREE))
    want = staged_shas(os.path.join(TC_OUT, "STAGED_SHA256.txt"))
    tree_plan = os.path.join(TC, "plan.json")
    bad, n = [], 0
    for rel, h in sorted(want.items()):
        ok, got = copy_checked(os.path.join(TC_OUT, rel), os.path.join(out, rel), h)
        n += 1
        if not ok:
            bad.append(rel)
    if sha(os.path.join(out, "plan.json")) != sha(tree_plan):
        bad.append("plan.json != the tree's tgv_train_cmp_20261222/plan.json")
    plan = plan_of(out)
    smp = []
    for lab in plan["order"]:
        sd = os.path.join(TC_OUT, "work", "samples", lab)
        if not os.path.isdir(sd):
            bad.append("no sample states %s" % sd)
            continue
        for f in sorted(os.listdir(sd)):
            if f.endswith(".npy") and ".tmp." not in f:
                ok, got = copy_checked(os.path.join(sd, f), os.path.join(out, "work", "samples", lab, f))
                smp.append(dict(case=lab, file=f, sha256=got))
                if not ok:
                    bad.append("sample %s/%s" % (lab, f))
    with open(os.path.join(out, "STAGED_SHA256.txt"), "w") as fh:
        for rel in sorted(want):
            fh.write("%s  %s\n" % (want[rel], rel))
        for s in smp:
            fh.write("%s  work/samples/%s/%s\n" % (s["sha256"], s["case"], s["file"]))
    say("stage: %d staged files + %d sample states copied from %s; %s" % (n, len(smp), TC_OUT, bad or "all sha OK"))
    done(out, "stage", dict(ok=not bad, bad=bad, n_staged=n, n_samples=len(smp), tc_out=TC_OUT, tc_tree=TC_TREE))
    return 0 if not bad else 2


# ------------------------------------------------------------------------------------------------ score
def score(a):
    out = a.out
    if not phase_ok(out, "stage"):
        raise SystemExit("hp_herm: REFUSED: stage not ok")
    plan, L = plan_of(out), ladders()
    want = staged_shas(os.path.join(TC_OUT, "STAGED_SHA256.txt"))
    rows, bad = [], []
    for lab in plan["order"]:
        c = plan["cases"][lab]
        lad = L["cases"][lab]["ladder"]
        rw = want.get(ref_rel(lab, c["W"]))
        if rw is None:
            bad.append("%s: reference end file %s not in the comparator's staged list" % (lab, ref_rel(lab, c["W"])))
        for N in lad:
            r, why = score_run(c, lab, N, out, rw)
            r["order"] = c["order"]
            r["yaml"] = L["cases"][lab]["yaml"]
            rows.append(r)
            if why:
                bad.append("%s N %d: %s" % (lab, N, "; ".join(why)))
        say("score %s: %d rungs, rel l2 %s" % (lab, len(lad), ["%.3g" % x["eps_rel_l2"] if fin(x["eps_rel_l2"]) else None
                                                            for x in rows if x["case"] == lab]))
    wcsv(os.path.join(out, "herm", "herm_errors.csv"), rows)
    wjson(os.path.join(out, "herm", "herm_errors.json"), dict(rows=rows, bad=bad, ladders=LADDERS,
                                                             ladders_sha256=sha(LADDERS)))
    say("score: %d runs, %d with a failed check %s" % (len(rows), len(bad), bad[:6]))
    done(out, "score", dict(ok=not bad, n=len(rows), bad=bad,
                            n_recomputed=sum(1 for r in rows if fin(r.get("eps_rel_l2_recomputed")))))
    return 0 if not bad else 4


# ------------------------------------------------------------------------------------------------ tables (GPU)
def table_path(out, lab):
    return os.path.join(out, "tables", "%s__%s.json" % (lab, TAG))


def table_cmd(out, plan, lab, lad):
    import tc_job as TCJ
    return TCJ.chain_cmd(plan, lab, TCP_TABLE, "--plan", os.path.join(out, "plan.json"), "--case", lab, "--",
                         "table", "--case", lab, "--out", out, "--work", os.path.join(out, "work"),
                         "--dts", "hermes:" + ",".join(str(int(n)) for n in lad), "--tag", TAG)


def alone_now():
    """pp_table's alone check (deployed tree HP_PP_ROOT, unchanged) in its own process (pa3_table.py alone: keeps the
    PP tree's sys.path out of this process): (ok, its output line)"""
    import subprocess
    r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "pa3_table.py"), "alone", "--out", os.devnull],
                       capture_output=True, text=True, env=dict(os.environ, JAX_PLATFORMS="cpu"))
    return r.returncode == 0, (r.stdout + r.stderr).strip()[-300:]


def table_ok(tj, lad):
    T = rjson(tj, {}) or {}
    got = sorted(int(n) for n in ((T.get("dts") or {}).get("hermes") or {}))
    fams = (T.get("summary") or {}).get("fams") or {}
    miss = ["%s@N%d" % (f, n) for n in lad for f in ("hermes_r", "hermes_c") if "%s@N%d" % (f, n) not in fams]
    return bool(T.get("complete")) and got == sorted(int(n) for n in lad) and not miss, miss


def tables(a):
    """tcp_job.fix_tasks' launch, unchanged in form: one cs.Task per case through tc_job.pool, ONE at a time"""
    out = a.out
    if not phase_ok(out, "stage"):
        raise SystemExit("hp_herm: REFUSED: stage not ok")
    import tc_job as TCJ
    import cs
    TCJ.clean_parent_env()
    os.environ["CS_MF_TABLE"] = os.environ.get("HP_TABLE_MF", "0.85")
    plan, L = plan_of(out), ladders()
    res = {}
    for lab in plan["order"]:
        lad = L["cases"][lab]["ladder"]
        tj = table_path(out, lab)
        if table_ok(tj, lad)[0]:
            res[lab] = dict(ok=True, skipped="complete", sha256=sha(tj))
            continue
        ok0, apps = alone_now()
        if not ok0:
            say("STOP: card not empty before the %s table: %s" % (lab, apps))
            res[lab] = dict(ok=False, why="not alone: %s" % apps)
            break
        tid = "hermfam_%s" % lab
        t = cs.Task(tid, table_cmd(out, plan, lab, lad), TCJ.case_env(out, plan, lab, tid), "table", (), 1.0,
                    done=lambda tj=tj, lad=lad: table_ok(tj, lad)[0])
        t1 = time.time()
        rc = TCJ.pool(out, [t], "HERM-family price table of %s (alone on the card)" % lab, 1)
        ok1, apps1 = alone_now()
        ok, miss = table_ok(tj, lad)
        T_ = rjson(tj, {}) or {}
        res[lab] = dict(ok=ok and rc == 0, rc=rc, wall_s=time.time() - t1, missing=miss, alone_after=ok1,
                        apps_after=apps1, n_fams=2 * len(lad), sha256=sha(tj) if ok else None,
                        axpy_slope_fallback=(T_.get("axpy_slope_fallback") or {}).get("states"))
        say("table %s: rc %s ok %s %.0f s (%d families)" % (lab, rc, res[lab]["ok"], time.time() - t1, 2 * len(lad)))
    ok = all(v.get("ok") for v in res.values()) and len(res) == len(plan["order"])
    done(out, "tables", dict(ok=ok, cases=res))
    return 0 if ok else 4


# ------------------------------------------------------------------------------------------------ price (CPU)
def existing_table(lab):
    T = rjson(os.path.join(TC_OUT, "tables", "%s__cmp20.json" % lab), {}) or {}
    return T if T.get("complete") else None


def key_ratios(Te, Tf):
    """{key: existing f-eq / hermfam f-eq} over the keys both tables price, + the f seconds ratio"""
    ke = (Te.get("summary") or {}).get("keys") or {}
    kf = (Tf.get("summary") or {}).get("keys") or {}
    out = {}
    for k in sorted(set(ke) & set(kf)):
        a_, b_ = ((ke[k].get("feq") or {}).get("mean"), (kf[k].get("feq") or {}).get("mean"))
        if fin(a_) and fin(b_) and b_ > 0:
            out[k] = a_ / b_
    fs = ((ke.get("f") or {}).get("s") or {}).get("mean"), ((kf.get("f") or {}).get("s") or {}).get("mean")
    return out, (fs[0] / fs[1] if fin(fs[0]) and fin(fs[1]) and fs[1] > 0 else None)


def price_one(WR, SK, d, N, fits, pr, nnp):
    rw = rjson(os.path.join(d, "row.json"), {}) or {}
    chk = rjson(os.path.join(d, "solves_k_check.json"), {}) or {}
    sol = SK.read(d) if (chk.get("ok") and os.path.exists(os.path.join(d, "solves_k.csv"))) else None
    st = (rw.get("ledger_by_comp") or {}).get("start") or {}
    c = WR.price_run("hermes", None, int(N), rw.get("ledger"), st, sol, fits, {}, pr, nnp)
    led = WR.sub_ledger(rw.get("ledger"), st)
    return c, rw, chk, led


def price(a):
    out = a.out
    for p in ("score", "tables"):
        if not phase_ok(out, p):
            say("price: phase %s not ok -- runs without a table stay unpriced (recorded)" % p)
    import tc_job as TCJ
    import wp_report as WR
    import wp_solvek as SK
    plan, L = plan_of(out), ladders()
    slk = TCJ.state_len_keys(plan)
    errs = {(r["case"], int(r["N"])): r for r in (rjson(os.path.join(out, "herm", "herm_errors.json"), {}) or {})
            .get("rows", [])}
    rows, bad, agree = [], [], {}
    for lab in plan["order"]:
        c = plan["cases"][lab]
        Tf = rjson(table_path(out, lab), {}) or {}
        Te = existing_table(lab)
        if not Tf.get("complete") and L["cases"][lab]["ladder"]:
            bad.append("%s: no hermfam table" % lab)
        fits = WR.fam_fits({"main": Tf}) if Tf.get("complete") else {}
        pr_f, nnp_f = WR.price_keys({"main": Tf}) if Tf.get("complete") else ({}, {"measured": 0.0, "arith": None})
        if Te:
            pr_e, nnp_e = WR.price_keys({"main": Te})
            kr, fs = key_ratios(Te, Tf) if Tf.get("complete") else ({}, None)
            out_band = {k: v for k, v in kr.items() if not (KEY_RATIO_BAND[0] <= v <= KEY_RATIO_BAND[1])}
            agree[lab] = dict(keys_feq_ratio_existing_over_hermfam=kr, f_seconds_ratio=fs, outside_band=out_band,
                              band=KEY_RATIO_BAND, existing_table=os.path.join(TC_OUT, "tables", "%s__cmp20.json" % lab),
                              existing_sha256=sha(os.path.join(TC_OUT, "tables", "%s__cmp20.json" % lab)),
                              existing_node=Te.get("node"), existing_job=Te.get("job"), hermfam_node=Tf.get("node"))
        else:
            pr_e = nnp_e = None
            agree[lab] = dict(existing_table=None, why="no complete comparator table for this case in %s (job 34991423 "
                                                       "builds it): keys from the hermfam table" % TC_OUT)
        for N in L["cases"][lab]["ladder"]:
            d = herm_dir(c, lab, N)
            e = errs.get((lab, int(N)), {})
            row = dict(order=c["order"], case=lab, method="HERM", variant="lock6 exit ON B 19", N=int(N),
                       dt=e.get("dt"), dt_over_h_rk3=e.get("dt_over_h_rk3"), completed=e.get("completed"),
                       eps_rel_l2=e.get("eps_rel_l2"), eps_scheme=e.get("eps_scheme"),
                       eps_rel_l2_recomputed=e.get("eps_rel_l2_recomputed"), floor_rel_l2=c["floor_rel_l2"],
                       floor_limited=e.get("floor_limited"), score_ok=e.get("ok"), dir=d)
            if not fits:
                rows.append(dict(row, cost=None, missing="no hermfam table"))
                continue
            try:
                cf, rw, chk, led = price_one(WR, SK, d, N, fits, pr_f, nnp_f)
                ce = price_one(WR, SK, d, N, fits, pr_e, nnp_e)[0] if Te else None
            except (OSError, ValueError, KeyError, TypeError) as ex:
                rows.append(dict(row, cost=None, missing="%s: %s" % (type(ex).__name__, str(ex)[:200])))
                bad.append("%s N %d: %s" % (lab, N, ex))
                continue
            head = ce if ce is not None else cf
            row.update(cost=head.get("C_v2"), cost_kbar=head.get("C_v2_kbar"), C_other=head.get("C_other"),
                       C_solves_exact=head.get("C_solves_exact"), C_solves_kbar=head.get("C_solves_kbar"),
                       keys_from=("existing comparator table" if ce is not None else "hermfam table (no existing table)"),
                       fits_from="hermfam table (this job)", solve_pricing=head.get("solve_pricing"),
                       missing=head.get("missing"), flags=head.get("flags"), excluded=head.get("excluded"),
                       cost_check_hermfam_keys=cf.get("C_v2"),
                       cost_ratio_existing_over_hermfam=((ce["C_v2"] / cf["C_v2"]) if ce is not None and
                                                         fin(ce.get("C_v2")) and fin(cf.get("C_v2")) and cf["C_v2"] > 0
                                                         else None),
                       f=led.get("f"), f_fd=led.get("f_fd"), doc_cost_f_plus_f_fd=(led.get("f") or 0) + (led.get("f_fd") or 0),
                       solve_r=led.get("solve_r"), solve_c=led.get("solve_c"), gmres_it_r=led.get("gmres_it_r"),
                       gmres_it_c=led.get("gmres_it_c"), solves_k_check=chk.get("ok"),
                       fit_rule_r=((head.get("fits") or {}).get("r") or {}).get("rule"),
                       wall_s_shared=rw.get("wall_single_s") or rw.get("wall_s"))
            if not fin(row["cost"]) or row["cost"] <= 0:
                bad.append("%s N %d unpriced: %s" % (lab, N, row.get("missing")))
            rows.append(row)
    wcsv(os.path.join(out, "herm", "herm_priced.csv"), rows)
    wjson(os.path.join(out, "herm", "PRICE_CHECK.json"), dict(bad=bad, agree=agree, state_len_keys=slk["added"],
                                                              rule=__doc__.split("price   ")[1].split("cells")[0]))
    say("price: %d HERM runs, %d unpriced / failed %s" % (len(rows), len(bad), bad[:6]))
    done(out, "price", dict(ok=not bad, n=len(rows), bad=bad))
    return 0 if not bad else 4


# ------------------------------------------------------------------------------------------------ cells (CPU)
def cells_of(hrows, crows):
    """every HERM run x {ARK3, ARK4, RK3}: the cheapest completed, priced run with rel l2 <= HERM's"""
    out = []
    for h in hrows:
        e, ch = fnum(h.get("eps_rel_l2")), fnum(h.get("cost"))
        r = dict(case=h["case"], N=h["N"], dt_over_h_rk3=h.get("dt_over_h_rk3"), herm_eps_rel_l2=e, herm_cost=ch,
                 floor_limited=h.get("floor_limited"))
        for m in ("ARK3", "ARK4", "RK3"):
            cand = [x for x in crows if x.get("case") == h["case"] and str(x.get("method")).upper() == m
                    and str(x.get("completed")) in ("True", "true", "1") and fnum(x.get("eps_rel_l2")) is not None
                    and fnum(x.get("cost")) is not None and e is not None and fnum(x["eps_rel_l2"]) <= e]
            best = min(cand, key=lambda x: fnum(x["cost"])) if cand else None
            r["%s_N" % m] = int(best["N"]) if best else None
            r["%s_eps_rel_l2" % m] = fnum(best["eps_rel_l2"]) if best else None
            r["%s_cost" % m] = fnum(best["cost"]) if best else None
            r["%s_over_HERM" % m] = (fnum(best["cost"]) / ch) if best and ch else None
        out.append(r)
    return out


def cells(a):
    out = a.out
    rp = os.path.join(TC_OUT, "report", "runs_priced.csv")
    hp = os.path.join(out, "herm", "herm_priced.csv")
    if not os.path.exists(rp) or not os.path.exists(hp):
        rec = dict(ok=True, done=False, why="%s or %s missing: the HERM-vs-comparator cells are made later (laptop)"
                   % (rp, hp))
        say("cells: " + rec["why"])
        done(out, "cells", rec)
        return 0
    hrows = list(csv.DictReader(open(hp, newline="")))
    crows = list(csv.DictReader(open(rp, newline="")))
    C = cells_of(hrows, crows)
    wcsv(os.path.join(out, "herm", "herm_vs_comparators_cells.csv"), C)
    say("cells: %d HERM runs against %d comparator rows (%s)" % (len(C), len(crows), rp))
    done(out, "cells", dict(ok=True, done=True, n=len(C), runs_priced=rp, runs_priced_sha256=sha(rp)))
    return 0


# ------------------------------------------------------------------------------------------------ dry / all
def dry(a):
    plan = rjson(os.path.join(TC, "plan.json"))
    L = ladders()
    n = 0
    for lab in plan["order"]:
        c = plan["cases"][lab]
        lad = L["cases"][lab]["ladder"]
        n += len(lad)
        print("%-22s %s ladder %s\n   first run %s" % (lab, c["src"], lad, herm_dir(c, lab, lad[0])))
        print("   table: " + " ".join(table_cmd(a.out, plan, lab, lad)))
    print("%d HERM runs; %d tables (tag %s); comparator OUT %s" % (n, len(plan["order"]), TAG, TC_OUT))
    return 0


FN = dict(stage=stage, score=score, tables=tables, price=price, cells=cells)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=PHASES + ("all", "dry"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "dry":
        return dry(a)
    if os.path.abspath(a.out) == os.path.abspath(TC_OUT):
        raise SystemExit("hp_herm: REFUSED: OUT is the comparator's OUT (read only here)")
    os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    if a.cmd != "all":
        return FN[a.cmd](a)
    rc_all = 0
    for ph in PHASES:
        if phase_ok(a.out, ph) and ph != "cells":
            say("phase %s done" % ph)
            continue
        rc = FN[ph](a)
        if rc != 0 and ph == "stage":
            return rc
        rc_all = rc_all or rc
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
