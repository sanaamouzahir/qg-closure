"""bn_aprime.py -- STAGE A' of the HERMES 3-D training v2 (rulings v2 section 6 + item 16): the census rerun on the
LOCKED twin (plain HERM, lock6, quintic predictor, exit rule on, no NN1) at every census rung + the eval rungs of all 10
cases, scalars recorded and joined in-job, classes under the alt17 reading (config classes.use); plus the KH kappa0 0.0101
locked HERM reference ladder and its V2 price table (alone).  One ORCD job (bn_aprime.slurm), STOP for review after it.
No jax in this process; every solver run is a child (bn_lock_run.py) in the cs9 pool.  Additive: imports bn_census,
bn_census_join, bn_c3cmp, cs, cs9, hl_job (never edited).
Phases (each resumable through RUN/done/phase_<p>; the slurm runs them in this order):
  stage   config: bn_config_v2.json == bn_v2_config.build() (v1 sha 5276c3c8 + patch sha 2eaa9a9c), twin quintic_lock6,
          use_nn1 false; the lock's code files byte-identical to sweep10 / campaign7 / item7 (config lock_code_sha256);
          every case's setup + reference record present; provenance.json (twin rules + predictor + use_nn1)
  smoke   ONE rung per entry path, --max-steps: KH 0.0336 N 160 (cs path), KH 0.0101 N 160 (cs path, its own roots),
          TGVL N 130 (wp path) + the identity run (hl_job10's own entry, KH 0.0336 N 160): FAIL (-> job stops) unless every
          run is accepted, lock live settings ok (lock6, quintic, exit rule, no NN1), scalars finite and joined, records
          written, and bn_lock_run == hl_job10 bit for bit (bn_c3cmp).  Measures the peak -> caps (<= 9 processes)
  runs    10 cases x (census ladder + eval rungs) + the KH 0.0101 reference ladder, longest first, packed (cs9 check)
  vtable  KH 0.0101's V2 price table ALONE (cs16's samples + cs_table, build-phase dts) in RUN/kh0101_table
  tables  join (validated per row) -> census tables (v1 schema, classes alt17, rungs ladder + eval), lock_budget.csv
          (the exit rule's pass_budget rejects, which v1's classifier has no class for), identity vs the STORED lock
          runs on every shared (case, N), reference-ladder status, checks json
  dry     the plan, commands, envs and packing checks printed; nothing launched
    python -B bn_aprime.py stage|smoke|runs|vtable|tables|dry --config CFG --out RUN
Exit: 0 ok; 2 refused; 4 pool failed; 5 smoke failed; 6 a table check failed."""
import argparse
import copy
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
HLD = os.path.join(S5, "hermlocked")
while SI in sys.path:                                        # integrators.* from THIS tree, first (as hl_driver):
    sys.path.remove(SI)                                      # the venv's editable install points at the home
sys.path.insert(0, SI)                                       # repo, which has no hermlocked.py (job 29901776)
for _d in (os.path.join(INL, "cs16"), HLD, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import bn_census as BN  # noqa: E402
import bn_census_join as BJ  # noqa: E402
import bn_classes as BC  # noqa: E402
import bn_v2_config as VC  # noqa: E402

PY = sys.executable
ARM = "herm_lock6"
CAMP = "halves_fullT_vs_ark3_3d"


def say(m):
    print("[bn_aprime %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def rjson(p, d=None):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return d


def A(cfg):
    return cfg["a_prime"]


# ------------------------------------------------------------------------------------------------ plan
def rungs_all(cfg, flow):
    """census ladder + eval rungs (ruling R6)"""
    return sorted(set(int(x) for x in cfg["ladders"][flow]) | set(int(x) for x in cfg["eval_extra_rungs"][flow]))


def census_runs(cfg):
    """[(case, flow, kappa0, split, N)] the 10 cases x (ladder + eval)"""
    out = []
    for lab, flow, k, split, built in BN.cases_of(cfg):
        if not built:
            raise SystemExit("bn_aprime: %s not built in the config" % lab)
        for n in rungs_all(cfg, flow):
            out.append((lab, flow, k, split, n))
    return out


def ref_runs(cfg):
    """the KH 0.0101 reference ladder rungs NOT already in its census + eval rungs"""
    lab = A(cfg)["kh0101_case"]
    have = set(rungs_all(cfg, "KH"))
    return [(lab, n) for n in A(cfg)["kh0101_ref_ladder"] if n not in have]


def all_runs(cfg):
    rows = [dict(case=c, N=n, why="census+eval", split=s) for c, _f, _k, s, n in census_runs(cfg)]
    rows += [dict(case=c, N=n, why="kh0101 reference ladder", split="TEST") for c, n in ref_runs(cfg)]
    return rows


def case_env(cfg, case):
    r = A(cfg)["case_roots"][case]
    e = dict(G10P_SRC_OUT=r["G10P_SRC_OUT"], G10P_SRC_WORK=r["G10P_SRC_WORK"], IL_REC_OFF="1")
    if r.get("LTJ_CASE_ROOT"):
        e["LTJ_CASE_ROOT"] = r["LTJ_CASE_ROOT"]
    if r.get("HL_PRICE_TABLE") and os.path.isfile(r["HL_PRICE_TABLE"]):
        e["HL_PRICE_TABLE"] = r["HL_PRICE_TABLE"]
    return e


def clean_parent_env():
    """in-run pricing OFF and no inherited case root (the lock jobs' rule: hl_job.child_env / hl_job8.case_env8); the
    case's own roots come with each task"""
    for k in ("G10P_PRICE_ROOT", "LTJ_CASE_ROOT", "HL_PRICE_TABLE"):
        os.environ.pop(k, None)


def lock_cmd(cfg, case, N, root, max_steps=None):
    return [PY, "-B", os.path.join(CODE, "bn_lock_run.py"), "run", "--config", cfg["_path"], "--case", case, "--N",
            str(int(N)), "--out-root", root] + (["--max-steps", str(int(max_steps))] if max_steps else [])


def run_dir(root, case, N, smoke=False):
    return os.path.join(root, ARM, case, "N%04d" % int(N), "plain" + ("_smoke" if smoke else ""))


# ------------------------------------------------------------------------------------------------ stage
def lock_code_ok(cfg):
    rows, ok = [], True
    for rel, want in A(cfg)["lock_code_sha256"].items():
        p = os.path.join(SI, *rel.split("/"))
        got = BN.sha(p) if os.path.isfile(p) else None
        rows.append(dict(file=rel, want=want, got=got, ok=got == want))
        ok = ok and got == want
    return ok, rows


def config_ok(cfg):
    why = []
    if not VC.inputs_ok():
        why.append("v1 / patch / rulings sha")
    if open(cfg["_path"], newline="").read() != VC.text(VC.build()):
        why.append("bn_config_v2.json != bn_v2_config.build()")
    if cfg.get("use_nn1") is not False:
        why.append("use_nn1 not false")
    if cfg["twin"].get("predictor") != "quintic_lock6" or A(cfg).get("flagset") != "lock6":
        why.append("twin not quintic lock6")
    if int(A(cfg)["nproc_max"]) > 9 or int(cfg["job"]["max_procs"]) > 9:
        why.append("more than 9 processes per card")
    if cfg["classes"].get("use") != "classes_alt17":
        why.append("classes.use != classes_alt17")
    return (not why), why


def case_inputs(cfg):
    out = {}
    for case, r in A(cfg)["case_roots"].items():
        ref = os.path.join(r["G10P_SRC_OUT"], "json", CAMP, "reference", case + ".json")
        su = os.path.join(r["LTJ_CASE_ROOT"], case, "setup.json") if r.get("LTJ_CASE_ROOT") else None
        x = dict(reference=ref, reference_ok=bool((rjson(ref, {}) or {}).get("complete")),
                 setup=su, setup_ok=(su is None) or bool((rjson(su, {}) or {}).get("complete")),
                 price_table=r.get("HL_PRICE_TABLE"),
                 price_table_present=bool(r.get("HL_PRICE_TABLE") and os.path.isfile(r["HL_PRICE_TABLE"])))
        x["ok"] = x["reference_ok"] and x["setup_ok"]
        out[case] = x
    return out


def provenance(cfg, extra=None):
    from integrators.scheme import hermlocked as HL         # this tree's (SI first on sys.path, module top)
    return dict(stage="A'", config=cfg["_path"], config_sha256=cfg["_sha256"], tree=os.environ.get("S5_CODE_ROOT"),
                job=os.environ.get("SLURM_JOB_ID"), written=time.strftime("%F %T"),
                twin=dict(rules=cfg["twin"]["rules"], predictor=cfg["twin"]["predictor"],
                          predictor_ruling=cfg["twin"]["predictor_ruling"], flagset=A(cfg)["flagset"],
                          flags=dict(HL.FLAGS_LOCK6), budget=HL.BUDGET, tau=HL.TAU, theta=HL.THETA,
                          start_tol=HL.START_TOL_LOCKED, max_depth=HL.MAX_DEPTH, preset=HL.PRESET,
                          pass_cap=cfg["twin"]["pass_cap"], arm=ARM),
                use_nn1=cfg["use_nn1"], use_nn1_ruling=cfg["use_nn1_ruling"],
                equal_error_reference="the locked HERM runs of sweep10 / campaign7 / item7 (arm herm_lock6, the same lock "
                                      "code by sha) + this stage's runs; predictor quintic_lock6 for FIT, SELECT and TEST",
                classes=dict(use=cfg["classes"]["use"], reading=cfg["classes_alt17"]), **(extra or {}))


def stage(a, cfg):
    okc, why = config_ok(cfg)
    okl, rows = lock_code_ok(cfg)
    ins = case_inputs(cfg)
    st = {k: os.path.isdir(v) for k, v in A(cfg)["stored_lock_runs"].items()}
    ok = okc and okl and all(v["ok"] for v in ins.values()) and all(st.values())
    rec = dict(config_ok=okc, config_why=why, lock_code_ok=okl, lock_code=rows, case_inputs=ins, stored_lock_runs=st,
               n_census_runs=len(census_runs(cfg)), n_ref_runs=len(ref_runs(cfg)), ok=bool(ok))
    wjson(os.path.join(a.out, "checks", "stage.json"), rec)
    wjson(os.path.join(a.out, "provenance.json"), provenance(cfg, dict(stage_check=dict(ok=bool(ok)))))
    say("stage: config %s %s; lock code %s; case inputs %s; stored lock runs %s; %d census + %d reference runs -> %s" % (
        okc, why, okl, {k: v["ok"] for k, v in ins.items()}, st, rec["n_census_runs"], rec["n_ref_runs"],
        "OK" if ok else "REFUSED"))
    return 0 if ok else 2


# ------------------------------------------------------------------------------------------------ smoke
def nof_done(d):
    """a short (--max-steps) run counts as done for the pool when nof's own acceptance says so -- hl_job.nof_accept,
    reused: rc 0 / 6, or rc 5 with 'cost priced' as the ONLY failed smoke check (in-run pricing is off by ruling, so a
    smoke run returns 5: sweep10's smoke10 did, on all 4 runs).  Fix of 21 Nov: the pool's own rule (an rc line '0')
    would have failed every smoke run and stopped the job"""
    import hl_job as J
    return os.path.isfile(os.path.join(d, "summary.json")) and J.nof_accept(d, None)[0]


def smoke_tasks(cfg, out):
    import cs
    sm = A(cfg)["smoke"]
    root = os.path.join(out, "smoke")
    T = []
    for case, n in sm["runs"]:
        tid = "smoke_%s_N%04d" % (case, n)
        d = run_dir(root, case, n, True)
        T.append(cs.Task(tid, lock_cmd(cfg, case, n, root, sm["max_steps"]),
                         dict(case_env(cfg, case), BN_FINAL_MARK=os.path.join(out, "done", tid + ".final")), "solver",
                         done=lambda d=d: nof_done(d) and os.path.isfile(os.path.join(d, "bn_lock.json"))))
    c, n = sm["identity"]
    dh = run_dir(os.path.join(out, "smoke_hl10"), c, n, True)
    T.append(cs.Task("smoke_identity_hl10_%s_N%04d" % (c, n),
                     [PY, "-B", os.path.join(HLD, "hl_job10.py"), "run", "--case", c, "--N", str(n), "--arm", ARM,
                      "--out-root", os.path.join(out, "smoke_hl10"), "--max-steps", str(sm["max_steps"])],
                     case_env(cfg, c), "solver", done=lambda d=dh: nof_done(d)))
    return T


def run_checks(d, cfg, smoke):
    """one bn_lock_run folder: (ok, record)"""
    import hl_job as J
    sm = rjson(os.path.join(d, "summary.json"), {}) or {}
    na, why = J.nof_accept(d, None)
    lk = rjson(os.path.join(d, "bn_lock.json"), {}) or {}
    r = dict(dir=d, nof=why, nof_ok=na, lock_ok=bool(lk.get("ok")), lock=lk, guard=os.path.isfile(os.path.join(d, "bn_guard.json")),
             records=os.path.isfile(os.path.join(d, "hl_records", "runs.csv")), rc=sm.get("rc"))
    try:
        rows = list(csv.DictReader(open(os.path.join(d, "bn_scalars.csv"), newline="")))
        r["n_scalar_rows"] = len(rows)
        r["finite"] = all(math.isfinite(float(x["ch%d" % i])) for x in rows for i in range(19, 26))
    except (OSError, ValueError, KeyError) as ex:
        r["n_scalar_rows"], r["finite"], r["scalars_err"] = 0, False, str(ex)
    pk = (rjson(os.path.join(d, "row.json"), {}) or {}).get("peak_memory") or {}
    r["peak_bytes"] = pk.get("peak_bytes_in_use")
    r["hook_errors"] = (rjson(os.path.join(d, "bn_herm.json"), {}) or {}).get("hook_errors") or []
    r["ok"] = bool(na and r["lock_ok"] and not r["guard"] and r["records"] and r["finite"] and not r["hook_errors"] and
                   (r["n_scalar_rows"] > 0 or not smoke))
    return r["ok"], r


def smoke(a, cfg):
    import cs
    import cs9
    import hl_job as J
    clean_parent_env()
    os.environ["CS_MF_SOLVER"] = "0.085"
    sm = A(cfg)["smoke"]
    rc = pool(a.out, smoke_tasks(cfg, a.out), "A' smoke (1 rung per entry path + identity)", len(smoke_tasks(cfg, a.out)))
    res = dict(pool_rc=rc, runs=[])
    ok = rc == 0
    root = os.path.join(a.out, "smoke")
    for case, n in sm["runs"]:
        d = run_dir(root, case, n, True)
        o, r = run_checks(d, cfg, True)
        try:
            r["joined_rows"] = BJ.join_one(d, os.path.join(a.out, "smoke_joined", case, "N%04d" % n, "plain"))
            r["join_ok"] = r["joined_rows"] == r["n_scalar_rows"]
        except (ValueError, OSError, KeyError) as ex:
            r["join_ok"], r["join_err"] = False, str(ex)
        r["ok"] = bool(o and r["join_ok"])
        ok = ok and r["ok"]
        res["runs"].append(r)
    c, n = sm["identity"]
    dh = run_dir(os.path.join(a.out, "smoke_hl10"), c, n, True)
    db = run_dir(root, c, n, True)
    x = subprocess.run([PY, "-B", os.path.join(CODE, "bn_c3cmp.py"), "--herm", dh, "--bn", db, "--json",
                        os.path.join(a.out, "checks", "smoke_identity.json")], capture_output=True, text=True)
    res["identity"] = dict(rc=x.returncode, out=x.stdout[-1500:], hl10=dh, bn=db)
    ok = ok and x.returncode == 0
    peaks = [r["peak_bytes"] for r in res["runs"] if r.get("peak_bytes")]
    res["peak_bytes"] = max(peaks) if peaks else None
    if ok:
        os.environ["HL_NPROC_MAX"] = str(int(A(cfg)["nproc_max"]))
        card = cs9.card_mib()
        mf, nproc = J.caps(res["peak_bytes"], card)
        nproc = min(nproc, int(A(cfg)["nproc_max"]))
        pk, need, lim = cs9.packing_ok(nproc, mf, card)
        res.update(card_mib=card, mf=mf, nproc=nproc, packing=dict(ok=pk, need_mib=need, limit_mib=lim))
        ok = ok and pk
    res["ok"] = bool(ok)
    wjson(os.path.join(a.out, "done", "smoke.json"), res)
    say("smoke: pool rc %d; runs %s; identity rc %d; peak %s -> caps %s x %s -> %s" % (
        rc, [(r["dir"].split(os.sep)[-3], r["ok"]) for r in res["runs"]], x.returncode, res["peak_bytes"],
        res.get("nproc"), res.get("mf"), "OK" if ok else "FAIL"))
    return 0 if ok else 5


def pool(out, tasks, label, nproc):
    import cs
    import cs9  # noqa: F401  (packing check vs the card + OOM retry)
    return cs.run_dag(out, tasks, nproc, label)


# ------------------------------------------------------------------------------------------------ runs
def runs_tasks(cfg, out):
    import cs
    root = os.path.join(out, "runs")
    T = []
    for r in all_runs(cfg):
        d = run_dir(root, r["case"], r["N"])
        tid = "a1_%s_N%04d" % (r["case"], r["N"])
        T.append(cs.Task(tid, lock_cmd(cfg, r["case"], r["N"], root),
                         dict(case_env(cfg, r["case"]), BN_FINAL_MARK=os.path.join(out, "done", tid + ".final")),
                         "solver", (), float(r["N"]) * (2.0 if r["case"].startswith("KH") else 1.0),
                         done=lambda d=d: os.path.isfile(os.path.join(d, "bn_lock.json")) and
                         os.path.isfile(os.path.join(d, "summary.json"))))
    return T


def runs(a, cfg):
    sm = rjson(os.path.join(a.out, "done", "smoke.json"), {}) or {}
    if not sm.get("ok"):
        say("runs: REFUSED (smoke not ok)")
        return 2
    clean_parent_env()
    os.environ["CS_MF_SOLVER"] = "%.3f" % float(sm["mf"])
    T = runs_tasks(cfg, a.out)
    rc = pool(a.out, T, "A' census + eval + kh0101 reference, %d runs" % len(T), int(sm["nproc"]))
    return 0 if rc == 0 else 4


# ------------------------------------------------------------------------------------------------ vtable
def vtable(a, cfg):
    """KH 0.0101's V2 table ALONE: cs16 samples + cs_table (cs.table_tasks: dts = QRUNGS min / mid / max, the KH re-build
    rule of cs4 / cs5) in RUN/kh0101_table; the case build is READ through symlinks (cases, ref_out, ref_work); prices
    copied (cs_table may write beside them)"""
    import cs
    lab, src = A(cfg)["kh0101_case"], A(cfg)["kh0101_table_run"]
    out = os.path.join(a.out, "kh0101_table")
    os.makedirs(out, exist_ok=True)
    for sub in ("cases", "ref_out", "ref_work"):
        p = os.path.join(out, sub)
        if not os.path.lexists(p):
            os.symlink(os.path.join(src, sub), p)
    if not os.path.isdir(os.path.join(out, "prices")):
        shutil.copytree(os.path.join(src, "prices"), os.path.join(out, "prices"))
    clean_parent_env()
    os.environ.update(CS_MF_REF=repr(float(A(cfg)["mf_samples"])), CS_MF_TABLE=repr(float(A(cfg)["mf_table"])))
    S = [t for t in cs.build_tasks(out, [lab], 0) if t.id.startswith("samples:")]
    rc = pool(out, S, "kh0101 samples (alone)", 1)
    rc = max(rc, pool(out, cs.table_tasks(out, [lab]), "kh0101 V2 table (alone)", 1))
    T = rjson(os.path.join(out, "tables", "%s__main.json" % lab), {}) or {}
    res = dict(rc=rc, table=os.path.join(out, "tables", "%s__main.json" % lab), complete=bool(T.get("complete")))
    wjson(os.path.join(a.out, "done", "vtable.json"), res)
    say("vtable: rc %d, complete %s" % (rc, res["complete"]))
    return 0 if (rc == 0 and res["complete"]) else 4


# ------------------------------------------------------------------------------------------------ tables
def table_cfg(cfg):
    """the census tables' config: classes = the ruled reading (classes.use), every v1 column kept"""
    c = copy.deepcopy(cfg)
    use = cfg["classes"].get("use")
    if use:
        c["classes"] = copy.deepcopy(cfg[use])
    return c


def budget_rows(steps_csv, cfg):
    """per (case, rung): the full-step attempts rejected by the exit rule's pass budget, split by the alt17 reading's
    L conditions (reject pass counted >= L_min and no rate > wild from pass 2 before it) -- v1's classifier has no class
    for them (they land in W, w_kind other:pass_budget)"""
    cc = cfg["classes_alt17"]
    agg = {}
    for r in csv.DictReader(open(steps_csv, newline="")):
        key = (r["case"], r["split"], int(r["rung"]))
        g = agg.setdefault(key, dict(case=key[0], split=key[1], rung=key[2], steps=0, pass_budget=0,
                                     pass_budget_late_not_wild=0, pass_budget_early=0, pass_budget_wild=0))
        g["steps"] += 1
        if r["reason"] != "pass_budget":
            continue
        g["pass_budget"] += 1
        rates = BC.parse_list(r["rates"])
        rp = int(r["passes"]) - 1
        k0 = int(cc["rate_from_pass"])
        t2 = [x for x in rates[k0:rp] if x is not None]
        wild = bool(t2) and max(t2) > float(cc["wild_rate"])
        if wild:
            g["pass_budget_wild"] += 1
        elif rp + 1 >= int(cc["L_min_reject_pass"]):
            g["pass_budget_late_not_wild"] += 1
        else:
            g["pass_budget_early"] += 1
    return [agg[k] for k in sorted(agg)]


def stored_dir(cfg, case, N):
    st = A(cfg)["stored_lock_runs"]
    for name in ("sweep10", "item7", "campaign7"):
        d = os.path.join(st[name], case, "N%04d" % int(N), "plain")
        if os.path.isfile(os.path.join(d, "solves.csv")):
            return name, d
    return None, None


def tables(a, cfg):
    root = os.path.join(a.out, "runs", ARM)
    J = os.path.join(a.out, "joined", ARM)
    res = dict(utc=time.strftime("%FT%TZ", time.gmtime()), runs=[], refused=[], aborted=[], not_completed=[])
    for r in all_runs(cfg):
        d = run_dir(os.path.join(a.out, "runs"), r["case"], r["N"])
        o, rec = run_checks(d, cfg, False) if os.path.isdir(d) else (False, dict(dir=d, why="no folder"))
        rec.update(case=r["case"], N=r["N"], why_run=r["why"])
        if rec.get("guard"):
            res["aborted"].append(rec)
        elif not o:
            res["not_completed"].append(rec)
        if r["why"] == "census+eval" and os.path.isfile(os.path.join(d, "summary.json")) and not rec.get("guard"):
            try:
                rec["joined_rows"] = BJ.join_one(d, os.path.join(J, r["case"], "N%04d" % r["N"], "plain"))
            except (ValueError, OSError, KeyError) as ex:
                res["refused"].append(dict(case=r["case"], N=r["N"], why=str(ex)))
        res["runs"].append(dict(case=r["case"], N=r["N"], why=r["why"], ok=o, nof=rec.get("nof"), rc=rec.get("rc"),
                                lock_ok=rec.get("lock_ok"), n_scalar_rows=rec.get("n_scalar_rows")))
    tc = table_cfg(cfg)
    r0 = BN.rungs_of
    BN.rungs_of = lambda c, flow: rungs_all(cfg, flow)            # ladder + eval rungs (ruling R6), in this process
    try:
        BN.tables(argparse.Namespace(out=a.out, solver_root=J), tc)
    finally:
        BN.rungs_of = r0
    C = os.path.join(a.out, "census")
    br = budget_rows(os.path.join(C, "steps.csv"), cfg)
    with open(os.path.join(C, "lock_budget.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(br[0].keys()) if br else ["case"])
        w.writeheader()
        w.writerows(br)
    # identity vs the stored lock runs (same lock code by sha, same case and N)
    idn = []
    os.makedirs(os.path.join(a.out, "checks", "identity"), exist_ok=True)   # BEFORE the comparisons (job 30083312:
    for r in all_runs(cfg):                                                # created after them, every bn_c3cmp raised)
        src, sd = stored_dir(cfg, r["case"], r["N"])
        d = run_dir(os.path.join(a.out, "runs"), r["case"], r["N"])
        if sd is None or not os.path.isfile(os.path.join(d, "solves.csv")):
            continue
        x = subprocess.run([PY, "-B", os.path.join(CODE, "bn_c3cmp.py"), "--herm", sd, "--bn", d, "--json",
                            os.path.join(a.out, "checks", "identity", "%s_N%04d.json" % (r["case"], r["N"]))],
                           capture_output=True, text=True)
        idn.append(dict(case=r["case"], N=r["N"], stored=src, identical=x.returncode == 0, rc=x.returncode,
                        verdict=(x.stdout.strip().splitlines() or [x.stderr.strip()[-200:]])[0][:200]))
    with open(os.path.join(C, "identity_vs_stored_lock_runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=("case", "N", "stored", "identical", "rc", "verdict"))
        w.writeheader()
        w.writerows(idn)
    cen = list(csv.DictReader(open(os.path.join(C, "census.csv"), newline="")))
    sums = all(int(x["F"]) + int(x["M"]) + int(x["S"]) + int(x["L"]) + int(x["W"]) == int(x["steps"])
               for x in cen if x["status"] == "ok")
    res.update(n_runs=len(res["runs"]), n_census_rows=len(cen), n_census_ok=sum(x["status"] == "ok" for x in cen),
               n_census_need=len(census_runs(cfg)), class_sums_ok=sums, identity=dict(
                   n=len(idn), n_identical=sum(1 for x in idn if x["identical"]),
                   differ=[(x["case"], x["N"], x["stored"]) for x in idn if not x["identical"]]),
               ref_ladder=[x for x in res["runs"] if x["why"] != "census+eval"])
    res["ok"] = bool(not res["refused"] and sums and res["identity"]["n"] > 0 and not res["identity"]["differ"]
                     and res["n_census_rows"] == res["n_census_need"])
    wjson(os.path.join(C, "aprime_checks.json"), res)
    wjson(os.path.join(a.out, "provenance.json"), provenance(cfg, dict(tables=dict(ok=res["ok"], census_rows=len(cen)))))
    say("tables: %d census rows (%d ok of %d); join refused %d; guard aborts %d; not completed %d; class sums %s; "
        "identity vs stored %d / %d -> %s" % (len(cen), res["n_census_ok"], res["n_census_need"], len(res["refused"]),
                                             len(res["aborted"]), len(res["not_completed"]), sums,
                                             res["identity"]["n_identical"], res["identity"]["n"],
                                             "OK" if res["ok"] else "CHECK FAILED"))
    return 0 if res["ok"] else 6


# ------------------------------------------------------------------------------------------------ dry
def dry(a, cfg):
    import cs
    import cs9
    okc, why = config_ok(cfg)
    okl, _rows = lock_code_ok(cfg)
    card = float(os.environ.get("CS_CARD_MIB", "46068"))
    mf = float(os.environ.get("BN_DRY_MF", "0.057"))
    n = int(A(cfg)["nproc_max"])
    pk, need, lim = cs9.packing_ok(n, mf, card)
    say("config ok %s %s; lock code (this tree) %s" % (okc, why, okl))
    say("runs: %d census+eval + %d kh0101 reference = %d; packing %d x %.3f on %.0f MiB -> %.0f (limit %.0f): %s" % (
        len(census_runs(cfg)), len(ref_runs(cfg)), len(all_runs(cfg)), n, mf, card, need, lim, "OK" if pk else "REFUSED"))
    for ph, T in (("smoke", smoke_tasks(cfg, a.out)), ("runs", runs_tasks(cfg, a.out))):
        for t in T[:6] + ([] if len(T) <= 6 else [T[-1]]):
            say("  %s %s: %s | env %s" % (ph, t.id, " ".join(os.path.basename(x) if i < 3 else x
                                                          for i, x in enumerate(t.cmd)), sorted(t.env)))
    wjson(os.path.join(a.out, "dry_plan.json"), dict(config_ok=okc, why=why, lock_code_ok=okl, runs=all_runs(cfg),
                                                     packing=dict(n=n, mf=mf, ok=pk, need=need, limit=lim)))
    return 0 if (okc and pk) else 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stage", "smoke", "runs", "vtable", "tables", "dry"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = BN.load_cfg(a.config)
    os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    if a.cmd not in ("dry",):
        okc, why = config_ok(cfg)
        if not okc:
            say("REFUSED: config %s" % why)
            return 2
    return dict(stage=stage, smoke=smoke, runs=runs, vtable=vtable, tables=tables, dry=dry)[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
