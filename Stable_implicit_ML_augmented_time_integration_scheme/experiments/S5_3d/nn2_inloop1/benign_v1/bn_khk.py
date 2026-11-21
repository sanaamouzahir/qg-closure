"""bn_khk.py -- six NEW Kelvin-Helmholtz conductions (kappa0 0.006 0.012 0.015 0.019 0.024 0.048, mirroring the TGV
multipliers; order 21 Nov), each built exactly like KH kappa0 0.0101 (bn_kh0101: cs16's twin recipe through
cs_spinguard2, cs_ltj ref, cs_prices; + the V2 price table alone) and run with LOCKED HERM only (herm_lock6 = the quintic
lock6 of sweep10 / campaign7 / item7, through bn_lock_run.py UNCHANGED) at sweep10's KH ladder (6 ... 1810) + the census
rungs (151 ... 271) + the eval rungs 320 / 640; census tables in the stage A' format (bn_aprime.table_cfg / budget_rows,
bn_census.tables, bn_census_join.join_one -- imported, never edited).  No HERMES, no comparators, no NN1.
ADDITIVE: no existing file changes.  The new labels are registered IN MEMORY in cs_case.CASES (the dict every cs16 /
hermlocked entry reads) by an import hook in each child ('entry' below) -- the same in-memory extension cs_case.extend()
does for ljc; cs_case.py on disk is unchanged and the lock's code is checked byte for byte against sweep10's manifest.
Phases (bn_khk.slurm runs them in order; each resumable: RUN/done/phase_<p>, task markers RUN/done/<task>.rc / .final):
  stage      config == build() (= bn_config_v2.json, itself == bn_v2_config.build(), + the 'khk' block); twin quintic
             lock6, use_nn1 false; the lock code == lock_code_sha256 AND every file of sweep10's CODE_SHA256_hl.txt has
             the same sha in this tree; ladder == hl_job10.LADDER_KH; labels == cs_case.label_of; none is a stock case
  spinsmoke  per case: the guarded v2 spin-up (cs_spinguard2's absolute high-k guard, step 0.9 sqrt(3)/|lambda|) from u(0),
             a few steps, in RUN/smoke_spin (never the build's root).  A failed case is dropped from every later phase
  build      per surviving case (one DAG, cs9 pool + packing check): setup (cs_spinguard2 setup: spin-up from u(0) -> t0,
             h_RK3, window) -> ref (cs_ltj ref: warm-up, RK3 h/4 over W, h/8 + h/2 legs, Richardson) -> samples (V2
             table states) ; prices (cs_prices).  A failed spin-up is REPORTED (final mark), never retried with other
             settings; its case's later tasks are skipped.  RUN/report/<case>_case.json
  smoke      per built case: ONE rung (N 160, 3 steps) through bn_lock_run (live lock settings asserted: lock6, quintic,
             exit rule, no NN1); a failing case is dropped from the ladder only.  Peak -> caps (hl_job.caps, <= 9
             processes) checked with cs9.packing_ok
  vtable     per built case: the V2 price table ALONE on the card (cs.table_tasks: cs_table at QRUNGS min / mid / max)
  ladders    per smoke-ok case: 28 runs (ladder U census U eval), longest first, packed (cs9 check); NaN guard
             (bn_herm_guard: abort, last clean state kept, never retried); an interrupted run's folder is moved aside
             (kept) before its rerun
  tables     joined scalars (census + eval rungs), bn_census.tables with classes = alt17, lock_budget.csv (budget-exit
             split), ladder.csv (every run: errors at T in both norms, rc, steps, passes), checks json
  dry        the plan, commands, env keys and packing checks printed; nothing launched
Pricing is NOT in this job: every run keeps its per-solve records (solves.csv, hl_records/hl_rec.json) and each case its
V2 table; the V2 pricing per solve is a later CPU step (hl_job price path), stated in the config.
    python -B bn_khk.py config|stage|spinsmoke|build|smoke|vtable|ladders|tables|dry --config CFG --out RUN
    <jax py> -B bn_khk.py entry SCRIPT [ARGS...]       (child: cs_case registration hook, then SCRIPT as __main__)
    <jax py> -B bn_khk.py spinone --case C --root R --steps n   (child: the guarded spin-up smoke of one case)
Exit: 0 ok; 2 refused; 4 a pool failed / nothing built; 5 smoke failed for every case; 6 a table check failed."""
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
CS16 = os.path.join(INL, "cs16")
HLD = os.path.join(S5, "hermlocked")
PY = sys.executable
ME = os.path.abspath(__file__)
ARM = "herm_lock6"
CAMP = "halves_fullT_vs_ark3_3d"
KAPPAS = (0.006, 0.012, 0.015, 0.019, 0.024, 0.048)
V2_SHA = "9a48004c281df3174cec7f1bff0b24adb8dcc1fc54a30e22d34d99dfd9adf3c1"
SWEEP10 = "/orcd/scratch/orcd/010/sanaamz/hermlocked3d/sweep10"


def label(k):
    """= cs_case.label_of('KH', k) (checked at stage)"""
    return "KHk%s_64" % repr(float(k)).replace(".", "p")


def new_cases():
    return [(label(k), float(k)) for k in KAPPAS]


# ------------------------------------------------------------------------------------------------ child entries
class _CsCaseHook(object):
    """meta-path finder: when cs_case is first imported (wherever the script's own path logic imports it), it is loaded
    by the normal finders and the new cases are added to cs_case.CASES right after its body ran -- so sys.path order
    and import order stay exactly those of `python SCRIPT`"""

    def __init__(self, cases):
        self.cases = cases

    def find_spec(self, name, path=None, target=None):
        if name != "cs_case":
            return None
        import importlib.util
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        ex0, cases = spec.loader.exec_module, self.cases

        def exec_module(mod):
            ex0(mod)
            register(mod, cases)
        spec.loader.exec_module = exec_module
        return spec


def register(CC, cases):
    """add the new KH cases to cs_case.CASES (in memory); refuses a label that disagrees with cs_case.label_of or that
    is already a stock case with another kappa0"""
    for lab, k in cases:
        if CC.label_of("KH", k) != lab:
            raise SystemExit("bn_khk: label %s != cs_case.label_of %s" % (lab, CC.label_of("KH", k)))
        old = CC.CASES.get(lab)
        if old is not None and (old.get("flow"), float(old.get("kappa0"))) != ("KH", float(k)):
            raise SystemExit("bn_khk: %s already registered as %s" % (lab, old))
        CC.CASES[lab] = dict(flow="KH", kappa0=float(k))
    os.environ["BN_KHK_REGISTERED"] = ",".join(lab for lab, _k in cases)


def install_hook():
    if "cs_case" in sys.modules:
        register(sys.modules["cs_case"], new_cases())
    else:
        sys.meta_path.insert(0, _CsCaseHook(new_cases()))


def fresh_dir():
    """an interrupted run folder (no bn_lock.json + summary.json) is moved aside, kept, before the rerun (nof would skip
    a folder whose summary is complete; hl_job10 refuses one that holds records)"""
    d = os.environ.get("BN_KHK_FRESH_DIR")
    if not d or not os.path.isdir(d):
        return None
    if os.path.isfile(os.path.join(d, "bn_lock.json")) and os.path.isfile(os.path.join(d, "summary.json")):
        return None
    dst = "%s.partial_%s_%d" % (d, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), os.getpid())
    os.rename(d, dst)
    print("[bn_khk] interrupted run folder moved aside (kept): %s" % dst, flush=True)
    return dst


def final_mark(rc, why):
    mk, on = os.environ.get("BN_FINAL_MARK"), os.environ.get("BN_FINAL_ON_RC", "")
    if mk and str(rc) in [x for x in on.split(",") if x]:
        os.makedirs(os.path.dirname(mk), exist_ok=True)
        with open(mk, "w") as fh:
            fh.write("%s: rc %s (%s) -- reported, not retried with other settings\n" % (
                time.strftime("%F %T"), rc, why))


def entry(argv):
    import runpy
    script = os.path.abspath(argv[0])
    sys.argv = [script] + list(argv[1:])
    sys.path[0] = os.path.dirname(script)                    # as `python SCRIPT` sets it
    install_hook()
    fresh_dir()
    rc = 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as ex:
        rc = ex.code if isinstance(ex.code, int) else (0 if ex.code is None else 1)
    final_mark(rc, os.path.basename(script))
    return rc


def spinone(argv):
    """the guarded v2 spin-up from u(0), --steps steps, in its own root (cs_case.spincheck under cs_spinguard2.install)"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--steps", type=int, required=True)
    a = ap.parse_args(argv)
    sys.path[0] = CS16
    install_hook()
    import cs_spinguard2 as G2
    CC = G2.CC
    CC._peak_at_exit("spinsmoke:" + a.case)
    rec = dict(case=a.case, kappa0=CC.CASES[a.case]["kappa0"], steps=a.steps, utc=time.strftime("%FT%TZ", time.gmtime()))
    try:
        G2.install()
        rc = CC.spincheck(a.case, a.root, a.steps)
        rec.update(rc=rc, guard=G2.STATE["series"][-1] if G2.STATE["series"] else None)
    except CC.ljc.Refused as ex:
        rc = 2
        rec.update(rc=2, refused=str(ex))
    rec["hf_checks"] = len(G2.STATE["series"])
    os.makedirs(a.root, exist_ok=True)
    with open(os.path.join(a.root, "%s_spinsmoke.json" % a.case), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    print("[bn_khk] spinsmoke %s rc %s (%d high-k checks)" % (a.case, rc, rec["hf_checks"]), flush=True)
    final_mark(rc, "spin-up smoke")
    return rc


# ------------------------------------------------------------------------------------------------ driver helpers
def _paths():
    for d in (CS16, HLD, CODE):
        if d not in sys.path:
            sys.path.insert(1, d)
    if SI not in sys.path:
        sys.path.append(SI)
    import cs_case as CC                                     # the driver's own cs.build_tasks / table_tasks read it
    if not all(lab in CC.CASES for lab, _k in new_cases()):
        register(CC, new_cases())


def say(m):
    print("[bn_khk %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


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


def KH(cfg):
    return cfg["khk"]


def ladder_rungs(cfg):
    k = KH(cfg)
    return sorted(set(int(x) for x in k["ref_ladder"]) | set(int(x) for x in cfg["ladders"]["KH"]) |
                  set(int(x) for x in cfg["eval_extra_rungs"]["KH"]))


def census_rungs(cfg):
    return sorted(set(int(x) for x in cfg["ladders"]["KH"]) | set(int(x) for x in cfg["eval_extra_rungs"]["KH"]))


def why_of(cfg, n):
    w = []
    if n in [int(x) for x in KH(cfg)["ref_ladder"]]:
        w.append("sweep10 ladder")
    if n in [int(x) for x in cfg["ladders"]["KH"]]:
        w.append("census")
    if n in [int(x) for x in cfg["eval_extra_rungs"]["KH"]]:
        w.append("eval")
    return "+".join(w)


def cases_cfg(cfg):
    return [(c["case"], float(c["kappa0"])) for c in KH(cfg)["cases"]]


def build_config():
    """bn_config_v2.json (bytes as parsed) + the 'khk' block; the A' keys are kept as they are (bn_lock_run checks
    twin / a_prime / use_nn1 from this file)"""
    c = json.load(open(os.path.join(CODE, "bn_config_v2.json")))
    c["khk"] = dict(
        _doc=("Six NEW KH conductions (order 21 Nov: mirror the TGV multipliers), LOCKED HERM only (herm_lock6, quintic "
              "lock6 as sweep10 / campaign7 / item7; no HERMES, no comparators, no NN1).  Each case built exactly like KH "
              "kappa0 0.0101 (bn_kh0101, commit 9cfba874): the KHr_64 setup unchanged but kappa0; spin-up FRESH from u(0) "
              "with the fixed 16-17 Nov rule (step 0.9 sqrt(3) / |lambda_max|, absolute high-k guard 5.0e-2, "
              "cs_spinguard2); t0 = 1.6003562338377446 + 48 h_RK3 and the window by the twin recipe; RK3 reference with "
              "its own Richardson estimate (cs_ltj ref); V2 price table alone.  The existing KH cases (0.003, 0.0101, "
              "0.0336) are NOT rerun."),
        base_config="bn_config_v2.json", base_config_sha256=V2_SHA,
        cases=[dict(case=lab, kappa0=k) for lab, k in new_cases()],
        flow="KH",
        ref_ladder=[6, 8, 10, 14, 20, 24, 28, 34, 40, 57, 70, 80, 90, 113, 160, 320, 640, 1280, 1810],
        ref_ladder_doc="= hl_job10.LADDER_KH, sweep10's ladder for KH kappa0 0.0336 (checked at stage)",
        spin_smoke_steps=100,
        rung_smoke=dict(N=160, max_steps=3),
        build_nproc=8,
        mf=dict(setup=0.085, ref=0.085, prices=0.1, solver_smoke=0.085, table=0.85),
        nproc_max=9,
        sweep10_code_manifest=SWEEP10 + "/CODE_SHA256_hl.txt",
        split_label="NEW",
        split_doc="the new cases carry the census split column 'NEW' (no FIT / SELECT / TEST ruling yet): C4 counts "
                  "them, C5 has no FIT rows in this table",
        pricing="LATER CPU STEP: per-solve records kept (solves.csv, hl_records/hl_rec.json) + each case's V2 table "
                "(RUN/tables/<case>__main.json); no in-run pricing (the lock jobs' rule)",
        partition="mit_preemptable",
        _mem_doc=("cs9 rule nproc x (cap x card + 512 MiB) <= 0.9 card (46068 MiB). build 8 x 0.1 -> 40952 <= 41461 "
                  "(measured kh0101 build peaks <= 2.6 GB XLA, <= 4.3 GB per process on nvidia-smi); rung smoke "
                  "<= 6 x 0.085; ladders: caps from the smoke peak (hl_job.caps, 1.8 x peak) and <= 9 processes "
                  "(KH 0.0101 pack: 4.3 GB per process, 42.1 GB card)"))
    return c


def config_text(c):
    return json.dumps(c, indent=1)


def load_cfg(p):
    _paths()
    import bn_census as BN
    return BN.load_cfg(p)


def task_env(out, case):
    return dict(LTJ_CASE_ROOT=os.path.join(out, "cases"), G10P_SRC_OUT=os.path.join(out, "ref_out"),
                G10P_SRC_WORK=os.path.join(out, "ref_work"), IL_REC_OFF="1")


def wrap(cmd):
    """[PY, -B, SCRIPT, args...] -> [PY, -B, bn_khk.py, entry, SCRIPT, args...]"""
    assert cmd[1] == "-B" and cmd[2].endswith(".py"), cmd
    return [cmd[0], "-B", ME, "entry"] + list(cmd[2:])


def run_dir(root, case, N, smoke=False):
    return os.path.join(root, ARM, case, "N%04d" % int(N), "plain" + ("_smoke" if smoke else ""))


def lock_cmd(cfg, case, N, root, max_steps=None):
    return [PY, "-B", ME, "entry", os.path.join(CODE, "bn_lock_run.py"), "run", "--config", cfg["_path"], "--case", case,
            "--N", str(int(N)), "--out-root", root] + (["--max-steps", str(int(max_steps))] if max_steps else [])


def pool(out, tasks, label_, nproc):
    _paths()
    import cs
    import cs9  # noqa: F401  (packing check + OOM retry)
    return cs.run_dag(out, tasks, nproc, label_)


def set_caps(cfg):
    m = KH(cfg)["mf"]
    os.environ.update(CS_MF_SETUP=repr(float(m["setup"])), CS_MF_REF=repr(float(m["ref"])),
                      CS_MF_PRICES=repr(float(m["prices"])), CS_MF_TABLE=repr(float(m["table"])))


def alive_cases(out, cfg, upto):
    """the cases still in the plan after the phases before `upto` (spinsmoke -> build -> smoke)"""
    cs_ = [c for c, _k in cases_cfg(cfg)]
    if upto in ("build", "smoke", "vtable", "ladders"):
        r = (rjson(os.path.join(out, "done", "spinsmoke.json"), {}) or {}).get("cases", {})
        cs_ = [c for c in cs_ if (r.get(c) or {}).get("ok")]
    if upto in ("smoke", "vtable", "ladders"):
        r = (rjson(os.path.join(out, "done", "build.json"), {}) or {}).get("cases", {})
        cs_ = [c for c in cs_ if (r.get(c) or {}).get("built")]
    if upto == "ladders":
        r = (rjson(os.path.join(out, "done", "smoke.json"), {}) or {}).get("cases", {})
        cs_ = [c for c in cs_ if (r.get(c) or {}).get("ok")]
    return cs_


# ------------------------------------------------------------------------------------------------ stage
def manifest_rows(path, root):
    rows = []
    for ln in open(path):
        if not ln.strip():
            continue
        want, rel = ln.split(None, 1)
        rel = rel.strip().lstrip("*")
        p = os.path.join(root, *rel.split("/"))
        got = None
        if os.path.isfile(p):
            import hashlib
            got = hashlib.sha256(open(p, "rb").read()).hexdigest()
        rows.append(dict(file=rel, want=want, got=got, ok=(got == want)))
    return rows


def config_ok(cfg):
    _paths()
    import bn_v2_config as VC
    why = []
    if not VC.inputs_ok():
        why.append("v1 / patch / rulings sha")
    v2 = os.path.join(CODE, "bn_config_v2.json")
    if open(v2, newline="").read() != VC.text(VC.build()):
        why.append("bn_config_v2.json != bn_v2_config.build()")
    import bn_census as BN
    if BN.sha(v2) != V2_SHA:
        why.append("bn_config_v2.json sha")
    if open(cfg["_path"], newline="").read() != config_text(build_config()):
        why.append("config != bn_khk.build_config()")
    if cfg.get("use_nn1") is not False:
        why.append("use_nn1 not false")
    if cfg["twin"].get("predictor") != "quintic_lock6" or cfg["a_prime"].get("flagset") != "lock6":
        why.append("twin not quintic lock6")
    if int(KH(cfg)["nproc_max"]) > 9:
        why.append("more than 9 processes per card")
    if cfg["classes"].get("use") != "classes_alt17":
        why.append("classes.use != classes_alt17")
    stock = {(0.003,), (0.0101,), (0.0336,)}
    if any((k,) in stock for _c, k in cases_cfg(cfg)):
        why.append("a stock KH case in the plan")
    return (not why), why


def stage(a, cfg):
    _paths()
    import bn_aprime as AP
    import cs_case as CC
    import hl_job10 as H10
    okc, why = config_ok(cfg)
    okl, rows = AP.lock_code_ok(cfg)
    man = KH(cfg)["sweep10_code_manifest"]
    mrows = manifest_rows(man, SI) if os.path.isfile(man) else []
    okm = bool(mrows) and all(r["ok"] for r in mrows)
    lad_ok = tuple(int(x) for x in KH(cfg)["ref_ladder"]) == tuple(H10.LADDER_KH)
    labs = [dict(case=c, kappa0=k, label_of=CC.label_of("KH", k), stock=c in CC.all_cases()) for c, k in cases_cfg(cfg)]
    lab_ok = all(x["label_of"] == x["case"] and not x["stock"] for x in labs)
    ok = okc and okl and okm and lad_ok and lab_ok
    rec = dict(config_ok=okc, config_why=why, lock_code_ok=okl, lock_code=rows, sweep10_manifest=man,
               sweep10_manifest_ok=okm, sweep10_files=len(mrows), sweep10_bad=[r for r in mrows if not r["ok"]],
               ladder_eq_hl_job10=lad_ok, labels=labs, labels_ok=lab_ok, n_runs_per_case=len(ladder_rungs(cfg)),
               rungs=ladder_rungs(cfg), utc=time.strftime("%FT%TZ", time.gmtime()), tree=os.environ.get("S5_CODE_ROOT"),
               job=os.environ.get("SLURM_JOB_ID"), ok=bool(ok))
    wjson(os.path.join(a.out, "checks", "stage.json"), rec)
    wjson(os.path.join(a.out, "provenance.json"), provenance(cfg))
    say("stage: config %s %s; lock code %s; sweep10 manifest %s (%d files); ladder == hl_job10 %s; labels %s -> %s" % (
        okc, why, okl, okm, len(mrows), lad_ok, lab_ok, "OK" if ok else "REFUSED"))
    return 0 if ok else 2


def provenance(cfg, extra=None):
    return dict(job_kind="6 new KH conductions, locked HERM (herm_lock6)", config=cfg["_path"],
                config_sha256=cfg["_sha256"], tree=os.environ.get("S5_CODE_ROOT"), job=os.environ.get("SLURM_JOB_ID"),
                written=time.strftime("%F %T"), cases=KH(cfg)["cases"], rungs=ladder_rungs(cfg),
                twin=dict(rules=cfg["twin"]["rules"], predictor=cfg["twin"]["predictor"], arm=ARM,
                          pass_cap=cfg["twin"]["pass_cap"]), use_nn1=cfg["use_nn1"], pricing=KH(cfg)["pricing"],
                **(extra or {}))


# ------------------------------------------------------------------------------------------------ spinsmoke
def spinsmoke_tasks(cfg, out):
    _paths()
    import cs
    root = os.path.join(out, "smoke_spin")
    T = []
    for c, _k in cases_cfg(cfg):
        tid = "spinsmoke_%s" % c
        T.append(cs.Task(tid, [PY, "-B", ME, "spinone", "--case", c, "--root", root, "--steps",
                               str(int(KH(cfg)["spin_smoke_steps"]))],
                         dict(BN_FINAL_MARK=os.path.join(out, "done", tid + ".final"), BN_FINAL_ON_RC="2"), "setup"))
    return T


def spinsmoke(a, cfg):
    _paths()
    import cs
    set_caps(cfg)
    T = spinsmoke_tasks(cfg, a.out)
    rc = pool(a.out, T, "spin-up smoke (%d cases, guarded v2 rule, a few steps from u(0))" % len(T), len(T))
    res = dict(pool_rc=rc, cases={})
    for t, (c, k) in zip(T, cases_cfg(cfg)):
        r = rjson(os.path.join(a.out, "smoke_spin", "%s_spinsmoke.json" % c), {}) or {}
        res["cases"][c] = dict(kappa0=k, ok=cs.ok(a.out, t) and r.get("rc") == 0, rec=r)
    n = sum(1 for v in res["cases"].values() if v["ok"])
    wjson(os.path.join(a.out, "done", "spinsmoke.json"), res)
    say("spinsmoke: %s" % {c: v["ok"] for c, v in res["cases"].items()})
    return 0 if n else 4


# ------------------------------------------------------------------------------------------------ build
def build_tasks(cfg, out, cases):
    _paths()
    import cs
    T = [t for t in cs.build_tasks(out, cases, 0) if t.id.split(":")[0] in ("setup", "ref", "prices", "samples")]
    for t in T:
        if t.id.startswith("setup:"):           # the KH re-build rule (bn_kh0101 / cs4): the spin-up through cs_spinguard2
            c = t.id.split(":", 1)[1]
            t.cmd = [PY, "-B", ME, "entry", os.path.join(CS16, "cs_spinguard2.py"), "setup", "--case", c, "--root",
                     cs.paths(out)["cases"]]
            t.env.update(BN_FINAL_MARK=os.path.join(out, "done", t.id + ".final"), BN_FINAL_ON_RC="2")
        else:
            t.cmd = wrap(t.cmd)
    return T


def case_summary(out, cfg, lab):
    """RUN/report/<case>_case.json: the setup record's numbers + the reference's window and Richardson estimate
    (bn_kh0101.case_summary's fields)"""
    _paths()
    import cs
    P = cs.paths(out)
    su = rjson(os.path.join(P["cases"], lab, "setup.json"), {}) or {}
    rf = rjson(os.path.join(P["ref_out"], "json", CAMP, "reference", lab + ".json"), {}) or {}
    sc = rf.get("self_convergence") or {}
    sp = su.get("spinup") or {}
    s = dict(case=lab, setup_complete=bool(su.get("complete")), kappa0=su.get("kappa0"), h_rk3=su.get("h_rk3"),
             window=su.get("window"), t0_spinup=su.get("t0"), rungs_ljc=su.get("rungs"),
             spinup=dict(steps=sp.get("n"), wall_s=sp.get("wall_s"), rule=sp.get("rule"), h_first=sp.get("h_first"),
                         h_last_measured=sp.get("h_last_measured"), rebuilds=sp.get("rebuilds")),
             hf_guard2=os.path.join(P["cases"], lab, "spinup", "adaptive_k%r" % float(su.get("kappa0") or 0),
                                    "hf_guard2.json"),
             ref_complete=bool(rf.get("complete")), ref_t0=rf.get("t0"), ref_T=rf.get("T"), ref_window=rf.get("window"),
             ref_self_convergence=sc.get("verdict"), ref_order_at_sub_end=sc.get("order_at_T"),
             ref_richardson_err_h4_at_sub_end=sc.get("richardson_err_h4_at_T"),
             ref_richardson_err_h4_extrapolated_to_T=sc.get("richardson_err_h4_extrapolated_to_T"),
             ref_rule=sc.get("rule"), ref_walls=dict(h4=rf.get("wall_h4_s"), h8=rf.get("wall_h8_s"), h2=rf.get("wall_h2_s")),
             dt={str(n): (None if not (rf.get("T") and rf.get("t0")) else (rf["T"] - rf["t0"]) / n)
                 for n in ladder_rungs(cfg)})
    g = rjson(s["hf_guard2"], {}) or {}
    ser = g.get("series") or []
    s["hf_guard2_checks"] = len(ser)
    s["hf_guard2_max"] = max((max(x.get("hf") or [0]) for x in ser), default=None)
    wjson(os.path.join(out, "report", "%s_case.json" % lab), s)
    return s


def build(a, cfg):
    cases = alive_cases(a.out, cfg, "build")
    set_caps(cfg)
    T = build_tasks(cfg, a.out, cases)
    rc = pool(a.out, T, "build of %d KH cases (setup -> ref -> samples ; prices)" % len(cases), int(KH(cfg)["build_nproc"]))
    res = dict(pool_rc=rc, cases={})
    for c in cases:
        s = case_summary(a.out, cfg, c)
        res["cases"][c] = dict(built=bool(s["setup_complete"] and s["ref_complete"]), setup=s["setup_complete"],
                               ref=s["ref_complete"], self_convergence=s["ref_self_convergence"], h_rk3=s["h_rk3"],
                               window=s["window"], ref_t0=s["ref_t0"], ref_T=s["ref_T"],
                               spinup_final=os.path.exists(os.path.join(a.out, "done", "setup:%s.final" % c)))
    for c, _k in cases_cfg(cfg):
        if c not in cases:
            res["cases"][c] = dict(built=False, why="spin-up smoke failed")
    wjson(os.path.join(a.out, "done", "build.json"), res)
    say("build: pool rc %d; %s" % (rc, {c: (v["built"], v.get("self_convergence")) for c, v in res["cases"].items()}))
    return 0 if any(v["built"] for v in res["cases"].values()) else 4


# ------------------------------------------------------------------------------------------------ smoke (1 rung)
def smoke_tasks(cfg, out, cases):
    _paths()
    import cs
    sm = KH(cfg)["rung_smoke"]
    root = os.path.join(out, "smoke")
    T = []
    for c in cases:
        tid = "smoke_%s_N%04d" % (c, sm["N"])
        d = run_dir(root, c, sm["N"], True)
        T.append(cs.Task(tid, lock_cmd(cfg, c, sm["N"], root, sm["max_steps"]),
                         dict(task_env(out, c), BN_FINAL_MARK=os.path.join(out, "done", tid + ".final"),
                              BN_KHK_FRESH_DIR=d), "solver",
                         done=lambda d=d: os.path.isfile(os.path.join(d, "bn_lock.json")) and
                         os.path.isfile(os.path.join(d, "summary.json"))))
    return T


def clean_parent_env():
    for k in ("G10P_PRICE_ROOT", "LTJ_CASE_ROOT", "HL_PRICE_TABLE", "G10P_SRC_OUT", "G10P_SRC_WORK"):
        os.environ.pop(k, None)


def smoke(a, cfg):
    _paths()
    import bn_aprime as AP
    import bn_census_join as BJ
    import cs9
    import hl_job as J
    cases = alive_cases(a.out, cfg, "smoke")
    clean_parent_env()
    os.environ["CS_MF_SOLVER"] = repr(float(KH(cfg)["mf"]["solver_smoke"]))
    sm = KH(cfg)["rung_smoke"]
    T = smoke_tasks(cfg, a.out, cases)
    rc = pool(a.out, T, "rung smoke (N %d, %d steps) of %d cases" % (sm["N"], sm["max_steps"], len(T)), max(1, len(T)))
    res = dict(pool_rc=rc, cases={})
    for c in cases:
        d = run_dir(os.path.join(a.out, "smoke"), c, sm["N"], True)
        o, r = AP.run_checks(d, cfg, True)
        try:
            r["joined_rows"] = BJ.join_one(d, os.path.join(a.out, "smoke_joined", c, "N%04d" % sm["N"], "plain"))
            r["join_ok"] = r["joined_rows"] == r["n_scalar_rows"]
        except (ValueError, OSError, KeyError) as ex:
            r["join_ok"], r["join_err"] = False, str(ex)
        r["ok"] = bool(o and r["join_ok"])
        res["cases"][c] = r
    peaks = [r["peak_bytes"] for r in res["cases"].values() if r.get("ok") and r.get("peak_bytes")]
    res["peak_bytes"] = max(peaks) if peaks else None
    ok = any(r["ok"] for r in res["cases"].values())
    if ok and res["peak_bytes"]:
        os.environ["HL_NPROC_MAX"] = str(int(KH(cfg)["nproc_max"]))
        card = cs9.card_mib()
        mf, nproc = J.caps(res["peak_bytes"], card)
        nproc = min(nproc, int(KH(cfg)["nproc_max"]))
        pk, need, lim = cs9.packing_ok(nproc, mf, card)
        res.update(card_mib=card, mf=mf, nproc=nproc, packing=dict(ok=pk, need_mib=need, limit_mib=lim))
        ok = ok and pk
    else:
        ok = False
    res["ok"] = bool(ok)
    wjson(os.path.join(a.out, "done", "smoke.json"), res)
    say("smoke: %s; peak %s -> caps %s x %s -> %s" % ({c: r["ok"] for c, r in res["cases"].items()}, res["peak_bytes"],
                                                     res.get("nproc"), res.get("mf"), "OK" if ok else "FAIL"))
    return 0 if ok else 5


# ------------------------------------------------------------------------------------------------ vtable
def vtable_tasks(cfg, out, cases):
    _paths()
    import cs
    T = cs.table_tasks(out, cases)
    for t in T:
        t.cmd = wrap(t.cmd)
    return T


def vtable(a, cfg):
    cases = alive_cases(a.out, cfg, "vtable")
    set_caps(cfg)
    T = vtable_tasks(cfg, a.out, cases)
    rc = pool(a.out, T, "V2 price tables, ALONE on the card (%d cases)" % len(T), 1)
    res = dict(pool_rc=rc, cases={})
    for c in cases:
        p = os.path.join(a.out, "tables", "%s__main.json" % c)
        res["cases"][c] = dict(table=p, complete=bool((rjson(p, {}) or {}).get("complete")))
    wjson(os.path.join(a.out, "done", "vtable.json"), res)
    say("vtable: %s" % {c: v["complete"] for c, v in res["cases"].items()})
    return 0 if all(v["complete"] for v in res["cases"].values()) else 4


# ------------------------------------------------------------------------------------------------ ladders
def ladder_tasks(cfg, out, cases):
    _paths()
    import cs
    root = os.path.join(out, "runs")
    T = []
    for c in cases:
        W = float((rjson(os.path.join(out, "cases", c, "setup.json"), {}) or {}).get("window") or 1916)
        for n in ladder_rungs(cfg):
            d = run_dir(root, c, n)
            tid = "lad_%s_N%04d" % (c, n)
            T.append(cs.Task(tid, lock_cmd(cfg, c, n, root),
                             dict(task_env(out, c), BN_FINAL_MARK=os.path.join(out, "done", tid + ".final"),
                                  BN_KHK_FRESH_DIR=d), "solver", (), float(n) * W / 1916.0,
                             done=lambda d=d: os.path.isfile(os.path.join(d, "bn_lock.json")) and
                             os.path.isfile(os.path.join(d, "summary.json"))))
    return T


def ladders(a, cfg):
    sm = rjson(os.path.join(a.out, "done", "smoke.json"), {}) or {}
    if not sm.get("ok"):
        say("ladders: REFUSED (smoke not ok)")
        return 2
    cases = alive_cases(a.out, cfg, "ladders")
    clean_parent_env()
    os.environ["CS_MF_SOLVER"] = "%.3f" % float(sm["mf"])
    T = ladder_tasks(cfg, a.out, cases)
    rc = pool(a.out, T, "locked HERM ladders, %d cases x %d rungs = %d runs" % (len(cases), len(ladder_rungs(cfg)), len(T)),
              int(sm["nproc"]))
    return 0 if rc == 0 else 4


# ------------------------------------------------------------------------------------------------ tables
LADDER_COLS = ("case", "kappa0", "N", "why", "dt", "status", "nof", "rc", "lock_ok", "guard_abort", "n_steps",
               "passes_total", "passes_per_step", "err_T_rel_l2", "err_T_scheme_norm", "reference_floor_rel_l2",
               "reference_floor_scheme_norm", "t_end", "T", "wall_s", "run_dir")


def ladder_rows(cfg, out):
    _paths()
    import hl_job as J
    rows = []
    for c, k in cases_cfg(cfg):
        for n in ladder_rungs(cfg):
            d = run_dir(os.path.join(out, "runs"), c, n)
            sm = rjson(os.path.join(d, "summary.json"), {}) or {}
            rw = rjson(os.path.join(d, "row.json"), {}) or {}
            lk = rjson(os.path.join(d, "bn_lock.json"), {}) or {}
            guard = os.path.isfile(os.path.join(d, "bn_guard.json"))
            if not os.path.isdir(d):
                st = "not run"
            elif guard:
                st = "NaN guard abort"
            elif not sm:
                st = "not completed"
            else:
                st = "ok" if J.nof_accept(d, None)[0] else "solver did not complete"
            fl = (rw.get("reference") or {}).get("own_error_at_T") or {}
            rows.append(dict(case=c, kappa0=k, N=n, why=why_of(cfg, n), dt=rw.get("dt"), status=st,
                             nof=J.nof_accept(d, None)[1] if sm else None, rc=sm.get("rc"), lock_ok=lk.get("ok"),
                             guard_abort=guard, n_steps=sm.get("n_steps"), passes_total=sm.get("passes_total"),
                             passes_per_step=sm.get("passes_per_step"), err_T_rel_l2=rw.get("err_T_rel_l2"),
                             err_T_scheme_norm=rw.get("err_T_scheme_norm"),
                             reference_floor_rel_l2=fl.get("rel_l2") if isinstance(fl, dict) else fl,
                             reference_floor_scheme_norm=fl.get("scheme_norm") if isinstance(fl, dict) else None,
                             t_end=rw.get("t_end"), T=rw.get("T"), wall_s=rw.get("wall_s") or rw.get("wall_measure_s"),
                             run_dir=d))
    return rows


def tables(a, cfg):
    _paths()
    import argparse
    import csv
    import bn_aprime as AP
    import bn_census as BN
    import bn_census_join as BJ
    C = os.path.join(a.out, "census")
    os.makedirs(C, exist_ok=True)
    J = os.path.join(a.out, "joined", ARM)
    res = dict(utc=time.strftime("%FT%TZ", time.gmtime()), joined=[], refused=[], aborted=[], missing=[])
    for c, _k in cases_cfg(cfg):
        for n in census_rungs(cfg):
            d = run_dir(os.path.join(a.out, "runs"), c, n)
            if os.path.isfile(os.path.join(d, "bn_guard.json")):
                res["aborted"].append(dict(case=c, N=n))
                continue
            if not os.path.isfile(os.path.join(d, "summary.json")):
                res["missing"].append(dict(case=c, N=n))
                continue
            try:
                res["joined"].append(dict(case=c, N=n, rows=BJ.join_one(d, os.path.join(J, c, "N%04d" % n, "plain"))))
            except (ValueError, OSError, KeyError) as ex:
                res["refused"].append(dict(case=c, N=n, why=str(ex)))
    tc = AP.table_cfg(cfg)
    lab = KH(cfg)["split_label"]
    c0, r0 = BN.cases_of, BN.rungs_of
    BN.cases_of = lambda _c: [(c, "KH", k, lab, True) for c, k in cases_cfg(cfg)]
    BN.rungs_of = lambda _c, flow: census_rungs(cfg)
    try:
        BN.tables(argparse.Namespace(out=a.out, solver_root=J), tc)
    finally:
        BN.cases_of, BN.rungs_of = c0, r0
    br = AP.budget_rows(os.path.join(C, "steps.csv"), cfg)
    with open(os.path.join(C, "lock_budget.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(br[0].keys()) if br else ["case"])
        w.writeheader()
        w.writerows(br)
    lr = ladder_rows(cfg, a.out)
    with open(os.path.join(C, "ladder.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LADDER_COLS)
        w.writeheader()
        w.writerows(lr)
    cen = list(csv.DictReader(open(os.path.join(C, "census.csv"), newline="")))
    sums = all(int(x["F"]) + int(x["M"]) + int(x["S"]) + int(x["L"]) + int(x["W"]) == int(x["steps"]) and
               int(x["alt17_F"]) + int(x["alt17_M"]) + int(x["alt17_S"]) + int(x["alt17_L"]) + int(x["alt17_W"]) ==
               int(x["steps"]) for x in cen if x["status"] == "ok")
    res.update(n_census_rows=len(cen), n_census_ok=sum(x["status"] == "ok" for x in cen),
               n_census_need=len(cases_cfg(cfg)) * len(census_rungs(cfg)), class_sums_ok=sums,
               ladder=dict(n=len(lr), by_status={s: sum(1 for r in lr if r["status"] == s) for s in
                                                 sorted(set(r["status"] for r in lr))}),
               cases={c: case_summary(a.out, cfg, c) for c, _k in cases_cfg(cfg)})
    res["ok"] = bool(not res["refused"] and sums and res["n_census_rows"] == res["n_census_need"])
    wjson(os.path.join(C, "khk_checks.json"), res)
    wjson(os.path.join(a.out, "provenance.json"), provenance(cfg, dict(tables=dict(ok=res["ok"], census_rows=len(cen)))))
    say("tables: %d census rows (%d ok of %d); joined %d, refused %d, guard aborts %d, missing %d; class sums %s; "
        "ladder %s -> %s" % (len(cen), res["n_census_ok"], res["n_census_need"], len(res["joined"]), len(res["refused"]),
                             len(res["aborted"]), len(res["missing"]), sums, res["ladder"]["by_status"],
                             "OK" if res["ok"] else "CHECK FAILED"))
    return 0 if res["ok"] else 6


# ------------------------------------------------------------------------------------------------ dry
def dry(a, cfg):
    _paths()
    import cs
    import cs9
    okc, why = config_ok(cfg)
    card = float(os.environ.get("CS_CARD_MIB", "46068"))
    set_caps(cfg)
    cases = [c for c, _k in cases_cfg(cfg)]
    plan, ok = [], okc
    mf_l = float(os.environ.get("BN_DRY_MF", "0.057"))
    for ph, T, npr in (("spinsmoke", spinsmoke_tasks(cfg, a.out), len(cases)),
                       ("build", build_tasks(cfg, a.out, cases), int(KH(cfg)["build_nproc"])),
                       ("smoke", smoke_tasks(cfg, a.out, cases), len(cases)),
                       ("vtable", vtable_tasks(cfg, a.out, cases), 1),
                       ("ladders", ladder_tasks(cfg, a.out, cases), int(KH(cfg)["nproc_max"]))):
        for kind in sorted(set(t.kind for t in T)):
            cap = {"smoke": float(KH(cfg)["mf"]["solver_smoke"]), "ladders": mf_l}.get(ph, None) or float(cs.mf(kind))
            pk, need, lim = cs9.packing_ok(npr if npr > 1 else 1, cap, card)
            say("%s: %d tasks, packing %d x cap %.3f (%s) on %.0f MiB -> %.0f MiB (limit %.0f): %s" % (
                ph, len(T), npr, cap, kind, card, need, lim, "OK" if pk else "REFUSED"))
            plan.append(dict(phase=ph, kind=kind, n_tasks=len(T), nproc=npr, cap=cap, need_mib=need, limit_mib=lim, ok=pk))
            ok = ok and pk
        for t in T[:3] + ([T[-1]] if len(T) > 3 else []):
            say("  %s [%s, deps %s] %s | env %s" % (t.id, t.kind, t.deps, " ".join(
                os.path.basename(x) if i < 5 else x for i, x in enumerate(t.cmd)), sorted(t.env)))
    say("config ok %s %s; %d cases x %d rungs = %d ladder runs" % (okc, why, len(cases), len(ladder_rungs(cfg)),
                                                                   len(cases) * len(ladder_rungs(cfg))))
    wjson(os.path.join(a.out, "dry_plan.json"), dict(config_ok=okc, why=why, packing=plan, rungs=ladder_rungs(cfg),
                                                     cases=KH(cfg)["cases"], ok=bool(ok)))
    return 0 if ok else 2


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "entry":
        return entry(argv[1:])
    if argv and argv[0] == "spinone":
        return spinone(argv[1:])
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("config", "stage", "spinsmoke", "build", "smoke", "vtable", "ladders", "tables", "dry"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "config":
        with open(a.config, "w", newline="") as fh:
            fh.write(config_text(build_config()))
        print("wrote %s" % a.config)
        return 0
    if not a.out:
        raise SystemExit("--out is required")
    cfg = load_cfg(a.config)
    os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    if a.cmd != "dry":
        okc, why = config_ok(cfg)
        if not okc:
            say("REFUSED: config %s" % why)
            return 2
    return dict(stage=stage, spinsmoke=spinsmoke, build=build, smoke=smoke, vtable=vtable, ladders=ladders,
                tables=tables, dry=dry)[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
