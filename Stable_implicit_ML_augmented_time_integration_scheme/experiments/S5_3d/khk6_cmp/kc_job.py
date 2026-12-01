"""kc_job.py -- the comparators RK3 / RK4 / ARK3 / ARK4 on the six new KH conductions (kappa0 0.006 0.012 0.015 0.019
0.024 0.048; cases KHk0p006_64 .. KHk0p048_64, built and run with locked HERM by job 29901526, RUN khk6_1, priced by job
30083739), so they get the same HERM-vs-competitors comparison as the TGV sweep (cmp20) and the JAX-Fluids HIT census.
ONE ORCD GPU job (kc_job.slurm, mit_normal_gpu, one L40S, requeue on).  No jax in this process: every GPU step is a
child, packed by cs.py's pool under cs9's card check.  Each phase is resumable (RUN/done/phase_<p>.json; tasks by their
own markers).
ADDITIVE, nothing re-derived: the comparator path is cmp20's, UNCHANGED (cmp20_cmp run / dry = wp16's wp_cmp / foc
runners + the absolute instability guard; cmp20_table = wp_table's rcs V2 ARK families; cmp20_price.price_new /
cost_at = the pricing and envelope rule of the TGV sweep delivery), every child launched through bn_khk.py's 'entry'
(the six labels registered in cs_case.CASES in memory, exactly as their HERM runs were).  The ladder rule is cmp20_plan's
(KH order model; RK search + band + order ladder) applied to the six cases.  khk6_1 is READ ONLY: its cases / reference /
ref_work are read in place (as cmp20 read cs16 run_1); its tables, sample states, case reports and the priced HERM
table are copied in sha-checked; a size + mtime listing of every khk6_1 input folder is taken at stage and compared at
the end (inputs_untouched).
Phases:
  stage   (CPU) pinned shas of the six V2 main tables, setup records, reference records, case reports, the priced HERM
          runs_by_rung.csv / envelope_targets.csv; copies into RUN/inputs + RUN/work/samples (4W-named states); W / h_RK3
          from the setup records == the pins; the lock audit of all 168 HERM run records (bn_lock.json: flags ==
          FLAGS_LOCK6, quintic, exit rule installed, B 19, start_tol 3e-10, no NN1); the khk6_1 listing
  plan    (CPU) RUN/plan.json in cmp20's format (group cs16)
  smoke   (GPU) cmp20_cmp dry, 6 steps: RK3 / RK4 / ARK3 / ARK4 on the stiffest case (kappa0 0.048) + ARK3 / ARK4 on the
          mildest (0.006): finite, per-solve check, every charged key priced by the case's OWN V2 main table, guard live;
          + a dry ARK table (cmp20_table) on kappa0 0.048.  Peak -> caps (hl_job.caps, <= 9 processes, cs9 packing)
  runs    (GPU) every plan task (RK searches, ARK rungs, ARK extensions after their rungs), longest first, packed
  vtable  (GPU) per case ALONE (cap 0.90): the ARK3 / ARK4 families at every completed ARK rung (cmp20_table)
  deliver (CPU) kc_tables.py -> RUN/deliver/kh_six_comparators_<date>/
  dry     (laptop / login) the plan from the pinned W / h_RK3, counts, wall and packing estimate; nothing launched
    python -B kc_job.py stage|plan|smoke|runs|vtable|deliver|dry --out RUN
Exit: 0 ok; 2 refused; 3 smoke failed; 4 a table failed; 6 a delivery check failed."""
import argparse
import json
import math
import os
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
CS16 = os.path.join(S5, "nn2_inloop1", "cs16")
WP16 = os.path.join(S5, "nn2_inloop1", "wp16")
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
CMP20 = os.path.join(S5, "cmp20")
HLD = os.path.join(S5, "hermlocked")
for _d in (HLD, CS16, WP16, CMP20, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import cmp20_plan as CPL  # noqa: E402  (pure python: the KH order model, the explicit rule, targets, caps)

PY = sys.executable
BNK = os.path.join(BNV, "bn_khk.py")
KHK = "/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1"
CAMP = "halves_fullT_vs_ark3_3d"
CASES = ("KHk0p006_64", "KHk0p012_64", "KHk0p015_64", "KHk0p019_64", "KHk0p024_64", "KHk0p048_64")
KAPPA = dict(zip(CASES, (0.006, 0.012, 0.015, 0.019, 0.024, 0.048)))
# pinned from the delivered copies (Downloads/kh_six_conductions_20261121, = the ORCD copies by sha, checked 23 Nov)
W_PIN = dict(zip(CASES, (1370, 2204, 2800, 3618, 4668, 10005)))
H_PIN = dict(zip(CASES, (0.0005597689834205025, 0.0003479260120280882, 0.00027388597830667316, 0.00021199632460221785,
                         0.0001642977545565972, 7.665503481434584e-05)))
TABLE_SHA = dict(zip(CASES, ("187666941c5045e456b682d7edf16648a006496f0b3976a2b05289a90d0c74d7",
                             "1726cdd20a7cd2cd48e0a6d0cf13b3276abf8419823c2b0c2ae86bb9de51f7e5",
                             "3f97d9fd40de2cad9108ff830ed6ab24304aa9ceac171ed04c80c15c721ed277",
                             "ba6787c00e192ed62aa6c0a00abf79e355a31980ef56484e5376139cb941be58",
                             "e773ac806ea0d8cc2a2db98a693e3fe6d91af2016f136ce50dcd8464318a4a61",
                             "a7bdcfbb2809af6194a154893bd81ad79d88365a4793860b4055d6d63631b7ef")))
SETUP_SHA = dict(zip(CASES, ("5f11b127074937703ed1605a9a4b8b9e1750ec39b04d8ef9520518dad258e4d7",
                             "7f5eeb3cba3ae3a273172c956bbc3a6b97aba88353e58901f8ba6256b146838d",
                             "789a982234434a94ecc13bb04a564cfde38cd3dbed406fff1fc57772c1f68bf9",
                             "e2e0153c00a4afeb2a4297fe414f3d614708ffea14334da1288b8616a33f8d46",
                             "ee0bf93dba521e3e7f7aae892a19070f455e463f1e2676d71c62e6a50ff056bc",
                             "4e7b250c859ea6aa0c0bfa73f2878fa4f5783cc068b0454df2ea6d7c6b2b455e")))
REF_SHA = dict(zip(CASES, ("fc9f01317bdddc14a87788c00c638a7538344d12b333f88ae1ca8f742a0c19f9",
                           "83e2e066bc3129fccd478f0b4227340d61be6e5729ce2d9bed6e08135c718f9d",
                           "5df69d2340095cab01c2d204fefe5689100d3c23499e0e802e21401d087f181c",
                           "eed883fd3a2364c5ce65be0356c58fa41dac998c5c1ab894770ca6b4fb23ad30",
                           "efd9cd67ebe0aafa06736841f4ca040e2989f015cb62c0b3bc83a64c6ddce812",
                           "20c5926f09137e0ba48d9f79430a8ce4f73fe0cb31ed25cc068a23813ba8977f")))
CASEREP_SHA = dict(zip(CASES, ("1209f96371d6c9995f178337c5f8dceeeacc3eb207386578186b229fe2598890",
                               "15805c7446cda67c7a384bd90515bd054164ce04a3bec7d7be7eafd2d4a438bb",
                               "137c582b174ef4ce869f863b0e73ee61d60b630eb3f477178e3eac16cf87a7e5",
                               "be42a8499827cc9579fd5a5242765ff89eb4ab4abf77eca991ffd28adf80c28b",
                               "440895c1b6ea6f63a0e3facd7b5c55f997b0d366ad296f2fa865bafc0af1c640",
                               "871b915c7d577a3c76ad5e0ef306c14e5717131ca3b1075741a1b4d8f7da1cdc")))
HERM_FILES = {"runs_by_rung.csv": "d3fecb2c39dfd5f1ea938eacbc8f8b2d45be6027276c5fb2ecde4ab10f3bfa06",
              "envelope_targets.csv": "6eb5bb6f7dc9bcfdfe62705be46d2b6f5d48724d49a3fe4e6ffbb5918bb6a58a",
              "cross_checks.json": "83ff3c58bce1c4aa7a4e99dbb15d6241a9316def991cff260bd1c95dad07301d"}
HERM_N_RUNS = 168
LOCK_WANT = dict(flags_are_lock6=True, pred="quintic", exit_installed=True, budget=19, start_tol=3e-10, use_nn1=False,
                 nn1_used=False)
STIFF, MILD = "KHk0p048_64", "KHk0p006_64"
SMOKE = ((STIFF, "rk3", "cold"), (STIFF, "rk4", "cold"), (STIFF, "ark3", "warm"), (STIFF, "ark4", "warm"),
         (MILD, "ark3", "warm"), (MILD, "ark4", "warm"))
SMOKE_STEPS = 6
NPROC_MAX = 9
TABLE_MF = "0.90"                     # cmp20_job2's fix: the largest cap cs9 accepts for a task alone
# measured shared-card walls per step (s), KH kappa0 0.0336 in cmp20 run_2 (N#####_wp.json wall_task_s / N, ~9 processes):
# RK3 0.11, RK4 0.12, ARK3 warm 1.13, ARK4 warm 1.29 (largest); x KAPPA_WALL margin for the stiffer cases (more GMRES)
STEP_S = {"rk3": 0.11, "rk4": 0.12, "ark3": 1.13, "ark4": 1.29}
KAPPA_WALL = 1.3


def say(m):
    print("[kc_job %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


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


def copy_checked(src, dst, want=None):
    """copy src -> dst (atomic), sha(dst) == sha(src) (== want when given); an existing dst with the right sha is kept"""
    import shutil
    if not os.path.isfile(src):
        return False
    s = sha(src)
    if want and s != want:
        return False
    if os.path.isfile(dst) and sha(dst) == s:
        return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    t = dst + ".tmp.%d" % os.getpid()
    shutil.copyfile(src, t)
    os.replace(t, dst)
    return sha(dst) == s


# ------------------------------------------------------------------------------------------------ paths / env
def P(out):
    return dict(inputs=os.path.join(out, "inputs"), tables_in=os.path.join(out, "inputs", "tables"),
                work=os.path.join(out, "work"), plan=os.path.join(out, "plan.json"), checks=os.path.join(out, "checks"),
                smoke=os.path.join(out, "smoke"), tables=os.path.join(out, "tables"), cmp=os.path.join(out, "cmp"))


def ref_record(c, root=KHK):
    return os.path.join(root, "ref_out", "json", CAMP, "reference", c + ".json")


def case_env(c=None):
    """the child's case roots = khk6_1's (read only; as cmp20 read cs16 run_1); in-run pricing off"""
    return dict(LTJ_CASE_ROOT=os.path.join(KHK, "cases"), G10P_SRC_OUT=os.path.join(KHK, "ref_out"),
                G10P_SRC_WORK=os.path.join(KHK, "ref_work"), IL_REC_OFF="1")


def clean_parent_env():
    for k in ("G10P_PRICE_ROOT", "LTJ_CASE_ROOT", "HL_PRICE_TABLE", "LTJ_DUMP", "LTJ_MON", "FOC_LASTFIELD", "LTJ_JOB",
              "G10P_SRC_OUT", "G10P_SRC_WORK", "BN_FINAL_MARK", "BN_KHK_FRESH_DIR"):
        os.environ.pop(k, None)


def entry(script, *args):
    """a child through bn_khk.py's entry (the six labels registered in cs_case.CASES in memory, then SCRIPT as __main__)"""
    return [PY, "-B", BNK, "entry", script] + [str(x) for x in args]


def done_phase(out, name, rec):
    wjson(os.path.join(out, "done", "phase_%s.json" % name), dict(rec, utc=time.strftime("%FT%TZ", time.gmtime()),
                                                                 job=os.environ.get("SLURM_JOB_ID"),
                                                                 tree=os.environ.get("KC_TREE")))


def phase_ok(out, name):
    return bool((rjson(os.path.join(out, "done", "phase_%s.json" % name), {}) or {}).get("ok"))


def need(out, *names):
    miss = [n for n in names if not phase_ok(out, n)]
    if miss:
        raise SystemExit("kc_job: REFUSED: phase(s) %s not ok" % miss)


def pool(out, tasks, label, nproc):
    import cs
    import cs9  # noqa: F401  (packing check vs the card + OOM-aware retries, patches cs)
    nproc = max(1, min(int(nproc), len(tasks) or 1))
    return cs.run_dag(out, tasks, nproc, label)


# ------------------------------------------------------------------------------------------------ stage
def listing(root=KHK, subs=("cases", "ref_out", "ref_work", "tables", "work/samples", "report", "price_hl/khk_priced")):
    """{relpath: [size, mtime_ns]} of every file under khk6_1's input folders (the read-only audit)"""
    out = {}
    for s in subs:
        base = os.path.join(root, s)
        for r, _d, fs in os.walk(base):
            for f in fs:
                p = os.path.join(r, f)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                out[os.path.relpath(p, root)] = [st.st_size, st.st_mtime_ns]
    return out


def flags_lock6(path=os.path.join(SI, "integrators", "scheme", "hermlocked.py")):
    """hermlocked.FLAGS_LOCK6 evaluated from the module's own source (its FLAGS / FLAGS_TODAY / FLAGS_LOCK6 assignments,
    in order) without importing it (the import pulls rhem3 -> jax into this no-jax process)"""
    import ast
    src = open(path).read()
    ns = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and \
                node.targets[0].id in ("FLAGS", "FLAGS_TODAY", "FLAGS_LOCK6"):
            ns[node.targets[0].id] = eval(compile(ast.Expression(node.value), path, "eval"), {"dict": dict}, ns)
    return dict(ns["FLAGS_LOCK6"])


def lock_audit(root=KHK):
    """every HERM run record of khk6_1 (bn_lock.json, interrupted *.partial_* folders excluded) against LOCK_WANT and
    hermlocked.FLAGS_LOCK6 (from the deployed tree's source)"""
    want_flags = flags_lock6()
    rows, bad = [], []
    base = os.path.join(root, "runs", "herm_lock6")
    for c in CASES:
        d = os.path.join(base, c)
        for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            f = os.path.join(d, n, "plain", "bn_lock.json")
            if ".partial_" in n or not os.path.isfile(f):
                continue
            r = rjson(f, {}) or {}
            why = [k for k, v in LOCK_WANT.items() if r.get(k) != v]
            if dict(r.get("flags") or {}) != want_flags:
                why.append("flags != FLAGS_LOCK6")
            rows.append(dict(case=c, N=n, ok=not why, why=why))
            if why:
                bad.append(rows[-1])
    return dict(n=len(rows), n_ok=sum(1 for r in rows if r["ok"]), bad=bad, want=LOCK_WANT, flags_lock6=want_flags,
                ok=(len(rows) == HERM_N_RUNS and not bad),
                rule="bn_lock.json of every HERM run (bn_lock_run's own live-settings record) vs FLAGS_LOCK6 + B 19, "
                     "start_tol 3e-10, quintic, exit rule installed, no NN1; theta 0.1, floor 3e-10 nu and the dt/32 "
                     "halving depth are code constants of hermlocked.py / rhem3.py, whose shas khk6_1's staging checked "
                     "against sweep10's manifest")


def stage(a):
    p = P(a.out)
    res, ok = dict(cases={}, herm={}), True
    for c in CASES:
        r = dict()
        r["table"] = copy_checked(os.path.join(KHK, "tables", "%s__main.json" % c),
                                  os.path.join(p["tables_in"], "%s__main.json" % c), TABLE_SHA[c])
        r["setup"] = copy_checked(os.path.join(KHK, "cases", c, "setup.json"),
                                  os.path.join(p["inputs"], "cases", c, "setup.json"), SETUP_SHA[c])
        r["reference"] = copy_checked(ref_record(c), os.path.join(p["inputs"], "reference", c + ".json"), REF_SHA[c])
        r["case_report"] = copy_checked(os.path.join(KHK, "report", "%s_case.json" % c),
                                        os.path.join(p["inputs"], "report", "%s_case.json" % c), CASEREP_SHA[c])
        s = rjson(os.path.join(p["inputs"], "cases", c, "setup.json"), {}) or {}
        r["W"], r["h_rk3"] = s.get("window"), s.get("h_rk3")
        r["W_h_pinned"] = (r["W"] == W_PIN[c] and r["h_rk3"] == H_PIN[c] and bool(s.get("complete")))
        src = os.path.join(KHK, "work", "samples", c)
        want_n = 4 * W_PIN[c]
        files = sorted(f for f in os.listdir(src) if f.endswith(".npy")) if os.path.isdir(src) else []
        names_ok = len(files) == 3 and all(f.endswith("_of_%d.npy" % want_n) for f in files)
        cl = [copy_checked(os.path.join(src, f), os.path.join(p["work"], "samples", c, f)) for f in files]
        r["samples"] = dict(files=files, n_gen=want_n, ok=bool(names_ok and all(cl)))
        r["ok"] = bool(r["table"] and r["setup"] and r["reference"] and r["case_report"] and r["W_h_pinned"] and
                       r["samples"]["ok"])
        res["cases"][c] = r
        ok = ok and r["ok"]
    for f, want in HERM_FILES.items():
        res["herm"][f] = copy_checked(os.path.join(KHK, "price_hl", "khk_priced", f), os.path.join(p["inputs"], "herm", f),
                                      want)
        ok = ok and res["herm"][f]
    la = lock_audit()
    wjson(os.path.join(p["checks"], "herm_lock_audit.json"), la)
    res["herm_lock_audit"] = dict(n=la["n"], n_ok=la["n_ok"], ok=la["ok"])
    ok = ok and la["ok"]
    if not os.path.isfile(os.path.join(p["checks"], "khk6_listing_stage.json")):
        wjson(os.path.join(p["checks"], "khk6_listing_stage.json"), listing())
    with open(os.path.join(a.out, "STAGED_SHA256.txt"), "w") as fh:
        for root in (p["inputs"], os.path.join(p["work"], "samples")):
            for r_, _d, fs in os.walk(root):
                for f in sorted(fs):
                    q = os.path.join(r_, f)
                    fh.write("%s  %s\n" % (sha(q), os.path.relpath(q, a.out)))
    res["ok"] = bool(ok)
    wjson(os.path.join(p["checks"], "stage.json"), res)
    say("stage %s: %s; HERM files %s; lock audit %d/%d" % ("OK" if ok else "REFUSED", {c: v["ok"] for c, v in
                                                                                      res["cases"].items()},
                                                           res["herm"], la["n_ok"], la["n"]))
    if ok:
        done_phase(a.out, "stage", dict(ok=True))
    return 0 if ok else 2


# ------------------------------------------------------------------------------------------------ plan (pure)
def floors(rep):
    """the reference's own Richardson error at T (both norms) from the case report (README's build table)"""
    f = (rep or {}).get("ref_richardson_err_h4_extrapolated_to_T") or {}
    return f.get("rel_l2"), f.get("scheme_norm")


def est_wall(scheme, kappa0, steps):
    return steps * STEP_S[scheme] * (KAPPA_WALL if kappa0 > 0.0336 else 1.0)


def make_plan(case_info):
    """cmp20_plan's rule on the six cases: RK3 / RK4 stability search from N = W / DT_LIM_GUESS, band x1.01 x1.03,
    ladder x1.5^k until both norms <= FLOOR_STOP; ARK3 / ARK4 6 warm rungs from the KH order model (ark_ladder) +
    the extension task (finer x1.4 max 2, coarser /1.3 max 2, caps NCAP).  case_info: {case: (W, h, floor_rel, floor_sn)}"""
    cases, tasks = {}, []
    for c in CASES:
        W, h, fr, fs = case_info[c]
        k = KAPPA[c]
        flo = max(x for x in (fr, fs) if x is not None) if (fr is not None or fs is not None) else None
        cases[c] = dict(group="cs16", flow="KH", kappa0=k, W=int(W), h=float(h), floor=flo, floor_rel_l2=fr,
                        floor_scheme=fs)
        for sch in ("rk3", "rk4"):
            st = CPL.explicit_steps(W, sch)
            tasks.append(dict(id="%s__%s" % (sch, c), kind="explicit", case=c, scheme=sch, variant="cold",
                              N_first=int(math.ceil(W / CPL.DT_LIM_GUESS[sch])), est_steps=st,
                              est_wall_s=est_wall(sch, k, st),
                              rule="stability search from N = W / %.2f, band x1.01 x1.03, ladder x1.5^k until both norms "
                                   "<= %g" % (CPL.DT_LIM_GUESS[sch], CPL.FLOOR_STOP)))
        for sch in ("ark3", "ark4"):
            Ns, info = CPL.ark_ladder("KH", sch, k)
            for N in Ns:
                tasks.append(dict(id="%s_%s__%s__N%05d" % (sch, CPL.VARIANT_NEW, c, N), kind="rung", case=c, scheme=sch,
                                  variant=CPL.VARIANT_NEW, N=N, est_steps=N, est_wall_s=est_wall(sch, k, N), model=info))
            tasks.append(dict(id="ext_%s_%s__%s" % (sch, CPL.VARIANT_NEW, c), kind="extend", case=c, scheme=sch,
                              variant=CPL.VARIANT_NEW, deps=["%s_%s__%s__N%05d" % (sch, CPL.VARIANT_NEW, c, N) for N in Ns],
                              est_steps=0, est_wall_s=0.0, ncap=CPL.NCAP[sch],
                              rule="finer x1.4 (max 2) while a target is unreached at the fine end; coarser /1.3 (max 2) "
                                   "while the coarsest completed rung is below 1e-6 and no coarser rung broke"))
    plan = dict(targets=list(CPL.TARGETS), floor_stop=CPL.FLOOR_STOP, variant_new=CPL.VARIANT_NEW, ncap=CPL.NCAP,
                cases=cases, tasks=tasks, model={"%s/%s" % k: v for k, v in CPL.MODEL.items() if k[0] == "KH"},
                dt_lim_guess=CPL.DT_LIM_GUESS, step_s=STEP_S, kappa_wall=KAPPA_WALL,
                note="six-KH comparator plan (cmp20 format; cmp20_plan's KH rule on the six new conductions)")
    plan["estimate"] = estimate(plan)
    return plan


def estimate(plan, nproc=NPROC_MAX):
    """process hours (planned rungs + searches + an extension allowance of 2 finer rungs x 1.4 on every ARK ladder
    whose model fine end is short of 1e-9 by the KH0336 measured miss, i.e. x1.5 in N), the longest serial chain, the
    pool wall ~ max(process hours / nproc, longest chain)"""
    tot, chains = 0.0, {}
    for t in plan["tasks"]:
        tot += t["est_wall_s"]
        if t["kind"] == "rung":
            key = (t["case"], t["scheme"])
            chains[key] = max(chains.get(key, 0.0), t["est_wall_s"])
        elif t["kind"] == "explicit":
            chains[(t["case"], t["scheme"])] = t["est_wall_s"]
    ext = 0.0
    for (c, s), w in list(chains.items()):
        if s.startswith("ark"):
            k = plan["cases"][c]["kappa0"]
            nmax = max(t["N"] for t in plan["tasks"] if t["case"] == c and t["scheme"] == s and t["kind"] == "rung")
            nx = [n for n in (int(math.ceil(nmax * 1.4)), int(math.ceil(nmax * 1.96))) if n <= CPL.NCAP[s]]
            e = sum(est_wall(s, k, n) for n in nx)
            ext += e
            chains[(c, s)] = w + e
    tot += ext
    longest = max(chains.values()) if chains else 0.0
    return dict(process_hours=tot / 3600.0, extension_allowance_hours=ext / 3600.0, longest_chain_hours=longest / 3600.0,
                pool_wall_hours=max(tot / 3600.0 / nproc, longest / 3600.0), nproc=nproc,
                n_tasks=len(plan["tasks"]), n_rungs=sum(1 for t in plan["tasks"] if t["kind"] == "rung"),
                n_explicit=sum(1 for t in plan["tasks"] if t["kind"] == "explicit"),
                n_extend=sum(1 for t in plan["tasks"] if t["kind"] == "extend"),
                rule="measured KH 0.0336 shared-card step walls (cmp20 run_2) x steps (x %.1f above kappa0 0.0336)"
                     % KAPPA_WALL)


def plan_phase(a):
    need(a.out, "stage")
    p = P(a.out)
    info = {}
    for c in CASES:
        s = rjson(os.path.join(p["inputs"], "cases", c, "setup.json"), {}) or {}
        fr, fs = floors(rjson(os.path.join(p["inputs"], "report", "%s_case.json" % c), {}))
        info[c] = (int(s["window"]), float(s["h_rk3"]), fr, fs)
    plan = make_plan(info)
    wjson(p["plan"], plan)
    say("plan: %d tasks (%d ARK rungs, %d RK searches, %d extensions); estimate %s" % (
        len(plan["tasks"]), plan["estimate"]["n_rungs"], plan["estimate"]["n_explicit"], plan["estimate"]["n_extend"],
        {k: (round(v, 2) if isinstance(v, float) else v) for k, v in plan["estimate"].items() if k != "rule"}))
    done_phase(a.out, "plan", dict(ok=True, n_tasks=len(plan["tasks"])))
    return 0


# ------------------------------------------------------------------------------------------------ smoke
def key_check(out, case, scheme, ledger):
    """cmp20_job.key_check's cs16 branch: every charged key priced by the case's OWN V2 main table (price_other), ARK
    ledgers carry real solves and no complex solves, no net calls"""
    import wp_report as WR
    T = {"main": rjson(os.path.join(P(out)["tables_in"], "%s__main.json" % case))}
    pr, _nnp = WR.price_keys(T)
    _o, miss, nn, _excl = WR.price_other(ledger or {}, pr)
    structural = []
    if scheme in ("ark3", "ark4"):
        if not int((ledger or {}).get("solve_r", 0) or 0):
            structural.append("no solve_r in an ARK ledger")
        if int((ledger or {}).get("solve_c", 0) or 0):
            structural.append("complex solves in an ARK ledger (no ARK complex family)")
    if nn:
        structural.append("net calls in a comparator ledger")
    return dict(ok=not miss and not structural, missing=miss, structural=structural)


def smoke(a):
    need(a.out, "stage", "plan")
    import hl_job as J
    import cs9
    clean_parent_env()
    p = P(a.out)
    plan = rjson(p["plan"])
    res, ok, peaks = dict(runs=[]), True, []
    for case, scheme, variant in SMOKE:
        Ns = [t["N"] for t in plan["tasks"] if t["case"] == case and t["scheme"] == scheme and t["kind"] == "rung"]
        N = sorted(Ns)[len(Ns) // 2] if Ns else [t["N_first"] for t in plan["tasks"] if t["case"] == case and
                                                 t["scheme"] == scheme and t["kind"] == "explicit"][0]
        cmd = entry(os.path.join(CMP20, "cmp20_cmp.py"), "dry", "--plan", p["plan"], "--case", case, "--scheme", scheme,
                    "--variant", variant, "--N", N, "--steps", SMOKE_STEPS, "--out", p["smoke"])
        e = dict(os.environ, **case_env(case))
        e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.30")
        say("smoke: %s" % " ".join(cmd))
        rc = subprocess.call(cmd, env=e, cwd=SI)
        d = rjson(os.path.join(p["smoke"], "dry", "cmp_%s_%s_%s.json" % (scheme, variant, case)), {}) or {}
        g = rjson(os.path.join(p["smoke"], "dry", "guard_%s_%s_%s.json" % (scheme, variant, case)), {}) or {}
        led = ((d.get("reps") or [{}])[-1] or {}).get("ledger") or {}
        kc = key_check(a.out, case, scheme, led) if led else dict(ok=False, missing=["no ledger"])
        pk = (d.get("peak_memory_process") or {}).get("peak_bytes_in_use")
        gl = bool(g.get("installed")) and int(g.get("n_obs") or 0) >= 2 * SMOKE_STEPS
        r = dict(case=case, scheme=scheme, variant=variant, N=N, rc=rc, dry_ok=d.get("ok"), keys=kc, guard_live=gl,
                 guard=g, peak_bytes=pk, wall_per_step_s=d.get("wall_per_step_s"),
                 ok=bool(rc == 0 and d.get("ok") and kc["ok"] and gl))
        ok = ok and r["ok"]
        peaks.append(int(pk or 0))
        res["runs"].append(r)
    # the dry ARK table (cmp20_table 'dry': state c0, 2 tolerances) on the stiffest case, at its planned middle rungs
    n3 = sorted(t["N"] for t in plan["tasks"] if t["case"] == STIFF and t["scheme"] == "ark3" and t["kind"] == "rung")
    n4 = sorted(t["N"] for t in plan["tasks"] if t["case"] == STIFF and t["scheme"] == "ark4" and t["kind"] == "rung")
    d3, d4 = "ark3:%d" % n3[len(n3) // 2], "ark4:%d" % n4[len(n4) // 2]
    cmd = entry(os.path.join(CMP20, "cmp20_table.py"), "--plan", p["plan"], "--case", STIFF, "--", "dry", "--case", STIFF,
                "--out", p["smoke"], "--work", p["work"], "--dts", d3, d4, "--tag", "dry")
    e = dict(os.environ, **case_env(STIFF))
    e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.45")
    rc = subprocess.call(cmd, env=e, cwd=SI)
    T = rjson(os.path.join(p["smoke"], "tables", "%s__dry.json" % STIFF), {}) or {}
    fams = sorted(((T.get("summary") or {}).get("fams") or {}).keys())
    want = ["ark3_r@N%s" % d3.split(":")[1], "ark4_r@N%s" % d4.split(":")[1]]
    res["table"] = dict(rc=rc, fams=fams, want=want, ok=(rc == 0 and all(w in fams for w in want)))
    ok = ok and res["table"]["ok"]
    res["peak_bytes"] = max(peaks) if peaks else None
    if ok and res["peak_bytes"]:
        os.environ["HL_NPROC_MAX"] = str(NPROC_MAX)
        card = cs9.card_mib()
        mf, nproc = J.caps(res["peak_bytes"], card)
        nproc = min(nproc, NPROC_MAX)
        pk, need_, lim = cs9.packing_ok(nproc, mf, card)
        res.update(card_mib=card, mf=mf, nproc=nproc, packing=dict(ok=pk, need_mib=need_, limit_mib=lim),
                   rule="hl_job.caps: cap = 1.8 x the largest smoke peak / card; nproc = the most with nproc (cap card + "
                        "512 MiB) <= 0.9 card, at most %d" % NPROC_MAX)
        ok = ok and pk
    res["ok"] = bool(ok)
    wjson(os.path.join(a.out, "done", "smoke.json"), res)
    say("smoke %s: peak %s -> %s x %s; failed %s" % ("OK" if ok else "STOP", res["peak_bytes"], res.get("nproc"),
                                                     res.get("mf"), [(r["case"], r["scheme"], r["keys"], r["guard_live"])
                                                                     for r in res["runs"] if not r["ok"]] +
                                                     ([res["table"]] if not res["table"]["ok"] else [])))
    if ok:
        done_phase(a.out, "smoke", dict(ok=True, mf=res["mf"], nproc=res["nproc"]))
    return 0 if ok else 3


# ------------------------------------------------------------------------------------------------ runs
def task_dir(out, t):
    return os.path.join(P(out)["cmp"], "%s__%s" % (t["scheme"], t["variant"]), t["case"])


def run_tasks(out):
    import cs
    plan = rjson(P(out)["plan"])
    T = []
    for t in plan["tasks"]:
        d = task_dir(out, t)
        T.append(cs.Task(t["id"], entry(os.path.join(CMP20, "cmp20_cmp.py"), "run", "--plan", P(out)["plan"], "--task",
                                         t["id"], "--out", out), case_env(t["case"]), "solver", t.get("deps", ()),
                         float(t["est_wall_s"]),
                         done=lambda d=d, i=t["id"]: (rjson(os.path.join(d, "%s.end.json" % i), {}) or {}).get("rc") == 0))
    return T


def runs(a):
    need(a.out, "stage", "plan", "smoke")
    sm = rjson(os.path.join(a.out, "done", "smoke.json"), {}) or {}
    clean_parent_env()
    os.environ["CS_MF_SOLVER"] = "%.3f" % float(sm["mf"])
    T = run_tasks(a.out)
    rc = pool(a.out, T, "six-KH comparators, %d tasks" % len(T), int(sm["nproc"]))
    done_phase(a.out, "runs", dict(ok=True, rc=rc, n=len(T)))
    return 0


# ------------------------------------------------------------------------------------------------ vtable
def completed_ark(out, c, scheme, variant="warm"):
    d = os.path.join(P(out)["cmp"], "%s__%s" % (scheme, variant), c)
    Ns = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit() and \
                (rjson(os.path.join(d, f), {}) or {}).get("completed"):
            Ns.append(int(f[1:-5]))
    return sorted(Ns)


def vtable(a):
    need(a.out, "stage", "plan", "smoke", "runs")
    import cs
    import cs9  # noqa: F401
    clean_parent_env()
    os.environ["CS_MF_TABLE"] = TABLE_MF
    p = P(a.out)
    res = {}
    for c in CASES:
        dts = []
        for s in ("ark3", "ark4"):
            Ns = completed_ark(a.out, c, s)
            if Ns:
                dts.append("%s:%s" % (s, ",".join(str(n) for n in Ns)))
        if not dts:
            res[c] = dict(dts=[], ok=True, note="no completed ARK rung: no table needed")
            continue
        tj = os.path.join(p["tables"], "%s__cmp20.json" % c)
        T = [cs.Task("table_cmp20_%s" % c, entry(os.path.join(CMP20, "cmp20_table.py"), "--plan", p["plan"], "--case", c,
                                                  "--", "table", "--case", c, "--out", a.out, "--work", p["work"],
                                                  "--dts", *(dts + ["--tag", "cmp20"])),
                     case_env(c), "table", (), 1.0, done=lambda tj=tj: bool((rjson(tj, {}) or {}).get("complete")))]
        rc = pool(a.out, T, "ARK price table of %s (alone on the card)" % c, 1)
        res[c] = dict(dts=dts, rc=rc, ok=bool((rjson(tj, {}) or {}).get("complete")))
    ok = all(v["ok"] for v in res.values())
    wjson(os.path.join(a.out, "done", "vtable.json"), res)
    done_phase(a.out, "vtable", dict(ok=ok, cases=res))
    return 0 if ok else 4


# ------------------------------------------------------------------------------------------------ deliver / dry
def deliver(a):
    need(a.out, "stage", "plan", "runs")                     # a failed ARK table leaves its ARK rows unpriced (STOP rows)
    import kc_tables
    rc = kc_tables.main(["--out", a.out])
    done_phase(a.out, "deliver", dict(ok=(rc == 0), rc=rc))
    return rc


def dry(a):
    """the plan from the pinned W / h_RK3 and the delivered reference floors (no ORCD read), counts, the wall estimate
    and the packing check at the KH 0.0336 comparator peak (907.5 MB, cmp20 run_2)"""
    import cs9
    fl = {"KHk0p006_64": (6.037749291440978e-11, 8.591703958995154e-11),
          "KHk0p012_64": (2.4114927294469434e-11, 2.5920712619331195e-11),
          "KHk0p015_64": (4.517790933362873e-11, 4.05865982263962e-11),
          "KHk0p019_64": (7.341665730923324e-11, 7.826258307114845e-11),
          "KHk0p024_64": (1.0221496747966805e-10, 1.224612674017974e-10),
          "KHk0p048_64": (1.189042697429109e-10, 1.4059050198540946e-10)}
    plan = make_plan({c: (W_PIN[c], H_PIN[c]) + fl[c] for c in CASES})
    for c in CASES:
        rg = {s: [t["N"] for t in plan["tasks"] if t["case"] == c and t["scheme"] == s and t["kind"] == "rung"]
              for s in ("ark3", "ark4")}
        nf = {s: [t["N_first"] for t in plan["tasks"] if t["case"] == c and t["scheme"] == s and t["kind"] == "explicit"][0]
              for s in ("rk3", "rk4")}
        say("  %s (kappa0 %g, W %d): RK3 from N %d, RK4 from N %d; ARK3 %s; ARK4 %s" % (
            c, KAPPA[c], W_PIN[c], nf["rk3"], nf["rk4"], rg["ark3"], rg["ark4"]))
    import hl_job as J
    os.environ["HL_NPROC_MAX"] = str(NPROC_MAX)
    card = float(os.environ.get("CS_CARD_MIB", "46068"))
    mf, nproc = J.caps(907527680, card)
    pk, need_, lim = cs9.packing_ok(nproc, mf, card)
    est = estimate(plan, nproc)
    say("estimate: %s" % json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in est.items()}))
    say("packing at the KH 0.0336 peak: %d x %.3f of %.0f MiB -> %.0f (limit %.0f): %s" % (nproc, mf, card, need_, lim,
                                                                                         "OK" if pk else "REFUSED"))
    wjson(os.path.join(a.out, "dry_plan.json"), dict(plan=plan, estimate=est, packing=dict(mf=mf, nproc=nproc, ok=pk,
                                                                                           need=need_, limit=lim)))
    return 0 if pk else 2


PHASES = dict(stage=stage, plan=plan_phase, smoke=smoke, runs=runs, vtable=vtable, deliver=deliver, dry=dry)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=tuple(PHASES))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    return PHASES[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
