"""tc_job.py -- the TGV training-case comparator job (22 Dec): ARK3 / ARK4 / RK3 on the 15 HERMES TGV training cases
(tc_plan.py / plan.json), ONE ORCD GPU job (tc_job.slurm, mit_normal_gpu, one L40S, requeue + resume).  No jax in this
process: every GPU step is a child launched through the case's chain (`tg2_chain.py entry` for the big1 cases,
`sp_v2_chain.py entry` for the step-probe v2 cases -- the launch their HERM runs had) and packed by cs.py's pool under cs9's
card check.  Every phase resumable (OUT/done/phase_<p>.json; inside a phase the pool's markers and the run records:
cmp20_cmp's runner reads an existing N#####.json instead of rerunning it).
  stage   (CPU) per case: the setup record dir, the reference / reference_start dirs and the reference records copied
          from the case's build root (read-only there) into OUT/stage; setup.json / reference record sha256 == plan.json's;
          the v2 registry (the 12 v2 labels, entries as in their builds' registries); OUT/plan.json = the tree's plan.json;
          STAGED_SHA256.txt (checked by every later segment in tc_job.slurm); then every case's wiring through its chain
          (tc_cmp.py wirecheck, CPU: the guard replaced, the label registered, the v2 law wired for --case)
  smoke   (GPU) per chain x dim (big1 2-D, v2 2-D, v2 3-D): cmp20_cmp dry (6 steps; RK3 at h_RK3, ARK at 4 h_RK3: the
          wiring and the memory peak, not the stability edge) RK3 cold + ARK3 / ARK4 warm through
          tc_cmp (the positivity-only guard live: n_obs >= 2 x steps, growth_guard False, march guard inf); peaks ->
          the packing (cs9 rule: nproc (cap card + 512 MiB) <= 0.9 card, cap = 1.5 x the largest measured peak)
  runs    (GPU pool) every plan task (tc_cmp run), priority = the S order (stiffest case first), packed
  tables  (GPU, ALONE) per case: wp16's wp_table (via cmp20_table) at every completed ARK3 / ARK4 rung = the V2 price
          table (keys + solve families), OUT/tables/<case>__cmp20.json; also staged as OUT/inputs/tables/<case>__main.json
          (the non-solve keys come from the SAME alone-timed table)
  price   (CPU) cmp20_price.py unchanged (solve-inclusive V2 pricing: wp_report.price_run with the family fit at the run's
          own N, every solve at its own GMRES count; RK3 by wp_report.price_other), with the 2-D state-length keys
          (axpy / norm[n = 5 N^2 5]) added beside the 64^3 ones in memory (lk_chain.slab_price_keys' rule)
  report  (CPU) report/errors_by_run.csv (every run: case, S order, method, N, dt / h_RK3, completed, broke reason, rel l2
          and scheme-norm error at the window end, the reference floor, cost, wall, peak), report/ark_walks.json,
          report/rk3_stability.json, report/NOT_RECORDED.json
  dry     (laptop / login) the plan summary and every child command; nothing launched
    python -B tc_job.py stage|smoke|runs|tables|price|report|all|dry --out OUT
Exit: 0 ok; 2 refused; 3 smoke failed; 4 a pool / table failed."""
import argparse
import csv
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
CS16 = os.path.join(S5, "nn2_inloop1", "cs16")
WP16 = os.path.join(S5, "nn2_inloop1", "wp16")
CMP20 = os.path.join(S5, "cmp20")
LTJ = os.path.join(S5, "lean_two_jobs", "code")
for _d in (LTJ, CS16, WP16, CMP20, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import tc_plan as TP  # noqa: E402

PY = sys.executable
CHAINS = {"tg2": os.path.join(S5, "big1_tgv2d_20261203", "tg2_chain.py"),
          "sp_v2": os.path.join(S5, "herm_step_probe_20261208", "sp_v2_chain.py")}
TC_CMP = os.path.join(HERE, "tc_cmp.py")
SMOKE_STEPS = 6
NPROC_MAX, CTX_MIB, CARD_FALLBACK_MIB = 6, 512, 46068
PEAK_X = 1.5
PHASES = ("stage", "smoke", "runs", "tables", "price", "report")


def say(m):
    print("[tc_job %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(o, fh, indent=1, sort_keys=True, default=str)
    os.replace(tmp, p)


def rjson(p, default=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def sha(p):
    return TP.sha_file(p)


def P(out):
    st = os.path.join(out, "stage")
    return dict(stage=st, cases=os.path.join(st, "cases"), ref_out=os.path.join(st, "ref_out"),
                ref_work=os.path.join(st, "ref_work"), reg=os.path.join(st, "v2_registry.json"),
                plan=os.path.join(out, "plan.json"), cmp=os.path.join(out, "cmp"), tables=os.path.join(out, "tables"),
                inputs=os.path.join(out, "inputs", "tables"), work=os.path.join(out, "work"),
                smoke=os.path.join(out, "smoke"), report=os.path.join(out, "report"), identity=os.path.join(out, "identity"),
                done=os.path.join(out, "done"), log=os.path.join(out, "log"))


def done_phase(out, name, rec):
    wjson(os.path.join(P(out)["done"], "phase_%s.json" % name), dict(rec, utc=time.strftime("%FT%TZ", time.gmtime()),
                                                                     job=os.environ.get("SLURM_JOB_ID"),
                                                                     tree=os.environ.get("TC_TREE")))


def phase_ok(out, name):
    return bool((rjson(os.path.join(P(out)["done"], "phase_%s.json" % name), {}) or {}).get("ok"))


def need(out, *names):
    miss = [n for n in names if not phase_ok(out, n)]
    if miss:
        raise SystemExit("tc_job: REFUSED: phase(s) %s not ok" % miss)


def plan_of(out):
    return rjson(P(out)["plan"]) or rjson(TP.PLAN)


# ------------------------------------------------------------------------------------------------ child launch
def case_env(out, plan, case, tid):
    p = P(out)
    e = dict(LTJ_CASE_ROOT=p["cases"], G10P_SRC_OUT=p["ref_out"], G10P_SRC_WORK=p["ref_work"], IL_REC_OFF="1",
             LK_IDENTITY_DIR=p["identity"], LK_TASK=tid, JAX_ENABLE_X64="1")
    if plan["cases"][case]["chain"] == "sp_v2":
        e["SP_V2_REG"] = p["reg"]
    return e


def chain_cmd(plan, case, script, *args):
    return [PY, "-B", CHAINS[plan["cases"][case]["chain"]], "entry", script] + [str(x) for x in args]


def clean_parent_env():
    for k in ("G10P_PRICE_ROOT", "LTJ_CASE_ROOT", "HL_PRICE_TABLE", "LTJ_DUMP", "LTJ_MON", "FOC_LASTFIELD", "LTJ_JOB",
              "G10P_SRC_OUT", "G10P_SRC_WORK", "BN_FINAL_MARK", "BN_KHK_FRESH_DIR", "LK_TASK", "SP_V2_REG"):
        os.environ.pop(k, None)


def task_dir(out, scheme, variant, case):
    return os.path.join(P(out)["cmp"], "%s__%s" % (scheme, variant), case)


def task_done(out, t):
    return (rjson(os.path.join(task_dir(out, t["scheme"], t["variant"], t["case"]), "%s.end.json" % t["id"]), {})
            or {}).get("rc") == 0


def pool(out, tasks, label, nproc):
    import cs
    import cs9  # noqa: F401  (packing check vs the card + OOM-aware retries, patches cs)
    nproc = max(1, min(int(nproc), len(tasks) or 1))
    rc = cs.run_dag(out, tasks, nproc, label)
    bad = [t.id for t in tasks if not cs.ok(out, t)]
    if bad:
        with open(os.path.join(P(out)["done"], "pool_failures.jsonl"), "a") as fh:
            fh.write(json.dumps(dict(label=label, failed=bad, utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")
        say("POOL FAILURES (%s): %s" % (label, bad))
    return rc


# ------------------------------------------------------------------------------------------------ stage
def stage_files(src_root, lab):
    """(src, rel) pairs of the case: cases/<lab>/**, ref_work/reference{,_start}/<lab>/**, every ref_out file named
    <lab>.json or *__<lab>.json"""
    out = []
    for sub in ("cases/%s" % lab, "ref_work/reference/%s" % lab, "ref_work/reference_start/%s" % lab):
        d = os.path.join(src_root, sub)
        if not os.path.isdir(d):
            raise SystemExit("tc_job: stage: %s missing" % d)
        for dp, _dn, fn in os.walk(d):
            for f in fn:
                s = os.path.join(dp, f)
                out.append((s, os.path.relpath(s, src_root)))
    ro = os.path.join(src_root, "ref_out")
    for dp, _dn, fn in os.walk(ro):
        for f in fn:
            if f == lab + ".json" or f.endswith("__" + lab + ".json"):
                s = os.path.join(dp, f)
                out.append((s, os.path.relpath(s, src_root)))
    return out


def stage(a):
    p = P(a.out)
    plan = rjson(TP.PLAN)
    if plan is None:
        raise SystemExit("tc_job: no plan.json in the tree")
    os.makedirs(p["stage"], exist_ok=True)
    shutil.copyfile(TP.PLAN, p["plan"])
    man, rec = [], dict(cases={})
    for lab in plan["order"]:
        c = plan["cases"][lab]
        n = 0
        for s, rel in stage_files(c["src_root"], lab):
            dst = os.path.join(p["stage"], rel)
            if not os.path.exists(dst) or sha(dst) != sha(s):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(s, dst)
            man.append(os.path.relpath(dst, a.out))
            n += 1
        s1 = sha(os.path.join(p["stage"], TP.SETUP_REL % lab))
        s2 = sha(os.path.join(p["stage"], TP.REF_REL % lab))
        ok = s1 == c["setup_sha256"] and s2 == c["ref_record_sha256"]
        end = os.path.join(p["ref_work"], "reference", lab, "h4_%06d.npy" % int(c["W"]))
        rec["cases"][lab] = dict(files=n, setup_sha_ok=s1 == c["setup_sha256"], ref_sha_ok=s2 == c["ref_record_sha256"],
                                 ref_end_state=os.path.exists(end), ok=ok and os.path.exists(end), src=c["src_root"])
    wjson(p["reg"], plan["registry"])
    with open(os.path.join(a.out, "STAGED_SHA256.txt"), "w") as fh:
        for rel in sorted(set(man)) + [os.path.relpath(p["plan"], a.out), os.path.relpath(p["reg"], a.out)]:
            fh.write("%s  %s\n" % (sha(os.path.join(a.out, rel)), rel))
    clean_parent_env()
    for lab in plan["order"]:                       # the wiring of every case through its chain (CPU, no jax, no run)
        e = dict(os.environ, **case_env(a.out, plan, lab, "wirecheck_" + lab))
        e["JAX_PLATFORMS"] = "cpu"
        cmd = chain_cmd(plan, lab, TC_CMP, "wirecheck", "--plan", p["plan"], "--case", lab, "--out", a.out)
        try:
            o = subprocess.run(cmd, env=e, cwd=SI, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
            txt = o.stdout.decode(errors="replace")
            ln = [x for x in txt.splitlines() if x.startswith("WIRECHECK ")]
            w = json.loads(ln[-1][10:]) if ln else dict(error=txt[-2000:])
            w["rc"] = o.returncode
        except subprocess.TimeoutExpired:
            w = dict(rc=None, error="timeout")
        c = plan["cases"][lab]
        law = ((w.get("law_state") or {}).get("wired") or {}).get("law")
        want = (c["registry"] or {}).get("law")
        w["law_ok"] = (law == want) if want not in (None, "t3") else (law is None)
        rec["cases"][lab]["wirecheck"] = w
        rec["cases"][lab]["ok"] = rec["cases"][lab]["ok"] and w.get("rc") == 0 and w["law_ok"]
    ok = all(v["ok"] for v in rec["cases"].values())
    bad = [k for k, v in rec["cases"].items() if not v["ok"]]
    say("stage: %d cases, %d files; %s" % (len(rec["cases"]), len(man), "OK" if ok else "FAILED %s" % bad))
    done_phase(a.out, "stage", dict(rec, ok=ok, failed=bad, plan_sha256=sha(p["plan"])))
    return 0 if ok else 2


# ------------------------------------------------------------------------------------------------ smoke
def smoke_picks(plan):
    """one case per (chain, dim): the stiffest of each (RK3 at W, ARK3 / ARK4 at W / 4)"""
    picks = {}
    for lab in plan["order"]:
        c = plan["cases"][lab]
        picks.setdefault((c["chain"], c["dim"]), lab)
    return sorted(picks.values(), key=lambda l: plan["cases"][l]["order"])


def card_mib():
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        return float(o.decode().split()[0])
    except Exception:                                           # noqa: BLE001
        return float(CARD_FALLBACK_MIB)


def smoke(a):
    need(a.out, "stage")
    clean_parent_env()
    p, plan = P(a.out), plan_of(a.out)
    res, peaks = [], []
    for lab in smoke_picks(plan):
        c = plan["cases"][lab]
        nq = int(math.ceil(c["W"] / 4.0))           # ARK at dt = 4 h_RK3: the smoke tests the wiring and the peak, not
        for scheme, variant, N in (("rk3", "cold", c["W"]), ("ark3", "warm", nq), ("ark4", "warm", nq)):   # the edge
            tid = "smoke_%s_%s_%s" % (scheme, variant, lab)
            cmd = chain_cmd(plan, lab, TC_CMP, "dry", "--plan", p["plan"], "--case", lab, "--scheme", scheme,
                            "--variant", variant, "--N", N, "--steps", SMOKE_STEPS, "--out", p["smoke"])
            e = dict(os.environ, **case_env(a.out, plan, lab, tid))
            e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.45")
            os.makedirs(p["log"], exist_ok=True)
            with open(os.path.join(p["log"], tid + ".log"), "a") as lf:
                rc = subprocess.call(cmd, env=e, cwd=SI, stdout=lf, stderr=subprocess.STDOUT)
            d = rjson(os.path.join(p["smoke"], "dry", "cmp_%s_%s_%s.json" % (scheme, variant, lab)), {}) or {}
            g = rjson(os.path.join(p["smoke"], "dry", "guard_%s_%s_%s.json" % (scheme, variant, lab)), {}) or {}
            led = ((d.get("reps") or [{}])[-1] or {}).get("ledger") or {}
            pk = (d.get("peak_memory_process") or {}).get("peak_bytes_in_use")
            live = bool(g.get("installed")) and int(g.get("n_obs") or 0) >= 2 * SMOKE_STEPS
            r = dict(case=lab, scheme=scheme, variant=variant, N=N, rc=rc, dry_ok=d.get("ok"), ledger=bool(led),
                     guard_live=live, guard_fired=g.get("fired"), peak_bytes=pk,
                     wall_per_step_s=d.get("wall_per_step_s"), ok=bool(rc == 0 and d.get("ok") and led and live))
            res.append(r)
            if pk:
                peaks.append(int(pk))
            say("smoke %s %s %s N %s: rc %d ok %s peak %s" % (lab, scheme, variant, N, rc, r["ok"], pk))
    card = card_mib()
    tp = os.environ.get("TC_TEST_PEAK") if not os.environ.get("SLURM_JOB_ID") else None
    pk = max(peaks) if peaks else (int(tp) if tp else None)
    ok = all(r["ok"] for r in res) and pk is not None
    rec = dict(results=res, card_mib=card, peak_bytes=pk)
    if pk is not None:
        cap = min(0.9, PEAK_X * pk / (card * 2 ** 20))
        nproc = 1
        for n in range(NPROC_MAX, 0, -1):
            if n * (cap * card + CTX_MIB) <= 0.9 * card:
                nproc = n
                break
        rec.update(mf=round(max(cap, 0.03), 3), nproc=nproc, rule="cap = %.1f x the largest dry peak / card; nproc = the "
                   "largest n <= %d with n (cap card + %d MiB) <= 0.9 card (cs9)" % (PEAK_X, NPROC_MAX, CTX_MIB))
    else:
        rec["why"] = "no measured peak: the packing cannot be set (refused, not packed blind)"
    wjson(os.path.join(p["done"], "smoke.json"), rec)
    done_phase(a.out, "smoke", dict(ok=ok, nproc=rec.get("nproc"), mf=rec.get("mf"),
                                    failed=[(r["case"], r["scheme"]) for r in res if not r["ok"]]))
    return 0 if ok else 3


# ------------------------------------------------------------------------------------------------ runs
def run_tasks(out, plan):
    import cs
    T = []
    for t in plan["tasks"]:
        cmd = chain_cmd(plan, t["case"], TC_CMP, "run", "--plan", P(out)["plan"], "--task", t["id"], "--case", t["case"],
                        "--out", out)
        T.append(cs.Task(t["id"], cmd, case_env(out, plan, t["case"], t["id"]), "solver", (), float(t["priority"]),
                         done=lambda t=t: task_done(out, t)))
    return T


def runs(a):
    need(a.out, "stage", "smoke")
    sm = rjson(os.path.join(P(a.out)["done"], "smoke.json"), {}) or {}
    clean_parent_env()
    os.environ["CS_MF_SOLVER"] = "%.3f" % float(sm["mf"])
    plan = plan_of(a.out)
    T = run_tasks(a.out, plan)
    rc = pool(a.out, T, "TGV training comparators: %d tasks (S order)" % len(T), int(sm["nproc"]))
    failed = [t["id"] for t in plan["tasks"] if not task_done(a.out, t)]
    done_phase(a.out, "runs", dict(ok=True, clean=not failed and rc == 0, rc=rc, n=len(T), failed=failed))
    return 0 if (rc == 0 and not failed) else 4


# ------------------------------------------------------------------------------------------------ tables
def completed_ark(out, case, scheme):
    d = task_dir(out, scheme, "warm", case)
    if not os.path.isdir(d):
        return []
    Ns = []
    for f in sorted(os.listdir(d)):
        if f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit():
            if (rjson(os.path.join(d, f), {}) or {}).get("completed"):
                Ns.append(int(f[1:-5]))
    return Ns


def tables(a):
    need(a.out, "stage", "runs")
    import cs
    clean_parent_env()
    os.environ["CS_MF_TABLE"] = os.environ.get("TC_TABLE_MF", "0.85")
    p, plan = P(a.out), plan_of(a.out)
    res = {}
    for lab in plan["order"]:
        dts = ["%s:%s" % (s, ",".join(str(n) for n in completed_ark(a.out, lab, s))) for s in ("ark3", "ark4")
               if completed_ark(a.out, lab, s)]
        dts.append("rk3:%d" % int(plan["cases"][lab]["W"]))     # the keys need one dt; RK3 is priced from its ledger
        tj = os.path.join(p["tables"], "%s__cmp20.json" % lab)
        tid = "table_%s" % lab
        T = [cs.Task(tid, chain_cmd(plan, lab, os.path.join(CMP20, "cmp20_table.py"), "--plan", p["plan"], "--case", lab,
                                    "--", "table", "--case", lab, "--out", a.out, "--work", p["work"],
                                    "--dts", *(dts + ["--tag", "cmp20"])),
                     case_env(a.out, plan, lab, tid), "table", (), 1.0,
                     done=lambda tj=tj: bool((rjson(tj, {}) or {}).get("complete")))]
        rc = pool(a.out, T, "price table of %s (alone on the card)" % lab, 1)
        ok = bool((rjson(tj, {}) or {}).get("complete"))
        if ok:
            os.makedirs(p["inputs"], exist_ok=True)
            shutil.copyfile(tj, os.path.join(p["inputs"], "%s__main.json" % lab))
        res[lab] = dict(dts=dts, rc=rc, ok=ok)
    ok = all(v["ok"] for v in res.values())
    wjson(os.path.join(p["done"], "tables.json"), res)
    done_phase(a.out, "tables", dict(ok=ok, cases=res))
    return 0 if ok else 4


# ------------------------------------------------------------------------------------------------ price
def state_len_keys(plan):
    """wp_report's state-length key names (ALIAS / BOOKKEEPING) name the 64^3 state (5 x 64^3); the 2-D TG2 states are
    5 x N x N x 5 -- their keys ADDED beside (lk_chain.slab_price_keys' rule, N x N x 5 shape); returns the record"""
    import wp_report as WR
    add = sorted(set(int(c["n_state"]) for c in plan["cases"].values()) - {1310720})
    for n in add:
        WR.ALIAS = dict(WR.ALIAS, **{"fdnorm[n=%d]" % n: "norm[n=%d]" % n})
        if "norm[n=%d]" % n not in WR.BOOKKEEPING:
            WR.BOOKKEEPING = tuple(WR.BOOKKEEPING) + ("norm[n=%d]" % n,)
    return dict(added=add, alias=WR.ALIAS, bookkeeping=list(WR.BOOKKEEPING))


def price(a):
    need(a.out, "stage", "runs")                     # a missing table -> those runs unpriced (PRICE_CHECK.json)
    import cmp20_price as CP
    plan = plan_of(a.out)
    rec = state_len_keys(plan)
    rc = CP.main(["--out", a.out, "--plan", P(a.out)["plan"]])
    done_phase(a.out, "price", dict(ok=rc == 0, rc=rc, state_len_keys=rec))
    return 0 if rc == 0 else 4


# ------------------------------------------------------------------------------------------------ report
def report(a):
    need(a.out, "stage", "runs")
    p, plan = P(a.out), plan_of(a.out)
    priced = {}
    for r in csv.DictReader(open(os.path.join(p["report"], "runs_priced.csv"))) if os.path.exists(
            os.path.join(p["report"], "runs_priced.csv")) else []:
        priced[(r["case"], r["method"].lower(), int(r["N"]))] = r
    rows, walks, stab = [], {}, {}
    for lab in plan["order"]:
        c = plan["cases"][lab]
        for scheme, variant in (("rk3", "cold"), ("ark3", "warm"), ("ark4", "warm")):
            d = task_dir(a.out, scheme, variant, lab)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if not (f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit()):
                    continue
                N = int(f[1:-5])
                r = rjson(os.path.join(d, f), {}) or {}
                wp = rjson(os.path.join(d, "N%05d_wp.json" % N), {}) or {}
                pr = priced.get((lab, scheme, N), {})
                rows.append(dict(order=c["order"], case=lab, yaml=c["yaml"], S=c["S"], method=scheme.upper(),
                                 variant=variant, N=N, dt=r.get("dt"), dt_over_h_rk3=(c["W"] / float(N)),
                                 dt_over_h_ac=c["W"] * c["h"] / N / c["h_ac"], completed=r.get("completed"),
                                 broke_reason=r.get("broke_reason"), stop=(wp.get("abs_guard") or {}).get("abs_guard"),
                                 eps_rel_l2=r.get("err_T_rel_l2"), eps_scheme=r.get("err_T_scheme_norm"),
                                 floor_rel_l2=c["floor_rel_l2"], floor_scheme=c["floor_scheme"],
                                 floor_limited=(isinstance(r.get("err_T_rel_l2"), (int, float)) and
                                                r["err_T_rel_l2"] <= TP.FLOOR_X * c["floor_rel_l2"]),
                                 cost_v2=pr.get("cost"), cost_missing=pr.get("missing"), steps=r.get("steps"),
                                 wall_task_s=wp.get("wall_task_s"),
                                 peak_bytes=(wp.get("peak_memory_process") or {}).get("peak_bytes_in_use"),
                                 solves_check=(wp.get("solves_check") or {}).get("ok")))
            if scheme == "rk3":
                stab[lab] = dict(stability=rjson(os.path.join(d, "stability.json")), ladder=rjson(os.path.join(d,
                                                                                                         "ladder.json")))
            else:
                walks.setdefault(lab, {})[scheme] = rjson(os.path.join(d, "arkladder.json"))
    os.makedirs(p["report"], exist_ok=True)
    keys = list(rows[0].keys()) if rows else ["case"]
    with open(os.path.join(p["report"], "errors_by_run.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["order"], r["method"], r["N"])):
            w.writerow(r)
    wjson(os.path.join(p["report"], "ark_walks.json"), walks)
    wjson(os.path.join(p["report"], "rk3_stability.json"), stab)
    wjson(os.path.join(p["report"], "NOT_RECORDED.json"), not_recorded())
    say("report: %d runs -> %s" % (len(rows), os.path.join(p["report"], "errors_by_run.csv")))
    done_phase(a.out, "report", dict(ok=bool(rows), n=len(rows)))
    return 0 if rows else 4


def not_recorded():
    return dict(
        per_step_ledger="foc comparator runners record run totals (ledger) + every solve's GMRES count; no per-step ledger",
        intermediate_errors="error at the window end only (rel l2 and scheme norm vs the case's reference); no error "
                            "history inside the window",
        fields="no final fields saved (the reference end state is staged; comparator end states are not written)",
        rk4="RK4 not run (not asked)",
        herm_rows="HERM / HERMES rows are not re-run or re-priced here (their records stay in their own build roots)",
        ark_edge="the ARK stability edge is bracketed to a x1.3 step (no bisection)",
        cost_unpriced="a completed run with a charged key without a price: cost None, listed in report/PRICE_CHECK.json")


# ------------------------------------------------------------------------------------------------ dry / all
def dry(a):
    plan = rjson(TP.PLAN)
    TP.show(plan)
    for t in plan["tasks"][:3]:
        print(" ".join(chain_cmd(plan, t["case"], TC_CMP, "run", "--plan", P(a.out)["plan"], "--task", t["id"], "--case",
                                 t["case"], "--out", a.out)))
    print("%d tasks; smoke picks %s" % (len(plan["tasks"]), smoke_picks(plan)))
    return 0


FN = dict(stage=stage, smoke=smoke, runs=runs, tables=tables, price=price, report=report)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=PHASES + ("all", "dry"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "dry":
        return dry(a)
    os.makedirs(P(a.out)["done"], exist_ok=True)
    if a.cmd != "all":
        return FN[a.cmd](a)
    for ph in PHASES:
        if phase_ok(a.out, ph) and ph not in ("runs",):
            say("phase %s done" % ph)
            continue
        rc = FN[ph](a)
        if rc != 0 and ph not in ("runs", "tables", "price"):
            return rc
        if rc != 0:
            say("phase %s rc %d: continuing (recorded) so the finished runs are priced and reported" % (ph, rc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
