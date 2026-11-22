"""jx_job.py -- the JAX-Fluids stock-case census, J1 (decaying isotropic turbulence, 64^3, Pr sweep), ONE ORCD GPU job
(jx_census.slurm, mit_normal_gpu L40S, requeue on).  No jax in this process: every GPU step is a child, packed by cs.py's
pool under cs9's card check (<= 9 processes, 0.9 of the card).  Additive: the lock stack's entries run UNCHANGED through
jx_entry.py (labels registered in memory).  Each phase is resumable (RUN/done/phase_<p>.json; tasks by their own markers).
Phases (spec section 6 order: staging, S0, then per case S1-S4, then tables):
  stage    config (lock6 twin, no NN1, <= 9 processes, the lock code files == the A' / sweep10 shas); the JAX-Fluids
           checkout at the pinned commit with the example unmodified; the example files staged into RUN/inputs/jaxfluids
           (sha == pins)                                                                                   (CPU)
  gate     (GPU, first) jx_rhsgate: the positivity counter's f == the production f bit for bit (f, jvp, nested jvp,
           vmap) and <= 1.5x its wall on u(0) of every case; mode 'all' or the fallback 'plain'; else STOP (no build)
  s0       S0: the UNCHANGED stock example vs the shipped Spyropoulos data (jx_s0.py); no reproduction = STOP J1
  build    S1 + S2a per Pr: jx_case setup (spin-up, h_RK3, window) -> reference (cs_ltj ref, h_RK3/8 + h/16, h/4 legs);
           divergence rule (h/8 vs h/16 at the window end > 1e-6 -> window halved, reference rebuilt; <= 2 times);
           then the V2 sample states (cs_samples)
  bisect   S2b: RK3 stability bisection = cmp20's explicit RK3 task (search + band + ladder; the S4 RK3 runs); N_s ->
           h_bis = T / N_s; check h_RK3/8 <= h_bis/4 (else STOP the case)
  plan     (CPU) the HERM ladder (12 N, 0.5 N_s .. 16 N_s), RK4 explicit, ARK3 / ARK4 warm rungs + extensions -> plan.json
  smoke    per case: one HERM lock6 rung (--max-steps 3, bn_lock_run with its NaN guard) + one ARK3 warm dry; a failure
           drops THAT case; peaks -> caps (hl_job.caps, <= 9 processes, cs9 check)
  runs     S3 + S4: every HERM rung (bn_lock_run) and comparator task (cmp20_cmp), packed, longest first
  vtable   the per-case V2 price tables ALONE on the card: cs_table (HERM families at 3 completed rungs, every key) and
           cmp20_table (ARK families at every completed ARK rung)
  tables   (CPU) jx_tables.py -> RUN/deliver/jaxfluids_cases_<date>/ (spec section 5)
  dry      (laptop / login) the plan from the config + assumed N_s, every command and packing check printed
    python -B jx_job.py stage|gate|s0|build|bisect|plan|smoke|runs|vtable|tables|dry --config CFG --out RUN
Exit: 0 ok; 2 refused; 3 STOP (S0); 4 a pool failed; 5 smoke failed for every case; 6 a table check failed."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
CS16 = os.path.join(S5, "nn2_inloop1", "cs16")
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
CMP20 = os.path.join(S5, "cmp20")
HLD = os.path.join(S5, "hermlocked")
for _d in (CS16, HLD, BNV, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import jx_case as JC  # noqa: E402  (pure python)

PY = sys.executable
ENTRY = os.path.join(CODE, "jx_entry.py")
ARM = "herm_lock6"
CAMP = "halves_fullT_vs_ark3_3d"
DATE = "20261121"


def say(m):
    print("[jx_job %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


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


# ------------------------------------------------------------------------------------------------ paths / env
def P(out):
    return dict(inputs=os.path.join(out, "inputs", "jaxfluids"), cases=os.path.join(out, "cases"),
                ref_out=os.path.join(out, "ref_out"), ref_work=os.path.join(out, "ref_work"),
                work=os.path.join(out, "work"), runs=os.path.join(out, "runs"), smoke=os.path.join(out, "smoke"),
                plan=os.path.join(out, "plan.json"), jplan=os.path.join(out, "jx_plan.json"),
                s0=os.path.join(out, "s0"), deliver=os.path.join(out, "deliver", "jaxfluids_cases_%s" % DATE))


def ref_record(out, c):
    return os.path.join(P(out)["ref_out"], "json", CAMP, "reference", c + ".json")


def case_env(out, cfg, extra=None):
    """the child's case roots (this run's own); in-run pricing off (no G10P_PRICE_ROOT); IL_REC_OFF"""
    p = P(out)
    e = dict(LTJ_CASE_ROOT=p["cases"], G10P_SRC_OUT=p["ref_out"], G10P_SRC_WORK=p["ref_work"], IL_REC_OFF="1",
             JX_CONFIG=cfg["_path"], JX_POSCOUNT_DIR=os.path.join(out, "poscount"),
             JX_POSCOUNT_MODE=gate_mode(out))
    e.update(extra or {})
    return e


def gate_mode(out):
    """the counter mode the GPU gate chose (jx_rhsgate: 'all' or 'plain'); None before the gate"""
    return str((rjson(os.path.join(out, "checks", "rhs_identity.json"), {}) or {}).get("mode") or "")


def clean_parent_env():
    for k in ("G10P_PRICE_ROOT", "LTJ_CASE_ROOT", "HL_PRICE_TABLE", "LTJ_DUMP", "LTJ_MON", "FOC_LASTFIELD", "LTJ_JOB"):
        os.environ.pop(k, None)


def entry(script, *args):
    return [PY, "-B", ENTRY, script] + [str(x) for x in args]


def done_phase(out, name, rec):
    wjson(os.path.join(out, "done", "phase_%s.json" % name), dict(rec, utc=time.strftime("%FT%TZ", time.gmtime()),
                                                                 job=os.environ.get("SLURM_JOB_ID"),
                                                                 tree=os.environ.get("JX_TREE")))


def phase(out, name):
    return rjson(os.path.join(out, "done", "phase_%s.json" % name), {}) or {}


def pool(out, tasks, label, nproc):
    import cs
    import cs9  # noqa: F401  (packing check vs the card + OOM-aware retries, patches cs)
    nproc = max(1, min(int(nproc), len(tasks) or 1))
    return cs.run_dag(out, tasks, nproc, label)


def Task(*a, **k):
    """cs.Task with the task id as the positivity-count tag (jx_poscount, record only)"""
    import cs
    t = cs.Task(*a, **k)
    if "JX_POSCOUNT_DIR" in t.env:
        t.env.setdefault("JX_POSCOUNT_TAG", t.id)
    return t


def cases_ok(out, cfg, after):
    """the labels still in the census after phase `after` (a STOP drops a case; recorded in RUN/checks/status.json)"""
    st = rjson(os.path.join(out, "checks", "status.json"), {}) or {}
    return [c for c in JC.labels(cfg) if not (st.get(c) or {}).get("stopped")]


def stop_case(out, c, where, why):
    p = os.path.join(out, "checks", "status.json")
    st = rjson(p, {}) or {}
    st[c] = dict(stopped=True, where=where, why=why, utc=time.strftime("%FT%TZ", time.gmtime()))
    wjson(p, st)
    say("STOP %s at %s: %s" % (c, where, why))


# ------------------------------------------------------------------------------------------------ stage
def lock_code_ok(cfg, root=SI):
    rows, ok = [], True
    for rel, want in cfg["a_prime"]["lock_code_sha256"].items():
        p = os.path.join(root, *rel.split("/"))
        got = sha(p) if os.path.isfile(p) else None
        rows.append(dict(file=rel, want=want, got=got, ok=got == want))
        ok = ok and got == want
    return ok, rows


def config_ok(cfg):
    why = []
    if cfg.get("use_nn1") is not False:
        why.append("use_nn1 not false")
    if cfg["twin"].get("predictor") != "quintic_lock6" or cfg["a_prime"].get("flagset") != "lock6" or \
            cfg["a_prime"].get("arm") != ARM:
        why.append("twin not the quintic lock6")
    if int(cfg["job"]["max_procs"]) > 9:
        why.append("more than 9 processes per card")
    if float(cfg["job"]["card_frac"]) > 0.9:
        why.append("card fraction above 0.9")
    if cfg["classes"].get("use") != "classes_alt17":
        why.append("classes.use != classes_alt17")
    if len(JC.labels(cfg)) != len(set(JC.labels(cfg))):
        why.append("duplicate labels")
    return (not why), why


def stage_inputs(cfg, dst, src=None):
    """the pinned example files copied src -> dst (sha == pin, both sides); (ok, rows)"""
    jf = cfg["jaxfluids"]
    src = src or os.path.join(jf["orcd_dir"], jf["example"])
    rows, ok = [], True
    for rel, want in jf["files_sha256"].items():
        s, d = os.path.join(src, *rel.split("/")), os.path.join(dst, *rel.split("/"))
        got = sha(s) if os.path.isfile(s) else None
        if got == want:
            os.makedirs(os.path.dirname(d), exist_ok=True)
            if not (os.path.isfile(d) and sha(d) == want):
                shutil.copyfile(s, d)
        gd = sha(d) if os.path.isfile(d) else None
        rows.append(dict(file=rel, want=want, src=got, copy=gd, ok=(got == want and gd == want)))
        ok = ok and rows[-1]["ok"]
    return ok, rows


def git_state(cfg):
    jf = cfg["jaxfluids"]
    try:
        head = subprocess.run(["git", "-C", jf["orcd_dir"], "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=60).stdout.strip()
        dirty = subprocess.run(["git", "-C", jf["orcd_dir"], "status", "--porcelain", "--", jf["example"]],
                               capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError) as ex:
        return dict(ok=False, why=str(ex))
    return dict(head=head, example_dirty=dirty, ok=(head == jf["commit"] and not dirty))


def stage(a, cfg):
    okc, why = config_ok(cfg)
    okl, rows = lock_code_ok(cfg)
    gs = git_state(cfg)
    oki, irows = stage_inputs(cfg, P(a.out)["inputs"])
    ok = okc and okl and gs["ok"] and oki
    rec = dict(config_ok=okc, config_why=why, config=cfg["_path"], config_sha256=cfg["_sha256"], lock_code_ok=okl,
               lock_code=rows, jaxfluids_git=gs, inputs_ok=oki, inputs=irows, labels=JC.labels(cfg), ok=bool(ok))
    wjson(os.path.join(a.out, "checks", "stage.json"), rec)
    say("stage: config %s %s; lock code %s; JAX-Fluids %s (head %s, example clean %s); inputs %s -> %s" % (
        okc, why, okl, gs.get("ok"), str(gs.get("head"))[:9], not gs.get("example_dirty"), oki,
        "OK" if ok else "REFUSED (section 1 STOP)"))
    if ok:
        done_phase(a.out, "stage", dict(ok=True))
    return 0 if ok else 2


# ------------------------------------------------------------------------------------------------ gate
def gate(a, cfg):
    """the RHS identity gate (jx_rhsgate.py), alone on the card, BEFORE S0 / any build: the counter's re-stated f ==
    the production f bit for bit (f, jvp, nested jvp, vmap) and <= 1.5x its wall, on u(0) of every Pr case"""
    p = P(a.out)
    env = {k: v for k, v in os.environ.items() if k not in ("JX_POSCOUNT_DIR", "JX_POSCOUNT_TAG", "JX_POSCOUNT_MODE")}
    env.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.5")
    os.makedirs(os.path.join(a.out, "log"), exist_ok=True)
    with open(os.path.join(a.out, "log", "gate_child.log"), "a") as lf:
        rc = subprocess.call(entry(os.path.join(CODE, "jx_rhsgate.py"), "--config", cfg["_path"], "--inputs",
                                   p["inputs"], "--out", a.out), env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=SI)
    r = rjson(os.path.join(a.out, "checks", "rhs_identity.json"), {}) or {}
    say("gate: rc %d, ok %s, mode %s" % (rc, r.get("ok"), r.get("mode")))
    if rc == 0 and r.get("ok") and r.get("mode") in ("all", "plain"):
        done_phase(a.out, "gate", dict(ok=True, mode=r["mode"]))
        return 0
    return 7


# ------------------------------------------------------------------------------------------------ s0
def s0(a, cfg):
    p = P(a.out)
    if os.path.isdir(os.path.join(p["s0"], "work")):
        shutil.rmtree(os.path.join(p["s0"], "work"))
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false",
               XLA_PYTHON_CLIENT_MEM_FRACTION=repr(float(cfg["job"]["mf"]["s0"])))
    os.makedirs(os.path.join(a.out, "log"), exist_ok=True)
    with open(os.path.join(a.out, "log", "s0_child.log"), "a") as lf:
        rc = subprocess.call([PY, "-B", os.path.join(CODE, "jx_s0.py"), "run", "--config", cfg["_path"], "--inputs",
                              p["inputs"], "--out", p["s0"]], env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=SI)
    r = rjson(os.path.join(p["s0"], "s0.json"), {}) or {}
    say("s0: rc %d, verdict %s, max |diff| / DNS peak %s" % (rc, r.get("verdict"), r.get("max_abs_over_ref_peak")))
    if rc == 0:
        done_phase(a.out, "s0", dict(ok=True, verdict=r.get("verdict")))
        return 0
    if rc == 3:
        for c in JC.labels(cfg):
            stop_case(a.out, c, "s0", "S0: the stock example does not reproduce the Spyropoulos data (%s of the peak > "
                                     "%s)" % (r.get("max_abs_over_ref_peak"), r.get("tol")))
        done_phase(a.out, "s0", dict(ok=False, verdict="STOP"))
        return 3
    return 1


# ------------------------------------------------------------------------------------------------ build
def set_mf(cfg):
    m = cfg["job"]["mf"]
    os.environ.update(CS_MF_SETUP=repr(float(m["setup"])), CS_MF_REF=repr(float(m["ref"])),
                      CS_MF_SOLVER=repr(float(m["solver"])), CS_MF_TABLE=repr(float(m["table"])))


def setup_task(out, cfg, c):
    p = P(out)
    return Task("setup:%s" % c, entry(os.path.join(CODE, "jx_case.py"), "setup", "--case", c, "--root", p["cases"],
                                      "--config", cfg["_path"], "--inputs", p["inputs"]),
                case_env(out, cfg), "setup", (), 100.0 / JC.pr_of(c, cfg),
                done=lambda c=c: bool((rjson(os.path.join(p["cases"], c, "setup.json"), {}) or {}).get("complete")))


def ref_task(out, cfg, c, attempt):
    p = P(out)
    r = cfg["reference"]
    subs = "%d,%d,%d" % (int(r["sub_ref"]), int(r["sub_fine"]), int(r["sub_coarse"]))
    return Task("ref:%s:a%d" % (c, attempt),
                entry(os.path.join(CS16, "cs_ltj.py"), "ref", "--out", p["ref_out"], "--work", p["ref_work"], "--case", c,
                      "--stock-work", p["ref_work"]),
                case_env(out, cfg, dict(JX_REF_SUBS=subs, LTJ_MON=os.path.join(out, "mon"),
                                        LTJ_DUMP=os.path.join(out, "dump"))),
                "ref", ["setup:%s" % c], 100.0 / JC.pr_of(c, cfg),
                done=lambda c=c: bool((rjson(ref_record(out, c), {}) or {}).get("complete")))


def samples_task(out, cfg, c):
    p = P(out)
    import cs
    return Task("samples:%s" % c, entry(os.path.join(CS16, "cs_samples.py"), "--case", c, "--work", p["work"]),
                case_env(out, cfg), "samples", (), 1.0, done=lambda c=c: cs._samples_done(out, c))


def divergence(out, cfg, c):
    """(value, ok, record) of the divergence rule at the window end (the reference's h/8 vs h/16 pair)"""
    rf = rjson(ref_record(out, c), {}) or {}
    sc = rf.get("self_convergence") or {}
    v = ((sc.get("h4_vs_h8_at_T") or {}).get(cfg["divergence"]["norm"]))
    csub = sc.get("c_sub")
    at_end = (csub is None) or int(csub) == int(rf.get("window", -1))
    tol = float(cfg["divergence"]["tol"])
    return v, (v is not None and v <= tol and at_end), dict(value=v, tol=tol, at_window_end=at_end, c_sub=csub,
                                                            window=rf.get("window"), verdict=sc.get("verdict"),
                                                            order=sc.get("order_at_T"),
                                                            richardson=sc.get("richardson_err_h4_at_T"))


def build(a, cfg):
    clean_parent_env()
    set_mf(cfg)
    p = P(a.out)
    os.makedirs(p["cases"], exist_ok=True)
    C = cases_ok(a.out, cfg, "s0")
    hist = rjson(os.path.join(a.out, "checks", "divergence.json"), {}) or {}
    att = {c: int((hist.get(c) or {}).get("attempt", 0)) for c in C}
    rc = 0
    for _round in range(int(cfg["divergence"]["max_halvings"]) + 1):
        T = [setup_task(a.out, cfg, c) for c in C] + [ref_task(a.out, cfg, c, att[c]) for c in C]
        rc = pool(a.out, T, "build (setup + reference), round %d" % _round, int(cfg["job"]["build_nproc"]))
        again = []
        for c in C:
            rec = rjson(os.path.join(p["cases"], c, "setup.json"), {}) or {}
            if not rec.get("complete"):
                stop_case(a.out, c, "build", "setup failed (log/setup_%s.log)" % c)
                continue
            if not (rjson(ref_record(a.out, c), {}) or {}).get("complete"):
                stop_case(a.out, c, "build", "reference failed (log/ref_%s_a%d.log)" % (c, att[c]))
                continue
            v, ok, drec = divergence(a.out, cfg, c)
            h = hist.setdefault(c, dict(attempt=att[c], attempts=[]))
            h["attempts"].append(dict(drec, attempt=att[c], T_window=rec.get("T_window_target"), W=rec.get("window")))
            if ok:
                h["final"] = dict(drec, attempt=att[c], halvings=att[c])
                continue
            if att[c] >= int(cfg["divergence"]["max_halvings"]):
                h["final"] = dict(drec, attempt=att[c], halvings=att[c], flag="still above tol after the maximum "
                                                                               "halvings: reported, kept")
                continue
            T_new = float(rec["T_window_target"]) / 2.0
            r = subprocess.run([PY, "-B", os.path.join(CODE, "jx_case.py"), "rewindow", "--case", c, "--root",
                                p["cases"], "--t-window", repr(T_new), "--why",
                                "divergence %s > %s at the window end (attempt %d)" % (v, cfg["divergence"]["tol"],
                                                                                         att[c])],
                               capture_output=True, text=True, cwd=SI)
            say(r.stdout.strip()[-300:])
            if r.returncode != 0:
                stop_case(a.out, c, "build", "rewindow failed: %s" % r.stdout[-300:])
                continue
            rp = ref_record(a.out, c)
            os.replace(rp, rp[:-5] + ".W%s.json" % rec.get("window"))
            att[c] += 1
            h["attempt"] = att[c]
            again.append(c)
        wjson(os.path.join(a.out, "checks", "divergence.json"), hist)
        C = [c for c in again if c in cases_ok(a.out, cfg, "build")]
        if not C:
            break
    # u(0) identity across the Pr cases (the IC does not depend on Pr)
    shas = {c: ((rjson(os.path.join(p["cases"], c, "setup.json"), {}) or {}).get("ic_checks") or {}).get("u0_sha256")
            for c in JC.labels(cfg)}
    C = cases_ok(a.out, cfg, "build")
    rc2 = pool(a.out, [samples_task(a.out, cfg, c) for c in C], "V2 sample states", int(cfg["job"]["build_nproc"]))
    for c in C:
        import cs
        if not cs._samples_done(a.out, c):
            stop_case(a.out, c, "build", "V2 sample states failed")
    okc = cases_ok(a.out, cfg, "build")
    rec = dict(ok=bool(okc), cases=okc, pool_rc=[rc, rc2], u0_sha256=shas,
               u0_identical_across_pr=len(set(v for v in shas.values() if v)) <= 1)
    wjson(os.path.join(a.out, "checks", "build.json"), rec)
    say("build: cases %s; u(0) identical across Pr %s" % (okc, rec["u0_identical_across_pr"]))
    if okc:
        done_phase(a.out, "build", rec)
    return 0 if okc else 4


# ------------------------------------------------------------------------------------------------ plan (pure parts)
def case_entry(out, c):
    rec = rjson(os.path.join(P(out)["cases"], c, "setup.json"), {}) or {}
    rf = rjson(ref_record(out, c), {}) or {}
    own = (rf.get("own_error_at_T") or {})
    return dict(group="cs16", flow="HIT", kappa0=rec.get("prandtl"), W=int(rec["window"]), h=float(rec["h_rk3"]),
                floor=own.get("rel_l2"))


def rk_task(cfg, c, W, scheme):
    first = int(W) if scheme == "rk3" else int(round(int(W) / float(cfg["comparators"]["rk4_first_over"])))
    return dict(id="%s__%s" % (scheme, c), case=c, scheme=scheme, variant="cold", kind="explicit", N_first=first,
                est_steps=first * 12.0, est_wall_s=first * 12.0 * (0.02 if scheme == "rk3" else 0.04),
                rule="stability search from N_first, band x1.01 x1.03, ladder x1.5^k until both norms <= floor_stop")


def ark_tasks(cfg, c, Ns):
    cm = cfg["comparators"]
    T = []
    for s in ("ark3", "ark4"):
        cap = int(cm["ncap"][s])
        rg = sorted(set(min(cap, n) for n in JC.ladder(Ns, cm["ark_rungs"]["n"], cm["ark_rungs"]["lo"],
                                                         cm["ark_rungs"]["hi"])))
        ids = []
        for n in rg:
            i = "%s_%s__%s__N%05d" % (s, cm["variant_ark"], c, n)
            ids.append(i)
            T.append(dict(id=i, case=c, scheme=s, variant=cm["variant_ark"], kind="rung", N=n, est_steps=n,
                          est_wall_s=n * (0.53 if s == "ark3" else 0.31)))
        T.append(dict(id="ext_%s_%s__%s" % (s, cm["variant_ark"], c), case=c, scheme=s, variant=cm["variant_ark"],
                      kind="extend", deps=ids, ncap=cap, est_steps=0, est_wall_s=0.0,
                      rule="finer x1.4 (max 2) while a target is unreached at the fine end; coarser /1.3 (max 2)"))
    return T


def herm_ladder(cfg, Ns):
    L = cfg["ladder"]
    return JC.ladder(Ns, L["n"], L["lo"], L["hi"])


def make_plan(cfg, cases, Ns_of):
    """(cmp20 plan dict, jx plan dict) from the case entries and the bisected N_s per case"""
    cm = cfg["comparators"]
    plan = dict(targets=cm["targets"], floor_stop=cm["floor_stop"], ncap=cm["ncap"], variant_new=cm["variant_ark"],
                cases={}, tasks=[], note="jfx census J1 plan (cmp20 format)")
    jp = dict(cases={})
    for c, ce in cases.items():
        plan["cases"][c] = ce
        plan["tasks"].append(rk_task(cfg, c, ce["W"], "rk3"))
        Ns = Ns_of.get(c)
        if not Ns:
            continue
        plan["tasks"].append(rk_task(cfg, c, ce["W"], "rk4"))
        plan["tasks"] += ark_tasks(cfg, c, Ns)
        jp["cases"][c] = dict(N_s=Ns, h_bis=ce["W"] * ce["h"] / Ns, herm=herm_ladder(cfg, Ns))
    return plan, jp


def stab_of(out, c):
    return rjson(os.path.join(out, "cmp", "rk3__cold", c, "stability.json"), {}) or {}


def rk_cmd(out, cfg, tid):
    return entry(os.path.join(CMP20, "cmp20_cmp.py"), "run", "--plan", P(out)["plan"], "--task", tid, "--out", out)


def cmp_task(out, cfg, t):
    d = os.path.join(out, "cmp", "%s__%s" % (t["scheme"], t["variant"]), t["case"])
    return Task(t["id"], rk_cmd(out, cfg, t["id"]), case_env(out, cfg), "solver", t.get("deps", ()),
                float(t["est_wall_s"]),
                done=lambda d=d, i=t["id"]: (rjson(os.path.join(d, "%s.end.json" % i), {}) or {}).get("rc") == 0)


# ------------------------------------------------------------------------------------------------ bisect
def bisect(a, cfg):
    clean_parent_env()
    set_mf(cfg)
    C = cases_ok(a.out, cfg, "build")
    plan, _ = make_plan(cfg, {c: case_entry(a.out, c) for c in C}, {})
    wjson(P(a.out)["plan"], plan)
    T = [cmp_task(a.out, cfg, t) for t in plan["tasks"]]
    rc = pool(a.out, T, "S2 bisection (RK3 stability search + its band / ladder)", int(cfg["job"]["build_nproc"]))
    res = {}
    for c in C:
        st = stab_of(a.out, c)
        ce = case_entry(a.out, c)
        Ns = st.get("N_s")
        r = dict(N_s=Ns, probes=st.get("probes"), verdict=st.get("verdict"), W=ce["W"], h_rk3=ce["h"])
        if not Ns:
            stop_case(a.out, c, "bisect", "no stable RK3 step count (%s)" % st.get("verdict"))
        else:
            sub = int(cfg["reference"]["sub_ref"])
            r.update(h_bis=ce["W"] * ce["h"] / Ns, h_bis_over_h_rk3=ce["W"] / float(Ns),
                     ref_step=ce["h"] / sub, ref_step_le_h_bis_over_4=(ce["h"] / sub) <= (ce["W"] * ce["h"] / Ns) / 4.0)
            if not r["ref_step_le_h_bis_over_4"]:
                stop_case(a.out, c, "bisect", "reference step h_RK3/%d > h_bis/4 (N_s %d > %d W / 4)" % (sub, Ns, sub))
        res[c] = r
    wjson(os.path.join(a.out, "checks", "bisect.json"), dict(rc=rc, cases=res))
    okc = cases_ok(a.out, cfg, "bisect")
    say("bisect: %s" % {c: (v.get("N_s"), v.get("W")) for c, v in res.items()})
    if okc:
        done_phase(a.out, "bisect", dict(ok=True, cases=okc))
    return 0 if okc else 4


def plan_phase(a, cfg):
    C = cases_ok(a.out, cfg, "bisect")
    plan, jp = make_plan(cfg, {c: case_entry(a.out, c) for c in C}, {c: stab_of(a.out, c).get("N_s") for c in C})
    wjson(P(a.out)["plan"], plan)
    wjson(P(a.out)["jplan"], jp)
    n = dict(herm=sum(len(v["herm"]) for v in jp["cases"].values()),
             cmp_tasks=len(plan["tasks"]))
    say("plan: %s; %d HERM rungs, %d comparator tasks" % ({c: v["herm"] for c, v in jp["cases"].items()}, n["herm"],
                                                          n["cmp_tasks"]))
    done_phase(a.out, "plan", dict(ok=True, counts=n))
    return 0


# ------------------------------------------------------------------------------------------------ smoke / runs
def lock_cmd(out, cfg, c, N, root, max_steps=None):
    return entry(os.path.join(BNV, "bn_lock_run.py"), "run", "--config", cfg["_path"], "--case", c, "--N", int(N),
                 "--out-root", root, *(["--max-steps", int(max_steps)] if max_steps else []))


def herm_dir(root, c, N, smoke=False):
    return os.path.join(root, ARM, c, "N%04d" % int(N), "plain" + ("_smoke" if smoke else ""))


def mid(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def smoke_rung(herm):
    """the HERM smoke rung = the COARSEST ladder rung (largest dt: the most passes per step, so the scalar recorder and
    the exit rule are exercised).  Fix of job 30083974: the middle rung of the diffusive cases (dt / h_RK3 0.33 at Pr
    0.01) converged in one pass per step, so no scalar row exists there by construction"""
    return min(herm)


def smoke_herm_ok(BA, d, cfg):
    """bn_aprime.run_checks WITHOUT its smoke-only 'at least one scalar row' requirement (the rows exist only for passes
    k >= 1 of full steps; a 3-step smoke whose steps stop at pass 0 / 1 legitimately has none): nof accepted by
    hl_job.nof_accept, the lock live settings ok, no guard abort, the Section 9 records written, every recorded
    scalar finite.  The rows count is kept in the record."""
    return BA.run_checks(d, cfg, False)


def smoke_tasks(out, cfg, jp, plan):
    T = []
    ms = int(cfg["smoke"]["max_steps"])
    for c, v in jp["cases"].items():
        n = smoke_rung(v["herm"])
        tid = "smoke_herm_%s" % c
        T.append(Task(tid, lock_cmd(out, cfg, c, n, P(out)["smoke"], ms),
                      case_env(out, cfg, dict(BN_FINAL_MARK=os.path.join(out, "done", tid + ".final"))), "solver"))
        an = [t["N"] for t in plan["tasks"] if t["case"] == c and t["scheme"] == "ark3" and t["kind"] == "rung"]
        T.append(Task("smoke_ark3_%s" % c, entry(os.path.join(CMP20, "cmp20_cmp.py"), "dry", "--plan", P(out)["plan"],
                                                  "--case", c, "--scheme", "ark3", "--variant",
                                                  cfg["comparators"]["variant_ark"], "--N", mid(an), "--steps", ms,
                                                  "--out", os.path.join(out, "smoke_cmp")),
                      case_env(out, cfg), "solver"))
    return T


def smoke(a, cfg):
    import bn_aprime as BA
    import hl_job as J
    import cs9
    clean_parent_env()
    set_mf(cfg)
    jp, plan = rjson(P(a.out)["jplan"]), rjson(P(a.out)["plan"])
    T = smoke_tasks(a.out, cfg, jp, plan)
    rc = pool(a.out, T, "smoke (1 HERM rung + 1 ARK3 dry per case)", min(len(T), int(cfg["job"]["max_procs"])))
    res, peaks = dict(pool_rc=rc, cases={}), []
    for c, v in jp["cases"].items():
        n = smoke_rung(v["herm"])
        d = herm_dir(P(a.out)["smoke"], c, n, True)
        ok_h, rh = smoke_herm_ok(BA, d, cfg) if os.path.isdir(d) else (False, dict(dir=d, why="no folder"))
        dj = rjson(os.path.join(a.out, "smoke_cmp", "dry", "cmp_ark3_%s_%s.json" % (cfg["comparators"]["variant_ark"],
                                                                                   c)), {}) or {}
        ok_a = bool(dj.get("ok"))
        pa = (dj.get("peak_memory_process") or {}).get("peak_bytes_in_use")
        for x in (rh.get("peak_bytes"), pa):
            if x:
                peaks.append(int(x))
        res["cases"][c] = dict(herm=dict(ok=ok_h, **{k: rh.get(k) for k in ("nof", "lock_ok", "guard", "finite",
                                                                            "n_scalar_rows", "peak_bytes", "dir")}),
                               ark3_dry=dict(ok=ok_a, peak=pa, ok_field=dj.get("ok")), ok=bool(ok_h and ok_a))
        if not (ok_h and ok_a):
            stop_case(a.out, c, "smoke", "smoke failed (HERM %s, ARK3 dry %s)" % (ok_h, ok_a))
    okc = cases_ok(a.out, cfg, "smoke")
    res["peak_bytes"] = max(peaks) if peaks else None
    if okc and res["peak_bytes"]:
        os.environ["HL_NPROC_MAX"] = str(int(cfg["job"]["max_procs"]))
        card = cs9.card_mib()
        mf, nproc = J.caps(res["peak_bytes"], card)
        nproc = min(nproc, int(cfg["job"]["max_procs"]))
        pk, need, lim = cs9.packing_ok(nproc, mf, card)
        res.update(card_mib=card, mf=mf, nproc=nproc, packing=dict(ok=pk, need_mib=need, limit_mib=lim),
                   rule="hl_job.caps: cap = 1.8 x the largest smoke peak / card; nproc = the most with nproc (cap card + "
                        "512 MiB) <= 0.9 card, at most %d" % int(cfg["job"]["max_procs"]))
        if not pk:
            okc = []
    res["ok"] = bool(okc)
    res["cases_ok"] = okc
    wjson(os.path.join(a.out, "done", "smoke.json"), res)
    say("smoke: %s; peak %s -> %s x %s" % ({c: v["ok"] for c, v in res["cases"].items()}, res["peak_bytes"],
                                          res.get("nproc"), res.get("mf")))
    if okc:
        done_phase(a.out, "smoke", dict(ok=True, cases=okc, mf=res.get("mf"), nproc=res.get("nproc")))
    return 0 if okc else 5


def runs_tasks(out, cfg, C):
    jp, plan = rjson(P(out)["jplan"]), rjson(P(out)["plan"])
    T = []
    for c in C:
        for n in jp["cases"][c]["herm"]:
            d = herm_dir(P(out)["runs"], c, n)
            tid = "herm_%s_N%05d" % (c, n)
            T.append(Task(tid, lock_cmd(out, cfg, c, n, P(out)["runs"]),
                          case_env(out, cfg, dict(BN_FINAL_MARK=os.path.join(out, "done", tid + ".final"))), "solver",
                          (), float(n) * 1.0,
                          done=lambda d=d: os.path.isfile(os.path.join(d, "bn_lock.json")) and
                          os.path.isfile(os.path.join(d, "summary.json"))))
        T += [cmp_task(out, cfg, t) for t in plan["tasks"] if t["case"] == c]
    return T


def runs(a, cfg):
    sm = rjson(os.path.join(a.out, "done", "smoke.json"), {}) or {}
    if not sm.get("ok"):
        say("runs: REFUSED (smoke not ok)")
        return 2
    clean_parent_env()
    set_mf(cfg)
    os.environ["CS_MF_SOLVER"] = "%.3f" % float(sm["mf"])
    C = cases_ok(a.out, cfg, "smoke")
    T = runs_tasks(a.out, cfg, C)
    rc = pool(a.out, T, "S3 HERM ladder + S4 comparators, %d tasks" % len(T), int(sm["nproc"]))
    done_phase(a.out, "runs", dict(ok=True, rc=rc, n=len(T)))
    return 0


# ------------------------------------------------------------------------------------------------ vtable
def completed_herm(out, c, jp):
    import hl_job as J
    got = []
    for n in jp["cases"][c]["herm"]:
        d = herm_dir(P(out)["runs"], c, n)
        if J.nof_accept(d, None)[0] and not os.path.isfile(os.path.join(d, "bn_guard.json")):
            got.append(n)
    return got


def completed_ark(out, c, scheme, variant):
    d = os.path.join(out, "cmp", "%s__%s" % (scheme, variant), c)
    Ns = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit() and \
                (rjson(os.path.join(d, f), {}) or {}).get("completed"):
            Ns.append(int(f[1:-5]))
    return sorted(Ns)


def table_tasks(out, cfg, c, jp):
    p = P(out)
    T = []
    hs = completed_herm(out, c, jp)
    if hs:
        sel = sorted(set([hs[0], mid(hs), hs[-1]]))
        tj = os.path.join(out, "tables", "%s__main.json" % c)
        T.append(Task("table_main_%s" % c, entry(os.path.join(CS16, "cs_table.py"), "table", "--case", c, "--out", out,
                                                  "--work", p["work"], "--tag", "main", "--dts",
                                                  "hermes:%s" % ",".join(str(n) for n in sel)),
                      case_env(out, cfg), "table", (), 1.0,
                      done=lambda tj=tj: bool((rjson(tj, {}) or {}).get("complete"))))
    v = cfg["comparators"]["variant_ark"]
    dts = []
    for s in ("ark3", "ark4"):
        Ns = completed_ark(out, c, s, v)
        if Ns:
            dts.append("%s:%s" % (s, ",".join(str(n) for n in Ns)))
    if dts:
        tj = os.path.join(out, "tables", "%s__cmp20.json" % c)
        T.append(Task("table_cmp20_%s" % c, entry(os.path.join(CMP20, "cmp20_table.py"), "--plan", p["plan"], "--case",
                                                   c, "--", "table", "--case", c, "--out", out, "--work", p["work"],
                                                   "--dts", *dts, "--tag", "cmp20"),
                      case_env(out, cfg), "table", (), 1.0,
                      done=lambda tj=tj: bool((rjson(tj, {}) or {}).get("complete"))))
    return T


def vtable(a, cfg):
    clean_parent_env()
    set_mf(cfg)
    jp = rjson(P(a.out)["jplan"])
    res = {}
    for c in cases_ok(a.out, cfg, "smoke"):
        T = table_tasks(a.out, cfg, c, jp)
        rc = pool(a.out, T, "V2 price tables of %s (alone on the card)" % c, 1)
        res[c] = dict(rc=rc, tables={t.id: bool(t.done_fn()) for t in T})
    wjson(os.path.join(a.out, "done", "vtable.json"), res)
    done_phase(a.out, "vtable", dict(ok=all(all(v["tables"].values()) for v in res.values()), cases=res))
    return 0


def tables(a, cfg):
    import jx_tables
    return jx_tables.main(["--config", cfg["_path"], "--out", a.out])


# ------------------------------------------------------------------------------------------------ dry
def dry(a, cfg):
    """the whole plan with ASSUMED numbers (no record is read): N_s = W = --guess-w per case"""
    import cs9
    okc, why = config_ok(cfg)
    okl, _ = lock_code_ok(cfg)
    card = float(os.environ.get("CS_CARD_MIB", "46068"))
    labs = JC.labels(cfg)
    guess = dict(zip(labs, [int(x) for x in (a.guess_w or "40,40,65,150,300").split(",")]))
    cases = {c: dict(group="cs16", flow="HIT", kappa0=JC.pr_of(c, cfg), W=guess[c], h=float(cfg["case"]["T_window"]) /
                     guess[c], floor=None) for c in labs}
    plan, jp = make_plan(cfg, cases, {c: int(round(1.3 * guess[c])) for c in labs})
    n_herm = sum(len(v["herm"]) for v in jp["cases"].values())
    n_ark = sum(1 for t in plan["tasks"] if t["kind"] == "rung")
    n_ext = sum(1 for t in plan["tasks"] if t["kind"] == "extend")
    n_rk = sum(1 for t in plan["tasks"] if t["kind"] == "explicit")
    say("config ok %s %s; lock code (this tree) %s; labels %s" % (okc, why, okl, labs))
    for c, v in jp["cases"].items():
        say("  %s: W %d, N_s %d -> HERM %s" % (c, cases[c]["W"], v["N_s"], v["herm"]))
    for t in plan["tasks"][:8]:
        say("  task %s" % json.dumps(t)[:200])
    mf = float(cfg["job"]["mf"]["solver"])
    pk, need, lim = cs9.packing_ok(int(cfg["job"]["max_procs"]), mf, card)
    say("runs: %d HERM rungs + %d ARK rungs + %d ARK extensions (<= 4 runs each) + %d RK searches (<= 16 probes + 4 "
        "runs each); packing %d x %.3f on %.0f MiB -> %.0f (limit %.0f): %s" % (
            n_herm, n_ark, n_ext, n_rk, int(cfg["job"]["max_procs"]), mf, card, need, lim, "OK" if pk else "REFUSED"))
    wjson(os.path.join(a.out, "dry_plan.json"), dict(config_ok=okc, why=why, lock_code_ok=okl, plan=plan, jplan=jp,
                                                     counts=dict(herm=n_herm, ark_rungs=n_ark, ark_ext=n_ext,
                                                                 rk_explicit=n_rk),
                                                     packing=dict(ok=pk, need=need, limit=lim)))
    return 0 if (okc and pk) else 2


PHASES = dict(stage=stage, gate=gate, s0=s0, build=build, bisect=bisect, plan=plan_phase, smoke=smoke, runs=runs, vtable=vtable,
              tables=tables, dry=dry)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=tuple(PHASES))
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--guess-w", default=None)
    a = ap.parse_args(argv)
    cfg = JC.load_cfg(a.config)
    JC.register(cfg)
    os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    if a.cmd != "dry":
        okc, why = config_ok(cfg)
        if not okc:
            say("REFUSED: config %s" % why)
            return 2
    return PHASES[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
