"""cgp.py -- the two 3-D comparator-gap jobs (10 Nov 2026; decisions ../LOG.md).  Prepared, NOT submitted.

Job HQ (part 'hq', high q: Kelvin-Helmholtz KHr_64, Taylor-Green TGVL_64; smooth flux, the reference and window 2000 of
the high-q lean job 2, run_ltj2):
  stage   byte copies from run_ltj2 (job input CGP_SRC_OUT, read only): the two smooth-flux reference records, the OLD-rule
          g10_plain arm rows, every stored comparator run (RK3 / ARK4 / ARK3, cold) and every finished exact-search record
          of the g10_plain rows; never .error.json / .attempts.json (the stale ImportError / monitor-crash rows that ended
          the run_ltj2 RK4 tasks and the TGV RK3 task with rc 1, INCIDENT_LOG 8 Nov).  The reference grid folders are
          symlinked read only (CGP_SRC_WORK).  The locked L40S price tables of KH / TGV are copied into this job's price root.
  arms    plain Picard, NEW rule g10p (rhem3 preset 'g10p', hfa arm 'g10p_plain' registered in-process), FULL T, the
          run_ltj2 ladders KH 100 80 65 50 40 33 25 20 and TGV 80 65 50 40 33 25 20.
  cmp     RK3 / RK4 / ARK3 / ARK4 (cold), both norms, exact integer search at every rung of BOTH rules (old g10_plain rows =
          the staged ones, new g10p_plain rows = this job's).  The staged runs are the cache: finished searches are
          skipped, every new search reuses the stored runs and runs only the missing N (deeper than the stored ones
          wherever the new error has no bracket; cap N = 4 W = h_RK3 / 4, as every lean search).  RK4 and the TGV RK3
          stability record + searches run from scratch (none stored).
Job LQ (part 'lq', low q: hot bump HOT_64, weak heater Q1a_64, constant-density strong heater SHC_64):
  Sanaa 10 Nov: the three new low-q cases use the NEW rule g10p only (default, no switch).
  HOT_64 / Q1a_64: the lowq registry cases (lowq_g10: window 6200 / 1010, ladders 124 62 31 16 8 4 / 10 8); the smooth-flux
          reference triple is built in the job (sfc ref, as every lean job); their locked L40S price tables are copied.
  SHC_64: = the parent H1 verbatim (ljc setup, stored h_RK3 1.1148977326439335e-05, W 3393, the trimmed ladder of the
          setup record); setup -> L40S prices (exclusive) -> reference -> arms, exactly as the SHC job (strong_heater_const).
  arms    g10p_plain at every rung; cmp RK3 / RK4 / ARK3 / ARK4 cold, both norms (ARK3 / ARK4 warm-started search,
          ltj_warm, as the running low-q job; RK3 / RK4 cold), targets = the g10p rows.
Both: ltj.py's scheduler (admission by measured GPU memory, no preallocation, no memory fraction), markers state/rc/*.rc
(a requeue resumes; finished runs / searches are files), the per-step probe + finiteness guard, record-only pre-science
checks, the stamped tree first on sys.path, the Monitor.dump fix (g1s import).  Every input / output path is a job input
(CGP_* environment, refused when unset).

In-process patches (applied at import, in EVERY process):
  P1 hfa.ARMS['g10p_plain'] = plain Picard, rhem3 preset g10p (the phase-1 test's V9 = hfa.wire_scheme with {'preset':
     'g10p'}, substep_net off).
  P2 ltj.JOBS['cgh'] (KHr_64, TGVL_64), ['cgl'] (HOT_64, Q1a_64), ['cgs'] (SHC_64, new case, ljc setup).
  P3 foc.ARMS['highq'] = (g10_plain, g10p_plain); foc.ARMS['lowq'] = (g10p_plain,): the comparator searches target
     exactly these arms' rows (hfa ark3: --arm-prefix g10_,g10p_ / g10p_).
  P4 ltj.Monitor.dump -> g1s._dump_fixed (first observed state non-finite: recorded, not a code error).
Commands
  python -B cgp.py config --part hq|lq --py PY --out O --work W --code-root D --price-root P --case-root CR --write F
  python -B cgp.py stage  --part hq|lq --out O --work W --price-root P --src-prices SP [--src-out S --src-work SW]
  <jax py> -B cgp.py setup|prices|ref|arms|ark3|cmp ...                  ltj.main, unchanged (LTJ_JOB = the case's key)
  <jax py> -B cgp.py armsmoke --out O --work W                          (CPU dry run) hfa arms g10p_plain on TGV16
  python -B cgp.py report --part hq|lq --out O --price-root P [--final] (no jax) md/CMP_GAPS_<PART>.md + csv
Exit 0 ok; 1 failed; 2 refused."""
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:                                    # the stamped tree FIRST (lean D10), before any import
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "lean_two_jobs", "code"), os.path.join(S5, "g10_stop_fix", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import g1s as G1  # noqa: E402  (imports ltj: sfc -> foc -> lowq -> hfa ... no jax; installs the Monitor.dump fix)

L = G1.L
S, F, H = L.S, L.F, L.H
CAMP = H.CAMPAIGN
NEW_ARM, OLD_ARM, PRESET = "g10p_plain", "g10_plain", "g10p"
HQ_LADDERS = dict(L.SPEC_LADDERS)                        # run_ltj2's: KH 100 ... 20, TGV 80 ... 20, window 2000
CASES = {
    "KHr_64": dict(part="hq", job="cgh", window=2000, rungs=HQ_LADDERS["KHr_64"][1]),
    "TGVL_64": dict(part="hq", job="cgh", window=2000, rungs=HQ_LADDERS["TGVL_64"][1]),
    "HOT_64": dict(part="lq", job="cgl", window="auto", rungs="auto"),
    "Q1a_64": dict(part="lq", job="cgl", window="auto", rungs="auto"),
    "SHC_64": dict(part="lq", job="cgs", window="auto", rungs="auto", new=True),
}
PARTS = {"hq": dict(cases=("KHr_64", "TGVL_64"), arms_run=(NEW_ARM,), targets=(OLD_ARM, NEW_ARM), prefix="g10_,g10p_",
                    warm=False, words="high q: KH / TGV, g10p full T + RK3 / RK4 / ARK3 / ARK4 exact searches at the old "
                                      "(staged) and new rule's errors"),
         "lq": dict(cases=("HOT_64", "Q1a_64", "SHC_64"), arms_run=(NEW_ARM,), targets=(NEW_ARM,), prefix="g10p_",
                    warm=True, words="low q: HOT / Q1a / SHC, g10p (Sanaa 10 Nov) + RK3 / RK4 / ARK3 / ARK4 exact "
                                     "searches")}
JOBKEYS = {"cgh": dict(cases=("KHr_64", "TGVL_64"), arms=("plain",), new=False,
                       ident={"KHr_64": "KHr_64", "TGVL_64": "TGVL_64"}, words="comparator gaps, high q (g10p)"),
           "cgl": dict(cases=("HOT_64", "Q1a_64"), arms=("plain",), new=False, ident={},
                       words="comparator gaps, low q registry cases (g10p)"),
           "cgs": dict(cases=("SHC_64",), arms=("plain",), new=True, ident={"SHC_64": "H1_64"},
                       words="comparator gaps, constant-density strong heater (g10p)")}
COMPS = ("rk3", "rk4", "ark3", "ark4")
NORMS = ("rel_l2", "scheme")
DECLARED_MIB = dict(L.DECLARED_MIB, stage=1024)
PRICE_CASES = {"hq": ("KHr_64", "TGVL_64"), "lq": ("HOT_64", "Q1a_64")}   # locked tables copied (SHC: built in the job)
PATCHES = []


class Refused(Exception):
    pass


def say(msg):
    print("[cgp %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ------------------------------------------------------------------------------------------------ in-process patches
def _patch():
    if NEW_ARM not in H.ARMS:                                     # P1
        H.G10_WORDS[NEW_ARM] = "g10p (stop rule v3, Sanaa 9 Nov): plain Picard, no net"
        H.ARMS[NEW_ARM] = dict(net=False, substep_net="off", opts={"preset": PRESET}, words=H.G10_WORDS[NEW_ARM],
                               floorfix=True, continue_on_break=True)
        PATCHES.append("hfa.ARMS[%r] = plain Picard, preset %s" % (NEW_ARM, PRESET))
    for k, d in JOBKEYS.items():                                  # P2
        if k not in L.JOBS:
            L.JOBS[k] = dict(d)
            PATCHES.append("ltj.JOBS[%r] = %s" % (k, d["cases"]))
    if tuple(F.ARMS.get("highq", ())) != (OLD_ARM, NEW_ARM):      # P3
        F.ARMS["highq"] = (OLD_ARM, NEW_ARM)
        PATCHES.append("foc.ARMS['highq'] = %s" % (F.ARMS["highq"],))
    if tuple(F.ARMS.get("lowq", ())) != (NEW_ARM,):
        F.ARMS["lowq"] = (NEW_ARM,)
        PATCHES.append("foc.ARMS['lowq'] = %s" % (F.ARMS["lowq"],))
    if getattr(L.Monitor.dump, "_g1s", None):                     # P4 (installed by the import of g1s)
        PATCHES.append("ltj.Monitor.dump = g1s._dump_fixed")


_patch()


def check_patches():
    ok = (H.ARMS.get(NEW_ARM, {}).get("opts") == {"preset": PRESET} and all(k in L.JOBS for k in JOBKEYS)
          and F.ARMS["highq"] == (OLD_ARM, NEW_ARM) and F.ARMS["lowq"] == (NEW_ARM,)
          and getattr(L.Monitor.dump, "_g1s", None) is True)
    return ok, list(PATCHES)


def check_arm(arm):
    """this job RUNS the new-rule arm only; g10p = g10 + stop rule v3 (stop_v3 on, plain floors 3e-10, no piece cap,
    skip-after-fallback off), as the phase-1 test's V9"""
    if arm != NEW_ARM:
        raise Refused("arm %r: this job runs %s only (old-rule rows are staged, never rerun)" % (arm, NEW_ARM))
    spec = H.ARMS.get(arm)
    if not spec or spec.get("net") or spec.get("substep_net") != "off" or (spec.get("opts") or {}) != {"preset": PRESET}:
        raise Refused("hfa.ARMS[%r] is not plain Picard with preset %s (%s)" % (arm, PRESET, spec))
    from integrators.scheme import rhem3 as R3
    sw = R3.preset_switches(PRESET)
    want = {"stop_v3": "on", "newton_tol": 3.0e-10, "piece_floor": 3.0e-10, "piece_stop_cap": None,
            "skip_after_fallback": "off"}
    bad = {k: sw.get(k) for k, v in want.items() if sw.get(k) != v}
    if bad:
        raise Refused("rhem3 preset %s is not stop rule v3: %s" % (PRESET, bad))
    return spec


def _need_job(case):
    want = CASES[case]["job"]
    if os.environ.get("LTJ_JOB") != want:
        raise Refused("case %s needs LTJ_JOB=%s (got %r)" % (case, want, os.environ.get("LTJ_JOB")))


def _env_req(k):
    v = os.environ.get(k)
    if not v:
        raise Refused("job input %s is not set" % k)
    return v


# ------------------------------------------------------------------------------------------------ config (no jax)
def task_config(a):
    """stage (no jax) -> per case: [SHC: setup -> prices (exclusive)] -> ref (gate; hq: the staged record, a no-op) ->
    arms g10p (full T, the ladder) -> cmp rk3 / rk4 / ark3 / ark4, both norms (deps: ref rc 0 + arms FINISHED, any rc)"""
    part = PARTS[a.part]
    py, me = a.py, os.path.abspath(__file__)
    Lc = lambda *x: [py, "-B", me] + [str(y) for y in x]                     # noqa: E731
    base = ["--out", a.out, "--work", a.work]
    wc = "shared GPU (comparator-gap job %s: up to %d processes on one L40S, admitted by measured memory)" % (
        a.part, a.max_procs)
    T = []

    def add(tid, typ, deps, cmds, env, exclusive=False, **kw):
        T.append(dict(id=tid, type=typ, deps=list(deps), cmds=cmds, env=dict(env), cwd=a.code_root,
                      exclusive=bool(exclusive), log=os.path.join(a.out, "log", "task_%s.log" % tid.replace(":", "_")),
                      **kw))
    st = ["--part", a.part, "--out", a.out, "--work", a.work, "--price-root", a.price_root, "--src-prices", a.src_prices]
    if a.part == "hq":
        st += ["--src-out", a.src_out, "--src-work", a.src_work]
    add("stage:%s" % a.part, "stage", [], [Lc("stage", *st)], {"LTJ_JOB": "none"})
    for c in part["cases"]:
        d = CASES[c]
        env = {"FOC_WALL_CONDITION": wc, "LTJ_JOB": d["job"]}
        if d.get("new"):
            env["LTJ_CASE_ROOT"] = a.case_root
        pre = ["stage:%s" % a.part]
        if d.get("new"):
            add("setup:%s" % c, "setup", pre, [Lc("setup", "--case", c)], env)
            add("prices:%s" % c, "prices", ["setup:%s" % c], [Lc("prices", "--case", c, "--price-root", a.price_root)],
                env, exclusive=True)
            pre = pre + ["setup:%s" % c]
        rcmd = ["ref", *base, "--case", c] + (["--stock-work", a.stock_work] if a.stock_work else [])
        add("ref:%s" % c, "ref", pre, [Lc(*rcmd)], env, gate=True)
        w = d["window"]
        rs = d["rungs"] if isinstance(d["rungs"], str) else ",".join(str(x) for x in d["rungs"])
        for arm in part["arms_run"]:
            add("arms:%s:%s" % (c, arm), "arms_plain", ["ref:%s" % c],
                [Lc("arms", *base, "--case", c, "--arm", arm, "--rungs", rs, "--window-h", w)], env, arms=True)
        deps = ["ref:%s" % c] + ["~arms:%s:%s" % (c, arm) for arm in part["arms_run"]]
        ws = ("--search-start", "warm") if part["warm"] else ()
        for s in COMPS:
            if s == "ark3":
                cmds = [Lc("ark3", *base, "--case", c, "--allow-ark3", "--window-h", w, "--norm", n, "--ark3-variant",
                           "cold", "--arm-prefix", part["prefix"], *ws) for n in NORMS]
            else:
                cmds = [Lc("cmp", *base, "--case", c, "--scheme", s, "--variant", "cold", "--norm", n,
                           *(ws if s == "ark4" else ())) for n in NORMS]
            add("cmp:%s:%s" % (c, s), "cmp_%s" % s, deps, cmds, env)
    return dict(budget=a.budget, margin_mib=a.margin_mib, max_procs=a.max_procs, poll_s=5, settle_s=20, max_tries=2,
                declared_mib=dict(DECLARED_MIB), tasks=T, job="cgp_%s" % a.part, words=part["words"],
                patches=list(PATCHES))


def config(a):
    check_arm(NEW_ARM)
    for k in ("out", "work", "price_root", "src_prices", "code_root"):
        if not getattr(a, k):
            raise Refused("config: --%s is required" % k.replace("_", "-"))
    if a.part == "hq" and not (a.src_out and a.src_work):
        raise Refused("config hq: --src-out and --src-work (run_ltj2's OUT and WORK) are job inputs")
    if a.part == "lq" and not a.case_root:
        raise Refused("config lq: --case-root (the SHC setup root) is a job input")
    cfg = task_config(a)
    os.makedirs(os.path.dirname(os.path.abspath(a.write)), exist_ok=True)
    with open(a.write, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(cfg, indent=1))
    say("config %s: %d tasks (%s) -> %s; patches %s" % (a.part, len(cfg["tasks"]), cfg["words"], a.write, PATCHES))
    return 0


# ------------------------------------------------------------------------------------------------ stage (no jax)
STAGE_SUBS = ("runs", "cmp", "ark3", "cmpmatch", "match", "match_scheme")


def stage_keep(rel):
    """which run_ltj2 files the high-q stage copies (relative to json/<camp>): the old-rule arm rows and the searches /
    stability records OF THOSE ROWS, every comparator run; never the net arms, never error / attempts rows"""
    parts = rel.replace("\\", "/").split("/")
    if parts[0] not in STAGE_SUBS:
        return False
    if os.path.basename(rel).endswith(G1.SKIP_SUFFIX) or ".tmp" in os.path.basename(rel):
        return False
    if parts[0] == "runs":
        return len(parts) >= 3 and parts[1].split("__")[0] == OLD_ARM
    if parts[0] in ("match", "match_scheme"):
        return len(parts) >= 3 and parts[1].split("__")[0] == OLD_ARM
    if parts[0] == "cmpmatch":
        return len(parts) >= 4 and parts[2].split("__")[0] == OLD_ARM
    return True                                          # cmp/<scheme>/<case>__T<w>/N*.json, stability, ark3/<case>/N*.json


def stage(a):
    """idempotent; copies are tmp + rename, never overwritten (g1s.Stager); destinations = this job's roots only"""
    part = PARTS[a.part]
    srcs = [x for x in (a.src_out, a.src_work, a.src_prices) if x]
    stg = G1.Stager([a.out, a.work, a.price_root], srcs)
    t0 = G1.utc()
    for c in PRICE_CASES[a.part]:
        d = os.path.join(a.src_prices, c)
        if not os.path.isdir(d):
            stg.refused.append(dict(src=d, note="locked price table missing: the report prices nothing for %s" % c))
            continue
        for root, _ds, fs in os.walk(d):
            for f in sorted(fs):
                if ".tmp" not in f:
                    sp = os.path.join(root, f)
                    stg.copy(sp, os.path.join(a.price_root, os.path.relpath(sp, a.src_prices)), "locked L40S price table")
    n = 0
    if a.part == "hq":
        sj = G1.jroot(a.src_out)
        for c in part["cases"]:
            p = os.path.join(sj, "reference", "%s.json" % c)
            if not os.path.isfile(p):
                stg.refused.append(dict(src=p, note="reference record missing: ref task will try to BUILD it"))
            else:
                stg.copy(p, os.path.join(G1.jroot(a.out), "reference", "%s.json" % c), "reference record (run_ltj2)")
            g = os.path.join(a.src_work, "reference", c)
            if os.path.isdir(g):
                stg.link(g, os.path.join(a.work, "reference", c), "reference grid (run_ltj2, read only)")
            else:
                stg.refused.append(dict(src=g, note="reference grid folder missing"))
        for sub in STAGE_SUBS:
            for root, _ds, fs in os.walk(os.path.join(sj, sub)):
                for f in sorted(fs):
                    sp = os.path.join(root, f)
                    rel = os.path.relpath(sp, sj)
                    if not (stage_keep(rel) and G1._json_ok(sp)):
                        continue
                    if not any(("/%s" % c) in "/" + rel.replace("\\", "/") for c in part["cases"]):
                        continue
                    stg.copy(sp, os.path.join(G1.jroot(a.out), rel), "run_ltj2 stored run / search (cache)")
                    n += 1
    man = dict(part=a.part, utc_start=t0, utc_end=G1.utc(), job=os.environ.get("SLURM_JOB_ID"),
               restart=os.environ.get("SLURM_RESTART_COUNT"),
               sources=dict(out=a.src_out, work=a.src_work, prices=a.src_prices),
               destinations=dict(out=a.out, work=a.work, price_root=a.price_root), n_json_staged=n,
               n_items=len(stg.items), refused=stg.refused, items=stg.items,
               rule="read-only sources; byte copies tmp + rename, never overwritten; error / attempts rows never copied "
                    "(they ended run_ltj2's RK4 and TGV RK3 tasks with rc 1); net-arm rows never copied")
    seg = "%s_%s" % (os.environ.get("SLURM_JOB_ID") or "nojob", os.environ.get("SLURM_RESTART_COUNT") or "0")
    mp = os.path.join(G1.jroot(a.out), "cgp_stage", "STAGE_%s_%s.json" % (a.part, seg))
    G1.wjson(mp, man)
    say("stage %s: %d items (%d new copies), %d run / search json staged, %d refused -> %s" % (
        a.part, len(stg.items), sum(1 for x in stg.items if x.get("status") == "new"), n, len(stg.refused), mp))
    for r in stg.refused:
        say("stage %s: REFUSED/MISSING %s" % (a.part, r))
    return 0


# ------------------------------------------------------------------------------------------------ armsmoke (CPU dry run)
def armsmoke(a):
    """CPU dry run: hfa's real ref (toy base) + arms entry point on TGV16 (window 4 h_RK3, N 3) for g10p_plain in THIS
    process (the cgp -> g1s -> ltj import chain of every task).  Requires a completed row and preset g10p effective with
    the stop-rule-v3 switches; every integrators / ml3d module from the stamped tree."""
    import glob
    import nnj as NJ
    W = L.SMOKE_W
    toy = ["--window", str(W), "--grid-every", "2"]
    NJ.case_of(L.SMOKE_CASE, W)
    sj = os.environ.pop("SLURM_JOB_ID", None)
    ok = []
    try:
        if not os.path.exists(H.ref_json(a.out, L.SMOKE_CASE)):
            rc = H.main(["ref", "--out", a.out, "--work", a.work, "--case", L.SMOKE_CASE, "--toy-base", "2"] + toy)
            ok.append(("hfa ref (toy) rc 0", rc == 0))
        rc = H.main(["arms", "--out", a.out, "--work", a.work, "--case", L.SMOKE_CASE, "--arm", NEW_ARM, "--Ns", "3"] + toy)
        ok.append(("hfa arms %s N 3: rc 0" % NEW_ARM, rc == 0))
    finally:
        if sj is not None:
            os.environ["SLURM_JOB_ID"] = sj
    ps = sorted(glob.glob(os.path.join(G1.jroot(a.out), "runs", NEW_ARM + "*", "%s_N0003.json" % L.SMOKE_CASE)))
    row = json.load(open(ps[0])) if ps else {}
    so = row.get("scheme_options") or {}
    want = H.expected_options(H.ARMS[NEW_ARM])
    ok.append(("one row (%s)" % ps, len(ps) == 1 and bool(row)))
    ok.append(("row status %r completed %r Nt %r err_T_rel_l2 %r" % (row.get("status"), row.get("completed"),
                                                                      row.get("Nt"), row.get("err_T_rel_l2")),
               str(row.get("status", "")).startswith("ok") and row.get("completed") is True and row.get("Nt") == 3
               and H.fin(row.get("err_T_rel_l2"))))
    ok.append(("preset g10p effective (preset %r, stop_v3 %r, skip_after_fallback %r)" % (
        so.get("preset"), so.get("stop_v3"), so.get("skip_after_fallback")),
        so.get("preset") == PRESET and so.get("stop_v3") == "on" and all(so.get(k) == v for k, v in want.items()
                                                                       if k != "theta")))
    for k in ("ledger", "steps_detail", "counters", "err_T_scheme_norm"):
        ok.append(("row records %s" % k, row.get(k) is not None))
    n, bad = L.tree_check()
    ok.append(("all %d integrators/ml3d modules from the stamped tree (outside: %s)" % (n, bad[:3]), n > 0 and not bad))
    for k, v in ok:
        say("armsmoke: %s %s" % ("OK  " if v else "FAIL", k))
    return 0 if all(v for _k, v in ok) else 1


# ------------------------------------------------------------------------------------------------ CLI
def _ap(argv, spec):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    for k, kw in spec:
        ap.add_argument("--" + k, **kw)
    return ap.parse_args(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else None
    try:
        if cmd == "config":
            a = _ap(argv, [("part", dict(required=True, choices=tuple(PARTS))), ("py", dict(required=True)),
                           ("out", dict(default=None)), ("work", dict(default=None)), ("code-root", dict(default=None)),
                           ("price-root", dict(default=None)), ("src-prices", dict(default=None)),
                           ("src-out", dict(default=None)), ("src-work", dict(default=None)),
                           ("stock-work", dict(default=None)), ("case-root", dict(default=None)),
                           ("write", dict(required=True)), ("budget", dict(type=float, default=0.92)),
                           ("margin-mib", dict(type=int, default=2048)), ("max-procs", dict(type=int, default=8))])
            return config(a)
        if cmd == "stage":
            a = _ap(argv, [("part", dict(required=True, choices=tuple(PARTS))), ("out", dict(required=True)),
                           ("work", dict(required=True)), ("price-root", dict(required=True)),
                           ("src-prices", dict(required=True)), ("src-out", dict(default=None)),
                           ("src-work", dict(default=None))])
            if a.part == "hq" and not (a.src_out and a.src_work):
                raise Refused("stage hq: --src-out and --src-work are required")
            return stage(a)
        if cmd == "report":
            import cgp_report as CR
            return CR.main(argv[1:])
        if cmd == "armsmoke":
            os.environ.setdefault("LTJ_JOB", "cgh")
            L.wire(os.environ["LTJ_JOB"])
            return armsmoke(_ap(argv, [("out", dict(required=True)), ("work", dict(required=True))]))
        if cmd in ("setup", "prices", "ref", "arms", "ark3", "cmp"):
            c = L._opt(argv, "--case")
            if c not in CASES:
                raise Refused("%s: case %r is not one of %s" % (cmd, c, sorted(CASES)))
            _need_job(c)
            ok, pw = check_patches()
            if not ok:
                raise Refused("%s: the in-process patches are not active (%s)" % (cmd, pw))
            if cmd == "arms":
                check_arm(L._opt(argv, "--arm"))
                say("arms %s %s: patches %s" % (c, NEW_ARM, pw))
            if cmd == "ark3":
                pre = PARTS[CASES[c]["part"]]["prefix"]
                if L._opt(argv, "--arm-prefix") != pre:
                    raise Refused("ark3: --arm-prefix must be %r" % pre)
            return L.main(argv)
        raise Refused("unknown command %r" % cmd)
    except (Refused, G1.Refused, L.Refused, S.Refused, F.Refused, H.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
