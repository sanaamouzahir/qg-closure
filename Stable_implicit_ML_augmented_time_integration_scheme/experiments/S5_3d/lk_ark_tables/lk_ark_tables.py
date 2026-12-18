"""lk_ark_tables.py -- ADDITIVE driver for the ARK3 solve-family price tables of the 2-D Lecoanet cases (18 Dec 2026).

What it runs: lk_job.py's `cmptable` phase body (tree f7081a36), i.e. cmp20_table.py UNCHANGED through lk_chain's entry,
one case at a time ALONE on the card under cs9's pool (cap = lk_job.GRID[grid]['table']), writing
<case>__cmp20.json = the rcs.py 1b542438 V2 protocol (gen_states / state_keys / solve_family / quad_fit; 5 reps x 20,
3 rounds) on the SAME 5 sample states as the case's own main table.  Nothing of the tree is changed.

Why not `lk_job.py cmptable`:
  1. cmptable starts with need(stage, plan, smoke, runs).  Neither RUN has phase_runs (256: job 30431135 cancelled in
     its runs phase; 512: job 30433927 hit the storage quota).  Here every listed ARK3 rung is checked instead:
     done/<task>.rc with rc 0, N<N>.json completed, N<N>_wp.json solves_check ok; and the listed N's must be EXACTLY
     lk_job.completed_ark(RUN, case, 'ark3') (the set cmptable itself would time).  ARK4: no completed rung (checked),
     so no ARK4 family.
  2. Everything is written into a NEW folder (--new): tables, work/samples (the main table's 3 sample files COPIED,
     sha256-checked), done / log (pool markers), identity, checks, report.  RUN is only read; a stat manifest of every
     RUN path a child is pointed at is taken before and after each table and must be unchanged (else rc 9).
     Child env = lk_job.case_env(RUN, task) with LK_IDENTITY_DIR -> NEW/identity.

Subcommands (the job runs them in this order; see lk_ark_tables.slurm):
  gate3d  (CPU) the pricing path check on REAL artefacts: cmp20_price.price_new re-prices every completed ARK run of
          the stored 3-D cmp20 run (job 29752695: TGV kappa0 0.2 / 0.4, KH kappa0 0.0336) from its stored
          <case>__cmp20.json + main tables; every cost must equal report/runs_priced.csv EXACTLY (float ==).
  tables  (GPU) the ARK3 tables, one case at a time, alone (see above).
  check   (CPU) per case: table complete, tag cmp20, families == {ark3_r@N<n>}, the SAME 5 states (names, c) as the main
          table and the staged sample files byte-identical to RUN's; NaN guard (no non-finite number anywhere in the
          table's summary / per-state timings / fits); every listed ARK3 run priced by cmp20_price.price_new with the
          new table: per-rung fit at its OWN N from table cmp20, per-solve k, nothing missing, finite;
          lk_chain.identity_check on NEW/identity; table sha256 list (report/TABLES_SHA256.txt).
    python -B lk_ark_tables.py gate3d|tables|check --tree SI --new NEW [--cmp3d RUN3D] [--only CASE]
Exit: 0 ok; 2 refused (inputs / env); 4 a table failed; 5 gate3d not exact; 6 check failed; 9 RUN touched."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time

TREE_COMMIT = "f7081a36ebb5bc3bed50f131a7cbf4abe0a54c7c"
SCR = "/orcd/scratch/orcd/010/sanaamz"
R256 = SCR + "/lecoanet_kh2d/sweep_256_1"
R512 = SCR + "/lecoanet_kh2d/sweep_512_c1em2"
CMP3D = SCR + "/cmp20/run_2"
# the production spec (Sanaa / main 18 Dec): case, grid, RUN, the completed ARK3 rungs (timed), completed ARK4 (none)
SPEC = [dict(case="LKHc2em5_256", grid=256, run=R256, ark3=[1272, 2242], ark4_completed=[], gpu="L40S"),
        dict(case="LKHc1em2_256", grid=256, run=R256, ark3=[1273, 2242], ark4_completed=[], gpu="L40S"),
        dict(case="LKHc4em2_256", grid=256, run=R256, ark3=[1274, 2245], ark4_completed=[], gpu="L40S"),
        dict(case="LKHc1em2_512", grid=512, run=R512, ark3=[2558, 4508], ark4_completed=[], gpu="L40S")]
GATE3D_CASES = ("TGVk0p2_64", "TGVk0p4_64", "KHk0p0336_64")
GATE3D_SV = ("ark3__warm", "ark4__warm", "ark4__cold")
# the job header every lk_ark_tables slurm must carry (lint_slurm; memory orcd-bad-node3006 UPDATE 8 Dec = 15 nodes)
EXCLUDE = ("node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,"
           "node3205,node3505,node3512,node2433")
JOB_NAME = "Step probe"


def say(m):
    print("[lk_ark_tables %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rjson(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ------------------------------------------------------------------------------------------------ the tree
def tree_paths(tree):
    SI = os.path.abspath(tree)
    S5 = os.path.join(SI, "experiments", "S5_3d")
    return SI, S5, os.path.join(S5, "lecoanet_kh2d"), os.path.join(S5, "cmp20")


def import_tree(tree):
    """the stamped tree FIRST on sys.path (lk_chain.tree_first's rule), then lk_job / cmp20_price from it"""
    SI, S5, K, C20 = tree_paths(tree)
    while SI in sys.path:
        sys.path.remove(SI)
    sys.path.insert(0, SI)
    for d in (C20, K):
        if d not in sys.path:
            sys.path.insert(1, d)
    import lk_job as LJ
    import cmp20_price as CP
    for m in (LJ, CP):
        f = os.path.realpath(m.__file__)
        if not f.startswith(os.path.realpath(SI) + os.sep):
            raise SystemExit("lk_ark_tables: %s imported from %s, outside the tree %s" % (m.__name__, f, SI))
    return LJ, CP


def spec_of(a):
    """the production SPEC; --spec-json (a list in SPEC's format) is a laptop-test switch, refused inside Slurm"""
    sp = SPEC
    if a.spec_json:
        if os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("lk_ark_tables: --spec-json is a laptop-test switch; refused inside Slurm")
        sp = json.load(open(a.spec_json))
    if a.only:
        sp = [s for s in sp if s["case"] in a.only.split(",")]
        if not sp:
            raise SystemExit("lk_ark_tables: --only %s matches no case" % a.only)
    return sp


def tid_of(case, N):
    return "ark3_warm__%s__N%05d" % (case, N)


# ------------------------------------------------------------------------------------------------ inputs
def inputs_check(LJ, s):
    """(ok, record): RUN on this tree, the case in its plan (group cs16), the main table complete with its 5 states, every
    listed ARK3 rung finished (rc 0, completed, solves_check ok) and EXACTLY the completed set; no completed ARK4"""
    run, c = s["run"], s["case"]
    why = []
    tree_run = (open(os.path.join(run, "TREE_lk.txt")).read().strip() if os.path.isfile(os.path.join(run, "TREE_lk.txt"))
                else None)
    if tree_run != TREE_COMMIT:
        why.append("RUN TREE_lk.txt %s != %s" % (tree_run, TREE_COMMIT))
    plan = rjson(os.path.join(run, "plan.json"), {}) or {}
    pc = (plan.get("cases") or {}).get(c)
    if not pc or pc.get("group") != "cs16":
        why.append("case %s not in RUN/plan.json as group cs16 (%s)" % (c, pc))
    tm = os.path.join(run, "tables", "%s__main.json" % c)
    main = rjson(tm, {}) or {}
    if not main.get("complete"):
        why.append("main table %s not complete" % tm)
    states = ((main.get("samples") or {}).get("states") or [])
    if [x.get("name") for x in states][:1] != ["c0"] or len(states) != 5:
        why.append("main table states %s (5 expected: c0, 3 RK3 samples, T)" % [x.get("name") for x in states])
    rungs = []
    for N in s["ark3"]:
        d = os.path.join(run, "cmp", "ark3__warm", c)
        rcl = LJ.rjson(os.path.join(d, "N%05d.json" % N), {}) or {}
        rcp = os.path.join(run, "done", tid_of(c, N) + ".rc")
        rc_ok = os.path.isfile(rcp) and any(ln.split()[:1] == ["0"] for ln in open(rcp) if ln.strip())
        wp = (LJ.rjson(os.path.join(d, "N%05d_wp.json" % N), {}) or {}).get("solves_check") or {}
        rungs.append(dict(N=N, rc_marker=rcp, rc0=rc_ok, completed=bool(rcl.get("completed")),
                          solves_check_ok=bool(wp.get("ok")), err_T_rel_l2=rcl.get("err_T_rel_l2")))
        if not (rc_ok and rcl.get("completed") and wp.get("ok")):
            why.append("ARK3 N %d: rc0 %s completed %s solves_check %s" % (N, rc_ok, rcl.get("completed"), wp.get("ok")))
    comp3, comp4 = LJ.completed_ark(run, c, "ark3"), LJ.completed_ark(run, c, "ark4")
    if sorted(comp3) != sorted(s["ark3"]):
        why.append("listed ARK3 %s != completed ARK3 %s (cmptable's own set)" % (s["ark3"], comp3))
    if sorted(comp4) != sorted(s.get("ark4_completed", [])):
        why.append("completed ARK4 %s != expected %s" % (comp4, s.get("ark4_completed", [])))
    rec = dict(case=c, grid=s["grid"], run=run, tree_run=tree_run, plan_case=pc, main_table=tm,
               main_sha256=sha(tm) if os.path.isfile(tm) else None, n_gen=(main.get("samples") or {}).get("n_gen"),
               states=[dict(name=x.get("name"), c=x.get("c"), path=x.get("path")) for x in states], rungs=rungs,
               completed_ark3=comp3, completed_ark4=comp4, why=why, ok=not why)
    return not why, rec


def stage_samples(s, rec, new):
    """copy the main table's 3 RK3 sample files into NEW/work/samples/<case>/ (same names), sha256 equal"""
    c = s["case"]
    dst = os.path.join(new, "work", "samples", c)
    os.makedirs(dst, exist_ok=True)
    out = []
    for st in rec["states"]:
        if not st["path"]:
            continue
        src = os.path.join(s["run"], "work", "samples", c, os.path.basename(st["path"]))
        if not os.path.isfile(src):
            raise SystemExit("lk_ark_tables: sample %s missing" % src)
        hs = sha(src)
        to = os.path.join(dst, os.path.basename(src))
        if not (os.path.isfile(to) and sha(to) == hs):
            tmp = to + ".tmp.%d" % os.getpid()
            shutil.copyfile(src, tmp)
            os.replace(tmp, to)
        ht = sha(to)
        if ht != hs:
            raise SystemExit("lk_ark_tables: staged sample %s sha %s != %s" % (to, ht, hs))
        out.append(dict(state=st["name"], src=src, dst=to, sha256=hs))
    extra = sorted(set(os.listdir(dst)) - set(os.path.basename(x["dst"]) for x in out))
    if extra:
        raise SystemExit("lk_ark_tables: unexpected files in %s: %s" % (dst, extra))
    return out


def run_manifest(LJ, s):
    """stat manifest (relative path -> [size, mtime_ns]) of every RUN path a table child is pointed at or reads"""
    run, c = s["run"], s["case"]
    p = LJ.P(run)
    roots = [p["cases"], p["ref_out"], p["ref_work"], os.path.join(run, "work"), p["tables"], p["identity"],
             os.path.join(p["cmp"], "ark3__warm", c), os.path.join(run, "done")]
    files = [p["plan"], os.path.join(run, "TREE_lk.txt")]
    man = {}
    for f in files:
        if os.path.isfile(f):
            st = os.stat(f)
            man[os.path.relpath(f, run)] = [st.st_size, st.st_mtime_ns]
    for r in roots:
        for dp, dn, fn in os.walk(r):
            for f in fn:
                q = os.path.join(dp, f)
                try:
                    st = os.lstat(q)
                except OSError:
                    continue
                man[os.path.relpath(q, run)] = [st.st_size, st.st_mtime_ns]
            man[os.path.relpath(dp, run) + "/"] = [len(dn), len(fn)]
    return man


def manifest_diff(a, b):
    return dict(added=sorted(set(b) - set(a)), removed=sorted(set(a) - set(b)),
                changed=sorted(k for k in set(a) & set(b) if a[k] != b[k]))


# ------------------------------------------------------------------------------------------------ gate3d
def gate3d(CP, cmp3d, cases=GATE3D_CASES):
    """re-price every completed ARK run of the stored 3-D cmp20 run from its stored tables; == the stored cost"""
    stored = {}
    with open(os.path.join(cmp3d, "report", "runs_priced.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            stored[(r["case"], r["method"], r["variant"], int(r["N"]))] = r
    rows, bad = [], 0
    for case in cases:
        T = CP.tables_of(cmp3d, case, "cs16")
        if not (T.get("cmp") or {}).get("complete") or not (T.get("main") or {}).get("complete"):
            raise SystemExit("lk_ark_tables gate3d: %s tables not complete in %s" % (case, cmp3d))
        for sv in GATE3D_SV:
            sch, var = sv.split("__")
            d = os.path.join(cmp3d, "cmp", sv, case)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if not (f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit()):
                    continue
                N = int(f[1:-5])
                r = CP.rjson(os.path.join(d, f), {}) or {}
                if not r.get("completed"):
                    continue
                c = CP.price_new(r, sch, var, N, d, T, "cs16")
                ref = stored.get((case, sch.upper(), var, N))
                rc = float(ref["cost"]) if ref and ref.get("cost") not in ("", None) else None
                exact = rc is not None and c["C_v2"] is not None and c["C_v2"] == rc
                bad += not exact
                rows.append(dict(case=case, method=sch.upper(), variant=var, N=N, mine=c["C_v2"], stored=rc,
                                 exact=exact, solve_pricing=c.get("solve_pricing"),
                                 fit_rule=((c.get("fits") or {}).get("r") or {}).get("rule")))
    shas = {k: sha(os.path.join(cmp3d, k)) for k in ["report/runs_priced.csv"] + [
        "tables/%s__cmp20.json" % x for x in cases] + ["inputs/tables/%s__main.json" % x for x in cases]}
    return dict(ok=bool(rows) and bad == 0, n=len(rows), not_exact=bad, rows=rows, cmp3d=cmp3d, sha256=shas,
                rule="cmp20_price.price_new on the stored cmp20 tables == report/runs_priced.csv cost, float ==")


# ------------------------------------------------------------------------------------------------ check helpers
def nonfinite(o, path="", out=None):
    """every non-finite float in a JSON tree (NaN guard); None is not a number and is not flagged"""
    out = [] if out is None else out
    if isinstance(o, float) and not math.isfinite(o):
        out.append(path)
    elif isinstance(o, dict):
        for k, v in o.items():
            nonfinite(v, "%s/%s" % (path, k), out)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            nonfinite(v, "%s[%d]" % (path, i), out)
    return out


def price_case(CP, s, table_dir):
    """every listed ARK3 run priced by cmp20_price.price_new with T = {main: RUN's, cmp: table_dir's}; the rows and the
    reasons a row is not acceptable (fit not at own N from cmp20, kbar, missing keys, non-finite)"""
    c, run = s["case"], s["run"]
    T = dict(main=CP.rjson(os.path.join(run, "tables", "%s__main.json" % c), {}),
             cmp=CP.rjson(os.path.join(table_dir, "%s__cmp20.json" % c), {}))
    rows, why = [], []
    d = os.path.join(run, "cmp", "ark3__warm", c)
    for N in s["ark3"]:
        r = CP.rjson(os.path.join(d, "N%05d.json" % N), {}) or {}
        p = CP.price_new(r, "ark3", "warm", N, d, T, "cs16")
        fr = (p.get("fits") or {}).get("r") or {}
        row = dict(case=c, method="ARK3", variant="warm", N=N, priced_f=p.get("C_v2"), C_other=p.get("C_other"),
                   C_solves_exact=p.get("C_solves_exact"), C_v2_kbar=p.get("C_v2_kbar"), fit_rule=fr.get("rule"),
                   fit_N=fr.get("N_fit"), fit_table=fr.get("table"), fit_a=fr.get("a"), fit_b=fr.get("b"),
                   fit_c2=fr.get("c2"), fit_w=fr.get("w"), solve_pricing=p.get("solve_pricing"),
                   missing=p.get("missing"), flags=p.get("flags"), err_relL2_T=r.get("err_T_rel_l2"),
                   err_scheme_T=r.get("err_T_scheme_norm"), steps=r.get("steps"),
                   main_sha256=sha(os.path.join(run, "tables", "%s__main.json" % c)),
                   cmp20_sha256=(sha(os.path.join(table_dir, "%s__cmp20.json" % c))
                                 if os.path.isfile(os.path.join(table_dir, "%s__cmp20.json" % c)) else None))
        bad = []
        if not fin(row["priced_f"]):
            bad.append("cost not finite (%s; missing %s)" % (row["priced_f"], row["missing"]))
        if fr.get("rule") != "per-rung fit (own N)" or fr.get("N_fit") != N or fr.get("table") != "cmp20":
            bad.append("fit %s N %s table %s (own-N cmp20 fit required)" % (fr.get("rule"), fr.get("N_fit"),
                                                                           fr.get("table")))
        if row["solve_pricing"] != "per-solve k (solves_k)":
            bad.append("solve pricing %s" % row["solve_pricing"])
        if row["missing"]:
            bad.append("missing %s" % row["missing"])
        if not all(fin(row[k]) for k in ("fit_a", "fit_b", "fit_c2", "fit_w")):
            bad.append("fit coefficients not finite")
        row["ok"] = not bad
        row["why"] = "; ".join(bad)
        rows.append(row)
        why += ["N %d: %s" % (N, x) for x in bad]
    return rows, why


def table_check(s, rec, new):
    """the written table: complete, tag, families, the same 5 states as the main table, staged samples, NaN guard"""
    c = s["case"]
    tj = os.path.join(new, "tables", "%s__cmp20.json" % c)
    t = rjson(tj, {}) or {}
    why = []
    if not t.get("complete") or t.get("tag") != "cmp20" or t.get("dry"):
        why.append("table %s complete %s tag %s dry %s" % (tj, t.get("complete"), t.get("tag"), t.get("dry")))
    if s.get("gpu") and s["gpu"] not in str(t.get("gpu")):
        why.append("timed on %s, %s required" % (t.get("gpu"), s["gpu"]))
    want = sorted("ark3_r@N%d" % N for N in s["ark3"])
    got = sorted(((t.get("summary") or {}).get("fams") or {}).keys())
    if got != want:
        why.append("families %s != %s" % (got, want))
    if sorted((t.get("dts") or {}).get("ark3", {}).keys()) != sorted(str(N) for N in s["ark3"]) or \
            set(t.get("dts") or {}) != {"ark3"}:
        why.append("dts %s" % t.get("dts"))
    ts = [(x.get("name"), x.get("c")) for x in (t.get("samples") or {}).get("states", [])]
    ms = [(x["name"], x["c"]) for x in rec["states"]]
    if ts != ms:
        why.append("states %s != main table's %s" % (ts, ms))
    if (t.get("samples") or {}).get("n_gen") != rec["n_gen"]:
        why.append("n_gen %s != main's %s" % ((t.get("samples") or {}).get("n_gen"), rec["n_gen"]))
    for x in (t.get("samples") or {}).get("states", []):
        if x.get("path") and not os.path.realpath(x["path"]).startswith(os.path.realpath(new) + os.sep):
            why.append("state %s read from %s (outside NEW)" % (x.get("name"), x.get("path")))
        if not (x.get("finite") and x.get("admissible")):
            why.append("state %s finite %s admissible %s" % (x.get("name"), x.get("finite"), x.get("admissible")))
    for x in rec.get("staged", []):
        if sha(x["src"]) != x["sha256"] or sha(x["dst"]) != x["sha256"]:
            why.append("staged sample %s no longer byte-identical" % x["dst"])
    nf = nonfinite(t.get("summary"), "summary") + nonfinite(t.get("per_state"), "per_state")
    if nf:
        why.append("NaN guard: %d non-finite numbers (%s)" % (len(nf), nf[:8]))
    if [p for p in (t.get("per_state") or []) if not p.get("fams")]:
        why.append("a state without families")
    return dict(case=c, table=tj, sha256=sha(tj) if os.path.isfile(tj) else None, wall_s=t.get("wall_s"),
                gpu=t.get("gpu"), node=t.get("node"), job=t.get("job"), families=got, nonfinite=nf[:50], why=why,
                ok=not why)


# ------------------------------------------------------------------------------------------------ subcommands
def cmd_gate3d(a, LJ, CP):
    g = gate3d(CP, a.cmp3d)
    wjson(os.path.join(a.new, "checks", "gate3d.json"), dict(g, utc=time.strftime("%FT%TZ", time.gmtime()),
                                                           job=os.environ.get("SLURM_JOB_ID")))
    say("gate3d: %d stored 3-D ARK rows re-priced, %d not exact -> %s" % (g["n"], g["not_exact"],
                                                                          "OK" if g["ok"] else "STOP"))
    return 0 if g["ok"] else 5


def cmd_tables(a, LJ, CP):
    new = a.new
    rc_all = 0
    for s in spec_of(a):
        c = s["case"]
        ok, rec = inputs_check(LJ, s)
        if not ok:
            wjson(os.path.join(new, "checks", "inputs_%s.json" % c), rec)
            say("REFUSED %s: %s" % (c, rec["why"]))
            return 2
        rec["staged"] = stage_samples(s, rec, new)
        wjson(os.path.join(new, "checks", "inputs_%s.json" % c), rec)
        tj = os.path.join(new, "tables", "%s__cmp20.json" % c)
        tid = "table_cmp20_%s" % c
        man0 = run_manifest(LJ, s)
        # ---- lk_job.cmptable's body (f7081a36, lk_job.py:1161-1182) for this case, out -> NEW
        LJ.clean_parent_env()
        os.environ["CS_MF_TABLE"] = repr((LJ.GRID.get(int(s["grid"])) or LJ.GRID[128])["table"])
        dts = ["ark3:%s" % ",".join(str(n) for n in sorted(s["ark3"]))]
        env = LJ.case_env(s["run"], tid)
        env["LK_IDENTITY_DIR"] = os.path.join(new, "identity")      # deviation: identity records into NEW
        T = [LJ._task(tid, LJ.entry(os.path.join(LJ.CMP20, "cmp20_table.py"), "--plan", os.path.join(s["run"], "plan.json"),
                                    "--case", c, "--", "table", "--case", c, "--out", new, "--work",
                                    os.path.join(new, "work"), "--dts", *(dts + ["--tag", "cmp20"])),
                      env, "table", (), 1.0, done=lambda tj=tj: bool((rjson(tj, {}) or {}).get("complete")))]
        t0 = time.time()
        rc = LJ.pool(new, T, "ARK3 price table of %s (alone on the card)" % c, 1)
        man1 = run_manifest(LJ, s)
        diff = manifest_diff(man0, man1)
        touched = bool(diff["added"] or diff["removed"] or diff["changed"])
        done = dict(case=c, dts=dts, rc=rc, complete=bool((rjson(tj, {}) or {}).get("complete")), wall_s=time.time() - t0,
                    cs_mf_table=os.environ["CS_MF_TABLE"], run_untouched=not touched, run_diff=diff,
                    utc=time.strftime("%FT%TZ", time.gmtime()), job=os.environ.get("SLURM_JOB_ID"))
        wjson(os.path.join(new, "done", "table_%s.json" % c), done)
        say("%s: rc %s complete %s (%.0f s); RUN untouched %s" % (c, rc, done["complete"], done["wall_s"], not touched))
        if touched:
            say("STOP: RUN %s changed during the %s table: %s" % (s["run"], c, {k: v[:10] for k, v in diff.items()}))
            return 9
        if not done["complete"]:
            rc_all = 4
    return rc_all


def cmd_check(a, LJ, CP):
    new = a.new
    res, rows, ok = {}, [], True
    for s in spec_of(a):
        c = s["case"]
        rec = rjson(os.path.join(new, "checks", "inputs_%s.json" % c), {}) or {}
        done = rjson(os.path.join(new, "done", "table_%s.json" % c), {}) or {}
        tc = table_check(s, rec, new) if rec else dict(ok=False, why=["no inputs record (tables never ran)"])
        if not done.get("run_untouched"):
            tc["why"] = tc.get("why", []) + ["RUN untouched not recorded true (%s)" % done.get("run_untouched")]
            tc["ok"] = False
        pr, pwhy = price_case(CP, s, os.path.join(new, "tables")) if tc.get("ok") else ([], ["table check failed"])
        rows += pr
        res[c] = dict(table=tc, priced=pr, price_why=pwhy, ok=bool(tc.get("ok")) and not pwhy)
        ok = ok and res[c]["ok"]
        say("check %s: table %s %s; priced %s" % (c, "OK" if tc.get("ok") else "FAIL", tc.get("why"),
                                                 [(r["N"], round(r["priced_f"], 1) if fin(r["priced_f"]) else None,
                                                   r["why"] or "ok") for r in pr]))
    import lk_chain as LKC
    idc = LKC.identity_check(os.path.join(new, "identity"))
    ok = ok and idc["ok"]
    say("identity check (NEW/identity, %d records): %s %s" % (idc["n"], idc["ok"], idc["bad"][:3]))
    os.makedirs(os.path.join(new, "report"), exist_ok=True)
    if rows:
        cols = list(rows[0].keys())
        with open(os.path.join(new, "report", "ark3_priced_check.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    with open(os.path.join(new, "report", "TABLES_SHA256.txt"), "w", newline="\n") as fh:
        for s in spec_of(a):
            p = os.path.join(new, "tables", "%s__cmp20.json" % s["case"])
            if os.path.isfile(p):
                fh.write("%s  tables/%s__cmp20.json\n" % (sha(p), s["case"]))
    wjson(os.path.join(new, "checks", "check.json"), dict(ok=ok, cases=res, identity=idc,
                                                        utc=time.strftime("%FT%TZ", time.gmtime()),
                                                        job=os.environ.get("SLURM_JOB_ID")))
    say("CHECK %s" % ("OK" if ok else "FAILED"))
    return 0 if ok else 6


# ------------------------------------------------------------------------------------------------ slurm lint
def lint_slurm(text):
    """the static rule for this job's slurm header (returns the violations; [] = clean): mit_normal_gpu, one L40S,
    the 15-node exclude list exactly, job name 'Step probe', --time 01:00:00, x64 exported, no python on the
    submit path outside the job (the .slurm itself), DEPLOY_OK + tree sha check + GPU check + NaN-guard check steps"""
    v = []
    sb = {}
    for ln in text.splitlines():
        if ln.startswith("#SBATCH"):
            body = ln[len("#SBATCH"):].strip()
            k, _, val = body.partition("=") if body.startswith("--") else body.partition(" ")
            sb[k.strip()] = val.strip().strip('"')
    if sb.get("-p", sb.get("--partition")) != "mit_normal_gpu":
        v.append("partition must be mit_normal_gpu")
    if sb.get("--gres") != "gpu:l40s:1":
        v.append("--gres must be gpu:l40s:1")
    if sb.get("--exclude") != EXCLUDE:
        v.append("--exclude must be the 15-node list")
    if sb.get("-J", sb.get("--job-name")) != JOB_NAME:
        v.append("job name must be %r" % JOB_NAME)
    if sb.get("--time") != "01:00:00":
        v.append("--time must be 01:00:00")
    if "export JAX_ENABLE_X64=1" not in "\n".join(ln.split("#", 1)[0] for ln in text.splitlines()):
        v.append("JAX_ENABLE_X64=1 not exported")
    code = "\n".join(ln.split("#", 1)[0] if not ln.startswith("#!") else "" for ln in text.splitlines()
                     if not ln.startswith("#SBATCH"))            # comments never satisfy a required step
    for need, what in (("[ -f $LKARK/DEPLOY_OK ]", "DEPLOY_OK check"),
                       ("sha256sum -c --quiet $LKARK/TREE_SHA256_f7081a36.txt", "tree sha check"),
                       ("| grep -q L40S", "GPU check"), ("$W/wp_smoke.py", "GPU smoke"),
                       ("$D check $A", "check step (NaN guard)"), ("$D gate3d $A", "gate3d step")):
        if need not in code:
            v.append("missing %s" % what)
    if "--requeue" in sb:
        v.append("no --requeue (a short timing job, alone on the card)")
    return v


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gate3d", "tables", "check", "lint"))
    ap.add_argument("--tree", default=os.environ.get("S5_CODE_ROOT"))
    ap.add_argument("--new", default=None)
    ap.add_argument("--cmp3d", default=CMP3D)
    ap.add_argument("--only", default=None)
    ap.add_argument("--spec-json", default=None)
    ap.add_argument("--slurm", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "lint":
        v = lint_slurm(open(a.slurm or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "lk_ark_tables.slurm")).read())
        print("lint: %s" % (v or "clean"))
        return 1 if v else 0
    if not a.tree or not a.new:
        raise SystemExit("lk_ark_tables: --tree and --new are required")
    a.new = os.path.abspath(a.new)
    for s in spec_of(a):
        r = os.path.realpath(s["run"])
        if a.new == r or a.new.startswith(r + os.sep) or r.startswith(a.new + os.sep):
            raise SystemExit("lk_ark_tables: NEW %s overlaps RUN %s" % (a.new, r))
    os.makedirs(os.path.join(a.new, "checks"), exist_ok=True)
    LJ, CP = import_tree(a.tree)
    return dict(gate3d=cmd_gate3d, tables=cmd_tables, check=cmd_check)[a.cmd](a, LJ, CP)


if __name__ == "__main__":
    sys.exit(main())
