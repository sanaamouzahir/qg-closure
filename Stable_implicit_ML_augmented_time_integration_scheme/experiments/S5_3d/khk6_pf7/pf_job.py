"""pf_job.py -- the six KH conductions rerun with the variant "HERM lock6 + piece floor 1e-7" (pf_lock.py; NOT the lock: the
ONE change is the fallback-piece floor 3e-10 -> 1e-7) at every rung where the locked run (khk6_1, job 29901526) had a
fallback step or did not complete, plus the next 2 finer rungs as IDENTITY CONTROLS (no fallback in the locked run -> no
piece -> must be the locked run bit for bit: passes / pieces / steps CSVs, ledger, errors at T, and the V2 cost).  Sanaa,
24 Nov: "the recalibrated results if the piece tol was 1e-7 instead of 3e-10".
ONE ORCD GPU job (pf_job.slurm, mit_normal_gpu, one L40S, requeue on).  No jax in this process: every GPU step is a child
(bn_khk.py entry -> pf_run.py -> bn_lock_run.run, the locked runs' own entry), packed by cs.py's pool under cs9's card
check.  khk6_1 is READ ONLY: its cases / reference / ref_work are read in place (as the comparator job read them); its V2
main tables, setup records and priced HERM table are copied in sha-checked (the comparator job's pins); a size + mtime
listing of its input folders is taken at stage and compared at the end.
Phases (each resumable: RUN/done/phase_<p>.json; tasks by their own markers):
  stage     (CPU) pinned copies (tables, setups, priced locked table, the comparator envelope table); the deployed lock code
            == the locked job's code (every file of khk6_1/log/CODE_SHA256_0.txt and of sweep10's manifest, same sha);
            config sha == the locked job's; the plan (plan_from_locked); the khk6_1 listing
  smoke     (GPU) the variant, 2 runs x 6 steps (KH 0.048 N 160: every step falls back in the locked run; KH 0.006 N 160):
            live settings + bn_pf.json asserted; peak -> caps (hl_job.caps, <= 9 processes, cs9 packing)
  controls  (GPU) the identity-control runs (packed)
  ctlcheck  (CPU) price the controls (pf_price --only controls) and compare EXACTLY with the locked rows (cost, mean-count
            cost, errors in both norms, passes, steps) + hl_job.identity_compare (bit for bit) -> STOP on any mismatch
  ladders   (GPU) every other planned run (packed, longest first by the locked run's passes)
  price     (CPU) pf_price --only all
  deliver   (CPU) pf_tables.py -> RUN/deliver/kh_six_pf1e-7_<date>/ (+ the post-run variant audit, khk6_1 untouched)
  dry       (laptop / login) the plan from a locked runs_by_rung.csv, counts, wall estimate, packing; nothing launched
    python -B pf_job.py stage|smoke|controls|ctlcheck|ladders|price|deliver|dry --out RUN [--locked-csv P]
Exit: 0 ok; 2 refused; 3 smoke failed; 5 identity controls FAILED (STOP); 6 a delivery check failed."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
KC = os.path.join(S5, "khk6_cmp")
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
for _d in (KC, BNV, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import kc_job as KJ  # noqa: E402  (pins, copy / listing / pool helpers; pure python at import)
import pf_lock as PF  # noqa: E402

PY = sys.executable
BNK = KJ.BNK
KHK = KJ.KHK
CASES = KJ.CASES
CONFIG = os.path.join(BNV, "bn_config_khk.json")
CONFIG_SHA = "987d7a82e1e4ec674ac23beded3d30405a16a7038bb34b710177c462cb6f83c3"   # = khk6_1 provenance.json config_sha256
LOCK_CODE_LIST = os.path.join(KHK, "log", "CODE_SHA256_0.txt")       # the locked job's code shas (all 14 segments equal)
SWEEP10_MANIFEST = "/orcd/scratch/orcd/010/sanaamz/hermlocked3d/sweep10/CODE_SHA256_hl.txt"
CMP_DELIVERY = "/orcd/scratch/orcd/010/sanaamz/khk6_cmp/run_1/deliver/kh_six_comparators_20261124"
CMP_FILES = {"cost_at_targets.csv": "806634f1da8cdf2eb6bc5d0fab128497e03c3ad5f1b956bd94c5c8f26391b38a",
             "ratios_all_targets.csv": "5c25727116975b34619e73aa23565d60edea63d698d6bfc8a609aa0bb59d2ca0"}
N_CONTROLS_FINER = 2
SMOKE = (("KHk0p048_64", 160, 6), ("KHk0p006_64", 160, 6))
NPROC_MAX = 9
ID_COLS = ("cost_feq", "cost_other_convention_feq", "err_rel_l2", "err_scheme_norm", "passes_total", "counted_steps",
           "steps_fell_back", "completed")


def say(m):
    print("[pf_job %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


rjson, wjson, sha, copy_checked = KJ.rjson, KJ.wjson, KJ.sha, KJ.copy_checked


def P(out):
    return dict(inputs=os.path.join(out, "inputs"), tables=os.path.join(out, "tables"), plan=os.path.join(out, "plan.json"),
                checks=os.path.join(out, "checks"), runs=os.path.join(out, "runs"), smoke=os.path.join(out, "smoke"),
                locked_csv=os.path.join(out, "inputs", "herm", "runs_by_rung.csv"),
                cmp_cat=os.path.join(out, "inputs", "cmp", "cost_at_targets.csv"))


def done_phase(out, name, rec):
    wjson(os.path.join(out, "done", "phase_%s.json" % name), dict(rec, utc=time.strftime("%FT%TZ", time.gmtime()),
                                                                 job=os.environ.get("SLURM_JOB_ID"),
                                                                 tree=os.environ.get("PF_TREE")))


def phase_ok(out, name):
    return bool((rjson(os.path.join(out, "done", "phase_%s.json" % name), {}) or {}).get("ok"))


def need(out, *names):
    miss = [n for n in names if not phase_ok(out, n)]
    if miss:
        raise SystemExit("pf_job: REFUSED: phase(s) %s not ok" % miss)


# ------------------------------------------------------------------------------------------------ plan (pure)
def read_locked(path):
    """{(case, N): row} of the locked priced table (khk6_1 price_hl/khk_priced/runs_by_rung.csv)"""
    with open(path, newline="") as fh:
        return {(r["case_code"], int(float(r["N"]))): r for r in csv.DictReader(fh)}


def plan_from_locked(locked, cases=None, kappa=None):
    """per case: every ladder rung up to the finest rung whose locked run fell back on any step or did not complete, plus
    the next N_CONTROLS_FINER finer rungs.  control = the locked run completed with 0 fallback steps (no piece taken, so
    the variant must reproduce it exactly); every other planned run is a 'variant' run."""
    runs, cases_out = [], {}
    kappa = kappa or KJ.KAPPA
    for c in (cases or CASES):
        lad = sorted(n for (cc, n) in locked if cc == c)
        def fb(n):                                                              # noqa: E306
            r = locked[(c, n)]
            return int(float(r.get("steps_fell_back") or 0)) > 0 or not r["completed"].startswith("yes")
        nmax = max(n for n in lad if fb(n))
        finer = [n for n in lad if n > nmax][:N_CONTROLS_FINER]
        sel = [n for n in lad if n <= nmax] + finer
        for n in sel:
            r = locked[(c, n)]
            ctl = r["completed"].startswith("yes") and int(float(r.get("steps_fell_back") or 0)) == 0
            runs.append(dict(case=c, N=n, control=bool(ctl), finer_control=n in finer,
                             locked_completed=r["completed"].startswith("yes"),
                             locked_steps_fell_back=int(float(r.get("steps_fell_back") or 0)),
                             locked_passes=int(float(r.get("passes_total") or 0)),
                             locked_cost=KJ_f(r.get("cost_feq"))))
        cases_out[c] = dict(kappa0=kappa[c], ladder=lad, n_max_fallback=nmax, finer_controls=finer, n_runs=len(sel))
    return dict(label=PF.LABEL, piece_floor=PF.PIECE_FLOOR_PF, rule=(
        "per case: every ladder rung up to the finest rung whose LOCKED run fell back on any step or did not complete, + "
        "the next %d finer rungs; control = locked run completed with 0 fallback steps (no piece: must reproduce the "
        "locked row exactly)" % N_CONTROLS_FINER), cases=cases_out, runs=runs,
        n_runs=len(runs), n_controls=sum(1 for r in runs if r["control"]))


def KJ_f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def estimate(plan, nproc=NPROC_MAX, sec_per_pass=None):
    """wall from the LOCKED runs' passes (an upper bound: a looser piece floor only removes piece passes).  sec_per_pass =
    the locked six-KH job's shared-card rate (wall_s / passes over its 168 runs, 9 processes on one L40S): 0.33 s per pass
    per process (ladder.csv: 49.3 process-hours / 498,816 passes)"""
    spp = sec_per_pass or 49.256 * 3600.0 / 498816.0
    ctl = [r["locked_passes"] * spp for r in plan["runs"] if r["control"]]
    rest = [r["locked_passes"] * spp for r in plan["runs"] if not r["control"]]
    def wall(ws):                                                                # noqa: E306
        return max(sum(ws) / nproc, max(ws) if ws else 0.0) / 3600.0
    return dict(controls_process_h=sum(ctl) / 3600.0, controls_wall_h=wall(ctl), rest_process_h=sum(rest) / 3600.0,
                rest_wall_h=wall(rest), longest_run_h=max(ctl + rest) / 3600.0, nproc=nproc, sec_per_pass=spp,
                total_wall_upper_h=wall(ctl) + wall(rest) + 0.5,
                rule="locked passes x the locked job's shared-card seconds per pass; pool wall = max(sum / nproc, longest); "
                     "+0.5 h stage / smoke / pricing / compile.  UPPER bound: fewer piece passes at the 1e-7 floor")


# ------------------------------------------------------------------------------------------------ stage
def code_same(listing_path, root=SI):
    """every file of a sha256sum listing has the same sha in the deployed tree"""
    rows = []
    for ln in open(listing_path):
        if not ln.strip() or ln.startswith("#"):
            continue
        want, rel = ln.split(None, 1)
        rel = rel.strip().lstrip("*")
        p = os.path.join(root, *rel.split("/"))
        got = sha(p) if os.path.isfile(p) else None
        rows.append(dict(file=rel, ok=got == want))
    return bool(rows) and all(r["ok"] for r in rows), rows


def stage(a):
    p = P(a.out)
    res, ok = dict(cases={}), True
    for c in CASES:
        r = dict(table=copy_checked(os.path.join(KHK, "tables", "%s__main.json" % c),
                                    os.path.join(p["tables"], "%s__main.json" % c), KJ.TABLE_SHA[c]),
                 setup=copy_checked(os.path.join(KHK, "cases", c, "setup.json"),
                                    os.path.join(p["inputs"], "cases", c, "setup.json"), KJ.SETUP_SHA[c]),
                 reference=copy_checked(KJ.ref_record(c), os.path.join(p["inputs"], "reference", c + ".json"),
                                        KJ.REF_SHA[c]))
        s = rjson(os.path.join(p["inputs"], "cases", c, "setup.json"), {}) or {}
        r["W_h_pinned"] = (s.get("window") == KJ.W_PIN[c] and s.get("h_rk3") == KJ.H_PIN[c] and bool(s.get("complete")))
        r["ok"] = all(r.values())
        res["cases"][c] = r
        ok = ok and r["ok"]
    res["locked_csv"] = copy_checked(os.path.join(KHK, "price_hl", "khk_priced", "runs_by_rung.csv"), p["locked_csv"],
                                     KJ.HERM_FILES["runs_by_rung.csv"])
    res["cmp"] = {f: copy_checked(os.path.join(CMP_DELIVERY, f), os.path.join(p["inputs"], "cmp", f), w)
                  for f, w in CMP_FILES.items()}
    ok = ok and res["locked_csv"] and all(res["cmp"].values())
    res["config_sha_ok"] = sha(CONFIG) == CONFIG_SHA
    okl, rows = code_same(LOCK_CODE_LIST) if os.path.isfile(LOCK_CODE_LIST) else (False, [])
    oks, srows = code_same(SWEEP10_MANIFEST) if os.path.isfile(SWEEP10_MANIFEST) else (False, [])
    res["lock_code_same_as_locked_job"] = dict(ok=okl, n=len(rows), bad=[r for r in rows if not r["ok"]])
    res["sweep10_manifest_same"] = dict(ok=oks, n=len(srows), bad=[r for r in srows if not r["ok"]])
    ok = ok and res["config_sha_ok"] and okl and oks
    if res["locked_csv"]:
        plan = plan_from_locked(read_locked(p["locked_csv"]))
        plan["estimate"] = estimate(plan)
        wjson(p["plan"], plan)
        res["plan"] = dict(n_runs=plan["n_runs"], n_controls=plan["n_controls"],
                           per_case={c: v["n_runs"] for c, v in plan["cases"].items()})
    if not os.path.isfile(os.path.join(p["checks"], "khk6_listing_stage.json")):
        wjson(os.path.join(p["checks"], "khk6_listing_stage.json"), KJ.listing())
    res["ok"] = bool(ok)
    wjson(os.path.join(p["checks"], "stage.json"), res)
    say("stage %s: cases %s; locked csv %s; cmp %s; config %s; lock code %s (%d files); sweep10 %s (%d); plan %s" % (
        "OK" if ok else "REFUSED", {c: v["ok"] for c, v in res["cases"].items()}, res["locked_csv"], res["cmp"],
        res["config_sha_ok"], okl, len(rows), oks, len(srows), res.get("plan")))
    if ok:
        done_phase(a.out, "stage", dict(ok=True))
    return 0 if ok else 2


# ------------------------------------------------------------------------------------------------ tasks
def run_dir(root, case, N, smoke=False):
    return os.path.join(root, "herm_lock6", case, "N%04d" % int(N), "plain" + ("_smoke" if smoke else ""))


def pf_cmd(case, N, root, max_steps=None):
    return [PY, "-B", BNK, "entry", os.path.join(CODE, "pf_run.py"), "run", "--config", CONFIG, "--case", case,
            "--N", str(int(N)), "--out-root", root] + (["--max-steps", str(int(max_steps))] if max_steps else [])


def finished(d):
    return all(os.path.isfile(os.path.join(d, f)) for f in ("bn_lock.json", "summary.json", "bn_pf.json"))


def tasks(out, plan, controls):
    import cs
    root = P(out)["runs"]
    T = []
    for r in plan["runs"]:
        if bool(r["control"]) != bool(controls):
            continue
        d = run_dir(root, r["case"], r["N"])
        T.append(cs.Task("pf_%s_N%04d" % (r["case"], r["N"]), pf_cmd(r["case"], r["N"], root),
                         dict(KJ.case_env(r["case"]), BN_KHK_FRESH_DIR=d), "solver", (), float(r["locked_passes"] or 1),
                         done=lambda d=d: finished(d)))
    return T


# ------------------------------------------------------------------------------------------------ smoke
def smoke(a):
    need(a.out, "stage")
    import bn_aprime as AP
    import cs9
    import hl_job as J
    KJ.clean_parent_env()
    root = P(a.out)["smoke"]
    res, ok, peaks = dict(runs=[]), True, []
    cfg = json.load(open(CONFIG))
    for c, n, steps in SMOKE:
        d = run_dir(root, c, n, True)
        if not finished(d):
            e = dict(os.environ, **KJ.case_env(c))
            e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.30", BN_KHK_FRESH_DIR=d)
            rc = subprocess.call(pf_cmd(c, n, root, steps), env=e, cwd=SI)
        else:
            rc = 0
        o, r = AP.run_checks(d, cfg, True)
        pf = rjson(os.path.join(d, "bn_pf.json"), {}) or {}
        pieces = list(csv.DictReader(open(os.path.join(d, "pieces.csv"), newline=""))) if \
            os.path.isfile(os.path.join(d, "pieces.csv")) else []
        r.update(case=c, N=n, steps=steps, rc=rc, pf_ok=bool(pf.get("ok") and pf.get("audit_ok")),
                 pf_why=pf.get("audit_why"), x64=pf.get("jax_enable_x64"), n_pieces=len(pieces),
                 piece_floors=sorted(set(x.get("floor") for x in pieces)))
        r["ok"] = bool(o and r["pf_ok"] and all(float(f) == PF.PIECE_FLOOR_PF for f in r["piece_floors"] if f))
        ok = ok and r["ok"]
        peaks.append(int(r.get("peak_bytes") or 0))
        res["runs"].append(r)
    res["peak_bytes"] = max(peaks) if peaks else None
    if ok and res["peak_bytes"]:
        os.environ["HL_NPROC_MAX"] = str(NPROC_MAX)
        card = cs9.card_mib()
        mf, nproc = J.caps(res["peak_bytes"], card)
        nproc = min(nproc, NPROC_MAX)
        pk, need_, lim = cs9.packing_ok(nproc, mf, card)
        res.update(card_mib=card, mf=mf, nproc=nproc, packing=dict(ok=pk, need_mib=need_, limit_mib=lim))
        ok = ok and pk
    else:
        ok = False
    res["ok"] = bool(ok)
    wjson(os.path.join(a.out, "done", "smoke.json"), res)
    say("smoke %s: %s; peak %s -> %s x %s" % ("OK" if ok else "STOP", [(r["case"], r["ok"], r["n_pieces"],
                                                                        r["piece_floors"]) for r in res["runs"]],
                                              res["peak_bytes"], res.get("nproc"), res.get("mf")))
    if ok:
        done_phase(a.out, "smoke", dict(ok=True, mf=res["mf"], nproc=res["nproc"]))
    return 0 if ok else 3


def pool_phase(a, controls):
    need(a.out, "stage", "smoke", *(() if controls else ("ctlcheck",)))
    sm = rjson(os.path.join(a.out, "done", "smoke.json"), {}) or {}
    KJ.clean_parent_env()
    os.environ["CS_MF_SOLVER"] = "%.3f" % float(sm["mf"])
    plan = rjson(P(a.out)["plan"])
    T = tasks(a.out, plan, controls)
    rc = KJ.pool(a.out, T, "%s: %s, %d runs" % (PF.LABEL, "identity controls" if controls else "variant runs", len(T)),
                 int(sm["nproc"]))
    name = "controls" if controls else "ladders"
    nfin = sum(1 for t in T if t.done_fn())
    done_phase(a.out, name, dict(ok=True, rc=rc, n=len(T), n_finished=nfin))
    say("%s: pool rc %s, %d of %d runs finished" % (name, rc, nfin, len(T)))
    return 0


# ------------------------------------------------------------------------------------------------ identity controls
def same_num(x, y):
    if (x in (None, "")) or (y in (None, "")):
        return (x in (None, "")) and (y in (None, ""))
    try:
        return float(x) == float(y)
    except ValueError:
        return str(x) == str(y)


def compare_controls(plan, locked, pf_rows, new_root, locked_root=None, bit=True):
    """per control: the priced variant row == the locked row EXACTLY on ID_COLS (completed compared as 'yes' prefix) and
    (bit) hl_job.identity_compare(new run folder, locked run folder) ok.  -> (ok, rows)"""
    out = []
    for r in plan["runs"]:
        if not r["control"]:
            continue
        k = (r["case"], r["N"])
        a_, b_ = pf_rows.get(k), locked.get(k)
        rec = dict(case=r["case"], N=r["N"])
        if a_ is None or b_ is None:
            rec.update(ok=False, why="no priced variant row" if a_ is None else "no locked row")
            out.append(rec)
            continue
        diffs = {}
        for col in ID_COLS:
            x, y = a_.get(col), b_.get(col)
            same = (str(x).startswith("yes") == str(y).startswith("yes")) if col == "completed" else same_num(x, y)
            if not same:
                diffs[col] = dict(variant=x, locked=y)
        rec["priced_identical"] = not diffs
        rec["priced_diffs"] = diffs
        if bit:
            import hl_job as J
            ic = J.identity_compare(run_dir(new_root, r["case"], r["N"]), run_dir(locked_root, r["case"], r["N"]))
            rec["bit_identical"] = bool(ic.get("ok"))
            rec["bit"] = {k_: v for k_, v in ic.items() if isinstance(v, dict)}
        rec["ok"] = bool(rec["priced_identical"] and (rec.get("bit_identical", True)))
        out.append(rec)
    return (bool(out) and all(x["ok"] for x in out)), out


def ctlcheck(a):
    need(a.out, "stage", "smoke", "controls")
    import pf_price
    hl = os.path.join(a.out, "price_ctl")
    rc = pf_price.main(["--run", a.out, "--hl", hl, "--plan", P(a.out)["plan"], "--only", "controls"])
    plan = rjson(P(a.out)["plan"])
    locked = read_locked(P(a.out)["locked_csv"])
    pf_rows = read_locked(os.path.join(hl, "khk_priced", "runs_by_rung.csv")) if rc == 0 else {}
    ok, rows = compare_controls(plan, locked, pf_rows, P(a.out)["runs"], os.path.join(KHK, "runs"))
    rec = dict(ok=bool(ok and rc == 0), price_rc=rc, n=len(rows), n_ok=sum(1 for r in rows if r["ok"]), rows=rows,
               rule="a control (locked run with 0 fallback steps) takes no piece, so the variant must reproduce it EXACTLY: "
                    "priced row (%s) and bit for bit (hl_job.identity_compare: passes / pieces / steps CSVs without "
                    "timing columns, row ledger, errors at T).  A mismatch = STOP (no variant ladder run)" % ", ".join(ID_COLS))
    wjson(os.path.join(P(a.out)["checks"], "identity_controls.json"), rec)
    say("identity controls %s: %d of %d identical%s" % ("OK" if rec["ok"] else "FAILED -> STOP", rec["n_ok"], rec["n"],
                                                        "" if rec["ok"] else " %s" % [(r["case"], r["N"]) for r in rows
                                                                                      if not r["ok"]]))
    done_phase(a.out, "ctlcheck", dict(ok=rec["ok"], n=rec["n"], n_ok=rec["n_ok"]))
    return 0 if rec["ok"] else 5


# ------------------------------------------------------------------------------------------------ price / deliver
def price(a):
    need(a.out, "stage", "ctlcheck", "ladders")
    import pf_price
    rc = pf_price.main(["--run", a.out, "--hl", os.path.join(a.out, "price_hl"), "--plan", P(a.out)["plan"], "--only",
                        "all"])
    done_phase(a.out, "price", dict(ok=(rc == 0), rc=rc))
    return rc


def audit_runs(out, plan):
    """every planned variant run folder: bn_lock.json + bn_pf.json + row.json -> pf_lock.audit_record (the comparator job's
    herm_lock_audit rule with the ONE declared difference)"""
    rows = []
    for r in plan["runs"]:
        d = run_dir(P(out)["runs"], r["case"], r["N"])
        if not os.path.isdir(d):
            rows.append(dict(case=r["case"], N=r["N"], ok=False, why=["not run"]))
            continue
        ok, why = PF.audit_record(rjson(os.path.join(d, "bn_lock.json"), {}), rjson(os.path.join(d, "bn_pf.json"), {}),
                                  rjson(os.path.join(d, "row.json"), {}))
        x64 = (rjson(os.path.join(d, "row.json"), {}) or {}).get("x64")
        if x64 is not True:
            ok, why = False, why + ["row.json x64 %r" % x64]
        rows.append(dict(case=r["case"], N=r["N"], ok=ok, why=why))
    return dict(n=len(rows), n_ok=sum(1 for x in rows if x["ok"]), bad=[x for x in rows if not x["ok"]],
                ok=all(x["ok"] for x in rows), rule="bn_lock.json vs LOCK_WANT + FLAGS_LOCK6 (khk6_cmp herm_lock_audit), "
                "bn_pf.json build assertion ok, row.json floor knobs: piece_floor 1e-7, start_tol / newton_tol 3e-10, x64")


def deliver(a):
    need(a.out, "stage", "ctlcheck", "price")
    import pf_tables
    plan = rjson(P(a.out)["plan"])
    au = audit_runs(a.out, plan)
    wjson(os.path.join(P(a.out)["checks"], "variant_audit.json"), au)
    st = rjson(os.path.join(P(a.out)["checks"], "khk6_listing_stage.json"), {}) or {}
    now = KJ.listing()
    diff = sorted(k for k in set(st) | set(now) if st.get(k) != now.get(k))
    wjson(os.path.join(P(a.out)["checks"], "khk6_untouched.json"), dict(ok=not diff, n_files=len(now), changed=diff[:50]))
    rc = pf_tables.main(["--locked", P(a.out)["locked_csv"],
                         "--variant", os.path.join(a.out, "price_hl", "khk_priced", "runs_by_rung.csv"),
                         "--cmp", P(a.out)["cmp_cat"], "--plan", P(a.out)["plan"],
                         "--checks-dir", P(a.out)["checks"], "--out", os.path.join(a.out, "deliver"),
                         "--run", a.out])
    done_phase(a.out, "deliver", dict(ok=(rc == 0 and au["ok"] and not diff), rc=rc, audit_ok=au["ok"],
                                      khk6_untouched=not diff))
    return rc if rc else (0 if (au["ok"] and not diff) else 6)


def dry(a):
    """the plan from a locked runs_by_rung.csv (the delivered copy), counts, the wall estimate, packing at the locked
    smoke peak (1,512,869,376 B), and the first commands"""
    import cs9
    import hl_job as J
    locked = read_locked(a.locked_csv)
    plan = plan_from_locked(locked)
    plan["estimate"] = estimate(plan)
    for c, v in plan["cases"].items():
        rs = [r for r in plan["runs"] if r["case"] == c]
        say("  %s: %d runs (N 6 .. %d variant, controls %s)" % (c, len(rs), v["n_max_fallback"],
                                                                 [r["N"] for r in rs if r["control"]]))
    os.environ["HL_NPROC_MAX"] = str(NPROC_MAX)
    card = float(os.environ.get("CS_CARD_MIB", "46068"))
    mf, nproc = J.caps(1512869376, card)
    pk, need_, lim = cs9.packing_ok(nproc, mf, card)
    say("runs %d (controls %d); estimate %s" % (plan["n_runs"], plan["n_controls"], json.dumps(
        {k: (round(v, 2) if isinstance(v, float) else v) for k, v in plan["estimate"].items() if k != "rule"})))
    say("packing at the locked smoke peak: %d x %.3f of %.0f MiB -> %.0f (limit %.0f): %s" % (nproc, mf, card, need_, lim,
                                                                                            "OK" if pk else "REFUSED"))
    r0 = plan["runs"][0]
    say("first command: %s | env %s" % (" ".join(pf_cmd(r0["case"], r0["N"], os.path.join(a.out, "runs"))),
                                        sorted(KJ.case_env(r0["case"]))))
    wjson(os.path.join(a.out, "dry_plan.json"), dict(plan=plan, packing=dict(mf=mf, nproc=nproc, ok=pk)))
    return 0 if pk else 2


PHASES = dict(stage=stage, smoke=smoke, controls=lambda a: pool_phase(a, True), ctlcheck=ctlcheck,
              ladders=lambda a: pool_phase(a, False), price=price, deliver=deliver, dry=dry)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=tuple(PHASES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--locked-csv", default=None, help="dry: the locked priced runs_by_rung.csv")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    return PHASES[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
