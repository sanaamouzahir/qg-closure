"""hl_job.py -- the hermLOCKED 3-D job steps (campaigns spec v2 Sections 5 and 7; rulings of 18 Nov evening).  No jax in
this process: every solver run is a child process (hl_driver.py), packed by cs.py's pool with cs9's card check.
Every step writes HL/done/<step>.json with 'ok', the tree commit (RUN_TREE_COMMIT) and its evidence; a step refuses to
start unless the steps before it are ok AT THE SAME TREE.  Sequence (one ORCD job each, the next only after the previous
passed; no afterok chains):
  stage     (CPU)  copy the Part I case inputs from /orcd/pool and home to scratch HL/, sha256 source == copy, the setup
                   record's pool paths rewritten to the copies (only those strings; every referenced file byte-identical);
                   the V2 price inputs; the price-root layout hfa_report reads; checks the identity inputs of RUN1
  ref       (GPU)  rebuild reference a8b44bab with its own code path (ltj.py ref, ltj job 1 = sfc.ref: warm-up 48 h_RK3,
                   RK3 at h_RK3/4 over the window, h/8 and h/2 legs) into HL/ref_out, HL/ref_work; then EVERY written
                   state's sha256 (292) and the start's must equal a8b44bab's listing -- else STOP (no fallback)
  dry       (GPU)  the Part I case, arm locked, N 73, 3 steps after the start: the price-key check (every charged key
                   priced: the V2 report's rule AND cost3d's rule with hfa_report's fdnorm alias), hfa_report.flat_run on
                   the staged price root (cost_status), the V2 protocol reproduced (hl_v2price.reproduce)
  smoke     (GPU)  the same run again, in its own folder: Section 10 checks (records + lock) and the peak GPU memory
  campaign  (GPU)  the identity run FIRST (sweep TGV kappa0 0.1 N 73, all flags off == the stored run_1 record bit for
                   bit: passes / pieces / steps CSVs without timing columns, row ledger, errors at T) -> the 56 runs
                   (28 rungs x locked / control), longest first, caps from the smoke peak (sum <= 0.9 x card), done
                   markers, resumable -> price (V2, no jax)
    python -B hl_job.py stage|ref|dry|smoke|campaign|price --hl HL [--run1 RUN1]"""
import argparse
import csv
import hashlib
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
LTJ = os.path.join(S5, "lean_two_jobs", "code")
for _d in (CODE, CS16):
    if _d not in sys.path:
        sys.path.insert(0, _d)
PY = sys.executable
CASE = "TGC_64"
DRY_N = 73
SMOKE_STEPS = 3
CAMP = "halves_fullT_vs_ark3_3d"
# ---- sources (read once by 'stage'; nothing else reads them)
POOL_CASE = "/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/cases/run_ltj1t"
A8_RECORD = ("/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/lean_two_jobs/run_ltj1t/"
             "json/halves_fullT_vs_ark3_3d/reference/TGC_64.json")
A8_SHA = "a8b44bab2cbed0f8eb2f3292614ca9bccc1585a0631011efb061f5512c93cbca"
RCS2 = "/orcd/scratch/orcd/010/sanaamz/S5_3d_recost/run_rcs2/out"
V2_FILES = {"table": ("json/rcs/table/TGC_64.json", "90288d4c9f041effc207a34ad8c00904c3d14689bdadc696f55f3d211a9ee0be"),
            "ledgers": ("json/rcs/ledgers_TGC_64.json", "5885129df81cbcc6b643847ac2252c01097299f21cca6b5d286776bf5eeada45"),
            "md": ("md/COMPONENT_TABLE_V2_TGC_64.md", "c4a89857cf744c608f333ac37584ee18ff93db8bf8c53caf80993a6f1c85cdcc"),
            "feq": ("prices/rcs/TGC_64__hermes__feq.csv", "1bed8e46a6b2570c0138e60435a8f2a081cb78fb7922ac470777c915cc195857")}
CASE_JSON_SHA = "3a79ca225b1dfb36fae81f0cf7ca8e96b5a808b0a0a1ccde36fd8700b9db4bad"
START_SHA = "4f9e31cae1bd155d0ebca8d16274704f5775428cb2bca3cff189fbaeb621e022"
PRICE_CSV = "prices3d_TGC_64_N64_gpu_NVIDIA_L40S.csv"
IDENT = ("TGVk0p1_64", 73)
CAP_FACTOR = 1.8                      # cs16's rule: per-process XLA cap >= 1.8 x the measured allocator peak
CARD_LIMIT = 0.9


def say(m):
    print("[hl_job %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w", encoding="utf-8") as fh:
        json.dump(o, fh, indent=1, default=str, sort_keys=True)
    os.replace(t, p)


def rjson(p, default=None):
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def tree():
    return os.environ.get("RUN_TREE_COMMIT")


def done(hl, step):
    return rjson(os.path.join(hl, "done", step + ".json"), {}) or {}


def need(hl, *steps):
    """refuse unless every step is ok at THIS tree"""
    why = []
    for s in steps:
        d = done(hl, s)
        if not d.get("ok"):
            why.append("%s not ok" % s)
        elif d.get("tree_commit") != tree():
            why.append("%s at tree %s, this tree %s" % (s, d.get("tree_commit"), tree()))
    if why:
        raise SystemExit("hl_job: REFUSED (%s)" % "; ".join(why))


def paths(hl):
    return dict(cases=os.path.join(hl, "cases"), ref_out=os.path.join(hl, "ref_out"), ref_work=os.path.join(hl, "ref_work"),
                prices=os.path.join(hl, "prices"), inputs=os.path.join(hl, "inputs"))


def run_env(hl):
    """the Part I runs' inputs.  In-run pricing OFF (Sanaa's GO, 18 Nov evening: the V2 per-key table has negative linear
    solve intercepts, which the production in-run pricer refuses): G10P_PRICE_ROOT is removed from the child env
    (child_env) and nof records the run as rc 6 'not priced'; every cost comes from hl_v2price (HL_PRICE_TABLE)"""
    P = paths(hl)
    return dict(LTJ_CASE_ROOT=P["cases"], G10P_SRC_OUT=P["ref_out"], G10P_SRC_WORK=P["ref_work"], IL_REC_OFF="1",
                HL_PRICE_TABLE=os.path.join(P["inputs"], "v2", "TGC_64.json"))


def child_env(hl, base=None):
    e = dict(os.environ if base is None else base, **run_env(hl))
    e.pop("G10P_PRICE_ROOT", None)
    return e


NOF_OK_RC = (0, 6)                    # 6 = as 0, cost not priced in-run (accepted: GO 18 Nov evening)


def nof_accept(d, rc):
    """(ok, why) of one nof run folder: a production run is ok iff nof's rc (summary.json) is 0 or 6; a step-limited
    (dry / smoke) run is ok iff rc 0, or rc 5 with 'cost priced' as the ONLY failed smoke check (in-run pricing is off)"""
    sm = rjson(os.path.join(d, "summary.json"), {}) or {}
    r = sm.get("rc", rc)
    if r in NOF_OK_RC:
        return True, "rc %s" % r
    fails = [c["check"] for c in (sm.get("smoke_checks") or []) if not c.get("ok")]
    if r == 5 and fails and all(f.startswith("cost priced") for f in fails):
        return True, "rc 5: only the cost-priced smoke check failed (in-run pricing off by ruling)"
    return False, "rc %s; failed checks %s" % (r, fails)


# ------------------------------------------------------------------------------------------------ stage
def copy_checked(src, dst, log):
    """copy src -> dst, sha256 source == copy.  A dst that already exists is NOT overwritten: identical bytes -> verified
    (re-stage under a newer tree), different bytes -> not ok (STOP)"""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    h0 = sha(src)
    pre = os.path.exists(dst)
    if not pre:
        shutil.copy2(src, dst)
    h1 = sha(dst)
    log.append(dict(src=src, dst=dst, sha256=h0, ok=(h0 == h1), existed=pre))
    return h0 == h1


def rewrite_setup(text, old, new):
    """the setup record with its absolute source paths moved to the copies: every JSON string value starting with `old`
    gets `new` in its place; nothing else changes (the record is re-serialised as ljc.wjson writes it)"""
    n = [0]

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, str) and x.startswith(old):
            n[0] += 1
            return new + x[len(old):]
        return x
    out = json.dumps(walk(json.loads(text)), indent=1) + chr(10)
    return out, n[0]


def _swap(x, old, new):
    if isinstance(x, dict):
        return {k: _swap(v, old, new) for k, v in x.items()}
    if isinstance(x, list):
        return [_swap(v, old, new) for v in x]
    return (new + x[len(old):]) if (isinstance(x, str) and x.startswith(old)) else x


def stage(a, src_case=POOL_CASE, a8=A8_RECORD, rcs2=RCS2, run1=None):
    hl = a.hl
    P = paths(hl)
    log, ok = [], True
    dst_case = os.path.join(P["cases"], CASE)
    src = os.path.join(src_case, CASE)
    for root, _dirs, files in os.walk(src):                    # the whole case folder (36 MB)
        for f in files:
            sp = os.path.join(root, f)
            rel = os.path.relpath(sp, src)
            if rel == "setup.json":
                continue
            ok = copy_checked(sp, os.path.join(dst_case, rel), log) and ok
    raw = open(os.path.join(src, "setup.json"), encoding="utf-8").read()
    new, n = rewrite_setup(raw, src_case, P["cases"])
    if json.loads(new) != _swap(json.loads(raw), src_case, P["cases"]):           # belt and braces: only paths moved
        raise SystemExit("hl_job stage: the setup record rewrite changed more than the paths")
    sp_ = os.path.join(dst_case, "setup.json")
    if os.path.exists(sp_):                                    # re-stage: never overwritten; must be the same rewrite
        if open(sp_, encoding="utf-8").read() != new:
            raise SystemExit("hl_job stage: the staged setup record differs from this tree's rewrite (STOP)")
    else:
        with open(sp_, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(new)
    rec = json.loads(new)
    chk = dict(n_replaced=n, pool_left=("/orcd/pool" in new), case_json_sha=sha(rec["setup"]["files"]["case.json"]["path"]),
               start_sha=sha(rec["start"]["path"]), source_sha256=hashlib.sha256(raw.encode()).hexdigest(),
               staged_sha256=sha(os.path.join(dst_case, "setup.json")),
               rule="setup.json: the string %s replaced by %s (%d places); nothing else changed" % (src_case, P["cases"], n))
    chk["ok"] = (n > 0 and not chk["pool_left"] and chk["case_json_sha"] == CASE_JSON_SHA and chk["start_sha"] == START_SHA
                 and all(sha(f["path"]) == f["sha256"] for f in rec["setup"]["files"].values())
                 and sha(rec["start"]["path"]) == rec["start"]["sha256"])
    ok = ok and chk["ok"]
    ok = copy_checked(a8, os.path.join(P["inputs"], "a8b44bab_TGC_64.json"), log) and ok
    a8ok = sha(os.path.join(P["inputs"], "a8b44bab_TGC_64.json")) == A8_SHA
    v2 = {}
    for k, (rel, want) in V2_FILES.items():
        d = os.path.join(P["inputs"], "v2", os.path.basename(rel))
        ok = copy_checked(os.path.join(rcs2, rel), d, log) and ok
        v2[k] = dict(path=d, sha256=sha(d), ok=sha(d) == want)
    pc = os.path.join(P["prices"], CASE, "N64", "csv", PRICE_CSV)
    ok = copy_checked(v2["feq"]["path"], pc, log) and ok
    ident = {}
    if run1:
        for k in ("cases/%s/setup.json" % IDENT[0], "ref_out/json/%s/reference/%s.json" % (CAMP, IDENT[0]),
                  "solver/HERM/%s/N%04d/plain/row.json" % IDENT, "solver/HERM/%s/N%04d/plain/passes.csv" % IDENT):
            ident[k] = os.path.exists(os.path.join(run1, k))
    res = dict(ok=bool(ok and a8ok and all(x["ok"] for x in v2.values()) and all(ident.values() or [True])),
               tree_commit=tree(), files=log, setup_record=chk, a8b44bab=dict(sha256_ok=a8ok), v2=v2, price_csv=pc,
               identity_inputs=ident, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(os.path.join(hl, "STAGED_SHA256.txt"), "w") as fh:
        for x in log:
            fh.write("%s  %s\n" % (x["sha256"], os.path.relpath(x["dst"], hl)))
    wjson(os.path.join(hl, "done", "stage.json"), res)
    say("stage %s: %d files" % ("OK" if res["ok"] else "FAILED", len(log)))
    return 0 if res["ok"] else 3


# ------------------------------------------------------------------------------------------------ ref
def ref_compare(new_rec, a8_rec):
    """every state a8b44bab lists (292 + the start) must be the rebuilt one byte for byte (sha256), and the rebuilt files
    on disk must hold the rebuilt record's sha"""
    wa = {k: v["sha256"] for k, v in a8_rec["files_written_sha256"].items()}
    wn = {k: v["sha256"] for k, v in new_rec["files_written_sha256"].items()}
    bad = sorted((k for k in wa if wn.get(k) != wa[k]), key=int)
    disk = [k for k, v in new_rec["files_written_sha256"].items() if not os.path.exists(v["path"]) or sha(v["path"]) != v["sha256"]]
    ra = a8_rec["files_read_sha256"]["0"]["sha256"]
    rn = new_rec["files_read_sha256"]["0"]["sha256"]
    same = {k: new_rec.get(k) == a8_rec.get(k) for k in ("window", "grid", "h_rk3", "t0", "T", "own_error_at_T")}
    ok = (len(wa) == 292 and set(wa) == set(wn) and not bad and not disk and ra == rn and all(same.values()))
    return dict(ok=ok, n_listed=len(wa), n_rebuilt=len(wn), mismatched=bad[:20], n_mismatched=len(bad), disk_bad=disk[:20],
                start_sha_a8=ra, start_sha_new=rn, fields_equal=same)


def refcheck(a):
    """re-stamp under a newer tree: the a8b44bab comparison of the EXISTING rebuilt reference only; never rebuilds"""
    final = os.path.join(paths(a.hl)["ref_out"], "json", CAMP, "reference", "%s.json" % CASE)
    if not os.path.exists(final):
        raise SystemExit("hl_job refcheck: no rebuilt reference record %s (refcheck never rebuilds: STOP)" % final)
    return ref(a)


def ref(a):
    need(a.hl, "stage")
    P = paths(a.hl)
    final = os.path.join(P["ref_out"], "json", CAMP, "reference", "%s.json" % CASE)
    if not os.path.exists(final):
        env = dict(os.environ, LTJ_JOB="1", LTJ_CASE_ROOT=P["cases"], LTJ_MON=os.path.join(a.hl, "mon"),
                   LTJ_DUMP=os.path.join(a.hl, "dump"))
        # lean job 1's own command (ltj.py:1064): ref --out --work --case --stock-work; --stock-work is read only for
        # the alpha0 RECORD of stored production cases -- for TGC_64 ljc.stock_samples_x returns the case's own start
        # state, so a scratch folder is passed (lean job 1 passed a pool folder that TGC_64 never read)
        cmd = [PY, "-B", os.path.join(LTJ, "ltj.py"), "ref", "--out", P["ref_out"], "--work", P["ref_work"], "--case", CASE,
               "--stock-work", P["ref_work"]]
        say("ref: %s" % " ".join(cmd))
        rc = subprocess.call(cmd, env=env, cwd=SI)
        if rc != 0:
            wjson(os.path.join(a.hl, "done", "ref_check.json"), dict(ok=False, tree_commit=tree(), rc=rc))
            return rc
    new = rjson(final)
    a8 = rjson(os.path.join(P["inputs"], "a8b44bab_TGC_64.json"))
    res = dict(ref_compare(new, a8), tree_commit=tree(), record=final, record_sha256=sha(final), a8b44bab=A8_SHA,
               rule="ruling 3 (18 Nov evening): every sha256 of a8b44bab's listing reproduced, else STOP (no fallback)")
    wjson(os.path.join(a.hl, "done", "ref_check.json"), res)
    say("ref check %s: %d / %d states equal" % ("OK" if res["ok"] else "STOP", res["n_listed"] - res["n_mismatched"],
                                                res["n_listed"]))
    return 0 if res["ok"] else 3


# ------------------------------------------------------------------------------------------------ dry / smoke
def short_run(hl, sub, arm="locked", N=DRY_N, steps=SMOKE_STEPS):
    out_root = os.path.join(hl, sub)
    cmd = [PY, "-B", os.path.join(CODE, "hl_driver.py"), "run", "--case", CASE, "--N", str(N), "--arm", arm,
           "--out-root", out_root, "--max-steps", str(steps)]
    env = child_env(hl)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    say("%s: %s" % (sub, " ".join(cmd)))
    rc = subprocess.call(cmd, env=env, cwd=SI)
    import hl_driver as D
    return rc, D.run_folder(out_root, arm, CASE, N) + "_smoke"


def find_run_dir(d):
    """nof writes <out>/<case>/N..../plain_smoke for --max-steps runs; hl_driver's folder is the parent layout"""
    for c in (d, d + "_smoke"):
        if os.path.exists(os.path.join(c, "row.json")):
            return c
    return d


def key_check(row, price_root, v2_table):
    """check (c) as ruled (GO 18 Nov evening): every charged key of the run has a V2 price under the V2 report's rule
    (rcs.priced_q: INFO keys never priced, aliases f_fd -> f, fdnorm -> norm).  The production in-run pricer is NOT used
    for this case (the V2 per-key table has negative linear solve intercepts); price_root kept for the record only"""
    import hl_v2price as V
    led = row.get("ledger") or {}
    P = V.V2Price(v2_table)
    out = dict(v2_missing=P.missing(led), price_root_unused=price_root,
               rule="V2 key coverage (rcs.priced_q); in-run pricing off by ruling")
    out["ok"] = not out["v2_missing"]
    return out


def dry(a):
    need(a.hl, "stage", "ref_check")
    P = paths(a.hl)
    rc, d = short_run(a.hl, "dry")
    d = find_run_dir(d)
    row = rjson(os.path.join(d, "row.json"), {}) or {}
    import hl_v2price as V
    v2 = os.path.join(P["inputs"], "v2")
    rep = V.reproduce(os.path.join(v2, "TGC_64.json"), os.path.join(v2, "ledgers_TGC_64.json"),
                      os.path.join(v2, "COMPONENT_TABLE_V2_TGC_64.md"))
    kc = key_check(row, P["prices"], os.path.join(v2, "TGC_64.json")) if row else dict(ok=False, error="no row.json")
    na, why = nof_accept(d, rc)
    res = dict(ok=bool(na and row and kc["ok"] and rep["ok"]), tree_commit=tree(), rc=rc, nof=why, run=d, keys=kc,
               v2_reproduced=rep, ledger_keys=sorted((row.get("ledger") or {}).keys()))
    wjson(os.path.join(a.hl, "done", "dry.json"), res)
    say("dry %s (rc %s, keys %s, V2 reproduced %s)" % ("OK" if res["ok"] else "STOP", rc, kc.get("ok"), rep["ok"]))
    return 0 if res["ok"] else 3


def section10(tabs_checks, runs_row, steps_rows, flags_want):
    """the Section 10 checks readable from one run's records (lock + records)"""
    c = dict(tabs_checks)
    out = {k: v for k, v in c.items() if isinstance(v, bool)}
    out["flags_all_on"] = json.loads(runs_row.get("flags") or "{}") == flags_want
    out["start_tol_3e-10"] = c.get("start_tol") == [3e-10]
    out["exit_budget_19"] = c.get("exit_budget") in ([19], [])
    out["predictor_rational_every_full_step"] = all(
        str(r.get("predictor") or "").startswith(("rational", "linear", "u_n")) for r in steps_rows if r["outcome"] == "full")
    out["exact_estimate_recorded"] = all(r.get("est_exact") is not None for r in steps_rows if r["outcome"] == "full")
    return out


def smoke(a):
    need(a.hl, "stage", "ref_check", "dry")
    rc, d = short_run(a.hl, "smoke")
    d = find_run_dir(d)
    row = rjson(os.path.join(d, "row.json"), {}) or {}
    pm = (row.get("peak_memory") or {}).get("peak_bytes_in_use")
    from integrators.scheme import hermlocked as HL
    import hl_tables as T
    import hl_v2price as V
    hd = os.path.join(d, "hl_records")
    recj = rjson(os.path.join(hd, "hl_rec.json"))
    s10, priced = {}, {}
    if recj:
        rd = T.RecData(recj["rec"])
        meta = dict(recj["meta"], counted_steps=len(rd.steps))
        P = V.V2Price(os.path.join(paths(a.hl)["inputs"], "v2", "TGC_64.json"))
        tabs = T.build(rd, meta, P)
        T.write(os.path.join(d, "hl_records_v2"), tabs, extra_json=dict(priced="V2 (hl_v2price)"))
        s10 = section10(tabs["checks"], tabs["runs"][0], tabs["steps"], HL.FLAGS_LOCKED)
        led_ok = T._unck(T._ck(rd.total_ledger)) == {(c_, k): n for c_, d_ in (row.get("ledger_by_comp") or {}).items()
                                                      for k, n in d_.items() if n}
        s10["run_ledger_equals_row_ledger"] = bool(led_ok)
        priced = dict(C=tabs["runs"][0]["C"], C_start=tabs["runs"][0]["C_start"],
                      C_recomputed=P.run_cost(rd.total_ledger, (rd.start or {}).get("ledger") or {}))
        s10["C_recomputed_equal"] = priced["C"] is not None and abs(priced["C"] - priced["C_recomputed"]) <= 1e-9 * max(
            1.0, abs(priced["C"]))
        s10["steps_equal_max_steps"] = len(rd.steps) == SMOKE_STEPS
    na, why = nof_accept(d, rc)
    s10["nof_rc_accepted"] = bool(na)
    res = dict(ok=bool(na and recj and pm and all(s10.values())), tree_commit=tree(), rc=rc, nof=why, run=d,
               peak_bytes=pm, peak_memory=row.get("peak_memory"), section10=s10, priced=priced,
               failed=[k for k, v in s10.items() if not v])
    wjson(os.path.join(a.hl, "done", "smoke.json"), res)
    say("smoke %s (rc %s, peak %s B, failed %s)" % ("OK" if res["ok"] else "STOP", rc, pm, res["failed"]))
    return 0 if res["ok"] else 3


# ------------------------------------------------------------------------------------------------ campaign
def caps(peak_bytes, card_mib, ctx_mib=512):
    """(mf, nproc): per-process cap mf = CAP_FACTOR x peak / card; nproc the largest with nproc (mf card + ctx) <= 0.9
    card (cs9.packing_ok's rule); refused (SystemExit) when even one process does not fit"""
    if not peak_bytes:
        raise SystemExit("hl_job: REFUSED: no measured smoke peak")
    mf = round(CAP_FACTOR * float(peak_bytes) / (1024.0 * 1024.0) / float(card_mib), 3) + 0.001
    per = mf * card_mib + ctx_mib
    n = min(int((CARD_LIMIT * card_mib) // per), int(os.environ.get("HL_NPROC_MAX", "10")))   # cs16 ran <= 10 at once
    if n < 1:
        raise SystemExit("hl_job: REFUSED: one process (cap %.3f) does not fit 0.9 x card" % mf)
    return mf, n


def identity_compare(da, db):
    """bit for bit (r4.cmp_dirs: passes / pieces / steps CSVs without timing columns + the row ledger) + the errors at T
    and on the grid (the state at T, through its errors against the same reference: the sweep stored no states)"""
    import r4
    rec = r4.cmp_dirs(da, db)
    ra, rb = rjson(os.path.join(da, "row.json"), {}) or {}, rjson(os.path.join(db, "row.json"), {}) or {}
    for k in ("err_T_rel_l2", "err_T_scheme_norm", "errors", "ledger_by_comp"):
        rec[k] = dict(identical=(k in ra and ra.get(k) == rb.get(k)))
    rec["ok"] = all(v["identical"] for v in rec.values() if isinstance(v, dict))
    return rec


def campaign(a):
    need(a.hl, "stage", "ref_check", "dry", "smoke")
    import cs
    import cs9
    import hl_driver as D
    sm = done(a.hl, "smoke")
    card = cs9.card_mib()
    mf, nproc = caps(sm.get("peak_bytes"), card)
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    cs.say("caps from the smoke peak %s B: mf %.3f x card %.0f MiB, %d processes (sum %.0f MiB <= %.0f)" % (
        sm.get("peak_bytes"), mf, card, nproc, nproc * (mf * card + 512), 0.9 * card))
    # 1. the identity run, ALONE, first
    idj = os.path.join(a.hl, "done", "identity.json")
    if not (rjson(idj, {}) or {}).get("ok"):
        out = os.path.join(a.hl, "identity")
        env = dict(cs.env_common(a.run1), IL_REC_OFF="1", NOF_OUT=out)
        T = [cs.Task("identity", [PY, "-B", os.path.join(CODE, "hl_driver.py"), "identity", "--out", out], env, "solver",
                     (), 1.0, done=lambda: os.path.exists(os.path.join(out, IDENT[0], "N%04d" % IDENT[1], "plain",
                                                                         "hl_records", "runs.csv")))]
        cs.run_dag(a.hl, T, 1, "identity")
        da = os.path.join(out, IDENT[0], "N%04d" % IDENT[1], "plain")
        db = os.path.join(a.run1, "solver", "HERM", IDENT[0], "N%04d" % IDENT[1], "plain")
        rec = dict(identity_compare(da, db), new=da, stored=db, tree_commit=tree(),
                   live=rjson(os.path.join(da, "hl_identity_live.json")))
        wjson(idj, rec)
        if not rec["ok"]:
            say("identity FAILED: STOP (no campaign run started)")
            return 3
    say("identity OK")
    # 2. the 52 runs, longest first (more steps = longer: est = N)
    T = []
    for r in D.plan_rows(os.path.join(a.hl, "campaign")):
        d = D.run_folder(os.path.join(a.hl, "campaign"), r["arm"], r["case"], r["rung"])
        cmd = [PY, "-B", os.path.join(CODE, "hl_driver.py"), "run", "--case", r["case"], "--N", str(r["rung"]), "--arm",
               r["arm"], "--out-root", os.path.join(a.hl, "campaign")]
        T.append(cs.Task("run_%s_N%04d" % (r["arm"], r["rung"]), cmd, run_env(a.hl), "solver", ["identity_gate"],
                         float(r["rung"]), done=lambda d=d: os.path.exists(os.path.join(d, "hl_records", "runs.csv"))
                         and nof_accept(d, None)[0]))
    gate = cs.Task("identity_gate", ["true"], {}, "solver", (), 0.0, done=lambda: bool((rjson(idj, {}) or {}).get("ok")))
    rc = cs.run_dag(a.hl, [gate] + T, nproc, "hermLOCKED 3-D campaign, %d runs" % len(T))
    p = price(a)
    return max(rc, p)


# ------------------------------------------------------------------------------------------------ price (no jax)
def price(a):
    import hl_tables as T
    import hl_v2price as V
    P = V.V2Price(os.path.join(paths(a.hl)["inputs"], "v2", "TGC_64.json"))
    rows, bad = [], []
    root = os.path.join(a.hl, "campaign")
    for dp, _dn, fn in os.walk(root):
        if "hl_rec.json" in fn and os.path.basename(dp) == "hl_records":
            j = rjson(os.path.join(dp, "hl_rec.json"))
            try:
                tabs = T.build(T.RecData(j["rec"]), j["meta"], P)
                T.write(os.path.join(os.path.dirname(dp), "hl_records_v2"), tabs, extra_json=dict(priced="V2"))
                rows.append(tabs["runs"][0])
            except Exception as ex:                             # noqa: BLE001  recorded
                bad.append((dp, "%s: %s" % (type(ex).__name__, str(ex)[:200])))
    import section9 as S9
    os.makedirs(os.path.join(a.hl, "report"), exist_ok=True)
    with open(os.path.join(a.hl, "report", "runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(S9.names(S9.RUNS))
        for r in rows:
            w.writerow([T._f(r.get(c)) for c in S9.names(S9.RUNS)])
    failed_runs = []                                     # nof rc outside {0, 6} (incl. rc 2): failed runs, reported
    for dp, _dn, fn in os.walk(root):
        if "summary.json" in fn:
            ok_, why_ = nof_accept(dp, None)
            if not ok_:
                failed_runs.append((dp, why_))
    wjson(os.path.join(a.hl, "done", "price.json"), dict(ok=not bad, tree_commit=tree(), n=len(rows), errors=bad,
                                                        failed_runs=failed_runs))
    say("price: %d runs, %d errors" % (len(rows), len(bad)))
    return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stage", "ref", "refcheck", "dry", "smoke", "campaign", "price"))
    ap.add_argument("--hl", required=True)
    ap.add_argument("--run1", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "stage":
        return stage(a, run1=a.run1)
    if a.cmd == "campaign" and not a.run1:
        raise SystemExit("campaign needs --run1 (the sweep's run_1: the identity inputs)")
    return {"ref": ref, "refcheck": refcheck, "dry": dry, "smoke": smoke, "campaign": campaign, "price": price}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
