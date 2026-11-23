"""eq_job.py -- ONE GPU job of the 22 Nov equal-error investigation (spec HERMES_autonomous_equal_error_spec_20261122.md):
T1d (oracle replays), C1 (tolerance ladder) and C5 (Anderson baseline) on SELECT = Taylor-Green kappa0 0.2 (TGVk0p2_64),
all on the locked twin (lock6: quintic predictor, exit rule B 19, start tol 3e-10), through the sweep's OWN entry
(hermlocked/hl_job10.run_cs, unchanged) with eq_passes' variant installed on the scheme BEFORE the lock (so the lock and
its exit rule wrap the variant exactly as they wrap HERM).  Every run priced by the case's own V2 table and measured net
price (hl_job8.checks_of, unchanged: the sweep10 pricer); oracle calls are priced as net calls (ledger nn[...] keys).

Steps (done markers in HL/done; resumable on requeue):
  stage   hl_job10.stage10 unchanged (the lock's file shas == campaign7's; the case tables, net, reference, published
          costs recomputed); STOP on any failure
  smoke   SMOKE runs (3 steps, N 184): HERM, shadow_id (MUST be bit-identical to HERM: identity_compare), oracle_c:0,
          oracle_u0:4, aa:2, floor:3e-8 (HERM and HERMES); each: nof accepted, every ledger key priced, cost finite.
          Any failure STOPS the job (exit 5).  Caps from the measured peak (hl_job.caps, 1.8 x peak, <= 9 processes)
  runs    the PLAN (plan()) packed by cs.run_dag (cs9 card check), longest first
  price   every run: hl_job8.checks_of (records, Section 10 checks, step costs) -> report/eq_runs.csv with the variant,
          the oracle / shadow / Anderson counters; a run the solver did not complete is RECORDED, never dropped
    python -B eq_job.py all --hl HL [--run1 RUN1 --run7 RUN7]
    python -B eq_job.py run --case C --N n --arm A --variant V --out-root O [--max-steps k]
"""
import argparse
import csv
import json
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
HLD = os.path.join(S5, "hermlocked")
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:                                        # integrators.* from THIS (stamped) tree, first on the path, as
    sys.path.remove(SI)                                      # hl_driver.py:40-42 does.  Job 30085633: appended, it lost to
sys.path.insert(0, SI)                                       # the home tree (no hermlocked) found earlier on the path
for _d in (HLD, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import hl_job as J  # noqa: E402
import hl_job8 as J8  # noqa: E402
import hl_job10 as J10  # noqa: E402
import eq_passes as EP  # noqa: E402

CASE = "TGVk0p2_64"                                   # SELECT (v2 rulings R5)
T1D_RUNGS = (184, 220, 260)                           # spec T1d
T1D_EXTRA = (520,)                                    # DECISIONS D6: the 1e-9 target needs the first finer rung
C_RUNGS = (147, 184, 220, 260, 310, 368, 520, 1040)   # C1 / C5 ladder (DECISIONS D7)
FLOORS_NEW = ("3e-09", "3e-08", "3e-07", "3e-06")     # C1; 3e-10 = the lock
STORED_SWEEP10 = (6, 8, 10, 14, 20, 23, 26, 29, 33, 46, 58, 65, 73, 92, 116, 130, 147, 184, 260, 520, 1040, 1470)


ALL_TRACKS = ("T1d", "C1", "C5", "C2")
C2_RUNGS = (290, 340, 420, 460)                      # C2 round 2: job X moved HERM at 1e-9 by 4.9-5.9 % (>= 2 %)


def plan(tracks=ALL_TRACKS):
    """(track, arm, variant, N) of every run of the given tracks.  HERM at 3e-10 runs again where sweep10 holds it (identity, C4)"""
    P = []
    for N in T1D_RUNGS + T1D_EXTRA:
        P.append(("T1d", "herm_lock6", "herm", N))
        for v in ("oracle_c:0", "oracle_c_open:0", "oracle_u0:2", "oracle_u0:4", "oracle_u0:10"):
            P.append(("T1d", "herm_lock6", v, N))
        if N in T1D_RUNGS:
            for v in ("oracle_c:0.1", "oracle_c:0.3", "oracle_c:0.5"):
                P.append(("T1d", "herm_lock6", v, N))
    for N in C_RUNGS:
        for f in FLOORS_NEW:
            for arm in ("herm_lock6", "hermes_lock6"):
                P.append(("C1", arm, "floor:" + f, N))
        if N not in STORED_SWEEP10:
            P.append(("C1", "hermes_lock6", "herm", N))      # HERMES at 3e-10 on the rungs sweep10 did not run
            P.append(("C1", "herm_lock6", "herm", N))        # (deduplicated against T1d's when both tracks run)
        for m in ("1", "2"):
            P.append(("C5", "herm_lock6", "aa:" + m, N))
    for N in C2_RUNGS:
        for arm in ("herm_lock6", "hermes_lock6"):
            P.append(("C2", arm, "herm", N))
    seen, out = set(), []
    for p in P:
        if p[0] in tracks and p[1:] not in seen:
            seen.add(p[1:])
            out.append(p)
    return out


SMOKE = (("herm_lock6", "herm"), ("herm_lock6", "shadow_id"), ("herm_lock6", "oracle_c:0"),
         ("herm_lock6", "oracle_u0:4"), ("herm_lock6", "aa:2"), ("herm_lock6", "floor:3e-08"),
         ("hermes_lock6", "floor:3e-08"))
SMOKE_TRACK = {"herm": None, "shadow_id": "T1d", "oracle_c:0": "T1d", "oracle_u0:4": "T1d", "aa:2": "C5",
               "floor:3e-08": "C1"}          # split of 22 Nov (main D17): job X = C1 + C5, job Y = T1d


def smoke_list(tracks):
    return tuple((a, v) for a, v in SMOKE if SMOKE_TRACK[v] is None or SMOKE_TRACK[v] in tracks)
SMOKE_N = 184


def root_of(hl, sub, variant):
    return os.path.join(hl, sub, EP.tag(variant))


def run_dir(hl, sub, arm, variant, N, smoke=False):
    import hl_driver as D
    return D.run_folder(root_of(hl, sub, variant), arm, CASE, N) + ("_smoke" if smoke else "")


# ------------------------------------------------------------------------------------------------ one run (child)
def wrap_lock_patch(variant, built):
    """this process only: hermlocked.patch_nof_core(K, ...) becomes 'install the variant, then the lock' (the variant is
    the inner wrapper of nof_core.build_scheme_class, so hermlocked.install -- and its exit rule -- wraps the variant's
    pass loop); every built scheme is appended to `built`.  Returns the original patch_nof_core"""
    from integrators.scheme import hermlocked as HL
    hl0 = HL.patch_nof_core

    def patch_nof_core(K, flags=None, allow_net=False):
        EP.patch_nof_core(K, variant)
        b = K.build_scheme_class

        def keep(orig, cls, R3m, *aa, **kw):
            s = b(orig, cls, R3m, *aa, **kw)
            built.append(s)
            return s
        K.build_scheme_class = keep
        return hl0(K, flags, allow_net)
    HL.patch_nof_core = patch_nof_core
    return hl0


def run_one(a):
    """hl_job10.run_cs unchanged, with eq_passes' variant installed under the lock (hermlocked.patch_nof_core is
    wrapped for this process only: the variant first, then the lock)"""
    built = []
    wrap_lock_patch(a.variant, built)
    rc = J10.run_cs(a)
    import hl_driver as D
    d = D.run_folder(a.out_root, a.arm, a.case, a.N) + ("_smoke" if a.max_steps else "")
    rec = dict(variant=a.variant, rc=rc, n_schemes=len(built))
    if built:
        s = built[-1]
        rec.update(eq_variant=getattr(s, "eq_variant", None), eq_cnt=getattr(s, "eq_cnt", None),
                   aacnt=getattr(s, "aacnt", None), newton_tol=s.o.get("newton_tol"),
                   piece_floor=s.floor_knobs.get("piece_floor"), aa_depth_live=s.o.get("aa_depth"),
                   aa_mix_live=s.o.get("aa_mix"), exit_installed=bool(getattr(s, "r4_exit_installed", 0)),
                   exit_wraps_variant=bool(getattr(s, "r4_exit_installed", 0)) and (
                       getattr(s, "eq_variant", {}) or {}).get("kind") is not None,
                   shadow=[dict(passes=e["passes"], ok=e["ok"], why=e["why"], nd_last=e["nd_last"])
                           for e in (getattr(s, "eq_log", None) or [])])
    os.makedirs(d, exist_ok=True)
    J.wjson(os.path.join(d, "eq_variant.json"), rec)
    return rc


def child(hl, run1, arm, variant, N, sub, max_steps=None):
    import hl_driver as D
    cmd = [J.PY, "-B", os.path.join(CODE, "eq_job.py"), "run", "--case", CASE, "--N", str(N), "--arm", arm,
           "--variant", variant, "--out-root", root_of(hl, sub, variant)] + (
        ["--max-steps", str(max_steps)] if max_steps else [])
    tag = "%s_%s_%s_N%04d%s" % (CASE, arm, EP.tag(variant), N, "_smoke" if max_steps else "")
    return cmd, J8.case_env8(hl, run1, CASE, D.who_of(arm), tag)


# ------------------------------------------------------------------------------------------------ steps
def stage(a):
    return J10.stage10(a)


ERR_T_KEYS = ("err_T_rel_l2", "err_T_scheme_norm")


def smoke_errT_absent(rec, ra, rb):
    """identity record of two STEP-LIMITED runs: a step-limited run reaches no T, so nof writes no err_T_* key and
    hl_job.identity_compare (written for full runs) marks the key 'not identical' (job 30106806: everything else bit
    identical).  Narrow rule: a key ABSENT IN BOTH rows counts as identical (noted); present in either -> unchanged"""
    rec = dict(rec)
    for k in ERR_T_KEYS:
        if k not in ra and k not in rb:
            rec[k] = dict(identical=True, note="absent in both (step-limited run: no error at T)")
    rec["ok"] = all(v["identical"] for v in rec.values() if isinstance(v, dict))
    return rec


def smoke(a):
    J.need(a.hl, "stage10")
    res, ok, peaks = dict(tree_commit=J.tree(), runs=[]), True, []
    for arm, v in smoke_list(a.tracks):
        cmd, e = child(a.hl, a.run1, arm, v, SMOKE_N, "smoke", J.SMOKE_STEPS)
        e.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        J.say("smoke: %s" % " ".join(cmd))
        rc = subprocess.call(cmd, env=e, cwd=J.SI)
        d = run_dir(a.hl, "smoke", arm, v, SMOKE_N, True)
        try:
            r, _ = J8.checks_of(a.hl, CASE, arm, SMOKE_N, d, rc, True)
        except Exception as ex:                                     # noqa: BLE001  recorded = failed
            r = dict(ok=False, failed=["checks raised %s: %s" % (type(ex).__name__, ex)], missing=None, C=None,
                     peak_bytes=None, nof=None)
        na, why = J.nof_accept(d, rc)
        ev = J.rjson(os.path.join(d, "eq_variant.json"), {}) or {}
        gate = bool(na and not r.get("missing") and r.get("C") is not None and r.get("peak_bytes"))
        if v not in ("herm",) and EP.parse(v)[0] != "floor":
            gate = gate and bool(ev.get("exit_wraps_variant"))
        x = dict(arm=arm, variant=v, rc=rc, nof=why, C=r.get("C"), missing=r.get("missing"),
                 section10_failed=r.get("failed"), peak_bytes=r.get("peak_bytes"), eq=ev.get("eq_cnt"), ok=gate)
        res["runs"].append(x)
        ok = ok and gate
        peaks.append(r.get("peak_bytes") or 0)
    # the shadow solve must leave no trace: shadow_id == HERM bit for bit (passes / pieces / steps CSVs, ledger, errors)
    if "T1d" not in a.tracks:
        idr = dict(ok=True, why="no shadow track in this job (%s)" % ",".join(a.tracks))
    else:
      try:
        da = run_dir(a.hl, "smoke", "herm_lock6", "herm", SMOKE_N, True)
        db = run_dir(a.hl, "smoke", "herm_lock6", "shadow_id", SMOKE_N, True)
        idr = smoke_errT_absent(J.identity_compare(da, db), J.rjson(os.path.join(da, "row.json"), {}) or {},
                                J.rjson(os.path.join(db, "row.json"), {}) or {})
      except Exception as ex:                                         # noqa: BLE001
        idr = dict(ok=False, why="%s: %s" % (type(ex).__name__, ex))
    res["shadow_identity"] = idr
    ok = ok and bool(idr.get("ok"))
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None)
    J.wjson(os.path.join(a.hl, "done", "smoke_eq.json"), res)
    J.say("smoke %s: peak %s; shadow identity %s; %s" % ("OK" if ok else "STOP", res["peak_bytes"], idr.get("ok"),
                                                       [(x["arm"], x["variant"]) for x in res["runs"] if not x["ok"]]))
    return 0 if ok else 5


def runs(a):
    J.need(a.hl, "stage10", "smoke_eq")
    import cs
    import cs9  # noqa: F401
    card = cs9.card_mib()
    os.environ.setdefault("HL_NPROC_MAX", "9")
    mf, nproc = J.caps(J.done(a.hl, "smoke_eq").get("peak_bytes"), card)
    nproc = min(nproc, 9)
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    cs.say("caps from the smoke peak: mf %.3f x card %.0f MiB, %d processes" % (mf, card, nproc))
    tasks = []
    for track, arm, v, N in plan(a.tracks):
        d = run_dir(a.hl, "runs", arm, v, N)
        cmd, env = child(a.hl, a.run1, arm, v, N, "runs")
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        k = EP.parse(v)[0]
        w = float(N) * (3.0 if k in ("oracle_c", "oracle_c_open", "oracle_u0") else 1.0) * (
            2.0 if arm == "hermes_lock6" else 1.0)
        tasks.append(cs.Task("eq_%s_%s_N%04d" % (arm, EP.tag(v), N), cmd, env, "solver", (), w,
                             done=lambda d=d: os.path.exists(os.path.join(d, "hl_records", "runs.csv")) and
                             J.nof_accept(d, None)[0]))
    return cs.run_dag(a.hl, tasks, nproc, "equal-error T1d + C1 + C5, %d runs" % len(tasks))


COLS = ("track", "arm", "variant", "kind", "value", "N", "ok", "nof", "C", "err_rel_l2", "err_scheme_norm", "dt",
        "counted_steps", "passes_total", "passes_accepted_full", "passes_rejected_attempts", "passes_pieces",
        "full_steps_accepted", "full_rejected_rate", "full_rejected_exit_rule", "steps_fell_back", "net_calls",
        "C_net", "C_rejected_attempts", "C_pieces", "max_passes_full_attempt", "q_k", "oracle_calls", "u0_calls",
        "shadow_ok", "shadow_fail", "shadow_passes", "aa_pass", "newton_tol", "piece_floor", "section10_failed",
        "missing", "run")


def price(a):
    import hl_driver as D
    rows = []
    for track, arm, v, N in plan(a.tracks):
        d = run_dir(a.hl, "runs", arm, v, N)
        sm = J.rjson(os.path.join(d, "summary.json"), {}) or {}
        ev = J.rjson(os.path.join(d, "eq_variant.json"), {}) or {}
        k, val = EP.parse(v)
        row = dict(track=track, arm=arm, variant=v, kind=k or "herm", value=val, N=N, run=d)
        if not os.path.exists(os.path.join(d, "hl_records", "hl_rec.json")):
            row.update(ok=False, nof="no records (not started or not reached)")
            rows.append(row)
            continue
        try:
            r, rr = J8.checks_of(a.hl, CASE, arm, N, d, sm.get("rc"), False)
        except Exception as ex:                                     # noqa: BLE001
            r, rr = dict(ok=False, nof="pricing raised %s: %s" % (type(ex).__name__, str(ex)[:200])), None
        row.update(ok=bool(J.nof_accept(d, None)[0] and rr is not None and rr.get("C") is not None),
                   nof=r.get("nof"), section10_failed=json.dumps(r.get("failed")), missing=json.dumps(r.get("missing")))
        if rr:
            for c in COLS:
                if c in rr and c not in row:
                    row[c] = rr[c]
        cnt = ev.get("eq_cnt") or {}
        for c in ("oracle_calls", "u0_calls", "shadow_ok", "shadow_fail", "shadow_passes", "aa_pass"):
            row[c] = cnt.get(c)
        row.update(newton_tol=ev.get("newton_tol"), piece_floor=ev.get("piece_floor"))
        rows.append(row)
    os.makedirs(os.path.join(a.hl, "report"), exist_ok=True)
    with open(os.path.join(a.hl, "report", "eq_runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    n_ok = sum(1 for r in rows if r.get("ok"))
    J.wjson(os.path.join(a.hl, "done", "price_eq.json"), dict(tree_commit=J.tree(), n=len(rows), n_ok=n_ok,
                                                              not_ok=[(r["arm"], r["variant"], r["N"], r.get("nof"))
                                                                      for r in rows if not r.get("ok")]))
    J.say("price: %d runs, %d ok" % (len(rows), n_ok))
    return 0


def all_steps(a):
    for name, fn in (("stage10", stage), ("smoke_eq", smoke)):
        dn = J.done(a.hl, name) or {}
        if dn.get("ok") and dn.get("tree_commit") == J.tree():
            J.say("%s: done at this tree (resumed)" % name)
            continue
        rc = fn(a)
        if rc:
            J.say("%s rc %s: STOP (no later step started)" % (name, rc))
            return rc
    rc_runs = runs(a)
    J.say("runs rc %s: pricing every run" % rc_runs)
    return max(rc_runs, price(a))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("all", "stage", "smoke", "runs", "price", "plan"):
        p = sp.add_parser(n)
        p.add_argument("--hl", required=(n != "plan"))
        p.add_argument("--run1", default=J8.CS16)
        p.add_argument("--run7", default=J8.SCR + "/hermlocked3d/run_1")
        p.add_argument("--tracks", default=",".join(ALL_TRACKS))
    r = sp.add_parser("run")
    r.add_argument("--case", required=True, choices=(CASE,))
    r.add_argument("--N", type=int, required=True)
    r.add_argument("--arm", required=True, choices=J10.ARMS10)
    r.add_argument("--variant", required=True)
    r.add_argument("--out-root", required=True)
    r.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        import hl_driver as D
        EP.parse(a.variant)
        try:
            return run_one(a)
        except D.Refused as ex:
            print("[eq_job] REFUSED: %s" % ex, flush=True)
            return 2
    if a.cmd != "run":
        a.tracks = tuple(x for x in a.tracks.split(",") if x)
        if not a.tracks or any(x not in ALL_TRACKS for x in a.tracks):
            raise SystemExit("eq_job: --tracks must be a subset of %s" % (ALL_TRACKS,))
    if a.cmd == "plan":
        P = plan(a.tracks)
        for p in P:
            print(*p)
        print(len(P), "runs")
        return 0
    os.makedirs(os.path.join(a.hl, "done"), exist_ok=True)
    return {"all": all_steps, "stage": stage, "smoke": smoke, "runs": runs, "price": price}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
