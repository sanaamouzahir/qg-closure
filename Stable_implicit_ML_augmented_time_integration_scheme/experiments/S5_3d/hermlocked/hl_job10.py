"""hl_job10.py -- the conduction sweep under the lock (spec v2 7.6, widened by the coordinator's order of 20 Nov to HERM
AND HERMES): lock6 (exit rule + start_tol 3e-10 + exact estimate recorded; quintic predictor) for herm_lock6 and
hermes_lock6 on the six larger conductions of the cs16 sweep at the sweep's own ladders (cs16 run_1 ladder.json):
  TGVk0p2_64, TGVk0p252_64, TGVk0p317_64, TGVk0p4_64, TGVk0p8_64   22 rungs each (6 ... 1470)
  KHk0p0336_64                                                     19 rungs (6 ... 1810)
= 129 rungs x 2 arms = 258 runs.  (TGVk0p1_64: item 7 and campaign7's identity; TGV 0.05 / KH 0.003: campaign7 / item 7.)
Same records as item 7 (hl_job8): Section 9 tables, step_costs.csv with every solve at its own GMRES count, the
solve-to-step matching check and the sum-to-run-cost check; each case priced by ITS OWN cs16 V2 table and its own
measured net price (feq_measured + norm + axpy), WPPriceCS (no agree.json in cs16).
ONE GPU job, its own folder HL10 (never campaign7's or item 7's), each step gated on the ones before (HL10/done/<step>.json;
resumable on requeue, finished runs kept by their done markers):
  stage10  the same lock (hl_job8.lock_same against campaign7's recorded shas); per case: its table copied sha-checked,
           the table's net = the champion, its net price, its reference (pinned sha + every listed file), ALL its
           published HERM / HERMES costs (cs16 report/runs_all.csv, C_measured_nn) recomputed exactly; any missing = STOP
  dry10    2 cases (TGV kappa0 0.8 at N 130, KH kappa0 0.0336 at N 160) x 2 arms, 3 steps: nof rc accepted, every charged
           key priced, the Section 10 checks, the per-step checks
  smoke10  the same 4 runs again: the same checks + the measured peaks (caps = 1.8 x the largest, cs16's rule)
  runs10   the 258 runs, longest first, packed by cs.run_dag (cs9 card check)
  price10  every run: tables + step costs + checks; a run the solver did not complete (nof rc not accepted: e.g. a
           coarse rung beyond the lock's reach) is RECORDED as failed with its reason, never dropped
    python -B hl_job10.py all --hl HL10 --run1 RUN1 --run7 RUN7
    python -B hl_job10.py run --case C --N n --arm A --out-root O [--max-steps k]"""
import argparse
import csv
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hl_job as J  # noqa: E402
import hl_job8 as J8  # noqa: E402

S5 = J.S5
CS16 = J8.CS16
REF = CS16 + "/ref_out/json/" + J.CAMP + "/reference/%s.json"
LADDER_TGV = (6, 8, 10, 14, 20, 23, 26, 29, 33, 46, 58, 65, 73, 92, 116, 130, 147, 184, 260, 520, 1040, 1470)
LADDER_KH = (6, 8, 10, 14, 20, 24, 28, 34, 40, 57, 70, 80, 90, 113, 160, 320, 640, 1280, 1810)
REF_SHA = {"TGVk0p2_64": "0b2c3d6afbd62dba6e34e76e1818ffe4db826201700894fe5c8f04b11574e526",
           "TGVk0p252_64": "84fe82d677005589ed0e3b5cd1e59dd73bd35bde784ee2234f485356d0a502b0",
           "TGVk0p317_64": "58aebc99599d400ce7c5d753172f602f211894960d7b953361f3d77663ac05a9",
           "TGVk0p4_64": "88fdd3d72d1bda900884e3f748e6e663fd0d9de08e38da0bc8be641f0294ff75",
           "TGVk0p8_64": "5f9f35bc032bb09dacd9ae590ff12d3c2b29a8ec9321e81337d84d65ad4dbd5e",
           "KHk0p0336_64": "046fe5c205f639e47a64734f6dae15206d594b9ef9fa86a552ce7335a2a65b29"}
KAPPA = {"TGVk0p2_64": "0.2", "TGVk0p252_64": "0.252", "TGVk0p317_64": "0.317", "TGVk0p4_64": "0.4", "TGVk0p8_64": "0.8",
         "KHk0p0336_64": "0.0336"}
CASES10 = {c: dict(words=("conduction %s, kappa0 %s (the conduction sweep's case, outside the net's training range), 64^3"
                          % ("Kelvin-Helmholtz" if c.startswith("KH") else "Taylor-Green", KAPPA[c])),
                   job="cs16", tables=("%s__main.json" % c,), src=CS16, reference=REF % c, reference_sha256=REF_SHA[c],
                   published=CS16 + "/report/runs_all.csv", net_price_expected=None,
                   rungs=(LADDER_KH if c.startswith("KH") else LADDER_TGV))
           for c in REF_SHA}
J8.CASES8.update(CASES10)          # hl_job8's pricing / reference / child-env helpers read this dict
ARMS10 = J8.ARMS8
SHORT10 = (("TGVk0p8_64", 130), ("KHk0p0336_64", 160))


def plan_rows10(out_root):
    import hl_driver as D
    return [dict(case=c, rung=n, arm=arm, output_folder=D.run_folder("<out_root>", arm, c, n).replace(os.sep, "/"),
                 condition="always (sweep under the lock, 20 Nov)", source="cs16 sweep ladder")
            for c, v in CASES10.items() for arm in ARMS10 for n in v["rungs"]]


# ------------------------------------------------------------------------------------------------ one run (child)
def run_cs(a):
    """one run on the lock through cs_solver (the sweep's own wiring) = hl_job8.run_one's TGVk0p1_64 path, any case
    of CASES10"""
    import hl_driver as D
    if a.case not in CASES10:
        raise D.Refused("the sweep cases are %s (got %r)" % (sorted(CASES10), a.case))
    D.CASES7.setdefault(a.case, dict(words=CASES10[a.case]["words"], new=False))
    a.preset, a.flags = D.PRESET, None
    flags = D.flags_of(a.arm)
    who = D.who_of(a.arm)
    d = D.run_folder(a.out_root, a.arm, a.case, a.N) + ("_smoke" if a.max_steps else "")
    hd = os.path.join(d, "hl_records")
    if os.path.exists(os.path.join(hd, "runs.csv")):
        raise D.Refused("%s already holds records: nothing is overwritten" % hd)
    os.makedirs(d, exist_ok=True)
    D.write_plan(os.path.join(d, "plan_run.csv"), [r for r in plan_rows10(a.out_root) if r["rung"] == int(a.N) and
                                                   r["arm"] == a.arm and r["case"] == a.case] or
                 [dict(case=a.case, rung=int(a.N), arm=a.arm, output_folder=d, condition="not in the plan table",
                       source="command line")])
    from integrators.scheme import hermlocked as HL
    from integrators.scheme import hermlocked_rec as HR
    D.code_paths()
    if who == "HERMES":
        for d_ in (os.path.join(S5, "nn2_inloop1", "code"), os.path.join(S5, "nn2_lock2", "code")):
            if d_ not in sys.path:
                sys.path.insert(1, d_)
        import il_gen_nocap  # noqa: F401
    import cs_solver
    import nof_core as K
    built = []
    HL.patch_nof_core(K, flags, allow_net=(who == "HERMES"))
    D.declare_lock_overrides(K, flags)
    b1 = K.build_scheme_class

    def build_scheme_class(orig, cls, R3m, *aa, **kw):
        sch = b1(orig, cls, R3m, *aa, **kw)
        HR.install(sch, maxit=D._maxit())
        built.append(sch)
        return sch
    K.build_scheme_class = build_scheme_class
    sub_ = "IL2" if who == "HERMES" else "plain"
    rc = cs_solver.main([who, "run", "--case", a.case, "--N", str(int(a.N)), "--arm", sub_, "--out",
                         os.path.join(a.out_root, a.arm), "--no-save", "--no-eps"] +
                        (["--max-steps", str(int(a.max_steps))] if a.max_steps else []))
    if built:
        D.write_records(built[-1], d, hd, flags, a, None, {}, rc)
    return rc


def child10(hl, run1, case, arm, N, root, max_steps=None):
    import hl_driver as D
    cmd = [J.PY, "-B", os.path.join(CODE, "hl_job10.py"), "run", "--case", case, "--N", str(N), "--arm", arm,
           "--out-root", root] + (["--max-steps", str(max_steps)] if max_steps else [])
    tag = "%s_%s_N%04d%s" % (case, arm, N, "_smoke" if max_steps else "")
    return cmd, J8.case_env8(hl, run1, case, D.who_of(arm), tag)


# ------------------------------------------------------------------------------------------------ stage10
def stage10(a):
    import hl_v2price as V
    res = dict(tree_commit=J.tree())
    ok_lock, rows = J8.lock_same(a.run7, J.SI)
    res["lock"] = dict(ok=ok_lock, run7=a.run7, files=rows)
    ok = ok_lock
    res["cases"] = {}
    for case, c in CASES10.items():
        log, ok_t = [], True
        for f in c["tables"]:
            src = os.path.join(c["src"], "tables", f)
            ok_t = J.copy_checked(src, os.path.join(J8.inputs_dir(a.hl, case), "tables", f), log) and ok_t \
                if os.path.exists(src) else False
        T = J.rjson(os.path.join(J8.inputs_dir(a.hl, case), "tables", c["tables"][0]), {}) or {}
        net_ok = ((T.get("nn_net") or {}).get("weights_sha256") == J8.NET_SHA and bool(T.get("complete")))
        price, parts = (V.net_price_of(os.path.join(J8.inputs_dir(a.hl, case), "tables", c["tables"][0])) if ok_t
                        else (None, None))
        ref = J8.ref_check(case)
        rep = J8.reproduce8(a.hl, case) if (ok_t and net_ok) else dict(ok=False, why="tables / net not ok")
        cr = dict(tables=log, tables_ok=ok_t, table_net_is_champion=net_ok, net_price=price, net_price_parts=parts,
                  reference=ref, reproduced=rep, rungs=list(c["rungs"]))
        cr["ok"] = bool(ok_t and net_ok and price and ref["ok"] and rep["ok"])
        res["cases"][case] = cr
        ok = ok and cr["ok"]
        with open(os.path.join(a.hl, "STAGED_SHA256.txt"), "a") as fh:
            for x in log:
                if x.get("ok") and x.get("sha256"):
                    fh.write("%s  %s\n" % (x["sha256"], os.path.relpath(x["dst"], a.hl)))
    res["net_sha_ok"] = J.sha(os.path.join(J8.NET_DIR, "weights.pkl")) == J8.NET_SHA
    res["ok"] = bool(ok and res["net_sha_ok"])
    J.wjson(os.path.join(a.hl, "done", "stage10.json"), res)
    J.say("stage10 %s: lock %s; %s; net sha %s" % (
        "OK" if res["ok"] else "STOP", ok_lock, ["%s price %s ref %s reproduced %s/%s" % (
            k, v["net_price"], v["reference"]["ok"], v["reproduced"].get("ok"), v["reproduced"].get("n"))
            for k, v in res["cases"].items()], res["net_sha_ok"]))
    return 0 if res["ok"] else 3


# ------------------------------------------------------------------------------------------------ dry10 / smoke10
def short10(a, sub, need):
    J.need(a.hl, *need)
    import hl_driver as D
    res, ok, peaks = dict(tree_commit=J.tree(), runs=[]), True, []
    root = os.path.join(a.hl, sub)
    for case, N in SHORT10:
        for arm in ARMS10:
            cmd, e = child10(a.hl, a.run1, case, arm, N, root, J.SMOKE_STEPS)
            e.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
            J.say("%s: %s" % (sub, " ".join(cmd)))
            rc = subprocess.call(cmd, env=e, cwd=J.SI)
            r, _ = J8.checks_of(a.hl, case, arm, N, D.run_folder(root, arm, case, N) + "_smoke", rc, True)
            ok = ok and r["ok"]
            peaks.append(r["peak_bytes"] or 0)
            res["runs"].append(r)
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None)
    J.wjson(os.path.join(a.hl, "done", "%s.json" % sub), res)
    J.say("%s %s: peak %s; %s" % (sub, "OK" if ok else "STOP", res["peak_bytes"],
                                  [(r["case"], r["arm"], r["failed"], r["missing"]) for r in res["runs"] if not r["ok"]]))
    return 0 if ok else 3


def dry10(a):
    return short10(a, "dry10", ("stage10",))


def smoke10(a):
    return short10(a, "smoke10", ("stage10", "dry10"))


# ------------------------------------------------------------------------------------------------ runs10 / price10
def runs10(a):
    J.need(a.hl, "stage10", "dry10", "smoke10")
    import cs
    import cs9  # noqa: F401  (packing check + OOM-aware retries installed on cs)
    import hl_driver as D
    card = cs9.card_mib()
    mf, nproc = J.caps(J.done(a.hl, "smoke10").get("peak_bytes"), card)
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    cs.say("caps from the smoke10 peak: mf %.3f x card %.0f MiB, %d processes" % (mf, card, nproc))
    root = os.path.join(a.hl, "runs10")
    tasks = []
    for r in plan_rows10(root):
        d = D.run_folder(root, r["arm"], r["case"], r["rung"])
        cmd, env = child10(a.hl, a.run1, r["case"], r["arm"], r["rung"], root)
        env = {k: v for k, v in env.items() if os.environ.get(k) != v}      # only the task's own settings
        tasks.append(cs.Task("r10_%s_%s_N%04d" % (r["case"], r["arm"], r["rung"]), cmd, env, "solver", (),
                             float(r["rung"]) * (2.0 if D.who_of(r["arm"]) == "HERMES" else 1.0),
                             done=lambda d=d: os.path.exists(os.path.join(d, "hl_records", "runs.csv")) and
                             J.nof_accept(d, None)[0]))
    return cs.run_dag(a.hl, tasks, nproc, "sweep under the lock, %d runs" % len(tasks))


def price10(a):
    import section9 as S9
    import hl_tables as T
    import hl_driver as D
    root = os.path.join(a.hl, "runs10")
    res, rows = dict(tree_commit=J.tree(), runs=[]), []
    for r in plan_rows10(root):
        d = D.run_folder(root, r["arm"], r["case"], r["rung"])
        sm = J.rjson(os.path.join(d, "summary.json"), {}) or {}
        if not os.path.exists(os.path.join(d, "hl_records", "hl_rec.json")):
            res["runs"].append(dict(case=r["case"], arm=r["arm"], N=r["rung"], ok=False, run=d,
                                    failed=["no records (the run did not start or was not reached)"], missing=None))
            continue
        try:
            x, rr = J8.checks_of(a.hl, r["case"], r["arm"], r["rung"], d, sm.get("rc"), False)
        except Exception as ex:                                     # noqa: BLE001  recorded
            x, rr = dict(case=r["case"], arm=r["arm"], N=r["rung"], ok=False, run=d, missing=None,
                         failed=["pricing raised %s: %s" % (type(ex).__name__, str(ex)[:200])]), None
        res["runs"].append(x)
        if rr:
            rows.append(dict(rr, arm=r["arm"]))
    os.makedirs(os.path.join(a.hl, "report"), exist_ok=True)
    with open(os.path.join(a.hl, "report", "runs10.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(("arm",) + S9.names(S9.RUNS))
        for r in rows:
            w.writerow([r.get("arm")] + [T._f(r.get(c)) for c in S9.names(S9.RUNS)])
    bad = [x for x in res["runs"] if not x["ok"]]
    # a run the solver did not complete (nof rc not accepted) is a RESULT, recorded; a COMPLETED run that fails a record
    # / price check is a defect = STOP (rc 3)
    solver_failed = [x for x in bad if not J.nof_accept(x["run"], None)[0]]
    check_failed = [x for x in bad if x not in solver_failed]
    res.update(n=len(rows), n_ok=sum(1 for x in res["runs"] if x["ok"]), n_solver_failed=len(solver_failed),
               n_check_failed=len(check_failed), ok=not check_failed,
               solver_failed=[(x["case"], x["arm"], x["N"], x.get("nof")) for x in solver_failed],
               check_failed=[(x["case"], x["arm"], x["N"], x.get("failed"), x.get("missing")) for x in check_failed])
    J.wjson(os.path.join(a.hl, "done", "price10.json"), res)
    J.say("price10 %s: %d runs priced, %d ok; solver did not complete %d %s; check failed %d %s" % (
        "OK" if res["ok"] else "STOP", len(rows), res["n_ok"], len(solver_failed), res["solver_failed"][:20],
        len(check_failed), res["check_failed"][:20]))
    return 0 if res["ok"] else 3


def all_steps(a):
    for name, fn in (("stage10", stage10), ("dry10", dry10), ("smoke10", smoke10)):
        dn = J.done(a.hl, name) or {}
        if dn.get("ok") and dn.get("tree_commit") == J.tree():
            J.say("%s: done at this tree (resumed)" % name)
            continue
        rc = fn(a)
        if rc:
            J.say("%s rc %s: STOP (no later step started)" % (name, rc))
            return rc
    rc_runs = runs10(a)
    J.say("runs10 rc %s: pricing every run (failed runs recorded)" % rc_runs)
    rc_price = price10(a)
    return max(rc_runs, rc_price)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("all", "stage10", "dry10", "smoke10", "runs10", "price10", "plan"):
        p = sp.add_parser(n)
        p.add_argument("--hl", required=(n != "plan"))
        p.add_argument("--run1", default=CS16)
        p.add_argument("--run7", default=J8.SCR + "/hermlocked3d/run_1")
        p.add_argument("--file", default=None)
    r = sp.add_parser("run")
    r.add_argument("--case", required=True, choices=tuple(CASES10))
    r.add_argument("--N", type=int, required=True)
    r.add_argument("--arm", required=True, choices=ARMS10)
    r.add_argument("--out-root", required=True)
    r.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        import hl_driver as D
        try:
            return run_cs(a)
        except D.Refused as ex:
            print("[hl_job10] REFUSED: %s" % ex, flush=True)
            return 2
    if a.cmd == "plan":
        import hl_driver as D
        rows = plan_rows10("<HL10>/runs10")
        print(D.write_plan(a.file or "plan_sweep10.csv", rows), len(rows))
        return 0
    os.makedirs(os.path.join(a.hl, "done"), exist_ok=True)
    return {"all": all_steps, "stage10": stage10, "dry10": dry10, "smoke10": smoke10, "runs10": runs10,
            "price10": price10}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
