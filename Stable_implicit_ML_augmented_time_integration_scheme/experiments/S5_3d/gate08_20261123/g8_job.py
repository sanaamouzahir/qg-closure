"""g8_job.py -- ONE GPU job of the 23 Nov gate replay: the CURRENT net (round-5 in-loop champion, no training) on SELECT
(Taylor-Green kappa0 0.2, TGVk0p2_64) on the dense ladder, on the locked twin (lock6), with the lower gate limit of the
pass net moved.  Same machinery as the 22 Nov equal-error job (eq_job.py): the sweep's OWN entry (hermlocked/hl_job10.run_cs,
unchanged), g8_gate's variant installed on the scheme BEFORE the lock (so the lock and its exit rule wrap it exactly as
they wrap the delivered HERMES), every run priced by the case's own V2 table and measured net price (hl_job8.checks_of,
unchanged: the sweep10 pricer).  The scheme is not re-implemented: g8_gate only sets the production option pass_gate
around the production net decision (rhem3 _v3_net).

Runs (RUNGS x ARMS; plan()):
  herm       herm_lock6,   variant herm         locked HERM again at every rung (the matched steps of P_acc; identity)
  control    hermes_lock6, variant gate:0.2     (iii) the delivered gate through the wrapper: must reproduce the
                                                delivered HERMES rows
  gate08     hermes_lock6, variant gate:0.8     (i)  net only when min(1, q_gate) > 0.8
  gate08off  hermes_lock6, variant gateoff:0.8  (ii) (i) + net off for the rest of the step after one harmful pass

Steps (done markers in HL/done; resumable on requeue):
  stage   hl_job10.stage10 unchanged; STOP on any failure
  smoke   3-step runs: HERM, HERMES without the wrapper and control (N 184: the control MUST be bit-identical to the
          HERMES arm without the wrapper: hl_job.identity_compare), gate08 and gate08off (N 147, where the 0.8 gate
          opens); each: nof accepted, every ledger key priced, cost finite, measured peak; the gate variants: installed
          and wrapped by the exit rule.  Any failure STOPS the job (exit 5).  Caps from the measured peak (hl_job.caps:
          1.8 x peak per process, sum <= 0.9 card, <= 9 processes)
  runs    the plan packed by cs.run_dag (cs9 card check), longest first
  price   every run: hl_job8.checks_of -> report/g8_runs.csv (+ the gate counters, P_acc on the steps both arms accept
          on the first full attempt against this job's own HERM run at the same rung: v2_pacc.pacc, unchanged)
    python -B g8_job.py all --hl HL [--run1 RUN1 --run7 RUN7]
    python -B g8_job.py run --case C --N n --arm A --variant V --out-root O [--max-steps k]
    python -B g8_job.py plan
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
while SI in sys.path:                                        # integrators.* from THIS (stamped) tree, first on the path
    sys.path.remove(SI)                                      # (job 30085633; machine check test_tree_root_first.py)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "v2_trainer_20261122"), os.path.join(S5, "eqerr_20261122"), HLD, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import hl_job as J  # noqa: E402
import hl_job8 as J8  # noqa: E402
import hl_job10 as J10  # noqa: E402
import g8_gate as G  # noqa: E402
import eq_job as EJ  # noqa: E402  (smoke_errT_absent: the step-limited identity rule, gate fix I4)

CASE = "TGVk0p2_64"                                   # SELECT (v2 rulings R5)
# the dense HERM ladder of the 22 Nov job from the first rung where plain HERM accepts full steps (116) to 520; above
# 520 the delivered gate never opens (HERM's rates are below 0.2 there): HERMES is HERM bit for bit
RUNGS = (116, 130, 147, 184, 220, 260, 290, 310, 340, 368, 420, 460, 520)
ARMS = (("herm", "herm_lock6", "herm"), ("control", "hermes_lock6", "gate:0.2"),
        ("gate08", "hermes_lock6", "gate:0.8"), ("gate08off", "hermes_lock6", "gateoff:0.8"))
SMOKE = (("herm_lock6", "herm", 184), ("hermes_lock6", "herm", 184), ("hermes_lock6", "gate:0.2", 184),
         ("hermes_lock6", "gate:0.8", 147), ("hermes_lock6", "gateoff:0.8", 147))
BN_CONFIG = os.path.join(S5, "nn2_inloop1", "benign_v1", "bn_config_v2.json")


def plan():
    """(name, arm, variant, N) of every run"""
    return [(name, arm, v, N) for N in RUNGS for name, arm, v in ARMS]


def root_of(hl, sub, variant):
    return os.path.join(hl, sub, G.tag(variant))


def run_dir(hl, sub, arm, variant, N, smoke=False):
    import hl_driver as D
    return D.run_folder(root_of(hl, sub, variant), arm, CASE, N) + ("_smoke" if smoke else "")


# ------------------------------------------------------------------------------------------------ one run (child)
def wrap_lock_patch(variant, built):
    """this process only (as eq_job.wrap_lock_patch): hermlocked.patch_nof_core(K, ...) becomes 'install the gate
    variant, then the lock'; every built scheme is appended to `built`.  Returns the original patch_nof_core"""
    from integrators.scheme import hermlocked as HL
    hl0 = HL.patch_nof_core

    def patch_nof_core(K, flags=None, allow_net=False):
        G.patch_nof_core(K, variant)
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
    """hl_job10.run_cs unchanged, with g8_gate's variant installed under the lock"""
    built = []
    wrap_lock_patch(a.variant, built)
    rc = J10.run_cs(a)
    import hl_driver as D
    d = D.run_folder(a.out_root, a.arm, a.case, a.N) + ("_smoke" if a.max_steps else "")
    rec = dict(variant=a.variant, rc=rc, n_schemes=len(built))
    if built:
        s = built[-1]
        rec.update(G.finish(s), exit_installed=bool(getattr(s, "r4_exit_installed", 0)),
                   gate_installed=bool(getattr(s, "g8_installed", False)),
                   scheme_class=type(s).__name__, has_net=getattr(s, "pass_net", None) is not None)
    os.makedirs(d, exist_ok=True)
    J.wjson(os.path.join(d, "g8_variant.json"), rec)
    return rc


def child(hl, run1, arm, variant, N, sub, max_steps=None):
    import hl_driver as D
    cmd = [J.PY, "-B", os.path.join(CODE, "g8_job.py"), "run", "--case", CASE, "--N", str(N), "--arm", arm,
           "--variant", variant, "--out-root", root_of(hl, sub, variant)] + (
        ["--max-steps", str(max_steps)] if max_steps else [])
    tag = "%s_%s_%s_N%04d%s" % (CASE, arm, G.tag(variant), N, "_smoke" if max_steps else "")
    return cmd, J8.case_env8(hl, run1, CASE, D.who_of(arm), tag)


# ------------------------------------------------------------------------------------------------ steps
def stage(a):
    return J10.stage10(a)


def smoke_gate(variant, na, r, ev):
    """the smoke's pass rule for one run (pure): nof accepted, every key priced, cost priced, a measured peak; a gate
    variant must be installed on a net scheme and wrapped by the lock's exit rule"""
    ok = bool(na and not r.get("missing") and r.get("C") is not None and r.get("peak_bytes"))
    if G.parse(variant)[0] is not None:
        ok = ok and bool(ev.get("gate_installed") and ev.get("exit_installed") and ev.get("has_net"))
        ok = ok and (ev.get("pass_gate_live") == G.DELIVERED_GATE)       # restored after every call
    return ok


def control_identity(da, db):
    """hl_job.identity_compare of two STEP-LIMITED run folders under the equal-error lane's rule (eq_job.
    smoke_errT_absent, gate fix I4): a step-limited run reaches no T, so nof writes no err_T_* key; a key absent in
    BOTH rows counts as identical, anything else is unchanged.  Job 30226871 stopped here without it (passes /
    pieces / steps / ledger / errors all identical, err_T_* absent in both)"""
    return EJ.smoke_errT_absent(J.identity_compare(da, db), J.rjson(os.path.join(da, "row.json"), {}) or {},
                                J.rjson(os.path.join(db, "row.json"), {}) or {})


def smoke(a):
    J.need(a.hl, "stage10")
    res, ok, peaks = dict(tree_commit=J.tree(), runs=[]), True, []
    for arm, v, N in SMOKE:
        cmd, e = child(a.hl, a.run1, arm, v, N, "smoke", J.SMOKE_STEPS)
        e.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        J.say("smoke: %s" % " ".join(cmd))
        rc = subprocess.call(cmd, env=e, cwd=J.SI)
        d = run_dir(a.hl, "smoke", arm, v, N, True)
        try:
            r, _ = J8.checks_of(a.hl, CASE, arm, N, d, rc, True)
        except Exception as ex:                                     # noqa: BLE001  recorded = failed
            r = dict(ok=False, failed=["checks raised %s: %s" % (type(ex).__name__, ex)], missing=None, C=None,
                     peak_bytes=None, nof=None)
        na, why = J.nof_accept(d, rc)
        ev = J.rjson(os.path.join(d, "g8_variant.json"), {}) or {}
        gate = smoke_gate(v, na, r, ev)
        res["runs"].append(dict(arm=arm, variant=v, N=N, rc=rc, nof=why, C=r.get("C"), missing=r.get("missing"),
                                section10_failed=r.get("failed"), peak_bytes=r.get("peak_bytes"), g8=ev.get("g8_cnt"),
                                ok=gate))
        ok = ok and gate
        peaks.append(r.get("peak_bytes") or 0)
    # the wrapper at the delivered gate must leave no trace: control == the HERMES arm without the wrapper, bit for bit
    try:
        idr = control_identity(run_dir(a.hl, "smoke", "hermes_lock6", "herm", 184, True),
                               run_dir(a.hl, "smoke", "hermes_lock6", "gate:0.2", 184, True))
    except Exception as ex:                                         # noqa: BLE001
        idr = dict(ok=False, why="%s: %s" % (type(ex).__name__, ex))
    res["control_identity"] = idr
    ok = ok and bool(idr.get("ok"))
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None)
    J.wjson(os.path.join(a.hl, "done", "smoke_g8.json"), res)
    J.say("smoke %s: peak %s; control identity %s; %s" % ("OK" if ok else "STOP", res["peak_bytes"], idr.get("ok"),
                                                        [(x["arm"], x["variant"]) for x in res["runs"] if not x["ok"]]))
    return 0 if ok else 5


def runs(a):
    J.need(a.hl, "stage10", "smoke_g8")
    import cs
    import cs9  # noqa: F401
    card = cs9.card_mib()
    os.environ.setdefault("HL_NPROC_MAX", "9")
    mf, nproc = J.caps(J.done(a.hl, "smoke_g8").get("peak_bytes"), card)
    nproc = min(nproc, 9)
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    cs.say("caps from the smoke peak: mf %.3f x card %.0f MiB, %d processes" % (mf, card, nproc))
    tasks = []
    for name, arm, v, N in plan():
        d = run_dir(a.hl, "runs", arm, v, N)
        cmd, env = child(a.hl, a.run1, arm, v, N, "runs")
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        w = float(N) * (2.0 if arm == "hermes_lock6" else 1.0)
        tasks.append(cs.Task("g8_%s_N%04d" % (name, N), cmd, env, "solver", (), w,
                             done=lambda d=d: os.path.exists(os.path.join(d, "hl_records", "runs.csv")) and
                             J.nof_accept(d, None)[0]))
    return cs.run_dag(a.hl, tasks, nproc, "gate replay of the current net, %d runs" % len(tasks))


COLS = ("track", "name", "arm", "variant", "kind", "gate", "N", "ok", "nof", "C", "err_rel_l2", "err_scheme_norm", "dt",
        "counted_steps", "passes_total", "passes_accepted_full", "passes_rejected_attempts", "passes_pieces",
        "full_steps_accepted", "full_rejected_rate", "full_rejected_exit_rule", "steps_fell_back", "net_calls",
        "C_net", "C_rejected_attempts", "C_pieces", "max_passes_full_attempt", "q_k", "g8_calls_full",
        "g8_calls_piece", "g8_delivered_gate_open", "g8_closed_by_limit", "g8_closed_by_latch", "g8_judged",
        "g8_harmful", "g8_steps_latched", "g8_steps_seen", "cn_over_cp", "P_acc", "n_steps_both_accept",
        "net_calls_known", "P_acc_error", "herm_dir", "section10_failed", "missing", "run")


def cn_over_cp(row, herm):
    """c_n / c_p of one variant run (pure): c_n = this run's priced net cost per call (the case's measured net price as
    the pricer charged it), c_p = the HERM run's cost per pass at the same rung (t1_records.p_acc's rule).  No net
    call: 0.0 (nothing to charge).  Not computable: None"""
    try:
        cp = float(herm["C"]) / float(herm["passes_total"])
        n = float(row.get("net_calls") or 0.0)
        if n <= 0:
            return 0.0
        return (float(row["C_net"]) / n) / cp
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def price(a):
    cfg = json.load(open(BN_CONFIG))
    cc = cfg["classes_alt17"]                               # the census reading in use (as v2_eval.price)
    rows, herm = [], {}
    for name, arm, v, N in sorted(plan(), key=lambda p: (p[0] != "herm", p[3])):      # HERM first (P_acc needs it)
        d = run_dir(a.hl, "runs", arm, v, N)
        sm = J.rjson(os.path.join(d, "summary.json"), {}) or {}
        ev = J.rjson(os.path.join(d, "g8_variant.json"), {}) or {}
        k, g = G.parse(v)
        row = dict(track="G8", name=name, arm=arm, variant=v, kind=k or "herm", gate=g, N=N, run=d)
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
        for c, x in ((ev.get("g8_cnt") or {}).items()):
            row["g8_" + c] = x
        if name == "herm":
            herm[N] = row
        elif row["ok"] and herm.get(N, {}).get("ok"):
            x = cn_over_cp(row, herm[N])
            row.update(cn_over_cp=x, herm_dir=herm[N]["run"])
            if x is not None:
                try:
                    import v2_pacc as PA
                    row.update(PA.pacc(herm[N]["run"], d, x, cc))
                except Exception as ex:                             # noqa: BLE001  recorded
                    row["P_acc_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
        rows.append(row)
    rows.sort(key=lambda r: (r["N"], [n for n, _, _ in ARMS].index(r["name"])))
    os.makedirs(os.path.join(a.hl, "report"), exist_ok=True)
    with open(os.path.join(a.hl, "report", "g8_runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    n_ok = sum(1 for r in rows if r.get("ok"))
    J.wjson(os.path.join(a.hl, "done", "price_g8.json"), dict(tree_commit=J.tree(), n=len(rows), n_ok=n_ok,
                                                              not_ok=[(r["arm"], r["variant"], r["N"], r.get("nof"))
                                                                      for r in rows if not r.get("ok")]))
    J.say("price: %d runs, %d ok" % (len(rows), n_ok))
    return 0


def all_steps(a):
    for name, fn in (("stage10", stage), ("smoke_g8", smoke)):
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
        k, _ = G.parse(a.variant)
        if k is not None and D.who_of(a.arm) != "HERMES":
            print("[g8_job] REFUSED: gate variant %s needs the HERMES arm (got %s)" % (a.variant, a.arm), flush=True)
            return 2
        try:
            return run_one(a)
        except D.Refused as ex:
            print("[g8_job] REFUSED: %s" % ex, flush=True)
            return 2
    if a.cmd == "plan":
        P = plan()
        for p in P:
            print(*p)
        print(len(P), "runs")
        return 0
    os.makedirs(os.path.join(a.hl, "done"), exist_ok=True)
    return {"all": all_steps, "stage": stage, "smoke": smoke, "runs": runs, "price": price}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
