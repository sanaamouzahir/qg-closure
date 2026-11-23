"""v2_eval.py -- STAGES D (selection, rulings v2 4) and E (TEST, rulings v2 5) of the HERMES 3-D training v2: HERMES v2
runs on the LOCKED twin (lock6 through hl_job10.run_cs, unchanged; v2_passes installed under the lock as eq_job installs
its variants), priced by hl_job8.checks_of (the sweep10 pricer: the case's V2 table + the case's measured net price; the
net calls are 'nn[v2net]' ledger keys), packed by cs.run_dag (cs9 card check, caps from the smoke peak, <= 9 processes).
The equal-error SCORES are CPU tables (v2_scores.py) against the locked HERM runs of the sweep rerun.
    stage   hl_job10.stage10 unchanged (lock files == campaign7's; case tables, net price, reference)
    smoke   per phase: one 3-step HERMES v2 run on the phase's first case (nof accepted, every key priced, net calls
            > 0) + IDENTITY: the same run with the head gate closed (c_n / c_p = +inf: no net call) == HERM bit for bit
            (hl_job.identity_compare): ANY failure stops (exit 5); caps from the measured peak
    runs    D: every checkpoint (--nets, a file of net dirs) x the selection ladder of TGVk0p2_64 (config selection.ladder)
            E: the FROZEN net (FROZEN.json written by v2_scores.py select: refused without it -- TEST stays sealed until a
               net is frozen) x the TEST cases x (census ladder + eval rungs of the flow)
    price   every run -> <hl>/report/v2_runs_<phase>.csv (passes, net calls, rejects, C, both errors, v2 counters)
    run     ONE run (the child): --case --N --net --tag --out-root [--max-steps] [--cn]
c_n / c_p per case: --cn-json (v2_scores.py cn: the case's measured net price / the median price of one HERM pass of the
case's locked runs).  Exit: 0; 2 refused; 4 pool failed; 5 smoke failed."""
import argparse
import csv
import json
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
HLD = os.path.join(S5, "hermlocked")
while SI in sys.path:                                        # the stamped tree first (machine check test_tree_root_first)
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "nn2_inloop1", "cs16"), HLD, os.path.join(S5, "eqerr_20261122"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import hl_job as J  # noqa: E402
import hl_job8 as J8  # noqa: E402
import hl_job10 as J10  # noqa: E402

ARM = "herm_lock6"
HERM_ROOT = os.environ.get("V2_HERM_ROOT", "/orcd/scratch/orcd/010/sanaamz/hermlocked3d")   # the stored sweep10 lock runs                                          # the scheme build: plain lock6; v2_passes adds the net
SMOKE_STEPS = 3
COLS = ("phase", "tag", "net", "net_sha256", "case", "N", "ok", "nof", "C", "err_rel_l2", "err_scheme_norm", "dt",
        "counted_steps", "passes_total", "passes_accepted_full", "passes_rejected_attempts", "passes_pieces",
        "full_steps_accepted", "full_rejected_rate", "full_rejected_exit_rule", "steps_fell_back", "net_calls", "C_net",
        "C_rejected_attempts", "C_pieces", "max_passes_full_attempt", "v2_net_calls", "v2_gate_closed", "v2_phi_pre",
        "v2_g6_closed", "v2_head_declined", "cn_over_cp", "P_acc", "n_steps_both_accept", "net_calls_known", "herm_dir",
        "P_acc_error", "n_attempts", "attempt", "attempt_rule", "section10_failed", "missing", "run")


def cfg_of(path):
    return json.load(open(path, encoding="utf-8"))


def ladder(cfg, case):
    flow = "KH" if case.startswith("KH") else "TGV"
    return sorted(set(int(x) for x in cfg["ladders"][flow]) | set(int(x) for x in cfg["eval_extra_rungs"][flow]))


def plan(a, cfg):
    """[(tag, net_dir, case, N)]"""
    if a.phase == "D":
        nets = [x.strip() for x in open(a.nets) if x.strip() and not x.startswith("#")]
        return [(os.path.basename(n.rstrip("/")), n, cfg["selection"]["case"], int(N)) for n in nets
                for N in cfg["selection"]["ladder"]]
    fz = os.path.join(a.hl, "FROZEN.json")
    if not os.path.isfile(fz):
        raise SystemExit("REFUSED: stage E needs %s (TEST is sealed until a net is frozen)" % fz)
    f = json.load(open(fz))
    import v2_net as VN
    import hashlib
    got = hashlib.sha256(open(os.path.join(f["net"], "weights.pkl"), "rb").read()).hexdigest()
    if got != f["weights_sha256"]:
        raise SystemExit("REFUSED: frozen net sha %s != FROZEN.json %s" % (got[:16], f["weights_sha256"][:16]))
    VN.load(f["net"])
    return [("frozen", f["net"], c, N) for c in cfg["pass_criteria_test"]["cases"] for N in ladder(cfg, c)]


def run_dir(hl, sub, tag, case, N, smoke=False):
    """the run folder of (tag, case, N): attempts live in fresh folders <hl>/<sub>/<tag>/a<job>_<seg>_<ms> (v2_stageb.
    twin_root: a requeued task never meets an interrupted attempt's records, which hl_driver refuses to overwrite); the
    first attempt nof accepts, else the latest; the plain layout (no attempt folders) as before"""
    import glob
    import hl_driver as D
    base = os.path.join(hl, sub, tag)
    sfx = "_smoke" if smoke else ""
    tries = sorted(glob.glob(os.path.join(base, "a*")))
    if not tries:
        return D.run_folder(base, ARM, case, N) + sfx
    dirs = [D.run_folder(t, ARM, case, N) + sfx for t in tries]
    ok = [d for d in dirs if os.path.isdir(d) and J.nof_accept(d, None)[0]]
    return ok[0] if ok else dirs[-1]


def twin_root(base):
    import v2_stageb as SB
    return SB.twin_root(base)


def child(a, tag, net, case, N, sub, cn, max_steps=None):
    cmd = [J.PY, "-B", os.path.join(CODE, "v2_eval.py"), "run", "--config", a.config, "--case", case, "--N", str(N),
           "--net", net, "--tag", tag, "--out-root", twin_root(os.path.join(a.hl, sub, tag)), "--cn", repr(cn)] + (
        ["--max-steps", str(max_steps)] if max_steps else [])
    import hl_driver as D
    return cmd, J8.case_env8(a.hl, a.run1, case, D.who_of(ARM), "v2_%s_%s_N%04d" % (tag, case, N))


def run_one(a):
    import v2_net as VN
    import v2_passes as VP
    built = []
    net = VN.load(a.net)
    VP.wrap_lock_patch(dict(net=net, arm=a.arm, cn_over_cp=float(a.cn), head_gate=True), built)
    ns = argparse.Namespace(case=a.case, N=int(a.N), arm=ARM, out_root=a.out_root, max_steps=a.max_steps,
                            preset=None, flags=None)
    import hl_driver as D
    ns.preset = D.PRESET
    J10.CASES10.setdefault(a.case, dict(words="%s (v2 eval)" % a.case, rungs=()))
    rc = J10.run_cs(ns)
    d = D.run_folder(a.out_root, ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    rec = dict(net=a.net, net_weights_sha256=net.meta.get("weights_sha256"), rc=rc, cn_over_cp=float(a.cn),
               n_schemes=len(built))
    if built:
        s = built[-1]
        ec = getattr(s, "eq_cnt", None) or {}
        rec.update(v2_cnt=dict(getattr(s, "v2_cnt", None) or {}, gate_closed=ec.get("gate_closed"),
                               phi_pre=ec.get("phi_pre"), attempts=ec.get("attempts")),
                   v2_variant=getattr(s, "v2_variant", None),
                   exit_wraps_v2=bool(getattr(s, "r4_exit_installed", 0)))
    os.makedirs(d, exist_ok=True)
    J.wjson(os.path.join(d, "v2_variant.json"), rec)
    return rc


def cn_of(a, case):
    return float(json.load(open(a.cn_json))[case]["cn_over_cp"])


def smoke(a, cfg):
    J.need(a.hl, "stage10")
    P = plan(a, cfg)
    tag, net, case, _ = P[0]
    N = int(cfg["selection"]["ladder"][7]) if a.phase == "D" else ladder(cfg, case)[4]
    res, peaks, ok = dict(tree_commit=J.tree(), runs=[]), [], True
    for sub, cn in (("smoke", cn_of(a, case)), ("smoke_closed", float("inf"))):
        cmd, e = child(a, tag, net, case, N, sub, cn, SMOKE_STEPS)
        e.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        rc = subprocess.call(cmd, env=e, cwd=J.SI)
        d = run_dir(a.hl, sub, tag, case, N, True)
        try:
            r, _ = J8.checks_of(a.hl, case, ARM, N, d, rc, True)
        except Exception as ex:                                     # noqa: BLE001
            r = dict(ok=False, failed=["checks raised %s: %s" % (type(ex).__name__, ex)], C=None, peak_bytes=None)
        ev = J.rjson(os.path.join(d, "v2_variant.json"), {}) or {}
        calls = ((ev.get("v2_cnt") or {}).get("net_calls") or 0)
        g = bool(J.nof_accept(d, rc)[0] and not r.get("missing") and r.get("C") is not None and ev.get("exit_wraps_v2"))
        g = g and (calls > 0 if sub == "smoke" else calls == 0)
        res["runs"].append(dict(sub=sub, rc=rc, C=r.get("C"), net_calls=calls, missing=r.get("missing"), ok=g,
                                failed=r.get("failed"), peak_bytes=r.get("peak_bytes")))
        ok = ok and g
        peaks.append(r.get("peak_bytes") or 0)
    # identity: head-closed v2 == HERM (a plain HERM smoke of the same case / rung)
    cmdh = [J.PY, "-B", os.path.join(HLD, "hl_job10.py"), "run", "--case", case, "--N", str(N), "--arm", ARM,
            "--out-root", os.path.join(a.hl, "smoke_herm"), "--max-steps", str(SMOKE_STEPS)]
    import hl_driver as D
    eh = J8.case_env8(a.hl, a.run1, case, D.who_of(ARM), "v2_herm_%s_N%04d" % (case, N))
    eh.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    subprocess.call(cmdh, env=eh, cwd=J.SI)
    try:
        idr = J.identity_compare(D.run_folder(os.path.join(a.hl, "smoke_herm"), ARM, case, N) + "_smoke",
                                 run_dir(a.hl, "smoke_closed", tag, case, N, True))
    except Exception as ex:                                         # noqa: BLE001
        idr = dict(ok=False, why="%s: %s" % (type(ex).__name__, ex))
    res["identity_head_closed_vs_herm"] = idr
    ok = ok and bool(idr.get("ok"))
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None)
    J.wjson(os.path.join(a.hl, "done", "smoke_v2_%s.json" % a.phase), res)
    J.say("v2 smoke %s: %s" % (a.phase, "OK" if ok else "STOP %s" % res))
    return 0 if ok else 5


def runs(a, cfg):
    J.need(a.hl, "stage10", "smoke_v2_%s" % a.phase)
    import cs
    import cs9  # noqa: F401
    card = cs9.card_mib()
    mf, nproc = J.caps(J.done(a.hl, "smoke_v2_%s" % a.phase).get("peak_bytes"), card)
    nproc = min(nproc, 9)
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    tasks = []
    for tag, net, case, N in plan(a, cfg):
        d = run_dir(a.hl, "runs_" + a.phase, tag, case, N)
        cmd, env = child(a, tag, net, case, N, "runs_" + a.phase, cn_of(a, case))
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        tasks.append(cs.Task("v2%s_%s_%s_N%04d" % (a.phase, tag, case, N), cmd, env, "solver", (), 2.0 * N,
                             done=lambda d=d: os.path.exists(os.path.join(d, "hl_records", "runs.csv")) and
                             J.nof_accept(d, None)[0]))
    return cs.run_dag(a.hl, tasks, nproc, "v2 stage %s, %d runs" % (a.phase, len(tasks)))


def price(a, cfg):
    rows = []
    for tag, net, case, N in plan(a, cfg):
        d = run_dir(a.hl, "runs_" + a.phase, tag, case, N)
        sm = J.rjson(os.path.join(d, "summary.json"), {}) or {}
        ev = J.rjson(os.path.join(d, "v2_variant.json"), {}) or {}
        import glob
        tries = sorted(glob.glob(os.path.join(a.hl, "runs_" + a.phase, tag, "a*")))
        row = dict(phase=a.phase, tag=tag, net=net, net_sha256=ev.get("net_weights_sha256"), case=case, N=N, run=d,
                   cn_over_cp=ev.get("cn_over_cp"), n_attempts=len(tries),
                   attempt=next((os.path.basename(t) for t in tries if d.startswith(t + os.sep)), "plain layout"),
                   attempt_rule="first attempt nof accepts (name order = submission order), else the latest; "
                                "never chosen by result (main 23 Nov)")
        if not os.path.exists(os.path.join(d, "hl_records", "hl_rec.json")):
            row.update(ok=False, nof="no records (not started or not reached)")
            rows.append(row)
            continue
        try:
            r, rr = J8.checks_of(a.hl, case, ARM, N, d, sm.get("rc"), False)
        except Exception as ex:                                     # noqa: BLE001
            r, rr = dict(ok=False, nof="pricing raised %s: %s" % (type(ex).__name__, str(ex)[:200])), None
        row.update(ok=bool(J.nof_accept(d, None)[0] and rr is not None and rr.get("C") is not None), nof=r.get("nof"),
                   section10_failed=json.dumps(r.get("failed")), missing=json.dumps(r.get("missing")))
        for c in COLS:
            if rr and c in rr and c not in row:
                row[c] = rr[c]
        for k, v in ((ev.get("v2_cnt") or {}).items()):
            row["v2_" + k] = v
        hd = os.path.join(HERM_ROOT, "sweep10", "runs10", ARM, case, "N%04d" % int(N), "plain")
        if os.path.isdir(hd) and ev.get("cn_over_cp") is not None:
            try:
                import v2_pacc as PA
                row.update(PA.pacc(hd, d, float(ev["cn_over_cp"]), cfg["classes_alt17"]), herm_dir=hd)
            except Exception as ex:                             # noqa: BLE001  recorded
                row["P_acc_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
        rows.append(row)
    os.makedirs(os.path.join(a.hl, "report"), exist_ok=True)
    p = os.path.join(a.hl, "report", "v2_runs_%s.csv" % a.phase)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    J.say("price %s: %d runs, %d ok -> %s" % (a.phase, len(rows), sum(1 for r in rows if r.get("ok")), p))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stage", "smoke", "runs", "price", "all", "run", "dry"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--hl")
    ap.add_argument("--run1", default=J8.CS16)
    ap.add_argument("--run7", default=J8.SCR + "/hermlocked3d/run_1")
    ap.add_argument("--phase", choices=("D", "E"), default="D")
    ap.add_argument("--nets")
    ap.add_argument("--cn-json")
    ap.add_argument("--arm", default="A")
    ap.add_argument("--case")
    ap.add_argument("--N", type=int)
    ap.add_argument("--net")
    ap.add_argument("--tag")
    ap.add_argument("--out-root")
    ap.add_argument("--cn", default="inf")
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = cfg_of(a.config)
    if a.cmd == "run":
        return run_one(a)
    if a.cmd == "dry":
        for t in plan(a, cfg):
            print(*t)
        return 0
    if a.cmd == "stage":
        return J10.stage10(a)
    if a.cmd == "smoke":
        return smoke(a, cfg)
    if a.cmd == "runs":
        return runs(a, cfg)
    if a.cmd == "price":
        return price(a, cfg)
    for name, fn in (("stage10", lambda: J10.stage10(a)), ("smoke_v2_%s" % a.phase, lambda: smoke(a, cfg))):
        dn = J.done(a.hl, name) or {}
        if dn.get("ok") and dn.get("tree_commit") == J.tree():
            continue
        rc = fn()
        if rc:
            J.say("%s rc %s: STOP" % (name, rc))
            return rc
    rc = runs(a, cfg)
    return max(rc, price(a, cfg))


if __name__ == "__main__":
    sys.exit(main())
