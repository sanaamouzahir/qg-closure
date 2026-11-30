"""j4_sq.py -- S-quick (TO_LANE_015 section 3): plain priced runs of the locked twin, no recorder.  Exit rule ON on every
run.  No solver file is edited (rhem3 / hermlocked / eq_passes / hn_inloop are imported as they are).

  S-X1  LIN ONE at gate 0.3 and at gate 0.2 on the six rungs of J2-fast             (hn_inloop's own child)
  S-X4  on TGVk0p2_64 N 156, 165, 175; KHr_64 N 215, 226, 246; TGVk0p252_64 N 156; KHk0p0336_64 N 203, 215:
          LIN ALT gate 0.4   as ALT of the ladder, threshold 0.4                   (hn_inloop's own child)
          HYB                LIN ONE gate 0.4, then Anderson depth 1 as the AA1 arm does it on every pass from the second
                             pass after the fire                                    (j4_hyb.py's loop)
          GRACE              DIAGNOSTIC ONLY: LIN ONE gate 0.4; 'rate above 1' and 'pass budget' not applied on the two
                             passes after the fire                                  (j4_hyb.py's loop)
HYB and GRACE run through hn_inloop.run_one with the arm LIN_ONE_g0.4 (its gate, fit, charge, recorder, pricing), the
only difference being the pass loop installed: eq_passes.install_corr is replaced IN THIS PROCESS by j4_hyb.install.
Report: table A of FROM_LANE_009 for these arms next to HERM, Anderson depth 1 and LIN ONE gate 0.4 of the ladder
(read from the ladder's own priced records, never written), cost with and without the fire price, the steps each arm
redoes.  Smoke (three steps; exit 5 on failure): every run class runs and is priced; j4_hyb's loop with both additions
off == hn_inloop's LIN ONE gate 0.4 bit for bit.
    python j4_sq.py run --sx4 HYB|GRACE|PLAIN --case C --N n --arm LIN_ONE_g0.4 --out-root O --lin W.npz [--max-steps k]
    python j4_sq.py all --night NIGHT [--sub sq] [--j2 j2r2] [--smoke-only]"""
import argparse
import os
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_sx as SX  # noqa: E402  (numpy + hn_inloop; no jax)

HI, J, J8 = SX.HI, SX.J, SX.J8
G4 = "LIN_ONE_g0.4"
SX1 = [(arm, c, N) for arm in ("LIN_ONE_g0.3", "LIN_ONE_g0.2") for c, N in SX.rungs()]
SX4_RUNGS = [("TGVk0p2_64", 156), ("TGVk0p2_64", 165), ("TGVk0p2_64", 175), ("KHr_64", 215), ("KHr_64", 226),
             ("KHr_64", 246), ("TGVk0p252_64", 156), ("KHk0p0336_64", 203), ("KHk0p0336_64", 215)]
SX4_ARMS = ("LIN_ALT_g0.4", "HYB", "GRACE")
TAG = dict(HYB="HYB_g0p4", GRACE="GRACE_g0p4", PLAIN="LIN_ONE_g0p4_hybloop")
REF_ARMS = ("HERM", "AA1", G4)


def say(m):
    print("[j4_sq %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


# ================================================================================================ one run (child)
def run_child(a):
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    import eq_passes as EP
    import j4_hyb as HY
    if a.arm != G4:
        raise SystemExit("j4_sq run: the S-X4 loops run with the arm %s" % G4)
    built = []
    if a.sx4 == "HYB":
        EP.declare_aa(K)                                 # the Anderson options are declared overrides, as for AA1

    def install_corr(s, corr):                           # this process only: hn_inloop.run_one calls EP.install_corr
        HY.install(s, corr, a.sx4)
        built.append(s)
        return s
    EP.install_corr = install_corr
    rc = HI.run_one(a)
    d = D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    cnt = {}
    for s in built:
        for k, v in (getattr(s, "hyb_cnt", None) or {}).items():
            cnt[k] = cnt.get(k, 0) + int(v)
    J.wjson(os.path.join(d, "sx4_variant.json"), dict(arm=a.sx4, loop="j4_hyb.make_passes", settings=HY.ARMS[a.sx4],
                                                      base_arm=a.arm, schemes=len(built), hyb_cnt=cnt, rc=rc))
    return rc


# ================================================================================================ driver
def cmd_of(a, H, case, N, arm, max_steps=None):
    """arm: an hn_inloop arm (its own child) or HYB / GRACE / PLAIN (this file's child)"""
    own = arm in TAG
    base = SX.base_of(H, TAG[arm] if own else HI.tag_of(arm, "on"), bool(max_steps))
    cmd, env = HI.child_cmd(a, case, N, G4 if own else arm, "on", HI.attempt_root(base), max_steps)
    if own:
        cmd[2] = os.path.join(CODE, "j4_sq.py")
        cmd += ["--sx4", arm]
    return cmd, env, base


def plan(a, H):
    out = []
    for arm, c, N in SX1 + [(arm, c, N) for arm in SX4_ARMS for c, N in SX4_RUNGS]:
        cmd, env, base = cmd_of(a, H, c, N, arm)
        out.append(("%s_%s_N%04d" % (TAG.get(arm) or HI.tag_of(arm, "on"), c, N), arm, c, N, cmd, env, base))
    return out


def smoke(a, H):
    mark = os.path.join(H, "done", "smoke.json")
    if (J.rjson(mark, {}) or {}).get("ok"):
        return J.rjson(mark)
    import hl_driver as D
    c0, N0, ms = "TGVk0p2_64", 156, J.SMOKE_STEPS
    todo = [("HERM", c0, N0), (G4, c0, N0), ("PLAIN", c0, N0), ("HYB", c0, N0), ("GRACE", c0, N0), ("LIN_ALT_g0.4", c0, N0),
            ("LIN_ONE_g0.3", c0, N0), ("HYB", "KHk0p0336_64", 215)]
    procs = []
    for arm, case, N in todo:
        cmd, env, _ = cmd_of(a, H, case, N, arm, ms)
        lg = open(os.path.join(H, "log", "smoke_%s_%s.log" % (arm.replace(".", "p"), case)), "a")
        procs.append((arm, case, N, cmd, subprocess.Popen(cmd, env=env, cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT), lg))
    res, ok, peaks, dirs = dict(tree_commit=J.tree(), runs=[]), True, [], {}
    for arm, case, N, cmd, pr, lg in procs:
        rc = pr.wait()
        lg.close()
        d = D.run_folder(cmd[cmd.index("--out-root") + 1], HI.ARM, case, N) + "_smoke"
        dirs[(arm, case)] = d
        try:
            r, _ = J8.checks_of(None, case, HI.ARM, N, d, rc, True)
        except Exception as ex:                          # noqa: BLE001
            r = dict(ok=False, failed=["checks raised %s: %s" % (type(ex).__name__, ex)], C=None, peak_bytes=None)
        v = J.rjson(os.path.join(d, "hn_variant.json"), {}) or {}
        g = bool(J.nof_accept(d, rc)[0] and r.get("C") is not None and not r.get("missing") and v.get("exit_installed")
                 and not v.get("rec_errors"))
        x4 = J.rjson(os.path.join(d, "sx4_variant.json"))
        if arm in TAG:
            g = g and bool(x4) and x4.get("schemes", 0) >= 1
        res["runs"].append(dict(arm=arm, case=case, N=N, rc=rc, C=r.get("C"), ok=g, failed=r.get("failed"),
                                missing=r.get("missing"), peak_bytes=r.get("peak_bytes"), lin_cnt=v.get("lin_cnt"),
                                eq_cnt=v.get("eq_cnt"), sx4=x4, dir=d))
        ok = ok and g
        peaks.append(r.get("peak_bytes") or 0)
    idn = SX.identity(dirs[(G4, c0)], dirs[("PLAIN", c0)], short=True)
    res.update(identity_hybloop_plain_vs_LIN_ONE_g0p4=idn, ok=ok and bool(idn.get("ok")), peak_bytes=max(peaks) if peaks else None)
    J.wjson(mark if res["ok"] else os.path.join(H, "done", "smoke_FAILED.json"), res)
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), res)
    say("smoke: %s (j4_hyb loop with both additions off == LIN ONE 0.4: %s)" % ("OK" if res["ok"] else "STOP", idn.get("ok")))
    return res


def runs(a, H, sm):
    import cs
    import cs9
    mf, nproc = J.caps(sm.get("peak_bytes"), cs9.card_mib())
    nproc = min(nproc, 9, int(a.cpus))
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    say("caps: mf %.3f, %d processes" % (mf, nproc))
    tasks = []
    for i, (tid, arm, c, N, cmd, env, base) in enumerate(plan(a, H)):
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        tasks.append(cs.Task(tid, cmd, env, "solver", (), 1e6 - i, done=lambda base=base, c=c, N=N: SX.run_ok(base, c, N)))
    return cs.run_dag(H, tasks, nproc, "S-quick, %d runs" % len(tasks))


def tables(a, H):
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    rows, bad = [], []
    for c, N in SX4_RUNGS:
        ref = {arm: SX.ref_row(a, H, arm, c, N) for arm in REF_ARMS}
        rows += [ref[arm] for arm in REF_ARMS]
        arms = [x for x in ("LIN_ONE_g0.3", "LIN_ONE_g0.2") if (x, c, N) in SX1] + list(SX4_ARMS)
        for arm in arms:
            base = SX.base_of(H, TAG.get(arm) or HI.tag_of(arm, "on"))
            d = HI.run_dir(base, c, N)
            row = SX.price_row(H, G4 if arm in TAG else arm, c, N, d, "S-X4" if (arm in SX4_ARMS) else "S-X1")
            row["arm"] = arm                             # the label of THIS job's arm (HYB / GRACE ran as LIN_ONE_g0.4)
            x4 = J.rjson(os.path.join(d, "sx4_variant.json"), {}) if d else {}
            row.update({"hyb_" + k: v for k, v in ((x4 or {}).get("hyb_cnt") or {}).items()})
            if arm == "GRACE":
                row["note"] = "DIAGNOSTIC ONLY: not a candidate rule"
            SX.ratios(row, ref["HERM"])
            rows.append(row)
            if not row.get("ok"):
                bad.append("%s %s N %s" % (arm, c, N))
    HI._wcsv(os.path.join(rep, "sq_table_A.csv"), rows)
    J.wjson(os.path.join(rep, "sq_status.json"), dict(
        failed=bad, columns=dict(C="cost with the fire at its measured price", C_ops="cost with the fire at its arithmetic "
                                 "price (the job's ledger)", C_without_fire="cost without the fire's price",
                                 steps_fell_back="steps the arm redoes in pieces", ppafs="passes per accepted full step",
                                 pps_with_start="all passes / steps (start passes included)"),
        reference="HERM, AA1, LIN_ONE_g0.4 rows: the ladder's own priced records (label 'ladder'), read only"))
    say("table: %d rows; failed %s" % (len(rows), bad))
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "all", "tables"))
    ap.add_argument("--night")
    ap.add_argument("--sub", default="sq")
    ap.add_argument("--j2", default="j2r2")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--sx4", choices=sorted(TAG))
    ap.add_argument("--case")
    ap.add_argument("--N", type=int)
    ap.add_argument("--arm")
    ap.add_argument("--exit", default="on", choices=("on",))
    ap.add_argument("--out-root")
    ap.add_argument("--lin")
    ap.add_argument("--lin-key", default="a")
    ap.add_argument("--max-steps", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run_child(a)
    os.environ["HN_SUB"] = a.sub
    a.only = None
    H = os.path.join(a.night, a.sub)
    for s in ("log", "done", "report", "smoke", "smoke/results"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    if a.cmd == "tables":
        return 5 if tables(a, H) else 0
    if not os.path.exists(os.path.join(a.night, "lin", "DONE")):
        say("REFUSED: LIN (lin/DONE) missing")
        return 2
    sm = smoke(a, H)
    if not sm.get("ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    if a.smoke_only:
        say("SMOKE ONLY: done; results in %s" % os.path.join(H, "smoke", "results"))
        return 0
    SX.lin_timing(a, H)
    rc = runs(a, H, sm)
    bad = tables(a, H)
    if rc == 0 and not bad:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    return rc if rc else (5 if bad else 0)


if __name__ == "__main__":
    sys.exit(main())
