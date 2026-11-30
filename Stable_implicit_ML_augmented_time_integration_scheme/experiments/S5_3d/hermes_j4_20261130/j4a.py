"""j4a.py -- J4a driver (TO_LANE_012 Part A: A2-A8, A10; FROM_LANE_011 item 11).  One job, one L40S, records only.
Every stage has its done marker: a requeued job resumes where it stopped.  Writes only under NIGHT/<sub> (default j4a)
and /dev/shm/<sub>_<job id>.  Reads in place: Test 2's run_2, NIGHT/j1/later, NIGHT/lin, NIGHT/j1b logs, arm A data_r0.

Order:
  M4      CUDA MPS, if the node offers it and a jax probe runs under it (recorded either way)
  smoke   F1 FIRST (the parts of one step, N2 alone and LIN+N2, each alone on the card) -> report/f1_shares.csv / .json;
          closed forms on 200 records; 20 steps + one validation of every training with the start identities;
          F2 (records in /dev/shm) and F3 (stored W x) with the F4 check (20 steps of B equal to 5 digits, else not
          used); M2 (peak memory per training, total steps per second with 1, 2, 4, 8, 12, 16 processes, 60 s each)
          and M3 (process count).  ANY failure: exit 4, the job stops.
  step 1  identity: fit b's recipe on the four old FIT cases gives 0.0632 / 0.0939 (H, band 0.6-1, first) to 3 digits,
          else exit 6
  step 2  TGVk0p8_64 records the prepared folders do not hold (size report first; above 20 GB exit 7), t2_prep 'case'
  step 3  every closed-form fit (LIN5 first of all: the trainings' W), then the RAM copy for this segment
  step 4  task P, card otherwise idle
  wait    for <sub>/done/f1_reported.ok (written by the lane after it reported F1; polled every 60 s); the closed-form
          scoring runs meanwhile on the CPUs
  train   the trainings in tier order, M3's process count at a time; tier 1 is scored and report/j4a_results.csv
          written as soon as tier 1 has ended; later tiers are added to the same csv
  end     done/DONE
Stop signal (USR1 600 s before the limit, sent by the job script): every training writes its checkpoint and exits; the
job script requeues.
    python j4a.py --night NIGHT --first RUN2 --data D --sel SEL --config CFG [--sub j4a]"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_drv as DR  # noqa: E402
import j4_model as M  # noqa: E402
import j4_tables as TB  # noqa: E402

PY = sys.executable
T2 = os.path.join(JC.S5, "test2_net_first_gate_20261125")
CASE8 = "TGVk0p8_64"
OLD_LOGS = (("T1", 0, "N2 alone, L_log, first gate-open"), ("T3", 0, "LIN+N2, first gate-open records"),
            ("T5", 0, "LIN+N2, first and later"), ("T5", 1, "LIN+N2, first and later"), ("T5", 2, "LIN+N2, first and later"))


def say(m):
    JC.say("j4a", m)


def sources(a, J):
    src = [a.first + "=first", a.later + "=later"]
    for d, it in ((os.path.join(J, "first8"), "first"), (os.path.join(J, "later8"), "later")):
        if os.path.exists(os.path.join(d, "prep", "%s.csv" % CASE8)):
            src.append("%s=%s" % (d, it))
    return src


def sargs(src):
    out = []
    for s in src:
        out += ["--src", s]
    return out


def stand_in_w(lin, cf):
    """smoke only: W/LIN5.npz in j4_cf's format from lin_fit's fit b, so that F1 can run first (no fit exists yet)"""
    z = np.load(os.path.join(lin, "lin_W.npz"))
    os.makedirs(os.path.join(cf, "W"), exist_ok=True)
    offs = [[-1 if ax is None else ax, o] for ax, o in JC.TG.offsets()]
    np.savez(os.path.join(cf, "W", "LIN5.npz"), W=z["W_b"][None], sigma=z["sigma"][None], offs=np.array(offs, np.int64),
             a_in="max", s_out="max")


def shm_dir(a):
    return os.path.join(a.shm_root, "%s_%s" % (a.sub, os.environ.get("SLURM_JOB_ID", "local")))


def ensure_shm(a, J, src, cf, want_wx, tag):
    """the RAM copy of this segment (rc 3 = does not fit: not used); + the stored W x of LIN5 from `cf`"""
    shm = shm_dir(a)
    rc = DR.run_log([PY, "-B", os.path.join(CODE, "j4_shm.py"), "build", "--shm", shm, "--report",
                     os.path.join(J, "report", "f2_size_%s.json" % tag), "--reserve-gb", str(a.reserve_gb), "--workers",
                     str(max(1, DR.ncpu() - 1))] + sargs(src) + (["--max-records", str(a.test_max)] if a.test_max else []),
                    os.path.join(J, "log", "shm_%s.log" % tag))
    if rc != 0:
        say("F2: the RAM copy was not built (rc %s%s)" % (rc, ": does not fit" if rc == 3 else ""))
        return None, False
    wx = False
    if want_wx:
        for f in ("wx_LIN5.npy", "wx_LIN5.npy.ok"):
            if os.path.exists(os.path.join(shm, f)) and not os.path.exists(os.path.join(shm, "wx_LIN5.%s" % tag)):
                os.remove(os.path.join(shm, f))                 # a W x of another fit (the smoke stand-in): rebuilt
        rc = DR.run_log([PY, "-B", os.path.join(CODE, "j4_shm.py"), "wx", "--shm", shm, "--cf", cf, "--key", "LIN5"]
                        + sargs(src), os.path.join(J, "log", "shm_%s.log" % tag))
        wx = rc == 0
        if wx:
            open(os.path.join(shm, "wx_LIN5.%s" % tag), "w").write(cf + "\n")
    return shm, wx


def smoke(a, J):
    mark = os.path.join(J, "done", "smoke.json")
    sm = JC.rjson(mark)
    if sm and sm.get("ok"):
        return sm
    t0 = time.time()
    src = sources(a, J)
    cf1 = os.path.join(J, "smoke", "cf_f1")
    stand_in_w(a.lin, cf1)
    f1 = JC.rjson(os.path.join(J, "report", "f1_shares.json")) or DR.f1(J, "j4a", src, cf1)
    if not f1:
        return dict(ok=False, why="F1 failed")
    cf = os.path.join(J, "smoke", "cf")
    nw = str(max(1, DR.ncpu() - 1))
    for cmd in ("fit", "score"):
        rc = DR.run_log([PY, "-B", os.path.join(CODE, "j4_cf.py"), cmd, "--out", cf, "--workers", nw, "--max-records",
                         str(a.smoke_records)] + sargs(src) + (["--data", a.data] if cmd == "fit" else []),
                        os.path.join(J, "log", "smoke_cf.log"))
        if rc != 0:
            return dict(ok=False, why="closed forms on %d records: %s rc %s" % (a.smoke_records, cmd, rc))
    names = [n for n in M.of_job("j4a") if not a.test_names or n in a.test_names.split(",")]
    ok, peaks, bad = DR.smoke_trainings(J, "j4a", names, src, cf)
    if not ok:
        return dict(ok=False, why="smoke trainings", problems=bad)
    shm, wx = ensure_shm(a, J, src, cf, True, "smoke")
    f4 = DR.f4(J, "j4a", src, cf, shm) if shm else dict(f2=False, f3=False, why="the RAM copy does not fit (size report)")
    if shm and not wx:
        f4["f3"] = False
    use = shm if f4["f2"] else None
    m2 = DR.m2(J, "j4a", src, cf, use, [] if f4["f3"] else ["--no-wx"], peaks, bench_s=a.bench_s)
    if not any(r.get("ok") for r in m2["rows"]):
        return dict(ok=False, why="M2: no process count ran", m2=m2)
    sm = dict(ok=not DR.STOP["flag"], f1=f1, f2_needed_by_rule=DR.f2_needed(f1), f2=f4["f2"], f3=f4["f3"], f4=f4, m2=m2,
              nproc=m2["processes"], peaks=peaks, wall_s=time.time() - t0, n_trainings=len(names),
              f2_note="the RAM copy is built whenever it fits: the stored W x (F3) lives in it; f2_needed_by_rule says "
                      "whether reading + moving was above 30 % of the step")
    if sm["ok"]:
        JC.wjson(mark, sm)
        JC.wjson(os.path.join(J, "report", "m2_m3.json"), dict(m2, f2=sm["f2"], f3=sm["f3"], f4=f4,
                                                               f2_needed_by_rule=sm["f2_needed_by_rule"]))
    return sm


def smoke_results(J, sm, ident, rc_ident):
    """smoke-only mode: F1 shares, M2 table, peak memory, F4 verdict, identity verdict in ONE folder"""
    out = os.path.join(J, "smoke", "results")
    os.makedirs(out, exist_ok=True)
    for f in ("f1_shares.csv", "f1_shares.json", "m2_m3.json"):
        if os.path.exists(os.path.join(J, "report", f)):
            shutil.copy2(os.path.join(J, "report", f), os.path.join(out, f))
    JC.write_csv(os.path.join(out, "m2_table.csv"), sm["m2"]["rows"],
                 ["processes", "ok", "total_steps_per_s", "per_process_steps_per_s", "peak_bytes_per_process",
                  "card_used_bytes", "card_util_pct", "skipped"])
    JC.write_csv(os.path.join(out, "peak_memory.csv"), [dict(training=k, peak_device_bytes=v, peak_gb=v / 1e9)
                                                        for k, v in sorted(sm["peaks"].items())])
    JC.wjson(os.path.join(out, "SMOKE_SUMMARY.json"), dict(
        smoke_ok=sm["ok"], smoke_wall_s=sm["wall_s"], processes_chosen=sm["nproc"], card_bytes=sm["m2"]["card_bytes"],
        peak_bytes_max=sm["m2"]["peak_bytes_max"], f2_needed_by_rule=sm["f2_needed_by_rule"], f2_used=sm["f2"],
        f3_used=sm["f3"], f4=sm["f4"], identity_rc=rc_ident, identity=ident,
        m4=[JC.rjson(os.path.join(J, "done", f)) for f in sorted(os.listdir(os.path.join(J, "done"))) if f.startswith("m4_")],
        n_trainings_smoked=sm.get("n_trainings"), note="smoke-only run: no training was started"))


def prep8(a, J):
    """step 2: the TGVk0p8_64 records missing from the prepared folders, in NEW folders of this job"""
    import j4_data as JD
    have = JD.have(JD.parse_sources([a.first + "=first", a.later + "=later"]))
    other = 0.0
    for which, run, base in (("first", os.path.join(J, "first8"), a.first), ("later", os.path.join(J, "later8"), a.later)):
        if (CASE8, which) in have:
            say("step 2: %s holds the %s records of %s: read in place" % (base, which, CASE8))
            continue
        if os.path.exists(os.path.join(run, "prep", "%s.csv" % CASE8)):
            continue
        if a.test_no_prep:
            raise SystemExit("j4a: --test-no-prep but %s is not prepared" % run)
        rc = DR.run_log([PY, "-B", os.path.join(CODE, "j4_prep8.py"), "--data", a.data, "--sel", a.sel, "--run", run, "--case",
                         CASE8, "--which", which, "--max-gb", "20", "--other-bytes", str(other)],
                        os.path.join(J, "log", "prep8_%s.log" % which))
        rep = JC.rjson(os.path.join(run, "size_report.json"), {}) or {}
        say("step 2 size report (%s): %s" % (which, {k: rep.get(k) for k in ("records", "gb", "total_gb", "ok")}))
        if rc != 0:
            say("step 2: plan of the %s records FAILED rc %s: STOP" % (which, rc))
            return 7
        other += float(rep.get("bytes") or 0.0)
        rc = DR.run_log([PY, "-B", os.path.join(T2, "t2_prep.py"), "case", "--config", a.config, "--data", a.data, "--run",
                         run, "--case", CASE8], os.path.join(J, "log", "prep8_%s.log" % which))
        if rc != 0 or not os.path.exists(os.path.join(run, "prep", "%s.csv" % CASE8)):
            say("step 2: t2_prep case (%s) FAILED rc %s: STOP" % (which, rc))
            return 7
    return 0


def report(a, J, status, final=False):
    """report/j4a_results.csv (A10 columns) from whatever is scored so far; + the LIN5 / four-case table of step 3"""
    P = TB.prices(os.path.join(J, "taskp", "taskp.csv"))
    cf = os.path.join(J, "cf")
    rows = TB.rows_cf(cf, P, "closed-form scoring not finished" if not final else "not scored")
    rows += TB.train_rows(M.of_job("j4a"), os.path.join(J, "score"), P, status=status)
    for tr, s, what in OLD_LOGS:
        rows += TB.rows_log("%s_s%d" % (tr, s), os.path.join(a.night, "j1b", "train", "%s_s%d" % (tr, s), "train_log.csv"),
                            4000, block="A" if tr != "T1" else "L", label="%s seed %d (%s), J1' log at step 4,000" % (tr, s, what))
    n = TB.write(os.path.join(J, "report", "j4a_results.csv"), rows)
    l5 = [r for r in rows if r.get("task") in ("LIN5", "LIN4b")]
    if l5:
        JC.write_csv(os.path.join(J, "report", "lin5_vs_lin4.csv"), l5, JC.RESULT_COLS)
    say("report: %d rows -> report/j4a_results.csv" % n)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--night", required=True)
    p.add_argument("--first", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--sel", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--later")
    p.add_argument("--lin")
    p.add_argument("--sub", default="j4a")
    p.add_argument("--shm-root", default="/dev/shm")
    p.add_argument("--reserve-gb", type=float, default=56.0)
    p.add_argument("--smoke-records", type=int, default=200)
    p.add_argument("--bench-s", type=float, default=DR.BENCH_S)
    p.add_argument("--smoke-only", action="store_true")
    # test switches (laptop only; the job script passes none; a run with any of them is marked TEST in done/)
    p.add_argument("--test-steps", type=int, default=0)
    p.add_argument("--test-max", type=int, default=0)
    p.add_argument("--test-no-prep", action="store_true")
    p.add_argument("--test-no-identity", action="store_true")
    p.add_argument("--test-no-wait", action="store_true")
    p.add_argument("--test-names")
    a = p.parse_args(argv)
    a.later = a.later or os.path.join(a.night, "j1", "later")
    a.lin = a.lin or os.path.join(a.night, "lin")
    J = os.path.join(a.night, a.sub)
    for d in ("log", "done", "report", "train", "smoke"):
        os.makedirs(os.path.join(J, d), exist_ok=True)
    test = bool(a.test_steps or a.test_max or a.test_no_prep or a.test_no_identity or a.test_no_wait or a.test_names)
    if test:
        JC.wjson(os.path.join(J, "done", "TEST_RUN.json"), vars(a))
    if os.path.exists(os.path.join(J, "done", "DONE")):
        say("done already")
        return 0
    DR.install_signals()
    DR.mps_start(J, "j4a")
    try:
        return run(a, J, test)
    finally:
        DR.mps_stop()


def run(a, J, test):
    sm = smoke(a, J)
    if not sm.get("ok"):
        if DR.STOP["flag"]:
            return 0
        JC.wjson(os.path.join(J, "done", "smoke_FAILED.json"), sm)
        say("SMOKE FAILED: STOP (%s)" % {k: sm.get(k) for k in ("why", "problems")})
        return 4
    say("smoke OK in %.0f s: %d processes; F2 %s, F3 %s" % (sm["wall_s"], sm["nproc"], sm["f2"], sm["f3"]))
    nw = max(1, DR.ncpu() - 1)
    if a.smoke_only:                                     # TO_LANE_013 section 2: the smoke stage + the identity of step 1,
        rc = 0                                           # results in <sub>/smoke/results, no training, exit
        idj = os.path.join(J, "cf_identity")
        if not a.test_no_identity:
            rc = DR.run_log([PY, "-B", os.path.join(CODE, "j4_cf.py"), "identity", "--out", idj, "--data", a.data, "--lin",
                             a.lin, "--workers", str(nw), "--src", a.first + "=first", "--src", a.later + "=later"],
                            os.path.join(J, "log", "identity.log"))
        smoke_results(J, sm, JC.rjson(os.path.join(idj, "identity.json")), rc)
        say("SMOKE ONLY: done (identity rc %s); results in %s" % (rc, os.path.join(J, "smoke", "results")))
        return 6 if rc else 0
    # ---- step 1: identity
    idj = os.path.join(J, "cf_identity")
    if not (JC.rjson(os.path.join(idj, "identity.json"), {}) or {}).get("ok") and not a.test_no_identity:
        rc = DR.run_log([PY, "-B", os.path.join(CODE, "j4_cf.py"), "identity", "--out", idj, "--data", a.data, "--lin", a.lin,
                         "--workers", str(nw), "--src", a.first + "=first", "--src", a.later + "=later"],
                        os.path.join(J, "log", "identity.log"))
        if DR.STOP["flag"]:
            return 0
        if rc != 0:
            say("STEP 1 IDENTITY FAILED rc %s (%s): STOP" % (rc, os.path.join(idj, "identity.json")))
            return 6
    say("step 1 identity OK")
    # ---- step 2: TGVk0p8_64 records
    rc = prep8(a, J)
    if rc:
        return rc
    src = sources(a, J)
    import j4_data as JD
    hv = JD.have(JD.parse_sources(src))
    miss = [(c, it) for c in JC.FIT5 + JC.HSET for it in ("first", "later") if (c, it) not in hv]
    if miss:
        say("records missing after step 2: %s: STOP" % miss)
        return 7
    # ---- step 3: closed-form fits (LIN5 and every other W)
    cf = os.path.join(J, "cf")
    if not os.path.exists(os.path.join(cf, "FIT_DONE")):
        rc = DR.run_log([PY, "-B", os.path.join(CODE, "j4_cf.py"), "fit", "--out", cf, "--data", a.data, "--workers", str(nw)]
                        + sargs(src) + (["--max-records", str(a.test_max)] if a.test_max else []),
                        os.path.join(J, "log", "cf_fit.log"))
        if DR.STOP["flag"]:
            return 0
        if rc != 0:
            say("STEP 3 closed-form fits FAILED rc %s: STOP (the trainings need LIN5)" % rc)
            return 8
    say("step 3: fits written (%s)" % os.path.join(cf, "W"))
    shm, wx = (ensure_shm(a, J, src, cf, sm["f3"], "main") if sm["f2"] else (None, False))
    # ---- step 4: task P, card otherwise idle
    tp = os.path.join(J, "taskp")
    if not os.path.exists(os.path.join(tp, "taskp_price.json")):
        rc = DR.run_log([PY, "-B", os.path.join(CODE, "j4_taskp.py"), "time", "--out", tp] + (
            ["--n", "8", "--reps", "3"] if test else []), os.path.join(J, "log", "taskp.log"))
        rc2 = DR.run_log([PY, "-B", os.path.join(CODE, "j4_taskp.py"), "price", "--out", tp],
                         os.path.join(J, "log", "taskp.log")) if rc == 0 else None
        say("step 4 task P: timing rc %s, price rc %s%s" % (rc, rc2, "" if rc == 0 and rc2 == 0 else
                                                           " (named in the report; the job goes on)"))
    # ---- closed-form scoring on the CPUs (runs while the job waits and trains)
    cfp = None
    if not os.path.exists(os.path.join(cf, "SCORE_DONE")):
        cfp = DR.spawn([PY, "-B", os.path.join(CODE, "j4_cf.py"), "score", "--out", cf, "--workers",
                        str(max(2, DR.ncpu() - sm["nproc"] - 1))] + sargs(src) + (
                            ["--max-records", str(a.test_max)] if a.test_max else []), os.path.join(J, "log", "cf_score.log"))
    # ---- wait for the lane's F1 report
    mk = os.path.join(J, "done", "f1_reported.ok")
    while not os.path.exists(mk) and not a.test_no_wait and not DR.STOP["flag"]:
        say("waiting for %s (the lane writes it after reporting F1)" % mk)
        for _ in range(12):
            if DR.STOP["flag"] or os.path.exists(mk):
                break
            time.sleep(5)
    state = dict(scores=[], status={}, cf_seen=False, seen=set())

    def stop_cf():
        if cfp is not None and cfp[0].poll() is None:
            cfp[0].terminate()
    if DR.STOP["flag"]:
        stop_cf()
        return 0
    # ---- trainings, tier order
    tr = os.path.join(J, "train")
    names = M.of_job("j4a", 1) + M.of_job("j4a", 2) + M.of_job("j4a", 3)
    if a.test_names:
        names = [n for n in names if n in a.test_names.split(",")]
    tiers = {n: M.TRAININGS[n]["tier"] for n in names}
    extra = ([] if wx else ["--no-wx"]) + (["--steps", str(a.test_steps), "--val-every", str(max(1, a.test_steps // 2))]
                                           if a.test_steps else [])
    done_fn = lambda n: os.path.exists(os.path.join(tr, n, "DONE.json"))                 # noqa: E731

    def score_cmd(ns):
        cmd = [PY, "-B", os.path.join(CODE, "j4_score.py"), "--out", os.path.join(J, "score")] + sargs(src)
        for n in ns:
            cmd += ["--net", "%s=%s" % (n, os.path.join(tr, "nets", n))]
        return cmd + (["--max-records", str(a.test_max)] if a.test_max else [])

    def on_tier(t):
        ns = [n for n in names if tiers[n] <= t and done_fn(n) and n not in state["seen"]
              and not os.path.exists(os.path.join(J, "score", "rec", "%s.csv" % n))]
        state["seen"] |= set(ns)
        if ns:
            say("tier %d ended: scoring %s" % (t, ns))
            state["scores"].append(DR.spawn(score_cmd(ns), os.path.join(J, "log", "score_tier%d.log" % t)))

    def tick():
        ch = False
        for s in list(state["scores"]):
            if s[0].poll() is not None:
                s[1].close()
                state["scores"].remove(s)
                ch = True
        if not state["cf_seen"] and os.path.exists(os.path.join(cf, "SCORE_DONE")):
            state["cf_seen"] = ch = True
        if ch:
            report(a, J, state["status"])
    nproc, why, host = DR.together(sm, len(names), ram_copy=DR.dir_bytes(shm))
    say("processes at a time: %d (%s)" % (nproc, why))
    JC.wjson(os.path.join(J, "report", "processes.json"), dict(processes=nproc, why=why, m3=sm["nproc"], trainings=len(names),
                                                               **host))
    rcs = DR.run_queue(J, "j4a", names, nproc, lambda n: DR.train_cmd(n, tr, src, cf, shm, extra), done_fn, on_tier,
                       tiers, tick)
    state["status"] = {n: "training failed (rc %s): see log/train_%s.log" % (rc, n) for n, rc in rcs.items()
                       if rc != 0 and not done_fn(n)}
    JC.wjson(os.path.join(J, "report", "train_status_%s.json" % os.environ.get("SLURM_RESTART_COUNT", "0")),
             dict(rcs=rcs, failed=state["status"]))
    if DR.STOP["flag"]:
        stop_cf()
        DR.wait_all({i: s for i, s in enumerate(state["scores"])})
        say("stop signal: checkpoints written; the job script requeues")
        return 0
    DR.wait_all({i: s for i, s in enumerate(state["scores"])})
    if cfp is not None:
        rc = DR.wait_all({"cf": cfp}).get("cf")
        say("closed-form scoring rc %s" % rc)
    if DR.STOP["flag"]:
        return 0
    left = [n for n in names if done_fn(n) and not os.path.exists(os.path.join(J, "score", "rec", "%s.csv" % n))]
    if left:
        DR.run_log(score_cmd(left), os.path.join(J, "log", "score_final.log"))
    if DR.STOP["flag"]:
        return 0
    report(a, J, state["status"], final=True)
    JC.wjson(os.path.join(J, "report", "j4a_summary.json"), dict(
        smoke=sm, failed_trainings=state["status"], f2_this_segment=bool(shm), f3_this_segment=bool(wx),
        taskp=JC.rjson(os.path.join(J, "taskp", "taskp_price.json")), cf_tasks=JC.rjson(os.path.join(cf, "tasks.json")),
        cf_score=JC.rjson(os.path.join(cf, "score_info.json")), test_run=test,
        m4=[JC.rjson(os.path.join(J, "done", f)) for f in sorted(os.listdir(os.path.join(J, "done"))) if f.startswith("m4_")]))
    open(os.path.join(J, "done", "DONE"), "w").write(time.strftime("%c") + ("  TEST RUN\n" if test else "\n"))
    say("J4a list done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
