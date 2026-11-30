"""j4b.py -- J4b driver (TO_LANE_012 A6, the J4b column; FROM_LANE_011 item 1).  One job, one L40S, records only.
Writes only under NIGHT/<sub> (default j4b) and /dev/shm/<sub>_<job id>.  j1/, j1b/ and j4a/ are only read.

Trainings (j4_model.TRAININGS, job 'j4b'):
  tier 1   L-T4   N2 alone, L_E, the four old FIT cases, first gate-open, cosine over 20,000: T2 seed 0 of J1 resumed
                  from a COPY of j1/train/T2_s0/state.pkl (if absent: from step 0, said so) to step 20,000; parameters
                  kept at 5,000 / 10,000 / 15,000 / 20,000.  Starts at once.
           L-T1, L-T2, L-T3   B with L_E, mean r^2, L_sav.  Start when J4a's LIN5 file and TGVk0p8_64 records exist.
  tier 2   L-T5, L-T6 (delta 0.005, 0.05); L-T4s1E, L-T4s1log: the pair with seed 1 (T2 / T1 seed 1 of J1 resumed).
Scoring (j4_score.py, on V of the four old FIT cases and on H for L-T4 and its pairs; on V and H for the others):
  L-T4 at 5,000 / 10,000 / 15,000 / 20,000 as soon as each checkpoint exists;
  T1 seed 0 (its pair): at step 1,000 (j1/train/T1_s0/state.pkl) and at its end (j1b/train/nets/T1_s0).  Its
  parameters at 5,000 / 10,000 / 15,000 were never stored: those rows carry the training-log numbers only and are
  flagged 'log numbers only (TO_LANE_013 ruling 1)'.
  If the median of rho between L_E and L_log lies in [1/1.3, 1.3] with one seed the row says 'no conclusion from one
  seed' (A6).
Smoke stage first (F1 first, 20 steps + one validation of every training, F2 / F3 / F4, M2 / M3): any failure exit 4.
Reference of L-T1, L-T2, L-T3, L-T5, L-T6 = B seed 0 of J4a (j4a/score/rec/B_s0.csv; rho is empty until it exists).
    python j4b.py --night NIGHT --first RUN2 [--sub j4b] [--j4a j4a]"""
import argparse
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_drv as DR  # noqa: E402
import j4_model as M  # noqa: E402
import j4_tables as TB  # noqa: E402
import j4a as A  # noqa: E402

PY = sys.executable
PENDING = "log numbers only (TO_LANE_013 ruling 1): T1 seed 0's parameters at this step were never stored; training-log numbers only"
OLD4 = list(JC.FIT4) + list(JC.HSET)


def say(m):
    JC.say("j4b", m)


def copy_states(a, J):
    """the J1 checkpoints of the resumed rows, copied once (j1/ is never written)"""
    out = {}
    for n in M.of_job("j4b"):
        init = M.TRAININGS[n]["init"]
        if not init:
            continue
        src = os.path.join(a.night, "j1", "train", init, "state.pkl")
        dst = os.path.join(J, "train", n, "state.pkl")
        if os.path.exists(dst):
            out[n] = "state present"
        elif os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
            out[n] = "copied from %s" % src
        else:
            out[n] = "NO checkpoint at %s: starts at step 0" % src
        say("%s: %s" % (n, out[n]))
    JC.wjson(os.path.join(J, "report", "resumed_states.json"), out)
    return out


def pairs(a, J):
    """(name, kind, path) of everything scored besides the kept networks"""
    tr = os.path.join(J, "train")
    out = [("T1_s0@1000", "state", "%s,%s" % (os.path.join(a.night, "j1", "train", "T1_s0", "state.pkl"),
                                              os.path.join(a.night, "j1", "train", "T1_s0", "provenance.json"))),
           ("T2_s0@1000", "state", "%s,%s" % (os.path.join(a.night, "j1", "train", "T2_s0", "state.pkl"),
                                              os.path.join(a.night, "j1", "train", "T2_s0", "provenance.json"))),
           ("T1_s0@end", "net", os.path.join(a.night, "j1b", "train", "nets", "T1_s0"))]
    for n in ("L-T4", "L-T4s1E", "L-T4s1log"):
        for k in M.TRAININGS[n]["ckpts"]:
            out.append(("%s@%d" % (n, k), "net", os.path.join(tr, "nets", "%s@%d" % (n, k))))
    return out


def exists(kind, path):
    if kind == "state":
        return all(os.path.exists(x) for x in path.split(",", 1))
    return os.path.exists(os.path.join(path, "manifest.json"))


def report(a, J, status, final=False):
    P = TB.prices(os.path.join(a.night, a.j4a, "taskp", "taskp.csv"))
    sc = os.path.join(J, "score")
    rd = os.path.join(sc, "rec")
    refdir = os.path.join(a.night, a.j4a, "score", "rec")
    n2 = dict(M.TRAININGS["L-T4"])
    rows = []
    t1end = os.path.join(rd, "T1_s0@end.csv")
    t1log = os.path.join(a.night, "j1b", "train", "T1_s0", "train_log.csv")
    # the pair L-T4 / T1 seed 0, step by step
    rows += TB.rows_net("T1_s0@1000", rd, None, P, n2, block="L", tier=1, cases=OLD4, ref_name="",
                        note="T1 seed 0 of J1 (N2 alone, L_log), parameters of j1/ at step 1,000")
    rows += TB.rows_net("T2_s0@1000", rd, os.path.join(rd, "T1_s0@1000.csv"), P, n2, block="L", tier=1, cases=OLD4,
                        ref_name="T1_s0@1000", note="T2 seed 0 of J1 (N2 alone, L_E) at step 1,000: the start of L-T4")
    for k in M.TRAININGS["L-T4"]["ckpts"]:
        last = k == M.TRAININGS["L-T4"]["ckpts"][-1]
        rows += TB.rows_net("L-T4@%d" % k, rd, t1end if last else None, P, n2, block="L", tier=1, cases=OLD4,
                            ref_name="T1_s0@end" if last else "", note="L-T4 at step %d%s" % (
                                k, "" if last else "; no rho: T1 seed 0's parameters at this step were never stored"))
        if not last:
            rows += TB.rows_log("T1_s0", t1log, k, block="L", flag=PENDING, label="T1 seed 0 at step %d (J1' log)" % k)
    rows += TB.rows_net("T1_s0@end", rd, None, P, n2, block="L", tier=1, cases=OLD4, ref_name="",
                        note="T1 seed 0 of J1' at its end (kept network, j1b/train/nets/T1_s0)")
    rows += TB.train_rows(["L-T4"], sc, P, status=status)
    rows = [dict(r, reference="T1_s0@end") if r.get("task") == "L-T4" else r for r in rows]
    K2 = ("L-T4 and T1 were trained on first gate-open records of four cases (k = 2): the verdict of L-T4 against T1 is "
          "read on the k = 2 rows only (TO_LANE_014 change 6)")
    if os.path.exists(t1end) and os.path.exists(os.path.join(rd, "L-T4.csv")):
        ref = {r["rid"]: r["r"] for r in JC.read_recs(t1end)}
        meta = dict(next(r for r in rows if r.get("task") == "L-T4"))
        meta = {k: meta.get(k) for k in ("block", "task", "kind", "tier", "features_or_parameters", "price_per_fire",
                                         "reference", "step", "wall_s", "note")}
        rows = [r for r in rows if r.get("task") != "L-T4"] + JC.cell_rows(meta, JC.read_recs(os.path.join(rd, "L-T4.csv")),
                                                                         ref, cases=OLD4)
    for r in rows:                                       # A6: one seed is weak
        if str(r.get("task", "")).startswith("L-T4") and r.get("verdict") and r.get("rho_median") is not None:
            if 1.0 / 1.3 <= r["rho_median"] <= 1.3:
                r["verdict_note"] = (r.get("verdict_note") or "") + "; no conclusion from one seed (waits for seed 1)"
    for r in rows:
        if str(r.get("task", "")).startswith(("L-T4", "T2_s0@")) and r.get("verdict"):
            r["verdict_note"] = (r.get("verdict_note") or "") + ("; THE VERDICT ROW: " if r.get("k_bin") == "k=2" else
                                                                  "; NOT the verdict row: ") + K2
    # the losses on B, and the loss pair of the network of the paper on all records (L-T7 against A-T0 of J4a)
    rows += TB.train_rows(["L-T7", "L-T1", "L-T2", "L-T3", "L-T5", "L-T6"], sc, P, ref_dir=refdir, status=status)
    # the pair with seed 1
    for k in M.TRAININGS["L-T4s1E"]["ckpts"]:
        rows += TB.rows_net("L-T4s1log@%d" % k, rd, None, P, n2, block="L", tier=2, cases=OLD4, ref_name="",
                            note="seed 1, L_log (T1 seed 1 of J1 resumed), step %d" % k)
        rows += TB.rows_net("L-T4s1E@%d" % k, rd, os.path.join(rd, "L-T4s1log@%d.csv" % k), P, n2, block="L", tier=2,
                            cases=OLD4, ref_name="L-T4s1log@%d" % k, note="seed 1, L_E (T2 seed 1 of J1 resumed), step %d" % k)
    rows += TB.train_rows(["L-T4s1log", "L-T4s1E"], sc, P, status=status)
    if not os.path.exists(os.path.join(refdir, "B_s0.csv")):
        for r in rows:
            if r.get("reference") == "B_s0":
                r["note"] = (r.get("note") or "") + "; rho empty: B seed 0 of J4a is not scored yet"
    if not os.path.exists(os.path.join(refdir, "A-T0.csv")):
        for r in rows:
            if r.get("reference") == "A-T0":
                r["note"] = (r.get("note") or "") + "; rho empty: A-T0 of J4a is not scored yet"
    n = TB.write(os.path.join(J, "report", "j4b_results.csv"), rows)
    say("report: %d rows -> report/j4b_results.csv" % n)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--night", required=True)
    p.add_argument("--first", required=True)
    p.add_argument("--later")
    p.add_argument("--lin")
    p.add_argument("--sub", default="j4b")
    p.add_argument("--j4a", default="j4a")
    p.add_argument("--shm-root", default="/dev/shm")
    p.add_argument("--reserve-gb", type=float, default=56.0)
    p.add_argument("--bench-s", type=float, default=DR.BENCH_S)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--wait-h", type=float, default=12.0, help="hours (in total, over requeues) the job waits, with nothing "
                   "running, for J4a's LIN5 file and TGVk0p8_64 later records before it ends with rc 9")
    p.add_argument("--test-steps", type=int, default=0)
    p.add_argument("--test-max", type=int, default=0)
    p.add_argument("--test-names")
    a = p.parse_args(argv)
    a.later = a.later or os.path.join(a.night, "j1", "later")
    a.lin = a.lin or os.path.join(a.night, "lin")
    J = os.path.join(a.night, a.sub)
    for d in ("log", "done", "report", "train", "smoke"):
        os.makedirs(os.path.join(J, d), exist_ok=True)
    test = bool(a.test_steps or a.test_max or a.test_names)
    if test:
        a.wait_h = min(a.wait_h, 3.0 / 3600.0)
    if test:
        JC.wjson(os.path.join(J, "done", "TEST_RUN.json"), vars(a))
    if os.path.exists(os.path.join(J, "done", "DONE")):
        say("done already")
        return 0
    DR.install_signals()
    DR.mps_start(J, "j4b")
    try:
        return run(a, J, test)
    finally:
        DR.mps_stop()


def smoke(a, J, JA):
    mark = os.path.join(J, "done", "smoke.json")
    sm = JC.rjson(mark)
    if sm and sm.get("ok"):
        return sm
    t0 = time.time()
    src = A.sources(a, JA)
    cf = os.path.join(JA, "cf")
    stand_in = not os.path.exists(os.path.join(cf, "FIT_DONE"))
    if stand_in:                                        # J4a's LIN5 not there yet: lin_fit's fit b stands in (smoke only)
        cf = os.path.join(J, "smoke", "cf_f1")
        A.stand_in_w(a.lin, cf)
    f1 = JC.rjson(os.path.join(J, "report", "f1_shares.json")) or DR.f1(J, "j4b", src, cf, names=("L-T4", "L-T1"))
    if not f1:
        return dict(ok=False, why="F1 failed")
    names = [n for n in M.of_job("j4b") if not a.test_names or n in a.test_names.split(",")]
    ok, peaks, bad = DR.smoke_trainings(J, "j4b", names, src, cf)
    if not ok:
        return dict(ok=False, why="smoke trainings", problems=bad)
    shm, wx = A.ensure_shm(a, J, src, cf, True, "smoke")
    f4 = DR.f4(J, "j4b", src, cf, shm) if shm else dict(f2=False, f3=False, why="the RAM copy does not fit (size report)")
    if shm and not wx:
        f4["f3"] = False
    m2 = DR.m2(J, "j4b", src, cf, shm if f4["f2"] else None, [] if f4["f3"] else ["--no-wx"], peaks, name="L-T1",
               bench_s=a.bench_s)
    if not any(r.get("ok") for r in m2["rows"]):
        return dict(ok=False, why="M2: no process count ran", m2=m2)
    sm = dict(ok=not DR.STOP["flag"], f1=f1, f2_needed_by_rule=DR.f2_needed(f1), f2=f4["f2"], f3=f4["f3"], f4=f4, m2=m2,
              nproc=m2["processes"], peaks=peaks, wall_s=time.time() - t0, lin5_stand_in=stand_in,
              closed_forms="none in J4b")
    if sm["ok"]:
        JC.wjson(mark, sm)
        JC.wjson(os.path.join(J, "report", "m2_m3.json"), dict(m2, f2=sm["f2"], f3=sm["f3"], f4=f4,
                                                               f2_needed_by_rule=sm["f2_needed_by_rule"]))
    return sm


def run(a, J, test):
    JA = os.path.join(a.night, a.j4a)
    sm = smoke(a, J, JA)
    if not sm.get("ok"):
        if DR.STOP["flag"]:
            return 0
        JC.wjson(os.path.join(J, "done", "smoke_FAILED.json"), sm)
        say("SMOKE FAILED: STOP (%s)" % {k: sm.get(k) for k in ("why", "problems")})
        return 4
    say("smoke OK in %.0f s: %d processes; F2 %s, F3 %s" % (sm["wall_s"], sm["nproc"], sm["f2"], sm["f3"]))
    if a.smoke_only:                                     # TO_LANE_013 section 2: results in <sub>/smoke/results, exit
        A.smoke_results(J, sm, None, None)
        say("SMOKE ONLY: done; results in %s" % os.path.join(J, "smoke", "results"))
        return 0
    copy_states(a, J)
    tr, cf = os.path.join(J, "train"), os.path.join(JA, "cf")
    names = M.of_job("j4b", 1) + M.of_job("j4b", 2)
    names = ["L-T4"] + [n for n in names if n != "L-T4"]            # L-T4 first: a chain of 19,000 steps
    if a.test_names:
        names = [n for n in names if n in a.test_names.split(",")]
    tiers = {n: M.TRAININGS[n]["tier"] for n in names}
    st = dict(shm=None, wx=False, tried=False, scores=[], status={}, seen=set())

    def lin_ready():
        return os.path.exists(os.path.join(cf, "FIT_DONE")) and os.path.exists(os.path.join(JA, "later8", "prep",
                                                                                            "%s.csv" % A.CASE8))

    def ready(n):
        if M.TRAININGS[n]["net"] == "N2" and M.TRAININGS[n]["records"] == "first":
            return True                                  # L-T4 and its pairs: Test 2's run_2 only
        if not lin_ready():                              # the others need TGVk0p8_64's later records (and LIN5)
            return False
        if sm["f2"] and not st["tried"]:                 # the RAM copy with J4a's LIN5 W x, once per segment
            st["tried"] = True
            st["shm"], st["wx"] = A.ensure_shm(a, J, A.sources(a, JA), cf, sm["f3"], "main")
        return True

    def mk(n):
        cfg = M.TRAININGS[n]
        src = A.sources(a, JA)
        shm = st["shm"] if cfg["records"] != "first" else None    # L-T4 starts before the copy exists: memmaps
        extra = ([] if st["wx"] else ["--no-wx"]) + (["--steps", str(a.test_steps), "--val-every",
                                                      str(max(1, a.test_steps // 2))] if a.test_steps else [])
        return DR.train_cmd(n, tr, src, cf, shm, extra)
    done_fn = lambda n: os.path.exists(os.path.join(tr, n, "DONE.json"))                 # noqa: E731

    def score_new(block=False):
        todo = [(n, k, p_) for n, k, p_ in pairs(a, J) + [(n, "net", os.path.join(tr, "nets", n)) for n in names]
                if n not in st["seen"] and exists(k, p_) and not os.path.exists(os.path.join(J, "score", "rec", "%s.csv" % n))]
        if not todo or (st["scores"] and not block):
            return
        cmd = [PY, "-B", os.path.join(CODE, "j4_score.py"), "--out", os.path.join(J, "score")]
        for s in A.sources(a, JA):
            cmd += ["--src", s]
        for n, k, p_ in todo:
            cmd += ["--state" if k == "state" else "--net", "%s=%s" % (n, p_)]
            st["seen"].add(n)
        cmd += ["--max-records", str(a.test_max)] if a.test_max else []
        say("scoring %s" % [t[0] for t in todo])
        if block:
            DR.run_log(cmd, os.path.join(J, "log", "score.log"))
        else:
            st["scores"].append(DR.spawn(cmd, os.path.join(J, "log", "score.log")))

    def tick():
        ch = False
        for s in list(st["scores"]):
            if s[0].poll() is not None:
                s[1].close()
                st["scores"].remove(s)
                ch = True
        if ch:
            report(a, J, st["status"])
        score_new()
    nproc, why, host = DR.together(sm, len(names), ram_copy=DR.dir_bytes(A.shm_dir(a)))
    say("processes at a time: %d (%s)" % (nproc, why))
    JC.wjson(os.path.join(J, "report", "processes.json"), dict(processes=nproc, why=why, m3=sm["nproc"], trainings=len(names),
                                                               **host))
    rcs = DR.run_queue(J, "j4b", names, nproc, mk, done_fn, None, tiers, tick, ready, idle_limit_s=a.wait_h * 3600.0)
    st["status"] = {n: "training failed (rc %s): see log/train_%s.log" % (rc, n) for n, rc in rcs.items()
                    if rc != 0 and not done_fn(n)}
    JC.wjson(os.path.join(J, "report", "train_status_%s.json" % os.environ.get("SLURM_RESTART_COUNT", "0")),
             dict(rcs=rcs, failed=st["status"]))
    DR.wait_all({i: s for i, s in enumerate(st["scores"])})
    st["scores"] = []
    if DR.STOP["flag"]:
        say("stop signal: checkpoints written; the job script requeues")
        return 0
    left = [n for n in names if not done_fn(n) and n not in st["status"]]
    if left:
        say("trainings not started (their inputs from J4a are missing): %s" % left)
        st["status"].update({n: "not started: J4a's LIN5 file or TGVk0p8_64 later records are missing" for n in left})
    score_new(block=True)
    report(a, J, st["status"], final=True)
    JC.wjson(os.path.join(J, "report", "j4b_summary.json"), dict(
        smoke=sm, failed_trainings=st["status"], resumed=JC.rjson(os.path.join(J, "report", "resumed_states.json")),
        f2_this_segment=bool(st["shm"]), f3_this_segment=bool(st["wx"]), test_run=test,
        scoring="j4_score.py on the card (seconds per network), not on the CPUs",
        m4=[JC.rjson(os.path.join(J, "done", f)) for f in sorted(os.listdir(os.path.join(J, "done"))) if f.startswith("m4_")]))
    if left and not test:
        say("list NOT complete (see above): no DONE marker; resubmit when J4a's files exist")
        return 9
    open(os.path.join(J, "done", "DONE"), "w").write(time.strftime("%c") + ("  TEST RUN\n" if test else "\n"))
    say("J4b list done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
