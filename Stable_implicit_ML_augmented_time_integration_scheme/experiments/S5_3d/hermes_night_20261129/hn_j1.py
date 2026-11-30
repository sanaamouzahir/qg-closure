"""hn_j1.py -- HERMES night J1 driver: one job, one L40S, parallel processes on the card.

Stages (each resumable by its own done marker / DONE.json):
  smoke     T1 seed 0 and T3 seed 0 (if LIN exists, else T1 only), 40 steps, validation on 16 records: finite losses;
            init check (N2 with a zero last layer gives r = 1 exactly; LIN+N2 at init gives LIN's r = lin_fit's r_lin_a
            on the same records to 2e-4); peak device memory -> processes per card = min(9, floor(0.85 x card / peak)).
            Any failure: exit 4 (the job stops).
  plan      hn_prep.py (later-iteration records; CPU, seconds)
  prep      t2_prep.py case, one process per non-sealed case (at most 3 at once)
  train     21 processes (T1..T7 x seeds 0, 1, 2) in waves under the per-card cap; T3 waits for LIN, T4 for prep,
            T5..T7 for both.  LIN is written by the CPU job (lin/DONE); a lin/FAILED marker skips T3, T5..T7.
  eval      hn_eval.py when every training has ended (failed ones are listed, not scored)
    python hn_j1.py --night NIGHT --config CFG --data D --first RUN2 [--t0 NAME=DIR ...]"""
import argparse
import json
import os
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hn_common as H  # noqa: E402

PY = sys.executable
T2 = os.path.join(H.S5, "test2_net_first_gate_20261125")
CARD_BYTES = 46e9
MAX_PROCS = 9
PREP_MAX = 3
SEEDS = (0, 1, 2)
NEEDS = dict(T1=(), T2=(), T3=("lin",), T4=("prep",), T5=("lin", "prep"), T6=("lin", "prep"), T7=("lin", "prep"))


def say(m):
    H.say("hn_j1", m)


def run_log(cmd, log):
    with open(log, "a") as fh:
        fh.write("\n== %s %s\n" % (time.strftime("%c"), " ".join(cmd)))
        fh.flush()
        return subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)


def spawn(cmd, log):
    fh = open(log, "a")
    fh.write("\n== %s %s\n" % (time.strftime("%c"), " ".join(cmd)))
    fh.flush()
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT), fh


T_START = time.time()
LIN_WAIT_S = 4 * 3600.0


def lin_state(lin):
    """ok / failed / wait; a LIN still missing 4 h after the driver started counts as failed"""
    if os.path.exists(os.path.join(lin, "DONE")):
        return "ok"
    if os.path.exists(os.path.join(lin, "FAILED")) or time.time() - T_START > LIN_WAIT_S:
        return "failed"
    return "wait"


def smoke(a, J, lin):
    sm = os.path.join(J, "smoke")
    mark = os.path.join(J, "done", "smoke.json")
    if os.path.exists(mark):
        return json.load(open(mark))["procs"]
    os.makedirs(sm, exist_ok=True)
    peaks, ok = [], True
    todo = [("T1", None)]
    if lin_state(lin) == "ok":
        todo.append(("T3", lin))
    for tr, ln in todo:
        cmd = [PY, "-B", os.path.join(CODE, "hn_train.py"), "--out", sm, "--training", tr, "--seed", "0", "--first",
               a.first, "--steps", "40", "--val-every", "20", "--val-max", "16", "--smoke"]
        if ln:
            cmd += ["--lin", ln]
        rc = run_log(cmd, os.path.join(J, "log", "smoke_%s.log" % tr))
        d = os.path.join(sm, "%s_s0" % tr)
        if rc != 0 or not os.path.exists(os.path.join(d, "smoke.json")):
            say("SMOKE %s FAILED rc %s" % (tr, rc))
            return None
        s = json.load(open(os.path.join(d, "smoke.json")))
        iv = json.load(open(os.path.join(d, "init_val.json")))
        if tr == "T1" and max(abs(x - 1.0) for x in iv["r"]) > 1e-6:
            say("SMOKE T1 init check FAILED: N2 with zero last layer gives r != 1 (%s)" % iv["r"][:4])
            ok = False
        if tr == "T3":
            lr = {r["rid"]: H.fnum(r["r_lin_a"]) for r in H.read_csv(os.path.join(lin, "lin_records.csv"))}
            dev = max(abs(x - lr[rid]) for x, rid in zip(iv["r"], iv["rids"]))
            say("smoke T3 init: max |r(LIN+N2 at init) - lin_fit r_lin_a| = %.2e" % dev)
            if not dev <= 2e-4:
                say("SMOKE T3 init check FAILED")
                ok = False
        if not (s["last"] and all(abs(s["last"][k]) < 1e30 for k in ("train_loss_mean", "val_mean_ln_r"))):
            say("SMOKE %s: non-finite loss" % tr)
            ok = False
        peaks.append(s["peak_device_bytes"] or 0)
        say("smoke %s: peak device %.2f GB, host rss %.2f GB, last %s" % (tr, (s["peak_device_bytes"] or 0) / 1e9,
                                                                         s["max_rss_bytes"] / 1e9, s["last"]))
    if not ok:
        return None
    pk = max(peaks) * (1.0 if len(todo) == 2 else 1.5)   # LIN+N2 not smoked yet (LIN missing): 1.5 x margin
    procs = int(max(1, min(MAX_PROCS, (0.85 * CARD_BYTES) // max(pk, 1))))
    os.makedirs(os.path.join(J, "done"), exist_ok=True)
    json.dump(dict(peaks=peaks, procs=procs, rule="min(9, floor(0.85 x 46 GB / measured peak))"), open(mark, "w"))
    return procs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--night", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--first", required=True)
    p.add_argument("--t0", action="append")
    a = p.parse_args(argv)
    J = os.path.join(a.night, "j1")
    lin = os.path.join(a.night, "lin")
    later = os.path.join(J, "later")
    for d in ("log", "done", "train"):
        os.makedirs(os.path.join(J, d), exist_ok=True)
    procs = smoke(a, J, lin)
    if procs is None:
        say("SMOKE FAILED: STOP")
        return 4
    say("processes per card: %d" % procs)
    if not os.path.exists(os.path.join(later, "plan.json")):
        rc = run_log([PY, "-B", os.path.join(CODE, "hn_prep.py"), "--data", a.data, "--sel",
                      os.path.join(os.path.dirname(a.data), "sel", "selected_passes_netoff.csv"), "--run", later],
                     os.path.join(J, "log", "plan.log"))
        if rc:
            say("later plan FAILED rc %d: T4..T7 skipped" % rc)
    cases = []
    if os.path.exists(os.path.join(later, "plan.json")):
        cases = json.load(open(os.path.join(later, "plan.json")))["cases"]
    prep_q = [c for c in cases if not os.path.exists(os.path.join(later, "prep", "%s.csv" % c))]
    prep_failed = []
    jobs = [(tr, s) for tr in ("T1", "T2", "T3", "T4", "T5", "T6", "T7") for s in SEEDS]
    jobs = [(tr, s) for tr, s in jobs if not os.path.exists(os.path.join(J, "train", "%s_s%d" % (tr, s), "DONE.json"))]
    running = {}
    failed = []
    while True:
        for k in list(running):
            pr, fh = running[k]
            rc = pr.poll()
            if rc is None:
                continue
            fh.close()
            del running[k]
            if k[0] == "prep":
                if rc or not os.path.exists(os.path.join(later, "prep", "%s.csv" % k[1])):
                    prep_failed.append(k[1])
                say("prep %s rc %s" % (k[1], rc))
            else:
                if rc:
                    failed.append(dict(training=k[1], seed=k[2], rc=rc))
                say("train %s_s%s rc %s" % (k[1], k[2], rc))
        ls = lin_state(lin)
        prep_state = "wait"
        if not cases or prep_failed:
            prep_state = "failed"
        elif not prep_q and not any(k[0] == "prep" for k in running):
            prep_state = "ok"
        # skip jobs whose needs failed
        for tr, s in list(jobs):
            nd = NEEDS[tr]
            if ("lin" in nd and ls == "failed") or ("prep" in nd and prep_state == "failed"):
                jobs.remove((tr, s))
                failed.append(dict(training=tr, seed=s, rc="skipped: %s failed" % ("LIN" if ls == "failed" else "prep")))
        while len(running) < procs:
            nprep = sum(1 for k in running if k[0] == "prep")
            if prep_q and nprep < PREP_MAX and len(running) >= 1:
                c = prep_q.pop(0)
                running[("prep", c)] = spawn([PY, "-B", os.path.join(T2, "t2_prep.py"), "case", "--config", a.config,
                                              "--data", a.data, "--run", later, "--case", c],
                                             os.path.join(J, "log", "prep_%s.log" % c))
                continue
            ready = [(tr, s) for tr, s in jobs if all((n == "lin" and ls == "ok") or (n == "prep" and prep_state == "ok")
                                                      for n in NEEDS[tr])]
            if not ready:
                if prep_q and nprep < PREP_MAX:
                    c = prep_q.pop(0)
                    running[("prep", c)] = spawn([PY, "-B", os.path.join(T2, "t2_prep.py"), "case", "--config",
                                                  a.config, "--data", a.data, "--run", later, "--case", c],
                                                 os.path.join(J, "log", "prep_%s.log" % c))
                    continue
                break
            tr, s = ready[0]
            jobs.remove((tr, s))
            cmd = [PY, "-B", os.path.join(CODE, "hn_train.py"), "--out", os.path.join(J, "train"), "--training", tr,
                   "--seed", str(s), "--first", a.first, "--later", later, "--lin", lin]
            running[("train", tr, s)] = spawn(cmd, os.path.join(J, "log", "train_%s_s%d.log" % (tr, s)))
        if not running and not jobs and not prep_q:
            break
        time.sleep(20)
    json.dump(dict(failed=failed, prep_failed=prep_failed), open(os.path.join(J, "train_status.json"), "w"), indent=1)
    say("trainings ended; failed / skipped: %s" % failed)
    cmd = [PY, "-B", os.path.join(CODE, "hn_eval.py"), "--out", os.path.join(J, "train"), "--first", a.first,
           "--lin", lin]
    if prep_state == "ok":
        cmd += ["--later", later]
    else:
        say("later prep not complete: scoring on the first gate-open records only")
    for t in a.t0 or []:
        cmd += ["--t0", t]
    if lin_state(lin) != "ok":
        say("eval needs LIN (its consistency check): not run")
        return 6
    rc = run_log(cmd, os.path.join(J, "log", "eval.log"))
    say("eval rc %d" % rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
