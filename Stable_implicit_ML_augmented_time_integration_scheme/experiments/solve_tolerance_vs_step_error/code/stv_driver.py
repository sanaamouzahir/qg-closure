"""STV resumable driver.  Pure python (no jax); runs inside a Slurm job (stv_chain.slurm).

    python stv_driver.py --guard-s 19800     # run unfinished groups until the wall guard
    python stv_driver.py --remaining         # print the number of groups with unrecorded entries (not exhausted)

Each group with unrecorded entries runs `stv_worker.py --group <gid>` in a FRESH subprocess, with a timeout = what is
left of the guard.  Every entry is recorded by the worker the moment it is measured, so a killed worker loses at most
the entry in flight.  A group whose worker exits leaving entries unrecorded is retried once (MAX_ATTEMPTS = 2, an
attempt counts only when the worker had at least FULL_BUDGET_S of wall); after the last attempt its unrecorded entries
are recorded with status OOM / wall_limit / error:worker_crash:<rc> (results as measured: failures are results).
results/STOP stops the chain.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import stv_paths as P

MAX_ATTEMPTS = 2
FULL_BUDGET_S = 3.0 * 3600
MARGIN_S = 180
PY = sys.executable


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def progress(msg):
    os.makedirs(P.LOGS_DIR, exist_ok=True)
    with open(P.PROGRESS_LOG, "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))
    print(msg, flush=True)


def pending(ents):
    return [e for e in ents if not os.path.exists(P.entry_path(e["entry_id"]))]


def attempts_path(g):
    return os.path.join(P.ATTEMPTS_DIR, g + ".json")


def attempts(g):
    try:
        return json.load(open(attempts_path(g)))
    except Exception:
        return {"n": 0, "history": []}


def save_attempts(g, A):
    os.makedirs(P.ATTEMPTS_DIR, exist_ok=True)
    tmp = attempts_path(g) + ".tmp"
    json.dump(A, open(tmp, "w"), indent=1)
    os.replace(tmp, attempts_path(g))


def record_failures(g, ents, A):
    last = A["history"][-1] if A["history"] else {}
    tail = last.get("tail", "")
    if last.get("reason") == "timeout":
        st = "wall_limit"
    elif "RESOURCE_EXHAUSTED" in tail or "out of memory" in tail.lower():
        st = "OOM"
    else:
        st = "error:worker_crash:%s" % last.get("reason", "unknown")
    for e in pending(ents):
        rec = {"entry": e, "row": {"status": st}, "extra": {"driver_failure": A},
               "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": _now()}
        p = P.entry_path(e["entry_id"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp.%d" % os.getpid()
        json.dump(rec, open(tmp, "w"), indent=1, default=str)
        os.replace(tmp, p)
        progress("%s %s (driver)" % (e["entry_id"], st))


def todo():
    return [(g, p, ents) for g, p, ents in P.plan() if pending(ents) and attempts(g)["n"] < MAX_ATTEMPTS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard-s", type=float, default=19800.0)
    ap.add_argument("--remaining", action="store_true")
    a = ap.parse_args()
    if a.remaining:
        print(len(todo()))
        return 0
    t_start = float(os.environ.get("STV_JOB_T0", time.time()))
    deadline = t_start + a.guard_s
    os.makedirs(os.path.join(P.LOGS_DIR, "slurm", "workers"), exist_ok=True)
    for g, params, ents in todo():
        if os.path.exists(os.path.join(P.RESULTS_DIR, "STOP")):
            progress("STOP file present: driver exits")
            break
        left = deadline - time.time() - MARGIN_S
        if left < 600:
            progress("guard: %.0f s left, driver exits before %s" % (left, g))
            break
        log = os.path.join(P.LOGS_DIR, "slurm", "workers", "%s.%s.log" % (g, os.environ.get("SLURM_JOB_ID", "x")))
        progress("group %s start (%d pending entries, timeout %.0f s, log %s)" % (g, len(pending(ents)), left, log))
        t0 = time.time()
        reason, rc = None, None
        with open(log, "a") as fh:
            try:
                rc = subprocess.run([PY, "stv_worker.py", "--group", g], cwd=P.HERE, stdout=fh,
                                    stderr=subprocess.STDOUT, timeout=left).returncode
                reason = "rc%d" % rc
            except subprocess.TimeoutExpired:
                reason = "timeout"
        dt = time.time() - t0
        left_ents = pending(ents)
        progress("group %s end: %s, %.0f s, %d entries still unrecorded" % (g, reason, dt, len(left_ents)))
        if left_ents:
            A = attempts(g)
            try:
                tail = open(log).read()[-4000:]
            except Exception:
                tail = ""
            counted = (left >= FULL_BUDGET_S) or reason != "timeout"
            A["history"].append({"job": os.environ.get("SLURM_JOB_ID"), "reason": reason, "wall_s": dt,
                                 "budget_s": left, "counted": counted, "tail": tail[-1500:], "at": _now()})
            if counted:
                A["n"] += 1
            save_attempts(g, A)
            if A["n"] >= MAX_ATTEMPTS:
                record_failures(g, ents, A)
            if reason == "timeout":
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
