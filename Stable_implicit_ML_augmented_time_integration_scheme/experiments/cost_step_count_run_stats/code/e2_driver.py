"""E2 resumable driver (decision 10).  Pure python (no jax); runs inside a Slurm job (e2_chain.slurm).

    python e2_driver.py --chain A --device gpu --guard-s 19800        # measure until the wall guard
    python e2_driver.py --device gpu --remaining                      # print #groups still to do (for chaining)

Walks the plan in spec order (M1..M9).  For each group with unrecorded entries whose state is verified and
that no live job has claimed, it claims the group and runs `e2_worker.py --group <gid>` in a FRESH subprocess
(decision 8), with a timeout = what is left of the 5.5 h guard.  Every entry is recorded by the worker as soon
as it is measured, so a killed job loses at most the entry in flight; the next job skips recorded entries.

Failures are results: a group whose worker exits leaving entries unrecorded is retried once more (MAX_ATTEMPTS
= 2, counted only when the worker had the budget it needed: a timeout because the job's own guard ran out is
not the group's fault).  After the last attempt its unrecorded entries are recorded with status OOM /
wall_limit / error:worker_crash:<reason> and the chain moves on.  Two chains (A, B) may run at once (at most
2 GPU jobs); claims keep them off each other's groups.  A file results/STOP stops the chain (no successor).
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time

from e2_paths import (HERE, ATTEMPTS_DIR, CLAIMS_DIR, RESULTS_DIR, SLURM_LOGS, STATES, state_files)
from e2_plan import build_plan
import e2_results as RS

MAX_ATTEMPTS = 2
FULL_BUDGET_S = 5.0 * 3600      # a worker that started with >= this much guard left and still timed out: its fault
MARGIN_S = 180                  # leave time to write the claim release / attempt record before the guard
PY = sys.executable
# pilot only (with E2_RESULTS_DIR != results): run every selected group on this grid (e2_worker --grid-override)
GRID_OVERRIDE = int(os.environ["E2_GRID_OVERRIDE"]) if os.environ.get("E2_GRID_OVERRIDE") else None


def _load(p, default):
    try:
        return json.load(open(p))
    except Exception:
        return default


def _dump(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    json.dump(obj, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, p)


def job_alive(job):
    if not job:
        return False
    try:
        r = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%T"], capture_output=True, text=True, timeout=60)
        return r.stdout.strip() in ("RUNNING", "COMPLETING", "PENDING", "CONFIGURING")
    except Exception:
        return True   # cannot tell -> treat as alive (never double-run a group)


def state_ready(g):
    s, n = g["params"].get("state"), g["params"].get("grid")
    if s is None or s not in STATES:
        return True
    m = _load(state_files(s, n)["meta"], {})
    return m.get("verified") is True


def stable_ready(g):
    """Groups with params stable_tangent=True run only after both M0 pre-flight entries recorded pass=True."""
    if not g["params"].get("stable_tangent"):
        return True
    for s in ("H1", "B1"):
        r = RS.load_entry("M0|%s|64|A,E,C|on|unit_test_stable_tangent|-" % s)
        if not r or r["row"].get("status") != "ok" or not (r["row"].get("count_detail") or {}).get("pass"):
            return False
    return True


def pending_entries(g, ids):
    return [e for e in g["entries"] if not RS.is_recorded_fast(e["entry_id"], ids)]


def attempts(g):
    return _load(os.path.join(ATTEMPTS_DIR, RS.safe_name(g["gid"]) + ".json"), {"n": 0, "history": []})


def claim(g, chain):
    p = os.path.join(CLAIMS_DIR, RS.safe_name(g["gid"]) + ".json")
    c = _load(p, None)
    me = os.environ.get("SLURM_JOB_ID")
    if c and c.get("status") == "active" and c.get("job") != me and job_alive(c.get("job")):
        return False
    os.makedirs(CLAIMS_DIR, exist_ok=True)
    try:   # O_EXCL on a lock file serialises two drivers racing for the same claim
        fd = os.open(p + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        lk = _load(p + ".lock", {})
        if job_alive(lk.get("job")) and lk.get("job") != me:
            return False
        fd = os.open(p + ".lock", os.O_WRONLY | os.O_TRUNC)
    os.write(fd, json.dumps({"job": me}).encode())
    os.close(fd)
    c = _load(p, None)
    if c and c.get("status") == "active" and c.get("job") != me and job_alive(c.get("job")):
        return False
    _dump(p, {"job": me, "chain": chain, "host": socket.gethostname(), "status": "active",
              "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
    time.sleep(2.0)                        # two drivers racing through a dead lock: the last writer wins,
    c = _load(p, {})                       # the other one sees a foreign active claim and backs off
    return c.get("job") == me


def release(g, how):
    p = os.path.join(CLAIMS_DIR, RS.safe_name(g["gid"]) + ".json")
    c = _load(p, {})
    c.update(status="released", released=time.strftime("%Y-%m-%dT%H:%M:%S"), how=how)
    _dump(p, c)
    lk = p + ".lock"
    if os.path.exists(lk):
        with open(lk, "w") as fh:          # truncate (not delete): marks the lock free
            fh.write("{}")


def exhausted(g):
    return attempts(g)["n"] >= MAX_ATTEMPTS


def record_failures(g, ids):
    A = attempts(g)
    last = A["history"][-1] if A["history"] else {}
    reason = last.get("reason", "unknown")
    tail = last.get("tail", "")
    if reason == "timeout":
        st = "wall_limit"
    elif "RESOURCE_EXHAUSTED" in tail or "out of memory" in tail.lower():
        st = "OOM"
    else:
        st = "error:worker_crash:%s" % reason
    for e in pending_entries(g, ids):
        RS.record_entry(e, {"status": st}, {"driver_failure": A})


def held_prefixes():
    """Coordinator holds: results/HOLD lists gid prefixes (one per line) that the driver must not run
    (2026-09-25: M4b, M4c, M6 held until the A/E/C JVP linearity defect is explained)."""
    p = os.path.join(RESULTS_DIR, "HOLD")
    try:
        return [x.strip() for x in open(p) if x.strip() and not x.startswith("#")]
    except Exception:
        return []


def todo_groups(device, ids, only=None):
    out = []
    held = held_prefixes()
    for g in build_plan():
        if any(g["gid"].startswith(h) for h in held):
            continue
        if g["device"] != device:
            continue
        if only and not any(g["gid"].startswith(p) for p in only):
            continue
        if GRID_OVERRIDE is not None:
            from e2_worker import regrid
            g = regrid(g, GRID_OVERRIDE)
        if pending_entries(g, ids):
            out.append(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", default="A")
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--guard-s", type=float, default=19800.0)
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="gid prefixes (pilot / partial chains)")
    ap.add_argument("--max-groups", type=int, default=None)
    a = ap.parse_args()
    t_start = float(os.environ.get("E2_JOB_T0", time.time()))
    if GRID_OVERRIDE is not None:
        assert os.path.basename(RESULTS_DIR) != "results", "E2_GRID_OVERRIDE only with E2_RESULTS_DIR != results"
    ids = RS.recorded_ids()
    if a.remaining:
        # groups whose state is not verified yet do not count (else an empty job would resubmit forever)
        n = sum(1 for g in todo_groups(a.device, ids, a.only) if state_ready(g) and stable_ready(g))
        print(n)
        return 0
    if os.path.exists(os.path.join(RESULTS_DIR, "STOP")):
        print("== STOP file present; exiting", flush=True)
        return 0
    wdir = os.path.join(SLURM_LOGS, "workers")
    os.makedirs(wdir, exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID", "nojob")
    RS.progress("driver start chain=%s job=%s device=%s results=%s" % (a.chain, job, a.device, RESULTS_DIR))
    done_groups = 0
    while True:
        if os.path.exists(os.path.join(RESULTS_DIR, "STOP")):
            break
        ids = RS.recorded_ids()
        cand = None
        for g in todo_groups(a.device, ids, a.only):
            if exhausted(g):
                record_failures(g, ids)
                continue
            if not state_ready(g) or not stable_ready(g):
                continue
            if claim(g, a.chain):
                cand = g
                break
        if cand is None:
            break
        left = a.guard_s - (time.time() - t_start) - MARGIN_S
        if left < 600:
            release(cand, "guard_exhausted_before_start")
            break
        g = cand
        log = os.path.join(wdir, "%s_%s.log" % (job, RS.safe_name(g["gid"])))
        cmd = [PY, os.path.join(HERE, "e2_worker.py"), "--group", g["gid"]]
        if GRID_OVERRIDE is not None:
            cmd += ["--grid-override", str(GRID_OVERRIDE)]
        print("== group %s  (guard left %.0f s)  log %s" % (g["gid"], left, log), flush=True)
        t0 = time.time()
        reason, rc = None, None
        with open(log, "a") as fh:
            try:
                p = subprocess.run(cmd, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT, timeout=left)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                reason = "timeout"
        dt = time.time() - t0
        ids = RS.recorded_ids()
        still = pending_entries(g, ids)
        if still:
            tail = ""
            try:
                tail = open(log, errors="replace").read()[-3000:]
            except Exception:
                pass
            if reason is None:
                reason = "rc=%s" % rc
            counts = not (reason == "timeout" and left < FULL_BUDGET_S)
            A = attempts(g)
            A["history"].append({"job": job, "rc": rc, "reason": reason, "wall_s": dt, "counted": counts,
                                 "tail": tail})
            if counts:
                A["n"] += 1
            _dump(os.path.join(ATTEMPTS_DIR, RS.safe_name(g["gid"]) + ".json"), A)
            RS.progress("group %s left %d unrecorded (%s, counted=%s)" % (g["gid"], len(still), reason, counts))
            release(g, reason)
            if reason == "timeout" and not counts:
                break                                   # our guard ran out: successor job continues
        else:
            release(g, "done")
        done_groups += 1
        if a.max_groups is not None and done_groups >= a.max_groups:
            break
    RS.progress("driver end chain=%s job=%s groups_run=%d" % (a.chain, job, done_groups))
    return 0


if __name__ == "__main__":
    sys.exit(main())
