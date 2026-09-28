"""E4 resumable driver (copy of E2's e2_driver.py, sha f2d3416a..., adapted).  Pure python (no jax); runs inside a
Slurm job (e4_chain.slurm).

    python e4_driver.py --chain A --device gpu --guard-s 19800        # measure until the wall guard
    python e4_driver.py --device gpu --remaining                      # print #ready groups still to do

Walks the plan in priority order.  For each group with unrecorded entries that is READY (its state verified or it
is a build group; every gate entry in group["requires"] recorded with pass True) and that no live job has claimed,
it claims the group and runs `e4_worker.py --group <gid>` in a FRESH subprocess, with a timeout = what is left of
the 5.5 h guard.  Every entry is recorded by the worker as soon as it is measured.
Failures are results (E2 rules): a group whose worker exits leaving entries unrecorded is retried once more
(MAX_ATTEMPTS = 2, counted only when the worker had the budget it needed); after the last attempt its unrecorded
entries are recorded with status OOM / wall_limit / error:worker_crash:<reason>.  Groups on an E4-built state whose
build entry is recorded non-ok get error:state_not_verified.  A FAILED gate BLOCKS its groups (never run, never
recorded; listed as blocked in logs/status.json and progress.log) -- the supervisor decides.
Two chains (A, B) may run at once; claims keep them apart.  results/STOP stops the chain; results/HOLD lists gid
prefixes not to run.  logs/status.json is rewritten after every group.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from collections import Counter, defaultdict

from e4_paths import (HERE, ATTEMPTS_DIR, CLAIMS_DIR, RESULTS_DIR, SLURM_LOGS, STATUS_FILE, all_states, state_files,
                      accepted_states, state_id)
from e4_plan import build_plan
import e4_results as RS

MAX_ATTEMPTS = 2
FULL_BUDGET_S = 5.0 * 3600
MARGIN_S = 180
PY = sys.executable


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
        return True


def build_entry_id(g):
    s, n = g["params"].get("state"), g["params"].get("grid")
    L = g["entries"][0]["launch"]
    return "%s|STATE|%s|%d|-|on|build|-" % (L, s, n)


def state_status(g):
    """'ready' | 'wait' | 'failed' for the group's state."""
    if g["params"].get("build"):
        return "ready"
    s, n = g["params"].get("state"), g["params"].get("grid")
    S = all_states()
    if s is None or s not in S:
        return "ready"
    m = _load(state_files(s, n)["meta"], {})
    if m.get("verified") is True or (m and state_id(s, n) in accepted_states()):
        return "ready"
    if S[s]["source"] != "e2":
        for L in ("L4", "L7"):
            r = RS.load_entry("%s|STATE|%s|%d|-|on|build|-" % (L, s, n))
            if r is not None and r["row"]["status"] != "ok":
                return "failed"
    return "wait"


def gate_status(g):
    """'ready' | 'wait' | 'blocked:<eid>'."""
    for eid in g["requires"]:
        r = RS.load_entry(eid)
        if r is None:
            return "wait"
        if not (r["row"].get("status") == "ok" and (r["row"].get("count_detail") or {}).get("pass") is True):
            return "blocked:%s" % eid
    return "ready"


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
    try:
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
    time.sleep(2.0)
    c = _load(p, {})
    return c.get("job") == me


def release(g, how):
    p = os.path.join(CLAIMS_DIR, RS.safe_name(g["gid"]) + ".json")
    c = _load(p, {})
    c.update(status="released", released=time.strftime("%Y-%m-%dT%H:%M:%S"), how=how)
    _dump(p, c)
    lk = p + ".lock"
    if os.path.exists(lk):
        with open(lk, "w") as fh:
            fh.write("{}")


def exhausted(g):
    return attempts(g)["n"] >= MAX_ATTEMPTS


def record_failures(g, ids, status=None):
    A = attempts(g)
    if status is None:
        last = A["history"][-1] if A["history"] else {}
        reason = last.get("reason", "unknown")
        tail = last.get("tail", "")
        if reason == "timeout":
            status = "wall_limit"
        elif "RESOURCE_EXHAUSTED" in tail or "out of memory" in tail.lower():
            status = "OOM"
        else:
            status = "error:worker_crash:%s" % reason
    for e in pending_entries(g, ids):
        RS.record_entry(e, {"status": status}, {"driver_failure": A})


def held_prefixes():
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
        if pending_entries(g, ids):
            out.append(g)
    return out


def write_status(chain, job, current=None, note=None):
    """logs/status.json: per launch planned / recorded / statuses, blocked + waiting groups, running claims."""
    try:
        ids = RS.recorded_ids()
        plan = build_plan()
        per = defaultdict(lambda: {"planned": 0, "recorded": 0, "status": Counter()})
        blocked, waiting = [], 0
        for g in plan:
            for e in g["entries"]:
                L = e["launch"]
                per[L]["planned"] += 1
                if RS.is_recorded_fast(e["entry_id"], ids):
                    per[L]["recorded"] += 1
                    try:
                        st = json.load(open(RS.entry_path(e["entry_id"])))["row"]["status"]
                    except Exception:
                        st = "unreadable"
                    per[L]["status"][st.split(":")[0] if st.startswith("error") else st] += 1
            if pending_entries(g, ids):
                gs = gate_status(g)
                if gs.startswith("blocked"):
                    blocked.append([g["gid"], gs])
                elif state_status(g) == "failed":
                    blocked.append([g["gid"], "state build not verified"])
                elif gs == "wait" or state_status(g) == "wait":
                    waiting += 1
        act = []
        if os.path.isdir(CLAIMS_DIR):
            for fn in os.listdir(CLAIMS_DIR):
                if fn.endswith(".json"):
                    c = _load(os.path.join(CLAIMS_DIR, fn), {})
                    if c.get("status") == "active":
                        act.append([fn[:-5], c.get("job"), c.get("started")])
        _dump(STATUS_FILE, {"updated": time.strftime("%Y-%m-%dT%H:%M:%S"), "writer": {"chain": chain, "job": job},
                            "current_group": current, "note": note,
                            "launches": {L: {"planned": v["planned"], "recorded": v["recorded"],
                                             "status": dict(v["status"])} for L, v in sorted(per.items())},
                            "blocked_groups": blocked, "groups_waiting_on_gate_or_state": waiting,
                            "active_claims": act})
    except Exception as ex:          # the status file must never stop the chain
        RS.progress("status.json write failed: %s" % ex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", default="A")
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--guard-s", type=float, default=19800.0)
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--max-groups", type=int, default=None)
    a = ap.parse_args()
    t_start = float(os.environ.get("E4_JOB_T0", time.time()))
    ids = RS.recorded_ids()
    if a.remaining:
        n = sum(1 for g in todo_groups(a.device, ids, a.only)
                if state_status(g) == "ready" and gate_status(g) == "ready")
        print(n)
        return 0
    if os.path.exists(os.path.join(RESULTS_DIR, "STOP")):
        print("== STOP file present; exiting", flush=True)
        return 0
    wdir = os.path.join(SLURM_LOGS, "workers")
    os.makedirs(wdir, exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID", "nojob")
    RS.progress("driver start chain=%s job=%s device=%s results=%s" % (a.chain, job, a.device, RESULTS_DIR))
    write_status(a.chain, job, note="driver start")
    done_groups = 0
    reported_blocked = set()
    while True:
        if os.path.exists(os.path.join(RESULTS_DIR, "STOP")):
            break
        ids = RS.recorded_ids()
        cand = None
        for g in todo_groups(a.device, ids, a.only):
            if exhausted(g):
                record_failures(g, ids)
                continue
            ss = state_status(g)
            if ss == "failed":          # E4 change: a failed build BLOCKS its groups (supervisor/coordinator decide)
                if g["gid"] not in reported_blocked:
                    RS.progress("BLOCKED group %s (state build not verified)" % g["gid"])
                    reported_blocked.add(g["gid"])
                continue
            gs = gate_status(g)
            if gs.startswith("blocked"):
                if g["gid"] not in reported_blocked:
                    RS.progress("BLOCKED group %s (%s)" % (g["gid"], gs))
                    reported_blocked.add(g["gid"])
                continue
            if ss != "ready" or gs != "ready":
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
        cmd = [PY, os.path.join(HERE, "e4_worker.py"), "--group", g["gid"]]
        print("== group %s  (guard left %.0f s)  log %s" % (g["gid"], left, log), flush=True)
        write_status(a.chain, job, current=g["gid"])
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
                break
        else:
            release(g, "done")
            RS.progress("group %s done in %.0f s" % (g["gid"], dt))
        done_groups += 1
        write_status(a.chain, job)
        if a.max_groups is not None and done_groups >= a.max_groups:
            break
    RS.progress("driver end chain=%s job=%s groups_run=%d" % (a.chain, job, done_groups))
    write_status(a.chain, job, note="driver end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
