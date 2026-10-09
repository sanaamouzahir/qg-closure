"""E8 resumable driver (copy of E7 e7_driver.py, sha in PROVENANCE.txt; names changed: e8_paths, e8_worker, E8_JOB_T0,
refresh = e8_report; STOP file = results/STOP; + --check-smoke).  E7: copy of E6b e6b_driver.py.  E6b resumable driver (copy of E6 e6_driver.py, itself a copy of E5's e5_driver.py, adapted: e6_paths/e6_worker, --gate-only, H8d refresh).
Pure python (no jax); runs inside a Slurm job (e8_chain.slurm).

    python e8_driver.py --guard-s 19800          # run unfinished, ready, unclaimed groups until the wall guard
    python e8_driver.py --remaining              # number of planned groups with unrecorded entries (+ blocked)
    python e8_driver.py --gate-only --guard-s 19800   # the gate job (GATE group only)

Each group runs `e8_worker.py` in a FRESH subprocess with a timeout = what is left of the guard.  Entries are recorded
by the worker the moment they are measured, so a killed worker loses at most the entry in flight.  A group whose worker
exits leaving entries unrecorded is retried once (MAX_ATTEMPTS = 2; an attempt counts only with >= FULL_BUDGET_S of
wall or a non-timeout exit); after the last attempt its unrecorded entries are recorded with status OOM / wall_limit /
error:worker_crash:<rc>.  The plan is re-read after every group (production appears after an explicit gate pass).
Two chains share the plan (I12): a group is taken only if no live job (squeue) holds a claim file for it; claim files
are never deleted (a finished group simply has no pending entries).  results/STOP stops the chain.
"""
import argparse
import glob
import importlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import e8_paths as P

MAX_ATTEMPTS = 2
FULL_BUDGET_S = 3.0 * 3600
MARGIN_S = 180
BLOCKED_SLEEP_S = 300
PY = sys.executable
JOB = os.environ.get("SLURM_JOB_ID", "local%d" % os.getpid())


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def progress(msg):
    os.makedirs(P.LOGS_DIR, exist_ok=True)
    with open(P.PROGRESS_LOG, "a") as fh:
        fh.write("%s [%s] %s\n" % (_now(), JOB, msg))
    print(msg, flush=True)


def pending(ents):
    return [e for e in ents if not os.path.exists(P.entry_path(e["entry_id"]))]


def attempts_path(g):
    return os.path.join(P.ATTEMPTS_DIR, P.safe_name(g) + ".json")


def attempts(g):
    try:
        return json.load(open(attempts_path(g)))
    except Exception:
        return {"n": 0, "history": []}


def save_attempts(g, A):
    os.makedirs(P.ATTEMPTS_DIR, exist_ok=True)
    tmp = attempts_path(g) + ".tmp.%d" % os.getpid()
    json.dump(A, open(tmp, "w"), indent=1)
    os.replace(tmp, attempts_path(g))


def live_jobs():
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"], capture_output=True,
                             text=True, timeout=60).stdout
        return set(x.strip() for x in out.split() if x.strip())
    except Exception:
        return None


def claim_files(g):
    return glob.glob(os.path.join(P.CLAIMS_DIR, P.safe_name(g) + "__*.claim"))


def claimed_by_other(g, live):
    for f in claim_files(g):
        j = os.path.basename(f).rsplit("__", 1)[1][:-len(".claim")]
        if j == JOB:
            continue
        if live is None or j in live:
            return j
    return None


def take_claim(g):
    os.makedirs(P.CLAIMS_DIR, exist_ok=True)
    p = os.path.join(P.CLAIMS_DIR, "%s__%s.claim" % (P.safe_name(g), JOB))
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, json.dumps({"job": JOB, "at": _now()}).encode())
        os.close(fd)
    except FileExistsError:
        pass
    time.sleep(2.0)                                     # race window: the lowest live job id keeps the group
    live = live_jobs()
    others = []
    for f in claim_files(g):
        j = os.path.basename(f).rsplit("__", 1)[1][:-len(".claim")]
        if j != JOB and (live is None or j in live):
            others.append(j)
    if any(_jkey(o) < _jkey(JOB) for o in others):
        return False
    return True


def _jkey(j):
    try:
        return (0, int(j))
    except ValueError:
        return (1, j)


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
        rec = {"entry": e, "row": {"status": st}, "extra": {"driver_failure": A}, "job_id": JOB,
               "finished_utc": _now(), "complete": True}
        p = P.entry_path(e["entry_id"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp.%d" % os.getpid()
        json.dump(rec, open(tmp, "w"), indent=1, default=str)
        os.replace(tmp, p)
        progress("%s %s (driver)" % (e["entry_id"], st))


def todo(checks=False, with_blocked=False):
    importlib.reload(P)                       # plan re-read before every group (production appears after the gate)
    plan, blocked = P.plan(return_blocked=True, gate_only=checks)
    T = [(g, p, ents) for g, p, ents in plan if pending(ents) and attempts(g)["n"] < MAX_ATTEMPTS]
    return (T, blocked) if with_blocked else T


def check_smoke():
    """Smoke pass (instructions: 'Must be finite with converging chord passes'): every smoke entry recorded with all
    steps finite, and in every step the residual norm decreases on every pass and ends below |G(u^0)|.  Capped steps
    are allowed (recorded) -- the smoke tests the code path, not the verdict.  Writes results/smoke/SMOKE_CHECK.json."""
    ents = P.entries_for("smoke")
    rep, ok = {}, True
    for e in ents:
        d = P.load_json(P.entry_path(e["entry_id"]))
        r = {"recorded": d is not None}
        if d is None:
            ok = False
            rep[e["entry_id"]] = r
            continue
        row = d.get("row", {})
        steps = row.get("steps") or []
        r["status"] = row.get("status")
        r["n_steps"] = len(steps)
        fin = len(steps) == int(e["nsteps"]) and all(s.get("finite") for s in steps)
        conv = True
        for s in steps:
            G = [x for x in (s.get("G_norms") or [])]
            if len(G) < 2 or not all(isinstance(x, (int, float)) for x in G):
                conv = False
                continue
            if not all(G[i + 1] < G[i] for i in range(len(G) - 1)) or not G[-1] < G[0]:
                conv = False
        r.update(finite=fin, converging=conv, capped=[s.get("capped") for s in steps],
                 G_over_G0=[s.get("G_final_over_G0") for s in steps], passes=[s.get("passes") for s in steps])
        ok = ok and fin and conv
        rep[e["entry_id"]] = r
    out = {"pass": bool(ok), "entries": rep, "at": _now()}
    os.makedirs(P.RESULTS_DIR, exist_ok=True)
    tmp = os.path.join(P.RESULTS_DIR, "SMOKE_CHECK.json.tmp")
    json.dump(out, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(P.RESULTS_DIR, "SMOKE_CHECK.json"))
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


def d2_check():
    """D2 condition: if arm b or c met the 1e-6 clause on >= 8 of 10 steps at blast 64^3 M = 5, write
    results/d2/RUN_128 (adds the 128^3 M = 10 cell to the d2 plan).  Exit 0 if the file was written now."""
    d = P.load_json(P.entry_path("E8D2|B2_64|x5|chord-refresh|n10"))
    if d is None:
        return 2
    n = d["row"].get("met_1e-6_per_arm") or {}
    go = max(n.get("b", 0), n.get("c", 0)) >= 8
    print("d2 64^3 met_1e-6 per arm:", n, "-> run 128^3:", go)
    if go:
        os.makedirs(os.path.join(P.E8, "results", "d2"), exist_ok=True)
        with open(os.path.join(P.E8, "results", "d2", "RUN_128"), "w") as fh:
            fh.write(json.dumps({"met_1e-6_per_arm": n, "at": _now()}))
        return 0
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard-s", type=float, default=19800.0)
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--gate-only", dest="checks", action="store_true")
    ap.add_argument("--check-smoke", action="store_true")
    ap.add_argument("--d2-check", action="store_true")
    a = ap.parse_args()
    if a.check_smoke:
        return check_smoke()
    if a.d2_check:
        return d2_check()
    if a.remaining:
        T, blocked = todo(a.checks, with_blocked=True)
        print(len(T) + blocked)
        return 0
    t_start = float(os.environ.get("E8_JOB_T0", time.time()))
    deadline = t_start + a.guard_s
    os.makedirs(os.path.join(P.LOGS_DIR, "slurm", "workers"), exist_ok=True)
    os.makedirs(P.HIST_DIR, exist_ok=True)                                     # H8(a)
    while True:
        if os.path.exists(P.STOP_FILE):
            progress("STOP file present: driver exits")
            break
        left = deadline - time.time() - MARGIN_S
        if left < 600:
            progress("guard: %.0f s left, driver exits" % left)
            break
        T, blocked = todo(a.checks, with_blocked=True)
        if not T and not blocked:
            progress("nothing left in the plan: driver exits")
            break
        if not T:
            progress("%d dependent groups wait for upstream groups (another chain): sleeping %d s" %
                     (blocked, BLOCKED_SLEEP_S))
            time.sleep(BLOCKED_SLEEP_S)
            continue
        live = live_jobs()
        pick = None
        for g, params, ents in T:
            if claimed_by_other(g, live):
                continue
            if take_claim(g):
                pick = (g, params, ents)
                break
        if pick is None:
            progress("all %d remaining groups are claimed by live jobs or blocked: sleeping %d s" % (len(T), BLOCKED_SLEEP_S))
            time.sleep(BLOCKED_SLEEP_S)
            continue
        g, params, ents = pick
        log = os.path.join(P.LOGS_DIR, "slurm", "workers", "%s.%s.log" % (P.safe_name(g), JOB))
        progress("group %s start (%d pending entries, timeout %.0f s, log %s)" % (g, len(pending(ents)), left, log))
        t0 = time.time()
        reason = None
        cmd = [PY, "e8_worker.py", "--group", g]
        with open(log, "a") as fh:
            try:
                rc = subprocess.run(cmd, cwd=P.HERE, stdout=fh, stderr=subprocess.STDOUT, timeout=left).returncode
                reason = "rc%d" % rc
            except subprocess.TimeoutExpired:
                reason = "timeout"
        dt = time.time() - t0
        left_ents = pending(ents)
        progress("group %s end: %s, %.0f s, %d entries still unrecorded" % (g, reason, dt, len(left_ents)))
        for mod in ("e8_report",):                            # H8(d): refresh after EVERY group
            try:
                M = importlib.import_module(mod)
                importlib.reload(M)
                M.write(job=JOB, group=g, event="group end")
            except Exception as ex:
                progress("%s refresh failed: %s" % (mod, ex))
        if left_ents:
            A = attempts(g)
            try:
                tail = open(log).read()[-4000:]
            except Exception:
                tail = ""
            counted = (left >= FULL_BUDGET_S) or reason != "timeout"
            A["history"].append({"job": JOB, "reason": reason, "wall_s": dt, "budget_s": left, "counted": counted,
                                 "tail": tail[-1500:], "at": _now()})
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
