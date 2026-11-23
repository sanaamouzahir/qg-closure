"""v2_budget.py -- the scratch byte-budget guard for stage-B generation (job 30153455, 23 Nov: B_gen hit the per-user
/orcd/scratch quota, Errno 122, mid-task; the quota is NOT queryable on ORCD: /orcd/scratch is NFS4, `quota` lists /home
only and statvfs reports the whole 294 T filesystem).  So the guard is a BUDGET from main's confirmed free-space figure:

  cap_bytes = bytes(RUN/data*) at budget time + (V2_GEN_FREE_GB - V2_GEN_MARGIN_GB) * 1e9

set once per job by v2_job.pack (RUN/gen_budget.json; kept across requeues of the SAME job and the same figures).  Every
v2_stageb gen task checks it at start and before each step's writes (need = the step file + its records, measured from
the arrays about to be written); a task that would cross the cap writes nothing more, records budget_stop in its
gen_stat and exits 8 -- v2_job.stat_ok treats it as NOT done, so the rerun regenerates it.  A real quota OSError
(EDQUOT / ENOSPC) is caught the same way.  Up to 9 tasks check concurrently: the overshoot is bounded by 9 x one step
(~0.5 GB at 64^3 float64), far inside the default 50 GB margin.  Nothing is ever deleted."""
import errno
import json
import os
import time

BUDGET_FILE = "gen_budget.json"
DEFAULT_MARGIN_GB = 50.0
RC_BUDGET = 8                      # v2_stageb gen's own exit code: stopped by the budget (nothing more written)


class BudgetStop(Exception):
    def __init__(self, info):
        Exception.__init__(self, "byte budget: %s" % info.get("why"))
        self.info = info


def is_quota_error(ex):
    return isinstance(ex, OSError) and getattr(ex, "errno", None) in (errno.EDQUOT, errno.ENOSPC)


def run_bytes(run):
    """bytes of every file under RUN/data* (data_r0, data_r1, ..., data_smoke): what generation writes"""
    tot = 0
    for d in sorted(os.listdir(run)):
        p = os.path.join(run, d)
        if not (d.startswith("data") and os.path.isdir(p)):
            continue
        for root, _, files in os.walk(p):
            for f in files:
                try:
                    tot += os.lstat(os.path.join(root, f)).st_size
                except OSError:
                    pass
    return tot


def set_budget(run, free_gb, margin_gb=DEFAULT_MARGIN_GB):
    """write (or keep, on a requeue of the same job with the same figures) RUN/gen_budget.json; returns the budget dict"""
    free_gb, margin_gb = float(free_gb), float(margin_gb)
    if free_gb - margin_gb <= 0:
        raise ValueError("free %.1f GB <= margin %.1f GB: no room to generate" % (free_gb, margin_gb))
    path = os.path.join(run, BUDGET_FILE)
    job = os.environ.get("SLURM_JOB_ID", "local")
    if os.path.isfile(path):
        try:
            old = json.load(open(path))
        except (OSError, ValueError):
            old = {}
        if old.get("job") == job and old.get("free_gb") == free_gb and old.get("margin_gb") == margin_gb:
            return old
    base = run_bytes(run)
    b = dict(job=job, free_gb=free_gb, margin_gb=margin_gb, base_bytes=base,
             cap_bytes=int(base + (free_gb - margin_gb) * 1e9), set_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(b, fh, indent=1)
    os.replace(tmp, path)
    return b


def load(run):
    path = os.path.join(run, BUDGET_FILE)
    return json.load(open(path)) if os.path.isfile(path) else None


def check(run, need_bytes):
    """(ok, info): ok when no budget is set (smoke paths) or bytes now + need <= cap"""
    b = load(run)
    if b is None:
        return True, dict(why="no budget set")
    now = run_bytes(run)
    info = dict(now_bytes=now, need_bytes=int(need_bytes), cap_bytes=int(b["cap_bytes"]), free_gb=b["free_gb"],
                margin_gb=b["margin_gb"])
    if now + need_bytes > b["cap_bytes"]:
        info["why"] = "would cross the cap (%.1f GB now + %.2f GB > %.1f GB)" % (now / 1e9, need_bytes / 1e9,
                                                                               b["cap_bytes"] / 1e9)
        return False, info
    info["why"] = "ok"
    return True, info


def require(run, need_bytes):
    ok, info = check(run, need_bytes)
    if not ok:
        raise BudgetStop(info)
    return info


def run_of(data):
    """the RUN folder of a generation data dir (RUN/data_r0 -> RUN)"""
    return os.path.dirname(os.path.abspath(data))
