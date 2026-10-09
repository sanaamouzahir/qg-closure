"""KB results store (copy of E4's e4_results.py, sha ec8fdc34..., itself a copy of E2's e2_results.py; single launch).
Pure python (no jax).

Canonical store: results/entries/<safe entry id>.json, one file per finished entry, written atomically the moment the
entry is measured.  Each record also appends one line to results/results.csv (flock, header once) and one line to
logs/progress.log.  An entry is "recorded" iff its json exists; the driver/worker skip recorded entries.
statuses: ok, OOM, not_converged, nonfinite, wall_limit (+ error:<type>:<msg> for crashes).
"""
import csv
try:
    import fcntl
except ImportError:          # laptop-side report assembly only (no locking needed)
    fcntl = None
import io
import json
import os
import re
from datetime import datetime, timezone

from kb_paths import RESULTS_DIR, ENTRIES_DIR, PROGRESS_LOG, LOGS_DIR

CSV_COLUMNS = ["op", "state", "grid", "solver", "restart", "tol", "h_mult", "status", "its", "matvecs", "cycles",
               "wall_ms_per_solve", "wall_ms_per_solve_std", "wall_ms_per_solve_min", "wall_ms_per_it",
               "overhead_ms_per_it", "t_op_ms", "true_residual", "peak_mem_GB", "n_timed", "compile_s",
               "operator_mode", "count_detail", "entry_id", "job_id", "finished_utc", "jvp_rule"]
JVP_RULE_HOOK = None
STATUSES = ("ok", "OOM", "not_converged", "nonfinite", "wall_limit")


def safe_name(entry_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._=+-]", "_", entry_id.replace("|", "__"))


def entry_path(entry_id: str) -> str:
    return os.path.join(ENTRIES_DIR, safe_name(entry_id) + ".json")


def is_recorded(entry_id: str) -> bool:
    return os.path.exists(entry_path(entry_id))


def load_entry(entry_id: str):
    p = entry_path(entry_id)
    return json.load(open(p)) if os.path.exists(p) else None


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "%.10g" % v
    if isinstance(v, (dict, list)):
        return json.dumps(v, separators=(",", ":"), default=str)
    return str(v)


def csv_line(row: dict) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow([_fmt(row.get(c)) for c in CSV_COLUMNS])
    return buf.getvalue()


def _append_locked(path: str, text: str, header: str = None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        if fcntl is not None:
            fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            if header is not None and fh.tell() == 0 and os.path.getsize(path) == 0:
                fh.write(header)
            fh.write(text)
            fh.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(fh, fcntl.LOCK_UN)


def progress(msg: str):
    os.makedirs(LOGS_DIR, exist_ok=True)
    _append_locked(PROGRESS_LOG, "%s %s\n" % (_now(), msg))


def record_entry(entry: dict, row: dict, extra: dict = None, overwrite: bool = False):
    eid = entry["entry_id"]
    p = entry_path(eid)
    if os.path.exists(p) and not overwrite:
        raise FileExistsError("entry already recorded: %s" % eid)
    st = row.get("status")
    assert st in STATUSES or (isinstance(st, str) and st.startswith("error:")), st
    full = {c: None for c in CSV_COLUMNS}
    for k in ("op", "state", "grid", "solver", "restart", "tol", "h_mult"):
        full[k] = entry[k]
    full.update({k: v for k, v in row.items() if k in CSV_COLUMNS})
    if JVP_RULE_HOOK is not None:
        full["jvp_rule"] = JVP_RULE_HOOK()
        want = entry.get("jvp_rule_expected")
        if want and full["jvp_rule"] not in (want, "none") and full["status"] == "ok":
            full["status"] = "error:jvp_rule_mismatch:%s" % full["jvp_rule"]
    full["entry_id"] = eid
    full["job_id"] = os.environ.get("SLURM_JOB_ID")
    full["finished_utc"] = _now()
    rec = {"row": full, "entry": dict(entry), "extra": extra or {}}
    os.makedirs(ENTRIES_DIR, exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    _append_locked(os.path.join(RESULTS_DIR, "results.csv"), csv_line(full), header=",".join(CSV_COLUMNS) + "\n")
    progress("%s %s" % (eid, full["status"]))
    return rec


def recorded_ids():
    out = set()
    if os.path.isdir(ENTRIES_DIR):
        for fn in os.listdir(ENTRIES_DIR):
            if fn.endswith(".json"):
                out.add(fn[:-5])
    return out


def is_recorded_fast(entry_id: str, ids: set) -> bool:
    return safe_name(entry_id) in ids


def check_passed(entry_id: str) -> bool:
    r = load_entry(entry_id)
    return bool(r and r["row"].get("status") == "ok" and (r["row"].get("count_detail") or {}).get("pass") is True)
