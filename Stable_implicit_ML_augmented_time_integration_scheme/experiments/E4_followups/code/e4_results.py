"""E4 results store (copy of E2's e2_results.py, sha 7ce2b353..., adapted).  Pure python (no jax).

Canonical store: results/<launch>/entries/<safe entry id>.json, one file per finished entry, written atomically the
moment the entry is measured (a crash loses at most one entry).  Each record also appends one line to
results/<launch>/results.csv (flock, header once) and one line to logs/progress.log.  An entry is "recorded" iff
its json exists; the driver/worker skip recorded entries.

Entry id = launch|measurement|state|grid|term_set|limiters|variant|h_mult.  The launch (L1..L7) is the first field.
results.csv columns = E2's (spec section 8 order + bookkeeping) with the launch column first; launch-specific
columns (the new columns named in E4_SPEC) are expanded from count_detail by e4_assemble.py.
statuses: ok, OOM, not_converged, nonfinite, wall_limit (+ error:<type>:<msg> for crashes, listed in the report).
"""
import csv
import fcntl
import io
import json
import os
import re
from datetime import datetime, timezone

from e4_paths import RESULTS_DIR, PROGRESS_LOG, LOGS_DIR, LAUNCHES

CSV_COLUMNS = ["launch", "state", "grid", "term_set", "limiters", "measurement", "variant", "h_mult", "z_L",
               "mean_ms", "std_ms", "min_ms", "compile_s", "peak_mem_GB", "ratio_to_f", "count",
               "count_detail", "status", "entry_id", "job_id", "finished_utc", "jvp_rule"]
JVP_RULE_HOOK = None
STABLE_SUFFIX = "_stable_tangent"
STATUSES = ("ok", "OOM", "not_converged", "nonfinite", "wall_limit")


def safe_name(entry_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._=+-]", "_", entry_id.replace("|", "__"))


def launch_of(entry_id: str) -> str:
    L = entry_id.split("|")[0]
    assert L in LAUNCHES, entry_id
    return L


def entries_dir(launch: str) -> str:
    return os.path.join(RESULTS_DIR, launch, "entries")


def entry_path(entry_id: str) -> str:
    return os.path.join(entries_dir(launch_of(entry_id)), safe_name(entry_id) + ".json")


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
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            if header is not None and fh.tell() == 0 and os.path.getsize(path) == 0:
                fh.write(header)
            fh.write(text)
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def progress(msg: str):
    os.makedirs(LOGS_DIR, exist_ok=True)
    _append_locked(PROGRESS_LOG, "%s %s\n" % (_now(), msg))


def record_entry(entry: dict, row: dict, extra: dict = None, overwrite: bool = False):
    """entry: the plan entry; row: measured CSV fields; extra: everything else (histories, checks).
    Refuses to overwrite a recorded entry unless overwrite=True (never used by the driver)."""
    eid = entry["entry_id"]
    p = entry_path(eid)
    if os.path.exists(p) and not overwrite:
        raise FileExistsError("entry already recorded: %s" % eid)
    st = row.get("status")
    assert st in STATUSES or (isinstance(st, str) and st.startswith("error:")), st
    full = {c: None for c in CSV_COLUMNS}
    for k in ("launch", "state", "grid", "term_set", "limiters", "measurement", "variant", "h_mult"):
        full[k] = entry[k]
    full["variant"] = entry.get("variant_full", entry["variant"])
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
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    _append_locked(os.path.join(RESULTS_DIR, full["launch"], "results.csv"), csv_line(full),
                   header=",".join(CSV_COLUMNS) + "\n")
    progress("%s %s" % (eid, full["status"]))
    return rec


def recorded_ids():
    out = set()
    for L in LAUNCHES:
        d = entries_dir(L)
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if fn.endswith(".json"):
                    out.add(fn[:-5])
    return out


def is_recorded_fast(entry_id: str, ids: set) -> bool:
    return safe_name(entry_id) in ids


def check_passed(entry_id: str) -> bool:
    """A gate entry passed: recorded, status ok, count_detail.pass is True."""
    r = load_entry(entry_id)
    return bool(r and r["row"].get("status") == "ok" and (r["row"].get("count_detail") or {}).get("pass") is True)
