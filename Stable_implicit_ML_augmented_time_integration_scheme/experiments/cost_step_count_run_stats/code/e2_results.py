"""E2 results store.  Pure python (no jax): the driver, the status script and the assembler use it on any node.

Canonical store: results/entries/<safe entry id>.json, one file per finished entry, written atomically
(tmp + os.replace) the moment the entry is measured (spec 2: a crash loses at most one entry).  Each record
also appends one line to results/results.csv (under an exclusive flock, header written once) and one line to
logs/progress.log.  An entry is "recorded" iff its json exists; the driver/worker skip recorded entries.
results.json / results.csv (rebuilt, ordered) / eigs.json / checks.json / env.json are assembled from the
entry files by e2_assemble.py.

results.csv columns = spec section 8, in its order, then three bookkeeping columns (entry_id, job_id,
finished_utc).  status in {ok, OOM, not_converged, nonfinite, wall_limit} plus error:<type>:<msg> for
crashes that are none of those (the E1 convention; listed in the report).
"""
import csv
import fcntl
import io
import json
import os
import re
import time
from datetime import datetime, timezone

from e2_paths import ENTRIES_DIR, RESULTS_CSV, PROGRESS_LOG, RESULTS_DIR, LOGS_DIR

CSV_COLUMNS = ["state", "grid", "term_set", "limiters", "measurement", "variant", "h_mult", "z_L",
               "mean_ms", "std_ms", "min_ms", "compile_s", "peak_mem_GB", "ratio_to_f", "count",
               "count_detail", "status", "entry_id", "job_id", "finished_utc", "jvp_rule"]
# jvp_rule (stock_jvp | stable_tangent | none): read at record time from the residuals actually built in the
# process (JVP_RULE_HOOK = e2_wrapper.jvp_rule_in_effect, installed by e2_worker for GPU groups); never
# inferred from the plan.  Entries recorded before this column existed were measured by code that had no
# stable-tangent path (deploy before 2026-09-26); e2_assemble labels them stock_jvp with that provenance.
JVP_RULE_HOOK = None
STABLE_SUFFIX = "_stable_tangent"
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
    """entry: the plan entry (e2_plan.entry); row: the CSV fields measured (mean_ms, count, status, ...);
    extra: everything else for results.json (raw timings, residual histories, eigenvalues, check details).
    Refuses to overwrite a recorded entry unless overwrite=True (never used by the driver)."""
    eid = entry["entry_id"]
    p = entry_path(eid)
    if os.path.exists(p) and not overwrite:
        raise FileExistsError("entry already recorded: %s" % eid)
    st = row.get("status")
    assert st in STATUSES or (isinstance(st, str) and st.startswith("error:")), st
    full = {c: None for c in CSV_COLUMNS}
    for k in ("state", "grid", "term_set", "limiters", "measurement", "variant", "h_mult"):
        full[k] = entry[k]
    full["variant"] = entry.get("variant_full", entry["variant"])   # e2_worker strips the suffix for modules
    full.update({k: v for k, v in row.items() if k in CSV_COLUMNS})
    if JVP_RULE_HOOK is not None:
        full["jvp_rule"] = JVP_RULE_HOOK()
        want = "stable_tangent" if str(full["variant"]).endswith(STABLE_SUFFIX) else "stock_jvp"
        # M0 compares both rules in one process by design (jvp_rule = mixed there)
        if entry["measurement"] != "M0" and full["jvp_rule"] not in (want, "none") and full["status"] == "ok":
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
    _append_locked(RESULTS_CSV, csv_line(full), header=",".join(CSV_COLUMNS) + "\n")
    progress("%s %s" % (eid, full["status"]))
    return rec


def recorded_ids():
    if not os.path.isdir(ENTRIES_DIR):
        return set()
    out = set()
    for fn in os.listdir(ENTRIES_DIR):
        if fn.endswith(".json"):
            out.add(fn[:-5])
    return out


def is_recorded_fast(entry_id: str, ids: set) -> bool:
    return safe_name(entry_id) in ids
