"""E5-E5f program STATUS.md (E5e F7).  Pure python; called by the driver after every group and by the chain at job end.

    python e5_status.py            # rewrite results STATUS.md now
"""
import glob
import json
import os
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone

import e5_paths as P


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def collect():
    dirs = {"E5": P.ENTRIES_DIR}
    for k, d in P.PROG_RESULTS.items():
        dirs[k] = os.path.join(d, "entries")
    counts = defaultdict(Counter)
    latest = []
    for prog, d in dirs.items():
        for f in glob.glob(os.path.join(d, "*.json")):
            try:
                r = json.load(open(f))
            except Exception:
                counts[prog]["unreadable"] += 1
                continue
            st = str(r.get("row", {}).get("status"))
            counts[prog][st.split(":")[0] if st.startswith("not_run") else st] += 1
            latest.append((r.get("finished_utc") or "", r.get("job_id"), r["entry"]["entry_id"], st))
    latest.sort()
    return counts, latest[-15:]


def write(job=None, group=None, event=None):
    counts, latest = collect()
    try:
        pl, blocked = P.plan(return_blocked=True)
        pend = [(g, sum(1 for e in ents if not os.path.exists(P.entry_path(e["entry_id"]))))
                for g, _, ents in pl]
        pend = [(g, n) for g, n in pend if n > 0]
    except Exception as ex:
        pl, blocked, pend = [], -1, [("plan error", str(ex)[:200])]
    try:
        sq = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i %j %T %M %R"],
                            capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as ex:
        sq = "squeue unavailable: %s" % ex
    lines = ["# E5-E5f program status", "", "Updated %s (job %s; %s %s)." % (_now(), job, event or "", group or ""), "",
             "## Entry status counts per program", "", "| program | " + " | ".join(
                 ["ok", "pass", "fail", "not_converged", "nonfinite", "OOM", "wall_limit", "not_run", "other"]) + " |",
             "|---|" + "---|" * 9]
    for prog in ("E5", "E5b", "E5c", "E5d", "E5e", "E5f"):
        c = counts.get(prog, Counter())
        known = ("ok", "pass", "fail", "not_converged", "nonfinite", "OOM", "wall_limit", "not_run")
        other = sum(v for k, v in c.items() if k not in known)
        lines.append("| %s | " % prog + " | ".join(str(c.get(k, 0)) for k in known) + " | %d |" % other)
    lines += ["", "## Queue", "", "Planned groups with unrecorded entries: %d; dependent groups not yet planned: %s." %
              (len(pend), blocked), ""]
    for g, n in pend[:25]:
        lines.append("- %s: %s entries pending" % (g, n))
    lines += ["", "## Slurm", "", "```", sq, "```", "", "## Latest recorded entries", ""]
    for t, j, eid, st in latest:
        lines.append("- %s [%s] %s: %s" % (t, j, eid, st))
    out = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(P.STATUS_FILE), exist_ok=True)
    tmp = P.STATUS_FILE + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        fh.write(out)
    os.replace(tmp, P.STATUS_FILE)
    return P.STATUS_FILE


if __name__ == "__main__":
    print(write(job=os.environ.get("SLURM_JOB_ID"), event="manual"))
