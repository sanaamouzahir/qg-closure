"""E6b STATUS.md (copy of E6 e6_status.py) (results/STATUS.md).  Pure python; called by the driver after every group (H8d), by the keeper and by
the chain at job end.      python e6b_status.py
Per entry: job, state (status), start and end time (spec 1); plus counts, the queue and squeue."""
import glob
import json
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone, timedelta

import e6b_paths as P


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def collect():
    rows = []
    for f in glob.glob(os.path.join(P.ENTRIES_DIR, "*.json")):
        try:
            r = json.load(open(f))
        except Exception:
            rows.append(("", "?", os.path.basename(f), "unreadable", None))
            continue
        st = str(r.get("row", {}).get("status"))
        end = r.get("finished_utc") or ""
        wall = r.get("row", {}).get("entry_wall_s")
        start = ""
        try:
            if end and wall is not None:
                start = (datetime.fromisoformat(end) - timedelta(seconds=float(wall))).isoformat(timespec="seconds")
        except Exception:
            pass
        rows.append((end, r.get("job_id"), r["entry"]["entry_id"], st, start))
    rows.sort()
    return rows


def write(job=None, group=None, event=None):
    rows = collect()
    cnt = Counter()
    for _, _, eid, st, _ in rows:
        stage = eid.split("|")[0]
        cnt[(stage, st.split(":")[0] if st.startswith(("not_run", "error")) else st)] += 1
    try:
        pl, blocked = P.plan(return_blocked=True)
        pend = [(g, sum(1 for e in ents if not os.path.exists(P.entry_path(e["entry_id"])))) for g, _, ents in pl]
        pend = [(g, n) for g, n in pend if n > 0]
    except Exception as ex:
        blocked, pend = -1, [("plan error", str(ex)[:200])]
    try:
        sq = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i %j %T %M %R"],
                            capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as ex:
        sq = "squeue unavailable: %s" % ex
    L = ["# E6b status (stabilised step: SBDF2 predictor + constant top-rung weight)", "", "Updated %s (job %s; %s %s)." % (_now(), job, event or "", group or ""),
         "", "Gate verdict: %s; failures: %s; E6 remaining groups: %s" % (P.gate_verdict(), P.gate_failures(), P.e6_remaining()), "",
         ("PAUSED (J10): unrun J9 groups marked paused_J10 (not failures): %s" % P.paused_j10()) if os.path.exists(P.PAUSE_J10) else "Not paused.", "", "## Entry counts by stage and status", "",
         "| stage | status | n |", "|---|---|---|"]
    for (stg, st), n in sorted(cnt.items()):
        L.append("| %s | %s | %d |" % (stg, st, n))
    L += ["", "## Queue", "", "Planned groups with unrecorded entries: %d; groups waiting on a check: %s." %
          (len(pend), blocked), ""]
    for g, n in pend[:40]:
        L.append("- %s: %s entries pending" % (g, n))
    L += ["", "## Slurm", "", "```", sq or "(no jobs)", "```", "", "## Entries (job, status, start, end)", "",
          "| entry | job | status | start (UTC) | end (UTC) |", "|---|---|---|---|---|"]
    for end, j, eid, st, start in rows:
        L.append("| %s | %s | %s | %s | %s |" % (eid, j, st, start, end))
    out = "\n".join(L) + "\n"
    os.makedirs(os.path.dirname(P.STATUS_FILE), exist_ok=True)
    tmp = P.STATUS_FILE + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        fh.write(out)
    os.replace(tmp, P.STATUS_FILE)
    return P.STATUS_FILE


if __name__ == "__main__":
    print(write(job=os.environ.get("SLURM_JOB_ID"), event="manual"))
