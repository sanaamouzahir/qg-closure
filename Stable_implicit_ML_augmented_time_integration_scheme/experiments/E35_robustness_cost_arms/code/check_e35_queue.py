#!/usr/bin/env python3
"""Static check of the E35 laptop queue against the laptop RAM rule (machine check, 2026-10-15 incident, LOG [INCIDENT] 23:20).

Rule: an item may start on the laptop only when MemAvailable >= need + 1.5 GB, under a MemoryMax cap.  An item whose
need exceeds MemTotal - 1.5 GB can therefore never be admitted and must be held (#HELD_ORCD ...) or parked on ORCD.
need_MB = max(1536, est_gb * 1024), as in e35_queue_wsl_v3/v4.sh.

Checks
  queue  : every PENDING item (not commented, not rc=0 in queue_E35.done, not in queue_E35.failed, not MOVED_TO_ORCD)
           with need_MB + margin > MemTotal_MB -> VIOLATION.  Malformed lines -> VIOLATION.
  measured (optional, --peak TAG=GB ...): a pending or held item whose measured peak exceeds its estimate -> VIOLATION
           (under-declared estimate; the 2026-10-15 class: L1 replays 4.5 declared vs 8.4-9.9 measured).
  runner (optional, --runner FILE ...): the runner must contain a MemoryMax cap and a margin in its admission gate.
Exit 0 = clean, 1 = violations.  Usage (from code/):  python3 check_e35_queue.py [--memtotal-mb N] [--runner e35_queue_wsl_v4.sh]
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def memtotal_mb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def need_mb(est_gb):
    return max(1536, int(est_gb * 1024))


def read_lines(name):
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [ln.rstrip("\r\n") for ln in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default="queue_E35.txt")
    ap.add_argument("--memtotal-mb", type=int, default=None,
                    help="laptop WSL MemTotal in MB (default: /proc/meminfo, else 9944 = measured 2026-10-15)")
    ap.add_argument("--margin-mb", type=int, default=1536)
    ap.add_argument("--peak", nargs="*", default=[], help="measured peaks TAG=GB")
    ap.add_argument("--runner", nargs="*", default=[], help="runner scripts to check for cap + margin")
    a = ap.parse_args()

    total = a.memtotal_mb or memtotal_mb() or 9944
    limit = total - a.margin_mb
    ok = {ln.split()[0] for ln in read_lines("queue_E35.done") if len(ln.split()) >= 2 and ln.split()[1] == "rc=0"}
    bad = {ln.strip() for ln in read_lines("queue_E35.failed") if ln.strip()}
    mv = {ln.split()[0] for ln in read_lines("queue_E35.moved") if len(ln.split()) >= 2 and ln.split()[1] == "MOVED_TO_ORCD"}
    peaks = {}
    for kv in a.peak:
        t, g = kv.split("=")
        peaks[t] = float(g)

    viol, pending, held = [], 0, 0
    for i, ln in enumerate(read_lines(a.queue), 1):
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            m = re.match(r"#HELD_\w+\s+([0-9.]+)\s+(\S+)", s)
            if m:
                held += 1
                tag, est = m.group(2), float(m.group(1))
                if tag in peaks and peaks[tag] > est:
                    viol.append(f"l.{i} HELD {tag}: measured peak {peaks[tag]} GB > estimate {est} GB (fix the estimate before un-holding)")
            continue
        f = s.split()
        try:
            est = float(f[0])
            tag = f[1]
            assert len(f) >= 3
        except (ValueError, IndexError, AssertionError):
            viol.append(f"l.{i} MALFORMED: {s}")
            continue
        if tag in ok or tag in bad or tag in mv:
            continue
        pending += 1
        n = need_mb(est)
        if n > limit:
            viol.append(f"l.{i} {tag}: need {n} MB + margin {a.margin_mb} > MemTotal {total} MB (max admissible need {limit} MB)"
                        " -> hold (#HELD_ORCD) or park on ORCD")
        if tag in peaks and peaks[tag] > est:
            viol.append(f"l.{i} {tag}: measured peak {peaks[tag]} GB > estimate {est} GB")

    for r in a.runner:
        p = r if os.path.isabs(r) else os.path.join(HERE, r)
        txt = open(p).read()
        if "MemoryMax" not in txt or not re.search(r"systemd-run[^\n]*MemoryMax", txt):
            viol.append(f"runner {r}: no systemd-run MemoryMax cap on item launch")
        if not re.search(r"need\s*\+\s*margin\s*<=\s*free", txt):
            viol.append(f"runner {r}: admission gate has no margin (need + margin <= free not found)")

    print(f"check_e35_queue: MemTotal {total} MB, margin {a.margin_mb} MB, max admissible need {limit} MB; "
          f"pending {pending}, held {held}, violations {len(viol)}")
    for v in viol:
        print("  VIOLATION " + v)
    return 1 if viol else 0


if __name__ == "__main__":
    sys.exit(main())
