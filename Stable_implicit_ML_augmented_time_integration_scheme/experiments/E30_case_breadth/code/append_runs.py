"""Append E30 run rows (report/E30_run_rows.md) that are not yet in ALL_RUNS_TABLE.md (matched by the row id).
    python append_runs.py            append new rows only
    python append_runs.py --replace  also rewrite E30 rows already present whose text changed (e.g. after a correction)"""
import os
import sys

H = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(H, "..", "..", "E11_overnight_autonomy", "report", "ALL_RUNS_TABLE.md")
rows = [l for l in open(os.path.join(H, "..", "report", "E30_run_rows.md"), encoding="utf-8") if l.startswith("| E30/")]
lines = open(A, encoding="utf-8").readlines()
by_id = {l.split("|")[1].strip(): l for l in rows}
nrep = 0
if "--replace" in sys.argv:
    for i, l in enumerate(lines):
        if l.startswith("| E30/"):
            k = l.split("|")[1].strip()
            if k in by_id and l != by_id[k]:
                lines[i] = by_id[k]
                nrep += 1
present = {l.split("|")[1].strip() for l in lines if l.startswith("| E30/")}
new = [l for l in rows if l.split("|")[1].strip() not in present]
open(A, "w", encoding="utf-8", newline="\n").writelines(lines + new)
print("replaced", nrep, "appended", len(new))
