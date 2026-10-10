"""Append E30 run rows (report/E30_run_rows.md) that are not yet in ALL_RUNS_TABLE.md (matched by the row id)."""
import os
H = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(H, "..", "..", "E11_overnight_autonomy", "report", "ALL_RUNS_TABLE.md")
rows = [l for l in open(os.path.join(H, "..", "report", "E30_run_rows.md"), encoding="utf-8") if l.startswith("| E30/")]
have = open(A, encoding="utf-8").read()
new = [l for l in rows if l.split("|")[1].strip() + " |" not in have]
with open(A, "a", encoding="utf-8", newline="\n") as fh:
    fh.writelines(new)
print("appended", len(new))
