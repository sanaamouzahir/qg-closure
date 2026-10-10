"""Compact per-state iteration overview (effective counts: false convergences replaced by the true-checked re-solve,
'*'; unresolved '!') for report/T1.md.  Usage: python t1_overview.py > results/T1/T1_overview.md"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t1_tables as TT  # noqa: E402
import e28_precond as P  # noqa: E402

D = TT.load(P.get_ws().name)
SHOW = ("H", "H-exH", "F1", "F1-exH", "F2", "F2-exH", "F3ad-k1-F1", "F3ad-k2-F1", "F3ad-k3-F1", "F3ad-k1-F2", "F3ad-k2-F2",
        "F3ad-k3-F2", "F3ad-k2-F1-exH", "F3ad-k2-F2-exH", "F3k2-F1", "F3k2-F2", "F1-S3", "F1-ad", "F1-iso", "F1-rev",
        "F2-iso", "ALIN", "ALINad")
for nm in P.STATE_NAMES:
    if nm not in D:
        continue
    c = D[nm]["cells"]
    print("\n### %s (%s)\n" % (nm, D[nm]["desc"]))
    print("| form | " + " | ".join("CFL %g" % x for x in TT.CF) + " |")
    print("|---|" + "---|" * len(TT.CF))
    for f in SHOW:
        row = [TT.its_str(TT.eff(c, "%g|%s|prod" % (x, f))) for x in TT.CF]
        if all(r == "." for r in row):
            continue
        print("| %s | " % f + " | ".join(r.replace("(inn)", "") for r in row) + " |")
