"""T4: equal-time comparison with RK3 at h_RK3 (one point per case): new-scheme cost / RK3 cost and error / RK3 error.
Population: the T_end points of E15_curves.json."""
import json, os
from e15common import SCR
cur = json.load(open(os.path.join(SCR, "sup", "f2", "E15_curves.json"), encoding="utf-8"))
for case, d in cur.items():
    C = d["curves"]
    if "RK3" not in C: print(case, "no RK3 point"); continue
    fr, wr, er, _ = C["RK3"][0]
    print("%s RK3: err %.3g f %.1f wall %.2f" % (case, er, fr, wr))
    for nm, pts in C.items():
        if not nm.startswith("new"): continue
        for fc, w, e, M in sorted(pts, key=lambda q: q[3]):
            print("   %s M=%s: err %.3g (×%.3g RK3), f %.1f (RK3/new %.2f), wall %.2f (RK3/new %.2f)" % (nm, M, e, e / er, fc, fr / fc, w, wr / w))
