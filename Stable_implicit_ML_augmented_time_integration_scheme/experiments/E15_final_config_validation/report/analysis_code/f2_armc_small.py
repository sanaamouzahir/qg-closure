"""T2 (FINAL): why arm c (item 2 off) is 1.11x / 1.19x E12 at 10 / 20 h_RK3 on the strong heater 128^3.
Per step: clause, passes, accepted ||G||/||G0||, E1 'need' = s_hat/(0.1 e_raw) at the last true-G pass. Output f2_armc_small.out"""
import sys
from e15local import *
sys.stdout.reconfigure(encoding="utf-8")
L = []
for M in (10, 20):
    for lab, eid, base in (("arm c", "NEW|H1_128|x%d|c" % M, RES), ("E12 arm a", "NEW|H1_128|x%d|a" % M, E12RES), ("arm a", "NEW|H1_128|x%d|a" % M, RES)):
        st = row(eid, base)["steps"]
        g = [s["G_final_over_G0"] for s in st]
        need = []
        for s in st:
            lg = [e for e in (s.get("e1_log") or []) if e.get("pass", 0) > 0]
            if lg and lg[-1].get("s_hat") not in (None, float("inf")) and lg[-1].get("e_raw"):
                need.append(lg[-1]["s_hat"] / (0.1 * lg[-1]["e_raw"]))
        rho = [e["rho"] for s in st for e in (s.get("e1_log") or []) if e.get("clause") and e.get("rho")]
        L.append("%d h %s: passes %s ; G/G0 acc min/med/max %s/%s/%s ; need at stop min/med/max %s ; rho at stop med %s" % (
            M, lab, sorted(set(s["passes"] for s in st)), fmt(min(g)), fmt(med(g)), fmt(max(g)),
            ("%s/%s/%s" % (fmt(min(need)), fmt(med(need)), fmt(max(need)))) if need else "–", fmt(med(rho)) if rho else "–"))
open("f2_armc_small.out", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
