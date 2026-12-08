"""T2/§6 (FINAL): strong heater arm a, E1-accepted steps whose stop pass had a linear-residual right side (item 2).
Rule (checked in the findings file T1): pass k's right side is the true G iff pass k-1 is a counted true-G pass (in e1_log).
Output: f2_linear_rhs.out"""
from e15local import *
from collections import Counter
L = []
for M in (10, 20, 50, 90, 450, 1000):
    st = row("NEW|H1_128|x%d|a" % M)["steps"]
    c = Counter()
    for s in st:
        if s["stop_fired"] != "E1":
            continue
        tp = [e["pass"] for e in s["e1_log"] if e["pass"] > 0]
        k = s["passes"]
        c["linear rhs at stop" if (k > 1 and (k - 1) not in tp) else "true rhs at stop"] += 1
    L.append("%d h: %s" % (M, dict(c)))
open("f2_linear_rhs.out", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
