"""T2 side check: e_raw change between consecutive true-G passes (k>=1), and pass 0 -> first true-G pass.
SPEC B1 declared approximation: 'e_est changes < 1 % between passes' (E14 data). Population: every step of each march."""
import statistics as st
from e15common import row
for eid in ["NEW|H1_128|x10|a", "NEW|Q1a_128|x20|a", "NEW|Q1a_128|x20|c", "NEW|Q1a_128|x90|c", "NEW|Q1a_128|x300|c",
            "NEW|TGVr_128|x2|a", "NEW|TGVr_128|x5|a", "NEW|TGVr_128|x10|a", "NEW|B2_128|x1|b", "NEW|B2_128|x2|b", "NEW|B2_64|x1|b", "NEW|B2_64|x2|b"]:
    r = row(eid); c01 = []; ck = []
    for s in r["steps"]:
        lg = s["e1_log"]
        if len(lg) > 1 and lg[0].get("e_raw") and lg[1].get("e_raw"):
            c01.append(lg[0]["e_raw"] / lg[1]["e_raw"])
        for a, b in zip(lg[1:], lg[2:]):
            if a.get("e_raw") and b.get("e_raw"):
                ck.append(abs(b["e_raw"] / a["e_raw"] - 1))
    q = lambda L: "%.3g / %.3g / %.3g (n=%d)" % (min(L), st.median(L), max(L), len(L)) if L else "–"
    print("%-22s e_raw(pass0)/e_raw(first true-G pass): %s | |rel change| between true-G passes k>=1: %s; share > 1%%: %s" % (
        eid, q(c01), q(ck), ("%.2f" % (sum(1 for x in ck if x > 0.01) / len(ck))) if ck else "–"))
