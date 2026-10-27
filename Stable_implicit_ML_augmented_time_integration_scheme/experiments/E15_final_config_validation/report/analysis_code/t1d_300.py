"""T1d: weak heater 128^3 at 300 h_RK3: per-interval error table both arms; e_raw local slopes vs M (dt^5 check).
Population: every new-scheme step of each march; e_raw = the E1 estimate at the accepted pass."""
import math, statistics as st
from e15common import row, entry
def f(x, p=3): return "–" if x is None else ("%%.%dg" % p) % x
ra, rc = row("NEW|Q1a_128|x300|a"), row("NEW|Q1a_128|x300|c")
print("dt=%s h_rk3=%s dx=%s t0=%s" % (ra["dt"], ra["h_rk3"], ra["dx"], ra["t0"]))
print("| j | t/h | arm a error | Δ error a | arm a ‖G‖/‖G0‖ | arm a passes | arm c error | Δ error c | arm c ‖G‖/‖G0‖ | arm c passes | a/c |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
pa = ra["start"]["err"]; pc = rc["start"]["err"]
for sa, sc in zip(ra["steps"], rc["steps"]):
    ea, ec = sa.get("err"), sc.get("err")
    print("| %d | %d | %s | %s | %s | %d | %s | %s | %s | %d | %s |" % (sa["j"], sa["j"]*300, f(ea), f(ea-pa), f(sa["G_final_over_G0"],2), sa["passes"],
          f(ec), f(ec-pc), f(sc["G_final_over_G0"],2), sc["passes"], f(ea/ec)))
    pa, pc = ea, ec
print()
print("e_raw at the accepted pass, median over the march, and local slope d ln(med e_raw)/d ln M (Δt^5 => 5):")
Ms = [10, 20, 50, 90, 100, 300]
for arm in "ac":
    med = {}
    for M in Ms:
        med[M] = st.median(s["e_raw_final"] for s in row("NEW|Q1a_128|x%d|%s" % (M, arm))["steps"])
    sl = ["%d-%d: %.2f" % (Ms[i], Ms[i+1], math.log(med[Ms[i+1]]/med[Ms[i]])/math.log(Ms[i+1]/Ms[i])) for i in range(len(Ms)-1)]
    print("arm %s: med e_raw %s ; slopes %s" % (arm, ", ".join("%d:%s" % (M, f(med[M])) for M in Ms), "; ".join(sl)))
    end = {M: row("NEW|Q1a_128|x%d|%s" % (M, arm))["steps"][-1]["err"] for M in Ms}
    sl = ["%d-%d: %.2f" % (Ms[i], Ms[i+1], math.log(end[Ms[i+1]]/end[Ms[i]])/math.log(Ms[i+1]/Ms[i])) for i in range(len(Ms)-1)]
    print("arm %s: error at T_end %s ; slopes %s" % (arm, ", ".join("%d:%s" % (M, f(end[M])) for M in Ms), "; ".join(sl)))
pr = row("PROBE|Q1a_128|a"); print("probe keys", [k for k in pr if not isinstance(pr[k], (list, dict))]); print({k: pr[k] for k in pr if not isinstance(pr[k], (list, dict))})
