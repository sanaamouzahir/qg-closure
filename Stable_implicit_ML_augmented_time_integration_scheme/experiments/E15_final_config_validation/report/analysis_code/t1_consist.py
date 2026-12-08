"""T1c: Run A error ratios E15 (arm a, arm c) / E12 arm a at every common checkpoint, weak heater 128^3.
Population: every checkpoint where all three marches recorded an error (E12 10h march failed at interval 23)."""
from e15common import row, E12RES
def f(x, p=3): return "–" if x is None else ("%%.%dg" % p) % x
out = []
for M in (10, 20, 50, 90, 100):
    ra, rc = row("NEW|Q1a_128|x%d|a" % M), row("NEW|Q1a_128|x%d|c" % M)
    r12 = row("NEW|Q1a_128|x%d|a" % M, E12RES)
    ea = {s["j"]: s.get("err") for s in ra["steps"]}; ec = {s["j"]: s.get("err") for s in rc["steps"]}
    e12 = {s["j"]: s.get("err") for s in r12["steps"]}
    js = sorted(j for j in ea if ea[j] is not None and ec.get(j) is not None and e12.get(j) is not None)
    out.append("\n#### %d h_RK3 (E12 status %s, %d steps)" % (M, r12["status"], len(r12["steps"])))
    out.append("| j | t/h | E12 error | arm a error | a/E12 | a − E12 | arm c error | c/E12 | c − E12 |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for j in js:
        out.append("| %d | %d | %s | %s | %s | %s | %s | %s | %s |" % (j, j * M, f(e12[j]), f(ea[j]), f(ea[j] / e12[j]),
                   f(ea[j] - e12[j], 2), f(ec[j]), f(ec[j] / e12[j], 4), f(ec[j] - e12[j], 2)))
print("\n".join(out))
