"""T1d: e_raw vs dt^5 across the weak-heater ladder, first-step error vs e_raw, accepted true residuals.
Population: every new-scheme step of each march (per-M rows; min/median/max of e_raw over the march's steps)."""
import statistics as st
from e15common import row
def f(x, p=3): return "–" if x is None else ("%%.%dg" % p) % x
print("| M | arm | e_raw at j=2 | error at j=2 (start error) | e_raw min/med/max over march | med e_raw ÷ (M/300)^5 | true ‖G‖/‖G0‖ at acceptance min/med/max | passes min/med/max | error at T_end |")
print("|---|---|---|---|---|---|---|---|---|")
for M in (10, 20, 50, 90, 100, 300):
    for arm in ("a", "c"):
        r = row("NEW|Q1a_128|x%d|%s" % (M, arm))
        ss = r["steps"]
        e = [s["e_raw_final"] for s in ss]
        g = [s["G_final_over_G0"] for s in ss]
        p = [s["passes"] for s in ss]
        s2 = ss[0]
        print("| %d | %s | %s | %s (%s) | %s / %s / %s | %s | %s / %s / %s | %d / %g / %d | %s |" % (
            M, arm, f(s2["e_raw_final"]), f(s2.get("err")), f(r["start"].get("err")), f(min(e)), f(st.median(e)), f(max(e)),
            f(st.median(e) / (M / 300) ** 5), f(min(g), 2), f(st.median(g), 2), f(max(g), 2), min(p), st.median(p), max(p),
            f(ss[-1].get("err"))))
