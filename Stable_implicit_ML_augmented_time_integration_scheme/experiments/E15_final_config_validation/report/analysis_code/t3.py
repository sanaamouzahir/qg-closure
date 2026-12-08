"""T3: blasts. Per cell: E15 (arm b + E1) clauses, passes, accepted residual, E1 margins, positivity minima; E12 arms a/b
at their failing step and E15 at the same step; independent recomputation of the equal-error / equal-cost readouts
(own log-log interpolation along the Delta-t ordering of each split curve, not e15_tables.interp).
Population: every new-scheme step of each march; split curves = ladder points + own max as tabulated."""
import math, json, statistics as st, collections
from e15common import row, E12RES, SCR
import os
def f(x, p=3):
    if x is None: return "–"
    if isinstance(x, float) and not math.isfinite(x): return "inf"
    return ("%%.%dg" % p) % x
for case in ("B2_128", "B2_64"):
    for M in (1, 2):
        eid = "NEW|%s|x%d|b" % (case, M); r = row(eid); ss = r["steps"]
        g = [s["G_final_over_G0"] for s in ss]
        mr = min(s["phys"]["min_rho"] for s in ss); mp = min(s["phys"]["min_p"] for s in ss); mT = min(s["phys"]["min_T"] for s in ss)
        pc = collections.Counter(s["passes"] for s in ss)
        mar = [s["e1_log"][-1]["s_hat"] / (0.1 * s["e1_log"][-1]["e_raw"]) for s in ss if s["stop_fired"] == "E1"]
        print("\n#### %s dt=%s h=%s M=%d: status %s, %d steps, clauses %s, passes %s" % (eid, f(r["dt"], 6), f(r["h_rk3"], 6), M, r["status"], len(ss), r["stops"], dict(pc)))
        print("   accepted ‖G‖/‖G0‖ min/med/max %s / %s / %s; ŝ/(0.1 e_raw) at the E1 stop min/med/max %s / %s / %s" % (f(min(g), 2), f(st.median(g), 2), f(max(g), 2), f(min(mar), 2), f(st.median(mar), 2), f(max(mar), 2)))
        print("   min over steps: rho %s, p %s, T %s; error at T_end %s; f-count/step mean %.1f; wall/step %.3f" % (f(mr, 4), f(mp, 4), f(mT, 4), f(ss[-1].get("err")), st.mean(s["fcount"] for s in ss), st.mean(s["wall_s"] for s in ss)))
        for arm in ("b", "a"):
            r12 = row("NEW|%s|x%d|%s" % (case, M, arm), E12RES)
            if not r12: continue
            t = r12["steps"][-1]; s15 = {s["j"]: s for s in ss}.get(t["j"])
            m12 = (min(s["phys"]["min_rho"] for s in r12["steps"]), min(s["phys"]["min_p"] for s in r12["steps"]), min(s["phys"]["min_T"] for s in r12["steps"]))
            print("   E12 arm %s: status %s, last step j=%d clause %s passes %s G/G0 %s floor/G0 %s; E12 min rho/p/T %s/%s/%s | E15 at j=%d: %s passes %s G/G0 %s" % (
                arm, r12["status"], t["j"], t["stop_fired"], t["passes"], f(t["G_final_over_G0"], 3), f(t.get("floor_over_G0"), 3), f(m12[0], 4), f(m12[1], 4), f(m12[2], 4),
                t["j"], s15 and s15["stop_fired"], s15 and s15["passes"], s15 and f(s15["G_final_over_G0"], 3)))
            if s15:
                print("      E12 true ‖G‖/‖G0‖ per pass:", [f(x / t["G0"], 2) for x in t["G_norms_true"]], "| E15 per true-G pass:", [f(l["G_over_G0"], 2) for l in s15["e1_log"][1:]])
# independent interpolation
cur = json.load(open(os.path.join(SCR, "sup", "f2", "E15_curves.json"), encoding="utf-8"))
def li(xs, ys, xq):
    """log-log linear interpolation along the given ordering (consecutive points only); None outside."""
    out = []
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), list(zip(xs, ys))[1:]):
        lo, hi = min(x0, x1), max(x0, x1)
        if lo <= xq <= hi and x1 != x0:
            t = math.log(xq / x0) / math.log(x1 / x0); out.append(y0 * (y1 / y0) ** t)
    return out
print("\n#### Independent equal-error / equal-cost readouts (split curves ordered by Δt: own max, then decreasing M)")
for case in ("B2_128", "B2_64", "Q1a_128"):
    C = cur[case]["curves"]
    for nm, pts in C.items():
        if not nm.startswith("new"): continue
        for fc, w, e, M in pts:
            for comp in ("split τ_CG 1e-6", "split τ_CG 1e-10"):
                cp = C.get(comp, [])
                cp = sorted(cp, key=lambda q: -1e9 if q[3] == "own max" else -q[3])   # coarse -> fine
                fe = li([q[2] for q in cp], [q[0] for q in cp], e); we = li([q[2] for q in cp], [q[1] for q in cp], e)
                ef = li([q[0] for q in cp], [q[2] for q in cp], fc); ew = li([q[1] for q in cp], [q[2] for q in cp], w)
                print("%s | %s M=%s err %s f %.1f w %.2f | %s: f at equal error %s (split cheaper by %s); wall %s (by %s); err at equal f %s; at equal wall %s" % (
                    case, nm, M, f(e), fc, w, comp, [f(x, 4) for x in fe], [f(fc / x, 3) for x in fe], [f(x, 4) for x in we], [f(w / x, 3) for x in we], [f(x) for x in ef], [f(x) for x in ew]))
