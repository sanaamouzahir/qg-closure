"""T6 (FINAL): U-21, strong heater 128^3 error at 10 h_RK3 (899 steps) ~10x the 20 h_RK3 error (449 steps).
Hypothesis H: the 10 h error is accumulated solve error. Per-step solve-error proxy s_j = (accepted ||G||/||G0||) * dist_uP
(dist_uP = scheme-norm distance predictor -> accepted iterate; a linear-response proxy that assumes the remaining error
is the accepted residual fraction of the predictor error). Compared: coherent sum S(j) = sum s_i up to j vs the error at
each checkpoint, per cell (arms a, c, E12 arm a). Population: every new-scheme step. Output: f6_u21.out"""
from e15local import *
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))
for M in (10, 20, 50, 90):
    for lab, eid, base in (("E15 arm a", "NEW|H1_128|x%d|a" % M, RES), ("E15 arm c", "NEW|H1_128|x%d|c" % M, RES),
                           ("E12 arm a", "NEW|H1_128|x%d|a" % M, E12RES)):
        r = row(eid, base)
        st = r["steps"]
        S, rows = 0.0, []
        for s in st:
            S += s["G_final_over_G0"] * s["dist_uP"]
            if s.get("err") is not None:
                rows.append((s["j"], s["err"], S))
        e1j = [s["j"] for s in st if s["stop_fired"] == "E1"]
        P("M=%d %s: steps %d, dist_uP med %s, G/G0 med %s, s_j med %s, S(T_end) %s, error(T_end) %s, S/err %.2f; E1 steps at j=%s" % (
            M, lab, len(st), fmt(med([s["dist_uP"] for s in st])), fmt(med([s["G_final_over_G0"] for s in st])),
            fmt(med([s["G_final_over_G0"] * s["dist_uP"] for s in st])), fmt(S), fmt(rows[-1][1]), S / rows[-1][1],
            (e1j[:8] if len(e1j) < 50 else "%d steps" % len(e1j))))
        pick = [rows[i] for i in sorted(set([0, 1, 2, len(rows) // 4, len(rows) // 2, 3 * len(rows) // 4, len(rows) - 1]))]
        P("     j, error, S(j): " + "; ".join("%d %s %s" % (j, fmt(e), fmt(s_)) for j, e, s_ in pick))
open("f6_u21.out", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
