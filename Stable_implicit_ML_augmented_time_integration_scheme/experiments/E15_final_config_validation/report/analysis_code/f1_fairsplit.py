"""T1/T2 (FINAL): E19-based ESTIMATE of the fair split (kappa re-evaluated per SDIRK2 stage) on the weak heater 128^3
E15 window (2700 h_RK3), for the equal-error readouts. Method (declared, an estimate, not a run): per Delta t,
e_fair(M) = e_E15,tau1e-10(M) * [e_ii/e_i](M), cost_fair(M) = cost_E15(M) * [cost_ii/cost_i](M), ratios from E19 arms
(ii) and (i) at c = 200 h_RK3 (and, as a sensitivity check, c = 100). M = 90 by log-linear interpolation of the ratios
between 50 and 100. Readouts: log-log interpolation along Delta t (no extrapolation). E23 will measure the real curve.
Output: f1_fairsplit.out"""
import json, os, math, sys
from e15local import E15
sys.stdout.reconfigure(encoding="utf-8")
cur = json.load(open(os.path.join(E15, "report", "E15_curves.json"), encoding="utf-8"))["Q1a_128"]
t10 = {m: (f, w, e) for m, f, w, e in cur["split_by_M"]["t10"]}
# E19 tables (experiments/E19_split_order/report/E19_tables.md): M: (err c100, err c200, f, wall)
E19i = {1: (5.501e-08, 8.525e-08, 680.2, 30.13), 2: (1.109e-07, 1.717e-07, 344.9, 15.25), 5: (2.842e-07, 4.379e-07, 141.8, 6.23),
        10: (5.918e-07, 9.056e-07, 73.8, 3.26), 20: (1.281e-06, 1.935e-06, 38.8, 1.70), 50: (4.002e-06, 5.838e-06, 17.3, 0.75),
        100: (1.099e-05, 1.536e-05, 9.6, 0.42)}
E19ii = {1: (8.964e-10, 1.508e-09, 716.8, 32.60), 2: (2.245e-09, 2.967e-09, 368.0, 16.69), 5: (1.405e-08, 1.860e-08, 153.0, 6.92),
         10: (5.658e-08, 7.484e-08, 82.5, 3.75), 20: (2.264e-07, 2.995e-07, 45.5, 2.06), 50: (1.408e-06, 1.867e-06, 22.4, 1.00),
         100: (5.600e-06, 7.430e-06, 13.7, 0.61)}
def ratios(ci):
    R = {m: (E19ii[m][ci] / E19i[m][ci], E19ii[m][2] / E19i[m][2], E19ii[m][3] / E19i[m][3]) for m in E19i}
    a = math.log(90 / 50) / math.log(100 / 50)
    R[90] = tuple(math.exp((1 - a) * math.log(R[50][k]) + a * math.log(R[100][k])) for k in range(3))
    return R
def interp(xs, ys, x):  # log-log, along the ordering given (Delta t order), all crossings
    out = []
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        if min(x0, x1) <= x <= max(x0, x1) and x0 != x1:
            t = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            out.append(math.exp((1 - t) * math.log(ys[i]) + t * math.log(ys[i + 1])))
    return out
L = []
for ci, lab in ((1, "c = 200 (main)"), (0, "c = 100 (sensitivity)")):
    R = ratios(ci)
    Ms = [1, 2, 5, 10, 20, 50, 90, 100]
    fair = [(m, t10[m][0] * R[m][1], t10[m][1] * R[m][2], t10[m][2] * R[m][0]) for m in Ms]
    L.append("## estimated fair split curve, ratios at %s" % lab)
    L.append("| M | E15 tau1e-10 error | error ratio ii/i | est. fair error | est. fair f | est. fair wall s |")
    for (m, f, w, e) in fair:
        L.append("| %d | %.3g | %.3g | %.3g | %.1f | %.2f |" % (m, t10[m][2], R[m][0], e, f, w))
    es = [x[3] for x in fair]; fs = [x[1] for x in fair]; ws = [x[2] for x in fair]
    L.append("| new-scheme point | error | f | wall s | est. fair split f at equal error (split/new) | wall (split/new) | est. fair split error at equal f |")
    for arm in ("new (E15 final config)", "new (E15 diagnostic arm, item 2 off)"):
        for f, w, e, M in cur["curves"][arm]:
            fe = interp(es, fs, e); we = interp(es, ws, e); ef = interp(fs, es, f)
            L.append("| %s %s h | %.3g | %.1f | %.2f | %s | %s | %s |" % ("arm a" if "final" in arm else "arm c", M, e, f, w,
                     ", ".join("%.1f (%.3g)" % (x, x / f) for x in fe) or "outside", ", ".join("%.2f (%.3g)" % (x, x / w) for x in we) or "outside",
                     ", ".join("%.3g" % x for x in ef) or "outside"))
    L.append("")
open("f1_fairsplit.out", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
