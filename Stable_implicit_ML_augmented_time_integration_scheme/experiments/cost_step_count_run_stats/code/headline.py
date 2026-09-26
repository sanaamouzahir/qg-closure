"""Login-safe (no jax): compact headline tables from results/entries (numbers only) for the supervisor's message."""
import glob, json, os
from e2_paths import E2, STATE_ORDER

D = os.path.join(E2, "results", "entries")
E = {}
for p in glob.glob(os.path.join(D, "*.json")):
    r = json.load(open(p))
    E[r["row"]["entry_id"]] = r["row"]


def row(eid):
    return E.get(eid)


def g(x, f="%.3g"):
    return "-" if x is None else (f % x if isinstance(x, (int, float)) else str(x))


def cd(r):
    c = r.get("count_detail") if r else None
    if isinstance(c, str):
        try:
            c = json.loads(c)
        except Exception:
            c = {}
    return c or {}


print("## M1/M2 at 128^3 (lane limiters; t/t_f(C))")
print("| state | t_f(C) ms | E | G | A | V | C lim off | jvp C stock | jvp C stable | linapply C stock | linapply C stable | linearize C stable |")
for s in STATE_ORDER:
    lim = "none" if s == "T1" else "on"
    tf = row("M1|%s|128|C|%s|f|-" % (s, lim))
    t0 = tf["mean_ms"]
    rr = lambda eid: g(row(eid)["mean_ms"] / t0) if row(eid) and row(eid).get("mean_ms") else "-"
    off = rr("M1|%s|128|C|off|f|-" % s) if s != "T1" else "-"
    print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        s, g(t0, "%.2f"), rr("M1|%s|128|E|%s|f|-" % (s, lim)), rr("M1|%s|128|G|%s|f|-" % (s, "none" if s == "T1" else "on")),
        rr("M1|%s|128|A|%s|f|-" % (s, lim)), rr("M1|%s|128|V|%s|f|-" % (s, "none" if s == "T1" else "on")), off,
        rr("M2|%s|128|C|%s|jvp_fu|-" % (s, lim)), rr("M2|%s|128|C|%s|jvp_fu_stable_tangent|-" % (s, lim)),
        rr("M2|%s|128|C|%s|linapply_fu|-" % (s, lim)), rr("M2|%s|128|C|%s|linapply_fu_stable_tangent|-" % (s, lim)),
        rr("M2|%s|128|C|%s|linearize_stable_tangent|-" % (s, lim))))
print("\nG set: jvp_fu / linapply_fu / linearize (t/t_f(C))")
for s in STATE_ORDER:
    lim = "none" if s == "T1" else "on"
    t0 = row("M1|%s|128|C|%s|f|-" % (s, lim))["mean_ms"]
    print(s, " ".join(g(row("M2|%s|128|G|%s|%s|-" % (s, lim, v))["mean_ms"] / t0) for v in ("jvp_fu", "linapply_fu", "linearize")))

print("\n## M5 its to 1e-12 (h x 1/2/5/10/20), b = h f")
for n in (64, 128):
    for s in ("H1", "H2", "B1", "B2"):
        out = []
        for op in ("a", "b", "c"):
            for b in ("hf", "rand"):
                its = []
                for m in (1, 2, 5, 10, 20):
                    r = row("M5|%s|%d|G|on|%s_%s|%d" % (s, n, op, b, m))
                    its.append(g(r.get("count"), "%d") + ("*" if r["status"] != "ok" else ""))
                out.append("%s_%s %s" % (op, b, "/".join(its)))
        ms = row("M5|%s|%d|G|on|a_hf|1" % (s, n))["mean_ms"]
        msc = row("M5|%s|%d|G|on|c_hf|1" % (s, n))["mean_ms"]
        print("%s_%d | %s | ms/it a %.3g c %.3g" % (s, n, " | ".join(out), ms, msc))

print("\n## M6 (stable_tangent) its to 1e-12 (h x 1/2/5/10/20)")
for n in (64, 128):
    for s in ("H1", "H2", "B1", "B2"):
        out, modes = [], set()
        for op in ("am4", "bdf4"):
            for b in ("hf", "rand"):
                its = []
                for m in (1, 2, 5, 10, 20):
                    r = row("M6|%s|%d|C|on|%s_%s_stable_tangent|%d" % (s, n, op, b, m))
                    its.append(g(r.get("count"), "%d") + ("*" if r["status"] != "ok" else ""))
                out.append("%s_%s %s" % (op, b, "/".join(its)))
        ms = row("M6|%s|%d|C|on|am4_hf_stable_tangent|1" % (s, n))["mean_ms"]
        print("%s_%d | %s | ms/it %.3g" % (s, n, " | ".join(out), ms))

print("\n## M7")
for s in ("H1", "B1"):
    for m in (1, 5, 20):
        r = row("M7|%s|128|G|on|newton|%d" % (s, m)); c = cd(r)
        print(s, m, r["status"], "N(1e-8)", c.get("newton_its_1e-8"), "N(1e-12)", c.get("newton_its_1e-12"),
              "gmres", c.get("total_gmres_its"), "1step err", g(c.get("one_step_rel_err")), g(c.get("one_step_rel_err_vs_ystar")),
              "wall ms %.4g" % r["mean_ms"], "F_reached", g(c.get("F_reached")))

print("\n## M8 (128^3)")
for v in ("axpy", "dot", "norm", "lincomb4", "cheap_operator", "gmres_overhead_r20", "gmres_overhead_r30", "gmres_overhead_r50"):
    r = row("M8|H1|128|-|-|%s|-" % v)
    print(v, g(r["mean_ms"], "%.4g"), "ms", "peak", g(r.get("peak_mem_GB"), "%.3g"))

print("\n## M9")
for eid, r in sorted(E.items()):
    if eid.startswith("M9|"):
        c = cd(r)
        print(r["state"], r["grid"], "steps", r.get("count"), "wall/step ms %.4g" % r["mean_ms"], "t_end", c.get("t_end"),
              "total_wall_s", g(c.get("total_wall_s")), "wall_per_f", g(c.get("wall_per_f_ms")))

print("\n## M3 at 128^3 (lane limiters): FD rel-l2 | linearity add (stock -> stable) | lin_vs_jvp")
for s in STATE_ORDER:
    lim = "none" if s == "T1" else "on"
    for ts in ("C", "E", "G", "A", "V"):
        l = lim if ts in ("C", "E", "A") or s == "T1" else "on"
        fd = cd(row("M3|%s|128|%s|%s|fd_vs_jvp|-" % (s, ts, l))).get("rel_l2")
        la = cd(row("M3|%s|128|%s|%s|jvp_linearity|-" % (s, ts, l))).get("additivity_rand")
        lv = cd(row("M3|%s|128|%s|%s|lin_vs_jvp|-" % (s, ts, l))).get("rel_l2_rand")
        st = row("M3|%s|128|%s|%s|jvp_linearity_stable_tangent|-" % (s, ts, l))
        fds = cd(row("M3|%s|128|%s|%s|fd_vs_jvp_stable_tangent|-" % (s, ts, l))).get("rel_l2") if st else None
        las = cd(st).get("additivity_rand") if st else None
        print("%s %s %s | fd %s%s | add %s%s | lin_vs_jvp %s" % (s, ts, l, g(fd), (" / st " + g(fds)) if st else "",
                                                               g(la), (" -> " + g(las)) if st else "", g(lv)))
for s in STATE_ORDER:
    for lim in (["none"] if s == "T1" else ["on", "off"]):
        a = cd(row("M3|%s|128|C=E+G|%s|additivity|-" % (s, lim))).get("rel_l2")
        b = cd(row("M3|%s|128|E=A+V|%s|additivity|-" % (s, lim))).get("rel_l2")
        print("additivity %s %s C=E+G %s E=A+V %s" % (s, lim, g(a), g(b)))
