"""E31 lane K: comparator / reference tables from results/K/entries (no jax; laptop).  Markdown to stdout.
    python k_tables.py [results_dir]
Checks: R = e(h)/e(h/2) (both vs the h/4 reference), p = log2(R - 1), e_ref = e(h/2)/(2^p - 1); blast also against h/8
(R8 = e8(h/2)/e8(h/4), p8 = log2(R8 - 1), e(h/4) ~ e8(h/4) 2^p8/(2^p8 - 1)); RK3 instability clause; acoustic CFL; split
totals = sum of rows; admissible rung = largest completed with >= 5 steps whose next rung fails."""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "K")
ENT = os.path.join(RES, "entries")
CASES = {"BLOBcm_64": ("shocked cloud, largest Mach, 64^3", 1.473334741341253e-4, [1, 2, 5, 10, 20, 50, 75, 100]),
         "B2_64": ("blast 64^3", 4.333687743690049e-3, [1, 2, 5, 10, 20])}
LABEL = {}
for _c in list(CASES):
    v = CASES.pop(_c)
    CASES[_c] = v                                   # entry key of job 25665416 (WENO5-Z arm; checked on the field)
    CASES[_c + "_lin"] = v
LABEL.update({c: c.replace("_lin", "") + (" linear" if c.endswith("_lin") else " WENO5-Z") for c in CASES})
K = 400


ARM = {}                                            # case key -> expected reconstruction (keys never decide alone)


def row(eid):
    """Entry row; ASSERTS the stored reconstruction field and live stencil class match the arm it is filed under
    (E30 used BLOBcm_64 / B2_64 for LINEAR rows: the key alone is ambiguous, the stored field decides)."""
    p = os.path.join(ENT, eid.replace("|", "__") + ".json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))["row"]
    want = ARM[eid.split("|")[1]]
    if str(r.get("status", "")).startswith("not_run"):
        return r
    assert r.get("reconstruction") == want, ("reconstruction field vs arm", eid, r.get("reconstruction"), want)
    assert (r.get("recon") or {}).get("class") == want, ("live stencil vs arm", eid, r.get("recon"), want)
    return r


def _arms():
    for c in CASES:
        ARM[c] = "UPWIND5" if c.endswith("_lin") else "WENO5Z"


def mt(M):
    return ("%g" % M).replace(".", "p")


def g(d, c):
    if not d:
        return None
    e = d.get("errs") or {}
    return e.get(str(c), e.get(c))


def fmt(x, n=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return ("%." + str(n) + "e") % x
    return str(x)


def refcheck(case):
    out = {}
    r1, r2 = row("RK3|%s|x1" % case), row("RK3H|%s" % case)
    for c in (100, 200, 300, K):
        a, b = g(r1, c), g(r2, c)
        if a and b:
            R = a / b
            p = math.log2(R - 1.0) if R > 1.0 else None
            eref = b / (2.0 ** p - 1.0) if (p is not None and p > 0) else None
            out[c] = {"e_h": a, "e_h2": b, "R": R, "p": p, "e_ref": eref}
    return out


def h8check(case):
    r = row("RK3E|%s" % case)
    if not r:
        return {}
    out = {}
    for x in r.get("rows", []):
        if x["c"] in (100, 200, 300, K) and x.get("e8_h4"):
            p8 = x.get("p8")
            est = x["e8_h4"] * 2 ** p8 / (2 ** p8 - 1) if (p8 and p8 > 0) else None
            out[x["c"]] = dict(x, e_h4_true_est=est)
    return out


def main():
    _arms()
    L = []
    for case, (name, h, lad) in CASES.items():
        L.append("\n### %s: %s (h_RK3 = %.4e, window %d h_RK3)\n" % (LABEL[case], name, h, K))
        ref = row("REF|%s" % case)
        if ref:
            L.append("Reference RK3 h/4: status %s, %s steps, f = %s, wall %.1f s, recon %s." % (
                ref.get("status"), ref.get("n_steps"), ref.get("f_calls_total"), ref.get("wall_total_s") or 0,
                (ref.get("recon") or {}).get("class")))
        rc = refcheck(case)
        if rc:
            L.append("\n| c | e(h) | e(h/2) | R | p = log2(R-1) | e_ref |\n|---|---|---|---|---|---|")
            for c, v in sorted(rc.items()):
                L.append("| %d | %s | %s | %.4f | %s | %s |" % (c, fmt(v["e_h"]), fmt(v["e_h2"]), v["R"],
                                                            fmt(v["p"] and round(v["p"], 3)), fmt(v["e_ref"])))
        h8 = h8check(case)
        if h8:
            L.append("\nAgainst RK3 h/8:\n\n| c | e8(h) | e8(h/2) | e8(h/4) | R8 | p8 | e(h/4) est |\n|---|---|---|---|---|---|---|")
            for c, v in sorted(h8.items()):
                L.append("| %d | %s | %s | %s | %s | %s | %s |" % (c, fmt(v.get("e8_h")), fmt(v.get("e8_h2")),
                                                                fmt(v.get("e8_h4")), fmt(v.get("R8") and round(v["R8"], 4)),
                                                                fmt(v.get("p8") and round(v["p8"], 3)),
                                                                fmt(v.get("e_h4_true_est"))))
        L.append("\nRK3 ladder:\n\n| M | dt | status | steps | end c | err(end) | err/|u_ref| | clause | CFL(c+|u|) t0 | f | wall s |"
                 "\n|---|---|---|---|---|---|---|---|---|---|---|")
        for M in (1, 1.25, 1.5, 1.75, 2, 2.5, 3):
            r = row("RK3|%s|x%s" % (case, mt(M)))
            if not r:
                continue
            rows = [x for x in r.get("rows", []) if x.get("err") is not None]
            last = rows[-1] if rows else {}
            L.append("| %g | %.3e | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                M, M * h, r.get("status"), r.get("n_steps"), last.get("c"), fmt(last.get("err")),
                fmt(last.get("err_over_ref_norm")), (r.get("fail") or {}).get("clause", "-"),
                fmt((r.get("acoustic_cfl_at_t0") or {}).get("cfl_speed"), 3), r.get("f_calls_total"),
                fmt(r.get("wall_total_s"), 2)))
        L.append("\nCorrected split ladder:\n\n| M | status | intervals | substeps | err(T_M) | T_M | f | f_heat | f-equiv | "
                 "wall s | dt_max(t0)/h | CFL t0 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
        for M in lad:
            r = row("SPL|%s|x%s" % (case, mt(M)))
            if not r:
                continue
            T = r.get("totals") or {}
            TM = r.get("T_M_over_h")
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                M, r.get("status"), r.get("n_intervals"), T.get("substeps"), fmt(g(r, TM)), TM, T.get("f_calls"),
                T.get("fheat_calls"), fmt(T.get("fcount_equiv"), 4), fmt(T.get("wall_total_s"), 2),
                fmt(r.get("dt_max_at_t0_over_h"), 4), fmt((r.get("acoustic_cfl_at_t0") or {}).get("cfl_speed"), 3)))
            rows = r.get("rows") or []
            if rows and T:                       # consistency: totals = sum of rows
                s = sum(x["raw"]["f_calls"] for x in rows)
                assert s == T["f_calls"], ("split totals", case, M, s, T["f_calls"])
        r = row("SPLF|%s" % case)
        if r:
            T = r.get("totals") or {}
            L.append("\nSplit at its own largest stable step: status %s, %s steps (mean dt %.3f h), err(400) %s, f %s, "
                     "f_heat %s, f-equiv %s, wall %s s, t(f_heat)/t(f) %s." % (
                         r.get("status"), r.get("n_steps"), r.get("mean_dt_over_h") or 0, fmt(r.get("err_T_end")),
                         T.get("f_calls"), T.get("fheat_calls"), fmt(T.get("fcount_equiv"), 4),
                         fmt(T.get("wall_total_s"), 2), fmt(r.get("t_fheat_over_t_f_measured"), 4)))
        L.append("\nOne-step comparators from t_s = t0 + 100 h_RK3 (vs the h/4 reference at t_s + M h):\n\n"
                 "| M | RK3 (M substeps) err | f | split (1 Strang step) err | f | f_heat | status split |\n|---|---|---|---|---|---|---|")
        for M in lad:
            a, b = row("ONE|%s|x%s|rk3" % (case, mt(M))), row("ONE|%s|x%s|spl" % (case, mt(M)))
            if not (a or b):
                continue
            a, b = a or {}, b or {}
            L.append("| %d | %s | %s | %s | %s | %s | %s |" % (M, fmt(a.get("err")), a.get("f_calls"), fmt(b.get("err")),
                                                             b.get("f_calls"), b.get("fheat_calls"), b.get("status")))
    print("\n".join(L))


if __name__ == "__main__":
    main()
