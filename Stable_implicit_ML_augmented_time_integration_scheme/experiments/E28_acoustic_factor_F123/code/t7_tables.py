"""E28 T7: tables from results/T7/cells_*.json (inner solve) and results/T7/march_<ws>/*.json (marches).
Usage: python t7_tables.py -> results/T7/T7_tables.md"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t7_sweep as TS  # noqa: E402
import e28_precond as P  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "results", "T7")


def cellstr(c):
    if c is None:
        return "."
    if "error" in c:
        return "ERR"
    s = str(c["its"])
    if c["status"] != "ok":
        s = ">%d(%s)" % (c["cap"], {"inner_cap": "cap"}.get(c["status"], c["status"]))
    return s


def main():
    ws = P.get_ws()
    md = ["# E28 T7 tables (code/t7_tables.py), weight set %s" % ws.name, "",
          "Inner solve: T1 harness (N = 128, dx = 1/128; one GCRO(10) solve from an empty kept space; chord on FD "
          "products of the linear-weight f). CFL = (c+|u|) dt/dx; M = dt/h_RK3. 'prod' = right side G0, production "
          "tau_in (3e-2 rest / 3e-3 flowing), cap 100. 'rnd' = white-noise right side (fixed seed), tau 1e-3, cap 400 "
          "(excites every wavenumber, so it probes the grid-scale spectrum the smooth G0 does not). Cell = iterations "
          "(new Krylov vectors); '>cap' = cap hit. Minv/H = wall of one M^-1 application / wall of one heat-only H "
          "application, same cell (heated states only).", ""]
    order = [n for n in P.STATE_NAMES]
    for name in order:
        fn = os.path.join(RES, "cells_%s__%s.json" % (name, ws.name))
        if not os.path.exists(fn):
            continue
        d = json.load(open(fn))
        cells = d["cells"]
        cfls = sorted({float(k.split("|")[0]) for k in cells})
        st = P.build_state(name)
        md += ["## %s - %s" % (name, d["desc"]), "",
               "kap0 %.4g, heat ratio %g, Mach %g, h_RK3 %.3e, M@CFL1 %.1f, tau_in %g" % (
                   st["kap0"], st["heat_ratio"], st["mach"], st["h_rk3"], st["dx"] / st["smax"] / st["h_rk3"], st["tau_in"]), ""]
        for col, forms in (("prod", TS.FORMS), ("rnd", TS.RND_FORMS)):
            md += ["### iterations, column '%s'" % col, "", "| CFL | M | " + " | ".join(forms) + " |",
                   "|---|---|" + "---|" * len(forms)]
            for c in cfls:
                M = c * st["dx"] / st["smax"] / st["h_rk3"]
                md.append("| %g | %.1f | " % (c, M) + " | ".join(cellstr(cells.get("%g|%s|%s" % (c, f, col))) for f in forms) + " |")
            md.append("")
        if st["kap0"] > 0:
            md += ["### M^-1 wall / H wall (prod)", "", "| CFL | " + " | ".join(TS.FORMS[1:]) + " |",
                   "|---|" + "---|" * (len(TS.FORMS) - 1)]
            for c in cfls:
                row = []
                for f in TS.FORMS[1:]:
                    x = cells.get("%g|%s|prod" % (c, f), {}).get("minv_over_H")
                    row.append("%.2f" % x if x is not None else ".")
                md.append("| %g | " % c + " | ".join(row) + " |")
            md.append("")
        md += ["### Ritz extremes min Re / max |.| (prod: GCRO cycle Ritz; fixed forms at CFL 8/16/32 also 30-step "
               "Arnoldi of A M^-1 from G0 in brackets)", "", "| CFL | " + " | ".join(TS.FORMS[1:]) + " |",
               "|---|" + "---|" * (len(TS.FORMS) - 1)]
        for c in cfls:
            row = []
            for f in TS.FORMS[1:]:
                x = cells.get("%g|%s|prod" % (c, f))
                if not x or "ritz_all" not in x or x["ritz_all"]["minRe"] is None:
                    row.append(".")
                    continue
                s = "%.2g / %.3g" % (x["ritz_all"]["minRe"], x["ritz_all"]["maxabs"])
                if "arnoldi30_ritz" in x:
                    s += " [%.2g / %.3g]" % (x["arnoldi30_ritz"]["minRe"], x["arnoldi30_ritz"]["maxabs"])
                row.append(s)
            md.append("| %g | " % c + " | ".join(row) + " |")
        md.append("")
    # marches
    mfs = sorted(glob.glob(os.path.join(RES, "march_%s" % ws.name, "*.json")))
    if mfs:
        md += ["# Marches (T2 protocol: 1 RK3 start + 30 steps, T = 31 dt; error vs T2's RK3 reference at T; "
               "stable = 30 steps accepted, no capped inner solve, err <= 0.1)", "",
               "| state | arm | CFL | M | dt | T | status | err(T) | f/step | wall s/step | passes/step | inner/pass (max) | capped | refusals | prec |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for fn in mfs:
            d = json.load(open(fn))
            for k in sorted(d["cells"], key=float):
                r = d["cells"][k]
                stable = r["completed"] and r["capped_steps"] == 0 and r["err_end"] is not None and r["err_end"] <= 0.1
                md.append("| %s | %s | %g | %.2f | %.3e | %.3f | %s%s | %s | %.1f | %.2f | %.2f | %s (%s) | %d | %d | %s |" % (
                    d["state"], d["arm"], r["cfl"], r["M"], r["dt"], r["T_end"], r["status"], " STABLE" if stable else "",
                    ("%.2e" % r["err_end"]) if r["err_end"] is not None else "-", r["f_per_step"], r["wall_per_step_s"],
                    r["passes_mean"] or 0, ("%.1f" % r["inner_per_pass_mean"]) if r["inner_per_pass_mean"] else "-",
                    r["inner_per_pass_max"], r["capped_steps"], r["guard_refusals"], r["prec_label"]))
        md.append("")
    open(os.path.join(RES, "T7_tables.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("written")


if __name__ == "__main__":
    main()
