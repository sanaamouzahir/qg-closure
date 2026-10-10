"""E28 T1 tables: results/T1/cells_*__<ws>.json (+ dense_*) -> results/T1/T1_tables.md and results/T1/T1_summary.json.
Pass rules (spec T1, made operational here and stated in the tables):
  FLAT   : every cell at CFL <= C_lim converged (status ok, production cap 100) and max its(CFL <= C_lim) <=
           max(2 x its(CFL 1), its(CFL 1) + 4).  C_lim = 8 at rest (wave_rest_*, spot_rest_h30), 4 in the Mach-0.3
           states (wave_m03_*, spot_m03_h30, 'against flow'); Mach 0.7 states: reported at C_lim = 4, no spec criterion.
  COST   : M^-1 cost per application / H cost per application at the same (state, CFL), median over CFL <= C_lim,
           <= 2 (F1/F2 families) or <= 4 (F3 families); judged on the COUNTED cost (f units with 1D-measured unit
           weights) and shown also on wall.  States without heat: H = identity (cost 0), so the ratio is taken against
           H of the heat-30 twin state at the same CFL (labelled 'vs H@h30').
Usage: python t1_tables.py"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e28_precond as P  # noqa: E402
import t1_sweep as T  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "results", "T1")
CF = T.CFLS
TWIN = {"wave_rest_h0": "wave_rest_h30", "wave_m03_h0": "wave_m03_h30", "wave_m07_h0": "wave_m07_h30"}
MAIN = ("H", "H-exH", "F1", "F2", "F1-S3", "F2-S3", "F1-exS", "F2-exS", "F1-exH", "F2-exH", "F3k1-F1", "F3k2-F1", "F3k3-F1",
        "F3k1-F2", "F3k2-F2", "F3k3-F2", "F3ad-k1-F1", "F3ad-k2-F1", "F3ad-k3-F1", "F3ad-k1-F2", "F3ad-k2-F2", "F3ad-k3-F2",
        "F3ad-k2-F1-exH", "F3ad-k2-F2-exH", "F1-ad", "F1-iso", "F1-rev", "F2-ad", "F2-iso", "ALIN", "ALINad")


def clim(name):
    return 8.0 if "rest" in name else 4.0


def fam(form):
    if form.startswith("F3"):
        return "F3"
    if form.startswith("F1") or form.startswith("F2"):
        return "F12"
    return None


def load(ws):
    out = {}
    for fn in sorted(glob.glob(os.path.join(RES, "cells_*__%s*.json" % ws))):
        d = json.load(open(fn))
        if d["state"] in out:                     # merge parallel part files (cells keyed identically)
            for k, v in d["cells"].items():
                out[d["state"]]["cells"].setdefault(k, v)
        else:
            out[d["state"]] = d
    return out


def false_conv(c):
    return c is not None and "error" not in c and c.get("status") == "ok" and c["true_rel"] > 1.5 * c["tau"]


def eff(cells, key):
    """Effective cell: the plain GCRO cell, unless it FALSELY converged (true residual > 1.5 tau at exit) and the
    true-residual-checked re-solve ('prodT' / 'fixT') exists, which then replaces it (flag 'T'); a false convergence
    without re-solve is flagged 'U' (unverified)."""
    c = cells.get(key)
    if not false_conv(c):
        return c
    t = cells.get(key + "T")
    if t is not None:
        return dict(t, _flag="T")
    return dict(c, _flag="U")


def its_str(c):
    if c is None:
        return "."
    if "error" in c:
        return "ERR"
    g = c.get("G0_norm")
    if g is None or not np.isfinite(g):
        return "nf(pred)"
    fl = {"T": "*", "U": "!"}.get(c.get("_flag"), "")
    return (str(c["its"]) if c["status"] == "ok" else ">%d(%s)" % (c["its"], c["status"][:3])) + fl


def main():
    ws = P.get_ws().name
    D = load(ws)
    md = ["# E28 T1 - isolated inner solve on real 1D states (weights: %s)" % ws, "",
          "Case: E13 PART_E 1D setup, N = 128, dx = 1/128, gamma = 5/3, R = 0.6; state u_n = SSP-RK3 (linear-weight f) over "
          "one step dt from U0; ONE GCRO(10) solve (empty kept space = production pass 1, flexible) of A delta = G0, "
          "A = chord on FD products of the linear-weight f (c = 1e-7), G0 = the step's first residual. CFL = (c+|u|) dt/dx "
          "(max over cells); per state the dt in units of dt_RK3 is M = CFL x h_ac/h_RK3 (column 'M@CFL1'). "
          "No march (T = one step). Iterations = new Krylov vectors (production inner count); '>100(inn)' = production "
          "inner cap hit. '*' = the plain GCRO falsely converged (true residual > 1.5 tau at exit: kept-space drift on the FD chord) and the number is the true-residual-checked re-solve; '!' = false convergence not yet re-solved (count invalid). 'prod' column: tau_in 3e-2 at rest / 3e-3 flowing; 'fix': 1e-3, cap 400.", "",
          "Forms: H heat-only 6c; F1 = mu(B)^-1 H^-1 (heat-consistent at rest), F2 = same with T6's Doppler-aware B "
          "(both: two complex shifted solves by elimination, partial fractions, scalar Krylov to 1e-3); -exS exact scalar "
          "solves; F1/F2 scalar Krylov to tau_S 1e-6, -S3 to 1e-3; -exH heat CG 1e-10 (diagnostic); F3ad-k-F1/F2 = THE SPEC F3 ARM (Sanaa ruling "
          "2026-10-09): k inner GMRES on A_lin with the ADIABATIC B (w = 0), preconditioned by F1/F2; F3k-F1/F2 = SECONDARY "
          "comparison arm (heat-consistent B in A_lin); controls -ad (w=0), -iso (w=1), -rev (mu^-1 first); ALIN / ALINad dense-LU "
          "ceilings (verification only).", ""]
    summ = {"ws": ws, "pass": {}}
    # ---------------------------------------------------------------- iterations
    for col in ("prod", "fix"):
        md += ["## Iterations vs CFL, column '%s' (false convergences replaced by the true-checked re-solve)" % col, ""]
        for name in P.STATE_NAMES:
            if name not in D:
                continue
            d = D[name]
            cells = d["cells"]
            forms = [f for f in MAIN if any(("%g|%s|%s" % (c, f, col)) in cells for c in CF)]
            if not forms:
                continue
            md += ["### %s - %s" % (name, d["desc"]), "",
                   "kap0 %.4g, heat ratio %g, Mach %g, h_RK3 %.3e, h_ac %.3e, M@CFL1 = %.3g, x_heat@CFL1 = %.3g, tau_in %g" % (
                       d["kap0"], d["heat_ratio"], d["mach"], d["h_rk3"], d["h_ac"], d["h_ac"] / 0.9 / d["h_rk3"],
                       d["lambda_heat_max"] * d["dx"] / d["smax"], d["tau_in"]), "",
                   "| CFL | " + " | ".join(forms) + " |", "|" + "---|" * (len(forms) + 1)]
            for c in CF:
                row = [its_str(eff(cells, "%g|%s|%s" % (c, f, col))) for f in forms]
                md.append("| %g | " % c + " | ".join(row) + " |")
            md.append("")
    # ---------------------------------------------------------------- Ritz extremes
    md += ["## Ritz extremes ('prod' column): min Re / max |.|", "",
           "First: Ritz values of the GCRO cycle Hessenbergs (union over cycles; deflated operator after cycle 1). In brackets "
           "[A30]: a 30-step plain Arnoldi of A M^-1 from G0 (fixed forms only); CAUTION: where the preconditioner is "
           "near-exact the Arnoldi runs past a near-breakdown and its extra Ritz values are noise (min Re ~1e-16 entries). "
           "Production tolerances inside M (nonlinear M), so these are not eigenvalues; the verified spectra are the dense "
           "check (exact inner solves) at the end.", ""]
    RF = ("H", "F1", "F2", "F3k2-F1", "F3k2-F2", "F3ad-k2-F1", "F3ad-k2-F2", "ALIN", "ALINad")
    for name in P.STATE_NAMES:
        if name not in D:
            continue
        cells = D[name]["cells"]
        md += ["### %s" % name, "", "| CFL | " + " | ".join(RF) + " |", "|" + "---|" * (len(RF) + 1)]
        for c in CF:
            row = []
            for f in RF:
                x = cells.get("%g|%s|prod" % (c, f))
                if x is None or "error" in x:
                    row.append(".")
                    continue
                r = x["ritz_all"]
                h = x.get("arnoldi30_ritz")
                row.append(("%.3g / %.3g" % (r["minRe"], r["maxabs"]) if r["minRe"] is not None else "-")
                           + (" [A30 %.2g / %.2g]" % (h["minRe"], h["maxabs"]) if h and h["minRe"] is not None else ""))
            md.append("| %g | " % c + " | ".join(row) + " |")
        md.append("")
    # ---------------------------------------------------------------- cost
    md += ["## Cost of one M^-1 application ('prod' column), f units: counted / wall, and counted ratio to H", "",
           "Counted = f + Lx w_Lx + Sh w_Sh + S w_S + lu_c w_luc + Bmv w_B with unit weights measured in 1D in each "
           "process (results file 'unit_costs'; 1D weights are Python-overhead bound: T4's 3D w_S ~ 0.04 vs 1D ~0.4). "
           "Ratio vs H at the same CFL; heat-free states vs H of the heat-30 twin ('vs H@h30').", ""]
    CFm = ("F1", "F2", "F1-S3", "F2-S3", "F3k1-F1", "F3k2-F1", "F3k3-F1", "F3k1-F2", "F3k2-F2", "F3k3-F2", "F3ad-k2-F1",
           "F3ad-k2-F2")
    for name in P.STATE_NAMES:
        if name not in D:
            continue
        cells = D[name]["cells"]
        ref = D.get(TWIN.get(name, name), {}).get("cells", {})
        md += ["### %s%s" % (name, " (ratios vs H@%s)" % TWIN[name] if name in TWIN else ""), "",
               "| CFL | H | " + " | ".join(CFm) + " |", "|" + "---|" * (len(CFm) + 2)]
        for c in CF:
            h = ref.get("%g|H|prod" % c)
            hc = h.get("minv_counted_per_apply_f") if h else None
            hw = h.get("minv_wall_per_apply_f") if h else None
            row = ["%.3g / %.3g" % (hc, hw) if hc else "."]
            for f in CFm:
                x = cells.get("%g|%s|prod" % (c, f))
                if x is None or "minv_counted_per_apply_f" not in x:
                    row.append(".")
                    continue
                xc, xw = x["minv_counted_per_apply_f"], x["minv_wall_per_apply_f"]
                row.append("%.3g / %.3g (x%.2g)" % (xc, xw, xc / hc) if hc else "%.3g / %.3g" % (xc, xw))
            md.append("| %g | " % c + " | ".join(row) + " |")
        md.append("")
    # ---------------------------------------------------------------- pass / fail
    md += ["## Pass / fail vs the spec criteria", "",
           "FLAT: all cells CFL <= C_lim converged within the production cap and max its <= max(2 its(CFL1), its(CFL1)+4). "
           "COST: median over CFL <= C_lim of M^-1 cost / H cost <= 2 (F1/F2) or 4 (F3), counted (first verdict) and measured wall "
           "(second verdict: from the interleaved benchmark code/t1_walltime2.py at CFL 1/4/8 where it exists, else the sweep's "
           "per-cell walls, which are load-contaminated). '-exH' forms (heat CG 1e-10) are compared with H-exH (heat-only at the same heat CG).", "",
           "| state | C_lim | form | its CFL 0.5..C_lim | FLAT | counted ratio (median) | wall ratio (median) | COST | verdict |",
           "|---|---|---|---|---|---|---|---|---|"]
    wbf = os.path.join(RES, "walltime2__%s.json" % ws)
    WB = json.load(open(wbf))["cells"] if os.path.exists(wbf) else {}
    for name in P.STATE_NAMES:
        if name not in D:
            continue
        cells = D[name]["cells"]
        ref = D.get(TWIN.get(name, name), {}).get("cells", {})
        cl = clim(name)
        for f in MAIN:
            if f.startswith("H") or f.startswith("ALIN"):
                continue
            seq = [eff(cells, "%g|%s|prod" % (c, f)) for c in CF if c <= cl]
            if any(x is None for x in seq):
                continue
            if any("error" in x for x in seq):
                md.append("| %s | %g | %s | ERR | - | - | - | - | error |" % (name, cl, f))
                continue
            its = [x["its"] for x in seq]
            ok = all(x["status"] == "ok" and x.get("_flag") != "U" for x in seq)
            i1 = eff(cells, "1|%s|prod" % f)["its"]
            flat = ok and max(its) <= max(2 * i1, i1 + 4)
            rc, rw = [], []
            for c in CF:
                if c > cl:
                    continue
                x, h = cells.get("%g|%s|prod" % (c, f)), ref.get("%g|%s|prod" % (c, "H-exH" if f.endswith("exH") else "H"))
                if x and h and h.get("minv_counted_per_apply_f") and x.get("minv_counted_per_apply_f"):
                    rc.append(x["minv_counted_per_apply_f"] / h["minv_counted_per_apply_f"])
                    rw.append(x["minv_wall_per_apply_f"] / h["minv_wall_per_apply_f"])
            if WB:                                    # measured cost from the controlled benchmark (CFL 1/4/8 <= C_lim)
                rwb = []
                for c in (1.0, 4.0, 8.0):
                    if c > cl:
                        continue
                    xb = WB.get("%s|%g|%s" % (name, c, f))
                    if xb:
                        rwb.append(xb["ratio_to_H_median"])
                rw = rwb
            lim = 4.0 if fam(f) == "F3" else 2.0
            mc = float(np.median(rc)) if rc else None
            mw = float(np.median(rw)) if rw else None
            cost = (mc is not None and mc <= lim)
            cost_w = (mw is not None and mw <= lim)
            verdict = "PASS" if (flat and cost) else "FAIL(" + ",".join(([] if flat else ["flat"]) + ([] if cost else ["cost"])) + ")"
            verdict = ("FLAT " + ("yes" if flat else "no") + "; COST counted " + ("ok" if cost else "over") + ", measured "
                       + ("n/a" if mw is None else ("ok" if cost_w else "over")) + " -> " + verdict)
            summ["pass"]["%s|%s" % (name, f)] = {"its": its, "flat": flat, "cost_counted_med": mc, "cost_wall_med": mw,
                                                 "cost_ok": cost, "verdict": verdict}
            md.append("| %s | %g | %s | %s | %s | %s | %s | %s | %s |" % (
                name, cl, f, " ".join(str(i) if x["status"] == "ok" else ">%d" % i for i, x in zip(its, seq)),
                "yes" if flat else "no", "%.2f" % mc if mc else "-", "%.2f" % mw if mw else "-", "yes" if cost else "no", verdict))
    md.append("")
    # ---------------------------------------------------------------- dense cross-check
    dd = sorted(glob.glob(os.path.join(RES, "dense_*__%s.json" % ws)))
    if dd:
        md += ["## Dense cross-check (exact inner solves; A from the FD chord 'fd' and the dense Jacobian 'jac')", "",
               "| state | CFL | chord | form | min Re | n(Re<0) | max abs | GCRO dense its (tau_in / 1e-3) | sweep its prod / fix (production tolerances in M) |",
               "|---|---|---|---|---|---|---|---|---|"]
        for fn in dd:
            d = json.load(open(fn))
            sc = D.get(d["state"], {}).get("cells", {})
            for key, x in sorted(d["cells"].items(), key=lambda kv: (float(kv[0].split("|")[0]), kv[0])):
                g = x["gcro_dense_its"]
                gi = " / ".join("%s" % v[0] for v in g.values())
                sp_ = [sc.get("%g|%s|%s" % (x["cfl"], x["form"], col)) for col in ("prod", "fix")]
                md.append("| %s | %g | %s | %s | %.3g | %d | %.3g | %s | %s |" % (
                    d["state"], x["cfl"], x["chord"], x["form"], x["minRe"], x["n_neg"], x["maxabs"], gi,
                    " / ".join(its_str(s_) for s_ in sp_)))
        md.append("")
    # ---------------------------------------------------------------- controlled wall-time benchmark (v2)
    wf = os.path.join(RES, "walltime2__%s.json" % ws)
    if os.path.exists(wf):
        W = json.load(open(wf))["cells"]
        md += ["## Measured cost of one M^-1 application (interleaved benchmark, code/t1_walltime2.py)", "",
               "Per round: one f and one application of every form, shuffled, same vector; ratio to H taken inside each "
               "round ('-exH' forms vs H-exH); median over 11 rounds [25-75 percentile]. 1D numpy, laptop, 1 BLAS thread, "
               "machine shared with other streams. Counted cost per application: 1D unit weights / with T4's 3D w_S = 0.04.", "",
               "| state | CFL | form | wall (f) | measured ratio to H [p25, p75] | counted 1D (f) | counted, w_S 0.04 (f) | counted ratio, w_S 0.04 |",
               "|---|---|---|---|---|---|---|---|"]
        summ["walltime"] = {}
        for key, x in W.items():
            ref = W.get("%s|%g|%s" % (x["state"], x["cfl"], "H-exH" if x["form"].endswith("exH") else "H"))
            r3 = x["counted_wS0.04"] / ref["counted_wS0.04"] if ref and ref["counted_wS0.04"] else None
            summ["walltime"][key] = {"wall_f": x["wall_f_median"], "ratio": x["ratio_to_H_median"], "counted_ratio_wS0.04": r3}
            md.append("| %s | %g | %s | %.1f | %.2f [%.2f, %.2f] | %.1f | %.1f | %s |" % (
                x["state"], x["cfl"], x["form"], x["wall_f_median"], x["ratio_to_H_median"], x["ratio_to_H_p25_p75"][0],
                x["ratio_to_H_p25_p75"][1], x["counted_1D"], x["counted_wS0.04"], "-" if r3 is None else "%.2f" % r3))
        md.append("")
    open(os.path.join(RES, "T1_tables.md"), "w", encoding="utf-8").write("\n".join(md))
    json.dump(summ, open(os.path.join(RES, "T1_summary.json"), "w"), indent=1)
    print("wrote", os.path.join(RES, "T1_tables.md"), len(md), "lines")


if __name__ == "__main__":
    main()
