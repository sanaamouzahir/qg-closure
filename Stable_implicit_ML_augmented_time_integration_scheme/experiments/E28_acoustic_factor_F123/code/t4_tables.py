"""E28 T4: tables from results/T4/*.json(l) -> results/T4/T4_tables.md (+ T4_summary.json).
Counted cost per mu^-1 application in f units uses the 3D JIT weights measured against the REAL JAX-Fluids f at 32^3
(t4_ws_jax_thr1.json): w_S (complex S matvec), w_Sr (real surrogate matvec), w_rb (rhs + back-substitution of ONE
shifted solve), w_fft (one FFT conditioner apply); conditioner applies counted as one per scalar iteration (+1 COCG).
Raw counts and measured 1D walls are always shown next to it; the counted column is never folded into them."""
import glob
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E28 = os.path.dirname(HERE)
RES = os.path.join(E28, "results", "T4")
CFLS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)


def jl(pattern):
    rows = []
    for p in sorted(glob.glob(os.path.join(RES, pattern))):
        if "smoke" in p:
            continue
        for line in open(p):
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def weights3d():
    p = os.path.join(RES, "t4_ws_jax_thr1.json")
    d = json.load(open(p))
    r = [x for x in d["rows"] if x["N"] == 32 and "t_f_jxf" in x]
    r = r[0] if r else d["rows"][-1]
    return {"w_S": r["w_S_vs_jxf"], "w_Sr": r["w_S_real_vs_jxf"], "w_rb": r["w_rhs_back_vs_jxf"],
            "w_fft": r["w_fft_vs_jxf"], "N": r["N"]}


def ws_table(md):
    md += ["## 1. w_S: wall of one complex shifted-solve scalar matvec S / wall of one f", "",
           "Laptop Intel Core Ultra 7 255U (12 cores / 14 logical, 16 GB, Windows 11), ONE thread (OMP/OPENBLAS/MKL = 1; "
           "XLA intra-op 1). Median of many repeats (perf_counter); p10 in brackets. Other E28 streams were running, so "
           "1D numbers scatter about +-30% between repeats. ALL walls in this file are 'loaded' (laptop shared with "
           "other streams) until the quiet-window re-timing; counts are unaffected. S = the F1 scalar operator (1D: momentum form, 3 D6 per "
           "matvec; 3D: pressure-like unknown, 9 D6 per matvec), complex128, CFL 8.", "",
           "| dim, grid | backend | state | t_f (s) | t_S (s) | w_S | w_S real-shift | w rhs+back (one shift) | w FFT apply |",
           "|---|---|---|---|---|---|---|---|---|"]
    p = os.path.join(RES, "t4_ws_numpy_thr1.json")
    if os.path.exists(p):
        for r in json.load(open(p))["rows"]:
            md.append("| %s %s | numpy (f = %s) | %s | %.2e [%.2e] | %.2e [%.2e] | **%.3f** | %.3f | %.3f | %.3f |" % (
                r["dim"], ("N=%d" % r["N"]) if r["dim"] == "1D" else "16^3",
                "WENO5-Z euler1dh.f_full" if r["dim"] == "1D" else "toy LF-WENO5-Z + heat",
                r["state"], r["t_f"]["median"], r["t_f"]["p10"], r["t_S"]["median"], r["t_S"]["p10"], r["w_S"],
                r["w_S_real"], r["w_rhs_back"], r["w_fft"]))
    p = os.path.join(RES, "t4_ws_jax_thr1.json")
    if os.path.exists(p):
        for r in json.load(open(p))["rows"]:
            for den, lab in (("jxf", "REAL JAX-Fluids (term set C, limiters on)"), ("toy", "JAX toy f")):
                if "t_f_" + den not in r:
                    continue
                md.append("| 3D %d^3 | JAX CPU jit (f = %s) | sound wave at rest | %.2e [%.2e] | %.2e [%.2e] | **%.3f** | %.3f | %.3f | %.3f |" % (
                    r["N"], lab, r["t_f_" + den]["median"], r["t_f_" + den]["p10"], r["t_S"]["median"],
                    r["t_S"]["p10"], r["w_S_vs_" + den], r["w_S_real_vs_" + den], r["w_rhs_back_vs_" + den],
                    r["w_fft_vs_" + den]))
    ilv = [os.path.join(RES, "t4_ws_interleaved_%s.json" % b) for b in ("numpy", "jax")]
    if any(os.path.exists(x) for x in ilv):
        md += ["", "**Re-timed 'loaded, interleaved'** (one process, f and S alternated pair by pair, median of the pairwise "
               "ratios; the load-robust measurement; the table above was back to back under load):", "",
               "| dim, grid | f | median w_S [p10, p90] | t_f median (s) | t_S median (s) |", "|---|---|---|---|---|"]
        for x in ilv:
            if os.path.exists(x):
                for r in json.load(open(x))["rows"]:
                    md.append("| %s %s | %s (%s) | **%.3f** [%.3f, %.3f] | %.2e | %.2e |" % (
                        r["dim"], r["N"], r["f"], r["state"], r["w_median"], r["w_p10"], r["w_p90"], r["t_f_median"],
                        r["t_S_median"]))
    p = os.path.join(RES, "t4_ws_f2_1d.json")
    if os.path.exists(p):
        md += ["", "1D F2 vs F1 (N = 128, CFL 8, numpy, over the WENO5-Z f): F2's S includes one nested P^-1 "
               "(banded LU in 1D; an advection-shift solve in 3D).", "",
               "| state | w_S F1 | w_S F2 | w of one P^-1 |", "|---|---|---|---|"]
        for r in json.load(open(p))["rows"]:
            md.append("| %s | %.3f | %.3f | %.3f |" % (r["state"], r["w_S_F1"], r["w_S_F2"], r["w_Pinv"]))
    md.append("")


def fmt_its(recs):
    a, b = recs[0]["its"], recs[1]["its"]
    if not all(x["finite"] for x in recs):
        return "nf"
    s = str(a) if a == b else "%d/%d" % (a, b)
    if any(x["breakdown"] for x in recs):
        s += "b"
    if any(abs(x["its"]) >= 2000 for x in recs):
        s = "cap"
    if any(x["true_rel"] > 10 * 1e-3 and x["its"] < 2000 for x in recs):
        s += "!"
    return s


def iters_table(md, rows):
    md += ["## 2. Iterations per shift vs CFL and blend weight w", "",
           "ONE shifted solve (B - r I) x = q per entry, scalar S solved to relative 1e-3 with Jacobi conditioning. "
           "Entry = iterations for shift r1 (r2 identical unless shown a/b: r2 = conj r1 and q is real). "
           "'cap' = 2000 matvecs without convergence; 'b' = COCG breakdown. Right side G0 = H^-1 G0 (the vector the "
           "product hands to mu^-1), [random in brackets]. CFL = (c+|u|) dt/dx. F2 = F1 at rest (not repeated). "
           "w = 'hc' is the cellwise s/(1+s) blend (its mean / max given). 'nf' = non-finite right side "
           "(heater at CFL >= 1: the step's predictor state has negative pressure, so G0 = NaN; classified non-finite); "
           "'*' = the substitute right side H^-1 (dt f(u_n)) used there instead.", ""]
    by = defaultdict(dict)
    for r in rows:
        if r["tol"] != 1e-3:
            continue
        by[(r["state"], r["form"], str(r["w"]), r["method"])][(r["cfl"], r["rhs"])] = r
    mism = sum(1 for r in rows for _ in [0] if r["shifts"][0]["its"] != r["shifts"][1]["its"])
    md.append("Shift-pair consistency: %d of %d rows have different counts for r1 and r2 (expected 0)." % (mism, len(rows)))
    md.append("")
    for meth in ("gmres", "cocg"):
        md += ["### %s + Jacobi, tol 1e-3" % meth.upper(), "",
               "| state | form | w | " + " | ".join("CFL %g" % c for c in CFLS) + " |",
               "|---|---|---|" + "---|" * len(CFLS)]
        for key in sorted(k for k in by if k[3] == meth):
            st, form, w, _ = key
            cells = []
            wdesc = w
            for c in CFLS:
                g = by[key].get((c, "dtf"))
                star = "*" if g is not None else ""
                g = g if g is not None else by[key].get((c, "G0"))
                rr = by[key].get((c, "random"))
                if g is None:
                    cells.append("-")
                    continue
                if w == "hc":
                    wdesc = "hc"
                cells.append("%s%s [%s]" % (fmt_its(g["shifts"]), star, fmt_its(rr["shifts"]) if rr else "-"))
            md.append("| %s | %s | %s | %s |" % (st, form, wdesc, " | ".join(cells)))
        md.append("")
    # hc blend weight values
    md += ["Blend weight 'hc' (cellwise w = s/(1+s)) per state and CFL: mean [max].", "",
           "| state | " + " | ".join("CFL %g" % c for c in CFLS) + " |", "|---|" + "---|" * len(CFLS)]
    hw = defaultdict(dict)
    for r in rows:
        if str(r["w"]) == "hc":
            hw[r["state"]][r["cfl"]] = (r["w_mean"], r["w_max"])
    for st in sorted(hw):
        md.append("| %s | %s |" % (st, " | ".join(("%.3f [%.3f]" % hw[st][c]) if c in hw[st] else "-" for c in CFLS)))
    md.append("")


def cond_table(md, rows, W):
    md += ["## 3. Conditioners for the shifted scalar solve (w = hc, tol 1e-3)", "",
           "Per shift iterations (r1 = r2 counts), right side G0 [random]. Then, per (state, form, method, conditioner), "
           "totals over CFL 0.5..16 for ONE mu^-1 application (two shifted solves, G0 right side): complex S matvecs, "
           "real surrogate matvecs, measured 1D wall (numpy, N = 128), and the counted 3D cost in f units "
           "(= nS w_S + nSr w_Sr + 2 w_rb + conditioner applies x w_fft for FFT; weights from the JIT vs real "
           "JAX-Fluids 32^3 measurement: w_S %.3f, w_Sr %.3f, w_rb %.3f, w_fft %.3f). rsLU = exact real-shifted "
           "inverse (reference, not 3D-portable as such). COCG on F2 is invalid (non-symmetric S): shown for the "
           "record." % (W["w_S"], W["w_Sr"], W["w_rb"], W["w_fft"]), ""]
    by = defaultdict(dict)
    for r in rows:
        by[(r["state"], r["form"], r["method"], r["cond"])][(r["cfl"], r["rhs"])] = r
    md += ["| state | form | method + conditioner | " + " | ".join("CFL %g" % c for c in CFLS) +
           " | max S/mu^-1 | max wall/mu^-1 (ms, 1D) | max counted f/mu^-1 (3D) |",
           "|---|---|---|" + "---|" * len(CFLS) + "---|---|---|"]
    summ = {}
    order = {"none": 0, "jacobi": 1, "fft": 2, "rsLU": 3, "rsK": 4}
    for key in sorted(by, key=lambda k: (k[0], k[1], k[2], order.get(k[3], 9))):
        st, form, meth, cn = key
        cells, nS_l, wall_l, cost_l = [], [], [], []
        for c in CFLS:
            g = by[key].get((c, "dtf"))
            star = "*" if g is not None else ""
            g = g if g is not None else by[key].get((c, "G0"))
            rr = by[key].get((c, "random"))
            if g is None:
                cells.append("-")
                continue
            cells.append("%s%s [%s]" % (fmt_its(g["shifts"]), star, fmt_its(rr["shifts"]) if rr else "-"))
            nS = sum(x["nS"] for x in g["shifts"])
            nSr = sum(x["nSr"] for x in g["shifts"])
            napp = sum(abs(x["its"]) + (1 if meth == "cocg" else 0) for x in g["shifts"])
            cost = nS * W["w_S"] + nSr * W["w_Sr"] + 2 * W["w_rb"] + (napp * W["w_fft"] if cn == "fft" else 0.0)
            nS_l.append(nS); wall_l.append(sum(x["wall"] for x in g["shifts"])); cost_l.append(cost)
            summ.setdefault(key, {})[c] = {"nS": nS, "nSr": nSr, "wall": wall_l[-1], "cost": cost,
                                           "its": g["shifts"][0]["its"]}
        if nS_l:
            md.append("| %s | %s | %s + %s | %s | %d | %.1f | %.2f |" % (st, form, meth, cn, " | ".join(cells),
                                                                      max(nS_l), 1e3 * max(wall_l), max(cost_l)))
    md.append("")
    return summ


def tau_tables(md, rows, W, label="", sec="4"):
    md += ["## %s. tau_ac ladder (%s): outer GCRO(10) counts vs the inner tolerance of the shifted solves" % (sec, label), "",
           "Isolated inner solve A delta = G0 (T1 library harness: linear-weight chord, H = kappa' 6c heat block, "
           "GCRO(10), empty kept space, outer tol = production tau_in: 3e-2 at rest, 3e-3 flowing; cap 100). "
           "ref = exact mu^-1 (scalar S by LU) in the same harness. Criterion 'keeps': outer its <= max(ref + 1, "
           "1.1 ref) and status ok (HEADLINE section: cells marked by a re-solve with GCRO true_check replace their earlier "
           "rows, which had false convergences from kept-space drift). Cells whose exact-mu^-1 reference itself hits the inner cap (100) are listed in 4a but "
           "excluded from 4b (no tolerance can keep a count the exact factor does not reach). Entry = loosest tau_ac; S/M = complex S matvecs per M^-1.", ""]
    by = defaultdict(dict)
    refs = {}
    for r in rows:
        k = (r["state"], r["form"], r["cfl"])
        if r["tau_ac"] == "exact":
            refs[k] = r
        else:
            by[k][(r["method"], r["cond"], r["tau_ac"])] = r
    keepset = {("gmres", "none"), ("gmres", "fft"), ("gmres", "rsK"), ("cocg", "jacobi"), ("cocg", "fft")}
    combos = sorted({c for d in by.values() for c in d if (c[0], c[1]) in keepset and c[2] in (1e-1, 1e-2, 1e-3, 1e-6)},
                    key=lambda x: (x[0], x[1], -x[2]))
    taus = sorted({c[2] for c in combos}, reverse=True)
    mc = sorted({(c[0], c[1]) for c in combos})
    # per-cell table: for each (method, cond) the loosest tau that keeps, and S/M there
    md += ["### %sa. Loosest tau_ac that keeps the exact count, per cell (S matvecs per M^-1 at that tau)" % sec, "",
           "| state | form | CFL | ref its | " + " | ".join("%s+%s" % x for x in mc) + " |",
           "|---|---|---|---|" + "---|" * len(mc)]
    for k in sorted(by):
        ref = refs.get(k)
        cells = []
        for (m, c) in mc:
            best = None
            for t in taus:
                r = by[k].get((m, c, t))
                if r and r["keeps"]:
                    best = r
                    break
            cells.append("%g (%.1f)" % (best["tau_ac"], best["S_per_minv"]) if best else "none")
        md.append("| %s | %s | %g | %s | %s |" % (k[0], k[1], k[2], (str(ref["outer_its"]) + ("" if ref["status"] == "ok" else " (" + ref["status"] + ")")) if ref else "-", " | ".join(cells)))
    md.append("")
    # global: for each form, (m, c, tau) that keeps on ALL cells, and the total counted cost
    md += ["### %sb. Settings that keep the exact count on EVERY cell of a form; total cost over the cells" % sec, "",
           "Total = sum over cells of outer its x per-M^-1 cost; counted f units per M^-1 = S/M w_S + Sr/M w_Sr + "
           "2 w_rb (+ FFT applies ~ S/M x w_fft). Wall = measured 1D seconds (LOADED) in mu^-1 over the whole inner solve. "
           "Cells whose exact count is >= 50 (half the cap) are noise-limited: there even tau_ac 1e-6 moves the count by "
           "+-20-40 (e.g. heat-1000 wave CFL 4: exact 56, GMRES+none at 1e-6 hits the cap, at 0.1 gives 56), so the "
           "'ref < 50' column is the discriminating one. All counts are the TWO-SOLVE mu^-1 form.", "",
           "| form | method + conditioner | tau_ac | cells kept / total | kept / total, cells with ref < 50 | max outer excess | total counted f (mu^-1 only) | total wall mu^-1 (s, 1D) | worst cell |",
           "|---|---|---|---|---|---|---|---|---|"]
    res = []
    for form in ("F1", "F2"):
        cells = [k for k in by if k[1] == form]
        if not cells:
            continue
        for (m, c) in mc:
            for t in taus:
                kept, tot, excess, totw, worst, wex = 0, 0.0, -99, 0.0, None, -99
                kept50, n50 = 0, 0
                n = 0
                for k in cells:
                    r = by[k].get((m, c, t))
                    if r is None or k not in refs or refs[k]["status"] != "ok":
                        continue                      # cells whose EXACT reference is capped/failed are excluded
                    n += 1
                    ref = refs[k]["outer_its"]
                    if r["keeps"]:
                        kept += 1
                    if ref < 50:
                        n50 += 1
                        kept50 += int(bool(r["keeps"]))
                    if r["outer_its"] is not None:
                        ex = r["outer_its"] - ref
                        excess = max(excess, ex)
                        if not r["keeps"] and ex > wex:
                            wex = ex
                            worst = "%s CFL %g (%s vs %s, %s)" % (k[0], k[2], r["outer_its"], ref, r["status"])
                    elif worst is None:
                        worst = "%s CFL %g (%s)" % (k[0], k[2], r["status"])
                    per = (r["S_per_minv"] * W["w_S"] + r["Sr_per_minv"] * W["w_Sr"] + 2 * W["w_rb"]
                           + (r["S_per_minv"] * W["w_fft"] if c == "fft" else 0.0))
                    tot += per * r["n_minv"]
                    totw += r["wall_mu_per_minv"] * r["n_minv"]
                if n == 0:
                    continue
                res.append({"form": form, "method": m, "cond": c, "tau": t, "kept": kept, "n": n, "excess": excess,
                            "total_cost": tot, "total_wall": totw, "worst": worst, "kept50": kept50, "n50": n50})
        for e in sorted([x for x in res if x["form"] == form], key=lambda x: (x["kept"] < x["n"], x["total_cost"])):
            md.append("| %s | %s + %s | %g | %d / %d | %d / %d | %+d | %.1f | %.2f | %s |" % (
                e["form"], e["method"], e["cond"], e["tau"], e["kept"], e["n"], e["kept50"], e["n50"], e["excess"], e["total_cost"],
                e["total_wall"], e["worst"] or "-"))
        # exact reference cost line
        tot = 0.0
        for k in cells:
            if k in refs:
                tot += refs[k]["n_minv"] * 2 * W["w_rb"]
        md.append("| %s | exact (LU on S; not 3D-portable) | - | ref | ref | 0 | (%.1f rhs/back only) | - | - |" % (form, tot))
        md.append("")
    return res


def main():
    md = ["# E28 T4 tables (cost model)", "",
          "Generated by code/t4_tables.py from results/T4/. Weights: option B (mu roots 2.416667 +- 1.469599 i) "
          "unless a row says otherwise. Every count from T6's corrected GMRES (unitary complex Givens, Z stored) or "
          "COCG; E18's GMRES column is superseded (non-unitary rotation; see LOG).", ""]
    ws_table(md)
    W = weights3d()
    it = jl("iters_*.jsonl")
    if it:
        iters_table(md, it)
    cd = jl("cond_*.jsonl")
    summ = cond_table(md, cd, W) if cd else {}
    ta = jl("tau_*.jsonl")
    exh0 = [r for r in ta if r.get("tau_cg", "prod") != "prod"]
    tc_cells = {(r["state"], r["cfl"], r["form"]) for r in exh0 if r.get("true_check")}
    # a cell re-solved with GCRO(true_check) REPLACES its earlier rows (kept-space drift false convergences; LOG)
    exh = [r for r in exh0 if r.get("true_check") or (r["state"], r["cfl"], r["form"]) not in tc_cells]
    prod = [r for r in ta if r.get("tau_cg", "prod") == "prod"]
    res = tau_tables(md, exh, W, "HEADLINE: exact heat block, heat CG 1e-10", "4") if exh else []
    res_p = tau_tables(md, prod, W, "secondary: production heat block, heat CG 1e-3 (nonlinear H; counts scatter)", "5") if prod else []
    open(os.path.join(RES, "T4_tables.md"), "w", encoding="utf-8").write("\n".join(md))
    json.dump({"weights3d": W, "tau_global": res, "tau_global_prodH": res_p, "n_iters_rows": len(it), "n_cond_rows": len(cd),
               "n_tau_rows": len(ta)}, open(os.path.join(RES, "T4_summary.json"), "w"), indent=1, default=str)
    print("rows: iters %d cond %d tau %d" % (len(it), len(cd), len(ta)))


if __name__ == "__main__":
    main()
