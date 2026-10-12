"""L-A5 tables + plots from results/A5/cells/*.json -> results/A5/tables_A5.md, results/A5/plots/*.png,
results/A5/summary_A5.json.  Plots: math-only labels, no annotations."""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results", "A5")
PLOTS = os.path.join(RES, "plots")
os.makedirs(PLOTS, exist_ok=True)
COL = {"H": "#2a78d6", "P": "#eb6834", "F": "#1baf7a", "Froe": "#eda100", "FH": "#e87ba4", "P2": "#eda100", "Froe": "#008300"}
MLAB = {"H": r"$M_H$", "P": r"$M_P$", "F": r"$M_F$", "Froe": r"$M_F^{\rm Roe}$", "FH": r"$M_{FH}$", "P2": r"$M_{P2}$"}
CFLS = (1, 2, 4, 8)
BL = ["[0,0.5)", "[0.5,1)", "[1,2)", "[2,3)", "[3,4)", "[4,6)", "[6,8)", "[8,inf)"]


def load():
    cells = {}
    for fn in glob.glob(os.path.join(RES, "cells", "*.json")):
        d = json.load(open(fn))
        cells[(d["state"], d["weights"], d["cfl"])] = d
    return cells


def g(d, key, tc):
    r = d["gcro"][key].get(tc)
    if r is None:
        return "-"
    s = "%d" % r["its"]
    if r["status"] != "ok":
        s += "(%s)" % {"inner_cap": "cap", "nonfinite": "nan"}.get(r["status"], r["status"])
    if r.get("false_claims"):
        s += "f%d" % r["false_claims"]
    return s


def mode_band(lst):
    b = [e["band"] for e in lst]
    vals, cnt = np.unique(b, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnt)}


def measured_bands(d, key):
    ex = d["M"][key]["extremes"]
    return mode_band(ex["smallest_Re"]), mode_band(ex["largest_abs"])


def sym_crit(d, key):
    rows = [r for r in d["symbol_bands"] if not r.get("empty")]
    bmin = rows[int(np.argmin([r[key]["minRe"] for r in rows]))]["band"]
    bmax = rows[int(np.argmax([r[key]["maxabs"] for r in rows]))]["band"]
    return bmin, bmax


def main():
    cells = load()
    states = sorted(set(k[0] for k in cells))
    md = ["# L-A5 tables (code/a5_tables.py; cells in results/A5/cells)", "",
          "M_H = E(X) (exact T-form heat block); M_P = E(X) mu0(B_P); M_F = per-mode exact inverse at the mean state "
          "(code symbol); M_F^Roe = same with the spec-appendix Roe symbol. GCRO(10), tau_in of the state, cap 100: "
          "'G0' = production first residual, monitor / restart = true-residual mode; 'white' = white right side. "
          "(cap) = inner cap hit, fN = N false convergence claims.", ""]
    summ = {}
    for wn in ("pe_pfloor", "pe_run"):
        for stn in states:
            ks = [(stn, wn, c) for c in CFLS if (stn, wn, c) in cells]
            if not ks:
                continue
            d0 = cells[ks[0]]
            inf = d0["info"]
            md += ["## %s — %s" % (stn, wn), "", inf["desc"] + ". kap0 = %.4g, kappa ratio across domain %.2f, max |u|/c %.2f."
                   % (inf["kap0"], inf["kappa_ratio"], inf["u_over_c_max"]), ""]
            md += ["| CFL | |x|max | |x_k|/|B_k| (crit) | M | min Re | max abs | min abs | # Re<0 | GCRO G0 mon/rst | white mon/rst |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            for k in ks:
                d = cells[k]
                pc = d["info"]["per_cfl"][str(k[2])]
                rat = "%.2f" % pc["ratio_xB"] if "ratio_xB" in pc else "-"
                for key in ("H", "P", "P2", "F", "Froe", "FH"):
                    s = d["M"][key]["stats"]
                    md.append("| %g | %.0f | %s | %s | %.3g | %.3g | %.3g | %d | %s / %s | %s / %s |" % (
                        k[2], pc["x_max_heat"], rat, key, s["minRe"], s["maxabs"], s["minabs"], s["nReNeg"],
                        g(d, key, "monitor"), g(d, key, "restart"), g(d, key, "white_monitor"), g(d, key, "white_restart")))
                    summ.setdefault(wn, {}).setdefault(stn, {}).setdefault(str(k[2]), {})[key] = {
                        "stats": s, "gcro": {t: d["gcro"][key][t]["its"] for t in d["gcro"][key]},
                        "status": {t: d["gcro"][key][t]["status"] for t in d["gcro"][key]}}
            md.append("")
            # band location
            md += ["Band location (spec v2 bands of |B_k| = dt (c+|u|)_max |k|: " + ", ".join("%d=%s" % (i, l) for i, l in enumerate(BL)) +
                   "; predicted critical: 3, 4). Symbol: band of min Re / of max |lam| of Mhat^-1 Ahat. Dense: dominant band of the"
                   " 10 smallest-Re / 10 largest-|lam| eigenvectors of M^-1 A (band: count). H onset: smallest |B_k| (exact /"
                   " central-6 symbol) of a mode with Re lam_H < 0 (2 sqrt 2 = 2.83). X check: max |eig(Ahat^-1 Ahat) - 1|.", "",
                   "| CFL | P symbol minRe/maxabs | P dense smallest Re | P dense largest abs | P2 dense largest abs | H symbol minRe/maxabs | H dense smallest Re | H onset B / B_s6 | X check |",
                   "|---|---|---|---|---|---|---|---|---|"]
            for k in ks:
                d = cells[k]
                on = d["pred_bands"]["onset"]
                pm, pa = measured_bands(d, "P")
                hm, ha = measured_bands(d, "H")
                p2m, p2a = measured_bands(d, "P2")
                ons = ("%.2f / %.2f" % (on["H_first_neg_B"], on["H_first_neg_Bs6"])) if on["H_first_neg_B"] is not None else "none"
                md.append("| %g | %d / %d | %s | %s | %s | %d / %d | %s | %s | %.1e |" % (k[2], *sym_crit(d, "P"), pm, pa, p2a,
                                                                         *sym_crit(d, "H"), hm, ons, on["X_dev_max"]))
                summ[wn][stn][str(k[2])]["bands"] = {"P_sym": sym_crit(d, "P"), "P_dense_minRe": pm, "P_dense_maxabs": pa,
                                                     "P2_dense_maxabs": p2a, "H_sym": sym_crit(d, "H"), "H_dense_minRe": hm,
                                                     "H_onset": on}
            md.append("")
            # symbol band table at CFL 4 and 8
            for c in CFLS:
                if (stn, wn, c) not in cells:
                    continue
                d = cells[(stn, wn, c)]
                md += ["Symbol bands, CFL %g:" % c, "",
                       "| band | |k| range | x_k range | |B_k| (exact) | |B_k| central-6 | |x_k|/|B_k| | W_{n+1}(x_k) | H minRe / maxabs / minabs / #neg | P minRe / maxabs / minabs / #neg |",
                       "|---|---|---|---|---|---|---|---|---|"]
                for r in d["symbol_bands"]:
                    if r.get("empty"):
                        md.append("| %s | - | | | | | | | |" % r["label"])
                        continue
                    rr = r["ratio_xB_range"]
                    star = "*" if r["band"] in (3, 4) else ""
                    md.append("| %s%s | %d-%d | %.2f..%.2f | %.2f..%.2f | %.2f..%.2f | %s | %.3f..%.3f | %.3g / %.3g / %.3g / %d | %.3g / %.3g / %.3g / %d |" % (
                        r["label"], star, r["k_range"][0], r["k_range"][1], r["x_range"][1], r["x_range"][0],
                        r["B_range"][0], r["B_range"][1], r["Bs6_range"][0], r["Bs6_range"][1], ("%.2f..%.2f" % tuple(rr)) if rr else "-",
                        r["Wnp1_at_x"][0], r["Wnp1_at_x"][1], r["H"]["minRe"], r["H"]["maxabs"], r["H"]["minabs"], r["H"]["nReNeg"],
                        r["P"]["minRe"], r["P"]["maxabs"], r["P"]["minabs"], r["P"]["nReNeg"]))
                md.append("")
            if wn == "pe_pfloor":
                plot_state(cells, stn, wn)
    open(os.path.join(RES, "tables_A5.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(summ, open(os.path.join(RES, "summary_A5.json"), "w"), indent=1)
    plot_degradation(cells)


def plot_state(cells, stn, wn):
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True)
    rng = np.random.default_rng(0)
    for j, c in enumerate(CFLS):
        d = cells.get((stn, wn, c))
        if d is None:
            continue
        for key in ("H", "P", "P2", "F"):
            e = d["eig"][key]
            re, im, dom = np.array(e["re"]), np.array(e["im"]), np.array(e["dom"])
            x = dom + 0.5 + rng.uniform(-0.35, 0.35, dom.size)
            axs[0, j].scatter(x, re, s=9, c=COL[key], alpha=0.6, label=MLAB[key], linewidths=0)
            axs[1, j].scatter(x, np.abs(re + 1j * im), s=9, c=COL[key], alpha=0.6, linewidths=0)
        for b in (3, 4):
            for a in axs[:, j]:
                a.axvspan(b, b + 1, color="0.88", zorder=0)
        axs[0, j].axhline(0, color="0.5", lw=0.8)
        axs[1, j].set_yscale("log")
        axs[0, j].set_title(r"$\mathrm{CFL}=%g$" % c)
        axs[1, j].set_xlabel(r"$|B_k|$")
        axs[1, j].set_xticks(np.arange(8))
        axs[1, j].set_xticklabels(["0", "0.5", "1", "2", "3", "4", "6", "8"], fontsize=7)
    axs[0, 0].set_ylabel(r"$\mathrm{Re}\,\lambda$")
    axs[1, 0].set_ylabel(r"$|\lambda|$")
    axs[0, 0].legend(loc="lower left", fontsize=8, markerscale=2)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "bandspec_%s_%s.png" % (stn, wn)), dpi=130)
    plt.close(fig)


def plot_degradation(cells):
    wn = "pe_pfloor"
    for base in ("r5", "h30"):
        tv = [("wave_rest_%s" % base, 1.0)] + [("tvar%d_%s" % (k, base), float(k)) for k in (2, 5, 27)]
        uv = [("wave_rest_%s" % base, 0.0), ("uvar010_%s" % base, 0.10), ("uvar035_%s" % base, 0.35)]
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, ser, xl, logx in ((axs[0], tv, r"$\kappa_{\max}/\kappa_{\min}$", True), (axs[1], uv, r"$|u|_{\max}/c$", False)):
            for c, ls in zip((4, 8), ("-", "--")):
                for key in ("H", "P", "P2", "F", "FH"):
                    xs, ys = [], []
                    for nm, xv in ser:
                        d = cells.get((nm, wn, c))
                        if d is None:
                            continue
                        r = d["gcro"][key]["white_monitor"]
                        xs.append(xv)
                        ys.append(r["its"])
                    if xs:
                        ax.plot(xs, ys, ls, color=COL[key], marker="o", ms=5, lw=2,
                                label=MLAB[key] + (r"$,\ \mathrm{CFL}=%g$" % c))
            if logx:
                ax.set_xscale("log")
            ax.set_xlabel(xl)
        axs[0].set_ylabel(r"$n_{\rm GCRO}$")
        axs[0].legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS, "degradation_%s.png" % base), dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
