"""L-A1 tables + plots: symbol side (results/A1/symbols_N*_*.json) with the H1 / H2 band predictions, run side
(results/A1/arnoldi/*.json): Ritz extremes, 60-vs-100 convergence, band of the 20 extreme Ritz vectors, GCRO counts,
the H1/H2 decision table.  -> results/A1/tables_A1.md, results/A1/plots/*.png (math-only labels)."""
import glob
import json
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results", "A1")
PL = os.path.join(RES, "plots")
os.makedirs(PL, exist_ok=True)
EDGES = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, np.inf]
LAB = ["[0,0.5)", "[0.5,1)", "[1,2)", "[2,3)", "[3,4)", "[4,6)", "[6,8)", "[8,inf)"]
TH_PEAK = 1.9360693046277817            # argmax of s6 on (0, pi)
COL = {"H": "#2a78d6", "P": "#eb6834", "P2": "#eda100", "X": "#1baf7a"}
MLAB = {"H": r"$M_H$", "P": r"$M_P$", "P2": r"$M_{P2}$", "X": r"$M_X$"}


def band(B):
    return int(np.clip(np.searchsorted(EDGES, B, side="right") - 1, 0, 7))


def pred_H1(cfl):
    return [3, 4]


def pred_H2(cfl):
    """bands covered by the s6-peak modes, from one direction at the peak (axis) to all three (diagonal)."""
    lo, hi = TH_PEAK * cfl, TH_PEAK * cfl * math.sqrt(3)
    return list(range(band(lo), band(hi) + 1))


def fmt_bands(bs):
    return ",".join(LAB[b] for b in bs)


def main():
    md = ["# L-A1 tables (code/a1_tables.py)", "",
          "Bands: |B_k| = dt (c+|u|)_max |k| (exact wavenumber). H1 prediction: [2,3),[3,4) at every CFL (present at rest)."
          " H2 prediction: the s6-peak modes, |B| from CFL*theta_peak (axis) to CFL*theta_peak*sqrt(3) (diagonal),"
          " theta_peak = %.3f (absent at rest, removed by the boost)." % TH_PEAK, ""]
    for fn in sorted(glob.glob(os.path.join(RES, "symbols_N*_*.json"))):
        d = json.load(open(fn))
        md += ["## Symbol side, N = %d (kappa x%g), weights %s" % (d["N"], d["ks"], d["weights"]), ""]
        for c, r in d["cfl"].items():
            cfl = float(c)
            md += ["CFL %s (M = %.1f, dt = %.4g, |x|max symbol %.0f, w_mean(B_P) %.3f; H onset |B| = %s; P onset %s; X check %.1e;"
                   " uniform-flow exactness |X^-1 A v - v| = %s). H1 bands: %s. H2 bands: %s." % (
                       c, r["M"], r["dt"], r["x_max_symbol"], r["w_mean_BP"],
                       "%.2f" % r["H_onset_B"] if r["H_onset_B"] else "none", r["P_onset_B"] or "none", r["X_dev_max"],
                       "%.1e" % r["exactness_uniform_flow"]["rel_err"] if "exactness_uniform_flow" in r else "-",
                       fmt_bands(pred_H1(cfl)), fmt_bands(pred_H2(cfl))), "",
                   "| band | |k|_inf | modes | |x_k|/|B_k| | W_{n+1}(x_k) | H min Re / max abs / min abs / #neg | P min Re / max abs / min abs / #neg | X dev | H1 | H2 |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            for row in r["rows"]:
                if row.get("empty"):
                    md.append("| %s | – | 0 | | | | | | %s | %s |" % (row["label"], "*" if row["band"] in pred_H1(cfl) else "",
                                                                    "*" if row["band"] in pred_H2(cfl) else ""))
                    continue
                rr = row["ratio_xB"]
                md.append("| %s | %d–%d | %d | %s | %.3f–%.3f | %.3g / %.3g / %.3g / %d | %.3g / %.3g / %.3g / %d | %.0e | %s | %s |" % (
                    row["label"], row["kinf_range"][0], row["kinf_range"][1], row["n_modes"],
                    ("%.2f–%.2f" % tuple(rr)) if rr else "–", row["Wnp1_at_x"][0], row["Wnp1_at_x"][1],
                    row["H"]["minRe"], row["H"]["maxabs"], row["H"]["minabs"], row["H"]["nReNeg"],
                    row["P"]["minRe"], row["P"]["maxabs"], row["P"]["minabs"], row["P"]["nReNeg"], row["X_dev"],
                    "*" if row["band"] in pred_H1(cfl) else "", "*" if row["band"] in pred_H2(cfl) else ""))
            md.append("")
    cells = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, "arnoldi", "*.json")))]
    if cells:
        md += ["## Run side (Arnoldi on the real operator, exact inner solves; GCRO = one production isolated solve)", "",
               "| variant | N | CFL | arm | m | min Re | max abs | min abs | #Re<0 | max move of the 20 extremes (nearest Ritz value at 60, or at 100 when m = 140) | bands of 10 smallest Re | bands of 10 largest abs | GCRO its (status, true rel) | wall Arnoldi s |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(cells, key=lambda r: (r.get("variant", "base"), r["N"], r["cfl"], r["weights"], r["arm"])):
            rv = r["ritz_vectors"]
            bc = lambda lst: ", ".join("%s:%d" % (LAB[b], n) for b, n in zip(*np.unique([x["band"] for x in lst], return_counts=True)))  # noqa
            cv = r.get("conv_60_vs_m", {})
            if "ritz60" in r:                      # matching-free check recomputed from the stored Ritz values
                lm = np.array([complex(a, b) for a, b in r["ritz"]])
                lc = np.array([complex(a, b) for a, b in r["ritz60"]])
                ii = list(np.argsort(lm.real)[:10]) + list(np.argsort(-np.abs(lm))[:10])
                mv = max(float(np.min(np.abs(lc - lm[i])) / abs(lm[i])) for i in ii)
                cv = {"max_move": mv, "pass_1pct": mv < 0.01}
            if "ritz100" in r:
                lm = np.array([complex(a, b) for a, b in r["ritz"]])
                lc = np.array([complex(a, b) for a, b in r["ritz100"]])
                ii = list(np.argsort(lm.real)[:10]) + list(np.argsort(-np.abs(lm))[:10])
                mv = max(float(np.min(np.abs(lc - lm[i])) / abs(lm[i])) for i in ii)
                cv = {"max_move": mv, "pass_1pct": mv < 0.01, "ref": 100}
            md.append("| %s%s | %d | %g | %s | %d | %.3g | %.3g | %.3g | %d | %s | %s | %s | %d (%s, %.1e) | %.0f |" % (
                r.get("variant", "base"), "" if r["weights"] == "pe_pfloor" else " [" + r["weights"] + "]", r["N"], r["cfl"],
                r["arm"], r["k"], r["stats"]["minRe"], r["stats"]["maxabs"], r["stats"]["minabs"], r["stats"]["nReNeg"],
                ("%.3f%s" % (cv["max_move"], "" if cv["pass_1pct"] else " FAIL")) if cv else "–",
                bc(rv["smallest_Re"]), bc(rv["largest_abs"]), r["gcro"]["its"], r["gcro"]["status"], r["gcro"]["true_rel"],
                r["wall_arnoldi_s"]))
        md.append("")
        plot_run(cells)
    open(os.path.join(RES, "tables_A1.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")


def plot_run(cells):
    for N in sorted(set(r["N"] for r in cells)):
        sub = [r for r in cells if r["N"] == N and r.get("variant", "base") == "base" and r["weights"] == "pe_pfloor" and r["m"] in (60, 100)]
        cfls = sorted(set(r["cfl"] for r in sub))
        if not cfls:
            continue
        fig, axs = plt.subplots(1, len(cfls), figsize=(4 * len(cfls), 3.8), squeeze=False)
        for j, c in enumerate(cfls):
            ax = axs[0, j]
            for r in [x for x in sub if x["cfl"] == c]:
                z = np.array([complex(a, b) for a, b in r["ritz"]])
                ax.scatter(z.real, z.imag, s=12, c=COL[r["arm"]], label=MLAB[r["arm"]], alpha=0.75, linewidths=0)
            ax.axvline(0, color="0.5", lw=0.8)
            ax.set_title(r"$\mathrm{CFL}=%g$" % c)
            ax.set_xlabel(r"$\mathrm{Re}\,\lambda$")
        axs[0, 0].set_ylabel(r"$\mathrm{Im}\,\lambda$")
        axs[0, 0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(PL, "ritz_N%d.png" % N), dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
