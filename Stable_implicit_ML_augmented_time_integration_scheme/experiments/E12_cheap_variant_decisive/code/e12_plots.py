"""E12 field plots (laptop, numpy + matplotlib, no jax).  z mid-plane slices of rho, p, T at T_end from results/slices.
    python e12_plots.py [results_dir] [plots_dir]
Per case two PNGs, no text on the canvas (row/column order is given in the report caption):
  <case>_fields.png : rows = methods (order in <case>_rows.txt), columns = rho, p, T.
  <case>_diff.png   : rows = methods except the reference, columns = method - reference for rho, p, T
                      (cmap seismic, symmetric limits per column).
imshow interpolation='gaussian', equal aspect, origin lower.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
E12 = os.path.dirname(HERE)
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(E12, "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(E12, "report", "plots")
sys.path.insert(0, HERE)
import e12_gpu as X  # noqa: E402

F = ("rho", "p", "T")


def ld(name):
    p = os.path.join(RES, "slices", name.replace("|", "__") + ".npz")
    return np.load(p) if os.path.exists(p) else None


def main():
    os.makedirs(OUT, exist_ok=True)
    for case, cs in X.PLAN.items():
        ref = ld("REF|%s" % case)
        if ref is None:
            continue
        rows = [("reference RK3 h/4", ref), ("RK3 at h_RK3", ld("RK3|%s" % case))]
        rows += [("split, intervals of %d h" % M, ld("SPLc|%s|x%s" % (case, X.mt(M)))) for M in cs["Ms"]]
        rows.append(("split at own max step", ld("SPLF|%s" % case)))
        for arm in cs["arms"]:
            rows += [("new scheme %d x, arm %s" % (M, arm), ld("NEW|%s|x%s|%s" % (case, X.mt(M), arm))) for M in cs["Ms"]]
        rows = [(n, d) for n, d in rows if d is not None]
        with open(os.path.join(OUT, "%s_rows.txt" % case), "w") as fh:
            fh.write("\n".join(n for n, _ in rows) + "\n")
        for kind in ("fields", "diff"):
            rr = rows if kind == "fields" else rows[1:]
            if not rr:
                continue
            fig, ax = plt.subplots(len(rr), 3, figsize=(9, 3 * len(rr)), squeeze=False)
            for ci, f in enumerate(F):
                if kind == "fields":
                    vals = [d[f] for _, d in rr]
                    lo, hi = min(v.min() for v in vals), max(v.max() for v in vals)
                else:
                    vals = [d[f] - ref[f] for _, d in rr]
                    m = max(float(np.abs(v).max()) for v in vals) or 1.0
                    lo, hi = -m, m
                for ri, v in enumerate(vals):
                    im = ax[ri, ci].imshow(v.T, origin="lower", interpolation="gaussian", cmap="seismic", vmin=lo,
                                           vmax=hi, aspect="equal")
                    ax[ri, ci].set_xticks([])
                    ax[ri, ci].set_yticks([])
                fig.colorbar(im, ax=ax[:, ci].tolist(), shrink=0.6)
            fig.savefig(os.path.join(OUT, "%s_%s.png" % (case, kind)), dpi=110)
            plt.close(fig)
        print(case, len(rows))


if __name__ == "__main__":
    main()
