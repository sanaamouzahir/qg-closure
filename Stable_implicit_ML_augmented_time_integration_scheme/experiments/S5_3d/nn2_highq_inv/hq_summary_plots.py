"""hq_summary_plots.py -- summary PNGs from per_record.csv (laptop): target size vs clean q (per case x kind, coloured by
pass index k), |e_(k+1)| / |d_k| vs clean q with the monotone-Picard prediction q/(1-q) and the alternating one q/(1+q),
and the net's residual vs the target size.  No text on canvases beyond axes; captions live in the report.
  python hq_summary_plots.py <per_record.csv> <png dir>"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

KCOL = {2: "#c6dbef", 3: "#9ecae1", 4: "#6baed6", 5: "#4292c6", 6: "#2171b5", 7: "#08519c", 8: "#08306b"}


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def main(p, od):
    os.makedirs(od, exist_ok=True)
    R = list(csv.DictReader(open(p)))
    cases, kinds = ("TGVL_64", "KHr_64"), ("piece", "att")
    for name, ykey, logy in (("target_ms_vs_q", "ms_t", True), ("A_vs_q", "A_scalar", True),
                             ("net_residual_ms_vs_q", "ms_r", True)):
        fig, ax = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True)
        for i, c in enumerate(cases):
            for j, kd in enumerate(kinds):
                a = ax[i, j]
                rs = [r for r in R if r["case"] == c and r["v2kind"] == kd]
                for k in sorted(KCOL):
                    s = [r for r in rs if (int(r["k"]) == k or (k == 8 and int(r["k"]) >= 8))]
                    a.scatter([fnum(r["q_clean"]) for r in s], [fnum(r[ykey]) for r in s], s=10, color=KCOL[k],
                              edgecolors="none", label="k = %d%s" % (k, "+" if k == 8 else ""))
                if ykey == "A_scalar":
                    q = np.linspace(0.4, 0.995, 200)
                    a.plot(q, q / (1 - q), color="#555555", lw=1.5, ls="--", label="q/(1-q)")
                    a.plot(q, q / (1 + q), color="#555555", lw=1.5, ls=":", label="q/(1+q)")
                    a.set_ylim(1e-2, 1e2)
                if logy:
                    a.set_yscale("log")
                a.set_title("%s, %s" % ("Taylor-Green" if c.startswith("TGV") else "Kelvin-Helmholtz",
                                        "half-step pieces" if kd == "piece" else "full steps"), fontsize=10)
                a.grid(True, color="#e5e5e5", lw=0.6)
                if i == 1:
                    a.set_xlabel("clean q")
                if j == 0:
                    a.set_ylabel({"ms_t": "mean square of the q-free target",
                                  "A_scalar": "|e(k+1)| / |d(k)| (scheme norm)",
                                  "ms_r": "mean square net residual (q-free)"}[ykey])
        ax[0, 1].legend(fontsize=8, loc="best", frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(od, name + ".png"), dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
