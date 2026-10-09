"""E17 plots (no jax): run after e17_tables.py (reads results/curves.json, results/xref_slice.npz, RK3 entry).
    python e17_plots.py [e17_results_dir] [plot_dir]
PNG only.  Field canvases: imshow, interpolation='gaussian', cmap='seismic', symmetric limits, raw units, equal aspect,
nothing written on the canvas (captions live in the report).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
E17 = os.path.dirname(HERE)
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(E17, "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(E17, "report", "plots")
SMOKE = os.path.basename(os.path.normpath(RES)).startswith("smoke")
CASE = "TGVL_64" if SMOKE else "TGVL_128"


def main():
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(RES, "xref_slice.npz")
    if os.path.exists(p):
        z = np.load(p)
        fig, axs = plt.subplots(1, 5, figsize=(22, 4.4))
        for i, ax in enumerate(axs):
            d = z["d_%d" % i].T
            v = float(np.max(np.abs(d))) or 1.0
            im = ax.imshow(d, origin="lower", cmap="seismic", vmin=-v, vmax=v, interpolation="gaussian", aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "xref_diff_slice_zmid.png"), dpi=130)
        plt.close(fig)
    cp = os.path.join(RES, "curves.json")
    if not os.path.exists(cp):
        return
    cv = json.load(open(cp))
    rk = {}
    try:
        rk = json.load(open(os.path.join(RES, "entries", "RK3c__%s.json" % CASE)))["row"]
    except Exception:
        pass
    plan = {}
    try:
        plan = json.load(open(os.path.join(RES, "plan_%s.json" % CASE)))
    except Exception:
        pass
    K = plan.get("K")
    rkK = next((r for r in rk.get("rows", []) if r["c"] == K), {})
    sty = {"a": ("o-", "adopted (E1)"), "cb": ("s-", "current best (1e-6)"), "split": ("^-", "split τ 1e-10")}
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for k, (m, lab) in sty.items():
        pts = sorted((q[0], q[3]) for q in cv.get(k, []) if not isinstance(q[0], str) and q[3])
        if pts:
            ax.loglog([x for x, _ in pts], [y for _, y in pts], m, label=lab)
    if rkK.get("err"):
        ax.loglog([1], [rkK["err"]], "k*", ms=12, label="RK3 at h_RK3")
    ax.set_xlabel("Δt / h_RK3")
    ax.set_ylabel("error at T_M (scheme norm)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "error_vs_dt.png"), dpi=130)
    plt.close(fig)
    for ci, nm, rkc in ((1, "fcount", rkK.get("f_calls_cum")), (2, "wall", rkK.get("wall_cum_s"))):
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        for k, (m, lab) in sty.items():
            pts = sorted((q[ci], q[3]) for q in cv.get(k, []) if q[3] and q[ci])
            if pts:
                ax.loglog([x for x, _ in pts], [y for _, y in pts], m, label=lab)
        if rkK.get("err") and rkc:
            ax.loglog([rkc], [rkK["err"]], "k*", ms=12, label="RK3 at h_RK3")
        ax.set_xlabel("f-count (scaled to the window)" if ci == 1 else "wall s (scaled to the window)")
        ax.set_ylabel("error (scheme norm)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "cost_error_%s.png" % nm), dpi=130)
        plt.close(fig)
    print("plots in", OUT)


if __name__ == "__main__":
    main()
