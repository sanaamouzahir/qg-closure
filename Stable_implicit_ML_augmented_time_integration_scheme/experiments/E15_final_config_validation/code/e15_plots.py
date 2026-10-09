"""E15 plots (numpy + matplotlib, no jax).  PNG only, no text on the canvas (captions are in the report).
    python e15_plots.py [e15_results_dir] [e12_results_dir] [plots_dir] [curves_json]
Per case:
  <case>_fields.png : z mid-plane slices of rho, p, T at T_end; rows = methods (order in <case>_rows.txt), cols = rho, p, T
  <case>_diff.png   : rows = methods except the reference, cols = method - reference (cmap seismic, symmetric limits)
  <case>_err_vs_dt.png    : log-log error at T_end vs Dt / h_RK3 (markers per method, order in <case>_curves.txt)
  <case>_err_vs_fcount.png, <case>_err_vs_wall.png : log-log error at T_end vs cost (same markers)
imshow interpolation='gaussian', cmap 'seismic', equal aspect, origin lower.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
E15 = os.path.dirname(HERE)
EXP = os.path.dirname(E15)
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(E15, "results")
E12R = sys.argv[2] if len(sys.argv) > 2 else os.path.join(EXP, "E12_cheap_variant_decisive", "results")
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(E15, "report", "plots")
CJ = sys.argv[4] if len(sys.argv) > 4 else os.path.join(E15, "report", "E15_curves.json")
sys.path.insert(0, HERE)
import e15_gpu as X  # noqa: E402

F = ("rho", "p", "T")
MARK = {"RK3": ("*", "k"), "split τ_CG 1e-6": ("o", "tab:blue"), "split τ_CG 1e-10": ("s", "tab:orange"),
        "new (E15 final config)": ("^", "tab:red"), "new (E15 diagnostic arm, item 2 off)": ("D", "tab:purple"), "new (E12 flow config, ruled stop)": ("v", "tab:green")}


def ld(base, name):
    p = os.path.join(base, "slices", name.replace("|", "__") + ".npz")
    return np.load(p) if os.path.exists(p) else None


def fields(case, cs):
    ref = ld(E12R, "REF|%s" % case)
    if ref is None:
        return
    rows = [("reference RK3 h/4 (E12)", ref), ("RK3 at h_RK3", ld(RES, "RK3|%s" % case) or ld(E12R, "RK3|%s" % case))]
    try:
        p = json.load(open(os.path.join(RES, "plan_%s.json" % case)))
    except Exception:
        p = {"Ms_new": cs["ladder"]}
    for M in p.get("Ms_new", []):
        rows.append(("E15 final config %d x" % M, ld(RES, "NEW|%s|x%s|%s" % (case, X.mt(M), cs["arm"]))))
        rows.append(("E12 arm %s %d x" % (cs["arm"], M), ld(E12R, "NEW|%s|x%s|%s" % (case, X.mt(M), cs["arm"]))))
    for tt in ("t10",):
        if tt in cs["splitfree"]:
            rows.append(("split own max tau_CG 1e-10", ld(RES, "SPLFc|%s|%s" % (case, tt))))
    rows = [(n, d) for n, d in rows if d is not None]
    with open(os.path.join(OUT, "%s_rows.txt" % case), "w", encoding="utf-8") as fh:
        fh.write("\n".join(n for n, _ in rows) + "\n")
    for kind in ("fields", "diff"):
        rr = rows if kind == "fields" else rows[1:]
        if not rr:
            continue
        fig, ax = plt.subplots(len(rr), 3, figsize=(9, 3 * len(rr)), squeeze=False)
        for ci, f in enumerate(F):
            if kind == "fields":
                vals = [d[f] for _, d in rr]
                lo, hi = min(float(v.min()) for v in vals), max(float(v.max()) for v in vals)
            else:
                vals = [d[f] - ref[f] for _, d in rr]
                m = max(float(np.abs(v).max()) for v in vals) or 1.0
                lo, hi = -m, m
            im = None
            for ri, v in enumerate(vals):
                im = ax[ri, ci].imshow(v.T, origin="lower", interpolation="gaussian", cmap="seismic", vmin=lo, vmax=hi,
                                       aspect="equal")
                ax[ri, ci].set_xticks([])
                ax[ri, ci].set_yticks([])
            fig.colorbar(im, ax=ax[:, ci].tolist(), shrink=0.6)
        fig.savefig(os.path.join(OUT, "%s_%s.png" % (case, kind)), dpi=110)
        plt.close(fig)


def curves(case, d):
    cv = d.get("curves") or {}
    if not cv:
        return
    order = []
    for kind, xi in (("err_vs_dt", None), ("err_vs_fcount", 0), ("err_vs_wall", 1)):
        fig, ax = plt.subplots(figsize=(5, 4))
        for m, pts in cv.items():
            mk, col = MARK.get(m, ("x", "gray"))
            if xi is None:
                xy = [(1.0 if q[3] == "1 (h_RK3)" else q[3], q[2]) for q in pts if isinstance(q[3], (int, float))
                      or q[3] == "1 (h_RK3)"]
            else:
                xy = [(q[xi], q[2]) for q in pts]
            xy = sorted((x, y) for x, y in xy if x and y and x > 0 and y > 0)
            if not xy:
                continue
            ax.loglog([x for x, _ in xy], [y for _, y in xy], marker=mk, color=col, linestyle="-" if len(xy) > 1 else "")
            if kind == "err_vs_dt":
                order.append("%s: marker %s, colour %s" % (m, mk, col))
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "%s_%s.png" % (case, kind)), dpi=110)
        plt.close(fig)
    with open(os.path.join(OUT, "%s_curves.txt" % case), "w", encoding="utf-8") as fh:
        fh.write("\n".join(order) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    cj = json.load(open(CJ)) if os.path.exists(CJ) else {}
    for case, cs in X.PLAN.items():
        try:
            if cs["arm"]:
                fields(case, cs)
        except Exception as ex:
            print("fields", case, "failed:", ex)
        try:
            curves(case, cj.get(case, {}))
        except Exception as ex:
            print("curves", case, "failed:", ex)
        print(case, "done")


if __name__ == "__main__":
    main()
