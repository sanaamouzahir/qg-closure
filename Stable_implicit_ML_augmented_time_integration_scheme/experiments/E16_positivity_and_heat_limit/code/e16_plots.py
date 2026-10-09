"""E16 plots (matplotlib, no jax).  Usage: python e16_plots.py RESULTS_DIR OUT_DIR
PNG only.  No text annotations on the canvases (captions live in the report); imshow always interpolation='gaussian'."""
import json
import math
import os
import statistics as stt
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

H_B = 2.802058165838502e-06


def load(res, eid):
    try:
        return json.load(open(os.path.join(res, "entries", eid.replace("|", "__") + ".json"), encoding="utf-8"))["row"]
    except Exception:
        return None


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name), dpi=130, bbox_inches="tight")
    plt.close(fig)


def case_a(res, out):
    arms = ("i", "ii", "iii")
    Ms = (200, 500, 1000, 3000)
    rows = {(a, M): load(res, "NEW|HOT_64|x%d|%s" % (M, a)) for a in arms for M in Ms}
    for key, ylab, fname, logy in (("err", "error (scheme norm) vs RK3", "A_error_per_step.png", True),
                                   ("inner", "inner iterations in the step (sum over passes)", "A_inner_per_step.png",
                                    False),
                                   ("minp0", "min p at u0", "A_min_p_u0_per_step.png", False)):
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
        for ax, a in zip(axs, arms):
            for M in Ms:
                r = rows[(a, M)]
                if not r or "steps" not in r:
                    continue
                xs, ys = [], []
                for s in r["steps"]:
                    if key == "err":
                        v = s.get("err")
                    elif key == "inner":
                        v = sum(x for x in (s.get("inner_its_per_pass") or []) if x is not None)
                    else:
                        v = ((s.get("e16") or {}).get("pos_u0") or {}).get("min_p")
                    if v is not None and math.isfinite(v):
                        xs.append(s["j"] - 1)
                        ys.append(v)
                if xs:
                    ax.plot(xs, ys, marker="o", ms=3, label="%d Δt_cond" % M)
            ax.set_xlabel("step")
            if logy and key == "err":
                ax.set_yscale("log")
            if key == "minp0":
                ax.set_yscale("symlog", linthresh=1e-6)
            ax.legend(fontsize=8)
        axs[0].set_ylabel(ylab)
        save(fig, out, fname)
    for (a, M), r in rows.items():
        if not r or r.get("status") != "failed_step":
            continue
        tag = "NEW__HOT_64__x%d__%s" % (M, a)
        for suf in ("lastgood", "failed_iterate"):
            p = os.path.join(res, "slices", "%s__%s.npz" % (tag, suf))
            if not os.path.exists(p):
                continue
            z = np.load(p)
            fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
            for ax, nm in zip(axs, ("p", "T")):
                a_ = np.asarray(z[nm], dtype=float)
                fin = np.isfinite(a_)
                v = np.nanmax(np.abs(a_[fin])) if fin.any() else 1.0
                im = ax.imshow(a_.T, origin="lower", cmap="seismic", vmin=-v, vmax=v, interpolation="gaussian",
                               aspect="equal")
                fig.colorbar(im, ax=ax, fraction=0.046)
            save(fig, out, "A_slice_%s_%s.png" % (tag, suf))


def case_b(res, out):
    arn = load(res, "ARN|H1_128")
    zN = {int(k): v["M_abs_lambda"] for k, v in (arn or {}).get("scaled_by_M", {}).items()}
    pts = []
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for M in (1000, 1250, 1500, 1750, 2000):
        r = load(res, "NEW|H1_128|x%d|i" % M)
        if not r or "steps" not in r or not r["steps"]:
            continue
        xs = [s["j"] - 1 for s in r["steps"] if s.get("err") is not None]
        ys = [s["err"] for s in r["steps"] if s.get("err") is not None]
        if xs:
            ax.plot(xs, ys, marker="o", ms=3, label="%d Δt_RK3" % M)
        pmax = [max(s.get("inner_its_per_pass") or [0]) for s in r["steps"]]
        pmed = [stt.median(s.get("inner_its_per_pass") or [0]) for s in r["steps"]]
        pts.append((M, zN.get(M), stt.median(pmax), stt.median(pmed), max(pmax)))
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("error (scheme norm) vs RK3")
    ax.legend(fontsize=8)
    save(fig, out, "B_error_per_step.png")
    if pts:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        x = [p[1] if p[1] is not None else p[0] for p in pts]
        ax.plot(x, [p[2] for p in pts], marker="o", label="median of per-step max")
        ax.plot(x, [p[3] for p in pts], marker="s", label="median of per-step median")
        ax.plot(x, [p[4] for p in pts], marker="^", label="max")
        ax.set_xlabel("Δt·|λ_N|" if all(p[1] is not None for p in pts) else "M")
        ax.set_ylabel("inner iterations per pass")
        ax.legend(fontsize=8)
        save(fig, out, "B_inner_vs_dt_lambdaN.png")


def main():
    res, out = sys.argv[1], sys.argv[2]
    case_a(res, out)
    case_b(res, out)
    print("plots written to %s" % out)


if __name__ == "__main__":
    main()
