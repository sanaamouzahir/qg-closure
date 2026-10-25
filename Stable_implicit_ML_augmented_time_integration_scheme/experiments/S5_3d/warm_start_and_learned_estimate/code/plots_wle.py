"""plots_wle.py -- PNGs of the warm-start / learned-estimate campaign (wle.py plots).  jax-free, matplotlib Agg.
Rules: plain-English titles with LaTeX, no code names, captions in OUT/md/captions/<folder>.md; per-arm folders show that
arm against the production scheme and RK3 only; a folder that should hold plots and holds none = failure."""
import json
import math
import os

import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


class Folder:
    def __init__(self, out, name, say):
        self.png = os.path.join(out, "png", name)
        self.md = os.path.join(out, "md", "captions", name + ".md")
        os.makedirs(self.png, exist_ok=True)
        os.makedirs(os.path.dirname(self.md), exist_ok=True)
        self.items, self.say, self.name = [], say, name

    def save(self, fig, stem, caption):
        p = os.path.join(self.png, stem + ".png")
        fig.savefig(p, dpi=130, bbox_inches="tight")
        _plt().close(fig)
        self.items.append((stem, caption))
        self.say("saved %s" % p)

    def close(self):
        open(self.md, "w", encoding="utf-8", newline="\n").write(
            "\n".join(["# Captions: %s" % self.name, ""] + ["**%s.png** -- %s\n" % s for s in self.items]) + "\n")
        return len(self.items)


def cost_vs_error(F, R, arm, ARMS, ARM_WORDS, CASE_WORDS, SPLIT):
    plt = _plt()
    cases = [c for c in SPLIT if any(k[0] == c for k in R["cells"])]
    if not cases:
        return
    n = len(cases)
    nc = min(3, n)
    nr = int(math.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.8 * nr), squeeze=False)
    show = ["base"] if arm == "base" else ["base", arm]
    for i, c in enumerate(cases):
        ax = axes[i // nc, i % nc]
        rk = R["rk3"].get(c) or {}
        for k, col, mk in [x for x in (("base", "k", "o"), (arm, "C3", "s")) if x[0] in show][:len(show)]:
            rows = sorted([r for (cc, M, kk), r in R["cells"].items() if cc == c and kk == k and r.get("err_T")
                           and r.get("wall_per_h_unit_s") and rk.get("wall_per_h_unit_s")], key=lambda r: float(r["M"]))
            if rows:
                x = [r["err_T"] for r in rows]
                y = [r["wall_per_h_unit_s"] / rk["wall_per_h_unit_s"] for r in rows]
                ax.loglog(x, y, mk + "-", color=col, label=ARM_WORDS[k])
                for r, xx, yy in zip(rows, x, y):
                    ax.annotate("$M=%s$" % r["M"], (xx, yy), fontsize=6, xytext=(3, 3), textcoords="offset points")
        if rk.get("err_T") and isinstance(rk["err_T"], (int, float)):
            ax.loglog([rk["err_T"]], [1.0], "^", color="C0", label=r"RK3 at $h_{\rm RK3}$")
        ax.axhline(1.0, color="0.6", lw=0.7, ls=":")
        ax.set_title("%s (%s)" % (CASE_WORDS.get(c, c), SPLIT[c]), fontsize=9)
        ax.set_xlabel(r"error at $T$")
        ax.set_ylabel(r"wall per $h_{\rm RK3}$ / RK3")
        ax.legend(fontsize=6)
    for j in range(n, nr * nc):
        axes[j // nc, j % nc].axis("off")
    fig.suptitle("%s: cost against accuracy, per case" % ARM_WORDS[arm][0].upper() + ARM_WORDS[arm][1:]
                 if arm != "base" else "Three-step scheme (production): cost against accuracy, per case")
    F.save(fig, "cost_vs_error_per_case", "Wall per h_RK3 divided by RK3's wall per h_RK3 on the same node, against the "
           "error at T (scheme norm, RK3 h/4 reference); one point per rung M. Below the dotted line = cheaper than RK3.")


def actions_bars(F, R, arm, ARM_WORDS, CASE_WORDS, SPLIT):
    plt = _plt()
    keys = sorted({(c, M) for (c, M, k) in R["cells"] if k == arm}, key=lambda k: (list(SPLIT).index(k[0]), k[1]))
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(keys)), 3.8))
    w = 0.38
    for i, (k, col) in enumerate((("base", "0.4"), (arm, "C3"))):
        v = [(R["cells"].get((c, M, k)) or {}).get("actions_per_step") or 0 for c, M in keys]
        ax.bar(np.arange(len(keys)) + (i - 0.5) * w, v, w, color=col, label=ARM_WORDS[k])
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(["%s\n$M=%s$" % (CASE_WORDS.get(c, c), M) for c, M in keys], fontsize=6, rotation=30, ha="right")
    ax.set_ylabel(r"$E^{-1}$ actions per step")
    ax.legend(fontsize=7)
    ax.set_title("%s: implicit actions per step vs the production scheme" % (ARM_WORDS[arm][0].upper() + ARM_WORDS[arm][1:]))
    F.save(fig, "actions_per_step_vs_production", "Converged E^-1 actions (predictor + Picard passes + estimate) per "
           "three-step step, per (case, M).")


def estimate_apriori(F, out, NET, CASE_WORDS):
    plt = _plt()
    p = os.path.join(out, "json", NET, "a_priori.json")
    if not os.path.exists(p):
        return
    rows = json.load(open(p))["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for role, col in (("train", "C0"), ("val", "C1"), ("test", "C2")):
        rr = [r for r in rows if r["split"] == role]
        if not rr:
            continue
        axes[0].plot([r["y"] for r in rr], [r["y_net"] for r in rr], "o", ms=3, color=col, alpha=0.6,
                     label={"train": "training cases", "val": "validation case", "test": "test cases"}[role])
        axes[1].hist([r["log10_est_over_exact"] for r in rr], bins=40, histtype="step", color=col, density=True)
    lim = [min(r["y"] for r in rows) - 0.1, max(0.1, max(r["y"] for r in rows) + 0.1)]
    axes[0].plot(lim, lim, "k:", lw=0.8)
    axes[0].set_xlabel(r"exact $\log_{10}(e_{\rm sharp}/e_{\rm bound})$")
    axes[0].set_ylabel("network output")
    axes[0].legend(fontsize=7)
    axes[1].axvline(-math.log10(2), color="k", ls="--", lw=0.8)
    axes[1].set_xlabel(r"$\log_{10}(e_{\rm est}/e_{\rm sharp})$, $e_{\rm est}=e_{\rm bound}10^{\min(0,\hat y)}$")
    axes[1].set_ylabel("density")
    fig.suptitle("Learned error estimate (replaces one implicit action per step): a-priori accuracy")
    F.save(fig, "estimate_vs_exact", "Left: network output vs the exact log ratio of the sharp estimate to the bound, per "
           "accepted step. Right: distribution of the run-time estimate over the exact one; left of the dashed line = "
           "an under-estimate by more than 2x (it loosens the stop test).")


def make_all(out, R, ARMS, ARM_FOLDER, ARM_WORDS, CASE_WORDS, SPLIT, NET, say):
    total, empty = 0, []
    for k in ARMS:
        if not any(kk == k for (_, _, kk) in R["cells"]):
            continue
        F = Folder(out, ARM_FOLDER[k], say)
        cost_vs_error(F, R, k, ARMS, ARM_WORDS, CASE_WORDS, SPLIT)
        if k != "base":
            actions_bars(F, R, k, ARM_WORDS, CASE_WORDS, SPLIT)
        n = F.close()
        total += n
        if n == 0:
            empty.append(ARM_FOLDER[k])
    if os.path.exists(os.path.join(out, "json", NET, "a_priori.json")):
        F = Folder(out, "learned_estimate_a_priori", say)
        estimate_apriori(F, out, NET, CASE_WORDS)
        n = F.close()
        total += n
        if n == 0:
            empty.append("learned_estimate_a_priori")
    if empty:
        say("ZERO-PNG FAILURE in %s" % ", ".join(empty))
        return 0
    say("plots: %d PNGs under %s" % (total, os.path.join(out, "png")))
    return total
