"""plots_cam.py -- the cost-against-accuracy plot per case for every method (cam.py plots).  jax-free; captions in md;
titles in words + LaTeX; this campaign's folder IS the comparison of the methods, so all of them share a canvas."""
import math
import os


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


STYLE = {"production": ("k", "o", "three-step scheme (production)"),
         "best": ("C3", "s", "three-step scheme, ML-augmented (best arm)"),
         "rk3": ("C0", "^", "RK3"), "ark3": ("C2", "D", "ARK3"),
         "oracle_start": ("C4", "v", "three-step scheme, exact start history"),
         "converged": ("C5", "x", "three-step scheme, converged solves")}


def make_all(out, R, METHODS, FOLDER, CASE_WORDS, SPLIT, ladder, say):
    plt = _plt()
    name = "cost_against_accuracy_all_methods"
    png = os.path.join(out, "png", name)
    os.makedirs(png, exist_ok=True)
    cases = [c for c in SPLIT if any(k[0] == c for k in R)]
    if not cases:
        say("ZERO-PNG FAILURE: no rows")
        return 0
    nc = min(3, len(cases))
    nr = int(math.ceil(len(cases) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.8 * nc, 4.0 * nr), squeeze=False)
    for i, c in enumerate(cases):
        ax = axes[i // nc, i % nc]
        for m in METHODS:
            lad = ladder(R, c, m)
            if lad:
                col, mk, lab = STYLE[m]
                ax.loglog([x[1] for x in lad], [1e3 * x[2] for x in lad], mk + "-", color=col, label=lab, ms=4)
        ax.set_title(CASE_WORDS.get(c, c), fontsize=9)
        ax.set_xlabel(r"error at $T$")
        ax.set_ylabel(r"wall per $h_{\rm RK3}$ (ms)")
        ax.legend(fontsize=6)
    for j in range(len(cases), nr * nc):
        axes[j // nc, j % nc].axis("off")
    fig.suptitle("Cost against accuracy on the six cases: three-step scheme, ML-augmented scheme, RK3, ARK3")
    p = os.path.join(png, "cost_vs_error_per_case.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    md = os.path.join(out, "md", "captions", name + ".md")
    os.makedirs(os.path.dirname(md), exist_ok=True)
    open(md, "w", encoding="utf-8", newline="\n").write(
        "# Captions: %s\n\n**cost_vs_error_per_case.png** -- one point per stable run (no halving), the ladder of step "
        "sizes of each method; down-left is better. Wall = median of the timed repeats on one L40S node.\n" % name)
    say("saved %s" % p)
    return 1
