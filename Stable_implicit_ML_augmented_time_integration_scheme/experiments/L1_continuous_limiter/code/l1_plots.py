"""L1 figure: true residual history ||G_k||/||G^0|| per pass, every arm, the three replays (math-only labels)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
REP = [("B12", r"$64^3,\ \Delta t=\Delta t_{\rm RK3}$"), ("x20", r"$128^3,\ \Delta t=20\,\Delta t_{\rm RK3}$"),
       ("x10", r"$128^3,\ \Delta t=10\,\Delta t_{\rm RK3}$")]
ARMS = [("base", r"$\theta\in\{0,1\}$", "k", "o"), ("frozen", r"$\theta\in\{0,1\},\ \mathrm{frozen}$", "0.5", "s"),
        ("c2_005", r"$C^2,\ \delta=0.05$", "tab:blue", "v"), ("c2_01", r"$C^2,\ \delta=0.1$", "tab:green", "^"),
        ("c2_02", r"$C^2,\ \delta=0.2$", "tab:red", "D"), ("c1_01", r"$C^1,\ \delta=0.1$", "tab:purple", "x")]
fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, (rp, title) in zip(axs, REP):
    for a, lab, col, mk in ARMS:
        p = os.path.join(RES, "runs", "rep_%s_%s" % (rp, a), "result.json")
        if not os.path.exists(p):
            continue
        s = json.load(open(p))["step"]
        g = [x / s["G0"] for x in s["G_norms_true"]]
        ax.semilogy(range(len(g)), g, marker=mk, color=col, label=lab, ls="--" if a == "frozen" else "-",
                    zorder=5 if a == "base" else 2, ms=8 if a == "base" else 6, mfc="none" if a == "base" else col)
    ax.axhline(1e-3, color="0.7", lw=0.8, ls="--")
    ax.set_title(title)
    ax.set_xlabel(r"$k$")
    ax.set_xticks(range(0, 5))
axs[0].set_ylabel(r"$\|G_k\|/\|G^0\|$")
axs[-1].legend(fontsize=8, loc="lower left")
fig.tight_layout()
out = os.path.join(RES, "fig_residual_history.png")
fig.savefig(out, dpi=140)
print(out)
