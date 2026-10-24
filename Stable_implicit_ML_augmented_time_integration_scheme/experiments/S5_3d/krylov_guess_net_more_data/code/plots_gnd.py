"""plots_gnd.py -- the PNGs of the Krylov initial-guess retraining (gnd.py plots).  jax-free; matplotlib Agg.

Binding plot rules: plain-English titles with the formula in LaTeX (mathtext), no code names on any canvas (cases and arms
in words), imshow interpolation='gaussian', 'seismic' with symmetric limits for signed fields, aspect preserved; captions go
to OUT/md/captions/<png folder>.md, never on the canvas.  Folders: OUT/png/<arm>/ (that arm only, vs no guess / the
Picard-increment comparator) and OUT/png/learning_curve_across_training_set_sizes/ (the arms against each other: that IS
the experiment).  A folder that should hold plots and ends with none is a failure (make_all returns 0)."""
import json
import math
import os

import numpy as np

CASE_WORDS = {"KHr_64": "Kelvin–Helmholtz", "TGVL_64": "Taylor–Green (test)", "TGV16": "Taylor–Green 16^3"}
SET_WORDS = {"train": "training", "val": "validation", "test": "test"}
SET_COLOUR = {"train": "C0", "val": "C1", "test": "C2"}
FIELDS = ((4, "E", "total energy"), (1, r"\rho u", "x-momentum"))
LOSS_TEX = r"$\frac{1}{n}\sum(\hat{y}-y)^2,\ y=(u^*-u_k-\delta u_k)/s$"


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
        L = ["# Captions: %s" % self.name, ""] + ["**%s.png** -- %s" % (s, c) + "\n" for s, c in self.items]
        open(self.md, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
        self.say("saved %s" % self.md)
        return len(self.items)


def _load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def cell_words(case, M):
    return "%s, $M=%s$" % (CASE_WORDS.get(case, case), M)


def loss_curve(F, t, words):
    plt = _plt()
    h = np.array(t["history"], dtype=float)
    if h.size == 0:
        return
    spe = int(math.ceil(t["n_train"] / float(t["batch"])))
    x = (h[:, 0] + 1) * spe
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.semilogy(x, h[:, 1], label="training loss")
    ax.semilogy(x, h[:, 2], label="validation loss (Kelvin–Helmholtz, held-out rung)")
    be = t["fit"].get("best_epoch")
    if be is not None and be >= 0:
        ax.axvline((be + 1) * spe, color="k", lw=0.8, ls=":", label="best validation")
    ax.set_xlabel("optimizer steps")
    ax.set_ylabel(LOSS_TEX)
    ax.set_title("Krylov initial-guess network trained on %s (%d samples):\ntraining and validation loss" % (
        words, t["n_train"]))
    ax.legend(fontsize=8)
    F.save(fig, "loss_vs_optimizer_step", "Training and validation mean-squared error of the network output against "
           "the target y = (u* - u_k - dup_k)/s (s = max|dup_k| per field) vs optimizer steps; budget %d steps, "
           "plateau %s." % (t["steps_budget"], "reached" if t["plateau_reached"] else "NOT reached"))


def recovered_strip(F, rows, words, n):
    plt = _plt()
    groups = []
    for role in ("train", "val", "test"):
        by = {}
        for r in rows.get(role, []):
            by.setdefault((r["case"], r["M"]), []).append(r["target_recovered"])
        for (c, M) in sorted(by, key=lambda k: (k[0], float(k[1]))):
            groups.append((role, c, M, by[(c, M)]))
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(max(6.4, 0.8 * len(groups)), 4.2))
    for i, (role, c, M, v) in enumerate(groups):
        ax.plot(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, "o", ms=3, color=SET_COLOUR[role], alpha=0.6)
        ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color="k", lw=1.5)
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(["%s\n%s" % (SET_WORDS[g[0]], cell_words(g[1], g[2])) for g in groups], fontsize=7, rotation=30,
                       ha="right")
    ax.set_ylabel(r"target recovered $1-\|y-\hat{y}\|/\|y\|$")
    ax.set_title("Krylov initial-guess network trained on %s (%d samples):\nshare of the target recovered, per case and "
                 "rung" % (words, n))
    F.save(fig, "target_recovered_per_case_and_rung", "Each dot is one recorded Newton-Krylov iterate (sample); the "
           "black bar is the median per (set, case, M). 1 = the exact correction, 0 = no better than the Picard increment.")


def guess_scatter(F, rows, words, n):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    lo, hi = 1e9, 0
    for role in ("train", "val", "test"):
        rr = rows.get(role, [])
        if not rr:
            continue
        x = np.array([r["e_dup"] for r in rr])
        y = np.array([r["e_net"] for r in rr])
        ax.loglog(x, y, "o", ms=3, color=SET_COLOUR[role], label=SET_WORDS[role], alpha=0.7)
        lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
    if hi <= 0:
        plt.close(fig)
        return
    ax.loglog([lo, hi], [lo, hi], "k:", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Picard increment alone: $\|u^*-u_k-\delta u_k\|/\|u^*-u_k\|$")
    ax.set_ylabel(r"with the network: $\|u^*-u_k-\delta u_k-s\hat{y}\|/\|u^*-u_k\|$")
    ax.set_title("Krylov initial-guess network trained on %s (%d samples):\nguess error with vs without the network"
                 % (words, n))
    ax.legend(fontsize=8)
    F.save(fig, "guess_error_with_vs_without_network", "Each dot is one sample; below the dotted diagonal the network "
           "improves the initial guess.")


def field_slices(F, npz, words):
    plt = _plt()
    z = np.load(npz)
    roles = [r for r in ("val", "test") if r + "_target" in z.files]
    if not roles:
        return
    fig, axes = plt.subplots(len(roles) * len(FIELDS), 3, figsize=(10.5, 3.3 * len(roles) * len(FIELDS)))
    axes = np.atleast_2d(axes)
    row = 0
    for role in roles:
        tgt, net = z[role + "_target"], z[role + "_net"]
        for ch, tex, name in FIELDS:
            a, b = tgt[ch], net[ch]
            vm = float(max(np.abs(a).max(), np.abs(b).max(), 1e-30))
            vd = float(max(np.abs(b - a).max(), 1e-30))
            for j, (arr, ttl, v) in enumerate(((a, r"target $y_{%s}$" % tex, vm), (b, r"network $\hat{y}_{%s}$" % tex, vm),
                                                (b - a, r"$\hat{y}_{%s}-y_{%s}$" % (tex, tex), vd))):
                ax = axes[row, j]
                im = ax.imshow(arr.T, origin="lower", cmap="seismic", vmin=-v, vmax=v, interpolation="gaussian",
                               aspect="equal")
                ax.set_title("%s, %s: %s" % (SET_WORDS[role], name, ttl), fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            row += 1
    fig.suptitle("Krylov initial-guess network trained on %s: target vs network, mid-plane slice" % words)
    labels = "; ".join("%s = %s" % (SET_WORDS[r], str(z[r + "_label"])) for r in roles)
    F.save(fig, "field_slices_target_vs_network", "Mid-plane (z = N/2) slices of the target and the network output for "
           "one validation sample and one test sample (%s); first iterate k = 0. Same colour limits for target and "
           "network; the difference has its own symmetric limits." % labels)


def inloop_bars(F, R):
    plt = _plt()
    cells = [("KHr_64", 30), ("KHr_64", 40), ("TGVL_64", 30), ("TGVL_64", 40)]
    have = [(c, M) for c, M in cells if (c, M, "net") in R["inloop"] or (c, M, "base") in R["inloop"]]
    if not have:
        return
    arms = (("base", "no guess", "0.4", R["inloop"]), ("dup", "Picard increment", "C7", R["prev"]),
            ("net", "Picard increment + network (all data)", "C3", R["inloop"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    w = 0.27
    for i, (key, lab, col, src) in enumerate(arms):
        v = [(src.get((c, M, key)) or {}).get("vectors_per_iteration_mean") for c, M in have]
        axes[0].bar(np.arange(len(have)) + (i - 1) * w, [x if x is not None else 0 for x in v], w, label=lab, color=col)
        if key != "base":
            r0 = [(src.get((c, M, key)) or {}).get("r0_median") for c, M in have]
            axes[1].bar(np.arange(len(have)) + (i - 1.5) * w, [x if x is not None else 0 for x in r0], w, label=lab,
                        color=col)
    axes[1].axhline(0.3, color="k", ls="--", lw=0.8, label="kill threshold 0.3")
    axes[1].axhline(0.03, color="k", ls=":", lw=0.8, label="confirm threshold 0.03")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xticks(range(len(have)))
        ax.set_xticklabels([cell_words(c, M) for c, M in have], fontsize=8)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Krylov vectors per Newton–Krylov iteration")
    axes[1].set_ylabel(r"guess residual $r_0=\|b-Ax_0\|/\|b\|$ (median)")
    fig.suptitle("Krylov initial-guess network trained on all the data, inside the Newton–Krylov loop:\nKrylov "
                 "vectors and initial-guess residual vs no guess and the Picard increment")
    F.save(fig, "in_loop_krylov_vectors_and_guess_residual", "Left: Krylov vectors per NK iteration (the cost of a step). "
           "Right: median linear residual of the initial guess. The Picard-increment arm comes from the 23 Oct job "
           "(deterministic counts; the no-guess reproduction gate is in RESULTS.md).")


def learning_curve(F, R, ARM, ARM_WORDS, prev_recovered):
    plt = _plt()
    T = R["train"]
    ks = [k for k in ("old34", "half", "all") if k in T]
    if not ks:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for role, sel in (("train", None), ("val", ("KHr_64", 30)), ("test", None)):
        xs, ys = [], []
        for k in ks:
            summ = T[k]["summary"][role]
            v = [d["target_recovered"]["median"] for d in summ if sel is None or (d["case"], float(d["M"])) ==
                 (sel[0], float(sel[1]))]
            if v:
                xs.append(T[k]["n_train"])
                ys.append(float(np.median(v)))
        if xs:
            ax.semilogx(xs, ys, "o-", color=SET_COLOUR[role], label="%s%s" % (
                SET_WORDS[role], " (Kelvin–Helmholtz, held-out rung)" if role == "val" else
                " (Taylor–Green)" if role == "test" else " (Kelvin–Helmholtz)"))
    pv = prev_recovered(R).get(("KHr_64", 30))
    if pv is not None:
        ax.semilogx([34], [pv], "s", mfc="none", color=SET_COLOUR["val"], ms=8,
                    label="validation, the 23 Oct network (300 epochs)")
    ax.set_xlabel("training samples")
    ax.set_ylabel(r"median target recovered $1-\|y-\hat{y}\|/\|y\|$")
    ax.set_title("Krylov initial-guess network: target recovered vs training-set size\n(every size trained with the "
                 "same optimizer-step budget)")
    ax.legend(fontsize=7)
    F.save(fig, "target_recovered_vs_training_samples", "Median share of the target recovered per set vs the number of "
           "training samples (34 = the 23 Oct set). A flat curve with training close to validation says the network is "
           "not data-limited.")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for k in ks:
        h = np.array(T[k]["history"], dtype=float)
        if h.size:
            spe = int(math.ceil(T[k]["n_train"] / float(T[k]["batch"])))
            ax.semilogy((h[:, 0] + 1) * spe, h[:, 2], label="%s (%d samples)" % (ARM_WORDS[k], T[k]["n_train"]))
    ax.set_xlabel("optimizer steps")
    ax.set_ylabel("validation loss " + LOSS_TEX)
    ax.set_title("Krylov initial-guess network: validation loss for each training-set size")
    ax.legend(fontsize=8)
    F.save(fig, "validation_loss_vs_optimizer_step_all_sizes", "Validation loss (Kelvin-Helmholtz held-out rung, the "
           "same set for every size) vs optimizer steps.")


def make_all(out, R, ARM, ARM_WORDS, LEARNING, prev_recovered, say):
    """-> number of PNGs written; 0 when any folder that should hold plots holds none"""
    total, empty = 0, []
    for k, arm in ARM.items():
        t = R["train"].get(k)
        if not t:
            continue
        F = Folder(out, arm, say)
        ap = _load(os.path.join(out, "json", arm, "a_priori.json")) or {"rows": {}}
        loss_curve(F, t, ARM_WORDS[k])
        recovered_strip(F, ap["rows"], ARM_WORDS[k], t["n_train"])
        guess_scatter(F, ap["rows"], ARM_WORDS[k], t["n_train"])
        npz = os.path.join(out, "npz", arm, "field_slices.npz")
        if os.path.exists(npz):
            field_slices(F, npz, ARM_WORDS[k])
        if k == "all":
            inloop_bars(F, R)
        n = F.close()
        total += n
        if n == 0:
            empty.append(arm)
    if R["train"]:
        F = Folder(out, LEARNING, say)
        learning_curve(F, R, ARM, ARM_WORDS, prev_recovered)
        n = F.close()
        total += n
        if n == 0:
            empty.append(LEARNING)
    if empty:
        say("ZERO-PNG FAILURE in %s" % ", ".join(empty))
        return 0
    say("plots: %d PNGs under %s" % (total, os.path.join(out, "png")))
    return total
