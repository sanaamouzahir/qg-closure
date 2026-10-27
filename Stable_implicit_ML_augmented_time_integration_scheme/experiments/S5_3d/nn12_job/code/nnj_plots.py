"""nnj_plots.py -- the figures of the 3-D NN1 + NN2 job (matplotlib Agg only; no jax, no numpy needed beyond matplotlib's own).

    python -B nnj_plots.py --out OUT --models MODELS

reads   OUT/json/cells/<arm>/<case>_M<tag>.json   (nnj.stage_eval rows, via nnj_table.cells)
        OUT/json/apriori/*.json                   (ml3d/nn12_train.py apriori: {"kind", "cells": [...]})
        OUT/json/apriori_phi/*.json               (nnj.stage_apriori: {"rows": [...]})
        MODELS/<name>/manifest.json               (history = [[step, train, val, lr], ...])
writes  OUT/png/<what>/<sub>/<file>.png           (PNG-only folders)
        OUT/md/captions/<what>__<sub>__<file>.md  (one caption per figure)

Canvas rules: plain words only (no arm / case / net codes), all math in mathtext, absolute dt, no annotations beyond titles,
axis labels, legends and colorbars.  Every figure is skipped (with a printed reason) when its data are missing.
"""
import argparse
import glob
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib import cm  # noqa: E402

from nnj_table import cells, passes_of, stable_ladder, med  # noqa: E402

CASE_WORDS = {"KHr_64": "Kelvin–Helmholtz 64³", "TGVL_64": "Taylor–Green 64³", "H1_64": "strong heater 64³",
              "Q1a_64": "weak heater 64³", "KHm_64": "Kelvin–Helmholtz variant 64³", "TGVm_64": "Taylor–Green variant 64³",
              "SLABprm_64": "slab with pressure 64³", "HOT_64": "hot conduction bump 64³", "TGV16": "Taylor–Green 16³"}
TEST = ("KHr_64", "TGVL_64", "H1_64", "Q1a_64")
ARM_WORDS = {"base": "three-step scheme (no net)", "nn1": "+ learned starting iterate", "nn2": "+ learned pass correction",
             "nn1nn2": "+ learned start + pass correction",
             "nn2newton": "+ pass correction, linearised Newton-increment target",
             "nn2offline": "+ pass correction, exact target, before the in-loop round", "rk3": "RK3", "ark3": "ARK3"}
ARM_ORDER = ("base", "nn1", "nn2", "nn1nn2", "nn2newton", "nn2offline", "rk3", "ark3")
ARM_STYLE = {"base": ("#222222", "o", "-"), "nn1": ("#1f77b4", "s", "-"), "nn2": ("#d62728", "^", "-"),
             "nn1nn2": ("#9467bd", "D", "-"), "nn2newton": ("#ff7f0e", "v", "-"), "nn2offline": ("#2ca02c", "P", "-"),
             "rk3": ("#7f7f7f", "x", "--"), "ark3": ("#8c564b", "+", "--")}
NET_WORDS = {"nn1": "learned starting iterate", "nn2_inloop": "learned pass correction (in-loop round)",
             "nn2_offline_exact": "learned pass correction, exact target, before the in-loop round",
             "nn2_offline_newton": "learned pass correction, linearised Newton-increment target"}
STEP1 = "Step 1: ML predictor correction"
STEP2 = "Step 2: ML increment correction"
KMAX = 10

E_DEF = (r"$e_T = \|u(T) - u_{\rm ref}(T)\|_w$: the error at the final time $T$ in the scheme's weighted norm $\|\cdot\|_w$, "
         r"against the RK3 reference state at $T$")
C_DEF = (r"$C = \sum_j n_j\,p_j / p_f$: the measured cost in units of one right-hand-side evaluation $f$; $n_j$ = the count "
         r"of operation $j$ in the run's ledger, $p_j$ = its measured unit price on the GPU node, $p_f$ = the price of one $f$; "
         r"net forwards at their measured GPU time; feature builds (net input channels and their $\kappa$ / speed fields) "
         r"excluded")
QD_DEF = r"$q_D = \|D_k\|_w / \|D_{k-1}\|_w$, $D_k$ = the increment applied on pass $k$ (after the net, when the net is on)"
SAVED = []


def case_words(c):
    if c in CASE_WORDS:
        return CASE_WORDS[c]
    return "unlisted test case"


def fnum(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def dt_tex(dt):
    m, e = ("%.3e" % dt).split("e")
    return r"$\Delta t = %s\times10^{%d}$" % (("%.3g" % float(m)), int(e))


def save(fig, out, what, sub, name, caption):
    d = os.path.join(out, "png", what, sub)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + ".png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    cd = os.path.join(out, "md", "captions")
    os.makedirs(cd, exist_ok=True)
    cp = os.path.join(cd, "%s__%s__%s.md" % (what, sub, name))
    with open(cp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("**Figure %s/%s/%s.png**\n\n%s\n" % (what, sub, name, caption.strip()))
    SAVED.append(p)
    print("saved", p)
    print("saved", cp)


def skip(what, why):
    print("skip %s: %s" % (what, why))


def arms_of(R, case):
    present = {a for (c, a, _M) in R if c == case}
    return [a for a in ARM_ORDER if a in present] + sorted(present - set(ARM_ORDER))


def arm_style(a):
    return ARM_STYLE.get(a, ("#17becf", "o", ":"))


def arm_label(a):
    return ARM_WORDS.get(a, "other method")


# ------------------------------------------------------------------------------------------------ 1. error vs cost / wall
def fig_error_vs(R, out, case, key, what, xlabel, xdef):
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    n_lines, omitted = 0, []
    for a in arms_of(R, case):
        lad = [(M, e, x) for (M, e, x) in stable_ladder(R, case, a, key) if e > 0 and x > 0]
        nall = sum(1 for (c, aa, _M) in R if c == case and aa == a)
        if nall > len(lad):
            omitted.append("%s: %d of %d" % (arm_label(a), nall - len(lad), nall))
        if not lad:
            continue
        lad = sorted(lad, key=lambda r: r[2])
        col, mk, ls = arm_style(a)
        ax.loglog([r[2] for r in lad], [r[1] for r in lad], ls=ls, marker=mk, color=col, label=arm_label(a))
        n_lines += 1
    if not n_lines:
        plt.close(fig)
        return skip("%s %s" % (what, case), "no stable rung with a positive error and %s" % key)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"error at $T$, $e_T$")
    ax.set_title("%s: error at $T$ against %s" % (case_words(case), "cost" if key == "Cmeas" else "plain wall time"))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    cap = ("Error at the final time against %s, %s. One line per method over its stable step sizes $\\Delta t$ (one "
           "marker per step size; the step size is not labelled on the axes). %s. %s. Population: every evaluated step-size "
           "rung of this case whose run is stable (status ok, finite end state, $e_T \\le 10$) and has both numbers; unstable "
           "rungs, and rungs without a reference error or without a cost, are omitted (%s)." % (
               "cost" if key == "Cmeas" else "plain wall time", case_words(case), E_DEF, xdef,
               "; ".join(omitted) if omitted else "none omitted"))
    save(fig, out, what, case, "%s_%s" % (what, case), cap)


# ------------------------------------------------------------------------------------------------ 2. passes, fallbacks vs dt
def fig_vs_dt(R, out, case, what, ylabel, getter, ydef, logy):
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    n_lines = 0
    for a in arms_of(R, case):
        if a in ("rk3", "ark3"):
            continue
        pts = []
        for (c, aa, _M), d in R.items():
            if c != case or aa != a:
                continue
            dt, y = fnum(d.get("dt")), getter(d)
            if dt is not None and dt > 0 and y is not None and (y > 0 or not logy):
                pts.append((dt, y))
        if not pts:
            continue
        pts.sort()
        col, mk, ls = arm_style(a)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker=mk, color=col, label=arm_label(a))
        n_lines += 1
    if not n_lines:
        plt.close(fig)
        return skip("%s %s" % (what, case), "no cell with dt and this quantity")
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(r"step size $\Delta t$ (case time units)")
    ax.set_ylabel(ylabel)
    ax.set_title("%s: %s against step size" % (case_words(case), ylabel.split(",")[0]))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    cap = ("%s against the absolute step size $\\Delta t$, %s, one line per method of the three-step scheme (RK3 and ARK3 "
           "have no passes and are not shown). %s. Population: every evaluated cell of this case that recorded the quantity, "
           "stable and unstable runs alike." % (ylabel[0].upper() + ylabel[1:], case_words(case), ydef))
    save(fig, out, what, case, "%s_%s" % (what, case), cap)


def mean_passes(d):
    v = [fnum(x) for x in (d.get("passes_per_step") or [])]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


# ------------------------------------------------------------------------------------------------ 3. q_D by pass index
def fig_qd(R, out, case, arm):
    rows = []
    for (c, a, _M), d in R.items():
        if c != case or a != arm:
            continue
        dt = fnum(d.get("dt"))
        P = passes_of(d)
        if dt is None or dt <= 0 or not P:
            continue
        ks, ms = [], []
        for k in range(1, KMAX + 1):
            m = med([fnum(p.get("q_D")) for _, _, _, p in P if p.get("k") == k])
            if m is not None:
                ks.append(k)
                ms.append(m)
        if ks:
            rows.append((dt, ks, ms))
    if not rows:
        return skip("qD_by_pass %s %s" % (case, arm), "no pass records with q_D")
    rows.sort()
    dts = [r[0] for r in rows]
    lo, hi = min(dts), max(dts)
    norm = mcolors.LogNorm(vmin=lo, vmax=hi if hi > lo else lo * 1.0001)
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for dt, ks, ms in rows:
        ax.plot(ks, ms, marker="o", ms=4, color=cmap(norm(dt)))
    ax.set_xlabel(r"pass index $k$")
    ax.set_ylabel(r"median $q_D = \|D_k\|_w / \|D_{k-1}\|_w$")
    ax.set_xlim(0.5, KMAX + 0.5)
    ax.set_xticks(range(1, KMAX + 1))
    ax.grid(True, alpha=0.3)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax)
    cb.set_label(r"step size $\Delta t$")
    ax.set_title("%s, %s:\nmedian pass rate by pass index" % (case_words(case), arm_label(arm)), fontsize=10)
    cap = ("Median pass rate %s against the pass index $k = 1, \\dots, %d$, %s, method %s; one line per step size, colour "
           "= the absolute step size $\\Delta t$ (colour bar, logarithmic). Population: every pass with index $k$ of every "
           "attempt (accepted and rejected attempts alike) of every three-step step of the run at that step size; a "
           "pass index no attempt reached is absent from its line." % (QD_DEF, KMAX, case_words(case), arm_label(arm)))
    save(fig, out, "qD_by_pass", case, "qD_by_pass_%s_%s" % (case, arm), cap)


# ------------------------------------------------------------------------------------------------ 4. training curves
def net_title(name, man):
    if name.startswith("nn1") or str(man.get("target", "")).startswith("(u* - u_R)"):
        return STEP1, NET_WORDS.get(name, "learned starting iterate")
    return STEP2, NET_WORDS.get(name, "learned pass correction")


def fig_training(models, out):
    if not models:
        return skip("training", "no --models directory given")
    mans = sorted(glob.glob(os.path.join(models, "*", "manifest.json")))
    if not mans:
        return skip("training", "no manifest.json under %s" % models)
    for mp in mans:
        name = os.path.basename(os.path.dirname(mp))
        try:
            man = json.load(open(mp))
        except (OSError, ValueError) as ex:
            skip("training %s" % name, "unreadable manifest (%s)" % ex)
            continue
        hist = man.get("history") or []
        tr, va = [], []
        for r in hist:
            if not isinstance(r, (list, tuple)) or len(r) < 3:
                continue
            s, a, b = fnum(r[0]), fnum(r[1]), fnum(r[2])
            if s is None:
                continue
            if a is not None and a > 0:
                tr.append((s, a))
            if b is not None and b > 0:
                va.append((s, b))
        if not tr and not va:
            skip("training %s" % name, "history empty or non-positive")
            continue
        step, words = net_title(name, man)
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        if tr:
            ax.plot([p[0] for p in tr], [p[1] for p in tr], color="#1f77b4", label="training loss")
        if va:
            ax.plot([p[0] for p in va], [p[1] for p in va], color="#d62728", marker="o", ms=3, label="validation loss")
        ax.set_yscale("log")
        ax.set_xlabel("optimiser step")
        ax.set_ylabel("loss")
        ax.set_title("%s\n%s: training curves" % (step, words), fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        cap = ("%s, net = %s. Training loss and validation loss against the optimiser step (logarithmic loss axis). Loss = "
               "%s; training target = %s. Population: training loss = the logged running value at each evaluation step over "
               "the training samples; validation loss = the loss over the validation split at that step. Best validation "
               "loss %s at step %s; %s steps run." % (
                   step, words, man.get("loss", "the trainer's loss (not recorded in the manifest)"),
                   man.get("target", "not recorded"), man.get("best_val"), man.get("best_step"), man.get("steps_run")))
        save(fig, out, "training", name, "training_%s" % name, cap)


# ------------------------------------------------------------------------------------------------ 5. a-priori
def _apriori_series(cells_, metric):
    S = {}
    for c in cells_:
        dt, v = fnum(c.get("dt")), fnum(c.get(metric))
        if dt is None or dt <= 0 or v is None or v <= 0:
            continue
        S.setdefault((c.get("case"), c.get("split", "")), []).append((dt, v))
    return S


def _plot_series(S, out, what, sub, name, title, ylabel, cap):
    if not S:
        return skip("%s %s" % (what, name), "no finite positive medians")
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    cols = plt.get_cmap("tab10")
    cases = sorted({k[0] for k in S}, key=str)
    for (c, sp), pts in sorted(S.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        pts.sort()
        ls = "--" if sp == "test" else "-"
        lab = case_words(c) + ((" (%s samples)" % ("validation" if sp == "val" else sp)) if sp else "")
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker="o", color=cols(cases.index(c) % 10), label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"step size $\Delta t$ (case time units)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    save(fig, out, what, sub, name, cap)


RHO_DEF = (r"$\rho = \|u^0 - u^*\|_w / \|u_R - u^*\|_w$, $u^0 = u_R + s\,y_\theta$ = the learned starting iterate, $u_R$ = "
           r"the rational predictor, $u^*$ = the step's fixed point $u^* = \Phi(u^*)$, $\|\cdot\|_w$ = the scheme's weighted "
           r"norm ($\rho < 1$: the net starts closer to $u^*$ than the predictor)")
EPS_DEF = (r"$\epsilon = \|c_\theta - c^*\|_w / \|c^*\|_w$, $c_\theta$ = the net's correction of a pass, $c^* = u^* - \Phi(u)$ "
           r"= the exact (Newton-type) correction target at the design iterate $u$")


def fig_apriori(out):
    files = sorted(glob.glob(os.path.join(out, "json", "apriori", "*.json")))
    if not files:
        skip("apriori", "no OUT/json/apriori/*.json")
    for p in files:
        try:
            d = json.load(open(p))
        except (OSError, ValueError) as ex:
            skip("apriori %s" % os.path.basename(p), "unreadable (%s)" % ex)
            continue
        cl = d.get("cells") or []
        if not cl:
            skip("apriori %s" % os.path.basename(p), "no cells")
            continue
        kind = d.get("kind") or ("nn1" if any("rho_median" in c for c in cl) else "nn2")
        base = os.path.splitext(os.path.basename(p))[0]
        for model in sorted({str(c.get("model")) for c in cl}):
            cm_ = [c for c in cl if str(c.get("model")) == model]
            if kind == "nn1":
                step, words = STEP1, NET_WORDS.get(model, "learned starting iterate")
                metric, ylab, sym, df = "rho_median", r"median $\rho$", "rho", RHO_DEF
            else:
                step, words = STEP2, NET_WORDS.get(model, "learned pass correction")
                metric, ylab, sym, df = "eps_median", r"median $\epsilon$", "eps", EPS_DEF
            S = _apriori_series(cm_, metric)
            cap = ("%s, net = %s. A-priori median of %s against the absolute step size $\\Delta t$, one line per case "
                   "(solid = validation samples, dashed = test samples). Population: every finite stored sample of that "
                   "(split, case, $\\Delta t$) cell (non-finite samples dropped and counted by the trainer); median over "
                   "samples." % (step, words, df))
            _plot_series(S, out, "apriori", kind, "apriori_%s_%s_%s" % (sym, base, model),
                         "%s\n%s: a-priori median %s" % (step, words, r"$\rho$" if kind == "nn1" else r"$\epsilon$"),
                         ylab, cap)


def fig_apriori_phi(out):
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "json", "apriori_phi", "*.json"))):
        try:
            rows += json.load(open(p)).get("rows") or []
        except (OSError, ValueError) as ex:
            skip("apriori_phi %s" % os.path.basename(p), "unreadable (%s)" % ex)
    if not rows:
        return skip("apriori_phi", "no OUT/json/apriori_phi rows")
    for net in sorted({str(r.get("net")) for r in rows}):
        rr = [r for r in rows if str(r.get("net")) == net]
        if net.startswith("nn1"):
            step, words, mets = STEP1, NET_WORDS.get(net, "learned starting iterate"), (
                ("rho", r"median $\rho$", RHO_DEF),
                ("first_pass_ratio", r"median $\|d_0(u^0)\|_w / \|d_0(u_R)\|_w$",
                 r"$\|d_0(u^0)\|_w / \|d_0(u_R)\|_w$, $d_0(u) = \Phi(u) - u$ = the first Picard increment from $u$"))
        else:
            step, words, mets = STEP2, NET_WORDS.get(net, "learned pass correction"), (
                ("eps", r"median $\epsilon$", EPS_DEF),
                ("post_pass_residual_ratio", r"median $\|d(u_k + D_k)\|_w / \|d(u_k + d_k)\|_w$",
                 r"$\|d(u_k + D_k)\|_w / \|d(u_k + d_k)\|_w$, $d(u) = \Phi(u) - u$, $d_k = d(u_k)$, $D_k = d_k + c_\theta$ = "
                 r"the corrected increment (ratio $< 1$: the corrected pass leaves a smaller residual than plain Picard)"))
        for key, ylab, df in mets:
            G = {}
            for r in rr:
                dt = fnum(r.get("dt"))
                if dt is not None and dt > 0:
                    G.setdefault((r.get("case"), ""), {}).setdefault(round(dt, 12), []).append(fnum(r.get(key)))
            S = {}
            for k, byd in G.items():
                for dt, v in byd.items():
                    m = med(v)
                    if m is not None and m > 0:
                        S.setdefault(k, []).append((dt, m))
            cap = ("%s, net = %s. Median of %s against the absolute step size $\\Delta t$, one line per case, from one extra "
                   "evaluation of the step map $\\Phi$ per sample. Population: the validation / test samples of each case "
                   "at that $\\Delta t$ (for the pass correction: the first-pass design records only); median over samples."
                   % (step, words, df))
            _plot_series(S, out, "apriori_phi", net, "apriori_phi_%s_%s" % (key, net),
                         "%s\n%s: one-map check" % (step, words), ylab, cap)


# ------------------------------------------------------------------------------------------------ main
def main(out, models):
    try:
        R = cells(out)
    except Exception as ex:                                  # noqa: BLE001
        print("skip cell figures: cannot read cells (%s)" % ex)
        R = {}
    if not R:
        skip("cell figures", "no OUT/json/cells/*/*.json")
    cases = [c for c in TEST if any(k[0] == c for k in R)]
    for c in TEST:
        if c not in cases:
            skip("case %s" % c, "no cells")
    for c in cases:
        fig_error_vs(R, out, c, "Cmeas", "error_vs_cost", r"cost $C$ (units of one $f$)", C_DEF)
        fig_error_vs(R, out, c, "wall_s", "error_vs_wall", "plain wall time (s)",
                     "Plain wall time = the median of the timed runs of the full march in seconds, compile excluded")
        fig_vs_dt(R, out, c, "passes_per_step", "passes per step, mean over steps", mean_passes,
                  r"Mean passes per step $\bar n = \frac{1}{N}\sum_{i=1}^{N} n_i$, $n_i$ = the passes of the accepted "
                  r"attempt of three-step step $i$, $N$ = the number of three-step steps of the run", False)
        fig_vs_dt(R, out, c, "substep_fallbacks", "sub-step fallbacks, count per run",
                  lambda d: fnum(d.get("nsubfb")),
                  "Sub-step fallbacks = the number of steps of the run that were redone by sub-steps after every "
                  "retry of the full step was rejected", False)
        for a in arms_of(R, c):
            if a not in ("rk3", "ark3"):
                fig_qd(R, out, c, a)
    fig_training(models, out)
    fig_apriori(out)
    fig_apriori_phi(out)
    print("nnj_plots: %d figures saved" % len(SAVED))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    sys.exit(main(a.out, a.models))
