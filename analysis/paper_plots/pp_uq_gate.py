"""pp_uq_gate.py -- `uq_gate_scores.png`, the out-of-distribution gate figure.

WHAT THE FIGURE IS.  The deployed closure carries a gate: a Gaussian mixture
fitted to summary features of the TRAINING members' windows, scoring any new
window by s(x) = -log p(x).  A window whose score exceeds a threshold is
flagged as out of distribution and the closure's prediction on it is not
trusted.  The figure asks the only question that matters about such a gate --
does the score actually separate windows the model was trained for from
windows it was not -- and answers it once per geometry family.

ONE PANEL PER GEOMETRY, each with two populations on ONE axis:

  in distribution   the gate's own conformal CALIBRATION windows, which are
                    HELD OUT from the mixture fit and disjoint from it BY
                    TIME (the gates' stored `population_cal`: validation
                    time-windows, rule 7).  These are the scores the gate
                    considers normal.
  out of            every window of one member the gate never saw, chosen to
  distribution      move the axis that geometry family is supposed to carry.

  circular island   FPC-telS-A            unseen FORCING (telegraph inlet) on
                                          a seen body -- the modulation axis.
  coastal cape      FPCape-const_short    unseen SHAPE of a seen family --
                                          the geometry axis.
  submarine         FPSub-sail_6000       seen body, viscosity changed -- the
                                          Reynolds axis.

AUROC.  Recomputed here from the two stored score vectors, as the
Mann-Whitney statistic P(s_ood > s_ind) with ties at one half, so the number
in the box is a property of the plotted data and not a value copied from a
summary table.  It agrees with `recut_*.csv` to six decimals; that agreement
is the check, not the source (L004).

THE THRESHOLD IS DRAWN TWICE, and the distinction is the point.  The stored
conformal threshold is the MAXIMUM calibration score in all three gates --
the largest value the calibration set can express, not a fitted level -- and
the resulting cut sits so far right that on the island it flags under half
the OOD windows and on the cape only 3%.

WHY it lands on the maximum differs by gate, and the difference matters.
With n = 10 (submarine) alpha = 0.05 is simply unaffordable: split conformal
needs the ceil((n+1)(1-alpha))-th smallest score, index 11 of 10, so the rule
has nothing to return but the largest value it holds and the finite-sample
guarantee lapses (the gate records this itself as guarantee_valid = False).
With n = 44 (island, cape) the required index is 43 of 44 and IS affordable;
the threshold lands on the 44th anyway because the fit asks numpy for the
quantile at level 43/44 under the 'higher' convention, which interpolates on
(n-1) and so returns one order statistic too high.  That is conservative --
coverage is still at least 1 - alpha -- but it is not the tight cut, and the
two differ by a lot: 20.87 against 14.24 on the island, 116.38 against 25.93
on the cape.  `main` records BOTH so the gap is in the artifact rather than
in somebody's memory, and `uq_conformal_coverage.png` draws what each choice
costs.

The re-cut threshold is the empirical 95th percentile of the
same stored calibration scores, with the mixture, the scaler, the kept axes
and both populations untouched, so the scores and the AUROC are identical
and only the cut moves.  The paper's text describes the re-cut level, so the
re-cut level is SOLID here and the original conformal level is DASHED.

AXIS.  The scores span negative values to O(1e4), so the shared axis is
symmetric-log and the bins are uniform IN DISPLAY SPACE (built by inverting
matplotlib's own symlog transform), which is what makes the two histograms
comparable bar by bar.  Counts are shown as a fraction of each population's
windows because the populations differ in size by up to 17x.
"""
import io
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402
import numpy as np                                             # noqa: E402
from matplotlib.lines import Line2D                            # noqa: E402
from matplotlib.patches import Patch                           # noqa: E402
from matplotlib.scale import SymmetricalLogTransform           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pp_style as S                                           # noqa: E402

FIGS = os.path.abspath(os.path.join(HERE, '..', '..', 'paper', 'sgs_ieee',
                                    'figs'))
STAGE = os.path.join(HERE, 'gate_stage')

# (gate file, scored-OOD file, the sub-label drawn UNDER its panel)
CASES = [
    ('fpc_gate_recut.npz',
     os.path.join('scores_fpc_telSA', 'ood_scores_FPC-telS-A.npz'),
     'Circular island, telegraph forcing (OOD)'),
    ('cape_gate_recut.npz',
     os.path.join('scores_cape_cs', 'ood_scores_FPCape-const_short.npz'),
     'Altered aspect ratio cape (OOD)'),
    ('sub_gate_recut.npz',
     os.path.join('scores_sub_6000', 'ood_scores_FPSub-sail_6000.npz'),
     'Submarine, Re 6000 (OOD)'),
]

# The two populations need a cue that survives grey printing and the common
# forms of colour blindness, so they differ in HUE, in FILL and in EDGE:
# in-distribution is a filled steel blue, out-of-distribution an open orange
# step.  Red/green is deliberately not the discriminator (it is the one pair
# the arm palette already spends, and the one pair CVD readers lose).
C_IND = '#2b6cb0'
C_OOD = '#d95f02'

# Font sizes.  The size ladder lives in pp_style and is written for a panel
# 3.1 in wide (pp_apriori's scatter row).  This figure follows the a-priori
# TRIO's geometry instead -- three 4.05 in panels, rendered at \columnwidth --
# so every size is that ladder scaled by 4.05/3.1, which is what makes text
# here the same physical size on the page as text in the trio it sits beside.
FS = 4.05 / 3.1
LINTHRESH = 10.0        # linear within +-10, logarithmic outside
LINSCALE = 0.6
NBINS = 44


def _auroc(ind, ood):
    """P(s_ood > s_ind) + 0.5 P(equal), by average ranks (Mann-Whitney)."""
    x = np.concatenate([ind, ood])
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    ranks = np.empty(x.size, float)
    i = 0
    while i < x.size:                       # average ranks within tie groups
        j = i
        while j + 1 < x.size and xs[j + 1] == xs[i]:
            j += 1
        ranks[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    r = np.empty(x.size, float)
    r[order] = ranks
    n0, n1 = ind.size, ood.size
    u = r[n0:].sum() - 0.5 * n1 * (n1 + 1)
    return u / float(n0 * n1)


def _bins(lo, hi, n=NBINS):
    """Bin edges uniform in the SYMLOG DISPLAY, not in the score."""
    tr = SymmetricalLogTransform(10, LINTHRESH, LINSCALE)
    a, b = tr.transform_non_affine(np.array([lo, hi], float))
    return np.asarray(tr.inverted().transform_non_affine(
        np.linspace(a, b, n + 1)), float)


def gate_figure(out_name='uq_gate_scores.png'):
    S.apply_style()
    rec = {'figure': out_name, 'stage': STAGE, 'panels': []}

    loaded = []
    for gate, scored, sub in CASES:
        g = np.load(os.path.join(STAGE, gate), allow_pickle=True)
        o = np.load(os.path.join(STAGE, scored), allow_pickle=True)
        ind = np.asarray(g['cal_scores'], float).ravel()
        ood = np.asarray(o['scores'], float).ravel()
        loaded.append((gate, scored, sub, g, ind, ood))

    lo = min(min(i.min(), o.min()) for _, _, _, _, i, o in loaded)
    hi = max(max(i.max(), o.max()) for _, _, _, _, i, o in loaded)
    lo = float(np.floor(lo / 5.0) * 5.0)            # -10 with these data
    # first ROUND decade-and-a-half above the largest score: 10**ceil alone
    # would put a whole empty decade on the right of every panel.
    hi = float(3 * 10 ** np.floor(np.log10(hi)))    # 3e4 with these data
    edges = _bins(lo, hi)
    ymax = 0.0

    fig, axs = plt.subplots(1, len(CASES), figsize=(4.05 * len(CASES), 4.0),
                            sharex=True, sharey=True)
    for ax, (gate, scored, sub, g, ind, ood) in zip(np.atleast_1d(axs),
                                                    loaded):
        auc = _auroc(ind, ood)
        thr_new = float(g['threshold_empirical'])
        thr_old = float(g['threshold_conformal'])

        # fraction of EACH population per bin: the two populations differ in
        # size by up to 17x, so raw counts would compare nothing.
        h_ind, _, _ = ax.hist(
            ind, bins=edges, weights=np.full(ind.size, 1.0 / ind.size),
            color=C_IND, alpha=0.55, edgecolor=C_IND, lw=0.7, zorder=2)
        h_ood, _, _ = ax.hist(
            ood, bins=edges, weights=np.full(ood.size, 1.0 / ood.size),
            histtype='step', color=C_OOD, lw=1.6, zorder=3)
        ymax = max(ymax, float(h_ind.max()), float(h_ood.max()))

        ax.axvline(thr_new, color='k', ls='-', lw=1.1, zorder=4)
        ax.axvline(thr_old, color='k', ls='--', lw=1.1, zorder=4)

        # AUROC box, upper left -- same box as the a-priori rho box
        # (pp_apriori H5), with this figure's size scaling applied.
        ax.text(0.04, 0.96, 'AUROC = %.2f' % auc, transform=ax.transAxes,
                va='top', ha='left', fontsize=S.FS_LEGEND * FS,
                bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='0.6',
                          lw=0.6, alpha=0.9), zorder=6)
        # case name UNDER the panel, as in the a-priori trio -- BELOW the
        # axis label, which is why the figure reserves the bottom strip.
        ax.text(0.5, -0.22, sub, transform=ax.transAxes, ha='center',
                va='top', fontsize=11.0)

        ax.set_xscale('symlog', linthresh=LINTHRESH, linscale=LINSCALE)
        ax.set_xlim(lo, hi)
        ax.set_xlabel(r'$s = -\log p$', fontsize=S.FS_LABEL * FS, labelpad=2)
        ax.tick_params(labelsize=S.FS_TICK * FS)
        ax.grid(alpha=0.25, lw=0.5)

        rec['panels'].append(dict(
            gate=gate, scores=scored, sublabel=sub,
            n_ind=int(ind.size), n_ood=int(ood.size),
            auroc=round(float(auc), 6),
            auroc_in_recut_csv=None,
            threshold_recut_p95=thr_new, threshold_conformal=thr_old,
            # the split-conformal order statistic the guarantee is actually
            # written on, recorded beside the one the fit stored (see the
            # docstring): index ceil((n+1)(1-alpha)) of n, when it exists
            n_cal=int(ind.size), alpha=float(g['alpha']),
            conformal_index=int(min(np.ceil((ind.size + 1)
                                            * (1.0 - float(g['alpha']))),
                                    ind.size)),
            index_affordable=bool(np.ceil((ind.size + 1)
                                          * (1.0 - float(g['alpha'])))
                                  <= ind.size),
            threshold_order_statistic=float(np.sort(ind)[int(min(
                np.ceil((ind.size + 1) * (1.0 - float(g['alpha']))),
                ind.size)) - 1]),
            conformal_is_cal_max=bool(np.isclose(thr_old, ind.max())),
            population_ind=str(g['population_cal']),
            median_ind=float(np.median(ind)), median_ood=float(np.median(ood))))

    # headroom for the tallest bar AND for the box/legend strip above it
    axs[0].set_ylim(0.0, ymax * 1.42)
    axs[0].set_ylabel('fraction of windows', fontsize=S.FS_LABEL * FS)
    handles = [
        Patch(fc=C_IND, ec=C_IND, alpha=0.55, label='in distribution'),
        Line2D([], [], color=C_OOD, lw=1.6, label='out of distribution'),
        Line2D([], [], color='k', ls='-', lw=1.1, label='threshold, re-cut'),
        Line2D([], [], color='k', ls='--', lw=1.1, label='threshold, conformal'),
    ]
    axs[0].legend(handles=handles, loc='upper right', frameon=False,
                  fontsize=S.FS_LEGEND * FS * 0.92, handlelength=1.5,
                  labelspacing=0.22, handletextpad=0.5, borderaxespad=0.2)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    p = os.path.join(FIGS, out_name)
    fig.savefig(p, dpi=220, facecolor='white')
    plt.close(fig)
    rec['written'] = p
    return rec


def main():
    os.makedirs(FIGS, exist_ok=True)
    rec = gate_figure()
    # CHECK, not source: the recomputed AUROC must reproduce the value the
    # gate pipeline recorded, or the figure is not describing these data.
    import csv
    for panel, name in zip(rec['panels'], ['recut_fpc.csv', 'recut_cape.csv',
                                           'recut_sub.csv']):
        row = next(csv.DictReader(io.open(os.path.join(STAGE, name),
                                          encoding='utf-8')))
        panel['auroc_in_recut_csv'] = float(row['auroc'])
        d = abs(panel['auroc'] - panel['auroc_in_recut_csv'])
        panel['auroc_agrees'] = bool(d < 1e-6)
        if not panel['auroc_agrees']:
            raise AssertionError('AUROC mismatch for %s: recomputed %.6f, '
                                 'recorded %.6f' % (name, panel['auroc'],
                                                    panel['auroc_in_recut_csv']))
        # The dashed line is described in the docstring as the maximum of
        # the calibration scores.  If a re-fit ever makes that untrue the
        # description, not the figure, becomes the error -- so it is checked
        # rather than trusted.
        if not panel['conformal_is_cal_max']:
            raise AssertionError(
                'the stored conformal threshold for %s is no longer the '
                'maximum calibration score; the docstring describes a cut '
                'this figure no longer draws' % name)
    with io.open(os.path.join(HERE, 'rec_uq_gate.json'), 'w',
                 encoding='utf-8') as fh:
        fh.write(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec, indent=1, default=float))


def gate_roc_figure(out_name='uq_gate_roc.png'):
    """ROC curves for the three OOD gates: AUROC vs threshold.

    Three panels, one per gate, each showing the ROC curve of s = -log p
    for OOD-vs-in-distribution scoring.  The curve is a step function in
    discrete populations; it is drawn as a step function, not smoothed.
    """
    S.apply_style()
    import arm_palette as _AP
    _AP.apply_bold()

    rec = {'figure': out_name, 'stage': STAGE, 'panels': []}

    loaded = []
    for gate, scored, sub in CASES:
        g = np.load(os.path.join(STAGE, gate), allow_pickle=True)
        o = np.load(os.path.join(STAGE, scored), allow_pickle=True)
        ind = np.asarray(g['cal_scores'], float).ravel()
        ood = np.asarray(o['scores'], float).ravel()
        loaded.append((gate, scored, sub, g, ind, ood))

    fig, axs = plt.subplots(1, len(CASES), figsize=(4.05 * len(CASES), 4.0),
                            sharex=True, sharey=True)
    for ax, (gate, scored, sub, g, ind, ood) in zip(np.atleast_1d(axs),
                                                    loaded):
        auc = _auroc(ind, ood)
        n_ind = int(ind.size)
        n_ood = int(ood.size)

        # Compute ROC curve: for each unique threshold, compute TPR and FPR.
        # Score convention: higher s = more novel = OOD.
        # TPR = P(s_ood > threshold) = fraction of OOD above threshold
        # FPR = P(s_ind > threshold) = fraction of IN-DIST above threshold
        all_scores = np.concatenate([ind, ood])
        thresholds = np.unique(all_scores)
        # Include threshold at -inf (all OOD) and +inf (all IN)
        thresholds = np.concatenate([[-np.inf], thresholds, [np.inf]])

        tpr = []
        fpr = []
        for t in thresholds:
            tp = np.sum(ood > t)
            fp = np.sum(ind > t)
            tpr.append(tp / float(n_ood) if n_ood > 0 else 0.0)
            fpr.append(fp / float(n_ind) if n_ind > 0 else 0.0)
        tpr = np.array(tpr)
        fpr = np.array(fpr)

        # Plot ROC curve as a step (drawstyle='steps-post' for step function)
        ax.plot(fpr, tpr, color='#2b6cb0', lw=1.6, drawstyle='steps-post',
                zorder=3, label='ROC')

        # Chance diagonal
        ax.plot([0, 1], [0, 1], color='0.6', ls='--', lw=1.0, zorder=2)

        # AUROC box, upper left
        ax.text(0.04, 0.96, 'AUROC = %.2f' % auc, transform=ax.transAxes,
                va='top', ha='left', fontsize=S.FS_LEGEND * FS,
                bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='0.6',
                          lw=0.6, alpha=0.9), zorder=6)

        # n_ID and n_OOD annotation, upper right
        ax.text(0.96, 0.96, 'n_ID=%d\nn_OOD=%d' % (n_ind, n_ood),
                transform=ax.transAxes, va='top', ha='right',
                fontsize=S.FS_LEGEND * FS,
                bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='0.6',
                          lw=0.6, alpha=0.9), zorder=6)

        # Panel label UNDER the panel
        ax.text(0.5, -0.22, sub, transform=ax.transAxes, ha='center',
                va='top', fontsize=11.0)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('False Positive Rate', fontsize=S.FS_LABEL * FS)
        ax.tick_params(labelsize=S.FS_TICK * FS)
        ax.grid(alpha=0.25, lw=0.5)

        rec['panels'].append(dict(
            gate=gate, scores=scored, sublabel=sub,
            n_ind=n_ind, n_ood=n_ood,
            auroc=round(float(auc), 6)))

    axs[0].set_ylabel('True Positive Rate', fontsize=S.FS_LABEL * FS)
    fig.tight_layout(rect=(0, 0.10, 1, 1))

    # Write to both output locations
    p_dl = r'C:\Users\mouza\Downloads\gate_roc_curves.png'
    p_fig = os.path.join(FIGS, out_name)
    os.makedirs(os.path.dirname(p_fig), exist_ok=True)
    os.makedirs(os.path.dirname(p_dl), exist_ok=True)

    with _AP.glyph_guard():
        fig.savefig(p_fig, dpi=220, facecolor='white')
        fig.savefig(p_dl, dpi=220, facecolor='white')
    plt.close(fig)

    rec['written'] = [p_fig, p_dl]
    return rec


if __name__ == '__main__':
    main()
