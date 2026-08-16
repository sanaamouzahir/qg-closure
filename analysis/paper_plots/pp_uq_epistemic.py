"""pp_uq_epistemic.py -- the two figures that report what the uncertainty
machinery CANNOT do, and what the gate's calibration set can afford.

    uq_gp_variance_null.png   the residual GP's epistemic variance does not
                              separate an out-of-distribution member
    uq_conformal_coverage.png what a split-conformal threshold can promise
                              from 44 and from 10 calibration windows

FIGURE 1 -- THE NULL, AND WHY IT IS WORTH PRINTING.  The closure carries a
sparse variational GP on the CNN residual.  Its predictive variance splits
as Var = sigma_loc^2 (v_GP + noise): the noise term is aleatoric and global,
while v_GP is the kernel's own posterior variance, which grows away from the
inducing points and is therefore the part that could answer "have I seen an
input like this".  The pre-registered test (docs/UQ_PLAN_OOD_2026-08-10.md
section 3) was to evaluate v_GP ALONE on in-distribution members against a
member of the same geometry family that the head never saw.

It fails, and it fails in the informative direction.  v_GP / outputscale
never exceeds 0.29, so the kernel is nowhere near its RBF ceiling and an
unfamiliar input COULD have raised it -- an empirical null, not a structural
one.  What the quantity actually tracks is a per-member property (forcing
vigour), and the between-member scatter of the in-distribution members --
9.3x on the cape, 51x on the island -- swallows every out-of-distribution
member.  On the cape the true geometry-OOD member returns the LOWEST v_GP of
all seven: the kernel ranks the novel body as the most familiar member in
the set.

SOURCE.  docs/UQ_PLAN_OOD_2026-08-10.md, results R2 (the selected
checkpoint, one epoch from initialisation) and R8 (the same runs' last
epoch, whose kernel is trained).  Those tables are the record of ORCD jobs
20134419 / 20134997 / 20136582; the per-member medians are transcribed here
and every derived quantity the document states -- the ratio to outputscale,
the in-distribution spread factor, the OOD/ID ratio range -- is RECOMPUTED
from the transcribed medians and checked against the document before the
figure is drawn (`_check_doc`).  A transcription error therefore raises
rather than prints.

POPULATION (L001).  m_train = (not strip) and (sdf >= 0), the checkpoint's
own valid-pixel mask, 8 frames per member in the shared window t in
[102, 120]; 39,199-40,833 px per frame on the cape and 34,136 on the island.

THE SUBMARINE IS NOT SHOWN, and the reason is not cosmetic.  Its Reynolds
OOD member ships Re = 3900 in its own inlet table and product metadata while
its viscosity says Re = 6000, so the conditioning axis that encodes Reynolds
number reached the network as zero for BOTH members and the test was void
before it ran (same document, R5/R9).  A void test is withdrawn, not
plotted.

FIGURE 2 -- WHAT THE CALIBRATION SET CAN AFFORD.  The input-space gate sets
its threshold by split conformal prediction on held-out in-distribution
windows: the threshold is the ceil((n+1)(1-alpha))-th smallest calibration
score, which exists only while that index is at most n, i.e. while
alpha >= 1/(n+1).  With n = 44 windows on the island and the cape that floor
is 0.022 and alpha = 0.05 is affordable; with n = 10 on the submarine it is
0.091, so alpha = 0.05 cannot be bought at all and the rule falls back on
the largest score the calibration set contains -- a value, not a level.  The
left panel draws that staircase; the right panel draws what each threshold
choice does to the flag rate on the OOD member, computed from the gates'
own stored score vectors.

SOURCE.  analysis/paper_plots/gate_stage/{fpc,cape,sub}_gate_recut.npz and
the scored OOD vectors beside them -- the same artifacts the gate figure
uses, so the two figures cannot drift apart.
"""
import csv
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pp_style as S                                           # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
FIGS = os.path.join(ROOT, 'paper', 'sgs_ieee', 'figs')
STAGE = os.path.join(HERE, 'gate_stage')
UQ_DOC = os.path.join(ROOT, 'docs', 'UQ_PLAN_OOD_2026-08-10.md')

C_IND = '#2b6cb0'
C_OOD = '#d95f02'
C_ALT = '#1b7837'
C_MEMBER = '0.45'
FS = 4.05 / 3.1

# ---------------------------------------------------------------------------
# The measured v_GP record, transcribed from docs/UQ_PLAN_OOD_2026-08-10.md.
# (display name, v_GP median, is the member out of distribution)
# ---------------------------------------------------------------------------
VGP = {
    'Circular island': dict(
        outputscale=4.6282e-02, noise=9.4036e-03,
        px_per_frame=34136,
        rows=[('constant', 2.6320e-04, False),
              ('sinusoidal', 1.3541e-02, False),
              ('ramped', 7.7279e-04, False),
              ('Ornstein-Uhlenbeck', 5.2095e-04, False),
              ('telegraph', 7.7180e-04, True)],
        # R2 column `v_GP/outputscale`, as the document rounds it
        doc_ratio=[0.006, 0.293, 0.017, 0.011, 0.017],
        doc_spread=51.0, doc_spread_tol=1.0,
        # R8, the same run's last epoch: in-distribution range and the OOD
        # member, all as v_GP medians
        last_id_lo=1.0319e-04, last_id_hi=1.1352e-04, last_ood=1.0481e-04,
        doc_last_ratio=(0.923, 1.016)),
    'Coastal cape': dict(
        outputscale=5.8862e-02, noise=1.2771e-02,
        px_per_frame=39199,
        rows=[('constant', 1.1024e-03, False),
              ('sinusoidal', 6.5802e-03, False),
              ('half-period sinusoidal', 1.0238e-02, False),
              ('ramped', 2.3480e-03, False),
              ('Ornstein-Uhlenbeck', 1.7908e-03, False),
              ('telegraph', 4.1554e-03, False),
              ('altered aspect ratio', 7.8139e-04, True)],
        doc_ratio=[0.019, 0.112, 0.174, 0.040, 0.030, 0.071, 0.013],
        doc_spread=9.3, doc_spread_tol=0.1,
        last_id_lo=1.0363e-04, last_id_hi=1.0676e-04, last_ood=1.0365e-04,
        doc_last_ratio=(0.971, 1.000)),
}

# gate file, scored-OOD file, the recut record, panel sub-label
GATES = [
    ('fpc_gate_recut.npz',
     os.path.join('scores_fpc_telSA', 'ood_scores_FPC-telS-A.npz'),
     'recut_fpc.csv', 'Circular island'),
    ('cape_gate_recut.npz',
     os.path.join('scores_cape_cs', 'ood_scores_FPCape-const_short.npz'),
     'recut_cape.csv', 'Coastal cape'),
    ('sub_gate_recut.npz',
     os.path.join('scores_sub_6000', 'ood_scores_FPSub-sail_6000.npz'),
     'recut_sub.csv', 'Submarine'),
]


def _check_doc(tol=6e-3):
    """L003.  Every derived number this figure asserts is recomputed from
    the transcribed medians and compared with the value the source document
    states.  A disagreement means the transcription is wrong, and nothing
    may be drawn from it."""
    checks = []
    for case, d in VGP.items():
        v = np.array([r[1] for r in d['rows']], float)
        ood = np.array([r[2] for r in d['rows']], bool)
        ratio = v / d['outputscale']
        worst = float(np.max(np.abs(ratio - np.array(d['doc_ratio']))))
        if worst > tol:
            raise AssertionError(
                '%s: v_GP/outputscale disagrees with the source document by '
                '%.3g (tolerance %.3g)' % (case, worst, tol))
        spread = float(v[~ood].max() / v[~ood].min())
        if abs(spread - d['doc_spread']) > d['doc_spread_tol']:
            raise AssertionError(
                '%s: in-distribution spread factor %.2f does not reproduce '
                'the document value %.2f' % (case, spread, d['doc_spread']))
        lo = float(d['last_ood'] / d['last_id_hi'])
        hi = float(d['last_ood'] / d['last_id_lo'])
        if (abs(lo - d['doc_last_ratio'][0]) > 1e-3
                or abs(hi - d['doc_last_ratio'][1]) > 1e-3):
            raise AssertionError(
                '%s: last-epoch OOD/ID ratio range (%.3f, %.3f) does not '
                'reproduce the document range %s'
                % (case, lo, hi, d['doc_last_ratio']))
        checks.append(dict(case=case, ratio_worst_abs=worst,
                           spread_factor=round(spread, 3),
                           last_ratio_lo=round(lo, 4),
                           last_ratio_hi=round(hi, 4)))
    if not os.path.exists(UQ_DOC):
        raise AssertionError('source document missing: %s' % UQ_DOC)
    return checks


# ---------------------------------------------------------------------------
# FIGURE 1 -- the GP epistemic variance is a null
# ---------------------------------------------------------------------------
def vgp_null_figure(out_name='uq_gp_variance_null.png'):
    S.apply_style()
    rec = {'figure': out_name, 'source': UQ_DOC,
           'consistency': _check_doc(), 'panels': []}

    fig, axs = plt.subplots(
        1, 3, figsize=(4.05 * 2 + 3.2, 4.0),
        gridspec_kw=dict(width_ratios=[1.0, 1.0, 0.78]))

    for ax, case in zip(axs[:2], ['Circular island', 'Coastal cape']):
        d = VGP[case]
        names = [r[0] for r in d['rows']]
        v = np.array([r[1] for r in d['rows']], float)
        ood = np.array([r[2] for r in d['rows']], bool)
        ratio = v / d['outputscale']
        y = np.arange(len(names))[::-1]

        lo, hi = ratio[~ood].min(), ratio[~ood].max()
        ax.axvspan(lo, hi, color=C_IND, alpha=0.12, lw=0, zorder=1)
        ax.axvline(float(np.median(ratio[~ood])), color=C_IND, ls='--',
                   lw=1.0, zorder=2)

        ax.plot(ratio[~ood], y[~ood], 'o', color=C_IND, ms=6.0, zorder=4)
        ax.plot(ratio[ood], y[ood], 's', mfc='none', mec=C_OOD, mew=1.8,
                ms=8.0, zorder=5)

        ax.set_xscale('log')
        ax.set_xlim(3e-3, 1.0)
        # one empty slot below the last member: it carries the legend and
        # keeps it clear of the out-of-distribution marker
        ax.set_ylim(-1.8, len(names) - 0.3)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=S.FS_TICK * FS)
        ax.set_xlabel(r'$v_{\mathrm{GP}} \, / \, \mathrm{outputscale}$',
                      fontsize=S.FS_LABEL * FS, labelpad=2)
        ax.tick_params(labelsize=S.FS_TICK * FS)
        ax.grid(alpha=0.25, lw=0.5, axis='x')
        ax.set_title(case, fontsize=S.FS_TITLE * FS)

        rec['panels'].append(dict(
            case=case, members=names,
            v_gp_median=[float(x) for x in v],
            v_gp_over_outputscale=[round(float(x), 6) for x in ratio],
            out_of_distribution=[bool(b) for b in ood],
            outputscale=float(d['outputscale']), noise=float(d['noise']),
            px_per_frame=int(d['px_per_frame'])))

    # ---- third panel: the in-distribution scatter, and its collapse ----
    # Colour here means GEOMETRY, so it must not reuse the in/out palette of
    # the two panels beside it: both curves are neutral grey and separate by
    # marker.  Only the in-distribution spread is drawn -- where the OOD
    # member falls at each checkpoint is already the message of panels 1-2
    # and is recorded below rather than crowded onto this axis.
    ax = axs[2]
    xs = np.array([0.0, 1.0])
    for case, col, mk in [('Circular island', '0.20', 'o'),
                          ('Coastal cape', '0.58', '^')]:
        d = VGP[case]
        v = np.array([r[1] for r in d['rows']], float)
        ood = np.array([r[2] for r in d['rows']], bool)
        spread = np.array([float(v[~ood].max() / v[~ood].min()),
                           float(d['last_id_hi'] / d['last_id_lo'])])
        ax.plot(xs, spread, mk + '-', color=col, ms=6.0, lw=1.5, zorder=4)
        rec['panels'].append(dict(
            case=case, quantity='in-distribution spread factor of v_GP',
            id_spread_factor=[float(spread[0]), float(spread[1])],
            ood_over_smallest_id=[float(v[ood][0] / v[~ood].min()),
                                  float(d['last_ood'] / d['last_id_lo'])],
            checkpoint=['epoch 1 of 100 (selected)', 'epoch 100 (last)']))

    ax.axhline(1.0, color='k', ls='--', lw=1.0, zorder=2)
    ax.set_yscale('log')
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0.85, 90.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(['1', '100'])
    ax.set_xlabel('epochs of kernel training', fontsize=S.FS_LABEL * FS,
                  labelpad=2)
    ax.set_ylabel(r'$\max / \min$ over members',
                  fontsize=S.FS_LABEL * FS)
    ax.tick_params(labelsize=S.FS_TICK * FS)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_title('In-distribution spread', fontsize=S.FS_TITLE * FS)
    ax.legend(handles=[
        Line2D([], [], color='0.20', marker='o', lw=1.5, ms=6.0,
               label='Circular island'),
        Line2D([], [], color='0.58', marker='^', lw=1.5, ms=6.0,
               label='Coastal cape')],
        loc='upper right', frameon=False,
        fontsize=S.FS_LEGEND * FS * 0.95, handlelength=1.5,
        labelspacing=0.22, handletextpad=0.5, borderaxespad=0.3)

    handles = [
        Line2D([], [], color=C_IND, marker='o', ls='none', ms=6.0,
               label='in distribution'),
        Line2D([], [], color=C_OOD, marker='s', ls='none', mfc='none',
               mew=1.8, ms=8.0, label='out of distribution'),
    ]
    axs[0].legend(handles=handles, loc='lower right', frameon=False,
                  fontsize=S.FS_LEGEND * FS * 0.95, handlelength=1.2,
                  labelspacing=0.22, handletextpad=0.5, borderaxespad=0.3)
    fig.tight_layout()
    p = os.path.join(FIGS, out_name)
    fig.savefig(p, dpi=220, facecolor='white')
    plt.close(fig)
    rec['written'] = p
    return rec


# ---------------------------------------------------------------------------
# FIGURE 2 -- conformal coverage against the calibration-set size
# ---------------------------------------------------------------------------
def _conformal_index(n, alpha):
    """The split-conformal order statistic, ceil((n+1)(1-alpha)), and
    whether the calibration set is large enough to contain it."""
    k = np.ceil((n + 1.0) * (1.0 - alpha))
    return np.minimum(k, n), k <= n


def conformal_figure(out_name='uq_conformal_coverage.png'):
    S.apply_style()
    rec = {'figure': out_name, 'stage': STAGE, 'gates': []}

    fig, axs = plt.subplots(1, 2, figsize=(4.05 * 2, 4.0))

    # ---- left: what each calibration-set size can promise --------------
    ax = axs[0]
    lv = np.linspace(0.80, 0.9995, 4000)
    seen = {}
    for gate, scored, csvname, sub in GATES:
        g = np.load(os.path.join(STAGE, gate), allow_pickle=True)
        n = int(np.asarray(g['cal_scores'], float).size)
        if n in seen:
            continue
        k, ok = _conformal_index(n, 1.0 - lv)
        col = C_IND if n > 10 else C_OOD
        ax.plot(lv, k / n, '-', color=col, lw=1.6, zorder=4)
        floor = 1.0 - 1.0 / (n + 1.0)
        ax.plot([floor], [1.0], 'o', color=col, ms=5.0, zorder=6)
        # Shade only where the REQUESTED level of this study, alpha = 0.05,
        # is already past the floor: that is the statement the panel makes,
        # and shading every set's own unreachable tail would just tint the
        # right edge of the axis twice.
        if floor < 0.95:
            ax.axvspan(floor, 1.0, color=col, alpha=0.12, lw=0, zorder=1)
        seen[n] = floor
    ax.axvline(0.95, color='k', ls='--', lw=1.0, zorder=3)
    ax.set_xlim(0.80, 1.0)
    ax.set_ylim(0.795, 1.02)
    ax.set_xlabel(r'requested $1-\alpha$', fontsize=S.FS_LABEL * FS,
                  labelpad=2)
    ax.set_ylabel('attainable calibration coverage',
                  fontsize=S.FS_LABEL * FS)
    ax.tick_params(labelsize=S.FS_TICK * FS)
    ax.grid(alpha=0.25, lw=0.5)

    handles = [Line2D([], [], color=C_IND, lw=1.6, label=r'$n = 44$'),
               Line2D([], [], color=C_OOD, lw=1.6, label=r'$n = 10$'),
               Line2D([], [], color='k', ls='--', lw=1.0,
                      label=r'$\alpha = 0.05$'),
               Line2D([], [], color='k', marker='o', ls='none', ms=5.0,
                      label=r'$\alpha_{\min} = 1/(n+1)$')]
    ax.legend(handles=handles, loc='lower left', frameon=False,
              fontsize=S.FS_LEGEND * FS * 0.95, handlelength=1.5,
              labelspacing=0.22, handletextpad=0.5, borderaxespad=0.3)

    # ---- right: what each threshold choice flags -----------------------
    axr = axs[1]
    xs = np.arange(len(GATES))
    w = 0.26
    series = {'implemented': [], 'order statistic': [], 're-cut': []}
    for i, (gate, scored, csvname, sub) in enumerate(GATES):
        g = np.load(os.path.join(STAGE, gate), allow_pickle=True)
        o = np.load(os.path.join(STAGE, scored), allow_pickle=True)
        cal = np.sort(np.asarray(g['cal_scores'], float).ravel())
        ood = np.asarray(o['scores'], float).ravel()
        n = cal.size
        alpha = float(g['alpha'])
        k, ok = _conformal_index(n, alpha)
        thr_impl = float(g['threshold_conformal'])
        thr_k = float(cal[int(k) - 1])
        thr_recut = float(g['threshold_empirical'])
        fr = {'implemented': float((ood > thr_impl).mean()),
              'order statistic': float((ood > thr_k).mean()),
              're-cut': float((ood > thr_recut).mean())}
        for key in series:
            series[key].append(fr[key])

        with io.open(os.path.join(STAGE, csvname), encoding='utf-8') as fh:
            row = next(csv.DictReader(fh))
        # CHECK, not source (L004): the flag rates recomputed from the
        # stored vectors must reproduce the gate pipeline's own record.
        for key, recorded in (('implemented', float(row['flagrate_old'])),
                              ('re-cut', float(row['flagrate_new']))):
            if abs(fr[key] - recorded) > 1e-6:
                raise AssertionError(
                    '%s: recomputed %s flag rate %.6f does not reproduce the '
                    'recorded %.6f' % (sub, key, fr[key], recorded))

        rec['gates'].append(dict(
            gate=gate, scores=scored, case=sub, n_cal=n, n_ood=int(ood.size),
            alpha=alpha, alpha_min=float(g['alpha_min']),
            guarantee_valid=bool(g['guarantee_valid']),
            conformal_index=int(k), index_fits=bool(ok),
            threshold_implemented=thr_impl,
            threshold_order_statistic=thr_k,
            threshold_recut=thr_recut,
            cal_max=float(cal.max()),
            implemented_is_cal_max=bool(np.isclose(thr_impl, cal.max())),
            flag_rate=fr,
            auroc_recorded=float(row['auroc'])))

    for j, (key, col, hatch) in enumerate([
            ('implemented', C_IND, None),
            ('order statistic', C_ALT, None),
            ('re-cut', C_OOD, None)]):
        axr.bar(xs + (j - 1) * w, series[key], width=w, color=col,
                alpha=0.85, edgecolor=col, lw=0.7, hatch=hatch, zorder=3)
    axr.set_xticks(xs)
    axr.set_xticklabels(['Island', 'Cape', 'Submarine'],
                        fontsize=S.FS_TICK * FS)
    axr.set_ylim(0.0, 1.08)
    axr.set_ylabel('fraction of windows flagged',
                   fontsize=S.FS_LABEL * FS)
    axr.tick_params(labelsize=S.FS_TICK * FS)
    axr.grid(alpha=0.25, lw=0.5, axis='y')
    handles = [Patch(fc=C_IND, ec=C_IND, alpha=0.85,
                     label=r'threshold, $\max$ of calibration'),
               Patch(fc=C_ALT, ec=C_ALT, alpha=0.85,
                     label=r'threshold, $\lceil (n+1)(1-\alpha)\rceil$'),
               Patch(fc=C_OOD, ec=C_OOD, alpha=0.85,
                     label='threshold, re-cut')]
    axr.legend(handles=handles, loc='upper left', frameon=False,
               fontsize=S.FS_LEGEND * FS * 0.95, handlelength=1.3,
               labelspacing=0.22, handletextpad=0.5, borderaxespad=0.3)

    fig.tight_layout()
    p = os.path.join(FIGS, out_name)
    fig.savefig(p, dpi=220, facecolor='white')
    plt.close(fig)
    rec['written'] = p
    return rec


def main():
    os.makedirs(FIGS, exist_ok=True)
    rec = {'gp_variance_null': vgp_null_figure(),
           'conformal_coverage': conformal_figure()}
    with io.open(os.path.join(HERE, 'rec_uq_epistemic.json'), 'w',
                 encoding='utf-8') as fh:
        fh.write(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec, indent=1, default=float))


if __name__ == '__main__':
    main()
