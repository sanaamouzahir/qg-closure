"""pp_uq_calibration.py -- the two CALIBRATION figures of the UQ section.

    uq_reliability.png     empirical against nominal coverage, before and
                           after calibration, globally and by region
    uq_spread_error.png    predicted sigma against realised |error|, both
                           as medians in deciles of the flow-sharpness
                           feature the noise prior is built on

WHY THESE EXIST (project lesson L006).  The closure's predictive sigma is
STRUCTURALLY over-estimated: the marginal likelihood inflates the noise
term to cover a leptokurtic residual, so sigma comes out too large
everywhere, in every fit.  Post-hoc calibration is therefore not optional
polish, it is a required pipeline stage, and reporting it means reporting
BOTH mean(z^2) ~ 1 AND a reliability diagram -- because a scale statistic
cannot see a shape error, and the shape is what is wrong here.

WHERE EVERY NUMBER COMES FROM.  Nothing on either canvas is recomputed
from fields (L004); every value is read from the artifact the pipeline
itself wrote beside the checkpoint:

  ml_closure/runs_piff/piff_fpc_gjs/   (circular island)
  ml_closure/runs_piff/piff_cape_gjs/  (coastal cape)
    recalibration_structural.yaml   coverage at 1,2,3 sigma BEFORE and
                                    AFTER the three-parameter structural
                                    recalibration, on the held-out half,
                                    plus the sharpness-decile medians of
                                    sigma (before, after) and of |error|
    conformal_calibration.yaml      coverage of the split-conformal
                                    quantiles at three nominal levels,
                                    globally and in each of ten strata

  ml_closure/yamls/jacobian_structural_sigma_final_models_eval/
    deep_diagnostics_{cylinder,cape}_jacobian_only_structural_sigma.yaml
                                    the same checkpoints' PER-MEMBER
                                    reliability at eight sigma levels and
                                    coverage by distance from the obstacle

POPULATION (L001), identical for every number drawn here.  Valid fluid
pixels of the closure's own training mask -- obstacle interior, sponge and
the upstream margin excluded -- on the validation time-window frames of
that geometry's modulation members, restricted to the HELD-OUT second half
t in [110, 120] wherever a fit was involved (the recalibration is fitted on
t in [100, 110) and every coverage number reported here is out of sample).
The per-member and per-region rows use the whole validation window.

CONSISTENCY CHECK BEFORE ANY VERDICT (L003).  The two artifacts overlap on
one quantity -- the coverage after recalibration and before conformal --
and `_check_consistency` refuses to draw unless they agree to 1e-5.  They
agree to 1e-6 on both geometries.

THE MODEL GENERATION, STATED.  These checkpoints are the final
jacobian-only structural-sigma models.  They are the same CNN-GP
architecture the paper describes, with the same sigma_loc target
normalisation and the same temporal split protocol, on the PREDECESSOR
data convention (scale 4).  The rollout products of the results section
are the later scale-8 build, for which no calibration artifact exists.
"""
import io
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402
import numpy as np                                             # noqa: E402
import yaml                                                    # noqa: E402
from matplotlib.lines import Line2D                            # noqa: E402
from matplotlib.patches import Patch                           # noqa: E402
from scipy.special import erf                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pp_style as S                                           # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
FIGS = os.path.join(ROOT, 'paper', 'sgs_ieee', 'figs')
RUNS = os.path.join(ROOT, 'ml_closure', 'runs_piff')
DEEP = os.path.join(ROOT, 'ml_closure', 'yamls',
                    'jacobian_structural_sigma_final_models_eval')

# (panel label, run directory, deep-diagnostics file)
CASES = [
    ('Circular island', 'piff_fpc_gjs',
     'deep_diagnostics_cylinder_jacobian_only_structural_sigma.yaml'),
    ('Coastal cape', 'piff_cape_gjs',
     'deep_diagnostics_cape_jacobian_only_structural_sigma.yaml'),
]

# The paper's names for the inlet histories, keyed by the ensemble member
# the artifact records.  Code-derived member names never reach a canvas.
MEMBER_NAME = {
    'FPC-const': 'constant', 'FPC-sine': 'sinusoidal',
    'FPC-ramp': 'ramped', 'FPC-ou': 'Ornstein-Uhlenbeck',
    'FPC-telS-A': 'telegraph',
    'FPCape-const': 'constant', 'FPCape-sine': 'sinusoidal',
    'FPCape-sine_Phalf': 'half-period sinusoidal',
    'FPCape-ramp': 'ramped', 'FPCape-ou': 'Ornstein-Uhlenbeck',
    'FPCape-tel': 'telegraph',
}

# k sigma levels of the per-member reliability curve (diagnose_piff.K_LEVELS)
K_LEVELS = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0])
# the three levels the calibration artifacts report, and their yaml keys
LVL_KEYS = ('68', '95', '99.7')

# Two populations, two calibration stages, one colour each.  Steel blue and
# orange are the pair the gate figure already spends, so a reader moving
# between the two UQ figures meets one colour system; the conformal stage
# takes a green that survives grey printing and the common forms of colour
# blindness against both.
C_RAW = '#2b6cb0'
C_RECAL = '#d95f02'
C_CONF = '#1b7837'
C_MEMBER = '0.62'

# This figure follows the gate figure's geometry -- panels 4.05 in wide,
# rendered at \columnwidth -- so every size is pp_style's ladder scaled by
# 4.05/3.1, which is what keeps text the same physical size on the page.
FS = 4.05 / 3.1


def nominal(k):
    """Central coverage of +-k sigma for a Gaussian."""
    return erf(np.asarray(k, float) / np.sqrt(2.0))


def _load(run, deep):
    d = {}
    with io.open(os.path.join(RUNS, run, 'recalibration_structural.yaml'),
                 encoding='utf-8') as fh:
        d['recal'] = yaml.safe_load(fh)
    with io.open(os.path.join(RUNS, run, 'conformal_calibration.yaml'),
                 encoding='utf-8') as fh:
        d['conf'] = yaml.safe_load(fh)
    with io.open(os.path.join(DEEP, deep), encoding='utf-8') as fh:
        d['deep'] = yaml.safe_load(fh)
    return d


def _check_consistency(d, label, tol=1e-5):
    """L003.  The recalibration artifact and the conformal artifact were
    written by different scripts on the same held-out half, and they
    overlap on ONE quantity: coverage after recalibration, before any
    conformal step.  If the two disagree they are not describing the same
    population and nothing here may be drawn."""
    th = d['recal']['test_half']
    worst = 0.0
    for j, key in enumerate(LVL_KEYS, start=1):
        a = float(th['cov%d_after' % j])
        b = float(d['conf']['coverage_test'][key]['global_recal_only'])
        worst = max(worst, abs(a - b))
    if worst > tol:
        raise AssertionError(
            'coverage after recalibration disagrees between the two '
            'artifacts for %s by %.2e (tolerance %.0e): the two are not on '
            'the same population, refusing to draw' % (label, worst, tol))
    return worst


# ---------------------------------------------------------------------------
# FIGURE 1 -- reliability
# ---------------------------------------------------------------------------
def reliability_figure(out_name='uq_reliability.png'):
    S.apply_style()
    rec = {'figure': out_name, 'panels': []}

    fig, axs = plt.subplots(2, len(CASES), figsize=(4.05 * len(CASES), 7.4))
    axs[1, 1].sharey(axs[1, 0])

    for col, (label, run, deep) in enumerate(CASES):
        d = _load(run, deep)
        worst = _check_consistency(d, label)
        th = d['recal']['test_half']
        cov = d['conf']['coverage_test']

        nom = np.array([float(cov[k]['nominal']) for k in LVL_KEYS])
        raw = np.array([float(th['cov%d_before' % j])
                        for j in range(1, 4)])
        recal = np.array([float(th['cov%d_after' % j])
                          for j in range(1, 4)])
        conf = np.array([float(cov[k]['global_conformal']) for k in LVL_KEYS])
        c_lo = np.array([min(p['conformal'] for p in cov[k]['per_stratum'])
                         for k in LVL_KEYS])
        c_hi = np.array([max(p['conformal'] for p in cov[k]['per_stratum'])
                         for k in LVL_KEYS])

        # ---- top row: reliability -------------------------------------
        ax = axs[0, col]
        ax.plot([0.15, 1.0], [0.15, 1.0], ls='--', lw=1.0, color='k',
                zorder=2)

        members = d['deep']['members']
        for m in members:
            ax.plot(nominal(K_LEVELS), np.asarray(m['reliability_emp'], float),
                    color=C_MEMBER, lw=0.7, alpha=0.9, zorder=3)

        ax.fill_between(nom, c_lo, c_hi, color=C_CONF, alpha=0.20, lw=0,
                        zorder=4)
        ax.plot(nom, raw, 'o-', color=C_RAW, ms=4.2, lw=1.4, zorder=6)
        ax.plot(nom, recal, 's-', color=C_RECAL, ms=4.2, lw=1.4, zorder=6)
        ax.plot(nom, conf, '^-', color=C_CONF, ms=4.6, lw=1.4, zorder=7)

        ax.set_xlim(0.15, 1.005)
        ax.set_ylim(0.15, 1.02)
        ax.set_xlabel('nominal coverage', fontsize=S.FS_LABEL * FS, labelpad=2)
        ax.tick_params(labelsize=S.FS_TICK * FS)
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_title(label, fontsize=S.FS_TITLE * FS)
        if col == 0:
            ax.set_ylabel('empirical coverage', fontsize=S.FS_LABEL * FS)

        # ---- bottom row: coverage by distance from the obstacle --------
        axb = axs[1, col]
        edges, ncat = None, 0
        for m in members:
            sb = m['sdf_bins']
            y = np.array([float(b['cov1']) for b in sb])
            ncat = y.size
            axb.plot(np.arange(1, ncat + 1), y, '-o', ms=3.4, lw=1.1,
                     color=C_MEMBER, alpha=0.95, zorder=3)
            edges = [b['d_hi_D'] for b in sb]
        axb.axhline(float(nom[0]), ls='--', lw=1.0, color='k', zorder=2)
        axb.set_xlim(0.6, ncat + 0.4)
        axb.set_ylim(0.62, 1.02)
        axb.set_xticks(np.arange(1, ncat + 1))
        axb.set_xticklabels(
            [('%g' % e if e < 1e6 else r'$\infty$') for e in edges])
        axb.set_xlabel(r'$d/D_{\chi}$', fontsize=S.FS_LABEL * FS, labelpad=2)
        axb.tick_params(labelsize=S.FS_TICK * FS)
        axb.grid(alpha=0.25, lw=0.5)
        if col == 0:
            axb.set_ylabel(r'empirical coverage at $1\sigma$',
                           fontsize=S.FS_LABEL * FS)

        rec['panels'].append(dict(
            case=label, run=run, deep=deep,
            consistency_worst_abs=float(worst),
            nominal=[round(float(v), 6) for v in nom],
            coverage_raw=[round(float(v), 6) for v in raw],
            coverage_recalibrated=[round(float(v), 6) for v in recal],
            coverage_conformal=[round(float(v), 6) for v in conf],
            conformal_per_stratum_lo=[round(float(v), 6) for v in c_lo],
            conformal_per_stratum_hi=[round(float(v), 6) for v in c_hi],
            n_strata=int(d['conf']['n_strata']),
            members=[m['member'] for m in members],
            member_display=[MEMBER_NAME.get(m['member'], m['member'])
                            for m in members],
            n_val_frames=[int(m['n_val_frames']) for m in members],
            n_pixels=[int(m['n_pixels']) for m in members],
            sdf_bin_hi_D=[float(e) for e in edges],
            fit_window=[float(v) for v in d['recal']['fit_window_t']],
            test_window=[float(v) for v in d['recal']['test_window_t']],
            s_a=float(d['recal']['s_a']), s_b=float(d['recal']['s_b']),
            tau_pv=float(d['recal']['tau_pv'])))

    handles = [
        Line2D([], [], color='k', ls='--', lw=1.0, label='ideal'),
        Line2D([], [], color=C_RAW, marker='o', ms=4.2, lw=1.4,
               label=r'$\sigma$ as fitted'),
        Line2D([], [], color=C_RECAL, marker='s', ms=4.2, lw=1.4,
               label=r'$\sigma$ recalibrated'),
        Line2D([], [], color=C_CONF, marker='^', ms=4.6, lw=1.4,
               label='conformal quantiles'),
        Patch(fc=C_CONF, ec='none', alpha=0.20, label='stratum range'),
        Line2D([], [], color=C_MEMBER, lw=0.7, label='one inlet history'),
    ]
    axs[0, 1].legend(handles=handles, loc='lower right', frameon=False,
                     fontsize=S.FS_LEGEND * FS * 0.92, handlelength=1.5,
                     labelspacing=0.22, handletextpad=0.45,
                     borderaxespad=0.25)
    fig.tight_layout()
    p = os.path.join(FIGS, out_name)
    fig.savefig(p, dpi=220, facecolor='white')
    plt.close(fig)
    rec['written'] = p
    return rec


# ---------------------------------------------------------------------------
# FIGURE 2 -- spread against error
# ---------------------------------------------------------------------------
def spread_error_figure(out_name='uq_spread_error.png'):
    S.apply_style()
    rec = {'figure': out_name, 'panels': []}

    fig, axs = plt.subplots(1, len(CASES), figsize=(4.05 * len(CASES), 4.0),
                            sharey=True)

    for ax, (label, run, deep) in zip(np.atleast_1d(axs), CASES):
        d = _load(run, deep)
        dec = d['recal']['test_half_gradient_deciles']
        s0 = np.asarray(dec['sigma_med_before'], float)
        s1 = np.asarray(dec['sigma_med_after'], float)
        e = np.asarray(dec['abserr_med'], float)
        x = np.arange(1, s0.size + 1)

        ax.semilogy(x, s0, 'o-', color=C_RAW, ms=4.0, lw=1.4, zorder=5)
        ax.semilogy(x, s1, 's-', color=C_RECAL, ms=4.0, lw=1.4, zorder=5)
        ax.semilogy(x, e, '^--', color='k', ms=4.4, lw=1.4, zorder=6)

        # The rank correlations the pipeline measured PIXELWISE against the
        # same abscissa, one per inlet history: sigma follows the sharpness
        # feature closely, the error it must forecast follows it weakly.
        members = d['deep']['members']
        rs = np.array([float(m['spearman_sigma_grad']) for m in members])
        re_ = np.array([float(m['spearman_abserr_grad']) for m in members])
        txt = (r'$\rho_s(\sigma) = %.2f$' % rs.mean() + '\n'
               + r'$\rho_s(|\Pi - \hat\Pi|) = %.2f$' % re_.mean())
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va='top', ha='left',
                fontsize=S.FS_LEGEND * FS,
                bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='0.6',
                          lw=0.6, alpha=0.9), zorder=8)

        ax.set_xlim(0.6, s0.size + 0.4)
        ax.set_xticks(x)
        ax.set_xlabel(r'decile of $|\nabla\bar\omega|$',
                      fontsize=S.FS_LABEL * FS, labelpad=2)
        ax.tick_params(labelsize=S.FS_TICK * FS)
        ax.grid(alpha=0.25, lw=0.5, which='both')
        ax.set_title(label, fontsize=S.FS_TITLE * FS)

        rec['panels'].append(dict(
            case=label, run=run,
            decile_upper_edge=[float(v) for v in dec['grad_feature_hi']],
            sigma_median_raw=[float(v) for v in s0],
            sigma_median_recalibrated=[float(v) for v in s1],
            abserr_median=[float(v) for v in e],
            ratio_sigma_over_abserr_raw=[round(float(a / b), 4)
                                         for a, b in zip(s0, e)],
            ratio_sigma_over_abserr_recal=[round(float(a / b), 4)
                                           for a, b in zip(s1, e)],
            spearman_sigma_vs_sharpness=[float(v) for v in rs],
            spearman_abserr_vs_sharpness=[float(v) for v in re_],
            spearman_sigma_mean=round(float(rs.mean()), 4),
            spearman_abserr_mean=round(float(re_.mean()), 4),
            sigma_dynamic_range=[float(m['sigma_dyn_range']) for m in members],
            abserr_dynamic_range=[float(m['abserr_dyn_range'])
                                  for m in members],
            members=[m['member'] for m in members],
            test_window=[float(v) for v in d['recal']['test_window_t']]))

    np.atleast_1d(axs)[0].set_ylabel(
        r'median value  ($\Pi\,D_{\chi}^{2}/U^{2}$)',
        fontsize=S.FS_LABEL * FS)
    handles = [
        Line2D([], [], color=C_RAW, marker='o', ms=4.0, lw=1.4,
               label=r'$\sigma$ as fitted'),
        Line2D([], [], color=C_RECAL, marker='s', ms=4.0, lw=1.4,
               label=r'$\sigma$ recalibrated'),
        Line2D([], [], color='k', marker='^', ls='--', ms=4.4, lw=1.4,
               label=r'$|\Pi - \hat\Pi|$'),
    ]
    np.atleast_1d(axs)[-1].legend(
        handles=handles, loc='center left', frameon=False,
        fontsize=S.FS_LEGEND * FS * 0.95, handlelength=1.6,
        labelspacing=0.24, handletextpad=0.5, borderaxespad=0.3)
    fig.tight_layout()
    p = os.path.join(FIGS, out_name)
    fig.savefig(p, dpi=220, facecolor='white')
    plt.close(fig)
    rec['written'] = p
    return rec


def main():
    os.makedirs(FIGS, exist_ok=True)
    rec = {'reliability': reliability_figure(),
           'spread_error': spread_error_figure()}
    with io.open(os.path.join(HERE, 'rec_uq_calibration.json'), 'w',
                 encoding='utf-8') as fh:
        fh.write(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec, indent=1, default=float))


if __name__ == '__main__':
    main()
