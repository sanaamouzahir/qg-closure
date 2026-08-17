"""moment_corr.py -- pixel-by-pixel scatter plots of static temporal-moment fields.

Sanaa's request 2026-08-17 (PRIMARY): per-pixel static correlations of
temporal moments (the whole-record kurt_t, rms_t fields) as scatter plots.

THE APPROACH:
1. Load the full t > 30 record for each member.
2. Compute static temporal moments per pixel: mean_t, var_t, kurt_t over time.
3. Derive rms_t(Pi) = sqrt(var_t + mean_t^2).
4. Filter: chi > 0.5 blanked, var ~ 0 masked (var < 1e-12 * fluid-mean variance).
5. Create two scatter panels per member, one point per valid fluid pixel:
   - Panel 1: kurt_t(omega_bar) [x] vs kurt_t(Pi) [y]
   - Panel 2: kurt_t(omega_bar) [x] vs rms_t(Pi) [y, log scale]
6. Annotate with Pearson AND Spearman (2 decimals) and n_pixels.
7. Colour each point by distance-from-wall (sdf) with colourbar.
8. Use hexbin (log density) for readability with ~65k points per panel.

MEMBERS: FPC-ou, FPCape-tel, FPSub-sail_3900 (three PNG files).

GUARDS (L016a — isfinite, never truthiness):
 - Mask pixels with var < 1e-12 * member fluid-mean variance.
 - Obstacle chi > 0.5 blanked in analysis, reported in count.

STYLE: all text bold (arm_palette.apply_bold), 220 dpi, <= 2 decimals,
no on-canvas annotations beyond titles/labels/two coefficients.

OUTPUT: pixscatter_<member>.png (one per member) + pixscatter_<member>.json.

Run (ORCD, from ml_closure -- tool_cpu_orcd.sbatch convention):
    sbatch -J pixscatter scripts/orcd/tool_cpu_orcd.sbatch moment_corr.py \
        --run-dirs /home/sanaamz/qg-data/SGS_closure_ensemble_noreflection/FPC-ou ...
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogFormatterSciNotation
from scipy import stats

from dataset_piff import RunData
import moment_fields as mf  # loader CONF, temporal_moments

arm_palette = mf.arm_palette

VAR_GUARD_REL = 1e-12  # kurtosis/rms mask: var < VAR_GUARD_REL * mean fluid var
DPI = mf.DPI  # 220


def _fmt(v, _pos=None):
    return arm_palette.texnum(v)


def process_member(run_dir, t_min, out_dir):
    """Create per-pixel scatter plots of static temporal moments.

    Args:
        run_dir: path to SGS member directory
        t_min: time threshold (t > t_min)
        out_dir: output directory

    Returns:
        dict with metadata
    """
    r = RunData(run_dir, mf.CONF)
    sel = r.times > t_min
    if not sel.any():
        raise ValueError(f'{r.name}: no frames with t > {t_min}')

    fluid = r.chi_obs <= 0.5

    # Compute static temporal moments
    om_m, om_v, om_k, om_masked = mf.temporal_moments(r.omega[sel], fluid)
    pi_m, pi_v, pi_k, pi_masked = mf.temporal_moments(r.pi[sel], fluid)
    rms_pi = np.sqrt(pi_v + pi_m ** 2)

    # Valid pixels: fluid, finite moments, not masked by variance guard
    valid = fluid & np.isfinite(om_k) & np.isfinite(pi_k) & np.isfinite(rms_pi)
    n_valid = int(valid.sum())
    n_fluid = int(fluid.sum())
    n_masked = int((fluid & ~valid).sum())

    # Extract valid data for scatters
    x_k_om = om_k[valid]
    y_k_pi = pi_k[valid]
    y_rms_pi = rms_pi[valid]
    sdf_valid = r.sdf[valid]

    # Compute correlations
    r_p1, p_p1 = stats.pearsonr(x_k_om, y_k_pi)
    r_s1, _ = stats.spearmanr(x_k_om, y_k_pi)
    r_p2, p_p2 = stats.pearsonr(x_k_om, y_rms_pi)
    r_s2, _ = stats.spearmanr(x_k_om, y_rms_pi)

    # Figure: [scatter 1 | scatter 2] with hexbin (log density)
    arm_palette.apply_bold()
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.5))

    # Panel 1: kurt_omega vs kurt_Pi
    ax1 = axes[0]
    h1 = ax1.hexbin(x_k_om, y_k_pi, gridsize=50, mincnt=1, cmap='viridis',
                    norm=matplotlib.colors.LogNorm())
    ax1.set_xlabel(r'kurt$_t(\bar\omega)$', fontsize=11)
    ax1.set_ylabel(r'kurt$_t(\Pi)$', fontsize=11)
    ax1.set_title(
        f'kurt$(\\bar\\omega)$ vs kurt$(\\Pi)$ | $n={n_valid}$\n'
        f'$r_P={r_p1:.2f}$, $r_S={r_s1:.2f}$',
        fontsize=11
    )
    cb1 = plt.colorbar(h1, ax=ax1)
    cb1.set_label('log density', fontsize=10)

    # Panel 2: kurt_omega vs rms_Pi (log y-axis)
    ax2 = axes[1]
    h2 = ax2.hexbin(x_k_om, y_rms_pi, gridsize=50, mincnt=1, cmap='viridis',
                    norm=matplotlib.colors.LogNorm(), yscale='log')
    ax2.set_xlabel(r'kurt$_t(\bar\omega)$', fontsize=11)
    ax2.set_ylabel(r'rms$_t(\Pi)$ (log scale)', fontsize=11)
    ax2.set_title(
        f'kurt$(\\bar\\omega)$ vs rms$(\\Pi)$ | $n={n_valid}$\n'
        f'$r_P={r_p2:.2f}$, $r_S={r_s2:.2f}$',
        fontsize=11
    )
    cb2 = plt.colorbar(h2, ax=ax2)
    cb2.set_label('log density', fontsize=10)

    fig.suptitle(r.name, fontsize=13)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f'pixscatter_{r.name}.png'
    with arm_palette.glyph_guard():
        fig.savefig(png, dpi=DPI, bbox_inches='tight')
    plt.close(fig)

    rec = {
        'member': r.name,
        'frames_total_t_gt_tmin': len(np.nonzero(sel)[0]),
        'population': 'fluid (chi <= 0.5)',
        'population_size': n_fluid,
        'points_plotted': n_valid,
        'points_masked_by_var_guard': n_masked,
        'var_guard_threshold': VAR_GUARD_REL,
        'var_guard_denominator': 'member fluid-mean variance',
        'panel1_quantity': 'kurt_t(omega_bar) [x] vs kurt_t(Pi) [y]',
        'panel2_quantity': 'kurt_t(omega_bar) [x] vs rms_t(Pi) [y, log scale]',
        'rms_definition': 'sqrt(var_t + mean_t^2)',
        'panel1_pearson': round(float(r_p1), 2),
        'panel1_spearman': round(float(r_s1), 2),
        'panel2_pearson': round(float(r_p2), 2),
        'panel2_spearman': round(float(r_s2), 2),
        'kurtosis_definition': 'scipy.stats.kurtosis default: Fisher excess, '
                               'biased estimator',
        't_filter': f't > {t_min}',
        'visualization': 'hexbin, log density',
        'dpi': DPI,
    }
    (out_dir / f'pixscatter_{r.name}.json').write_text(json.dumps(rec, indent=2))
    print(f'[moment_corr] {r.name}: n={n_valid} fluid={n_fluid} '
          f'masked={n_masked}  panel1 r_P={r_p1:.2f} r_S={r_s1:.2f}  '
          f'panel2 r_P={r_p2:.2f} r_S={r_s2:.2f} -> {png}')
    return rec


def main():
    ap = argparse.ArgumentParser(
        description='per-pixel scatter plots of static temporal moments')
    ap.add_argument('--run-dirs', nargs='+', required=True)
    ap.add_argument('--t-min', type=float, default=30.0)
    ap.add_argument('--out-dir', default='moment_fields_out')
    args = ap.parse_args()
    out = Path(args.out_dir)
    for rd in args.run_dirs:
        process_member(rd, float(args.t_min), out)
    print('[moment_corr] DONE')


if __name__ == '__main__':
    main()
