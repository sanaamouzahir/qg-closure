"""moment_fields.py -- per-pixel temporal-moment fields of omega_bar and Pi.

Sanaa's request 2026-08-16: for chosen ensemble members, a 6-panel figure
(2x3) of per-pixel TEMPORAL moments over frames with t > 30:

    row 1: mean_t(omega_bar) | var_t(omega_bar) | kurt_t(omega_bar)
    row 2: mean_t(Pi)        | var_t(Pi)        | kurt_t(Pi)

CONVENTIONS (all inherited, none guessed -- L004):
  * Loading goes THROUGH dataset_piff.RunData, so omega_bar / pi_ff /
    times / chi_obs_bar come out in the training pipeline's own convention
    (manifest-validated shapes, U-table cross-check). Fields are the RAW
    stored physical fields: RunData applies no normalization at load
    (normalize_fields runs at crop time, which we never call), and with
    dealias_correct_pi=false / target_lowk_boxcut=0 the Pi returned is the
    stored pi_ff of the specg_jac32_dl15 product, untouched.
  * POPULATION (L001): moments are computed on ALL grid pixels (sponge and
    upstream included); the obstacle interior (chi_obs_bar > 0.5) is
    BLANKED IN DISPLAY ONLY, exactly like the other field figures. Colour
    limits are robust percentiles over the FLUID pixels (chi <= 0.5).
  * KURTOSIS: scipy.stats.kurtosis default = FISHER EXCESS (Gaussian -> 0),
    biased estimator (bias=True default), over the time axis. Pixels with
    var < 1e-12 * (mean fluid variance) are masked NaN before display
    (near-zero-variance kurtosis blow-up guard); the count is recorded.
  * var is the population variance (ddof=0, np.var default).
  * Style: arm_palette.apply_bold() (all text bold, the one definition),
    bwr with a 257-level LUT for signed fields (mean panels) and for excess
    kurtosis (centred at 0), viridis for variance; aspect-preserving
    centred fit; colourbar numbers through arm_palette.num (<= 2 decimals).
    No on-canvas annotations beyond panel titles (no-unrequested-plot-text
    ruling); the kurtosis definition and all limits go to the JSON record.

Outputs per member: <out-dir>/moments_<member>.png (~220 dpi) and
<out-dir>/moments_<member>.json (the figure record).

Run (ORCD, from ml_closure -- tool_cpu_orcd.sbatch convention):
    sbatch -J moments scripts/orcd/tool_cpu_orcd.sbatch moment_fields.py \
        --run-dirs /home/sanaamz/qg-data/SGS_closure_ensemble_noreflection/FPC-ou ...
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy import stats

from dataset_piff import RunData

try:
    import arm_palette
except ImportError:                     # in-repo run: palette lives in analysis/
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                           / 'analysis' / 'paper_plots'))
    import arm_palette

# Minimal conf for RunData on the noreflection specg product. Values are
# the ones every conf_piff_nr_*_v4.yaml carries (variant/scale/sdf_clip_D/
# sponge_thresh/zeta); zeta feeds only the conditioning coordinate, which
# this script never uses. No 'model' block => no derived feature planes.
CONF = {
    'data': {
        'scale': 8,
        'variant': 'specg_jac32_dl15',
        'sdf_clip_D': 2.0,
        'sponge_thresh': 1.0e-2,
        # raw-physics ruling for this figure: NO target corrections
        'dealias_correct_pi': False,
        'target_lowk_boxcut': 0,
    },
    'zeta': {'re0': 3900.0, 're_scale': 1700.0, 'tshed_smooth': 2.992},
}

VAR_GUARD_REL = 1e-12       # kurtosis mask: var < VAR_GUARD_REL * mean fluid var
PCTL = 99.0                 # robust colour-limit percentile
DPI = 220


def temporal_moments(field, fluid):
    """mean/var/kurt over axis 0 (time), float64, with the variance guard.

    Returns (mean, var, kurt, n_var_masked). kurt is Fisher EXCESS
    (scipy.stats.kurtosis default), NaN where the guard fires or the
    estimate is non-finite (L016a: isfinite, never truthiness).
    """
    x = field.astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError('non-finite samples in the field stack -- refusing '
                         'to fold NaNs into moments silently')
    mean = x.mean(axis=0)
    var = x.var(axis=0)                                 # ddof=0
    kurt = stats.kurtosis(x, axis=0, fisher=True, bias=True)
    scale = float(var[fluid].mean())
    guard = var < VAR_GUARD_REL * scale
    bad = guard | ~np.isfinite(kurt)
    kurt = np.where(bad, np.nan, kurt)
    return mean, var, kurt, int(bad.sum())


def _fmt(v, _pos=None):
    return arm_palette.texnum(v)


def panel(ax, arr, chi, extent, cmap, vmin, vmax, title):
    a = np.where(chi > 0.5, np.nan, arr)                # display blank only
    import copy as _copy
    cm = _copy.copy(plt.get_cmap(cmap, 257))            # 257: exact-white centre
    cm.set_bad('0.75')
    im = ax.imshow(a, origin='lower', extent=extent, cmap=cm,
                   vmin=vmin, vmax=vmax, aspect='equal',
                   interpolation='nearest')
    ax.set_title(title, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(_fmt))
    cb.ax.tick_params(labelsize=7)
    return im


def limits_signed(arr, fluid):
    v = float(np.nanpercentile(np.abs(arr[fluid]), PCTL))
    return -v, v


def limits_seq(arr, fluid):
    return 0.0, float(np.nanpercentile(arr[fluid], PCTL))


def process_member(run_dir, t_min, out_dir):
    r = RunData(run_dir, CONF)
    sel = r.times > t_min
    if not sel.any():
        raise ValueError(f'{r.name}: no frames with t > {t_min}')
    times = r.times[sel]
    fluid = r.chi_obs <= 0.5
    extent = [0.0, r.Lx, 0.0, r.Ly]

    om_m, om_v, om_k, om_nmask = temporal_moments(r.omega[sel], fluid)
    pi_m, pi_v, pi_k, pi_nmask = temporal_moments(r.pi[sel], fluid)

    spec = [  # (array, cmap, limit fn, title)
        (om_m, 'bwr',     limits_signed, r'$\mathrm{mean}_t(\bar{\omega})$'),
        (om_v, 'viridis', limits_seq,    r'$\mathrm{var}_t(\bar{\omega})$'),
        (om_k, 'bwr',     limits_signed, r'$\mathrm{kurt}_t(\bar{\omega})$'),
        (pi_m, 'bwr',     limits_signed, r'$\mathrm{mean}_t(\Pi)$'),
        (pi_v, 'viridis', limits_seq,    r'$\mathrm{var}_t(\Pi)$'),
        (pi_k, 'bwr',     limits_signed, r'$\mathrm{kurt}_t(\Pi)$'),
    ]

    arm_palette.apply_bold()
    ar = r.Ny / r.Nx
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 13.5 / 3 * 2 * ar * 1.12))
    clims = []
    for ax, (arr, cmap, limfn, title) in zip(axes.ravel(), spec):
        vmin, vmax = limfn(arr, fluid & np.isfinite(arr))
        clims.append([vmin, vmax])
        panel(ax, arr, r.chi_obs, extent, cmap, vmin, vmax, title)
    fig.suptitle(r.name, fontsize=13)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f'moments_{r.name}.png'
    with arm_palette.glyph_guard():
        fig.savefig(png, dpi=DPI, bbox_inches='tight')
    plt.close(fig)

    rec = {
        'member': r.name,
        'product': f'DNS_LES_s{r.scale}_{r.variant}.npz',
        'loader': 'dataset_piff.RunData (raw fields, no normalization, '
                  'no dealias correction, no low-k boxcut)',
        'units': 'stored physical solver units (omega_bar 1/time, '
                 'Pi = pi_ff as stored)',
        't_filter': f't > {t_min}',
        'frames_used': int(sel.sum()),
        'frames_total': int(r.T),
        't_span_used': [float(times[0]), float(times[-1])],
        'population': 'moments over ALL grid pixels (sponge/upstream '
                      'included); obstacle interior chi_obs_bar > 0.5 '
                      'blanked in display only; colour limits from fluid '
                      'pixels (chi <= 0.5)',
        'kurtosis_definition': 'scipy.stats.kurtosis default: FISHER EXCESS '
                               '(Gaussian -> 0), biased estimator, time axis',
        'variance_definition': 'population variance (ddof=0)',
        'var_guard': f'kurtosis masked where var < {VAR_GUARD_REL:g} * '
                     f'mean fluid variance (or non-finite)',
        'kurt_pixels_masked': {'omega': om_nmask, 'pi': pi_nmask},
        'n_pixels': int(r.Ny * r.Nx),
        'n_fluid_pixels': int(fluid.sum()),
        'clim_percentile': PCTL,
        'clims': {t: c for (_, _, _, t), c in zip(spec, clims)},
        'colormaps': 'mean: bwr 257-LUT symmetric; var: viridis; '
                     'excess kurtosis: bwr 257-LUT centred at 0',
        'dpi': DPI,
    }
    (out_dir / f'moments_{r.name}.json').write_text(json.dumps(rec, indent=2))
    print(f'[moment_fields] {r.name}: frames {rec["frames_used"]}/{rec["frames_total"]} '
          f't in [{times[0]:.2f}, {times[-1]:.2f}]  '
          f'kurt-masked omega={om_nmask} pi={pi_nmask}  -> {png}')
    return rec


def main():
    ap = argparse.ArgumentParser(description='per-pixel temporal moment fields')
    ap.add_argument('--run-dirs', nargs='+', required=True)
    ap.add_argument('--t-min', type=float, default=30.0)
    ap.add_argument('--out-dir', default='moment_fields_out')
    args = ap.parse_args()
    out = Path(args.out_dir)
    for rd in args.run_dirs:
        process_member(rd, float(args.t_min), out)
    print('[moment_fields] DONE')


if __name__ == '__main__':
    main()
