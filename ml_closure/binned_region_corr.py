"""binned_region_corr.py -- region-bin kurtosis correlations.

Sanaa's request 2026-08-17: compute kurtosis correlations aggregated by
REGION and BIN (sigma_loc binning structure), with three ensemble members.

STRUCTURE:
  The domain is partitioned into 3 regions (body, formation, rest) via the
  obstacle's x-relative coordinate. Within each region, pixels are binned
  into 24 uniform bins along the region-relative coordinate (sigc in [0, 1)).
  This binning is EXACTLY the one sigma_loc uses (L004: never re-derive).

QUANTITIES (per region, per bin):
  kurt_t(omega_bar)     — static kurtosis over t > 30 (temporal_moments)
  kurt_t(Pi)            — static kurtosis over t > 30
  rms_t(Pi)             — static RMS over t > 30

CORRELATIONS (Pearson and Spearman, two pairs):
  1. corr(kurt_omega, kurt_Pi)
  2. corr(kurt_omega, rms_Pi)

FIGURES (one per member, two panels side-by-side):
  panel 1: correlation 1 (kurt_omega vs kurt_Pi) vs bin, by region
  panel 2: correlation 2 (kurt_omega vs rms_Pi) vs bin, by region
  Spearman correlations drawn as lines; region colours distinct, legend inside.
  y-limits [-1, 1], horizontal zero reference line, bold text (arm_palette),
  220 dpi, max 2 decimals, titles only (no on-canvas annotations).

BINNING & POPULATION:
  bin_idx = floor(sigc * 24), where sigc ∈ [0, 1) per region.
  Guard: bins with < 30 valid pixels (after variance mask) → NaN, gaps in plot.
  Report: min/median bin population per region.

FUNCTIONS FROM dataset_piff (L004 compliance):
  RunData loads region and sigc from the PIPELINE's own code path
  (lines 337-373 in dataset_piff.py: region boundaries, region-relative
  coordinates, dealias/sponge consistency). The 'model' conf block must have
  use_region_sigma: true to compute them (default false).

OUTPUT:
  bincorr_<member>.png  — figure
  bincorr_<member>.json — metadata (region × bin × corr types × n)

MEMBERS: FPC-ou, FPCape-tel, FPSub-sail_3900

Run (ORCD, from ml_closure -- tool_cpu_orcd.sbatch convention):
    sbatch -J bincorr scripts/orcd/tool_cpu_orcd.sbatch binned_region_corr.py \
        --run-dirs /home/sanaamz/qg-data/SGS_closure_ensemble_noreflection/FPC-ou \
                   /home/sanaamz/qg-data/SGS_closure_ensemble_noreflection/FPCape-tel \
                   /home/sanaamz/qg-data/SGS_closure_ensemble_noreflection/FPSub-sail_3900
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
import moment_fields as mf  # arm_palette, temporal_moments

arm_palette = mf.arm_palette

# Minimal conf for RunData on the noreflection specg product, WITH region:
# use_region_sigma: true enables region/sigc computation (lines 337-373).
CONF = {
    'data': {
        'scale': 8,
        'variant': 'specg_jac32_dl15',
        'sdf_clip_D': 2.0,
        'sponge_thresh': 1.0e-2,
        'dealias_correct_pi': False,
        'target_lowk_boxcut': 0,
    },
    'zeta': {'re0': 3900.0, 're_scale': 1700.0, 'tshed_smooth': 2.992},
    'model': {
        'use_region_sigma': True,  # CRITICAL: enables region/sigc
        'region_x_bounds_D': [-1.5, 1.5, 6.0],  # default body, formation, rest
    },
}

VAR_GUARD_REL = mf.VAR_GUARD_REL  # 1e-12
N_BINS = 24
MIN_POP = 30  # minimum pixels per bin to compute correlation
DPI = mf.DPI  # 220
PCTL = mf.PCTL  # 99
REGION_NAMES = ['body', 'formation', 'rest']
REGION_COLORS = ['#d7191c', '#2b83ba', '#fdae61']  # distinct, perceptually ordered


def _fmt(v, _pos=None):
    return arm_palette.texnum(v)


def compute_static_moments(r, t_min):
    """Load static kurtosis and RMS fields (same as moment_fields.py).

    Args:
        r: RunData
        t_min: time threshold (t > t_min)

    Returns:
        (kurt_omega, kurt_pi, rms_pi, fluid_mask)
    """
    sel = r.times > t_min
    if not sel.any():
        raise ValueError(f'{r.name}: no frames with t > {t_min}')

    fluid = r.chi_obs <= 0.5

    # Temporal moments on fluid population (same guards as moment_fields.py)
    _, _, kurt_om, _ = mf.temporal_moments(r.omega[sel], fluid)
    _, _, kurt_pi, _ = mf.temporal_moments(r.pi[sel], fluid)

    # RMS of Pi
    pi_sel = r.pi[sel].astype(np.float64)
    rms_pi = np.sqrt(np.mean(pi_sel ** 2, axis=0))

    return kurt_om, kurt_pi, rms_pi, fluid


def bin_by_region_and_coordinate(r, region_plane, sigc_plane):
    """Assign each pixel to (region_id, bin_idx).

    Args:
        r: RunData
        region_plane: (Ny, Nx) int8 with values 0/1/2
        sigc_plane: (Ny, Nx) float32 with values in [0, 1)

    Returns:
        bin_ids: (Ny, Nx) int32, unique identifier = region_id * 100 + bin_idx
                 (allows fast lookup). -1 = out of domain.
    """
    bin_ids = np.full((r.Ny, r.Nx), -1, dtype=np.int32)

    # Ensure region and sigc are valid
    if not hasattr(r, 'region') or r.region is None:
        raise ValueError(f'{r.name}: region not computed. Check conf model.use_region_sigma.')
    if not hasattr(r, 'sigc') or r.sigc is None:
        raise ValueError(f'{r.name}: sigc not computed. Check conf model.use_region_sigma.')

    reg = r.region.astype(np.int32)
    sig = np.clip(r.sigc.astype(np.float64), 0.0, 0.999999)  # clip to [0, 1)

    for iy in range(r.Ny):
        for ix in range(r.Nx):
            if reg[iy, ix] >= 0 and reg[iy, ix] < 3:
                bin_idx = int(sig[iy, ix] * N_BINS)
                bin_id = int(reg[iy, ix]) * 100 + bin_idx
                bin_ids[iy, ix] = bin_id

    return bin_ids


def compute_bin_correlations(kurt_om, kurt_pi, rms_pi, fluid_mask, bin_ids):
    """Compute Pearson and Spearman correlations per (region, bin).

    Args:
        kurt_om, kurt_pi, rms_pi: (Ny, Nx) float arrays
        fluid_mask: (Ny, Nx) bool
        bin_ids: (Ny, Nx) int32

    Returns:
        dict: {(region_id, bin_idx): {'n': int, 'corr_ko_kp_pearson': float,
                                      'corr_ko_kp_spearman': float,
                                      'corr_ko_rp_pearson': float,
                                      'corr_ko_rp_spearman': float}}
    """
    results = {}

    # Flatten and gather valid data
    ky, kx = np.where(fluid_mask & (bin_ids >= 0))
    if len(ky) == 0:
        raise ValueError('no fluid pixels found')

    for yi, xi in zip(ky, kx):
        bin_id = bin_ids[yi, xi]
        reg_id = bin_id // 100
        bin_idx = bin_id % 100

        key = (int(reg_id), int(bin_idx))
        if key not in results:
            results[key] = {
                'ko_vals': [],  # kurt_omega
                'kp_vals': [],  # kurt_pi
                'rp_vals': [],  # rms_pi
            }

        ko = kurt_om[yi, xi]
        kp = kurt_pi[yi, xi]
        rp = rms_pi[yi, xi]

        if np.isfinite(ko) and np.isfinite(kp) and np.isfinite(rp):
            results[key]['ko_vals'].append(ko)
            results[key]['kp_vals'].append(kp)
            results[key]['rp_vals'].append(rp)

    # Compute correlations
    corr_data = {}
    for (reg_id, bin_idx), data in results.items():
        n = len(data['ko_vals'])
        if n < MIN_POP:
            corr_data[(reg_id, bin_idx)] = {
                'n': n,
                'corr_ko_kp_pearson': np.nan,
                'corr_ko_kp_spearman': np.nan,
                'corr_ko_rp_pearson': np.nan,
                'corr_ko_rp_spearman': np.nan,
            }
            continue

        ko = np.array(data['ko_vals'], dtype=np.float64)
        kp = np.array(data['kp_vals'], dtype=np.float64)
        rp = np.array(data['rp_vals'], dtype=np.float64)

        try:
            p_ko_kp, _ = stats.pearsonr(ko, kp)
            s_ko_kp, _ = stats.spearmanr(ko, kp)
        except (ValueError, RuntimeError):
            p_ko_kp, s_ko_kp = np.nan, np.nan

        try:
            p_ko_rp, _ = stats.pearsonr(ko, rp)
            s_ko_rp, _ = stats.spearmanr(ko, rp)
        except (ValueError, RuntimeError):
            p_ko_rp, s_ko_rp = np.nan, np.nan

        corr_data[(reg_id, bin_idx)] = {
            'n': n,
            'corr_ko_kp_pearson': float(p_ko_kp),
            'corr_ko_kp_spearman': float(s_ko_kp),
            'corr_ko_rp_pearson': float(p_ko_rp),
            'corr_ko_rp_spearman': float(s_ko_rp),
        }

    return corr_data


def plot_correlations(member_name, corr_data, out_dir):
    """Create two-panel figure: corr vs bin, one line per region.

    Args:
        member_name: string
        corr_data: dict from compute_bin_correlations
        out_dir: output directory
    """
    arm_palette.apply_bold()

    # Organize data by region
    region_bins = {r: {} for r in range(3)}
    for (reg_id, bin_idx), datum in corr_data.items():
        region_bins[reg_id][bin_idx] = datum

    # Figure: 2 panels side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for panel_idx, (ax, corr_key) in enumerate([
        (axes[0], 'corr_ko_kp_spearman'),
        (axes[1], 'corr_ko_rp_spearman'),
    ]):
        for reg_id in range(3):
            bins = sorted(region_bins[reg_id].keys())
            corrs = [region_bins[reg_id][b].get(corr_key, np.nan) for b in bins]
            pops = [region_bins[reg_id][b]['n'] for b in bins]

            # Mask bins with insufficient population
            corrs_plot = [c if p >= MIN_POP else np.nan for c, p in zip(corrs, pops)]

            ax.plot(bins, corrs_plot, marker='o', markersize=4,
                   label=REGION_NAMES[reg_id], color=REGION_COLORS[reg_id],
                   linewidth=1.5, alpha=0.8)

        ax.axhline(0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
        ax.set_xlim(-1, 24)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xlabel('bin', fontsize=10)
        ax.set_ylabel('Spearman ρ', fontsize=10)
        ax.grid(True, alpha=0.2)

        if panel_idx == 0:
            ax.set_title(r'$\rho($kurt$(\bar{\omega})$, kurt$(\Pi))$', fontsize=11)
        else:
            ax.set_title(r'$\rho($kurt$(\bar{\omega})$, rms$(\Pi))$', fontsize=11)

        if panel_idx == 0:
            ax.legend(loc='upper right', fontsize=9, framealpha=0.9)

    fig.suptitle(member_name, fontsize=12)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f'bincorr_{member_name}.png'
    with arm_palette.glyph_guard():
        fig.savefig(png, dpi=DPI, bbox_inches='tight')
    plt.close(fig)

    return png


def process_member(run_dir, t_min, out_dir):
    """Compute and plot region-bin correlations.

    Args:
        run_dir: path to SGS member directory
        t_min: time threshold (t > t_min)
        out_dir: output directory

    Returns:
        dict with metadata
    """
    r = RunData(run_dir, CONF)
    print(f'[binned_region_corr] {r.name}: loading and computing moments...')

    # Load static moments
    kurt_om, kurt_pi, rms_pi, fluid = compute_static_moments(r, t_min)

    # Bin by region and coordinate
    bin_ids = bin_by_region_and_coordinate(r, r.region, r.sigc)

    # Compute correlations
    print(f'[binned_region_corr] {r.name}: computing correlations...')
    corr_data = compute_bin_correlations(kurt_om, kurt_pi, rms_pi, fluid, bin_ids)

    # Aggregate stats per region
    region_stats = {}
    for reg_id in range(3):
        pops = [v['n'] for (r, b), v in corr_data.items() if r == reg_id]
        if pops:
            region_stats[REGION_NAMES[reg_id]] = {
                'n_bins_total': N_BINS,
                'n_bins_populated': len([p for p in pops if p > 0]),
                'min_bin_pop': int(min(pops)) if pops else None,
                'median_bin_pop': int(np.median(pops)) if pops else None,
                'max_bin_pop': int(max(pops)) if pops else None,
            }

    # Plot
    print(f'[binned_region_corr] {r.name}: creating figure...')
    png = plot_correlations(r.name, corr_data, Path(out_dir))

    # Serialize
    out_path = Path(out_dir) / f'bincorr_{r.name}.json'
    rec = {
        'member': r.name,
        'loader': 'dataset_piff.RunData (region/sigc from model.use_region_sigma)',
        'region_bounds_D': CONF['model']['region_x_bounds_D'],
        'region_names': REGION_NAMES,
        'n_bins': N_BINS,
        'bin_min_population': MIN_POP,
        't_filter': f't > {t_min}',
        'moments_method': 'temporal (scipy.stats.kurtosis FISHER EXCESS, '
                         'var/rms as stored)',
        'correlation_methods': ['Pearson', 'Spearman'],
        'figure_drawn': 'Spearman (ρ)',
        'region_stats': region_stats,
        'bin_data': {
            f'{r}_{b}': {
                'region': REGION_NAMES[r],
                'bin': b,
                'n': v['n'],
                'corr_ko_kp_pearson': v['corr_ko_kp_pearson'],
                'corr_ko_kp_spearman': v['corr_ko_kp_spearman'],
                'corr_ko_rp_pearson': v['corr_ko_rp_pearson'],
                'corr_ko_rp_spearman': v['corr_ko_rp_spearman'],
            }
            for (r, b), v in sorted(corr_data.items())
        },
    }
    out_path.write_text(json.dumps(rec, indent=2))

    print(f'[binned_region_corr] {r.name}: done -> {png}')
    return rec


def main():
    ap = argparse.ArgumentParser(description='region-bin kurtosis correlations')
    ap.add_argument('--run-dirs', nargs='+', required=True)
    ap.add_argument('--t-min', type=float, default=30.0)
    ap.add_argument('--out-dir', default='moment_fields_out')
    args = ap.parse_args()
    out = Path(args.out_dir)
    for rd in args.run_dirs:
        process_member(rd, float(args.t_min), out)
    print('[binned_region_corr] ALL DONE')


if __name__ == '__main__':
    main()
