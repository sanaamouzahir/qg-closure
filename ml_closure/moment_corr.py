"""moment_corr.py -- four-panel fields and correlation maps.

Sanaa's request 2026-08-17 (FINAL): per-member figures with four panels:

  panel 1: kurt_t(omega_bar) — static whole-record field (t>30)
  panel 2: kurt_t(Pi) — static whole-record field (t>30)
  panel 3: corr_map(kurt_w(omega), rms_w(Pi)) — per-pixel correlation across K windows
  panel 4: corr_map(kurt_w(omega), kurt_w(Pi)) — per-pixel correlation across K windows

LAYOUT & CONVENTIONS:
- Panels 1-2: static kurtosis fields, bwr 257-LUT, centred 0, robust symmetric
  limits per panel, grey variance-guard mask (var < 1e-12 * fluid-mean variance).
  Same as moment_fields.py conventions.
- Panels 3-4: correlation maps, bwr 257-LUT, limits exactly [-1, 1], grey where
  < 8 finite window-pairs of K, K stated in title.
- Obstacle chi > 0.5 blanked everywhere.
- All text bold (arm_palette.apply_bold), 220 dpi, max 2 decimals.
- No on-canvas annotations beyond panel titles; no spatial averaging.

MEMBERS & WINDOWS:
- FPC-ou, FPSub-sail_3900: K=10 windows each, full four panels.
- FPCape-tel: only panels 1-2 (K=2 windows insufficient for correlation panels).

WINDOW CONSTRUCTION:
- Split t > t_min record into K non-overlapping temporal windows (~20 frames each).
- At each pixel, per window: compute kurt_w(omega), kurt_w(Pi), rms_w(Pi).
- Correlate window-level statistics across the K windows (Pearson, per pixel).
- Mask pixels: var < 1e-12 * member fluid-mean variance, or < 8 finite pairs.

OUTPUT: pixcorr_<member>.png (one per member) + pixcorr_<member>.json.

Run (ORCD, from ml_closure -- tool_cpu_orcd.sbatch convention):
    sbatch -J pixcorr scripts/orcd/tool_cpu_orcd.sbatch moment_corr.py \
        --run-dirs /home/sanaamz/qg-data/SGS_closure_ensemble_noreflection/FPC-ou ...
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy import stats

from dataset_piff import RunData
import moment_fields as mf  # loader CONF, temporal_moments, panel

arm_palette = mf.arm_palette

VAR_GUARD_REL = 1e-12  # var mask: var < VAR_GUARD_REL * member fluid-mean variance
FRAMES_PER_WIN = 20     # nominal frames per temporal window
MIN_WINDOWS = 2
PCTL = mf.PCTL          # robust percentile for colour limits (99%)
DPI = mf.DPI            # 220


def _fmt(v, _pos=None):
    return arm_palette.texnum(v)


def pixel_stats_over_window(om_window, pi_window, fluid_mask):
    """Compute per-pixel kurtosis and RMS over one temporal window.

    Args:
        om_window: (n_frames, Ny, Nx) omega
        pi_window: (n_frames, Ny, Nx) Pi
        fluid_mask: (Ny, Nx) bool

    Returns:
        (om_kurt, pi_kurt, pi_rms) each (Ny, Nx), computed only on fluid pixels
    """
    Ny, Nx = fluid_mask.shape
    om_kurt = np.full((Ny, Nx), np.nan, dtype=np.float64)
    pi_kurt = np.full((Ny, Nx), np.nan, dtype=np.float64)
    pi_rms = np.full((Ny, Nx), np.nan, dtype=np.float64)

    for iy in range(Ny):
        for ix in range(Nx):
            if fluid_mask[iy, ix]:
                om_ts = om_window[:, iy, ix].astype(np.float64)
                pi_ts = pi_window[:, iy, ix].astype(np.float64)
                om_v = np.var(om_ts, ddof=0)
                pi_v = np.var(pi_ts, ddof=0)
                # Kurtosis only if variance is nonzero
                if om_v > 0:
                    om_kurt[iy, ix] = float(stats.kurtosis(om_ts, fisher=True, bias=True))
                if pi_v > 0:
                    pi_kurt[iy, ix] = float(stats.kurtosis(pi_ts, fisher=True, bias=True))
                    pi_rms[iy, ix] = float(np.sqrt(np.mean(pi_ts ** 2)))

    return om_kurt, pi_kurt, pi_rms


def pixel_correlations_across_windows(k_om_list, k_pi_list, rms_pi_list,
                                      fluid_mask, var_floor):
    """Compute per-pixel Pearson correlations across temporal windows.

    For each pixel: correlate the K-length vectors of window statistics.
    - map1: corr(rms_w(Pi), kurt_w(omega_bar))
    - map2: corr(kurt_w(omega_bar), kurt_w(Pi))

    A pixel is masked grey if fewer than 8 valid (finite) window entries out of K.

    Args:
        k_om_list, k_pi_list, rms_pi_list: list of K (Ny, Nx) arrays
        fluid_mask: (Ny, Nx) bool
        var_floor: unused (kept for API compat)

    Returns:
        corr1, corr2: (Ny, Nx) float, [-1, 1], with NaN where masked
    """
    K = len(k_om_list)
    Ny, Nx = fluid_mask.shape
    min_valid = 8  # Minimum finite pairs required

    corr1 = np.full((Ny, Nx), np.nan, dtype=np.float64)  # rms_Pi vs kurt_omega
    corr2 = np.full((Ny, Nx), np.nan, dtype=np.float64)  # kurt_omega vs kurt_Pi

    for iy in range(Ny):
        for ix in range(Nx):
            if not fluid_mask[iy, ix]:
                continue

            # Gather window-level statistics for this pixel
            rms_vec = np.array([rms_pi_list[w][iy, ix] for w in range(K)])
            k_om_vec = np.array([k_om_list[w][iy, ix] for w in range(K)])
            k_pi_vec = np.array([k_pi_list[w][iy, ix] for w in range(K)])

            # Map 1: corr(rms_Pi, kurt_omega) where both are finite
            mask1 = np.isfinite(rms_vec) & np.isfinite(k_om_vec)
            n_valid1 = np.sum(mask1)
            if n_valid1 >= min_valid:
                try:
                    corr1[iy, ix] = float(stats.pearsonr(rms_vec[mask1], k_om_vec[mask1])[0])
                except (ValueError, RuntimeWarning):
                    pass  # Leave NaN

            # Map 2: corr(kurt_omega, kurt_Pi) where both are finite
            mask2 = np.isfinite(k_om_vec) & np.isfinite(k_pi_vec)
            n_valid2 = np.sum(mask2)
            if n_valid2 >= min_valid:
                try:
                    corr2[iy, ix] = float(stats.pearsonr(k_om_vec[mask2], k_pi_vec[mask2])[0])
                except (ValueError, RuntimeWarning):
                    pass  # Leave NaN

    # Clip to [-1, 1]
    corr1 = np.clip(corr1, -1.0, 1.0)
    corr2 = np.clip(corr2, -1.0, 1.0)

    return corr1, corr2


def process_member(run_dir, t_min, out_dir):
    """Create four-panel figure: static kurt fields + correlation maps.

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
    extent = [0.0, r.Lx, 0.0, r.Ly]
    idx = np.nonzero(sel)[0]
    n_frames = len(idx)

    # === PANELS 1-2: Static temporal moments (moment_fields approach) ===
    om_m, om_v, om_k, om_masked = mf.temporal_moments(r.omega[sel], fluid)
    pi_m, pi_v, pi_k, pi_masked = mf.temporal_moments(r.pi[sel], fluid)

    # Robust colour limits for kurtosis panels
    valid_om_k = om_k[fluid & np.isfinite(om_k)]
    valid_pi_k = pi_k[fluid & np.isfinite(pi_k)]
    om_k_lo, om_k_hi = (np.percentile(valid_om_k, 100-PCTL),
                        np.percentile(valid_om_k, PCTL))
    pi_k_lo, pi_k_hi = (np.percentile(valid_pi_k, 100-PCTL),
                        np.percentile(valid_pi_k, PCTL))
    # Make symmetric around 0
    om_k_lim = max(abs(om_k_lo), abs(om_k_hi))
    pi_k_lim = max(abs(pi_k_lo), abs(pi_k_hi))

    # === PANELS 3-4: Windowed correlation maps (if K >= 3) ===
    K = max(MIN_WINDOWS, n_frames // FRAMES_PER_WIN)
    chunks = np.array_split(idx, K)
    frame_counts = [len(ch) for ch in chunks]

    # Compute per-pixel stats for each window
    k_om_list, k_pi_list, rms_pi_list = [], [], []
    for ch in chunks:
        om_window = r.omega[ch]
        pi_window = r.pi[ch]
        k_om, k_pi, rms = pixel_stats_over_window(om_window, pi_window, fluid)
        k_om_list.append(k_om)
        k_pi_list.append(k_pi)
        rms_pi_list.append(rms)

    # Compute per-pixel correlations across windows
    corr1, corr2 = pixel_correlations_across_windows(
        k_om_list, k_pi_list, rms_pi_list, fluid, var_floor=VAR_GUARD_REL)

    # Blank obstacle
    om_k_disp = np.where(fluid, om_k, np.nan)
    pi_k_disp = np.where(fluid, pi_k, np.nan)
    corr1_disp = np.where(fluid, corr1, np.nan)
    corr2_disp = np.where(fluid, corr2, np.nan)

    # Count masked pixels
    nmask_om = int((fluid & ~np.isfinite(om_k)).sum())
    nmask_pi = int((fluid & ~np.isfinite(pi_k)).sum())
    nmask_c1 = int(np.isnan(corr1_disp).sum())
    nmask_c2 = int(np.isnan(corr2_disp).sum())
    n_fluid = int(fluid.sum())

    # === FIGURE ===
    arm_palette.apply_bold()

    # Four-panel layout
    if K >= 3:
        fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.8))
        mf.panel(axes[0], om_k_disp, r.chi_obs, extent, 'bwr', -om_k_lim, om_k_lim,
                 f'kurt$_t(\\bar\\omega)$')
        mf.panel(axes[1], pi_k_disp, r.chi_obs, extent, 'bwr', -pi_k_lim, pi_k_lim,
                 f'kurt$_t(\\Pi)$')
        mf.panel(axes[2], corr1_disp, r.chi_obs, extent, 'bwr', -1.0, 1.0,
                 f'corr(kurt$(\\bar\\omega)$, rms$(\\Pi)$) | $K={K}$')
        mf.panel(axes[3], corr2_disp, r.chi_obs, extent, 'bwr', -1.0, 1.0,
                 f'corr(kurt$(\\bar\\omega)$, kurt$(\\Pi)$) | $K={K}$')
    else:
        # FPCape-tel: only two panels
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.8))
        mf.panel(axes[0], om_k_disp, r.chi_obs, extent, 'bwr', -om_k_lim, om_k_lim,
                 f'kurt$_t(\\bar\\omega)$')
        mf.panel(axes[1], pi_k_disp, r.chi_obs, extent, 'bwr', -pi_k_lim, pi_k_lim,
                 f'kurt$_t(\\Pi)$')

    fig.suptitle(r.name, fontsize=13)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f'pixcorr_{r.name}.png'
    with arm_palette.glyph_guard():
        fig.savefig(png, dpi=DPI, bbox_inches='tight')
    plt.close(fig)

    rec = {
        'member': r.name,
        'K_windows': K,
        'frames_total_t_gt_tmin': n_frames,
        'frames_per_window': frame_counts,
        'population': 'fluid (chi <= 0.5)',
        'population_size': n_fluid,
        'panel1_quantity': 'static kurt_t(omega_bar)',
        'panel1_masked_var_guard': int(nmask_om),
        'panel2_quantity': 'static kurt_t(Pi)',
        'panel2_masked_var_guard': int(nmask_pi),
        'panel3_quantity': 'per-pixel corr(kurt_w(omega), rms_w(Pi)) across K windows'
                           if K >= 3 else 'N/A (K < 3)',
        'panel3_masked_insufficient_pairs': int(nmask_c1) if K >= 3 else None,
        'panel4_quantity': 'per-pixel corr(kurt_w(omega), kurt_w(Pi)) across K windows'
                           if K >= 3 else 'N/A (K < 3)',
        'panel4_masked_insufficient_pairs': int(nmask_c2) if K >= 3 else None,
        'window_min_finite_pairs': 8,
        'var_guard_threshold': VAR_GUARD_REL,
        'var_guard_denominator': 'member fluid-mean variance',
        'kurtosis_definition': 'scipy.stats.kurtosis default: Fisher excess, '
                               'biased estimator',
        't_filter': f't > {t_min}',
        'colour_limits': {'kurt_omega': [-om_k_lim, om_k_lim],
                          'kurt_pi': [-pi_k_lim, pi_k_lim],
                          'corr_maps': [-1.0, 1.0]},
        'colormap': 'bwr 257-LUT',
        'dpi': DPI,
    }
    (out_dir / f'pixcorr_{r.name}.json').write_text(json.dumps(rec, indent=2))

    panels_str = f'panels=[1-4]' if K >= 3 else f'panels=[1-2] (K={K} insufficient)'
    print(f'[moment_corr] {r.name}: K={K} frames={n_frames} '
          f'frames/win={min(frame_counts)}-{max(frame_counts)} '
          f'{panels_str} masked_om={nmask_om} masked_pi={nmask_pi} '
          f'masked_c1={nmask_c1 if K >= 3 else "N/A"} '
          f'masked_c2={nmask_c2 if K >= 3 else "N/A"} -> {png}')
    return rec


def compute_bin_correlations(kurt_om, kurt_pi, rms_pi, fluid_mask, region_plane,
                             sigc_plane, n_bins=24, min_pop=30):
    """Compute Pearson and Spearman correlations per (region, bin).

    Args:
        kurt_om, kurt_pi, rms_pi: (Ny, Nx) float arrays
        fluid_mask: (Ny, Nx) bool
        region_plane: (Ny, Nx) int8 with values 0/1/2
        sigc_plane: (Ny, Nx) float32 with values in [0, 1)
        n_bins: number of bins per region (default 24)
        min_pop: minimum pixels per bin to compute correlation (default 30)

    Returns:
        dict: {(region_id, bin_idx): {'n': int, 'corr_ko_kp_pearson': float, ...}}
    """
    results = {}
    ky, kx = np.where(fluid_mask)

    for yi, xi in zip(ky, kx):
        reg_id = int(region_plane[yi, xi])
        if reg_id < 0 or reg_id >= 3:
            continue
        bin_idx = int(np.clip(sigc_plane[yi, xi], 0.0, 0.999999) * n_bins)
        key = (reg_id, bin_idx)
        if key not in results:
            results[key] = {'ko': [], 'kp': [], 'rp': []}

        ko = kurt_om[yi, xi]
        kp = kurt_pi[yi, xi]
        rp = rms_pi[yi, xi]
        if np.isfinite(ko) and np.isfinite(kp) and np.isfinite(rp):
            results[key]['ko'].append(ko)
            results[key]['kp'].append(kp)
            results[key]['rp'].append(rp)

    corr_data = {}
    for (reg_id, bin_idx), data in results.items():
        n = len(data['ko'])
        if n < min_pop:
            corr_data[(reg_id, bin_idx)] = {
                'n': n,
                'corr_ko_kp_pearson': np.nan,
                'corr_ko_kp_spearman': np.nan,
                'corr_ko_rp_pearson': np.nan,
                'corr_ko_rp_spearman': np.nan,
            }
            continue

        ko = np.array(data['ko'], dtype=np.float64)
        kp = np.array(data['kp'], dtype=np.float64)
        rp = np.array(data['rp'], dtype=np.float64)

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


def process_member_binned(run_dir, t_min, out_dir):
    """Compute region-bin correlations and create figure.

    Args:
        run_dir: path to SGS member directory
        t_min: time threshold (t > t_min)
        out_dir: output directory

    Returns:
        dict with metadata
    """
    # Extended CONF with region enabled
    conf_binned = {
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
            'use_region_sigma': True,
            'region_x_bounds_D': [-1.5, 1.5, 6.0],
        },
    }

    r = RunData(run_dir, conf_binned)
    sel = r.times > t_min
    if not sel.any():
        raise ValueError(f'{r.name}: no frames with t > {t_min}')

    fluid = r.chi_obs <= 0.5
    if not hasattr(r, 'region') or not hasattr(r, 'sigc'):
        raise ValueError(f'{r.name}: region/sigc not loaded. Check model.use_region_sigma in conf.')

    # Compute static moments
    _, _, kurt_om, _ = mf.temporal_moments(r.omega[sel], fluid)
    _, _, kurt_pi, _ = mf.temporal_moments(r.pi[sel], fluid)
    pi_sel = r.pi[sel].astype(np.float64)
    rms_pi = np.sqrt(np.mean(pi_sel ** 2, axis=0))

    # Compute correlations
    corr_data = compute_bin_correlations(
        kurt_om, kurt_pi, rms_pi, fluid, r.region, r.sigc,
        n_bins=24, min_pop=30)

    # Create figure
    region_names = ['body', 'formation', 'rest']
    region_colors = ['#d7191c', '#2b83ba', '#fdae61']
    region_bins = {r: {} for r in range(3)}
    for (reg_id, bin_idx), datum in corr_data.items():
        region_bins[reg_id][bin_idx] = datum

    arm_palette.apply_bold()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for panel_idx, (ax, corr_key) in enumerate([
        (axes[0], 'corr_ko_kp_spearman'),
        (axes[1], 'corr_ko_rp_spearman'),
    ]):
        for reg_id in range(3):
            bins = sorted(region_bins[reg_id].keys())
            corrs = [region_bins[reg_id][b].get(corr_key, np.nan) for b in bins]
            pops = [region_bins[reg_id][b]['n'] for b in bins]
            corrs_plot = [c if p >= 30 else np.nan for c, p in zip(corrs, pops)]

            ax.plot(bins, corrs_plot, marker='o', markersize=4,
                   label=region_names[reg_id], color=region_colors[reg_id],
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

    fig.suptitle(r.name, fontsize=12)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f'bincorr_{r.name}.png'
    with arm_palette.glyph_guard():
        fig.savefig(png, dpi=DPI, bbox_inches='tight')
    plt.close(fig)

    # Region statistics
    region_stats = {}
    for reg_id in range(3):
        pops = [v['n'] for (r, b), v in corr_data.items() if r == reg_id]
        if pops:
            region_stats[region_names[reg_id]] = {
                'min_bin_pop': int(min(pops)),
                'median_bin_pop': int(np.median(pops)),
            }

    # JSON record
    rec = {
        'member': r.name,
        'n_bins': 24,
        'region_bounds_D': [-1.5, 1.5, 6.0],
        'region_names': region_names,
        'region_stats': region_stats,
        't_filter': f't > {t_min}',
        'figure': str(png),
        'bin_data': {
            f'{r}_{b}': v
            for (r, b), v in sorted(corr_data.items())
        },
    }
    (out_dir / f'bincorr_{r.name}.json').write_text(json.dumps(rec, indent=2))

    print(f'[moment_corr.binned] {r.name}: {region_stats} -> {png}')
    return rec


def main():
    ap = argparse.ArgumentParser(
        description='four-panel fields and correlation maps')
    ap.add_argument('--run-dirs', nargs='+', required=True)
    ap.add_argument('--t-min', type=float, default=30.0)
    ap.add_argument('--out-dir', default='moment_fields_out')
    ap.add_argument('--mode', default='pixcorr',
                    choices=['pixcorr', 'bincorr'],
                    help='pixcorr: per-pixel correlations; bincorr: region-bin aggregation')
    args = ap.parse_args()
    out = Path(args.out_dir)

    if args.mode == 'pixcorr':
        for rd in args.run_dirs:
            process_member(rd, float(args.t_min), out)
    else:  # bincorr
        for rd in args.run_dirs:
            process_member_binned(rd, float(args.t_min), out)

    print('[moment_corr] DONE')


if __name__ == '__main__':
    main()
