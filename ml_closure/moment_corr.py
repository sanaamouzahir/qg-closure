"""moment_corr.py -- correlation maps between the temporal-moment fields.

Sanaa's request 2026-08-16: "now plot the correlation map of kurtosis and pi
(corr(pi,kurtosis_omega)) and corr(kurtosis_omega,kurtosis_pi)". "Correlation
map" is ambiguous between two readings, so BOTH are implemented and each
panel says exactly what it is:

READING A -- LOCAL SPATIAL CORRELATION MAPS. The static per-pixel temporal
fields of moment_fields.py (same loader, same t > 30 filter, same variance
guard, same chi blanking): kurt_t(omega_bar), kurt_t(Pi), and for "pi" the
temporal RMS  rms_t(Pi) = sqrt(var_t + mean_t^2)  -- NOT mean_t(Pi), whose
signed value is ~0 almost everywhere so any correlation with it is noise.
Per pixel, the Pearson correlation over a MOVING SQUARE WINDOW of half-width
one D_chi of the member (r_px = round(D_chi/dx) pixels) between
    panel 1: rms_t(Pi)      vs kurt_t(omega_bar)
    panel 2: kurt_t(omega)  vs kurt_t(Pi)
computed on the canonical valid mask (RunData.valid: outside obstacle,
outside sponge strips) intersected with finite kurtosis (the variance
guard). Windows with fewer than MIN_COUNT valid pixels are masked grey.
Maps are in [-1, 1]: bwr, 257-level LUT, limits exactly [-1, 1].

READING B -- WINDOWED TEMPORAL CORRELATION (the panel that feeds the
sigma_n(phi) decision). The t > 30 record is split into non-overlapping
temporal windows of ~20 frames (np.array_split into floor(n/20) contiguous
chunks, minimum 2 -- FPCape-tel has only ~46 frames => 2 windows,
indicative only). Per window, pooling all (frame, pixel) samples over the
FLUID pixels (RunData.valid) of the near-body + wake x-window
[x_c - 1.5 D_chi, x_c + 6 D_chi] (all y; the training-crop streamwise
bounds, with the member's D_chi), three SPATIAL statistics: spatial
kurtosis of omega_bar, spatial kurtosis of Pi, spatial RMS of Pi. The
across-window correlations (kurt_omega vs rms_Pi) and (kurt_omega vs
kurt_Pi) are drawn as a scatter, one point per window, Pearson AND
Spearman annotated (annotations explicitly requested here).

ALSO recorded (JSON + stdout, never on canvas): the global spatial
Spearman across all valid pixels between the static fields, per member.

Kurtosis everywhere = scipy.stats.kurtosis default: Fisher EXCESS,
biased estimator. Style: arm_palette.apply_bold(), 220 dpi, <= 2 decimals.

Run (ORCD, from ml_closure -- tool_cpu_orcd.sbatch convention):
    sbatch -J momcorr scripts/orcd/tool_cpu_orcd.sbatch moment_corr.py \
        --run-dirs /home/sanaamz/qg-data/SGS_closure_ensemble_noreflection/FPC-ou ...
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats, ndimage

from dataset_piff import RunData
import moment_fields as mf                  # loader CONF, temporal_moments, panel

arm_palette = mf.arm_palette

# D_chi per member family (Sanaa 2026-08-16; chi-based effective diameter).
# Longest prefix first: 'FPC' would also match 'FPCape'.
D_CHI = [('FPCape', 2.6471), ('FPSub', 3.9197), ('FPC', 1.2484)]

MIN_COUNT = 30          # least valid pixels in a moving window / A-map pixel
FRAMES_PER_WIN = 20     # ~frames per temporal window (reading B)
MIN_WINDOWS = 2
DPI = mf.DPI


def d_chi_for(name):
    for pref, d in D_CHI:
        if name.startswith(pref):
            return d
    raise ValueError(f'no D_chi registered for member {name}')


def _boxsum(a, size):
    return ndimage.uniform_filter(a, size=size, mode='constant', cval=0.0) \
        * float(size * size)


def local_corr(x, y, valid, r_px, min_count=MIN_COUNT):
    """Moving-window Pearson corr(x, y) over a square window of half-width
    r_px (size 2*r_px+1), masked sums; NaN where the window holds fewer than
    min_count valid pixels or either windowed variance vanishes."""
    size = 2 * r_px + 1
    v = valid.astype(np.float64)
    xz = np.where(valid, x, 0.0).astype(np.float64)
    yz = np.where(valid, y, 0.0).astype(np.float64)
    n = np.rint(_boxsum(v, size))
    with np.errstate(invalid='ignore', divide='ignore'):
        mx = _boxsum(xz, size) / n
        my = _boxsum(yz, size) / n
        cxx = _boxsum(xz * xz, size) / n - mx * mx
        cyy = _boxsum(yz * yz, size) / n - my * my
        cxy = _boxsum(xz * yz, size) / n - mx * my
        corr = cxy / np.sqrt(cxx * cyy)
    bad = (n < min_count) | ~np.isfinite(corr)
    return np.where(bad, np.nan, np.clip(corr, -1.0, 1.0)), int(bad.sum())


def spatial_stats(om_chunk, pi_chunk, regmask):
    """Pooled (frame x pixel) spatial stats over the region for one window."""
    om = om_chunk[:, regmask].astype(np.float64).ravel()
    pi = pi_chunk[:, regmask].astype(np.float64).ravel()
    return (float(stats.kurtosis(om, fisher=True, bias=True)),
            float(stats.kurtosis(pi, fisher=True, bias=True)),
            float(np.sqrt(np.mean(pi * pi))))


def corr_pair(a, b):
    return (float(stats.pearsonr(a, b)[0]), float(stats.spearmanr(a, b)[0]))


def process_member(run_dir, t_min, out_dir):
    r = RunData(run_dir, mf.CONF)
    sel = r.times > t_min
    if not sel.any():
        raise ValueError(f'{r.name}: no frames with t > {t_min}')
    fluid = r.chi_obs <= 0.5
    extent = [0.0, r.Lx, 0.0, r.Ly]
    d_chi = d_chi_for(r.name)
    r_px = int(round(d_chi / r.dx))

    # ---- static temporal-moment fields (exactly the moment_fields path)
    om_m, om_v, om_k, _ = mf.temporal_moments(r.omega[sel], fluid)
    pi_m, pi_v, pi_k, _ = mf.temporal_moments(r.pi[sel], fluid)
    rms_pi = np.sqrt(pi_v + pi_m ** 2)

    valid1 = r.valid & np.isfinite(rms_pi) & np.isfinite(om_k)
    valid2 = r.valid & np.isfinite(om_k) & np.isfinite(pi_k)

    corr1, nmask1 = local_corr(rms_pi, om_k, valid1, r_px)
    corr2, nmask2 = local_corr(om_k, pi_k, valid2, r_px)

    # ---- global spatial Spearman (single-number summaries, report only)
    g_sp1 = float(stats.spearmanr(rms_pi[valid1], om_k[valid1])[0])
    g_sp2 = float(stats.spearmanr(om_k[valid2], pi_k[valid2])[0])

    # ---- reading B: windowed temporal correlation of spatial stats
    idx = np.nonzero(sel)[0]
    n_frames = len(idx)
    n_win = max(MIN_WINDOWS, n_frames // FRAMES_PER_WIN)
    chunks = np.array_split(idx, n_win)
    xs = (np.arange(r.Nx) + 0.5) * r.dx
    xwin = (xs >= r.x_c - 1.5 * d_chi) & (xs <= r.x_c + 6.0 * d_chi)
    regmask = r.valid & xwin[None, :]
    k_om, k_pi, rms = [], [], []
    for ch in chunks:
        a, b, c = spatial_stats(r.omega[ch], r.pi[ch], regmask)
        k_om.append(a); k_pi.append(b); rms.append(c)
    k_om, k_pi, rms = map(np.asarray, (k_om, k_pi, rms))
    b1_p, b1_s = corr_pair(k_om, rms)       # kurt_omega vs rms_Pi
    b2_p, b2_s = corr_pair(k_om, k_pi)      # kurt_omega vs kurt_Pi

    # ---- figure: [map A1 | map A2 | scatter B]
    arm_palette.apply_bold()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    win_tag = rf'moving window $\pm${r_px} px ($\pm 1\,D_\chi$)'
    mf.panel(axes[0], corr1, r.chi_obs, extent, 'bwr', -1.0, 1.0,
             'local corr[ rms$_t(\\Pi)$, kurt$_t(\\bar\\omega)$ ]'
             f'\n{win_tag}')
    mf.panel(axes[1], corr2, r.chi_obs, extent, 'bwr', -1.0, 1.0,
             'local corr[ kurt$_t(\\bar\\omega)$, kurt$_t(\\Pi)$ ]'
             f'\n{win_tag}')

    axB = axes[2]
    axB2 = axB.twinx()
    c1, c2 = '#2166ac', '#b2182b'
    axB.scatter(k_om, rms, marker='o', s=48, color=c1)
    axB2.scatter(k_om, k_pi, marker='s', s=48, color=c2)
    axB.set_xlabel(r'spatial kurt$(\bar\omega)$ per window')
    axB.set_ylabel(r'spatial rms$(\Pi)$', color=c1)
    axB2.set_ylabel(r'spatial kurt$(\Pi)$', color=c2)
    axB.tick_params(axis='y', labelcolor=c1)
    axB2.tick_params(axis='y', labelcolor=c2)
    # Axes-independent proxy handles drawn on the TOP axes (axB2): a legend
    # on axB holding axB2's PathCollection renders the foreign handle with
    # the wrong offset (observed: red square painted over the rms marker).
    from matplotlib.lines import Line2D
    proxies = [
        Line2D([], [], ls='none', marker='o', color=c1, markersize=8,
               label=rf'rms$(\Pi)$: $r_P$={b1_p:.2f}, $r_S$={b1_s:.2f}'),
        Line2D([], [], ls='none', marker='s', color=c2, markersize=8,
               label=rf'kurt$(\Pi)$: $r_P$={b2_p:.2f}, $r_S$={b2_s:.2f}'),
    ]
    axB2.legend(handles=proxies, fontsize=8, loc='best')
    nfw = [len(ch) for ch in chunks]
    axB.set_title(f'windowed temporal corr of spatial stats\n'
                  f'n={n_win} windows of {min(nfw)}-{max(nfw)} frames',
                  fontsize=11)

    fig.suptitle(r.name, fontsize=13)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f'corr_{r.name}.png'
    with arm_palette.glyph_guard():
        fig.savefig(png, dpi=DPI, bbox_inches='tight')
    plt.close(fig)

    rec = {
        'member': r.name,
        'D_chi': d_chi,
        'dx': float(r.dx),
        'window_halfwidth_px': r_px,
        'window': f'square, half-width {r_px} px = 1 D_chi; '
                  f'min {MIN_COUNT} valid pixels else grey',
        'population_A': 'RunData.valid (outside obstacle + sponge strips) '
                        'and finite kurtosis (variance guard of '
                        'moment_fields); obstacle blanked in display',
        'pi_field_A': 'rms_t(Pi) = sqrt(var_t + mean_t^2), NOT mean_t(Pi)',
        'A_pixels_masked': {'panel1': nmask1, 'panel2': nmask2},
        'global_spearman': {'rmsPi_vs_kurtOmega': g_sp1,
                            'kurtOmega_vs_kurtPi': g_sp2},
        'B_region': f'x-window [x_c - 1.5 D_chi, x_c + 6 D_chi] = '
                    f'[{r.x_c - 1.5 * d_chi:.3f}, {r.x_c + 6 * d_chi:.3f}], '
                    f'all y, on RunData.valid ({int(regmask.sum())} px)',
        'B_windows': {'n_windows': n_win, 'frames_per_window': nfw,
                      'frames_total_t_gt_tmin': n_frames,
                      'indicative_only': n_win < 3},
        'B_stats_per_window': {'kurt_omega': k_om.tolist(),
                               'kurt_pi': k_pi.tolist(),
                               'rms_pi': rms.tolist()},
        'B_corr': {'kurtOmega_vs_rmsPi': {'pearson': b1_p, 'spearman': b1_s},
                   'kurtOmega_vs_kurtPi': {'pearson': b2_p, 'spearman': b2_s}},
        'kurtosis_definition': 'scipy.stats.kurtosis default: Fisher excess, '
                               'biased estimator',
        't_filter': f't > {t_min}',
        'clims_maps': [-1.0, 1.0],
        'colormap_maps': 'bwr 257-LUT',
        'dpi': DPI,
    }
    (out_dir / f'corr_{r.name}.json').write_text(json.dumps(rec, indent=2))
    print(f'[moment_corr] {r.name}: r_px={r_px} n_win={n_win} '
          f'frames={n_frames}  global Spearman rmsPi~kurtOm={g_sp1:.3f} '
          f'kurtOm~kurtPi={g_sp2:.3f}  B: kurtOm~rmsPi P={b1_p:.2f} '
          f'S={b1_s:.2f}; kurtOm~kurtPi P={b2_p:.2f} S={b2_s:.2f} -> {png}')
    return rec


def main():
    ap = argparse.ArgumentParser(
        description='correlation maps between temporal-moment fields')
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
