"""pp_regiongp_intuitive.py -- three paper-candidate figures for the
region-input heteroscedastic SVGP (the NEW model ONLY -- nothing from the
old 36-input GP / uq_* battery), Sanaa spec 2026-08-18: intuitive,
readable in seconds by a non-GP audience.

    regiongp_alarm.png                per-member bar chart: median epistemic
                                      v_GP normalized by the pooled ID
                                      median; ID gray, OOD colored; shaded
                                      band = ID members' range; whiskers =
                                      per-member IQR
    regiongp_sigma_vs_error_map.png   ONE OOD member, TIME-ACCUMULATED
                                      side-by-side: RMS CNN residual vs
                                      time-mean predicted total sigma
                                      (frozen noise table)
    regiongp_sigma_vs_error_binned.png binned median |residual| vs predicted
                                      total sigma, ideal Gaussian-median
                                      diagonal dashed; ID pooled + OOD

SOURCES.
  argv[1] = stage0 root (s0reg scratchpad): ml_closure/stage0_vgp/<tag>/
            vgp_samples.npz -- 40-frame per-pixel EPISTEMIC v_GP (safe:
            no noise term involved; the stage0 unit-noise defect touches
            only its TOTAL-sigma rebuild, never v_GP).
  argv[2] = sigma_err root: ml_closure/stage0_sigma_err/<tag>/ -- the
            stage0_sigma_err.py probe outputs (residuals + total sigma
            with the checkpoint's FROZEN noise table applied via
            region_noise_table, L004). Each header carries the L003/L008
            consistency check (rebuilt vs ckpt val mean_sigma_std); this
            script REFUSES to draw figures 2-3 from a probe whose check
            failed.
  argv[3] = output dir (default analysis/paper_plots/out).

PANEL HOOK: the PANELS list below names optional tags (fpc_reg_prism_best
sub_reg_best) that are drawn automatically once their stage0/sigma_err
dirs are dropped into the same roots -- no code change needed.

POPULATIONS (L001): every quantity is on m_train = RunData.valid =
(~strip) & (sdf >= 0), conf-derived from the checkpoint (the probes'
stated population); recorded in each figure's YAML sidecar, never drawn
on the canvas (Sanaa standing rule: no unrequested plot text).

UNITS (L002): residual and sigma are both in the GP's NONDIM standardized
units (y/sigma_loc - pred_std); the map/binned comparisons are
unit-consistent by construction, no conversion applied.

CMAPS: RMS error and sigma are POSITIVE magnitude fields, not signed --
sequential CMAP_MAG (magma) per pp_style protocol 3.2; bwr/seismic are
reserved for signed data (rule 10).
"""
import os
import sys

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.lines import Line2D                            # noqa: E402
from matplotlib.patches import Patch                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pp_style as S                                           # noqa: E402

C_IND = '#2b6cb0'      # in-distribution (pp_regiongp_eval convention)
C_OOD = '#d95f02'      # out-of-distribution
C_ID_BAR = '0.65'
DPI = 220
GAUSS_MED = 0.6744897501960817   # median(|N(0,1)|): ideal median|r| = this*sigma

# (panel title, stage0 tag, ordered members ID-first, OOD member(s))
# Tags absent on disk are skipped with a note -- the drop-in hook for the
# pending fpc_reg_last / prism / submarine probes.
PANELS = [
    ('Coastal cape', 'cape_reg_best',
     ['FPCape-const', 'FPCape-sine', 'FPCape-sine_Phalf', 'FPCape-ramp',
      'FPCape-ou', 'FPCape-tel', 'FPCape-const_short'],
     {'FPCape-const_short'}),
    ('Circular island', 'fpc_reg_best',
     ['FPC-const', 'FPC-sine', 'FPC-ramp', 'FPC-ou', 'FPC-telS-A'],
     {'FPC-telS-A'}),
    ('Island prism', 'fpc_reg_prism_best', None, None),   # hook: pending
    ('Submarine', 'sub_reg_best', None, None),            # hook: pending
]

MAP_MEMBER = {'cape_reg_best': 'FPCape-const_short',
              'fpc_reg_best': 'FPC-telS-A'}


def _short(name):
    for p in ('FPCape-', 'FPC-', 'FPSub-', 'FPSq-'):
        if name.startswith(p):
            return name[len(p):]
    return name


def _sidecar(path, payload):
    with open(path[:-4] + '.yaml', 'w') as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def _load_stage0(root, tag):
    d = os.path.join(root, 'ml_closure', 'stage0_vgp', tag)
    if not os.path.isdir(d):
        return None
    z = np.load(os.path.join(d, 'vgp_samples.npz'))
    hdr = yaml.safe_load(open(os.path.join(d, 'vgp_header.yaml')))
    return dict(samples=z, header=hdr, dir=d)


def _load_sigerr(root, tag):
    d = os.path.join(root, 'ml_closure', 'stage0_sigma_err', tag)
    if not os.path.isdir(d):
        return None
    hdr = yaml.safe_load(open(os.path.join(d, 'sigma_err_header.yaml')))
    cc = hdr.get('consistency_check', {})
    if cc.get('verdict') != 'OK':
        raise SystemExit(f'{tag}: sigma_err consistency check is '
                         f'{cc.get("verdict")!r} (rebuilt '
                         f'{cc.get("rebuilt_mean_sigma_std_frozen_table")} '
                         f'vs ckpt {cc.get("ckpt_val_mean_sigma_std")}) -- '
                         f'figures 2-3 are NOT drawable from it (L003)')
    return dict(header=hdr, dir=d,
                pairs=np.load(os.path.join(d, 'sigma_err_pairs.npz')),
                binned=np.load(os.path.join(d, 'sigma_err_binned.npz')))


# ------------------------------------------------------------------ #
def fig_alarm(stage0, out):
    """One bar per member: median v_GP / pooled ID median (epistemic
    'alarm level'); whiskers = the member's own IQR on the same scale."""
    panels = [(t, tag, mem, ood) for (t, tag, mem, ood) in PANELS
              if tag in stage0]
    fig, axs = plt.subplots(1, len(panels),
                            figsize=(4.05 * len(panels), 4.0), sharey=True)
    axs = np.atleast_1d(axs)
    meta = {'figure': 'regiongp_alarm.png', 'panels': []}
    ymax = 0.0
    for ax, (title, tag, members, oods) in zip(axs, panels):
        z = stage0[tag]['samples']
        hdr = stage0[tag]['header']
        if members is None:                       # hook panels: derive
            members = [k for k in z.files if not k.endswith('__frame_med')]
            oods = {m for m in members
                    if m not in set(hdr.get('trained_on', []))}
        pooled_id = np.median(np.concatenate(
            [np.asarray(z[m]) for m in members if m not in oods]))
        q25, q50, q75 = {}, {}, {}
        for m in members:
            v = np.asarray(z[m])
            q25[m], q50[m], q75[m] = np.percentile(v, [25, 50, 75])
        norm = {m: q50[m] / pooled_id for m in members}
        idr = [norm[m] for m in members if m not in oods]
        ax.axhspan(min(idr), max(idr), color=C_ID_BAR, alpha=0.25, lw=0,
                   zorder=1)
        xs = np.arange(len(members))
        for i, m in enumerate(members):
            c = C_OOD if m in oods else C_ID_BAR
            ax.bar(i, norm[m], width=0.62, color=c, zorder=3)
            ax.errorbar(i, norm[m],
                        yerr=[[norm[m] - q25[m] / pooled_id],
                              [q75[m] / pooled_id - norm[m]]],
                        fmt='none', ecolor='0.25', elinewidth=1.4,
                        capsize=3.5, zorder=4)
        ax.axhline(1.0, color='k', ls=':', lw=1.0, zorder=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([_short(m) for m in members], rotation=30,
                           ha='right', fontsize=S.FS_TICK * 0.95)
        ax.set_title(title)
        ax.grid(alpha=0.25, lw=0.5, axis='y')
        ymax = max(ymax, max(q75[m] / pooled_id for m in members))
        meta['panels'].append({
            'title': title, 'stage0_tag': tag, 'ckpt': hdr['ckpt'],
            'members': members, 'ood_members': sorted(oods),
            'n_frames_per_member': {m: int(np.asarray(
                z[m + '__frame_med']).size) for m in members},
            'pooled_id_median_vgp': float(pooled_id),
            'population': hdr['population'],
            'quantity': 'per-pixel EPISTEMIC v_GP (latent posterior '
                        'variance, likelihood noise excluded) -- '
                        'unaffected by the stage0 unit-noise defect',
            'normalized_median': {m: float(norm[m]) for m in members}})
    axs[0].set_ylim(0.0, ymax * 1.32)
    axs[0].set_ylabel(r'median $v_{\mathrm{GP}}$ / pooled ID median')
    axs[0].legend(handles=[
        Patch(color=C_ID_BAR, label='ID member'),
        Patch(color=C_OOD, label='OOD member'),
        Patch(color=C_ID_BAR, alpha=0.25, label='ID range'),
        Line2D([], [], color='0.25', lw=1.4, label='IQR')],
        loc='upper left')
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, facecolor='white')
    _sidecar(out, meta)
    plt.close(fig)


# ------------------------------------------------------------------ #
def fig_map(sigerr, out):
    """ONE OOD member (fat cape const_short), time-accumulated over every
    probe frame (never a single snapshot -- single-frame-phase-artifact
    lesson): RMS CNN residual vs time-mean predicted total sigma."""
    tag = 'cape_reg_best'
    if tag not in sigerr:
        raise SystemExit('cape sigma_err artifacts missing -- figure 2 '
                         'needs the stage0_sigma_err probe output')
    se = sigerr[tag]
    member = MAP_MEMBER[tag]
    mp = np.load(os.path.join(se['dir'], f'map__{member}.npz'))
    rms = np.asarray(mp['rms_err'], float)
    sig = np.asarray(mp['mean_sigma_tot'], float)
    valid = np.asarray(mp['valid'], bool)
    # crop to the valid-mask bounding box (the conf's upstream strip and
    # sponge cut leave a dead frame that wastes half the canvas)
    ys, xs = np.where(valid)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    rms_m = np.where(valid, rms, np.nan)[y0:y1, x0:x1]
    sig_m = np.where(valid, sig, np.nan)[y0:y1, x0:x1]
    cmap = plt.get_cmap(S.CMAP_MAG).copy()
    cmap.set_bad('0.75')
    ny, nx = rms_m.shape
    # per-panel color scales: RMS is heavy-tailed (p99 ~ 2.5x sigma's
    # ceiling); a shared scale flattens the sigma panel to one colour
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.8 * ny / nx + 0.9),
                            constrained_layout=True)
    for ax, fld, ttl in [(axs[0], rms_m, 'RMS CNN residual'),
                         (axs[1], sig_m,
                          r'time-mean predicted $\sigma$')]:
        vmax = float(np.nanpercentile(fld, 99.5))
        im = ax.imshow(fld, origin='lower', cmap=cmap, vmin=0.0,
                       vmax=vmax, interpolation='nearest', aspect='equal')
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                          location='bottom')
        cb.ax.tick_params(labelsize=S.FS_TICK)
        cb.set_label('standardized residual units')
        ax.set_title(ttl)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(out, dpi=DPI, facecolor='white', bbox_inches='tight')
    cc = se['header']['consistency_check']
    _sidecar(out, {
        'figure': 'regiongp_sigma_vs_error_map.png',
        'member': member, 'label': 'OOD',
        'ckpt': se['header']['ckpt'],
        'n_frames_accumulated': int(mp['n_frames']),
        't_window': [float(mp['times'][0]), float(mp['times'][-1])],
        'grid_full': [int(rms.shape[0]), int(rms.shape[1])],
        'crop_valid_bbox': [int(y0), int(y1), int(x0), int(x1)],
        'population': se['header']['population'],
        'units': se['header']['residual_units'],
        'sigma_total': 'sqrt(v_GP + sigma_n^2(region, xi)) with the '
                       'checkpoint FROZEN noise table (stage0 unit-noise '
                       'defect corrected)',
        'noise_table_consistency': cc,
        'colormap': 'magma (positive magnitude fields; seismic/bwr '
                    'reserved for signed data)',
        'color_scale': 'per-panel vmax at the 99.5th valid percentile '
                       '(RMS is heavy-tailed; a shared scale flattens '
                       'the sigma panel)'})
    plt.close(fig)


# ------------------------------------------------------------------ #
def fig_binned(sigerr, out):
    """Binned RMS residual vs predicted total sigma (log-log); dashed
    ideal = the y = x diagonal (RMS is THE statistic whose calibration
    target is sigma itself: E[r^2] = v_GP + sigma_n^2 when calibrated --
    the binned form of the mean-z^2 tables). ID pooled, OOD overlaid.

    WHY NOT THE MEDIAN: the standardized residuals are strongly
    leptokurtic (known gpres property), so median|r| sits ~20-30x BELOW
    0.6745*sigma in every bin while mean z^2 stays O(1); a median curve
    reads as a wild sigma overestimate when RMS coverage is in fact
    near-calibrated. The median curve is recorded in the sidecar, never
    drawn."""
    panels = [(t, tag, mem, ood) for (t, tag, mem, ood) in PANELS
              if tag in sigerr]
    fig, axs = plt.subplots(1, len(panels),
                            figsize=(4.05 * len(panels), 4.0),
                            sharex=False, sharey=False)
    axs = np.atleast_1d(axs)
    meta = {'figure': 'regiongp_sigma_vs_error_binned.png',
            'ideal': 'RMS(r) = sigma when calibrated; the y = x diagonal',
            'statistic_note': 'binned RMS over the FULL pixel population '
                              '(exact per-bin sums from the probe); the '
                              'subsampled median|r| curve is recorded '
                              'per panel below, not drawn (leptokurtic '
                              'z -- see docstring)',
            'panels': []}
    MIN_PX = 5000
    MIN_PAIRS = 400
    for ax, (title, tag, _, _o) in zip(axs, panels):
        se = sigerr[tag]
        hdr = se['header']
        prs = se['pairs']
        edges = np.asarray(se['binned']['edges'], float)
        mems = hdr['members']
        ids = [r['member'] for r in mems if r['label'] == 'ID']
        oods = [r['member'] for r in mems if r['label'] != 'ID']

        bn = se['binned']
        cen = 0.5 * (edges[:-1] + edges[1:])

        def rms_curve(members):
            n = sum(np.asarray(bn[f'{m}__n'], float) for m in members)
            s2 = sum(np.asarray(bn[f'{m}__sum_r2'], float)
                     for m in members)
            ok = n >= MIN_PX
            return cen[ok], np.sqrt(s2[ok] / n[ok]), int(n.sum())

        def med_curve(members):
            sg = np.concatenate([prs[f'{m}__sigma'] for m in members])
            rr = np.abs(np.concatenate([prs[f'{m}__r'] for m in members]))
            bi = np.clip(np.digitize(sg, edges) - 1, 0, edges.size - 2)
            return [[float(cen[b]), float(np.median(rr[bi == b]))]
                    for b in range(edges.size - 1)
                    if (bi == b).sum() >= MIN_PAIRS]

        x, y, n_id = rms_curve(ids)
        ax.plot(x, y, '-o', color=C_IND, lw=1.8, ms=4.0, zorder=4)
        pan = {'title': title, 'ckpt': hdr['ckpt'],
               'id_members_pooled': ids,
               'n_id_px': n_id,
               'noise_table_consistency': hdr['consistency_check'],
               'population': hdr['population'],
               'median_absr_curve_id': med_curve(ids),
               'ood': {}}
        for m in oods:
            xo, yo, n_o = rms_curve([m])
            ax.plot(xo, yo, '-s', color=C_OOD, lw=1.8, ms=4.5, mfc='none',
                    mew=1.5, zorder=5)
            pan['ood'][m] = {'n_px': n_o,
                             'median_absr_curve': med_curve([m])}
        lo, hi = edges[0], edges[-1]
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1.2, zorder=3)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'predicted total $\sigma$')
        ax.set_title(title)
        ax.grid(alpha=0.25, lw=0.5, which='both')
        meta['panels'].append(pan)
    axs[0].set_ylabel('RMS residual')
    axs[0].legend(handles=[
        Line2D([], [], color=C_IND, marker='o', lw=1.8, ms=4.0,
               label='ID pooled'),
        Line2D([], [], color=C_OOD, marker='s', lw=1.8, ms=4.5,
               mfc='none', mew=1.5, label='OOD member'),
        Line2D([], [], color='k', ls='--', lw=1.2,
               label='ideal')], loc='upper left')
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, facecolor='white')
    _sidecar(out, meta)
    plt.close(fig)


def main():
    s0_root = sys.argv[1]
    se_root = sys.argv[2] if len(sys.argv) > 2 else s0_root
    figs = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, 'out')
    os.makedirs(figs, exist_ok=True)
    S.apply_style()
    stage0, sigerr = {}, {}
    for _, tag, _, _ in PANELS:
        s0 = _load_stage0(s0_root, tag)
        if s0 is not None:
            stage0[tag] = s0
        else:
            print(f'[intuitive] stage0 tag {tag}: not present, skipped')
        se = _load_sigerr(se_root, tag)
        if se is not None:
            sigerr[tag] = se
    if stage0:
        fig_alarm(stage0, os.path.join(figs, 'regiongp_alarm.png'))
        print('[intuitive] wrote regiongp_alarm.png')
    if sigerr:
        fig_map(sigerr, os.path.join(figs,
                                     'regiongp_sigma_vs_error_map.png'))
        print('[intuitive] wrote regiongp_sigma_vs_error_map.png')
        fig_binned(sigerr, os.path.join(
            figs, 'regiongp_sigma_vs_error_binned.png'))
        print('[intuitive] wrote regiongp_sigma_vs_error_binned.png')
    else:
        print('[intuitive] no sigma_err artifacts yet -- figures 2-3 '
              'pending the ORCD probe')


if __name__ == '__main__':
    main()
