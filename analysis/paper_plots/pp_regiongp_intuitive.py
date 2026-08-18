"""pp_regiongp_intuitive.py -- three paper-candidate figures for the
region-input heteroscedastic SVGP (the NEW model ONLY -- nothing from the
old 36-input GP / uq_* battery), Sanaa spec 2026-08-18: intuitive,
readable in seconds by a non-GP audience.

    regiongp_alarm.png                CROSS-GEOMETRY bar chart (Sanaa spec
                                      2026-08-18b): representative IND
                                      members of each geometry + the OOD
                                      prism on ONE axes, bars labeled by
                                      their PAPER Reynolds definitions;
                                      median epistemic v_GP normalized
                                      PER-FIT by that fit's pooled ID
                                      median (cross-fit outputscales
                                      differ); ID gray + shaded ID band,
                                      OOD colored, IQR whiskers. No
                                      submarine bar: no region-GP fit of
                                      the submarine exists (runs_piff has
                                      only piff_sub_gpres_v4nr*, checked
                                      on ORCD 2026-08-18).
    regiongp_sigma_vs_error_map.png   THE PRISM (FPSq-chirp) under the
                                      ISLAND region GP, 2x2 SNAPSHOT
                                      field figure (Sanaa 2026-08-18c):
                                      rows = frames nearest t/T_shed = 3
                                      and 30 (member's own clock, L004),
                                      columns = signed r_SVGP and
                                      sigma_SVGP at that instant; bwr
                                      257-LUT, gaussian interpolation,
                                      flow-bbox crop, one shared scale
                                      per column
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

CMAPS: the map pair is drawn as a FIELD plot on Sanaa's explicit
2026-08-18b order -- pp_style.CMAP_FIELD (bwr, 257-level LUT,
exact-white centre), interpolation='gaussian', 0-centred norm on the
signed residual; the strictly-positive sigma panel uses the UPPER half
of the same LUT from 0 (recorded judgment call in the sidecar).  This
per-figure order supersedes rule 10's seismic-for-error default HERE
only; everywhere else the field/error split stands.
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

# Cross-geometry alarm bars (Sanaa 2026-08-18b): (stage0 tag = the FIT the
# member is scored under, member, paper Re label, OOD?).  Re notation reads
# from paper/sgs_ieee/main.tex: Rey macro = mathrm{Re}, island Dcyl = D,
# cape Hcape = h_c (Table I), nuz = nu_0; the inlet-family superscript
# index U^{(k)}(t) is the generalisation-protocol figure's numbering of
# the MODULATED training families (pp_genprot_build COLS), which is the
# only assignment consistent with BOTH of Sanaa's examples (island
# modulated = U^{(1)} and cape = U^{(4)}): U^{(1)}=sine(P1), U^{(2)}=ramp,
# U^{(3)}=OU, U^{(4)}=telegraph.  The prism's chirped inlet is the
# protocol figure's un-indexed 'new modulation U(t)' -- no superscript.
ALARM_REPS = [
    ('fpc_reg_best', 'FPC-const',
     r'$\mathrm{Re}_D = 3900$', False),
    ('fpc_reg_best', 'FPC-sine',
     r'$\mathrm{Re}_D(t) = U^{(1)}(t)\,D/\nu_0$', False),
    ('cape_reg_best', 'FPCape-tel',
     r'$\mathrm{Re}_{h_c}(t) = U^{(4)}(t)\,h_c/\nu_0$', False),
    ('fpc_reg_prism_best', 'FPSq-chirp',
     r'$\mathrm{Re}_D(t) = U(t)\,D/\nu_0$', True),
]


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
def _pooled_id_median(stage0, tag):
    """Pooled ID median of per-pixel v_GP for ONE fit's stage0 probe:
    concatenated samples of the members the checkpoint was trained on.
    Per-fit by construction -- cross-fit outputscales differ, so no
    number from one fit ever normalizes another fit's bar."""
    z = stage0[tag]['samples']
    ids = [m for m in stage0[tag]['header']['trained_on'] if m in z.files]
    return np.median(np.concatenate([np.asarray(z[m]) for m in ids])), ids


def fig_alarm(stage0, out):
    """CROSS-GEOMETRY alarm bars (Sanaa 2026-08-18b): representative IND
    members of each geometry + the OOD prism on one axes.  Bar = the
    member's median per-pixel epistemic v_GP normalized by ITS fit's
    pooled ID median; whiskers = the member's own IQR on the same scale;
    shaded band = the normalized medians of ALL ID members of every fit
    drawn (not only the representative bars).  x labels are the paper's
    Reynolds definitions (main.tex Table I notation).  No submarine bar:
    no region-GP fit of the submarine exists (checked ORCD 2026-08-18)."""
    reps = [(tag, m, lab, ood) for (tag, m, lab, ood) in ALARM_REPS
            if tag in stage0]
    missing = [(tag, m) for (tag, m, _, _) in ALARM_REPS
               if tag not in stage0]
    pooled, id_lists = {}, {}
    for tag in {t for (t, _, _, _) in reps}:
        pooled[tag], id_lists[tag] = _pooled_id_median(stage0, tag)
    # the fpc fit appears under two probe tags (fpc_reg_best and the prism
    # rescoring fpc_reg_prism_best) -- SAME checkpoint, so their pooled ID
    # medians must agree or something upstream drifted (L003).
    tags_by_ck = {}
    for tag in pooled:
        tags_by_ck.setdefault(stage0[tag]['header']['ckpt'], []).append(tag)
    for ck, tags in tags_by_ck.items():
        vals = [pooled[t] for t in tags]
        if max(vals) / min(vals) > 1.02:
            raise SystemExit(f'pooled ID median differs across probes of '
                             f'the same ckpt {ck}: '
                             f'{dict(zip(tags, vals))} (L003)')
    # ID band: normalized medians of ALL ID members of every distinct FIT
    # (one probe tag per checkpoint, so no member is counted twice)
    band, band_members = [], []
    for ck, tags in tags_by_ck.items():
        tag = sorted(tags, key=lambda t: len(id_lists[t]))[-1]
        z = stage0[tag]['samples']
        for m in id_lists[tag]:
            band.append(float(np.median(np.asarray(z[m])) / pooled[tag]))
            band_members.append(f'{m} [{tag}]')
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhspan(min(band), max(band), color=C_ID_BAR, alpha=0.25, lw=0,
               zorder=1)
    rows = []
    ceilings = {}
    for i, (tag, m, lab, ood) in enumerate(reps):
        v = np.asarray(stage0[tag]['samples'][m])
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        n = q50 / pooled[tag]
        ax.bar(i, n, width=0.62, color=C_OOD if ood else C_ID_BAR,
               zorder=3)
        # zero-width IQR (the saturated prism) draws no whisker -- a
        # zero-length bar with caps reads as a plotting glitch (Sanaa
        # clarity fix 2026-08-18d)
        if (q75 - q25) / pooled[tag] > 1.0e-6:
            ax.errorbar(i, n, yerr=[[n - q25 / pooled[tag]],
                                    [q75 / pooled[tag] - n]],
                        fmt='none', ecolor='0.25', elinewidth=1.4,
                        capsize=3.5, zorder=4)
        if ood:
            # prior-ceiling level of THIS bar's fit: kernel outputscale
            # (the RBF v_GP bound) on the same per-fit ID-median scale
            ceilings[tag] = float(
                stage0[tag]['header']['kernel_outputscale']
                / pooled[tag])
        rows.append({'member': m, 'stage0_tag': tag,
                     'ckpt': stage0[tag]['header']['ckpt'],
                     'label': 'OOD' if ood else 'ID', 'x_label': lab,
                     'median_vgp': float(q50),
                     'iqr_vgp': [float(q25), float(q75)],
                     'iqr_whisker_drawn': bool((q75 - q25)
                                               / pooled[tag] > 1.0e-6),
                     'pooled_id_median_vgp_of_fit': float(pooled[tag]),
                     'normalized_median': float(n),
                     'n_px': int(v.size)})
    for c in ceilings.values():
        # dashed prior-ceiling line; NO on-canvas annotation (caption
        # explains it -- Sanaa clarity fix 2026-08-18d)
        ax.axhline(c, color='k', ls='--', lw=1.1, zorder=2)
    ax.axhline(1.0, color='k', ls=':', lw=1.0, zorder=2)
    ax.set_xticks(np.arange(len(reps)))
    ax.set_xticklabels([lab for (_, _, lab, _) in reps], rotation=18,
                       ha='right', fontsize=S.FS_TICK)
    # notation ruling 2026-08-18d: variance = sigma^2_SVGP, never v_GP
    ax.set_ylabel(r'$\sigma^2_{\rm SVGP}$ / ID median')
    ax.grid(alpha=0.25, lw=0.5, axis='y')
    # headroom above the dashed ceiling so it does not hug the frame, and
    # an OPAQUE legend so the full-width dashed line cannot strike its text
    top = max([r['normalized_median'] for r in rows]
              + list(ceilings.values()) + [max(band)])
    ax.set_ylim(0.0, top * 1.22)
    ax.legend(handles=[
        Patch(color=C_ID_BAR, label='ID member'),
        Patch(color=C_OOD, label='OOD member'),
        Patch(color=C_ID_BAR, alpha=0.25, label='ID range'),
        Line2D([], [], color='0.25', lw=1.4, label='IQR')],
        loc='upper left', framealpha=1.0, edgecolor='0.8')
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, facecolor='white')
    _sidecar(out, {
        'figure': 'regiongp_alarm.png',
        'spec': 'cross-geometry representative bars, Sanaa 2026-08-18b',
        'quantity': 'per-pixel EPISTEMIC v_GP (latent posterior variance, '
                    'likelihood noise excluded) -- unaffected by the '
                    'stage0 unit-noise defect; 40-frame stage0 npz',
        'normalization': 'PER-FIT pooled ID median (concatenated '
                         'per-pixel samples of the fit\'s trained_on '
                         'members); cross-fit outputscales differ, so '
                         'bars are only normalized within their own fit',
        'population': stage0[reps[0][0]]['header']['population'],
        'bars': rows,
        'id_band_normalized_medians': dict(zip(band_members,
                                               [float(b) for b in band])),
        'prior_ceiling_dashed_line': {
            'value_per_ood_fit': {t: float(c) for t, c in ceilings.items()},
            'meaning': 'kernel outputscale (the RBF bound on the '
                       'epistemic variance) / that fit\'s pooled ID '
                       'median -- the level a fully-saturated member is '
                       'pinned at; drawn dashed, unannotated (caption '
                       'explains), Sanaa clarity fix 2026-08-18d'},
        'submarine': 'OMITTED -- no region-GP fit of the submarine '
                     'exists (ORCD runs_piff has only '
                     'piff_sub_gpres_v4nr*, checked 2026-08-18)',
        'skipped_missing_tags': missing,
        'U_index_convention': 'U^(k) numbers the MODULATED training '
                              'inlet families: U^(1)=sine(P1), '
                              'U^(2)=ramp, U^(3)=OU, U^(4)=telegraph; '
                              'the prism chirp is the protocol figure\'s '
                              'un-indexed new-modulation U(t)'})
    plt.close(fig)


# ------------------------------------------------------------------ #
def fig_map(sigerr, out):
    """THE PRISM (FPSq-chirp) under the island region GP as a 2x2
    SNAPSHOT field figure (Sanaa 2026-08-18c, superseding both the
    accumulated-maps default and the earlier time-mean pair FOR THIS
    FIGURE): rows = the stored frames nearest (t-t0)/T_shed = 3 and 30
    on the member's own clock (fr_core registry values, L004), columns =
    the signed standardized SVGP residual r_SVGP and the total
    predictive sigma_SVGP at that instant.  bwr 257-LUT per pp_style
    (CMAP_FIELD; Sanaa's explicit per-figure order -- the residual is
    drawn as a field, not with the seismic error map),
    interpolation='gaussian', ONE shared scale per column across both
    rows, tight crop to the flow region.  No text on canvas beyond the
    four titles (name + t/T_shed, the aposteriori_vorticity template)
    and the two column colorbars."""
    tag = 'fpc_reg_prism_best'
    if tag not in sigerr:
        raise SystemExit('prism sigma_err artifacts missing -- figure 2 '
                         'needs the fpc_reg_prism_best probe output')
    se = sigerr[tag]
    member = 'FPSq-chirp'
    mp = np.load(os.path.join(se['dir'], f'map__{member}.npz'))
    if 'snap_r' not in mp.files:
        raise SystemExit('map__FPSq-chirp.npz has no snapshot dump -- '
                         'rerun the probe with --snap-times')
    valid = np.asarray(mp['valid'], bool)
    # crop: tight bbox around the valid/wake region (the conf's upstream
    # strip and sponge cuts leave a dead frame that wastes space)
    ys, xs = np.where(valid)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    # SNAPSHOT rows (Sanaa 2026-08-18c: supersedes the accumulated-maps
    # default FOR THIS FIGURE): stored frames nearest (t-t0)/T_shed = 3
    # and 30 on the member's own clock (fr_core MEMBERS: t_start=23.85,
    # T_shed=3.712797236995479 -- the run meta's mean_shed_period, L004).
    # The ACTUAL scored times ship in the npz and are what the canvas
    # labels state (integer only when within 0.05 T_shed of the target).
    T0, TS = 23.85, 3.712797236995479
    t_act = np.asarray(mp['snap_times_actual'], float)
    t_tgt = np.asarray(mp['snap_times_target'], float)
    tau = (t_act - T0) / TS
    r_rows = [np.asarray(mp['snap_r'][k], float)[y0:y1, x0:x1]
              for k in range(len(t_act))]
    s_rows = [np.asarray(mp['snap_sigma_tot'][k], float)[y0:y1, x0:x1]
              for k in range(len(t_act))]
    ny, nx = r_rows[0].shape

    # ONE shared scale per COLUMN across both rows (comparability order).
    # r: 0-centred at p99.5 of |r| pooled over BOTH snapshots.
    amax = float(np.nanpercentile(np.abs(np.stack(r_rows)), 99.5))
    cm_field = S.CMAP_FIELD.copy()
    cm_field.set_bad('0.75')
    # sigma JUDGMENT CALL (recorded; same as the accumulated version):
    # sigma_tot stays pinned near the saturated v_GP ceiling, so both
    # vmin=0 options render uniform red; the SAME bwr LUT is centred on
    # the POOLED (both snapshots) median with a symmetric pooled-p99.5
    # deviation range -- one scale for the column, so t=3 vs t=30 reads
    # directly; the colorbar carries the absolute values.
    s_pool = np.stack(s_rows)
    smed = float(np.nanmedian(s_pool))
    sdev = float(np.nanpercentile(np.abs(s_pool - smed), 99.5))

    def _tlab(k):
        return ('%d' % round(tau[k])) if abs(tau[k] - round(tau[k])) \
            <= 0.05 else ('%.1f' % tau[k])

    fig, axs = plt.subplots(2, 2, figsize=(7.6, 1.9 + 5.4 * ny / nx),
                            constrained_layout=True)
    ims = []
    for k in range(2):
        panels = [
            (axs[k, 0], r_rows[k], r'$r_{\rm SVGP}$', cm_field,
             -amax, amax),
            (axs[k, 1], s_rows[k], r'$\sigma_{\rm SVGP}$', cm_field,
             smed - sdev, smed + sdev),
        ]
        for j, (ax, fld, ttl, cm, lo, hi) in enumerate(panels):
            im = ax.imshow(fld, origin='lower', cmap=cm, vmin=lo,
                           vmax=hi, interpolation='gaussian',
                           aspect='equal')
            # the suite's snapshot-time template (aposteriori_vorticity):
            # '<name>        $t/T_shed = N$'
            ax.set_title('%s        $t/T_{\\mathrm{shed}} = %s$'
                         % (ttl, _tlab(k)))
            ax.set_xticks([])
            ax.set_yticks([])
            if k == 0:
                ims.append(im)
    for j in range(2):
        cb = fig.colorbar(ims[j], ax=[axs[0, j], axs[1, j]],
                          fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=S.FS_TICK)
    fig.savefig(out, dpi=DPI, facecolor='white', bbox_inches='tight')
    cc = se['header']['consistency_check']
    _sidecar(out, {
        'figure': 'regiongp_sigma_vs_error_map.png',
        'spec': '2x2 SNAPSHOT version, Sanaa 2026-08-18c -- her explicit '
                'order supersedes the accumulated-maps default (and the '
                'single-frame-phase-artifact caution) FOR THIS FIGURE: '
                'rows = the two instants, columns = r_SVGP / sigma_SVGP',
        'member': member, 'label': 'OOD (geometry + inlet modulation)',
        'ckpt': se['header']['ckpt'],
        'time_convention': '(t - t_start)/T_shed on the member\'s OWN '
                           'clock: t_start=23.85, '
                           'T_shed=3.712797236995479 (fr_core MEMBERS '
                           'registry = the run meta\'s '
                           'nr_common.mean_shed_period; L004, not '
                           're-derived from a Strouhal number)',
        'snap_times_target_t': [float(v) for v in t_tgt],
        'snap_times_actual_t': [float(v) for v in t_act],
        'snap_tau_actual': [float(v) for v in tau],
        'snap_frames': [int(v) for v in np.asarray(mp['snap_frames'])],
        'grid_full': [int(valid.shape[0]), int(valid.shape[1])],
        'crop_flow_bbox_rows_cols': [int(y0), int(y1), int(x0), int(x1)],
        'population': se['header']['population'],
        'units': se['header']['residual_units'],
        'left_column': 'SNAPSHOT signed standardized SVGP residual r = '
                       'y/sigma_loc - pred_std at the stored frame',
        'sigma_total': 'sqrt(v_GP + sigma_n^2(region, xi)) with the '
                       'checkpoint FROZEN noise table (stage0 unit-noise '
                       'defect corrected)',
        'noise_table_consistency': cc,
        'colormap': 'pp_style.CMAP_FIELD bwr 257-LUT (exact-white '
                    'centre, mirror-symmetric; assert_field_lut at '
                    'import); Sanaa explicit order for THIS figure: '
                    'field styling, not the seismic error map',
        'interpolation': 'gaussian (H5 field-panel convention)',
        'color_scales': 'ONE shared scale per COLUMN across both rows '
                        '(comparability order): r 0-centred at pooled '
                        'p99.5|r|; sigma centred on the pooled median '
                        'with symmetric pooled-p99.5 deviation range '
                        '(same judgment call as before: sigma stays '
                        'pinned near the saturated v_GP ceiling, both '
                        'vmin=0 options render uniform red; colorbar '
                        'carries absolute values)',
        'sigma_center_value': smed,
        'sigma_dev_range': sdev,
        'signed_vmax': amax,
        'canvas_time_labels': 't/T_shed integer only when the actual '
                              'scored frame is within 0.05 T_shed of '
                              'it, else one decimal of the ACTUAL value '
                              '(aposteriori_vorticity title template)',
        'invalid_pixels': 'grey 0.75 (body + strip remnant inside crop)'})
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
        # notation ruling 2026-08-18d: the sigma axis names the model
        ax.set_xlabel(r'predicted $\sigma_{\rm SVGP}$')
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
    if 'fpc_reg_prism_best' in sigerr:
        fig_map(sigerr, os.path.join(figs,
                                     'regiongp_sigma_vs_error_map.png'))
        print('[intuitive] wrote regiongp_sigma_vs_error_map.png')
    else:
        print('[intuitive] prism sigma_err artifacts missing -- map pair '
              'not drawn')
    if sigerr:
        fig_binned(sigerr, os.path.join(
            figs, 'regiongp_sigma_vs_error_binned.png'))
        print('[intuitive] wrote regiongp_sigma_vs_error_binned.png')
    else:
        print('[intuitive] no sigma_err artifacts yet -- figures 2-3 '
              'pending the ORCD probe')


if __name__ == '__main__':
    main()
