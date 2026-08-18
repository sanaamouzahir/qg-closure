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
signed residual.  This per-figure order supersedes rule 10's
seismic-for-error default HERE only; everywhere else the field/error
split stands.  Sigma panels use CMAP_SIGMA = viridis (2026-08-18h
white-patch ruling: magma's near-white top read as blank/no-data on
saturated wake cores; viridis ends at unambiguous yellow, and with the
grey-unscored overlay white now appears ONLY on the obstacle body).

DISPLAY VERDICTS 2026-08-18h (this revision):
  GREY UNSCORED  every unscored pixel (valid==0: masked obstacle disc,
                 sponge band, borders) is flat light grey (0.85),
                 overpainted with interpolation='nearest' ON TOP of the
                 gaussian-interpolated field, which is itself drawn from
                 a contrast-free nearest-scored fill -- grey can neither
                 bleed in nor out.  Body stays WHITE inside its black
                 chi contour (white/grey/flow all separable).
  TRUE-r TITLE   the left panel is the TRUE residual r = y/sigma_loc -
                 pred_std (the CNN's residual, the SVGP's TARGET) --
                 titled exactly $r$, no SVGP tag.
  snapM SET      1x3 [r | r_hat_SVGP | sigma_SVGP] with the SVGP
                 posterior mean on the SAME scale as r, epistemic sigma
                 on the acbc0bc tight per-fit range.

ORDERS 2026-08-18i (this revision):
  snapM _thr     thresholded DISPLAY variants of the snapM set: r drawn
                 only where |r| > 0.005 (exact 0 -> white elsewhere);
                 r_hat/sigma panels masked to the SAME pixel set; the
                 scored population underneath is unchanged (L001).
  snapY SET      1x2 [y_hat_CNN | y/sigma_loc] a-priori fields
                 (snap_pred_std / snap_ystd: CNN on fDNS input, no
                 rollout), one shared bwr scale per figure.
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
# Tick labels PREFIX the geometry word (Sanaa 2026-08-18e legibility
# redesign: which member is which geometry must be unambiguous; the
# paper-notation Re strings stay).
ALARM_REPS = [
    ('fpc_reg_best', 'FPC-const',
     'Island: ' + r'$\mathrm{Re}_D = 3900$', False),
    ('fpc_reg_best', 'FPC-sine',
     'Island: ' + r'$\mathrm{Re}_D(t) = U^{(1)}(t)\,D/\nu_0$', False),
    ('cape_reg_best', 'FPCape-tel',
     'Cape: ' + r'$\mathrm{Re}_{h_c}(t) = U^{(4)}(t)\,h_c/\nu_0$', False),
    ('fpc_reg_prism_best', 'FPSq-chirp',
     'Prism: ' + r'$\mathrm{Re}_D(t) = U(t)\,D/\nu_0$', True),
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
        # NO whiskers at all (Sanaa 2026-08-18e: the 'rectangles' read as
        # noise -- the shaded IND band alone carries the spread, and it
        # is named in the legend)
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
    # notation rulings: variance = sigma^2_SVGP (2026-08-18d) and
    # in-distribution is the paper's 'IND', never 'ID' (2026-08-18e)
    # y-label = the mathematical form that is TRUE of the plotted data
    # (Sanaa 2026-08-18f): each bar is the member's median sigma^2_SVGP
    # normalized by ITS fit's pooled IND median -- the ratio label, not
    # the bare median (cross-fit comparability requires the normalization)
    ax.set_ylabel(r'$\mathrm{median}(\sigma^2_{\rm SVGP})\,/\,'
                  r'\mathrm{median}_{\rm IND}(\sigma^2_{\rm SVGP})$')
    ax.grid(alpha=0.25, lw=0.5, axis='y')
    # headroom above the dashed ceiling so it does not hug the frame, and
    # an OPAQUE legend so the full-width dashed line cannot strike its text
    top = max([r['normalized_median'] for r in rows]
              + list(ceilings.values()) + [max(band)])
    ax.set_ylim(0.0, top * 1.22)
    # legend names EVERY drawn element (Sanaa 2026-08-18e: the chart must
    # be self-explanatory without canvas text): the two bar colours, the
    # shaded IND band, the dashed prior ceiling
    ax.legend(handles=[
        Patch(color=C_ID_BAR, label='IND member'),
        Patch(color=C_OOD, label='OOD member'),
        Patch(color=C_ID_BAR, alpha=0.25, label='IND range'),
        Line2D([], [], color='k', ls='--', lw=1.1,
               label=r'$\sigma^2_{\rm SVGP}$ ceiling')],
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
        'redesign_20260818e': 'geometry words prefix the tick labels '
                              '(Island/Cape/Prism); IQR whiskers REMOVED '
                              'entirely (chosen over thin error lines -- '
                              'the shaded IND band alone carries the '
                              'spread and is named in the legend); '
                              'legend names every drawn element incl. '
                              'the dashed ceiling; in-distribution is '
                              'written IND everywhere (paper term)',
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
# SNAPSHOT GROUPS (Sanaa 2026-08-18f: IND pairs join the OOD ones).
# One group per FIT: within a group ONE shared r scale and ONE shared
# sigma scale across all its figures (IND + OOD compare directly).
# t_start / T_shed are the members' OWN registry values (fr_core
# MEMBERS/GEOM = the run meta's nr_common.mean_shed_period; L004 --
# read, never re-derived from a Strouhal number).
SNAP_GROUPS = [
    # (fit word, [(file short, sigma_err tag, member, IND/OOD, t0, T_shed)])
    ('island fit', [
        ('island', 'fpc_reg_ind_snap', 'FPC-const', 'IND',
         45.09, 2.9724018557226906),
        ('prism', 'fpc_reg_prism_best', 'FPSq-chirp', 'OOD',
         23.85, 3.712797236995479),
    ]),
    ('cape fit', [
        ('cape_ind', 'cape_reg_ind_snap', 'FPCape-const', 'IND',
         45.0, 6.302657647272031),
        ('cape', 'cape_reg_best', 'FPCape-const_short', 'OOD',
         10.35, 6.3356849003810565),
    ]),
]
SNAP_TAGS = [s[1] for _, mm in SNAP_GROUPS for s in mm]
L_DOMAIN = 8.0 * np.pi          # cylinder/cape/prism domains are 8pi squares
# member chi_obs maps for the obstacle treatment (trimmed from the ORCD
# pull; meta key inside carries source + sha256 -- L017)
CHI_NPZ = os.path.join(HERE, 'data', 'chi_obs_coarse_snapmembers.npz')


def _nn_fill(field, valid):
    """Nearest-scored-neighbour fill of unscored pixels (scipy EDT).
    The template mechanism transplanted to a colormap with no neutral
    centre: imshow(interpolation='gaussian') resamples the DATA array,
    so any constant fill that contrasts with its surroundings bleeds a
    halo ring into the flow (the fr_core.display docstring's mechanism;
    zero only works on CMAP_FIELD because its 257-LUT centre is exact
    white).  Filling each unscored pixel with its nearest scored value
    gives the interpolator zero contrast to spread -- no halo, and no
    invented structure beyond a half-cell continuation."""
    from scipy import ndimage
    idx = ndimage.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True)
    return field[tuple(idx)]


# ---- display verdicts 2026-08-18h (shared by every snapshot figure) --- #
GREY_UNSCORED = 0.85     # flat light grey for all unscored px
# sigma colormap: viridis, NOT magma (2026-08-18h ruling: magma's
# near-white top rendered saturated wake cores as a blank-looking patch;
# viridis ends at unambiguous yellow, contains no white, and keeps a
# perceptually-uniform ramp).  White is reserved for the obstacle body
# (and r ~ 0 on the bwr panel); grey means unscored, nothing else.
CMAP_SIGMA = 'viridis'
# snapM epistemic-sigma ranges, per fit: the acbc0bc pooled p0.5..p99.5
# values (Sanaa order 2026-08-18h names them verbatim).  Recomputed
# pooled values are gated against these within 2% (L003) -- the arrays
# are unchanged, so drift = upstream change, STOP.
SNAPM_SIGMA_RANGE = {'island fit': (0.139, 0.265),
                     'cape fit': (0.122, 0.302)}
# the giant-disc finding (confirmed 2026-08-18 from the stored arrays):
# recorded verbatim in every sigma-panel sidecar so captions can state it
DISC_NOTE = (
    'the large disc with a sharp circular edge around the obstacle in '
    'the sigma panels is MODEL STRUCTURE, not mask or rendering: the '
    'body-region coordinate xi = clip(sdf, 0, sdf_clip_D*D)/(sdf_clip_D'
    '*D) saturates at sdf = sdf_clip_D*D = 2D, so the region-resolved '
    'kernel inputs and the frozen noise table are constant outside that '
    'circle and vary inside it (measured on FPC-const tau=3: sigma_n^2 '
    'locks to exactly 0.0446 for sdf/D >= 1.98, varies 0.011-0.034 '
    'inside -- the jump sits between sdf/D 1.93 and 1.98)')


def _grey_overlay(ax, valid, extent, grey=GREY_UNSCORED):
    """Flat-grey overpaint of every unscored pixel.  Drawn ON TOP of the
    interpolated field as an RGBA layer with interpolation='nearest', so
    the grey can never bleed into scored pixels through the gaussian
    resampler; the field below is drawn from a contrast-free
    nearest-scored fill (_nn_fill), so nothing bleeds outward either --
    the established two-layer mechanism (Sanaa 2026-08-18h)."""
    rgba = np.zeros(valid.shape + (4,), np.float32)
    rgba[~valid] = (grey, grey, grey, 1.0)
    ax.imshow(rgba, origin='lower', extent=extent,
              interpolation='nearest', aspect='equal', zorder=2)


def _draw_panel(fig, ax, fld, valid, coord, chi, extent, win, title,
                cmap, lo, hi, dotted_level=None, dotted_field=None):
    """One snapshot panel, the template mechanics + the 2026-08-18h
    verdicts: gaussian-interpolated field from a nearest-scored fill,
    flat-grey unscored overlay (nearest), WHITE body inside the black
    chi=0.5 outline, optional dotted overlay contour (region boundary
    variant).  Returns the imshow handle (colorbar attached here)."""
    im = ax.imshow(_nn_fill(np.where(valid, np.nan_to_num(
                       np.asarray(fld, float)), 0.0), valid),
                   origin='lower', cmap=cmap, vmin=lo, vmax=hi,
                   interpolation='gaussian', aspect='equal',
                   extent=extent, zorder=1)
    _grey_overlay(ax, valid, extent)
    ax.contourf(coord, coord, chi, levels=[0.5, float(chi.max()) + 1.0],
                colors='white', zorder=3)
    ax.contour(coord, coord, chi, levels=[0.5], colors='k',
               linewidths=1.3, zorder=4)
    if dotted_level is not None:
        ax.contour(coord, coord, dotted_field, levels=[dotted_level],
                   colors='k', linewidths=0.8, linestyles=':', zorder=4)
    ax.set_title(title, fontsize=11.5)
    ax.set_xlim(win[0], win[1])
    ax.set_ylim(win[2], win[3])
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.020, pad=0.012)
    return im


OBSTACLE_META = {
    'outline': 'ax.contour(member chi_obs, levels=[0.5], k, lw=1.3) -- '
               'the template\'s own source (fr_core CHI), NOT the '
               'smoothed sdf=0 level',
    'unscored': 'ALL unscored px (valid==0: masked disc, sponge band, '
                'borders) flat grey %.2f, overpainted with '
                'interpolation=nearest ON TOP of the gaussian-'
                'interpolated field; the field below is a contrast-free '
                'nearest-scored EDT fill, so grey bleeds neither in nor '
                'out (Sanaa 2026-08-18h mechanism)' % GREY_UNSCORED,
    'body': 'WHITE contourf inside chi=0.5 under the black outline -- '
            'body (white, outlined) / no-data (grey) / r~0 or low-'
            'sigma (in-flow colors) all separable; chosen over grey '
            'body because white-in-grey reads as the obstacle at a '
            'glance and matches the template\'s blank-body look',
    'chi_source': CHI_NPZ,
    'chi_vs_probe_sdf': 'chi_obs>0.5 pixel-set == probe sdf<0 asserted '
                        '(L008)'}


def fig_snapshots(sigerr, figs):
    """EIGHT snapshot field figures (Sanaa 2026-08-18f: IND pairs join
    the OOD ones): ONE FIGURE PER (member, time), each a 1x2 pair
    [r_SVGP | sigma_SVGP].  Island fit: FPC-const (IND) + FPSq-chirp
    (OOD prism); cape fit: FPCape-const (IND) + FPCape-const_short
    (OOD).  Times = the stored frames nearest (t-t0)/T_shed = 3 and 20
    on each member's own clock (registry values, L004).

    THE TEMPLATE IS THE PAPER'S FIELD PLOT, pp_paper_result_figs.
    aposteriori_vorticity, cloned call for call: same panel width
    (pw=3.35) and crop-aspect figure sizing, constrained layout with the
    same pads, imshow(origin='lower', interpolation='gaussian',
    aspect='equal', extent=[0,L,0,L]), title template
    '%s        $t/T_shed = N$' at fontsize 11.5, supxlabel/supylabel
    x/y at 12.0, colorbar fraction=0.020 pad=0.012, dpi 220, grid off,
    enstrophy-style 99% crop box (_vort_box, the template's own
    function, fed r^2) with the 0.05 margin.

    OBSTACLE + UNSCORED TREATMENT -- the 2026-08-18h verdicts, shared
    via _draw_panel: every panel's field is gaussian-interpolated from
    a contrast-free nearest-scored fill (_nn_fill), then ALL unscored
    px are overpainted flat grey with interpolation='nearest'
    (_grey_overlay -- grey bleeds neither in nor out), the body is
    painted WHITE inside the black chi=0.5 outline (member's own
    chi_obs, chi>0.5 asserted == probe sdf<0, L008).

    Colour: r signed -> pp_style.CMAP_FIELD (bwr 257) 0-centred; sigma
    positive -> CMAP_SIGMA (viridis, 2026-08-18h ruling), 0-anchored.
    Titles: the left panel is the TRUE residual, titled exactly $r$.

    COMPARABILITY (Sanaa 2026-08-18f): per FIT (island / cape), ONE r
    scale and ONE sigma scale shared across ALL its figures -- IND and
    OOD, tau=3 and tau=20 -- pooled p99.5 over every scored px of the
    four frames.  Crop stays per member (its own wake).  A group is
    drawn only when BOTH members' snapshot dumps exist, so no figure
    ever ships on a half-shared scale."""
    from pp_paper_result_figs import _vort_box
    chz = np.load(CHI_NPZ)
    written = []
    for fit, specs in SNAP_GROUPS:
        mem_data = []
        for short, tag, member, lab, T0, TS in specs:
            if tag not in sigerr:
                print(f'[intuitive] snapshots {fit}: tag {tag} missing '
                      f'-- group skipped (shared scales need all members)')
                break
            se = sigerr[tag]
            mp = np.load(os.path.join(se['dir'], f'map__{member}.npz'))
            if 'snap_r' not in mp.files:
                print(f'[intuitive] snapshots {fit}: map__{member}.npz '
                      f'has no snapshot dump -- group skipped')
                break
            valid = np.asarray(mp['valid'], bool)
            sdf = np.asarray(mp['sdf'], float)
            chi = np.asarray(chz[f'{member}_chi_obs'], float)
            # L008: the chi map (pull artifact) against the probe's sdf
            # (checkpoint conf artifact) -- independently produced
            assert np.array_equal(chi > 0.5, sdf < 0.0), \
                f'{member}: chi_obs>0.5 pixel-set != probe sdf<0'
            mem_data.append((short, tag, member, lab, T0, TS, se, mp,
                             valid, chi))
        if len(mem_data) != len(specs):
            continue
        # ONE scale per quantity per FIT: pooled p99.5 over every
        # scored px of all members' snapshot frames
        r_all, s_all = [], []
        for *_x, mp, valid, _chi in mem_data:
            for k in range(len(np.asarray(mp['snap_times_actual']))):
                r_all.append(np.asarray(mp['snap_r'][k], float)[valid])
                s_all.append(np.asarray(mp['snap_sigma_tot'][k],
                                        float)[valid])
        rmax = float(np.nanpercentile(np.abs(np.concatenate(r_all)), 99.5))
        smax = float(np.nanpercentile(np.concatenate(s_all), 99.5))
        for short, tag, member, lab, T0, TS, se, mp, valid, chi in mem_data:
            t_tgt = np.asarray(mp['snap_times_target'], float)
            t_act = np.asarray(mp['snap_times_actual'], float)
            tau_act = (t_act - T0) / TS
            tau_tgt = (t_tgt - T0) / TS
            N = valid.shape[0]
            dx = L_DOMAIN / N
            coord = (np.arange(N) + 0.5) * dx
            r_raw = [np.asarray(mp['snap_r'][k], float)
                     for k in range(len(t_act))]
            s_raw = [np.asarray(mp['snap_sigma_tot'][k], float)
                     for k in range(len(t_act))]
            # ONE crop per member: the template's own box, union over the
            # two frames' r^2 (the residual is the figure's field)
            win, box_rec = _vort_box(
                [(f'tau{k}',
                  np.where(valid, np.nan_to_num(r_raw[k]), 0.0))
                 for k in range(len(r_raw))], valid, coord)
            # clamp the margined box to the SCORED bbox: the 0.05 margin
            # otherwise reaches into the unscored sponge frame (no data)
            ys, xs = np.where(valid)
            win = [max(win[0], float(coord[xs.min()])),
                   min(win[1], float(coord[xs.max()])),
                   max(win[2], float(coord[ys.min()])),
                   min(win[3], float(coord[ys.max()]))]
            box_rec['clamped_to_scored_bbox'] = win
            cc = se['header']['consistency_check']

            def _tlab(k):
                return ('%d' % round(tau_act[k])) \
                    if abs(tau_act[k] - round(tau_act[k])) <= 0.05 \
                    else ('%.1f' % tau_act[k])

            for k in range(len(t_act)):
                ar = (win[3] - win[2]) / (win[1] - win[0])
                pw = 3.35
                fig, axs = plt.subplots(
                    1, 2, figsize=(2 * pw + 0.95, pw * ar + 0.95),
                    sharex=True, sharey=True, layout='constrained')
                fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01,
                                            wspace=0.02, hspace=0.03)
                extent = [0.0, L_DOMAIN, 0.0, L_DOMAIN]
                for ax, fld, pname, cm, lo, hi in (
                        (axs[0], r_raw[k], r'$r$', S.CMAP_FIELD,
                         -rmax, rmax),
                        (axs[1], s_raw[k], r'$\sigma_{\rm SVGP}$',
                         CMAP_SIGMA, 0.0, smax)):
                    _draw_panel(fig, ax, fld, valid, coord, chi, extent,
                                win,
                                '%s        $t/T_{\\mathrm{shed}} = %s$'
                                % (pname, _tlab(k)), cm, lo, hi)
                fig.supxlabel(r'$x$', fontsize=12.0)
                fig.supylabel(r'$y$', fontsize=12.0)
                # file name keyed to the ACTUAL scored tau, not the
                # request: FPCape-const's record ends at t=119.70, so
                # the tau=20 request resolves to tau~11.9 -- a file
                # named tau20 over an 11.9 canvas would be a wrong-name
                # booby trap (L010 spirit)
                name = 'regiongp_snap_%s_tau%d.png' % (
                    short, int(round(tau_act[k])))
                out = os.path.join(figs, name)
                fig.savefig(out, dpi=DPI, facecolor='white')
                plt.close(fig)
                _sidecar(out, {
                    'figure': name,
                    'spec': 'snapshot field pair, Sanaa 2026-08-18f '
                            '(IND+OOD set, shared per-fit scales) + '
                            '2026-08-18h display verdicts (grey '
                            'unscored, true-r retitle, viridis sigma)',
                    'fit': fit, 'label': lab,
                    'template': 'pp_paper_result_figs.'
                                'aposteriori_vorticity cloned: pw=3.35 '
                                '+ crop-aspect sizing, constrained pads '
                                '0.01/0.01/0.02, gaussian interpolation, '
                                'title \'%s  t/T_shed = N\' @11.5, sup '
                                'x/y @12.0, colorbar fraction=0.020 '
                                'pad=0.012, dpi 220, 99-percent '
                                '_vort_box crop on r^2',
                    'r_title': 'retitled exactly $r$ (Sanaa 2026-08-18h: '
                               'it is the TRUE residual y/sigma_loc - '
                               'pred_std -- the CNN\'s residual, the '
                               'SVGP\'s TARGET; the SVGP tag was wrong)',
                    'sigma_cmap': 'viridis (2026-08-18h white-patch '
                                  'ruling; magma\'s near-white top read '
                                  'as blank on saturated wake cores)',
                    'sigma_disc_structure': DISC_NOTE,
                    'obstacle_treatment': OBSTACLE_META,
                    'member': member, 'ckpt': se['header']['ckpt'],
                    'time_convention': f'(t - t_start)/T_shed, '
                                       f't_start={T0}, T_shed={TS} '
                                       f'(fr_core MEMBERS registry, '
                                       f'L004)',
                    'tau_target': float(tau_tgt[k]),
                    't_target': float(t_tgt[k]),
                    't_actual_stored_frame': float(t_act[k]),
                    'tau_actual': float(tau_act[k]),
                    'frame_index': int(np.asarray(mp['snap_frames'])[k]),
                    'population': se['header']['population'],
                    'units': se['header']['residual_units'],
                    'noise_table_consistency': cc,
                    'r_scale': '0-centred CMAP_FIELD (bwr 257), +/- '
                               'pooled p99.5 |r| over ALL FOUR frames '
                               'of the %s (IND+OOD, tau 3 and 20) '
                               '= %.4g' % (fit, rmax),
                    'sigma_scale': '0-anchored CMAP_MAG (magma, '
                                   'protocol 3.2), vmax = pooled p99.5 '
                                   'over the same four frames = %.4g; '
                                   'near-uniform rendering on a '
                                   'saturated member is the physics, '
                                   'not a defect' % smax,
                    'crop': box_rec,
                    'domain_L': float(L_DOMAIN), 'grid_N': int(N)})
                written.append(name)
                print(f'[intuitive] wrote {name} (tau_actual '
                      f'{tau_act[k]:.2f}, frame t={t_act[k]:.4f})')
    return written


# ------------------------------------------------------------------ #
# ALTERNATE SET (Sanaa 2026-08-18g, pending her pick -- the originals
# stay untouched):
#   regiongp_snapE_<m>_tau<N>.png      sigma panel = EPISTEMIC std only
#                                      sqrt(v_GP) (snap_sigma_gp, the
#                                      extended probe dump), tight range
#                                      [pooled p0.5, pooled p99.5] per
#                                      fit; r panel unchanged.
#   regiongp_snapE_<m>_tau<N>_r5.png   same, r colorbar FIXED at [-5,5]
#                                      (Sanaa follow-up: low-amplitude
#                                      stripes sit in the near-white
#                                      band).  Folded into the snapE set
#                                      (naming judgment call): the snapE
#                                      sigma panel is the replacement
#                                      candidate, so the r5 range rides
#                                      on it; the plain snapE keeps the
#                                      r-unchanged baseline.
#   regiongp_alarm_violin.png          per-window median sigma^2_SVGP in
#                                      RAW units, no normalization; one
#                                      jittered marker per window;
#                                      dashed prior ceiling per panel.

# member -> the stage0_vgp tag whose 40-frame per-pixel pool cross-checks
# the snapshot epistemic fields (L003: two independently produced reads
# of the same quantity)
SNAPE_VGP_TAG = {'FPC-const': 'fpc_reg_best',
                 'FPSq-chirp': 'fpc_reg_prism_best',
                 'FPCape-const': 'cape_reg_best',
                 'FPCape-const_short': 'cape_reg_best'}

# violin member rosters: (stage0 tag, member, x label, ood?).  Re strings
# follow the alarm-bar convention (main.tex Table I notation; U^(k)
# numbers the modulated TRAINING inlet families: U^(1)=sine(P1),
# U^(2)=ramp, U^(3)=OU, U^(4)=telegraph, and U^(5)=sine(P/2) -- the one
# modulated training family the alarm chart never needed; judgment call
# recorded in the sidecar).  Constant-inlet Re values from main.tex
# tab:dimensions: island 3900, cape 12500, altered-aspect-ratio cape 8500.
VIOLIN_PANELS = [
    ('Island fit', [
        ('fpc_reg_best', 'FPC-const',
         'Island: ' + r'$\mathrm{Re}_D = 3900$', False),
        ('fpc_reg_best', 'FPC-sine',
         'Island: ' + r'$\mathrm{Re}_D(t) = U^{(1)}(t)\,D/\nu_0$', False),
        ('fpc_reg_best', 'FPC-ramp',
         'Island: ' + r'$\mathrm{Re}_D(t) = U^{(2)}(t)\,D/\nu_0$', False),
        ('fpc_reg_best', 'FPC-ou',
         'Island: ' + r'$\mathrm{Re}_D(t) = U^{(3)}(t)\,D/\nu_0$', False),
        ('fpc_reg_best', 'FPC-telS-A',
         'Island: ' + r'$\mathrm{Re}_D(t) = U^{(4)}(t)\,D/\nu_0$', True),
        ('fpc_reg_prism_best', 'FPSq-chirp',
         'Prism: ' + r'$\mathrm{Re}_D(t) = U(t)\,D/\nu_0$', True),
    ]),
    ('Cape fit', [
        ('cape_reg_best', 'FPCape-const',
         'Cape: ' + r'$\mathrm{Re}_{h_c} = 12500$', False),
        ('cape_reg_best', 'FPCape-sine',
         'Cape: ' + r'$\mathrm{Re}_{h_c}(t) = U^{(1)}(t)\,h_c/\nu_0$',
         False),
        ('cape_reg_best', 'FPCape-sine_Phalf',
         'Cape: ' + r'$\mathrm{Re}_{h_c}(t) = U^{(5)}(t)\,h_c/\nu_0$',
         False),
        ('cape_reg_best', 'FPCape-ramp',
         'Cape: ' + r'$\mathrm{Re}_{h_c}(t) = U^{(2)}(t)\,h_c/\nu_0$',
         False),
        ('cape_reg_best', 'FPCape-ou',
         'Cape: ' + r'$\mathrm{Re}_{h_c}(t) = U^{(3)}(t)\,h_c/\nu_0$',
         False),
        ('cape_reg_best', 'FPCape-tel',
         'Cape: ' + r'$\mathrm{Re}_{h_c}(t) = U^{(4)}(t)\,h_c/\nu_0$',
         False),
        ('cape_reg_best', 'FPCape-const_short',
         'Cape (alt. aspect): ' + r'$\mathrm{Re}_{h_c} = 8500$', True),
    ]),
]


def fig_alarm_violin(stage0, out):
    """Detection plot rebuild (Sanaa 2026-08-18g): RAW per-window median
    epistemic sigma^2_SVGP, no ratio/normalization.  Two panels (island
    fit | cape fit) -- raw units never cross fits, so nothing here needs
    the bar chart's per-fit normalization.  One jittered marker per
    window (the stage0 <member>__frame_med arrays: median over the
    frame's valid pixels of the latent posterior variance, likelihood
    noise excluded); short horizontal tick = the member's median-of-
    windows; dashed line = the fit's kernel outputscale, the RBF prior
    ceiling v_GP can never exceed.  No violin/box outlines: 23-40
    windows per member are too few for a clean KDE and the box duplicated
    the tick (judgment call, recorded in the sidecar)."""
    rng = np.random.default_rng(0)
    # same-ckpt cross-probe drift guard as fig_alarm (L003)
    tags = sorted({t for _, mm in VIOLIN_PANELS for (t, *_r) in mm
                   if t in stage0})
    pooled = {t: _pooled_id_median(stage0, t)[0] for t in tags}
    by_ck = {}
    for t in tags:
        by_ck.setdefault(stage0[t]['header']['ckpt'], []).append(t)
    for ck, tg in by_ck.items():
        vals = [pooled[t] for t in tg]
        if max(vals) / min(vals) > 1.02:
            raise SystemExit(f'pooled ID median differs across probes of '
                             f'the same ckpt {ck}: '
                             f'{dict(zip(tg, vals))} (L003)')
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=False)
    meta_panels = []
    for ax, (fit, roster) in zip(axs, VIOLIN_PANELS):
        roster = [rr for rr in roster if rr[0] in stage0]
        rows = []
        ceil = None
        for i, (tag, m, lab, ood) in enumerate(roster):
            z = stage0[tag]['samples']
            fm = np.asarray(z[m + '__frame_med'], float)
            col = C_OOD if ood else C_ID_BAR
            ax.plot(i + rng.uniform(-0.16, 0.16, fm.size), fm, 'o',
                    ms=3.4, mfc=col, mec='none', alpha=0.75, zorder=3)
            med = float(np.median(fm))
            ax.plot([i - 0.24, i + 0.24], [med, med], '-',
                    color='0.15' if not ood else C_OOD, lw=2.0, zorder=4)
            ceil = float(stage0[tag]['header']['kernel_outputscale'])
            rows.append({'member': m, 'stage0_tag': tag,
                         'ckpt': stage0[tag]['header']['ckpt'],
                         'label': 'OOD' if ood else 'IND', 'x_label': lab,
                         'n_windows': int(fm.size),
                         'window_medians_vgp_raw_min_med_max':
                             [float(fm.min()), med, float(fm.max())],
                         'kernel_outputscale': ceil})
        ax.axhline(ceil, color='k', ls='--', lw=1.2, zorder=2)
        ax.set_xticks(np.arange(len(roster)))
        ax.set_xticklabels([lab for (_, _, lab, _) in roster],
                           rotation=28, ha='right', fontsize=S.FS_TICK - 1)
        ax.set_title(fit)
        ax.grid(alpha=0.25, lw=0.5, axis='y')
        ax.set_ylim(0.0, ceil * 1.18)
        meta_panels.append({'fit': fit, 'members': rows,
                            'prior_ceiling_outputscale': ceil})
    axs[0].set_ylabel(r'$\mathrm{median}_w(\sigma^2_{\rm SVGP})$')
    axs[0].legend(handles=[
        Line2D([], [], color=C_ID_BAR, marker='o', ls='none', ms=4.5,
               label='IND window'),
        Line2D([], [], color=C_OOD, marker='o', ls='none', ms=4.5,
               label='OOD window'),
        Line2D([], [], color='k', ls='--', lw=1.2,
               label=r'prior ceiling ($\sigma^2_{\rm SVGP}$ bound)')],
        loc='upper left', framealpha=1.0, edgecolor='0.8')
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, facecolor='white')
    _sidecar(out, {
        'figure': 'regiongp_alarm_violin.png',
        'status': 'ALTERNATE pending Sanaa pick (bar chart stays)',
        'spec': 'per-window median sigma^2_SVGP, RAW units, no '
                'normalization (Sanaa 2026-08-18g); one jittered marker '
                'per window; dashed prior ceiling per panel',
        'quantity': 'per-window (= per scored frame) median of per-pixel '
                    'EPISTEMIC v_GP (latent posterior variance, '
                    'likelihood noise excluded) -- the stage0 '
                    '<member>__frame_med arrays; RAW nondim GP-target '
                    'units squared',
        'population': stage0[tags[0]]['header']['population'],
        'panels': meta_panels,
        'no_violin_outline': '23-40 windows per member: too few for a '
                             'clean KDE; box outline duplicated the '
                             'median tick -- markers + tick only',
        'U_index_convention': 'U^(k) numbers the modulated TRAINING '
                              'inlet families: U^(1)=sine(P1), '
                              'U^(2)=ramp, U^(3)=OU, U^(4)=telegraph, '
                              'U^(5)=sine(P/2) (judgment call: the '
                              'alarm chart fixed 1-4; Phalf takes the '
                              'remaining index)',
        'same_ckpt_pooled_id_median_guard': {
            t: float(pooled[t]) for t in tags}})
    plt.close(fig)


def fig_snapshots_epistemic(sigerr, stage0, figs):
    """EPISTEMIC snapshot alternates (Sanaa 2026-08-18g).  Identical to
    fig_snapshots EXCEPT:
      - sigma panel plots snap_sigma_gp = sqrt(v_GP), the EPISTEMIC std
        alone (latent posterior; verified epistemic because the probe
        computes it from gp(z).variance BEFORE the likelihood -- the
        same read stage0_vgp documents as noise-free), on a TIGHT range
        [pooled p0.5, pooled p99.5] per fit (NOT 0-anchored: the
        0-anchored scale crushed the real contrast);
      - every figure ships twice: r panel on the pooled p99.5 scale
        (unchanged baseline) and a _r5 variant with the r colorbar FIXED
        at [-5, 5] (Sanaa follow-up).
    Consistency (L003) before anything is drawn: each snapshot frame's
    median v_GP must land inside the member's 40-frame stage0_vgp
    frame-median envelope widened by the stage0 band [0.8, 1.25] -- two
    independently produced reads of the same epistemic field."""
    from pp_paper_result_figs import _vort_box
    chz = np.load(CHI_NPZ)
    written = []
    for fit, specs in SNAP_GROUPS:
        mem_data = []
        for short, tag, member, lab, T0, TS in specs:
            if tag not in sigerr:
                print(f'[intuitive] snapE {fit}: tag {tag} missing -- '
                      f'group skipped')
                break
            se = sigerr[tag]
            mp = np.load(os.path.join(se['dir'], f'map__{member}.npz'))
            if 'snap_sigma_gp' not in mp.files:
                print(f'[intuitive] snapE {fit}: map__{member}.npz has '
                      f'no epistemic snapshot dump (extended probe not '
                      f'run) -- group skipped')
                break
            valid = np.asarray(mp['valid'], bool)
            sdf = np.asarray(mp['sdf'], float)
            chi = np.asarray(chz[f'{member}_chi_obs'], float)
            assert np.array_equal(chi > 0.5, sdf < 0.0), \
                f'{member}: chi_obs>0.5 pixel-set != probe sdf<0'
            # L003 epistemic cross-check vs the stage0_vgp pool
            vtag = SNAPE_VGP_TAG[member]
            if vtag not in stage0:
                print(f'[intuitive] snapE {fit}: stage0 tag {vtag} '
                      f'missing -- cross-check impossible, group skipped')
                break
            fm = np.asarray(
                stage0[vtag]['samples'][member + '__frame_med'], float)
            lo, hi = 0.8 * fm.min(), 1.25 * fm.max()
            snap_med = [float(np.median(
                np.asarray(mp['snap_sigma_gp'][k], float)[valid] ** 2))
                for k in range(len(np.asarray(mp['snap_times_actual'])))]
            for k, sm in enumerate(snap_med):
                if not (lo <= sm <= hi):
                    raise SystemExit(
                        f'{member} snapshot {k}: median v_GP {sm:.4g} '
                        f'outside stage0 envelope [{lo:.4g}, {hi:.4g}] '
                        f'(frame-med range [{fm.min():.4g}, '
                        f'{fm.max():.4g}] x band 0.8/1.25) -- L003 STOP')
            mem_data.append((short, tag, member, lab, T0, TS, se, mp,
                             valid, chi, snap_med, [float(lo), float(hi)]))
        if len(mem_data) != len(specs):
            continue
        r_all, g_all = [], []
        for *_x, mp, valid, _chi, _sm, _env in mem_data:
            for k in range(len(np.asarray(mp['snap_times_actual']))):
                r_all.append(np.asarray(mp['snap_r'][k], float)[valid])
                g_all.append(np.asarray(mp['snap_sigma_gp'][k],
                                        float)[valid])
        rmax = float(np.nanpercentile(np.abs(np.concatenate(r_all)), 99.5))
        g_cat = np.concatenate(g_all)
        gmin = float(np.nanpercentile(g_cat, 0.5))
        gmax = float(np.nanpercentile(g_cat, 99.5))
        print(f'[intuitive] snapE {fit}: shared r +/-{rmax:.4g}, '
              f'sigma_GP [{gmin:.4g}, {gmax:.4g}]')
        for (short, tag, member, lab, T0, TS, se, mp, valid, chi,
             snap_med, env) in mem_data:
            t_tgt = np.asarray(mp['snap_times_target'], float)
            t_act = np.asarray(mp['snap_times_actual'], float)
            tau_act = (t_act - T0) / TS
            tau_tgt = (t_tgt - T0) / TS
            N = valid.shape[0]
            dx = L_DOMAIN / N
            coord = (np.arange(N) + 0.5) * dx
            r_raw = [np.asarray(mp['snap_r'][k], float)
                     for k in range(len(t_act))]
            g_raw = [np.asarray(mp['snap_sigma_gp'][k], float)
                     for k in range(len(t_act))]
            win, box_rec = _vort_box(
                [(f'tau{k}',
                  np.where(valid, np.nan_to_num(r_raw[k]), 0.0))
                 for k in range(len(r_raw))], valid, coord)
            ys, xs = np.where(valid)
            win = [max(win[0], float(coord[xs.min()])),
                   min(win[1], float(coord[xs.max()])),
                   max(win[2], float(coord[ys.min()])),
                   min(win[3], float(coord[ys.max()]))]
            box_rec['clamped_to_scored_bbox'] = win
            cc = se['header']['consistency_check']

            def _tlab(k):
                return ('%d' % round(tau_act[k])) \
                    if abs(tau_act[k] - round(tau_act[k])) <= 0.05 \
                    else ('%.1f' % tau_act[k])

            for k in range(len(t_act)):
                for r_lo_hi, suffix in [((-rmax, rmax), ''),
                                        ((-5.0, 5.0), '_r5')]:
                    ar = (win[3] - win[2]) / (win[1] - win[0])
                    pw = 3.35
                    fig, axs = plt.subplots(
                        1, 2, figsize=(2 * pw + 0.95, pw * ar + 0.95),
                        sharex=True, sharey=True, layout='constrained')
                    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01,
                                                wspace=0.02, hspace=0.03)
                    extent = [0.0, L_DOMAIN, 0.0, L_DOMAIN]
                    for ax, fld, pname, cm, lo2, hi2 in (
                            (axs[0], r_raw[k], r'$r$', S.CMAP_FIELD,
                             r_lo_hi[0], r_lo_hi[1]),
                            (axs[1], g_raw[k], r'$\sigma_{\rm SVGP}$',
                             CMAP_SIGMA, gmin, gmax)):
                        _draw_panel(
                            fig, ax, fld, valid, coord, chi, extent, win,
                            '%s        $t/T_{\\mathrm{shed}} = %s$'
                            % (pname, _tlab(k)), cm, lo2, hi2)
                    fig.supxlabel(r'$x$', fontsize=12.0)
                    fig.supylabel(r'$y$', fontsize=12.0)
                    name = 'regiongp_snapE_%s_tau%d%s.png' % (
                        short, int(round(tau_act[k])), suffix)
                    outp = os.path.join(figs, name)
                    fig.savefig(outp, dpi=DPI, facecolor='white')
                    plt.close(fig)
                    _sidecar(outp, {
                        'figure': name,
                        'status': 'ALTERNATE pending Sanaa pick '
                                  '(originals regiongp_snap_* stay)',
                        'spec': 'epistemic sigma panel rebuild, Sanaa '
                                '2026-08-18g'
                                + ('; r colorbar FIXED at [-5, 5] '
                                   '(follow-up order)' if suffix else
                                   '; r panel unchanged'),
                        'fit': fit, 'label': lab,
                        'sigma_quantity': 'EPISTEMIC only: sqrt(v_GP), '
                                          'latent posterior std, '
                                          'likelihood noise EXCLUDED '
                                          '(probe computes gp(z)'
                                          '.variance before lik; same '
                                          'read as stage0_vgp)',
                        'sigma_scale': 'CMAP_SIGMA (viridis, 2026-08-18h '
                                       'white-patch ruling), TIGHT range '
                                       '[pooled p0.5, pooled p99.5] '
                                       'over all four frames of the %s '
                                       '= [%.4g, %.4g] (NOT 0-anchored)'
                                       % (fit, gmin, gmax),
                        'r_title': 'retitled exactly $r$ (Sanaa '
                                   '2026-08-18h: the TRUE residual, '
                                   'the SVGP\'s target)',
                        'sigma_disc_structure': DISC_NOTE,
                        'r_scale': ('FIXED [-5, 5] (Sanaa follow-up), '
                                    '0-centred CMAP_FIELD (bwr 257)'
                                    if suffix else
                                    '0-centred CMAP_FIELD (bwr 257), '
                                    '+/- pooled p99.5 |r| over the '
                                    'same four frames = %.4g' % rmax),
                        'epistemic_consistency_check_L003': {
                            'snapshot_median_vgp': snap_med,
                            'stage0_frame_med_envelope_x_band': env,
                            'stage0_tag': SNAPE_VGP_TAG[member],
                            'verdict': 'OK (hard-failed otherwise)'},
                        'member': member, 'ckpt': se['header']['ckpt'],
                        'time_convention': f'(t - t_start)/T_shed, '
                                           f't_start={T0}, T_shed={TS} '
                                           f'(fr_core MEMBERS registry, '
                                           f'L004)',
                        'tau_target': float(tau_tgt[k]),
                        't_target': float(t_tgt[k]),
                        't_actual_stored_frame': float(t_act[k]),
                        'tau_actual': float(tau_act[k]),
                        'frame_index': int(
                            np.asarray(mp['snap_frames'])[k]),
                        'population': se['header']['population'],
                        'units': se['header']['residual_units'],
                        'noise_table_consistency': cc,
                        'obstacle_treatment': OBSTACLE_META,
                        'crop': box_rec,
                        'domain_L': float(L_DOMAIN), 'grid_N': int(N)})
                    written.append(name)
                    print(f'[intuitive] wrote {name}')
    return written


def fig_snapshots_mean(sigerr, stage0, figs):
    """SVGP POSTERIOR-MEAN 1x3 set (Sanaa order 2026-08-18h):
    regiongp_snapM_<short>_tau<N>.png = [ $r$ | $\\widehat r_{SVGP}$ |
    $\\sigma_{SVGP}$ ]: the TRUE residual, the SVGP's predicted residual
    on the SAME color scale (over/under-prediction reads directly), and
    the EPISTEMIC sigma on the acbc0bc tight per-fit range
    (SNAPM_SIGMA_RANGE; the recomputed pooled p0.5..p99.5 is gated
    against it within 2%, L003).  Template mechanics + the 2026-08-18h
    unscored/body treatment via _draw_panel; same L003 epistemic
    envelope gate as the snapE set.  Island tau=3 additionally ships a
    _regbnd variant: thin dotted contour of the region-input saturation
    circle sdf = sdf_clip_D*D = 2D on the sigma panel only (the
    giant-disc provenance, DISC_NOTE)."""
    from pp_paper_result_figs import _vort_box
    chz = np.load(CHI_NPZ)
    written = []
    for fit, specs in SNAP_GROUPS:
        mem_data = []
        for short, tag, member, lab, T0, TS in specs:
            if tag not in sigerr:
                print(f'[intuitive] snapM {fit}: tag {tag} missing -- '
                      f'group skipped')
                break
            se = sigerr[tag]
            mp = np.load(os.path.join(se['dir'], f'map__{member}.npz'))
            if 'snap_mean_gp' not in mp.files:
                print(f'[intuitive] snapM {fit}: map__{member}.npz has '
                      f'no posterior-mean dump (2026-08-18h probe not '
                      f'run) -- group skipped')
                break
            valid = np.asarray(mp['valid'], bool)
            sdf = np.asarray(mp['sdf'], float)
            chi = np.asarray(chz[f'{member}_chi_obs'], float)
            assert np.array_equal(chi > 0.5, sdf < 0.0), \
                f'{member}: chi_obs>0.5 pixel-set != probe sdf<0'
            vtag = SNAPE_VGP_TAG[member]
            if vtag not in stage0:
                print(f'[intuitive] snapM {fit}: stage0 tag {vtag} '
                      f'missing -- cross-check impossible, group skipped')
                break
            fm = np.asarray(
                stage0[vtag]['samples'][member + '__frame_med'], float)
            lo, hi = 0.8 * fm.min(), 1.25 * fm.max()
            snap_med = [float(np.median(
                np.asarray(mp['snap_sigma_gp'][k], float)[valid] ** 2))
                for k in range(len(np.asarray(mp['snap_times_actual'])))]
            for k, sm in enumerate(snap_med):
                if not (lo <= sm <= hi):
                    raise SystemExit(
                        f'{member} snapshot {k}: median v_GP {sm:.4g} '
                        f'outside stage0 envelope [{lo:.4g}, {hi:.4g}] '
                        f'-- L003 STOP')
            mem_data.append((short, tag, member, lab, T0, TS, se, mp,
                             valid, sdf, chi))
        if len(mem_data) != len(specs):
            continue
        r_all, g_all = [], []
        for *_x, mp, valid, _sdf, _chi in mem_data:
            for k in range(len(np.asarray(mp['snap_times_actual']))):
                r_all.append(np.asarray(mp['snap_r'][k], float)[valid])
                g_all.append(np.asarray(mp['snap_sigma_gp'][k],
                                        float)[valid])
        rmax = float(np.nanpercentile(np.abs(np.concatenate(r_all)), 99.5))
        g_cat = np.concatenate(g_all)
        gmin = float(np.nanpercentile(g_cat, 0.5))
        gmax = float(np.nanpercentile(g_cat, 99.5))
        glo, ghi = SNAPM_SIGMA_RANGE[fit]
        if (abs(gmin - glo) > 0.02 * glo) or (abs(gmax - ghi)
                                              > 0.02 * ghi):
            raise SystemExit(
                f'snapM {fit}: recomputed sigma_GP range '
                f'[{gmin:.4g}, {gmax:.4g}] drifted from the ordered '
                f'acbc0bc range [{glo}, {ghi}] -- the arrays should be '
                f'unchanged, L003 STOP')
        print(f'[intuitive] snapM {fit}: shared r +/-{rmax:.4g}, '
              f'sigma_GP range [{glo}, {ghi}] (recomputed '
              f'[{gmin:.4g}, {gmax:.4g}] within 2%)')
        for (short, tag, member, lab, T0, TS, se, mp, valid, sdf,
             chi) in mem_data:
            t_tgt = np.asarray(mp['snap_times_target'], float)
            t_act = np.asarray(mp['snap_times_actual'], float)
            tau_act = (t_act - T0) / TS
            tau_tgt = (t_tgt - T0) / TS
            N = valid.shape[0]
            dx = L_DOMAIN / N
            coord = (np.arange(N) + 0.5) * dx
            r_raw = [np.asarray(mp['snap_r'][k], float)
                     for k in range(len(t_act))]
            m_raw = [np.asarray(mp['snap_mean_gp'][k], float)
                     for k in range(len(t_act))]
            g_raw = [np.asarray(mp['snap_sigma_gp'][k], float)
                     for k in range(len(t_act))]
            win, box_rec = _vort_box(
                [(f'tau{k}',
                  np.where(valid, np.nan_to_num(r_raw[k]), 0.0))
                 for k in range(len(r_raw))], valid, coord)
            ys, xs = np.where(valid)
            win = [max(win[0], float(coord[xs.min()])),
                   min(win[1], float(coord[xs.max()])),
                   max(win[2], float(coord[ys.min()])),
                   min(win[3], float(coord[ys.max()]))]
            box_rec['clamped_to_scored_bbox'] = win
            cc = se['header']['consistency_check']

            def _tlab(k):
                return ('%d' % round(tau_act[k])) \
                    if abs(tau_act[k] - round(tau_act[k])) <= 0.05 \
                    else ('%.1f' % tau_act[k])

            for k in range(len(t_act)):
                mu_v = m_raw[k][valid]
                mu_stats = {'mean': float(np.nanmean(mu_v)),
                            'sd': float(np.nanstd(mu_v)),
                            'p1_p99': [float(np.nanpercentile(mu_v, 1)),
                                       float(np.nanpercentile(mu_v, 99))]}
                variants = [('', None)]
                if member == 'FPC-const' and round(tau_act[k]) == 3:
                    # region-boundary variant (coordinator order): the
                    # saturation circle sdf = sdf_clip_D*D.  D from the
                    # member's own sdf (min sdf = -D/2 for the disc);
                    # sdf_clip_D = 2.0 (ckpt conf data.sdf_clip_D) --
                    # VERIFIED against the measured sigma_n^2 lock-in
                    # radius (jump between sdf/D 1.93 and 1.98, this
                    # session; L014 evidence pointer).
                    D_mem = float(-2.0 * sdf.min())
                    variants.append(('_regbnd', 2.0 * D_mem))
                for suffix, dot_lvl in variants:
                    ar = (win[3] - win[2]) / (win[1] - win[0])
                    pw = 3.35
                    fig, axs = plt.subplots(
                        1, 3, figsize=(3 * pw + 1.40, pw * ar + 0.95),
                        sharex=True, sharey=True, layout='constrained')
                    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01,
                                                wspace=0.02, hspace=0.03)
                    extent = [0.0, L_DOMAIN, 0.0, L_DOMAIN]
                    for ax, fld, pname, cm, lo2, hi2, dot in (
                            (axs[0], r_raw[k], r'$r$', S.CMAP_FIELD,
                             -rmax, rmax, None),
                            (axs[1], m_raw[k],
                             r'$\widehat{r}_{\rm SVGP}$', S.CMAP_FIELD,
                             -rmax, rmax, None),
                            (axs[2], g_raw[k], r'$\sigma_{\rm SVGP}$',
                             CMAP_SIGMA, glo, ghi, dot_lvl)):
                        _draw_panel(
                            fig, ax, fld, valid, coord, chi, extent, win,
                            '%s        $t/T_{\\mathrm{shed}} = %s$'
                            % (pname, _tlab(k)), cm, lo2, hi2,
                            dotted_level=dot, dotted_field=sdf)
                    fig.supxlabel(r'$x$', fontsize=12.0)
                    fig.supylabel(r'$y$', fontsize=12.0)
                    name = 'regiongp_snapM_%s_tau%d%s.png' % (
                        short, int(round(tau_act[k])), suffix)
                    outp = os.path.join(figs, name)
                    fig.savefig(outp, dpi=DPI, facecolor='white')
                    plt.close(fig)
                    _sidecar(outp, {
                        'figure': name,
                        'spec': '1x3 posterior-mean snapshot set, Sanaa '
                                '2026-08-18h: [r | r_hat_SVGP | '
                                'sigma_SVGP]'
                                + ('; sigma panel carries a thin DOTTED '
                                   'contour of the region-input '
                                   'saturation circle sdf = 2D '
                                   '(optional variant, coordinator '
                                   'order)' if suffix else ''),
                        'fit': fit, 'label': lab,
                        'panel_quantities': {
                            'r': 'TRUE residual y/sigma_loc - pred_std '
                                 '(snap_r; the CNN\'s residual, the '
                                 'SVGP\'s target)',
                            'r_hat_SVGP': 'SVGP posterior mean mu at '
                                          'the frame (snap_mean_gp = '
                                          'gp(z).mean, latent '
                                          'posterior, pre-likelihood '
                                          '-- same read as the '
                                          'variance, L004)',
                            'sigma_SVGP': 'EPISTEMIC std sqrt(v_GP) '
                                          '(snap_sigma_gp)'},
                        'r_scale': '0-centred CMAP_FIELD (bwr 257), '
                                   '+/- pooled p99.5 |r| over the four '
                                   'frames of the %s = %.4g; the '
                                   'posterior-mean panel shares it '
                                   'EXACTLY (order: over/under-'
                                   'prediction reads directly)'
                                   % (fit, rmax),
                        'sigma_scale': 'CMAP_SIGMA (viridis), FIXED '
                                       'acbc0bc tight per-fit range '
                                       '[%.3f, %.3f]; recomputed '
                                       'pooled p0.5/p99.5 = [%.4g, '
                                       '%.4g] gated within 2%% (L003)'
                                       % (glo, ghi, gmin, gmax),
                        'posterior_mean_stats_valid_px': mu_stats,
                        'sigma_disc_structure': DISC_NOTE,
                        'obstacle_treatment': OBSTACLE_META,
                        'member': member, 'ckpt': se['header']['ckpt'],
                        'time_convention': f'(t - t_start)/T_shed, '
                                           f't_start={T0}, T_shed={TS} '
                                           f'(fr_core MEMBERS registry, '
                                           f'L004)',
                        'tau_target': float(tau_tgt[k]),
                        't_target': float(t_tgt[k]),
                        't_actual_stored_frame': float(t_act[k]),
                        'tau_actual': float(tau_act[k]),
                        'frame_index': int(
                            np.asarray(mp['snap_frames'])[k]),
                        'population': se['header']['population'],
                        'units': se['header']['residual_units'],
                        'noise_table_consistency': cc,
                        'epistemic_consistency_check_L003': {
                            'snapshot_median_vgp': snap_med,
                            'stage0_tag': SNAPE_VGP_TAG[member],
                            'verdict': 'OK (hard-failed otherwise)'},
                        'crop': box_rec,
                        'figsize_in': [3 * pw + 1.40,
                                       pw * ar + 0.95],
                        'domain_L': float(L_DOMAIN), 'grid_N': int(N)})
                    written.append(name)
                    print(f'[intuitive] wrote {name} '
                          f'(mean_gp mean {mu_stats["mean"]:+.4f} '
                          f'sd {mu_stats["sd"]:.4f})')
    return written


# ------------------------------------------------------------------ #
# THRESHOLDED + A-PRIORI SETS (Sanaa orders 2026-08-18i)
THR_DISPLAY = 0.005      # standardized units; display mask |r| > THR
L001_DISPLAY_NOTE = ('display-masked to |r|>0.005; scored population '
                     'unchanged underneath')


def _white_overlay(ax, mask, extent):
    """White overpaint of the below-threshold SCORED pixels on a panel
    whose colormap has no white (viridis sigma).  Same nearest-neighbour
    no-bleed mechanism as _grey_overlay; zorder 2.5 sits above the field
    (1) and below the body paint (3).  Disjoint from the grey layer by
    construction (grey = unscored, white = scored-but-below-threshold)."""
    rgba = np.zeros(mask.shape + (4,), np.float32)
    rgba[mask] = (1.0, 1.0, 1.0, 1.0)
    ax.imshow(rgba, origin='lower', extent=extent,
              interpolation='nearest', aspect='equal', zorder=2.5)


def _collect_snap(sigerr, stage0, need_keys, gate_epistemic):
    """Shared SNAP_GROUPS loader for the 2026-08-18i sets: same L008
    chi-vs-sdf assert and (optionally) the same L003 epistemic envelope
    gate as fig_snapshots_mean.  Yields (fit, mem_data) only for groups
    whose members ALL carry the needed snapshot keys."""
    chz = np.load(CHI_NPZ)
    out = []
    for fit, specs in SNAP_GROUPS:
        mem_data = []
        for short, tag, member, lab, T0, TS in specs:
            if tag not in sigerr:
                print(f'[intuitive] snap-collect {fit}: tag {tag} '
                      f'missing -- group skipped')
                break
            se = sigerr[tag]
            mp = np.load(os.path.join(se['dir'], f'map__{member}.npz'))
            if any(k not in mp.files for k in need_keys):
                print(f'[intuitive] snap-collect {fit}: map__{member}'
                      f'.npz lacks {need_keys} -- group skipped')
                break
            valid = np.asarray(mp['valid'], bool)
            sdf = np.asarray(mp['sdf'], float)
            chi = np.asarray(chz[f'{member}_chi_obs'], float)
            assert np.array_equal(chi > 0.5, sdf < 0.0), \
                f'{member}: chi_obs>0.5 pixel-set != probe sdf<0'
            if gate_epistemic:
                vtag = SNAPE_VGP_TAG[member]
                if vtag not in stage0:
                    print(f'[intuitive] snap-collect {fit}: stage0 tag '
                          f'{vtag} missing -- group skipped')
                    break
                fm = np.asarray(
                    stage0[vtag]['samples'][member + '__frame_med'],
                    float)
                lo, hi = 0.8 * fm.min(), 1.25 * fm.max()
                for k in range(len(np.asarray(mp['snap_times_actual']))):
                    sm = float(np.median(np.asarray(
                        mp['snap_sigma_gp'][k], float)[valid] ** 2))
                    if not (lo <= sm <= hi):
                        raise SystemExit(
                            f'{member} snapshot {k}: median v_GP '
                            f'{sm:.4g} outside stage0 envelope '
                            f'[{lo:.4g}, {hi:.4g}] -- L003 STOP')
            mem_data.append((short, tag, member, lab, T0, TS, se, mp,
                             valid, sdf, chi))
        if len(mem_data) == len(specs):
            out.append((fit, mem_data))
    return out


def _snap_crop(mp, valid, coord):
    """The established per-member crop: template _vort_box on r^2, union
    of the member's snapshot frames, margined box clamped to the scored
    bbox -- byte-identical logic to fig_snapshots_mean so every snapshot
    set of a member shares ONE window."""
    from pp_paper_result_figs import _vort_box
    t_act = np.asarray(mp['snap_times_actual'], float)
    r_raw = [np.asarray(mp['snap_r'][k], float) for k in range(len(t_act))]
    win, box_rec = _vort_box(
        [(f'tau{k}', np.where(valid, np.nan_to_num(r_raw[k]), 0.0))
         for k in range(len(r_raw))], valid, coord)
    ys, xs = np.where(valid)
    win = [max(win[0], float(coord[xs.min()])),
           min(win[1], float(coord[xs.max()])),
           max(win[2], float(coord[ys.min()])),
           min(win[3], float(coord[ys.max()]))]
    box_rec['clamped_to_scored_bbox'] = win
    return win, box_rec


def fig_snapshots_mean_thr(sigerr, stage0, figs):
    """THRESHOLDED snapM variants (Sanaa order 2026-08-18i), NEW files
    regiongp_snapM_<short>_tau<N>_thr.png: the 1x3 [r | r_hat_SVGP |
    sigma_SVGP] set with r drawn ONLY where |r| > 0.005 (standardized);
    below-threshold scored pixels are set to EXACT 0 on the two bwr
    panels (the 257-LUT centre renders exact white) and overpainted
    WHITE (nearest, no bleed) on the viridis sigma panel, which has no
    white of its own -- one mask, |r| > THR, applied to ALL three panels.
    DISPLAY mask only (L001): the scored population underneath is
    unchanged -- scales, gates and stats are computed on the full valid
    population exactly as in fig_snapshots_mean.  Shared per-fit scales
    identical to the snapM originals (pooled p99.5 r, SNAPM_SIGMA_RANGE
    sigma).  Surviving-pixel fraction per member/frame recorded in the
    sidecar and printed."""
    written, survived = [], {}
    for fit, mem_data in _collect_snap(
            sigerr, stage0,
            ('snap_r', 'snap_mean_gp', 'snap_sigma_gp'), True):
        r_all, g_all = [], []
        for *_x, mp, valid, _sdf, _chi in mem_data:
            for k in range(len(np.asarray(mp['snap_times_actual']))):
                r_all.append(np.asarray(mp['snap_r'][k], float)[valid])
                g_all.append(np.asarray(mp['snap_sigma_gp'][k],
                                        float)[valid])
        rmax = float(np.nanpercentile(np.abs(np.concatenate(r_all)), 99.5))
        g_cat = np.concatenate(g_all)
        gmin = float(np.nanpercentile(g_cat, 0.5))
        gmax = float(np.nanpercentile(g_cat, 99.5))
        glo, ghi = SNAPM_SIGMA_RANGE[fit]
        if (abs(gmin - glo) > 0.02 * glo) or (abs(gmax - ghi)
                                              > 0.02 * ghi):
            raise SystemExit(
                f'snapM_thr {fit}: recomputed sigma_GP range '
                f'[{gmin:.4g}, {gmax:.4g}] drifted from the ordered '
                f'acbc0bc range [{glo}, {ghi}] -- L003 STOP')
        for (short, tag, member, lab, T0, TS, se, mp, valid, sdf,
             chi) in mem_data:
            t_tgt = np.asarray(mp['snap_times_target'], float)
            t_act = np.asarray(mp['snap_times_actual'], float)
            tau_act = (t_act - T0) / TS
            tau_tgt = (t_tgt - T0) / TS
            N = valid.shape[0]
            coord = (np.arange(N) + 0.5) * (L_DOMAIN / N)
            win, box_rec = _snap_crop(mp, valid, coord)
            cc = se['header']['consistency_check']

            def _tlab(k):
                return ('%d' % round(tau_act[k])) \
                    if abs(tau_act[k] - round(tau_act[k])) <= 0.05 \
                    else ('%.1f' % tau_act[k])

            for k in range(len(t_act)):
                r_k = np.asarray(mp['snap_r'][k], float)
                m_k = np.asarray(mp['snap_mean_gp'][k], float)
                g_k = np.asarray(mp['snap_sigma_gp'][k], float)
                keep = np.abs(np.nan_to_num(r_k)) > THR_DISPLAY
                frac = float((keep & valid).sum() / valid.sum())
                survived[f'{member} tau={_tlab(k)}'] = frac
                below = valid & ~keep
                r_disp = np.where(keep, r_k, 0.0)
                m_disp = np.where(keep, m_k, 0.0)
                ar = (win[3] - win[2]) / (win[1] - win[0])
                pw = 3.35
                fig, axs = plt.subplots(
                    1, 3, figsize=(3 * pw + 1.40, pw * ar + 0.95),
                    sharex=True, sharey=True, layout='constrained')
                fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01,
                                            wspace=0.02, hspace=0.03)
                extent = [0.0, L_DOMAIN, 0.0, L_DOMAIN]
                for ax, fld, pname, cm, lo2, hi2, white in (
                        (axs[0], r_disp, r'$r$', S.CMAP_FIELD,
                         -rmax, rmax, False),
                        (axs[1], m_disp, r'$\widehat{r}_{\rm SVGP}$',
                         S.CMAP_FIELD, -rmax, rmax, False),
                        (axs[2], g_k, r'$\sigma_{\rm SVGP}$',
                         CMAP_SIGMA, glo, ghi, True)):
                    _draw_panel(
                        fig, ax, fld, valid, coord, chi, extent, win,
                        '%s        $t/T_{\\mathrm{shed}} = %s$'
                        % (pname, _tlab(k)), cm, lo2, hi2)
                    if white:
                        _white_overlay(ax, below, extent)
                fig.supxlabel(r'$x$', fontsize=12.0)
                fig.supylabel(r'$y$', fontsize=12.0)
                name = 'regiongp_snapM_%s_tau%d_thr.png' % (
                    short, int(round(tau_act[k])))
                outp = os.path.join(figs, name)
                fig.savefig(outp, dpi=DPI, facecolor='white')
                plt.close(fig)
                _sidecar(outp, {
                    'figure': name,
                    'spec': 'THRESHOLDED variant of the snapM 1x3 set '
                            '(Sanaa 2026-08-18i): r drawn only where '
                            '|r| > %.3g (standardized); r_hat_SVGP and '
                            'sigma_SVGP masked to the SAME pixel set'
                            % THR_DISPLAY,
                    'display_population': L001_DISPLAY_NOTE,
                    'threshold_mechanism': {
                        'bwr_panels': 'below-threshold scored px set to '
                                      'EXACT 0 in the data (the 257-LUT '
                                      'centre renders exact white; '
                                      'gaussian interpolation gives a '
                                      'soft half-cell zone edge, the '
                                      'template\'s own resampler)',
                        'sigma_panel': 'below-threshold scored px '
                                       'overpainted WHITE with '
                                       'interpolation=nearest (viridis '
                                       'has no white; same no-bleed '
                                       'layer mechanism as the grey '
                                       'unscored overlay, judgment '
                                       'call)'},
                    'surviving_pixel_fraction': frac,
                    'fit': fit, 'label': lab,
                    'panel_quantities': {
                        'r': 'TRUE residual y/sigma_loc - pred_std '
                             '(snap_r), display-thresholded',
                        'r_hat_SVGP': 'SVGP posterior mean mu '
                                      '(snap_mean_gp), same mask',
                        'sigma_SVGP': 'EPISTEMIC std sqrt(v_GP) '
                                      '(snap_sigma_gp), same mask'},
                    'r_scale': '0-centred CMAP_FIELD (bwr 257), +/- '
                               'pooled p99.5 |r| over the four frames '
                               'of the %s = %.4g -- IDENTICAL to the '
                               'unthresholded snapM originals (computed '
                               'on the FULL valid population, not the '
                               'display-masked one)' % (fit, rmax),
                    'sigma_scale': 'CMAP_SIGMA (viridis), FIXED acbc0bc '
                                   'tight per-fit range [%.3f, %.3f]; '
                                   'recomputed pooled p0.5/p99.5 = '
                                   '[%.4g, %.4g] gated within 2%% '
                                   '(L003)' % (glo, ghi, gmin, gmax),
                    'sigma_disc_structure': DISC_NOTE,
                    'obstacle_treatment': OBSTACLE_META,
                    'member': member, 'ckpt': se['header']['ckpt'],
                    'time_convention': f'(t - t_start)/T_shed, '
                                       f't_start={T0}, T_shed={TS} '
                                       f'(fr_core MEMBERS registry, '
                                       f'L004)',
                    'tau_target': float(tau_tgt[k]),
                    't_target': float(t_tgt[k]),
                    't_actual_stored_frame': float(t_act[k]),
                    'tau_actual': float(tau_act[k]),
                    'frame_index': int(np.asarray(mp['snap_frames'])[k]),
                    'population': se['header']['population'],
                    'units': se['header']['residual_units'],
                    'noise_table_consistency': cc,
                    'crop': box_rec,
                    'domain_L': float(L_DOMAIN), 'grid_N': int(N)})
                written.append(name)
                print(f'[intuitive] wrote {name} (surviving px '
                      f'{100 * frac:.1f}%)')
    return written, survived


def fig_snapshots_y(sigerr, stage0, figs):
    """A-PRIORI CNN AND TARGET FIELDS (Sanaa order 2026-08-18i):
    regiongp_snapY_<short>_tau<N>.png, 1x2 [y_hat_CNN | y/sigma_loc]
    from snap_pred_std / snap_ystd.  These ARE the a-priori quantities:
    the CNN evaluated on the stored fDNS-filtered input frames, no
    rollout anywhere in the loop.  Paper template + 2026-08-18h
    grey/body treatment via _draw_panel; bwr 0-centred; ONE shared
    scale across BOTH panels of a figure = +/- pooled p99.5 of
    |pred| U |target| over the frame's valid px.  Crop = the same
    per-member r^2 _vort_box window as every other snapshot set (one
    window per member across all sets, judgment call).

    Wiring gate (probe-internal, L003): snap_ystd - snap_pred_std must
    equal snap_r to float32 rounding on every frame.

    Stripe metrics for the report: HP field = fld - gaussian_filter(fld,
    2 px); HP-rms over the quiet zone (valid & |r| <= 0.005) ERODED 4 px
    divided by the figure's shared scale = the visibility fraction of
    the far-field ripple at wake scale (raw-quiet number kept as the
    wake-contamination control -- see inline comment)."""
    from scipy import ndimage
    written, stripe_rows = [], []
    for fit, mem_data in _collect_snap(
            sigerr, stage0,
            ('snap_r', 'snap_pred_std', 'snap_ystd'), False):
        for (short, tag, member, lab, T0, TS, se, mp, valid, sdf,
             chi) in mem_data:
            t_tgt = np.asarray(mp['snap_times_target'], float)
            t_act = np.asarray(mp['snap_times_actual'], float)
            tau_act = (t_act - T0) / TS
            tau_tgt = (t_tgt - T0) / TS
            N = valid.shape[0]
            coord = (np.arange(N) + 0.5) * (L_DOMAIN / N)
            win, box_rec = _snap_crop(mp, valid, coord)
            cc = se['header']['consistency_check']

            def _tlab(k):
                return ('%d' % round(tau_act[k])) \
                    if abs(tau_act[k] - round(tau_act[k])) <= 0.05 \
                    else ('%.1f' % tau_act[k])

            for k in range(len(t_act)):
                p_k = np.asarray(mp['snap_pred_std'][k], float)
                y_k = np.asarray(mp['snap_ystd'][k], float)
                r_k = np.asarray(mp['snap_r'][k], float)
                # L003 wiring gate: y - pred == r to float32 rounding
                dev = float(np.nanmax(np.abs(
                    (y_k - p_k - r_k)[valid])))
                if dev > 1.0e-4:
                    raise SystemExit(
                        f'{member} frame {k}: snap_ystd - snap_pred_std '
                        f'!= snap_r (max abs dev {dev:.3e} > 1e-4 '
                        f'float32 budget) -- L003 STOP')
                vmax = float(np.nanpercentile(np.abs(np.concatenate(
                    [p_k[valid], y_k[valid]])), 99.5))
                # stripe metrics: HP-rms vs vmax.  The raw quiet zone
                # (valid & |r| <= THR) is CONTAMINATED by wake-
                # interleaved pixels (locally cancelling r inside the
                # wake) whose sharp gradients dominate the HP-rms of
                # BOTH fields equally -- measured on FPC-const tau=3:
                # raw-quiet 1.4%/1.4% of scale vs eroded-quiet
                # 0.002%/0.036% (ycnn/ytarget, 18x apart).  The metric
                # zone is therefore the quiet zone ERODED by 4 px
                # (wake-adjacent ring removed); the raw-quiet number is
                # recorded alongside as the contamination control
                # (L003 -- the equal raw numbers contradicted the
                # visual and were diagnosed, not reported).
                quiet = valid & (np.abs(np.nan_to_num(r_k))
                                 <= THR_DISPLAY)
                quiet_er = ndimage.binary_erosion(quiet, iterations=4)
                met = {}
                for pnm, fld in (('ycnn', p_k), ('ytarget', y_k)):
                    hp = fld - ndimage.gaussian_filter(
                        _nn_fill(np.where(valid, np.nan_to_num(fld),
                                          0.0), valid), 2.0)
                    a_er = np.abs(hp[quiet_er])
                    met[pnm] = {
                        'hp_rms_quiet_raw_over_scale': float(np.sqrt(
                            np.mean(hp[quiet] ** 2)) / vmax)
                            if quiet.any() else None,
                        'hp_rms_quiet_eroded_over_scale': float(
                            np.sqrt(np.mean(a_er ** 2)) / vmax)
                            if quiet_er.any() else None,
                        'hp_p99_quiet_eroded_over_scale': float(
                            np.percentile(a_er, 99) / vmax)
                            if quiet_er.any() else None,
                        'hp_rms_valid_over_scale': float(np.sqrt(
                            np.mean(hp[valid] ** 2)) / vmax)}
                ar = (win[3] - win[2]) / (win[1] - win[0])
                pw = 3.35
                fig, axs = plt.subplots(
                    1, 2, figsize=(2 * pw + 0.95, pw * ar + 0.95),
                    sharex=True, sharey=True, layout='constrained')
                fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01,
                                            wspace=0.02, hspace=0.03)
                extent = [0.0, L_DOMAIN, 0.0, L_DOMAIN]
                for ax, fld, pname in (
                        (axs[0], p_k, r'$\widehat{y}_{\rm CNN}$'),
                        (axs[1], y_k, r'$y/\sigma_{\rm loc}$')):
                    _draw_panel(
                        fig, ax, fld, valid, coord, chi, extent, win,
                        '%s        $t/T_{\\mathrm{shed}} = %s$'
                        % (pname, _tlab(k)), S.CMAP_FIELD, -vmax, vmax)
                fig.supxlabel(r'$x$', fontsize=12.0)
                fig.supylabel(r'$y$', fontsize=12.0)
                name = 'regiongp_snapY_%s_tau%d.png' % (
                    short, int(round(tau_act[k])))
                outp = os.path.join(figs, name)
                fig.savefig(outp, dpi=DPI, facecolor='white')
                plt.close(fig)
                _sidecar(outp, {
                    'figure': name,
                    'spec': 'a-priori CNN prediction and standardized '
                            'target, 1x2 [y_hat_CNN | y/sigma_loc] '
                            '(Sanaa 2026-08-18i)',
                    'a_priori_statement': 'snap_pred_std and snap_ystd '
                                          'ARE the a-priori quantities: '
                                          'the CNN evaluated on the '
                                          'stored fDNS-filtered input '
                                          'frames -- no rollout '
                                          'anywhere in the loop',
                    'panel_quantities': {
                        'y_hat_CNN': 'snap_pred_std = the CNN head '
                                     'output, standardized units',
                        'y_over_sigma_loc': 'snap_ystd = y/sigma_loc = '
                                            'r + pred_std, the '
                                            'standardized training '
                                            'target'},
                    'identity_gate_L003': {
                        'check': 'max |snap_ystd - snap_pred_std - '
                                 'snap_r| on valid px',
                        'max_abs_dev': dev,
                        'budget': '1e-4 (float32 on-disk rounding)',
                        'caveat_L008': 'all three arrays come from ONE '
                                       'probe pass -- certifies '
                                       'storage/wiring, not an '
                                       'independent recomputation'},
                    'shared_scale': '0-centred CMAP_FIELD (bwr 257), '
                                    'ONE scale across both panels = '
                                    '+/- pooled p99.5 of |pred| U '
                                    '|target| over this frame\'s valid '
                                    'px = %.4g' % vmax,
                    'stripe_metrics': {
                        'definition': 'HP field = fld - gaussian_filter'
                                      '(nn-filled fld, sigma=2 px); '
                                      'metric zone = quiet zone (valid '
                                      '& |r| <= %.3g, the px the _thr '
                                      'set blanks) ERODED 4 px -- the '
                                      'raw quiet zone is contaminated '
                                      'by wake-interleaved px whose '
                                      'gradients dominate both fields '
                                      'equally (recorded as the '
                                      '_raw_ control); visibility '
                                      'floor = 1 LUT step of the '
                                      '257-level bwr half-range = '
                                      '1/128 = 0.78%% of scale'
                                      % THR_DISPLAY,
                        'quiet_zone_px_fraction': float(
                            quiet.sum() / valid.sum()),
                        'quiet_eroded_px_fraction': float(
                            quiet_er.sum() / valid.sum()),
                        **met},
                    'crop_note': 'same per-member r^2 _vort_box window '
                                 'as the snap/snapE/snapM sets (one '
                                 'window per member across all '
                                 'snapshot sets, judgment call)',
                    'obstacle_treatment': OBSTACLE_META,
                    'fit': fit, 'label': lab,
                    'member': member, 'ckpt': se['header']['ckpt'],
                    'time_convention': f'(t - t_start)/T_shed, '
                                       f't_start={T0}, T_shed={TS} '
                                       f'(fr_core MEMBERS registry, '
                                       f'L004)',
                    'tau_target': float(tau_tgt[k]),
                    't_target': float(t_tgt[k]),
                    't_actual_stored_frame': float(t_act[k]),
                    'tau_actual': float(tau_act[k]),
                    'frame_index': int(np.asarray(mp['snap_frames'])[k]),
                    'population': se['header']['population'],
                    'units': se['header']['residual_units'],
                    'noise_table_consistency': cc,
                    'crop': box_rec,
                    'domain_L': float(L_DOMAIN), 'grid_N': int(N)})
                written.append(name)
                stripe_rows.append(
                    (member, _tlab(k), vmax, met['ycnn'],
                     met['ytarget']))
                print(f'[intuitive] wrote {name} (scale {vmax:.3g}, '
                      f'HP-eroded-quiet/scale ycnn '
                      f'{met["ycnn"]["hp_rms_quiet_eroded_over_scale"]}'
                      f' ytarget '
                      f'{met["ytarget"]["hp_rms_quiet_eroded_over_scale"]})')
    return written, stripe_rows


def fig_sigma_decomp(sigerr, figs):
    """ONE-OFF decomposition figure (coordinator order 2026-08-18):
    regiongp_sigma_decomp.png, island FPC-const tau=3, 1x3
    [ sigma_epi | sigma_n | sigma_tot ] on ONE shared color scale:
    epistemic sqrt(v_GP) (snap_sigma_gp), the frozen noise-table floor
    sqrt(sigma_n^2(region, xi)) from the trainer's own
    ntab.noise_for_batch read dumped by the probe (snap_sigma_n), and
    the total in quadrature (snap_sigma_tot).  Proves the snapE/snapM
    sigma panels contain ONLY the first component.  The quadrature
    identity sigma_tot^2 = sigma_epi^2 + sigma_n^2 is checked
    numerically; NOTE (L008): all three arrays come from the same probe
    pass, so this is a STORAGE/WIRING check, not an independent
    recomputation -- deviation beyond float32 rounding = wiring bug."""
    from pp_paper_result_figs import _vort_box
    fit, specs = SNAP_GROUPS[0]
    short, tag, member, lab, T0, TS = specs[0]      # island IND FPC-const
    if tag not in sigerr:
        print('[intuitive] sigma_decomp: tag missing -- skipped')
        return
    se = sigerr[tag]
    mp = np.load(os.path.join(se['dir'], f'map__{member}.npz'))
    if 'snap_sigma_n' not in mp.files:
        print('[intuitive] sigma_decomp: no snap_sigma_n (2026-08-18h '
              'probe not run) -- skipped')
        return
    chz = np.load(CHI_NPZ)
    valid = np.asarray(mp['valid'], bool)
    sdf = np.asarray(mp['sdf'], float)
    chi = np.asarray(chz[f'{member}_chi_obs'], float)
    assert np.array_equal(chi > 0.5, sdf < 0.0), \
        f'{member}: chi_obs>0.5 pixel-set != probe sdf<0'
    t_act = np.asarray(mp['snap_times_actual'], float)
    tau_act = (t_act - T0) / TS
    k = 0
    assert round(tau_act[k]) == 3, f'frame 0 is tau {tau_act[k]:.2f}'
    g = np.asarray(mp['snap_sigma_gp'][k], float)
    n = np.asarray(mp['snap_sigma_n'][k], float)
    t = np.asarray(mp['snap_sigma_tot'][k], float)
    quad = np.abs(t[valid] ** 2 - (g[valid] ** 2 + n[valid] ** 2)) \
        / t[valid] ** 2
    quad_max = float(np.nanmax(quad))
    if quad_max > 1.0e-5:
        raise SystemExit(f'sigma_decomp: quadrature identity violated, '
                         f'max rel dev {quad_max:.3e} > 1e-5 (float32 '
                         f'storage rounding budget) -- wiring bug, '
                         f'L003 STOP')
    vmax = float(np.nanpercentile(t[valid], 99.5))
    N = valid.shape[0]
    dx = L_DOMAIN / N
    coord = (np.arange(N) + 0.5) * dx
    r_raw = [np.asarray(mp['snap_r'][j], float)
             for j in range(len(t_act))]
    win, box_rec = _vort_box(
        [(f'tau{j}', np.where(valid, np.nan_to_num(r_raw[j]), 0.0))
         for j in range(len(r_raw))], valid, coord)
    ys, xs = np.where(valid)
    win = [max(win[0], float(coord[xs.min()])),
           min(win[1], float(coord[xs.max()])),
           max(win[2], float(coord[ys.min()])),
           min(win[3], float(coord[ys.max()]))]
    box_rec['clamped_to_scored_bbox'] = win
    ar = (win[3] - win[2]) / (win[1] - win[0])
    pw = 3.35
    fig, axs = plt.subplots(1, 3,
                            figsize=(3 * pw + 1.40, pw * ar + 0.95),
                            sharex=True, sharey=True,
                            layout='constrained')
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.02,
                                hspace=0.03)
    extent = [0.0, L_DOMAIN, 0.0, L_DOMAIN]
    for ax, fld, pname in ((axs[0], g, r'$\sigma_{\rm epi}$'),
                           (axs[1], n, r'$\sigma_n$'),
                           (axs[2], t, r'$\sigma_{\rm tot}$')):
        _draw_panel(fig, ax, fld, valid, coord, chi, extent, win,
                    '%s        $t/T_{\\mathrm{shed}} = 3$' % pname,
                    CMAP_SIGMA, 0.0, vmax)
    fig.supxlabel(r'$x$', fontsize=12.0)
    fig.supylabel(r'$y$', fontsize=12.0)
    outp = os.path.join(figs, 'regiongp_sigma_decomp.png')
    fig.savefig(outp, dpi=DPI, facecolor='white')
    plt.close(fig)
    _sidecar(outp, {
        'figure': 'regiongp_sigma_decomp.png',
        'spec': 'one-off sigma decomposition, island FPC-const tau=3 '
                '(coordinator order 2026-08-18): what the frozen noise '
                'table contributes vs the kernel; proves the snapE/'
                'snapM sigma panels contain only the epistemic '
                'component',
        'panel_provenance': {
            'sigma_epi': 'snap_sigma_gp = sqrt(gp(z).variance), latent '
                         'posterior, pre-likelihood',
            'sigma_n': 'snap_sigma_n = sqrt(sigma_n^2(region, xi)) '
                       'from the checkpoint\'s FROZEN noise table via '
                       'ntab.noise_for_batch -- the trainer\'s own '
                       'read (L004)',
            'sigma_tot': 'snap_sigma_tot = sqrt(v_GP + sigma_n^2)'},
        'quadrature_identity_check': {
            'max_rel_dev': quad_max,
            'budget': '1e-5 (float32 on-disk rounding)',
            'caveat_L008': 'all three arrays come from ONE probe pass '
                           '-- this certifies storage/wiring, not an '
                           'independent recomputation'},
        'shared_scale': '0-anchored CMAP_SIGMA (viridis), vmax = p99.5 '
                        'of sigma_tot over valid px of this frame '
                        '= %.4g' % vmax,
        'sigma_disc_structure': DISC_NOTE,
        'obstacle_treatment': OBSTACLE_META,
        'member': member, 'ckpt': se['header']['ckpt'],
        'tau_actual': float(tau_act[k]),
        't_actual_stored_frame': float(t_act[k]),
        'population': se['header']['population'],
        'units': se['header']['residual_units'],
        'noise_table_consistency': se['header']['consistency_check'],
        'crop': box_rec,
        'domain_L': float(L_DOMAIN), 'grid_N': int(N)})
    print(f'[intuitive] wrote regiongp_sigma_decomp.png (quadrature '
          f'max rel dev {quad_max:.3e})')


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
    argv = [a for a in sys.argv[1:]
            if a not in ('--alt-only', '--thr-y-only')]
    alt_only = '--alt-only' in sys.argv
    thr_y_only = '--thr-y-only' in sys.argv
    s0_root = argv[0]
    se_root = argv[1] if len(argv) > 1 else s0_root
    figs = argv[2] if len(argv) > 2 else os.path.join(HERE, 'out')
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
    for tag in SNAP_TAGS:                # IND snapshot probes ride extra tags
        if tag not in sigerr:
            se = _load_sigerr(se_root, tag)
            if se is not None:
                sigerr[tag] = se
    if thr_y_only:
        # 2026-08-18i orders only: thresholded snapM variants + a-priori
        # CNN/target pairs (everything upstream already on disk)
        fig_snapshots_mean_thr(sigerr, stage0, figs)
        fig_snapshots_y(sigerr, stage0, figs)
        return
    if not alt_only:
        if stage0:
            fig_alarm(stage0, os.path.join(figs, 'regiongp_alarm.png'))
            print('[intuitive] wrote regiongp_alarm.png')
        fig_snapshots(sigerr, figs)
        if sigerr:
            fig_binned(sigerr, os.path.join(
                figs, 'regiongp_sigma_vs_error_binned.png'))
            print('[intuitive] wrote regiongp_sigma_vs_error_binned.png')
        else:
            print('[intuitive] no sigma_err artifacts yet -- figures 2-3 '
                  'pending the ORCD probe')
    # ALTERNATE set (Sanaa 2026-08-18g, pending her pick)
    if stage0:
        fig_alarm_violin(stage0,
                         os.path.join(figs, 'regiongp_alarm_violin.png'))
        print('[intuitive] wrote regiongp_alarm_violin.png')
    fig_snapshots_epistemic(sigerr, stage0, figs)
    # 2026-08-18h ordered sets: posterior-mean 1x3 + sigma decomposition
    fig_snapshots_mean(sigerr, stage0, figs)
    fig_sigma_decomp(sigerr, figs)
    # 2026-08-18i ordered sets: thresholded snapM + a-priori CNN/target
    fig_snapshots_mean_thr(sigerr, stage0, figs)
    fig_snapshots_y(sigerr, stage0, figs)


if __name__ == '__main__':
    main()
