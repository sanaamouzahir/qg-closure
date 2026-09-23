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

RAW-UNITS RULING 2026-08-18j (Sanaa; supersedes the 18i standardized
displays -- the standardized view was the stripe-artifact source):
  EVERY SNAPSHOT CANVAS is drawn in RAW units -- no sigma_loc division
  anywhere on a canvas.  Raw field = sigma_loc x stored standardized
  array (snap_sigma_loc, the frozen per-pixel plane).  L002 identity:
  the GP still trains/evals on the STANDARDIZED residual internally;
  only the display re-dimensionalizes -- by GP linearity under the
  per-pixel scaling, raw residual prediction = sigma_loc*mu and raw
  epistemic std = sigma_loc*sqrt(v_GP).
  snapY SET      1x2 [y_hat_CNN | y] a-priori fields (pred_std and
                 ystd x sigma_loc: CNN on fDNS input, no rollout), one
                 shared bwr scale per figure.
  snapM SET      1x3 [y - y_hat_CNN | r_hat_SVGP | sigma_SVGP], all
                 raw; sigma on a per-fit pooled p0.5-p99.5 raw range.
  snapE/snap     1x2 sets converted the same way.
  DROPPED        the _thr and _r5 variants (superseded: the raw view
                 kills the stripes the threshold was fighting).
  UNCHANGED      alarm / violin / binned figures -- they live in the
                 standardized units where the GP operates (noted in
                 their sidecars).

SIGMA-RAMP RULING 2026-08-18p (Sanaa; FINAL for the snapM set and the
2x2 -- supersedes the 18m/18n/18o baseline-centred sigma norms, and
before them the 18h viridis, on exactly those panels):
  snapM sigma panels + the 2x2 sigma column draw TRUE sigma on
  CMAP_SIGMA_RAMP = the UPPER white-to-red half of seismic as a
  truncated 257-level colormap (entry 0 asserted exact white at
  import), plain Normalize(0, 2) -- WHITE AT ZERO, sequential upward:
  far field (~0.04) near-white, near-body collar red, deep red = 2; no
  TwoSlopeNorm, below-baseline blue gone by design (sequential).
  Rule 10 reserves seismic for error maps -- Sanaa explicitly chose
  the seismic red ramp for the uncertainty magnitude here on
  2026-08-18 (per-figure supersession).  snap/snapE/sigma_decomp
  sigma panels keep the 18h viridis.

EXCESS-DISPLAY RULING 2026-08-18r (Sanaa; supersedes 18p AS THE DATA
QUANTITY on exactly the snapM sigma panels + the 2x2 sigma column --
chain 18h -> 18m/n/o -> 18p -> 18r):
  the constant epistemic background read as a bias, so those panels now
  plot the EXCESS  max(0, sigma_SVGP - sigma_inf)  where sigma_inf =
  that fit's pooled far-field baseline (the quiescent-flow epistemic
  floor: median of raw sigma_loc*sqrt(v_GP) over the _far_mask sdf>3D
  population, pooled over the fit's four frames -- ONE constant per
  fit).  Rare below-baseline pixels CLIP to 0 = exact white; the
  clipped-pixel fraction is recorded per figure in the sidecar.
  EVERYTHING VISUAL IS UNCHANGED (Sanaa correction to the running
  order): title stays $\\sigma_{SVGP}$, same CMAP_SIGMA_RAMP, same
  plain Normalize(0, 2) -- the values on the bar are now excess; the
  OOD ceiling reference on this scale is prior_sigma - sigma_inf.  The
  baseline subtraction is stated in the CAPTION (Sanaa), so the sidecar
  MUST carry the subtraction note.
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
# the island+prism 2x2 is placed on a deck slide (advisor round
# 2026-09-23): 330 dpi, matching the other advisor-fix renders
DPI_2x2 = 330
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
        'units_note': STD_UNITS_NOTE,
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
        # telS-A (Sanaa conference-deck order 2026-09-20): the island
        # fit's OWN held-out member (piff_fpc_gpres_reg_holdTelSA), probed
        # by scripts/orcd/stage0_sigma_err_fpc_telsa.sbatch.  t0/T_shed
        # from the member's registry (pp_abcd GEOM / fr_core MEMBERS:
        # T_shed = nr_common.mean_shed_period of its telegraph U(t); L004).
        # SCALE-EXCLUDED (below): drawn on the island fit's shared scales
        # and sigma_inf, never pooled into them.
        ('telSA', 'fpc_reg_telsa_snap', 'FPC-telS-A', 'OOD',
         44.550000000000004, 2.815435513740509),
    ]),
    ('cape fit', [
        ('cape_ind', 'cape_reg_ind_snap', 'FPCape-const', 'IND',
         45.0, 6.302657647272031),
        ('cape', 'cape_reg_best', 'FPCape-const_short', 'OOD',
         10.35, 6.3356849003810565),
    ]),
]
# Tags drawn ON a group's shared scales but EXCLUDED from computing them
# (and from the snapM/2x2 sigma_inf pooling).  Two reasons, both binding:
# (a) the delivered island/prism figures' shared scales and the island-fit
#     sigma_inf (0.03617) must not move when a new member joins the group
#     (their sidecars state 'pooled over the fit's four frames');
# (b) comparability -- the new member is READ AGAINST the fit's existing
#     scale, so it must not feed back into that scale.
# A scale-excluded tag that is absent on disk is skipped with a note and
# the group renders exactly as before -- it can never block the group.
SCALE_EXCLUDED_TAGS = {'fpc_reg_telsa_snap'}
SNAP_TAGS = [s[1] for _, mm in SNAP_GROUPS for s in mm]


def _pooled(mem_data):
    """The subset of a group's loaded members that DEFINES the shared
    scales (and sigma_inf where applicable): everything not
    scale-excluded.  Entry layout: (short, tag, member, ...)."""
    return [e for e in mem_data if e[1] not in SCALE_EXCLUDED_TAGS]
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
# RAW-UNITS ruling 2026-08-18j: every snapshot canvas re-dimensionalized
# by the frozen per-pixel sigma_loc plane.  The L002 identity every raw
# sidecar carries verbatim:
RAW_IDENTITY_L002 = (
    'the GP trains/evals on the STANDARDIZED residual internally; only '
    'the display re-dimensionalizes via the frozen per-pixel sigma_loc '
    'plane (snap_sigma_loc = the trainer\'s own cnn.sigma_loc read, '
    'L004): raw residual = sigma_loc*(y/sigma_loc - pred_std), raw SVGP '
    'mean = sigma_loc*mu, raw epistemic std = sigma_loc*sqrt(v_GP) -- '
    'exact by GP linearity under the per-pixel scaling')
RAW_UNITS = ('RAW nondim Pi-target units (standardized array x '
             'per-pixel sigma_loc)')
DISPLAY_POP = 'full scored population (valid px); no display mask'
STD_UNITS_NOTE = ('standardized units (y/sigma_loc space, where the GP '
                  'trains and evaluates) -- intentionally UNCHANGED '
                  'under the 2026-08-18j raw-units ruling, which '
                  'applies to snapshot canvases only')
# FINAL sigma-scale spec (Sanaa 2026-08-18p, supersedes the 18o
# baseline-centred TwoSlopeNorm and with it the 18m/18n centred specs):
# the snapM and 2x2 sigma panels draw TRUE sigma with WHITE AT ZERO,
# SEQUENTIAL upward -- CMAP_SIGMA_RAMP = the UPPER white-to-red half of
# seismic as a truncated 257-level colormap, plain Normalize(vmin=0,
# vmax=2), NO TwoSlopeNorm anywhere.  Far field (~0.04) renders
# near-white, the near-body collar red, deep red = 2.  Below-baseline
# blue is GONE BY DESIGN: the map is sequential, there is no below-zero
# to show.  Rule-10 note: seismic is the project's ERROR map -- Sanaa
# explicitly chose its red ramp for the uncertainty MAGNITUDE on
# 2026-08-18 (per-figure supersession, recorded in every sigma sidecar).
SIGMA_NORM_LIMS = (0.0, 2.0)
# The upper half [0.5, 1.0] of a 513-level seismic: sampling an ODD
# 2N+1-level parent at 0.5 lands exactly on its centre entry (index
# 256/512), which for seismic is exact white -- the same odd-LUT rule
# pp_style applies to the diverging maps (257 there, 513 here so the
# HALF still has 257 entries and a well-defined exact-white zero bin).
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
CMAP_SIGMA_RAMP = LinearSegmentedColormap.from_list(
    'seismic_upper_half',
    plt.get_cmap('seismic', 513)(np.linspace(0.5, 1.0, 257)), N=257)


def assert_sigma_ramp_lut(cmap=CMAP_SIGMA_RAMP):
    """Machine check (pp_style.assert_field_lut analogue, universal
    invariant 4) for the two properties the sigma ramp must have: an
    EXACT-white ZERO bin (lut[0] == (255,255,255) in PNG units) and the
    seismic deep-red top (128,0,0).  Runs at import, so a future edit
    cannot silently break either."""
    lut0 = np.round(np.asarray(cmap(0)[:3]) * 255.0).astype(int)
    assert tuple(lut0) == (255, 255, 255), (
        'sigma ramp zero bin not exact white: %s' % lut0)
    top = np.round(np.asarray(cmap(256)[:3]) * 255.0).astype(int)
    assert tuple(top) == (128, 0, 0), (
        'sigma ramp top not seismic deep red: %s' % top)
    return tuple(lut0)


assert_sigma_ramp_lut()

SIGMA_SUPERSESSION = (
    'sigma-panel display supersession chain: 18h viridis -> 18m/18n/18o '
    'baseline-centred bwr TwoSlopeNorm variants -> 18p white-zero '
    'seismic upper-half ramp -> 18r EXCESS display (THIS revision: the '
    'plotted DATA becomes max(0, sigma_SVGP - sigma_inf); ramp, norm, '
    'title all unchanged from 18p); below-baseline blue is gone BY '
    'DESIGN -- the map is sequential, and under 18r below-baseline '
    'pixels clip to 0 = exact white')
SIGMA_RULE10_NOTE = (
    'project rule 10 reserves seismic for ERROR/difference maps; Sanaa '
    'explicitly chose the seismic red ramp for the uncertainty '
    'MAGNITUDE on 2026-08-18 (per-figure supersession of rule 10 -- '
    'this figure family only, the field/error split stands elsewhere)')


def _sigma_note(fit_base):
    return ('sigma panel DISPLAY QUANTITY (Sanaa 2026-08-18r, '
            'supersedes 18p as the plotted data): max(0, sigma_SVGP - '
            'sigma_inf), sigma_inf = %.4g = this fit\'s pooled '
            'far-field baseline (the quiescent-flow epistemic floor; '
            'median of RAW sigma_loc*sqrt(v_GP) over the _far_mask '
            'sdf>3D population pooled over the fit\'s four frames -- '
            'ONE constant per fit).  Below-baseline pixels CLIP to 0 = '
            'exact white (clip fraction recorded in this sidecar).  '
            'Drawn on CMAP_SIGMA_RAMP -- the UPPER white-to-red half '
            'of seismic as a truncated 257-level colormap (entry 0 = '
            'exact white, asserted at import by assert_sigma_ramp_lut) '
            '-- under plain Normalize(vmin=0, vmax=2) UNCHANGED from '
            '18p (the bar values are now EXCESS above sigma_inf; the '
            'OOD ceiling reference on this scale is prior_sigma - '
            'sigma_inf).  The panel TITLE stays sigma_SVGP unchanged '
            '(Sanaa correction: no visual change; the baseline '
            'subtraction is stated in the caption, so THIS note is the '
            'record of it)' % fit_base)


def _sigma_norm():
    """Plain 0..2 norm (18p): white AT zero, sequential upward."""
    return Normalize(vmin=SIGMA_NORM_LIMS[0], vmax=SIGMA_NORM_LIMS[1])


def _far_mask(valid, sdf):
    """Far-field population: valid px with sdf > 3*D (D read from the
    member's own sdf depth, as in the regbnd variant)."""
    D = float(-2.0 * sdf.min())
    return valid & (sdf > 3.0 * D)


def _far_baseline(g_raw, valid, sdf):
    """Per-member/frame far-field raw-sigma median (reporting only; the
    display vcenter is the per-fit POOLED baseline)."""
    far = _far_mask(valid, sdf)
    return (float(np.nanmedian(g_raw[far])) if far.any() else None)
# the giant-disc finding (confirmed 2026-08-18 from the stored arrays):
# recorded verbatim in every sigma-panel sidecar so captions can state it
DISC_NOTE = (
    'the giant disc of the STANDARDIZED sigma view was MODEL STRUCTURE '
    '(xi = clip(sdf, 0, 2D)/2D saturates at sdf = 2D; sigma_n^2 locks '
    'to 0.0446 for sdf/D >= 1.98).  In the RAW view (x sigma_loc, '
    'ruling 2026-08-18j) the disc no longer dominates: measured on '
    'FPC-const tau=3, the sdf=2D ring jump is 5.1% of the raw display '
    'range (vs ~11% of the tight standardized range that filled the '
    'colormap); what remains visible is sigma_loc\'s OWN (region, xi) '
    'table structure showing through -- the bright near-body annulus '
    'and a straight vertical wake-region boundary at x ~= 14.5 where '
    'sigma_loc steps 0.075 -> 0.42 (5.6x, ~6% of the raw display '
    'range; NOT the sdf=2D circle, which sits at x = 15.1)')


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
                cmap, lo, hi, dotted_level=None, dotted_field=None,
                norm=None):
    """One snapshot panel, the template mechanics + the 2026-08-18h
    verdicts: gaussian-interpolated field from a nearest-scored fill,
    flat-grey unscored overlay (nearest), WHITE body inside the black
    chi=0.5 outline, optional dotted overlay contour (region boundary
    variant).  Returns the imshow handle (colorbar attached here)."""
    kw = ({'norm': norm} if norm is not None
          else {'vmin': lo, 'vmax': hi})
    im = ax.imshow(_nn_fill(np.where(valid, np.nan_to_num(
                       np.asarray(fld, float)), 0.0), valid),
                   origin='lower', cmap=cmap,
                   interpolation='gaussian', aspect='equal',
                   extent=extent, zorder=1, **kw)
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
        n_req = sum(1 for s in specs if s[1] not in SCALE_EXCLUDED_TAGS)
        mem_data = []
        for short, tag, member, lab, T0, TS in specs:
            opt = tag in SCALE_EXCLUDED_TAGS
            if tag not in sigerr:
                print(f'[intuitive] snapshots {fit}: tag {tag} missing -- '
                      + ('optional member skipped, group unchanged'
                         if opt else
                         'group skipped (shared scales need all members)'))
                if opt:
                    continue
                break
            se = sigerr[tag]
            mp = np.load(os.path.join(se['dir'], f'map__{member}.npz'))
            if any(k not in mp.files for k in
                   ('snap_r', 'snap_sigma_tot', 'snap_sigma_loc')):
                print(f'[intuitive] snapshots {fit}: map__{member}.npz '
                      f'has no raw-capable snapshot dump -- '
                      + ('optional member skipped' if opt
                         else 'group skipped'))
                if opt:
                    continue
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
        if len(_pooled(mem_data)) != n_req:
            continue
        # ONE scale per quantity per FIT: pooled p99.5 over every
        # scored px of the POOLED members' snapshot frames -- RAW units
        # (x sigma_loc, ruling 2026-08-18j); scale-excluded members are
        # drawn on this scale, never pooled into it
        r_all, s_all = [], []
        for *_x, mp, valid, _chi in _pooled(mem_data):
            for k in range(len(np.asarray(mp['snap_times_actual']))):
                sl = np.asarray(mp['snap_sigma_loc'][k], float)
                r_all.append((np.asarray(mp['snap_r'][k], float)
                              * sl)[valid])
                s_all.append((np.asarray(mp['snap_sigma_tot'][k],
                                         float) * sl)[valid])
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
                     * np.asarray(mp['snap_sigma_loc'][k], float)
                     for k in range(len(t_act))]
            s_raw = [np.asarray(mp['snap_sigma_tot'][k], float)
                     * np.asarray(mp['snap_sigma_loc'][k], float)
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
                            'unscored, true-r retitle, viridis sigma) '
                            '+ 2026-08-18j RAW-UNITS ruling (fields x '
                            'sigma_loc, supersedes the standardized '
                            'display in place)',
                    'raw_display_identity_L002': RAW_IDENTITY_L002,
                    'display_population': DISPLAY_POP,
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
                    'units': RAW_UNITS,
                    'noise_table_consistency': cc,
                    'r_scale': '0-centred CMAP_FIELD (bwr 257), +/- '
                               'pooled p99.5 |r*sigma_loc| (RAW) over '
                               'ALL FOUR frames of the %s (IND+OOD) '
                               '= %.4g' % (fit, rmax),
                    'sigma_scale': '0-anchored CMAP_SIGMA (viridis), '
                                   'vmax = pooled p99.5 of RAW '
                                   'sigma_tot*sigma_loc over the same '
                                   'four frames = %.4g' % smax,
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
#   (the _r5 fixed-range variant was dropped by the 2026-08-18j raw
#   ruling -- raw units kill the near-white stripes it chased)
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
                 'FPCape-const_short': 'cape_reg_best',
                 # telS-A rides the island fit's own 40-frame probe --
                 # fpc_reg_best is a probe of the SAME checkpoint
                 # (piff_fpc_gpres_reg_holdTelSA) and carries
                 # FPC-telS-A__frame_med (it is that probe's MAP_MEMBER)
                 'FPC-telS-A': 'fpc_reg_best'}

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
        'units_note': STD_UNITS_NOTE,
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
      - RAW units per the 2026-08-18j ruling (fields x sigma_loc); the
        _r5 fixed-range variant is DROPPED (the raw view kills the
        near-white stripes it chased).
    Consistency (L003) before anything is drawn: each snapshot frame's
    median v_GP must land inside the member's 40-frame stage0_vgp
    frame-median envelope widened by the stage0 band [0.8, 1.25] -- two
    independently produced reads of the same epistemic field."""
    from pp_paper_result_figs import _vort_box
    chz = np.load(CHI_NPZ)
    written = []
    for fit, specs in SNAP_GROUPS:
        n_req = sum(1 for s in specs if s[1] not in SCALE_EXCLUDED_TAGS)
        mem_data = []
        for short, tag, member, lab, T0, TS in specs:
            opt = tag in SCALE_EXCLUDED_TAGS
            if tag not in sigerr:
                print(f'[intuitive] snapE {fit}: tag {tag} missing -- '
                      + ('optional member skipped' if opt
                         else 'group skipped'))
                if opt:
                    continue
                break
            se = sigerr[tag]
            mp = np.load(os.path.join(se['dir'], f'map__{member}.npz'))
            if any(k not in mp.files for k in
                   ('snap_sigma_gp', 'snap_sigma_loc')):
                print(f'[intuitive] snapE {fit}: map__{member}.npz has '
                      f'no raw-capable epistemic snapshot dump -- '
                      + ('optional member skipped' if opt
                         else 'group skipped'))
                if opt:
                    continue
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
                      f'missing -- cross-check impossible, '
                      + ('optional member skipped' if opt
                         else 'group skipped'))
                if opt:
                    continue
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
        if len(_pooled(mem_data)) != n_req:
            continue
        r_all, g_all = [], []
        for *_x, mp, valid, _chi, _sm, _env in _pooled(mem_data):
            for k in range(len(np.asarray(mp['snap_times_actual']))):
                sl = np.asarray(mp['snap_sigma_loc'][k], float)
                r_all.append((np.asarray(mp['snap_r'][k], float)
                              * sl)[valid])
                g_all.append((np.asarray(mp['snap_sigma_gp'][k],
                                         float) * sl)[valid])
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
                     * np.asarray(mp['snap_sigma_loc'][k], float)
                     for k in range(len(t_act))]
            g_raw = [np.asarray(mp['snap_sigma_gp'][k], float)
                     * np.asarray(mp['snap_sigma_loc'][k], float)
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
                # _r5 variant DROPPED (2026-08-18j: the raw view kills
                # the near-white stripes the fixed [-5,5] range chased)
                for r_lo_hi, suffix in [((-rmax, rmax), '')]:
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
                                '2026-08-18g + 2026-08-18j RAW-UNITS '
                                'ruling (fields x sigma_loc, '
                                'supersedes the standardized display '
                                'in place; _r5 variant dropped)',
                        'raw_display_identity_L002': RAW_IDENTITY_L002,
                        'display_population': DISPLAY_POP,
                        'fit': fit, 'label': lab,
                        'sigma_quantity': 'EPISTEMIC only, RAW units: '
                                          'sigma_loc*sqrt(v_GP) '
                                          '(latent posterior std, '
                                          'likelihood noise EXCLUDED; '
                                          'probe computes gp(z)'
                                          '.variance before lik)',
                        'sigma_scale': 'CMAP_SIGMA (viridis), TIGHT '
                                       'range [pooled p0.5, pooled '
                                       'p99.5] of RAW sigma_loc*'
                                       'sqrt(v_GP) over all four '
                                       'frames of the %s = [%.4g, '
                                       '%.4g] (NOT 0-anchored)'
                                       % (fit, gmin, gmax),
                        'r_title': 'the TRUE residual, RAW units: '
                                   'sigma_loc*(y/sigma_loc - '
                                   'pred_std), titled $r$',
                        'sigma_disc_structure': DISC_NOTE,
                        'r_scale': '0-centred CMAP_FIELD (bwr 257), '
                                   '+/- pooled p99.5 |r*sigma_loc| '
                                   '(RAW) over the same four frames '
                                   '= %.4g' % rmax,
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
                        'units': RAW_UNITS,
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
    the EPISTEMIC sigma EXCESS max(0, sigma_SVGP - sigma_inf) (Sanaa
    2026-08-18r data-only revision; sigma_inf = the fit's pooled
    far-field baseline) on the 2026-08-18p white-zero seismic
    upper-half ramp (CMAP_SIGMA_RAMP, plain Normalize 0..2, title
    unchanged -- supersedes the 18m/18n/18o baseline-centred norms and
    the acbc0bc tight range before them).  Template mechanics + the
    2026-08-18h
    unscored/body treatment via _draw_panel; same L003 epistemic
    envelope gate as the snapE set.  Island tau=3 additionally ships a
    _regbnd variant: thin dotted contour of the region-input saturation
    circle sdf = sdf_clip_D*D = 2D on the sigma panel only (the
    giant-disc provenance, DISC_NOTE)."""
    from pp_paper_result_figs import _vort_box
    chz = np.load(CHI_NPZ)
    written = []
    for fit, specs in SNAP_GROUPS:
        n_req = sum(1 for s in specs if s[1] not in SCALE_EXCLUDED_TAGS)
        mem_data = []
        for short, tag, member, lab, T0, TS in specs:
            opt = tag in SCALE_EXCLUDED_TAGS
            if tag not in sigerr:
                print(f'[intuitive] snapM {fit}: tag {tag} missing -- '
                      + ('optional member skipped' if opt
                         else 'group skipped'))
                if opt:
                    continue
                break
            se = sigerr[tag]
            mp = np.load(os.path.join(se['dir'], f'map__{member}.npz'))
            if any(k not in mp.files for k in
                   ('snap_mean_gp', 'snap_sigma_loc')):
                print(f'[intuitive] snapM {fit}: map__{member}.npz has '
                      f'no raw-capable posterior-mean dump -- '
                      + ('optional member skipped' if opt
                         else 'group skipped'))
                if opt:
                    continue
                break
            valid = np.asarray(mp['valid'], bool)
            sdf = np.asarray(mp['sdf'], float)
            chi = np.asarray(chz[f'{member}_chi_obs'], float)
            assert np.array_equal(chi > 0.5, sdf < 0.0), \
                f'{member}: chi_obs>0.5 pixel-set != probe sdf<0'
            vtag = SNAPE_VGP_TAG[member]
            if vtag not in stage0:
                print(f'[intuitive] snapM {fit}: stage0 tag {vtag} '
                      f'missing -- cross-check impossible, '
                      + ('optional member skipped' if opt
                         else 'group skipped'))
                if opt:
                    continue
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
        if len(_pooled(mem_data)) != n_req:
            continue
        # scales AND sigma_inf pool over the non-excluded members only:
        # the island fit's shared r scale, sigma range and far-field
        # baseline are fixed by its own four frames whether or not a
        # scale-excluded member (telS-A) is drawn beside them
        r_all, g_all, far_all = [], [], []
        for *_x, mp, valid, _sdf, _chi in _pooled(mem_data):
            far = _far_mask(valid, _sdf)
            for k in range(len(np.asarray(mp['snap_times_actual']))):
                sl = np.asarray(mp['snap_sigma_loc'][k], float)
                g_k = np.asarray(mp['snap_sigma_gp'][k], float) * sl
                r_all.append((np.asarray(mp['snap_r'][k], float)
                              * sl)[valid])
                g_all.append(g_k[valid])
                far_all.append(g_k[far])
        rmax = float(np.nanpercentile(np.abs(np.concatenate(r_all)), 99.5))
        g_cat = np.concatenate(g_all)
        # RAW-units tight per-fit sigma range (ruling 2026-08-18j):
        # pooled p0.5..p99.5 of sigma_loc*sqrt(v_GP) across the fit's
        # four frames -- recomputed on the raw quantity; the acbc0bc
        # standardized-range gate is retired with the standardized
        # display it certified
        glo = float(np.nanpercentile(g_cat, 0.5))
        ghi = float(np.nanpercentile(g_cat, 99.5))
        # PER-FIT pooled far-field baseline = sigma_inf under the 18r
        # excess ruling: no longer reporting-only -- it is SUBTRACTED
        # from the displayed sigma (one constant per fit, the
        # quiescent-flow epistemic floor from the _far_mask sdf>3D
        # population pooled over the fit's four frames)
        fit_base = float(np.nanmedian(np.concatenate(far_all)))
        print(f'[intuitive] snapM {fit}: RAW shared r +/-{rmax:.4g}, '
              f'sigma_GP raw range [{glo:.4g}, {ghi:.4g}], sigma_inf '
              f'(far-field baseline, SUBTRACTED per 18r) {fit_base:.4g}')
        for (short, tag, member, lab, T0, TS, se, mp, valid, sdf,
             chi) in mem_data:
            t_tgt = np.asarray(mp['snap_times_target'], float)
            t_act = np.asarray(mp['snap_times_actual'], float)
            tau_act = (t_act - T0) / TS
            tau_tgt = (t_tgt - T0) / TS
            N = valid.shape[0]
            dx = L_DOMAIN / N
            coord = (np.arange(N) + 0.5) * dx
            sl_k = [np.asarray(mp['snap_sigma_loc'][k], float)
                    for k in range(len(t_act))]
            r_raw = [np.asarray(mp['snap_r'][k], float) * sl_k[k]
                     for k in range(len(t_act))]
            m_raw = [np.asarray(mp['snap_mean_gp'][k], float) * sl_k[k]
                     for k in range(len(t_act))]
            g_raw = [np.asarray(mp['snap_sigma_gp'][k], float) * sl_k[k]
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
                # 18r EXCESS display: subtract the fit's sigma_inf,
                # clip rare below-baseline px to 0 (= exact white on
                # the ramp); clip fraction recorded in the sidecar
                g_exc = np.clip(g_raw[k] - fit_base, 0.0, None)
                clip_frac = float(np.mean(
                    g_raw[k][valid] < fit_base))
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
                    for ax, fld, pname, cm, lo2, hi2, dot, nrm in (
                            (axs[0], r_raw[k],
                             r'$y-\widehat{y}_{\rm CNN}$',
                             S.CMAP_FIELD, -rmax, rmax, None, None),
                            (axs[1], m_raw[k],
                             r'$\widehat{r}_{\rm SVGP}$', S.CMAP_FIELD,
                             -rmax, rmax, None, None),
                            (axs[2], g_exc, r'$\sigma_{\rm SVGP}$',
                             CMAP_SIGMA_RAMP, None, None, dot_lvl,
                             _sigma_norm())):
                        _draw_panel(
                            fig, ax, fld, valid, coord, chi, extent, win,
                            '%s        $t/T_{\\mathrm{shed}} = %s$'
                            % (pname, _tlab(k)), cm, lo2, hi2,
                            dotted_level=dot, dotted_field=sdf,
                            norm=nrm)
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
                                '2026-08-18h + 2026-08-18j RAW-UNITS '
                                'ruling + 2026-08-18r EXCESS-sigma '
                                'revision: [y - y_hat_CNN | r_hat_SVGP '
                                '| max(0, sigma_SVGP - sigma_inf)], '
                                'all x sigma_loc (supersedes the '
                                'standardized display and the 18p '
                                'true-sigma panel in place; canvas '
                                'visually unchanged except the data)'
                                + ('; sigma panel carries a thin DOTTED '
                                   'contour of the region-input '
                                   'saturation circle sdf = 2D '
                                   '(optional variant, coordinator '
                                   'order)' if suffix else ''),
                        'raw_display_identity_L002': RAW_IDENTITY_L002,
                        'display_population': DISPLAY_POP,
                        'fit': fit, 'label': lab,
                        'panel_quantities': {
                            'y_minus_y_hat_CNN': 'RAW residual '
                                                 'sigma_loc*(y/'
                                                 'sigma_loc - '
                                                 'pred_std) = snap_r '
                                                 '* snap_sigma_loc '
                                                 '(the CNN\'s raw '
                                                 'residual; the SVGP '
                                                 'target is its '
                                                 'standardized form)',
                            'r_hat_SVGP': 'RAW SVGP prediction '
                                          'sigma_loc*mu (snap_mean_gp '
                                          '= gp(z).mean, latent '
                                          'posterior, pre-likelihood, '
                                          'L004; scaling exact by GP '
                                          'linearity)',
                            'sigma_SVGP': 'EXCESS RAW epistemic std '
                                          '(18r): max(0, sigma_loc*'
                                          'sqrt(v_GP) - sigma_inf) = '
                                          'max(0, snap_sigma_gp x '
                                          'snap_sigma_loc - '
                                          'sigma_inf); title on the '
                                          'canvas stays sigma_SVGP '
                                          '(caption states the '
                                          'subtraction)'},
                        'title_choice': 'residual panel titled '
                                        '$y-\\widehat{y}_{CNN}$ (full '
                                        'form fits at fontsize 11.5)',
                        'r_scale': '0-centred CMAP_FIELD (bwr 257), '
                                   '+/- pooled p99.5 of RAW '
                                   '|r*sigma_loc| over the four '
                                   'frames of the %s = %.4g; the '
                                   'SVGP-mean panel shares it EXACTLY '
                                   '(over/under-prediction reads '
                                   'directly)' % (fit, rmax),
                        'sigma_scale': _sigma_note(fit_base)
                                       + '; raw pooled p0.5/p99.5 '
                                       'over the fit\'s four frames = '
                                       '[%.4g, %.4g] (recorded, no '
                                       'longer the display range)'
                                       % (glo, ghi),
                        'sigma_cmap_supersession': SIGMA_SUPERSESSION,
                        'sigma_rule10_note': SIGMA_RULE10_NOTE,
                        'sigma_display_quantity_18r':
                            'max(0, sigma_SVGP - sigma_inf) -- the '
                            'EXCESS epistemic std above the '
                            'quiescent-flow floor (Sanaa 2026-08-18r: '
                            'the constant background read as a bias); '
                            'revision chain 18h -> 18m/n/o -> 18p -> '
                            '18r, supersedes 18p',
                        'sigma_inf': {
                            'value': fit_base,
                            'provenance': 'per-fit pooled far-field '
                                          'baseline: median of RAW '
                                          'sigma_loc*sqrt(v_GP) over '
                                          'the _far_mask population '
                                          '(valid & sdf > 3D, D from '
                                          'the member\'s own sdf '
                                          'depth) pooled over the '
                                          'fit\'s four frames '
                                          '(IND+OOD, both taus) -- '
                                          'the same _far_mask code '
                                          'path and value as the 18p '
                                          'sigma_far_field_baseline_'
                                          'fit_pooled record (L003 '
                                          'reconciled)'},
                        'sigma_clip_fraction_below_baseline':
                            clip_frac,
                        'sigma_ood_ceiling_reference':
                            'on this excess scale the OOD saturation '
                            'ceiling is prior_sigma - sigma_inf '
                            '(prior_sigma = sigma_loc*sqrt(kernel '
                            'outputscale), the RBF bound)',
                        'sigma_far_field_baseline_fit_pooled': fit_base,
                        'far_field_sigma_baseline_raw':
                            _far_baseline(g_raw[k], valid, sdf),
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
                        'units': RAW_UNITS,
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
# A-PRIORI SET (Sanaa order 2026-08-18i; RAW units per 2026-08-18j).
# THR_DISPLAY survives only as the quiet-zone DEFINITION for the snapY
# stripe metrics (standardized |r| <= THR = the pre-ruling quiescent
# zone); the thresholded _thr display variants themselves are DROPPED
# (superseded -- the raw view kills the stripes the threshold fought).
THR_DISPLAY = 0.005


def _collect_snap(sigerr, stage0, need_keys, gate_epistemic):
    """Shared SNAP_GROUPS loader for the 2026-08-18i sets: same L008
    chi-vs-sdf assert and (optionally) the same L003 epistemic envelope
    gate as fig_snapshots_mean.  Yields (fit, mem_data) only for groups
    whose members ALL carry the needed snapshot keys."""
    chz = np.load(CHI_NPZ)
    out = []
    for fit, specs in SNAP_GROUPS:
        n_req = sum(1 for s in specs if s[1] not in SCALE_EXCLUDED_TAGS)
        mem_data = []
        for short, tag, member, lab, T0, TS in specs:
            opt = tag in SCALE_EXCLUDED_TAGS
            if tag not in sigerr:
                print(f'[intuitive] snap-collect {fit}: tag {tag} '
                      f'missing -- '
                      + ('optional member skipped' if opt
                         else 'group skipped'))
                if opt:
                    continue
                break
            se = sigerr[tag]
            mp = np.load(os.path.join(se['dir'], f'map__{member}.npz'))
            if any(k not in mp.files for k in need_keys):
                print(f'[intuitive] snap-collect {fit}: map__{member}'
                      f'.npz lacks {need_keys} -- '
                      + ('optional member skipped' if opt
                         else 'group skipped'))
                if opt:
                    continue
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
                          f'{vtag} missing -- '
                          + ('optional member skipped' if opt
                             else 'group skipped'))
                    if opt:
                        continue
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
        if len(_pooled(mem_data)) == n_req and mem_data:
            out.append((fit, mem_data))
    return out


def _snap_crop(mp, valid, coord):
    """The established per-member crop: template _vort_box on the RAW
    residual squared (r*sigma_loc, ruling 2026-08-18j), union of the
    member's snapshot frames, margined box clamped to the scored bbox
    -- same logic as the inline crops of fig_snapshots/E/M so every
    snapshot set of a member shares ONE window."""
    from pp_paper_result_figs import _vort_box
    t_act = np.asarray(mp['snap_times_actual'], float)
    r_raw = [np.asarray(mp['snap_r'][k], float)
             * np.asarray(mp['snap_sigma_loc'][k], float)
             for k in range(len(t_act))]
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


def fig_snapshots_y(sigerr, stage0, figs):
    """A-PRIORI CNN AND TARGET FIELDS (Sanaa order 2026-08-18i, RAW
    units per 2026-08-18j): regiongp_snapY_<short>_tau<N>.png, 1x2
    [y_hat_CNN | y] = snap_pred_std*sigma_loc / snap_ystd*sigma_loc.
    These ARE the a-priori quantities: the CNN evaluated on the stored
    fDNS-filtered input frames, no rollout anywhere in the loop.  Paper
    template + 2026-08-18h grey/body treatment via _draw_panel; bwr
    0-centred; ONE shared scale across BOTH panels of a figure = +/-
    pooled p99.5 of the RAW |pred| U |target| over the frame's valid
    px.  Crop = the same per-member raw-r^2 _vort_box window as every
    other snapshot set (one window per member across all sets).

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
            ('snap_r', 'snap_pred_std', 'snap_ystd',
             'snap_sigma_loc'), False):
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
                sl = np.asarray(mp['snap_sigma_loc'][k], float)
                # L003 wiring gate on the STANDARDIZED arrays (the
                # stored quantities): y - pred == r to float32 rounding
                dev = float(np.nanmax(np.abs(
                    (y_k - p_k - r_k)[valid])))
                if dev > 1.0e-4:
                    raise SystemExit(
                        f'{member} frame {k}: snap_ystd - snap_pred_std '
                        f'!= snap_r (max abs dev {dev:.3e} > 1e-4 '
                        f'float32 budget) -- L003 STOP')
                # RAW display fields (ruling 2026-08-18j)
                p_r = p_k * sl
                y_r = y_k * sl
                vmax = float(np.nanpercentile(np.abs(np.concatenate(
                    [p_r[valid], y_r[valid]])), 99.5))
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
                for pnm, fld in (('ycnn', p_r), ('ytarget', y_r)):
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
                        (axs[0], p_r, r'$\widehat{y}_{\rm CNN}$'),
                        (axs[1], y_r, r'$y$')):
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
                    'spec': 'a-priori CNN prediction and target, 1x2 '
                            '[y_hat_CNN | y], RAW units (Sanaa '
                            '2026-08-18i + 2026-08-18j raw ruling; '
                            'supersedes the standardized display in '
                            'place)',
                    'raw_display_identity_L002': RAW_IDENTITY_L002,
                    'display_population': DISPLAY_POP,
                    'a_priori_statement': 'snap_pred_std and snap_ystd '
                                          'ARE the a-priori quantities: '
                                          'the CNN evaluated on the '
                                          'stored fDNS-filtered input '
                                          'frames -- no rollout '
                                          'anywhere in the loop',
                    'panel_quantities': {
                        'y_hat_CNN': 'snap_pred_std * sigma_loc = the '
                                     'CNN head output '
                                     're-dimensionalized, RAW units',
                        'y': 'snap_ystd * sigma_loc = the RAW target '
                             '(sigma_loc*(y/sigma_loc))'},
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
                                    '+/- pooled p99.5 of RAW |pred*'
                                    'sigma_loc| U |y| over this '
                                    'frame\'s valid px = %.4g' % vmax,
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
                    'units': RAW_UNITS,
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


def fig_island_prism_2x2(sigerr, stage0, figs):
    """COMBINED PAPER FIGURE (Sanaa order via coordinator 2026-08-18k):
    regiongp_island_prism_2x2.png, modeled on the case_setup figure's
    shared-axes style.  2x2, ALL FOUR panels bwr on ONE shared colorbar
    FIXED at [-5, 5] (raw units, cb284d0 quantities):
      row 1  island FPC-const (IND):  [raw residual | raw sigma_SVGP]
      row 2  prism FPSq-chirp (OOD):  same two panels
    tau = 3 both rows.  The residual panel is TITLED $r_{SVGP}$ (Sanaa:
    her paper's name for the true residual) with the usual time tag; the
    sigma panel $\\sigma_{SVGP}$.  Row super-titles in the case_setup
    manner (fig.text above each row); ONE x and ONE y label
    (supxlabel/supylabel).  Row-2 wording matches the paper case_setup
    figure's own name for the member -- 'Square body' (its panel title),
    NOT 'Square prism' (the prose term) -- per the coordinator's
    match-the-figure conditional; recorded in the sidecar.

    SANAA ROUNDS 2026-08-18l/m: row subtitles LEFT-ALIGNED (18q round:
    anchored just right of the LEFT colorbar, further left than the 18l
    panel-flush anchor -- see the inline measured-collision comment);
    TWO colorbars -- LEFT bar serves the two
    residual panels at [-5, 5]; RIGHT bar serves the two sigma panels
    under the 2026-08-18p FINAL spec (supersedes the 18o
    baseline-centred TwoSlopeNorm): CMAP_SIGMA_RAMP = the upper
    white-to-red half of seismic (257 levels, exact-white zero bin,
    asserted at import), plain Normalize(0, 2) -- white AT zero,
    sequential upward, near-body collar red, deep red = 2.  DATA under
    the 2026-08-18r EXCESS revision: the sigma panels plot max(0,
    sigma_SVGP - sigma_inf) with sigma_inf = the island fit's pooled
    far-field baseline (all four frames, the snapM fit_base value);
    below-baseline pixels clip to 0 = exact white; title/ramp/norm
    unchanged from 18p (Sanaa: the subtraction is stated in the
    caption).
    Crops: the same per-member raw-r^2 _snap_crop
    windows as the snapM sets, one per ROW (the two rows keep their own
    extents -- the layout does NOT force a common window; within a row
    the two panels share axes)."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    groups = dict(_collect_snap(
        sigerr, stage0, ('snap_r', 'snap_sigma_gp', 'snap_sigma_loc'),
        True))
    if 'island fit' not in groups:
        print('[intuitive] island_prism_2x2: island group incomplete -- '
              'skipped')
        return
    # the delivered 2x2 is EXACTLY [FPC-const, FPSq-chirp]: any
    # scale-excluded rider on the island group (telS-A) is not a row
    # here and must not join the sigma_inf pooling below either
    mem_data = _pooled(groups['island fit'])  # [FPC-const, FPSq-chirp]
    VLIM = 5.0          # residual panels (left colorbar)
    # sigma panels: 18p white-zero seismic ramp, plain 0..2 norm,
    # right colorbar
    ROW_TITLES_2x2 = [
        r'Circular island, $\mathrm{Re}_D = 3900$ (IND)',
        r'Square body, $\mathrm{Re}_D(t) = U(t)\,D/\nu_0$ (OOD)']
    rows = []
    for (short, tag, member, lab, T0, TS, se, mp, valid, sdf,
         chi) in mem_data:
        t_act = np.asarray(mp['snap_times_actual'], float)
        tau_act = (t_act - T0) / TS
        k = int(np.argmin(np.abs(tau_act - 3.0)))
        # the panel title hard-codes '= 3', so the frame must round to it
        # (2026-09-23: FPC-const 2.998, FPSq-chirp 3.030 on the
        # registry clock pp_abcd.GEOM t_start/T_shed == T0/TS above)
        assert abs(tau_act[k] - 3.0) < 0.05, (member, tau_act)
        sl = np.asarray(mp['snap_sigma_loc'][k], float)
        r_raw = np.asarray(mp['snap_r'][k], float) * sl
        g_raw = np.asarray(mp['snap_sigma_gp'][k], float) * sl
        N = valid.shape[0]
        coord = (np.arange(N) + 0.5) * (L_DOMAIN / N)
        win, box_rec = _snap_crop(mp, valid, coord)
        # 18r: the fit's sigma_inf pools the far field over ALL the
        # member's stored frames (both taus), exactly the snapM
        # fit_base code path -- collected here per member
        far = _far_mask(valid, sdf)
        g_far_frames = [
            (np.asarray(mp['snap_sigma_gp'][kk], float)
             * np.asarray(mp['snap_sigma_loc'][kk], float))[far]
            for kk in range(len(t_act))]
        rows.append(dict(member=member, se=se, tau=float(tau_act[k]),
                         t=float(t_act[k]),
                         frame=int(np.asarray(mp['snap_frames'])[k]),
                         r=r_raw, g=g_raw, valid=valid, chi=chi,
                         coord=coord, win=win, box=box_rec,
                         g_base=_far_baseline(g_raw, valid, sdf),
                         g_far=np.asarray(
                             g_raw[_far_mask(valid, sdf)], float),
                         g_far_frames=g_far_frames,
                         g_stats=[float(np.nanpercentile(g_raw[valid],
                                                         q))
                                  for q in (50, 99.5)]))
    pw = 3.35
    ars = [(rw['win'][3] - rw['win'][2]) / (rw['win'][1] - rw['win'][0])
           for rw in rows]
    fig = plt.figure(figsize=(2 * pw + 1.90,
                              pw * (ars[0] + ars[1]) + 1.9))
    # 2026-08-18l layout: [left colorbar | residual | sigma | right
    # colorbar] -- the LEFT bar serves the residual column at +-VLIM,
    # the RIGHT bar the sigma column at +-VLIM_S
    # spacer column between the left bar and the residual panel keeps
    # the panels' y tick labels clear of the bar (collision seen on the
    # first 18l render: the leading '1' of 11..15 was occluded)
    gs = fig.add_gridspec(2, 5,
                          width_ratios=[0.045, 0.11, 1, 1, 0.045],
                          height_ratios=[ars[0], ars[1]],
                          left=0.10, right=0.905, top=0.90,
                          bottom=0.075, wspace=0.06, hspace=0.42)
    extent = [0.0, L_DOMAIN, 0.0, L_DOMAIN]
    axes_rows = []
    # 18r sigma_inf: the ISLAND-FIT value -- far field pooled over ALL
    # FOUR frames of both members, the exact snapM fit_base code path
    # (chosen over the tau=3-only pooled value so the 2x2 and the snapM
    # island-fit figures subtract the SAME constant; both recorded)
    sig_inf2 = float(np.nanmedian(np.concatenate(
        [f for rw in rows for f in rw['g_far_frames']])))
    # the 18p-recorded tau=3-only pooled value, kept as cross-reference
    base2 = float(np.nanmedian(np.concatenate(
        [rw['g_far'] for rw in rows])))
    print('[intuitive] 2x2 sigma_inf (fit value, all 4 frames, '
          'SUBTRACTED per 18r): %.4g; tau=3-only pooled baseline '
          '(cross-ref): %.4g' % (sig_inf2, base2))
    for rw in rows:
        rw['clip_frac'] = float(np.mean(
            rw['g'][rw['valid']] < sig_inf2))
    for r, rw in enumerate(rows):
        row_axes = []
        for j, (fld, pname, cm, kw) in enumerate((
                (rw['r'], r'$r_{\rm SVGP}$', S.CMAP_FIELD,
                 {'vmin': -VLIM, 'vmax': VLIM}),
                (np.clip(rw['g'] - sig_inf2, 0.0, None),
                 r'$\sigma_{\rm SVGP}$', CMAP_SIGMA_RAMP,
                 {'norm': _sigma_norm()}))):
            ax = fig.add_subplot(gs[r, j + 2])
            ax.imshow(
                _nn_fill(np.where(rw['valid'], np.nan_to_num(
                    np.asarray(fld, float)), 0.0), rw['valid']),
                origin='lower', cmap=cm,
                interpolation='gaussian', aspect='equal',
                extent=extent, zorder=1, **kw)
            _grey_overlay(ax, rw['valid'], extent)
            ax.contourf(rw['coord'], rw['coord'], rw['chi'],
                        levels=[0.5, float(rw['chi'].max()) + 1.0],
                        colors='white', zorder=3)
            ax.contour(rw['coord'], rw['coord'], rw['chi'],
                       levels=[0.5], colors='k', linewidths=1.3,
                       zorder=4)
            # ADVISOR 2026-09-23 time convention (deck-wide, as 0332523):
            # tau_act is (t - t_start)/T_shed, so the title says so
            ax.set_title('%s        $(t - t_0)/T_{\\mathrm{shed}} = 3$'
                         % pname, fontsize=11.5)
            ax.set_xlim(rw['win'][0], rw['win'][1])
            ax.set_ylim(rw['win'][2], rw['win'][3])
            ax.grid(False)
            if j > 0:
                ax.set_yticklabels([])
            row_axes.append(ax)
        axes_rows.append(row_axes)
    # LEFT colorbar (residual column): ticks/labels on its OUTER (left)
    # side so they cannot collide with the residual panels' y ticks
    cax_l = fig.add_subplot(gs[:, 0])
    cb_l = fig.colorbar(ScalarMappable(norm=Normalize(-VLIM, VLIM),
                                       cmap=S.CMAP_FIELD), cax=cax_l)
    cb_l.ax.yaxis.set_ticks_position('left')
    cb_l.ax.yaxis.set_label_position('left')
    # RIGHT colorbar (sigma column): the 18p white-zero seismic ramp --
    # REAL sigma values 0..2 on the ticks, white AT zero, sequential
    # upward (no centre parameter)
    cax_r = fig.add_subplot(gs[:, 4])
    fig.colorbar(ScalarMappable(norm=_sigma_norm(),
                                cmap=CMAP_SIGMA_RAMP), cax=cax_r)
    fig.supxlabel(r'$x$', fontsize=12.0)
    fig.supylabel(r'$y$', fontsize=12.0, x=0.012)
    # row super-titles: LEFT-ALIGNED, anchored just right of the LEFT
    # colorbar (Sanaa 2026-08-18q "further left" round, supersedes the
    # 18l panel-flush anchor).  MEASURED constraint: the row-2 subtitle
    # sits at y ~ 0.45-0.48, INSIDE the left bar's vertical span
    # (0.075-0.90, x body 0.100-0.116), so anchoring at the bar's left
    # edge or the figure margin would paint the text across the bar;
    # the furthest collision-free deliberate anchor is the bar's right
    # edge + a small pad (~0.124 vs the panels' 0.173).  Both rows
    # share the one anchor.  Positions read after a draw (case_setup).
    fig.canvas.draw()
    x_left = cax_l.get_position().x1 + 0.008
    for r, row_axes in enumerate(axes_rows):
        y_top = max(ax.get_position().y1 for ax in row_axes)
        fig.text(x_left, y_top + 0.052, ROW_TITLES_2x2[r], ha='left',
                 va='bottom', fontsize=11.0)
    name = 'regiongp_island_prism_2x2.png'
    outp = os.path.join(figs, name)
    fig.savefig(outp, dpi=DPI_2x2, facecolor='white')
    plt.close(fig)
    _sidecar(outp, {
        'figure': name,
        'spec': 'combined island+prism 2x2 paper figure (Sanaa orders '
                '2026-08-18k + 18l round, case_setup shared-axes '
                'style): rows = FPC-const IND / FPSq-chirp OOD at '
                'tau=3, columns = [raw residual titled r_SVGP | '
                'EXCESS sigma max(0, sigma_SVGP - sigma_inf), Sanaa '
                '2026-08-18r data-only revision, title unchanged]; '
                'residual panels bwr, sigma panels the '
                '2026-08-18p white-zero seismic upper-half ramp; TWO '
                'colorbars -- LEFT serves the residual column at FIXED '
                '[-5, 5], RIGHT serves the sigma column at plain '
                'Normalize(0, 2); row subtitles LEFT-ALIGNED at the '
                'left colorbar\'s right edge + pad (18q round)',
        'row_subtitle_anchor_18q': (
            'Sanaa 2026-08-18q: subtitles moved further LEFT than the '
            '18l panel-flush anchor -- now x = left colorbar right '
            'edge + 0.008 (~0.124 vs panels\' 0.173).  The bar\'s LEFT '
            'edge and the figure margin were MEASURED to collide: the '
            'row-2 subtitle band (y ~ 0.45-0.48) lies inside the '
            'bar\'s vertical span (0.075-0.90, x body 0.100-0.116), '
            'so any anchor left of the bar paints the text across it; '
            'this is the furthest deliberate collision-free x.  Both '
            'rows share the anchor; no-collision verified on render'),
        'raw_display_identity_L002': RAW_IDENTITY_L002,
        'display_population': DISPLAY_POP,
        'units': RAW_UNITS,
        'shared_scale': 'residual column: LEFT colorbar, FIXED [-5, 5] '
                        '0-centred CMAP_FIELD (bwr 257), ticks on its '
                        'outer side (no collision with panel y ticks, '
                        'verified on render); sigma column: RIGHT '
                        'colorbar on CMAP_SIGMA_RAMP under plain '
                        'Normalize(0, 2) (18p); both bars unlabeled '
                        '(different quantities)',
        'sigma_norm': _sigma_note(sig_inf2),
        'sigma_cmap_supersession': SIGMA_SUPERSESSION,
        'sigma_rule10_note': SIGMA_RULE10_NOTE,
        'sigma_display_quantity_18r':
            'max(0, sigma_SVGP - sigma_inf) -- the EXCESS epistemic '
            'std above the quiescent-flow floor (Sanaa 2026-08-18r: '
            'the constant background read as a bias); revision chain '
            '18h -> 18m/n/o -> 18p -> 18r, supersedes 18p; canvas '
            'title stays sigma_SVGP (caption states the subtraction)',
        'sigma_inf': {
            'value': sig_inf2,
            'provenance': 'the ISLAND FIT\'s pooled far-field '
                          'baseline: median of RAW sigma_loc*'
                          'sqrt(v_GP) over the _far_mask population '
                          '(valid & sdf > 3D) pooled over ALL FOUR '
                          'stored frames of both members -- the '
                          'exact snapM fit_base code path/value, '
                          'CHOSEN over the tau=3-only pooled value '
                          'so the 2x2 and the snapM island-fit '
                          'figures subtract the SAME constant (L003 '
                          'reconciled)',
            'tau3_only_pooled_value_18p_record': base2},
        'sigma_clip_fraction_below_baseline': {
            rw['member']: rw['clip_frac'] for rw in rows},
        'sigma_ood_ceiling_reference':
            'on this excess scale the OOD saturation ceiling is '
            'prior_sigma - sigma_inf (prior_sigma = sigma_loc*'
            'sqrt(kernel outputscale), the RBF bound)',
        'sigma_far_field_baseline_fit_pooled': sig_inf2,
        'sigma_ramp_appearance': 'sigma raw p99.5 %.3g (island) / '
                                 '%.3g (prism); under 18r the far '
                                 'field sits AT ~0 (its baseline '
                                 '%.3g subtracted, negatives clipped '
                                 'to exact white) and the near-body '
                                 'annulus red, deep red = 2 '
                                 '(supersedes the 18l [-2,2] '
                                 '0-centred bar whose background '
                                 'read pale pink, the 18m/18n '
                                 '0.5-centred bars whose background '
                                 'read light blue, the 18o '
                                 'baseline-centred TwoSlopeNorm, and '
                                 'the 18p true-sigma near-white '
                                 'background)'
                                 % (rows[0]['g_stats'][1],
                                    rows[1]['g_stats'][1], sig_inf2),
        'far_field_sigma_baseline_raw': {
            rw['member']: rw['g_base'] for rw in rows},
        'residual_title_choice': 'left panels titled r_SVGP (Sanaa: '
                                 'the paper\'s name for the true '
                                 'residual y - y_hat_CNN); quantity = '
                                 'snap_r * snap_sigma_loc',
        'row2_wording': 'the paper case_setup figure names the member '
                        '"Square body" (its panel title), so this row '
                        'title matches it over the prose term '
                        '"square prism" (coordinator conditional)',
        'time_convention': '(t - t_start)/T_shed on each member\'s '
                           'registry clock (pp_abcd.GEOM); panel titles '
                           'read (t - t_0)/T_shed = 3 per the advisor '
                           'round 2026-09-23 (was t/T_shed); tau_actual '
                           'asserted within 0.05 of 3',
        'dpi': DPI_2x2,
        'rows': [{'member': rw['member'],
                  'ckpt': rw['se']['header']['ckpt'],
                  'tau_actual': rw['tau'],
                  't_actual_stored_frame': rw['t'],
                  'frame_index': rw['frame'],
                  'crop': rw['box'],
                  'sigma_raw_p50_p995': rw['g_stats'],
                  'sigma_clip_fraction_below_baseline':
                      rw['clip_frac']}
                 for rw in rows],
        'prism_sigma_time_independence': 'FPSq-chirp snap_mean_gp and '
                                         'snap_sigma_gp are byte-'
                                         'identical across the two '
                                         'stored frames (OOD-saturated '
                                         'kernel inputs), so the tau '
                                         'choice does not affect its '
                                         'sigma panel',
        'crops_note': 'per-member raw-r^2 _snap_crop windows, one per '
                      'ROW (rows keep their own extents; the layout '
                      'does not force a common window -- within-row '
                      'panels share limits, right column drops y tick '
                      'labels)',
        'obstacle_treatment': OBSTACLE_META,
        'population': rows[0]['se']['header']['population'],
        'noise_table_consistency':
            {rw['member']: rw['se']['header']['consistency_check']
             for rw in rows},
        'domain_L': float(L_DOMAIN),
        'grid_N': int(rows[0]['valid'].shape[0])})
    print(f'[intuitive] wrote {name} (island tau {rows[0]["tau"]:.2f}, '
          f'prism tau {rows[1]["tau"]:.2f})')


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
    # RAW display (ruling 2026-08-18j): x sigma_loc; the quadrature
    # identity is scale-invariant under the per-pixel multiplication,
    # so the check above (on the stored standardized arrays) certifies
    # the raw panels too
    sl = np.asarray(mp['snap_sigma_loc'][k], float)
    g = g * sl
    n = n * sl
    t = t * sl
    vmax = float(np.nanpercentile(t[valid], 99.5))
    N = valid.shape[0]
    dx = L_DOMAIN / N
    coord = (np.arange(N) + 0.5) * dx
    r_raw = [np.asarray(mp['snap_r'][j], float)
             * np.asarray(mp['snap_sigma_loc'][j], float)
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
                '(coordinator order 2026-08-18, RAW units per '
                '2026-08-18j): what the frozen noise table contributes '
                'vs the kernel; proves the snapE/snapM sigma panels '
                'contain only the epistemic component',
        'raw_display_identity_L002': RAW_IDENTITY_L002,
        'display_population': DISPLAY_POP,
        'panel_provenance': {
            'sigma_epi': 'sigma_loc * snap_sigma_gp (sqrt(gp(z)'
                         '.variance), latent posterior, '
                         'pre-likelihood), RAW units',
            'sigma_n': 'sigma_loc * snap_sigma_n (frozen noise table '
                       'via ntab.noise_for_batch, trainer\'s own read, '
                       'L004), RAW units',
            'sigma_tot': 'sigma_loc * snap_sigma_tot = sigma_loc * '
                         'sqrt(v_GP + sigma_n^2), RAW units'},
        'quadrature_identity_check': {
            'max_rel_dev': quad_max,
            'budget': '1e-5 (float32 on-disk rounding)',
            'caveat_L008': 'all three arrays come from ONE probe pass '
                           '-- this certifies storage/wiring, not an '
                           'independent recomputation'},
        'shared_scale': '0-anchored CMAP_SIGMA (viridis), vmax = p99.5 '
                        'of RAW sigma_loc*sigma_tot over valid px of '
                        'this frame = %.4g' % vmax,
        'sigma_disc_structure': DISC_NOTE,
        'obstacle_treatment': OBSTACLE_META,
        'member': member, 'ckpt': se['header']['ckpt'],
        'tau_actual': float(tau_act[k]),
        't_actual_stored_frame': float(t_act[k]),
        'population': se['header']['population'],
        'units': RAW_UNITS,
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
            'units_note': STD_UNITS_NOTE,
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
    argv = [a for a in sys.argv[1:] if a != '--alt-only']
    alt_only = '--alt-only' in sys.argv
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
    # 2026-08-18i a-priori CNN/target set (raw units per 18j)
    fig_snapshots_y(sigerr, stage0, figs)
    # 2026-08-18k combined island+prism paper figure
    fig_island_prism_2x2(sigerr, stage0, figs)


if __name__ == '__main__':
    main()
