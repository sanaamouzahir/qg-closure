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

    OBSTACLE TREATMENT -- the template's ACTUAL mechanism (Sanaa
    2026-08-18f order; found in fr_core.display + the contour call of
    aposteriori_vorticity):
      (1) outline = ax.contour(chi_obs, levels=[0.5], colors='k',
          linewidths=1.3) from the MEMBER'S OWN coarse chi map, never
          from the smoothed sdf (the sdf=0 level rounds the prism's
          corners; chi draws the true sharp body).  The body pixel-set
          chi>0.5 is asserted equal to the probe's sdf<0 (L008).
      (2) blanking is PRE-INTERPOLATION zero-fill, never NaN (NaN
          spreads through the gaussian resampler -- the halo mechanism
          fr_core.display documents).  Zero is invisible on CMAP_FIELD
          because the 257-LUT centre is exact white -> the r panel
          clones display() verbatim.
      (3) on the magma sigma panel zero is NOT neutral (it renders
          black and bleeds a dark ring); the same mechanism demands a
          CONTRAST-FREE fill instead: unscored px take their nearest
          scored value (_nn_fill), and the body is then overpainted
          white inside the chi=0.5 level (contourf) so it reads exactly
          like the template's blank body under the same black outline.

    Colour: r signed -> pp_style.CMAP_FIELD (bwr 257) 0-centred; sigma
    positive -> pp_style.CMAP_MAG ('magma', protocol 3.2), 0-anchored.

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
            # r: fr_core.display clone -- zero-fill, never NaN
            r_f = [np.where(valid, np.nan_to_num(
                       np.asarray(mp['snap_r'][k], float)), 0.0)
                   for k in range(len(t_act))]
            # sigma: contrast-free nearest-scored fill (see docstring)
            s_f = [_nn_fill(np.where(valid, np.nan_to_num(
                       np.asarray(mp['snap_sigma_tot'][k], float)), 0.0),
                       valid)
                   for k in range(len(t_act))]
            # ONE crop per member: the template's own box, union over the
            # two frames' r^2 (the residual is the figure's field)
            win, box_rec = _vort_box(
                [(f'tau{k}', r_f[k]) for k in range(len(r_f))], valid,
                coord)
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
                panels = [
                    (axs[0], r_f[k], r'$r_{\rm SVGP}$', S.CMAP_FIELD,
                     -rmax, rmax, False),
                    (axs[1], s_f[k], r'$\sigma_{\rm SVGP}$', S.CMAP_MAG,
                     0.0, smax, True),
                ]
                for ax, fld, name, cm, lo, hi, paint_body in panels:
                    im = ax.imshow(fld, origin='lower', cmap=cm, vmin=lo,
                                   vmax=hi, interpolation='gaussian',
                                   aspect='equal', extent=extent,
                                   zorder=1)
                    if paint_body:
                        # template-equivalent blank body on a colormap
                        # with no neutral: white inside the chi=0.5 level
                        ax.contourf(coord, coord, chi,
                                    levels=[0.5, float(chi.max()) + 1.0],
                                    colors='white', zorder=2)
                    ax.contour(coord, coord, chi, levels=[0.5],
                               colors='k', linewidths=1.3, zorder=3)
                    ax.set_title('%s        $t/T_{\\mathrm{shed}} = %s$'
                                 % (name, _tlab(k)), fontsize=11.5)
                    ax.set_xlim(win[0], win[1])
                    ax.set_ylim(win[2], win[3])
                    ax.grid(False)
                    fig.colorbar(im, ax=ax, fraction=0.020, pad=0.012)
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
                            '(IND+OOD set, shared per-fit scales; '
                            'supersedes the 18e per-member scales)',
                    'fit': fit, 'label': lab,
                    'template': 'pp_paper_result_figs.'
                                'aposteriori_vorticity cloned: pw=3.35 '
                                '+ crop-aspect sizing, constrained pads '
                                '0.01/0.01/0.02, gaussian interpolation, '
                                'title \'%s  t/T_shed = N\' @11.5, sup '
                                'x/y @12.0, colorbar fraction=0.020 '
                                'pad=0.012, dpi 220, 99-percent '
                                '_vort_box crop on r^2',
                    'obstacle_treatment': {
                        'outline': 'ax.contour(member chi_obs, '
                                   'levels=[0.5], k, lw=1.3) -- the '
                                   'template\'s own source (fr_core '
                                   'CHI), NOT the smoothed sdf=0 level',
                        'r_panel': 'fr_core.display clone: unscored px '
                                   'ZEROED pre-interpolation (zero = '
                                   'exact-white LUT centre, invisible)',
                        'sigma_panel': 'contrast-free nearest-scored '
                                       'fill (scipy EDT) pre-'
                                       'interpolation + white contourf '
                                       'body inside chi=0.5 -- the '
                                       'template mechanism (no contrast '
                                       'step under the gaussian '
                                       'resampler) transplanted to a '
                                       'colormap with no neutral '
                                       'centre; judgment call recorded',
                        'chi_source': CHI_NPZ,
                        'chi_vs_probe_sdf': 'chi_obs>0.5 pixel-set == '
                                            'probe sdf<0 asserted '
                                            '(L008)'},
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
            r_f = [np.where(valid, np.nan_to_num(
                       np.asarray(mp['snap_r'][k], float)), 0.0)
                   for k in range(len(t_act))]
            g_f = [_nn_fill(np.where(valid, np.nan_to_num(
                       np.asarray(mp['snap_sigma_gp'][k], float)), 0.0),
                       valid)
                   for k in range(len(t_act))]
            win, box_rec = _vort_box(
                [(f'tau{k}', r_f[k]) for k in range(len(r_f))], valid,
                coord)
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
                    panels = [
                        (axs[0], r_f[k], r'$r_{\rm SVGP}$', S.CMAP_FIELD,
                         r_lo_hi[0], r_lo_hi[1], False),
                        (axs[1], g_f[k], r'$\sigma_{\rm SVGP}$',
                         S.CMAP_MAG, gmin, gmax, True),
                    ]
                    for ax, fld, name, cm, lo2, hi2, paint_body in panels:
                        im = ax.imshow(fld, origin='lower', cmap=cm,
                                       vmin=lo2, vmax=hi2,
                                       interpolation='gaussian',
                                       aspect='equal', extent=extent,
                                       zorder=1)
                        if paint_body:
                            ax.contourf(coord, coord, chi,
                                        levels=[0.5,
                                                float(chi.max()) + 1.0],
                                        colors='white', zorder=2)
                        ax.contour(coord, coord, chi, levels=[0.5],
                                   colors='k', linewidths=1.3, zorder=3)
                        ax.set_title(
                            '%s        $t/T_{\\mathrm{shed}} = %s$'
                            % (name, _tlab(k)), fontsize=11.5)
                        ax.set_xlim(win[0], win[1])
                        ax.set_ylim(win[2], win[3])
                        ax.grid(False)
                        fig.colorbar(im, ax=ax, fraction=0.020, pad=0.012)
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
                        'sigma_scale': 'CMAP_MAG (magma), TIGHT range '
                                       '[pooled p0.5, pooled p99.5] '
                                       'over all four frames of the %s '
                                       '= [%.4g, %.4g] (NOT 0-anchored)'
                                       % (fit, gmin, gmax),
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
                        'obstacle_treatment': 'identical to the '
                                              'regiongp_snap_* set '
                                              '(chi outline, zero-fill '
                                              'r, nearest-scored fill '
                                              '+ white body on the '
                                              'sigma panel)',
                        'crop': box_rec,
                        'domain_L': float(L_DOMAIN), 'grid_N': int(N)})
                    written.append(name)
                    print(f'[intuitive] wrote {name}')
    return written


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


if __name__ == '__main__':
    main()
