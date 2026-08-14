"""pp_paper_result_figs.py -- the result figures placed in paper/sgs_ieee.

Sanaa, 2026-08-12: the manuscript needs its results figures IN it, not
only in the delivery trees.  This module assembles them, and it assembles
them BY REUSE: every panel here is a figure the delivery pipeline already
produced and Sanaa has already reviewed.  Nothing is re-derived from
fields, no metric is recomputed, and no number is redrawn (L004/L009) --
if a panel is wrong here it is wrong in the delivery too, which is the
property we want.

WHAT IS ASSEMBLED, AND WHY EACH ONE

1. `apriori_corr_trio.png` -- three a-priori Pi-hat vs Pi scatters side by
   side, one per case, the case named UNDER its panel (Sanaa: the case name
   goes under the panel, not in a legend box).  Sources are the A5 renders
   in `abcd_stage/render_ap/<member>/`.

   THE THREE CASES, and the reason for them.  The figure has to make the
   GENERALIZATION point, so it is one in-distribution member against the two
   members that shift the axis the geometry channel is supposed to carry:

     FPC-const           IN-DISTRIBUTION.  The circular island the closure
                         was trained on -- the ceiling the OOD panels are
                         read against.
     FPSq-chirp          GEOMETRY OOD, hardest kind: a SHARP-CORNERED body,
                         a corner type absent from every training member,
                         and simultaneously a modulation OOD (the swept
                         inlet).  Two shifts at once.
     FPCape-const_short  GEOMETRY OOD, smooth kind: a shortened and
                         thickened cape -- an unseen SHAPE of a seen family,
                         which separates "new shape" from "new corner type".

   The Reynolds-OOD submarine (FPSub-sail_6000) is deliberately NOT here: it
   is the same body as a training member with the viscosity changed, so it
   argues the Reynolds axis rather than the geometry axis, and it carries
   the a-posteriori correlation figure instead.

   WHAT IS CROPPED, exactly, and nothing else: the shared English title
   band 'A priori model evaluation' at the top of each source panel, which
   would otherwise repeat three times across one figure.  The crop height
   is MEASURED per panel (the first image row that contains axis ink), not
   guessed, and the fraction removed is recorded.  No axis, no data, no
   annotation and no number is touched.

2. The a-posteriori figures are SEPARATE, one file each, and they are pure
   copies of the delivered favourites.  They are not composited: the three
   are a 3x3 profile grid, a two-panel time trace and a single time series,
   so one shared row would take the 3x3 grid below legibility in an IEEE
   column.  Separate figures also let each sit next to the claim it
   supports.
"""
import io
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402
import matplotlib.image as mpimg                               # noqa: E402
import numpy as np                                             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FIGS = os.path.abspath(os.path.join(HERE, '..', '..', 'paper', 'sgs_ieee',
                                    'figs'))
AP = os.path.join(HERE, 'abcd_stage', 'render_ap')
IND = r'C:\Users\mouza\Downloads\Final_rollout_constant_results'
OOD = r'C:\Users\mouza\Downloads\Final_rollout_constant_results_OOD_cases'
CDCL = os.path.join(OOD, 'CdCl_traces')

# (member, the sub-label drawn UNDER its panel)
APRIORI_TRIO = [
    ('FPC-const',          'Circular island, constant forcing (IND)'),
    ('FPSq-chirp',         'Square body, chirp forcing (OOD)'),
    ('FPCape-const_short', 'Altered aspect ratio cape (OOD)'),
]


def _title_band(img):
    """Rows of the shared title band at the top of an A5 panel.

    MEASURED, not assumed.  The axes' TOP SPINE is the first image row
    carrying a CONTIGUOUS dark run across more than half the width.  The
    contiguity is what makes the test safe: a row of title text can easily
    put dark pixels in more than half the COLUMNS (it did -- a fraction
    test alone cut the title in half), but it cannot produce an unbroken
    dark run of that length, because it is glyphs with gaps between them.
    Everything above the spine is title; everything at and below it is the
    axes and its contents, so this can only ever remove title.
    """
    g = img[..., :3].mean(axis=2) if img.ndim == 3 else img
    dark = g < 0.6
    need = 0.5 * dark.shape[1]
    for i, row in enumerate(dark):
        run = best = 0
        for v in row:
            run = run + 1 if v else 0
            if run > best:
                best = run
        if best > need:
            return i
    return 0                              # no spine found: crop nothing


def apriori_trio(out_name='apriori_corr_trio.png'):
    rec = {'figure': out_name, 'panels': [], 'assembled_by_reuse': True,
           'source_tree': AP}
    fig, axs = plt.subplots(1, len(APRIORI_TRIO),
                            figsize=(4.05 * len(APRIORI_TRIO), 4.45))
    for ax, (member, sub) in zip(np.atleast_1d(axs), APRIORI_TRIO):
        src = os.path.join(AP, member, 'A5_pi_predicted_vs_true_scatter.png')
        if not os.path.exists(src):
            raise FileNotFoundError(src)
        img = mpimg.imread(src)
        cut = _title_band(img)
        ax.imshow(img[cut:], interpolation='none')
        ax.set_axis_off()
        # THE CASE NAME GOES UNDER THE PANEL (Sanaa 2026-08-12), drawn as
        # text rather than as an xlabel: `set_axis_off` hides the label
        # artist, so an xlabel here renders as nothing at all.
        ax.text(0.5, -0.035, sub, transform=ax.transAxes, ha='center',
                va='top', fontsize=11.0)
        rec['panels'].append(dict(
            member=member, sublabel=sub, source=os.path.relpath(src, HERE),
            rows_cropped=cut, rows_total=int(img.shape[0]),
            fraction_cropped=round(cut / float(img.shape[0]), 4),
            cropped='the shared English title band only'))
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    p = os.path.join(FIGS, out_name)
    fig.savefig(p, dpi=220, facecolor='white')
    plt.close(fig)
    rec['written'] = p
    return rec


# (destination in figs/, source path)  -- pure copies, byte-identical
APOSTERIORI = [
    ('res_square_stresses.png',
     os.path.join(OOD, 'FPSq-chirp', 'favorite_plots', 'posteriori',
                  'mean_stats', 'A_posteriori_mean_stress_pred.png')),
    ('res_cape_cdcl.png',
     os.path.join(CDCL, 'F1_CdCl_FPCape-const_short.png')),
    ('res_sub6000_correlation.png',
     os.path.join(OOD, 'FPSub-sail_6000', 'favorite_plots', 'posteriori',
                  'A_posterioir_corr(omega_truth,omega_pred).png')),
    # SANAA 2026-08-13 (naming sweep).  The ood* files in figs/ were hand-
    # dropped in commit cbece74 with no producer, from renders made BEFORE
    # the arm relabel, so they still say 'LES' / 'SMAG'.  They are the same
    # figures as the delivery-tree renders below -- identity established by
    # exact width match plus a normalised-crop correlation of 0.90-0.97
    # against the correct member and <= 0.53 against every other member.
    # Giving them a producer entry here is what makes the refresh
    # repeatable (L009: one artifact, one producer).
    # ood A = FPC-telS-A (OOD modulation), ood B = FPCape-const_short (OOD
    # geometry).
    ('oodA_profiles.png',
     os.path.join(OOD, 'FPC-telS-A', 'favorite_plots', 'posteriori',
                  'mean_stats',
                  'A_posteriori_mean_streamwise_velocity_profiles.png')),
    ('oodA_corr.png',
     os.path.join(OOD, 'FPC-telS-A', 'favorite_plots', 'posteriori',
                  'A_posterioir_corr(omega_truth,omega_pred).png')),
    ('oodA_spectra.png',
     os.path.join(OOD, 'FPC-telS-A', 'favorite_plots', 'posteriori',
                  'mean_stats', 'A_posteriori_spectra.png')),
    ('oodB_profiles.png',
     os.path.join(OOD, 'FPCape-const_short', 'favorite_plots', 'posteriori',
                  'mean_stats',
                  'A_posteriori_mean_streamwise_velocity_profiles.png')),
    ('oodB_corr.png',
     os.path.join(OOD, 'FPCape-const_short', 'favorite_plots', 'posteriori',
                  'A_posterioir_corr(omega_truth,omega_pred).png')),
    ('oodB_spectra.png',
     os.path.join(OOD, 'FPCape-const_short', 'favorite_plots', 'posteriori',
                  'mean_stats', 'A_posteriori_spectra.png')),
    ('oodB_cdcl.png',
     os.path.join(CDCL, 'F1_CdCl_FPCape-const_short.png')),
]


def aposteriori_copies():
    import shutil
    out = []
    for name, src in APOSTERIORI:
        if not os.path.exists(src):
            out.append(dict(figure=name, source=src, copied=False,
                            why='source absent'))
            continue
        shutil.copy2(src, os.path.join(FIGS, name))
        out.append(dict(figure=name, source=src, copied=True,
                        note='byte copy of the delivered figure'))
    return out


def main():
    os.makedirs(FIGS, exist_ok=True)
    rec = {'apriori_trio': apriori_trio(),
           'aposteriori': aposteriori_copies()}
    with io.open(os.path.join(HERE, 'rec_paper_result_figs.json'), 'w',
                 encoding='utf-8') as fh:
        fh.write(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec, indent=1, default=float))


if __name__ == '__main__':
    main()
