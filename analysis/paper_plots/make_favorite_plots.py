"""make_favorite_plots.py -- the `favorite_plots` folder Sanaa asked for.

ONE folder per delivered case, PNG ONLY, holding COPIES of the twelve
figures she named plus the instantaneous vorticity rows.  Nothing is
rendered here and nothing is recomputed: every file is a byte copy of a
figure that already shipped, so `favorite_plots` can never disagree with
the set it was drawn from.

NAMING follows HER curation, `C:\\Users\\mouza\\Downloads\\Fpc_cst`.  The
twelve named figures keep the filenames she wrote out.  The field rows are
renamed to her form

    fields_<N>Tshed_range<R>.png   ->   fields_(t0-T)=<N>Tshed.png

exactly as `Fpc_cst/posteriori/field_plots/fields_(t0-T)=20Tshed.png`
(md5 20f3a165..., the 4-panel `fDNS | LES | SMAG | LES-CNN` row) does.
The range therefore leaves the filename, so it is pinned HERE instead of
being left to the reader: the value taken is the one CONVENTIONS 3a's ~1%
saturation criterion picks for that member at that horizon, as measured
and recorded in docs/FINAL_ROLLOUT_PROVENANCE.md.  The chosen fraction is
printed for every copy.

HORIZONS ARE NOT RE-DERIVED.  `N` is read out of the shipped filename,
which `make_final_rollout` wrote from the arm's own frame record --
never recomputed from t_end/T_shed here.

The 2 T_shed row Sanaa also asked for is NOT produced: no arm stored a
2 T_shed panel, and CONVENTIONS 3b/8 rule the short-horizon panel at
3.0 T_shed.  That is a ruling conflict, not a missing file, so it is
reported and left for her rather than resolved here.
"""
import argparse
import os
import re
import shutil

# --- the twelve, and where in the shipped set each one lives -------------
# `by_station` profiles are taken from 05_COMBINED: the per-station layout
# with ALL arms drawn inside each station panel is the comparison figure,
# and it is the same numbers as the per-arm copies (fr_sets.profiles_by_
# station calls Case.profile identically).
WANTED = [
    ('05_COMBINED', 'profile_u_mean_total_by_station.png'),
    ('05_COMBINED', 'profile_u_rms_by_station.png'),
    ('05_COMBINED', 'profile_uu_by_station.png'),
    ('05_COMBINED', 'profile_uv_by_station.png'),
    ('05_COMBINED', 'profile_vv_by_station.png'),
    ('05_COMBINED', 'profile_u_mean_rot_by_station.png'),
    ('06_ABCD_battery', 'B5_scatter_time_averaged_fields_LES-CNN.png'),
    ('06_ABCD_battery', 'B7_energy_enstrophy_spectra.png'),
    ('06_ABCD_battery', 'C3_correlation_timeseries.png'),
    ('06_ABCD_battery', 'C3_correlation_timeseries_banded.png'),
    ('06_ABCD_battery', 'D2_generalisation_protocol_matrix.png'),
    ('06_ABCD_battery', 'A5_pi_predicted_vs_true_scatter.png'),
]

# member -> (long-horizon vlim, short-horizon vlim).  CONVENTIONS 3a: the
# limit at which ~1% of |omega*| saturates on the member's own fDNS over
# m_rig.  Measured values (fDNS, from the build records):
#   FPC-const        long  3.0 -> 0.82%   short 1.5 -> 1.27%   (3a, ruled)
#   FPCape-const     long 12.0 -> 1.06%   short 14.0 -> 1.04%
#   FPSub-sail_3900  long 12.0 -> 1.13%   short 13.0 -> 1.04%
#   FPC-telS-A       long  2.0 -> 1.03%   short  3.0 -> 1.03%  (provenance J3)
# 3a forbids assuming FPC's limit transfers, so each is its own entry.
#
# FPC-telS-A IS THE ONE EXCEPTION, and it is a RULING, not a measurement:
# Sanaa fixed both of its horizons at 1.5 on 2026-08-10.  That is tighter
# than the ~1% pick, so it saturates 1.157% (26 T_s) and 1.438% (3 T_s) of
# the member's own stored fDNS over m_rig -- still within half a point of
# the criterion, and it puts the telegraph member on FPC-const's ruled
# short-horizon scale so the two are directly comparable.  The other three
# members keep their measured ranges; 1.5 is NOT propagated to them.
VLIM = {
    'FPC': ('3', '1.5'),
    'FPCape': ('12', '14'),
    'FPSub': ('13', '13'),          # placeholder, overridden below
    'FPC-telS-A': ('1.5', '1.5'),   # Sanaa 2026-08-10, both horizons
}
VLIM['FPSub'] = ('12', '13')

CASES = [
    # (folder name under --root, delivery root key)
    ('FPC', 'const'),
    ('FPCape', 'const'),
    ('FPSub', 'const'),
    ('FPC-telS-A', 'ood'),
]

ROOTS = {
    'const': r'C:\Users\mouza\Downloads\Final_rollout_constant_results',
    'ood': r'C:\Users\mouza\Downloads'
           r'\Final_rollout_constant_results_OOD_cases',
}

FIELD_RE = re.compile(r'^fields_(\d+)Tshed_range([0-9.]+)\.png$')


def field_rows(case_dir, vlim_long, vlim_short):
    """The two field rows to copy, with her name.

    Returns [(src_basename, dst_basename, N, range)].  The long horizon N
    is READ from the shipped filenames, not recomputed.
    """
    d = os.path.join(case_dir, '05_COMBINED')
    seen = {}
    for f in os.listdir(d):
        m = FIELD_RE.match(f)
        if m:
            seen.setdefault(int(m.group(1)), set()).add(m.group(2))
    out, miss = [], []
    if not seen:
        return out, ['no fields_*Tshed_range*.png in 05_COMBINED']
    n_long = max(seen)                      # 20 / 11 / 8 / 26
    for n, vl in ((n_long, vlim_long), (3, vlim_short)):
        if n not in seen:
            miss.append('no %d T_shed row' % n)
            continue
        if vl not in seen[n]:
            miss.append('%d T_shed row has no range%s (have %s)'
                        % (n, vl, sorted(seen[n])))
            continue
        out.append(('fields_%dTshed_range%s.png' % (n, vl),
                    'fields_(t0-T)=%dTshed.png' % n, n, vl))
    return out, miss


def build(case, root, clean=True):
    case_dir = os.path.join(root, case)
    dst = os.path.join(case_dir, 'favorite_plots')
    os.makedirs(dst, exist_ok=True)
    if clean:
        for f in os.listdir(dst):
            os.remove(os.path.join(dst, f))

    copied, missing = [], []
    for sub, name in WANTED:
        src = os.path.join(case_dir, sub, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst, name))
            copied.append(name)
        else:
            missing.append('%s/%s' % (sub, name))

    # CONVENTIONS 3a forbids inheriting another member's vorticity limit, so
    # a new case must have its own MEASURED pair rather than a guessed one.
    # Failing loudly here is the point: it says what to measure.
    if case not in VLIM:
        raise KeyError(
            '%s has no measured vorticity range. CONVENTIONS 3a: measure the '
            "~1%% saturating |omega*| on this member's own stored fDNS over "
            'm_rig at both horizons and add it to VLIM -- do not inherit '
            "another member's limit." % case)
    vl_long, vl_short = VLIM[case]
    rows, row_miss = field_rows(case_dir, vl_long, vl_short)
    for srcname, dstname, n, vl in rows:
        shutil.copy2(os.path.join(case_dir, '05_COMBINED', srcname),
                     os.path.join(dst, dstname))
        copied.append('%s   [<- %s, |omega*| <= %s]' % (dstname, srcname, vl))
    missing += row_miss

    bad = [f for f in os.listdir(dst) if not f.lower().endswith('.png')]
    assert not bad, '%s: non-PNG in favorite_plots: %s' % (case, bad)
    return dst, copied, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', nargs='*', default=[c for c, _ in CASES])
    ap.add_argument('--no-clean', action='store_true')
    a = ap.parse_args()
    roots = dict(CASES)
    for c in a.case:
        dst, copied, missing = build(c, ROOTS[roots[c]], not a.no_clean)
        print('\n[%s] -> %s   (%d png)' % (c, dst, len(copied)))
        for f in copied:
            print('    + %s' % f)
        for f in missing:
            print('    MISSING  %s' % f)


if __name__ == '__main__':
    main()


# ==========================================================================
# THE Fpc_cst LAYOUT (Sanaa, ruled 2026-08-10 -- supersedes the flat one)
#
# `favorite_plots/` now carries HER structure and HER filenames, decoded by
# hashing every file in C:\Users\mouza\Downloads\Fpc_cst back to the figure
# it was copied from.  Her two spellings `A_posterioi_` (no r) and
# `A_posterioir_` (extra i) are REPRODUCED VERBATIM: they are the names she
# chose, and silently correcting them would make her folder and ours differ.
#
# The two field rows keep the `fields_(t0-T)=<N>Tshed.png` form, N read from
# the shipped filename.  The RANGE is not stable in her own curation -- the
# flat folder used 3 T_s at 1.5 and 20 T_s at 3, this layout used 3 and 2 --
# so it is not inferable, and the CONVENTIONS 3a ~1% pick per member is used
# instead and recorded per copy.
#
# ADAPTATION RULE, applied uniformly: a case that lacks a source figure gets
# NO placeholder and NO substitute from another member; the slot is simply
# absent and is reported in `missing`.  Nothing is ever fabricated.
FPC_CST = [
    # (subdir, destination name, source set, source figure)
    ('priori', 'A_priori_Pipred_vsPi.png',
     '06_ABCD_battery', 'A5_pi_predicted_vs_true_scatter.png'),
    ('posteriori', 'A_posterioi_scatter_plot_correlation.png',
     '06_ABCD_battery', 'B5_scatter_time_averaged_fields_LES-CNN.png'),
    ('posteriori', 'A_posterioir_corr(omega_truth,omega_pred).png',
     '06_ABCD_battery', 'C3_correlation_timeseries.png'),
    ('posteriori/mean_stats',
     'A_posteriori_mean_streamwise_velocity_profiles.png',
     '06_ABCD_battery', 'B2_mean_streamwise_velocity_all_stations.png'),
    ('posteriori/mean_stats', 'A_posteriori_rms_velocity_profiles.png',
     '06_ABCD_battery', 'B3_rms_velocity_profiles.png'),
    ('posteriori/mean_stats', 'A_posteriori_mean_stress_pred.png',
     '06_ABCD_battery', 'B4_reynolds_stress_profiles.png'),
    ('posteriori/mean_stats', 'A_posteriori_spectra.png',
     '06_ABCD_battery', 'B7_energy_enstrophy_spectra.png'),
    ('posteriori/mean_stats', 'colrms_omega.png',
     '05_COMBINED', 'colrms_omega.png'),
    ('posteriori/mean_stats', 'spectra_EZ.png',
     '05_COMBINED', 'spectra_EZ.png'),
    ('posteriori/mean_stats', 'error_spectra_3Tshed.png',
     '05_COMBINED', 'error_spectra_3Tshed.png'),
]

# Which slots are SECOND-ORDER statistics.  They are the ones the two
# stored-fDNS records disagree on by up to 39%, so they are flagged in the
# record rather than shipped silently alongside the first-order panels.
SECOND_ORDER = {'A_posteriori_rms_velocity_profiles.png',
                'A_posteriori_mean_stress_pred.png'}


def build_fpc_cst(case, root, clean=True, vlim=None):
    """`favorite_plots/` in the Fpc_cst layout for ONE case.

    `vlim` is the (long, short) range pair for a case NOT in the VLIM
    table: the delivery passes the CONVENTIONS 3a ~1% pick that
    fr_core.configure measured on the member's own stored fDNS (see
    `_vlim_3a_measure`), so a new member -- the OOD counterparts now
    integrating -- ships its favourites with no hand measurement here.
    A ruled VLIM entry always wins over the passed pair.
    """
    case_dir = os.path.join(root, case)
    dst = os.path.join(case_dir, 'favorite_plots')
    if clean and os.path.isdir(dst):
        shutil.rmtree(dst)
    copied, missing, second = [], [], []
    for sub, name, src_set, src_name in FPC_CST:
        src = os.path.join(case_dir, src_set, src_name)
        if not os.path.exists(src):
            missing.append('%s/%s  (for %s/%s)' % (src_set, src_name,
                                                   sub, name))
            continue
        d = os.path.join(dst, sub)
        os.makedirs(d, exist_ok=True)
        shutil.copy2(src, os.path.join(d, name))
        copied.append('%s/%s   [<- %s/%s]' % (sub, name, src_set, src_name))
        if name in SECOND_ORDER:
            second.append('%s/%s' % (sub, name))
    # the two field rows, into posteriori/field_plots
    pair = VLIM.get(case, vlim)
    if pair is not None:
        vl_long, vl_short = pair
        rows, row_miss = field_rows(case_dir, vl_long, vl_short)
        for srcname, dstname, n, vl in rows:
            d = os.path.join(dst, 'posteriori', 'field_plots')
            os.makedirs(d, exist_ok=True)
            shutil.copy2(os.path.join(case_dir, '05_COMBINED', srcname),
                         os.path.join(d, dstname))
            copied.append('posteriori/field_plots/%s   [<- %s, |omega*| <= %s]'
                          % (dstname, srcname, vl))
        missing += row_miss
    else:
        missing.append('no measured vorticity range for %s (CONVENTIONS 3a: '
                       'measure it, never inherit)' % case)
    bad = [f for _, _, fs in os.walk(dst) for f in fs
           if not f.lower().endswith('.png')]
    assert not bad, '%s: non-PNG in favorite_plots: %s' % (case, bad)
    return dst, copied, missing, second
