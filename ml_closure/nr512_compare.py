"""nr512_compare.py -- verdict on the pre-registered predictions P1/P2/P3
for the 512-grid / 128-mode-content arms
(docs/PREREG_2026-08-07_512grid_128mode_content.md, incl. amendment §7).
Read-only; writes one JSON.

PAIRING RULE (§7). Each 512 arm is compared with the 256 arm carrying the
SAME mask convention -- only then is the residual the Brinkman aliasing:
    A  (nothing masked)                <-> NR_ref_none
    B' (256 mask on BC+Brinkman AND J32) <-> NR_ref_none_jacdealias
    B  (mask on BC+Brinkman only) matches no 256 arm; reported, not a control.

P1  each 512 arm tracks ITS MATCHED 256 arm to within +-0.05 in corr at every
    truth-paired rung out to 3 T_shed. FALSIFIED if a 512 arm improves corr
    by > 0.05 at >= 3 CONSECUTIVE rungs.
P2  the 512 twin sigma lands inside the coarse rung scatter 0.633-0.769,
    fitted by the campaign's OWN nr_decorr_analysis.fit_slope (log-linear on
    E(t) over [2.5, t(E>0.1)], per rung, saturated rungs excluded -- never a
    rate read off a correlation by eye). FALSIFIED if sigma_512 < 0.63.
P3  the MASK CONVENTION dominates the alias-freedom: the spread between the
    two conventions (|A - B'| on 512, |none - jacdealias| on 256) exceeds
    each 512-vs-matched-256 gap. FALSIFIED the other way round.

METRIC SINGLE SOURCE (L009): every corr/rel is read from each run's own
progress.csv, metric_version asserted equal across all runs; nothing is
re-derived. POPULATION: m_rig, 58,433 px, on the 256 representation.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

SIGMA_COARSE_LO, SIGMA_COARSE_HI = 0.633, 0.769   # PAPER_NUMBERS.md scatter
SIGMA_INTRINSIC = 0.575
P1_TOL = 0.05
N_RUNG_3T = 12          # rungs to t-t0 = 3.24 at frame cadence 0.27


def read_progress(p):
    with open(p) as f:
        rows = list(csv.DictReader(f))
    assert rows, f'{p} empty'
    mv = {r.get('metric_version') for r in rows}
    return rows, (mv.pop() if len(mv) == 1 else 'MIXED')


def series(rows, key, n):
    return np.array([float(r[key]) for r in rows[:n]])


def longest_run_above(v, tol):
    best = cur = 0
    for x in v:
        cur = cur + 1 if x > tol else 0
        best = max(best, cur)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True)
    ap.add_argument('--a', default='NR512_A_unmasked')
    ap.add_argument('--c', default='NR_ref_none')
    ap.add_argument('--bp', default='NR512_Bp_mask256_all')
    ap.add_argument('--cp', default='NR_ref_none_jacdealias')
    ap.add_argument('--b', default='NR512_B_mask256')
    ap.add_argument('--twin', default='NR512_twin_unmasked')
    ap.add_argument('--out', default='NR512_VERDICT.json')
    args = ap.parse_args()
    m = Path(args.member)
    R = {'population': 'm_rig, 58433 px, 256 representation '
                       '(metrics.metric_row, from each run progress.csv)',
         'prereg': 'docs/PREREG_2026-08-07_512grid_128mode_content.md (+ §7)',
         'pairing': {'A': args.c, 'Bp': args.cp,
                     'B': 'NO matched 256 arm -- reported, not a control'}}

    tags = {'A': args.a, 'C': args.c, 'Bp': args.bp, 'Cp': args.cp,
            'B': args.b}
    runs, mvs, t0s, missing = {}, {}, {}, []
    for tag, d in tags.items():
        p = m / d / 'progress.csv'
        if not p.exists():
            missing.append(tag)
            continue
        runs[tag], mvs[tag] = read_progress(p)
        t0s[tag] = float(json.loads((m / d / 'meta.json').read_text())
                         ['t_start'])
    R['missing_runs'] = missing            # reported, never silently skipped
    assert len(set(mvs.values())) == 1, (
        f'metric_version differs across runs {mvs} -- not comparable (L009)')
    R['metric_version'] = list(mvs.values())[0]
    assert max(t0s.values()) - min(t0s.values()) < 1e-9, (
        f'arms start at different times {t0s}')
    R['t_start'] = t0s
    n = min([N_RUNG_3T] + [len(runs[t]) for t in runs])
    tt = series(runs['C'], 't', n) - t0s['C']
    for tag in runs:
        assert np.allclose(series(runs[tag], 't', n),
                           series(runs['C'], 't', n), atol=1e-8), \
            f'{tag} rung times differ from {args.c}'
    cor = {t: series(runs[t], 'corr', n) for t in runs}
    rel = {t: series(runs[t], 'rel', n) for t in runs}

    R['rungs'] = [dict([('t_minus_t0', round(float(tt[i]), 3))]
                       + [(f'corr_{t}', round(float(cor[t][i]), 4))
                          for t in runs]
                       + [(f'rel_{t}', round(float(rel[t][i]), 4))
                          for t in runs])
                  for i in range(n)]

    # ---- P1: each 512 arm against ITS matched 256 arm ------------------- #
    p1, held = {}, True
    for arm, ref in (('A', 'C'), ('Bp', 'Cp')):
        if arm not in cor or ref not in cor:
            p1[f'{arm}_vs_{ref}'] = 'run missing'
            held = False
            continue
        d = cor[arm] - cor[ref]
        nrun = longest_run_above(d, P1_TOL)
        p1[f'{arm}_vs_{ref}'] = {
            'matched_256_arm': tags[ref],
            'max_abs_gap': float(np.abs(d).max()),
            'median_abs_gap': float(np.median(np.abs(d))),
            'longest_consecutive_improvement_gt_0.05': int(nrun),
            'HELD': bool(nrun < 3)}
        held = held and nrun < 3
    p1['tolerance'] = P1_TOL
    p1['n_rungs'] = int(n)
    p1['HELD'] = bool(held)
    R['P1_arm_vs_truth'] = p1

    # ---- P3: mask convention vs alias-freedom -------------------------- #
    if 'Bp' in cor:
        conv512 = np.abs(cor['A'] - cor['Bp'])          # convention, 512
        conv256 = np.abs(cor['C'] - cor['Cp'])          # convention, 256
        gapA = np.abs(cor['A'] - cor['C'])              # aliasing, unmasked
        gapB = np.abs(cor['Bp'] - cor['Cp'])            # aliasing, masked
        R['P3_attribution'] = {
            'median_convention_spread_512_A_vs_Bp': float(np.median(conv512)),
            'median_convention_spread_256_none_vs_jacdealias':
                float(np.median(conv256)),
            'median_aliasing_gap_A_vs_none': float(np.median(gapA)),
            'median_aliasing_gap_Bp_vs_jacdealias': float(np.median(gapB)),
            'HELD': bool(np.median(conv512) > np.median(gapA)
                         and np.median(conv512) > np.median(gapB))}
    else:
        R['P3_attribution'] = 'B-prime missing -- reported, not skipped'

    # ---- B, the divergent hybrid (finding, not control) ---------------- #
    if 'B' in cor:
        R['B_hybrid_mask_bcbr_only'] = {
            'note': 'mask on BC+Brinkman, J32 unmasked -- matches no 256 '
                    'reference. Corner band 119.7->179.6 gets a Jacobian '
                    'source and no penalization sink at the body.',
            'rel_at_rungs': [round(float(x), 4) for x in rel['B']],
            'diverged': bool(np.nanmax(rel['B']) > 5.0)}

    # ---- P2: twin sigma, campaign estimator ---------------------------- #
    tw = m / args.twin / 'decorr.csv'
    if not tw.exists():
        R['P2_sigma'] = 'twin decorr.csv absent -- reported, not skipped'
    else:
        from nr_decorr_analysis import fit_slope        # L009/L011 reuse
        with open(tw) as f:
            rr = list(csv.DictReader(f))
        t = np.array([float(x['t']) for x in rr])
        tw0 = float(json.loads((m / args.twin / 'meta.json').read_text())
                    ['t_start'])
        fits = {}
        for k in rr[0]:
            if not k.startswith('E_'):
                continue
            E = np.array([float(x[k]) for x in rr])
            fit = fit_slope(t, E, tw0)
            fits[k] = (None if fit is None else
                       {'sigma': round(fit['slope'], 4),
                        'stderr': round(fit['stderr'], 4),
                        'r2': round(fit['r2'], 4),
                        'window': [round(w, 2) for w in fit['window']],
                        'npts': fit['npts']})
        kept = [v['sigma'] for v in fits.values() if v is not None]
        R['P2_sigma'] = {
            'per_rung': fits,
            'excluded_rungs': [k for k, v in fits.items() if v is None],
            'sigma_512_range': ([min(kept), max(kept)] if kept else None),
            'reference_coarse_scatter': [SIGMA_COARSE_LO, SIGMA_COARSE_HI],
            'reference_intrinsic': SIGMA_INTRINSIC,
            'estimator': 'nr_decorr_analysis.fit_slope (log-linear on E(t) '
                         'over [2.5, t(E>0.1)], saturated rungs excluded)',
            'HELD': bool(kept and min(kept) >= 0.63)}
    for k in ('P1_arm_vs_truth', 'P2_sigma', 'P3_attribution'):
        v = R[k]
        R.setdefault('verdict', {})[k] = (
            v.get('HELD') if isinstance(v, dict) else v)
    (m / args.out).write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1), flush=True)


if __name__ == '__main__':
    main()
