"""nr512_compare.py -- verdict on the pre-registered predictions P1/P2/P3
for the 512-grid / 128-mode-content arms (docs/PREREG_2026-08-07_512grid_
128mode_content.md). Read-only; writes one JSON.

P1  arms A and B track the 256 primary reference NR_ref_none_jacdealias to
    within +-0.05 in corr at every truth-paired rung out to 3 T_shed.
    FALSIFIED if either improves corr by > 0.05 at >= 3 CONSECUTIVE rungs.
P2  the 512 twin sigma lands inside the coarse rung scatter 0.633-0.769,
    fitted by the campaign's OWN nr_decorr_analysis.fit_slope (log-linear on
    E(t) over [2.5, t(E>0.1)], per rung, saturated rungs excluded -- never
    a rate read off a correlation by eye). FALSIFIED if sigma_512 < 0.63.
P3  any difference is carried by A-B (the 13.4% L007 repeal), not by the
    3.6% of real alias-freedom: |corr_A - corr_B| > |corr_B - corr_C| at the
    majority of rungs. FALSIFIED the other way round.

METRIC SINGLE SOURCE (L009): every corr/rel here is read from each run's own
progress.csv `corr`/`rel` column, metric_version asserted equal across runs.
Nothing is re-derived. POPULATION: m_rig, 58,433 px, on the 256
representation -- stated in every row of the output.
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

SIGMA_COARSE_LO, SIGMA_COARSE_HI = 0.633, 0.769   # PAPER_NUMBERS.md rung scatter
SIGMA_INTRINSIC = 0.575
P1_TOL = 0.05
N_RUNG_3T = 12          # rungs to t-t0 = 3.24 at frame cadence 0.27


def read_progress(p):
    with open(p) as f:
        rows = list(csv.DictReader(f))
    assert rows, f'{p} empty'
    mv = {r.get('metric_version') for r in rows}
    return rows, mv.pop() if len(mv) == 1 else 'MIXED'


def series(rows, key, n):
    return np.array([float(r[key]) for r in rows[:n]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True)
    ap.add_argument('--a', default='NR512_A_unmasked')
    ap.add_argument('--b', default='NR512_B_mask256')
    ap.add_argument('--c', default='NR_ref_none_jacdealias')
    ap.add_argument('--twin', default='NR512_twin_unmasked')
    ap.add_argument('--out', default='NR512_VERDICT.json')
    args = ap.parse_args()
    m = Path(args.member)
    R = {'population': 'm_rig, 58433 px, 256 representation '
                       '(metrics.metric_row, from each run progress.csv)',
         'prereg': 'docs/PREREG_2026-08-07_512grid_128mode_content.md'}

    runs, mvs = {}, {}
    for tag, d in (('A', args.a), ('B', args.b), ('C', args.c)):
        rows, mv = read_progress(m / d / 'progress.csv')
        runs[tag], mvs[tag] = rows, mv
    assert len(set(mvs.values())) == 1, (
        f'metric_version differs across runs {mvs} -- curves are not '
        'comparable (L009); refusing a verdict')
    R['metric_version'] = mvs['A']
    n = min(N_RUNG_3T, *(len(runs[t]) for t in runs))
    t0 = float(runs['C'][0]['t']) - 0.27
    tt = series(runs['C'], 't', n) - t0
    cor = {t: series(runs[t], 'corr', n) for t in runs}
    rel = {t: series(runs[t], 'rel', n) for t in runs}

    dAC, dBC, dAB = cor['A'] - cor['C'], cor['B'] - cor['C'], cor['A'] - cor['B']
    R['rungs'] = [{'t_minus_t0': round(float(x), 3),
                   'corr_A': round(float(cor['A'][i]), 4),
                   'corr_B': round(float(cor['B'][i]), 4),
                   'corr_C': round(float(cor['C'][i]), 4),
                   'rel_A': round(float(rel['A'][i]), 4),
                   'rel_B': round(float(rel['B'][i]), 4),
                   'rel_C': round(float(rel['C'][i]), 4),
                   'A_minus_C': round(float(dAC[i]), 4),
                   'B_minus_C': round(float(dBC[i]), 4),
                   'A_minus_B': round(float(dAB[i]), 4)}
                  for i, x in enumerate(tt)]

    def longest_run_above(v, tol):
        best = cur = 0
        for x in v:
            cur = cur + 1 if x > tol else 0
            best = max(best, cur)
        return best

    p1 = {'max_abs_A_minus_C': float(np.abs(dAC).max()),
          'max_abs_B_minus_C': float(np.abs(dBC).max()),
          'longest_consecutive_A_improve_gt_0.05':
              longest_run_above(dAC, P1_TOL),
          'longest_consecutive_B_improve_gt_0.05':
              longest_run_above(dBC, P1_TOL),
          'tolerance': P1_TOL, 'n_rungs': int(n)}
    p1['HELD'] = bool(p1['longest_consecutive_A_improve_gt_0.05'] < 3
                      and p1['longest_consecutive_B_improve_gt_0.05'] < 3)
    R['P1_arm_vs_truth'] = p1

    p3 = {'median_abs_A_minus_B': float(np.median(np.abs(dAB))),
          'median_abs_B_minus_C': float(np.median(np.abs(dBC))),
          'n_rungs_where_AB_exceeds_BC':
              int((np.abs(dAB) > np.abs(dBC)).sum()), 'n_rungs': int(n)}
    p3['HELD'] = bool(p3['n_rungs_where_AB_exceeds_BC'] > n / 2)
    R['P3_attribution'] = p3

    # ---- P2: twin sigma, fitted by the campaign's own estimator --------- #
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
    (m / args.out).write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1), flush=True)


if __name__ == '__main__':
    main()
