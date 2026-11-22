"""assemble_oned.py -- oneD_arms.csv from the fetched ORCD outputs (record files only).
Rows: one per (arm, cell, net price): S_eq, S_acc (score.py) and P_acc, passes saved per fired step (evaluate.py pacc; cells without a
replay are marked). Arm 0 (current net, job 1907271 records) keeps its rows from the existing csv.
  python assemble_oned.py --main <fetched main dir> --out <oneD dir>"""
import os, csv, json, math, argparse

ARMS = {'A1d': 'reference: v3 recipe retrained on lock records; production gate (q > 0.2 from k = 0)',
        'B': 'A1d + loss L_rho (log of the corrected-pass error factor)',
        'C': 'A1d + pass re-weighting (k >= 3 = half of the weight)',
        'E': 'A1d net; gate 0.4 <= q <= 0.8 from k = 1',
        'K1': 'A1d net; gate q > 0.2 from k = 1 (no net on pass 0)'}
COLS = ['arm', 'change_vs_reference', 'round', 'seed', 'series', 'case_code', 'role', 'net_price', 'S_eq', 'n_targets_eq', 'worst_eq', 'S_acc',
        'n_targets_acc', 'worst_acc', 'P_acc', 'P_acc_rungs', 'dC_over_cp', 'passes_saved_per_fired_step_median', 'steps_net_fired', 'source']


def rcsv(p): return list(csv.DictReader(open(p))) if os.path.isfile(p) else []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--main', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    old = [r for r in rcsv(os.path.join(a.out, 'oneD_arms.csv')) if r['arm'] == '0_current_net']
    cur = {}
    for r in rcsv(os.path.join(a.main, 'cur', 'pacc_by_run.csv')): cur.setdefault(r['case_code'], []).append(r)
    rows = []
    def pacc_fields(P, price):
        P = [p for p in P if p.get('ok') == 'True']
        v = [float(p[f'P_acc_{price}']) for p in P if p[f'P_acc_{price}'] not in ('', 'nan')]
        dc = [float(p['dC_over_cp_meas']) for p in P if p['dC_over_cp_meas'] not in ('', 'nan')]
        ps = [float(p['passes_saved_per_fired_step_median']) for p in P if p['passes_saved_per_fired_step_median'] not in ('', 'nan')]
        return dict(P_acc=(min(v) if v else 'no replay'), P_acc_rungs=';'.join(f"N{p['N']}:{float(p[f'P_acc_{price}']):.3f}" for p in P if p[f'P_acc_{price}'] not in ('', 'nan')),
                    dC_over_cp=(';'.join(f'{x:.3f}' for x in dc) if price == 'meas' else ''), passes_saved_per_fired_step_median=(';'.join(f'{x:g}' for x in ps) if ps else 'net never fired'),
                    steps_net_fired=';'.join(p['steps_net_fired'] for p in P))
    for r in old:
        r = dict(r); r.update(pacc_fields(cur.get(r['case_code'], []), r['net_price'])); r['source'] += '; P_acc: ORCD replay (arm cur)'; rows.append(r)
    for d in sorted(os.listdir(a.main)):
        sc = os.path.join(a.main, d, 'scores', 'scores_by_cell.csv')
        if not os.path.isfile(sc): continue
        base = d.split('_s')[0]; seed = d.split('_s')[1] if '_s' in d else '0'
        P = {}
        for p in rcsv(os.path.join(a.main, d, 'pacc_by_run.csv')): P.setdefault(p['case_code'], []).append(p)
        for s in rcsv(sc):
            row = dict(arm=d, change_vs_reference=ARMS.get(base, '?'), round=('2' if '_s' in d else '1'), seed=seed, series=s['series'], case_code=s['case_code'],
                       role=s['role'], net_price=s['net_price'], S_eq=s['S_eq'], n_targets_eq=s['n_targets_eq'], worst_eq=s['worst_eq'], S_acc=s['S_acc'],
                       n_targets_acc=s['n_targets_acc'], worst_acc=s['worst_acc'], source=f'ORCD job; {d}/scores + {d}/pacc_by_run.csv')
            row.update(pacc_fields(P.get(s['case_code'], []), s['net_price'])); rows.append(row)
    with open(os.path.join(a.out, 'oneD_arms.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, COLS, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    print('oneD_arms.csv rows', len(rows))


if __name__ == '__main__':
    main()
