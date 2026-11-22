"""ml/hermes_1d_equal_error/score.py -- S_eq and S_acc of 1-D HERMES arms against the locked HERM (spec
HERMES_autonomous_equal_error_spec_20261122.md, sections 0 and 6).  Reads record files only; runs no scheme.

HERM side: exactly the points hl_post_hermes.py uses (expected/herm_v3_recost.csv column C_recost for the 18 v3 cells, the job's own
<series>/herm/runs.csv for the 8 new cells).  HERMES side: a runs.csv of an arm (columns case_code, N, status, C, err_rel_l2,
reference_floor, net_calls, C_net).
Prices: 'meas' = the run's C as stored (net at its measured per-cell price, the job 1906652 recost basis);
        'arith' = C - C_net + net_calls * p_arith (arith_net_reprice/net_price_per_cell.csv, column p_arith_feq).
Envelope: hl_post_hermes.envelope (Pareto lower envelope), log-log between points (hl_post_hermes.cost_at); v2 rulings section 4:
above the largest envelope error the cheapest run; below the smallest, empty.
Targets: EPS (1e-10 .. 1e-6, half decades); a target below 5 x the cell's reference floor is dropped (spec T2 check C3).
S_eq(cell)  = geometric mean over the targets where both arms have a cost of C_HERMES / C_HERM.
S_acc(cell) = the same, with both envelopes built only from the rungs N where HERM fell back on no step (under the lock's no_retry a
              rejected full step always goes to the fallback, so steps_fell_back = 0 <=> no rejected full step and no fallback).
Role: SELECT for the families the 1-D nets train on (F1 F2 F3 F4 F6, ml/training/splits.train_settings), TEST otherwise (F5, F7-F11).

  python score.py --arm NAME --hermes-runs runs.csv --herm-v3 herm_v3_recost.csv --herm-new herm/runs.csv
                  --net-price net_price_per_cell.csv --out-dir DIR [--series ptol3e-10_B19]
"""
import os, sys, csv, math, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'hermlocked_1d'))
import hl_post_hermes as HP          # noqa: E402  (the job's own envelope code, unchanged)

EPS = (1e-10, 3e-10, 1e-9, 3e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6)
TRAIN_FAMILIES = ('F1', 'F2', 'F3', 'F4', 'F6')
REF_FLOOR_FACTOR = 5.0


def f(v):
    try: return float(v)
    except (TypeError, ValueError): return float('nan')


def role(case_code):
    return 'SELECT' if case_code.split('_')[0] in TRAIN_FAMILIES else 'TEST'


def cost_at_v2(env, e):
    """v2 rulings section 4: inside the envelope log-log (HP.cost_at); above its largest error the cheapest run; below: empty"""
    if not env: return float('nan'), 'no run'
    if e > env[-1][0]: return env[-1][1], 'above: cheapest'
    return HP.cost_at(env, e)


def herm_points(herm_v3_csv, herm_new_csv, series):
    H = {}
    for r in HP.rcsv(herm_v3_csv):
        if r['series'] == series:
            H.setdefault(r['case_code'], {})[int(f(r['N']))] = dict(status=r['status'], C=f(r['C_recost']), e=f(r['err_rel_l2']), fb=int(f(r['steps_fell_back']) or 0))
    if herm_new_csv and os.path.isfile(herm_new_csv):
        for r in HP.rcsv(herm_new_csv):
            H.setdefault(r['case_code'], {})[int(f(r['N']))] = dict(status=r['status'], C=f(r['C']), e=f(r['err_rel_l2']), fb=int(f(r['steps_fell_back']) or 0))
    return H


def hermes_points(runs_csv, prices, which):
    M, floor = {}, {}
    for r in HP.rcsv(runs_csv):
        cc = r['case_code']; C = f(r['C'])
        if which == 'arith':
            C = C - f(r.get('C_net', 0) or 0) + int(f(r.get('net_calls', 0) or 0)) * prices[cc]
        M.setdefault(cc, {})[int(f(r['N']))] = dict(status=r['status'], C=C, e=f(r['err_rel_l2']), calls=int(f(r.get('net_calls', 0) or 0)))
        floor[cc] = f(r.get('reference_floor'))
    return M, floor


def score_cell(Hc, Mc, ref_floor):
    def env(D, keep):
        return HP.envelope([(v['e'], v['C']) for N, v in D.items() if v['status'] == 'completed' and keep(N)])
    clean = {N for N, v in Hc.items() if v['status'] == 'completed' and v['fb'] == 0}
    out = {}
    for tag, keep in (('eq', lambda N: True), ('acc', lambda N: N in clean)):
        eh, em = env(Hc, keep), env(Mc, keep); rows = []
        for e in EPS:
            if math.isfinite(ref_floor) and e < REF_FLOOR_FACTOR * ref_floor: rows.append((e, None, None, 'below 5x ref floor')); continue
            ch, kh = cost_at_v2(eh, e); cm, km = cost_at_v2(em, e)
            rows.append((e, cm if math.isfinite(cm) else None, ch if math.isfinite(ch) else None, f'{km} / {kh}'))
        rat = [cm / ch for _, cm, ch, _ in rows if cm and ch]
        out[tag] = dict(S=(math.exp(sum(map(math.log, rat)) / len(rat)) if rat else None), n=len(rat), worst=(max(rat) if rat else None),
                        best=(min(rat) if rat else None), rows=rows, rungs=len(clean) if tag == 'acc' else len(Hc))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ('--arm', '--hermes-runs', '--herm-v3', '--net-price', '--out-dir'): ap.add_argument(k, required=True)
    ap.add_argument('--herm-new', default=''); ap.add_argument('--series', default='ptol3e-10_B19'); ap.add_argument('--note', default='')
    a = ap.parse_args(argv)
    prices = {r['case_code']: f(r['p_arith_feq']) for r in HP.rcsv(a.net_price)}
    H = herm_points(a.herm_v3, a.herm_new, a.series)
    os.makedirs(a.out_dir, exist_ok=True); summ, long_ = [], []
    for which in ('meas', 'arith'):
        M, floor = hermes_points(a.hermes_runs, prices, which)
        for cc in sorted(M):
            sc = score_cell(H.get(cc, {}), M[cc], floor.get(cc, float('nan')))
            summ.append(dict(arm=a.arm, series=a.series, case_code=cc, role=role(cc), net_price=which,
                             S_eq=sc['eq']['S'], n_targets_eq=sc['eq']['n'], worst_eq=sc['eq']['worst'], best_eq=sc['eq']['best'],
                             S_acc=sc['acc']['S'], n_targets_acc=sc['acc']['n'], worst_acc=sc['acc']['worst'], herm_clean_rungs=sc['acc']['rungs'],
                             herm_rungs=sc['eq']['rungs'], net_calls_total=sum(v['calls'] for v in M[cc].values()), note=a.note))
            for tag in ('eq', 'acc'):
                for e, cm, ch, kind in sc[tag]['rows']:
                    long_.append(dict(arm=a.arm, series=a.series, case_code=cc, role=role(cc), net_price=which, score=tag, eps=e,
                                      C_hermes=cm if cm else '', C_herm=ch if ch else '', ratio=(cm / ch) if cm and ch else '', kind=kind))
    for name, rows in (('scores_by_cell.csv', summ), ('scores_by_target.csv', long_)):
        with open(os.path.join(a.out_dir, name), 'w', newline='') as fh:
            w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows([{k: ('' if v is None else v) for k, v in r.items()} for r in rows])
    print(f'{a.arm}: {len(summ)} cell rows -> {a.out_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
