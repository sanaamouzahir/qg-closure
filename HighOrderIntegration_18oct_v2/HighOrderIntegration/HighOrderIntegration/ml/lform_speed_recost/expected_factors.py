"""expected_factors.py -- EXPECTATIONS ONLY (arithmetic on stored counts, the survey's method; nothing measured, nothing run).
Re-prices the stored ledgers of job 1904765 with the price of the changed keys REPLACED by an assumed new price, taken from
the SAME stored (family, M) table:
  A (item 1, vectorised scatter): scatter residual -> op_add[bw=B] (one O(n bw) numpy pass building a banded operator)
       L_form[bw=B]       -> p(bw) x jv_stiff + op_add[bw=B]      (p = comb_period(M, bw) probes stay; F5: same keys)
       jac_assemble[bw=B] -> op_add[bw=B]
  B (items 1 + 2, closed-form conduction L):
       L_form[bw=B]       -> cond + kappa + op_add[bw=B]          (one stencil pass for the entries, kappa and kappa', the build)
       jac_assemble[bw=B] -> as A (item 2 does not touch the full Jacobian of f)
The real factors come from the mseas re-measure (lform_recost_job.py); these are labelled expectations.
  python expected_factors.py <per-case JSON dir> <1904765 price dir> <out csv dir>
Writes expected_by_cell.csv (case x scheme: n runs, factor min / median / max for A and B) and expected_pairs.csv (every stored
equal-error pair: ratio stored / A / B)."""
import os, sys, json, csv, glob

def _co():
    import importlib, HighOrderIntegration
    d = os.path.join(os.path.dirname(HighOrderIntegration.__file__), 'ml', 'hermes_1d_rerun')
    if d not in sys.path: sys.path.insert(0, d)
    return importlib.import_module('hermes_core')


def assumed(P, M, which):
    from HighOrderIntegration.equations.operators import comb_period
    Q = dict(P)
    for k in P:
        if not k.startswith(('L_form[bw=', 'jac_assemble[bw=')): continue
        bw = int(k.split('bw=')[1].rstrip(']')); build = P.get(f'op_add[bw={bw}]', P.get('op_add[bw=1]'))
        if k.startswith('jac_assemble['): Q[k] = build
        elif which == 'A': Q[k] = comb_period(M, bw) * P['jv_stiff'] + build
        else: Q[k] = P['cond'] + P['kappa'] + build
    return Q


def main(jdir, pdir, out):
    from HighOrderIntegration.benchmark import group as BG
    CO = _co(); cells = {}; pairs = []
    for f in sorted(glob.glob(os.path.join(jdir, '*__M*.json'))):
        d = json.load(open(f)); c = d['case']; fam, M = c['family'], int(c['M_grid'])
        P = BG.load_price_table(pdir, fam, M)[0]; T = {'stored': P, 'A': assumed(P, M, 'A'), 'B': assumed(P, M, 'B')}
        cost = {}
        for r in d['rows']:
            rec = dict(r, ledger=r.get('ledger_counts'), ledger_start=r.get('ledger_counts_at_end_of_start'), bk_kinds=r.get('bookkeeping_counts_by_kind'))
            try: cc = {n: CO.price_record(rec, Q)['cost_feq'] for n, Q in T.items()}
            except (KeyError, ValueError): continue
            cost[(r['scheme'], int(r['Nt']), r.get('run_kind'))] = cc
            for n in ('A', 'B'): cells.setdefault((c['case_id'], r['scheme'], n), []).append(cc[n] / cc['stored'])
        for r in d['rows']:
            if r['scheme'] != 'HERMES' or (r['scheme'], int(r['Nt']), r.get('run_kind')) not in cost: continue
            h = cost[(r['scheme'], int(r['Nt']), r.get('run_kind'))]
            for comp, bn in (r.get('equal_error_exact') or {}).items():
                for norm, sd in (bn or {}).items():
                    if not isinstance(sd, dict) or sd.get('N_star') is None: continue
                    q = cost.get((comp, int(sd['N_star']), 'timed')) or cost.get((comp, int(sd['N_star']), 'probe'))
                    if not q: continue
                    pairs.append(dict(case_id=c['case_id'], hermes_Nt=r['Nt'], comparator=comp, norm=norm, N_star=sd['N_star'],
                                      ratio_stored=h['stored'] / q['stored'], ratio_A=h['A'] / q['A'], ratio_B=h['B'] / q['B']))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'expected_by_cell.csv'), 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n'); w.writerow(['case_id', 'scheme', 'scenario', 'n_runs', 'factor_min', 'factor_median', 'factor_max'])
        for (cid, s, n), v in sorted(cells.items()):
            v = sorted(v); w.writerow([cid, s, n, len(v), f'{v[0]:.4f}', f'{v[len(v) // 2]:.4f}', f'{v[-1]:.4f}'])
    with open(os.path.join(out, 'expected_pairs.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(pairs[0]), lineterminator='\n'); w.writeheader(); w.writerows(pairs)
    return cells, pairs


if __name__ == '__main__':
    main(*sys.argv[1:4])
