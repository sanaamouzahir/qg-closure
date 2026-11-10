"""herm_exact_tables.py -- per (case, M) tables of EVERY HERM run of the 1-D rerun against EVERY comparator, at exact equal error.
8 Nov 2026. Read only: the per-case JSON files (schema hermes_1d_rerun_v1); nothing re-simulated, re-priced or interpolated.

  python herm_exact_tables.py --json DIR_OR_FILES [...] --out NEW_FOLDER [--check-tableA best_runs_tableA.csv]

One row per HERM run (low and high q alike). Comparator cells come from the run's stored exact search (equal_error_exact): N* = the
smallest whole comparator step count whose stable error at T is <= this HERM run's error, N*-1 measured and missing (or unstable).
The pair logic is herm_plots_v2.exact_pair (the same code the --exact figures use). Writes ALL_TABLES.md, herm_runs_exact.csv (one
row per HERM run, every comparator x norm in columns) and exact_pairs_long.csv (one row per HERM run x comparator x norm).
--check-tableA recomputes Table A of BEST_RUNS_EQUAL_ERROR.md (lowest L2 ratio over the fair runs: status ok, start < 25 %) and
fails (exit 3) on any mismatch (Table A was made under the v3 cost, so the check compares the v3 = raw ratio).
10 Nov 2026: every work and ratio is the start-free cost metric of herm_plots_v2.steady_cost (startfree_v1: start not counted,
post-start work scaled to the full horizon by T / (T - t_start)); the raw (v3) work and ratio, the start steps and the factor are
kept beside it in the csv files, and every row carries the metric tag."""
import os, sys, csv, math, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import herm_plots_v2 as V

NORMS = (('l2', 'L2'), ('linf', 'max'))


def g(x, n=4):
    x = V.f(x)
    return '-' if not math.isfinite(x) else f'{x:.{n}g}'


def herm_flags(r):
    fl = []
    q = V.f(r.get('q_map'))
    if math.isfinite(q) and q >= V.Q_HIGH: fl.append('high q')
    if r.get('rejected_regime'): fl.append('fallback-dominated (rejected regime)')
    sf = V.f(r.get('start_fraction'))
    if math.isfinite(sf) and sf >= 0.25: fl.append(f'start {100 * sf:.0f} % >= 25 %')
    fb = V.fallbacks(r)
    if math.isfinite(fb) and fb > 0: fl.append(f'fallbacks {int(fb)}')
    if not r.get('stable'): fl.append('did not reach T')
    return fl


def pair_flags(p):
    out = []
    if p['kind'] == 'exact':
        if p['nonmono']: out.append('non-monotone search')
        if p['nm1_unstable']: out.append('N*-1 unstable')
        if p['stab_limited']: out.append('stability-limited')
        if 'start_extrapolated' in V.point_classes(p): out.append('start-extrapolated')
    return out


def pair_cell(p):
    if p['kind'] == 'exact':
        rat = f'{p["ratio"]:.3g}'
        if p['ratio'] > 1: rat = f'**{rat}**'
        fl = pair_flags(p)
        return f'{p["N"]} / {p["cost"]:.4g} / {rat}' + (f' ({"; ".join(fl)})' if fl else '')
    return f'no pair: {V.EXACT_SHORT.get(p["kind"], p["kind"])}'


def build(cases):
    md, wide, longr, stats = [], [], [], collections.Counter()
    md.append('# HERM 1-D: every run against every comparator, exact equal error\n')
    md.append('Cell = N* / comparator work at N* / ratio, for the L2 error (first line) and the max-norm error (second line). '
              'Ratio = HERM work / comparator work at N*; **bold** = ratio > 1 (comparator cheaper). Definitions in README.md.\n')
    md.append(f'Cost metric {V.COST_METRIC}: {V.COSTDEF}\n')
    toc = []
    for c in cases:
        rows = sorted(V.of(c, V.HERM), key=lambda r: int(r['Nt']))
        if not rows: continue
        comps = [m for m in V.COMPARATORS if V.of(c, m) or any(((r.get('equal_error_exact') or {}).get(m)) for r in rows)]
        absent = [m for m in V.COMPARATORS if m not in comps]
        title = f'{V.long_name(c)}, M = {c["M"]}, T = {c["T"]:g}'
        toc.append(title)
        md.append(f'\n## {title}\n')
        md.append(f'File `{os.path.basename(c["path"])}`. HERM runs: {len(rows)}.' +
                  (f' Not run on this case: {", ".join(absent)}.' if absent else '') + '\n')
        md.append('| Nt | Δt | Δt/h_RK3 | q | status / flags | err L2 | err max | HERM work | ' + ' | '.join(comps) + ' |')
        md.append('|' + '---|' * (8 + len(comps)))
        for r in rows:
            stats['runs'] += 1
            q = V.f(r.get('q_map'))
            stats['high_q' if math.isfinite(q) and q >= V.Q_HIGH else ('q_not_recorded' if not math.isfinite(q) else 'low_q')] += 1
            fl = herm_flags(r)
            st = r.get('status', '?') + (('; ' + '; '.join(fl)) if fl else '')
            base = dict(case=V.long_name(c), M=c['M'], T=c['T'], json_file=os.path.basename(c['path']), Nt=int(r['Nt']), dt=V.dt_(r),
                        dt_over_h_rk3=V.f(r.get('dt_over_h_rk3')), q=q if math.isfinite(q) else 'not recorded',
                        high_q=(q >= V.Q_HIGH) if math.isfinite(q) else 'unknown', status=r.get('status'),
                        rejected_regime=bool(r.get('rejected_regime')), start_fraction=V.f(r.get('start_fraction')),
                        start_ge_25pct=V.f(r.get('start_fraction')) >= 0.25, fallbacks=V.fallbacks(r),
                        err_l2=V.err(r, 'l2'), err_max=V.err(r, 'linf'), herm_work_feq=V.cost(r), herm_start_feq=V.f(r.get('C_start_feq')),
                        cost_metric=V.COST_METRIC, herm_work_raw_feq=V.raw_cost(r), herm_start_steps=V.steady_cost(r)['span'],
                        herm_scale_factor=V.steady_cost(r)['scale'], herm_start_extrapolated=V.extrapolated(r))
            w = dict(base)
            cells = []
            for m in comps:
                lines = []
                for nm, lab in NORMS:
                    p = V.exact_pair(c, r, m, nm)
                    stats[f'{lab}:{p["kind"]}'] += 1
                    if p['kind'] == 'exact' and p['nonmono']: stats[f'{lab}:exact_nonmonotone'] += 1
                    if p['kind'] == 'exact' and p['nm1_unstable']: stats[f'{lab}:exact_Nm1_unstable'] += 1
                    lines.append(f'{lab}: {pair_cell(p)}')
                    pr = 'exact' if p['kind'] == 'exact' else 'no pair: ' + V.EXACT_WHY.get(p['kind'], p['kind'])
                    w.update({f'{m}_{lab}_Nstar': p['N'] if p['kind'] == 'exact' else '', f'{m}_{lab}_work_feq': p['cost'] if p['kind'] == 'exact' else '',
                              f'{m}_{lab}_ratio': p['ratio'] if p['kind'] == 'exact' else '', f'{m}_{lab}_pair': pr,
                              f'{m}_{lab}_ratio_raw': p['ratio_raw'] if p['kind'] == 'exact' else '',
                              f'{m}_{lab}_flags': '; '.join(pair_flags(p))})
                    longr.append(dict(base, comparator=m, norm=lab, pair=pr, N_star=p['N'] if p['kind'] == 'exact' else '',
                                      N_star_minus_1=p['Nm1'] if p['kind'] == 'exact' else '',
                                      comp_err_at_N_star=p['err_N'] if p['kind'] == 'exact' else '',
                                      comp_err_at_N_star_minus_1=(p['err_Nm1'] if math.isfinite(p['err_Nm1']) else 'unstable') if p['kind'] == 'exact' else '',
                                      comp_work_feq=p['cost'] if p['kind'] == 'exact' else '',
                                      ratio_herm_over_comp=p['ratio'] if p['kind'] == 'exact' else '', flags='; '.join(pair_flags(p)),
                                      comp_work_raw_feq=p['cost_raw'] if p['kind'] == 'exact' else '',
                                      ratio_raw=p['ratio_raw'] if p['kind'] == 'exact' else '',
                                      marker_classes=';'.join(V.point_classes(p)) if p['kind'] == 'exact' else '',
                                      search_flags=' | '.join(p['flags'])))
                cells.append('<br>'.join(lines))
            for m in absent:
                for _, lab in NORMS:
                    w.update({f'{m}_{lab}_Nstar': '', f'{m}_{lab}_work_feq': '', f'{m}_{lab}_ratio': '',
                              f'{m}_{lab}_pair': 'no pair: ' + V.EXACT_WHY['not_run'], f'{m}_{lab}_flags': ''})
            wide.append(w)
            qtxt = f'{q:.3g}' if math.isfinite(q) else 'not recorded'
            md.append(f'| {int(r["Nt"])} | {g(V.dt_(r), 3)} | {g(r.get("dt_over_h_rk3"), 3)} | {qtxt} | {st} | {g(V.err(r, "l2"), 3)} | '
                      f'{g(V.err(r, "linf"), 3)} | {g(V.cost(r), 4)} | ' + ' | '.join(cells) + ' |')
        stats['tables'] += 1
    md.insert(2, '\nTables (one per case and M):\n\n' + '\n'.join(f'{i + 1}. {t}' for i, t in enumerate(toc)) + '\n')
    return md, wide, longr, stats


def check_tableA(cases, path):
    """Table A of BEST_RUNS_EQUAL_ERROR.md: per (case, M) and comparator, the lowest L2 ratio over the fair runs"""
    by = {(os.path.basename(c['path'])): c for c in cases}
    bad, n = [], 0
    with open(V.lp(path), encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            c = by.get(row['json_file'])
            if c is None: bad.append(f'{row["json_file"]}: not loaded'); continue
            fair = [r for r in V.of(c, V.HERM) if r.get('status') == 'ok' and not V.f(r.get('start_fraction')) >= 0.25]
            for m in V.COMPARATORS:
                want = V.f(row.get(f'best_ratio_L2_{m}'))
                rs = [p['ratio_raw'] for p in (V.exact_pair(c, r, m, 'l2') for r in fair) if p['kind'] == 'exact']
                got = min(rs) if rs else math.nan
                n += 1
                if not ((math.isnan(want) and math.isnan(got)) or abs(got - want) <= 1e-9 * abs(want)):
                    bad.append(f'{row["case"]} M {row["M"]} {m}: table A {want}, here {got}')
    return n, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--json', nargs='+', required=True)
    ap.add_argument('--out', required=True, help='a NEW folder')
    ap.add_argument('--check-tableA', default=None)
    a = ap.parse_args(argv)
    if os.path.exists(V.lp(a.out)): print(f'--out {a.out} exists already', file=sys.stderr); return 2
    cases = V.load(a.json)
    md, wide, longr, stats = build(cases)
    os.makedirs(V.lp(a.out))
    with open(V.lp(os.path.join(a.out, 'ALL_TABLES.md')), 'w', encoding='utf-8', newline='\n') as fh: fh.write('\n'.join(md) + '\n')
    for name, rows in (('herm_runs_exact.csv', wide), ('exact_pairs_long.csv', longr)):
        keys = list(rows[0].keys())
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(V.lp(os.path.join(a.out, name)), 'w', encoding='utf-8', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print('cases', len(cases), dict(stats))
    rc = 0
    if a.check_tableA:
        n, bad = check_tableA(cases, a.check_tableA)
        print(f'table A check: {n} cells, {len(bad)} mismatches')
        for b in bad[:20]: print('  ', b)
        rc = 3 if bad else 0
    return rc


if __name__ == '__main__':
    sys.exit(main())
