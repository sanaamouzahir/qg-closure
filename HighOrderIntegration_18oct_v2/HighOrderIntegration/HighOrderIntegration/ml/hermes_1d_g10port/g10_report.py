"""g10_report.py -- the report of the g10-port rerun, from the assembled JSON only (nothing re-simulated, nothing pooled).

Per (case, M):
  table 1  every Delta-t rung: each arm's error (L2, max norm), cost in f-eq without the start, the start, passes per step,
           fallbacks (skipped attempts among them), q, status; then old g7 -> new rules at the SAME dt for plain Picard and for
           Picard + NN2 (cost ratio new / old, error ratio new / old), NN2 / plain under the new rules, and the piece-net ablation.
  table 2  every arm rung against its strongest competitor at EXACT equal error (N* meets the arm's error, N* - 1 misses, both
           measured), keyed by the arm's error level, both norms; ratio = arm cost / competitor cost at N*, both without the start.
The 7 losing cells come first, with the best fair rung (status ok, start share < 25 % of the steps) of every arm against its
strongest competitor, as BEST_RUNS_EQUAL_ERROR.md Table A defined it."""
import os, glob, json, math, csv
import hermes_core as CO
import g10_cases as GC

ARM_ORDER = ('plain_g7_stored', 'plain_g10', 'nn2_g7', 'nn2_g10', 'nn2_g10_nopiecenet')
ARM_SHORT = {'plain_g7_stored': 'plain, g7 (stored)', 'plain_g10': 'plain, new', 'nn2_g7': 'NN2, g7', 'nn2_g10': 'NN2, new',
             'nn2_g10_nopiecenet': 'NN2, new, no piece net'}


def _g(x, fmt='{:.3g}'):
    if x is None: return '—'
    try:
        x = float(x)
        return fmt.format(x) if math.isfinite(x) else '—'
    except (TypeError, ValueError): return str(x)


def _ratio(a, b):
    try:
        a, b = float(a), float(b)
        return a / b if (math.isfinite(a) and math.isfinite(b) and b > 0) else None
    except (TypeError, ValueError): return None


def load(json_out, cells):
    """{case_id: {arm: (case doc, {Nt: arm row}), '_cmp': {scheme: {Nt: row}}}}"""
    import hermes_cases as HC
    out = {}
    for c in cells:
        d = {}; stem = f"{HC.case_stem(c)}__M{c['M']}.json"
        for arm in GC.ARMS:
            p = os.path.join(json_out, arm, stem)
            if not os.path.isfile(p): continue
            doc = CO.read_json(p)
            d[arm] = (doc['case'], {r['Nt']: r for r in doc['rows'] if r['scheme'] == 'HERMES'})
            if '_cmp' not in d:
                cm = {}
                for r in doc['rows']:
                    if r['scheme'] != 'HERMES': cm.setdefault(r['scheme'], {})[r['Nt']] = r
                d['_cmp'] = cm
        out[c['case_id']] = d
    return out


def pairs(row, cmp_rows, norm):
    """[(comparator, outcome, N*, comparator cost at N*, ratio, lower_bound)] of one arm row in one norm"""
    out = []
    for s, ee in (row.get('equal_error_exact') or {}).items():
        x = (ee or {}).get(norm) or {}; st = x.get('status')
        if st not in ('exact', 'meets_at_ladder_floor'): out.append((s, st or 'none', None, None, None, False)); continue
        cr = (cmp_rows.get(s) or {}).get(x['N_star']); cc = (cr or {}).get('cost_feq')
        out.append((s, st, x['N_star'], cc, _ratio(row.get('cost_feq'), cc), st == 'meets_at_ladder_floor'))
    return out


def strongest(row, cmp_rows, norm):
    ps = [p for p in pairs(row, cmp_rows, norm) if p[4] is not None]
    return max(ps, key=lambda p: p[4]) if ps else None


def fair(row): return row.get('status') == 'ok' and (row.get('start_fraction') or 0.0) < 0.25


def write_report(a, cells):
    data = load(a.json_out, cells); os.makedirs(a.report_out, exist_ok=True)
    L = ['# 1-D rerun with the g10 changes ported: per (case, M) report', '',
         f'Job {a.job_id}. Built from the assembled JSON ({a.json_out}); nothing pooled. Arms: ' +
         '; '.join(f'**{ARM_SHORT[k]}** = {GC.ARMS[k]["words"]}' for k in ARM_ORDER) + '.', '',
         'Cost = f-eq without the start (the start in its own column), features and bookkeeping excluded, estimates counted, FD J.f '
         'priced as f. Equal error = exact integer search (N* meets, N* - 1 misses, both measured; never interpolated). Ratio = arm '
         'cost / competitor cost at N*; above 1 = the arm loses. "≥" = the comparator meets at its ladder floor N = 4 (lower bound). '
         'Fair rung = status ok and the start covers < 25 % of the steps.', '']
    csvrows = []
    order = sorted(cells, key=lambda c: (not c['losing'], c['key'], c['M']))
    L += ['## The 7 losing cells of the rerun: best fair rung against its strongest competitor, per arm (L2)', '',
          '| case | M | ' + ' | '.join(ARM_SHORT[k] for k in ARM_ORDER) + ' |', '|---|---|' + '---|' * len(ARM_ORDER)]
    for c in order:
        if not c['losing']: continue
        d = data.get(c['case_id'], {}); cm = d.get('_cmp', {}); cells_ = []
        for arm in ARM_ORDER:
            if arm not in d: cells_.append('—'); continue
            best = None
            for Nt, r in sorted(d[arm][1].items()):
                if not fair(r): continue
                s = strongest(r, cm, 'l2')
                if s and (best is None or s[4] < best[1][4]): best = (Nt, s)
            cells_.append('—' if best is None else f"Nt {best[0]}, {best[1][0]}, {'**LOSS** ' if best[1][4] > 1 else ''}{_g(best[1][4])}")
        L.append(f"| {c['words']} | {c['M']} | " + ' | '.join(cells_) + ' |')
    L.append('')
    for c in order:
        d = data.get(c['case_id'], {}); cm = d.get('_cmp', {})
        if not d or '_cmp' not in d: L += [f"## {c['words']}, M = {c['M']}", '', 'no assembled JSON (see the job log)', '']; continue
        anyc = next(v[0] for k, v in d.items() if k != '_cmp')
        L += [f"## {c['words']}, M = {c['M']}" + (' (a losing cell of the rerun)' if c['losing'] else ''), '',
              f"T = {anyc['T']}, h_RK3 = {_g(anyc.get('h_rk3'))}. File stem `{anyc['case_stem']}__M{c['M']}`." +
              (f" Flag: {c['low_q_flag']}." if c['low_q_flag'] else ''), '']
        L += ['**Table 1. Every Δt rung, each arm** (err L2 / err max; cost no start; start; passes/step; fallbacks (skipped); q; status)', '',
              '| Nt | Δt | ' + ' | '.join(ARM_SHORT[k] for k in ARM_ORDER if k in d) + ' | plain new/old: cost, err | NN2 new/old: cost, err | NN2/plain (new): cost, err | no piece net / NN2 new: cost, err |',
              '|---|---|' + '---|' * (sum(k in d for k in ARM_ORDER) + 4)]
        Nts = sorted({Nt for k in ARM_ORDER if k in d for Nt in d[k][1]})
        for Nt in Nts:
            cols = []
            for k in ARM_ORDER:
                if k not in d: continue
                r = d[k][1].get(Nt)
                if r is None: cols.append('—'); continue
                cn = r.get('counts') or {}
                pps = ((cn.get('passes_total', 0) - cn.get('passes_start', 0)) / cn['steps_main']) if cn.get('steps_main') else None
                cols.append(f"{_g(r.get('err_T_rel_l2'))} / {_g(r.get('err_T_rel_linf'))}; {_g(r.get('cost_feq'), '{:.4g}')}; {_g(r.get('C_start_feq'), '{:.4g}')}; "
                            f"{_g(pps)}; {cn.get('substep_fallbacks', '—')} ({cn.get('n_skipped', 0)}); {_g(r.get('q_map'), '{:.2f}')}; {r.get('status')}"
                            + (' (start ≥ 25 %)' if r.get('start_dominated') else ''))
            def rr(x, y):
                rx, ry = d.get(x, (None, {}))[1].get(Nt), d.get(y, (None, {}))[1].get(Nt)
                if rx is None or ry is None: return '—'
                return f"{_g(_ratio(rx.get('cost_feq'), ry.get('cost_feq')))}, {_g(_ratio(rx.get('err_T_rel_l2'), ry.get('err_T_rel_l2')))}"
            dt = next(d[k][1][Nt]['dt'] for k in ARM_ORDER if k in d and Nt in d[k][1])
            L.append(f"| {Nt} | {_g(dt, '{:.4g}')} | " + ' | '.join(cols) + f" | {rr('plain_g10', 'plain_g7_stored')} | {rr('nn2_g10', 'nn2_g7')} | {rr('nn2_g10', 'plain_g10')} | {rr('nn2_g10_nopiecenet', 'nn2_g10')} |")
        L += ['', '**Table 2. Every arm rung against its strongest competitor at exact equal error, keyed by the error level**', '',
              '| arm | Nt | err L2 | strongest (L2): comparator, N*, its cost, ratio | err max | strongest (max norm): comparator, N*, ratio | fair | comparators with no exact pair (L2) |',
              '|---|---|---|---|---|---|---|---|']
        for k in ARM_ORDER:
            if k not in d or k not in c['search_arms']: continue
            for Nt, r in sorted(d[k][1].items(), key=lambda kv: -(kv[1].get('err_T_rel_l2') or 0.0)):
                s2 = strongest(r, cm, 'l2'); si = strongest(r, cm, 'linf')
                none2 = [f'{p[0]} ({p[1]})' for p in pairs(r, cm, 'l2') if p[4] is None]
                f2 = '—' if s2 is None else f"{s2[0]}, {s2[2]}, {_g(s2[3], '{:.4g}')}, {'≥' if s2[5] else ''}{'**' if s2[4] > 1 else ''}{_g(s2[4])}{'**' if s2[4] > 1 else ''}"
                fi = '—' if si is None else f"{si[0]}, {si[2]}, {'≥' if si[5] else ''}{_g(si[4])}"
                L.append(f"| {ARM_SHORT[k]} | {Nt} | {_g(r.get('err_T_rel_l2'))} | {f2} | {_g(r.get('err_T_rel_linf'))} | {fi} | {'yes' if fair(r) else 'no'} | {', '.join(none2) or 'none'} |")
                for norm in ('l2', 'linf'):
                    for p in pairs(r, cm, norm):
                        csvrows.append(dict(case_id=c['case_id'], case=c['words'], M=c['M'], losing_cell=c['losing'], arm=k, rule_set=r.get('rule_set'),
                                            Nt=Nt, dt=r.get('dt'), status=r.get('status'), fair=fair(r), start_fraction=r.get('start_fraction'),
                                            q_map=r.get('q_map'), norm=norm, err=r.get('err_T_rel_l2' if norm == 'l2' else 'err_T_rel_linf'),
                                            cost_feq=r.get('cost_feq'), C_start_feq=r.get('C_start_feq'), comparator=p[0], outcome=p[1],
                                            N_star=p[2], comp_cost_feq=p[3], ratio=p[4], lower_bound=p[5]))
        L.append('')
    with open(os.path.join(a.report_out, 'REPORT.md'), 'w', encoding='utf-8', newline='\n') as fh: fh.write('\n'.join(L) + '\n')
    if csvrows:
        with open(os.path.join(a.report_out, 'report_rows.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(csvrows[0])); w.writeheader(); w.writerows(csvrows)
    print(f'report: {os.path.join(a.report_out, "REPORT.md")} ({len(csvrows)} equal-error records)', flush=True)
    return 0
