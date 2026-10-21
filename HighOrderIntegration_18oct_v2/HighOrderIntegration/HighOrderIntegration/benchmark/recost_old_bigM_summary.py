"""benchmark/recost_old_bigM_summary.py -- the summary of the recost-old-bigM lane (Sanaa, 21 Oct; RECOST_OLD_BIGM_SPEC_v1):
the previous testing groups' M >= 512 cells re-run with the new cost convention (ledger_v1 Cmeas + wall ONLY).

  python -m HighOrderIntegration.benchmark.recost_old_bigM_summary --out OUT [--old-root $BUNDLE/data/comparators] [--groups T3,T3sweep]

INPUT  new rows  paths.rows_dir(group, root=OUT/results)   (benchmark/group.measured_row rows: Cmeas (ledger_v1) + wall)
       old rows  paths.rows_dir(group, root=<old-root>)     READ-ONLY, M >= 512, T7 excluded; never plotted
OUTPUT by extension, per group (stems named by scheme / family / setting / M; nothing pooled):
  OUT/{csv,png,pdf}/<group>/cost_v1_*            perf_plots.plot_cost_v1: err vs Cmeas | err vs wall per (family, setting, M),
                                                 cost_v1_cells / cost_v1_order / cost_v1_stability tables
  OUT/{png,pdf}/<group>/order_<family>__<setting>        error at T vs dt per scheme (the rows' err and dt only: no cost)
  OUT/{png,pdf}/<group>/order_stability_<family>__<setting without N>   observed order and dt_max_stable vs M per scheme
                                                 (from the cost_v1 order / stability tables)
  OUT/csv/<group>/all_rows.csv                   every new row (group, family, setting, M, Nt, scheme, err, stable, Cmeas, wall, ...)
  OUT/csv/<group>/ratio_v2_vs_rHEM3.csv (+ OUT/md/<group>/ratio_v2_vs_rHEM3.md)
                                                 per (group, family, setting, M, Nt): SANAA5-ML-v2 / rHEM3-samenode and
                                                 SANAA5-ML-v2 / rHEM3 in Cmeas AND wall (new); next to it the old rows' ratios in
                                                 their own currency (column names carry it) and old wall; reason column when empty
  OUT/json/<group>/summary.json                  counts + file list
GUARD  any COST_V1_DECLARED column (C_5, C_1, costm, cost, cost1d, cost3d, cost_meas_noNN) in a new table -> ValueError.
"""
import os, re, sys, json, math, shutil, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .. import paths
from . import perf_plots as PP
from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E

M_MIN = 512
EXCLUDED_GROUPS = ('T7',)                  # adaptive: later (Sanaa)
DEFAULT_GROUPS = ('T3', 'T3sweep')
ML = 'SANAA5-ML-v2'; SAME = 'rHEM3-samenode'; COMP = 'rHEM3'
LEDGER_DEF = 'ledger_v1'
ROW_COLS = ('group', 'family', 'setting', 'M', 'Nt', 'dt', 'scheme', 'label', 'err', 'stable', 'rejected_regime', 'Cmeas', 'Cmeas_def',
            'Cmeas_source', 'wall', 'wall_rule', 'n_repeats', 'wall_reps', 'T_model', 'coverage', 'price_table', 'price_table_sha256',
            'ledger_json', 'git_hash', 'node', 'cpu_model')

def check_no_declared(name, table):
    bad = sorted({k for r in table for k in r if k in PP.COST_V1_DECLARED})
    if bad: raise ValueError(f'recost_old_bigM_summary: declared-currency column(s) {bad} in new table {name!r}')

def _fin(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
def _M_of_file(fn):
    m = re.search(r'__N(\d+)_', fn); return int(m.group(1)) if m else None
def _safe(s): return ''.join(ch if (ch.isalnum() or ch in '._-') else '_' for ch in str(s))[:180]

def row_files(d):
    """the per-row CSVs of a rows dir with M >= M_MIN (by the file name's __N<M>_; unparsable names kept, filtered on read)"""
    if not os.path.isdir(d): return []
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith('.csv') and (_M_of_file(f) is None or _M_of_file(f) >= M_MIN)]

def read_dir(d):
    out = []
    for p in row_files(d):
        for r in E.read_rows(p):
            if E._x(r, 'M', -1) >= M_MIN and E._x(r, 'Nt', 0.0) > 0: out.append(r)     # fixed-dt rungs only
    return out

def _key(group, r): return (group, str(r.get('family')), PP._setting_of(r), int(E._x(r, 'M', -1)), int(E._x(r, 'Nt', 0)))

def new_table(group, rows):
    t = []
    for r in rows:
        x = {k: r.get(k, '') for k in ROW_COLS}
        x.update(group=group, setting=PP._setting_of(r), M=int(E._x(r, 'M', -1)), Nt=int(E._x(r, 'Nt', 0)))
        if r.get('Cmeas_def') != LEDGER_DEF:
            x['Cmeas'] = math.nan; x['Cmeas_source'] = f"not ledger_v1 (Cmeas_def={r.get('Cmeas_def')!r}): not a new-convention cost"
        t.append(x)
    t.sort(key=lambda x: (str(x['family']), str(x['setting']), x['M'], x['Nt'], str(x['scheme'])))
    return t

def old_currency(r):
    """(column-name currency tag, value) of an OLD row's cost. The old rows (pre-ledger) carry no Cmeas: their cost is costm
    (== cost), the DECLARED-count cost -> 'costm_old_declared'. A Cmeas with its definition is used when one exists. The tag
    is never a bare declared name (the guard checks exact names)."""
    d = r.get('Cmeas_def')
    if _fin(E._x(r, 'Cmeas')): return f"Cmeas_old_{_safe(d) if d else 'nodef'}", E._x(r, 'Cmeas')
    if _fin(E._x(r, 'costm')): return 'costm_old_declared', E._x(r, 'costm')
    if _fin(E._x(r, 'cost')): return 'costm_old_declared', E._x(r, 'cost')          # costm == cost on the old rows
    return 'old_cost_none', math.nan

def old_wall_tag(r):
    n = r.get('n_repeats'); n = int(n) if isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n) else None
    return f'wall_old_{n}run' if n else 'wall_old'

def ratio_table(group, new_rows, old_rows):
    N = {}; O = {}
    for r in new_rows: N.setdefault(_key(group, r), {})[str(r.get('scheme'))] = r
    for r in old_rows: O.setdefault(_key(group, r), {})[str(r.get('scheme'))] = r
    out = []
    for k in sorted(N, key=lambda k: (k[1], k[2], k[3], k[4])):
        g, fam, st, M, Nt = k; c = N[k]; ml = c.get(ML); x = dict(group=g, family=fam, setting=st, M=M, Nt=Nt)
        x['err_ML'] = E._x(ml, 'err') if ml else math.nan; x['stable_ML'] = ml.get('stable') if ml else ''
        reasons = []
        for den, tag in ((SAME, 'samenode'), (COMP, 'rHEM3')):
            d = c.get(den)
            x[f'err_{tag}'] = E._x(d, 'err') if d else math.nan; x[f'stable_{tag}'] = d.get('stable') if d else ''
            for col in ('Cmeas', 'wall'):
                a = E._x(ml, col) if ml else math.nan; b = E._x(d, col) if d else math.nan
                if col == 'Cmeas':
                    if ml is not None and ml.get('Cmeas_def') != LEDGER_DEF: a = math.nan
                    if d is not None and d.get('Cmeas_def') != LEDGER_DEF: b = math.nan
                x[f'{col}_ML'] = a; x[f'{col}_{tag}'] = b; x[f'{col}_rule'] = LEDGER_DEF if col == 'Cmeas' else str((ml or d or {}).get('wall_rule', ''))
                ok = _fin(a) and _fin(b) and b > 0
                x[f'{col}_ratio_ML_over_{tag}'] = a / b if ok else math.nan
                if not ok:
                    why = f'no {ML} row' if ml is None else (f'no {den} row' if d is None else f'{col} missing/non-finite ({ML}={a}, {den}={b})')
                    reasons.append(f'{col} vs {den}: {why}')
        # old rows side by side (old currency named in the column)
        oc = O.get(k, {}); oml = oc.get(ML); osa = oc.get(SAME)
        if oml is None or osa is None:
            reasons.append('old: ' + (f'no old {ML} row' if oml is None else f'no old {SAME} row'))
        else:
            ca, va = old_currency(oml); cb, vb = old_currency(osa)
            if ca != cb: reasons.append(f'old: currencies differ ({ca} vs {cb}); no old cost ratio')
            else:
                x[f'{ca}_ML'] = va; x[f'{ca}_samenode'] = vb
                x[f'{ca}_ratio_ML_over_samenode'] = va / vb if (_fin(va) and _fin(vb) and vb > 0) else math.nan
            wa, wb = E._x(oml, 'wall'), E._x(osa, 'wall'); wt = old_wall_tag(oml)
            if old_wall_tag(osa) != wt: wt = 'wall_old_mixedruns'
            x[f'{wt}_ML'] = wa; x[f'{wt}_samenode'] = wb
            x[f'{wt}_ratio_ML_over_samenode'] = wa / wb if (_fin(wa) and _fin(wb) and wb > 0) else math.nan
        x['reason'] = '; '.join(reasons)
        out.append(x)
    return out

def _fmt(v):
    if isinstance(v, float): return '' if not math.isfinite(v) else f'{v:.4g}'
    return '' if v is None else str(v)

def write_md(path, t):
    cols = []
    for r in t:
        for kk in r:
            if kk not in cols: cols.append(kk)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
        for r in t: fh.write('| ' + ' | '.join(_fmt(r.get(c, '')).replace('|', '/') for c in cols) + ' |\n')

def _color(m, i): return PP.HUE.get(m, plt.cm.tab10(i % 10))

def fig_order(cells, odir):
    """error at T vs dt per (family, setting, M), one line per scheme over its stable rungs (no cost involved)"""
    files = []; G = {}
    for c in cells: G.setdefault((str(c['family']), str(c['setting']), c['M']), []).append(c)
    for (fam, st, M), g in sorted(G.items()):
        fig, ax = plt.subplots(figsize=(5.2, 3.8)); ms = sorted({str(c['method']) for c in g}); any_ = False
        for i, m in enumerate(ms):
            h = sorted([c for c in g if str(c['method']) == m and c['stable'] and not c['rejected_regime'] and _fin(c['err']) and c['err'] > 0
                        and _fin(E._x(c, 'dt'))], key=lambda c: E._x(c, 'dt'))
            if h: ax.loglog([E._x(c, 'dt') for c in h], [c['err'] for c in h], marker='o', ms=3.5, lw=1.0, color=_color(m, i), label=m); any_ = True
        if not any_: plt.close(fig); continue
        ax.set_xlabel(r'$\Delta t$'); ax.set_ylabel(r'$\|u_{N}-u(T)\|_2/\|u(T)\|_2$'); ax.grid(True, which='both', lw=0.3, alpha=0.5)
        ax.legend(fontsize=6.5, loc='best'); fig.tight_layout()
        files += _save(fig, odir, f'order_{_safe(f"{fam}__{st}")}')
    return files

def fig_order_stability(order, stab, odir):
    """observed order and dt_max_stable vs M per scheme, per (family, setting without __N<M>), from the cost_v1 tables"""
    files = []; base = lambda st: re.sub(r'__N\d+', '', str(st)); G = {}
    for r in order: G.setdefault((str(r['family']), base(r['setting'])), {}).setdefault('o', []).append(r)
    for r in stab: G.setdefault((str(r['family']), base(r['setting'])), {}).setdefault('s', []).append(r)
    for (fam, st), d in sorted(G.items()):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4)); ms = sorted({str(r['method']) for v in d.values() for r in v}); any_ = False
        for ax, key, col, lab in ((axes[0], 'o', 'order', r'observed order $p$'), (axes[1], 's', 'dt_max_stable', r'$\Delta t_{\max}$ (stable)')):
            for i, m in enumerate(ms):
                pts = sorted([(int(r['M']), E._x(r, col)) for r in d.get(key, []) if str(r['method']) == m and _fin(E._x(r, col))])
                if pts: ax.plot([p[0] for p in pts], [p[1] for p in pts], marker='o', ms=3.5, lw=1.0, color=_color(m, i), label=m); any_ = True
            ax.set_xscale('log', base=2); ax.set_xlabel(r'$M$'); ax.set_ylabel(lab); ax.grid(True, which='both', lw=0.3, alpha=0.5)
        axes[1].set_yscale('log'); axes[0].ticklabel_format(axis='y', useOffset=False)
        if not any_: plt.close(fig); continue
        axes[0].legend(fontsize=6.5, loc='best'); fig.tight_layout()
        files += _save(fig, odir, f'order_stability_{_safe(f"{fam}__{st}")}')
    return files

def _save(fig, odir, stem):
    fs = []
    for ext in ('png', 'pdf'):
        d = os.path.join(odir[ext]); os.makedirs(d, exist_ok=True); p = os.path.join(d, f'{stem}.{ext}'); fig.savefig(p, dpi=150); fs.append(p)
    plt.close(fig); return fs

def _write_csv(path, t, name):
    check_no_declared(name, t); os.makedirs(os.path.dirname(path), exist_ok=True); E._write_table(path, t); return path

def summarize_group(group, out, old_root=None):
    if group in EXCLUDED_GROUPS: raise ValueError(f'{group}: excluded (adaptive; later)')
    odir = {ext: os.path.join(out, ext, group) for ext in ('csv', 'json', 'png', 'pdf', 'md')}
    new_dir = paths.rows_dir(group, root=os.path.join(out, 'results'))
    files = row_files(new_dir); new_rows = read_dir(new_dir)
    old_rows = read_dir(paths.rows_dir(group, root=old_root)) if old_root else []
    written = []
    if not new_rows:
        print(f'{group}: no new rows in {new_dir}', flush=True)
    else:
        # (1) perf plots + cost_v1 tables, staged then moved by extension into OUT/<ext>/<group>/
        stage = os.path.join(out, '_stage_cost_v1', group)
        if os.path.isdir(stage): shutil.rmtree(stage)
        res = PP.plot_cost_v1(files, stage)
        for f in res['files']:
            ext = os.path.splitext(f)[1].lstrip('.'); os.makedirs(odir[ext], exist_ok=True)
            dst = os.path.join(odir[ext], os.path.basename(f)); os.replace(f, dst); written.append(dst)
        shutil.rmtree(stage, ignore_errors=True)
        T = res['tables']
        for name, t in T.items(): check_no_declared(f'cost_v1_{name}', t)
        written += fig_order(T['cells'], odir)
        written += fig_order_stability(T['order'], T['stability'], odir)
        # (2) tables
        written.append(_write_csv(os.path.join(odir['csv'], 'all_rows.csv'), new_table(group, new_rows), 'all_rows'))
        rt = ratio_table(group, new_rows, old_rows)
        written.append(_write_csv(os.path.join(odir['csv'], 'ratio_v2_vs_rHEM3.csv'), rt, 'ratio_v2_vs_rHEM3'))
        p = os.path.join(odir['md'], 'ratio_v2_vs_rHEM3.md'); write_md(p, rt); written.append(p)
    os.makedirs(odir['json'], exist_ok=True); p = os.path.join(odir['json'], 'summary.json')
    with open(p, 'w', newline='\n') as fh:
        json.dump(dict(group=group, new_rows_dir=new_dir, n_new_rows=len(new_rows), old_root=old_root, n_old_rows_M512=len(old_rows),
                       M_min=M_MIN, files=written), fh, indent=1)
    written.append(p)
    print(f'{group}: {len(new_rows)} new rows, {len(old_rows)} old rows (M >= {M_MIN}), {len(written)} files', flush=True)
    return written

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True); ap.add_argument('--old-root', default=None)
    ap.add_argument('--groups', default=','.join(DEFAULT_GROUPS))
    a = ap.parse_args(argv)
    gs = [g.strip() for g in a.groups.split(',') if g.strip()]
    bad = [g for g in gs if g in EXCLUDED_GROUPS]
    if bad: raise SystemExit(f'groups {bad} excluded (adaptive)')
    if a.old_root and os.path.abspath(a.old_root) == os.path.abspath(os.path.join(a.out, 'results')):
        raise SystemExit('--old-root equals OUT/results: the old rows and the new rows must differ')
    for g in gs: summarize_group(g, a.out, a.old_root)

if __name__ == '__main__':
    main()
