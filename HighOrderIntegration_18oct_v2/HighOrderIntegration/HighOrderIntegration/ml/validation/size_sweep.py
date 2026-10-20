"""ml/validation/size_sweep.py — ML round 2, lane ML-1d: accuracy vs MACs of the predictor size sweep, per (family, M, Nt).

Input: the per-net CSVs of evaluate.py on the split (one run per net, `evaluate <split> --predictor <name>`), which carry
the adopted predictor metric (Sanaa R16, predmetric.py): q = ||u_ML - u_1|| / (0.1 e_prev), columns tolq_med, tolq_p95,
tolq_frac_lt1 (= zero-correction fraction), tolq_n, ... The MACs per point of each net come from the ACTUAL network in its
weights file (Net.macs_per_point() of the stack built from the saved parameter shapes, which must equal the stored
meta['macs_per_point'], itself measured on the traced forward pass at training time; R13). Beside it the table shows the
FULL per-step n_MAC per point the scheme charges (rhem3: predictor macs_per_point * n + estimator MLP MACs + the 12 n
estimator-FFT allowance), i.e. pred + (est + 12 M) / M in a cell of resolution M (195.25 / 81.25 / 41.25 / 25.25 at
M = 128 with the 416-MAC estimator); the estimator MACs come from its actual network (Net.macs()).

Rule (ML2_SPEC §1, ML-1d): keep the smallest net within 10 % of the best on the tolerance-relative measure. Applied per
cell on the median q (lower is better): a net passes a cell iff med_q <= (1 + tol) * min over nets of med_q in that cell;
a net with no q in a cell where another net has one fails that cell; cells where no net has a q are listed as not
rankable. The arm pick = the smallest net (by measured MACs) that passes EVERY rankable cell; the per-cell smallest
passing net is reported too. The full per-cell table comes first; counts over cells appear only as a footnote.

  python -m HighOrderIntegration.ml.validation.size_sweep [--split val] [--nets a,b,...] [--tol 0.10] [--estimator estimator3_v2]
Writes results/validation/{csv,md,json}/size_sweep/<split>__size_sweep.{csv,md,json} (R7)."""
import os, sys, csv, json, math
from ... import paths

NETS = ('predictor3_v2', 'predictor3_v2_tiny2', 'predictor3_v2_s24', 'predictor3_v2_s8')     # s180 = the v2 net
ARMS = {'predictor3_v2': 'SANAA5-ML-s180', 'predictor3_v2_tiny2': 'SANAA5-ML-s60', 'predictor3_v2_s24': 'SANAA5-ML-s24', 'predictor3_v2_s8': 'SANAA5-ML-s8'}
TOL = 0.10
ESTIMATOR = 'estimator3_v2'          # the arms' estimator (registry SANAA5-ML-s*)
EST_FFT_PER_POINT = 12               # rhem3's per-step estimator-FFT allowance, 12 * n MACs (rhem3.py: meta['macs'] + 12 * alpha.size)
COLS = ('tolq_med', 'tolq_p95', 'tolq_frac_lt1', 'tolq_n', 'tolq_n_no_eprev', 'tolq_n_excl_00', 'tolq_max_start', 'tolq_max_later')

def eval_csv(split, name):
    """the file evaluate.py writes for `evaluate <split> --predictor <name>` (default --out)"""
    return paths.results_file(paths.stage_of_split(split), f"{split.replace(',', '+')}__-__{name}.csv", 'eval', make=False)

def _f(v):
    try: return float(v)
    except (TypeError, ValueError): return math.nan

def read_eval(path):
    """{(family, M, Nt): {col: float}} from an evaluate.py CSV (predictor rows); refuses a CSV without the R16 columns"""
    with open(path, newline='') as fh: rows = [r for r in csv.DictReader(fh) if r.get('kind') == 'predictor']
    if not rows: raise SystemExit(f'{path}: no predictor rows')
    miss = [c for c in COLS if c not in rows[0]]
    if miss: raise SystemExit(f'{path}: no R16 metric columns {miss} (evaluate.py predates predmetric.py; re-run it on the current code)')
    return {(r['family'], int(r['M']), int(r['Nt'])): {c: _f(r[c]) for c in COLS} for r in rows}

def net_macs(name):
    """MACs per point of the actual network in models/<name>/weights.pkl (checked against the stored meta)"""
    from .evaluate import load_net
    net, meta = load_net(name); m = net.macs_per_point()
    if meta.get('macs_per_point') != m: raise SystemExit(f'{name}: meta macs_per_point {meta.get("macs_per_point")} != network {m}')
    return int(m)

def est_macs(name):
    """MACs per inference of the actual estimator network in models/<name>/weights.pkl (checked against meta['macs'])"""
    from .evaluate import load_net
    net, meta = load_net(name); m = net.macs()
    if meta.get('macs') != m: raise SystemExit(f'{name}: meta macs {meta.get("macs")} != network {m}')
    return int(m)

def full_macs(pred, est, M):
    """per-step n_MAC per point the scheme charges on a grid of M points: predictor + (estimator MLP + 12 M) / M"""
    return pred + (est + EST_FFT_PER_POINT * M) / M

def select(cells, macs, tol=TOL):
    """cells: {key: {net: med_q (nan = no q)}}, macs: {net: MACs/pt}. Returns (per-cell dict, pick, failing cells per net)."""
    order = sorted(macs, key=lambda n: (macs[n], n)); per = {}; fails = {n: [] for n in order}
    for key in sorted(cells):
        q = cells[key]; ok = {n: q.get(n, math.nan) for n in order}; fin = [v for v in ok.values() if math.isfinite(v)]
        if not fin: per[key] = dict(best=math.nan, passing=[], smallest=None, rankable=False); continue
        best = min(fin); passing = [n for n in order if math.isfinite(ok[n]) and ok[n] <= (1.0 + tol) * best]
        for n in order:
            if n not in passing: fails[n].append(key)
        per[key] = dict(best=best, passing=passing, smallest=passing[0], rankable=True)
    pick = next((n for n in order if not fails[n]), None)
    return per, pick, fails

def main(split='val', nets=NETS, tol=TOL, estimator=ESTIMATOR):
    data = {n: read_eval(eval_csv(split, n)) for n in nets}; macs = {n: net_macs(n) for n in nets}; em = est_macs(estimator)
    keys = sorted(set(k for d in data.values() for k in d))
    cells = {k: {n: data[n].get(k, {}).get('tolq_med', math.nan) for n in nets} for k in keys}
    per, pick, fails = select(cells, macs, tol); order = sorted(nets, key=lambda n: (macs[n], n))
    rows = []
    for k in keys:
        for n in order:
            d = data[n].get(k, {c: math.nan for c in COLS}); b = per[k]['best']
            rows.append(dict(split=split, family=k[0], M=k[1], Nt=k[2], net=n, arm=ARMS.get(n, ''), macs_per_point=macs[n],
                             full_step_macs_per_point=full_macs(macs[n], em, k[1]), **d,
                             best_med_in_cell=b, ratio_to_best=d['tolq_med'] / b if (math.isfinite(b) and b > 0) else math.nan,
                             within_tol=n in per[k]['passing'], smallest_within_in_cell=per[k]['smallest'] or ''))
    base = f"{split.replace(',', '+')}__size_sweep"; st = paths.stage_of_split(split)
    out_csv = paths.results_file(st, base + '.csv', 'size_sweep')
    with open(out_csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); [w.writerow(r) for r in rows]
    L = [f'# Predictor size sweep (ML-1d) on {split}: q = ||u_ML - u_1|| / (0.1 e_prev) per (family, M, Nt)', '',
         f'Rule: keep the smallest net with median q <= {1 + tol:.2f} x the best median q of the cell, in every cell. '
         'zc = fraction of records with q < 1 (zero-correction steps). pred = predictor MACs/pt of the actual network; '
         f'full = the per-step n_MAC per point charged by the scheme = pred + ({em} estimator MACs + {EST_FFT_PER_POINT} M) / M ({estimator}).', '',
         '| family | M | Nt | ' + ' | '.join(f'{n} (pred {macs[n]} MAC/pt) full / med / p95 / zc / n' for n in order) + ' | smallest within |', '|' + '---|' * (4 + len(order))]
    for k in keys:
        c = []
        for n in order:
            d = data[n].get(k)
            c.append('-' if d is None else f"{full_macs(macs[n], em, k[1]):.2f} / {d['tolq_med']:.3g} / {d['tolq_p95']:.3g} / {d['tolq_frac_lt1']:.2f} / {int(d['tolq_n']) if math.isfinite(d['tolq_n']) else 0}" + ('' if n in per[k]['passing'] else ' x'))
        L.append(f'| {k[0]} | {k[1]} | {k[2]} | ' + ' | '.join(c) + f" | {per[k]['smallest'] or 'not rankable'} |")
    L += ['', f'Pick: {pick} ({ARMS.get(pick, "")}, predictor {macs[pick]} MACs/pt; full per step {full_macs(macs[pick], em, 128):.2f}/pt at M = 128)' if pick else 'Pick: none passes every cell (the smallest per cell is in the last column).', '',
          'Footnote (counts over cells, after the full table): ' + '; '.join(f'{n}: fails {len(fails[n])} of {sum(p["rankable"] for p in per.values())} rankable cells' for n in order)]
    out_md = paths.results_file(st, base + '.md', 'size_sweep')
    with open(out_md, 'w', encoding='utf-8') as fh: fh.write('\n'.join(L) + '\n')
    out_js = paths.results_file(st, base + '.json', 'size_sweep')
    with open(out_js, 'w') as fh:
        json.dump(dict(split=split, tol=tol, nets=list(order), macs_per_point=macs, estimator=estimator, estimator_macs=em,
                       full_step_macs_per_point_M128={n: full_macs(macs[n], em, 128) for n in order}, pick=pick, pick_arm=ARMS.get(pick),
                       failing_cells={n: [list(k) for k in fails[n]] for n in order},
                       not_rankable=[list(k) for k in keys if not per[k]['rankable']]), fh, indent=1)
    print('\n'.join(L)); print('wrote', out_csv, out_md, out_js)
    return pick

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    main(opt('--split', 'val'), tuple(opt('--nets', ','.join(NETS)).split(',')), float(opt('--tol', TOL)), opt('--estimator', ESTIMATOR))
