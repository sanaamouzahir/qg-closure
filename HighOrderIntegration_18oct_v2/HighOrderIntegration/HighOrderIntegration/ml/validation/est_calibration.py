"""ml/validation/est_calibration.py — ML-2b (19 Oct): calibration of learned error estimates per (family, M, Nt) on a split.

  python -m HighOrderIntegration.ml.validation.est_calibration <split> --estimator a[,b,...] [--base estimator3_v2] [--out NAME.csv]

Features and targets come from the trainer's own code path, train_estimator.build(cell_records, ewom=0.3) (lesson L004:
one definition of the target), applied per (family, M, Nt) cell. For every record r = log10(e_hat / e), with
e_hat = e_bound * 10**min(0, net) (the scheme's clipped form, rhem3.py) and e = e_sharp. Per cell and estimator:
  rms_log      sqrt(mean r^2)
  max_log      max |r|
  worst_under  min r          (most negative = deepest underestimate; 0 if none)
  worst_over   max r
  under_rate   share of records with r < 0 (e_hat < e)
  bound_under  share with e_sharp > e_bound. The clip min(0, .) forces an underestimate there whatever the net. Theory
               gives |E^-1| <= 1 on the left half-plane, so this should be ~0: a nonzero value is a contradiction to
               reconcile before any verdict (lesson 3), not a property to report.
  count, skipped  (records build() drops + non-finite net outputs; never averaged in)
--base NAME adds, for every other estimator, the ML-2b calibration rule per cell against NAME: under_rate <= base,
|worst_under| <= base, rms_log <= 1.25 x base (columns calib_ok__<base>, and the failing parts in calib_why__<base>).
Full table, one row per (estimator, family, M, Nt), never pooled. Written to results/<stage>/csv/est_calibration/ and the
same table as markdown under results/<stage>/md/est_calibration/ (stage from paths.stage_of_split; R7)."""
import os, sys, csv, collections, numpy as np
from ... import paths
from ..training import datasets
from ..training.train_estimator import build
from .evaluate import load_net, _key

COLS = ('rms_log', 'max_log', 'worst_under', 'worst_over', 'under_rate', 'bound_under', 'count', 'skipped')
RMS_CAP = 1.25

def cells(recs):
    """{(family, M, Nt): [records]}"""
    C = collections.defaultdict(list)
    for r in recs: C[_key(r)].append(r)
    return dict(sorted(C.items()))

def log_ratios(name, recs, ewom=0.3):
    """{(family, M, Nt): (r, y, skipped)}: y = build()'s target log10(e_sharp / e_bound), r = min(0, net) - y"""
    net, meta = load_net(name); out = {}
    for k, cr in cells(recs).items():
        X, Y = build(cr, ewom=ewom); skipped = len(cr) - len(X)
        if len(X) == 0: out[k] = (np.zeros(0), np.zeros(0), skipped); continue
        p = np.minimum(0.0, net.forward((X - meta['mu']) / meta['sd'])[:, 0]); y = Y[:, 0]; ok = np.isfinite(p)
        out[k] = (p[ok] - y[ok], y[ok], skipped + int((~ok).sum()))
    return out

def summarise(r, y, skipped):
    """the COLS of one cell from its log-ratios r and targets y"""
    if len(r) == 0: return dict(zip(COLS, [float('nan')] * 6 + [0, int(skipped)]))
    return dict(rms_log=float(np.sqrt(np.mean(r * r))), max_log=float(np.abs(r).max()), worst_under=float(min(0.0, r.min())),
                worst_over=float(r.max()), under_rate=float(np.mean(r < 0)), bound_under=float(np.mean(y > 0)), count=int(len(r)), skipped=int(skipped))

def calib_rule(a, b):
    """(ok, why) of the ML-2b calibration rule, arm cell a vs base cell b"""
    vals = [a[k] for k in ('under_rate', 'worst_under', 'rms_log')] + [b[k] for k in ('under_rate', 'worst_under', 'rms_log')]
    if not all(np.isfinite(vals)): return False, 'non-finite cell'
    why = []
    if a['under_rate'] > b['under_rate']: why.append('under_rate')
    if abs(a['worst_under']) > abs(b['worst_under']): why.append('worst_under')
    if a['rms_log'] > RMS_CAP * b['rms_log']: why.append(f'rms>{RMS_CAP}x')
    return not why, ';'.join(why)

def calibration(names, recs, base=None):
    rows = []; per = {}
    for name in names:
        for (fam, M, Nt), (r, y, sk) in log_ratios(name, recs).items():
            row = dict(estimator=name, family=fam, M=M, Nt=Nt, **summarise(r, y, sk)); rows.append(row); per[(name, fam, M, Nt)] = row
    if base:
        for row in rows:
            if row['estimator'] == base: continue
            b = per.get((base, row['family'], row['M'], row['Nt']))
            ok, why = (False, 'base cell missing') if b is None else calib_rule(row, b)
            row[f'calib_ok__{base}'] = ok; row[f'calib_why__{base}'] = why
    return rows

def to_markdown(rows, split, base=None):
    extra = [f'calib_ok__{base}', f'calib_why__{base}'] if base else []
    head = ['estimator', 'family', 'M', 'Nt', 'rms log10(e_hat/e)', 'max abs', 'worst under', 'worst over', 'under rate', 'bound-forced under', 'count', 'skipped'] + extra
    L = [f'Estimator calibration on {split}: r = log10(e_hat/e), e_hat clipped as in the scheme; one row per (estimator, family, M, Nt). '
         'bound-forced under should be ~0 (|E^-1| <= 1); a nonzero value is a contradiction to reconcile, not a result.', '',
         '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    f = lambda v: 'nan' if not np.isfinite(v) else f'{v:.3f}'
    for r in rows:
        c = [r['estimator'], r['family'], r['M'], r['Nt']] + [f(r[k]) for k in COLS[:6]] + [r['count'], r['skipped']] + [r.get(k, '') for k in extra]
        L.append('| ' + ' | '.join(str(x) for x in c) + ' |')
    return '\n'.join(L) + '\n'

def write(rows, split, names, out=None, base=None):
    stage = paths.stage_of_split(split); stem = f"{split.replace(',', '+')}__{'+'.join(names)}"
    if not out or not os.path.dirname(out): out = paths.results_file(stage, out or stem + '.csv', 'est_calibration')
    keys = ['split'] + list(dict.fromkeys(k for r in rows for k in r))
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow(dict(split=split, **r))
    md = paths.results_file(stage, os.path.splitext(os.path.basename(out))[0] + '.md', 'est_calibration')
    with open(md, 'w', encoding='utf-8') as fh: fh.write(to_markdown(rows, split, base))
    return out, md

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k: a[a.index(k) + 1] if k in a else None
    if not a or not opt('--estimator'): raise SystemExit(__doc__)
    split, names, base = a[0], opt('--estimator').split(','), opt('--base')
    if base and base not in names: names = [base] + names
    recs = datasets.clean(datasets.load_many(split, role='eval'))
    rows = calibration(names, recs, base)
    print(to_markdown(rows, split, base), end='')
    print('wrote', *write(rows, split, names, opt('--out'), base))
