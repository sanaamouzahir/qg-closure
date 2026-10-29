"""ml3d/g7/nn13_validate.py -- the a-priori validation stage of NN1 / NN3 under the g7 port (spec NN1_NN3_3d_g7port_spec.md
v1, item 2.4): per (split, lane, case, rung = dt) and per (split, lane, case, rung, time third) -- never pooled only (rule
18); a pooled line only as a footnote after the full table.  The records, inputs and targets are the trainer's own
(nn13_train.build / inputs: L004 reuse); the net is called through its run-time entry point (Net3D.infer).
NN1 per record: rho = |u^0 - u*|_w / |u_R - u*|_w (u^0 = u_R + s g; 1 = the rational start), log rho^2 (the loss), and the
  a-priori passes saved = log(rho) / log(q_geo) (q_geo = the geometric mean of the step's measured pass rates in the run that
  recorded it; only where 0 < q_geo < 1).  Cell: n, rho median / p10 / p90, mean log rho^2, share rho < 1, passes saved
  median / p90, crate unmeasured, steps redone by sub-steps.
NN3 per row: y = log10(e_sharp / eb), y_hat (raw net), the applied y_a = min(0, y_hat) (e = eb 10^y_a at run time).  Cell:
  n, rms(y_hat - y), rms(y_a - y), share y_hat < y and share y_a < y (UNDER-estimate of the error: the dangerous side),
  median(y_a - y), rms(y) (the zero net, e = e_bound).
Gate (pre-registered): the table complete and finite, the model beats the zero net on its validation functional (manifest
best_val < zero_net_val), and on the val split pooled: NN1 median rho < 1; NN3 rms(y_a - y) < rms(y).
  python -B -m ml3d.g7.nn13_validate --kind n1|n3 --root DATA --model DIR --lanes base[,n1loop] --splits val --also train
         --out OUT.json"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)


def _pc(v, q):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return float(np.percentile(v, q)) if v else None


def _rows(kind, net, m, root, lanes, sp):
    from ml3d.g7 import nn13_train as NT
    ds = NT.build(kind, root, lanes, sp)
    if not ds['n']:
        return []
    norm = m['consts'] if kind == 'n1' else [m['mu'], m['sd']]
    A = NT.inputs(kind, ds, norm)
    out = []
    if kind == 'n1':
        X, C, Y, SW, DEN = A
        for i in range(ds['n']):
            g = np.asarray(net.infer(X[i], C[i]), dtype=np.float64)
            sw = SW[i].astype(np.float64)[:, None]
            e = (g - Y[i].astype(np.float64)).reshape(5, -1)
            y = Y[i].astype(np.float64).reshape(5, -1)
            r2 = float(np.sum(sw ** 2 * e ** 2)) / max(float(np.sum(sw ** 2 * y ** 2)), 1e-300)
            rho = math.sqrt(r2)
            rw = ds['rows'][i]
            qg = rw.get('q_geo')
            saved = (math.log(rho) / math.log(qg)) if (qg is not None and 0.0 < qg < 1.0 and rho > 0) else None
            out.append(dict(rw, split=sp, rho=rho, logrho2=math.log(r2 + 1e-30), passes_saved=saved))
        return out
    Z, Y = A
    for i in range(ds['n']):
        yh = float(np.asarray(net.infer(Z[i])).reshape(-1)[0])
        y = float(Y[i, 0])
        ya = min(0.0, yh) if math.isfinite(yh) else 0.0         # the run-time rule (nn13_scheme.GuardedNet: non-finite -> 0)
        out.append(dict(ds['rows'][i], split=sp, y=y, y_hat=yh, y_applied=ya, finite=math.isfinite(yh)))
    return out


def _cell(kind, rs):
    c = dict(n=len(rs))
    if kind == 'n1':
        rho = [r['rho'] for r in rs]
        c.update(rho_median=_pc(rho, 50), rho_p10=_pc(rho, 10), rho_p90=_pc(rho, 90),
                 mean_logrho2=float(np.mean([r['logrho2'] for r in rs])), share_rho_below_1=float(np.mean([x < 1 for x in rho])),
                 passes_saved_median=_pc([r['passes_saved'] for r in rs], 50),
                 passes_saved_p90=_pc([r['passes_saved'] for r in rs], 90),
                 n_passes_saved=sum(1 for r in rs if r['passes_saved'] is not None),
                 crate_unmeasured=sum(1 for r in rs if not r.get('crate_measured')),
                 formula_fallback=sum(1 for r in rs if not r.get('formula_ok')))
    else:
        e = np.array([r['y_hat'] - r['y'] for r in rs])
        ea = np.array([r['y_applied'] - r['y'] for r in rs])
        c.update(rms_err=float(np.sqrt(np.mean(e ** 2))), rms_err_applied=float(np.sqrt(np.mean(ea ** 2))),
                 share_under=float(np.mean([r['y_hat'] < r['y'] for r in rs])),
                 share_under_applied=float(np.mean([r['y_applied'] < r['y'] for r in rs])),
                 median_err_applied=float(np.median(ea)), rms_y=float(np.sqrt(np.mean([r['y'] ** 2 for r in rs]))),
                 n_nonfinite=sum(1 for r in rs if not r['finite']), n_first=sum(1 for r in rs if r.get('first')))
    return c


def run(kind, root, model, lanes, splits, out, also=('train',)):
    from ml3d import models3d as M3
    m = M3.load_manifest(model)
    if m.get('complete') is not True or m.get('nn13_kind') != kind:
        raise SystemExit('REFUSED: %s is not a complete %s model' % (model, kind))
    net = M3.load_net(model)
    rows = []
    for sp in list(splits) + [s for s in also if s not in splits]:
        rows += _rows(kind, net, m, root, lanes, sp)
    groups, groups3 = {}, {}
    for r in rows:
        groups.setdefault((r['split'], r['lane'], r['case'], r['label'], r['run_dt']), []).append(r)
        groups3.setdefault((r['split'], r['lane'], r['case'], r['label'], r['run_dt'], r.get('third')), []).append(r)
    table = [dict(split=k[0], lane=k[1], case=k[2], rung=k[3], dt=k[4], **_cell(kind, v)) for k, v in sorted(groups.items())]
    table3 = [dict(split=k[0], lane=k[1], case=k[2], rung=k[3], dt=k[4], third=k[5], **_cell(kind, v))
              for k, v in sorted(groups3.items(), key=lambda kv: tuple(str(x) for x in kv[0]))]
    num = [v for t in table for k, v in t.items() if isinstance(v, float)]
    finite = bool(table) and all(math.isfinite(v) for v in num)
    zv = m.get('zero_net_val')                           # L026: a missing value fails, never defaults to pass
    beats_zero = zv is not None and math.isfinite(float(zv)) and float(m['best_val']) < float(zv)
    n_nonfinite = sum(1 for r in rows if not math.isfinite(r['rho'] if kind == 'n1' else r['y_hat']))
    finite = finite and n_nonfinite == 0
    val = [r for r in rows if r['split'] in splits]
    pooled = _cell(kind, val) if val else {}
    if kind == 'n1':
        crit = bool(val) and pooled['rho_median'] is not None and pooled['rho_median'] < 1.0
        crit_txt = 'val median rho %s < 1' % pooled.get('rho_median')
    else:
        crit = bool(val) and pooled['rms_err_applied'] < pooled['rms_y']
        crit_txt = 'val rms(y_a - y) %s < rms(y) %s' % (pooled.get('rms_err_applied'), pooled.get('rms_y'))
    ok = finite and beats_zero and crit
    # per-cell flags (rule 18: the verdict is per cell; the gate itself is the pooled criterion, design 5 -- open): a val cell
    # with rho median >= 1 (NN1) or rms(y_a - y) >= rms(y) (NN3) is LISTED in the report and the md, never hidden
    bad_cells = [t for t in table if t['split'] in splits and (
        (kind == 'n1' and (t['rho_median'] is None or t['rho_median'] >= 1.0)) or
        (kind == 'n3' and not t['rms_err_applied'] < t['rms_y']))]
    rep = dict(kind=kind, model=model, lanes=list(lanes), splits=list(splits), also=list(also), cells=table,
               n_nonfinite_records=n_nonfinite, val_cells_worse_than_zero_net=[
                   dict(case=t['case'], lane=t['lane'], rung=t['rung'], n=t['n']) for t in bad_cells],
               cells_by_third=table3, n_records=len(rows), best_val=m['best_val'], zero_net_val=m.get('zero_net_val'),
               beats_zero_net=beats_zero, finite=finite, criterion=crit_txt, criterion_ok=crit, ok=ok,
               pooled_val_footnote=pooled)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + '.tmp', 'w') as fh:
        json.dump(rep, fh, indent=1)
    os.replace(out + '.tmp', out)
    md = ['# A-priori validation: %s (%s)' % (os.path.basename(model), kind), '']
    if kind == 'n1':
        md += ['Per (split, lane, case, rung). rho = |u^0 - u*|_w / |u_R - u*|_w (1 = the rational start); passes saved = '
               'log rho / log q_geo (a-priori).', '',
               '| split | lane | case | rung | dt | n | rho median | rho p10 | rho p90 | share rho < 1 | mean log rho^2 | '
               'passes saved median |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for t in table:
            md.append('| %s | %s | %s | %s | %.4g | %d | %.3g | %.3g | %.3g | %.2f | %.3g | %s |' % (
                t['split'], t['lane'], t['case'], t['rung'], t['dt'], t['n'], t['rho_median'], t['rho_p10'], t['rho_p90'],
                t['share_rho_below_1'], t['mean_logrho2'],
                'n/a' if t['passes_saved_median'] is None else '%.2f' % t['passes_saved_median']))
    else:
        md += ['Per (split, lane, case, rung). y = log10(e_sharp / e_bound); y_a = min(0, y_hat) (the applied value); under = '
               'the estimate below the exact error (the dangerous side).', '',
               '| split | lane | case | rung | dt | n | rms(y_hat - y) | rms(y_a - y) | share y_hat < y | share y_a < y | '
               'median(y_a - y) | rms(y) |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for t in table:
            md.append('| %s | %s | %s | %s | %.4g | %d | %.3g | %.3g | %.2f | %.2f | %.3g | %.3g |' % (
                t['split'], t['lane'], t['case'], t['rung'], t['dt'], t['n'], t['rms_err'], t['rms_err_applied'],
                t['share_under'], t['share_under_applied'], t['median_err_applied'], t['rms_y']))
    md += ['', 'Gate: complete and finite = %s; best val %.4g vs zero net %s; %s -> %s.' % (
        finite, float(m['best_val']), 'MISSING (fails)' if zv is None else '%.4g' % float(zv), crit_txt,
        'PASS' if ok else 'FAIL'),
        '', 'Val cells not better than the zero net (%d): %s' % (len(bad_cells), ', '.join(
            '%s/%s/%s' % (t['lane'], t['case'], t['rung']) for t in bad_cells) or 'none'),
        '', 'Footnote (pooled over the val split, reference only): %s' % json.dumps(pooled)]
    with open(out[:-5] + '.md' if out.endswith('.json') else out + '.md', 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(md) + '\n')
    return ok, rep


def _cli(a):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True, choices=('n1', 'n3'))
    ap.add_argument('--root', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--lanes', default='base')
    ap.add_argument('--splits', default='val')
    ap.add_argument('--also', default='train')
    ap.add_argument('--out', required=True)
    x = ap.parse_args(a)
    ok, rep = run(x.kind, x.root, x.model, [s for s in x.lanes.split(',') if s], [s for s in x.splits.split(',') if s],
                  x.out, [s for s in x.also.split(',') if s])
    print('validate %s %s: %d cells, %d records, ok=%s (%s)' % (x.kind, x.model, len(rep['cells']), rep['n_records'], ok,
                                                                 rep['criterion']), flush=True)
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
