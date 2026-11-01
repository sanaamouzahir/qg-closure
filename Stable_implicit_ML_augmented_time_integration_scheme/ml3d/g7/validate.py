"""ml3d/g7/validate.py -- the a-priori validation stage of the g7 port: the 1-D screening test (train.band_table:
explained variance of the target by contraction-rate band, train.py:129-140) on the validation records, broken down per
(split, case, step size dt, chain point = pass index k) -- never pooled (rule 18); the pooled band table only after the
full table.  The records, channels and targets are the trainer's own (load_passes -> build_n2 per record: L004 reuse).

Per cell: n records; EV = 1 - mean_r |net - y|^2 / mean_r |y|^2 (the 1-D band-table formula); median and max of the
per-record relative error eps_r = |net - y| / |y| (RMS over cells and fields, in units of s; eps = 1 is the zero net);
median amplitude ratio a_r = |net| / |y| (the norm-rewards-damping lesson: eps with its a).
Gate (the stage's pass condition, pre-registered): the table is complete (every (case, dt, k) of the records) and finite,
and the model beats the zero net on its own validation functional (manifest best_val < zero_net_val).
  python -B -m ml3d.g7.validate --root DATA --model MODELDIR --splits val[,val_loop] --out OUT.json
  python -B -m ml3d.g7.validate --regate --model MODELDIR --splits S --also A --out OUT.json
      (29 Oct, jobs 2N / 2P: exit 0 iff OUT.json is a PASSED validation of exactly this model -- the same model dir,
      splits and also, ok true, best_val equal to the manifest's, and the manifest's weights_sha256 when the report
      carries one (reports written before 29 Oct do not) -- so a finished validation stage is re-gated, not redone)
FAMILY FILTER (Sanaa 30 Oct, ruling (i); ml3d/g7/famfilter.py): --exclude-families SLABp is the DEFAULT ('none' = every
family); the excluded families' records are not validated; the report records the filter (family_filter) and --regate
passes only a report of exactly the asked filter (a report without one counts as 'none').  After the full table the
report adds the per (split, family, q band) rows (by_family_band), the per-family / per-q-band view asked on 30 Oct."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)


def run(root, model, splits, out, also=('train',), exclude_families=None):
    from ml3d.g7 import data as D, famfilter as FF, models as Mo, train as T
    excl = FF.parse(exclude_families)
    fcount = {}
    m = Mo.load_manifest(model)
    if m.get('complete') is not True:
        raise SystemExit('REFUSED: %s is not a complete model' % model)
    net = Mo.load_net(model)
    consts = m['consts']
    variant = m['variant']
    D.set_variant(variant)
    rows = []
    for sp in list(splits) + [s for s in also if s not in splits]:
        for r in FF.filtered(D.iter_passes(sp, root), excl, fcount):
            X, Y, Q, Ns = T.build_n2([r], consts, D.KMAX, {}, variant)
            if not X:
                continue
            p = net.infer(X[0])
            y = Y[0].astype(np.float64)
            res, tot = float(np.mean((p - y) ** 2)), float(np.mean(y ** 2))
            rows.append(dict(split=sp, case=r['case'], family=FF.family_of(r), dt=float(r['dt']), Nt=int(r['Nt']), k=int(r['k']), q=float(Q[0]),
                             kind=r.get('kind', 'three'), accepted=int(r.get('accepted', 1)),
                             res=res, tot=tot, eps=float(np.sqrt(res / tot)) if tot > 0 else float('nan'),
                             amp=float(np.sqrt(float(np.mean(p ** 2)) / tot)) if tot > 0 else float('nan')))
    cells = {}
    for r in rows:
        # the trainer's band table bands (BANDS_ALL = the 1-D bands + q[1.0,inf), audit 6); a q outside every band (NaN)
        # cannot reach here (build_n2 drops it as non-finite) -- a STOP, never a silent label (L016)
        band = next(('q[%s,%s)' % (lo, hi) for lo, hi in T.BANDS_ALL if lo <= r['q'] < hi), None)
        if band is None:
            raise ValueError('validate: record q %r in no band' % (r['q'],))
        cells.setdefault((r['split'], r['case'], r['Nt'], r['k'], band, r['kind'], r['accepted']), []).append(r)
    table = []
    for (sp, case, Nt, k, band, kind, acc), rs in sorted(cells.items()):
        res = np.array([x['res'] for x in rs])
        tot = np.array([x['tot'] for x in rs])
        table.append(dict(split=sp, case=case, Nt=Nt, dt=rs[0]['dt'], k=k, q_band=band, kind=kind, accepted=acc, n=len(rs),
                          EV=float(1 - res.mean() / tot.mean()) if tot.mean() > 0 else None,
                          eps_median=float(np.median([x['eps'] for x in rs])), eps_max=float(np.max([x['eps'] for x in rs])),
                          amp_median=float(np.median([x['amp'] for x in rs])),
                          q_median=float(np.median([x['q'] for x in rs]))))
    fam_band = {}                                        # after the full table: per (split, family, q band)
    for r in rows:
        band = next(('q[%s,%s)' % (lo, hi) for lo, hi in T.BANDS_ALL if lo <= r['q'] < hi), None)
        if band is None:                                 # unreachable (the cell loop above STOPs first); never a silent label
            raise ValueError('validate: record q %r in no band' % (r['q'],))
        fam_band.setdefault((r['split'], r['family'], band), []).append(r)
    by_family_band = []
    for (sp, fam, band), rs in sorted(fam_band.items()):
        res = np.array([x['res'] for x in rs])
        tot = np.array([x['tot'] for x in rs])
        by_family_band.append(dict(split=sp, family=fam, q_band=band, n=len(rs),
                                   EV=float(1 - res.mean() / tot.mean()) if tot.mean() > 0 else None,
                                   eps_median=float(np.median([x['eps'] for x in rs])),
                                   eps_max=float(np.max([x['eps'] for x in rs])),
                                   amp_median=float(np.median([x['amp'] for x in rs])),
                                   q_median=float(np.median([x['q'] for x in rs]))))
    if any(f in excl for f in {r['family'] for r in rows}):       # cannot happen (filtered): a STOP, never a silent row
        raise ValueError('validate: an excluded family reached the table')
    finite = all(t['EV'] is not None and np.isfinite(t['EV']) and np.isfinite(t['eps_median']) for t in table)
    beats_zero = float(m['best_val']) < float(m.get('zero_net_val', float('inf')))
    ok = bool(table) and finite and beats_zero
    rep = dict(model=model, variant=variant, splits=list(splits), also=list(also), cells=table, n_records=len(rows),
               weights_sha256=m.get('weights_sha256'),
               best_val=m['best_val'], zero_net_val=m.get('zero_net_val'), beats_zero_net=beats_zero, finite=finite, ok=ok,
               band_table_pooled_footnote=m.get('band_table'), by_family_band=by_family_band,
               family_filter=FF.stamp(excl, fcount))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + '.tmp', 'w') as fh:
        json.dump(rep, fh, indent=1)
    os.replace(out + '.tmp', out)
    md = ['# A-priori validation: %s (%s target)' % (os.path.basename(model), variant), '',
          'Per (split, case, steps over the window, pass k). EV = explained variance of the target; eps = |net - y|/|y| '
          'per record (1 = the zero net); a = |net|/|y|.', '',
          '| split | case | Nt | dt | pass k | q band | n | EV | eps median | eps max | a median | q median |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for t in table:
        md.append('| %s | %s | %d | %.4g | %d | %s | %d | %s | %.3g | %.3g | %.3g | %.3g |' % (
            t['split'], t['case'], t['Nt'], t['dt'], t['k'], t['q_band'], t['n'], 'n/a' if t['EV'] is None else '%.3f' % t['EV'],
            t['eps_median'], t['eps_max'], t['amp_median'], t['q_median']))
    md += ['', '## Per (split, family, q band) (after the full table)', '',
           'Family filter: excluded %s (records read: kept %s, excluded %s).' % (
               list(excl) or 'none', fcount.get('kept'), fcount.get('excluded')), '',
           '| split | family | q band | n | EV | eps median | eps max | a median | q median |',
           '|---|---|---|---|---|---|---|---|---|']
    for t in by_family_band:
        md.append('| %s | %s | %s | %d | %s | %.3g | %.3g | %.3g | %.3g |' % (
            t['split'], t['family'], t['q_band'], t['n'], 'n/a' if t['EV'] is None else '%.3f' % t['EV'],
            t['eps_median'], t['eps_max'], t['amp_median'], t['q_median']))
    md += ['', 'Gate: complete and finite = %s; best val %.4g vs zero net %.4g -> %s.' % (
        finite, float(m['best_val']), float(m.get('zero_net_val', float('nan'))), 'PASS' if ok else 'FAIL'),
        '', 'Footnote (pooled, for reference only): the 1-D band table of the training run: %s' % json.dumps(m.get('band_table'))]
    with open(out[:-5] + '.md' if out.endswith('.json') else out + '.md', 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(md) + '\n')
    return ok, rep


def regate(model, splits, out, also, exclude_families=None):
    """(ok, why): out is a passed validation of exactly this model (see the module docstring)"""
    from ml3d.g7 import famfilter as FF, models as Mo
    if not os.path.exists(out):
        return False, 'no report %s' % out
    with open(out) as fh:
        rep = json.load(fh)
    m = Mo.load_manifest(model)
    probs = []
    if rep.get('ok') is not True:
        probs.append('report ok %r' % rep.get('ok'))
    if os.path.normpath(str(rep.get('model'))) != os.path.normpath(model):
        probs.append('report model %r' % rep.get('model'))
    if list(rep.get('splits') or []) != list(splits) or list(rep.get('also') or []) != list(also):
        probs.append('report splits %r also %r' % (rep.get('splits'), rep.get('also')))
    if m.get('complete') is not True or rep.get('best_val') != m.get('best_val'):
        probs.append('report best_val %r, manifest %r (complete %r)' % (rep.get('best_val'), m.get('best_val'),
                                                                        m.get('complete')))
    if rep.get('weights_sha256') is not None and rep.get('weights_sha256') != m.get('weights_sha256'):
        probs.append('report weights %r, manifest %r' % (rep.get('weights_sha256'), m.get('weights_sha256')))
    if not rep.get('n_records'):
        probs.append('no records')
    if not FF.same(rep.get('family_filter'), FF.parse(exclude_families)):
        probs.append('report family filter %r, asked exclude %s' % ((rep.get('family_filter') or {}).get('exclude'),
                                                                   list(FF.parse(exclude_families))))
    return not probs, '; '.join(probs)


def _cli(a):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--root')
    ap.add_argument('--regate', action='store_true')
    ap.add_argument('--model', required=True)
    ap.add_argument('--splits', default='val')
    ap.add_argument('--also', default='train')
    ap.add_argument('--out', required=True)
    ap.add_argument('--exclude-families', default=None, help='default SLABp (30 Oct); none = every family')
    x = ap.parse_args(a)
    if x.regate:
        ok, why = regate(x.model, [s for s in x.splits.split(',') if s], x.out, [s for s in x.also.split(',') if s],
                         x.exclude_families)
        print('validate regate %s -> %s: %s' % (x.model, x.out, 'PASSED (not redone)' if ok else 'not valid: ' + why),
              flush=True)
        return 0 if ok else 2
    if not x.root:
        ap.error('--root is required')
    ok, rep = run(x.root, x.model, [s for s in x.splits.split(',') if s], x.out, [s for s in x.also.split(',') if s],
                  x.exclude_families)
    print('validate %s: %d cells, %d records, ok=%s' % (x.model, len(rep['cells']), rep['n_records'], ok), flush=True)
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
