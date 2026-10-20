"""ml/validation/prev_eval.py — one-step validation of the F3 predictor variants (Sanaa 20 Oct) and of the v2 baseline, by
the SAME code, on the records of a split that have a previous record in their run:

  predictor3_v2_yscaled  target y' = (u1 - u_Q) / e_b,prev, inference u_ML = u_Q + e_b,prev CNN  (meta target_scale 'e_bound_prev')
  predictor3_v2_hinge    loss in the stop unit r = ||u_ML - u1|| / (0.1 e_prev), inference = v2: u_ML = u_Q + s_Q CNN
  predictor3_v2 (and any other net without target_scale)                    inference u_ML = u_Q + s_Q CNN

e_b,prev = the e_bound (0.3 h ||alpha||_2) of the previous record of the same run, e_prev = its e_sharp (the exact embedded
estimate the generator's stop test used), both from datasets.iter_records(prev_link=True) on the raw run order (the ONE
predecessor rule, predmetric.linked), before clean, as evaluate.py annotates.

Population (counted, never silent): every record of the split after datasets.clean, start-up records included, MINUS the
records without a previous record (first record of a run, or the record after a redone step; no e_b,prev or no e_prev):
column n_no_prev. The same population for every net, so the rows compare.

Per (family, M, Nt), norms plain Euclidean over the grid (no dx weight), as evaluate.py:
  h                  the step of the cell (records' h; T / Nt)
  ysc_res_rms        sqrt(mean over records and grid points of (y'_pred - y')^2), y'_pred - y' = (u_ML - u1) / e_b,prev
                     (for every net: the residual of the rescaled target that the net's own u_ML implies)
  ysc_abs_rms        sqrt(mean over records and grid points of y'^2) = the rms of |y'| itself (net-independent)
  med_ratio, max_ratio   median / max over the cell of ||u_ML - u1|| / ||u_rat - u1|| (u_rat = the record's rational predictor)
  med_quintic_ratio  median of ||u_Q - u1|| / ||u_rat - u1|| (net-independent)
  zc_frac            share of records with r = ||u_ML - u1|| / (0.1 e_prev) < 1 ("zero-correction fraction", ML2_SPEC 3; R19:
                     the scheme always applies one correction, so this is an accuracy level, not a pass count)
  r_med, r_p95       median / 95th percentile of r
  n, n_no_prev, skipped   records scored / excluded for no previous record / skipped for a non-finite value
  n_prev_esharp0     excluded too: a previous record exists but its e_sharp <= 0 (no e_prev; e_b,prev exists)
  n_excl_00          INFORMATION only (scored, not excluded): records evaluate.py's R16 metric would drop as near-0/0
                     (predmetric.degenerate: ||u_rat - u1|| below the stop floor); the ratio columns here, like evaluate.py's
                     med_ratio / max_ratio, include them

  python -m HighOrderIntegration.ml.validation.prev_eval <split> --predictor <name> [--out file.csv]
The CSV goes to results/<stage>/csv/eval/<split>__<predictor>__prev.csv by default (--out as in evaluate.py)."""
import os, sys, csv, math, collections, numpy as np
from ... import paths
from ..features import quintic_u, record_inputs3, REG_FEATURES
from ..training import datasets
from .evaluate import load_net, _key
from . import predmetric

TOL_FACTOR = 0.1
FIELDS = ('h', 'n', 'n_no_prev', 'n_prev_esharp0', 'n_excl_00', 'skipped', 'ysc_res_rms', 'ysc_abs_rms', 'med_ratio', 'max_ratio', 'med_quintic_ratio', 'zc_frac', 'r_med', 'r_p95')

def read_records(split):
    """the population source: every record of split with _eprev / _ebprev, annotated on the raw run order, then clean"""
    return datasets.clean(list(datasets.iter_records(split, clean_records=False, role='eval', prev_link=True)))

def u_ml(net, meta, r):
    """(u_ML, u_Q) of one record: target_scale 'e_bound_prev' -> u_Q + e_b,prev CNN; else (v2, hinge) u_Q + s_Q CNN"""
    CH = list(meta.get('channels', range(10))); ch, sQ = record_inputs3(r, meta)
    uQ = quintic_u(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], float(r['h'])); out = net.forward(ch[CH][None])[0, 0]
    ts = meta.get('target_scale')
    if ts is None: return uQ + sQ * out, uQ, ch
    if ts == 'e_bound_prev': return uQ + float(r['_ebprev']) * out, uQ, ch
    raise ValueError(f'unknown target_scale {ts!r}')

def cells(name, recs):
    net, meta = load_net(name)
    if meta.get('features') == REG_FEATURES: raise ValueError(f'{name}: ML-1c regime nets are not handled here (evaluate.py --regime-records)')
    acc = collections.defaultdict(lambda: dict(res2=0.0, abs2=0.0, npts=0, ratio=[], qratio=[], r=[], h=set()))
    noprev = collections.Counter(); skip = collections.Counter(); es0 = collections.Counter(); ex00 = collections.Counter()
    for r in recs:
        k = _key(r); eb, ep = float(r['_ebprev']), float(r['_eprev'])
        if not math.isfinite(eb): noprev[k] += 1; continue
        if not math.isfinite(ep): es0[k] += 1; continue
        uML, uQ, ch = u_ml(net, meta, r); u1 = r['u1']
        dres = (uML - u1) / eb; dabs = (u1 - uQ) / eb
        d_rat = float(np.linalg.norm(r['uP'] - u1)) + 1e-300; d_ml = float(np.linalg.norm(uML - u1))
        a, b, q = d_ml / d_rat, float(np.linalg.norm(uQ - u1)) / d_rat, d_ml / (TOL_FACTOR * ep)
        if not (np.all(np.isfinite(ch)) and np.all(np.isfinite(dres)) and np.all(np.isfinite(dabs)) and all(map(math.isfinite, (a, b, q)))): skip[k] += 1; continue
        if predmetric.degenerate(d_rat - 1e-300, float(np.linalg.norm(u1)), TOL_FACTOR * ep): ex00[k] += 1
        c = acc[k]; c['res2'] += float(np.sum(dres ** 2)); c['abs2'] += float(np.sum(dabs ** 2)); c['npts'] += dres.size
        c['ratio'].append(a); c['qratio'].append(b); c['r'].append(q); c['h'].add(float(r['h']))
    out = {}; nan = math.nan
    for k in sorted(set(acc) | set(noprev) | set(skip) | set(es0)):
        c = acc.get(k); n = len(c['ratio']) if c else 0
        hs = sorted(c['h']) if c else []
        if len(hs) > 1 and (hs[-1] - hs[0]) > 1e-12 * hs[-1]: raise RuntimeError(f'cell {k}: records with different h {hs[:3]}')
        out[k] = dict(h=hs[0] if hs else nan, n=n, n_no_prev=noprev[k], n_prev_esharp0=es0[k], n_excl_00=ex00[k], skipped=skip[k],
                      ysc_res_rms=math.sqrt(c['res2'] / c['npts']) if n else nan, ysc_abs_rms=math.sqrt(c['abs2'] / c['npts']) if n else nan,
                      med_ratio=float(np.median(c['ratio'])) if n else nan, max_ratio=float(max(c['ratio'])) if n else nan,
                      med_quintic_ratio=float(np.median(c['qratio'])) if n else nan,
                      zc_frac=float(np.mean(np.asarray(c['r']) < 1.0)) if n else nan,
                      r_med=float(np.median(c['r'])) if n else nan, r_p95=float(np.percentile(c['r'], 95)) if n else nan)
    return out

def slope_loglog(h, v):
    """least-squares slope of log10(v) vs log10(h) over the finite, positive pairs (nan with fewer than 2)"""
    h = np.asarray(h, float); v = np.asarray(v, float); ok = np.isfinite(h) & np.isfinite(v) & (h > 0) & (v > 0)
    if ok.sum() < 2: return math.nan
    return float(np.polyfit(np.log10(h[ok]), np.log10(v[ok]), 1)[0])

if __name__ == '__main__':
    a = sys.argv[1:]; split = a[0]; opt = lambda k: a[a.index(k) + 1] if k in a else None
    name = opt('--predictor')
    if not name: raise SystemExit(__doc__)
    recs = read_records(split); res = cells(name, recs)
    rows = [dict(split=split, model=name, family=k[0], M=k[1], Nt=k[2], **v) for k, v in res.items()]
    for r in rows: print(f"  {r['family']} M{r['M']} Nt{r['Nt']}: n {r['n']} (no prev {r['n_no_prev']}, skipped {r['skipped']}) res {r['ysc_res_rms']:.4g} |y'| {r['ysc_abs_rms']:.4g} "
                         f"ratio med {r['med_ratio']:.4g} max {r['max_ratio']:.4g} zc {r['zc_frac']:.3f}")
    out = opt('--out')
    if not out or not os.path.dirname(out): out = paths.results_file(paths.stage_of_split(split), out or f"{split}__{name}__prev.csv", 'eval')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
        for r in rows: w.writerow(r)
    print('wrote', out, f'({len(rows)} cells, {sum(r["n"] for r in rows)} records scored, {sum(r["n_no_prev"] for r in rows)} without a previous record)')
