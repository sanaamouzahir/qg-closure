"""ml/validation/evaluate.py — metrics of a trained estimator / predictor on the records of a split, per family,
resolution M and step count Nt: estimator rms and max log10 error against the exact estimate; predictor: median and max of
|u^ML - u_{n+1}| / |u^rational - u_{n+1}| and of the plain quintic's ratio.

  python -m HighOrderIntegration.ml.validation.evaluate <split[,split2]> --estimator <name> --predictor <name> [--out file.csv]

The CSV is always written: by default to results/<stage>/csv/eval/<split>__<estimator>__<predictor>.csv, stage =
paths.stage_of_split(split) (validation for val splits, testing for test groups; R7). --out NAME (no folder) keeps that
folder with the given file name; --out with a folder writes exactly there.

Nets are built from the shapes of the saved parameters (load_net), so any stack of Dense / Conv1dP layers loads — the
same layer stacks the scheme builds in integrators/sanaa/rhem3.py (hidden tanh, linear output). The predictor uses the
channel subset stored in meta['channels'], as the scheme does. Records with a non-finite feature, channel or target are
skipped and counted (column 'skipped'), never averaged in."""
import os, sys, csv, pickle, collections, numpy as np
from ... import paths
from ...io.naming import parse_label
from ..features import est_features, pred_channels3, quintic_u
from ..models import Dense, Net, Conv1dP
from ..training import datasets

def load_net(name):
    """models.Net from models/<name>/weights.pkl: one layer per (W, b) pair, Dense for W (in, out), Conv1dP for W
    (cout, cin, k); tanh on hidden layers, linear output. Returns (net, meta). Shapes are checked, not zip-truncated."""
    path = paths.model_path(name); d = pickle.load(open(path, 'rb')); P = d['params']
    if len(P) == 0 or len(P) % 2: raise ValueError(f'{name}: params must be (W, b) pairs, got {len(P)} arrays')
    rng = np.random.default_rng(0); nl = len(P) // 2; layers = []
    for i in range(nl):
        W = np.asarray(P[2 * i]); act = 'none' if i == nl - 1 else 'tanh'
        if W.ndim == 2: layers.append(Dense(W.shape[0], W.shape[1], rng, act=act))
        elif W.ndim == 3: layers.append(Conv1dP(W.shape[1], W.shape[0], W.shape[2], rng, act=act))
        else: raise ValueError(f'{name}: layer {i} weight has ndim {W.ndim}')
    net = Net(layers)
    for p, q in zip(net.params(), P):
        if p.shape != np.shape(q): raise ValueError(f'{name}: parameter shape {np.shape(q)} does not fit the layer stack ({p.shape})')
    meta = net.load(path); return net, meta

def _key(r):
    """(family, M, Nt): M from the run label (records carry kind, N = Nt and label); fallback: the state size."""
    lab = r.get('label', None); M = None
    if lab is not None: M = parse_label(str(lab)).get('N')
    if M is None: M = int(np.asarray(r['un']).size)
    return (str(r['kind']), int(M), int(r['N']))

def evaluate_estimator(name, recs, ewom=0.3):
    """{(family, M, Nt): (rms, max, count, skipped)} of min(0, net) - log10(e_sharp / e_bound)"""
    net, meta = load_net(name)
    agg = collections.defaultdict(list); skip = collections.Counter()
    for r in recs:
        k = _key(r)
        if not (np.isfinite(r['e_sharp']) and r['e_sharp'] > 0): skip[k] += 1; continue
        f, eb, es = est_features(r['alpha'], float(r['h']), r['kappa'], float(r['dx']), ewom=ewom)
        y = np.log10(r['e_sharp'] / eb)
        if not (np.all(np.isfinite(f)) and np.isfinite(y)): skip[k] += 1; continue
        p = min(0.0, float(net.forward(((f - meta['mu']) / meta['sd'])[None, :])[0, 0]))
        if not np.isfinite(p): skip[k] += 1; continue
        agg[k].append(p - y)
    keys = sorted(set(agg) | set(skip))
    return {k: ((float(np.sqrt(np.mean(np.square(agg[k])))), float(np.abs(agg[k]).max())) if agg[k] else (float('nan'), float('nan'))) + (len(agg[k]), skip[k]) for k in keys}

def evaluate_predictor(name, recs):
    """{(family, M, Nt): (median ML/rat, max ML/rat, median quintic/rat, count, skipped)}"""
    net, meta = load_net(name); CH = list(meta.get('channels', range(10)))
    agg = collections.defaultdict(list); skip = collections.Counter()
    for r in recs:
        k = _key(r)
        ch, sQ = pred_channels3(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], float(r['h']), r['kappa'], float(r['dx']))
        if not (np.all(np.isfinite(ch)) and np.all(np.isfinite(sQ))): skip[k] += 1; continue
        uQ = quintic_u(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], float(r['h'])); uML = uQ + sQ * net.forward(ch[CH][None])[0, 0]
        e_rat = np.linalg.norm(r['uP'] - r['u1']) + 1e-300
        a, b = np.linalg.norm(uML - r['u1']) / e_rat, np.linalg.norm(uQ - r['u1']) / e_rat
        if not (np.isfinite(a) and np.isfinite(b)): skip[k] += 1; continue
        agg[k].append((a, b))
    keys = sorted(set(agg) | set(skip)); nan = float('nan')
    return {k: ((float(np.median([a for a, _ in agg[k]])), float(max(a for a, _ in agg[k])), float(np.median([b for _, b in agg[k]]))) if agg[k] else (nan, nan, nan)) + (len(agg[k]), skip[k]) for k in keys}

if __name__ == '__main__':
    a = sys.argv[1:]; split = a[0]; opt = lambda k: a[a.index(k) + 1] if k in a else None
    recs = datasets.clean(datasets.load_many(split, role='eval')); out_rows = []      # role eval: may read data/test (gate, R2)
    if opt('--estimator'):
        print('estimator', opt('--estimator'), '(family, M, Nt): rms log-error, max, count, skipped')
        for k, v in evaluate_estimator(opt('--estimator'), recs).items():
            print(f'  {k}: {v[0]:.3f} {v[1]:.2f} {v[2]} {v[3]}'); out_rows.append(dict(split=split, kind='estimator', model=opt('--estimator'), family=k[0], M=k[1], Nt=k[2], rms_log=v[0], max_log=v[1], count=v[2], skipped=v[3]))
    if opt('--predictor'):
        print('predictor', opt('--predictor'), '(family, M, Nt): median ML/rational, max, median quintic/rational, count, skipped')
        for k, v in evaluate_predictor(opt('--predictor'), recs).items():
            print(f'  {k}: {v[0]:.3f} {v[1]:.2f} {v[2]:.3f} {v[3]} {v[4]}'); out_rows.append(dict(split=split, kind='predictor', model=opt('--predictor'), family=k[0], M=k[1], Nt=k[2], med_ratio=v[0], max_ratio=v[1], med_quintic_ratio=v[2], count=v[3], skipped=v[4]))
    out = opt('--out')
    if out_rows:
        if not out or not os.path.dirname(out):
            out = paths.results_file(paths.stage_of_split(split), out or f"{split.replace(',', '+')}__{opt('--estimator') or '-'}__{opt('--predictor') or '-'}.csv", 'eval')
        keys = list(dict.fromkeys(k for r in out_rows for k in r))      # union of columns, first-seen order
        with open(out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
            for r in out_rows: w.writerow(r)
        print('wrote', out)
