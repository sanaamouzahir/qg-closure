"""ml/validation/evaluate.py — metrics of a trained estimator / predictor on the records of a split, per family,
resolution M and step count Nt: estimator rms and max log10 error against the exact estimate; predictor: median and max of
|u^ML - u_{n+1}| / |u^rational - u_{n+1}| and of the plain quintic's ratio, and the R16 predictor error in stop-tolerance
units (predmetric.py; R19: an accuracy measure, not a pass count): q = ||u^ML - u_1|| / (0.1 e_prev) with its median, p95,
fraction q < 1 and the max split into start-up and later records, near-0/0 records (rational error < max(1e-10 ||u_1||,
tol_eff), tol_eff = max(0.1 e_prev, 1e-9 (1 + ||u_1||))) excluded and counted; the same q of the rational predictor (u^P of
the record) on the same population (columns tolq_* and rat_tolq_*); and the R19 one-pass fraction (onepass_*), which needs
the record-only stop fields: training / validation records generated before R19 do not have them, so onepass_frac is nan
with onepass_note = 'stop fields missing' (never a fallback under the same name).

  python -m HighOrderIntegration.ml.validation.evaluate <split[,split2]> --estimator <name> --predictor <name> [--out file.csv]
        [--regime-records exact|<estimator>]   (ML-1c: records via iter_records with the regime e_prev channel input; automatic
                                                for a regime net; give it to the v2 baseline too so both read through the same loader)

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
from ..features import est_features, pred_channels3, quintic_u, record_inputs3, REG_FEATURES
from ..models import Dense, Net, Conv1dP
from . import predmetric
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

def predictor_cells(name, recs):
    """{(family, M, Nt): dict} with the ratio statistics (med_ratio, max_ratio, med_quintic_ratio, count, skipped) and the
    adopted metric (tolq_<field>, rat_tolq_<field>, fields predmetric.FIELDS). Records need predmetric.annotate (done
    here when missing: then k and e_prev come from the order of recs, which must be the stored step order)."""
    if recs and '_eprev' not in recs[0]: predmetric.annotate(recs)
    net, meta = load_net(name); CH = list(meta.get('channels', range(10))); reg = meta.get('features') == REG_FEATURES
    if meta.get('target_scale') is not None: raise ValueError(f'{name}: target_scale={meta["target_scale"]!r} (F3 yscaled) needs e_b,prev: evaluate it with ml/validation/prev_eval.py')
    if reg and recs and 'e_prev_in' not in recs[0]: raise ValueError(f'{name} is an ML-1c regime net: read the records with datasets.iter_records(e_prev_source=...) (--regime-records)')
    noep = collections.Counter()
    agg = collections.defaultdict(list); skip = collections.Counter(); qml = collections.defaultdict(list); qrat = collections.defaultdict(list); pe = collections.defaultdict(list)
    for r in recs:
        k = _key(r)
        ch, sQ = record_inputs3(r, meta)          # = pred_channels3 for every net without the ML-1c regime channels
        if not (np.all(np.isfinite(ch)) and np.all(np.isfinite(sQ))): skip[k] += 1; continue
        if reg and not np.isfinite(r['e_prev_in']): noep[k] += 1        # scored with the e_prev channel at the train mean (counted)
        uQ = quintic_u(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], float(r['h'])); uML = uQ + sQ * net.forward(ch[CH][None])[0, 0]
        d_rat = float(np.linalg.norm(r['uP'] - r['u1'])); e_rat = d_rat + 1e-300; d_ml = float(np.linalg.norm(uML - r['u1']))
        a, b = d_ml / e_rat, np.linalg.norm(uQ - r['u1']) / e_rat
        if not (np.isfinite(a) and np.isfinite(b)): skip[k] += 1; continue
        agg[k].append((a, b)); qml[k].append(predmetric.record_q(r, d_ml, d_rat)); qrat[k].append(predmetric.record_q(r, d_rat, d_rat)); pe[k].append((r, d_ml))
    keys = sorted(set(agg) | set(skip)); nan = float('nan'); out = {}
    for k in keys:
        A = agg[k]
        d = dict(med_ratio=float(np.median([a for a, _ in A])) if A else nan, max_ratio=float(max(a for a, _ in A)) if A else nan,
                 med_quintic_ratio=float(np.median([b for _, b in A])) if A else nan, count=len(A), skipped=skip[k])
        if reg: d['reg_n_no_eprev_channel'] = noep[k]
        d.update(predmetric.columns('tolq', predmetric.summarize(qml[k]))); d.update(predmetric.columns('rat_tolq', predmetric.summarize(qrat[k]))); d.update(predmetric.onepass(pe[k]))
        out[k] = d
    return out

def evaluate_predictor(name, recs):
    """{(family, M, Nt): (median ML/rat, max ML/rat, median quintic/rat, count, skipped)} (the ratio view of predictor_cells)"""
    return {k: (d['med_ratio'], d['max_ratio'], d['med_quintic_ratio'], d['count'], d['skipped']) for k, d in predictor_cells(name, recs).items()}

if __name__ == '__main__':
    a = sys.argv[1:]; split = a[0]; opt = lambda k: a[a.index(k) + 1] if k in a else None
    src = opt('--regime-records')                 # ML-1c: 'exact' | estimator name; automatic for a regime net (its meta e_prev_est)
    if src is None and opt('--predictor'):
        m = load_net(opt('--predictor'))[1]
        if m.get('features') == REG_FEATURES: src = m.get('e_prev_est', 'exact')
    if src is not None:   # same folders and order as load_many (finished runs with records), annotated on the raw order inside iter_records
        recs = datasets.clean(list(datasets.iter_records(split, clean_records=False, role='eval', e_prev_source=src))); out_rows = []
    else:
        recs = datasets.load_many(split, role='eval')                                      # role eval: may read data/test (gate, R2)
        recs = datasets.clean(predmetric.annotate(recs)); out_rows = []                   # k, e_prev from the raw step order, BEFORE clean
    if opt('--estimator'):
        print('estimator', opt('--estimator'), '(family, M, Nt): rms log-error, max, count, skipped')
        for k, v in evaluate_estimator(opt('--estimator'), recs).items():
            print(f'  {k}: {v[0]:.3f} {v[1]:.2f} {v[2]} {v[3]}'); out_rows.append(dict(split=split, kind='estimator', model=opt('--estimator'), family=k[0], M=k[1], Nt=k[2], rms_log=v[0], max_log=v[1], count=v[2], skipped=v[3]))
    if opt('--predictor'):
        print('predictor', opt('--predictor'), '(family, M, Nt): q = |u_ML - u_1| / (0.1 e_prev): median, p95, frac < 1, max start / later, n, no e_prev, excluded 0/0 | median ML/rational, max, count, skipped')
        for k, v in predictor_cells(opt('--predictor'), recs).items():
            print(f"  {k}: {v['tolq_med']:.3g} {v['tolq_p95']:.3g} {v['tolq_frac_lt1']:.2f} {v['tolq_max_start']:.3g}/{v['tolq_max_later']:.3g} {v['tolq_n']} {v['tolq_n_no_eprev']} {v['tolq_n_excl_00']} | {v['med_ratio']:.3f} {v['max_ratio']:.2f} {v['count']} {v['skipped']}")
            out_rows.append(dict(split=split, kind='predictor', model=opt('--predictor'), family=k[0], M=k[1], Nt=k[2], **v))
    out = opt('--out')
    if out_rows:
        if not out or not os.path.dirname(out):
            out = paths.results_file(paths.stage_of_split(split), out or f"{split.replace(',', '+')}__{opt('--estimator') or '-'}__{opt('--predictor') or '-'}.csv", 'eval')
        keys = list(dict.fromkeys(k for r in out_rows for k in r))      # union of columns, first-seen order
        with open(out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
            for r in out_rows: w.writerow(r)
        print('wrote', out)
