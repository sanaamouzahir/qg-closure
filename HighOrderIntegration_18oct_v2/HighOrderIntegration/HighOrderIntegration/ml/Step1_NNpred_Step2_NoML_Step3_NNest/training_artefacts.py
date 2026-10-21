"""ml/Step1_NNpred_Step2_NoML_Step3_NNest/training_artefacts.py — training-artefact plots of the SANAA5-ML-v2 nets (vis lane,
Deliverable B, v2 half): the NN predictor predictor3_v2 (per-cell CNN, rhem3 pred='ml3') and the NN estimator estimator3_v2
(scalar MLP, rhem3 est='ml'), each on its OWN train and val records, train and val never pooled.

  python -m HighOrderIntegration.ml.Step1_NNpred_Step2_NoML_Step3_NNest.training_artefacts run
        [--models predictor3_v2,estimator3_v2] [--device cuda] [--dry-run] [--force] [--strict]
        [--data-train DIR] [--data-val DIR] [--settings-file FILE]

Code paths (L004: nothing re-implemented):
  records      ml/training/datasets.load_for_training with the manifest's subsample (max_records, seed, policy) on train,
               every clean record on val (the trainers' calls); data root per split = --data-train / --data-val, default
               $HOI_DATA_TRAIN / $HOI_DATA_VAL (datasets reads paths.DATA/<split>, so paths.DATA is set per split).
  features +   ml/training/train_predictor.build (pred_channels3, target (u1 - u_Q)/s_Q) and train_estimator.build
  targets      (est_features ewom 0.3, target log10(e_sharp/e_bound)): the numpy builders the JAX trainers call.
  nets         predictor: the scheme's own loader (REGISTRY['rHEM3'](eq, pred='ml3', pred_model=<tag>) -> _ml_pred, incl.
               rhem3._check_pred_net); estimator: ml/features.load_estimator (= rhem3 est='ml'); standardisation meta mu, sd.
  forward      numpy float64 (models.Net.forward, the package path); no GPU used, --device is recorded only.
Checks vs manifest (val): estimator val_rms_log / val_max_log / val_rms_log_clipped; predictor val_mse_per_n and
val_residual_rms. A difference > 1e-6 is reported LOUDLY (not fatal; --strict makes the exit code 1).
Sample-record profile plots draw from the representative subset (benchmark.reference_fields.subset_physics_keys); metrics,
tables, histograms and scatters use the full own records.
Outputs: paths.results_dir('validation', ext, 'Step1_NNpredictor_noMLinStep2_Step3_NNestimator', 'training_artefacts',
<model>, <split>); provenance per model; resume-safe done markers keyed by the weights sha256."""
import os, sys, json, hashlib, math, time, numpy as np

from ... import paths
from ...io.naming import parse_label, fmt

SCHEME_PKG = 'Step1_NNpredictor_noMLinStep2_Step3_NNestimator'
MODELS_DEFAULT = ('predictor3_v2', 'estimator3_v2')
SPLITS = ('train', 'val')
SPLIT_ENV = {'train': 'HOI_DATA_TRAIN', 'val': 'HOI_DATA_VAL'}
TOL = 1e-6
N_PROFILES = 12               # sample records drawn in the profile figures
HIST_RECORDS = 2000           # about this many records feed the channel histograms (strided over the stream)
PRED_CH_NAMES = ('(u_{n-2}-u_n)/s', '(u_{n-1}-u_n)/s', 'h f_{n-2}/s', 'h f_{n-1}/s', 'h f_n/s', '(u_Q-u_H)/s_Q', 'kappa/kappa_max',
                 'log10(h)/3', 'log10(x_max)/5', 'log10(s_Q/s)/5')       # features.pred_channels3, in order
EST_NAMES = ('log10 e_b', 'log10(e_s/e_b)', 'log10 h', 'log10 x_max', 'log10 x_mean', 'log10 flatness', 'log10 band1', 'log10 band2', 'log10 band3')   # est_features
EST_TARGET = 'log10(e_sharp/e_bound)'
PRED_TARGET = '(u1 - u_Q)/s_Q'

def kind_of(name): return 'predictor' if name.startswith('predictor3') else ('estimator' if name.startswith('estimator') else None)

def sha256(p):
    if not p or not os.path.isfile(p): return None
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def out_dir(ext, *sub):
    d = paths.results_dir('validation', ext, SCHEME_PKG, 'training_artefacts', *sub, root=os.environ.get('HOI_RESULTS') or None)
    os.makedirs(d, exist_ok=True); return d

def write_json(p, obj):
    tmp = p + '.tmp'
    with open(tmp, 'w') as fh: json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    os.replace(tmp, p)

def deployed_commit():
    pkg = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # .../HighOrderIntegration
    for p in (os.path.join(os.path.dirname(pkg), 'DEPLOYED_COMMIT.txt'), os.path.join(os.environ.get('HOI_ROOT', ''), 'DEPLOYED_COMMIT.txt')):
        if os.path.isfile(p):
            with open(p) as fh: tok = fh.readline().split()
            if tok: return tok[0]
    return os.environ.get('HOI_GIT_HASH') or 'unknown'

def model_files(name):
    w = paths.model_path(name); return w, os.path.join(os.path.dirname(w), 'manifest.json')

def data_root_for(split, args):
    v = args.get('data_' + split) or os.environ.get(SPLIT_ENV[split]) or paths.DATA
    return v

def set_data_root(root): paths.DATA = root          # datasets.iter_records -> paths.data_dir(split) reads paths.DATA at call time

# ------------------------------------------------------------------ nets (the scheme's own loaders) ------------------------
def load_predictor(name):
    """the arm's loader: rHEM3 with pred='ml3', pred_model=<tag> builds models/predictor3_<tag>/ exactly as SANAA5-ML-v2 does"""
    from ...integrators.registry import REGISTRY
    from ..training import splits
    if not name.startswith('predictor3_'): raise ValueError(f'{name}: predictor names are predictor3_<tag>')
    fam, kw, _ = splits.settings('train')[0]; eq = splits.make_equation(fam, dict(kw, M=64))     # any problem: only the loader is used
    integ = REGISTRY['rHEM3'](eq, pred='ml3', pred_model=name[len('predictor3_'):])
    net, meta = integ._ml_pred
    return net, meta

def load_est(name):
    from ..features import load_estimator
    return load_estimator(name)

# ------------------------------------------------------------------ representative subset -----------------------------------
def subset_keys(settings_file):
    """(set of normalised keys, note). The keys come from benchmark.reference_fields.subset_physics_keys(settings_file)."""
    try:
        from ...benchmark import reference_fields as RF
    except ImportError as e:
        print(f'!!! WARNING: benchmark.reference_fields not importable ({e}); sample-record plots use the FULL pool', flush=True)
        return None, f'reference_fields absent ({e}): full pool'
    ks = RF.subset_physics_keys(settings_file)
    out = set()
    for k in ks:
        if isinstance(k, (tuple, list)) and len(k) == 2: out.add((str(k[0]), fmt(float(k[1]))))
        elif isinstance(k, str): out.add(k)
        elif isinstance(k, dict) and 'physics' in k: out.add((str(k['physics']), fmt(float(k['T']))))
    return out, f'reference_fields.subset_physics_keys({settings_file!r}): {len(out)} keys'

def record_in_subset(folder, keys):
    if keys is None: return False
    d = parse_label(os.path.basename(folder)); T = d.get('t')
    if T is None: return False
    tk = (d['physics'], fmt(float(T)))
    return tk in keys or f"{tk[0]}_t{tk[1]}" in keys or d['physics'] in keys

# ------------------------------------------------------------------ plotting helpers ----------------------------------------
def _plt():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; return plt

def _fin(a): a = np.asarray(a, dtype=float).ravel(); return a[np.isfinite(a)]

def hist_panels(path, cols, names, xlabel_prefix=''):
    """one histogram panel per column (cols: list of 1-D arrays); log counts"""
    plt = _plt(); k = len(cols); nc = min(5, k); nr = int(math.ceil(k / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.6 * nr), squeeze=False)
    for i in range(nr * nc):
        a = ax[i // nc][i % nc]
        if i >= k: a.axis('off'); continue
        v = _fin(cols[i])
        if v.size: a.hist(v, bins=80, color='#1f4e79', log=True)
        a.set_xlabel(xlabel_prefix + names[i]); a.set_ylabel('count')
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)

def profile_panels(path, X, names):
    """X: list of (C, n) arrays (one per sample record); panel c draws channel c of every record along x/L in [0, 1)"""
    plt = _plt(); C = X[0].shape[0]; nc = min(5, C); nr = int(math.ceil(C / nc)); col = plt.cm.viridis(np.linspace(0, 1, len(X)))
    fig, ax = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.6 * nr), squeeze=False)
    for c in range(nr * nc):
        a = ax[c // nc][c % nc]
        if c >= C: a.axis('off'); continue
        for j, x in enumerate(X):
            n = x.shape[1]; a.plot(np.arange(n) / n, x[c], color=col[j], lw=0.9)
        a.set_xlabel('x / L'); a.set_ylabel(names[c])
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)

def overlay_panels(path, Y, P, ylabel):
    """one panel per sample record: true (black, solid) and predicted (colour, dashed) target profile"""
    plt = _plt(); k = len(Y); nc = min(4, k); nr = int(math.ceil(k / nc)); col = plt.cm.viridis(np.linspace(0, 1, k))
    fig, ax = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.6 * nr), squeeze=False)
    for i in range(nr * nc):
        a = ax[i // nc][i % nc]
        if i >= k: a.axis('off'); continue
        n = Y[i].size; xs = np.arange(n) / n
        a.plot(xs, Y[i], color='k', lw=1.2); a.plot(xs, P[i], color=col[i], lw=1.0, ls='--')
        a.set_xlabel('x / L'); a.set_ylabel(ylabel)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)

def by_family_M_lines(path, groups, value_key, ylabel, logy=False):
    """groups: {(family, M): row}; one line per family (sorted, tab10 order) of value vs M"""
    plt = _plt(); fams = sorted({f for f, _ in groups}); fig, a = plt.subplots(figsize=(5.2, 3.6))
    for i, f in enumerate(fams):
        Ms = sorted(M for g, M in groups if g == f); v = [groups[(f, M)][value_key] for M in Ms]
        a.plot(Ms, v, marker='o', color=plt.cm.tab10(i % 10))
    a.set_xscale('log', base=2); a.set_xlabel('M'); a.set_ylabel(ylabel)
    if logy: a.set_yscale('log')
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig); return fams

def write_csv(path, rows):
    import csv
    if not rows: open(path, 'w').close(); return
    keys = list(rows[0])
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow(r)

def table_row(family, M, err2_sum, ncells, y_sum, y2_sum, rel, nrec):
    """n, mse, relL2 median / p90, explained variance (1 - SSE/SST over every target value of the group)"""
    sst = y2_sum - y_sum ** 2 / ncells if ncells else float('nan')
    rel = _fin(rel)
    return dict(family=family, M=M, n=int(nrec), mse=err2_sum / ncells if ncells else float('nan'),
                relL2_median=float(np.median(rel)) if rel.size else float('nan'), relL2_p90=float(np.percentile(rel, 90)) if rel.size else float('nan'),
                explained_variance=1.0 - err2_sum / sst if (ncells and sst > 0) else float('nan'))

# ------------------------------------------------------------------ processors ----------------------------------------------
class PredProc:
    """per-cell predictor: build (train_predictor.build) per folder, numpy forward, streamed accumulators"""
    def __init__(self, name, net, meta, split, n_expected, keys):
        self.name, self.net, self.meta, self.split, self.keys = name, net, meta, split, keys
        self.ch = list(meta['channels']); self.stride = max(1, int(n_expected) // HIST_RECORDS) if n_expected else 1
        self.cnt = 0; self.g = {}; self.gM = {}; self.per_n = {}; self.rel_all = []
        self.hx = [[] for _ in self.ch]; self.hy = []; self.samp_sub = {}; self.samp_all = {}; self.nonfinite = 0
    def consume(self, recs):
        from ..training.train_predictor import build
        X, Y = build(recs)
        keep = [i for i in range(len(X)) if np.all(np.isfinite(X[i])) and np.all(np.isfinite(Y[i]))]; self.nonfinite += len(X) - len(keep)
        if not keep: return
        Xs = np.array([X[i][self.ch] for i in keep]); Ys = np.array([Y[i] for i in keep]); P = self.net.forward(Xs)
        sub = record_in_subset(recs[0]['_folder'], self.keys)
        for j, i in enumerate(keep):
            r = recs[i]; fam, M, Nt = str(r['kind']), int(r['M']), int(r['N']); y, p = Ys[j, 0], P[j, 0]; e2 = float(np.sum((p - y) ** 2))
            rel = math.sqrt(e2) / max(float(np.linalg.norm(y)), 1e-300)
            for d, k in ((self.g, (fam, M)), (self.gM, M)):
                a = d.setdefault(k, [0.0, 0, 0.0, 0.0, [], 0]); a[0] += e2; a[1] += y.size; a[2] += float(y.sum()); a[3] += float((y ** 2).sum()); a[4].append(rel); a[5] += 1
            q = self.per_n.setdefault(int(y.size), [0.0, 0]); q[0] += e2; q[1] += y.size; self.rel_all.append(rel)
            if self.cnt % self.stride == 0:
                for c in range(len(self.ch)): self.hx[c].append(Xs[j, c])
                self.hy.append(y)
            self.cnt += 1
            b = (fam, M, Nt); item = (Xs[j], y, p, f"{os.path.basename(r['_folder'])} #{int(r['_idx'])}")
            self.samp_all.setdefault(b, item)
            if sub: self.samp_sub.setdefault(b, item)
    def finish(self, man, odir):
        png, csvd, md, js = odir['png'], odir['csv'], odir['md'], odir['json']; cap = []
        pool, note = (self.samp_sub, 'representative subset') if self.samp_sub else (self.samp_all, 'FULL pool (no record of this split in the representative subset)')
        if not self.samp_sub: print(f'!!! WARNING {self.name} {self.split}: 0 records in the representative subset; profile plots fall back to the FULL pool', flush=True)
        ks = sorted(pool); pick = sorted(set(np.linspace(0, len(ks) - 1, min(N_PROFILES, len(ks))).round().astype(int).tolist())) if ks else []
        S = [pool[ks[i]] for i in pick]; names = [PRED_CH_NAMES[c] if c < len(PRED_CH_NAMES) else f'ch{c}' for c in self.ch]
        reclist = '; '.join(f'{j + 1}: {s[3]}' for j, s in enumerate(S))
        if S:
            profile_panels(os.path.join(png, 'inputs_profiles.png'), [s[0] for s in S], names)
            cap.append(f'inputs_profiles.png: the {len(names)} input channels as fed to the net (features.pred_channels3, channel selection meta["channels"]) along x/L for {len(S)} sample records from the {note}, spread over (family, M, Nt); colour viridis in record order: {reclist}.')
            profile_panels(os.path.join(png, 'targets_profiles.png'), [s[1][None, :] for s in S], [PRED_TARGET])
            cap.append(f'targets_profiles.png: the target {PRED_TARGET} along x/L for the same records, same colours.')
            overlay_panels(os.path.join(png, 'pred_vs_true_profiles.png'), [s[1] for s in S], [s[2] for s in S], PRED_TARGET)
            cap.append(f'pred_vs_true_profiles.png: one panel per sample record (same order): true target black solid, prediction dashed.')
        hist_panels(os.path.join(png, 'inputs_hist.png'), [np.concatenate(h) if h else np.array([]) for h in self.hx], names)
        cap.append(f'inputs_hist.png: histogram (log count) per input channel over every cell of every {self.stride}-th record of the {self.split} records ({self.cnt} records, full own pool).')
        hist_panels(os.path.join(png, 'targets_hist.png'), [np.concatenate(self.hy) if self.hy else np.array([])], [PRED_TARGET])
        cap.append(f'targets_hist.png: histogram (log count) of the target over the same cells.')
        hist_panels(os.path.join(png, 'relL2_hist.png'), [np.log10(np.maximum(_fin(self.rel_all), 1e-300))], ['log10 relL2 per record'])
        cap.append(f'relL2_hist.png: per-record relative L2 error ||pred - y|| / ||y|| (log10), all {self.cnt} records.')
        rows = [table_row(f, M, *a[:4], a[4], a[5]) for (f, M), a in sorted(self.g.items())]
        rowsM = [table_row('all', M, *a[:4], a[4], a[5]) for M, a in sorted(self.gM.items())]
        write_csv(os.path.join(csvd, 'metrics_by_family_M.csv'), rows); write_csv(os.path.join(csvd, 'metrics_by_M.csv'), rowsM)
        plt = _plt(); fig, a = plt.subplots(figsize=(5.2, 3.6)); a.plot([r['M'] for r in rowsM], [r['explained_variance'] for r in rowsM], marker='o', color='#1f4e79')
        a.set_xscale('log', base=2); a.set_xlabel('M'); a.set_ylabel('explained variance'); fig.tight_layout(); fig.savefig(os.path.join(png, 'explained_variance_per_M.png'), dpi=110); plt.close(fig)
        cap.append('explained_variance_per_M.png: 1 - SSE/SST over every target value of each M (csv metrics_by_M.csv).')
        fams = by_family_M_lines(os.path.join(png, 'mse_by_family_M.png'), {(r['family'], r['M']): r for r in rows}, 'mse', 'mse', logy=True)
        cap.append(f'mse_by_family_M.png: per-cell MSE vs M, one line per family, tab10 colours in the order {fams}.')
        mse_n = {str(n): v[0] / v[1] for n, v in sorted(self.per_n.items())}
        check = dict(model=self.name, split=self.split, n_records=self.cnt, n_nonfinite_skipped=self.nonfinite, mse_per_n=mse_n,
                     val_residual_rms=float(np.sqrt(np.mean(list(mse_n.values())))) if mse_n else float('nan'))
        if self.split == 'val':
            ref = {str(k): float(v) for k, v in (man.get('val_mse_per_n') or {}).items()}
            diffs = {k: abs(mse_n.get(k, float('nan')) - ref[k]) for k in ref}
            diffs['val_residual_rms'] = abs(check['val_residual_rms'] - float(man.get('val_residual_rms', float('nan'))))
            diffs['n_val'] = abs(self.cnt - int(man.get('n_val', -1)))
            check.update(manifest_val_mse_per_n=ref, manifest_val_residual_rms=man.get('val_residual_rms'), abs_diff=diffs,
                         ok=all(math.isfinite(v) and v < TOL for v in diffs.values()) and set(ref) == set(mse_n))
        write_json(os.path.join(js, 'check.json'), check)
        with open(os.path.join(md, 'captions.md'), 'w') as fh:
            fh.write(f'# {self.name} — {self.split} split\n\nTables: metrics_by_family_M.csv, metrics_by_M.csv (n, mse, relL2 median/p90, explained variance).\n\n' + '\n\n'.join(cap) + '\n')
        return check

class EstProc:
    """scalar estimator: build (train_estimator.build, ewom 0.3) per record so family / M stay aligned; numpy forward"""
    def __init__(self, name, net, meta, split, n_expected, keys):
        self.name, self.net, self.meta, self.split = name, net, meta, split
        self.mu, self.sd = np.asarray(meta['mu'], float), np.asarray(meta['sd'], float)
        self.X, self.Y, self.fam, self.M = [], [], [], []; self.dropped = 0
    def consume(self, recs):
        from ..training.train_estimator import build
        for r in recs:
            x, y = build([r], ewom=0.3)
            if not len(x): self.dropped += 1; continue
            self.X.append(x[0]); self.Y.append(y[0, 0]); self.fam.append(str(r['kind'])); self.M.append(int(r['M']))
    def finish(self, man, odir, importance=None):
        png, csvd, md, js = odir['png'], odir['csv'], odir['md'], odir['json']; cap = []
        X = np.array(self.X); Y = np.array(self.Y); Z = (X - self.mu) / self.sd; P = self.net.forward(Z)[:, 0] if len(X) else np.zeros(0)
        fam = np.array(self.fam); Mv = np.array(self.M)
        if importance is None:
            c = [abs(np.corrcoef(Z[:, j], Y)[0, 1]) if np.std(Z[:, j]) > 0 else 0.0 for j in range(Z.shape[1])]
            importance = [int(j) for j in np.argsort(c)[::-1][:4]]
        top = importance; plt = _plt()
        groups = [('all', np.ones(len(Y), bool))] + [(f'family-{f}', fam == f) for f in sorted(set(fam))] + [(f'M-{m}', Mv == m) for m in sorted(set(Mv))]
        for tag, sel in groups:
            if not sel.any(): continue
            hist_panels(os.path.join(png, f'features_hist__{tag}.png'), [Z[sel, j] for j in range(Z.shape[1])], EST_NAMES, xlabel_prefix='std ')
            k = len(top); fig, ax = plt.subplots(k, k, figsize=(2.4 * k, 2.4 * k), squeeze=False)
            for a in range(k):
                for b in range(k):
                    A = ax[a][b]
                    if a == b: A.hist(_fin(Z[sel, top[a]]), bins=60, color='#1f4e79')
                    else: A.scatter(Z[sel, top[b]], Z[sel, top[a]], s=1, alpha=0.3, color='#1f4e79', rasterized=True)
                    if a == k - 1: A.set_xlabel('std ' + EST_NAMES[top[b]])
                    if b == 0: A.set_ylabel('std ' + EST_NAMES[top[a]])
            fig.tight_layout(); fig.savefig(os.path.join(png, f'features_pairs__{tag}.png'), dpi=100); plt.close(fig)
            hist_panels(os.path.join(png, f'target_hist__{tag}.png'), [Y[sel]], [EST_TARGET])
            fig, A = plt.subplots(figsize=(4.2, 4.2)); A.scatter(Y[sel], P[sel], s=1, alpha=0.3, color='#1f4e79', rasterized=True)
            lo, hi = float(np.nanmin(np.r_[Y[sel], P[sel]])), float(np.nanmax(np.r_[Y[sel], P[sel]])); A.plot([lo, hi], [lo, hi], color='k', lw=0.8)
            A.set_aspect('equal'); A.set_xlabel('true ' + EST_TARGET); A.set_ylabel('predicted ' + EST_TARGET)
            fig.tight_layout(); fig.savefig(os.path.join(png, f'pred_vs_true__{tag}.png'), dpi=110); plt.close(fig)
            hist_panels(os.path.join(png, f'residual_hist__{tag}.png'), [P[sel] - Y[sel]], ['pred - true ' + EST_TARGET])
        cap.append(f'features_hist__<group>.png: histogram per feature (est_features, standardised as fed with meta mu, sd); groups all, per family, per M.')
        cap.append(f'features_pairs__<group>.png: pairwise scatter (diagonal: histogram) of the 4 features with the largest |corr| with the target on the TRAIN split, in order {[EST_NAMES[j] for j in top]}.')
        cap.append(f'target_hist__<group>.png: histogram of the target {EST_TARGET} (a log, so linear axes).')
        cap.append(f'pred_vs_true__<group>.png: predicted vs true {EST_TARGET}, linear axes on the log quantity, black line = identity.')
        cap.append('residual_hist__<group>.png: histogram of pred - true (log10 units).')
        rows = []
        for f in sorted(set(fam)):
            for m in sorted(set(Mv[fam == f])):
                s = (fam == f) & (Mv == m); e = P[s] - Y[s]
                rows.append(table_row(f, int(m), float(np.sum(e ** 2)), int(s.sum()), float(Y[s].sum()), float((Y[s] ** 2).sum()), np.abs(e) / np.maximum(np.abs(Y[s]), 1e-300), int(s.sum())))
        write_csv(os.path.join(csvd, 'metrics_by_family_M.csv'), rows)
        fams = by_family_M_lines(os.path.join(png, 'rms_error_by_family_M.png'), {(r['family'], r['M']): dict(r, rms=math.sqrt(r['mse'])) for r in rows}, 'rms', 'rms error ' + EST_TARGET)
        cap.append(f'rms_error_by_family_M.png: rms of pred - true per (family, M) vs M, tab10 colours in the order {fams}.')
        e = P - Y
        check = dict(model=self.name, split=self.split, n_records_used=int(len(Y)), n_dropped_by_build=self.dropped, importance=[EST_NAMES[j] for j in top], importance_idx=top,
                     rms_log=float(np.sqrt(np.mean(e ** 2))) if len(e) else float('nan'), max_log=float(np.abs(e).max()) if len(e) else float('nan'),
                     rms_log_clipped=float(np.sqrt(np.mean((np.minimum(P, 0.0) - Y) ** 2))) if len(e) else float('nan'))
        if self.split == 'val':
            diffs = {k: abs(check[k] - float(man.get('val_' + k, float('nan')))) for k in ('rms_log', 'max_log', 'rms_log_clipped')}
            diffs['n_val'] = abs(len(Y) - int(man.get('n_val', -1)))
            check.update(manifest={k: man.get('val_' + k) for k in ('rms_log', 'max_log', 'rms_log_clipped')}, abs_diff=diffs, ok=all(math.isfinite(v) and v < TOL for v in diffs.values()))
        write_json(os.path.join(js, 'check.json'), check)
        with open(os.path.join(md, 'captions.md'), 'w') as fh:
            fh.write(f'# {self.name} — {self.split} split\n\nTable: metrics_by_family_M.csv (n, mse, relL2 = |pred-true|/|true| median/p90, explained variance).\n\n' + '\n\n'.join(cap) + '\n')
        return check

# ------------------------------------------------------------------ driver --------------------------------------------------
def sub_params(man, split):
    """(max_records, seed, policy) of the trainer's call for this split: the manifest's subsample on train, none on val"""
    if split != 'train': return (None, 0, 'redistribute')
    s = man.get('subsample') or {}
    return (s.get('max_records'), int(s.get('seed', 0) or 0), s.get('policy') or 'redistribute')

def code_shas():
    from ..training import datasets
    from .. import features, models
    from ..training import train_predictor, train_estimator
    return {os.path.basename(m.__file__) if m is not datasets else 'ml/training/datasets.py': sha256(m.__file__)
            for m in (datasets, features, models, train_predictor, train_estimator)} | {'training_artefacts.py': sha256(os.path.abspath(__file__))}

def find_history(name, wdir):
    for p in (os.path.join(wdir, 'history.json'), paths.results_file('training', 'history.json', name, make=False) if hasattr(paths, 'results_file') else None):
        if p and os.path.isfile(p): return p
    return None

def curves(name, man, wdir):
    md = out_dir('md', name, 'curves'); hp = find_history(name, wdir)
    if hp is None:
        with open(os.path.join(md, 'training_curves.md'), 'w') as fh: fh.write(f'# {name} training curves\n\nskipped: no per-epoch history in manifest (only best_epoch {man.get("best_epoch")}, epochs_run {man.get("epochs_run")}) and no history.json next to the weights or under results/training/json/{name}/.\n')
        return dict(curves='skipped: no per-epoch history')
    with open(hp) as fh: h = np.array(json.load(fh)['train_val_mse'], float)
    plt = _plt(); fig, a = plt.subplots(figsize=(5.2, 3.6)); ep = np.arange(len(h))
    a.plot(ep, h[:, 0], color='#1f4e79'); a.plot(ep, h[:, 1], color='#e6550d')
    if man.get('best_epoch') is not None: a.axvline(int(man['best_epoch']), color='k', lw=0.8)
    a.set_yscale('log'); a.set_xlabel('epoch'); a.set_ylabel('loss'); fig.tight_layout(); fig.savefig(os.path.join(out_dir('png', name, 'curves'), 'training_curves.png'), dpi=110); plt.close(fig)
    with open(os.path.join(md, 'training_curves.md'), 'w') as fh: fh.write(f'# {name} training curves\n\ntraining_curves.png: train loss (blue) and val loss (orange) vs epoch from {hp}; vertical line = best epoch {man.get("best_epoch")}.\n')
    return dict(curves=hp)

def run(models=MODELS_DEFAULT, device='cuda', dry_run=False, force=False, strict=False, data_train=None, data_val=None, settings_file=None):
    from ..training import datasets
    args = dict(data_train=data_train, data_val=data_val)
    info = {}
    for name in models:
        w, m = model_files(name); k = kind_of(name)
        info[name] = dict(kind=k, weights=w, manifest=m, present=os.path.isfile(w) and os.path.isfile(m), sha_weights=sha256(w), sha_manifest=sha256(m))
        print(f"{name}: kind {k}; weights {w} [{'present' if os.path.isfile(w) else 'ABSENT'}] sha256 {info[name]['sha_weights']}; manifest [{'present' if os.path.isfile(m) else 'ABSENT'}] sha256 {info[name]['sha_manifest']}", flush=True)
        if k is None: print(f'!!! {name}: unknown model kind (predictor3_* or estimator*)', flush=True); info[name]['present'] = False
    for sp in SPLITS:
        root = data_root_for(sp, args); set_data_root(root); n = datasets.count_on_disk(sp)
        print(f'split {sp}: data root {root} -> {paths.data_dir(sp)}; records on disk (meta.json) {n}', flush=True)
        for name in models:
            if info[name]['present']:
                man = json.load(open(info[name]['manifest'])); K = sub_params(man, sp)[0]
                print(f'  {name}: would load {"all clean records" if K is None else f"subsample K={K} seed={sub_params(man, sp)[1]} policy={sub_params(man, sp)[2]}"} (manifest n_{sp} {man.get("n_" + sp)}); outputs {paths.results_dir("validation", "png", SCHEME_PKG, "training_artefacts", name, sp, root=os.environ.get("HOI_RESULTS") or None)} (+csv/json/md)', flush=True)
    if dry_run: return 0
    keys, knote = subset_keys(settings_file)
    commit = deployed_commit(); csh = code_shas(); bad = []
    loaded = {}
    for name in models:
        if not info[name]['present']: print(f'!!! {name}: ABSENT -> skipped', flush=True); continue
        man = json.load(open(info[name]['manifest']))
        net, meta = load_predictor(name) if info[name]['kind'] == 'predictor' else load_est(name)
        loaded[name] = (net, meta, man)
    importance = {}
    for sp in SPLITS:
        set_data_root(data_root_for(sp, args))
        todo = {}
        for name, (net, meta, man) in loaded.items():
            dj = out_dir('json', name, sp); mk = os.path.join(dj, f"done_{info[name]['sha_weights'][:16]}.json")
            if os.path.isfile(mk) and not force:
                print(f'{name} {sp}: done marker {mk} present -> skipped (--force to redo)', flush=True)
                if info[name]['kind'] == 'estimator' and sp == 'train':
                    try: importance[name] = json.load(open(os.path.join(dj, 'check.json')))['importance_idx']
                    except (OSError, ValueError, KeyError): pass
                continue
            todo.setdefault(sub_params(man, sp), []).append(name)
        for (K, seed, policy), names in todo.items():
            t0 = time.time()
            stream, sinfo, bal = datasets.load_for_training(sp, None, K, seed, policy, role='train' if sp == 'train' else 'val')
            procs = {}
            for name in names:
                net, meta, man = loaded[name]; nexp = (sinfo.get('n_selected') if K else man.get('n_val')) or 0
                procs[name] = (PredProc if info[name]['kind'] == 'predictor' else EstProc)(name, net, meta, sp, nexp, keys)
            for recs in datasets.by_folder(stream):
                for p in procs.values(): p.consume(recs)
            for name, p in procs.items():
                net, meta, man = loaded[name]
                od = {e: out_dir(e, name, sp) for e in ('png', 'csv', 'json', 'md')}
                chk = p.finish(man, od, importance.get(name)) if isinstance(p, EstProc) else p.finish(man, od)
                if isinstance(p, EstProc) and sp == 'train': importance[name] = chk['importance_idx']
                sel = dict(stats=sinfo.get('stats') or sinfo.get('stats_pass1'), n_available=sinfo.get('n_available'), n_selected=sinfo.get('n_selected'))
                if K:
                    ms = man.get('subsample') or {}
                    sel.update(manifest_n_available=ms.get('n_available'), manifest_n_selected=ms.get('n_selected'), balance_equal=(bal == man.get('balance')),
                               selection_identical=bool(sinfo.get('n_selected') == ms.get('n_selected') and sinfo.get('n_available') == ms.get('n_available') and bal == man.get('balance')),
                               selection_note='same numpy code path (datasets.load_for_training / balanced_subsample, manifest seed and policy) as the trainer; identity checked on counts and the per-bucket balance table')
                    if not sel['selection_identical']: print(f'!!! {name} {sp}: subsample differs from the manifest (n_selected {sinfo.get("n_selected")} vs {ms.get("n_selected")}, balance equal {sel["balance_equal"]})', flush=True); bad.append((name, sp, 'selection'))
                chk['selection'] = sel; write_json(os.path.join(od['json'], 'check.json'), chk)
                if sp == 'val':
                    print(f"{name} val check vs manifest: abs diffs {chk.get('abs_diff')} -> {'OK' if chk.get('ok') else '!!! MISMATCH (> 1e-6)'}", flush=True)
                    if not chk.get('ok'): bad.append((name, sp, 'manifest metric'))
                write_json(os.path.join(od['json'], f"done_{info[name]['sha_weights'][:16]}.json"), dict(model=name, split=sp, sha_weights=info[name]['sha_weights'], date=time.strftime('%Y-%m-%d %H:%M'), wall=time.time() - t0))
                print(f'{name} {sp}: done ({time.time() - t0:.0f}s)', flush=True)
    for name, (net, meta, man) in loaded.items():
        cv = curves(name, man, os.path.dirname(info[name]['weights']))
        write_json(os.path.join(out_dir('json', name), 'provenance.json'), dict(
            model=name, kind=info[name]['kind'], commit=commit, weights=info[name]['weights'], manifest=info[name]['manifest'],
            sha256=dict(weights=info[name]['sha_weights'], manifest=info[name]['sha_manifest'], **csh),
            loader='REGISTRY["rHEM3"](eq, pred="ml3", pred_model=<tag>)._ml_pred (+ rhem3._check_pred_net)' if info[name]['kind'] == 'predictor' else 'ml.features.load_estimator (= rhem3 est="ml")',
            forward=f'numpy float64 forward (package path, models.Net.forward), GPU not used (--device {device} recorded only)',
            features_targets='ml/training/train_predictor.build' if info[name]['kind'] == 'predictor' else 'ml/training/train_estimator.build(ewom=0.3)',
            data_roots={sp: data_root_for(sp, args) for sp in SPLITS}, subset=knote, settings_file=settings_file, curves=cv, date=time.strftime('%Y-%m-%d %H:%M')))
    if bad: print(f'!!! {len(bad)} check(s) differ: {bad}' + (' (--strict: exit 1)' if strict else ' (not fatal; --strict makes it exit 1)'), flush=True)
    return 1 if (bad and strict) else 0

def _cli(a):
    import argparse
    ap = argparse.ArgumentParser(prog='training_artefacts', description='v2 training-artefact plots (see module docstring)')
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--models', nargs='+', default=list(MODELS_DEFAULT), help='space- and/or comma-separated model names')
    ap.add_argument('--device', default='cuda'); ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--force', action='store_true')
    ap.add_argument('--strict', action='store_true'); ap.add_argument('--settings-file', default=None)
    ap.add_argument('--data-train', default=os.environ.get('HOI_DATA_TRAIN')); ap.add_argument('--data-val', default=os.environ.get('HOI_DATA_VAL'))
    o = ap.parse_args(a)
    models = tuple(x for item in o.models for x in item.split(',') if x)
    return run(models=models, device=o.device, dry_run=o.dry_run, force=o.force, strict=o.strict, data_train=o.data_train, data_val=o.data_val, settings_file=o.settings_file)

if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
