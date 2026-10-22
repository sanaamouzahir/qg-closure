"""ml/Step1_NNpred_Step2_NoML_Step3_NNest/training_artefacts.py — training-artefact plots of the SANAA5-ML-v2 nets (vis lane
v2, Sanaa feedback 21 Oct): the NN predictor predictor3_v2 (per-cell CNN, rhem3 pred='ml3') and the NN estimator
estimator3_v2 (scalar MLP, rhem3 est='ml'), each on its OWN train and val records, train and val never pooled.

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
Sample-record / sample-run plots draw from the representative subset (benchmark.reference_fields.subset_physics_keys);
metrics, tables, histograms and scatters use the full own records.
Outputs (ml/artefact_vis layout, Sanaa rulings R1-R3 of 21 Oct: no code names on any canvas, every axis variable with its
formula, suptitle on every PNG via artefact_vis.titled_save):
  network inputs   results/validation/png/network_inputs/<predictor|estimator>/<split>/<model>__<tag>.png, one PNG per sample
                   record (predictor: 10 channels + target along x) or per sample run (estimator: 9 features + target over t);
                   captions results/validation/md/network_inputs/<kind>/<split>/<model>.md
  other figures    results/validation/<png|csv|json|md>/training_artefacts/<model>/<split|curves>/
  provenance       results/validation/json/training_artefacts/<model>/provenance.json; resume-safe done markers keyed by
                   the weights sha256 under the json tree of each split."""
import os, sys, json, hashlib, math, time, numpy as np

from ... import paths
from ...io.naming import parse_label, fmt
from .. import artefact_vis as AV

SCHEME_PKG = 'Step1_NNpredictor_noMLinStep2_Step3_NNestimator'      # provenance only (the artefact_vis tree is per model)
MODELS_DEFAULT = ('predictor3_v2', 'estimator3_v2')
SPLITS = ('train', 'val')
SPLIT_ENV = {'train': 'HOI_DATA_TRAIN', 'val': 'HOI_DATA_VAL'}
TOL = 1e-6
N_PROFILES = 12               # sample records (predictor) / sample runs (estimator) drawn as network-input figures
HIST_RECORDS = 2000           # about this many records feed the channel histograms (strided over the stream)

# ---- predictor input channels: mathtext transcription of ml/features.py:pred_channels3 (lines 112-116), in channel order.
# Time levels: t = t_n (record field 't'); u(t-2), u(t-1), u(t) = record fields uq, um, un; f(t-2), f(t-1), f(t) = fq, fm, fn
# (the right-hand side f(u) of u_t = f(u) at that level); h = record 'h'; kappa = record 'kappa'; Delta x = record 'dx'.
# s   = max(max_x |u(t) - u(t-1)|, 1e-300)                         features.py:112  (written $s$, defined in the caption)
# u_Q = features.quintic_u (features.py:105-107, weights QUINTIC_W line 103), u_H = features.hermite_u (features.py:51-54),
# s_Q = max(max_x |u_Q - u_H|, 1e-300)                             features.py:113
PRED_CH_LABELS = (
    r'$(u(t-2)-u(t))/s$',                          # features.py:115  (uq - un) / s
    r'$(u(t-1)-u(t))/s$',                          # features.py:115  (um - un) / s
    r'$h\,f(t-2)/s$',                              # features.py:115  h * fq / s
    r'$h\,f(t-1)/s$',                              # features.py:115  h * fm / s
    r'$h\,f(t)/s$',                                # features.py:115  h * fn / s
    r'$(u_Q-u_H)/s_Q$',                            # features.py:115  (uQ - uH) / sQ
    r'$\kappa/\max_x\kappa$',                      # features.py:115  kappa / (kappa.max() + 1e-300)
    r'$\log_{10}(h)/3$',                           # features.py:116  np.full(n, np.log10(h) / 3.0)
    r'$\log_{10}(4h\max_x\kappa/\Delta x^2)/5$',   # features.py:114,116  log10(xmax + 1e-12) / 5, xmax = h 4 kappa.max() / dx^2
    r'$\log_{10}(s_Q/s)/5$',                       # features.py:116  np.log10(sQ / s + 1e-300) / 5.0
)
PRED_CH_CODE = ('(uq - un) / s', '(um - un) / s', 'h * fq / s', 'h * fm / s', 'h * fn / s', '(uQ - uH) / sQ', 'kappa / (kappa.max() + 1e-300)',
                'np.log10(h) / 3.0', 'np.log10(xmax + 1e-12) / 5.0, xmax = h * 4.0 * kappa.max() / dx ** 2', 'np.log10(sQ / s + 1e-300) / 5.0')
# target: ml/training/train_predictor.py:build line 30  ((r['u1'] - uQ) / sQ), u1 = the converged state at t + h (rhem3 record u1)
PRED_TARGET = r'$(u_1-u_Q)/s_Q$'
# ---- estimator features: mathtext transcription of ml/features.py:est_features (lines 31-40), ewom = 0.3 (train_estimator.build).
# alpha = record 'alpha'; n = alpha.size; e_b = 0.3 h ||alpha||_2 + 1e-300 (line 31); e_s = spectral_estimate(...) + 1e-300 (line 32,
# features.py:17-27); hat alpha_k = rfft(alpha), m = n//2 + 1 (line 33); kappa bar = mean_x kappa.
EST_LABELS = (
    r'$\log_{10}(0.3h\|\alpha\|_2)$',                                          # features.py:31,39  np.log10(eb)
    r'$\log_{10}(e_s/e_b)$',                                                   # features.py:32,39  np.log10(es / eb)
    r'$\log_{10}h$',                                                           # features.py:39  np.log10(h)
    r'$\log_{10}(4h\max_x\kappa/\Delta x^2)$',                                 # features.py:38,39  np.log10(xmax + 1e-12)
    r'$\log_{10}(4h\overline{\kappa}/\Delta x^2)$',                            # features.py:38,39  np.log10(xmean + 1e-12)
    r'$\log_{10}(\|\alpha\|_2/(\sqrt{n}\max_x|\alpha|))$',                     # features.py:40  flatness
    r'$\log_{10}(\sum_{k<m/8}|\hat\alpha_k|^2/\sum_k|\hat\alpha_k|^2)$',      # features.py:37,40  band 1
    r'$\log_{10}(\sum_{m/8\leq k<m/4}|\hat\alpha_k|^2/\sum_k|\hat\alpha_k|^2)$',   # features.py:37,40  band 2
    r'$\log_{10}(\sum_{m/4\leq k<m/2}|\hat\alpha_k|^2/\sum_k|\hat\alpha_k|^2)$',   # features.py:37,40  band 3
)
EST_CODE = ('np.log10(eb), eb = 0.3 * h * np.linalg.norm(alpha) + 1e-300', 'np.log10(es / eb), es = spectral_estimate(alpha, h, mean(kappa), dx) + 1e-300',
            'np.log10(h)', 'np.log10(xmax + 1e-12), xmax = h * 4.0 * kappa.max() / dx ** 2', 'np.log10(xmean + 1e-12), xmean = h * 4.0 * kappa.mean() / dx ** 2',
            'np.log10(np.linalg.norm(alpha) / (np.sqrt(n) * np.abs(alpha).max() + 1e-300) + 1e-12)',
            'np.log10(ah[:m // 8].sum() / tot + 1e-12)', 'np.log10(ah[m // 8:m // 4].sum() / tot + 1e-12)', 'np.log10(ah[m // 4:m // 2].sum() / tot + 1e-12)')
# target: ml/training/train_estimator.py:build line 18  np.log10(r['e_sharp'] / eb), eb = est_features' e_b (= the record's
# e_bound = 0.3 h ||alpha||_2, rhem3.py record, up to the + 1e-300 guard)
EST_TARGET = r'$\log_{10}(e_{\rm sharp}/e_{\rm bound})$'
# axis formulas (R2)
F_MSE = r'${\rm mse}=\overline{(\hat y-y)^2}$'
F_RMS = r'${\rm rms}=\sqrt{\overline{(\hat y-y)^2}}$'
F_RELL2 = r'$\log_{10}(\|\hat y-y\|_2/\|y\|_2)$'
F_RES = r'residual $\hat y-y$'

def kind_of(name): return 'predictor' if name.startswith('predictor3') else ('estimator' if name.startswith('estimator') else None)

def fam_words(fam, short=False):
    """plain-words family label (R1): artefact_vis.family_words (agent D); local fallback = 'problem family <n>' (no code)"""
    f = getattr(AV, 'family_words', None)
    if f is not None: return f(fam, short=short)
    return 'problem family ' + ''.join(c for c in str(fam) if c.isdigit())

def M_words(M):
    f = getattr(AV, 'M_label', None)
    return f(M) if f is not None else r'$M = %d$' % int(M)

def sha256(p):
    if not p or not os.path.isfile(p): return None
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def out_dir(ext, name, *sub):
    """artefact_vis layout: results/validation/<ext>/training_artefacts/<model>/<sub...>/"""
    return AV.artefact_dir(ext, name, *sub)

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
    return tk in keys or (tk[0] + '_t' + tk[1]) in keys or d['physics'] in keys

def pick_spread(pool):
    """up to N_PROFILES items of {bucket: item}, evenly spread over the sorted (family, M, Nt) buckets"""
    ks = sorted(pool)
    if not ks: return []
    pick = sorted(set(np.linspace(0, len(ks) - 1, min(N_PROFILES, len(ks))).round().astype(int).tolist()))
    return [(ks[i], pool[ks[i]]) for i in pick]

def safe_tag(s): return ''.join(c if (c.isalnum() or c in '._-') else '_' for c in str(s))

# ------------------------------------------------------------------ plotting helpers ----------------------------------------
def _plt(): return AV._plt()

def _fin(a): a = np.asarray(a, dtype=float).ravel(); return a[np.isfinite(a)]

def hist_panels(path, model, split, cols, xlabels, titles=None):
    """one histogram panel per column (cols: list of 1-D arrays); log counts; xlabels mathtext (checked)"""
    plt = _plt(); k = len(cols); nc = min(5, k); nr = int(math.ceil(k / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.8 * nr), squeeze=False)
    for i in range(nr * nc):
        a = ax[i // nc][i % nc]
        if i >= k: a.set_visible(False); continue
        v = _fin(cols[i])
        if v.size: a.hist(v, bins=80, color=AV.C_TRAIN if split == 'train' else AV.C_VAL, log=True)
        a.set_xlabel(AV.check_label(xlabels[i]), fontsize=8); a.set_ylabel('count')
        if titles: a.set_title(AV.check_label(titles[i]), fontsize=9)
    fig.tight_layout(); return AV.titled_save(fig, path, model, split)

def overlay_panels(path, model, split, S, ylabel):
    """one panel per sample record: true target (black, solid) and prediction (dashed) along x = cell centre; legend"""
    plt = _plt(); k = len(S); nc = min(4, k); nr = int(math.ceil(k / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(3.6 * nc, 2.8 * nr), squeeze=False)
    for i in range(nr * nc):
        a = ax[i // nc][i % nc]
        if i >= k: a.set_visible(False); continue
        s = S[i]; xs = s['x']
        a.plot(xs, s['y'], color=AV.C_TRUE, lw=1.2, label=r'true $y$'); a.plot(xs, s['p'], color=AV.C_PRED, lw=1.0, ls='--', label=r'predicted $\hat y$')
        a.set_xlabel(r'$x$'); a.set_ylabel(AV.check_label(ylabel)); a.set_title(AV.check_label(fam_words(s['fam'], short=True) + ', ' + M_words(s['M'])), fontsize=9)
        a.legend(fontsize=7)
    fig.tight_layout(); return AV.titled_save(fig, path, model, split)

def by_family_M_lines(path, model, split, groups, value_key, ylabel, logy=False):
    """groups: {(family, M): row}; one line per family (legend = the family in words with its equation) of value vs M"""
    plt = _plt(); fams = sorted({f for f, _ in groups}); fig, a = plt.subplots(figsize=(6.4, 4.0))
    for i, f in enumerate(fams):
        Ms = sorted(M for g, M in groups if g == f); v = [groups[(f, M)][value_key] for M in Ms]
        a.plot(Ms, v, marker='o', color=plt.cm.tab10(i % 10), label=AV.check_label(fam_words(f)))
    a.set_xscale('log', base=2); a.set_xlabel(r'grid size $M$'); a.set_ylabel(AV.check_label(ylabel))
    if logy: a.set_yscale('log')
    if fams: a.legend(fontsize=6, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout(); AV.titled_save(fig, path, model, split); return fams

def ev_per_M(path, model, split, rowsM):
    """both explained-variance definitions per M, from the same population (every target value of that M); legend"""
    plt = _plt(); fig, a = plt.subplots(figsize=(5.6, 3.8)); Ms = [r['M'] for r in rowsM]
    a.plot(Ms, [r['explained_variance_uncentred'] for r in rowsM], marker='o', color='C0', label=AV.EV_UNCENTRED)
    a.plot(Ms, [r['explained_variance_centred'] for r in rowsM], marker='s', color='C1', label=AV.EV_CENTRED)
    a.set_xscale('log', base=2); a.set_xlabel(r'grid size $M$'); a.set_ylabel(r'explained variance, $r=\hat y-y$'); a.legend(fontsize=8)
    fig.tight_layout(); return AV.titled_save(fig, path, model, split)

def write_csv(path, rows):
    import csv
    if not rows: open(path, 'w').close(); return
    keys = list(rows[0])
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow(r)

def table_row(family, M, err2_sum, ncells, y_sum, y2_sum, rel, nrec):
    """n, mse, relL2 median / p90 and BOTH explained variances over every target value of the group (r = pred - y):
    uncentred 1 - mean(r^2)/mean(y^2) = 1 - SSE/sum y^2; centred 1 - mse/var(y) = 1 - SSE/SST"""
    sst = y2_sum - y_sum ** 2 / ncells if ncells else float('nan')
    rel = _fin(rel)
    return dict(family=family, M=M, n=int(nrec), mse=err2_sum / ncells if ncells else float('nan'),
                relL2_median=float(np.median(rel)) if rel.size else float('nan'), relL2_p90=float(np.percentile(rel, 90)) if rel.size else float('nan'),
                explained_variance_uncentred=1.0 - err2_sum / y2_sum if (ncells and y2_sum > 0) else float('nan'),
                explained_variance_centred=1.0 - err2_sum / sst if (ncells and sst > 0) else float('nan'))

def mapping_md(name):
    """the code-name <-> words mapping (ruling R3) for the caption files"""
    fams = getattr(AV, 'FAMILY_WORDS', {})
    lines = [f'Code names (file and folder names only; never on the canvas): `{name}` = "{AV.step_title(name)}"; split `train` = "training records", `val` = "validation records".']
    if fams: lines.append('Families: ' + '; '.join(f'`{k}` = {v}' for k, v in sorted(fams.items())) + ' (artefact_vis.FAMILY_WORDS).')
    else: lines.append('Families: artefact_vis.family_words absent -> local fallback "problem family <n>" (n = the digit of the family code).')
    return '\n\n'.join(lines)

PRED_DEFS_MD = ('Definitions (transcribed from the code; $t=t_n$ is the record time, $h$ the step):\n'
                '- $u(t-2)$, $u(t-1)$, $u(t)$ = record fields `uq`, `um`, `un`; $f(t-2)$, $f(t-1)$, $f(t)$ = `fq`, `fm`, `fn`, the right-hand side $f(u)$ of $u_t=f(u)$ at that level.\n'
                '- $s=\\max(\\max_x|u(t)-u(t-1)|,10^{-300})$ (ml/features.py:pred_channels3 line 112).\n'
                '- $u_Q=10u(t-2)+3hf(t-2)+9u(t-1)+18hf(t-1)-18u(t)+9hf(t)$, the action-free quintic Hermite predictor (features.quintic_u, lines 103-107).\n'
                '- $u_H=5u(t-1)-4u(t)+h(2f(t-1)+4f(t))$, the two-level cubic Hermite extrapolation (features.hermite_u, lines 51-54).\n'
                '- $s_Q=\\max(\\max_x|u_Q-u_H|,10^{-300})$ (line 113).\n'
                '- $u_1$ = record field `u1`, the converged (corrected) state at $t+h$ (rhem3.py record).\n'
                '- $\\kappa$ = record `kappa` (the conductivity at $u(t)$), $\\Delta x$ = record `dx`.\n'
                '- guards in the code (not drawn in the labels): $+10^{-300}$ in the denominator of channel 6 and inside the log of channel 9; $+10^{-12}$ inside the log of channel 8.\n'
                '- target $y=(u_1-u_Q)/s_Q$ (ml/training/train_predictor.py:build line 30); prediction $\\hat y$ = net output.')
EST_DEFS_MD = ('Definitions (transcribed from ml/features.py:est_features, ewom = 0.3 as train_estimator.build):\n'
               '- $\\alpha$ = record field `alpha`, $n$ its length; $e_b=0.3h\\|\\alpha\\|_2+10^{-300}$ (line 31).\n'
               '- $e_s=h\\|{\\rm Re}\\,\\mathcal{F}^{-1}[w(h\\lambda_k)\\hat\\alpha_k]\\|_2+10^{-300}$ with $\\lambda_k=-4\\overline{\\kappa}\\sin^2(\\pi k/n)/\\Delta x^2$ and $w=E_{W\\omega}/E$ the ratio of the scheme polynomials (features.spectral_estimate, lines 17-27; line 32).\n'
               '- $\\hat\\alpha_k$ = rfft($\\alpha$), $m=n/2+1$ its length (integer division); the bands sum $|\\hat\\alpha_k|^2$ over $[0,m/8)$, $[m/8,m/4)$, $[m/4,m/2)$ (integer division) divided by the total (line 37).\n'
               '- guards in the code (not drawn in the labels): $+10^{-12}$ inside the logs of channels 3, 4, 5 and the three bands; $+10^{-300}$ in the flatness denominator.\n'
               '- $\\overline{\\kappa}$ = mean over $x$ of record `kappa`; $\\Delta x$ = record `dx`.\n'
               '- target $y=\\log_{10}(e_{\\rm sharp}/e_{\\rm bound})$ with $e_{\\rm sharp}$ = record `e_sharp` and $e_{\\rm bound}=e_b$ above (= the record\'s `e_bound` $0.3h\\|\\alpha\\|_2$; train_estimator.build line 18); $\\hat y$ = net output on the standardised features $(\\phi-\\mu)/\\sigma$ (meta mu, sd).')

def channel_list_md(labels, codes, src):
    return '\n'.join(f'- channel {j}: {labels[j]}  — code `{codes[j]}` ({src})' for j in range(len(labels)))

def loss_md(kind, man):
    """the loss as the v2 JAX trainers compute it (models_jax.fit history (train, val)), for curves captions / labels"""
    if kind == 'predictor':
        return ('per-cell mean squared error ${\\rm mse}=\\overline{(\\hat y-y)^2}$ of $y=(u_1-u_Q)/s_Q$; training = record-weighted mean over the epoch\'s '
                'batches of the batch mse (models_jax.fit); validation = unweighted mean over resolution groups $M$ of the per-group mse')
    lw = man.get('loss') if isinstance(man.get('loss'), dict) else None
    if lw and lw.get('kind') == 'asym':
        return (f'asymmetric squared error $\\overline{{w(\\hat y-y)^2}}$, $w={lw.get("under_weight")}$ where $\\hat y<y$ else 1 (models_jax._asym_sq), '
                'of $y=\\log_{10}(e_{\\rm sharp}/e_{\\rm bound})$; training = record-weighted batch mean; validation = the same weighted loss over all records')
    return ('mean squared error ${\\rm mse}=\\overline{(\\hat y-y)^2}$ over records of $y=\\log_{10}(e_{\\rm sharp}/e_{\\rm bound})$; training = record-weighted '
            'mean over the epoch\'s batches of the batch mse (models_jax.fit); validation = the mse over all validation records')

def loss_label(kind, man):
    lw = man.get('loss') if isinstance(man.get('loss'), dict) else None
    if kind == 'estimator' and lw and lw.get('kind') == 'asym': return r'loss $\overline{w(\hat y-y)^2}$, $w=%s$ if $\hat y<y$ else $1$' % lw.get('under_weight')
    return r'loss ${\rm mse}=\overline{(\hat y-y)^2}$'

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
            b = (fam, M, Nt)
            if b in self.samp_all and (not sub or b in self.samp_sub): continue
            n = y.size; dx = float(r['dx'])
            item = dict(X=Xs[j], y=y, p=p, fam=fam, M=M, Nt=Nt, x=(np.arange(n) + 0.5) * dx, folder=os.path.basename(r['_folder']), idx=int(r['_idx']),
                        tag=safe_tag(os.path.basename(r['_folder']) + '__rec' + str(int(r['_idx']))), t=float(r['t']) if 't' in r else None)
            self.samp_all.setdefault(b, item)
            if sub: self.samp_sub.setdefault(b, item)
    def finish(self, man, odir):
        png, csvd, md, js = odir['png'], odir['csv'], odir['md'], odir['json']; cap = []
        pool, note = (self.samp_sub, 'representative subset') if self.samp_sub else (self.samp_all, 'FULL pool (no record of this split in the representative subset)')
        if not self.samp_sub: print(f'!!! WARNING {self.name} {self.split}: 0 records in the representative subset; sample-record plots fall back to the FULL pool', flush=True)
        S = [it for _, it in pick_spread(pool)]
        labels = [PRED_CH_LABELS[c] for c in self.ch]; codes = [PRED_CH_CODE[c] for c in self.ch]
        # ---- network inputs: one PNG per sample record = every channel + the target (last) along x
        idir = AV.inputs_dir(self.name, self.split); imd = AV.inputs_md_dir(self.name, self.split); ifiles = []
        for s in S:
            panels = [dict(title=f'channel {j}', ylabel=labels[j], curves=[(s['x'], s['X'][j], None)]) for j in range(len(labels))]
            panels.append(dict(title='target', ylabel=PRED_TARGET, curves=[(s['x'], s['y'], None)]))
            fn = self.name + '__' + s['tag'] + '.png'; AV.network_inputs_figure(os.path.join(idir, fn), self.name, self.split, panels, r'$x$')
            ifiles.append((fn, s))
        flist = '\n'.join(f"- {fn}: {fam_words(s['fam'])}, $M={s['M']}$, $N_t={s['Nt']}$; run `{s['folder']}`, record {s['idx']}"
                          + ('' if s['t'] is None else f", $t={s['t']:.6g}$") for fn, s in ifiles)
        with open(os.path.join(imd, self.name + '.md'), 'w', encoding='utf-8') as fh:
            fh.write(f'# Network inputs — {AV.step_title(self.name, self.split)}\n\n' + mapping_md(self.name) + '\n\n'
                     f'One PNG per sample record (`{self.name}__<run label>__rec<record index>.png`): the {len(labels)} input channels exactly as fed to the net '
                     f'(ml/features.py:pred_channels3 via ml/training/train_predictor.build, channel selection meta["channels"] = {self.ch}; panel "channel j" = net input j) '
                     'and the target as the LAST panel, along $x$ = the cell centre $x_i=(i+1/2)\\Delta x$, $i=0..n-1$ (the grid of equations/conduction.py:20, '
                     'lowmach.py:24; $\\Delta x$ = record `dx`, $n$ = the record length). '
                     f'Records from the {note}, one per (family, $M$, $N_t$) bucket, spread over the buckets. The three history levels $t-2$, $t-1$, $t$ enter as '
                     'separate channels, so they are separate panels.\n\n'
                     + channel_list_md(labels, codes, 'ml/features.py:pred_channels3') + f'\n- target: {PRED_TARGET}  — code `(r["u1"] - uQ) / sQ` (ml/training/train_predictor.py:build)\n\n'
                     + PRED_DEFS_MD + '\n\nFiles:\n' + flist + '\n')
        # ---- other figures
        if S:
            overlay_panels(os.path.join(png, 'pred_vs_true_profiles.png'), self.name, self.split, S, PRED_TARGET)
            cap.append('pred_vs_true_profiles.png: one panel per sample record (the records of the network-input figures, same order): true target $y=(u_1-u_Q)/s_Q$ black solid, '
                       'prediction $\\hat y$ dashed, along $x$ (cell centres); panel title = the family in words and $M$. Records: '
                       + '; '.join(f"{j + 1}: `{s['folder']}` #{s['idx']}" for j, s in enumerate(S)) + '.')
        hist_panels(os.path.join(png, 'inputs_hist.png'), self.name, self.split, [np.concatenate(h) if h else np.array([]) for h in self.hx], labels,
                    titles=[f'channel {j}' for j in range(len(labels))])
        cap.append(f'inputs_hist.png: histogram (log count) per input channel over every cell of every {self.stride}-th record of the {self.split} records ({self.cnt} records, full own pool); x labels = the channel definitions.')
        hist_panels(os.path.join(png, 'targets_hist.png'), self.name, self.split, [np.concatenate(self.hy) if self.hy else np.array([])], [PRED_TARGET], titles=['target'])
        cap.append('targets_hist.png: histogram (log count) of the target $y=(u_1-u_Q)/s_Q$ over the same cells.')
        hist_panels(os.path.join(png, 'relL2_hist.png'), self.name, self.split, [np.log10(np.maximum(_fin(self.rel_all), 1e-300))], [F_RELL2])
        cap.append(f'relL2_hist.png: per-record relative L2 error $\\|\\hat y-y\\|_2/\\|y\\|_2$ (log10; norms over the cells of the record), all {self.cnt} records.')
        rows = [table_row(f, M, *a[:4], a[4], a[5]) for (f, M), a in sorted(self.g.items())]
        rowsM = [table_row('all', M, *a[:4], a[4], a[5]) for M, a in sorted(self.gM.items())]
        write_csv(os.path.join(csvd, 'metrics_by_family_M.csv'), rows); write_csv(os.path.join(csvd, 'metrics_by_M.csv'), rowsM)
        if rowsM: ev_per_M(os.path.join(png, 'explained_variance_per_M.png'), self.name, self.split, rowsM)
        cap.append(f'explained_variance_per_M.png: both explained-variance definitions per $M$, from the SAME population (every target value of every record of that $M$; '
                   f'$r=\\hat y-y$): uncentred {AV.EV_UNCENTRED} and centred {AV.EV_CENTRED}, both computed here from the same pred/true arrays (csv metrics_by_M.csv, '
                   'columns explained_variance_uncentred / explained_variance_centred).')
        fams = by_family_M_lines(os.path.join(png, 'mse_by_family_M.png'), self.name, self.split, {(r['family'], r['M']): r for r in rows}, 'mse', F_MSE, logy=True)
        cap.append(f'mse_by_family_M.png: per-cell {F_MSE} over every cell of every record of each (family, $M$) vs $M$, one line per family (legend in words + equation; codes {fams}).')
        mse_n = {str(n): v[0] / v[1] for n, v in sorted(self.per_n.items())}
        check = dict(model=self.name, split=self.split, n_records=self.cnt, n_nonfinite_skipped=self.nonfinite, mse_per_n=mse_n,
                     val_residual_rms=float(np.sqrt(np.mean(list(mse_n.values())))) if mse_n else float('nan'),
                     network_inputs=[os.path.join(idir, fn) for fn, _ in ifiles])
        if self.split == 'val':
            ref = {str(k): float(v) for k, v in (man.get('val_mse_per_n') or {}).items()}
            diffs = {k: abs(mse_n.get(k, float('nan')) - ref[k]) for k in ref}
            diffs['val_residual_rms'] = abs(check['val_residual_rms'] - float(man.get('val_residual_rms', float('nan'))))
            diffs['n_val'] = abs(self.cnt - int(man.get('n_val', -1)))
            check.update(manifest_val_mse_per_n=ref, manifest_val_residual_rms=man.get('val_residual_rms'), abs_diff=diffs,
                         ok=all(math.isfinite(v) and v < TOL for v in diffs.values()) and set(ref) == set(mse_n))
        write_json(os.path.join(js, 'check.json'), check)
        icap = os.path.join(AV.inputs_md_dir(self.name, self.split, make=False), self.name + '.md')
        with open(os.path.join(md, 'captions.md'), 'w', encoding='utf-8') as fh:
            fh.write(f'# {AV.step_title(self.name, self.split)}\n\n' + mapping_md(self.name) + '\n\n' + PRED_DEFS_MD + '\n\n'
                     'Tables: metrics_by_family_M.csv, metrics_by_M.csv (n, mse, relL2 median/p90, explained_variance_uncentred, explained_variance_centred).\n\n'
                     f'Network-input figures (sample records, {note}): {AV.inputs_dir(self.name, self.split, make=False)} (caption {icap}).\n\n'
                     + '\n\n'.join(cap) + '\n')
        return check

class EstProc:
    """scalar estimator: build (train_estimator.build, ewom 0.3) per record so family / M stay aligned; numpy forward"""
    def __init__(self, name, net, meta, split, n_expected, keys):
        self.name, self.net, self.meta, self.split, self.keys = name, net, meta, split, keys
        self.mu, self.sd = np.asarray(meta['mu'], float), np.asarray(meta['sd'], float)
        self.X, self.Y, self.fam, self.M = [], [], [], []; self.dropped = 0
        self.runs_sub = {}; self.runs_all = {}
    def consume(self, recs):
        from ..training.train_estimator import build
        xs, ys, ts = [], [], []
        for r in recs:
            x, y = build([r], ewom=0.3)
            if not len(x): self.dropped += 1; continue
            self.X.append(x[0]); self.Y.append(y[0, 0]); self.fam.append(str(r['kind'])); self.M.append(int(r['M']))
            xs.append(x[0]); ys.append(y[0, 0]); ts.append(float(r['t']) if 't' in r else float('nan'))
        if not xs: return
        r = recs[0]; b = (str(r['kind']), int(r['M']), int(r['N'])); sub = record_in_subset(r['_folder'], self.keys)
        if b in self.runs_all and (not sub or b in self.runs_sub): return
        ts = np.array(ts); has_t = bool(np.all(np.isfinite(ts)))
        item = dict(X=np.array(xs), y=np.array(ys), t=ts if has_t else np.arange(len(xs), dtype=float), has_t=has_t, fam=b[0], M=b[1], Nt=b[2],
                    folder=os.path.basename(r['_folder']), tag=safe_tag(os.path.basename(r['_folder'])))
        self.runs_all.setdefault(b, item)
        if sub: self.runs_sub.setdefault(b, item)
    def finish(self, man, odir, importance=None):
        png, csvd, md, js = odir['png'], odir['csv'], odir['md'], odir['json']; cap = []
        X = np.array(self.X); Y = np.array(self.Y); Z = (X - self.mu) / self.sd if len(X) else np.zeros((0, len(EST_LABELS)))
        P = self.net.forward(Z)[:, 0] if len(X) else np.zeros(0)
        fam = np.array(self.fam); Mv = np.array(self.M)
        if importance is None:
            c = [abs(np.corrcoef(Z[:, j], Y)[0, 1]) if (len(Y) > 1 and np.std(Z[:, j]) > 0) else 0.0 for j in range(Z.shape[1])]
            importance = [int(j) for j in np.argsort(c)[::-1][:4]]
        top = importance; plt = _plt()
        # ---- network inputs: one PNG per sample run = the 9 features (as computed, before standardisation) + target over the run
        pool, note = (self.runs_sub, 'representative subset') if self.runs_sub else (self.runs_all, 'FULL pool (no run of this split in the representative subset)')
        if not self.runs_sub: print(f'!!! WARNING {self.name} {self.split}: 0 runs in the representative subset; sample-run plots fall back to the FULL pool', flush=True)
        R = [it for _, it in pick_spread(pool)]
        idir = AV.inputs_dir(self.name, self.split); imd = AV.inputs_md_dir(self.name, self.split); ifiles = []
        for s in R:
            panels = [dict(title=f'channel {j}', ylabel=EST_LABELS[j], curves=[(s['t'], s['X'][:, j], None)]) for j in range(len(EST_LABELS))]
            panels.append(dict(title='target', ylabel=EST_TARGET, curves=[(s['t'], s['y'], None)]))
            fn = self.name + '__' + s['tag'] + '.png'; AV.network_inputs_figure(os.path.join(idir, fn), self.name, self.split, panels, r'$t$' if s['has_t'] else 'step index')
            ifiles.append((fn, s))
        flist = '\n'.join(f"- {fn}: {fam_words(s['fam'])}, $M={s['M']}$, $N_t={s['Nt']}$; run `{s['folder']}`, {len(s['y'])} records" for fn, s in ifiles)
        with open(os.path.join(imd, self.name + '.md'), 'w', encoding='utf-8') as fh:
            fh.write(f'# Network inputs — {AV.step_title(self.name, self.split)}\n\n' + mapping_md(self.name) + '\n\n'
                     f'One PNG per sample run (`{self.name}__<run label>.png`): the {len(EST_LABELS)} scalar features exactly as computed (ml/features.py:est_features via '
                     'ml/training/train_estimator.build, ewom 0.3; drawn BEFORE the standardisation $(\\phi-\\mu)/\\sigma$ the net applies) and the target as the LAST panel, '
                     'one point per record of the run (records dropped by build are absent), against $t$ = the record time `t` (= $t_n$ of the step; "step index" when the '
                     f'records carry no `t`). One run per PNG. Runs from the {note}, one per (family, $M$, $N_t$) bucket, spread over the buckets.\n\n'
                     + channel_list_md(EST_LABELS, EST_CODE, 'ml/features.py:est_features') + f'\n- target: {EST_TARGET}  — code `np.log10(r["e_sharp"] / eb)` (ml/training/train_estimator.py:build)\n\n'
                     + EST_DEFS_MD + '\n\nFiles:\n' + flist + '\n')
        # ---- other figures, per group (all / per family / per M)
        groups = [('all', 'all records', np.ones(len(Y), bool))] + [('family-' + f, fam_words(f, short=True), fam == f) for f in sorted(set(fam))] \
                 + [('M-' + str(m), M_words(m), Mv == m) for m in sorted(set(Mv))]
        zl = ['standardised ' + EST_LABELS[j] for j in range(len(EST_LABELS))]
        col = AV.C_TRAIN if self.split == 'train' else AV.C_VAL
        for tag, words, sel in groups:
            if not sel.any(): continue
            hist_panels(os.path.join(png, f'features_hist__{tag}.png'), self.name, self.split, [Z[sel, j] for j in range(Z.shape[1])], zl,
                        titles=[f'channel {j}, ' + words for j in range(Z.shape[1])])
            k = len(top); fig, ax = plt.subplots(k, k, figsize=(2.8 * k, 2.8 * k), squeeze=False)
            for a in range(k):
                for b in range(k):
                    A = ax[a][b]
                    if a == b: A.hist(_fin(Z[sel, top[a]]), bins=60, color=col)
                    else: A.scatter(Z[sel, top[b]], Z[sel, top[a]], s=1, alpha=0.3, color=col, rasterized=True)
                    if a == k - 1: A.set_xlabel(AV.check_label(zl[top[b]]), fontsize=6)
                    if b == 0: A.set_ylabel(AV.check_label(zl[top[a]] if a else 'count'), fontsize=6)
                    if a == 0 and b == 0: A.set_title(AV.check_label(words), fontsize=8)
            fig.tight_layout(); AV.titled_save(fig, os.path.join(png, f'features_pairs__{tag}.png'), self.name, self.split, dpi=100)
            hist_panels(os.path.join(png, f'target_hist__{tag}.png'), self.name, self.split, [Y[sel]], [EST_TARGET], titles=[words])
            fig, A = plt.subplots(figsize=(4.6, 4.6)); A.scatter(Y[sel], P[sel], s=1, alpha=0.3, color=col, rasterized=True, label='records')
            lo, hi = float(np.nanmin(np.r_[Y[sel], P[sel]])), float(np.nanmax(np.r_[Y[sel], P[sel]])); A.plot([lo, hi], [lo, hi], color='k', lw=0.8, label=r'identity $\hat y=y$')
            A.set_aspect('equal'); A.set_xlabel(AV.check_label(r'true $y=\log_{10}(e_{\rm sharp}/e_{\rm bound})$')); A.set_ylabel(r'predicted $\hat y$')
            A.set_title(AV.check_label(words), fontsize=9); A.legend(fontsize=7, markerscale=6)
            fig.tight_layout(); AV.titled_save(fig, os.path.join(png, f'pred_vs_true__{tag}.png'), self.name, self.split)
            hist_panels(os.path.join(png, f'residual_hist__{tag}.png'), self.name, self.split, [P[sel] - Y[sel]], [F_RES + r', $y=\log_{10}(e_{\rm sharp}/e_{\rm bound})$'], titles=[words])
        cap.append('features_hist__<group>.png: histogram per feature, standardised as fed to the net, $(\\phi-\\mu)/\\sigma$ with meta mu, sd; groups all, per family, per $M$ (panel title).')
        cap.append(f'features_pairs__<group>.png: pairwise scatter (diagonal: histogram) of the 4 standardised features with the largest |corr| with the target on the TRAIN split, in order {[EST_LABELS[j] for j in top]}.')
        cap.append(f'target_hist__<group>.png: histogram of the target $y$ = {EST_TARGET} (a log, so linear axes).')
        cap.append(f'pred_vs_true__<group>.png: predicted $\\hat y$ vs true $y$ = {EST_TARGET}, linear axes on the log quantity, black line = identity.')
        cap.append('residual_hist__<group>.png: histogram of the residual $\\hat y-y$ (log10 units).')
        def rowof(fm, m, s):
            e = P[s] - Y[s]
            return table_row(fm, int(m), float(np.sum(e ** 2)), int(s.sum()), float(Y[s].sum()), float((Y[s] ** 2).sum()), np.abs(e) / np.maximum(np.abs(Y[s]), 1e-300), int(s.sum()))
        rows = [rowof(f, m, (fam == f) & (Mv == m)) for f in sorted(set(fam)) for m in sorted(set(Mv[fam == f]))]
        rowsM = [rowof('all', m, Mv == m) for m in sorted(set(Mv))]
        write_csv(os.path.join(csvd, 'metrics_by_family_M.csv'), rows); write_csv(os.path.join(csvd, 'metrics_by_M.csv'), rowsM)
        fams = by_family_M_lines(os.path.join(png, 'rms_error_by_family_M.png'), self.name, self.split, {(r['family'], r['M']): dict(r, rms=math.sqrt(r['mse'])) for r in rows}, 'rms',
                                 F_RMS + r', $y=\log_{10}(e_{\rm sharp}/e_{\rm bound})$')
        cap.append(f'rms_error_by_family_M.png: {F_RMS} over the records of each (family, $M$) vs $M$, one line per family (legend in words + equation; codes {fams}).')
        if rowsM: ev_per_M(os.path.join(png, 'explained_variance_per_M.png'), self.name, self.split, rowsM)
        cap.append(f'explained_variance_per_M.png: both explained-variance definitions per $M$ over the records of that $M$ (same population, $r=\\hat y-y$): {AV.EV_UNCENTRED} and {AV.EV_CENTRED}, both computed here from the same pred/true arrays (csv metrics_by_M.csv).')
        e = P - Y
        check = dict(model=self.name, split=self.split, n_records_used=int(len(Y)), n_dropped_by_build=self.dropped, importance=[EST_CODE[j] for j in top], importance_idx=top,
                     rms_log=float(np.sqrt(np.mean(e ** 2))) if len(e) else float('nan'), max_log=float(np.abs(e).max()) if len(e) else float('nan'),
                     rms_log_clipped=float(np.sqrt(np.mean((np.minimum(P, 0.0) - Y) ** 2))) if len(e) else float('nan'),
                     network_inputs=[os.path.join(idir, fn) for fn, _ in ifiles])
        if self.split == 'val':
            diffs = {k: abs(check[k] - float(man.get('val_' + k, float('nan')))) for k in ('rms_log', 'max_log', 'rms_log_clipped')}
            diffs['n_val'] = abs(len(Y) - int(man.get('n_val', -1)))
            check.update(manifest={k: man.get('val_' + k) for k in ('rms_log', 'max_log', 'rms_log_clipped')}, abs_diff=diffs, ok=all(math.isfinite(v) and v < TOL for v in diffs.values()))
        write_json(os.path.join(js, 'check.json'), check)
        icap = os.path.join(AV.inputs_md_dir(self.name, self.split, make=False), self.name + '.md')
        with open(os.path.join(md, 'captions.md'), 'w', encoding='utf-8') as fh:
            fh.write(f'# {AV.step_title(self.name, self.split)}\n\n' + mapping_md(self.name) + '\n\n' + EST_DEFS_MD + '\n\n'
                     'Tables: metrics_by_family_M.csv, metrics_by_M.csv (n, mse, relL2 = |pred-true|/|true| median/p90, explained_variance_uncentred, explained_variance_centred).\n\n'
                     f'Network-input figures (sample runs, {note}): {AV.inputs_dir(self.name, self.split, make=False)} (caption {icap}).\n\n'
                     + '\n\n'.join(cap) + '\n')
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
    md = out_dir('md', name, 'curves'); hp = find_history(name, wdir); k = kind_of(name)
    if hp is None:
        with open(os.path.join(md, 'training_curves.md'), 'w', encoding='utf-8') as fh:
            fh.write(f'# {AV.step_title(name)}: training curves\n\n' + mapping_md(name) + '\n\n'
                     f'skipped: no per-epoch history in manifest (only best_epoch {man.get("best_epoch")}, epochs_run {man.get("epochs_run")}) and no history.json next to the weights or under results/training/json/{name}/.\n')
        return dict(curves='skipped: no per-epoch history')
    with open(hp) as fh: h = np.array(json.load(fh)['train_val_mse'], float)
    plt = _plt(); fig, a = plt.subplots(figsize=(5.6, 3.8)); ep = np.arange(len(h))
    a.plot(ep, h[:, 0], color=AV.C_TRAIN, label='training records'); a.plot(ep, h[:, 1], color=AV.C_VAL, label='validation records')
    if man.get('best_epoch') is not None: a.axvline(int(man['best_epoch']), color='k', lw=0.8, ls=':', label='best epoch')
    a.set_yscale('log'); a.set_xlabel('epoch'); a.set_ylabel(AV.check_label(loss_label(k, man))); a.legend(fontsize=8); fig.tight_layout()
    AV.titled_save(fig, os.path.join(out_dir('png', name, 'curves'), 'training_curves.png'), name, None)
    with open(os.path.join(md, 'training_curves.md'), 'w', encoding='utf-8') as fh:
        fh.write(f'# {AV.step_title(name)}: training curves\n\n' + mapping_md(name) + '\n\n'
                 f'training_curves.png: loss vs epoch from {hp} (models_jax.fit history (train, val)); the loss is the {loss_md(k, man)}. '
                 f'Training records {AV.C_TRAIN}, validation records {AV.C_VAL}; dotted vertical line = best epoch {man.get("best_epoch")} (the restored weights).\n')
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
                print(f'  {name}: would load {"all clean records" if K is None else f"subsample K={K} seed={sub_params(man, sp)[1]} policy={sub_params(man, sp)[2]}"} (manifest n_{sp} {man.get("n_" + sp)}); outputs {AV.artefact_dir("png", name, sp, make=False)} (+csv/json/md), network inputs {AV.inputs_dir(name, sp, make=False)}', flush=True)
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
