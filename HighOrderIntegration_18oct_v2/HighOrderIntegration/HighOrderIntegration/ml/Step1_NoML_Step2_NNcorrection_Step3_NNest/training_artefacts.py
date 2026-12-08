"""training_artefacts.py — training-artefact plots and tables of the v3 nets (vis lane, Deliverable B, v3 half).

Models: n3_v3 (N_3 estimator, 9 scalar features E-9), n2_v3 (N_2 pass correction, 9 channels per cell A-N.2), n2_v3_loop1
(in-loop N_2; skipped loudly while absent). For each model and each split of its OWN data (manifest data{}: splits, families,
M, per_run, kmax, seed, loop) — train and val separately, never pooled — through the model's OWN code path (L004):
  records   data.load_passes / data.load_steps with the manifest's parameters (the same calls train.train_n2 / train_n3 make)
  features  train.build_n2 (features.pass_channels, manifest consts) / train.build_n3 (features.est_features, manifest mu/sd)
  nets      models.load_net; inference on the GPU (float32, TF32 switches as in the manifest)
  band EV   train.band_table (the function that wrote manifest band_table); on val it is ASSERTED against the manifest
            (abs tol 1e-4; a mismatch writes band_table_diff.json, continues loudly, exit code 1 at the end)
Sample-record plots (inputs, targets, profile overlays) draw only from records whose (physics label, T) is in the
representative subset (benchmark.reference_fields.subset_physics_keys(settings_file), RULING 2); a split with no match falls
back loudly to its full pool. Metrics tables, the band-table assert and the pred-vs-truth views use the FULL records.

Outputs (vis lane v2 layout, ml/artefact_vis.py; Sanaa rulings R1-R3 of 21 Oct: no code names on any canvas, every
variable with its formula in mathtext, the normalisation scale written $s$ and defined in the caption md):
  network inputs  artefact_vis.inputs_dir(model, split)   = results/validation/png/network_inputs/<kind>/<split>/<model>__<tag>.png
                  one PNG per sample record: every input channel ('channel 0' ...) + the 'target' as the last panel, y label =
                  the channel's definition in mathtext (N2_CHANNEL_TEX, transcribed from features.pass_channels);
                  captions in artefact_vis.inputs_md_dir(model, split)/<model>__captions.md
  everything else artefact_vis.artefact_dir(ext, model, split) = results/validation/<ext>/training_artefacts/<model>/<split>/
                  for ext in png / csv / json / md; training curves in .../png/training_artefacts/<model>/history/;
                  the N_2 offline vs in-loop comparison in .../training_artefacts/compare_n2_v3_vs_n2_v3_loop1/<population>/
Every PNG goes through artefact_vis.titled_save (suptitle = the step in words + the split in words; Agg render check).
Explained variance is always reported with BOTH definitions (artefact_vis.EV_UNCENTRED from train.band_table and
artefact_vis.EV_CENTRED computed here from the same predictions / targets on the same population).
Resume-safe: json/.../<model>/<split>/done.json holds the weights + manifest sha256; skipped unless --force or changed.

  python -m HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.training_artefacts run
         [--models n3_v3,n2_v3,n2_v3_loop1] [--device cuda] [--dry-run] [--force] [--sample K] [--settings-file FILE]
Data root (incident 22 Oct, job 1903680): the v3 records live in <bundle>/data/Step1_NoML_Step2_NNcorrection_Step3_NNest/
<split>/<family>/<run>/{passes.npz, records.npz, meta.json} (the root the data / train jobs write and read through HOI_DATA).
The artefacts job ran with HOI_DATA empty, so paths.DATA fell back to <bundle>/data and data._runs('train') looked in
<bundle>/data/train: absent -> ZERO runs, silently, for every v3 net. Now: data root = --data-root, else HOI_DATA when set, else
<HOI_ROOT or bundle>/data/<PKG> (data_root()); and a PREFLIGHT, before any figure, counts every model's runs per split in that
root (the files its loader reads: passes.npz for N_2, records.npz for N_3) and exits 2 naming the empty (model, split) and
the folder it looked in when any count is 0.
Exit codes: 0 ok; 1 a check failed (band table / record counts / constants); 2 preflight: a model has no data in the root;
3 --device cuda without a GPU."""
import os, sys, json, time, hashlib, numpy as np
from ... import paths
from .. import artefact_vis as AV
from . import data as D, features as F, train as TR

PKG = 'Step1_NoML_Step2_NNcorrection_Step3_NNest'
MODELS = ('n3_v3', 'n2_v3', 'n2_v3_loop1')
SPLITS = ('train', 'val')
STAGE = 'validation'
BAND_TOL = 1e-4
C_TRUE, C_PRED, C_TRAIN, C_VAL, C_LINE = 'k', 'C1', 'C0', 'C1', '0.5'

# ---------------------------------------------------------------------------------------- N_2 definitions in mathtext (R2)
# The 9 N_2 input channels (features_version A-N.2) EXACTLY as features.py:pass_channels computes them (single source):
#   sd = max|dup| (line 44), su = max|u - un| (line 44), q = max(rate, 1e-3) (line 45), vmax = max|vel| (line 46),
#   c = [log10 h, log10(4 h max kappa / dx^2 + 1e-300), log10(vmax h / dx + 1e-12), log10 q] (line 48), standardised by the
#   manifest consts (mu, sd) (line 49), ch = stack([...]) (line 51). dup = Phi(u^(k)) - u^(k) (the Picard increment, data.py
#   docstring); h = the step size; Delta x = dx.
N2_CHANNEL_TEX = (
    r'$\Delta u^{(k)}/\max|\Delta u^{(k)}|$',                       # features.py:51  dup / sd
    r'$\Delta u^{(k-1)}/\max|\Delta u^{(k)}|$',                     # features.py:50  dp = dup_prev / sd (zeros on pass 0)
    r'$(u^{(k)}-u^n)/\max|u^{(k)}-u^n|$',                           # features.py:51  (u - un) / su
    r'$\kappa(u^{(k)})/\max\,\kappa(u^{(k)})$',                     # features.py:51  kappa / (kappa.max() + 1e-300)
    r'$|a(x,t_{n+1})|/\max|a|$',                                    # features.py:47  v = |vel| / (vmax + 1e-300) (zeros: no velocity)
    r'$(\log_{10}h-\mu_5)/\sigma_5$',                               # features.py:48-49  c[0]
    r'$(\log_{10}(4h\max\kappa/\Delta x^2)-\mu_6)/\sigma_6$',       # features.py:48-49  c[1] (+1e-300 inside the log)
    r'$(\log_{10}(h\max|a|/\Delta x+10^{-12})-\mu_7)/\sigma_7$',    # features.py:48-49  c[2]
    r'$(\log_{10}\max(q_k,10^{-3})-\mu_8)/\sigma_8$',               # features.py:45,48-49  c[3]
)
# the N_2 target per cell, train.py:build_n2 line 68: (ustar - u - dup) / s, s from features.py:45 s = max(q, 1e-3) * sd
N2_TARGET_TEX = r'$y=(u^*-u^{(k)}-\Delta u^{(k)})/s$'
N2_PRED_TEX = r'$\hat y$'
X_TEX = r'$x=(i+\frac{1}{2})\Delta x$'                                # cell centres, (arange(n) + 0.5) * dx
Q_TEX = r'$q_k=\|\Delta u^{(k)}\|/\|\Delta u^{(k-1)}\|$'               # rhem3.py:369 (pure Picard; = the secant rate :375)
REL_TEX = r'$\|\hat y-y\|_2/\|y\|_2$'
NET_WORDS = {'n2_v3': 'trained offline', 'n2_v3_loop1': 'trained in the loop'}
N2_DEFS_MD = (
    "Definitions (code -> mathtext; features.py:pass_channels lines 44-51, train.py:build_n2 line 68):\n"
    "- $\\Delta u^{(k)} = \\Phi(u^{(k)}) - u^{(k)}$: the Picard increment of pass $k$ (`dup`); $\\Delta u^{(k-1)}$ the previous "
    "pass's (`dup_prev`, zeros on pass 0); $u^{(k)}$ the iterate (`u`), $u^n$ the state at $t_n$ (`un`), $u^*$ the step's fixed "
    "point (`ustar`, converged to $10^{-12}(1+|u|)$).\n"
    "- $\\kappa(u^{(k)})$ the diffusivity at the iterate (`kappa`); $|a(x,t_{n+1})|$ the prescribed velocity at the cell centres "
    "(`vel`, zeros for problems without one); $h$ the step size; $\\Delta x$ the cell width (`dx`); max = the max over the cells.\n"
    "- $q_k$ the contraction rate (`rate`): $\\|\\Delta u^{(k)}\\|/\\|\\Delta u^{(k-1)}\\|$ for $k>0$ (with the net in the loop the "
    "secant estimate $\\|\\Delta u^{(k)}-\\Delta u^{(k-1)}+\\delta^{(k-1)}\\|/\\|\\delta^{(k-1)}\\|$, $\\delta$ the applied update, "
    "equal to the ratio for a pure Picard update), the carried rate $\\min(1, q)$ on pass 0; capped at 1.\n"
    "- $\\mu_j, \\sigma_j$ ($j = 5..8$): the training mean / std of the four constant channels before standardisation, the manifest "
    "`consts` (train._consts_n2).\n"
    "- $s = \\max(q_k, 10^{-3})\\,\\max|\\Delta u^{(k)}|$: the target scale (features.py line 45); $y$ the target, $\\hat y$ the net output.\n"
    "- $x = (i + 1/2)\\Delta x$: the cell centres, $i = 0..M-1$, measured from the left end of the domain.\n"
    "- relative L2 error per record $\\|\\hat y - y\\|_2/\\|y\\|_2$; explained variance, uncentred $1-\\overline{r^2}/\\overline{y^2}$ "
    "(train.band_table: $r = \\hat y - y$, overline = the mean over the cells of a record, then over the records) and centred "
    "$1-{\\rm mse}/{\\rm var}(y)$ (here: the same mse, ${\\rm var}(y)$ = the mean over the records of the per-record mean of "
    "$(y-\\bar y)^2$, $\\bar y$ the mean over every cell of the population).\n"
    "Code names <-> words: n2_v3 = the Step 2 ML increment correction trained offline; n2_v3_loop1 = the same net trained with "
    "the records of runs made with the net in the loop (trained in the loop); F1..F6 = the problem families (artefact_vis.FAMILY_WORDS); "
    "q[lo,hi) = the band $lo \\leq q_k < hi$.\n")

def band_tex(i):
    """'$0.1 \\leq q_k < 0.4$' for band i of train.BANDS (canvas label; band_name is the code used in csv / band_table keys)"""
    lo, hi = TR.BANDS[i]; return r'$%g \leq q_k < %g$' % (lo, hi)

def fam_words(f, short=True):
    """plain-words family label (artefact_vis.family_words; a stub returning the code when that helper is absent)"""
    fw = getattr(AV, 'family_words', None)
    return fw(f, short=short) if fw is not None else str(f)

def M_tex(M):
    fn = getattr(AV, 'M_label', None)
    if M == 'all': return r'every $M$'
    return fn(M) if fn is not None else r'$M = %d$' % int(M)

# ----------------------------------------------------------------------------------------------------------------- helpers
def sha256(p):
    if not p or not os.path.exists(p): return None
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def commit():
    h = os.environ.get('HOI_GIT_HASH', '').strip()
    if h: return h
    try:
        from ...benchmark import instrument as INS
        return INS.git_hash()
    except Exception: return 'unknown'

def model_files(name):
    from . import models as Mo
    d = Mo.model_dir(name); return d, os.path.join(d, 'manifest.json'), os.path.join(d, 'weights.pt')

def out_dir(ext, model, sub, root=None, make=True):
    """results/validation/<ext>/training_artefacts/<model>/<sub>/ (artefact_vis.artefact_dir; same signature as before)"""
    return AV.artefact_dir(ext, model, sub, root=root, make=make)

def band_of(q):
    for i, (lo, hi) in enumerate(TR.BANDS):
        if lo <= q < hi: return i
    return None

def band_name(i): lo, hi = TR.BANDS[i]; return f"q[{lo},{hi})"

def finite(*a):
    m = np.ones(len(a[0]), bool)
    for x in a: m &= np.isfinite(np.asarray(x, dtype=np.float64))
    return m

class Captions:
    def __init__(self): self.rows = []
    def add(self, path, text): self.rows.append((os.path.basename(path), text))
    def write(self, path, head):
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(f"# {head}\n\n")
            for f, t in self.rows: fh.write(f"## {f}\n{t}\n\n")

def _plt():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; return plt

def save(fig, path, model=None, split=None):
    """every PNG through artefact_vis.titled_save (suptitle + Agg render check + save + close). model / split default to the
    folder .../training_artefacts/<model>/<split>/<file>.png (a sub-folder that is not a split, e.g. 'history': no split)"""
    if model is None:
        d = os.path.dirname(os.path.abspath(path)); sub = os.path.basename(d); model = os.path.basename(os.path.dirname(d))
        if split is None and sub in AV.SPLIT_WORDS: split = sub
    return AV.titled_save(fig, path, model, split)

# --------------------------------------------------------------------------------------------- representative subset (RULING 2)
def _norm_key(k):
    """(physics label, T) from a tuple / dict / run label / 'physics_t<T>' string; None when unreadable"""
    try:
        if isinstance(k, dict): return (str(k.get('physics') or k.get('physics_label')), round(float(k.get('T', k.get('t'))), 9))
        if isinstance(k, (tuple, list)) and len(k) == 2: return (str(k[0]), round(float(k[1]), 9))
        if isinstance(k, str):
            if '__' in k: return label_key(k)
            ph, _, t = k.rpartition('_t'); return (ph, round(float(t), 9))
    except Exception: return None
    return None

def label_key(label):
    from ...io.naming import parse_label
    d = parse_label(label); return (d['physics'], round(float(d['t']), 9)) if 't' in d else (d['physics'], None)

def subset_keys(settings_file=None, log=print):
    """the representative subset's {(physics label, T)} or None (module absent / failed -> full pool, loudly)"""
    try:
        from ...benchmark import reference_fields as RF
        raw = RF.subset_physics_keys(settings_file)
    except Exception as e:
        log(f"!!! SUBSET UNAVAILABLE ({type(e).__name__}: {e}): sample-record plots draw from the FULL pool"); return None
    keys = {k for k in (_norm_key(x) for x in raw) if k is not None}
    log(f"subset: {len(keys)} (physics, T) keys"); return keys

def sample_indices(meta_rows, keys, K, log=print, split=''):
    """K records spread over (family, M, q-band), k cycled inside a group; pool = subset matches (loud fallback to all)"""
    pool = list(range(len(meta_rows)))
    if keys is not None:
        sub = [i for i in pool if label_key(meta_rows[i]['label']) in keys]
        if sub: pool = sub
        else: log(f"!!! {split}: ZERO records match the representative subset: sample plots FALL BACK to the full pool ({len(pool)})")
    else: log(f"!!! {split}: no subset: sample plots from the full pool ({len(pool)})")
    groups = {}
    for i in pool:
        r = meta_rows[i]; groups.setdefault((r['family'], r['M'], r.get('band')), []).append(i)
    for g in groups.values(): g.sort(key=lambda i: (meta_rows[i].get('k', 0), i))
    keys_sorted = sorted(groups, key=lambda t: tuple(str(x) for x in t)); out = []; it = 0
    while len(out) < K and any(groups.values()):
        g = groups[keys_sorted[it % len(keys_sorted)]]
        if g: out.append(g.pop((it // len(keys_sorted)) * 7 % len(g)))
        it += 1
    return sorted(out)

# ------------------------------------------------------------------------------------------------------------- record loading
def load_n2(meta, split):
    """(X list (9,n), Y list (1,n), Q, M, rows) of a split through train.build_n2 with the manifest consts; one call per record
    so each row's family / label / k stays aligned (build_n2 drops q >= 0.999, k > kmax and non-finite records)"""
    d = meta['data']; fam = d.get('families'); Ms = d.get('M'); kmax = d.get('kmax'); seed = int(meta.get('seed', 0))
    recs = D.load_passes(d[split], fam, Ms, d.get('per_run'), kmax, seed)
    eqs = {**D.equations(d['train'], fam), **D.equations(d['val'], fam)}
    consts = (np.asarray(meta['consts'][0], dtype=np.float64), np.asarray(meta['consts'][1], dtype=np.float64))
    chk = {}
    if split == 'train' and recs:
        try:
            c = TR._consts_n2(recs, eqs, kmax); dev = float(max(np.max(np.abs(c[0] - consts[0])), np.max(np.abs(c[1] - consts[1]))))
            chk = dict(consts_max_abs_diff=dev, consts_match=bool(dev <= 1e-6 * (1 + float(np.max(np.abs(consts[0]))))))
        except Exception as e: chk = dict(consts_match=False, consts_error=str(e))
    X, Y, Q, Mv, rows, nd = build_rows_n2(recs, eqs, consts, kmax); del recs
    chk['n_dropped_nonfinite'] = nd
    return X, Y, Q, Mv, rows, chk

def build_rows_n2(recs, eqs, consts, kmax):
    """train.build_n2 one record at a time (rows stay aligned) -> X, Y, Q, M, rows, n dropped non-finite"""
    X, Y, Q, Mv, rows = [], [], [], [], []; drop = {}
    for r in recs:
        x, y, q, m = TR.build_n2([r], eqs, consts, kmax, drop)
        if not x: continue
        X.append(x[0]); Y.append(y[0]); Q.append(float(q[0])); Mv.append(int(m[0]))
        rows.append(dict(family=r['family'], label=r['label'], M=int(r['M']), n=int(m[0]), k=int(r['k']), q=float(q[0]), band=band_of(float(q[0])), dx=float(r['dx'])))
    return X, Y, np.array(Q, dtype=np.float64), np.array(Mv, dtype=np.int64), rows, drop.get('nonfinite', 0)

def load_n3(meta, split):
    """(Xs (N,9) standardised by manifest mu/sd as fed to the net, X raw, Y (N,1), rows) through train.build_n3, per record.
    rows carry family, run label, M and, for the network-inputs figures, the step's t and h (record fields 't', 'h' of
    data.RECORD_KEYS; NaN when absent) and its position j in the run's (step-ordered, per_run-subsampled) record list"""
    d = meta['data']; seed = int(meta.get('seed', 0))
    groups = D.load_steps(d[split], d.get('families'), d.get('M'), d.get('per_run'), seed)
    X, Y, rows = [], [], []; drop = {}
    for eq, recs in groups:
        Mq = int(getattr(eq, 'M', eq.n))
        for j, r in enumerate(recs):
            x, y = TR.build_n3([(eq, [r])], dropped=drop)
            if not len(x): continue
            tt = float(r['t']) if 't' in r else float('nan'); hh = float(r['h']) if 'h' in r else float('nan')
            X.append(x[0]); Y.append(y[0]); rows.append(dict(family=str(r.get('kind', '?')), label=str(r.get('label', '?')), M=Mq, t=tt, h=hh, j=j))
    del groups
    X = np.array(X, dtype=np.float32).reshape(-1, len(F.N3_FEATURES)); Y = np.array(Y, dtype=np.float32).reshape(-1, 1)
    mu, sd = np.asarray(meta['mu'], dtype=np.float32), np.asarray(meta['sd'], dtype=np.float32)
    chk = dict(n_dropped_nonfinite=drop.get('nonfinite', 0))
    if split == 'train' and len(X):
        dev = float(np.max(np.abs(X.mean(0) - mu))); chk.update(mu_max_abs_diff=dev, mu_match=bool(dev <= 1e-3 * (1 + float(np.max(np.abs(mu))))))
    return (X - mu) / sd, X, Y, rows, chk

# --------------------------------------------------------------------------------------------------------------- inference
def set_tf32(meta):
    import torch
    t = meta.get('tf32') or {}
    torch.backends.cudnn.allow_tf32 = bool(t.get('cudnn_allow_tf32', False)); torch.backends.cuda.matmul.allow_tf32 = bool(t.get('cuda_matmul_allow_tf32', False))

def infer_n2(net, X, device, chunk=256):
    """net output per record (1, n) float64; records grouped by n, batched on the device"""
    import torch
    out = [None] * len(X); by = {}
    for i, x in enumerate(X): by.setdefault(x.shape[-1], []).append(i)
    net.to(device).eval()
    with torch.no_grad():
        for n, idx in by.items():
            for j in range(0, len(idx), chunk):
                ii = idx[j:j + chunk]; a = torch.as_tensor(np.stack([X[i] for i in ii])).to(device)
                p = net(a).detach().to('cpu').numpy().astype(np.float64)
                for k, i in enumerate(ii): out[i] = p[k]
    net.to('cpu'); return out

def infer_n3(net, Xs, device, chunk=65536):
    import torch
    net.to(device).eval(); out = []
    with torch.no_grad():
        for j in range(0, len(Xs), chunk): out.append(net(torch.as_tensor(Xs[j:j + chunk]).to(device)).detach().to('cpu').numpy().astype(np.float64))
    net.to('cpu'); return np.concatenate(out).reshape(-1) if out else np.zeros(0)

# ------------------------------------------------------------------------------------------------------------------- plots
# the loss of each kind as train.py computes it (R2: the loss axis carries its formula):
#   N_2 rate-weighted: train.fit line 119 loss = (w * (out - B) ** 2).mean(), w = max(q, 1e-2) / mean over the training records
#   (train_n2 line 152); validation (fit.vloss line 110) the same weighted mean per grid size, then the mean over the sizes.
#   N_2 unweighted / N_3: w = 1 (train_n3: target log10(e_sharp / e_bound), line 172).
LOSS_TEX = {'N2w': r'loss $\overline{w\,(\hat y-y)^2}$, $w=\max(q_k,10^{-2})/\langle\max(q_k,10^{-2})\rangle_{\rm train}$',
            'N2': r'loss $\overline{(\hat y-y)^2}$',
            'N3': r'loss $\overline{(\hat y-y)^2}$, $y=\log_{10}(e_{\rm sharp}/e_{\rm bound})$'}

def loss_key(meta):
    if meta.get('kind') == 'N2': return 'N2w' if 'weighted' in str(meta.get('loss', '')) else 'N2'
    return 'N3'

def plot_curves(meta, model, root, cap):
    """training curves of n2 AND n3 nets -> artefact_dir('png', model, 'history')/training_curves.png"""
    plt = _plt(); h = np.asarray(meta.get('history') or [], dtype=np.float64)
    if h.ndim != 2 or h.shape[0] == 0: return 'skipped: no history in manifest'
    m = finite(h[:, 1], h[:, 2]) & (h[:, 1] > 0) & (h[:, 2] > 0); h = h[m]; lk = loss_key(meta)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.semilogy(h[:, 0], h[:, 1], color=C_TRAIN, label='training loss'); ax.semilogy(h[:, 0], h[:, 2], color=C_VAL, label='validation loss')
    ax.axvline(float(meta.get('best_epoch', -1)), color=C_LINE, ls='--', label='best epoch')
    ax.set_xlabel('epoch'); ax.set_ylabel(AV.check_label(LOSS_TEX[lk]), fontsize=8 if lk == 'N2w' else 10); ax.legend(fontsize=8)
    p = os.path.join(AV.artefact_dir('png', model, 'history', root=root), 'training_curves.png'); AV.titled_save(fig, p, model)
    wdef = (r"$w = \max(q_k, 10^{-2})$ divided by its mean over the training records (train.py train_n2 line 152; $q_k$ the contraction "
            r"rate of the pass), the overline = the mean over every cell of a batch (training, then the batch-size-weighted mean over the "
            r"batches of the epoch) or of a grid-size group (validation, then the mean over the groups) (train.fit lines 110, 119)"
            if lk == 'N2w' else "the overline = the mean over every element of a batch / of the validation set (train.fit lines 110, 119)")
    ydef = (rf"$y$ the N_2 target {N2_TARGET_TEX}, $s = \max(q_k, 10^{{-3}})\max|\Delta u^{{(k)}}|$, $\hat y$ the net output"
            if lk.startswith('N2') else r"$y = \log_{10}(e_{\rm sharp}/e_{\rm bound})$ the N_3 target (train.build_n3 line 172), $\hat y$ the net output")
    cap.add(p, f"Training loss (C0) and validation loss (C1) per epoch from the manifest history of {model} (= {AV.step_title(model)}; manifest loss: "
               f"'{meta.get('loss')}'): {LOSS_TEX[lk]}; {wdef}; {ydef}. Dashed grey vertical line = best epoch {meta.get('best_epoch')} "
               f"(best validation loss {meta.get('best_val')}). Log y.")
    return 'ok'

def _grid(nc):
    r = int(np.ceil(np.sqrt(nc))); c = int(np.ceil(nc / r)); return r, c

def plot_hist_grid(V, path, xlab='value', names=None, titles=None, model=None, split=None, log=False):
    """V: (N, c) -> one histogram panel per column (finite values only). names: per-column x labels (mathtext definitions;
    default f'{xlab} {i}'); titles: per-panel titles (e.g. 'channel 0'); model / split: the suptitle (default from the folder)"""
    plt = _plt(); nc = V.shape[1]; r, c = _grid(nc)
    fig, axs = plt.subplots(r, c, figsize=(3.4 * c, 2.6 * r), squeeze=False)
    for i, ax in enumerate(axs.ravel()):
        if i >= nc: ax.axis('off'); continue
        v = V[:, i][np.isfinite(V[:, i])]
        if v.size: ax.hist(v, bins=60, color=C_TRAIN)
        if log: ax.set_yscale('log')
        ax.set_xlabel(AV.check_label(names[i] if names is not None else f'{xlab} {i}'), fontsize=8); ax.set_ylabel('count')
        if titles is not None: ax.set_title(AV.check_label(titles[i]))
    fig.tight_layout(); save(fig, path, model, split)

def plot_pairs(V, path, cols):
    plt = _plt(); k = len(cols); fig, axs = plt.subplots(k, k, figsize=(2.4 * k, 2.4 * k), squeeze=False)
    for a in range(k):
        for b in range(k):
            ax = axs[a, b]; x, y = V[:, cols[b]], V[:, cols[a]]; m = np.isfinite(x) & np.isfinite(y)
            if a == b: ax.hist(x[m], bins=50, color=C_TRAIN)
            else: ax.scatter(x[m], y[m], s=1, alpha=0.3, color=C_TRAIN, rasterized=True)
            if a == k - 1: ax.set_xlabel(f'feature {cols[b]}')
            if b == 0: ax.set_ylabel(f'feature {cols[a]}')
    fig.tight_layout(); save(fig, path)

# --------------------------------------------------------------------------------------------------------------- N_2 split
def ev_table(net_cpu, X, Y, Q, Mv):
    """train.band_table (the manifest's function) -> {M: {band: (ev, n)}}"""
    return TR.band_table(net_cpu, X, Y, Q, Mv) if X else {}

def compare_band(got, ref, tol=BAND_TOL):
    diff = []
    for M in sorted(set(ref) | set(got)):
        for b in sorted(set((ref.get(M) or {})) | set((got.get(M) or {}))):
            r = (ref.get(M) or {}).get(b); g = (got.get(M) or {}).get(b)
            if r is None or g is None: diff.append(dict(M=M, band=b, ref=r, got=g, why='missing')); continue
            rv, rn, gv, gn = r[0], int(r[1]), g[0], int(g[1])
            bad = rn != gn or (rv is None) != (gv is None) or (rv is not None and gv is not None and not (abs(float(rv) - float(gv)) <= tol))
            if bad: diff.append(dict(M=M, band=b, ref=r, got=g, why='n' if rn != gn else 'ev'))
    return diff

def val_loss_n2(P, Y, Q, wmean, weighted):
    """the validation loss of train.fit recomputed (fit's vloss is a closure): per grid size n the mean over every element of
    w (net - y)^2, w = max(q, 1e-2) / mean over the TRAIN records (1 when unweighted); then the mean over the n groups"""
    per = {}
    for p, y, q in zip(P, Y, Q):
        w = (max(float(q), 1e-2) / wmean) if weighted else 1.0; e = w * (p - y) ** 2
        a = per.setdefault(y.shape[-1], [0.0, 0]); a[0] += float(e.sum()); a[1] += e.size
    return float(np.mean([t / max(c, 1) for t, c in per.values()])) if per else None

def ev_centred(P, Y, Q, Mv):
    """centred explained variance 1 - mse / var(y) per (M, band), in train.band_table's layout {str(M): {band_name: (ev, n)}},
    from the predictions P and targets Y of the SAME records (band_table's population): mse = the mean over the records of the
    per-record mean of (p - y)^2 (band_table's numerator), var(y) = the mean over the records of the per-record mean of
    (y - ybar)^2, ybar = the mean over every cell of the (M, band) population"""
    res = np.array([float(np.mean((np.asarray(p, np.float64) - np.asarray(y, np.float64)) ** 2)) for p, y in zip(P, Y)])
    out = {}
    for M in sorted(set(Mv.tolist())) + ['all']:
        m0 = (Mv == M) if M != 'all' else np.ones(len(Mv), bool); row = {}
        for b, (lo, hi) in enumerate(TR.BANDS):
            ii = np.nonzero(m0 & (Q >= lo) & (Q < hi))[0]; ev = None
            if len(ii):
                den = _var_rec([Y[i] for i in ii])
                if den > 0 and np.isfinite(den): ev = float(1 - res[ii].mean() / den)
            row[band_name(b)] = (ev, int(len(ii)))
        out[str(M)] = row
    return out

def _var_rec(Ys):
    """the mean over the records of the per-record mean of (y - ybar)^2, ybar = the mean over every cell of the records"""
    yb = float(np.mean(np.concatenate([np.asarray(y, np.float64).ravel() for y in Ys])))
    return float(np.mean([np.mean((np.asarray(y, np.float64) - yb) ** 2) for y in Ys]))

def plot_ev_bands(bt, btc, path, model, split):
    """one panel per M (+ every M pooled when several): bars of both EV definitions per contraction-rate band, legend"""
    plt = _plt(); Ms = sorted((k for k in bt if k != 'all'), key=int); cols = Ms + (['all'] if len(Ms) > 1 else []); nb = len(TR.BANDS)
    fig, axs = plt.subplots(1, len(cols), figsize=(4.4 * len(cols), 3.8), squeeze=False, sharey=True)
    for a, M in zip(axs[0], cols):
        for j, (t, lab) in enumerate(((bt, AV.EV_UNCENTRED), (btc, AV.EV_CENTRED))):
            v = [(t.get(M) or {}).get(band_name(b), (None, 0))[0] for b in range(nb)]
            a.bar(np.arange(nb) + (j - 0.5) * 0.38, [np.nan if x is None else x for x in v], width=0.38, color=f'C{j}', label=lab)
        a.set_xticks(range(nb)); a.set_xticklabels([band_tex(b) for b in range(nb)], rotation=30, ha='right', fontsize=8)
        a.axhline(0, color=C_LINE, lw=0.8); a.set_title(M_tex(M if M == 'all' else int(M))); a.set_xlabel(Q_TEX, fontsize=9)
    axs[0, 0].set_ylabel('explained variance'); axs[0, 0].legend(fontsize=8)
    fig.tight_layout(); return AV.titled_save(fig, path, model, split)

def plot_rel_by(rel, key, cats, ticks, xlabel, path, model, split):
    """box plot of the per-record relative L2 error per category (finite, > 0; categories without a value left out)"""
    plt = _plt(); dd = []
    for c, t in zip(cats, ticks):
        v = rel[key == c]; v = v[np.isfinite(v) & (v > 0)]
        if v.size: dd.append((t, v))
    fig, ax = plt.subplots(figsize=(max(5.0, 1.6 * len(dd)), 3.8))
    if dd:
        ax.boxplot([v for _, v in dd], showfliers=False); ax.set_xticks(range(1, len(dd) + 1))
        ax.set_xticklabels([AV.check_label(t) for t, _ in dd], rotation=20, ha='right', fontsize=8); ax.set_yscale('log')
    ax.set_xlabel(xlabel); ax.set_ylabel(REL_TEX)
    fig.tight_layout(); return AV.titled_save(fig, path, model, split)

def plot_n2_network_inputs(path, model, split, x, y, xc):
    """network_inputs PNG of one N_2 record: the 9 channels as fed to the net ('channel j', y label N2_CHANNEL_TEX[j]) and the
    target ('target', N2_TARGET_TEX) against the cell centres"""
    panels = [dict(title=f'channel {j}', ylabel=N2_CHANNEL_TEX[j], curves=[(xc, x[j], None)]) for j in range(x.shape[0])]
    panels.append(dict(title='target', ylabel=N2_TARGET_TEX, curves=[(xc, y[0], None)]))
    return AV.network_inputs_figure(path, model, split, panels, X_TEX)

def check_n2_channels(meta):
    """the mathtext labels transcribe features.pass_channels A-N.2: refuse a net with another channel set"""
    ch = list(meta.get('channels') or F.N2_CHANNELS); fv = meta.get('features_version', F.FEATURES_VERSION['N2'])
    if ch != list(F.N2_CHANNELS) or fv != 'A-N.2' or len(ch) != len(N2_CHANNEL_TEX):
        raise ValueError(f'training_artefacts: N_2 channels {ch} / features_version {fv!r} differ from the transcribed A-N.2 set '
                         f'(N2_CHANNEL_TEX): re-transcribe features.pass_channels before plotting')

def run_n2_split(model, meta, net, split, device, K, keys, root, log, wmean=None):
    plt = _plt(); cap = Captions(); res = {}; check_n2_channels(meta); sw = AV.SPLIT_WORDS.get(split, split)
    X, Y, Q, Mv, rows, chk = load_n2(meta, split); res.update(chk, n_records=len(X))
    nexp = (meta.get('data') or {}).get(f'n_{split}')
    res['n_manifest'] = nexp; res['n_match'] = (nexp is None) or int(nexp) == len(X)
    if not res['n_match']: log(f"!!! {model}/{split}: {len(X)} records rebuilt, manifest says {nexp} (data changed since training?)")
    if not X: log(f"!!! {model}/{split}: no records"); return res, cap
    dp, dc, dj = out_dir('png', model, split, root), out_dir('csv', model, split, root), out_dir('json', model, split, root)
    di, dim = AV.inputs_dir(model, split, root=root), AV.inputs_md_dir(model, split, root=root)
    t0 = time.time(); P = infer_n2(net, X, device); log(f"  {model}/{split}: inference {len(X)} records on {device} ({time.time() - t0:.1f}s)")
    res_rec = np.array([float(np.mean((p - y) ** 2)) for p, y in zip(P, Y)]); tot = np.array([float(np.mean(np.asarray(y, np.float64) ** 2)) for y in Y])
    rel = _rel_l2(P, Y)
    fam = np.array([r['family'] for r in rows]); band = np.array([-1 if r['band'] is None else r['band'] for r in rows])
    if split == 'train': res['wmean_train'] = wmean = float(np.mean(np.maximum(Q, 1e-2)))
    if split == 'val' and wmean is not None:                                     # non-fatal check vs manifest best_val
        vl = val_loss_n2(P, Y, Q, wmean, 'weighted' in str(meta.get('loss', ''))); bv = meta.get('best_val')
        res['val_loss_recomputed'] = vl; res['manifest_best_val'] = bv
        res['val_loss_rel_diff'] = None if (vl is None or not bv) else abs(vl - float(bv)) / abs(float(bv))
        log(f"  {model}/val: weighted val loss recomputed {vl:.6e} vs manifest best_val {bv} (rel diff {res['val_loss_rel_diff']}; non-fatal)")
    # band table (train.band_table, CPU as at training: the uncentred EV) + assert on val; the centred EV from the same records
    bt = ev_table(net, X, Y, Q, Mv); json.dump(bt, open(os.path.join(dj, 'band_table.json'), 'w'), indent=1)
    btc = ev_centred(P, Y, Q, Mv); json.dump(btc, open(os.path.join(dj, 'band_table_centred.json'), 'w'), indent=1)
    if split == 'val':
        diff = compare_band(bt, meta.get('band_table') or {}); res['band_assert'] = 'pass' if not diff else 'FAIL'
        if diff:
            json.dump(diff, open(os.path.join(dj, 'band_table_diff.json'), 'w'), indent=1, default=str)
            log(f"!!! {model}/val: BAND TABLE MISMATCH vs manifest ({len(diff)} cells; band_table_diff.json)")
        else: log(f"  {model}/val: band table matches manifest (abs tol {BAND_TOL})")
    # tables per (family, M, band), family/M/band 'all' rows; uncentred ev via train.band_table on the family subset, centred via ev_centred
    lines = ['model,split,family,M,band,n,mse,relL2_median,relL2_p90,explained_variance,explained_variance_centred']
    for f in sorted(set(fam.tolist())) + ['all']:
        mf = (fam == f) if f != 'all' else np.ones(len(fam), bool); ii = np.nonzero(mf)[0]
        btf = bt if f == 'all' else ev_table(net, [X[i] for i in ii], [Y[i] for i in ii], Q[mf], Mv[mf])
        btcf = btc if f == 'all' else ev_centred([P[i] for i in ii], [Y[i] for i in ii], Q[mf], Mv[mf])
        for M in sorted(set(Mv[mf].tolist())) + ['all']:
            mm = mf & ((Mv == M) if M != 'all' else True)
            for b in list(range(len(TR.BANDS))) + ['all']:
                m = mm & ((band == b) if b != 'all' else True); n = int(m.sum())
                if not n: continue
                r = rel[m]; r = r[np.isfinite(r)]; e = res_rec[m]; e = e[np.isfinite(e)]
                if b != 'all':
                    ev = (btf.get(str(M)) or {}).get(band_name(b), (None, 0))[0]; evc = (btcf.get(str(M)) or {}).get(band_name(b), (None, 0))[0]
                else:
                    ev = float(1 - e.mean() / tot[m].mean()) if e.size and tot[m].mean() > 0 else None
                    den = _var_rec([Y[i] for i in np.nonzero(m)[0]]); evc = float(1 - e.mean() / den) if e.size and den > 0 else None
                lines.append(f"{model},{split},{f},{M},{band_name(b) if b != 'all' else 'all'},{n},{e.mean() if e.size else ''},"
                             f"{np.median(r) if r.size else ''},{np.percentile(r, 90) if r.size else ''},{'' if ev is None else ev},{'' if evc is None else evc}")
    open(os.path.join(dc, 'metrics.csv'), 'w').write('\n'.join(lines) + '\n')
    # sample records (representative subset): network_inputs PNG (channels + target) and the prediction overlay
    idx = sample_indices(rows, keys, K, log, f'{model}/{split}'); cin = Captions(); cin.rows.append(('definitions', N2_DEFS_MD))
    for i in idx:
        r = rows[i]; xc = (np.arange(r['n']) + 0.5) * r['dx']; tag = f"{r['label']}_k{r['k']}_rec{i}"
        bw = band_tex(r['band']) if r['band'] is not None else 'outside every band'
        rinfo = (f"record {i}: run {r['label']} ({sw}), family {r['family']} = {fam_words(r['family'], short=False)}, "
                 f"$M = {r['M']}$, pass $k = {r['k']}$, $q_k = {r['q']:.3g}$ ({bw})")
        p = os.path.join(di, f'{model}__{tag}.png'); plot_n2_network_inputs(p, model, split, X[i], Y[i], xc)
        cin.add(p, f"N_2 network inputs as fed to the net (features_version {meta.get('features_version')}, constants standardised by the "
                   f"manifest consts) and the target, along the cell centres $x$, {rinfo}. Panels 'channel 0'..'channel 8' in the net's channel "
                   f"order, y label = the channel's definition (features.py:pass_channels lines 44-51); last panel 'target' = {N2_TARGET_TEX} "
                   f"(train.py:build_n2 line 68), here $s = {max(r['q'], 1e-3):.3g}\\,\\max|\\Delta u^{{(k)}}|$. Definitions at the top.")
        fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(xc, Y[i][0], color=C_TRUE, lw=1.2, label=r'true $y$'); ax.plot(xc, P[i][0], color=C_PRED, lw=1, label=r'prediction $\hat y$')
        ax.set_xlabel(X_TEX); ax.set_ylabel(N2_TARGET_TEX); ax.legend(fontsize=8)
        p = os.path.join(dp, f'pred_vs_true__{tag}.png'); save(fig, p, model, split)
        cap.add(p, f"True target {N2_TARGET_TEX} (black) and the net prediction $\\hat y$ (C1) along $x$, {rinfo}; relative L2 error {REL_TEX} = {rel[i]:.3g}.")
    cin.write(os.path.join(dim, f'{model}__captions.md'), f'{model} ({AV.step_title(model, split)}): network inputs')
    # distributions (cells subsampled, seeded)
    rng = np.random.default_rng(0); sub = [rng.choice(x.shape[-1], min(64, x.shape[-1]), replace=False) for x in X]
    V = np.concatenate([x[:, s].T for x, s in zip(X, sub)]).astype(np.float64)
    p = os.path.join(dp, 'channel_histograms.png')
    plot_hist_grid(V, p, names=list(N2_CHANNEL_TEX), titles=[f'channel {j}' for j in range(V.shape[1])], model=model, split=split)
    cap.add(p, f"Histograms of the 9 input channels as fed to the net over the {sw} (64 random cells per record, seed 0); "
               f"panel 'channel j' = net input j, x label its definition (features.py:pass_channels). Definitions: network_inputs captions.")
    T = np.concatenate([y[0, s] for y, s in zip(Y, sub)]).astype(np.float64); T = T[np.isfinite(T)]
    fig, ax = plt.subplots(figsize=(5, 3.5)); ax.hist(T, bins=80, color=C_TRAIN); ax.set_yscale('log'); ax.set_xlabel(N2_TARGET_TEX); ax.set_ylabel('count')
    p = os.path.join(dp, 'target_histogram.png'); save(fig, p, model, split)
    cap.add(p, f"Histogram of the N_2 target {N2_TARGET_TEX}, $s = \\max(q_k, 10^{{-3}})\\max|\\Delta u^{{(k)}}|$, over the {sw} (same cells as the channel histograms), log count.")
    r_ = rel[np.isfinite(rel) & (rel > 0)]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    if r_.size: ax.hist(np.log10(r_), bins=60, color=C_TRAIN)
    ax.set_xlabel(r'$\log_{10}(\|\hat y-y\|_2/\|y\|_2)$ per record'); ax.set_ylabel('count')
    p = os.path.join(dp, 'relL2_histogram.png'); save(fig, p, model, split)
    cap.add(p, f"Per-record relative L2 error {REL_TEX} of the N_2 net on the {sw} (inference on {device}), log10.")
    m = np.isfinite(rel) & (rel > 0) & (Q > 0)
    fig, ax = plt.subplots(figsize=(5, 3.5)); ax.scatter(Q[m], rel[m], s=2, alpha=0.3, color=C_TRAIN, rasterized=True); ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(Q_TEX); ax.set_ylabel(REL_TEX)
    p = os.path.join(dp, 'relL2_vs_q.png'); save(fig, p, model, split)
    cap.add(p, f"Per-record relative L2 error {REL_TEX} vs the contraction rate $q_k$ of the pass (definition: network_inputs captions), {sw}.")
    fams = sorted(set(fam.tolist())); p = os.path.join(dp, 'relL2_by_family.png')
    plot_rel_by(rel, fam, fams, [fam_words(f) for f in fams], 'problem family', p, model, split)
    cap.add(p, f"Per-record relative L2 error {REL_TEX} per problem family (box: quartiles, whiskers 1.5 IQR, no fliers), {sw}: "
               + '; '.join(f"{fam_words(f)} = {f} = {fam_words(f, short=False)}" for f in fams) + '.')
    Ms_ = sorted(set(Mv.tolist())); p = os.path.join(dp, 'relL2_by_M.png')
    plot_rel_by(rel, Mv, Ms_, [M_tex(M) for M in Ms_], r'grid size $M$', p, model, split)
    cap.add(p, f"Per-record relative L2 error {REL_TEX} per grid size $M$ (box: quartiles, whiskers 1.5 IQR, no fliers), {sw}.")
    p = os.path.join(dp, 'explained_variance_M_by_band.png'); plot_ev_bands(bt, btc, p, model, split)
    pooled = ', plus every $M$ pooled' if len(Ms_) > 1 else ''
    asrt = ', asserted equal to the manifest band_table' if split == 'val' else ''
    cap.add(p, f"Explained variance of the N_2 target per contraction-rate band $lo \\leq q_k < hi$ (x; train.BANDS) and grid size $M$ (one panel "
               f"per $M${pooled}), both definitions: {AV.EV_UNCENTRED} (C0, train.band_table on the CPU{asrt}) and {AV.EV_CENTRED} (C1, computed "
               f"here from the {device} predictions on the SAME records: mse = band_table's numerator, var(y) = the mean over the records of the "
               f"per-record mean of $(y-\\bar y)^2$, $\\bar y$ the mean over every cell of the population); {sw}.")
    res['band_table_all'] = bt.get('all'); res['band_table_centred_all'] = btc.get('all')
    res['sample_records'] = [rows[i]['label'] + f"_k{rows[i]['k']}" for i in idx]
    return res, cap

# --------------------------------------------------------------------------------------------------------------- N_3 split
# N_3 estimator: channel definitions transcribed from features.py:est_features (E-9) and the target from train.py:build_n3.
# Plotted values are the RAW features f_j (before the net's standardisation (f - mu)/sigma with the manifest mu, sd);
# every label says 'raw'. alpha = the ALPHA3 combination of the step (rhem3.py record 'alpha'); n = alpha.size;
# hat alpha = rfft(alpha) with m = n//2 + 1 modes (bands) or fft(alpha) (e_s); kappa = the recorded diffusivity at u_n.
N3_YLABELS = (
    # features.py:est_features L70 eb = ewom * h * ||alpha|| + 1e-300, ewom = 0.3 (train.py:build_n3 default = rHEM3 EW_omega(0)); L77 log10(eb)
    r'$\log_{10}e_b$, raw' + '\n' + r'$e_b=0.3\,h\,\|\alpha\|_2$',
    # L71 es = spectral_estimate(alpha, h, mean(kappa), dx) + 1e-300 (L60-65: h ||ifft(W(h lam_k) fft(alpha))||); L77 log10(es/eb)
    r'$\log_{10}(e_s/e_b)$, raw' + '\n' + r'$e_s=h\,\|\mathcal{F}^{-1}[W(h\lambda_k)\hat\alpha_k]\|_2$',
    # L77 log10(h)
    r'$\log_{10}h$, raw',
    # L76 xmax = h * 4 kappa.max() / dx^2; L77 log10(xmax + 1e-12)
    r'$\log_{10}(x_{\max}+10^{-12})$, raw' + '\n' + r'$x_{\max}=4h\,\max_i\kappa_i/\Delta x^2$',
    # L76 xmean = h * 4 kappa.mean() / dx^2; L77 log10(xmean + 1e-12)
    r'$\log_{10}(\bar x+10^{-12})$, raw' + '\n' + r'$\bar x=4h\,\bar\kappa/\Delta x^2$',
    # L78 log10(||alpha|| / (sqrt(n) max|alpha| + 1e-300) + 1e-12)
    r'$\log_{10}(\frac{\|\alpha\|_2}{\sqrt{n}\,\|\alpha\|_\infty}+10^{-12})$, raw',
    # L72 ah = |rfft(alpha)|^2, tot = sum(ah); L75 bands[0] = ah[:m//8].sum()/tot; L78 log10(b + 1e-12)
    r'$\log_{10}(b_0+10^{-12})$, raw' + '\n' + r'$b_0=\sum_{k<\lfloor m/8\rfloor}|\hat\alpha_k|^2/\sum_k|\hat\alpha_k|^2$',
    # L75 bands[1] = ah[m//8:m//4].sum()/tot
    r'$\log_{10}(b_1+10^{-12})$, raw' + '\n' + r'$b_1=\sum_{\lfloor m/8\rfloor\leq k<\lfloor m/4\rfloor}|\hat\alpha_k|^2/\sum_k|\hat\alpha_k|^2$',
    # L75 bands[2] = ah[m//4:m//2].sum()/tot
    r'$\log_{10}(b_2+10^{-12})$, raw' + '\n' + r'$b_2=\sum_{\lfloor m/4\rfloor\leq k<\lfloor m/2\rfloor}|\hat\alpha_k|^2/\sum_k|\hat\alpha_k|^2$',
)
# first line only (pair-scatter axes, where the definition is given in full on the histogram figure and in the caption)
N3_SHORT = tuple(s.split('\n')[0] for s in N3_YLABELS)
# train.py:build_n3 L172 y = log10(e_sharp / eb), eb = est_features' e_b (0.3 h ||alpha||_2, same as rhem3's recorded e_bound);
# e_sharp = rhem3 record e_sharp = self.e_prev = h ||E(hL)^{-1} EW_omega(hL) alpha||_2 (the exact embedded estimate)
N3_TARGET = r'$y=\log_{10}(e_{\rm sharp}/e_{\rm bound})$' + '\n' + r'$e_{\rm bound}=e_b=0.3\,h\,\|\alpha\|_2$'
N3_Y = r'$y=\log_{10}(e_{\rm sharp}/e_{\rm bound})$'
N3_YHAT = r'predicted $\hat y$ (net output)'
N3_RES = r'residual $\hat y-y$ (decades)'
N3_ABS = r'$|\hat y-y|$ (decades), $y=\log_{10}(e_{\rm sharp}/e_{\rm bound})$'
N3_DEFS_MD = (
    "Channels (features.py:est_features, features_version E-9; plotted RAW, the net sees (f - mu)/sigma with the manifest mu, sd):\n"
    "- channel 0: log10 e_b, e_b = 0.3 h ||alpha||_2 (+1e-300) (features.py:est_features L70, ewom = 0.3 passed by train.py:build_n3 = rHEM3 EW_omega(0));\n"
    "- channel 1: log10(e_s/e_b), e_s = h ||F^{-1}[W(h lambda_k) F(alpha)_k]||_2 (+1e-300), W(x) = EW_omega(x)/E(x) of the degree-3 rational member "
    "(features.py:_EWom, _E: EW_omega = [7/48], E = [1, -11/16, 5/24, -1/32]), lambda_k = -4 mean(kappa)/dx^2 sin^2(pi k/n), k = 0..n-1, "
    "F = full FFT (features.py:spectral_estimate L60-65, est_features L71);\n"
    "- channel 2: log10 h (L77);\n"
    "- channel 3: log10(x_max + 1e-12), x_max = 4 h max_i kappa_i / dx^2 (L76-77);\n"
    "- channel 4: log10(xbar + 1e-12), xbar = 4 h mean(kappa) / dx^2 (L76-77);\n"
    "- channel 5: log10(||alpha||_2 / (sqrt(n) ||alpha||_inf + 1e-300) + 1e-12) (L78);\n"
    "- channels 6, 7, 8: log10(b_j + 1e-12), b_j = band energy fraction of hat alpha = rfft(alpha) (m = n//2 + 1 modes; tot = sum |hat alpha|^2 + 1e-300): "
    "b_0 over k < m//8, b_1 over m//8 <= k < m//4, b_2 over m//4 <= k < m//2 (L72, L75, L78).\n"
    "alpha = the ALPHA3 combination of the step recorded by rhem3.py (= h^5 N^(5)/120 on polynomials); kappa = the recorded diffusivity at u_n; "
    "n = number of cells.\n"
    "Target (train.py:build_n3 L172): y = log10(e_sharp/e_bound), e_bound = e_b above (= rhem3's recorded e_bound), "
    "e_sharp = the exact embedded estimate h ||E(hL)^{-1} EW_omega(hL) alpha||_2 recorded by rhem3.py (record field e_sharp = e_prev, est='exact').\n"
    "Note: e_s (channel 1) uses the degree-3 rational member's E and EW_omega (features.py), while e_b and rHEM3 use EW_omega(0) = 0.3, "
    "E = [1, -3/5, 3/20, -1/60] (coefficients.HEM3); transcribed as coded.\n")


def _n3_av():
    from .. import artefact_vis as AV
    return AV


def _n3_fam(fam):
    """family code -> plain words (artefact_vis.family_words, short form for ticks); fallback: the input (noted in the report)"""
    AV = _n3_av()
    if hasattr(AV, 'family_words'): return AV.family_words(fam, short=True)
    return str(fam)


def _n3_M(M):
    AV = _n3_av()
    return AV.M_label(M) if hasattr(AV, 'M_label') else r'$M=%d$' % int(M)


def _n3_tag(label):
    import re
    return re.sub(r'[^A-Za-z0-9._=-]+', '_', str(label))


def _n3_sample_runs(rows, keys, K, log=print, split=''):
    """a few run labels (at most K) for the network-inputs figures: pool = runs in the representative subset (same
    (physics label, T) key as sample_indices; loud fallback to the full pool), spread over (family, M) round-robin"""
    labs = sorted({r['label'] for r in rows}); pool = labs
    if keys is not None:
        sub = []
        for lb in labs:
            try:
                if label_key(lb) in keys: sub.append(lb)
            except Exception: pass
        if sub: pool = sub
        else: log(f"!!! {split}: ZERO N_3 runs match the representative subset: network-inputs figures FALL BACK to the full pool ({len(pool)})")
    else: log(f"!!! {split}: no subset: N_3 network-inputs figures from the full pool ({len(pool)} runs)")
    fm = {}
    for r in rows: fm.setdefault(r['label'], (r['family'], r['M']))
    groups = {}
    for lb in pool: groups.setdefault(fm[lb], []).append(lb)
    order = sorted(groups, key=lambda t: (str(t[0]), int(t[1]))); out = []; i = 0
    while len(out) < K and any(groups.values()):
        g = groups[order[i % len(order)]]
        if g: out.append(g.pop(0))
        i += 1
    return out


def plot_n3_network_inputs(model, meta, split, X, Y, rows, keys, K, root, log=print):
    """network_inputs/estimator/<split>/<model>__<run tag>.png: ONE PNG per sampled run, panels 'channel 0'..'channel 8'
    (the 9 raw est_features over the run's recorded steps) + 'target' last; x = t of the step (record field t = t_n) when
    every step carries a finite t, else 'step index'. Captions: network_inputs md dir, <model>_captions.md."""
    AV = _n3_av(); cap = Captions(); out = []
    runs = _n3_sample_runs(rows, keys, K, log, split)
    if not runs: return out
    dp = AV.inputs_dir(model, split, root=root); lab = np.array([r['label'] for r in rows])
    tv = np.array([r.get('t', np.nan) for r in rows], dtype=np.float64); jv = np.array([r.get('j', i) for i, r in enumerate(rows)])
    mu, sd = meta.get('mu'), meta.get('sd')
    for run_lab in runs:
        idx = np.nonzero(lab == run_lab)[0]
        use_t = bool(len(idx)) and bool(np.all(np.isfinite(tv[idx])))
        idx = idx[np.argsort(tv[idx] if use_t else jv[idx], kind='stable')]
        x = tv[idx] if use_t else np.arange(len(idx)); xlabel = r'$t$' if use_t else 'step index'
        panels = [dict(title=f'channel {j}', ylabel=N3_YLABELS[j], curves=[(x, X[idx, j].astype(np.float64), None)]) for j in range(X.shape[1])]
        panels.append(dict(title='target', ylabel=N3_TARGET, curves=[(x, Y[idx, 0].astype(np.float64), None)]))
        p = os.path.join(dp, f'{model}__{_n3_tag(run_lab)}.png'); AV.network_inputs_figure(p, model, split, panels, xlabel); out.append(p)
        fam, M = rows[idx[0]]['family'], rows[idx[0]]['M']
        cap.add(p, f"Inputs of the Step 3 error-estimate net ({model} = 'Step 3: ML error estimate, with the ML increment correction (Step 2)'), "
                   f"{AV.SPLIT_WORDS.get(split, split)}, one run: {run_lab} (family {fam} = {_n3_fam(fam)}, M = {M}), {len(idx)} recorded steps "
                   f"(the manifest per_run subsample, in step order). x axis: {'t = t_n of the step (record field t)' if use_t else 'step index (records carry no t)'}. "
                   f"Panels channel 0..8 = the 9 RAW features, target = the training target; one curve (one run per PNG, no legend). "
                   f"Manifest standardisation (net input = (f - mu)/sigma): mu = {mu}, sigma = {sd}.\n\n{N3_DEFS_MD}")
    cap.write(os.path.join(AV.inputs_md_dir(model, split, root=root), f'{model}_captions.md'), f'{model} / {split}: network inputs (N_3 estimator)')
    log(f"  {model}/{split}: {len(out)} network-inputs PNG(s) -> {dp}")
    return out


def _n3_hist_grid(V, labels, path, model, split):
    plt = _plt(); AV = _n3_av(); nc = V.shape[1]; r, c = _grid(nc)
    fig, axs = plt.subplots(r, c, figsize=(4.4 * c, 3.4 * r), squeeze=False)
    for i, ax in enumerate(axs.ravel()):
        if i >= nc: ax.axis('off'); continue
        v = V[:, i][np.isfinite(V[:, i])]
        if v.size: ax.hist(v, bins=60, color=C_TRAIN)
        ax.set_title(f'channel {i}'); ax.set_xlabel(AV.check_label(labels[i])); ax.set_ylabel('count')
    fig.tight_layout(); AV.titled_save(fig, path, model, split)


def _n3_pairs(V, path, cols, model, split):
    plt = _plt(); AV = _n3_av(); k = len(cols); fig, axs = plt.subplots(k, k, figsize=(2.9 * k, 2.9 * k), squeeze=False)
    for a in range(k):
        for b in range(k):
            ax = axs[a, b]; x, y = V[:, cols[b]], V[:, cols[a]]; m = np.isfinite(x) & np.isfinite(y)
            if a == b: ax.hist(x[m], bins=50, color=C_TRAIN)
            else: ax.scatter(x[m], y[m], s=1, alpha=0.3, color=C_TRAIN, rasterized=True)
            if a == k - 1: ax.set_xlabel(AV.check_label(N3_SHORT[cols[b]]))
            if b == 0: ax.set_ylabel(AV.check_label(N3_SHORT[cols[a]]) if a != b else 'count')
    fig.tight_layout(); AV.titled_save(fig, path, model, split)


def run_n3_split(model, meta, net, split, device, K, keys, root, log, top=None):
    """N_3 figures of one split. network_inputs/estimator/<split>/ (plot_n3_network_inputs) + training_artefacts/<model>/<split>/
    (artefact_vis.artefact_dir) for png / csv; captions returned (the caller writes them to the md tree)."""
    plt = _plt(); AV = _n3_av(); cap = Captions(); res = {}
    Xs, X, Y, rows, chk = load_n3(meta, split); res.update(chk, n_records=len(Xs))
    nexp = (meta.get('data') or {}).get(f'n_{split}'); res['n_manifest'] = nexp; res['n_match'] = (nexp is None) or int(nexp) == len(Xs)
    if not res['n_match']: log(f"!!! {model}/{split}: {len(Xs)} records rebuilt, manifest says {nexp}")
    if not len(Xs): log(f"!!! {model}/{split}: no records"); return res, cap, top
    res['network_inputs'] = [os.path.basename(p) for p in plot_n3_network_inputs(model, meta, split, X, Y, rows, keys, max(1, min(4, K)), root, log)]
    dp, dc = AV.artefact_dir('png', model, split, root=root), AV.artefact_dir('csv', model, split, root=root)
    y = Y[:, 0].astype(np.float64); pred = infer_n3(net, Xs, device); e = pred - y
    fam = np.array([r['family'] for r in rows]); Mv = np.array([r['M'] for r in rows]); Xd = X.astype(np.float64)   # RAW features
    if top is None:                                                     # chosen on train, reused on val (|corr| is invariant to the standardisation)
        c = [abs(np.corrcoef(Xd[:, j], y)[0, 1]) if np.std(Xd[:, j]) > 0 else 0.0 for j in range(Xd.shape[1])]
        c = [0.0 if not np.isfinite(v) else float(v) for v in c]; top = [int(j) for j in np.argsort(c)[::-1][:4]]; res['top_corr'] = c
    res['top_features'] = top; sw = AV.SPLIT_WORDS.get(split, split)
    head = (f"{model} = 'Step 3: ML error estimate, with the ML increment correction (Step 2)'; {split} = {sw}. "
            f"y = log10(e_sharp/e_bound) (train.py:build_n3), y_hat = raw net output (the scheme applies e = e_bound 10^min(0, y_hat)).")
    tmap = ', '.join(f'channel {j}' for j in top)
    groups = [('all', np.ones(len(y), bool))] + [(f'family_{f}', fam == f) for f in sorted(set(fam.tolist()))] + [(f'M{M}', Mv == M) for M in sorted(set(Mv.tolist()))]
    gw = lambda g: 'all steps' if g == 'all' else (f'family {g[7:]} = {_n3_fam(g[7:])}' if g.startswith('family_') else f'M = {g[1:]}')
    for g, m in groups:
        p = os.path.join(dp, f'features_hist_{g}.png'); _n3_hist_grid(Xd[m], N3_YLABELS, p, model, split)
        cap.add(p, f"{head} Histograms of the 9 RAW N_3 features (panel 'channel j' = feature j; definitions below), {gw(g)} ({int(m.sum())} steps).\n\n{N3_DEFS_MD}")
        p = os.path.join(dp, f'features_pairs_{g}.png'); _n3_pairs(Xd[m], p, top, model, split)
        cap.add(p, f"{head} Pairwise scatter (diagonal: histograms, y = count) of the 4 RAW features with the largest |corr| with y on the training records: {tmap}; {gw(g)}.")
        fig, ax = plt.subplots(figsize=(5, 3.5)); v = y[m][np.isfinite(y[m])]; ax.hist(v, bins=60, color=C_TRAIN); ax.set_xlabel(AV.check_label(N3_TARGET)); ax.set_ylabel('count')
        fig.tight_layout(); p = os.path.join(dp, f'target_hist_{g}.png'); AV.titled_save(fig, p, model, split); cap.add(p, f"{head} Histogram of the target y, {gw(g)}.")
    m = finite(pred, y); lo, hi = float(min(y[m].min(), pred[m].min())), float(max(y[m].max(), pred[m].max()))
    fig, ax = plt.subplots(figsize=(4.8, 4.8)); ax.scatter(y[m], pred[m], s=1, alpha=0.3, color=C_TRAIN, rasterized=True, label='recorded steps')
    ax.plot([lo, hi], [lo, hi], color=C_LINE, lw=0.8, label=r'identity $\hat y=y$'); ax.legend(fontsize=8, markerscale=6)
    ax.set_aspect('equal'); ax.set_xlabel(AV.check_label(N3_Y)); ax.set_ylabel(AV.check_label(N3_YHAT))
    fig.tight_layout(); p = os.path.join(dp, 'pred_vs_true.png'); AV.titled_save(fig, p, model, split)
    cap.add(p, f"{head} Predicted y_hat vs true y on {sw} (linear axes on the log quantity; grey line = identity).")
    fig, ax = plt.subplots(figsize=(5, 3.5)); ax.hist(e[m], bins=80, color=C_TRAIN); ax.set_yscale('log'); ax.set_xlabel(AV.check_label(N3_RES)); ax.set_ylabel('count')
    fig.tight_layout(); p = os.path.join(dp, 'residual_hist.png'); AV.titled_save(fig, p, model, split); cap.add(p, f"{head} Histogram of the residual y_hat - y (decades) on {sw}, log count.")
    for key, lab, tick, xl in ((fam, 'family', _n3_fam, 'problem family'), (Mv, 'M', _n3_M, r'grid size $M$')):
        cats = sorted(set(key.tolist())); fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(cats)), 3.8))
        ax.boxplot([np.abs(e[(key == c) & m]) for c in cats], showfliers=False); ax.set_xticks(range(1, len(cats) + 1))
        ax.set_xticklabels([AV.check_label(tick(c)) for c in cats], fontsize=8)
        ax.set_yscale('log'); ax.set_xlabel(xl); ax.set_ylabel(AV.check_label(N3_ABS))
        fig.tight_layout(); p = os.path.join(dp, f'abs_error_by_{lab}.png'); AV.titled_save(fig, p, model, split)
        mp = '; '.join(f'{c} = {tick(c)}' for c in cats)
        cap.add(p, f"{head} |y_hat - y| per {lab} on {sw} (box: quartiles, whiskers 1.5 IQR, no fliers). Tick mapping: {mp}.")
    cap.rows.append(('(q band)', 'Not drawn: the N_3 step records carry no contraction rate.'))
    lines = ['model,split,family,M,n,mse,abserr_median,abserr_p90,ev_centred,ev_uncentred']
    for f in sorted(set(fam.tolist())) + ['all']:
        for M in sorted(set(Mv.tolist())) + ['all']:
            mm = m & ((fam == f) if f != 'all' else True) & ((Mv == M) if M != 'all' else True); n = int(mm.sum())
            if not n: continue
            ee = e[mm]; vy = float(np.var(y[mm])); y2 = float(np.mean(y[mm] ** 2)); mse = float(np.mean(ee ** 2))
            lines.append(f"{model},{split},{f},{M},{n},{mse},{np.median(np.abs(ee))},{np.percentile(np.abs(ee), 90)},{1 - mse / vy if vy > 0 else ''},{1 - mse / y2 if y2 > 0 else ''}")
    with open(os.path.join(dc, 'metrics.csv'), 'w') as fh: fh.write('\n'.join(lines) + '\n')
    cap.rows.append(('metrics.csv', 'Per (family, M) and pooled rows (pooled = footnote only): mse = mean (y_hat - y)^2; ev_centred = 1 - mse/var(y); '
                                    'ev_uncentred = 1 - mean r^2 / mean y^2 (r = y_hat - y), both on the same finite steps.'))
    res['mse'] = float(np.mean(e[m] ** 2)); res['manifest_best_val'] = meta.get('best_val')
    if split == 'val' and meta.get('best_val'):
        res['val_loss_rel_diff'] = abs(res['mse'] - float(meta['best_val'])) / abs(float(meta['best_val']))
        log(f"  {model}/val: mse {res['mse']:.6e} vs manifest best_val {meta['best_val']} (rel diff {res['val_loss_rel_diff']:.2e}; non-fatal)")
    return res, cap, top

# ------------------------------------------------------------------------------------- N_2 base vs in-loop on common populations
COMPARE = ('n2_v3', 'n2_v3_loop1'); POPULATIONS = ('val', 'val_loop', 'train', 'train_loop')

def _rel_l2(P, Y):
    out = []
    for p, y in zip(P, Y):
        ny = float(np.linalg.norm(np.asarray(y, np.float64))); out.append(float(np.linalg.norm(p - y) / ny) if ny > 0 else np.nan)
    return np.array(out)

def compare_n2(names=COMPARE, device='cpu', root=None, log=print, force=False):
    """both N_2 nets on the SAME records of each population (loaded once with the FIRST net's manifest families / M / per_run /
    kmax / seed), each through train.build_n2 with its OWN manifest consts; EV per M x band by train.band_table, rel L2 median / p90
    by device inference. One csv + one grouped-bar png + captions md per population. Returns the number of populations written."""
    from . import models as Mo
    nets = []
    for n in names:
        d, mp, wp = model_files(n); net, meta = Mo.load_net(d); nets.append((n, net, meta, sha256(wp)))
    m0 = nets[0][2]; dd = m0['data']; fam = dd.get('families'); Ms = dd.get('M'); seed = int(m0.get('seed', 0))
    for n, _, mt, _ in nets[1:]:
        o = mt['data']
        if (o.get('per_run'), o.get('kmax'), mt.get('seed'), o.get('M'), o.get('families')) != (dd.get('per_run'), dd.get('kmax'), m0.get('seed'), Ms, fam):
            log(f"!!! compare: {n} manifest per_run/kmax/seed/M/families differ from {names[0]}; the common records use {names[0]}'s")
    tag = f"compare_{names[0]}_vs_{names[1]}"; eqs = D.equations(','.join(POPULATIONS), fam); nw = 0; shas = [s for *_, s in nets]
    for pop in POPULATIONS:
        dj = out_dir('json', tag, pop, root); donep = os.path.join(dj, 'done.json')
        if not force and os.path.exists(donep) and json.load(open(donep)).get('weights') == shas: log(f"  {tag}/{pop}: done -> skip"); nw += 1; continue
        recs = D.load_passes(pop, fam, Ms, dd.get('per_run'), dd.get('kmax'), seed)
        if not recs: log(f"!!! {tag}/{pop}: NO RECORDS (split absent or empty): SKIPPED"); continue
        lines = ['population,model,M,band,n,ev,relL2_med,relL2_p90,ev_centred']; evs = {}; evc = {}
        for n, net, mt, _ in nets:
            consts = (np.asarray(mt['consts'][0], dtype=np.float64), np.asarray(mt['consts'][1], dtype=np.float64))
            X, Y, Q, Mv, rows, nd = build_rows_n2(recs, eqs, consts, dd.get('kmax'))
            if not X: log(f"!!! {tag}/{pop}: {n}: no usable records"); continue
            P = infer_n2(net, X, device); bt = TR.band_table(net, X, Y, Q, Mv); evs[n] = bt; rel = _rel_l2(P, Y); btc = evc[n] = ev_centred(P, Y, Q, Mv)
            band = np.array([-1 if r['band'] is None else r['band'] for r in rows])
            for M in sorted(set(Mv.tolist())) + ['all']:
                for b in range(len(TR.BANDS)):
                    m = ((Mv == M) if M != 'all' else np.ones(len(Mv), bool)) & (band == b); r_ = rel[m]; r_ = r_[np.isfinite(r_)]
                    ev = (bt.get(str(M)) or {}).get(band_name(b), (None, 0))[0]; ec = (btc.get(str(M)) or {}).get(band_name(b), (None, 0))[0]
                    lines.append(f"{pop},{n},{M},{band_name(b)},{int(m.sum())},{'' if ev is None else ev},{np.median(r_) if r_.size else ''},"
                                 f"{np.percentile(r_, 90) if r_.size else ''},{'' if ec is None else ec}")
            log(f"  {tag}/{pop}: {n}: {len(X)} records ({nd} dropped non-finite)")
        if not evs: continue
        open(os.path.join(out_dir('csv', tag, pop, root), 'compare.csv'), 'w').write('\n'.join(lines) + '\n')
        # rows: the two EV definitions; columns: M (+ every M pooled); bars: the two nets in words (legend)
        plt = _plt(); Mk = sorted({k for bt in evs.values() for k in bt if k != 'all'}, key=int); Mk = Mk + (['all'] if len(Mk) > 1 else [])
        nb = len(TR.BANDS); w = 0.8 / len(evs)
        fig, axs = plt.subplots(2, len(Mk), figsize=(4.4 * len(Mk), 6.6), squeeze=False, sharey='row')
        for r_i, (tabs, lab) in enumerate(((evs, AV.EV_UNCENTRED), (evc, AV.EV_CENTRED))):
            for c_i, M in enumerate(Mk):
                a = axs[r_i, c_i]
                for j, (n, bt) in enumerate(tabs.items()):
                    v = [(bt.get(M) or {}).get(band_name(b), (None, 0))[0] for b in range(nb)]
                    a.bar(np.arange(nb) + (j - (len(tabs) - 1) / 2) * w, [np.nan if x is None else x for x in v], width=w, color=f'C{j}', label=NET_WORDS.get(n, 'net %d' % (j + 1)))
                a.set_xticks(range(nb)); a.set_xticklabels([band_tex(b) for b in range(nb)], rotation=30, ha='right', fontsize=8)
                a.axhline(0, color=C_LINE, lw=0.8); a.set_title(M_tex(M if M == 'all' else int(M)))
                if r_i == 1: a.set_xlabel(Q_TEX, fontsize=9)
            axs[r_i, 0].set_ylabel('explained variance ' + lab, fontsize=9); axs[r_i, 0].legend(fontsize=8)
        fig.tight_layout()
        p = os.path.join(out_dir('png', tag, pop, root), 'explained_variance_compare.png'); cap = Captions()
        AV.titled_save(fig, p, tag if tag in AV.STEP_TITLES else names[0], pop)
        cap.add(p, f"Explained variance of the N_2 target per contraction-rate band $lo \\leq q_k < hi$ (x) and grid size $M$ (columns) on the SAME "
                   f"'{pop}' records ({AV.SPLIT_WORDS.get(pop, pop)}) for both nets, each with its own manifest consts. Top row {AV.EV_UNCENTRED} "
                   f"(train.band_table), bottom row {AV.EV_CENTRED} (ev_centred: same records, the device predictions; var(y) = the mean over the "
                   f"records of the per-record mean of $(y-\\bar y)^2$). Bars: "
                   + ', '.join(f"{NET_WORDS.get(n, n)} = {n} = C{j}" for j, n in enumerate(evs))
                   + f". Records: data.load_passes('{pop}') with {names[0]}'s per_run {dd.get('per_run')}, kmax {dd.get('kmax')}, seed {seed}. "
                   f"Definitions of $q_k$, $y$, $s$: the network_inputs captions (N2).")
        cap.write(os.path.join(out_dir('md', tag, pop, root), 'captions.md'), f'{tag} / {pop}')
        json.dump(dict(weights=shas, models=list(names), date=time.strftime('%Y-%m-%d %H:%M')), open(donep, 'w'), indent=1); nw += 1
    return nw

# ----------------------------------------------------------------------------------------------------------------- driver
def data_root(arg=None):
    """the v3 data root: --data-root, else HOI_DATA (when set and non-empty), else <paths.ROOT>/data/<PKG>"""
    return os.path.abspath(arg or os.environ.get('HOI_DATA') or os.path.join(paths.ROOT, 'data', PKG))

def preflight(models, log=print):
    """{(model, split): runs found} for every present model, through data._runs (the loaders' own walk) on the manifest's
    split list / M / families, counting only runs holding the file the model's loader reads. Nothing is plotted here."""
    counts = {}
    for name in models:
        d, mp, wp = model_files(name)
        if not os.path.exists(mp) or not os.path.exists(wp): continue
        meta = json.load(open(mp)); dd = meta.get('data') or {}; need = 'passes.npz' if meta.get('kind') == 'N2' else 'records.npz'
        for split in SPLITS:
            n = 0; where = []
            for sp in str(dd.get(split) or '').split(','):
                if not sp.strip(): continue
                where.append(paths.data_dir(sp.strip()))
                n += sum(1 for _, _, rd, _ in (D._runs(sp.strip(), dd.get('families'), dd.get('M')) or []) if os.path.exists(os.path.join(rd, need)))
            counts[(name, split)] = n
            log(f"preflight {name}/{split}: {n} runs with {need} under {', '.join(where) or '(no split in the manifest)'}")
    return counts

def code_shas():
    here = os.path.dirname(os.path.abspath(__file__))
    return {f: sha256(os.path.join(here, f)) for f in ('training_artefacts.py', 'train.py', 'features.py', 'models.py', 'data.py')}

def run(models=MODELS, device='cuda', dry=False, force=False, K=12, settings_file=None, root=None, log=print, data=None):
    rc = 0
    paths.DATA = data_root(data); log(f"data root {paths.DATA}")      # paths.data_dir reads DATA at call time
    if not dry and device.startswith('cuda'):
        import torch
        if not torch.cuda.is_available():
            log('!!!!!!!! NO GPU: --device cuda but torch.cuda.is_available() is False; nothing run (use a GPU node) !!!!!!!!'); return 3
    counts = preflight(models, log)
    empty = sorted(k for k, n in counts.items() if n == 0)
    if empty:
        log('!!!!!!!! PREFLIGHT FAILED: no data for ' + ', '.join(f'{m}/{s}' for m, s in empty) + f' under the data root {paths.DATA} '
            '(expected <root>/<split>/<family>/<run>/; give --data-root or HOI_DATA = the v3 data root). Nothing plotted. !!!!!!!!')
        return 2
    import torch
    if dry:
        log(f"DRY RUN  commit {commit()}  torch {torch.__version__}  cuda available {torch.cuda.is_available()}  results root {root or paths.RESULTS}")
        for name in models:
            d, mp, wp = model_files(name)
            if not os.path.exists(mp) or not os.path.exists(wp): log(f"  {name}: ABSENT ({d}) -> would be skipped"); continue
            meta = json.load(open(mp)); dd = meta.get('data') or {}
            log(f"  {name}: present kind {meta.get('kind')}  manifest sha256 {sha256(mp)}  weights sha256 {sha256(wp)}")
            log(f"    data {dd.get('train')}/{dd.get('val')} families {dd.get('families')} M {dd.get('M')} per_run {dd.get('per_run')} kmax {dd.get('kmax')} loop {dd.get('loop')} seed {meta.get('seed')}")
            log(f"    n_train {dd.get('n_train')}  n_val {dd.get('n_val')}  history {len(meta.get('history') or [])} epochs  best {meta.get('best_epoch')}")
            for s in SPLITS: log(f"    out {out_dir('png', name, s, root, make=False)}  (+ csv/json/md)  inputs {AV.inputs_dir(name, s, root=root, make=False)}")
        if all(n in models for n in COMPARE):
            ok = all(os.path.exists(model_files(n)[1]) for n in COMPARE)
            log(f"  compare {COMPARE}: {'would run' if ok else 'a net ABSENT -> would be skipped'} on {POPULATIONS}")
        return 0
    if device.startswith('cuda') and not torch.cuda.is_available():
        log('!!!!!!!! NO GPU: --device cuda but torch.cuda.is_available() is False; nothing run (use a GPU node) !!!!!!!!'); return 3
    from . import models as Mo
    keys = subset_keys(settings_file, log)
    for name in models:
        d, mp, wp = model_files(name)
        if not os.path.exists(mp) or not os.path.exists(wp): log(f"!!! {name}: ABSENT ({d}): SKIPPED"); continue
        meta = json.load(open(mp)); shas = dict(weights=sha256(wp), manifest=sha256(mp)); set_tf32(meta)
        net, _ = Mo.load_net(d); log(f"== {name} ({meta.get('kind')}) weights {shas['weights'][:12]}")
        prov = dict(model=name, commit=commit(), sha256=dict(shas, **{f'code/{k}': v for k, v in code_shas().items()}), device=device,
                    torch=torch.__version__, cuda_device=(torch.cuda.get_device_name(0) if device.startswith('cuda') else None),
                    tf32=dict(cudnn=torch.backends.cudnn.allow_tf32, matmul=torch.backends.cuda.matmul.allow_tf32), settings_file=settings_file,
                    subset_keys=None if keys is None else len(keys), date=time.strftime('%Y-%m-%d %H:%M'), splits={})
        cap = Captions(); prov['history'] = plot_curves(meta, name, root, cap)
        cap.write(os.path.join(out_dir('md', name, 'history', root), 'captions.md'), f'{name}: training curves')
        top = None; wmean = None
        for split in SPLITS:
            dj = out_dir('json', name, split, root); donep = os.path.join(dj, 'done.json')
            if not force and os.path.exists(donep):
                dn = json.load(open(donep))
                if dn.get('weights') == shas['weights'] and dn.get('manifest') == shas['manifest']:
                    log(f"  {name}/{split}: done (same weights) -> skip"); prov['splits'][split] = dn.get('result'); top = (dn.get('result') or {}).get('top_features', top); wmean = (dn.get('result') or {}).get('wmean_train', wmean); continue
            t0 = time.time()
            if meta.get('kind') == 'N2': r, c = run_n2_split(name, meta, net, split, device, K, keys, root, log, wmean); wmean = r.get('wmean_train', wmean)
            else: r, c, top = run_n3_split(name, meta, net, split, device, K, keys, root, log, top)
            c.write(os.path.join(out_dir('md', name, split, root), 'captions.md'), f'{name} / {split}')
            r['wall_s'] = time.time() - t0; prov['splits'][split] = r
            bad = r.get('band_assert') == 'FAIL' or not r.get('n_match', True) or r.get('consts_match') is False or r.get('mu_match') is False or not r.get('n_records')
            if bad: rc = 1; log(f"!!! {name}/{split}: CHECK FAILED -> exit code 1 at the end ({ {k: r.get(k) for k in ('band_assert', 'n_match', 'consts_match', 'mu_match', 'n_records')} })")
            json.dump(r, open(os.path.join(dj, 'result.json'), 'w'), indent=1, default=str)
            if not bad: json.dump(dict(shas, result=r, date=time.strftime('%Y-%m-%d %H:%M')), open(donep, 'w'), indent=1, default=str)
            log(f"  {name}/{split}: {r.get('n_records')} records ({r['wall_s']:.0f}s)")
        pj = os.path.join(AV.artefact_dir('json', name, root=root), 'provenance.json')
        json.dump(prov, open(pj, 'w'), indent=1, default=str); log(f"  provenance {pj}")
    if all(n in models for n in COMPARE):
        if all(os.path.exists(model_files(n)[1]) and os.path.exists(model_files(n)[2]) for n in COMPARE):
            log(f"== compare {COMPARE[0]} vs {COMPARE[1]} on {POPULATIONS}"); compare_n2(COMPARE, device, root, log, force)
        else: log(f"!!! compare {COMPARE}: a net is ABSENT: comparison SKIPPED")
    return rc

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='training_artefacts', description='v3 training-artefact plots (see module doc)')
    ap.add_argument('cmd', choices=['run']); ap.add_argument('--models', nargs='+', default=[','.join(MODELS)], help='space- and/or comma-separated')
    ap.add_argument('--device', default='cuda'); ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--force', action='store_true')
    ap.add_argument('--sample', type=int, default=12); ap.add_argument('--settings-file', default=None)
    ap.add_argument('--data-root', default=None, help='the v3 data root (default HOI_DATA, else <bundle>/data/' + PKG + ')')
    o = ap.parse_args(sys.argv[1:] if argv is None else argv)
    models = [m for item in o.models for m in item.split(',') if m]
    return run(models, o.device.lower(), o.dry_run, o.force, o.sample, o.settings_file, data=o.data_root)

if __name__ == '__main__':
    sys.exit(main())
