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

Outputs: paths.results_dir('validation', ext, 'Step1_NoML_Step2_NNcorrection_Step3_NNest', 'training_artefacts', <model>,
<split>) for ext in png / csv / json / md (training curves: ... <model>, 'history'). Captions in md (no text on canvases).
Resume-safe: json/.../<model>/<split>/done.json holds the weights + manifest sha256; skipped unless --force or changed.

  python -m HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.training_artefacts run
         [--models n3_v3,n2_v3,n2_v3_loop1] [--device cuda] [--dry-run] [--force] [--sample K] [--settings-file FILE]
Exit codes: 0 ok; 1 a check failed (band table / record counts / constants); 3 --device cuda without a GPU."""
import os, sys, json, time, hashlib, numpy as np
from ... import paths
from . import data as D, features as F, train as TR

PKG = 'Step1_NoML_Step2_NNcorrection_Step3_NNest'
MODELS = ('n3_v3', 'n2_v3', 'n2_v3_loop1')
SPLITS = ('train', 'val')
STAGE = 'validation'
BAND_TOL = 1e-4
C_TRUE, C_PRED, C_TRAIN, C_VAL, C_LINE = 'k', 'C1', 'C0', 'C1', '0.5'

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
    d = paths.results_dir(STAGE, ext, PKG, 'training_artefacts', model, sub, root=root)
    if make: os.makedirs(d, exist_ok=True)
    return d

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

def save(fig, path):
    fig.savefig(path, dpi=110, bbox_inches='tight'); _plt().close(fig)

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
    """(Xs (N,9) standardised by manifest mu/sd as fed to the net, X raw, Y (N,1), rows) through train.build_n3, per record"""
    d = meta['data']; seed = int(meta.get('seed', 0))
    groups = D.load_steps(d[split], d.get('families'), d.get('M'), d.get('per_run'), seed)
    X, Y, rows = [], [], []; drop = {}
    for eq, recs in groups:
        Mq = int(getattr(eq, 'M', eq.n))
        for r in recs:
            x, y = TR.build_n3([(eq, [r])], dropped=drop)
            if not len(x): continue
            X.append(x[0]); Y.append(y[0]); rows.append(dict(family=str(r.get('kind', '?')), label=str(r.get('label', '?')), M=Mq))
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
def plot_curves(meta, model, root, cap):
    plt = _plt(); h = np.asarray(meta.get('history') or [], dtype=np.float64)
    if h.ndim != 2 or h.shape[0] == 0: return 'skipped: no history in manifest'
    m = finite(h[:, 1], h[:, 2]) & (h[:, 1] > 0) & (h[:, 2] > 0); h = h[m]
    fig, ax = plt.subplots(figsize=(6, 4)); ax.semilogy(h[:, 0], h[:, 1], color=C_TRAIN); ax.semilogy(h[:, 0], h[:, 2], color=C_VAL)
    ax.axvline(float(meta.get('best_epoch', -1)), color=C_LINE, ls='--'); ax.set_xlabel('epoch'); ax.set_ylabel('loss')
    p = os.path.join(out_dir('png', model, 'history', root), 'training_curves.png'); save(fig, p)
    cap.add(p, f"Training loss (blue, C0) and validation loss (orange, C1) per epoch from the manifest history of {model} "
               f"(loss: {meta.get('loss')}); dashed grey vertical line = best epoch {meta.get('best_epoch')} (best val {meta.get('best_val')}). Log y.")
    return 'ok'

def _grid(nc):
    r = int(np.ceil(np.sqrt(nc))); c = int(np.ceil(nc / r)); return r, c

def plot_channel_profiles(x, xc, path, ylabel='ch'):
    plt = _plt(); nc = x.shape[0]; r, c = _grid(nc)
    fig, axs = plt.subplots(r, c, figsize=(3.2 * c, 2.4 * r), squeeze=False)
    for i, ax in enumerate(axs.ravel()):
        if i >= nc: ax.axis('off'); continue
        ax.plot(xc, x[i], color=C_TRUE, lw=0.9); ax.set_ylabel(f'{ylabel}{i}')
        if i // c == r - 1 or i + c >= nc: ax.set_xlabel('x')
    fig.tight_layout(); save(fig, path)

def plot_hist_grid(V, path, xlab='value', names=None):
    """V: (N, c) -> one histogram panel per column (finite values only)"""
    plt = _plt(); nc = V.shape[1]; r, c = _grid(nc)
    fig, axs = plt.subplots(r, c, figsize=(3.2 * c, 2.4 * r), squeeze=False)
    for i, ax in enumerate(axs.ravel()):
        if i >= nc: ax.axis('off'); continue
        v = V[:, i][np.isfinite(V[:, i])]
        if v.size: ax.hist(v, bins=60, color=C_TRAIN)
        ax.set_xlabel(f'{xlab} {i}'); ax.set_ylabel('count')
    fig.tight_layout(); save(fig, path)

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

def run_n2_split(model, meta, net, split, device, K, keys, root, log, wmean=None):
    plt = _plt(); cap = Captions(); res = {}
    X, Y, Q, Mv, rows, chk = load_n2(meta, split); res.update(chk, n_records=len(X))
    nexp = (meta.get('data') or {}).get(f'n_{split}')
    res['n_manifest'] = nexp; res['n_match'] = (nexp is None) or int(nexp) == len(X)
    if not res['n_match']: log(f"!!! {model}/{split}: {len(X)} records rebuilt, manifest says {nexp} (data changed since training?)")
    if not X: log(f"!!! {model}/{split}: no records"); return res, cap
    dp, dc, dj = out_dir('png', model, split, root), out_dir('csv', model, split, root), out_dir('json', model, split, root)
    t0 = time.time(); P = infer_n2(net, X, device); log(f"  {model}/{split}: inference {len(X)} records on {device} ({time.time() - t0:.1f}s)")
    res_rec = np.array([float(np.mean((p - y) ** 2)) for p, y in zip(P, Y)]); tot = np.array([float(np.mean(np.asarray(y, np.float64) ** 2)) for y in Y])
    rel = np.array([float(np.linalg.norm(p - y) / n) if (n := float(np.linalg.norm(np.asarray(y, np.float64)))) > 0 else np.nan for p, y in zip(P, Y)])
    fam = np.array([r['family'] for r in rows]); band = np.array([-1 if r['band'] is None else r['band'] for r in rows])
    if split == 'train': res['wmean_train'] = wmean = float(np.mean(np.maximum(Q, 1e-2)))
    if split == 'val' and wmean is not None:                                     # non-fatal check vs manifest best_val
        vl = val_loss_n2(P, Y, Q, wmean, 'weighted' in str(meta.get('loss', ''))); bv = meta.get('best_val')
        res['val_loss_recomputed'] = vl; res['manifest_best_val'] = bv
        res['val_loss_rel_diff'] = None if (vl is None or not bv) else abs(vl - float(bv)) / abs(float(bv))
        log(f"  {model}/val: weighted val loss recomputed {vl:.6e} vs manifest best_val {bv} (rel diff {res['val_loss_rel_diff']}; non-fatal)")
    # band table (train.band_table, CPU as at training) + assert on val
    bt = ev_table(net, X, Y, Q, Mv); json.dump(bt, open(os.path.join(dj, 'band_table.json'), 'w'), indent=1)
    if split == 'val':
        diff = compare_band(bt, meta.get('band_table') or {}); res['band_assert'] = 'pass' if not diff else 'FAIL'
        if diff:
            json.dump(diff, open(os.path.join(dj, 'band_table_diff.json'), 'w'), indent=1, default=str)
            log(f"!!! {model}/val: BAND TABLE MISMATCH vs manifest ({len(diff)} cells; band_table_diff.json)")
        else: log(f"  {model}/val: band table matches manifest (abs tol {BAND_TOL})")
    # tables per (family, M, band), family/M/band 'all' rows; ev via train.band_table on the family subset
    lines = ['model,split,family,M,band,n,mse,relL2_median,relL2_p90,explained_variance']
    for f in sorted(set(fam.tolist())) + ['all']:
        mf = (fam == f) if f != 'all' else np.ones(len(fam), bool)
        btf = bt if f == 'all' else ev_table(net, [X[i] for i in np.nonzero(mf)[0]], [Y[i] for i in np.nonzero(mf)[0]], Q[mf], Mv[mf])
        for M in sorted(set(Mv[mf].tolist())) + ['all']:
            mm = mf & ((Mv == M) if M != 'all' else True)
            for b in list(range(len(TR.BANDS))) + ['all']:
                m = mm & ((band == b) if b != 'all' else True); n = int(m.sum())
                if not n: continue
                r = rel[m]; r = r[np.isfinite(r)]; e = res_rec[m]; e = e[np.isfinite(e)]
                ev = (btf.get(str(M)) or {}).get(band_name(b), (None, 0))[0] if b != 'all' else (float(1 - e.mean() / tot[m].mean()) if e.size and tot[m].mean() > 0 else None)
                lines.append(f"{model},{split},{f},{M},{band_name(b) if b != 'all' else 'all'},{n},{e.mean() if e.size else ''},"
                             f"{np.median(r) if r.size else ''},{np.percentile(r, 90) if r.size else ''},{'' if ev is None else ev}")
    open(os.path.join(dc, 'metrics.csv'), 'w').write('\n'.join(lines) + '\n')
    # sample records (representative subset)
    idx = sample_indices(rows, keys, K, log, f'{model}/{split}'); names = meta.get('channels') or F.N2_CHANNELS
    chmap = '; '.join(f'ch{i} = {n}' for i, n in enumerate(names))
    for i in idx:
        r = rows[i]; xc = (np.arange(r['n']) + 0.5) * r['dx']; tag = f"{r['label']}_k{r['k']}_rec{i}"
        p = os.path.join(dp, f'inputs_{tag}.png'); plot_channel_profiles(X[i], xc, p)
        cap.add(p, f"N_2 inputs as fed to the net (features_version {meta.get('features_version')}, manifest consts) along x, record {i}: "
                   f"run {r['label']} ({split}), family {r['family']}, M {r['M']}, pass k {r['k']}, q {r['q']:.3g} ({band_name(r['band']) if r['band'] is not None else 'no band'}). Panels in channel order: {chmap}.")
        fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(xc, Y[i][0], color=C_TRUE, lw=1); ax.set_xlabel('x'); ax.set_ylabel('target')
        p = os.path.join(dp, f'target_{tag}.png'); save(fig, p)
        cap.add(p, f"N_2 target y = {meta.get('target')} along x, record {i} (run {r['label']}, k {r['k']}, q {r['q']:.3g}).")
        fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(xc, Y[i][0], color=C_TRUE, lw=1.2); ax.plot(xc, P[i][0], color=C_PRED, lw=1); ax.set_xlabel('x'); ax.set_ylabel('correction (target units)')
        p = os.path.join(dp, f'pred_vs_true_{tag}.png'); save(fig, p)
        cap.add(p, f"True target (black) and net prediction (orange, C1) along x, record {i} (run {r['label']}, k {r['k']}, q {r['q']:.3g}); rel L2 error {rel[i]:.3g}.")
    # distributions (cells subsampled, seeded)
    rng = np.random.default_rng(0); sub = [rng.choice(x.shape[-1], min(64, x.shape[-1]), replace=False) for x in X]
    V = np.concatenate([x[:, s].T for x, s in zip(X, sub)]).astype(np.float64)
    p = os.path.join(dp, 'channel_histograms.png'); plot_hist_grid(V, p, 'channel', names)
    cap.add(p, f"Histograms of the 9 input channels as fed to the net over the {split} records (64 random cells per record, seed 0). Panel order: {chmap}.")
    T = np.concatenate([y[0, s] for y, s in zip(Y, sub)]).astype(np.float64); T = T[np.isfinite(T)]
    fig, ax = plt.subplots(figsize=(5, 3.5)); ax.hist(T, bins=80, color=C_TRAIN); ax.set_yscale('log'); ax.set_xlabel('target'); ax.set_ylabel('count')
    p = os.path.join(dp, 'target_histogram.png'); save(fig, p); cap.add(p, f"Histogram of the N_2 target over the {split} records (same cells as the channel histograms), log count.")
    r_ = rel[np.isfinite(rel) & (rel > 0)]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    if r_.size: ax.hist(np.log10(r_), bins=60, color=C_TRAIN)
    ax.set_xlabel('log10 rel L2 error per record'); ax.set_ylabel('count')
    p = os.path.join(dp, 'relL2_histogram.png'); save(fig, p); cap.add(p, f"Per-record relative L2 error ||pred - y|| / ||y|| of the N_2 net on the {split} records (GPU inference), log10.")
    m = np.isfinite(rel) & (rel > 0) & (Q > 0)
    fig, ax = plt.subplots(figsize=(5, 3.5)); ax.scatter(Q[m], rel[m], s=2, alpha=0.3, color=C_TRAIN, rasterized=True); ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('contraction rate q'); ax.set_ylabel('rel L2 error')
    p = os.path.join(dp, 'relL2_vs_q.png'); save(fig, p); cap.add(p, f"Per-record relative L2 error vs the contraction rate q, {split} records.")
    Ms = sorted(set(Mv.tolist())); w = 0.8 / max(len(Ms), 1); fig, ax = plt.subplots(figsize=(6, 3.5))
    for j, M in enumerate(Ms):
        ev = [(bt.get(str(M)) or {}).get(band_name(b), (None, 0))[0] for b in range(len(TR.BANDS))]
        ax.bar(np.arange(len(TR.BANDS)) + (j - (len(Ms) - 1) / 2) * w, [np.nan if v is None else v for v in ev], width=w, color=f'C{j}')
    ax.set_xticks(range(len(TR.BANDS))); ax.set_xticklabels([band_name(b) for b in range(len(TR.BANDS))]); ax.axhline(0, color=C_LINE, lw=0.8)
    ax.set_xlabel('q band'); ax.set_ylabel('explained variance')
    p = os.path.join(dp, 'explained_variance_M_by_band.png'); save(fig, p)
    cap.add(p, f"Explained variance of the N_2 target per q band (x) and M (bars left to right = M {Ms}, colours C0, C1, C2, ...), from train.band_table on the {split} records"
               + (" (asserted equal to the manifest band_table)." if split == 'val' else "."))
    res['band_table_all'] = bt.get('all'); res['sample_records'] = [rows[i]['label'] + f"_k{rows[i]['k']}" for i in idx]
    return res, cap

# --------------------------------------------------------------------------------------------------------------- N_3 split
def run_n3_split(model, meta, net, split, device, K, keys, root, log, top=None):
    plt = _plt(); cap = Captions(); res = {}
    Xs, X, Y, rows, chk = load_n3(meta, split); res.update(chk, n_records=len(Xs))
    nexp = (meta.get('data') or {}).get(f'n_{split}'); res['n_manifest'] = nexp; res['n_match'] = (nexp is None) or int(nexp) == len(Xs)
    if not res['n_match']: log(f"!!! {model}/{split}: {len(Xs)} records rebuilt, manifest says {nexp}")
    if not len(Xs): log(f"!!! {model}/{split}: no records"); return res, cap, top
    dp, dc = out_dir('png', model, split, root), out_dir('csv', model, split, root)
    y = Y[:, 0].astype(np.float64); pred = infer_n3(net, Xs, device); e = pred - y
    fam = np.array([r['family'] for r in rows]); Mv = np.array([r['M'] for r in rows]); Xd = Xs.astype(np.float64)
    if top is None:                                                     # chosen on train, reused on val
        c = [abs(np.corrcoef(Xd[:, j], y)[0, 1]) if np.std(Xd[:, j]) > 0 else 0.0 for j in range(Xd.shape[1])]
        c = [0.0 if not np.isfinite(v) else float(v) for v in c]; top = [int(j) for j in np.argsort(c)[::-1][:4]]; res['top_corr'] = c
    res['top_features'] = top; fnames = meta.get('features') or F.N3_FEATURES
    fmap = '; '.join(f'feature {i} = {n}' for i, n in enumerate(fnames)); tmap = ', '.join(f'{j} ({fnames[j]})' for j in top)
    groups = [('all', np.ones(len(y), bool))] + [(f'family_{f}', fam == f) for f in sorted(set(fam.tolist()))] + [(f'M{M}', Mv == M) for M in sorted(set(Mv.tolist()))]
    for g, m in groups:
        p = os.path.join(dp, f'features_hist_{g}.png'); plot_hist_grid(Xd[m], p, 'feature')
        cap.add(p, f"Histograms of the 9 N_3 features standardised by the manifest mu/sd (as fed to the net), {split}, {g} ({int(m.sum())} steps). Panel order: {fmap}.")
        p = os.path.join(dp, f'features_pairs_{g}.png'); plot_pairs(Xd[m], p, top)
        cap.add(p, f"Pairwise scatter (diagonal: histograms) of the 4 features with the largest |corr| with the target on train: {tmap}; {split}, {g}.")
        fig, ax = plt.subplots(figsize=(5, 3.5)); v = y[m][np.isfinite(y[m])]; ax.hist(v, bins=60, color=C_TRAIN); ax.set_xlabel('log10(e_sharp/e_bound)'); ax.set_ylabel('count')
        p = os.path.join(dp, f'target_hist_{g}.png'); save(fig, p); cap.add(p, f"Histogram of the N_3 target log10(e_sharp/e_bound), {split}, {g}.")
    m = finite(pred, y); lo, hi = float(min(y[m].min(), pred[m].min())), float(max(y[m].max(), pred[m].max()))
    fig, ax = plt.subplots(figsize=(4.5, 4.5)); ax.scatter(y[m], pred[m], s=1, alpha=0.3, color=C_TRAIN, rasterized=True); ax.plot([lo, hi], [lo, hi], color=C_LINE, lw=0.8)
    ax.set_aspect('equal'); ax.set_xlabel('true log10(e_sharp/e_bound)'); ax.set_ylabel('predicted')
    p = os.path.join(dp, 'pred_vs_true.png'); save(fig, p); cap.add(p, f"N_3 predicted vs true log10(e_sharp/e_bound) on {split} (linear axes on the log quantity; grey line = identity). Raw net output (the scheme applies 10^min(0, net)).")
    fig, ax = plt.subplots(figsize=(5, 3.5)); ax.hist(e[m], bins=80, color=C_TRAIN); ax.set_yscale('log'); ax.set_xlabel('pred - true (log10)'); ax.set_ylabel('count')
    p = os.path.join(dp, 'residual_hist.png'); save(fig, p); cap.add(p, f"Residual (pred - true, decades) histogram of N_3 on {split}, log count.")
    for key, lab in ((fam, 'family'), (Mv, 'M')):
        cats = sorted(set(key.tolist())); fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.boxplot([np.abs(e[(key == c) & m]) for c in cats], showfliers=False); ax.set_xticks(range(1, len(cats) + 1)); ax.set_xticklabels([str(c) for c in cats])
        ax.set_yscale('log'); ax.set_xlabel(lab); ax.set_ylabel('|pred - true| (decades)')
        p = os.path.join(dp, f'abs_error_by_{lab}.png'); save(fig, p); cap.add(p, f"|pred - true| of N_3 per {lab} on {split} (box: quartiles, whiskers 1.5 IQR, no fliers).")
    cap.rows.append(('(q band)', 'Not drawn: the N_3 step records carry no contraction rate.'))
    lines = ['model,split,family,M,n,mse,abserr_median,abserr_p90,explained_variance']
    for f in sorted(set(fam.tolist())) + ['all']:
        for M in sorted(set(Mv.tolist())) + ['all']:
            mm = m & ((fam == f) if f != 'all' else True) & ((Mv == M) if M != 'all' else True); n = int(mm.sum())
            if not n: continue
            ee = e[mm]; vy = float(np.var(y[mm])); mse = float(np.mean(ee ** 2))
            lines.append(f"{model},{split},{f},{M},{n},{mse},{np.median(np.abs(ee))},{np.percentile(np.abs(ee), 90)},{1 - mse / vy if vy > 0 else ''}")
    open(os.path.join(dc, 'metrics.csv'), 'w').write('\n'.join(lines) + '\n')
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
        lines = ['population,model,M,band,n,ev,relL2_med,relL2_p90']; evs = {}
        for n, net, mt, _ in nets:
            consts = (np.asarray(mt['consts'][0], dtype=np.float64), np.asarray(mt['consts'][1], dtype=np.float64))
            X, Y, Q, Mv, rows, nd = build_rows_n2(recs, eqs, consts, dd.get('kmax'))
            if not X: log(f"!!! {tag}/{pop}: {n}: no usable records"); continue
            P = infer_n2(net, X, device); bt = TR.band_table(net, X, Y, Q, Mv); evs[n] = bt; rel = _rel_l2(P, Y)
            band = np.array([-1 if r['band'] is None else r['band'] for r in rows])
            for M in sorted(set(Mv.tolist())) + ['all']:
                for b in range(len(TR.BANDS)):
                    m = ((Mv == M) if M != 'all' else np.ones(len(Mv), bool)) & (band == b); r_ = rel[m]; r_ = r_[np.isfinite(r_)]
                    ev = (bt.get(str(M)) or {}).get(band_name(b), (None, 0))[0]
                    lines.append(f"{pop},{n},{M},{band_name(b)},{int(m.sum())},{'' if ev is None else ev},{np.median(r_) if r_.size else ''},{np.percentile(r_, 90) if r_.size else ''}")
            log(f"  {tag}/{pop}: {n}: {len(X)} records ({nd} dropped non-finite)")
        if not evs: continue
        open(os.path.join(out_dir('csv', tag, pop, root), 'compare.csv'), 'w').write('\n'.join(lines) + '\n')
        plt = _plt(); Mk = sorted({k for bt in evs.values() for k in bt if k != 'all'}, key=int) + ['all']
        cells = [(M, b) for M in Mk for b in range(len(TR.BANDS))]; w = 0.8 / len(evs); fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(cells)), 3.5))
        for j, (n, bt) in enumerate(evs.items()):
            v = [(bt.get(str(M)) or {}).get(band_name(b), (None, 0))[0] for M, b in cells]
            ax.bar(np.arange(len(cells)) + (j - (len(evs) - 1) / 2) * w, [np.nan if x is None else x for x in v], width=w, color=f'C{j}')
        ax.set_xticks(range(len(cells))); ax.set_xticklabels([f"M{M} {band_name(b)}" for M, b in cells], rotation=60, ha='right', fontsize=7)
        ax.axhline(0, color=C_LINE, lw=0.8); ax.set_ylabel('explained variance')
        p = os.path.join(out_dir('png', tag, pop, root), 'explained_variance_compare.png'); save(fig, p); cap = Captions()
        cap.add(p, f"Explained variance of the N_2 target per (M, q band) on the SAME '{pop}' records for both nets (train.band_table; each net with its own manifest consts): "
                   + ', '.join(f"{n} = C{j}" for j, n in enumerate(evs)) + f" (C0 blue, C1 orange). Records: data.load_passes('{pop}') with {names[0]}'s per_run {dd.get('per_run')}, kmax {dd.get('kmax')}, seed {seed}.")
        cap.write(os.path.join(out_dir('md', tag, pop, root), 'captions.md'), f'{tag} / {pop}')
        json.dump(dict(weights=shas, models=list(names), date=time.strftime('%Y-%m-%d %H:%M')), open(donep, 'w'), indent=1); nw += 1
    return nw

# ----------------------------------------------------------------------------------------------------------------- driver
def code_shas():
    here = os.path.dirname(os.path.abspath(__file__))
    return {f: sha256(os.path.join(here, f)) for f in ('training_artefacts.py', 'train.py', 'features.py', 'models.py', 'data.py')}

def run(models=MODELS, device='cuda', dry=False, force=False, K=12, settings_file=None, root=None, log=print):
    rc = 0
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
            for s in SPLITS: log(f"    out {out_dir('png', name, s, root, make=False)}  (+ csv/json/md)")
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
        pj = os.path.join(paths.results_dir(STAGE, 'json', PKG, 'training_artefacts', name, root=root), 'provenance.json')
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
    o = ap.parse_args(sys.argv[1:] if argv is None else argv)
    models = [m for item in o.models for m in item.split(',') if m]
    return run(models, o.device.lower(), o.dry_run, o.force, o.sample, o.settings_file)

if __name__ == '__main__':
    sys.exit(main())
