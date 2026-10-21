"""train.py — THE training code of this generation (PyTorch): N_2 (step 2 correction net) and N_3 (step 3 estimator net),
from the records of data.py, with or without the in-loop records.

N_2  target per cell  y = (u* - u^(k) - dup_k) / s,  s = max(q, 1e-3) max|dup_k|   (features.pass_channels; the Newton minus
     Picard correction in units of its own size, DECISIONS 2026-10-21); records with the placeholder rate (q >= 0.999: pass 0
     of a run's first step) are left out — the scheme floors the scale there.
     loss  mean over cells of w (net - y)^2, w = max(q, 1e-2) / mean  (--rate-weight; the fit concentrates on the slow passes,
     the learnable band and the one that costs; unweighted otherwise); validation mse weighted the same way (model selection
     consistent with the objective); Adam, early stopping on the validation loss.
N_3  target  log10(e_sharp / e_bound) from the 9 scalars of features.est_features, standardised by the training mean / std
     (stored as mu, sd); loss mse; the scheme uses 10^min(0, net) so the estimate never exceeds the bound.
Manifest (models/<name>/manifest.json): kind, arch, cin, cout, features_version, channels, consts (N_2) or mu/sd (N_3),
macs_per_point / macs, target, loss, data (splits, families, M, per_run, kmax, loop), epochs, best epoch, losses, the band table
(N_2: explained variance of the target by contraction-rate band on the validation records — the screening test; the ladder
of evaluate.py decides).

  python -m HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.train N2 <name> [--arch dil2t] [--train train] [--val val] [--loop] [--rate-weight] [--families F3,F4] [--M 512,1024] [--per-run 6] [--kmax 6] [--epochs 120] [--seed 0]
  python -m ... train N3 <name> [--train train] [--val val] [--families ...] [--M ...] [--per-run 40] [--epochs 400]
CLI: --M defaults to 512,1024,2048 and any M < 512 is refused (Sanaa, 21 Oct); train_n2 / train_n3 take any M (tests).
--loop: the '<split>_loop' records are added to both the training and the validation splits.
--device auto|cpu|cuda (default auto: cuda when available): where the fit runs (net + batches); the nets keep their float32
parameters (models.infer runs float32), the records are built in float64 and cast once, with records whose float64 values are
non-finite or whose float32 cast overflows dropped and counted (log + manifest data.n_dropped_*); the saved state dict is moved
to the CPU first (same weights.pt / manifest format); inference in the scheme stays on the CPU."""
import os, sys, json, time, numpy as np, torch
from . import data as D, features as F, models as Mo

BANDS = ((0.0, 1e-2), (1e-2, 1e-1), (1e-1, 0.4), (0.4, 1.0))

# ----------------------------------------------------------------------------------------------------------------------------- N_2
_F32 = float(np.finfo(np.float32).max)

def _cast32(a):
    """float64 array -> float32, or None when the float64 values are non-finite or exceed the float32 range (no blind cast)"""
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)) or (a.size and float(np.abs(a).max()) > _F32): return None
    return a.astype(np.float32)

def resolve_device(device='auto'):
    """'auto' -> 'cuda' when torch sees a GPU, else 'cpu'; 'cuda' without a GPU raises"""
    d = (device or 'auto').lower()
    if d == 'auto': d = 'cuda' if torch.cuda.is_available() else 'cpu'
    if d.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('--device cuda requested but torch.cuda.is_available() is False')
    return d

def _seed(seed):
    """deterministic init and batching: torch (CPU and CUDA) and cuDNN"""
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False      # R7: no TF32 (10-bit mantissa) on Ampere+

def _tf32():
    """the TF32 switches as used by the fit (recorded in the manifest)"""
    return dict(cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32), cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32))

def build_n2(recs, eqs, consts=None, kmax=None, dropped=None):
    """(X list of (9, n), Y list of (1, n), q array, M array) from pass records; records with non-finite (or float32-overflowing)
    inputs / targets are dropped and counted in dropped['nonfinite'] when a dict is given"""
    X, Y, Q, Ms = [], [], [], []; nbad = 0
    for r in recs:
        if kmax is not None and int(r['k']) > kmax: continue
        q = float(r['rate'])
        if q >= 0.999: continue
        eq = eqs[r['label']]; h = float(r['h']); n = r['u'].size
        vel = r['vel'] if 'vel' in r and np.any(r['vel']) else F.velocity_field(eq, float(r['t_step']) + h, n)
        ch, s = F.pass_channels(r['dup'], r['dup_prev'], r['u'], r['un'], r['kappa'], vel, h, float(r['dx']), consts, rate=q)
        x32 = _cast32(ch); y32 = _cast32(((r['ustar'] - r['u'] - r['dup']) / s)[None, :])
        if x32 is None or y32 is None: nbad += 1; continue
        X.append(x32); Y.append(y32); Q.append(q); Ms.append(n)
    if dropped is not None: dropped['nonfinite'] = dropped.get('nonfinite', 0) + nbad
    return X, Y, np.array(Q), np.array(Ms)

def _consts_n2(recs, eqs, kmax):
    """(mu, sd) of the four constant channels over the training records (raw values, before standardisation)"""
    C = []
    for r in recs:
        if (kmax is not None and int(r['k']) > kmax) or float(r['rate']) >= 0.999: continue
        h = float(r['h']); dx = float(r['dx']); vmax = float(np.abs(r['vel']).max()) if 'vel' in r else 0.0
        C.append([np.log10(h), np.log10(4 * h * r['kappa'].max() / dx ** 2 + 1e-300), np.log10(vmax * h / dx + 1e-12), np.log10(max(float(r['rate']), 1e-3))])
    C = np.array(C, dtype=np.float64)
    if not len(C): raise ValueError('N2: no training pass records (after the kmax / q < 0.999 filters): check --train / --families / --M and that data generate ran')
    C = C[np.all(np.isfinite(C), axis=1)]
    if not len(C): raise ValueError('N2: every training record has a non-finite constant channel')
    return C.mean(0), C.std(0) + 1e-12

def _groups(X, Y, W):
    """records grouped by grid size n -> {n: (X[N,c,n], Y[N,cout,n], w[N]) as tensors}"""
    g = {}
    for x, y, w in zip(X, Y, W): g.setdefault(x.shape[-1], ([], [], []))[0].append(x); g[x.shape[-1]][1].append(y); g[x.shape[-1]][2].append(w)
    return {n: (torch.as_tensor(np.array(a)), torch.as_tensor(np.array(b)), torch.as_tensor(np.array(w, dtype=np.float32))) for n, (a, b, w) in g.items()}

def fit(net, G, Gv, epochs, lr=2e-3, wd=1e-6, batch=32, patience=40, seed=0, log=sys.stdout, device='cpu', vchunk=256):
    """Adam on the weighted mse; the weights of G/Gv are per record; returns (best validation loss, best epoch, history).
    device: the net and each batch go there (G / Gv stay on the CPU); the validation loss of a group is its mean over every
    element, accumulated over chunks of vchunk records (the same number as one forward of the whole group). The returned net is
    on the CPU, in eval mode, with the best state."""
    if not G or not sum(len(v[0]) for v in G.values()): raise ValueError('fit: empty training set')
    if not Gv or not sum(len(v[0]) for v in Gv.values()): raise ValueError('fit: empty validation set (early stopping needs one)')
    _seed(seed); rng = np.random.default_rng(seed); dev = torch.device(device); net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(epochs // 3, 1), gamma=0.3); best = (np.inf, -1, None); bad = 0; hist = []
    def vloss():
        net.eval(); per = []
        with torch.no_grad():
            for A, B, w in Gv.values():
                tot = 0.0; nel = 0
                for i in range(0, len(A), vchunk):
                    a, b, ww = A[i:i + vchunk].to(dev), B[i:i + vchunk].to(dev), w[i:i + vchunk].to(dev)
                    e = ww.view(-1, *([1] * (a.dim() - 1))) * (net(a) - b) ** 2; tot += float(e.sum()); nel += e.numel()
                per.append(tot / max(nel, 1))
        net.train(); return float(np.mean(per))
    for ep in range(epochs):
        tl = 0.0; cnt = 0
        for n, (A, B, W) in G.items():
            perm = rng.permutation(len(A))
            for i in range(0, len(A), batch):
                idx = torch.as_tensor(perm[i:i + batch]); out = net(A[idx].to(dev)); w = W[idx].to(dev).view(-1, *([1] * (A.dim() - 1)))
                loss = (w * (out - B[idx].to(dev)) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss.detach()) * len(idx); cnt += len(idx)
        sched.step(); vl = vloss(); hist.append((ep, tl / max(cnt, 1), vl))
        if vl < best[0] - 1e-12: best = (vl, ep, {k: v.detach().to('cpu').clone() for k, v in net.state_dict().items()}); bad = 0
        else:
            bad += 1
            if bad >= patience: break
        if ep % 10 == 0: print(f"  epoch {ep:4d} train {tl / max(cnt, 1):.3e} val {vl:.3e}", file=log, flush=True)
    if best[2] is None: raise RuntimeError(f'fit: no finite validation loss in {len(hist)} epochs (last: {hist[-1] if hist else None}); nothing to save')
    net.to('cpu'); net.load_state_dict(best[2]); net.eval(); return best[0], best[1], hist

def band_table(net, X, Y, Q, Ms):
    """explained variance of the N_2 target by contraction-rate band (and by M): the screening test (>= 0.8 on q >= 0.4 proposed)"""
    net.eval(); res = np.array([float(np.mean((net.infer(x) - y) ** 2)) for x, y in zip(X, Y)]); tot = np.array([float(np.mean(y ** 2)) for y in Y])
    out = {}
    for M in sorted(set(Ms.tolist())) + ['all']:
        m0 = (Ms == M) if M != 'all' else np.ones(len(Ms), bool); row = {}
        for lo, hi in BANDS:
            m = m0 & (Q >= lo) & (Q < hi)
            den = float(tot[m].mean()) if m.sum() else 0.0
            row[f"q[{lo},{hi})"] = (float(1 - res[m].mean() / den) if m.sum() and den > 0 and np.isfinite(den) else None, int(m.sum()))
        out[str(M)] = row
    return out

def train_n2(name, arch='dil2t', train_split='train', val_split='val', families=None, Ms=None, per_run=6, kmax=6, epochs=120, rate_weight=True, loop=False, seed=0, log=sys.stdout, device='auto'):
    tr_s = ','.join([train_split] + ([train_split + '_loop'] if loop else [])); va_s = ','.join([val_split] + ([val_split + '_loop'] if loop else []))
    tr = D.load_passes(tr_s, families, Ms, per_run, kmax, seed); va = D.load_passes(va_s, families, Ms, per_run, kmax, seed); eqs = {**D.equations(tr_s, families), **D.equations(va_s, families)}
    consts = _consts_n2(tr, eqs, kmax)
    dtr, dva = {}, {}; X, Y, Q, M_ = build_n2(tr, eqs, consts, kmax, dtr); Xv, Yv, Qv, Mv = build_n2(va, eqs, consts, kmax, dva)
    nd_tr, nd_va = dtr.get('nonfinite', 0), dva.get('nonfinite', 0)
    print(f"N2 {name}: dropped non-finite / float32-overflow records: train {nd_tr}, val {nd_va}", file=log, flush=True)
    if not X: raise ValueError(f'N2 {name}: empty training set ({len(tr)} pass records read from {tr_s}, {nd_tr} dropped non-finite)')
    if not Xv: raise ValueError(f'N2 {name}: empty validation set ({len(va)} pass records read from {va_s}, {nd_va} dropped non-finite)')
    device = resolve_device(device)
    W = np.maximum(Q, 1e-2) if rate_weight else np.ones(len(Q)); Wv = np.maximum(Qv, 1e-2) if rate_weight else np.ones(len(Qv)); Wv = Wv / W.mean(); W = W / W.mean()
    _seed(seed); net = Mo.build('N2', arch, X[0].shape[0], 1)
    print(f"N2 {name} ({arch}, {net.macs_per_point()} MAC/cell): train {len(X)} records (n = {sorted(set(M_.tolist()))}) val {len(Xv)}; target rms {np.sqrt(np.mean(np.concatenate([y.ravel() for y in Y]).astype(np.float64) ** 2)):.3f}; loop={loop} rate_weight={rate_weight} device={device}", file=log, flush=True)
    best, ep, hist = fit(net, _groups(X, Y, W), _groups(Xv, Yv, Wv), epochs, seed=seed, log=log, device=device)
    bt = band_table(net, Xv, Yv, Qv, Mv); print(f"N2 {name}: val loss {best:.4e} at epoch {ep}; band table (all M): {[(k, None if v[0] is None else round(v[0], 2)) for k, v in bt['all'].items()]}", file=log, flush=True)
    meta = dict(kind='N2', arch=arch, cin=X[0].shape[0], cout=1, features_version=F.FEATURES_VERSION['N2'], channels=F.N2_CHANNELS, consts=(consts[0].tolist(), consts[1].tolist()),
                macs_per_point=net.macs_per_point(), target='(u*-u^(k)-dup)/s, s = max(q,1e-3) max|dup|', loss=('mse weighted by max(q,1e-2)' if rate_weight else 'mse'),
                data=dict(train=tr_s, val=va_s, families=families, M=Ms, per_run=per_run, kmax=kmax, loop=loop, n_train=len(X), n_val=len(Xv), n_dropped_train=nd_tr, n_dropped_val=nd_va),
                epochs=epochs, best_epoch=ep, best_val=best, history=hist, band_table=bt, seed=seed, train_device=device, tf32=_tf32(), date=time.strftime('%Y-%m-%d %H:%M'))
    print('saved', Mo.save_net(name, net, meta), file=log); return net, meta

# ----------------------------------------------------------------------------------------------------------------------------- N_3
def build_n3(groups, ewom=0.3, dropped=None):
    """(X (N, 9), Y (N, 1)) float32 from step records; steps without a positive finite e_sharp / e_bound are skipped (as before),
    steps with non-finite (or float32-overflowing) features / target are dropped and counted in dropped['nonfinite']"""
    X, Y = [], []; nbad = 0
    for eq, recs in groups:
        for r in recs:
            if not (np.isfinite(r['e_sharp']) and r['e_sharp'] > 0 and r['e_bound'] > 0): continue
            f, eb, es = F.est_features(r['alpha'], float(r['h']), r['kappa'], float(r['dx']), ewom=ewom)
            y = float(np.log10(r['e_sharp'] / eb))
            if np.all(np.isfinite(f)) and np.isfinite(y) and float(np.abs(f).max()) <= _F32 and abs(y) <= _F32: X.append(f); Y.append([y])
            else: nbad += 1
    if dropped is not None: dropped['nonfinite'] = dropped.get('nonfinite', 0) + nbad
    return np.array(X, dtype=np.float32).reshape(-1, len(F.N3_FEATURES)), np.array(Y, dtype=np.float32).reshape(-1, 1)

def train_n3(name, train_split='train', val_split='val', families=None, Ms=None, per_run=40, epochs=400, seed=0, log=sys.stdout, device='auto'):
    dtr, dva = {}, {}
    X, Y = build_n3(D.load_steps(train_split, families, Ms, per_run, seed), dropped=dtr); Xv, Yv = build_n3(D.load_steps(val_split, families, Ms, per_run, seed), dropped=dva)
    nd_tr, nd_va = dtr.get('nonfinite', 0), dva.get('nonfinite', 0)
    print(f"N3 {name}: dropped non-finite / float32-overflow steps: train {nd_tr}, val {nd_va}", file=log, flush=True)
    if not len(X): raise ValueError(f'N3 {name}: empty training set (split {train_split}, {nd_tr} dropped non-finite): check --train / --families / --M and that data generate ran')
    if not len(Xv): raise ValueError(f'N3 {name}: empty validation set (split {val_split}, {nd_va} dropped non-finite)')
    device = resolve_device(device)
    mu, sd = X.mean(0), X.std(0) + 1e-12; Xs, Xvs = (X - mu) / sd, (Xv - mu) / sd
    _seed(seed); net = Mo.build('N3', cin=X.shape[1]); ones = np.ones(len(Xs), np.float32)
    print(f"N3 {name}: train {len(X)} steps val {len(Xv)}; target rms {np.sqrt(np.mean(Y.astype(np.float64) ** 2)):.3f}; device={device}", file=log, flush=True)
    G = {0: (torch.as_tensor(Xs), torch.as_tensor(Y), torch.as_tensor(ones))}; Gv = {0: (torch.as_tensor(Xvs), torch.as_tensor(Yv), torch.as_tensor(np.ones(len(Xvs), np.float32)))}
    best, ep, hist = fit(net, G, Gv, epochs, batch=64, seed=seed, log=log, device=device)
    rms = float(np.sqrt(best)); print(f"N3 {name}: val mse {best:.4e} (rms log10 ratio {rms:.3f}) at epoch {ep}", file=log, flush=True)
    meta = dict(kind='N3', arch='mlp', cin=X.shape[1], cout=1, features_version=F.FEATURES_VERSION['N3'], features=F.N3_FEATURES, mu=mu.tolist(), sd=sd.tolist(), macs=net.macs(),
                target='log10(e_sharp/e_bound)', loss='mse', data=dict(train=train_split, val=val_split, families=families, M=Ms, per_run=per_run, n_train=len(X), n_val=len(Xv), n_dropped_train=nd_tr, n_dropped_val=nd_va),
                epochs=epochs, best_epoch=ep, best_val=best, val_rms_log=rms, history=hist, seed=seed, train_device=device, tf32=_tf32(), date=time.strftime('%Y-%m-%d %H:%M'))
    print('saved', Mo.save_net(name, net, meta), file=log); return net, meta

if __name__ == '__main__':
    a = sys.argv[1:]; kind, name = a[0], a[1]; opt = lambda k, d, f=str: f(a[a.index(k) + 1]) if k in a else d
    fam = opt('--families', None); Ms = opt('--M', '512,1024,2048'); fam = fam.split(',') if fam else None; Ms = [int(x) for x in Ms.split(',')]
    if min(Ms) < 512: raise SystemExit(f'train {kind}: M = {[m for m in Ms if m < 512]} refused: v3 trains on M >= 512 only (Sanaa, 21 Oct)')
    dev = opt('--device', 'auto')
    if kind == 'N2': train_n2(name, opt('--arch', 'dil2t'), opt('--train', 'train'), opt('--val', 'val'), fam, Ms, opt('--per-run', 6, int), opt('--kmax', 6, int), opt('--epochs', 120, int), '--rate-weight' in a, '--loop' in a, opt('--seed', 0, int), device=dev)
    elif kind == 'N3': train_n3(name, opt('--train', 'train'), opt('--val', 'val'), fam, Ms, opt('--per-run', 40, int), opt('--epochs', 400, int), opt('--seed', 0, int), device=dev)
    else: raise SystemExit(f'train: kind must be N2 or N3, got {kind!r}')
