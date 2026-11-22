"""ml/hermes_1d_equal_error/train_arms.py -- the 1-D N_2 arms of the 22 Nov spec (T4), trained on the lock records of gen_lock_data.py.

Everything but the change of each arm is the v3 trainer of n2_v3_loop1, called from the real module
(Step1_NoML_Step2_NNcorrection_Step3_NNest.train: build_n2, _consts_n2, _groups, fit, band_table; models.build / save_net):
architecture dil2t, the 9 A-N.2 channels, target (u* - u^(k) - d_k)/s, records built in float64 and cast once, Adam lr 2e-3, StepLR,
early stopping on the validation loss (patience 40), epochs 120, batch 32, record weight max(q, 1e-2) normalised to mean 1.
  base  (1-D reference arm "A1d"): exactly that, on the lock records (kmax 8).
  C     the record weights re-weighted by pass index so that passes k >= 3 carry half of the total weight (the float64-then-scale-
        then-cast half of spec arm C is already how build_n2 forms every record: DECISIONS.md).
  B     loss L_E + lam L_rho, L_rho = mean over records of log(|c - e| / |e|) = log(|net - y| / |y|) (the scale s cancels; l2 norm,
        the 1-D solver norm); lam = |L_E| / |L_rho| at initialisation; validation = the same composite.
  python train_arms.py <arm> <name> --data DIR [--seed 0] [--epochs 120] [--kmax 8] [--threads 4]
Writes $HOI_MODELS/<name>/{weights.pt, manifest.json} (models.save_net; the scheme's _is_v3_model test reads framework 'torch')."""
import os, sys, json, time, math, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_lock_data as G           # noqa: E402  (also sets the package paths through hl_driver)


def pass_weights(K, W):
    """W re-weighted so the records with k >= 3 carry half of the total weight; mean 1"""
    K = np.asarray(K); late = K >= 3; f = late.mean()
    if f <= 0 or f >= 1: raise ValueError(f'arm C: fraction of k >= 3 records is {f}: cannot re-weight')
    W2 = np.asarray(W, float) * np.where(late, 0.5 / f, 0.5 / (1 - f)); return W2 / W2.mean()


def fit_rho(net, G_, Gv, epochs, lr=2e-3, wd=1e-6, batch=32, patience=40, seed=0, log=sys.stdout):
    """T.fit with the loss L_E + lam L_rho (lam fixed at initialisation); returns (best val, best epoch, history, lam)"""
    import torch
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import train as T
    T._seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(epochs // 3, 1), gamma=0.3)
    def terms(out, B, w):
        LE = (w.view(-1, 1, 1) * (out - B) ** 2).mean()
        r = torch.sqrt(((out - B) ** 2).sum(dim=(1, 2)) + 1e-30) / torch.sqrt((B ** 2).sum(dim=(1, 2)) + 1e-30)
        return LE, torch.log(r + 1e-12).mean()
    def evaluate(GG):
        net.eval(); le = lr_ = 0.0; n = 0
        with torch.no_grad():
            for A, B, w in GG.values():
                for i in range(0, len(A), 256):
                    a, b, ww = A[i:i + 256], B[i:i + 256], w[i:i + 256]; e, r = terms(net(a), b, ww); m = len(a)
                    le += float(e) * m; lr_ += float(r) * m; n += m
        net.train(); return le / n, lr_ / n
    LE0, LR0 = evaluate(G_); lam = abs(LE0) / max(abs(LR0), 1e-12)
    print(f'  arm B: at init L_E {LE0:.4e} L_rho {LR0:.4e} -> lam {lam:.4e}', file=log, flush=True)
    best = (np.inf, -1, None); bad = 0; hist = []
    for ep in range(epochs):
        tl = 0.0; cnt = 0
        for n_, (A, B, W) in G_.items():
            perm = rng.permutation(len(A))
            for i in range(0, len(A), batch):
                idx = torch.as_tensor(perm[i:i + batch]); e, r = terms(net(A[idx]), B[idx], W[idx]); loss = e + lam * r
                opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss.detach()) * len(idx); cnt += len(idx)
        sched.step(); ve, vr = evaluate(Gv); vl = ve + lam * vr; hist.append((ep, tl / max(cnt, 1), vl, ve, vr))
        if vl < best[0] - 1e-12: best = (vl, ep, {k: v.detach().clone() for k, v in net.state_dict().items()}); bad = 0
        else:
            bad += 1
            if bad >= patience: break
        if ep % 10 == 0: print(f'  epoch {ep:4d} train {tl / max(cnt, 1):.4e} val {vl:.4e} (L_E {ve:.4e} L_rho {vr:.4f})', file=log, flush=True)
    if best[2] is None: raise RuntimeError('fit_rho: no finite validation loss')
    net.load_state_dict(best[2]); net.eval(); return best[0], best[1], hist, lam


def rho_table(net, X, Y, Q, K):
    """median rho = |net - y| / |y| per record, by q band (spec T1b bins) and by pass index (record only)"""
    rho = np.array([float(np.linalg.norm(net.infer(x) - y) / max(np.linalg.norm(y), 1e-300)) for x, y in zip(X, Y)])
    bins = ((0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 10.0))
    out = dict(q={}, k={})
    for lo, hi in ((0.0, 0.2),) + bins:
        m = (Q >= lo) & (Q < hi); out['q'][f'{lo}-{hi}'] = (float(np.median(rho[m])) if m.any() else None, int(m.sum()))
    for k in sorted(set(K.tolist())):
        m = K == k; out['k'][str(int(k))] = (float(np.median(rho[m])), int(m.sum()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('arm', choices=('base', 'B', 'C')); ap.add_argument('name')
    ap.add_argument('--data', required=True); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--kmax', type=int, default=8); ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import train as T, models as Mo, features as F
    from HighOrderIntegration import paths
    md = os.path.dirname(paths.model_path(a.name))
    if os.path.isfile(os.path.join(md, 'manifest.json')) and os.path.isfile(os.path.join(md, 'weights.pt')):
        print(f'{a.name}: trained earlier (manifest + weights present): never overwritten, skipped'); return
    if os.path.isdir(md) and os.listdir(md): raise SystemExit(f'{a.name}: partial model folder {md}: inspect (never overwritten)')
    t0 = time.time(); log = sys.stdout
    tr, eqs = G.load(a.data, 'train', a.kmax); va, eqv = G.load(a.data, 'val', a.kmax); eqs.update(eqv)
    print(f'{a.name} ({a.arm}, seed {a.seed}): {len(tr)} train / {len(va)} val lock records (k <= {a.kmax})', flush=True)
    consts = T._consts_n2(tr, eqs, a.kmax)
    dtr, dva = {}, {}
    X, Y, Q, M_ = T.build_n2(tr, eqs, consts, a.kmax, dtr); Xv, Yv, Qv, Mv = T.build_n2(va, eqs, consts, a.kmax, dva)
    K = np.array([int(r['k']) for r in tr if not (int(r['k']) > a.kmax or float(r['rate']) >= 0.999)])
    Kv = np.array([int(r['k']) for r in va if not (int(r['k']) > a.kmax or float(r['rate']) >= 0.999)])
    if len(K) != len(X) + dtr.get('nonfinite', 0) or len(Kv) != len(Xv) + dva.get('nonfinite', 0): raise RuntimeError('pass-index bookkeeping')
    if dtr.get('nonfinite', 0) or dva.get('nonfinite', 0): raise SystemExit(f'non-finite records dropped (train {dtr}, val {dva}): pass index alignment would break; stop')
    W = np.maximum(Q, 1e-2); Wv = np.maximum(Qv, 1e-2); Wv = Wv / W.mean(); W = W / W.mean()
    if a.arm == 'C': W = pass_weights(K, W); Wv = pass_weights(Kv, Wv)
    T._seed(a.seed); net = Mo.build('N2', 'dil2t', X[0].shape[0], 1); lam = None
    if a.arm == 'B': best, ep, hist, lam = fit_rho(net, T._groups(X, Y, W), T._groups(Xv, Yv, Wv), a.epochs, seed=a.seed, log=log)
    else: best, ep, hist = T.fit(net, T._groups(X, Y, W), T._groups(Xv, Yv, Wv), a.epochs, seed=a.seed, log=log, device='cpu')
    bt = T.band_table(net, Xv, Yv, Qv, Mv); rt = rho_table(net, Xv, Yv, Qv, Kv)
    print(f'{a.name}: best val {best:.4e} at epoch {ep}; val rho median by q band {rt["q"]}', flush=True)
    meta = dict(kind='N2', arch='dil2t', cin=X[0].shape[0], cout=1, features_version=F.FEATURES_VERSION['N2'], channels=F.N2_CHANNELS,
                consts=(consts[0].tolist(), consts[1].tolist()), macs_per_point=net.macs_per_point(),
                target='(u*-u^(k)-dup)/s, s = max(q,1e-3) max|dup|', loss={'base': 'mse weighted by max(q,1e-2)', 'C': 'mse weighted by max(q,1e-2) x pass re-weight (k>=3 half)',
                                                                          'B': 'mse weighted by max(q,1e-2) + lam * mean log(|net-y|/|y|)'}[a.arm],
                arm=a.arm, lam=lam, data=dict(source='lock records (gen_lock_data.py: hermLOCKED twin ptol3e-10_B19, HERM, no net)', dir=a.data,
                                              kmax=a.kmax, n_train=len(X), n_val=len(Xv)),
                epochs=a.epochs, best_epoch=ep, best_val=best, history=hist, band_table=bt, rho_table=rt, seed=a.seed, train_device='cpu',
                tf32=T._tf32(), date=time.strftime('%Y-%m-%d %H:%M'), wall_s=time.time() - t0)
    print('saved', Mo.save_net(a.name, net, meta), flush=True)


if __name__ == '__main__':
    main()
