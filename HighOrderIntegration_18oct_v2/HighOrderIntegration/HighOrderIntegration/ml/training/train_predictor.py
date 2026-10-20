"""ml/training/train_predictor.py — the learned residual of the action-free quintic predictor of the three-step member:
periodic CNN 10 -> 4 -> 4 -> 1 (kernel 3) on the channels of ml/features.pred_channels3, target (u_{n+1} - u_Q)/s_Q per cell,
MSE, Adam, early stopping. Saves models/<name>/weights.pkl + manifest.json. (The dimension-agnostic pointwise variant on
stencil features of (u, f, h, diag L, dx) is the first ML work package of the spec.)

  python -m HighOrderIntegration.ml.training.train_predictor <name> [--size small|tiny2|tiny] [--train train] [--val val] [--families ...]"""
import sys, os, json, time, numpy as np
from ... import paths
from ..features import pred_channels3, quintic_u, record_inputs3
from ..models import Conv1dP, Net, train
from . import datasets

VARIANTS = ('yscaled', 'hinge')       # F3 (Sanaa 20 Oct): predictor3_v2_yscaled, predictor3_v2_hinge (same net and inputs as v2)
HINGE_TOL_FACTOR = 0.1                # hinge: r = ||u_ML - u1|| / (0.1 e_prev)  (ML2_SPEC ML-1b; predmetric.TOL_FACTOR)

def build(recs, feat_meta=None, target='u1', variant=None):
    """feat_meta: None (default, the v2 channels) or {'features': 'reg', 'reg_mu': ..., 'reg_sd': ...} (ML-1c; reg_mu None =
    raw regime channels, for the normalisation fit). The reg path needs records read with 'e_prev' in keys (iter_records).
    target: the record field of the corrected state (default 'u1', the production target; 'u1_tight' = ML-1e)
    variant (F3, default None = the v2 target, unchanged; records need iter_records(prev_link=True) and a finite
    predecessor field, the caller filters): 'yscaled' -> y' = (u1 - u_Q) / e_b,prev, e_b,prev = r['_ebprev'] (the previous
    record's e_bound, same run); inference u_P = u_Q + e_b,prev CNN. 'hinge' -> the v2 y = (u1 - u_Q)/s_Q stacked with the
    constant row c = s_Q / (0.1 e_prev), e_prev = r['_eprev'] (the previous record's e_sharp), shape (2, n); inference = v2."""
    if variant is not None and variant not in VARIANTS: raise ValueError(f'build: unknown variant {variant!r} (known: {VARIANTS})')
    X, Y = [], []
    for r in recs:
        if feat_meta is not None: ch, sQ = record_inputs3(r, feat_meta)
        else: ch, sQ = pred_channels3(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], float(r['h']), r['kappa'], float(r['dx']))
        uQ = quintic_u(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], float(r['h']))
        if variant is None: X.append(ch); Y.append(((r[target] - uQ) / sQ)[None, :]); continue
        if variant == 'yscaled': X.append(ch); Y.append(((r[target] - uQ) / float(r['_ebprev']))[None, :]); continue
        y = (r[target] - uQ) / sQ; X.append(ch); Y.append(np.stack([y, np.full(y.shape, float(sQ) / (HINGE_TOL_FACTOR * float(r['_eprev'])))]))
    return X, Y

def _stack(X, Y):
    """records may have different n (several resolutions): group by n for mini-batching"""
    groups = {}
    for x, y in zip(X, Y): groups.setdefault(x.shape[1], ([], []))[0].append(x); groups[x.shape[1]][1].append(y)
    return {n: (np.array(a), np.array(b)) for n, (a, b) in groups.items()}

def fit_loop(net, G, Gv, rng, epochs=400, patience=50, lr=2e-3, wd=1e-6, lr_drop_epoch=80, log=True):
    """the numpy training loop (arithmetic unchanged from the 18 Oct script): groups in insertion order, rng.permutation per
    group, batches of 32, one Adam, val = unweighted mean of the per-group MSE, stop at bad >= patience (patience=None:
    never stop early), lr x0.3 after epoch index lr_drop_epoch, best params restored.
    Returns (best val, best epoch, [(train, val) per epoch])."""
    from ..models import Adam
    best = (np.inf, None); best_ep = -1; bad = 0; hist = []
    opt = Adam(net.params(), lr=lr, wd=wd)
    for ep in range(epochs):
        tl = 0.0; cnt = 0
        for n, (A, B) in G.items():
            perm = rng.permutation(len(A))
            for i in range(0, len(A), 32):
                idx = perm[i:i + 32]; out = net.forward(A[idx]); diff = out - B[idx]; tl += float(np.mean(diff ** 2)) * len(idx); cnt += len(idx)
                net.backward(2 * diff / diff.size); opt.step(net.grads())
        vl = float(np.mean([np.mean((net.forward(A) - B) ** 2) for A, B in Gv.values()])); hist.append((tl / max(cnt, 1), vl))
        if vl < best[0] - 1e-12: best = (vl, [p.copy() for p in net.params()]); best_ep = ep; bad = 0
        else:
            bad += 1
            if patience is not None and bad >= patience: break
        if log and ep % 10 == 0: print(f"  epoch {ep:4d} train {tl / max(cnt, 1):.3e} val {vl:.3e}", flush=True)
        if ep == lr_drop_epoch: opt.lr *= 0.3
    for p, q in zip(net.params(), best[1]): p[...] = q
    if log: print(f"  best epoch {best_ep}, {len(hist)} epochs run", flush=True)
    return best[0], best_ep, hist

def main(name, size='small', train_split='train', val_split='val', families=None, epochs=400, seed=0):
    tr = datasets.clean(datasets.load_many(train_split, families)); va = datasets.clean(datasets.load_many(val_split, families))
    X, Y = build(tr); Xv, Yv = build(va); G, Gv = _stack(X, Y), _stack(Xv, Yv)
    rng = np.random.default_rng(seed); cin = X[0].shape[0]
    net = {'tiny2': lambda: Net([Conv1dP(cin, 2, 3, rng), Conv1dP(2, 1, 3, rng, act='none')]),
           'tiny': lambda: Net([Conv1dP(cin, 3, 3, rng), Conv1dP(3, 1, 3, rng, act='none')]),
           'small': lambda: Net([Conv1dP(cin, 4, 3, rng), Conv1dP(4, 4, 3, rng), Conv1dP(4, 1, 3, rng, act='none')])}[size]()
    print(f"train {len(X)} fields ({sorted(G)} cells) val {len(Xv)}; target rms {np.sqrt(np.mean(np.concatenate([y.ravel() for y in Y]) ** 2)):.3f}; MACs/pt {net.macs_per_point()}", flush=True)
    # one resolution group at a time per epoch (the nets are translation-equivariant, so the weights are shared across n)
    best_val, best_ep, hist = fit_loop(net, G, Gv, rng, epochs=epochs, patience=50)
    best = (best_val, None)
    rms = float(np.sqrt(best[0])); print(f"CNN ({size}): val mse {best[0]:.4e}, residual rms {rms:.4f}")
    d = os.path.dirname(paths.model_path(name)); os.makedirs(d, exist_ok=True)
    net.save(paths.model_path(name), meta=dict(macs_per_point=net.macs_per_point(), arch=size, version=3, channels=list(range(cin))))
    json.dump(dict(name=name, kind='predictor3', size=size, train=train_split, val=val_split, families=families, n_train=len(X), n_val=len(Xv), val_residual_rms=rms, macs_per_point=net.macs_per_point(), best_epoch=best_ep, epochs_run=len(hist), date=time.strftime('%Y-%m-%d %H:%M')),
              open(os.path.join(d, 'manifest.json'), 'w'), indent=1)
    json.dump(dict(train_val_mse=hist), open(paths.results_file('training', 'history.json', name), 'w'))      # A10 + R7: results/training/json/<name>/
    print('saved', paths.model_path(name))

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    fam = opt('--families', None); main(a[0], opt('--size', 'small'), opt('--train', 'train'), opt('--val', 'val'), fam.split(',') if fam else None)
