"""ml/training/train_estimator.py — the learned error estimate of the three-step member: MLP 9 -> 16 -> 16 -> 1 (tanh) on
the nine features of the defect alpha_3 (ml/features.est_features), target log10(e_sharp / e_bound), MSE, Adam, early
stopping on the validation split. Saves models/<name>/weights.pkl + manifest.json.

  python -m HighOrderIntegration.ml.training.train_estimator <name> [--train train] [--val val] [--families F1,F2,...]"""
import sys, os, json, time, numpy as np
from ... import paths
from ..features import est_features
from ..models import Dense, Net, train
from . import datasets

def build(recs, ewom=0.3):
    X, Y = [], []
    for r in recs:
        if not (np.isfinite(r['e_sharp']) and r['e_sharp'] > 0 and r['e_bound'] > 0): continue
        f, eb, es = est_features(r['alpha'], float(r['h']), r['kappa'], float(r['dx']), ewom=ewom)
        if not np.all(np.isfinite(f)): continue
        X.append(f); Y.append([np.log10(r['e_sharp'] / eb)])
    return np.array(X), np.array(Y)

def main(name, train_split='train', val_split='val', families=None, epochs=400, seed=0):
    tr = datasets.clean(datasets.load_many(train_split, families)); va = datasets.clean(datasets.load_many(val_split, families))
    X, Y = build(tr); Xv, Yv = build(va); mu, sd = X.mean(0), X.std(0) + 1e-12
    print(f"train {X.shape} val {Xv.shape}; bound-form rms log-error (val) {np.sqrt(np.mean(Yv ** 2)):.3f}", flush=True)
    rng = np.random.default_rng(seed); net = Net([Dense(9, 16, rng), Dense(16, 16, rng), Dense(16, 1, rng, act='none')])
    best, hist = train(net, (X - mu) / sd, Y, (Xv - mu) / sd, Yv, epochs=epochs, batch=64, lr=2e-3, patience=40, log=sys.stdout)
    out = net.forward((Xv - mu) / sd); rms = float(np.sqrt(np.mean((out - Yv) ** 2))); mx = float(np.abs(out - Yv).max())
    print(f"MLP (val): rms log-error {rms:.3f}, max |log-error| {mx:.2f}; MACs {net.macs()}")
    d = os.path.dirname(paths.model_path(name)); os.makedirs(d, exist_ok=True)
    net.save(paths.model_path(name), meta=dict(mu=mu, sd=sd, macs=net.macs(), arch='9-16-16-1 tanh'))
    json.dump(dict(name=name, kind='estimator', train=train_split, val=val_split, families=families, n_train=int(len(X)), n_val=int(len(Xv)), val_rms_log=rms, val_max_log=mx, macs=net.macs(), date=time.strftime('%Y-%m-%d %H:%M')),
              open(os.path.join(d, 'manifest.json'), 'w'), indent=1)
    print('saved', paths.model_path(name))

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    fam = opt('--families', None); main(a[0], opt('--train', 'train'), opt('--val', 'val'), fam.split(',') if fam else None)
