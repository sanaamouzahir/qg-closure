"""ml/training/train_passnet.py — Stage A, step 2a: ML-N, the learned correction of a correction pass.
A pass gives the Picard increment dup_k = Phi(u^(k)) - u^(k); the fixed point is u* = u^(k) + (I - Phi')^-1 dup_k (Newton on
the fixed-point equation, exact for a linear Phi). The net predicts the difference between the Newton and the Picard
corrections, (u* - u^(k) - dup_k), from local fields; the update becomes du = dup_k + s * net, s = max|dup_k|. On the modes
where the passes contract slowly (q ~ 0.6: the long-wave convective modes) this is the factor 1/(1 - q) the Picard pass
lacks; on the fast modes it is ~0.

Inputs: ml/features.pass_channels (8 channels: dup/s, dup_prev/s, (u - u_n)/s_u, kappa/max, |vel|/max, three standardised
constants log10 h, log10 sigma dt, log10 C). Target per cell: (u* - u^(k) - dup_k)/s, with u* the step's state converged to
pass_tight (passdata.py). Loss: MSE over cells. Architecture 'dil4' (dilated, receptive field 31 cells: the slow-mode
correction is a smoothing operator of range ~20 cells) or 'small'. Records: passdata.py (one per pass).

  python -m HighOrderIntegration.ml.training.train_passnet <name> [--arch dil4|small] [--train train] [--val val] [--families F3,F4,F6] [--epochs 400] [--kmax 6]
--kmax: use the passes k <= kmax of each step (the late passes have tiny increments and the same operator; default all)."""
import sys, os, json, time, numpy as np
from ... import paths
from ..features import pass_channels, _velocity_field
from ..models import build_arch
from . import passdata, splits
from .train_np import _stack, fit

def build(recs, eqs, consts=None, kmax=None):
    X, Y, C = [], [], []
    for r in recs:
        if kmax is not None and int(r['k']) > kmax: continue
        eq = eqs[r['label']]; h = float(r['h']); n = r['u'].size; vel = _velocity_field(eq, float(r['t_step']) + h, n)
        ch, s = pass_channels(r['dup'], r['dup_prev'], r['u'], r['un'], r['kappa'], vel, h, float(r['dx']), consts)
        X.append(ch); Y.append(((r['ustar'] - r['u'] - r['dup']) / s)[None, :])
        vmax = 0.0 if vel is None else float(np.abs(vel).max())
        C.append([np.log10(h), np.log10(4 * h * r['kappa'].max() / float(r['dx']) ** 2 + 1e-300), np.log10(vmax * h / float(r['dx']) + 1e-12)])
    return X, Y, np.array(C)

def _eqs(split_csv, families):
    """{run label: equation} for the pass records of the splits (from passes_meta.json)"""
    eqs = {}
    for sp in split_csv.split(','):
        base = paths.data_dir(sp.strip())
        if not os.path.isdir(base): continue
        for fam in sorted(os.listdir(base)):
            if families and fam not in families: continue
            for lab in sorted(os.listdir(os.path.join(base, fam))):
                mp = os.path.join(base, fam, lab, 'passes_meta.json')
                if os.path.exists(mp):
                    m = json.load(open(mp)); eqs[lab] = splits.make_equation(m['family'], m['kwargs'])
    return eqs

def main(name, arch='dil4', train_split='train', val_split='val', families=None, epochs=400, kmax=None, seed=0):
    tr = passdata.load_many(train_split, families); va = passdata.load_many(val_split, families); eqs = {**_eqs(train_split, families), **_eqs(val_split, families)}
    _, _, Craw = build(tr, eqs, None, kmax); consts = (Craw.mean(0), Craw.std(0) + 1e-12)
    X, Y, _ = build(tr, eqs, consts, kmax); Xv, Yv, _ = build(va, eqs, consts, kmax); G, Gv = _stack(X, Y), _stack(Xv, Yv)
    cin = X[0].shape[0]; net = build_arch(arch, cin, 1, np.random.default_rng(seed))
    print(f"ML-N: train {len(X)} pass records ({sorted(G)} cells) val {len(Xv)}; target rms {np.sqrt(np.mean(np.concatenate([y.ravel() for y in Y]) ** 2)):.3f}; MACs/pt {net.macs_per_point()}", flush=True)
    best = fit(net, G, Gv, epochs, seed); rms = float(np.sqrt(best)); print(f"ML-N ({arch}): val mse {best:.4e}, residual rms {rms:.4f}")
    d = os.path.dirname(paths.model_path(name)); os.makedirs(d, exist_ok=True)
    meta = dict(kind='ml-n', arch=arch, cin=cin, cout=1, macs_per_point=net.macs_per_point(), consts=(consts[0].tolist(), consts[1].tolist()), features_version='A-N',
                channels=['dup/s', 'dup_prev/s', '(u-un)/su', 'kappa/max', '|vel|/max', 'log10 h (std)', 'log10 sigma dt (std)', 'log10 C (std)'],
                target='(u*-u^(k)-dup)/s', loss='mse', kmax=kmax, data=dict(train=train_split, val=val_split, families=families))
    net.save(paths.model_path(name), meta=meta)
    json.dump(dict(name=name, n_train=len(X), n_val=len(Xv), val_residual_rms=rms, date=time.strftime('%Y-%m-%d %H:%M'), **{k: v for k, v in meta.items() if k != 'consts'}),
              open(os.path.join(d, 'manifest.json'), 'w'), indent=1)
    print('saved', paths.model_path(name))

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    fam = opt('--families', None); km = opt('--kmax', None)
    main(a[0], opt('--arch', 'dil4'), opt('--train', 'train'), opt('--val', 'val'), fam.split(',') if fam else None, int(opt('--epochs', 400)), int(km) if km else None)
