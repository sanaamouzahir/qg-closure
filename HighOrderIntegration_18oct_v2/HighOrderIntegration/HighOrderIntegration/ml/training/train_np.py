"""ml/training/train_np.py — Stage A, step 1: ML-NP, the learned correction of the rational predictor's extrapolations.
The rational predictor extrapolates the remainder to the new level (cubic through N_{n-2}, N_{n-1}, N_n, Ndot_n:
N^P_cubic, h Ndot^P_cubic; coefficients.PRED3_N / PRED3_ND) and applies E^-1 once. The net corrects the two extrapolations;
the E^-1 action is unchanged (the start keeps the rational predictor's spectral shape, so the passes contract at their fast
rate from a smaller start).

Inputs: ml/features.np_channels (8 channels), scale s_N = max|N^P_cubic - N^P_quad| (the cubic's own O(h^4) remainder up to a
power of h). Targets (2 outputs per cell): (N(u_1) - N^P_cubic)/s_N and (h Ndot(u_1) - h Ndot^P_cubic)/s_N, with N(u_1) =
f(u_1) - L u_1 and h Ndot(u_1) = h (Jf(u_1) + f_t(u_1) - L f(u_1)), L = L(u_n) (the predictor's operator), u_1 the accepted
state of the record. f(u_1) is recomputed from the equation (one f per record, offline); Jf(u_1) + f_t is the record's Jf1.
Loss: MSE over cells and both outputs. Periodic CNN 'small' (8 -> 4 -> 4 -> 2, kernel 3) or 'dil4'. Manifest: FEATURES_v3 rules
(features_version 'A-NP', channel list, consts = (mu, sd) of the two constant channels over the training records, target, loss, data).

  python -m HighOrderIntegration.ml.training.train_np <name> [--arch small|dil4] [--train train] [--val val] [--families F3,F4,F6] [--epochs 400]
Records: the step records of datasets.py (fields un, um, uq, fn, fm, fq, u1, upp, Jf1, h, t, kappa, dx + meta kwargs)."""
import sys, os, json, time, numpy as np
from ... import paths
from ..features import np_channels, _velocity_field
from ..models import build_arch, Adam
from . import datasets, splits

def _records_with_eq(split_csv, families):
    """records grouped with their equation (rebuilt from the run's meta), for L(u_n) and f(u_1)"""
    out = []
    for sp in split_csv.split(','):
        base = paths.data_dir(sp.strip())
        if not os.path.isdir(base): continue
        for fam in sorted(os.listdir(base)):
            if families and fam not in families: continue
            for lab in sorted(os.listdir(os.path.join(base, fam))):
                d = os.path.join(base, fam, lab)
                if not os.path.exists(os.path.join(d, 'records.npz')): continue
                from ...io.records import read_records
                recs, meta = read_records(d); eq = splits.make_equation(meta['family'], meta['kwargs'])
                out.append((eq, recs))
    return out

def build(groups, consts=None):
    """(X, Y, raw constants) per record: channels (8 x n), targets (2 x n)"""
    X, Y, C = [], [], []
    for eq, recs in groups:
        for r in recs:
            if 'Jf1' not in r: continue                                   # records written before 20 Oct carry no Jf1
            h = float(r['h']); t = float(r['t']); L = eq.L(r['un'])
            Nq, Nm, Nn = r['fq'] - L @ r['uq'], r['fm'] - L @ r['um'], r['fn'] - L @ r['un']; hNdn = h * (r['upp'] - L @ r['fn'])
            f1 = eq.f(r['u1'], t + h); N1 = f1 - L @ r['u1']; hNd1 = h * (r['Jf1'] - L @ f1)
            vel = _velocity_field(eq, t + h, r['un'].size)
            ch, NPc, hNdPc, sN = np_channels(Nq, Nm, Nn, hNdn, r['kappa'], vel, h, float(r['dx']), consts)
            X.append(ch); Y.append(np.stack([(N1 - NPc) / sN, (hNd1 - hNdPc) / sN])); C.append([np.log10(h), np.log10(4 * h * r['kappa'].max() / float(r['dx']) ** 2 + 1e-300)])
    return X, Y, np.array(C)

def _stack(X, Y):
    groups = {}
    for x, y in zip(X, Y): groups.setdefault(x.shape[1], ([], []))[0].append(x); groups[x.shape[1]][1].append(y)
    return {n: (np.array(a), np.array(b)) for n, (a, b) in groups.items()}

def fit(net, G, Gv, epochs, seed=0, log=sys.stdout):
    rng = np.random.default_rng(seed); opt = Adam(net.params(), lr=2e-3, wd=1e-6); best = (np.inf, None); bad = 0
    for ep in range(epochs):
        tl = 0.0; cnt = 0
        for n, (A, B) in G.items():
            perm = rng.permutation(len(A))
            for i in range(0, len(A), 32):
                idx = perm[i:i + 32]; out = net.forward(A[idx]); diff = out - B[idx]; tl += float(np.mean(diff ** 2)) * len(idx); cnt += len(idx)
                net.backward(2 * diff / diff.size); opt.step(net.grads())
        vl = float(np.mean([np.mean((net.forward(A) - B) ** 2) for A, B in Gv.values()]))
        if vl < best[0] - 1e-12: best = (vl, [p.copy() for p in net.params()]); bad = 0
        else:
            bad += 1
            if bad >= 50: break
        if ep % 10 == 0: print(f"  epoch {ep:4d} train {tl / max(cnt, 1):.3e} val {vl:.3e}", file=log, flush=True)
        if ep == 80: opt.lr *= 0.3
    for p, q in zip(net.params(), best[1]): p[...] = q
    return best[0]

def main(name, arch='small', train_split='train', val_split='val', families=None, epochs=400, seed=0):
    gtr = _records_with_eq(train_split, families); gva = _records_with_eq(val_split, families)
    _, _, Craw = build(gtr); consts = (Craw.mean(0), Craw.std(0) + 1e-12)          # standardisation of the constant channels (FEATURES_v3)
    X, Y, _ = build(gtr, consts); Xv, Yv, _ = build(gva, consts); G, Gv = _stack(X, Y), _stack(Xv, Yv)
    cin = X[0].shape[0]; net = build_arch(arch, cin, 2, np.random.default_rng(seed))
    print(f"ML-NP: train {len(X)} records ({sorted(G)} cells) val {len(Xv)}; target rms {np.sqrt(np.mean(np.concatenate([y.ravel() for y in Y]) ** 2)):.3f}; MACs/pt {net.macs_per_point()}", flush=True)
    best = fit(net, G, Gv, epochs, seed); rms = float(np.sqrt(best)); print(f"ML-NP ({arch}): val mse {best:.4e}, residual rms {rms:.4f}")
    d = os.path.dirname(paths.model_path(name)); os.makedirs(d, exist_ok=True)
    meta = dict(kind='ml-np', arch=arch, cin=cin, cout=2, macs_per_point=net.macs_per_point(), consts=(consts[0].tolist(), consts[1].tolist()), features_version='A-NP',
                channels=['(Nq-Nn)/sN', '(Nm-Nn)/sN', 'hNdn/sN', '(NPc-NPq)/sN', 'kappa/max', '|vel|/max', 'log10 h (std)', 'log10 sigma dt (std)'],
                target='((N(u1)-NPc)/sN, (hNd(u1)-hNdPc)/sN)', loss='mse', data=dict(train=train_split, val=val_split, families=families))
    net.save(paths.model_path(name), meta=meta)
    json.dump(dict(name=name, n_train=len(X), n_val=len(Xv), val_residual_rms=rms, date=time.strftime('%Y-%m-%d %H:%M'), **{k: v for k, v in meta.items() if k != 'consts'}),
              open(os.path.join(d, 'manifest.json'), 'w'), indent=1)
    print('saved', paths.model_path(name))

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    fam = opt('--families', None); main(a[0], opt('--arch', 'small'), opt('--train', 'train'), opt('--val', 'val'), fam.split(',') if fam else None, int(opt('--epochs', 400)))
