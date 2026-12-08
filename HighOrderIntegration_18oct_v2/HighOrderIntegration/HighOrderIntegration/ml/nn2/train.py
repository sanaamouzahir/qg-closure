"""ml/nn2/train.py — train the correction net on nn2 records (any variant, any mix), design A or B.

Net: 'dil2t' — three periodic convolutions, kernel 3, dilations 1, 4, 8, width w (default 8), tanh, linear output
     (MAC/cell = 3 w cin + 3 w^2 + 3 w; w = 8, design A: 192 + 168 + 24 = 384 ... use --width 4 for the production budget).
Loss: epsilon^2 per record = sum_i (c_i - c*_i)^2 / sum_i c*_i^2  (weighted MSE on y = c*/s with w_r = 1/sum_i y*_i^2),
      the exact quantity the stop rule needs; the manifest reports validation epsilon by q band, family and error mode.
Early stopping on the validation mean epsilon^2. Records of different n are batched by n (the nets are translation-equivariant).

  python -m HighOrderIntegration.ml.nn2.train <name> --design A|B --shards DIR [--train-workers W] [--compute float32|float64]
         [--low-q-families F1,F2|none] [--low-q-cap mean_high|none|<records>] [--mem-frac 0.5] [--width 4] [--epochs 300] [--out-dir DIR]
         [--batch 32] [--checkpoint FILE.pkl] (resumes from it when it exists)
     STREAMING (26 Oct, job 1904085; the production path): batches from the memory-mapped shards of shards.py, bounded RAM (stream.py).
  python -m HighOrderIntegration.ml.nn2.train <name> --design A|B [--sources sampled:train[,inloop:<arm>:train]] [--val sampled:val]
     IN MEMORY (the reference path; every record in RAM: small sets and tests only)
                                              [--global-ch] [--width 8] [--epochs 300] [--families F3,F4] [--seed 0]
                                              [--sampled-root DIR] [--inloop-root DIR] [--out-dir DIR]
Saves models/<name>/weights.pkl + manifest.json (kind 'nn2', channels, design, global_ch, width, velocity_convention, cin, MACs and
tanh per cell, epsilon tables). models dir = paths.MODELS (HOI_MODELS). Record roots: --sampled-root / --inloop-root (defaults
data/nn2_sampled, data/nn2_inloop). All records must carry ONE velocity_convention (else refused); it goes into the manifest.
COMPUTE: pure numpy (ml.models Conv1dP / Net / Adam), single process, CPU only. There is no torch / JAX / CuPy path: a GPU
allocated to this job is NOT used."""
import sys, os, json, time, numpy as np
from ... import paths
from ..models import Conv1dP, Net, Adam
from . import features as F
from . import sample, inloop

def load_sources(spec, families=None, sampled_root=None, inloop_root=None):
    recs = []
    for item in spec.split(','):
        p = item.split(':')
        if p[0] == 'sampled': recs += sample.load(p[1], families, root=sampled_root)
        elif p[0] == 'inloop': recs += inloop.load(p[1], p[2], families, root=inloop_root)
        else: raise ValueError(item)
    return recs

def record_convention(recs, what='records'):
    """the ONE velocity_convention of a record set (record_fields of every setting); mixed or missing -> SystemExit"""
    vc = {str(r.get('velocity_convention', '<missing>')) for r in recs}
    if len(vc) != 1 or '<missing>' in vc: raise SystemExit(f'{what}: velocity_convention {sorted(vc)} (one convention per training set, recorded)')
    return F.check_convention(vc.pop())

def layer_counts(cin, width):
    """(MAC per cell, tanh per cell) of make_net(cin, width): the arithmetic-cost inputs (benchmark/group.nn2_arith_specs)"""
    net = make_net(cin, width, np.random.default_rng(0))
    return int(sum(l.cin * l.cout * l.k for l in net.layers)), int(sum(l.cout for l in net.layers if l.act == 'tanh'))

def load_model(name):
    """(net, meta) of an nn2 model; the stored parameter shapes must equal the rebuilt net's (Net.load zips silently) and
    meta['macs_per_point'] must equal the network's; net.name = 'NN2:<name>' (the ledger key nn[NN2:<name>])"""
    import pickle
    P = pickle.load(open(paths.model_path(name), 'rb')); meta = P['meta']
    if meta.get('kind') != 'nn2': raise ValueError(f'{name}: not an nn2 model (kind {meta.get("kind")!r})')
    net = make_net(len(meta['channels']), int(meta['width']), np.random.default_rng(0))
    if len(P['params']) != len(net.params()) or any(np.shape(a) != b.shape for a, b in zip(P['params'], net.params())):
        raise ValueError(f'{name}: stored parameter shapes do not fit the nn2 net (cin {len(meta["channels"])}, width {meta["width"]})')
    net.load(paths.model_path(name))
    if int(meta['macs_per_point']) != net.macs_per_point(): raise ValueError(f'{name}: meta macs_per_point {meta["macs_per_point"]} != network {net.macs_per_point()}')
    if len(meta['channels']) != F.n_channels(meta['design'], bool(meta['global_ch'])): raise ValueError(f'{name}: {len(meta["channels"])} channels for design {meta["design"]} global_ch {meta["global_ch"]}')
    F.check_convention(meta['velocity_convention']); net.name = f'NN2:{name}'
    return net, meta

def build(recs, design, global_ch):
    X, Y, W, meta = [], [], [], []
    for r in recs:
        ch, s, y = F.build(r, design, global_ch); ny2 = float(np.sum(y ** 2))
        if not np.isfinite(ch).all() or ny2 == 0: continue
        X.append(ch); Y.append(y[None, :]); W.append(1.0 / ny2); meta.append((str(r.get('kind', '?')), float(r['q_loc']), int(r.get('mode', -1)), int(r.get('has_history', 0))))
    return X, Y, np.array(W), meta

def group_by_n(X, Y, W, meta):
    G = {}
    for i, x in enumerate(X): G.setdefault(x.shape[1], []).append(i)
    return {n: (np.array([X[i] for i in idx]), np.array([Y[i] for i in idx]), W[idx], [meta[i] for i in idx]) for n, idx in G.items()}

def make_net(cin, width, rng):
    return Net([Conv1dP(cin, width, 3, rng, dil=1), Conv1dP(width, width, 3, rng, dil=4), Conv1dP(width, 1, 3, rng, act='none', dil=8)])

def eps_records(net, A, B):
    out = net.forward(A); return np.sqrt(np.sum((out - B) ** 2, axis=(1, 2)) / np.sum(B ** 2, axis=(1, 2)))

def eps_tables(net, G):
    """validation epsilon (median and 90th pct) by q band, family, error mode, history flag"""
    E, M = [], []
    for n, (A, B, W, meta) in G.items():
        for i in range(0, len(A), 256): E.append(eps_records(net, A[i:i + 256], B[i:i + 256])); M += meta[i:i + 256]
    E = np.concatenate(E) if E else np.zeros(0)
    def tab(keyf):
        d = {}
        for e, m in zip(E, M): d.setdefault(keyf(m), []).append(e)
        return {k: dict(n=len(v), median=float(np.median(v)), p90=float(np.percentile(v, 90)), mean_sq=float(np.mean(np.square(v)))) for k, v in sorted(d.items())}
    return dict(overall=dict(n=int(E.size), median=float(np.median(E)) if E.size else None, p90=float(np.percentile(E, 90)) if E.size else None, mean_sq=float(np.mean(E ** 2)) if E.size else None),
                by_q_band=tab(lambda m: f"q{F.Q_BANDS[F.q_band(m[1])][0]}-{F.Q_BANDS[F.q_band(m[1])][1]}"), by_family=tab(lambda m: m[0]),
                by_mode=tab(lambda m: sample.MODES[m[2]] if 0 <= m[2] < len(sample.MODES) else 'inloop'), by_history=tab(lambda m: 'hist' if m[3] else 'nohist'))

def main(name, design='A', sources='sampled:train', val='sampled:val', global_ch=False, width=8, epochs=300, families=None, seed=0, lr=2e-3, batch=32, patience=40,
         sampled_root=None, inloop_root=None, out_dir=None):
    """out_dir: also write training_curve.csv (epoch, train / val mean eps^2, lr, seconds) and validation_epsilon.{csv,json}
    (report.py) there. A model folder that already holds weights is never overwritten (SystemExit)."""
    if design not in ('A', 'B'): raise SystemExit(f'design {design!r}: A or B')
    if os.path.exists(paths.model_path(name)): raise SystemExit(f'{paths.model_path(name)} exists: a trained model is never overwritten (new version name)')
    tr = load_sources(sources, families, sampled_root, inloop_root); va = load_sources(val, families, sampled_root, inloop_root)
    if not tr or not va: raise SystemExit(f'no records: train {len(tr)} val {len(va)}')
    vconv = record_convention(tr, 'train records')
    if record_convention(va, 'val records') != vconv: raise SystemExit(f'train / val velocity conventions differ')
    X, Y, W, M = build(tr, design, global_ch); Xv, Yv, Wv, Mv = build(va, design, global_ch)
    if not X or not Xv: raise SystemExit(f'no records: train {len(X)} val {len(Xv)}')
    G, Gv = group_by_n(X, Y, W, M), group_by_n(Xv, Yv, Wv, Mv); cin = X[0].shape[0]; rng = np.random.default_rng(seed); net = make_net(cin, width, rng)
    print(f"design {design} global_ch {global_ch}: train {len(X)} records ({sorted(G)} cells), val {len(Xv)}; channels {cin}; MACs/cell {net.macs_per_point()}", flush=True)
    opt = Adam(net.params(), lr=lr, wd=1e-6); best = (np.inf, None); bad = 0; t0 = time.time(); hist = []
    def val_loss():
        tot = 0.0; cnt = 0
        for n, (A, B, Wn, _) in Gv.items():
            for i in range(0, len(A), 256):
                out = net.forward(A[i:i + 256]); tot += float(np.sum(Wn[i:i + 256] * np.sum((out - B[i:i + 256]) ** 2, axis=(1, 2)))); cnt += len(out)
        return tot / max(cnt, 1)
    for ep in range(epochs):
        tl = 0.0; cnt = 0
        for n, (A, B, Wn, _) in G.items():
            perm = rng.permutation(len(A))
            for i in range(0, len(A), batch):
                idx = perm[i:i + batch]; out = net.forward(A[idx]); diff = out - B[idx]; w = Wn[idx][:, None, None]
                tl += float(np.sum(w * diff ** 2)); cnt += len(idx)
                net.backward(2.0 * w * diff / len(idx)); opt.step(net.grads())
        vl = val_loss(); hist.append((ep, tl / max(cnt, 1), vl, opt.lr, time.time() - t0))
        if vl < best[0] - 1e-12: best = (vl, [p.copy() for p in net.params()]); bad = 0
        else:
            bad += 1
            if bad >= patience: break
        if ep % 10 == 0: print(f"  epoch {ep:4d} train eps^2 {tl / max(cnt, 1):.3e}  val eps^2 {vl:.3e}  ({time.time() - t0:.0f}s)", flush=True)
        if ep == 100: opt.lr *= 0.3
    for p, q in zip(net.params(), best[1]): p[...] = q
    tables = eps_tables(net, Gv); print(f"val epsilon: median {tables['overall']['median']:.3f}  p90 {tables['overall']['p90']:.3f}")
    for k, v in tables['by_q_band'].items(): print(f"   {k:12s} n {v['n']:6d}  median eps {v['median']:.3f}  p90 {v['p90']:.3f}")
    d = os.path.dirname(paths.model_path(name)); os.makedirs(d, exist_ok=True)
    channels = F.channel_names(design, global_ch); macs, tanh = layer_counts(cin, width)
    assert macs == net.macs_per_point()
    net.save(paths.model_path(name), meta=dict(kind='nn2', design=design, global_ch=global_ch, width=width, channels=channels, macs_per_point=net.macs_per_point(),
                                               tanh_per_point=tanh, velocity_convention=vconv, version=2))
    json.dump(dict(name=name, kind='nn2', design=design, global_ch=global_ch, width=width, cin=cin, channels=channels, macs_per_point=net.macs_per_point(),
                   tanh_per_point=tanh, velocity_convention=vconv, sources=sources, val=val, compute='numpy CPU (no GPU path)',
                   families=families, n_train=len(X), n_val=len(Xv), best_val_eps2=float(best[0]), val_tables=tables, epochs_run=len(hist), date=time.strftime('%Y-%m-%d %H:%M')),
              open(os.path.join(d, 'manifest.json'), 'w'), indent=1)
    print('saved', paths.model_path(name))
    if out_dir:
        from . import report
        for fp in report.write_training(out_dir, name, hist, tables): print('wrote', fp)
    return net, tables

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    fam = opt('--families', None)
    if '--shards' in a:            # 26 Oct (job 1904085): streaming from the memory-mapped shards (ml/nn2/shards.py, stream.py)
        from . import stream
        lq = opt('--low-q-families', 'F1,F2')
        stream.train(a[0], opt('--shards', None), opt('--design', 'A'), '--global-ch' in a, int(opt('--width', 8)), int(opt('--epochs', 300)), int(opt('--seed', 0)),
                     workers=int(opt('--train-workers', 1)), compute=opt('--compute', 'float32'), low_q_families=tuple(f for f in lq.split(',') if f) if lq != 'none' else (),
                     low_q_cap=opt('--low-q-cap', 'mean_high'), mem_frac=float(opt('--mem-frac', 0.5)), out_dir=opt('--out-dir', None),
                     batch=int(opt('--batch', 32)), checkpoint=opt('--checkpoint', None))
        sys.exit(0)
    main(a[0], opt('--design', 'A'), opt('--sources', 'sampled:train'), opt('--val', 'sampled:val'), '--global-ch' in a, int(opt('--width', 8)), int(opt('--epochs', 300)),
         fam.split(',') if fam else None, int(opt('--seed', 0)), sampled_root=opt('--sampled-root', None), inloop_root=opt('--inloop-root', None), out_dir=opt('--out-dir', None))
