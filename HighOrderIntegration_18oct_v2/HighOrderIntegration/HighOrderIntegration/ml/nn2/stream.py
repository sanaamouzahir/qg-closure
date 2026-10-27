"""ml/nn2/stream.py — streaming NN2 training / evaluation from the memory-mapped shards of shards.py (26 Oct, job 1904085).

Same objective, net, optimiser and schedule as train.main (the in-memory path, kept for small sets and as the reference):
  loss per record w_r sum_i (out_i - y*_i)^2, w_r = 1 / sum y*^2 (mean epsilon^2), batch 32, Adam(lr 2e-3, wd 1e-6), lr x 0.3 at
  epoch 100, early stopping on the validation mean epsilon^2 (patience 40), best parameters restored, eps_tables on validation.
What changes is only how records reach the net:
  - an epoch visits the row blocks of every n-file in a random order (rows were stored in a random permutation, so a block mixes
    settings and families), shuffles inside the block and cuts it into batches of 32 (one n per batch, as before);
  - low-q families (default F1, F2: already oversampled, Sanaa 26 Oct) are subsampled PER EPOCH to at most `low_q_cap` records each
    (default 'mean_high' = the mean usable-record count of the other families), a fresh random subset every epoch;
  - RAM is bounded independently of the dataset size: workers read only the rows of their batch from the memmap; the process
    holds the meta arrays (a few bytes per record) and one batch of activations per worker;
  - data parallel over `workers` processes: each batch is split across the workers, every worker returns its gradient sum (same
    math as one process: the batch gradient is the sum over records), the master sums them and takes the Adam step;
  - net arithmetic: fastnet.FastDil2t (one gemm per layer; float32 compute by default, float64 masters / Adam / loss);
  - a checkpoint (parameters, Adam state, rng, epoch, best, history) after every epoch: a killed job resumes where it stopped;
  - memory guard: the peak is estimated before anything starts and the run is refused (SystemExit, clear message) above
    `mem_frac` of the node RAM; RSS of the master + workers is logged every epoch."""
import os, sys, json, time, pickle, numpy as np
from . import features as F, shards as SH
from .fastnet import FastDil2t

def _rss_bytes():
    try:
        for l in open('/proc/self/status'):
            if l.startswith('VmRSS:'): return int(l.split()[1]) * 1024
    except OSError: pass
    try:
        import psutil; return int(psutil.Process().memory_info().rss)
    except Exception: return -1

def mem_total_bytes():
    try:
        for l in open('/proc/meminfo'):
            if l.startswith('MemTotal:'): return int(l.split()[1]) * 1024
    except OSError: pass
    try:
        import psutil; return int(psutil.virtual_memory().total)
    except Exception: return -1

def estimate_peak_bytes(nmax, cin, width, batch, workers, eval_chunk, n_records_total):
    """per process: one input chunk + the cached activations of 3 layers (col stacks k(cin|w), outputs) at float64 worst case, for
    the larger of a train batch share and an eval chunk; + 150 MB interpreter/numpy; master: meta (~40 B / record) + the same"""
    rows = max(-(-batch // max(workers, 1)), eval_chunk)
    per_row = nmax * 8 * (cin + 3 * cin + 2 * (3 * width + width) + 3 * width + 2 + 8)
    proc = rows * per_row + 150e6
    return int(workers * proc + proc + 40 * n_records_total)

# ---------------------------------------------------------------- worker side ----
_W = {}
def _worker_init(shard_root, design, global_ch, compute, shapes):
    tr, _ = SH.open_split(shard_root, 'train'); va, _ = SH.open_split(shard_root, 'val')
    _W.update(tr=tr, va=va, cin=F.n_channels(design, global_ch), compute=compute, shapes=shapes)

def _params_from(flat):
    out, i = [], 0
    for s in _W['shapes']:
        k = int(np.prod(s)); out.append(np.asarray(flat[i:i + k], float).reshape(s)); i += k
    return out

def _rows(split, n, rows):
    X, Y, _ = _W[split][n]; rows = np.sort(np.asarray(rows))
    return np.asarray(X[rows, :_W['cin']]), np.asarray(Y[rows]), rows

def _job(msg):
    """('grad', flat_params, n, rows, wts, inv_batch) -> (flat grad sum, loss sum, rss) ; ('eval', flat_params, n, rows, wts) ->
    (rows, eps, weighted eps^2 terms, rss)"""
    kind = msg[0]; net = FastDil2t(_params_from(msg[1]), _W['compute'])
    if kind == 'grad':
        _, _, n, rows, wts, inv_b = msg; X, Y, rs = _rows('tr', n, rows); w = np.asarray(wts)[np.argsort(np.asarray(rows))]
        out = net.forward(X).astype(np.float64); diff = out - Y; ww = w[:, None, None]
        g = net.backward(2.0 * ww * diff * inv_b)
        return np.concatenate([x.ravel() for x in g]), float(np.sum(ww * diff ** 2)), _rss_bytes()
    _, _, n, rows, wts = msg; X, Y, rs = _rows('va', n, rows); w = np.asarray(wts)[np.argsort(np.asarray(rows))]
    out = net.forward(X).astype(np.float64); se = np.sum((out - Y) ** 2, axis=(1, 2)); ny = np.sum(np.asarray(Y, np.float64) ** 2, axis=(1, 2))
    return rs, np.sqrt(se / ny), w * se, _rss_bytes()

# ---------------------------------------------------------------- master ----
class Trainer:
    def __init__(self, shard_root, design, global_ch=False, width=4, seed=0, workers=1, compute='float32', batch=32,
                 low_q_families=('F1', 'F2'), low_q_cap='mean_high', block_rows=None, eval_chunk=256, mem_frac=0.5, log=print):
        from .train import make_net
        self.root, self.design, self.gch, self.batch, self.workers, self.compute = shard_root, design, global_ch, batch, max(1, int(workers)), compute
        self.tr, self.Ptr = SH.open_split(shard_root, 'train'); self.va, self.Pva = SH.open_split(shard_root, 'val')
        if self.Ptr['global_ch'] != bool(global_ch): raise SystemExit(f'shards built with global_ch {self.Ptr["global_ch"]}, training asks {global_ch}')
        self.cin = F.n_channels(design, global_ch); self.rng = np.random.default_rng(seed); self.log = log
        self.net = make_net(self.cin, width, self.rng); self.width = width; self.eval_chunk = eval_chunk
        self.shapes = [p.shape for p in self.net.params()]
        ok = 'okA' if design == 'A' else 'okB'
        self.ok = {n: m[ok].astype(bool) for n, (X, Y, m) in self.tr.items()}; self.okv = {n: m[ok].astype(bool) for n, (X, Y, m) in self.va.items()}
        fams = self.Ptr['families']; self.fams = fams; cnt = {f: 0 for f in fams}
        for n, (X, Y, m) in self.tr.items():
            for i, f in enumerate(fams): cnt[f] += int(np.sum(self.ok[n] & (m['fam'] == i)))
        self.n_usable = cnt; low = [f for f in (low_q_families or ()) if f in cnt]; high = [f for f in fams if f not in low and cnt[f] > 0]
        if low_q_cap in (None, 'none', 'all'): cap = None
        elif low_q_cap == 'mean_high': cap = int(np.mean([cnt[f] for f in high])) if high else None
        else: cap = int(low_q_cap)
        self.p_keep = np.ones(len(fams))
        for f in low:
            if cap is not None and cnt[f] > cap: self.p_keep[fams.index(f)] = cap / cnt[f]
        self.cap_info = dict(low_q_families=low, low_q_cap=low_q_cap, cap_records=cap, usable_records=cnt,
                             keep_probability={f: float(self.p_keep[fams.index(f)]) for f in fams},
                             expected_records_per_epoch=int(sum(cnt[f] * self.p_keep[fams.index(f)] for f in fams)))
        nmax = max(self.tr); self.block_rows = block_rows or max(batch, int(256e6 // (4 * (self.cin + 1) * nmax)) // batch * batch)
        need = estimate_peak_bytes(nmax, self.cin, width, batch, self.workers, eval_chunk, sum(len(m['w']) for _, _, m in self.tr.values()))
        tot = mem_total_bytes(); self.mem = dict(estimated_peak_bytes=need, node_ram_bytes=tot, mem_frac=mem_frac)
        if tot > 0 and need > mem_frac * tot:
            raise SystemExit(f'MEMORY GUARD: estimated peak {need / 1e9:.1f} GB > {mem_frac:.0%} of node RAM {tot / 1e9:.1f} GB; refused before '
                             f'starting (lower --train-workers or the eval chunk)')
        self.pool = None
        if self.workers > 1:
            from multiprocessing import Pool
            self.pool = Pool(self.workers, initializer=_worker_init, initargs=(shard_root, design, global_ch, compute, self.shapes))
        else: _worker_init(shard_root, design, global_ch, compute, self.shapes)

    def flat(self): return np.concatenate([p.ravel() for p in self.net.params()])
    def _map(self, msgs):
        return self.pool.map(_job, msgs, chunksize=1) if self.pool else [_job(m) for m in msgs]
    def close(self):
        if self.pool: self.pool.close(); self.pool.join(); self.pool = None

    def epoch_batches(self):
        """[(n, rows, weights)] of one epoch: blocks of every n in random order, low-q subsample, shuffle inside the block"""
        blocks = [(n, a) for n, (X, Y, m) in self.tr.items() for a in range(0, len(m['w']), self.block_rows)]
        self.rng.shuffle(blocks); out = []
        for n, a in blocks:
            m = self.tr[n][2]; b = min(a + self.block_rows, len(m['w'])); keep = self.ok[n][a:b].copy()
            pk = self.p_keep[np.clip(m['fam'][a:b], 0, None)]
            keep &= (pk >= 1.0) | (self.rng.random(b - a) < pk)
            rows = a + np.flatnonzero(keep); rows = rows[self.rng.permutation(len(rows))]
            for i in range(0, len(rows), self.batch): out.append((n, rows[i:i + self.batch], m['w'][rows[i:i + self.batch]]))
        return out

    def step(self, n, rows, wts, opt):
        W = self.workers; fl = self.flat(); parts = np.array_split(np.arange(len(rows)), min(W, len(rows)))
        res = self._map([('grad', fl, n, rows[p], wts[p], 1.0 / len(rows)) for p in parts if len(p)])
        g = np.sum([r[0] for r in res], axis=0); loss = sum(r[1] for r in res); self.worker_rss = max(r[2] for r in res)
        grads, i = [], 0
        for s in self.shapes:
            k = int(np.prod(s)); grads.append(g[i:i + k].reshape(s)); i += k
        opt.step(grads); return loss

    def evaluate(self, params_flat=None):
        """(mean weighted eps^2, per-record eps, meta tuples) over the usable validation records"""
        fl = self.flat() if params_flat is None else params_flat; msgs = []
        for n, (X, Y, m) in self.va.items():
            rows = np.flatnonzero(self.okv[n])
            for i in range(0, len(rows), self.eval_chunk): msgs.append(('eval', fl, n, rows[i:i + self.eval_chunk], m['w'][rows[i:i + self.eval_chunk]]))
        res = self._map(msgs); tot, cnt, E, M = 0.0, 0, [], []
        for msg, (rs, eps, wse, rss) in zip(msgs, res):
            m = self.va[msg[2]][2]; tot += float(np.sum(wse)); cnt += len(rs); E.append(eps)
            M += [(self.Pva['families'][int(m['fam'][r])], float(m['q_loc'][r]), int(m['mode'][r]), int(m['has_history'][r])) for r in rs]
        return tot / max(cnt, 1), (np.concatenate(E) if E else np.zeros(0)), M

def eps_tables_from(E, M):
    """train.eps_tables' tables from per-record eps and meta tuples (same keys / statistics)"""
    from . import sample
    def tab(keyf):
        d = {}
        for e, m in zip(E, M): d.setdefault(keyf(m), []).append(e)
        return {k: dict(n=len(v), median=float(np.median(v)), p90=float(np.percentile(v, 90)), mean_sq=float(np.mean(np.square(v)))) for k, v in sorted(d.items())}
    return dict(overall=dict(n=int(E.size), median=float(np.median(E)) if E.size else None, p90=float(np.percentile(E, 90)) if E.size else None,
                             mean_sq=float(np.mean(E ** 2)) if E.size else None),
                by_q_band=tab(lambda m: f"q{F.Q_BANDS[F.q_band(m[1])][0]}-{F.Q_BANDS[F.q_band(m[1])][1]}"), by_family=tab(lambda m: m[0]),
                by_mode=tab(lambda m: sample.MODES[m[2]] if 0 <= m[2] < len(sample.MODES) else 'inloop'), by_history=tab(lambda m: 'hist' if m[3] else 'nohist'))

def train(name, shard_root, design='A', global_ch=False, width=4, epochs=300, seed=0, lr=2e-3, batch=32, patience=40, workers=1,
          compute='float32', low_q_families=('F1', 'F2'), low_q_cap='mean_high', mem_frac=0.5, out_dir=None, checkpoint=None, max_epochs_this_run=None):
    from .. import models as _m
    from ... import paths
    from .train import layer_counts
    if design not in ('A', 'B'): raise SystemExit(f'design {design!r}: A or B')
    if os.path.exists(paths.model_path(name)): raise SystemExit(f'{paths.model_path(name)} exists: a trained model is never overwritten (new version name)')
    T = Trainer(shard_root, design, global_ch, width, seed, workers, compute, batch, low_q_families, low_q_cap, mem_frac=mem_frac)
    try:
        if T.Ptr.get('velocity_convention') != T.Pva.get('velocity_convention'): raise SystemExit('train / val shards: velocity conventions differ')
        opt = _m.Adam(T.net.params(), lr=lr, wd=1e-6); best = (np.inf, None); bad = 0; hist = []; ep0 = 0; t0 = time.time()
        ck = checkpoint or (os.path.join(out_dir, f'checkpoint_{name}.pkl') if out_dir else None)
        ident = dict(name=name, design=design, global_ch=global_ch, width=width, seed=seed, lr=lr, batch=batch, compute=compute, shards_train=T.Ptr['sha'],
                     shards_val=T.Pva['sha'], low_q=T.cap_info['low_q_families'], low_q_cap=str(low_q_cap))
        if ck and os.path.exists(ck):
            C = pickle.load(open(ck, 'rb'))
            if C['ident'] != ident: raise SystemExit(f'{ck}: checkpoint of another run ({C["ident"]}); move it aside')
            for p, q in zip(T.net.params(), C['params']): p[...] = q
            for a, b in zip(opt.m, C['m']): a[...] = b
            for a, b in zip(opt.v, C['v']): a[...] = b
            opt.t, opt.lr = C['t'], C['lr']; T.rng.bit_generator.state = C['rng']; best = (C['best'][0], C['best'][1]); bad = C['bad']; hist = C['hist']; ep0 = C['epoch'] + 1
            T.log(f'resumed from {ck} at epoch {ep0} (best val eps^2 {best[0]:.3e})')
        T.log(f"design {design} global_ch {global_ch}: train usable records {T.n_usable} ({sorted(T.tr)} cells), val {sum(int(v.sum()) for v in T.okv.values())}; "
              f"channels {T.cin}; MACs/cell {T.net.macs_per_point()}; workers {T.workers}; compute {compute}; batch {batch}; block rows {T.block_rows}")
        T.log(f"low-q cap: {T.cap_info}")
        T.log(f"memory: estimated peak {T.mem['estimated_peak_bytes'] / 1e9:.2f} GB, node RAM {T.mem['node_ram_bytes'] / 1e9:.1f} GB, guard {T.mem['mem_frac']:.0%}")
        done_now = 0; stopped = bad >= patience
        for ep in range(ep0, epochs):
            if stopped: break
            te = time.time(); tl = 0.0; cnt = 0; T.worker_rss = -1
            for n, rows, wts in T.epoch_batches(): tl += T.step(n, rows, wts, opt); cnt += len(rows)
            vl, _, _ = T.evaluate(); hist.append((ep, tl / max(cnt, 1), vl, opt.lr, time.time() - t0))
            if vl < best[0] - 1e-12: best = (vl, [p.copy() for p in T.net.params()]); bad = 0
            else: bad += 1
            T.log(f"  epoch {ep:4d} train eps^2 {tl / max(cnt, 1):.3e}  val eps^2 {vl:.3e}  records {cnt}  ({time.time() - te:.0f}s epoch, {time.time() - t0:.0f}s total)"
                  f"  RSS master {_rss_bytes() / 1e9:.2f} GB, worker max {T.worker_rss / 1e9:.2f} GB")
            if ep == 100: opt.lr *= 0.3
            if ck:
                os.makedirs(os.path.dirname(os.path.abspath(ck)), exist_ok=True); tmp = ck + '.tmp'; pickle.dump(dict(ident=ident, params=[p.copy() for p in T.net.params()], m=opt.m, v=opt.v, t=opt.t, lr=opt.lr, rng=T.rng.bit_generator.state,
                                                    best=best, bad=bad, hist=hist, epoch=ep), open(tmp, 'wb')); os.replace(tmp, ck)
            done_now += 1
            if bad >= patience: stopped = True; break
            if max_epochs_this_run and done_now >= max_epochs_this_run: return None, None
        for p, q in zip(T.net.params(), best[1]): p[...] = q
        _, E, M = T.evaluate(); tables = eps_tables_from(E, M)
        T.log(f"val epsilon: median {tables['overall']['median']:.3f}  p90 {tables['overall']['p90']:.3f}")
        for k, v in tables['by_q_band'].items(): T.log(f"   {k:12s} n {v['n']:6d}  median eps {v['median']:.3f}  p90 {v['p90']:.3f}")
        vc = F.check_convention(T.Ptr['velocity_convention'])
        d = os.path.dirname(paths.model_path(name)); os.makedirs(d, exist_ok=True)
        channels = F.channel_names(design, global_ch); macs, tanh = layer_counts(T.cin, width); assert macs == T.net.macs_per_point()
        T.net.save(paths.model_path(name), meta=dict(kind='nn2', design=design, global_ch=global_ch, width=width, channels=channels, macs_per_point=T.net.macs_per_point(),
                                                     tanh_per_point=tanh, velocity_convention=vc, version=2))
        json.dump(dict(name=name, kind='nn2', design=design, global_ch=global_ch, width=width, cin=T.cin, channels=channels, macs_per_point=T.net.macs_per_point(),
                       tanh_per_point=tanh, velocity_convention=vc, sources=f'shards:{shard_root}', val='shards:val', compute=f'numpy CPU streaming ({compute}, {T.workers} workers)',
                       shards_train_sha=T.Ptr['sha'], shards_val_sha=T.Pva['sha'], low_q=T.cap_info, n_train=int(sum(T.n_usable.values())),
                       n_val=int(sum(int(v.sum()) for v in T.okv.values())), best_val_eps2=float(best[0]), val_tables=tables, epochs_run=len(hist),
                       memory=T.mem, date=time.strftime('%Y-%m-%d %H:%M')), open(os.path.join(d, 'manifest.json'), 'w'), indent=1)
        T.log(f'saved {paths.model_path(name)}')
        if out_dir:
            from . import report
            for fp in report.write_training(out_dir, name, hist, tables): T.log(f'wrote {fp}')
        return T.net, tables
    finally: T.close()

def evaluate_models(models, shard_root, workers=1, compute='float64'):
    """{model: (tables, meta)} on the validation shards (evaluate.py --shards)"""
    from .train import load_model
    out = {}
    for name in models:
        net, meta = load_model(name)
        T = Trainer(shard_root, meta['design'], bool(meta['global_ch']), int(meta['width']), 0, workers, compute, low_q_cap=None)
        try:
            for p, q in zip(T.net.params(), net.params()): p[...] = q
            _, E, M = T.evaluate(); out[name] = (eps_tables_from(E, M), meta)
        finally: T.close()
    return out
