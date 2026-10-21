"""ml/training/stageA_torch.py — the Stage A trainers in PyTorch (20 Oct, Sanaa's orders), streamed from the pack shards
(stageA_pack.py). Same nets, inputs, targets, loss and optimiser as the numpy reference trainers (train_np.py, train_passnet.py):

  nets      'small' (cin -> 4 -> 4 -> cout, kernel 3, tanh, last identity) and 'dil4' (four kernel-3 convolutions, dilations
            1, 2, 4, 8, receptive field 31 cells), periodic: circular padding r*dil on both sides, so out[p] = sum_o W[o] x[p + (o-r) dil]
            exactly as models.Conv1dP (_roll_stack). Initial weights = models.build_arch(arch, cin, cout, default_rng(seed)), copied.
  inputs    the stored varying channels + the constant channels (C - mu)/sd, mu/sd = mean/std(+1e-12) of the raw constants over
            the TRAINING selection (train_np/train_passnet consts; for ML-N after the kmax filter)
  loss      MSE over cells and outputs (numpy: backward(2 diff / diff.size)); Adam lr 2e-3, betas (0.9, 0.999), eps 1e-8, weight decay
            1e-6 added to the gradient (numpy Adam's wd: L2, = torch.optim.Adam weight_decay); batch 32; lr x 0.3 after epoch 80;
            early stop on the validation MSE (mean over the n-groups of the per-group MSE, as train_np.fit) with patience 50;
            the best weights are restored.
  differences (stated): batches are drawn from all n-groups in one shuffled order per epoch (numpy: group after group), and the
            data are float32 by default (--dtype float64 available); the weights are exported in float64.
Export: models.Net.save format at paths.model_path(name) (models/<name>/weights.pkl) + manifest.json, loadable by models.load_net
(the scheme's numpy inference); after export the numpy forward of the saved file is compared with the torch forward on validation
samples and the max difference is written to the manifest.

  python -m HighOrderIntegration.ml.training.stageA_torch np      <name> [--arch small] [--train train] [--val val] [--epochs 400]
  python -m HighOrderIntegration.ml.training.stageA_torch passnet <name> [--arch dil4]  [--kmax 8] ...
  common: [--families F3,F4,F6] [--max-per-setting K] [--batch 32] [--workers 2] [--seed 0] [--dtype float32|float64] [--device auto|cpu|cuda]
          [--max-hours H] (stop before the wall budget; best weights so far exported) [--resume] (continue from models/<name>.ckpt.pt)
--max-per-setting K: at most K samples per setting (run label without its _Nt<..> part), drawn with the seed; off by default."""
import os, sys, json, time, re, numpy as np
import torch
import torch.nn as tnn
import torch.nn.functional as F
from ... import paths
from ..models import build_arch, load_net
from .stageA_pack import lane_dir, NVAR, NCST

LANE_META = {
    'np': dict(kind='ml-np', cout=2, features_version='A-NP', default_arch='small',
               channels=['(Nq-Nn)/sN', '(Nm-Nn)/sN', 'hNdn/sN', '(NPc-NPq)/sN', 'kappa/max', '|vel|/max', 'log10 h (std)', 'log10 sigma dt (std)'],
               target='((N(u1)-NPc)/sN, (hNd(u1)-hNdPc)/sN)'),
    'passnet': dict(kind='ml-n', cout=1, features_version='A-N', default_arch='dil4',
                    channels=['dup/s', 'dup_prev/s', '(u-un)/su', 'kappa/max', '|vel|/max', 'log10 h (std)', 'log10 sigma dt (std)', 'log10 C (std)'],
                    target='(u*-u^(k)-dup)/s'),
}

# ---------------------------------------------------------------- nets -------------------------------------------------------------
class PConv(tnn.Module):
    """models.Conv1dP in torch: periodic (circular) padding, dilation, tanh or identity"""
    def __init__(self, cin, cout, k, dil=1, act='tanh'):
        super().__init__(); self.k, self.dil, self.act = k, dil, act; self.r = (k - 1) // 2
        self.weight = tnn.Parameter(torch.zeros(cout, cin, k, dtype=torch.float64)); self.bias = tnn.Parameter(torch.zeros(cout, dtype=torch.float64))   # float64: the copy of the numpy weights is exact
    def forward(self, x):
        p = self.r * self.dil
        z = F.conv1d(F.pad(x, (p, p), mode='circular'), self.weight, self.bias, dilation=self.dil)
        return torch.tanh(z) if self.act == 'tanh' else z

def torch_net(np_net):
    """the torch copy of a numpy models.Net of Conv1dP layers (weights copied, float64)"""
    layers = []
    for l in np_net.layers:
        m = PConv(l.cin, l.cout, l.k, l.dil, 'tanh' if l.act == 'tanh' else 'none')
        with torch.no_grad(): m.weight.copy_(torch.from_numpy(np.asarray(l.W, dtype=np.float64))); m.bias.copy_(torch.from_numpy(np.asarray(l.b, dtype=np.float64)))
        layers.append(m)
    return tnn.Sequential(*layers).double()

def export_params(tnet, np_net):
    """the torch weights written into the numpy net (float64), in place; returns np_net"""
    for m, l in zip(tnet, np_net.layers):
        l.W[...] = m.weight.detach().cpu().double().numpy(); l.b[...] = m.bias.detach().cpu().double().numpy()
    return np_net

# ---------------------------------------------------------------- streamed data ----------------------------------------------------
def _setting_of(label): return re.sub(r'_Nt\d+', '', label)

class Shards:
    """the pack shards of (lane, split) as memory maps; a selection of samples by family / per-setting cap / kmax"""
    def __init__(self, lane, split, families=None, max_per_setting=None, kmax=None, seed=0):
        if paths.is_test_split(split): raise ValueError(f'{split!r} is a test split: training/validation never read test data (ruling R2)')
        d = lane_dir(lane, split); ip = os.path.join(d, 'index.json')
        if not os.path.exists(ip): raise FileNotFoundError(f'{ip} missing: run stageA_pack pack + finalize for {lane}/{split} first')
        self.idx = json.load(open(ip)); self.lane, self.split, self.d = lane, split, d
        if self.idx.get('missing_tasks'): raise RuntimeError(f"{lane}/{split}: pack tasks missing {self.idx['missing_tasks']}: complete the pack first")
        if kmax is not None and self.idx.get('kmax') is not None and kmax > self.idx['kmax']: raise ValueError(f"--kmax {kmax} > packed kmax {self.idx['kmax']}")
        self.parts = self.idx['parts']; self.mm = {}; rows = []      # rows: (part, row, n) of the selected samples
        runs = self.idx['runs']; rng = np.random.default_rng(seed); per_setting = {}
        for pi, p in enumerate(self.parts):
            R = np.load(os.path.join(d, p['stem'] + '_R.npy')); K = np.load(os.path.join(d, p['stem'] + '_K.npy'))
            for j in range(p['count']):
                run = runs[p['run_offset'] + int(R[j])]
                if families and run['family'] not in families: continue
                if kmax is not None and lane == 'passnet' and int(K[j]) > kmax: continue
                rows.append((pi, j)); per_setting.setdefault(_setting_of(run['label']), []).append(len(rows) - 1)
        sel = np.arange(len(rows))
        if max_per_setting:
            keep = []
            for k in sorted(per_setting):
                ix = per_setting[k]; keep += list(ix if len(ix) <= max_per_setting else rng.choice(ix, max_per_setting, replace=False))
            sel = np.array(sorted(keep), dtype=np.int64)
        self.rows = np.array(rows, dtype=np.int64).reshape(-1, 2)[sel]
        self.n_of = np.array([self.parts[pi]['n'] for pi in self.rows[:, 0]], dtype=np.int64) if len(self.rows) else np.zeros(0, np.int64)
        C = {}
        for pi in np.unique(self.rows[:, 0]) if len(self.rows) else []: C[int(pi)] = np.load(os.path.join(d, self.parts[pi]['stem'] + '_C.npy'))
        self.C = np.array([C[int(pi)][j] for pi, j in self.rows], dtype=np.float64).reshape(-1, NCST[lane])
        self.consts = None
    def __len__(self): return len(self.rows)
    def __getstate__(self):                     # DataLoader workers re-open the memory maps (a pickled memmap would copy its data)
        s = dict(self.__dict__); s['mm'] = {}; return s
    def _arr(self, pi, key):
        k = (pi, key)
        if k not in self.mm: self.mm[k] = np.load(os.path.join(self.d, self.parts[pi]['stem'] + f'_{key}.npy'), mmap_mode='r')
        return self.mm[k]
    def sample(self, i, dtype):
        """(x, y) of selected sample i: the varying channels + the standardised constant channels; float64 arithmetic, then dtype"""
        pi, j = (int(v) for v in self.rows[i]); xv = np.asarray(self._arr(pi, 'X')[j], dtype=np.float64); y = np.asarray(self._arr(pi, 'Y')[j], dtype=np.float64)
        c = (self.C[i] - self.consts[0]) / self.consts[1]; n = xv.shape[1]
        x = np.concatenate([xv, np.repeat(c[:, None], n, axis=1)], axis=0)
        return x.astype(dtype), y.astype(dtype)
    def batch(self, ix, dtype):
        """(X, Y) of the selected samples ix (one n): the same arithmetic as sample(), gathered per part file (one fancy-index read
        per part instead of one read per sample)"""
        ix = np.asarray(ix, dtype=np.int64); rows = self.rows[ix]; n = int(self.n_of[ix[0]])
        X = np.empty((len(ix), NVAR[self.lane] + NCST[self.lane], n)); Y = None
        for pi in np.unique(rows[:, 0]):
            m = np.flatnonzero(rows[:, 0] == pi); js = rows[m, 1]; o = np.argsort(js)
            xa = np.asarray(self._arr(int(pi), 'X')[js[o]], dtype=np.float64); ya = np.asarray(self._arr(int(pi), 'Y')[js[o]], dtype=np.float64)
            if Y is None: Y = np.empty((len(ix),) + ya.shape[1:])
            X[m[o], :NVAR[self.lane]] = xa; Y[m[o]] = ya
        c = (self.C[ix] - self.consts[0]) / self.consts[1]; X[:, NVAR[self.lane]:, :] = c[:, :, None]
        return X.astype(dtype), Y.astype(dtype)

class _DS(torch.utils.data.Dataset):
    def __init__(self, sh, dtype): self.sh, self.dtype = sh, dtype
    def __len__(self): return len(self.sh)
    def __getitem__(self, i):
        x, y = self.sh.sample(i, self.dtype); return torch.from_numpy(x), torch.from_numpy(y)
    def __getitems__(self, ix):                 # the DataLoader fetches a whole batch at once (torch >= 2.0)
        X, Y = self.sh.batch(ix, self.dtype); return torch.from_numpy(X), torch.from_numpy(Y)

def _collate(b):
    """the batch is already stacked by _DS.__getitems__; with an older torch (no __getitems__) b is a list of (x, y)"""
    if isinstance(b, tuple): return b
    return torch.stack([x for x, _ in b]), torch.stack([y for _, y in b])

class SameNBatches(torch.utils.data.Sampler):
    """batches of one n each; shuffle=True: every n-group permuted, cut into batches, the batches of all groups shuffled together
    (one seeded generator, advanced per epoch)"""
    def __init__(self, n_of, batch, shuffle, seed=0):
        self.groups = {int(n): np.flatnonzero(n_of == n) for n in np.unique(n_of)}; self.batch, self.shuffle = batch, shuffle
        self.rng = np.random.default_rng(seed)
    def _batches(self):
        out = []
        for n, ix in sorted(self.groups.items()):
            ix = self.rng.permutation(ix) if self.shuffle else ix
            out += [ix[i:i + self.batch].tolist() for i in range(0, len(ix), self.batch)]
        if self.shuffle: out = [out[i] for i in self.rng.permutation(len(out))]
        return out
    def __iter__(self): return iter(self._batches())
    def __len__(self): return sum((len(ix) + self.batch - 1) // self.batch for ix in self.groups.values())

def _loader(sh, dtype, batch, shuffle, seed, workers):
    ds = _DS(sh, dtype); bs = SameNBatches(sh.n_of, batch, shuffle, seed)
    return torch.utils.data.DataLoader(ds, batch_sampler=bs, num_workers=workers, collate_fn=_collate, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)

def val_mse(net, loader, dev, groups=False):
    """mean over the n-groups of the per-group MSE (train_np.fit's validation number); groups=True: also {n: mse}"""
    se, cnt = {}, {}
    net.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True); n = x.shape[-1]
            se[n] = se.get(n, 0.0) + float(torch.sum((net(x) - y) ** 2)); cnt[n] = cnt.get(n, 0) + y.numel()
    net.train()
    v = float(np.mean([se[n] / cnt[n] for n in se])) if se else float('nan')
    return (v, {int(n): se[n] / cnt[n] for n in sorted(se)}) if groups else v

# ---------------------------------------------------------------- training ---------------------------------------------------------
def fit(net, tl_loader, va_loader, dev, epochs, log=sys.stdout, ckpt=None, resume=False, max_hours=None, sig=None):
    """ckpt: a checkpoint written after every epoch (net, optimiser, best, patience counter, history, sampler state); resume=True
    continues from it. max_hours: stop before the next epoch would pass the wall budget (best weights kept; stopped_by_wall)."""
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-6)
    best = (np.inf, None); bad = 0; hist = []; t0 = time.time(); ep0 = 0; best_ep = -1; info = dict(stopped_by_wall=False, resumed_from=None)
    samp = tl_loader.batch_sampler
    if resume and ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        if sig is not None and st.get('sig') != sig: raise RuntimeError(f'{ckpt} belongs to another run (pack / selection / consts differ): {st.get("sig")} vs {sig}; start fresh (no --resume)')
        net.load_state_dict(st['net']); opt.load_state_dict(st['opt']); bad, hist, ep0, best_ep = st['bad'], st['hist'], st['epoch'] + 1, st['best_ep']
        best = (st['best_val'], [t.to(dev) for t in st['best_params']] if st['best_params'] is not None else None)
        samp.rng.bit_generator.state = st['sampler_rng']; info['resumed_from'] = st['epoch']
        print(f"  resumed from {ckpt} after epoch {st['epoch']} (best val {best[0]:.3e} at epoch {best_ep})", file=log, flush=True)
    tep = None
    for ep in range(ep0, epochs):
        if bad >= 50: break
        if max_hours and tep is not None and (time.time() - t0 + 1.2 * tep) > 3600.0 * max_hours:
            info['stopped_by_wall'] = True; print(f"  wall budget {max_hours} h: stopping before epoch {ep} (resume with --resume)", file=log, flush=True); break
        te = time.time(); tl = 0.0; cnt = 0
        for x, y in tl_loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            loss = torch.mean((net(x) - y) ** 2); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tl += float(loss.detach()) * x.shape[0]; cnt += x.shape[0]
        vl = val_mse(net, va_loader, dev); hist.append((tl / max(cnt, 1), vl))
        if vl < best[0] - 1e-12: best = (vl, [p.detach().clone() for p in net.parameters()]); bad = 0; best_ep = ep
        else: bad += 1                                   # patience 50: the loop breaks at the top of the next epoch (numpy: same epoch)
        if ep % 10 == 0: print(f"  epoch {ep:4d} train {tl / max(cnt, 1):.3e} val {vl:.3e} ({time.time() - t0:.0f}s)", file=log, flush=True)
        if ep == 80:
            for g in opt.param_groups: g['lr'] *= 0.3
        tep = time.time() - te
        if ckpt:
            tmp = ckpt + '.tmp'
            torch.save(dict(sig=sig, net=net.state_dict(), opt=opt.state_dict(), bad=bad, hist=hist, epoch=ep, best_ep=best_ep, best_val=best[0],
                            best_params=[t.detach().cpu() for t in best[1]] if best[1] is not None else None, sampler_rng=samp.rng.bit_generator.state), tmp)
            os.replace(tmp, ckpt)
    info['best_epoch'] = best_ep; info['early_stopped'] = bad >= 50
    if best[1] is None: raise RuntimeError(f'no finite validation loss in {len(hist)} epochs (last {hist[-1] if hist else None}): nothing to export')
    with torch.no_grad():
        for p, q in zip(net.parameters(), best[1]): p.copy_(q)
    fit.info = info
    return best[0], hist

def main(lane, name, arch=None, train_split='train', val_split='val', families=None, epochs=400, kmax=None, seed=0, batch=32, workers=2,
         dtype='float32', device='auto', max_per_setting=None, resume=False, max_hours=None):
    L = LANE_META[lane]; arch = arch or L['default_arch']; tdt = {'float32': torch.float32, 'float64': torch.float64}[dtype]; ndt = np.dtype(dtype)
    dev = torch.device('cuda' if (device == 'auto' and torch.cuda.is_available()) else ('cpu' if device == 'auto' else device))
    torch.manual_seed(seed)
    tr = Shards(lane, train_split, families, max_per_setting, kmax if lane == 'passnet' else None, seed)
    va = Shards(lane, val_split, families, None, kmax if lane == 'passnet' else None, seed)          # validation: never subsampled (the numpy reference has no cap)
    if len(tr) == 0 or len(va) == 0: raise SystemExit(f'{lane}: empty selection (train {len(tr)}, val {len(va)}): check the pack and --families')
    consts = (tr.C.mean(0), tr.C.std(0) + 1e-12); tr.consts = va.consts = consts      # FEATURES_v3 standardisation over the training selection
    cin = NVAR[lane] + NCST[lane]; np_net = build_arch(arch, cin, L['cout'], np.random.default_rng(seed))
    net = torch_net(np_net).to(dtype=tdt, device=dev)
    tl = _loader(tr, ndt, batch, True, seed, workers); vl_ = _loader(va, ndt, 256, False, seed, workers)
    print(f"{L['kind']} (torch, {dtype}, device {dev}): train {len(tr)} samples (n groups {sorted(set(tr.n_of.tolist()))}) val {len(va)}; "
          f"pack dtype train {tr.idx['dtype']} val {va.idx['dtype']}; MACs/pt {np_net.macs_per_point()}; consts mu {consts[0].tolist()} sd {consts[1].tolist()}", flush=True)
    ckpt = os.path.join(os.path.dirname(os.path.dirname(paths.model_path(name))), f'{name}.ckpt.pt')
    sig = dict(lane=lane, arch=arch, dtype=dtype, batch=batch, seed=seed, n_train=len(tr), n_val=len(va), train_index_date=tr.idx.get('date'), val_index_date=va.idx.get('date'),
               consts=[[float(v) for v in consts[0]], [float(v) for v in consts[1]]], families=families, max_per_setting=max_per_setting, kmax=kmax)
    best, hist = fit(net, tl, vl_, dev, epochs, ckpt=ckpt, resume=resume, max_hours=max_hours, sig=sig); rms = float(np.sqrt(best)); info = fit.info
    _, vgroups = val_mse(net, vl_, dev, groups=True)
    print(f"{L['kind']} ({arch}): val mse {best:.4e}, residual rms {rms:.4f}, best epoch {info['best_epoch']} of {len(hist)}"
          f"{' (stopped by the wall budget: resume)' if info['stopped_by_wall'] else ''}; val mse per n: " + ', '.join(f'{n}: {v:.3e}' for n, v in vgroups.items()), flush=True)
    # ---- export (float64, numpy Net.save format) and the numpy-vs-torch check on validation samples
    export_params(net, np_net); path = paths.model_path(name); d = os.path.dirname(path); os.makedirs(d, exist_ok=True)
    meta = dict(kind=L['kind'], arch=arch, cin=cin, cout=L['cout'], macs_per_point=np_net.macs_per_point(), consts=(consts[0].tolist(), consts[1].tolist()),
                features_version=L['features_version'], channels=L['channels'], target=L['target'], loss='mse',
                data=dict(train=train_split, val=val_split, families=families, max_per_setting=max_per_setting, pack_dtype=tr.idx['dtype'], pack_root=os.path.dirname(os.path.dirname(tr.d))),
                trainer='torch', commit=os.environ.get('HOI_GIT_HASH', ''), pack_commit=tr.idx.get('commit', ''), train_dtype=dtype, device=str(dev), batch=batch, seed=seed, epochs_run=len(hist), best_epoch=info['best_epoch'], early_stopped=info['early_stopped'], stopped_by_wall=info['stopped_by_wall'],
                resumed_from=info['resumed_from'], val_mse_per_n={str(k): v for k, v in vgroups.items()}, checkpoint=ckpt)
    if lane == 'passnet': meta['kmax'] = kmax
    np_net.save(path, meta=meta)
    chk_net, _ = load_net(path); t64 = torch_net(chk_net); errs = []
    for i in np.linspace(0, len(va) - 1, min(8, len(va))).astype(int):
        x, _ = va.sample(int(i), np.float64)
        with torch.no_grad(): yt = t64(torch.from_numpy(x[None]))[0].numpy()
        errs.append(float(np.max(np.abs(chk_net.forward(x[None])[0] - yt))))
    json.dump(dict(name=name, n_train=len(tr), n_val=len(va), val_residual_rms=rms, date=time.strftime('%Y-%m-%d %H:%M'),
                   export_check_max_abs_numpy_vs_torch64=max(errs), history=hist, **{k: v for k, v in meta.items() if k != 'consts'}),
              open(os.path.join(d, 'manifest.json'), 'w'), indent=1, default=float)
    print(f"export check: numpy forward of the saved weights vs torch float64, max |diff| = {max(errs):.2e} on {len(errs)} val samples")
    print('saved', path)
    return best

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k, dflt: a[a.index(k) + 1] if k in a else dflt
    lane, name = a[0], a[1]
    if lane not in LANE_META: raise SystemExit(f'lane {lane!r}: np or passnet')
    fam = opt('--families', None); km = opt('--kmax', None); mps = opt('--max-per-setting', None)
    main(lane, name, opt('--arch', None), opt('--train', 'train'), opt('--val', 'val'), fam.split(',') if fam else None, int(opt('--epochs', 400)),
         (int(km) if km else (8 if lane == 'passnet' else None)), int(opt('--seed', 0)), int(opt('--batch', 32)), int(opt('--workers', 2)),
         opt('--dtype', 'float32'), opt('--device', 'auto'), int(mps) if mps else None, '--resume' in a, float(opt('--max-hours', 0)) or None)
