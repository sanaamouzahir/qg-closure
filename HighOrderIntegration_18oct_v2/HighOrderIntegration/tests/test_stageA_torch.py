"""tests/test_stageA_torch.py — the torch Stage A trainers against the numpy reference, on tiny RANDOM tensors only (no records,
no scheme, no simulation): forward equality, gradient equality of the MSE loss, export round trip into models.load_net, and the
streamed shard reader / same-n batch sampler on a synthetic pack in a temporary folder.
  python -m pytest -q tests/test_stageA_torch.py      (or: python tests/test_stageA_torch.py)"""
import os, sys, json, tempfile, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from HighOrderIntegration.ml.models import build_arch, load_net
from HighOrderIntegration.ml.training import stageA_torch as ST

def _x(B, cin, n, seed=1): return np.random.default_rng(seed).standard_normal((B, cin, n))

def test_forward_equal():
    for arch, cin, cout in (('small', 8, 2), ('dil4', 8, 1)):
        for n in (37, 64):
            npn = build_arch(arch, cin, cout, np.random.default_rng(0)); tn = ST.torch_net(npn); x = _x(3, cin, n)
            with torch.no_grad(): yt = tn(torch.from_numpy(x)).numpy()
            assert np.max(np.abs(npn.forward(x) - yt)) < 1e-12, (arch, n)

def test_grad_equal():
    for arch, cout in (('small', 2), ('dil4', 1)):
        npn = build_arch(arch, 8, cout, np.random.default_rng(0)); tn = ST.torch_net(npn); x = _x(4, 8, 40); y = _x(4, cout, 40, seed=2)
        diff = npn.forward(x) - y; npn.backward(2 * diff / diff.size); gn = npn.grads()
        loss = torch.mean((tn(torch.from_numpy(x)) - torch.from_numpy(y)) ** 2); loss.backward()
        gt = [g for m in tn for g in (m.weight.grad.numpy(), m.bias.grad.numpy())]
        assert len(gn) == len(gt) and all(np.max(np.abs(a - b)) < 1e-12 for a, b in zip(gn, gt)), arch

def test_export_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        npn = build_arch('dil4', 8, 1, np.random.default_rng(0)); tn = ST.torch_net(npn).float()
        with torch.no_grad():
            for p in tn.parameters(): p.add_(0.1 * torch.randn_like(p))
        ST.export_params(tn, npn); path = os.path.join(d, 'weights.pkl'); npn.save(path, meta=dict(arch='dil4', cin=8, cout=1, macs_per_point=npn.macs_per_point()))
        net2, meta = load_net(path); x = _x(2, 8, 50)
        assert all(l.W.dtype == np.float64 for l in net2.layers)
        with torch.no_grad(): yt = ST.torch_net(net2)(torch.from_numpy(x)).numpy()
        assert np.max(np.abs(net2.forward(x) - yt)) < 1e-12
        with torch.no_grad(): y32 = tn(torch.from_numpy(x).float()).double().numpy()
        assert np.max(np.abs(net2.forward(x) - y32)) < 1e-4          # float32 training copy vs its float64 export

def _fake_pack(root, lane, split, n_list=(16, 24), per=10, seed=0):
    rng = np.random.default_rng(seed); d = os.path.join(root, lane, split); os.makedirs(d, exist_ok=True)
    nv, nc = ST.NVAR[lane], ST.NCST[lane]; cout = ST.LANE_META[lane]['cout']; parts = []; runs = []
    for pi, n in enumerate(n_list):
        stem = f't000_n{n}_p000'
        np.save(os.path.join(d, stem + '_X.npy'), rng.standard_normal((per, nv, n)).astype(np.float32))
        np.save(os.path.join(d, stem + '_Y.npy'), rng.standard_normal((per, cout, n)).astype(np.float32))
        np.save(os.path.join(d, stem + '_C.npy'), rng.standard_normal((per, nc)))
        np.save(os.path.join(d, stem + '_K.npy'), (np.arange(per) % 12).astype(np.int32))
        np.save(os.path.join(d, stem + '_R.npy'), np.zeros(per, np.int32))
        runs.append(dict(family=('F3' if pi == 0 else 'F1'), label=f'F_x__N{n}_Nt8_t1', M=n, Nt=8, n=n, count=per))
        parts.append(dict(stem=stem, n=n, count=per, run_offset=pi))
    json.dump(dict(lane=lane, split=split, ntasks=1, missing_tasks=[], dtype='float32', kmax=(8 if lane == 'passnet' else None), nvar=nv, ncst=nc,
                   nsamples=per * len(n_list), runs=runs, parts=parts), open(os.path.join(d, 'index.json'), 'w'))

def test_shards_and_sampler():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:     # Windows: open memory maps block the clean-up
        os.environ['HOI_STAGEA_PACK'] = root
        try:
            for lane in ('np', 'passnet'):
                _fake_pack(root, lane, 'train'); _fake_pack(root, lane, 'val', seed=1)
                sh = ST.Shards(lane, 'train', kmax=(8 if lane == 'passnet' else None))
                assert len(sh) == (18 if lane == 'passnet' else 20)            # passnet: k = 9 dropped by kmax 8 (one per part)
                sh.consts = (sh.C.mean(0), sh.C.std(0) + 1e-12); x, y = sh.sample(0, np.float32)
                assert x.shape[0] == ST.NVAR[lane] + ST.NCST[lane] and np.allclose(x[ST.NVAR[lane]:].std(1), 0)
                assert len(ST.Shards(lane, 'train', families=['F3'], kmax=8 if lane == 'passnet' else None)) == (9 if lane == 'passnet' else 10)
                bs = ST.SameNBatches(sh.n_of, 4, True, 0); seen = []
                for b in bs: assert len(set(sh.n_of[b].tolist())) == 1; seen += b
                assert sorted(seen) == list(range(len(sh)))
                net = ST.torch_net(build_arch(ST.LANE_META[lane]['default_arch'], ST.NVAR[lane] + ST.NCST[lane], ST.LANE_META[lane]['cout'], np.random.default_rng(0))).float()
                va = ST.Shards(lane, 'val', kmax=(8 if lane == 'passnet' else None)); va.consts = sh.consts
                vl, hist = ST.fit(net, ST._loader(sh, np.float32, 4, True, 0, 0), ST._loader(va, np.float32, 8, False, 0, 0), torch.device('cpu'), 2, log=open(os.devnull, 'w'))
                assert np.isfinite(vl) and len(hist) == 2
                for b in ST.SameNBatches(sh.n_of, 4, True, 3):          # batch gather == per-sample assembly
                    X, Y = sh.batch(b, np.float32); ref = [sh.sample(i, np.float32) for i in b]
                    assert np.array_equal(X, np.stack([r[0] for r in ref])) and np.array_equal(Y, np.stack([r[1] for r in ref]))
                ck = os.path.join(root, f'{lane}.ckpt.pt')               # checkpoint + resume continue the same run
                mk = lambda: ST.torch_net(build_arch(ST.LANE_META[lane]['default_arch'], ST.NVAR[lane] + ST.NCST[lane], ST.LANE_META[lane]['cout'], np.random.default_rng(0))).float()
                L = lambda: (ST._loader(sh, np.float32, 4, True, 0, 0), ST._loader(va, np.float32, 8, False, 0, 0))
                net2 = mk(); ST.fit(net2, *L(), torch.device('cpu'), 2, log=open(os.devnull, 'w'), ckpt=ck)
                net2 = mk(); _, h3 = ST.fit(net2, *L(), torch.device('cpu'), 3, log=open(os.devnull, 'w'), ckpt=ck, resume=True)
                assert len(h3) == 3 and ST.fit.info['resumed_from'] == 1
                net3 = mk(); _, h3b = ST.fit(net3, *L(), torch.device('cpu'), 3, log=open(os.devnull, 'w'))
                assert np.allclose(np.array(h3), np.array(h3b), rtol=1e-5, atol=1e-7), (h3, h3b)      # resumed == uninterrupted
        finally: os.environ.pop('HOI_STAGEA_PACK', None)

def _fake_runs(data_root, nrec=5, seed=0):
    """two fabricated run folders (F1 and F6, M = 64) with RANDOM positive states: records.npz (incl. Jf1) + meta.json and
    passes.npz + passes_meta.json, the field names the generators write. Only eq.L / eq.f / eq.a_face are evaluated (no time stepping)."""
    from HighOrderIntegration.ml.training import splits
    rng = np.random.default_rng(seed); out = []
    S = splits.settings('train'); picks = []
    for fam in ('F1', 'F6'):
        picks.append(next((f, kw) for f, kw, l in S if f == fam and int(kw.get('M', 0)) == 64))
    for fam, kw in picks:
        eq = splits.make_equation(fam, kw); n = eq.n; lab = f'{fam}_fake__N64_Nt8_t1'; d = os.path.join(data_root, 'train', fam, lab); os.makedirs(d, exist_ok=True)
        U = lambda: 1.0 + 0.1 * rng.random((nrec, n))
        rec = dict(h=np.full(nrec, 0.01), t=0.01 * np.arange(nrec), un=U(), um=U(), uq=U(), fn=U(), fm=U(), fq=U(), u1=U(), upp=U(), Jf1=U(), kappa=U(), dx=np.full(nrec, float(eq.dx)))
        np.savez_compressed(os.path.join(d, 'records.npz'), **rec)
        json.dump(dict(label=lab, family=fam, kwargs=kw, M=64, n=n, Nt=8, record_fields=dict(kind=fam, N=8, label=lab)), open(os.path.join(d, 'meta.json'), 'w'))
        npas = 12; k = np.arange(npas) % 6
        pas = dict(t=np.zeros(npas), k=k, u=1 + 0.1 * rng.random((npas, n)), dup=rng.standard_normal((npas, n)), dup_prev=rng.standard_normal((npas, n)), rate=np.full(npas, 0.5),
                   h=np.full(npas, 0.01), t_step=np.zeros(npas), ustar=1 + 0.1 * rng.random((npas, n)), un=1 + 0.1 * rng.random((npas, n)), kappa=1 + rng.random((npas, n)),
                   dx=np.full(npas, float(eq.dx)), npass=np.full(npas, 6), has_prev=(k > 0))
        np.savez_compressed(os.path.join(d, 'passes.npz'), **pas)
        json.dump(dict(label=lab, family=fam, kwargs=kw, M=64, n=n, Nt=8), open(os.path.join(d, 'passes_meta.json'), 'w'))
        out.append((fam, lab, d, eq))
    return out

def test_pack_matches_numpy_build():
    """pack (float64) + Shards reassembly == the numpy trainers' build(..., consts) channels and targets, exactly; float32 pack within 1e-6"""
    from HighOrderIntegration import paths
    from HighOrderIntegration.io.records import read_records
    from HighOrderIntegration.ml.training import stageA_pack as P, train_np, train_passnet, passdata
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        old = paths.DATA; paths.DATA = os.path.join(root, 'data_qexact'); os.environ['HOI_STAGEA_PACK'] = os.path.join(root, 'packed')
        try:
            runs = _fake_runs(paths.DATA)
            for dt, tol in (('float64', 0.0), ('float32', 1e-6)):
                for lane in ('np', 'passnet'):
                    for t in range(2): P.pack(lane, 'train', t, 2, dtype=dt, kmax=4, force=True)
                    assert P.finalize(lane, 'train', check_complete=False) in (0, 4)
                    sh = ST.Shards(lane, 'train', kmax=(4 if lane == 'passnet' else None))
                    if lane == 'np':
                        groups = [(eq, read_records(d)[0]) for fam, lab, d, eq in runs]
                        _, _, Craw = train_np.build(groups); consts = (Craw.mean(0), Craw.std(0) + 1e-12); X, Y, _ = train_np.build(groups, consts)
                    else:
                        recs = sum((passdata.load_dir(d, fam, lab) for fam, lab, d, eq in runs), []); eqs = {lab: eq for fam, lab, d, eq in runs}
                        _, _, Craw = train_passnet.build(recs, eqs, None, 4); consts = (Craw.mean(0), Craw.std(0) + 1e-12); X, Y, _ = train_passnet.build(recs, eqs, consts, 4)
                    sh.consts = (sh.C.mean(0), sh.C.std(0) + 1e-12)
                    assert len(sh) == len(X)
                    assert np.allclose(sh.consts[0], consts[0], rtol=0, atol=1e-12) and np.allclose(sh.consts[1], consts[1], rtol=1e-12, atol=0)
                    got = [sh.sample(i, np.float64) for i in range(len(sh))]
                    # the pack order is run folder round-robin over tasks: match samples by content of the first channel
                    key = lambda a: a[0, :4].round(9).tobytes()
                    ref = {key(x): (x, y) for x, y in zip(X, Y)}
                    for x, y in got:
                        xr, yr = min(ref.values(), key=lambda v: np.abs(v[0][0] - x[0]).max())
                        sc = max(1.0, np.abs(xr).max())
                        assert np.abs(x - xr).max() <= tol * sc * 10 + 1e-12, (lane, dt, np.abs(x - xr).max())
                        assert np.abs(y - yr).max() <= tol * max(1.0, np.abs(yr).max()) * 10 + 1e-12, (lane, dt)
                    for k in list(sh.mm): del sh.mm[k]
            # done markers: up to date -> skipped; a regenerated run (new mtime) or another dtype -> repacked (review #2 HIGH-1)
            mk = os.path.join(P.lane_dir('np', 'train'), 'done_t000.json'); fp0 = json.load(open(mk))['fingerprint']
            P.pack('np', 'train', 0, 2, dtype='float32', kmax=4); assert json.load(open(mk))['fingerprint'] == fp0
            rp = os.path.join(runs[0][2], 'records.npz'); st = os.stat(rp); os.utime(rp, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
            P.pack('np', 'train', 0, 2, dtype='float32', kmax=4); assert json.load(open(mk))['fingerprint'] != fp0
            P.pack('np', 'train', 0, 2, dtype='float64', kmax=4); assert json.load(open(mk))['dtype'] == 'float64'
            # a float32 overflow is dropped AND counted per cell, and flagged (> 0.1 %) in precision.csv (coordinator 20 Oct)
            for fam, lab, d, eq in runs:
                with np.load(os.path.join(d, 'records.npz')) as zz: z = {k: zz[k] for k in zz.files}
                z['Jf1'][0] *= 1e300; np.savez_compressed(os.path.join(d, 'records.npz'), **z)
            for t in range(2): P.pack('np', 'train', t, 2, dtype='float32', kmax=4)
            assert P.finalize('np', 'train', check_complete=False) == 4
            idx = json.load(open(os.path.join(P.lane_dir('np', 'train'), 'index.json')))
            assert idx['dropped_overflow'] == 2 and idx['nsamples'] == 8 and idx['drop_flagged'] == 2, (idx['dropped_overflow'], idx['nsamples'], idx['drop_flagged'])
            rows = open(os.path.join(P.lane_dir('np', 'train'), 'precision.csv')).read().splitlines()
            assert 'dropped_overflow' in rows[0] and all('DROP_FLAG' in r for r in rows[1:])
        finally:
            paths.DATA = old; os.environ.pop('HOI_STAGEA_PACK', None)

if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'): f(); print('ok', k)
