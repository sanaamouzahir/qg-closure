"""ml3d/g7/tests/ref1d_torch.py -- the 1-D side of the g7-port tests, run with a python that has torch (the 1-D trainer's
framework).  It imports the 1-D HOI package from G7_HOI_ROOT (the HighOrderIntegration_18oct_v2/HighOrderIntegration
folder) and FIRST proves that the functions it calls are the training-commit code: the source text of ConvNet, fit,
build_n2 / _consts_n2 / _groups, and pass_channels (its one ledger-charge line removed: the only change after a6643741)
must occur verbatim in the files of commit a6643741 (extracted to G7_REF_DIR).  Then:
  net   IN.npz (x (B, 9, n), optional weights) -> OUT.npz: the 1-D ConvNet('dil2t', 9, 1) output, its state dict
  feat  IN.npz (one 1-D record) -> OUT.npz: pass_channels channels and s, the 1-D target, the 1-D _consts_n2 row
  fit   IN.npz (X, Y, W, Xv, Yv, Wv, weights, epochs, batch) -> OUT.npz: train.fit history and the final state dict
Usage: python -I ref1d_torch.py <cmd> IN.npz OUT.npz"""
import inspect
import os
import sys

import numpy as np

HOI = os.environ['G7_HOI_ROOT']
REF = os.environ['G7_REF_DIR']
sys.path.insert(0, HOI)
import torch  # noqa: E402
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import models as Mo, train as T, features as F  # noqa: E402,E501


def _proof():
    src = {f: open(os.path.join(REF, f), encoding='utf-8').read() for f in ('models.py', 'train.py', 'features.py')}
    checks = [('models.py', inspect.getsource(Mo.ConvNet)), ('train.py', inspect.getsource(T.fit)),
              ('train.py', inspect.getsource(T.build_n2)), ('train.py', inspect.getsource(T._consts_n2)),
              ('train.py', inspect.getsource(T._groups)), ('train.py', inspect.getsource(T._cast32))]
    pc = '\n'.join(ln for ln in inspect.getsource(F.pass_channels).split('\n')
                   if not ln.strip().startswith(('_V(', '# sd (abs', '# channels (1 axpy')))
    checks.append(('features.py', pc))
    for f, s in checks:
        assert s in src[f], 'the HOI head function differs from commit a6643741 %s:\n%s' % (f, s[:200])
    return len(checks)


def main(cmd, fin, fout):
    n_proof = _proof()
    z = dict(np.load(fin, allow_pickle=False))
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out = {'n_proof': np.int64(n_proof)}
    if cmd == 'net':
        net = Mo.build('N2', 'dil2t', int(z['x'].shape[1]), int(z.get('cout', np.int64(1))))
        if 'w0' in z:
            sd = net.state_dict()
            keys = [k for k in sd]
            net.load_state_dict({k: torch.as_tensor(z['w%d' % i]) for i, k in enumerate(keys)})
        if 'weights_pt' in z:
            net.load_state_dict(torch.load(str(z['weights_pt']), map_location='cpu'))
        net.eval()
        with torch.no_grad():
            y = net(torch.as_tensor(z['x'].astype(np.float32))).numpy()
        out['y'] = y
        for i, (k, v) in enumerate(net.state_dict().items()):
            out['w%d' % i] = v.numpy()
        out['macs'] = np.int64(net.macs_per_point())
    elif cmd == 'feat':
        dp = None if int(z['k']) == 0 else z['dup_prev']
        ch, s = F.pass_channels(z['dup'], dp, z['u'], z['un'], z['kappa'], z['vel'], float(z['h']), float(z['dx']),
                                None if 'mu' not in z else (z['mu'], z['sd']), rate=float(z['rate']))
        out['ch'], out['s'] = ch, np.float64(s)
        out['y'] = ((z['ustar'] - z['u'] - z['dup']) / s)[None, :]
        rec = dict(k=int(z['k']), rate=float(z['rate']), h=float(z['h']), dx=float(z['dx']), kappa=z['kappa'], vel=z['vel'])
        # _consts_n2 with a second copy so the std is defined; the mean is the record's own constant row
        mu, sd = T._consts_n2([rec, dict(rec)], None, None)
        out['craw'] = mu
        X, Y, Q, M = T.build_n2([dict(rec, dup=z['dup'], dup_prev=dp, u=z['u'], un=z['un'], ustar=z['ustar'],
                                      label='x', t_step=0.0)], {'x': None}, None, None)
        out['X32'], out['Y32'] = X[0], Y[0]
    elif cmd == 'fit':
        net = Mo.build('N2', 'dil2t', int(z['X'].shape[1]), 1)
        keys = list(net.state_dict())
        net.load_state_dict({k: torch.as_tensor(z['w%d' % i]) for i, k in enumerate(keys)})
        G = T._groups(list(z['X']), list(z['Y']), list(z['W']))
        Gv = T._groups(list(z['Xv']), list(z['Yv']), list(z['Wv']))
        best, ep, hist = T.fit(net, G, Gv, int(z['epochs']), batch=int(z['batch']), patience=int(z['patience']), seed=0,
                               log=open(os.devnull, 'w'), device='cpu')
        out['best'], out['ep'], out['hist'] = np.float64(best), np.int64(ep), np.array(hist, dtype=np.float64)
        for i, (k, v) in enumerate(net.state_dict().items()):
            out['w%d' % i] = v.numpy()
        if int(z.get('one_step', np.int64(0))):           # the state after ONE Adam step on the first batch, fresh net
            net2 = Mo.build('N2', 'dil2t', int(z['X'].shape[1]), 1)
            net2.load_state_dict({k: torch.as_tensor(z['w%d' % i]) for i, k in enumerate(keys)})
            opt = torch.optim.Adam(net2.parameters(), lr=2e-3, weight_decay=1e-6)
            A, B, W = G[next(iter(G))]
            perm = np.random.default_rng(0).permutation(len(A))
            idx = torch.as_tensor(perm[:int(z['batch'])])
            w = W[idx].view(-1, *([1] * (A.dim() - 1)))
            loss = (w * (net2(A[idx]) - B[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            out['loss1'] = np.float64(float(loss))
            for i, p in enumerate(net2.parameters()):
                out['g1_%d' % i] = p.grad.numpy().copy()
            opt.step()
            for i, (k, v) in enumerate(net2.state_dict().items()):
                out['s1_%d' % i] = v.numpy()
    elif cmd == 'init3d':                                # torch's own default init of the 3-D production net
        torch.manual_seed(int(z['seed']))
        c = 23
        for i, (co, dil) in enumerate([(2, 1), (2, 4), (5, 8)]):
            l = torch.nn.Conv3d(c, co, 3, padding=dil, dilation=dil, padding_mode='circular')
            out['W%d' % i], out['b%d' % i] = l.weight.detach().numpy(), l.bias.detach().numpy()
            c = co
    elif cmd == 'initsep':                               # the 'sep' production net: nn.Conv2d(c, co, 3) defaults per layer
        torch.manual_seed(int(z['seed']))
        c = 23
        for i, co in enumerate((2, 2, 5)):
            l = torch.nn.Conv2d(c, co, 3)
            out['W%d' % i], out['b%d' % i] = l.weight.detach().numpy(), l.bias.detach().numpy()
            c = co
    elif cmd == 'select':                                # the 1-D load_passes draw on fake runs (k column only)
        import json
        import tempfile
        from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import data as D
        assert inspect.getsource(D.load_passes) in open(os.path.join(REF, 'data.py'), encoding='utf-8').read()
        assert inspect.getsource(D._runs) in open(os.path.join(REF, 'data.py'), encoding='utf-8').read()
        tmp = tempfile.mkdtemp()
        D.paths.data_dir = lambda split, fam=None: os.path.join(tmp, split) if fam is None else os.path.join(tmp, split, fam)
        runs = json.loads(str(z['runs']))                # [[split, family, label, [k, ...]], ...]
        for sp, fam, lab, ks in runs:
            dd = os.path.join(tmp, sp, fam, lab)
            os.makedirs(dd)
            json.dump({'M': 64}, open(os.path.join(dd, 'meta.json'), 'w'))
            if ks is not None:
                n = len(ks)
                np.savez(os.path.join(dd, 'passes.npz'), k=np.array(ks), u=np.zeros((n, 1)), dup_prev=np.zeros((n, 1)),
                         row=np.arange(n))
        sel = []
        for csv in [str(s) for s in z['csvs']]:
            recs = D.load_passes(csv, None, None, int(z['per_run']), 6, 0)
            sel.append(json.dumps([[r['family'], r['label'], int(r['row'])] for r in recs]))
        out['sel'] = np.array(sel)
    else:
        raise SystemExit(cmd)
    np.savez(fout, **out)


if __name__ == '__main__':
    main(*sys.argv[1:4])
