"""ml3d/g7/tests/ref1d_n3.py -- the 1-D side of the NN3 tests (test_nn13.py), run with a python that has torch (the 1-D
trainer's framework).  It imports the 1-D HOI package from G7_HOI_ROOT (HighOrderIntegration_18oct_v2/HighOrderIntegration)
and calls the 1-D v3 N3 code: features.est_features, models.MLP / build('N3'), train.fit (train_n3's call: batch 64).
  init  OUT.npz                       torch.manual_seed(0); models.build('N3', cin=9) -> W0, b0, W1, b1, W2, b2 (torch layout)
  feat  IN.npz (alpha, h, kappa, dx)  -> OUT.npz: f (9,), eb, es
  mlp   IN.npz (W*, b*, Z (n, 9))     -> OUT.npz: y (n, 1)
  fit   IN.npz (W*, b*, X, Y, Xv, Yv, epochs, batch) -> OUT.npz: hist (E, 3), W*, b* after the fit (best state)
Usage: python -I ref1d_n3.py <cmd> IN.npz|- OUT.npz"""
import io
import os
import sys

import numpy as np

HOI = os.environ['G7_HOI_ROOT']
sys.path.insert(0, HOI)
import torch  # noqa: E402
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import models as Mo, train as T, features as F  # noqa: E402,E501


def _load(net, z):
    sd = {}
    for i in range(3):
        sd['layers.%d.weight' % i] = torch.as_tensor(z['W%d' % i])
        sd['layers.%d.bias' % i] = torch.as_tensor(z['b%d' % i])
    net.load_state_dict(sd)


def _dump(net):
    out = {}
    for i, l in enumerate(net.layers):
        out['W%d' % i] = l.weight.detach().numpy().astype(np.float32)
        out['b%d' % i] = l.bias.detach().numpy().astype(np.float32)
    return out


def main(cmd, fin, fout):
    torch.set_num_threads(1)
    if cmd == 'init':
        T._seed(0)
        net = Mo.build('N3', cin=9)
        np.savez(fout, **_dump(net))
        return 0
    z = dict(np.load(fin, allow_pickle=False))
    if cmd == 'feat':
        f, eb, es = F.est_features(z['alpha'], float(z['h']), z['kappa'], float(z['dx']), ewom=0.3)
        np.savez(fout, f=np.asarray(f, np.float64), eb=np.float64(eb), es=np.float64(es))
        return 0
    net = Mo.build('N3', cin=9)
    _load(net, z)
    if cmd == 'mlp':
        with torch.no_grad():
            y = net(torch.as_tensor(z['Z'].astype(np.float32))).numpy()
        np.savez(fout, y=y)
        return 0
    if cmd == 'fit':
        G = {0: (torch.as_tensor(z['X']), torch.as_tensor(z['Y']), torch.as_tensor(np.ones(len(z['X']), np.float32)))}
        Gv = {0: (torch.as_tensor(z['Xv']), torch.as_tensor(z['Yv']), torch.as_tensor(np.ones(len(z['Xv']), np.float32)))}
        best, ep, hist = T.fit(net, G, Gv, int(z['epochs']), batch=int(z['batch']), seed=0, log=io.StringIO(), device='cpu')
        np.savez(fout, hist=np.array(hist, dtype=np.float64), best=np.float64(best), ep=np.int64(ep), **_dump(net))
        return 0
    raise SystemExit(cmd)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
