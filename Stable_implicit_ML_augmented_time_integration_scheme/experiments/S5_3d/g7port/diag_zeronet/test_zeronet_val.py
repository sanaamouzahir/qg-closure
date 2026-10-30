"""test_zeronet_val.py -- laptop test of zeronet_val.py on a small fetched sample (ZERONET_TEST_ROOT = a dir holding
records/<set>/<split>/<case>/<rung>/ and models/n2_v3_3d_picard/; skipped without it).
(a) per-record mse_zero / mse_parent from the trainer's zero_net_loss / net_val_loss == independent numpy mean(y^2) and
    the trainer's other path (band_table's net.infer) on the same n2_record output;
(b) the aggregated val functional == train.val_loss / zero_net_loss on the whole val group built as train_n2 builds it
    (build_n2 + record_weight / W.mean + _groups);
(c) workers=2 (spawn) == workers=1."""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, SI)
sys.path.insert(0, HERE)
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
R = os.environ.get('ZERONET_TEST_ROOT')


def _run(out, workers):
    cmd = [sys.executable, '-B', os.path.join(HERE, 'zeronet_val.py'), '--root', os.path.join(R, 'records'), '--after',
           os.path.join(R, 'models', 'n2_v3_3d_picard'), '--out', out, '--train', 'train', '--val', 'val,val_loop',
           '--workers', str(workers)]
    subprocess.run(cmd, check=True, cwd=SI, stdout=subprocess.DEVNULL)
    with open(os.path.join(out, 'zeronet_val.json')) as fh:
        return json.load(fh)


def main():
    if not R:
        print('SKIP: ZERONET_TEST_ROOT not set')
        return 0
    from ml3d.g7 import data as D
    from ml3d.g7 import models as Mo
    from ml3d.g7 import train as T
    import zeronet_val as Z
    root, after = os.path.join(R, 'records'), os.path.join(R, 'models', 'n2_v3_3d_picard')
    D.set_variant('picard')
    Z._init(after, 'picard', True)
    consts = Z._W['consts']
    # (a)
    n = 0
    for r in D.iter_passes('val,val_loop', root, None, 18, 6, 0):
        o = T.n2_record(r, consts, 6, 'picard')
        if o[0] != 'keep':
            continue
        _, x, y, q, _n = o
        G1 = T._groups([x], [y], [1.0])
        z, p = T.zero_net_loss(G1), T.net_val_loss(Z._net(x.shape[0], y.shape[0]), G1)
        z_ref = float(np.mean(y.astype(np.float64) ** 2))
        p_ref = float(np.mean((Z._net(x.shape[0], y.shape[0]).infer(x) - y) ** 2))
        assert abs(z - z_ref) <= 1e-12 * z_ref, (z, z_ref)
        assert abs(p - p_ref) <= 1e-4 * p_ref, (p, p_ref)
        n += 1
    assert n > 0
    print('(a) ok on %d records' % n)
    # (b) the trainer's own whole-set build
    X, Y, Q, M = T.build_n2(D.iter_passes('train', root, None, 18, 6, 0), consts, 6, {}, 'picard')
    Xv, Yv, Qv, Mv = T.build_n2(D.iter_passes('val,val_loop', root, None, 18, 6, 0), consts, 6, {}, 'picard')
    W = T.record_weight(Q)
    Wv = T.record_weight(Qv) / W.mean()
    Gv = T._groups(Xv, Yv, Wv)
    net = Mo.build('N2', 'dil2t', Xv[0].shape[0], Yv[0].shape[0], d=3, seed=0)
    net.set_params(Z._W['params'])
    zv, pv = T.zero_net_loss(Gv), T.net_val_loss(net, Gv)
    out1 = os.path.join(R, 'out_w1')
    J = _run(out1, 1)
    a = J['tables']['val_all(val,val_loop)']['all']
    assert abs(a['loss_zero'] - zv) <= 1e-6 * zv, (a['loss_zero'], zv)
    assert abs(a['loss_parent'] - pv) <= 1e-5 * pv, (a['loss_parent'], pv)
    assert a['n'] == len(Xv)
    print('(b) ok: zero %.6e == trainer %.6e; parent %.6e == trainer %.6e; n %d' % (a['loss_zero'], zv, a['loss_parent'],
                                                                                  pv, a['n']))
    # (c)
    J2 = _run(os.path.join(R, 'out_w2'), 2)
    a2 = J2['tables']['val_all(val,val_loop)']['all']
    assert a2 == a, (a2, a)
    print('(c) ok: workers 2 == workers 1')
    print('ALL PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
