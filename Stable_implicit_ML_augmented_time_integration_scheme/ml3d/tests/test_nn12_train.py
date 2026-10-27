"""ml3d/nn12_train.py on synthetic N = 16 records built with the ml3d/nn12.py feature functions (laptop, CPU, jax):
learnable target -> train loss falls, manifest + consts, stop/resume == uninterrupted (bit-identical params), SKIP on a
finished model, non-finite record dropped, the newton arm skips records without y_newton, a-priori JSON, memory guard.

  V:/vj/Scripts/python.exe -B -m pytest -q ml3d/tests/test_nn12_train.py"""
import json
import os
import pickle
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _t3d  # noqa: E402
from ml3d import nn12  # noqa: E402

N = 16
STEPS = 20
EV = 5
LR = 1e-2


def smooth(rng, shape, kmax=3):
    """random periodic smooth field(s): a few low Fourier modes"""
    n = shape[-1]
    k = np.fft.fftfreq(n) * n
    KX, KY, KZ = np.meshgrid(k, k, k, indexing='ij')
    mask = (np.abs(KX) <= kmax) & (np.abs(KY) <= kmax) & (np.abs(KZ) <= kmax)
    F = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * mask
    a = np.real(np.fft.ifftn(F, axes=(-3, -2, -1)))
    return a / (np.std(a) + 1e-30)


def state(rng, amp=0.05):
    u = np.empty((5, N, N, N))
    u[0] = 1.0 + 0.1 * smooth(rng, (N, N, N))
    u[1:4] = 0.1 * smooth(rng, (3, N, N, N))
    v = u[1:4] / u[0]
    u[4] = 1.0 / 0.4 + 0.5 * u[0] * np.sum(v * v, axis=0)
    return u


def write_nn1(root, split, case, dt, i, rng, nan=False):
    un = state(rng)
    um = un + 0.01 * smooth(rng, (5, N, N, N))
    uq = um + 0.01 * smooth(rng, (5, N, N, N))
    uR = un + 0.01 * smooth(rng, (5, N, N, N))
    uQ = uR + 0.002 * smooth(rng, (5, N, N, N))
    fn, fm, fq = (smooth(rng, (5, N, N, N)) for _ in range(3))
    kappa = 0.01 * (1.5 + 0.5 * np.tanh(smooth(rng, (N, N, N))))
    speed = 1.2 + 0.1 * np.tanh(smooth(rng, (N, N, N)))
    dx = (2 * np.pi / N,) * 3
    w = np.array([1.0, 0.5, 0.5, 0.5, 0.2]).reshape(5, 1, 1, 1)
    x, craw, s = nn12.nn1_raw(uR, uQ, uq, um, un, fq, fm, fn, 1e-2 * (1 + 0.1 * i), kappa, speed, dx, w, 1.0, np)
    y = 0.5 * x[0:5] + 0.1                      # learnable: a fixed affine function of the (uR - un)/s channels
    x = x.astype(np.float32)
    if nan:
        x[3, 1, 2, 3] = np.nan
    d = os.path.join(root, 'nn1', split, case, dt)
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, 's_%04d.npz' % i), x=x, craw=craw, s=s, y=y, w=w,
             meta=json.dumps(dict(case=case, split=split, dt=1e-2, h=1e-2, cfl=0.5)))


def write_nn2(root, split, case, dt, i, rng, newton=True):
    u = state(rng)
    un = u - 0.01 * smooth(rng, (5, N, N, N))
    d_ = 1e-3 * smooth(rng, (5, N, N, N))
    dprev = 2e-3 * smooth(rng, (5, N, N, N)) if i % 2 else None
    kappa = 0.01 * (1.5 + 0.5 * np.tanh(smooth(rng, (N, N, N))))
    dx = (2 * np.pi / N,) * 3
    q_unc = 0.3 + 0.1 * (i % 6)          # val/test inside the train range of the q constant
    x, craw, s = nn12.nn2_raw(d_, dprev, u, un, kappa, 1.4, 1e-2, dx, q_unc, np)
    w = np.array([1.0, 0.5, 0.5, 0.5, 0.2]).reshape(5, 1, 1, 1)
    yex = 0.3 * x[0:5]
    cstar = s[:, None, None, None] * yex
    e = cstar / 0.4 + 1e-4 * smooth(rng, (5, N, N, N))
    ws, g, Ee, Ec = nn12.shell_weights(e, cstar, w)
    den_ex = float(np.sum(ws * nn12.shell_energy(cstar, w, np)))
    rec = dict(x=x.astype(np.float32), craw=craw, s=s, q=min(1.0, q_unc), y_exact=yex.astype(np.float32), ws=ws,
               den_exact=den_ex, w=w, meta=json.dumps(dict(case=case, split=split, dt=1e-2, kind='pass', q_unc=q_unc)))
    if newton:
        yn = (yex + 0.01 * smooth(rng, (5, N, N, N))).astype(np.float32)
        rec.update(y_newton=yn,
                   den_newton=float(np.sum(ws * nn12.shell_energy(s[:, None, None, None] * yn.astype(np.float64), w, np))))
    else:
        rec['den_newton'] = np.nan
    d = os.path.join(root, 'nn2', split, case, dt)
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, 'r_%04d.npz' % i), **rec)


_ROOT = {}


def data_root():
    if 'r' in _ROOT:
        return _ROOT['r']
    r = tempfile.mkdtemp(prefix='nn12t_')
    rng = np.random.default_rng(7)
    for i in range(6):
        write_nn1(r, 'train', 'kh' if i < 3 else 'slab', 'dt1e-2', i, rng)
        write_nn2(r, 'train', 'kh' if i < 3 else 'slab', 'dt1e-2', i, rng, newton=(i != 2))
    write_nn1(r, 'train', 'kh', 'dt1e-2', 99, rng, nan=True)      # dropped (non-finite)
    for i in range(2):
        write_nn1(r, 'val', 'tgv', 'dt1e-2', 10 + i, rng)
        write_nn2(r, 'val', 'tgv', 'dt1e-2', 10 + i, rng)
    write_nn1(r, 'test', 'heat', 'dt2e-2', 20, rng)
    write_nn2(r, 'test', 'heat', 'dt2e-2', 20, rng, newton=False)
    _ROOT['r'] = r
    return r


def _T():
    _t3d.need_jax()
    from ml3d import nn12_train as T
    return T


def _quiet(*a):
    pass


def _weights(d):
    with open(os.path.join(d, 'weights.pkl'), 'rb') as fh:
        return pickle.load(fh)['params']


def _same(a, b):
    import jax
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def _train_loss(T, kind, params_net, target=None):
    """mean per-record train loss of a net (the trainer's own loss function)"""
    import jax
    root = data_root()
    ds = T.load_set(T.list_records(root, kind, ['train']), kind, target, None, 1.0, _quiet)
    T._apply_consts(ds, params_net.meta['consts'] if 'consts' in params_net.meta else T.fit_consts(ds['craw']))
    f = jax.jit(T._per_record_fn(kind, params_net))
    v = []
    for g in ds['groups']:
        v.append(np.asarray(f(params_net.params, *(g[k] for k in ('X', 'C', 'Y', 'SW', 'DEN', 'QW', 'WS')))))
    return float(np.mean(np.concatenate(v)))


def _run_kind(kind, target=None):
    T = _T()
    from ml3d import models3d
    root = data_root()
    base = tempfile.mkdtemp(prefix='nn12m_')
    kw = dict(steps=STEPS, lr=LR if kind == 'nn1' else 2e-3, eval_every=EV, log=_quiet)
    if kind == 'nn2':
        kw.update(target=target, patience=1500)
    fn = T.train_nn1 if kind == 'nn1' else T.train_nn2
    A = os.path.join(base, 'A')
    r = fn(root, A, **kw)
    assert r['status'] == 'done'
    m = models3d.load_manifest(A)
    assert m['complete'] is True and len(m['consts']) == 2 and len(m['consts'][0]) == (4 if kind == 'nn1' else 5)
    assert m['version'] == nn12.VERSION['NN1' if kind == 'nn1' else 'NN2']
    assert all(np.isfinite(h[2]) for h in m['history'])
    assert 'plateau' in m and 'extended' in m and m['steps_run'] >= STEPS
    # train loss falls on the learnable target (same loss function, train split, init vs final)
    net0 = T.init_net(kind, 0)
    net0.meta['consts'] = m['consts']
    l0 = _train_loss(T, kind, net0, target)
    l1 = _train_loss(T, kind, models3d.load_net(A), target)
    assert np.isfinite(l0) and np.isfinite(l1) and l1 < l0, (l0, l1)
    tr = [h[1] for h in m['history'] if h[1] is not None]
    assert tr[-1] < tr[0], tr                       # the logged train loss falls along the run
    assert m['stopped_by_time_limit'] is False
    if kind == 'nn1':
        assert abs(l0) < 0.1, l0                    # near-baseline start: rho ~ 1 (log rho^2 ~ 0)
        assert m['dropped_nonfinite'] == 1
    # re-run is a SKIP
    assert fn(root, A, **kw)['status'] == 'skip'
    # forced stop at step 7, then resume -> bit-identical to A
    B = os.path.join(base, 'B')
    r1 = fn(root, B, stop_at_step=7, **kw)
    assert r1['status'] == 'killed'                 # simulated hard kill: state kept, no final manifest
    assert not os.path.exists(os.path.join(B, 'manifest.json'))
    assert os.path.exists(os.path.join(B, 'state', 'train_state.pkl'))
    r2 = fn(root, B, **kw)
    assert r2['status'] == 'done'
    mb = models3d.load_manifest(B)
    assert _same(_weights(A), _weights(B)), 'resume is not bit-identical'
    assert [h[2] for h in m['history']] == [h[2] for h in mb['history']]
    assert not os.path.exists(os.path.join(B, 'state', 'train_state.pkl'))
    return T, base, A, m, (l0, l1)


def test_nn1_train_resume_apriori():
    T, base, A, m, ls = _run_kind('nn1')
    out = os.path.join(base, 'ap1.json')
    T.apriori(data_root(), A, 'nn1', 'val,test', out, log=_quiet)
    J = json.load(open(out))
    assert J['cells'] and J['records']
    assert {c['split'] for c in J['cells']} == {'val', 'test'}
    assert all(c['rho_median'] is not None and c['n'] >= 1 for c in J['cells'])
    shutil.rmtree(base, ignore_errors=True)


def test_nn2_exact_and_newton():
    T, base, A, m, ls = _run_kind('nn2', 'exact')
    assert m['data']['skipped_no_newton'] == 0
    assert m['data']['den_check']['train']['n_rel_gt_1em3'] == 0
    from ml3d import models3d
    Bn = os.path.join(base, 'newton')
    r = T.train_nn2(data_root(), Bn, target='newton', steps=STEPS, lr=LR, eval_every=EV, log=_quiet)
    mn = models3d.load_manifest(Bn)
    assert mn['data']['skipped_no_newton'] == 1 and mn['data']['n_train'] == 5 and mn['target'] == 'newton'
    # warm start (in-loop round): from the exact net, keeps its consts
    W = os.path.join(base, 'warm')
    T.train_nn2(data_root(), W, target='exact', train_splits='train', steps=5, lr=LR, eval_every=5, init=A, log=_quiet)
    mw = models3d.load_manifest(W)
    assert mw['consts'] == m['consts'] and mw['init'] == os.path.abspath(A)
    out = os.path.join(base, 'ap2.json')
    T.apriori(data_root(), ','.join([A, Bn]), 'nn2', 'val,test', out, log=_quiet)
    J = json.load(open(out))
    assert {c['model'] for c in J['cells']} == {'A', 'newton'}
    for c in J['cells']:
        for k in ('eps_median', 'eps_amp_median', 'top_shell_median', 'q_D_median', 'eps_p90'):
            assert c[k] is not None and np.isfinite(c[k]), (k, c)
    shutil.rmtree(base, ignore_errors=True)


def test_time_limit_finalises_and_cli():
    """the job's exact CLI flag sets in subprocesses; time limit -> complete manifest (stopped_by_time_limit true, plateau
    false), exit 0; re-run SKIP; nn2 warm start with --train-splits train,inloop --init; apriori on two nets"""
    import subprocess
    T = _T()
    from ml3d import models3d
    base = tempfile.mkdtemp(prefix='nn12c_')
    py, script, root = sys.executable, os.path.join(_t3d.SI, 'ml3d', 'nn12_train.py'), data_root()
    env = dict(os.environ, JAX_PLATFORMS='cpu')

    def run(*a):
        r = subprocess.run([py, '-B', script] + list(a), capture_output=True, text=True, env=env, timeout=600)
        assert r.returncode == 0, (a, r.stdout[-2000:], r.stderr[-2000:])
        return r
    d1 = os.path.join(base, 'nn1')
    run('nn1', '--root', root, '--out', d1, '--steps', '100000', '--time-limit-s', '1')
    m = models3d.load_manifest(d1)
    assert m['complete'] is True and m['stopped_by_time_limit'] is True and m['plateau'] is False, m
    assert m['steps_run'] < 100000 and not os.path.exists(os.path.join(d1, 'state', 'train_state.pkl'))
    assert 'SKIP' in run('nn1', '--root', root, '--out', d1, '--steps', '100000', '--time-limit-s', '1').stdout
    d2 = os.path.join(base, 'nn2')
    run('nn2', '--root', root, '--out', d2, '--target', 'exact', '--steps', '3', '--time-limit-s', '600')
    assert models3d.load_manifest(d2)['stopped_by_time_limit'] is False
    d3 = os.path.join(base, 'nn2w')
    run('nn2', '--root', root, '--out', d3, '--target', 'exact', '--steps', '2', '--time-limit-s', '600',
        '--train-splits', 'train,inloop', '--init', d2)
    assert models3d.load_manifest(d3)['complete'] is True
    out = os.path.join(base, 'ap.json')
    run('apriori', '--root', root, '--model', d2 + ',' + d3, '--kind', 'nn2', '--splits', 'val,test', '--out', out)
    assert json.load(open(out))['cells']
    shutil.rmtree(base, ignore_errors=True)


def test_memory_guard():
    T = _T()
    import pytest
    with pytest.raises(T.MemoryGuard):
        T.train_nn1(data_root(), os.path.join(tempfile.mkdtemp(), 'x'), steps=2, max_ram_gb=1e-6, log=_quiet)


if __name__ == '__main__':
    for f in (test_nn1_train_resume_apriori, test_nn2_exact_and_newton, test_time_limit_finalises_and_cli,
              test_memory_guard):
        f()
        print('PASS', f.__name__)
