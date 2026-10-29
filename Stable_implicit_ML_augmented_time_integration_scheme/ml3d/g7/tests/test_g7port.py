"""ml3d/g7/tests/test_g7port.py -- the builder's tests of the 3-D g7 port (spec NN2_3d_g7port_spec v3 4.3 (a)-(d) + the
Newton-target identity), laptop CPU, seconds.  The 1-D side runs in a SEPARATE python with torch (ref1d_torch.py: the
1-D HOI code itself, proven to be the training commit's code); this side runs the 3-D port (jax).
Environment: G7_TORCH_PY (python with torch), G7_HOI_ROOT (HighOrderIntegration_18oct_v2/HighOrderIntegration),
G7_REF_DIR (the a6643741 files: models.py, train.py, features.py, data.py), G7_N2V3 (the deployed n2_v3/weights.pt).
  python -m pytest -q ml3d/g7/tests/test_g7port.py        (from the SI root, the jax venv)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if SI not in sys.path:
    sys.path.insert(0, SI)
import jax  # noqa: E402

jax.config.update('jax_enable_x64', True)
from ml3d.g7 import features as F, models as Mo, train as T, data as D  # noqa: E402

TORCH_PY = os.environ.get('G7_TORCH_PY', r'C:\Users\mouza\AppData\Local\Programs\Python\Python312\python.exe')
NEED = [k for k in ('G7_HOI_ROOT', 'G7_REF_DIR') if k not in os.environ]


def torch1d(cmd, **arrs):
    if NEED:
        pytest.skip('1-D reference side not configured: %s' % NEED)
    d = tempfile.mkdtemp()
    fi, fo = os.path.join(d, 'in.npz'), os.path.join(d, 'out.npz')
    np.savez(fi, **arrs)
    r = subprocess.run([TORCH_PY, '-I', os.path.join(HERE, 'ref1d_torch.py'), cmd, fi, fo], capture_output=True, text=True,
                       env=dict(os.environ))
    assert r.returncode == 0, r.stderr[-3000:]
    out = dict(np.load(fo, allow_pickle=False))
    shutil.rmtree(d, ignore_errors=True)
    assert int(out['n_proof']) >= 7                      # the 1-D functions are the training commit's (ref1d_torch._proof)
    return out


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


# ------------------------------------------------------------------------------------------------ (a) the net
def _embed(W1, form):
    """1-D kernel (co, ci, 3) -> the 3-D kernel with the 1-D taps on the x axis, nothing on y, z: 'sep' (co, ci, 3, 3) with
    the y and z kernels zero; 'full' (co, ci, 3, 3, 3) with the 1-D taps on the y = z = centre line"""
    if form == 'sep':
        W3 = np.zeros(W1.shape[:2] + (3, 3), np.float32)
        W3[:, :, 0, :] = W1
        return W3
    W3 = np.zeros(W1.shape + (3, 3), np.float32)
    W3[..., 1, 1] = W1
    return W3


def _collapse(W3, form):
    """the 1-D kernel the 3-D layer acts as on a field constant in y, z"""
    if form == 'sep':
        W1 = W3[:, :, 0, :].astype(np.float64).copy()
        W1[:, :, 1] += W3[:, :, 1, :].sum(axis=-1) + W3[:, :, 2, :].sum(axis=-1)
        return W1.astype(np.float32)
    return W3.sum(axis=(-2, -1)).astype(np.float32)


def _jx(P):
    return [(jax.numpy.asarray(W), jax.numpy.asarray(b)) for W, b in P]


def test_a_reduction_deployed_n2v3():
    """(a) the 3-D net (production form 'sep', and 'full') on a field constant in y, z equals the 1-D net, with the
    DEPLOYED n2_v3 weights"""
    pt = os.environ.get('G7_N2V3')
    if not pt or not os.path.exists(pt):
        pytest.skip('G7_N2V3 (deployed n2_v3/weights.pt) not given')
    rng = np.random.default_rng(1)
    n = 64
    x1 = rng.standard_normal((2, 9, n)).astype(np.float32)
    o = torch1d('net', x=x1, weights_pt=np.array(pt))
    assert int(o['macs']) == 72                           # the deployed manifest: 72 MAC per cell
    W1 = [(o['w%d' % (2 * i)], o['w%d' % (2 * i + 1)]) for i in range(3)]
    sp = Mo.layer_spec('dil2t', 9, 1)
    assert Mo.macs_per_point(sp, 1) == 72 and Mo.macs_per_point(sp, 3, 'sep') == 72 * 3 and Mo.macs_per_point(sp, 3, 'full') == 72 * 9
    x3 = np.broadcast_to(x1[:, :, :, None, None], (2, 9, n, 5, 3)).copy()
    worst = {}
    for form in ('sep', 'full'):
        y3 = np.asarray(Mo.forward(_jx([(_embed(W, form), b) for W, b in W1]), jax.numpy.asarray(x3), sp, 3, form))
        worst[form] = max(rel(y3[:, :, :, j, l], o['y']) for j in range(5) for l in range(3))
        assert worst[form] <= 2e-6, (form, worst[form])
    y1 = np.asarray(Mo.forward(_jx(W1), jax.numpy.asarray(x1), sp, 1))        # the d = 1 instance: the torch net itself
    assert rel(y1, o['y']) <= 2e-6
    print('(a) deployed n2_v3: 3-D sep %.2e, full %.2e vs 1-D; d=1 vs torch %.2e (max rel)' % (worst['sep'], worst['full'],
                                                                                            rel(y1, o['y'])))


def test_a_reduction_collapse():
    """(a) the other direction: ANY 3-D dil2t net ('sep' and 'full') on a y,z-constant field = the 1-D dil2t net with the
    collapsed kernel (torch Conv1d)"""
    rng = np.random.default_rng(2)
    n = 48
    sp = Mo.layer_spec('dil2t', 9, 1)
    x1 = rng.standard_normal((1, 9, n)).astype(np.float32)
    x3 = np.broadcast_to(x1[:, :, :, None, None], (1, 9, n, 4, 4)).copy()
    for form in ('sep', 'full'):
        P3 = Mo.init_params(sp, 3, seed=5, form=form)
        P1 = [(_collapse(W, form), b) for W, b in P3]
        o = torch1d('net', x=x1, **{'w%d' % i: a for i, a in enumerate([a for W, b in P1 for a in (W, b)])})
        y3 = np.asarray(Mo.forward(_jx(P3), jax.numpy.asarray(x3), sp, 3, form))
        e = max(rel(y3[:, :, :, j, l], o['y']) for j in range(4) for l in range(4))
        assert e <= 5e-6, (form, e)
        print('(a) collapsed random 3-D %s net vs torch 1-D: max rel %.2e' % (form, e))


def test_a_init_distribution():
    """init = torch's default rule: U(+-1/sqrt(fan_in)) for weight and bias, fan_in = cin x taps (sep 9, full 27)"""
    sp = Mo.layer_spec('dil2t', 23, 5)
    for form, t, shp in (('sep', 9, (3, 3)), ('full', 27, (3, 3, 3))):
        for (W, b), (a, c, _) in zip(Mo.init_params(sp, 3, seed=0, form=form), sp):
            bound = 1.0 / np.sqrt(a * t)
            assert W.shape == (c, a) + shp and W.dtype == np.float32
            assert np.abs(W).max() <= bound and np.abs(b).max() <= bound
    assert Mo.macs_per_point(sp, 3, 'sep') == 540 and Mo.macs_per_point(sp, 3, 'full') == 1620
    assert Mo.build('N2', 'dil2t', 23, 5).meta['macs_per_point'] == 540      # the production form is 'sep' (ruling 2)


def test_a_torch_init_file():
    """the production nets' init = torch.manual_seed(0) + the torch layer defaults (the 1-D trainer's draw, train.py:153),
    bit for bit: 'sep' as nn.Conv2d(c, co, 3), 'full' as nn.Conv3d"""
    for form, cmd in (('sep', 'initsep'), ('full', 'init3d')):
        o = torch1d(cmd, seed=np.int64(0))
        net = Mo.build('N2', 'dil2t', 23, 5, d=3, seed=0, form=form)
        assert net.meta['init'].startswith('torch.manual_seed(0)'), net.meta['init']
        for i, (W, b) in enumerate(net.params):
            assert np.array_equal(W, o['W%d' % i]) and np.array_equal(b, o['b%d' % i]), (form, i)


# ------------------------------------------------------------------------------------------------ (b) features / target
def _gas1d(n, seed, gamma):
    rng = np.random.default_rng(seed)
    x = np.arange(n) * 2 * np.pi / n
    ph = rng.uniform(0, 2 * np.pi, 4)
    rho = 1.0 + 0.1 * np.sin(x + ph[0])
    vx = 0.3 * np.sin(2 * x + ph[1])
    T_ = 1.0 + 0.2 * np.cos(x + ph[2])
    E = rho * T_ / (gamma - 1.0) + 0.5 * rho * vx ** 2
    z = np.zeros(n)
    return np.stack([rho, rho * vx, z, z, E])


def test_b_builder_equals_1d():
    """(b) the 3-D builder on a 1-D-embedded state (constant in y, z; v_y = v_z = 0; infinite y, z spacings) equals the
    1-D builder field by field: channels, s, the target, the constants (and _consts_n2), the float32 casts"""
    gamma, n, h, dx = 1.4, 32, 3.7e-3, 2 * np.pi / 32
    u = _gas1d(n, 0, gamma)
    un = u + 1e-3 * _gas1d(n, 1, gamma)
    rng = np.random.default_rng(3)
    dup = 1e-4 * rng.standard_normal((5, n))
    dprev = 3e-4 * rng.standard_normal((5, n))
    ustar = u + dup + 2e-5 * rng.standard_normal((5, n))
    kappa = 0.05 * (1 + 0.3 * np.cos(np.arange(n)))
    rate, k = 0.37, 1
    E3 = lambda a: np.broadcast_to(a[..., None, None], a.shape + (2, 3)).copy()      # noqa: E731
    u3, un3, dup3, dp3, us3, kap3 = E3(u), E3(un), E3(dup), E3(dprev), E3(ustar), E3(kappa)
    dx3 = (dx, float('inf'), float('inf'))
    ch3, s3 = F.pass_channels(dup3, dp3, u3, un3, kap3, gamma, h, dx3, None, rate=rate, xp=np)
    y3 = F.target(us3, u3, dup3, s3, xp=np)
    ax = F.axis_speeds(u3, gamma, np)[0, :, 0, 0]
    assert ch3.shape == (23, n, 2, 3)
    for f in range(5):
        o = torch1d('feat', dup=dup[f], dup_prev=dprev[f], u=u[f], un=un[f], kappa=kappa, vel=ax, h=np.float64(h),
                    dx=np.float64(dx), rate=np.float64(rate), k=np.int64(k), ustar=ustar[f])
        c1 = o['ch']
        for j3, j1 in ((f, 0), (5 + f, 1), (10 + f, 2), (15, 3), (16, 4), (19, 5), (20, 6), (21, 7), (22, 8)):
            assert np.array_equal(ch3[j3][:, 0, 0], c1[j1]), (f, j3, j1, rel(ch3[j3][:, 0, 0], c1[j1]))
            assert np.all(ch3[j3] == ch3[j3][:, :1, :1])                       # constant in y, z
        assert float(s3[f]) == float(o['s'])
        assert np.array_equal(y3[f][:, 0, 0], o['y'][0])
        # the constants as _consts_n2 forms them (1-D train.py:80 vs 3-D train._consts_n2 -> features.raw_consts)
        # (28 Oct, audit 5: _consts_n2 runs the trainer's own record filter, so the record is a full trainable one)
        rec = dict(k=k, rate=rate, h=h, dx=dx3, u=u3, kappa=kap3, gamma=gamma, ustar=us3, dup=dup3, dup_prev=dp3, un=un3,
                   placeholder=0, q_in=rate)          # 28 Oct (ruling 3 clarified): the trainer's q is q_in
        mu3, _ = T._consts_n2([rec, dict(rec)], None)
        assert np.array_equal(mu3, o['craw']), (mu3, o['craw'])
        # the trainer's float32 cast of the field-f slice
        X, Y, Q, M = T.build_n2([dict(rec, dup=dup3, dup_prev=dp3, un=un3, ustar=us3)], None, None, {})
        assert np.array_equal(X[0][f][:, 0, 0], o['X32'][0]) and np.array_equal(Y[0][f][:, 0, 0], o['Y32'][0])
    print('(b) 3-D builder on the embedded state == 1-D builder, bit for bit, every field')


def test_b_newton_identity():
    """spec v3 1b: (I - Phi')^-1 Phi' d = (I - Phi')^-1 d - d, the Newton target the builder forms as x_N - d"""
    rng = np.random.default_rng(4)
    m = 40
    Pp = rng.standard_normal((m, m))
    Pp *= 0.8 / np.max(np.abs(np.linalg.eigvals(Pp)))
    d = rng.standard_normal(m)
    A = np.eye(m) - Pp
    lhs = np.linalg.solve(A, Pp @ d)
    xN = np.linalg.solve(A, d)
    assert rel(xN - d, lhs) <= 1e-12
    r = dict(k=1, rate=0.5, h=0.1, dx=(1.0, 1.0, 1.0), xN=xN.reshape(5, 2, 2, 2), dup=d.reshape(5, 2, 2, 2), newton_ok=1.0)
    s = np.full(5, 0.7)
    y = T.target_of(r, s, 'newton')
    assert rel(y * 0.7, lhs.reshape(5, 2, 2, 2)) <= 1e-12
    assert T.target_of(dict(r, newton_ok=0.0), s, 'newton') is None


def test_b_newton_increment_toy():
    """the Newton increment of the data lane (rhem3.newton_increment at the recorded iterate) is (I - Phi')^-1 d: dense
    tangent on a 4^3 toy, x_N - d against A^-1 (I - A) d"""
    from ml3d.toy3d import ToyProb3D
    from integrators.scheme import rhem3 as R3
    P = ToyProb3D(N=4, kappa0=0.05)
    sch = R3.RHEM3(P, fields=P.fields(), rules='1d', gmres_max=400)
    h = 2.0 * P.h_explicit()
    S, _ = sch.start_ramp1d(P.u0, 0.0, h)
    u = S['u'] + 1e-4 * jax.numpy.asarray(np.random.default_rng(0).standard_normal(S['u'].shape))
    x, d, gi = sch.newton_increment(S, h, u, rtol=1e-12)
    from integrators.scheme.rhem3 import HEM3
    A = sch.tangent(u, sch.f(u, S['t'] + h), S['t'] + h, h, HEM3['EW1'], HEM3['EWd'])
    nn = int(np.prod(u.shape))
    Ad = np.stack([np.asarray(A(jax.numpy.asarray(e.reshape(u.shape)))).ravel() for e in np.eye(nn)], axis=1)
    dv = np.asarray(d).ravel()
    want = np.linalg.solve(Ad, dv - Ad @ dv)          # (I - Phi')^-1 Phi' d with I - Phi' = A
    got = (np.asarray(x) - np.asarray(d)).ravel()
    assert gi['rel'] <= 1e-12, gi
    assert rel(got, want) <= 1e-8, rel(got, want)
    print('(b) Newton increment on the toy: GMRES rel %.1e, |x_N - d - A^-1 (I-A) d| rel %.1e' % (gi['rel'], rel(got, want)))


def _toy_point(N=4, mult=3.0, seed=0, amp=1e-3):
    from ml3d.toy3d import ToyProb3D
    from integrators.scheme import rhem3 as R3
    P = ToyProb3D(N=N, kappa0=0.05)
    sch = R3.RHEM3(P, fields=P.fields(), rules='1d', gmres_max=400)
    h = mult * P.h_explicit()
    S, _ = sch.start_ramp1d(P.u0, 0.0, h)
    e = jax.numpy.asarray(np.random.default_rng(seed).standard_normal(S['u'].shape))
    return P, sch, S, h, e


def test_b_full_jacobian_operator():
    """ruling 3: the full-Jacobian operator A(v) = (I - dPhi/du) v of rhem3.pass_map_full (L(u) differentiated) on a 4^3
    toy: (1) with the dL terms off it IS the scheme's frozen tangent (rhem2 tangent, an independent code path); (2) with
    them on it matches the central difference of G(u) = u - Phi_{L(u)}(u), L re-formed at every point (hist_ops' G)"""
    from integrators.scheme.rhem3 import HEM3
    P, sch, S, h, e = _toy_point()
    u = S['u'] + 1e-3 * e
    Phi, d, A = sch.pass_map_full(S, h, u)
    setup, G = sch.hist_ops(S, h)
    g0, fu = G(u, setup(u))
    assert rel(np.asarray(d), -np.asarray(g0)) <= 1e-12                 # the same Phi as hist_ops
    v = jax.numpy.asarray(np.random.default_rng(1).standard_normal(u.shape))
    At = sch.tangent(u, fu, S['t'] + h, h, HEM3['EW1'], HEM3['EWd'])
    e1 = rel(np.asarray(A(v, dl=False)), np.asarray(At(v)))
    assert e1 <= 1e-12, e1
    nu, nv = float(P.norm(u)), float(P.norm(v))
    eps = 1e-5 * nu / nv
    gp, _ = G(u + eps * v, setup(u + eps * v))
    gm, _ = G(u - eps * v, setup(u - eps * v))
    fd = (np.asarray(gp) - np.asarray(gm)) / (2 * eps)
    Af = np.asarray(A(v))
    e2 = rel(Af, fd)
    e_frozen_vs_fd = rel(np.asarray(A(v, dl=False)), fd)
    assert e2 <= 1e-6, (e2, e_frozen_vs_fd)
    assert e_frozen_vs_fd > 10 * e2, (e2, e_frozen_vs_fd)           # the dL/du term is present and resolved
    print('(b) full Jacobian: dl off = frozen tangent %.1e; full vs central FD of G %.1e (frozen vs FD %.1e)' % (
        e1, e2, e_frozen_vs_fd))


def test_b_full_newton_quadratic():
    """ruling 3: one FULL Newton step from u_k = u* + eps e has error O(eps^2) towards the fixed point u*; the frozen-L
    step does not (O(eps)).  u* = the step's fixed point by the scheme's tight solver (rhem3.fixed_point, 1e-13)"""
    P, sch, S, h, e = _toy_point()
    ustar, info = sch.fixed_point(S, h, S['u'], tol=1e-13, maxit=200)
    assert info.get('converged'), info
    rows = []
    for eps in (1e-4, 3e-5, 1e-5):
        uk = ustar + eps * e
        xf, d, gf = sch.newton_increment_full(S, h, uk, rtol=1e-13)
        xz, _, gz = sch.newton_increment(S, h, uk, rtol=1e-13)
        ef = float(P.norm(uk + xf - ustar))
        ez = float(P.norm(uk + xz - ustar))
        rows.append((eps, float(P.norm(uk - ustar)), ef, ez))
    sf = [np.log(rows[i][2] / rows[i + 1][2]) / np.log(rows[i][1] / rows[i + 1][1]) for i in range(2)]
    sz = [np.log(rows[i][3] / rows[i + 1][3]) / np.log(rows[i][1] / rows[i + 1][1]) for i in range(2)]
    assert min(sf) >= 1.8, (rows, sf)
    assert sz[-1] <= 1.3, (rows, sz)                      # the frozen step: its error turns linear once eps is small
    assert rows[-1][2] < 0.1 * rows[-1][3], rows
    print('(b) one Newton step: full slopes %s, frozen slopes %s; errors %s' % (
        ['%.2f' % x for x in sf], ['%.2f' % x for x in sz], [('%.0e' % r[1], '%.1e' % r[2], '%.1e' % r[3]) for r in rows]))


def test_b_full_jacobian_cost():
    """the extra cost of the full-Jacobian target: one operator application, full vs frozen (wall, toy, after warm-up)"""
    import time
    from integrators.scheme.rhem3 import HEM3
    P, sch, S, h, e = _toy_point()
    u = S['u'] + 1e-3 * e
    Phi, d, A = sch.pass_map_full(S, h, u)
    _, fu = sch.hist_ops(S, h)[1](u, sch.hist_ops(S, h)[0](u))
    At = sch.tangent(u, fu, S['t'] + h, h, HEM3['EW1'], HEM3['EWd'])
    v = 1e-3 * e
    for f in (A, At):
        jax.block_until_ready(f(v))
    t = time.perf_counter()
    for _ in range(5):
        jax.block_until_ready(A(v))
    tf = (time.perf_counter() - t) / 5
    t = time.perf_counter()
    for _ in range(5):
        jax.block_until_ready(At(v))
    tz = (time.perf_counter() - t) / 5
    print('(b) full-Jacobian application %.3g s vs frozen %.3g s (ratio %.2f; toy 4^3 CPU)' % (tf, tz, tf / tz))


# ------------------------------------------------------------------------------------------------ (c) loss / optimizer / schedule
def _fitdata(seed=0, N=10, Nv=4, n=32):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, 9, n)).astype(np.float32)
    Y = (0.1 * rng.standard_normal((N, 1, n)) + 0.05 * X[:, :1]).astype(np.float32)
    Xv = rng.standard_normal((Nv, 9, n)).astype(np.float32)
    Yv = (0.1 * rng.standard_normal((Nv, 1, n)) + 0.05 * Xv[:, :1]).astype(np.float32)
    Q = rng.uniform(0.0, 0.9, N)
    Qv = rng.uniform(0.0, 0.9, Nv)
    W = np.maximum(Q, 1e-2)
    Wv = np.maximum(Qv, 1e-2) / W.mean()
    W = W / W.mean()
    return X, Y, W.astype(np.float32), Xv, Yv, Wv.astype(np.float32)


def test_c_one_step_and_fit_equal_1d():
    """(c) one training step on identical data equals the 1-D trainer's (loss, gradient, Adam update), and a 6-epoch fit
    (StepLR drops at epochs 2 and 4, short last batch, patience) gives the 1-D history and weights"""
    X, Y, W, Xv, Yv, Wv = _fitdata()
    sp = Mo.layer_spec('dil2t', 9, 1)
    P0 = Mo.init_params(sp, 1, seed=0)
    kw = {'w%d' % i: a for i, a in enumerate([a for Wt, b in P0 for a in (Wt, b)])}
    o = torch1d('fit', X=X, Y=Y, W=W, Xv=Xv, Yv=Yv, Wv=Wv, epochs=np.int64(6), batch=np.int64(4), patience=np.int64(3),
                one_step=np.int64(1), **kw)
    # one step by hand with the port's pieces
    import jax.numpy as jnp
    perm = np.random.default_rng(0).permutation(len(X))
    idx = perm[:4]
    Pf = [jnp.asarray(a) for a in T._flat(P0)]

    def lossf(Pf_):
        out = Mo.forward(T._unflat(Pf_), jnp.asarray(X[idx]), sp, 1)
        return jnp.mean(jnp.asarray(W[idx]).reshape(-1, 1, 1) * (out - jnp.asarray(Y[idx])) ** 2)
    l1, g1 = jax.value_and_grad(lossf)(Pf)
    assert rel(float(l1), float(o['loss1'])) <= 1e-6
    for i, g in enumerate(g1):
        assert rel(np.asarray(g), o['g1_%d' % i]) <= 1e-5, (i, rel(np.asarray(g), o['g1_%d' % i]))
    ss, b2s = T.adam_scalars(1, 2e-3)
    P1, _, _ = T._adam_step(Pf, [jnp.zeros_like(a) for a in Pf], [jnp.zeros_like(a) for a in Pf], g1, jnp.float32(ss),
                            jnp.float32(b2s), jnp.float32(1e-6))
    for i, p in enumerate(P1):
        assert rel(np.asarray(p), o['s1_%d' % i]) <= 1e-6, (i, rel(np.asarray(p), o['s1_%d' % i]))
    # the whole fit
    net = Mo.Net(sp, P0, dict(name='c'), d=1)
    best, ep, hist = T.fit(net, T._groups(list(X), list(Y), list(W)), T._groups(list(Xv), list(Yv), list(Wv)), 6, batch=4,
                           patience=3, seed=0, log=open(os.devnull, 'w'))
    H = np.array(hist, dtype=np.float64)
    assert H.shape == o['hist'].shape, (H.shape, o['hist'].shape)
    assert np.array_equal(H[:, 0], o['hist'][:, 0])
    assert rel(H[:, 1:], o['hist'][:, 1:]) <= 1e-4, rel(H[:, 1:], o['hist'][:, 1:])
    assert int(ep) == int(o['ep'])
    for i, a in enumerate(T._flat(net.params)):
        assert rel(a, o['w%d' % i]) <= 1e-4, (i, rel(a, o['w%d' % i]))
    print('(c) one step: loss %.2e, grad %.2e, update %.2e; 6-epoch fit history %.2e, weights %.2e (rel)' % (
        rel(float(l1), float(o['loss1'])), max(rel(np.asarray(g), o['g1_%d' % i]) for i, g in enumerate(g1)),
        max(rel(np.asarray(p), o['s1_%d' % i]) for i, p in enumerate(P1)), rel(H[:, 1:], o['hist'][:, 1:]),
        max(rel(a, o['w%d' % i]) for i, a in enumerate(T._flat(net.params)))))


def test_c_resume_is_uninterrupted():
    """a fit preempted after epoch 2 and resumed from its state file = the uninterrupted fit, bit for bit"""
    X, Y, W, Xv, Yv, Wv = _fitdata(1)
    sp = Mo.layer_spec('dil2t', 9, 1)
    G, Gv = T._groups(list(X), list(Y), list(W)), T._groups(list(Xv), list(Yv), list(Wv))
    net_a = Mo.Net(sp, Mo.init_params(sp, 1, 0), dict(name='a'), d=1)
    ra = T.fit(net_a, G, Gv, 6, batch=4, patience=40, seed=0, log=open(os.devnull, 'w'))
    d = tempfile.mkdtemp()
    stp = os.path.join(d, 'st.pkl')
    net_b = Mo.Net(sp, Mo.init_params(sp, 1, 0), dict(name='b'), d=1)
    assert T.fit(net_b, G, Gv, 6, batch=4, patience=40, seed=0, log=open(os.devnull, 'w'), state_path=stp, stop_after=2) is None
    net_c = Mo.Net(sp, Mo.init_params(sp, 1, 0), dict(name='c'), d=1)
    rc = T.fit(net_c, G, Gv, 6, batch=4, patience=40, seed=0, log=open(os.devnull, 'w'), state_path=stp)
    assert ra[0] == rc[0] and ra[1] == rc[1] and [tuple(h) for h in ra[2]] == [tuple(h) for h in rc[2]]
    for a, b in zip(T._flat(net_a.params), T._flat(net_c.params)):
        assert np.array_equal(a, b)
    shutil.rmtree(d, ignore_errors=True)


def test_c_resume_refuses_another_parent():
    """28 Oct: a partial in-loop fit state written under warm parent A must not resume under parent B (the parent's
    weights sha is in fit's resume config); under A it resumes"""
    X, Y, W, Xv, Yv, Wv = _fitdata(1)
    sp = Mo.layer_spec('dil2t', 9, 1)
    G, Gv = T._groups(list(X), list(Y), list(W)), T._groups(list(Xv), list(Yv), list(Wv))
    stp = os.path.join(tempfile.mkdtemp(), 'st.pkl')
    mk = lambda: Mo.Net(sp, Mo.init_params(sp, 1, 0), dict(name='x'), d=1)   # noqa: E731
    assert T.fit(mk(), G, Gv, 6, batch=4, seed=0, log=open(os.devnull, 'w'), state_path=stp, stop_after=1,
                 parent_sha='a' * 64) is None
    with pytest.raises(RuntimeError, match='another configuration'):
        T.fit(mk(), G, Gv, 6, batch=4, seed=0, log=open(os.devnull, 'w'), state_path=stp, parent_sha='b' * 64)
    with pytest.raises(RuntimeError, match='another configuration'):              # nor as a fresh (no-parent) fit
        T.fit(mk(), G, Gv, 6, batch=4, seed=0, log=open(os.devnull, 'w'), state_path=stp)
    assert T.fit(mk(), G, Gv, 6, batch=4, seed=0, log=open(os.devnull, 'w'), state_path=stp, parent_sha='a' * 64) is not None


def test_c_draw_equals_1d_load_passes():
    """the per-run draw of the data lane (chain over runs, '_loop' continuing) = the 1-D load_passes selection"""
    rng = np.random.default_rng(7)
    runs = []                                            # ~40 rows per run so that per_run 24 also draws
    for sp in ('train', 'train_loop'):
        for fam in ('A', 'B'):
            for lab in ('Nt12', 'Nt4', 'Nt8'):
                ks = None if (fam, lab, sp) == ('B', 'Nt8', 'train') else [int(k) for s_ in range(rng.integers(0, 9))
                                                                            for k in range(rng.integers(1, 12))]
                runs.append([sp, fam, lab, ks])
    for per_run in (6, 24):                               # the 1-D value and the ruled value (Sanaa 27 Oct 1(b))
        o = torch1d('select', runs=np.array(json.dumps(runs)), csvs=np.array(['train', 'train,train_loop']),
                    per_run=np.int64(per_run))
        want = [json.loads(str(s)) for s in o['sel']]
        for csv, w in (('train', want[0]), ('train,train_loop', want[1])):
            g = np.random.default_rng(0)
            got = []
            for spl in csv.split(','):
                for sp, fam, lab, ks in sorted([r for r in runs if r[0] == spl], key=lambda r: (r[1], r[2])):
                    if ks is None:
                        continue
                    for i in D.draw(g, ks, per_run=per_run):
                        got.append([fam, lab, int(i)])
            assert got == w, (per_run, csv, got[:5], w[:5])
    print('(c) data-lane draw == 1-D load_passes on %d fake runs (train, train+train_loop; per_run 6 and 24)' % len(runs))


# ------------------------------------------------------------------------------------------------ (d) ordering + wiring
WIR = {'splits': {'train': {'toyA': ['r0', 'r1']}, 'val': {'toyB': ['r0']}},
       'toy': {'N': 4, 'cend_h': 8, 'M': [1.0, 1.5], 'n_dt': 2}}


def _wiring_env():
    os.environ['G7_WIRING'] = json.dumps(WIR)
    import importlib
    importlib.reload(D)
    return D


def test_d_order_and_toy_wiring():
    """(d) in-loop data refuse without the trained out-of-loop net; the loop training refuses without --after / with
    another net's loop records; then the whole chain on a 4^3 toy (wiring only, never a number): data -> train ->
    validate -> loop data (net in the loop) -> loop train; spec v4: ONE base record set with both targets (Picard u*,
    Newton x_N), rejected attempts and sub-steps kept and flagged, the Newton net trained from the same records"""
    DD = _wiring_env()
    root = tempfile.mkdtemp()
    models = os.path.join(root, 'models')
    with pytest.raises(SystemExit):
        DD.generate(root, 'train_loop', 'toyA', 'picard', None)                  # no net
    with pytest.raises(RuntimeError):
        DD.chain_load(root, 'train_loop')                                       # base chain not complete
    for sp, c in (('train', 'toyA'), ('val', 'toyB')):
        DD.generate(root, sp, c, 'picard')
        ok, rep = DD.check(root, sp, 'picard')
        assert ok, rep
    with pytest.raises(RuntimeError):                                          # out of the 1-D order (r1 before r0)
        DD.generate_run(tempfile.mkdtemp(), 'train', 'toyA', 'r1', 1)
    m0 = json.load(open(os.path.join(root, 'n2_v3_3d_base', 'train', 'toyA', 'r0', 'meta.json')))
    assert m0['n_dt'] == 2 and m0['n_stored_steps'] == (m0['Nt'] - 3 + 1) // 2 + 1 and m0['n_skipped_steps'] > 0, m0
    assert m0['data_rule'] == 'g7' and m0['keep_rejected'] and m0['candidates_by_kind']['one_ramp'] > 0, m0
    R0 = DD.load_passes('train', root)
    assert R0 and all(('ustar' in r) == bool(r['has_target']) for r in R0)
    assert all(r['kind'] in ('three', 'one') and 'accepted' in r and 'placeholder' in r for r in R0)
    assert any('xN' in r for r in R0) and all(float(r['d_recompute_rel']) <= 1e-12 for r in R0 if 'xN' in r)
    assert all(r['kind'] == 'three' for r in R0)          # 28 Oct: the training draw is original-dt only
    S0 = [DD.read_row(os.path.join(dd_, 's_%d.npz' % j)) for _, _, dd_, m_ in DD.runs(root, 'train')
          for j in range(int(m_.get('n_selected_sub', 0)))]  # the separate sub-step draw
    assert S0 and all(r['kind'] == 'one' for r in S0)
    one = [r for r in S0 if r['accepted'] and r['has_target']]
    assert one and all(float(r['nk_vs_accepted']) <= 1e-6 for r in one), [r['nk_vs_accepted'] for r in one]   # one-step NK root == the production one-step solve (its stop 1e-7)
    # ruling e: no step equations on disk; the in-run full-Newton FD check on a real record instead
    assert not os.path.exists(os.path.join(root, 'n2_v3_3d_base', 'train', 'toyA', 'r0', 'ctx'))
    assert m0['fdcheck'] and all(x['ok'] for x in m0['fdcheck']), m0['fdcheck']
    fdc = DD.fdcheck(root, 'train')
    assert fdc['ok'] and fdc['n'] >= 1, fdc
    # ruling f: every record carries parent_dt (the run's macro dt); a sub-step record has its own, smaller dt in h
    assert all(abs(float(r['parent_dt']) - float(r['dt'])) <= 1e-15 * float(r['dt']) for r in R0)
    assert all(float(r['h']) < float(r['parent_dt']) for r in S0)
    assert all(float(r['h']) == float(r['parent_dt']) for r in R0 if r['kind'] == 'three')
    # ruling f: sub-step records are not trained on (keep_record); ruling c: u* only from the predictor
    assert not any(T.keep_record(r, 6) for r in S0)
    assert all(r['ustar_start'] == 'predictor' for r in R0 if r['has_target'])
    for f_ in ('candidates.json.gz', 'steps.json.gz'):
        assert os.path.exists(os.path.join(root, 'n2_v3_3d_base', 'train', 'toyA', 'r0', f_))
    with pytest.raises(SystemExit):
        T.train_n2('n2_loop', root, models, loop=True, epochs=2, variant='picard')            # no --after
    with pytest.raises(SystemExit):
        T.train_n2('n2_loop', root, models, loop=True, epochs=2, variant='picard', after=os.path.join(models, 'nope'))
    net, meta = T.train_n2('n2_g7', root, models, epochs=2, rate_weight=True, variant='picard', log=open(os.devnull, 'w'))
    assert meta['complete'] and meta['cin'] == 23 and meta['cout'] == 5 and meta['macs_per_point'] == 540
    assert meta['warm_start'] is None and meta['form'] == 'sep'
    # the warm-start switch (ruling 4, off by default): on, the init is the given model's weights
    netw, metaw = T.train_n2('n2_warm', root, models, epochs=1, variant='picard', warm_start=os.path.join(models, 'n2_g7'),
                             log=open(os.devnull, 'w'), stop_after=-1)
    assert metaw is None                                 # stop_after hook: left before saving
    from ml3d.g7 import validate as V
    okv, repv = V.run(root, os.path.join(models, 'n2_g7'), ['val'], os.path.join(root, 'val.json'))
    assert repv['cells'] and repv['finite']
    with pytest.raises(SystemExit):                                            # loop data not made yet
        T.train_n2('n2_loop', root, models, loop=True, epochs=2, variant='picard', after=os.path.join(models, 'n2_g7'))
    with pytest.raises(SystemExit):
        DD.generate(root, 'train', 'toyA', 'picard', os.path.join(models, 'n2_g7'))     # --net on a base split
    DD.generate(root, 'train_loop', 'toyA', 'picard', os.path.join(models, 'n2_g7'))
    DD.generate(root, 'val_loop', 'toyB', 'picard', os.path.join(models, 'n2_g7'))
    for sp in ('train_loop', 'val_loop'):
        ok, rep = DD.check(root, sp, 'picard')
        assert ok, rep
    m = json.load(open(os.path.join(root, 'n2_v3_3d_picard_loop1', 'train', 'toyA', 'r0', 'meta.json')))
    assert m['loop_net']['weights_sha256'] and m['chain_state_before'] == json.load(
        open(os.path.join(root, 'n2_v3_3d_base', 'train', '_chain.json')))['state']
    net2, meta2 = T.train_n2('n2_g7_loop1', root, models, loop=True, epochs=2, variant='picard',
                             after=os.path.join(models, 'n2_g7'), log=open(os.devnull, 'w'))
    assert meta2['data']['loop'] and meta2['data']['train'] == 'train,train_loop'
    # Sanaa 28 Oct: the in-loop round WARM-STARTS from the out-of-loop best checkpoint (sha-checked, named in the manifest)
    from ml3d.g7 import models as Mo_
    oof = os.path.join(models, 'n2_g7')
    m_oof = Mo_.load_manifest(oof)
    assert m_oof['weights_sha256'] == T._sha(os.path.join(oof, 'weights.pkl'))
    ws = meta2['warm_start']
    assert ws['weights_sha256'] == m_oof['weights_sha256'] == meta2['data']['loop_after_weights_sha256'] and ws['parent'] == oof
    assert [list(c_) for c_ in meta2['consts']] == m_oof['consts'] and ws['consts'] == 'parent' and len(ws['consts_inloop_population'][0]) == 4
    def _struct_ok(dd_):                                  # the model check passes, or fails ONLY because a toy net of a
        ok_, why_ = T.check_model(dd_, 'picard', True)    # few epochs does not beat the zero net (wiring, no number)
        return ok_ or all('is not below the zero net' in w_ for w_ in why_.split('; '))
    assert _struct_ok(os.path.join(models, 'n2_g7_loop1'))
    # 28 Oct fixes: records (no gate) -- the parent's epoch-0 val loss on the in-loop val set, the constant drift; the
    # applied constants' population named as the parent's, the in-loop population's (mu, sd) kept apart
    assert np.isfinite(ws['parent_val_epoch0']) and ws['parent_val_epoch0_set'] == 'val,val_loop'
    mu_p, sd_p = np.asarray(m_oof['consts'][0]), np.asarray(m_oof['consts'][1])
    assert ws['consts_drift'] == (np.abs(np.asarray(ws['consts_inloop_population'][0]) - mu_p) / sd_p).tolist()
    dm = meta2['data']
    assert dm['consts_source'] == 'parent' and dm['consts_population'] is None
    assert dm['consts_population_parent'] == m_oof['data']['consts_population'] and dm['consts_population_inloop'] > 0
    assert m_oof['data']['consts_source'] == 'own' and m_oof['data']['consts_population'] > 0
    # check_model requires and verifies weights_sha256 for EVERY model (an oof model without it fails at train_oof)
    nosha = os.path.join(models, 'oof_nosha')
    shutil.copytree(oof, nosha)
    mm_ = json.load(open(os.path.join(nosha, 'manifest.json')))
    del mm_['weights_sha256']
    json.dump(mm_, open(os.path.join(nosha, 'manifest.json'), 'w'))
    okc, why = T.check_model(nosha, 'picard', False)
    assert not okc and 'weights_sha256' in why, why
    with pytest.raises(SystemExit, match='its manifest says'):     # and the warm start refuses such a parent
        T.warm_parent(nosha, 'picard')
    # an existing complete loop1 model from ANOTHER parent is refused (not silently reused)
    stale = os.path.join(models, 'n2_stale_loop1')
    shutil.copytree(os.path.join(models, 'n2_g7_loop1'), stale)
    ms_ = json.load(open(os.path.join(stale, 'manifest.json')))
    ms_['warm_start']['weights_sha256'] = '0' * 64
    json.dump(ms_, open(os.path.join(stale, 'manifest.json'), 'w'))
    with pytest.raises(SystemExit, match='was warm-started from'):
        T.train_n2('n2_stale_loop1', root, models, loop=True, epochs=1, variant='picard', after=oof, log=open(os.devnull, 'w'))
    T.train_n2('n2_g7_loop1', root, models, loop=True, epochs=1, variant='picard', after=oof, log=open(os.devnull, 'w'))  # same parent: reused
    seen = {}
    keep_fit = T.fit

    def fit_spy(net_, *a, **k):                           # the initial weights, before the first Adam step
        seen['P'] = [(np.array(W), np.array(b)) for W, b in net_.params]
        return None
    T.fit = fit_spy
    try:
        T.train_n2('n2_warmchk', root, models, loop=True, epochs=2, variant='picard', after=oof, log=open(os.devnull, 'w'))
    finally:
        T.fit = keep_fit
    P0 = Mo_.load_params(oof)
    assert len(seen['P']) == len(P0) and all(np.array_equal(W, W0) and np.array_equal(b, b0) and W.dtype == W0.dtype
                                             for (W, b), (W0, b0) in zip(seen['P'], P0)), 'warm init != oof checkpoint'
    with pytest.raises(SystemExit):                       # no parent
        T.train_n2('n2_nop', root, models, loop=True, epochs=1, variant='picard', after=None)
    fresh = Mo_.build('N2', 'dil2t', 23, 5, d=3, seed=0)                     # non-vacuous: the fresh init differs
    assert not all(np.array_equal(np.asarray(W), W0) for (W, _), (W0, _b) in zip(fresh.params, P0))
    with pytest.raises(SystemExit, match='no manifest'):
        T.warm_parent(os.path.join(models, 'nope'), 'picard')
    bad = os.path.join(models, 'bad_parent')
    shutil.copytree(oof, bad)
    with open(os.path.join(bad, 'weights.pkl'), 'ab') as fh:     # bytes changed: its sha no longer matches its manifest
        fh.write(b'0')
    with pytest.raises(SystemExit, match='its manifest says'):
        T.warm_parent(bad, 'picard')
    with pytest.raises(SystemExit, match='not a complete out-of-loop newton'):
        T.warm_parent(oof, 'newton')
    with pytest.raises(SystemExit, match='warm-starts from --after only'):
        T.train_n2('n2_ws', root, models, loop=True, epochs=1, variant='picard', after=oof, warm_start=oof)
    print('(d) warm start: initial weights == the oof checkpoint bit for bit; parent sha in the manifest; refusals OK')
    # 28 Oct night: the in-loop STAGE -- warm recipe (lr*/3, E*/2), the gate vs the parent's epoch-0 val, the fresh
    # fallback in the same stage, the selected model read by val_loop, resume in both branches
    from ml3d.g7 import validate as V_
    E = 4
    lrs = []
    keep_as, keep_nvl = T.adam_scalars, T.net_val_loss

    def as_spy(t_, lr_):
        lrs.append(lr_)
        return keep_as(t_, lr_)
    T.adam_scalars = as_spy
    try:
        T.net_val_loss = lambda net_, Gv_, vchunk=256: 1e30       # the parent "very bad": the warm stage passes
        assert T.train_loop_stage('sp_pass', root, models, 'picard', oof, epochs=E, log=open(os.devnull, 'w'),
                                  stop_after_warm=0) == (None, None)                     # preempted after epoch 0 ...
        n_pass, m_pass = T.train_loop_stage('sp_pass', root, models, 'picard', oof, epochs=E, log=open(os.devnull, 'w'))
        _, m_pref = T.train_loop_stage('sp_pass_ref', root, models, 'picard', oof, epochs=E, log=open(os.devnull, 'w'))
        T.net_val_loss = lambda net_, Gv_, vchunk=256: 0.0        # the parent "perfect": the warm stage is worse
        lrs.clear()
        assert T.train_loop_stage('sp_worse', root, models, 'picard', oof, epochs=E, log=open(os.devnull, 'w'),
                                  stop_after_fresh=0) == (None, None)                    # warm done, fresh preempted
        lr_seen = list(lrs)
        n_w, m_w = T.train_loop_stage('sp_worse', root, models, 'picard', oof, epochs=E, log=open(os.devnull, 'w'))
        _, m_wref = T.train_loop_stage('sp_worse_ref', root, models, 'picard', oof, epochs=E, log=open(os.devnull, 'w'))
    finally:
        T.adam_scalars, T.net_val_loss = keep_as, keep_nvl
    mw = Mo_.load_manifest(os.path.join(models, 'sp_worse_warm'))
    assert mw['recipe']['lr'] == 2e-3 / 3 and mw['recipe']['epochs'] == E // 2 and mw['optimizer']['lr'] == 2e-3 / 3
    assert mw['schedule']['step_size'] == max((E // 2) // 3, 1) and mw['init_kind'] == 'warm' and mw['patience'] == 40
    # the recipe reached the optimizer: warm epochs at lr*/3 (x0.3 at each step), then the fresh run at the full lr
    assert lr_seen[0] == 2e-3 / 3 and 2e-3 / 3 * 0.3 in lr_seen and 2e-3 in lr_seen, sorted(set(lr_seen))
    mf = Mo_.load_manifest(os.path.join(models, 'sp_worse_fresh'))
    assert mf['init_kind'] == 'fresh' and mf['recipe']['lr'] == 2e-3 and mf['epochs'] == E and mf['warm_start'] is None
    assert mf['data']['consts_source'] == 'own' and mf['consts'] != mw['consts']        # its own constants
    # the gate fired, the fresh run was selected and written as the stage's model; val_loop reads it
    sel = m_w['selection']
    # parent val forced to 0: the fresh run fails too -> 'both_worse_than_parent', the lower best val is selected
    sel_src = 'sp_worse_warm' if mw['best_val'] <= mf['best_val'] else 'sp_worse_fresh'
    assert sel['event'] == 'both_worse_than_parent' and sel['parent_val_epoch0'] == 0.0, sel
    assert sel['selected_model'] == sel_src and sel['warm_best_val'] == mw['best_val'] and sel['fresh_best_val'] == mf['best_val']
    assert sel['selected_weights_sha256'] == Mo_.load_manifest(os.path.join(models, sel_src))['weights_sha256']
    # the STAGE's model dir (what val_loop reads) holds the fresh weights; the pass case's holds the warm ones
    for base_, src_ in (('sp_worse', sel_src), ('sp_pass', 'sp_pass_warm')):
        mb_, ms_ = Mo_.load_manifest(os.path.join(models, base_)), Mo_.load_manifest(os.path.join(models, src_))
        assert mb_['weights_sha256'] == ms_['weights_sha256'] and mb_['init_kind'] == ms_['init_kind'], base_
        assert all(np.array_equal(a, b) for a, b in zip(T._flat(Mo_.load_net(os.path.join(models, base_)).params),
                                                        T._flat(Mo_.load_net(os.path.join(models, src_)).params)))
    assert not os.path.exists(os.path.join(models, 'nonexistent')) and not _struct_ok(os.path.join(models, 'nonexistent'))
    assert _struct_ok(os.path.join(models, 'sp_worse')) and _struct_ok(os.path.join(models, 'sp_worse_fresh'))
    assert _struct_ok(os.path.join(models, 'sp_pass')) and _struct_ok(os.path.join(models, 'sp_pass_warm'))
    okv_, repv_ = V_.run(root, os.path.join(models, 'sp_worse'), ['val', 'val_loop'], os.path.join(root, 'vl.json'), also=())
    assert repv_['model'] == os.path.join(models, 'sp_worse') and repv_['cells']
    # the pass case: no fresh run at all
    assert m_pass['selection']['selected'] == 'warm' and m_pass['selection']['event'] is None
    assert not os.path.exists(os.path.join(models, 'sp_pass_fresh'))
    # resume in both branches == the uninterrupted stage, bit for bit
    for a_, b_ in (('sp_pass_warm', 'sp_pass_ref_warm'), ('sp_worse_fresh', 'sp_worse_ref_fresh')):
        ma_, mb_ = Mo_.load_manifest(os.path.join(models, a_)), Mo_.load_manifest(os.path.join(models, b_))
        assert ma_['weights_sha256'] == mb_['weights_sha256'] and ma_['history'] == mb_['history'], (a_, b_)
    assert m_wref['selection']['selected_model'] == sel_src.replace('sp_worse', 'sp_worse_ref') and m_pref['selection']['selected'] == 'warm'
    # Sanaa 28 Oct: the selection after the fallback -- forced orders on copies of the two complete sub-models (no
    # training: the stage reuses them; only their best vals / the parent val are overridden in what train_n2 returns)
    assert T.select_after_fallback(0.6, 0.7, 0.5)[:2] == ('fresh', 'warm_worse_than_parent')
    assert T.select_after_fallback(0.4, 0.5, 0.7)[:2] == ('warm', 'both_worse_than_parent')
    assert T.select_after_fallback(0.4, 0.7, 0.5)[:2] == ('fresh', 'both_worse_than_parent')
    assert T.select_after_fallback(0.4, 0.5, 0.5)[0] == 'warm'                                   # a tie: warm
    with pytest.raises(RuntimeError):
        T.select_after_fallback(0.4, float('nan'), 0.5)
    keep_tn = T.train_n2
    for base_, (pv_, bw_, bf_), want, ev in (('bw_a', (0.4, 0.5, 0.7), 'warm', 'both_worse_than_parent'),
                                            ('bw_b', (0.4, 0.7, 0.5), 'fresh', 'both_worse_than_parent'),
                                            ('bw_c', (0.6, 0.7, 0.5), 'fresh', 'warm_worse_than_parent')):
        for k_ in ('warm', 'fresh'):
            shutil.copytree(os.path.join(models, 'sp_worse_' + k_), os.path.join(models, base_ + '_' + k_))

        def tn_forced(name_, *a, **k):
            n_, m_ = keep_tn(name_, *a, **k)
            m_ = json.loads(json.dumps(m_))
            m_['best_val'] = bw_ if name_.endswith('_warm') else bf_
            if name_.endswith('_warm'):
                m_['warm_start']['parent_val_epoch0'] = pv_
            return n_, m_
        T.train_n2 = tn_forced
        try:
            nb_, mb_ = T.train_loop_stage(base_, root, models, 'picard', oof, epochs=E, log=open(os.devnull, 'w'))
            nb2_, mb2_ = T.train_loop_stage(base_, root, models, 'picard', oof, epochs=E, log=open(os.devnull, 'w'))
        finally:
            T.train_n2 = keep_tn
        sb_ = mb_['selection']
        src_ = base_ + '_' + want
        assert sb_['selected'] == want and sb_['event'] == ev and sb_['selected_model'] == src_, sb_
        assert (sb_['parent_val_epoch0'], sb_['warm_best_val'], sb_['fresh_best_val']) == (pv_, bw_, bf_)
        assert mb_['weights_sha256'] == Mo_.load_manifest(os.path.join(models, src_))['weights_sha256']
        assert mb2_['selection'] == sb_                      # recomputed from the two complete sub-models: the same
    print('(d) in-loop stage: warm recipe lr*/3, E*/2 reached the optimizer; gate -> fresh fallback in the same stage, '
          'selected and read by val_loop; pass case without a fresh run; resume in both branches bit for bit')
    # the Newton variant: the same base records, its own target (x_N - d) / s
    netN, metaN = T.train_n2('n2_g7N', root, models, epochs=2, variant='newton', log=open(os.devnull, 'w'))
    assert metaN['complete'] and metaN['variant'] == 'newton' and metaN['data']['train'] == 'train'
    with pytest.raises(RuntimeError):                                          # an exact net in a Newton loop
        DD.generate(root, 'train_loop', 'toyA', 'newton', os.path.join(models, 'n2_g7'))
    B = [r for r in R0 if 'xN' in r]
    print('(d) ordering refusals OK; toy chain data -> train -> validate -> loop data -> loop train OK; one base set, '
          'both targets (%d records, %d with x_N, d recompute %.1e; kinds %s)' % (
              len(R0), len(B), max(float(b['d_recompute_rel']) for b in B), m0['candidates_by_kind']))
    shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ (e) the families
def test_e_family_cases_reproduce_p3():
    """a family point's case JSON = the validated base case with only the IC and the conductivity changed; at the base
    parameters the P3 string builders reproduce the stored P3 case's IC strings exactly (L008); round 3: the design is a
    Latin hypercube in the dimensionless numbers (one point per bin of every variable, inside the ranges), the val points
    inside the train range, the dimensionless numbers recovered from the parameters, 6 + 2 points per family"""
    from ml3d.g7 import families as Fm
    for fam in ('KH', 'TGV', 'SLABp'):
        c, n, _ = Fm._base_files(fam)
        s_ = Fm.ic_strings(fam, Fm.FAMILIES[fam]['base_params'])
        for k in ('rho', 'u', 'v', 'w', 'p'):
            assert s_[k] == c['initial_condition'][k], (fam, k)
    for fam, F_ in Fm.FAMILIES.items():
        X = Fm._lhs(Fm.N_TRAIN, len(F_['design']), F_['seed'])
        for j in range(X.shape[1]):                       # one point per bin of every design variable
            assert sorted(np.floor(X[:, j] * Fm.N_TRAIN).astype(int)) == list(range(Fm.N_TRAIN))
        Dz = Fm.design(fam)
        assert len(Dz['train']) == Fm.N_TRAIN and len(Dz['val']) == Fm.N_VAL
        for p_, nb in Dz['train'] + Dz['val']:
            for nm, lo, hi, kd in F_['design']:
                v = nb[nm] if nm in nb else p_[nm]
                assert lo * (1 - 1e-12) <= v <= hi * (1 + 1e-12), (fam, nm, v)
            assert Fm.numbers(fam, p_) == nb
        for p_, _ in Dz['val']:
            for k in F_['params']:
                lo, hi = min(t[k] for t, _ in Dz['train']), max(t[k] for t, _ in Dz['train'])
                assert lo < p_[k] < hi, (fam, k, p_[k], lo, hi)
        c, n = Fm.case_json(fam, Dz['val'][0][0])
        b, nb_, _ = Fm._base_files(fam)
        assert n == nb_
        diff = sorted(k for k in c if c[k] != b[k])
        assert set(diff) <= {'initial_condition', 'material_properties', 'general'}, diff
        assert {k for k in c['material_properties'] if c['material_properties'][k] != b['material_properties'][k]} <= {'transport'}
    assert len(Fm.points('train')) == 4 * Fm.N_TRAIN and len(Fm.points('val')) == 4 * Fm.N_VAL
    assert not set(q for q, _, _ in Fm.points('train')) & set(q for q, _, _ in Fm.points('val'))
    assert not set(q for q, _, _ in Fm.points('train') + Fm.points('val')) & set(D.TEST_CASES)


def test_e_family_real_wiring():
    """the real data step on a real family point (JAX-Fluids context, the first Taylor-Green val point) at 8^3 with the
    smoke cap (2 formula steps), from t = 0 (no spin-up), under the default data rule (g7): context, plan, recorder, the
    independent full-Jacobian NK u*, the stratified draw, the Newton (full) target, the gate, the report"""
    import importlib
    os.environ['G7_N_GRID'] = '8'
    os.environ['G7_SMOKE'] = json.dumps({'max_steps': 2})
    from ml3d.g7 import families as Fm
    importlib.reload(Fm)
    pid = [q for q, f, _ in Fm.points('val') if f == 'TGV'][0]
    os.environ['G7_WIRING'] = json.dumps({'splits': {'train': {}, 'val': {pid: ['r0']}}})
    importlib.reload(D)
    try:
        assert D.DEFAULT_RULE == 'g7' and D.KEEP_REJECTED is True
        root = tempfile.mkdtemp()
        D.generate(root, 'val', pid, 'newton')
        ok, rep_ = D.check(root, 'val', 'newton', 'g7')
        m = json.load(open(os.path.join(root, 'n2_v3_3d_base', 'val', pid, 'r0', 'meta.json')))
        assert m['finished'], m['fail']
        assert m['t0'] == 0.0 and m['data_rule'] == 'g7' and m['solve_tol'] == '1e-12'
        assert ok, (rep_['problems'], m['stats'], m['n_candidates'], m['n_stored_steps'])
        rows = D.report(root, 'val', 'newton')
        assert rows and rows[0]['drawn'] == m['n_selected']
        recs = D.load_passes('val', root)
        assert recs and all(('ustar' in r) == bool(r['has_target']) for r in recs)
        assert any(r['has_target'] and r['ustar_start'] == 'predictor' for r in recs)
        print('(e) real family point %s at 8^3: tau %.3g, dt %.3g, %d steps, %d stored, %d candidates, %d drawn, '
              'kinds %s, NK its %s, vs accepted %.1e' % (pid, m['tau'], m['dt'], m['Nt'], m['n_stored_steps'], m['n_candidates'],
                                        m['n_selected'], m['candidates_by_kind'], m['stats']['nk_its'], m['stats']['vs_accepted_max']))
    finally:
        for k in ('G7_N_GRID', 'G7_SMOKE', 'G7_WIRING'):
            os.environ.pop(k, None)
        importlib.reload(Fm)
        importlib.reload(D)


def test_f_draw_thirds_and_record_set():
    """the per-run draw takes PER_RUN // 3 from each time third (shortfall redistributed); spec v4 1c: a rejected
    attempt's rows and a sub-step-fallback step's rows ARE records, flagged (accepted 0, reason, step_fallback)"""
    rng = np.random.default_rng(0)
    t = np.linspace(0.0, 1.0, 300, endpoint=False)
    k = np.tile(np.arange(10), 30)
    idx = D.draw_thirds(rng, k, t, 0.0, 1.0)
    th = [D.third_of(t[i], 0.0, 1.0) for i in idx]
    assert len(idx) == D.PER_RUN and [th.count(j) for j in range(3)] == [D.PER_RUN // 3] * 3
    assert np.all(k[idx] <= D.KMAX) and np.all(np.diff(idx) > 0)
    # each third is the 1-D rule: the same picks as data.draw (proven = the 1-D load_passes, test c) on that third, in
    # order, with the same generator state afterwards
    rA, rB = np.random.default_rng(7), np.random.default_rng(7)
    idxA = D.draw_thirds(rA, k, t, 0.0, 1.0)
    cand = np.nonzero(k <= D.KMAX)[0]
    thc = np.array([D.third_of(t[i], 0.0, 1.0) for i in cand])
    man = []
    for j in range(3):
        cj = cand[thc == j]
        man += list(cj[D.draw(rB, k[cj], D.PER_RUN // 3)])
    assert np.array_equal(idxA, np.sort(man)) and rA.bit_generator.state == rB.bit_generator.state
    # ruling d: the record weight is capped at 1 (divergent q > 1 weighs as q = 1)
    assert np.array_equal(T.record_weight([1e-4, 0.5, 1.0, 3.7]), np.array([1e-2, 0.5, 1.0, 1.0]))
    t2 = np.r_[np.full(2, 0.1), np.linspace(0.34, 0.99, 100)]           # third 0 has 2 candidates: its shortfall moves on
    idx2 = D.draw_thirds(np.random.default_rng(0), np.zeros(102, int), t2, 0.0, 1.0)
    assert len(idx2) == D.PER_RUN and {0, 1} <= set(idx2.tolist())
    d = tempfile.mkdtemp()
    try:
        R = D.Recorder(os.path.join(d, 'sp'), 5.0 / 3.0, 'g7')
        z = np.zeros((5, 2, 2, 2))
        row = lambda kk: dict(k=kk, u=z, dup=z, dup_prev=None if kk == 0 else z, kappa=z[0], rate=0.5, q_unc=0.5,
                              rho=0.5, Lfresh=1, placeholder=0, net_on=0, dx=[0.1] * 3)
        S = {kk: z for kk in D.HIST_KEYS}
        S['t'] = 0.0
        R.begin('main'); R.row(row(0)); R.row(row(1)); R.end(False, 'rate_gt1')           # rejected attempt
        R.begin('retry'); R.row(row(0)); R.end(True, 'stop')                              # accepted attempt
        R.confirm(S, {'u': z}, True, True, 0.01)
        assert len(R.k_all) == 3
        assert [(c['attempt'], c['accepted'], c['reason']) for c in R.cand] == [
            ('retry', 1, ''), ('main', 0, 'rate_gt1'), ('main', 0, 'rate_gt1')]
        R.begin('main'); R.row(row(0)); R.end(True, 'stop')
        R.confirm(S, {'u': z}, False, True, 0.01)                                         # step redone by sub-steps
        assert len(R.k_all) == 4 and R.cand[-1]['accepted'] == 0 and R.cand[-1]['step_fallback'] == 1
        R.sub_begin('fallback', z, 0.0, 0.001, z); R.sub_row(row(0)); R.sub_end(True, 'stop', z)
        R.confirm(S, {'u': z}, False, False, 0.01)                                        # not a stored step
        assert len(R.k_all) == 4 and R.n_skipped == 1
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_g_first_step_as_1d_g7():
    """Sanaa 27 Oct: the 3-D first-step allowance is removed.  A rejected FIRST step (e_prev None) is the 1-D g7 first step
    (HOI rhem3.py:951-956): one attempt from u_P with the rate fallback ON, then straight to the sub-step fallback -- no
    u_Q / u_H retry; a later step keeps rule 5 (main attempt, then the retry, then sub-steps)"""
    from ml3d.toy3d import ToyProb3D
    from integrators.scheme import rhem3 as R3
    P = ToyProb3D(N=4, kappa0=0.05)
    sch = R3.RHEM3(P, fields=P.fields(), rules='g7')
    h = 2.0 * P.h_explicit()
    S, _ = sch.start_ramp1d(P.u0, 0.0, h)
    assert S.get('e_prev') is None
    calls = []

    def reject(u0, st, Sd, setup, G, un, h_, tn1, theta, attempt, fb):
        calls.append((attempt, fb))
        raise R3._Reject('rate_gt1', 1, 2.0)
    sch._passes_g7 = reject
    S2, rec = sch.step(S, h)
    assert rec['kind'] == 'three_step_substep_fallback', rec.get('kind')
    assert calls == [('main', True)], calls                                  # one attempt, rate fallback ON
    assert sch.cnt.d['n_first_step_reject'] == 1 and sch.cnt.d['n_retry'] == 0 and sch.cnt.d['n_subfb'] == 1
    assert 'first step' in rec['fallback_reason']
    calls.clear()
    S3 = dict(S2, e_prev=1e-6)                                               # a non-first step: rule 5 still applies
    S4, rec2 = sch.step(S3, h)
    assert rec2['kind'] == 'three_step_substep_fallback'
    assert calls == [('main', False), ('retry', False)], calls
    assert sch.cnt.d['n_retry'] == 1 and sch.cnt.d['n_first_step_reject'] == 1 and sch.cnt.d['n_subfb'] == 2
    print('(g) first step: 1 attempt (fb on) -> sub-steps, no retry; later step: main -> retry -> sub-steps')


# ------------------------------------------------------------------------------------------------ (h) smoke 27083624
def test_h_fd_one_discriminates_and_is_positive():
    """smoke 27083624 fixes 1 + 3: data.fd_one gates the dL/du part of the full operator against its Richardson central
    FD (L re-formed at u +- eps v, Phi at u): (1) the wired full operator PASSES with e_L << tol and the frozen
    operator's error on that part is 1; (2) the same check with the dL terms switched off FAILS (L008: it can fail);
    (3) the FD step shrinks until u +- eps v keeps rho, p >= half their values (a near-zero-pressure cell); (4) no
    admissible step -> skipped, reported, no exception"""
    P, sch, S, h, e = _toy_point()
    u = S['u'] + 1e-3 * e
    r = D.fd_one(sch, S, h, np.asarray(u))
    assert r['ok'] and not r['skipped'] and r['n_shrink'] == 0, r
    assert r['e_L'] <= 1e-6 and r['L_size'] > 1e-6 and r['noise_L'] < 1e-3, r   # (e_L_frozen = 1 by construction)
    rows = r['rows']                                      # the plain central L-part converges at O(eps^2)
    assert 3.0 < rows[0]['Lpart_full'] / rows[1]['Lpart_full'] < 5.0, rows
    keep = sch._dLv
    sch._dLv = lambda u_, v_, w_: 0.0 * w_                # the dL/du term NOT wired: the check must fail
    try:
        r0 = D.fd_one(sch, S, h, np.asarray(u))
    finally:
        sch._dLv = keep
    assert not r0['ok'] and r0['e_L'] > 0.5 and r0['reason'].startswith('the dL/du part does not match its FD'), r0
    # (3) a cell at 1e-6 of the mean pressure: the base step would make p negative there -> shrunk, still finite
    un = np.array(u)
    ke = 0.5 * (un[1] ** 2 + un[2] ** 2 + un[3] ** 2) / un[0]
    p = (P.g_ - 1.0) * (un[4] - ke)
    un[4, 0, 0, 0] = ke[0, 0, 0] + 1e-6 * float(np.mean(p)) / (P.g_ - 1.0)
    v = np.random.default_rng(1).standard_normal(un.shape)    # the fd_one direction
    eps0 = D.FD_EPS_REL * (1.0 + float(P.norm(un))) / float(P.norm(v))

    def pmin(w):
        return float(((P.g_ - 1.0) * (w[4] - 0.5 * (w[1] ** 2 + w[2] ** 2 + w[3] ** 2) / w[0])).min())
    assert min(pmin(un + eps0 * v), pmin(un - eps0 * v)) < 0.0   # the old fixed step leaves the admissible set
    r3 = D.fd_one(sch, S, h, un)
    assert not r3['skipped'] and r3['n_shrink'] >= 1 and np.isfinite(r3['e_L']), r3
    # (4) nothing admissible: skipped, no exception
    adm = P.admissible
    P.admissible = lambda u_: False
    try:
        r4 = D.fd_one(sch, S, h, np.asarray(u))
    finally:
        P.admissible = adm
    assert r4['skipped'] and not r4['ok'] and 'admissible' in r4['reason'], r4
    print('(h) fd_one: e_L %.1e (frozen %.0f), dL off e_L %.2f -> FAIL; low-p cell: %d shrink(s), e_L %.1e; none '
          'admissible -> skipped' % (r['e_L'], r['e_L_frozen'], r0['e_L'], r3['n_shrink'], r3['e_L']))


WIR_H = {'splits': {'train': {'toyA': ['r0'], 'toyB': ['r0', 'r1']}},
         'toy': {'N': 4, 'cend_h': 8, 'M': [1.0, 1.5], 'n_dt': 2}}


def test_h_failed_run_keeps_the_chain():
    """smoke 27083624 fix 2: a NUMERICAL failure (LinAlgError, FloatingPointError) never crashes a run's process.
    In one record's target solve (u* or x_N) or in the FD check: that record / check only (no target key, counted;
    the check skipped).  Elsewhere in the draw / target stage: the run is recorded as failed (meta finished False, its
    drawn files removed, n_selected 0), the chain advances past it with the draw state UNCHANGED (a failed run draws
    nothing: 1-D load_passes), and the later runs of the load order run.  A non-numerical error (a refusal, a bug) is
    NOT swallowed: it propagates and nothing is recorded for that run.  A resumed job skips the runs in the chain"""
    import importlib
    os.environ['G7_WIRING'] = json.dumps(WIR_H)
    DD = importlib.reload(D)
    try:
        root = tempfile.mkdtemp()
        base = os.path.join(root, 'n2_v3_3d_base', 'train')
        # (0) a bug-type error in the target stage propagates; nothing recorded, the chain untouched
        us = DD.ustar_of

        def bug_ustar(*a, **k):
            raise KeyError('a bug (test)')
        DD.ustar_of = bug_ustar
        try:
            with pytest.raises(KeyError):
                DD.generate(root, 'train', 'toyA', 'picard')
        finally:
            DD.ustar_of = us
        assert DD.chain_load(root, 'train')['done'] == []
        assert not os.path.exists(os.path.join(base, 'toyA', 'r0', 'meta.json'))
        # (1) toyA/r0: the first record's u* solve hits a NaN in GMRES (no target for it, counted, cached as no root);
        # the in-run FD check raises LinAlgError (skipped, counted, the run goes on)
        calls = {'u': 0, 'n': 0, 'a': 0}

        def nan_ustar(*a, **k):
            calls['u'] += 1
            if calls['u'] == 1:
                raise np.linalg.LinAlgError('SVD did not converge in Linear Least Squares (test)')
            return us(*a, **k)
        fd = DD.fd_one

        def nan_fd(*a, **k):
            raise np.linalg.LinAlgError('SVD did not converge in Linear Least Squares (test, fd)')
        DD.ustar_of, DD.fd_one = nan_ustar, nan_fd
        try:
            DD.generate(root, 'train', 'toyA', 'picard')
        finally:
            DD.ustar_of, DD.fd_one = us, fd
        mA = json.load(open(os.path.join(base, 'toyA', 'r0', 'meta.json')))
        assert mA['finished'] and mA['stats']['target_error'] == 1 and mA['stats']['no_root'] >= 1, mA['stats']
        assert mA['fdcheck'] and all(x['skipped'] and 'LinAlgError' in x['reason'] for x in mA['fdcheck'])
        RA = DD.load_passes('train', root)
        bad = [r for r in RA if r.get('target_error')]
        assert bad and len({r['ctx_file'] for r in bad}) == 1      # one step equation failed: its drawn passes only
        assert all(not r['has_target'] and not any(k in r for k in DD.TARGET_KEYS) for r in bad)
        stA = mA['chain_state_after']
        # (2) toyB/r0: a numerical failure in the target stage AFTER the first record was written: the run fails,
        # its r_*.npz files are removed, the draw state is the one before the run
        au = DD.arrs_un

        def nan_late(*a, **k):
            calls['a'] += 1
            if calls['a'] == 2:
                raise FloatingPointError('overflow (test)')
            return au(*a, **k)
        ctx = DD.make_case('toyB', root)
        DD.arrs_un = nan_late
        try:
            DD.generate_run(root, 'train', 'toyB', 'r0', 0, 'picard', ctx=ctx)
        finally:
            DD.arrs_un = au
        assert calls['a'] == 2
        m0 = json.load(open(os.path.join(base, 'toyB', 'r0', 'meta.json')))
        assert m0['finished'] is False and m0['fail'].startswith('targets: FloatingPointError'), m0['fail']
        assert m0['n_selected'] == 0 and m0['stats']['drawn'] == 0 and m0['stats']['failed_in_targets'] == 1
        assert m0['chain_state_before'] == m0['chain_state_after'] == stA
        assert not [f for f in os.listdir(os.path.join(base, 'toyB', 'r0')) if f.startswith(('r_', 's_'))]
        assert m0['n_selected_sub'] == 0 and m0['stats_sub']['drawn'] == 0
        # (3) toyB/r1: the first Newton target hits a NaN in GMRES: that record has u* but no x_N; the run finishes
        nt = DD.newton_target

        def nan_newton(*a, **k):
            calls['n'] += 1
            if calls['n'] == 1:
                raise np.linalg.LinAlgError('SVD did not converge in Linear Least Squares (test)')
            return nt(*a, **k)
        DD.newton_target = nan_newton
        try:
            DD.generate_run(root, 'train', 'toyB', 'r1', 1, 'picard', ctx=ctx)
        finally:
            DD.newton_target = nt
        m1 = json.load(open(os.path.join(base, 'toyB', 'r1', 'meta.json')))
        assert m1['finished'] and m1['stats']['target_error'] == 1 and m1['stats']['newton_missing'] >= 1, m1['stats']
        assert m1['chain_state_before'] == stA             # the failed run drew nothing
        ch = DD.chain_load(root, 'train')
        assert ch['done'] == ['toyA/r0', 'toyB/r0', 'toyB/r1'], ch['done']
        ok, rep = DD.check(root, 'train', 'picard')
        assert rep['failed'] == 1 and rep['finished'] == 2 and rep['failed_runs'][0].startswith('toyB/r0'), rep
        assert not [x for x in rep['problems'] if x.startswith('chain')], rep['problems']
        fdc = DD.fdcheck(root, 'train')
        assert fdc['n_skipped'] >= 1 and not [x for x in fdc['records'] if (x['case'], x['rung']) == ('toyB', 'r0')], fdc
        R = DD.load_passes('train', root)
        assert not [r for r in R if r['case'] == 'toyB' and r['label'] == 'r0']
        assert any(r['has_target'] and 'xN' not in r for r in R if r['label'] == 'r1')
        assert all(('ustar' in r) == bool(r['has_target']) for r in R)
        DD.generate(root, 'train', 'toyB', 'picard')       # resumed: every run already in the chain is skipped
        assert DD.chain_load(root, 'train') == ch
        print('(h) a bug propagates (nothing recorded); NaN in one u* / x_N / the FD check -> that record / check only; '
              'a late FloatingPointError -> run failed, files removed, draw state unchanged; chain %s' % ch['done'])
    finally:
        os.environ.pop('G7_WIRING', None)
        importlib.reload(D)


def test_i_ndt_thirds_and_step_count():
    """n_dt FINAL (28 Oct, PLAN 1.3): every rung of the design holds >= MIN_STORED_PER_THIRD stored formula steps in each
    time third (the hot bump's top rung, ~7 steps at the probe's dt, is raised to 13: the first third held the ramp only);
    families.stored_per_third = the run's own count (data.third_of of t_step = (3 + i) dt, istep % n_dt), conservative only
    at a third's boundary"""
    from ml3d.g7 import families as Fm
    for Nt in range(4, 400, 7):
        for n_dt in (1, 2, 3, 7, 16):
            dt = 1.0 / Nt
            c = [0, 0, 0]
            t = 3.0 * dt                                     # march: the ramp ends at 3 dt, then t += dt per step
            for i in range(Nt - 3):
                if i % n_dt == 0:
                    c[D.third_of(t, 0.0, Nt * dt)] += 1
                t += dt
            f = Fm.stored_per_third(Nt, n_dt)
            assert all(a <= b for a, b in zip(f, c)) and sum(c) - sum(f) <= 2, (Nt, n_dt, f, c)
    # the design (PLAN 1.2 table, T_end and the provisional Nt of each rung): (family, T_end, Nt per rung) -> n_dt
    design = [('HOT', 0.0532, (40, 17, 7), (40, 17, 13), (1, 1, 1)), ('HOT', 0.612, (180, 126, 90), (180, 126, 90), (6, 4, 3)),
              ('HOT', 0.161, (41, 28, 20), (41, 28, 20), (1, 1, 1)), ('HOT', 0.093, (40, 17, 8), (40, 17, 13), (1, 1, 1)),
              ('KH', 2.27, (507, 355, 254), (507, 355, 254), (17, 12, 8)),
              ('TGV', 5.17, (723, 506, 361), (723, 506, 361), (16, 11, 8)),
              ('SLABp', 0.741, (66, 46, 33), (66, 46, 33), (1, 1, 1))]
    for fam, T, Nts, want_Nt, want_ndt in design:
        for Nt0, wN, wn in zip(Nts, want_Nt, want_ndt):
            Nt, n_dt, pt, N0 = Fm.rung_steps(fam, T, T / Nt0)
            assert (N0, Nt, n_dt) == (Nt0, wN, wn) and min(pt) >= Fm.MIN_STORED_PER_THIRD, (fam, Nt0, Nt, n_dt, pt)
    # the 12-step top rung would leave one formula step in the first third (t = 3 dt < T / 3 = 4 dt): raised
    assert Fm.stored_per_third(12, 1)[0] == 1 and Fm.stored_per_third(13, 1) == [2, 4, 4]
    print('(i) n_dt: HOT 1 (acoustic-limited 6/4/3), KH ~30 stored, TGV ~45, SLABp every step; HOT top rung Nt 7 -> 13')


def test_i_newton_gate_counts_three_step_only():
    """item 2 (28 Oct): a record without x_N because L was not at its iterate is a one-step pass; the one-step records are
    a separate draw (s_<j>.npz), outside the Newton gate; a one-step record in the training files is a problem; a g7
    three-step record without L at its iterate is a problem; the Newton gate's share is over THREE-STEP records only"""
    d = tempfile.mkdtemp()
    keep = (D.labels, D.runs, D.chain_path, D.read_row)
    import gzip
    for f_ in ('candidates.json.gz', 'steps.json.gz'):      # 28 Oct: the gate's placeholder rebuild reads a g7 run's
        with gzip.open(os.path.join(d, f_), 'wt') as fh:    # traces (empty here: these fake records have no pass 0)
            json.dump([], fh)
    try:
        z = np.zeros((5, 2, 2, 2))
        recs, subs = [], []
        def rec(kind, Lnot, ok, to=None):
            (recs if to is None else to).append(dict(u=z, dup=z, kappa=z[0], ustar=z, accepted=1, has_target=1, kind=kind,
                                                     newton_L_not_at_iterate=float(Lnot), newton_ok=float(ok),
                                                     d_recompute_rel=0.0))
        for _ in range(10):
            rec('one', 1, 0, subs)                           # sub-step passes, L at u0 / no refresh: no x_N
        rec('one', 0, 0, subs)
        for _ in range(9):
            rec('three', 0, 1)
        rec('three', 0, 0)                                   # 1 of 10 three-step: at the 10 % limit, passes
        m = dict(finished=True, n_selected=len(recs), n_selected_sub=len(subs), data_rule='g7', draw_rule=D.DRAW_RULE)
        D.labels = lambda split: [('P', 'r0', 0)]
        D.runs = lambda root, split, cases=None: [('P', 'r0', d, m)]
        D.chain_path = lambda root, split: os.path.join(d, 'chain.json')
        with open(os.path.join(d, 'chain.json'), 'w') as fh:
            json.dump({'done': ['P/r0']}, fh)
        D.read_row = lambda f: (recs if os.path.basename(f).startswith('r_') else subs)[int(os.path.basename(f)[2:-4])]
        ok, rep = D.check(d, 'val')
        assert ok, rep['problems']
        assert (rep['records'], rep['records_sub'], rep['with_target_three'], rep['newton_unconverged']) == (10, 11, 10, 1), rep
        rec('three', 0, 0)                                   # 2 of 11 > 10 %: STOP (counting the 11 sub-steps: 2 of 22 passed)
        m['n_selected'] = len(recs)
        ok, rep = D.check(d, 'val')
        assert not ok and any('three-step target records' in x for x in rep['problems']), rep['problems']
        recs.pop()
        rec('one', 1, 0)                                     # a sub-step record in the TRAINING files: a problem
        m['n_selected'] = len(recs)
        ok, rep = D.check(d, 'val')
        assert not ok and any('in the training draw' in x for x in rep['problems']), rep['problems']
        recs.pop()
        rec('three', 0, 1, subs)                             # a three-step record in the sub-step files: a problem
        m['n_selected_sub'] = len(subs)
        ok, rep = D.check(d, 'val')
        assert not ok and any('in the sub-step draw' in x for x in rep['problems']), rep['problems']
        subs.pop()
        m['n_selected_sub'] = len(subs)
        rec('three', 1, 0)                                   # a g7 three-step record without L at its iterate: a defect
        m['n_selected'] = len(recs)
        ok, rep = D.check(d, 'val')
        assert not ok and rep['newton_L_not_at_iterate_three'] == 1 and any('L not at its iterate' in x
                                                                            for x in rep['problems']), rep['problems']
        m['data_rule'] = 'tight'                             # the tight off switch: counted, not a problem
        ok, rep = D.check(d, 'val')
        assert ok and rep['newton_L_not_at_iterate_three'] == 1, rep['problems']
        m['draw_rule'] = None                                # a root drawn under the old all-candidate draw: refused
        ok, rep = D.check(d, 'val')
        assert not ok and any('draw rule' in x for x in rep['problems']), rep['problems']
    finally:
        D.labels, D.runs, D.chain_path, D.read_row = keep
        shutil.rmtree(d, ignore_errors=True)


def test_j_training_draw_is_original_dt_only():
    """28 Oct (supervisor, within ruling f): the 18-per-run training draw takes ORIGINAL-dt (three-step) candidates only;
    the sub-step candidates go to a separate capped draw (2 per third) with its own generator; with no sub-step candidate
    the training draw (picks and chained generator state) is exactly the earlier all-candidate draw_thirds"""
    t = np.linspace(0.0, 1.0, 300, endpoint=False)
    k = np.tile(np.arange(10), 30)
    # (1) no sub-steps: unchanged
    rA, rB = np.random.default_rng(3), np.random.default_rng(3)
    a, s_ = D.draw_run(rA, ['three'] * 300, k, t, 0.0, 1.0, 'P/r0')
    b = D.draw_thirds(rB, k, t, 0.0, 1.0)
    assert np.array_equal(a, b) and len(s_) == 0 and rA.bit_generator.state == rB.bit_generator.state
    # (2) sub-steps interleaved: never in the training draw; the training draw = draw_thirds over the three-step rows only
    rng0 = np.random.default_rng(5)
    kinds = list(np.where(rng0.random(300) < 0.7, 'one', 'three'))        # 70 % sub-step candidates (the r2 probe)
    p3 = np.array([i for i, x in enumerate(kinds) if x == 'three'])
    rA, rB = np.random.default_rng(3), np.random.default_rng(3)
    a, s_ = D.draw_run(rA, kinds, k, t, 0.0, 1.0, 'P/r0')
    assert all(kinds[i] == 'three' for i in a) and all(kinds[i] == 'one' for i in s_)
    assert np.array_equal(a, p3[D.draw_thirds(rB, k[p3], t[p3], 0.0, 1.0)]) and rA.bit_generator.state == rB.bit_generator.state
    assert len(a) == D.PER_RUN and [[D.third_of(t[i], 0.0, 1.0) for i in a].count(j) for j in range(3)] == [6, 6, 6]
    assert len(s_) == D.SUB_PER_RUN and [[D.third_of(t[i], 0.0, 1.0) for i in s_].count(j) for j in range(3)] == [2, 2, 2]
    a2, s2 = D.draw_run(np.random.default_rng(99), kinds, k, t, 0.0, 1.0, 'P/r0')
    assert np.array_equal(s_, s2)                        # the sub-step draw is per run, independent of the chain
    # (3) a third short of three-step candidates: what exists is taken, the shortfall recorded, no sub-step padding
    kinds3 = ['one' if ti < 1 / 3 else 'three' for ti in t]
    kinds3[5] = kinds3[16] = 'three'                     # 2 three-step candidates in third 0 (k 5, 6 <= KMAX)
    a, s_ = D.draw_run(np.random.default_rng(1), kinds3, k, t, 0.0, 1.0, 'P/r0')
    assert len(a) == D.PER_RUN and {5, 16} <= set(a.tolist()) and all(kinds3[i] == 'three' for i in a)
    tc, short = D.train_thirds(kinds3, k, t, 0.0, 1.0)
    assert tc[0] == 2 and short == [4, 0, 0]
    print('(j) training draw: three-step only (unchanged without sub-steps); sub-steps apart, 2 per third')
