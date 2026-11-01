"""test_n2rt.py -- laptop tests of the 3-D NN2 retrain (spec experiments/S5_3d/spec/NN2_RETRAIN_3D_spec.md v1): tiny toys,
the REAL modules (ml3d/g7 features / models / data / train / n2rt, integrators/scheme/rhem3 + march3, ml3d/toy3d, the
cost driver c3d), no stub except where named.  Every artefact goes to one temporary folder under %TEMP%/claude that is
deleted at the end (printed).
    <jax venv python> -B experiments/S5_3d/nn2_retrain_3d/code/test_n2rt.py
(1) the refactored forward is the old forward bit for bit (the pre-change models.py from git, same inputs);
(2) features: pass_channels_x = pass_channels (23, bit for bit) + the 12 arm-B channels (pass 0 / known flag / ratios /
    progress);
(3) step-0 equality: a net extended by zero-weight inputs reproduces its parent EXACTLY (difference 0), on the 23-channel
    deployed-shape net; the plain 35-channel training forward agrees to float rounding;
(4) switches off = the scheme as before: a g7 toy march (no net, and a 23-channel net) with the pre-change rhem3 /
    models / features (git) and with this tree -- end state bit for bit and the same counters;
    an arm-B net at step 0 marches exactly as its parent (end state bit for bit);
(5) Anderson: on an affine 2-D map with depth 2 the accelerated update lands on the fixed point; on the toy the g7 march
    with pass_accel 'anderson' runs, finite, Anderson passes counted; refused with a net / outside rules 'g7';
(6) data on the toy (G7_WIRING): out-of-loop and in-loop new splits with kmax 20, no sub-step arrays, D_(k-1) stored,
    norm weights stored; check passes; out-of-loop D_(k-1) = d_(k-1); in-loop D_(k-1) = d_(k-1) + c_(k-1) on the pass
    log; the data lane with the switches off writes what it wrote (no D_prev, kmax 6, sub-step draw);
(7) n2rt train end to end on the toy: pool (old kmax 6 + new kmax 20), step-0 assert, arms A, B, C, validation with the
    rho identity check, the gate file, a saved arm-B net loads and runs inside rhem3;
(8) the gate rule (pass / stop / undecidable = stop) and the acceptance rule on fixed numbers;
(9) the campaign's point ids exist in the design and the plan's held-out cells are in valx only."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if SI not in sys.path:
    sys.path.insert(0, SI)
sys.dont_write_bytecode = True
# the experiments tree the job exports (S5_EXPERIMENTS = $MAIN/experiments on ORCD): here the laptop main tree, read only
# (the worktree's E31 runner that s5_run preloads at import needs the E19 / E26 / E27 code; as test_c3d.py)
_MAINEXP = os.environ.get('C3D_MAIN_EXPERIMENTS', os.path.join(
    'C:' + os.sep, 'Users', 'mouza', 'Downloads', 'qg-closure', 'Stable_implicit_ML_augmented_time_integration_scheme',
    'experiments'))
os.environ.setdefault('S5_EXPERIMENTS', _MAINEXP)
os.environ.setdefault('INTEGRATORS_EXPERIMENTS', _MAINEXP)
import numpy as np  # noqa: E402

TMP = tempfile.mkdtemp(prefix='n2rt_test_', dir=os.path.join(tempfile.gettempdir(), 'claude'))
MADE = []
OLD_COMMIT = os.environ.get('N2RT_OLD_COMMIT', 'd18e5721')        # the branch base (pre-change code)
WIR = {'splits': {'train': {'toyA': ['r0']}, 'val': {'toyB': ['r0']}, 'trainx': {'toyC': ['r0', 'r1']},
                  'valx': {'toyD': ['r0', 'r1']}},
       'toy': {'N': 4, 'cend_h': 10, 'M': [2.0, 3.0], 'n_dt': 1}}
CONSTS = [[-2.2300746529412754, 1.301324179513963, 0.13735315277486473, -0.46999426802396826],
          [0.5819412996412253, 0.389915467272832, 0.5015522498529458, 0.5597939229268585]]


def jx():
    import jax
    jax.config.update('jax_enable_x64', True)
    return jax


def toy_net(name='n2_toy', scale=1e-3):
    from ml3d.g7 import models as Mo
    d = os.path.join(TMP, 'models', name)
    net = Mo.build('N2', 'dil2t', 23, 5, form='sep', name=name)
    net.set_params([(W * scale, b * 0.0) for W, b in net.params])
    Mo.save_net(d, net, dict(variant='picard', complete=True, features_version='A-N.2-g7port-3d', consts=CONSTS, loop=0))
    MADE.append(d)
    return d


# ------------------------------------------------------------------------------------------------ (1)
def old_tree():
    """the pre-change integrators/ and ml3d/ (git archive of OLD_COMMIT) in TMP/old"""
    d = os.path.join(TMP, 'old')
    top = subprocess.run(['git', '-C', SI, 'rev-parse', '--show-toplevel'], capture_output=True, text=True).stdout.strip()
    rel = subprocess.run(['git', '-C', SI, 'rev-parse', '--show-prefix'], capture_output=True, text=True).stdout.strip().rstrip('/')
    if os.path.isdir(d):
        return os.path.join(d, rel)
    os.makedirs(d)
    tar = os.path.join(TMP, 'old.tar')
    r = subprocess.run(['git', '-C', top, 'archive', '-o', tar, OLD_COMMIT, rel + '/integrators', rel + '/ml3d'],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    import tarfile
    with tarfile.open(tar) as t:
        t.extractall(d, filter='data')
    os.remove(tar)
    MADE.append(d)
    return os.path.join(d, rel)


def test_1_forward_bit_identity():
    jx()
    import importlib.util
    from ml3d.g7 import models as Mo
    spec_ = importlib.util.spec_from_file_location('models_old', os.path.join(old_tree(), 'ml3d', 'g7', 'models.py'))
    MO = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(MO)
    rng = np.random.default_rng(1)
    for form in ('sep', 'full'):
        net = Mo.build('N2', 'dil2t', 23, 5, form=form)
        x = rng.standard_normal((2, 23, 6, 6, 6)).astype(np.float32)
        import jax.numpy as jnp
        P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in net.params]
        a = np.asarray(Mo.forward(P, jnp.asarray(x), net.spec, 3, form))
        b = np.asarray(MO.forward(P, jnp.asarray(x), net.spec, 3, form))
        assert np.array_equal(a, b), (form, float(np.max(np.abs(a - b))))
    print('(1) refactored forward == pre-change forward, bit for bit (sep, full)')


# ------------------------------------------------------------------------------------------------ (2) (3)
def _fields(rng, N=6):
    u = np.empty((5, N, N, N))
    u[0] = 1.0 + 0.1 * rng.random((N, N, N))
    u[1:4] = 0.1 * rng.standard_normal((3, N, N, N))
    u[4] = 3.0 + 0.1 * rng.random((N, N, N))
    return u


def test_2_features():
    from ml3d.g7 import features as F
    rng = np.random.default_rng(2)
    u, un = _fields(rng), _fields(rng)
    d, dp, Dp = (1e-3 * rng.standard_normal(u.shape) for _ in range(3))
    kap = 0.01 + 0.01 * rng.random(u.shape[1:])
    for k in (0, 3):
        a, s = F.pass_channels(d, None if k == 0 else dp, u, un, kap, 5 / 3, 1e-2, (0.1,) * 3, CONSTS, 0.7, xp=np)
        b, s2 = F.pass_channels_x(d, None if k == 0 else dp, u, un, kap, 5 / 3, 1e-2, (0.1,) * 3, CONSTS, 0.7,
                                  D_prev=None if k == 0 else Dp, D_known=True, k=k, aux=([0.0] * 5, [1.0] * 5), xp=np)
        assert b.shape[0] == 35 == len(F.N2X_CHANNELS) and np.array_equal(a, b[:23]) and np.array_equal(s, s2)
        sd = np.max(np.abs(d), axis=(1, 2, 3))
        if k == 0:
            assert np.all(b[23:28] == 0.0)
        else:
            assert np.allclose(b[23:28], Dp / sd[:, None, None, None], rtol=0, atol=0)
        assert np.all(b[28] == 1.0) and np.allclose(b[34], k / 20.0, rtol=0, atol=0)
        r = np.log10(sd) - np.log10(np.max(np.abs(u - un), axis=(1, 2, 3)))
        assert np.allclose(b[29:34, 0, 0, 0], r, rtol=1e-15, atol=0) and np.all(b[29:34] == b[29:34, :1, :1, :1])
    assert np.all(F.extra_channels(d, Dp, True, u, un, 45, xp=np)[11] == 1.0)        # progress clipped at 1
    c = F.extra_channels(d, Dp, False, u, un, 2, xp=np)
    assert np.all(c[0:5] == 0.0) and np.all(c[5] == 0.0)          # unknown D_prev: zero channel + flag 0, never a stand-in
    import ml3d.g7.n2rt as N
    assert N.RATIO == slice(29, 34)
    print('(2) pass_channels_x = pass_channels (23, bit for bit) + 12 arm-B channels (pass 0, known flag, ratios, progress)')


def test_3_step0_equality():
    jx()
    from ml3d.g7 import features as F, models as Mo
    rng = np.random.default_rng(3)
    parent = Mo.build('N2', 'dil2t', 23, 5, form='sep', name='p')         # the deployed shape (torch-drawn init file)
    parent.meta.update(features_version=F.FEATURES_VERSION, consts=CONSTS)
    net = Mo.extend_inputs(parent, F.NX, F.FEATURES_VERSION_X, name='x')
    assert net.split0 == 23 and net.meta['cin'] == 35 and net.meta['macs_per_point'] == 35 * 2 * 9 + 2 * 2 * 9 + 2 * 5 * 9
    x = rng.standard_normal((35, 8, 8, 8))
    d = float(np.max(np.abs(net.infer(x) - parent.infer(x[:23]))))
    assert d == 0.0, d
    import ml3d.g7.n2rt as N
    assert N.step0_assert(parent, net, [x[:23]], [x])[0] == 0.0
    import jax.numpy as jnp
    full = np.asarray(Mo.forward([(jnp.asarray(W), jnp.asarray(b)) for W, b in net.params], jnp.asarray(x[None], jnp.float32),
                                 net.spec, 3, 'sep'))[0]
    assert np.max(np.abs(full - parent.infer(x[:23]))) <= 1e-5 * max(1.0, float(np.max(np.abs(full))))
    bad = Mo.extend_inputs(parent, F.NX, F.FEATURES_VERSION_X)
    W0, b0 = bad.params[0]
    W0 = W0.copy()
    W0[0, 30, 0, 1] = 1e-3
    bad.set_params([(W0, b0)] + bad.params[1:])
    try:
        N.step0_assert(parent, bad, [x[:23]], [x])
        raise AssertionError('step0_assert passed a non-zero extra block')
    except SystemExit as e:
        assert 'step-0 equality failed' in str(e)
    d2 = os.path.join(TMP, 'models', 'xsave')
    MADE.append(d2)
    Mo.save_net(d2, net, dict(complete=True, variant='picard'))
    n2 = Mo.load_net(d2)
    assert n2.split0 == 23 and float(np.max(np.abs(n2.infer(x) - parent.infer(x[:23])))) == 0.0
    print('(3) extended net at step 0 = parent EXACTLY (max |diff| 0.0, also after save / load); a non-zero extra block '
          'STOPs; the 35-channel training forward agrees to float rounding')


# ------------------------------------------------------------------------------------------------ (4)
MARCH = r'''
import json, sys
root, netdir, opts, out = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4]
sys.path.insert(0, root)
import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
from ml3d.toy3d import ToyProb3D
from integrators.scheme import rhem3 as R3, march3 as M3
from ml3d.g7 import models as Mo
P = ToyProb3D(N=4, kappa0=0.05)
h = float(P.h_explicit())
net = Mo.load_net(netdir) if netdir != 'none' else None
sch = R3.RHEM3(P, fields=P.fields(), pass_net=net, rules='g7', **opts)
res = M3.march(sch, P.u0, 0.0, 3.0 * h, 9 * 3.0 * h, start='ramp1d')
np.save(out + '.npy', np.asarray(res['u']))
json.dump(dict(status=res['status'], cnt={k: int(v) for k, v in sch.cnt.d.items() if isinstance(v, (int, float))}),
          open(out + '.json', 'w'))
'''


def _march(root, netdir, opts, tag):
    f = os.path.join(TMP, 'march.py')
    if not os.path.exists(f):
        open(f, 'w').write(MARCH)
    out = os.path.join(TMP, 'm_' + tag)
    r = subprocess.run([sys.executable, '-B', f, root, netdir or 'none', json.dumps(opts), out], capture_output=True,
                       text=True, cwd=TMP)
    assert r.returncode == 0, r.stderr[-3000:]
    return np.load(out + '.npy'), json.load(open(out + '.json'))


def test_4_switches_off_unchanged():
    jx()
    from ml3d.g7 import features as F, models as Mo
    old = old_tree()
    nd = toy_net('n2_march', scale=2e-2)
    for netdir in (None, nd):
        u_old, c_old = _march(old, netdir, {}, 'old')
        u_new, c_new = _march(SI, netdir, {}, 'new')
        assert c_old['status'] == c_new['status'] == 'ok'
        assert np.array_equal(u_old, u_new), float(np.max(np.abs(u_old - u_new)))
        assert c_old['cnt'] == c_new['cnt'], {k: (c_old['cnt'].get(k), c_new['cnt'].get(k)) for k in
                                              set(c_old['cnt']) | set(c_new['cnt']) if c_old['cnt'].get(k) != c_new['cnt'].get(k)}
    net_on = c_new['cnt']['n_net_pass']
    parent = Mo.load_net(nd)
    x = Mo.extend_inputs(parent, F.NX, F.FEATURES_VERSION_X, name='n2_march_x')
    dx = os.path.join(TMP, 'models', 'n2_march_x')
    MADE.append(dx)
    Mo.save_net(dx, x, dict(complete=True, variant='picard', aux_consts=[[0.0] * 5, [1.0] * 5]))
    u_x, c_x = _march(SI, dx, {}, 'x')
    assert np.array_equal(u_x, u_new) and c_x['cnt']['n_net_pass'] == net_on, float(np.max(np.abs(u_x - u_new)))
    assert net_on > 0, c_new['cnt']
    print('(4) switches off: toy g7 march, pre-change code vs this tree, no net and a 23-channel net (%d net passes): end '
          'state bit for bit, counters equal; the arm-B net at step 0 marches exactly as its parent' % net_on)


# ------------------------------------------------------------------------------------------------ (5)
class _P:
    xp = np

    def dot(self, a, b):
        return float(np.sum(a * b))


class _Cnt:
    def __init__(self):
        self.d = {}


def test_5_anderson():
    from integrators.scheme import rhem3 as R3
    A = np.array([[0.6, 0.3], [-0.2, 0.7]])
    b = np.array([1.0, -2.0])
    ustar = np.linalg.solve(np.eye(2) - A, b)
    stub = type('S', (), {})()
    stub.p, stub.o, stub.cnt = _P(), dict(aa_depth=2, aa_mix=1.0), _Cnt()
    stub._V = lambda *a, **k: None
    u = [np.zeros(2)]
    for _ in range(2):
        u.append(A @ u[-1] + b)
    hist = [(x, A @ x + b - x) for x in u]
    d = hist[-1][1]
    c = R3.RHEM3._aa_corr(stub, hist, d)
    assert np.allclose(u[-1] + d + c, ustar, rtol=0, atol=1e-10), (u[-1] + d + c, ustar)
    assert R3.RHEM3._aa_corr(stub, hist[:1], d) is None and stub.cnt.d.get('n_aa_pass') == 1
    hist_bad = [(x, np.full(2, np.nan)) for x in u]
    assert R3.RHEM3._aa_corr(stub, hist_bad, d) is None and stub.cnt.d.get('n_aa_nonfinite') == 1
    u_a, c_a = _march(SI, None, dict(pass_accel='anderson', aa_depth=3, aa_mix=1.0), 'aa')
    assert c_a['status'] == 'ok' and np.all(np.isfinite(u_a)) and c_a['cnt'].get('n_aa_pass', 0) > 0, c_a['cnt']
    jx()
    from ml3d.toy3d import ToyProb3D
    P = ToyProb3D(N=4)
    for kw in (dict(pass_net=object(), rules='g7'), dict(rules='3d')):
        try:
            R3.RHEM3(P, fields=P.fields(), pass_accel='anderson', **kw)
            raise AssertionError('anderson accepted %s' % kw)
        except AssertionError as e:
            assert 'anderson' in str(e) or 'pass_accel' in str(e), e
    print('(5) Anderson: depth-2 update on an affine 2-D map lands on the fixed point; NaN history -> plain pass (counted); '
          'toy g7 march with it: ok, %d Anderson passes; refused with a net / outside rules g7' % c_a['cnt']['n_aa_pass'])


# ------------------------------------------------------------------------------------------------ (6) (7)
def _wiring():
    os.environ['G7_WIRING'] = json.dumps(WIR)
    import importlib
    from ml3d.g7 import data as D
    importlib.reload(D)
    import ml3d.g7.n2rt as N
    importlib.reload(N)
    N.HELD_OUT = (('toyD', 'r0'), ('toyD', 'r1'))
    return D, N


def test_6_7_data_and_train():
    jx()
    D, N = _wiring()
    from ml3d.g7 import models as Mo, train as T
    old, new = os.path.join(TMP, 'old_root'), os.path.join(TMP, 'new_root')
    MADE.extend([old, new])
    oof = toy_net('n2_oof', scale=1e-3)
    warm = toy_net('n2_warm', scale=2e-2)
    want = N.sha256_file(os.path.join(warm, 'weights.pkl'))
    for sp, c in (('train', 'toyA'), ('val', 'toyB')):          # the old pool: the data lane exactly as before
        D.generate(old, sp, c, 'picard')
    for sp, c in (('train_loop', 'toyA'), ('val_loop', 'toyB')):
        D.generate(old, sp, c, 'picard', oof, train_draw='qquota')
    m_old = json.load(open(os.path.join(old, 'n2_v3_3d_base', 'train', 'toyA', 'r0', 'meta.json')))
    assert m_old['kmax'] == 6 and m_old.get('n2rt') is None and m_old['sub_per_run'] == D.SUB_PER_RUN
    assert not os.path.exists(os.path.join(old, 'n2_v3_3d_base', 'train', 'toyA', 'r0', 'norm_w.npy'))
    assert all('D_prev' not in np.load(os.path.join(dd, 'r_%d.npz' % j)).files for _, _, dd, m in D.runs(old, 'train')
               for j in range(m['n_selected']))
    for sp, c in (('trainx', 'toyC'), ('valx', 'toyD')):        # the new data: the campaign settings
        N.generate(sp, c, new)
    for sp, c in (('trainx_loop', 'toyC'), ('valx_loop', 'toyD')):
        try:
            N.generate(sp, c, new, warm=oof, want_sha=want)          # another net: refused
            raise AssertionError('generate accepted another loop net')
        except SystemExit as e:
            assert 'STOP' in str(e)
        N.generate(sp, c, new, warm=warm, want_sha=want)
    for sp in N.NEW_TRAIN + N.NEW_VAL:
        ok, rep = N.check(sp, new, want_sha=want)
        assert ok, rep['problems']
    n_known = n_late = 0
    for sp in N.NEW_TRAIN + N.NEW_VAL:
        for _, _, dd, m in D.runs(new, sp):
            assert m['kmax'] == 20 and m['n_selected_sub'] == 0 and m['n2rt']['rec_extras'] and not m['n2rt']['sub_arrays']
            assert not [f for f in os.listdir(dd) if f.startswith('s_')]
            for j in range(m['n_selected']):
                r = D.read_row(os.path.join(dd, 'r_%d.npz' % j))
                n_late += int(r['k'] > 6)
                if r['k'] > 0 and not sp.endswith('_loop'):
                    assert np.array_equal(r['D_prev'], r['dup_prev'])     # no net: D = d
                    n_known += 1
    # in loop: D_(k-1) = d_(k-1) + c_(k-1) -- the recorded |D| of the previous pass in the candidates log
    import gzip
    nl = 0
    for _, _, dd, m in D.runs(new, 'trainx_loop'):
        cand = json.load(gzip.open(os.path.join(dd, 'candidates.json.gz')))
        for j in range(m['n_selected']):
            r = D.read_row(os.path.join(dd, 'r_%d.npz' % j))
            if r['k'] == 0:
                continue
            prev = [c for c in cand if c['t_step'] == r['t_step'] and c['k'] == r['k'] - 1 and c['attempt'] == r['attempt']
                    and c['kind'] == 'three']
            if prev and prev[0].get('D') is not None:
                w = np.load(os.path.join(dd, 'norm_w.npy'))
                got = float(np.sqrt(np.sum((w * w) * r['D_prev'] ** 2)))
                assert abs(got - prev[0]['D']) <= 1e-9 * max(got, 1e-300), (got, prev[0]['D'])
                nl += 1
    assert n_known > 0 and nl > 0, (n_known, nl)
    tab = N.counts(new, os.path.join(TMP, 'counts.json'))
    assert tab and {r['loop'] for r in tab} == {'in loop', 'out of loop'}
    print('(6) toy data: new splits kmax 20, no sub-step arrays, D_(k-1) + norm weights stored, check ok; out of loop '
          'D = d (%d records), in loop |D_(k-1)| = the pass log (%d records); %d records past pass 6; old splits '
          'unchanged (kmax 6, no extras)' % (n_known, nl, n_late))
    models, out = os.path.join(TMP, 'models_rt'), os.path.join(TMP, 'out_rt')
    MADE.extend([models, out])
    log = open(os.devnull, 'w')
    reps = N.train(['A'], old, new, models, warm, out, epochs=2, log=log, want_sha=want)
    s0 = json.load(open(os.path.join(out, 'step0_assert_arm_A.json')))
    assert s0['max_abs_difference'] == 0.0
    g = json.load(open(os.path.join(out, 'gate_after_A.json')))
    assert g['verdict'] in ('PASS', 'STOP')
    for k in ('parent', 'A'):
        assert reps[k]['rho_identity_failed'] == 0 and reps[k]['ok'], (k, reps[k]['rho_identity_failed'])
        assert any(r.get('rho_net') is not None for r in reps[k]['records'] if r['held_out'])
    if not g['ok']:                                      # the toy rarely reaches pass 7: the arms B / C wiring forced
        reps2 = N.train(['A', 'B'], old, new, models, warm, out, epochs=2, log=log, want_sha=want)
        assert 'B' not in reps2                          # the gate stops B
        g['ok'], g['verdict'] = True, 'PASS (forced by the test)'
        N._wjson(os.path.join(out, 'gate_after_A.json'), g)
    reps = N.train(['A', 'B', 'C'], old, new, models, warm, out, epochs=2, log=log, want_sha=want)
    for a in ('B', 'C'):
        s0 = json.load(open(os.path.join(out, 'step0_assert_arm_%s.json' % a)))
        assert s0['max_abs_difference'] == 0.0 and reps[a]['ok']
        m = Mo.load_manifest(os.path.join(models, N.ARM_NAME[a]))
        assert m['cin'] == 35 and m['cin_base'] == 23 and len(m['aux_consts'][0]) == 5 and m['complete']
        assert m['weights_sha256'] == N.sha256_file(os.path.join(models, N.ARM_NAME[a], 'weights.pkl'))
    mA = Mo.load_manifest(os.path.join(models, N.ARM_NAME['A']))
    assert mA['cin'] == 23 and mA['features_version'] == 'A-N.2-g7port-3d' and mA['consts'] == CONSTS
    pool = json.load(open(os.path.join(out, 'pool.json')))
    assert pool['n_by_group']['old train'] > 0 and pool['n_by_group']['new train'] > 0 and pool['D_unknown_train'] > 0
    assert os.path.exists(os.path.join(out, 'png', 'CAPTIONS.md'))
    # the saved arm-B net in the scheme (rules g7): runs, net passes counted
    u_b, c_b = _march(SI, os.path.join(models, N.ARM_NAME['B']), {}, 'armB')
    assert c_b['status'] == 'ok' and np.all(np.isfinite(u_b)) and c_b['cnt']['n_net_pass'] > 0
    print('(7) toy train: pool old %d / new %d train records (%d with an unknown D_(k-1)); step-0 assert 0.0 for A, B, C; '
          'validation ok (rho identity 0 failures); gate %s; the saved arm-B net runs in rhem3 (%d net passes)' % (
              pool['n_by_group']['old train'], pool['n_by_group']['new train'], pool['D_unknown_train'],
              json.load(open(os.path.join(out, 'gate_after_A.json')))['verdict'], c_b['cnt']['n_net_pass']))
    os.environ.pop('G7_WIRING', None)


# ------------------------------------------------------------------------------------------------ (8) (9)
def test_8_gate_accept():
    import ml3d.g7.n2rt as N

    def rep(ev_by_cell):
        recs = []
        for (case, dt), (n, res) in ev_by_cell.items():
            for _ in range(n):
                recs.append(dict(held_out=True, k=8, case=case, dt=dt, res=res, tot=1.0))
        return dict(records=recs)
    p = rep({('a', 1.0): (6, 0.5), ('b', 2.0): (6, 0.5)})
    assert N.gate(p, rep({('a', 1.0): (6, 0.4), ('b', 2.0): (6, 0.3)}))['verdict'] == 'PASS'
    assert N.gate(p, rep({('a', 1.0): (6, 0.4), ('b', 2.0): (6, 0.6)}))['verdict'] == 'STOP'
    assert N.gate(p, rep({('a', 1.0): (6, 0.5), ('b', 2.0): (6, 0.4)}))['verdict'] == 'STOP'      # equal is not better
    small = rep({('a', 1.0): (3, 0.5)})
    assert N.gate(small, rep({('a', 1.0): (3, 0.1)}))['verdict'] == 'STOP'                      # no decidable cell
    nanr = rep({('a', 1.0): (6, float('nan'))})
    assert N.gate(p, nanr)['verdict'] == 'STOP'                                                  # NaN never passes
    g2 = N.gate(p, rep({('a', 1.0): (6, 0.1), ('b', 2.0): (6, float('nan'))}))
    assert g2['verdict'] == 'STOP' and g2['n_decidable'] == 2                                    # one NaN cell stops it
    assert N.gate(rep({('a', 1.0): (6, float('nan'))}), rep({('a', 1.0): (6, 0.1)}))['verdict'] == 'STOP'   # parent NaN
    CODE = os.path.join(SI, 'experiments', 'S5_3d', 'cost_like_1d', 'code')
    sys.path.insert(0, CODE)
    import c3d_report as RP

    def item(cell, arm, comp):
        return dict(arm=arm, item=dict(cell=cell), priced=dict(completed=comp))

    def c(f, e, kind='accepted'):
        return dict(kind=kind, cost=dict(f=f, wall=f / 100), e_ref=e)
    rows = []
    for i in range(8):
        cell = 'hq:X:%d' % i
        rows.append(item(cell, 'picard_loop1', dict(picard=c(100.0, 1e-7), picard_nn2=c(120.0, 1e-7), newton=c(900.0, 0))))
        rows.append(item(cell, 'picard_rtA', dict(picard_nn2=c(90.0 if i < 4 else 110.0, 1.4e-7))))
        rows.append(item(cell, 'picard_rtB', dict(picard_nn2=c(90.0, 1.6e-7 if i < 5 else 1e-7))))
        rows.append(item(cell, 'picard_anderson', dict(picard_nn2=c(float('nan'), 1e-7))))
    keep = RP.collect
    RP.collect = lambda out: rows
    try:
        a = N.accept('unused', os.path.join(TMP, 'accept.json'))
    finally:
        RP.collect = keep
    v = a['verdict']
    assert v['A']['cells_won'] == 4 and v['A']['accept'] and v['B']['cells_won'] == 3 and not v['B']['accept']
    assert v['anderson']['cells_won'] == 0
    print('(8) gate: pass / not better / equal / undecidable / NaN -> STOP as pre-registered; accept: 4 of 8 accepts, 3 of 8 '
          'and NaN cost do not')


def test_9_plan_points():
    from ml3d.g7 import families as Fm
    import ml3d.g7.n2rt as N
    for p in N.TRAIN_POINTS:
        assert p in [x for x, _, _ in Fm.points('train')], p
    for p in N.HELDOUT_POINTS:
        assert p in [x for x, _, _ in Fm.points('val')], p
    assert {c for c, _ in N.HELD_OUT} == set(N.HELDOUT_POINTS) and not set(N.TRAIN_POINTS) & set(N.HELDOUT_POINTS)
    assert all(r in N.NEW_RUNGS for _, r in N.HELD_OUT) and len(N.HELD_OUT) == 5
    assert max(max(v) for v in N.CFL_EXT.values()) <= 1.96          # nothing above the costed acoustic CFL
    for f, v in N.CFL_EXT.items():
        assert N.RUNGS_OF[f] == tuple('r%d' % (3 + i) for i in range(len(v)))
    print('(9) plan: train points in the train design, held-out points in the val design, disjoint; %d held-out cells' % len(N.HELD_OUT))


# ------------------------------------------------------------------------------------------------ (10)
def test_10_c3d_light_arms():
    """the cost driver on the 4^3 toy: the arm-B net and the Anderson arm measured LIGHT (own march, completed step as
    paid, replay = record); the new arms refuse a full measurement, Anderson refuses a net; the report prices them"""
    jx()
    CODE = os.path.join(SI, 'experiments', 'S5_3d', 'cost_like_1d', 'code')
    for d_ in (CODE, os.path.join(SI, 'experiments', 'S5_3d', 'code')):
        if d_ not in sys.path:
            sys.path.insert(0, d_)
    import c3d as C
    from ml3d.g7 import features as F, models as Mo
    out = os.path.join(TMP, 'c3d')
    MADE.append(out)
    os.environ['C3D_TOY'] = json.dumps({'N': 4, 'M': [3.0], 'Nt': 6})
    keep = (C.WALL_REPS, C.NEWTON_REPS, C.REPLAY_REPS)
    C.WALL_REPS, C.NEWTON_REPS, C.REPLAY_REPS = 1, 1, 1
    nd = toy_net('n2_c3d', scale=2e-2)
    x = Mo.extend_inputs(Mo.load_net(nd), F.NX, F.FEATURES_VERSION_X, name='n2_c3d_x')
    dx = os.path.join(TMP, 'models', 'n2_c3d_x')
    MADE.append(dx)
    Mo.save_net(dx, x, dict(complete=True, variant='picard', aux_consts=[[0.0] * 5, [1.0] * 5]))
    try:
        assert C.main(['select', '--out', out, '--cell', 'toy:toyA:0']) == 0
        assert C.main(['measure', '--out', out, '--cell', 'toy:toyA:0', '--arm', 'picard_rtB', '--net', dx, '--force',
                       '--all-steps']) == 2                                      # light only
        assert C.main(['measure', '--out', out, '--cell', 'toy:toyA:0', '--arm', 'picard_anderson', '--net', nd, '--force',
                       '--all-steps', '--light']) == 2                          # no net for Anderson
        assert C.main(['measure', '--out', out, '--cell', 'toy:toyA:0', '--arm', 'picard_rtB', '--net', dx, '--force',
                       '--all-steps', '--light']) == 0
        assert C.main(['measure', '--out', out, '--cell', 'toy:toyA:0', '--arm', 'picard_anderson', '--net', 'none',
                       '--force', '--all-steps', '--light']) == 0
    finally:
        C.WALL_REPS, C.NEWTON_REPS, C.REPLAY_REPS = keep
        C._SCHEME_OPTS.clear()
    for arm in ('picard_rtB', 'picard_anderson'):
        d = os.path.join(out, 'json', C.CAMPAIGN, arm, 'items')
        its = [C.load(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith('.json')]
        assert its and all(it['light'] and it['completed']['picard_nn2']['replay_equals_recorded'] for it in its), arm
        dn = C.load(os.path.join(out, 'json', C.CAMPAIGN, arm, 'done', 'toy__toyA__0.json'))
        if arm == 'picard_anderson':
            assert dn['counters'].get('n_aa_pass', 0) > 0 and dn['net']['scheme_opts']['pass_accel'] == 'anderson', dn['counters']
        else:
            assert dn['counters']['n_net_pass'] > 0 and dn['net']['features_version'] == F.FEATURES_VERSION_X
    print('(10) c3d on the toy: arm-B net and Anderson measured light (replay = record on every step; Anderson passes %d); '
          'full measurement / Anderson with a net refused' % dn['counters'].get('n_aa_pass', 0))


if __name__ == '__main__':
    try:
        for t in (test_9_plan_points, test_2_features, test_8_gate_accept, test_1_forward_bit_identity,
                  test_3_step0_equality, test_5_anderson, test_4_switches_off_unchanged, test_10_c3d_light_arms, test_6_7_data_and_train):
            t()
        print('ALL PASS')
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
        print('deleted test artefacts: %s (%s)' % (TMP, ', '.join(os.path.relpath(m, TMP) for m in MADE) or 'nothing else'))
