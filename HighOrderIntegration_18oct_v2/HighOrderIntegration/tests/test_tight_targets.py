"""ML-1e tight targets (ML round 2, 19 Oct): (1) the regeneration never writes the source records (every file's sha256
and the folder listing unchanged; the new field lives only under the mirror root DATA_TIGHT); (2) the default target is
bit-identical (build(), load_for_training and the CLI take exactly the production path when target = u1); (3) the
pred_given hook replays the production step bit for bit (same state, same predictor -> the same u_1); (4) the tight
field is the converged fixed point and the loader attaches it / drops failed records / refuses a missing mirror;
(5) test groups are refused."""
import os, copy, json, shutil, tempfile, hashlib, contextlib, numpy as np
from HighOrderIntegration import paths
from HighOrderIntegration.equations import FAMILIES
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.linear.solvers import KrylovRational
from HighOrderIntegration.ml.training import datasets, tight_targets as TT, train_predictor as tp, train_predictor_jax as tpj

@contextlib.contextmanager
def _roots():
    tmp = tempfile.mkdtemp(prefix='hoi_tt_'); old = (paths.DATA, paths.DATA_TIGHT)
    paths.DATA, paths.DATA_TIGHT = os.path.join(tmp, 'data'), os.path.join(tmp, 'data_tight')
    try: yield tmp
    finally: paths.DATA, paths.DATA_TIGHT = old; shutil.rmtree(tmp, ignore_errors=True)

def _gen(split='train', fam='F1', kw=None, Nt=16):
    kw = dict(M=64) if kw is None else kw
    return datasets.generate_setting(fam, kw, [Nt], split, verbose=False)[0]

def _tree(d):
    out = {}
    for root, _, files in os.walk(d):
        for f in files:
            p = os.path.join(root, f); out[os.path.relpath(p, d)] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    return out

def test_regen_leaves_records_untouched_and_converges():
    with _roots():
        src = _gen(); before = _tree(paths.DATA); m = TT.regen_folder(src, verbose=False)
        assert _tree(paths.DATA) == before                                   # every source file byte-identical, no new file in data/
        out = TT.tight_dir_of(src); assert out.startswith(paths.DATA_TIGHT) and sorted(os.listdir(out)) == sorted([TT.NPZ, TT.META])
        z = np.load(os.path.join(out, TT.NPZ)); A = np.load(os.path.join(src, 'records.npz'))
        assert m['complete'] and m['nrecords'] == A['u1'].shape[0] == z['u1_tight'].shape[0] and m['n_ok'] == m['nrecords']
        assert m['src_records_sha256'] == hashlib.sha256(open(os.path.join(src, 'records.npz'), 'rb').read()).hexdigest()
        nu = 1.0 + np.linalg.norm(A['uP'], axis=1)
        assert np.all(z['tight_nd'] <= TT.TIGHT_TOL * nu)                    # the tight stop held on every record
        assert np.all(np.linalg.norm(z['u1_tight'] - A['u1'], axis=1) <= 1e-5 * np.linalg.norm(A['u1'], axis=1))   # same fixed point region
        assert np.isnan(z['e_prev'][0]) and np.all(np.isfinite(z['q_noise'][1:]))      # R16: the first record has no e_prev
        m2 = TT.regen_folder(src, verbose=False); assert m2['date'] == m['date'] and m2['wall'] == m['wall']   # resumable: skipped

def test_pred_given_replays_the_production_step_bit_for_bit():
    eq = FAMILIES['F1'](M=64); rec = []; s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec); dt = eq.T / 16
    s.hist = s.practical_start(0.0, eq.u0(), dt); t = s.hist[-1][0]; ncmp = 0
    for k in range(6):
        snap = copy.deepcopy(s); n0 = len(rec)
        u = s.step(t, dt); t += dt; s.hist.append((t, u)); s.hist = s.hist[-(s.nhist + 1):]
        if len(rec) == n0: continue
        snap.opts['pred_given'] = rec[-1]['uP']; snap.opts['record'] = None
        u2 = snap.step(t - dt, dt)
        assert np.array_equal(u, u2) and snap.e_prev == s.e_prev           # same state + same predictor -> identical u_1 and estimate
        ncmp += 1
    assert ncmp >= 5

def test_default_target_is_bit_identical():
    eq = FAMILIES['F1'](M=64); rec = []; s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec); s.advance(eq.u0(), eq.T / 12, eq.T, start='ramp')
    recs = [dict(r) for r in rec]; X0, Y0 = tp.build(recs); X1, Y1 = tp.build(recs, target='u1')
    assert all(np.array_equal(a, b) for a, b in zip(X0 + Y0, X1 + Y1))
    for r in recs: r['u1_tight'] = r['u1'] + 1.0
    X2, Y2 = tp.build(recs, target='u1_tight'); assert all(np.array_equal(a, b) for a, b in zip(X0, X2)) and not np.array_equal(Y0[0], Y2[0])
    # load_for_training with the default target calls iter_records exactly as before (no attach keyword reaches it)
    seen = []
    def fake(split, families=None, per_setting=None, keys=None, clean_records=True, select=None, stats=None, role='train'):
        seen.append(1); yield dict(kind='F1', M=64, N=16, label='x', split=split, _folder='/f', _idx=0)
    old = datasets.iter_records; datasets.iter_records = fake
    try:
        assert len(list(datasets.load_for_training('train')[0])) == 1 and len(list(datasets.load_for_training('train', max_records=1)[0])) == 1
    finally: datasets.iter_records = old
    assert 'target' not in tpj._cli(['p']) and tpj._cli(['p', '--target', 'u1_tight'])['target'] == 'u1_tight'
    assert REGISTRY['rHEM3'](eq).opts.get('pred_given') is None                     # off unless given (regeneration only)

def test_loader_attaches_drops_failed_and_refuses_missing():
    with _roots():
        src = _gen(); n = np.load(os.path.join(src, 'records.npz'))['u1'].shape[0]
        try: list(datasets.iter_records('train', attach='u1_tight')); raise AssertionError('missing mirror must raise')
        except FileNotFoundError: pass
        TT.regen_folder(src, verbose=False); p = os.path.join(TT.tight_dir_of(src), TT.NPZ)
        z = dict(np.load(p)); z['tight_ok'] = z['tight_ok'].copy(); z['tight_ok'][2] = False; np.savez_compressed(p, **z)
        st = {}; R = list(datasets.iter_records('train', attach='u1_tight', stats=st))
        assert len(R) <= n - 1 and st['records_dropped_tight'] == 1 and all(r['_idx'] != 2 for r in R)
        assert all(np.array_equal(r['u1_tight'], z['u1_tight'][r['_idx']]) for r in R)
        assert [r['_idx'] for r in datasets.iter_records('train')] == [r['_idx'] for r in datasets.iter_records('train', attach=None)]
        # review A2: the K selection is v2's (pass 1 without attach); failed tight records are dropped AFTER it
        for K in (5, n - 1):
            v2 = [r['_idx'] for r in datasets.load_for_training('train', max_records=K)[0]]
            it, info, _ = datasets.load_for_training('train', max_records=K, target='u1_tight'); RK = list(it)
            assert [r['_idx'] for r in RK] == [i for i in v2 if i != 2] and info['target'] == 'u1_tight' and all('u1_tight' in r for r in RK)
            assert info['n_dropped_tight'] == (2 in v2)
        # the noise table reads the same population (L001): every clean, tight-ok record with an e_prev, per (family, M, Nt)
        rows = TT.noise_table('train', write=False); assert len(rows) == 1 and rows[0]['n'] + rows[0]['n_no_eprev'] == n - 1
        rows = TT.noise_table('train', max_records=5, write=False); assert rows[0]['n'] + rows[0]['n_no_eprev'] == 5 - int(2 in [r['_idx'] for r in datasets.load_for_training('train', max_records=5)[0]])

def test_test_groups_refused():
    for sp in ('T1', 'T3', 'T6'):
        try: TT.check_split(sp); raise AssertionError(sp)
        except ValueError: pass
    try: TT.regen_folder(os.path.join('x', 'data', 'test', 'T1', 'F1', 'lab'), out_dir='y'); raise AssertionError('R3: out_dir must not skip the refusal')
    except ValueError: pass
    TT.check_split('train'); TT.check_split('val')

def test_registry_arm():
    assert 'SANAA5-ML-tight' in REGISTRY
