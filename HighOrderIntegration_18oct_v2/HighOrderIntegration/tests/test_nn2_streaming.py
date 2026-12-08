"""tests/test_nn2_streaming.py — job 1904085 (26 Oct): train A / B SIGKILLed at 1.93 TB. Machine checks of the fix, real modules:
  - io/records.read_records holds O(data), not O(n data) (the n^2 retention bug) -- THE regression check;
  - fastnet.FastDil2t == ml.models Conv1dP net (float64 to round-off, float32 to 1e-5);
  - float64 shards are bit for bit train.build's (X, Y, W, skip flags), and the old in-memory loader and the shards give bit-for-bit
    identical per-record losses and batch gradients with the OLD net;
  - end to end on REAL records (the 1904080 F6 base records -> sample.py -> shards -> stream.train A and B -> load_model ->
    evaluate --shards), workers 1 == workers 2, checkpoint resume == uninterrupted run (bit for bit), memory guard, low-q cap,
    shard reuse / refusal / resume."""
import os, sys, json, shutil, tracemalloc, numpy as np, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from HighOrderIntegration import paths
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.linear.solvers import KrylovRational
from HighOrderIntegration.equations.burgers import BurgersConduction1D
from HighOrderIntegration.io.records import write_records, read_records
from HighOrderIntegration.ml.nn2 import sample, shards as SH, stream, train as T, features as F, evaluate as EV
from HighOrderIntegration.ml.nn2.fastnet import FastDil2t

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures_nn2_nonfinite_1904080', 'F6')

def test_read_records_memory_is_O_data(tmp_path):
    """machine check (incident 1904085): the records of one setting hold ~1x their bytes (was n x: 200 records -> 200x)"""
    rng = np.random.default_rng(0); n, M = 120, 512; keys = ('u', 'd', 'cstar', 'un', 'kappa', 'a', 'D_prev', 'd_prev')
    write_records(str(tmp_path / 's'), [dict({k: rng.standard_normal(M) for k in keys}, h=0.1, step=i) for i in range(n)], dict(record_fields={}))
    tracemalloc.start(); R, _ = read_records(str(tmp_path / 's')); held, _ = tracemalloc.get_traced_memory(); tracemalloc.stop()
    data = n * M * 8 * len(keys); assert held < 1.5 * data, f'read_records holds {held / data:.1f} x the data'
    assert R[0]['u'].base is R[1]['u'].base and np.array_equal(R[7]['d'], np.load(str(tmp_path / 's' / 'records.npz'))['d'][7])

def test_fastnet_matches_conv1dp():
    rng = np.random.default_rng(1)
    for cin in (7, 10):
        net = T.make_net(cin, 4, np.random.default_rng(0)); X = rng.standard_normal((5, cin, 96)); Y = rng.standard_normal((5, 1, 96))
        o1 = net.forward(X); net.backward(2 * (o1 - Y) / 5); g1 = net.grads()
        for comp, tol in (('float64', 1e-12), ('float32', 2e-5)):
            f = FastDil2t(net.params(), comp); o2 = f.forward(X).astype(float); g2 = f.backward(2 * (o2 - Y) / 5)
            assert np.abs(o2 - o1).max() <= tol * np.abs(o1).max()
            assert all(np.abs(a - b).max() <= tol * max(np.abs(b).max(), 1e-30) for a, b in zip(g2, g1))

# ------------------------------------------------------------------ a small REAL record set ----
@pytest.fixture(scope='module')
def realset(tmp_path_factory):
    """sampled records: the real F6 base setting (mseas, job 1904080 fixture) for train, a real rHEM3 F3 run for train and val;
    the F6 setting is also copied under F1 / F2 (low-q families) to exercise the cap"""
    W = tmp_path_factory.mktemp('real'); samp = W / 'sampled'
    lab = os.listdir(FIX)[0]; d = sample.generate_setting(os.path.join(FIX, lab), 'train', per_step=6, root=str(samp), verbose=False)
    eq = BurgersConduction1D(M=64, case='smooth', kappa0=0.1, T=0.5); rec = []
    s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec); s.advance(eq.u0(), eq.T / 12, eq.T, start='ramp')
    base = W / 'base'
    for sp, sl in (('train', slice(0, 7)), ('val', slice(7, 12))):
        lb = f'F3_burgers_test_{sp}'; write_records(str(base / sp / 'F3' / lb), rec[sl], dict(label=lb, family='F3', split=sp, kwargs=dict(M=64, case='smooth', kappa0=0.1, T=0.5),
                    Nt=12, M=64, scheme='rHEM3', finished=True, fail='', n_step_records=len(rec[sl]), record_fields=dict(kind='F3', N=12, label=lb)))
        sample.generate_setting(str(base / sp / 'F3' / lb), sp, per_step=6, root=str(samp), verbose=False)
    for fam in ('F1', 'F2'): shutil.copytree(d, samp / 'train' / fam / f'{fam}_copy')
    sh = W / 'shards'
    for sp in ('train', 'val'): SH.build(sp, str(samp), str(sh), workers=1, verbose=False)
    sh64 = W / 'shards64'
    for sp in ('train', 'val'): SH.build(sp, str(samp), str(sh64), workers=2, dtype='float64', verbose=False)
    return dict(W=W, samp=str(samp), sh=str(sh), sh64=str(sh64))

def _old_arrays(samp, split, design):
    recs = sample.load(split, root=samp); X, Y, Wt, M = T.build(recs, design, False); return recs, X, Y, Wt

def test_shards_float64_bitwise_equal_to_build(realset):
    for split in ('train', 'val'):
        S, P = SH.open_split(realset['sh64'], split)
        for r in P['settings']:
            recs, _ = read_records(os.path.join(realset['samp'], split, r['family'], r['label']))
            Xs, Ys, m = S[r['n']]; sl = np.asarray(r['slots'])
            for rec, slot in zip(recs, sl):
                ch, s, y = F.build(rec, 'B', False); ny2 = float(np.sum(y ** 2))
                assert np.array_equal(Xs[slot], ch) and np.array_equal(Ys[slot][0], y) and m['w'][slot] == 1.0 / ny2
                chA, _, _ = F.build(rec, 'A', False); assert np.array_equal(Xs[slot][:7], chA) and bool(m['okA'][slot]) == bool(np.isfinite(chA).all() and ny2 > 0)

def test_old_loader_and_shards_give_bit_identical_losses_and_gradients(realset):
    """same records, same OLD net (ml.models Conv1dP): per-record loss terms and one batch gradient, bit for bit"""
    for design in ('A', 'B'):
        recs, X, Y, Wt = _old_arrays(realset['samp'], 'train', design); S, P = SH.open_split(realset['sh64'], 'train')
        cin = F.n_channels(design); net = T.make_net(cin, 4, np.random.default_rng(3))
        key = lambda x: x.tobytes()
        old = {}
        for x, y, w in zip(X, Y, Wt): old.setdefault(key(x[:cin]), []).append((x, y, w))      # F1 / F2 hold copies of the F6 setting
        old = {k: v[0] for k, v in old.items()}; nold = len(X)
        new = []
        for n, (Xs, Ys, m) in S.items():
            ok = m['okA' if design == 'A' else 'okB']
            for i in np.flatnonzero(ok): new.append((np.asarray(Xs[i, :cin]), np.asarray(Ys[i]), float(m['w'][i])))
        assert len(new) == nold and {key(x) for x, _, _ in new} == set(old)
        for x, y, w in new[:40]:
            xo, yo, wo = old[key(x)]
            lo = wo * np.sum((net.forward(xo[None]) - yo[None]) ** 2); ln = w * np.sum((net.forward(x[None]) - y[None]) ** 2)
            assert lo == ln
        batch = new[:8]; xs = np.array([b[0] for b in batch]); ys = np.array([b[1] for b in batch]); ws = np.array([b[2] for b in batch])
        xo = np.array([old[key(b[0])][0] for b in batch]); yo = np.array([old[key(b[0])][1] for b in batch]); wo = np.array([old[key(b[0])][2] for b in batch])
        out = net.forward(xo); net.backward(2.0 * wo[:, None, None] * (out - yo) / 8); go = [g.copy() for g in net.grads()]
        out = net.forward(xs); net.backward(2.0 * ws[:, None, None] * (out - ys) / 8); gn = net.grads()
        assert all(np.array_equal(a, b) for a, b in zip(go, gn))

def test_stream_train_end_to_end_real_records(realset, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'MODELS', str(tmp_path / 'models'))
    res = {}
    for design in ('A', 'B'):
        for wk in (1, 2):
            name = f'nn2_t{design}_w{wk}'
            net, tab = stream.train(name, realset['sh'], design, width=2, epochs=3, workers=wk, compute='float64', out_dir=str(tmp_path / name))
            m, meta = T.load_model(name); man = json.load(open(os.path.join(paths.MODELS, name, 'manifest.json')))
            assert meta['design'] == design and man['velocity_convention'] == 'transport_speed' and man['epochs_run'] == 3
            assert os.path.exists(tmp_path / name / 'training_curve.csv'); res[(design, wk)] = [p.copy() for p in m.params()]
        assert all(np.abs(a - b).max() <= 1e-10 * max(np.abs(b).max(), 1e-30) for a, b in zip(res[(design, 1)], res[(design, 2)]))
    out = EV.main(['nn2_tA_w1', 'nn2_tB_w1'], 'sampled:val', shards=realset['sh'], model_dirs={'nn2_tA_w1': str(tmp_path / 'evA'), 'nn2_tB_w1': str(tmp_path / 'evB')})
    old = EV.main(['nn2_tA_w1'], 'sampled:val', sampled_root=realset['samp'], out_dir=str(tmp_path / 'evold'))
    a, b = out['nn2_tA_w1']['tables']['overall'], old['nn2_tA_w1']['tables']['overall']
    assert a['n'] == b['n'] and abs(a['median'] - b['median']) <= 1e-5 * abs(b['median'])           # float32 storage only
    assert os.path.exists(tmp_path / 'evA' / 'evaluation_sampled_val.json')

def test_checkpoint_resume_is_bit_for_bit(realset, tmp_path, monkeypatch):
    def run(models, ck, split_run):
        monkeypatch.setattr(paths, 'MODELS', str(models))
        if split_run:
            assert stream.train('nn2_ck', realset['sh'], 'A', width=2, epochs=3, compute='float64', checkpoint=str(ck), max_epochs_this_run=2) == (None, None)
        stream.train('nn2_ck', realset['sh'], 'A', width=2, epochs=3, compute='float64', checkpoint=str(ck))
        return [p.copy() for p in T.load_model('nn2_ck')[0].params()]
    p1 = run(tmp_path / 'm1', tmp_path / 'c1.pkl', False); p2 = run(tmp_path / 'm2', tmp_path / 'c2.pkl', True)
    assert all(np.array_equal(a, b) for a, b in zip(p1, p2))

def test_memory_guard_and_low_q_cap(realset):
    with pytest.raises(SystemExit, match='MEMORY GUARD'): stream.Trainer(realset['sh'], 'A', mem_frac=1e-12)
    Tr = stream.Trainer(realset['sh'], 'A', low_q_cap='mean_high'); c = Tr.cap_info
    hi = [f for f in c['usable_records'] if f not in ('F1', 'F2')]; cap = int(np.mean([c['usable_records'][f] for f in hi]))
    assert c['cap_records'] == cap and all(abs(c['keep_probability'][f] - min(1.0, cap / c['usable_records'][f])) < 1e-12 for f in ('F1', 'F2'))
    Tr.close(); Tr = stream.Trainer(realset['sh'], 'A', low_q_cap=1)
    n = [sum(1 for nn, rows, w in Tr.epoch_batches() for r in rows if Tr.tr[nn][2]['fam'][r] == Tr.fams.index('F1')) for _ in range(5)]
    assert max(n) <= 6 and sum(n) <= 15        # ~1 record per epoch on average, a fresh draw each epoch
    Tr.close()

def test_shards_reuse_refuse_and_resume(realset, tmp_path):
    out = str(tmp_path / 'sh'); SH.build('train', realset['samp'], out, verbose=False)
    st = os.stat(os.path.join(out, 'train', 'plan.json')).st_mtime_ns; P = SH.build('train', realset['samp'], out, verbose=False)
    assert os.stat(os.path.join(out, 'train', 'plan.json')).st_mtime_ns == st                      # COMPLETE + same sha: untouched
    X0 = np.array(SH.open_split(out, 'train')[0][64][0])
    os.remove(os.path.join(out, 'train', 'COMPLETE')); lines = open(os.path.join(out, 'train', 'done.txt')).read().split()
    open(os.path.join(out, 'train', 'done.txt'), 'w').write('\n'.join(lines[:1]) + '\n'); SH.build('train', realset['samp'], out, verbose=False)
    assert os.path.exists(os.path.join(out, 'train', 'COMPLETE')) and np.array_equal(np.array(SH.open_split(out, 'train')[0][64][0]), X0)
    samp2 = str(tmp_path / 'samp2'); shutil.copytree(realset['samp'], samp2)
    mp = os.path.join(samp2, 'train', 'F1', 'F1_copy', 'meta.json'); m = json.load(open(mp)); m['note'] = 'changed'; json.dump(m, open(mp, 'w'))
    with pytest.raises(SystemExit, match='other records'): SH.build('train', samp2, out, verbose=False)
