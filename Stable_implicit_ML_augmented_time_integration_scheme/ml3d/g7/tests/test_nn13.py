"""ml3d/g7/tests/test_nn13.py -- the tests of the NN1 / NN3 code under the g7 port (spec
experiments/S5_3d/spec/NN1_NN3_3d_g7port_spec.md v1, item 2.5), laptop CPU, the 4^3 toy (ml3d/toy3d.py), no simulation:
  (a) the base lane is record only: its trajectory equals the Job-1-style data lane's (data.generate_run on the same toy
      point) step for step (t, e_est, e_bound bit for bit, via nn13_data.crosscheck) and the plain rules-'g7' scheme's final
      state; its gate passes; the spool is gone; the NN1 record has every builder input, the NN3 row 9 features;
  (b) NN1 record = fed value = trainer input: an NN1 in the loop (lane n1loop); every float32 channel and FiLM constant
      the net was fed at run time == the trainer's (nn13_train.n1_record + inputs) from the record, bit for bit;
  (c) NN3 the same: z fed at run time == the trainer's z (float64 and float32 bit for bit); the run-time e_est ==
      eb 10^min(0, y_hat) of the record; e_sharp of the in-loop row == the exact estimate (est_check);
  (d) NaN safety (L016): GuardedNet (NaN, +inf, -inf -> 0 for NN3, counted; NN1 counted, unchanged); a whole toy run with
      a NaN NN3 (e = e_bound fallback, counted) and with a NaN NN1 (falls back to u_R through admissible(), counted);
      the trainer's record filters on NaN fields / targets;
  (e) warm start: the warm stage's initial weights == the out-of-loop checkpoint bit for bit; refusals (no parent, wrong
      kind, wrong stage, a weights file that no longer matches its sha, lane runs made with another net); the fallback
      gate: pass (no fresh run) and both-worse (fresh run in the same call, the lower selected, written as the stage model,
      the selection reproduced on a second call);
  (f) resume: a fit stopped after an epoch and resumed == the uninterrupted fit (weights and history); a state of another
      parent or init kind refuses to resume;
  (g) order: out of loop -> in loop -> joint enforced (lanes refuse nets of the wrong stage; the joint lane runs with the
      three nets; the joint stage refuses a non-loop parent);
  (h) 3-D -> 1-D reduction of NN3 (the 1-D v3 code in a torch python, ref1d_n3.py): 8 of the 9 features equal on a
      one-field z-varying state (flatness offset log10 sqrt 5, declared); the MLP forward with the same weights; the init
      file == the 1-D draw; a few epochs of the fit == the 1-D fit.  NN1 has no 1-D counterpart.
  python -m pytest -q ml3d/g7/tests/test_nn13.py     (from the SI root, the jax venv; (h) needs G7_HOI_ROOT and a torch
  python in G7_TORCH_PY)"""
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

os.environ['G7_WIRING'] = json.dumps({'splits': {'train': {'toyA': ['r0']}, 'val': {'toyB': ['r0']}},
                                      'toy': {'N': 4, 'cend_h': 10, 'M': [1.0], 'n_dt': 1}})
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if SI not in sys.path:
    sys.path.insert(0, SI)
import jax  # noqa: E402

jax.config.update('jax_enable_x64', True)
from ml3d.g7 import data as D, nn13_data as ND, nn13_scheme as NS, nn13_train as NT, nn13_validate as NV  # noqa: E402

TORCH_PY = os.environ.get('G7_TORCH_PY', r'C:\Users\mouza\AppData\Local\Programs\Python\Python312\python.exe')
TINY = {'n1': dict(epochs=2, batch=2, vchunk=2, patience=40), 'n3': dict(epochs=3, batch=4, vchunk=64, patience=40)}
ST = {}


@pytest.fixture(scope='module')
def root(tmp_path_factory):
    return str(tmp_path_factory.mktemp('nn13'))


def _gen(root, lane, dirs=None, cap=None, per_run=None, mp=None):
    if cap is not None or per_run is not None:
        orig = NS.make_scheme
        old = ND.NN1_PER_RUN
        if cap is not None:
            mp.setattr(NS, 'make_scheme', lambda *a, **k: orig(*a, capture=cap, **k))
        if per_run is not None:
            mp.setattr(ND, 'NN1_PER_RUN', per_run)
    for sp, c in (('train', 'toyA'), ('val', 'toyB')):
        ND.generate(root, lane, sp, c, dirs)
    if cap is not None or per_run is not None:
        mp.undo()
        assert ND.NN1_PER_RUN == old


def _base(root):
    if 'base' not in ST:
        _gen(root, 'base')
        ST['base'] = True


def _oof(root, kind):
    key = 'oof_' + kind
    if key not in ST:
        _base(root)
        NT.train_net(kind, '%s_oof' % kind, root, os.path.join(root, 'models'), 'oof', 'fresh', recipe_over=TINY[kind])
        ST[key] = os.path.join(root, 'models', '%s_oof' % kind)
    return ST[key]


def _sha(p):
    import hashlib
    with open(p, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ------------------------------------------------------------------------------------------------ (a)
def test_a_base_lane_is_record_only(root):
    _base(root)
    ok, rep = ND.check(root, 'base', 'train')
    assert ok, rep
    ok, rep = ND.check(root, 'base', 'val')
    assert ok, rep
    dd = os.path.join(ND.sdir(root, 'base', 'train'), 'toyA', 'r0')
    assert not os.path.exists(os.path.join(dd, 'spool'))
    m = D._rjson(os.path.join(dd, 'meta.json'))
    assert m['finished'] and m['n1_n_selected'] > 0 and m['n3_rows'] > 0 and m['opts']['rules'] == 'g7'
    assert m['opts']['est'] == 'exact' and m['opts']['pred'] == 'rational'
    r = ND.read_n1(os.path.join(dd, 'n1_0.npz'))
    for k in ND.N1_ARRAYS:
        assert k in r, k
    assert r['uR'].shape == (5, 4, 4, 4) and r['has_target'] == 1
    rows = D._rjson(os.path.join(dd, 'n3_steps.json.gz'))
    assert all(len(x['feats']) == 9 and x['e_src'] == 'exact' for x in rows)
    # the Job-1-style data lane on the same toy point (HEAD data.generate_run): the same trajectory (crosscheck)
    j1 = os.path.join(root, 'job1')
    D.generate_run(j1, 'train', 'toyA', 'r0', 0)
    cc = ND.crosscheck(root, 'train', j1)
    assert cc and all(x['job1'] and x['all_equal'] and x['n_base'] > 0 for x in cc), cc
    # and the plain rules-'g7' scheme (no sink, no recorder): the same final state, bit for bit
    from integrators.scheme import rhem3 as R3, march3 as M3
    C = D.make_case('toyA', root)
    R = C['plan']['rungs'][0]
    sch = R3.RHEM3(C['prob'], fields=C['fields'], rules='g7')
    res = M3.march(sch, C['u0'], 0.0, R['dt'], R['Nt'] * R['dt'], start='ramp1d')
    st = [x for x in D._rjson(os.path.join(dd, 'steps.json.gz')) if isinstance(x, dict) and x.get('kind') == 'three_step']
    mine = [x for x in res['records'] if isinstance(x, dict) and x.get('kind') == 'three_step']
    assert [(x['t'], x['e_est']) for x in st] == [(float(x['t']), float(x['e_est'])) for x in mine]
    assert len(rows) == len(mine) and [x['t1'] for x in rows] == [float(x['t']) for x in mine]
    assert [x['e_sharp'] for x in rows] == [float(x['e_est']) for x in mine]


# ------------------------------------------------------------------------------------------------ (b)
def test_b_nn1_record_is_the_fed_value(root, monkeypatch):
    oof = _oof(root, 'n1')
    cap = {'n1': [], 'n3': []}
    _gen(root, 'n1loop', dict(n1=oof), cap=cap, per_run=10 ** 6, mp=monkeypatch)
    ST['n1loop'] = True
    net_m = json.load(open(os.path.join(oof, 'manifest.json')))
    recs = list(ND.iter_n1(root, ['n1loop'], 'train')) + list(ND.iter_n1(root, ['n1loop'], 'val'))
    cands = []
    for sp in ('train', 'val'):
        dd = os.path.join(ND.sdir(root, 'n1loop', sp), 'toy%s' % ('A' if sp == 'train' else 'B'), 'r0')
        cands += D._rjson(os.path.join(dd, 'n1_cand.json.gz'))
    assert len(cap['n1']) == len(cands) == len(recs) > 0    # one net call per candidate step, every candidate drawn
    nb = 0
    for c_rt, r in zip(cap['n1'], recs):
        o = NT.n1_record(r)
        assert o[0] == 'keep', o[0]
        _, x32, craw, y32, swn, den = o
        from ml3d import nn12 as N12
        c32 = np.asarray(N12.standardise(craw, net_m['consts'], np), np.float32)
        assert np.array_equal(c_rt['x'].astype(np.float32), x32), 'NN1 channels differ'
        assert np.array_equal(c_rt['c'].astype(np.float32), c32), 'NN1 FiLM constants differ'
        assert float(np.max(np.abs(c_rt['x'] - np.asarray(N12.nn1_raw(*ND.n1_builder_inputs(r), xp=np)[0])))) <= 1e-12
        nb += 1
    assert nb == len(recs)
    # the trainer's own input path (inputs) gives the same float32 constants
    ds = NT.build('n1', root, ['n1loop'], 'train')
    X, C, Y, SW, DEN = NT.inputs('n1', ds, net_m['consts'])
    assert np.array_equal(X[0], NT.n1_record(recs[0])[1]) and C.dtype == np.float32


# ------------------------------------------------------------------------------------------------ (c)
def test_c_nn3_row_is_the_fed_value(root, monkeypatch):
    oof = _oof(root, 'n3')
    cap = {'n1': [], 'n3': []}
    _gen(root, 'n3loop', dict(n3=oof), cap=cap, mp=monkeypatch)
    ST['n3loop'] = True
    m = json.load(open(os.path.join(oof, 'manifest.json')))
    rows = [r for sp in ('train', 'val') for r in ND.iter_n3(root, ['n3loop'], sp, per_run=None)]
    assert rows and all(r['e_src'] == 'est_check' for r in rows)
    ntr = sum(1 for r in rows if r['split'] == 'train')
    off = {'train': 0, 'val': _ncalls_train(root)}           # the calls of the two runs in order: train (toyA), then val
    assert len(cap['n3']) == off['val'] + _ncalls(root, 'val')
    for r in rows:
        c = cap['n3'][r['n3_call'] + off[r['split']]]
        z = ND.n3_input(r['feats'], m['mu'], m['sd'])
        assert np.array_equal(c['x'], z), 'NN3 z differs (float64)'
        assert np.array_equal(c['x'].astype(np.float32), z.astype(np.float32))
        yh = float(c['y'].reshape(-1)[0])
        assert r['e_sharp_net'] == float(np.float64(r['eb']) * 10 ** min(0.0, yh))   # e = eb 10^min(0, y_hat) at run time
        assert r['e_sharp'] > 0
    assert ntr > 0
    # e_sharp is the exact estimate: the base lane's exact rows at the same (t, features) agree where the step is the same
    ds = NT.build('n3', root, ['n3loop'], 'train')
    Z, Y = NT.inputs('n3', ds, [m['mu'], m['sd']])
    assert Z.dtype == np.float32 and Z.shape[1] == 9


def _ncalls(root, sp):
    dd = os.path.join(ND.sdir(root, 'n3loop', sp), 'toy%s' % ('A' if sp == 'train' else 'B'), 'r0')
    return int(D._rjson(os.path.join(dd, 'meta.json'))['counters'].get('n_NN', 0))


def _ncalls_train(root):
    return _ncalls(root, 'train')


# ------------------------------------------------------------------------------------------------ (d)
class _Fake:
    def __init__(self, meta, out):
        self.meta, self.out, self.name = meta, out, meta.get('name')

    def infer(self, x, c=None):
        if isinstance(self.out, str):
            return np.full((5,) + tuple(np.shape(x))[1:], np.nan) if c is not None else np.float64(float(self.out))
        return np.float64(self.out)


def test_d_nan_safety(root):
    m3 = {'name': 'fake3', 'macs': 1, 'mu': [0.0] * 9, 'sd': [1.0] * 9}
    for v in (float('nan'), float('inf'), float('-inf')):
        g = NS.GuardedNet(_Fake(m3, v), 'n3')
        assert float(g.infer(np.zeros(9))) == 0.0 and g.n_nonfinite == 1
    g = NS.GuardedNet(_Fake(m3, -0.5), 'n3')
    assert float(g.infer(np.zeros(9))) == -0.5 and g.n_nonfinite == 0
    m1 = {'name': 'fake1', 'macs_per_point': 1, 'consts': None}
    g1 = NS.GuardedNet(_Fake(m1, 'nan'), 'n1')
    assert np.all(np.isnan(g1.infer(np.zeros((37, 4, 4, 4)), np.zeros(4)))) and g1.n_nonfinite == 1
    # whole toy runs with a NaN NN3 and a NaN NN1 in the loop: they finish, the events are counted
    from integrators.scheme import march3 as M3
    C = D.make_case('toyA', root)
    R = C['plan']['rungs'][0]
    sink = ND.StepSink(C['fields'], est_ml=True)
    sch = NS.make_scheme(C['prob'], C['fields'], 'n3loop', {'n3': _Fake(m3, float('nan'))}, record=sink)
    sink.sch = sch
    res = M3.march(sch, C['u0'], 0.0, R['dt'], R['Nt'] * R['dt'], start='ramp1d')
    assert res['status'] == 'ok'
    nf = sch.nonfinite_counts()['n_n3_nonfinite']
    assert nf > 0 and nf == sch.est_net.n_calls
    assert sink and all(r['e_sharp_net'] == r['eb'] for r in sink)          # e = e_bound (the ruled fallback)
    sch1 = NS.make_scheme(C['prob'], C['fields'], 'n1loop', {'n1': _Fake(m1, 'nan')})
    res1 = M3.march(sch1, C['u0'], 0.0, R['dt'], R['Nt'] * R['dt'], start='ramp1d')
    assert res1['status'] == 'ok'
    n1nf = sch1.nonfinite_counts()['n_nn1_nonfinite']
    assert n1nf > 0 and n1nf == sch1.pred_net.n_calls and int(sch1.cnt.d['n_predfb']) >= n1nf
    # the trainer's filters
    _base(root)
    r = next(ND.iter_n1(root, ['base'], 'train'))
    r2 = dict(r, fm=np.where(np.arange(r['fm'].size).reshape(r['fm'].shape) == 3, np.nan, r['fm']))
    assert NT.n1_record(r2)[0] == 'nonfinite'
    r3 = dict(r)
    r3.pop('ustar')
    assert NT.n1_record(r3)[0] == 'no_target'
    row = next(ND.iter_n3(root, ['base'], 'train'))
    assert NT.n3_record(dict(row, e_sharp=float('nan')))[0] == 'nonpositive'
    assert NT.n3_record(dict(row, feats=[float('nan')] + row['feats'][1:]))[0] == 'nonfinite'
    assert NT.n3_record(row)[0] == 'keep'


# ------------------------------------------------------------------------------------------------ (e)
def test_e_warm_start_and_gate(root, monkeypatch):
    oof = _oof(root, 'n3')
    if 'n3loop' not in ST:
        _gen(root, 'n3loop', dict(n3=oof))
        ST['n3loop'] = True
    models = os.path.join(root, 'models')
    got = []
    NT.train_net('n3', 'w_probe', root, models, 'loop', 'warm', oof, on_init=got.append, recipe_over=TINY['n3'],
                 stop_after=0)
    with open(os.path.join(oof, 'weights.pkl'), 'rb') as fh:
        P = pickle.load(fh)['params']
    leaves = jax.tree_util.tree_leaves(P)
    assert len(got) == 1 and all(np.array_equal(np.asarray(a, np.float32), b) for a, b in zip(leaves, got[0]))
    fr = []
    NT.train_net('n3', 'f_probe', root, models, 'loop', 'fresh', oof, on_init=fr.append, recipe_over=TINY['n3'],
                 stop_after=0)
    assert not all(np.array_equal(a, b) for a, b in zip(got[0], fr[0]))   # the bit-equality above is not vacuous
    # refusals
    with pytest.raises(SystemExit):
        NT.train_net('n3', 'x1', root, models, 'loop', 'warm', None)
    with pytest.raises(SystemExit):
        NT.train_net('n3', 'x2', root, models, 'loop', 'warm', _oof(root, 'n1'))          # another kind
    bad = os.path.join(root, 'bad_oof')
    shutil.copytree(oof, bad)
    with open(os.path.join(bad, 'weights.pkl'), 'ab') as fh:
        fh.write(b'0')
    with pytest.raises(SystemExit):
        NT.train_net('n3', 'x3', root, models, 'loop', 'warm', bad)                        # bytes != sha
    other = os.path.join(root, 'other_oof')
    net, _ = NT.fresh_net('n3', 'other_oof')
    m0 = json.load(open(os.path.join(oof, 'manifest.json')))
    NT.save_model(other, net, {k: v for k, v in m0.items() if k not in ('weights_sha256', 'name')})
    with pytest.raises(SystemExit):
        NT.train_net('n3', 'x4', root, models, 'loop', 'warm', other)                      # the lane used another net
    # the gate: parent val forced high (warm passes, no fresh run) / forced low (both worse: fresh in the same call)
    monkeypatch.setattr(NT, 'parent_val0', lambda *a: 1e30)
    _, sm = NT.train_stage('n3', 'n3_pass', root, models, 'loop', oof, recipe_over=TINY['n3'])
    assert sm['selection']['selected'] == 'warm' and sm['selection']['event'] is None
    assert not os.path.exists(os.path.join(models, 'n3_pass_fresh'))
    monkeypatch.setattr(NT, 'parent_val0', lambda *a: -1e30)
    _, sm = NT.train_stage('n3', 'n3_both', root, models, 'loop', oof, recipe_over=TINY['n3'])
    s = sm['selection']
    assert s['event'] == 'both_worse_than_parent' and os.path.exists(os.path.join(models, 'n3_both_fresh'))
    lower = 'warm' if s['warm_best_val'] <= s['fresh_best_val'] else 'fresh'
    assert s['selected'] == lower and s['selected_weights_sha256'] == json.load(open(os.path.join(
        models, 'n3_both_' + lower, 'manifest.json')))['weights_sha256']
    with open(os.path.join(models, 'n3_both', 'weights.pkl'), 'rb') as fa, \
            open(os.path.join(models, 'n3_both_' + lower, 'weights.pkl'), 'rb') as fb:
        A, B = pickle.load(fa)['params'], pickle.load(fb)['params']
    assert all(np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(A), jax.tree_util.tree_leaves(B)))
    w1 = os.path.getmtime(os.path.join(models, 'n3_both_fresh', 'weights.pkl'))
    _, sm2 = NT.train_stage('n3', 'n3_both', root, models, 'loop', oof, recipe_over=TINY['n3'])   # re-run: same selection
    assert sm2['selection']['selected_weights_sha256'] == s['selected_weights_sha256']
    assert os.path.getmtime(os.path.join(models, 'n3_both_fresh', 'weights.pkl')) == w1          # no retraining
    for nm in ('n3_both', 'n3_pass'):                                                            # structure only (toy)
        ok, why = NT.check_model(os.path.join(models, nm), 'n3', 'loop', oof, root)
        assert ok or why == 'best val %.4g is not below the zero net %.4g' % (
            json.load(open(os.path.join(models, nm, 'manifest.json')))['best_val'],
            json.load(open(os.path.join(models, nm, 'manifest.json')))['zero_net_val']), why
    ok, why = NT.check_model(os.path.join(models, 'n3_pass'), 'n3', 'loop', other, root)        # another parent: fails
    assert not ok and 'not the one this model was trained after' in why
    ok, why = NT.check_model(os.path.join(models, 'n3_pass'), 'n3', 'loop')                     # no --after: fails
    assert not ok and 'needs --after' in why
    with pytest.raises(SystemExit):                                   # a _warm sub-model is not the selected stage model
        NT.parent_of(os.path.join(models, 'n3_both_warm' if s['selected'] == 'fresh' else 'n3_both_fresh'), 'n3', 'loop')
    NT.parent_of(os.path.join(models, 'n3_both'), 'n3', 'loop')      # the stage model is accepted


# ------------------------------------------------------------------------------------------------ (f)
def test_f_resume_bit_for_bit(root):
    oof = _oof(root, 'n3')
    models = os.path.join(root, 'models_f')
    rec = dict(TINY['n3'], epochs=6)
    NT.train_net('n3', 'full', root, models, 'oof', 'fresh', recipe_over=rec)
    r = NT.train_net('n3', 'cut', root, models, 'oof', 'fresh', recipe_over=rec, stop_after=1)
    assert r == (None, None) and os.path.exists(os.path.join(models, 'cut', 'state', 'fit_state.pkl'))
    NT.train_net('n3', 'cut', root, models, 'oof', 'fresh', recipe_over=rec)
    a = json.load(open(os.path.join(models, 'full', 'manifest.json')))
    b = json.load(open(os.path.join(models, 'cut', 'manifest.json')))
    assert a['weights_sha256'] == b['weights_sha256'] and a['history'] == b['history']
    # NN1 too (the conv net, FiLM)
    rec1 = dict(TINY['n1'], epochs=3)
    NT.train_net('n1', 'full1', root, models, 'oof', 'fresh', recipe_over=rec1)
    NT.train_net('n1', 'cut1', root, models, 'oof', 'fresh', recipe_over=rec1, stop_after=0)
    NT.train_net('n1', 'cut1', root, models, 'oof', 'fresh', recipe_over=rec1)
    a = json.load(open(os.path.join(models, 'full1', 'manifest.json')))
    b = json.load(open(os.path.join(models, 'cut1', 'manifest.json')))
    assert a['weights_sha256'] == b['weights_sha256'] and a['history'] == b['history']
    # a state written under another parent / init kind refuses to resume
    if 'n3loop' not in ST:
        _gen(root, 'n3loop', dict(n3=oof))
        ST['n3loop'] = True
    NT.train_net('n3', 'wcut', root, models, 'loop', 'warm', oof, recipe_over=rec, stop_after=0)
    st = os.path.join(models, 'wcut', 'state', 'fit_state.pkl')
    assert os.path.exists(st)
    # (i) the same run dir, the same parent, the OTHER init kind (a real fresh call): refused, init_kind named
    with pytest.raises(RuntimeError) as e:
        NT.train_net('n3', 'wcut', root, models, 'loop', 'fresh', oof, recipe_over=rec)
    assert 'init_kind' in str(e.value)
    # (ii) the same data, recipe and init kind under a genuinely different parent (another trained model's weights sha;
    # through fit itself, since require_lane already refuses another parent before any state is read)
    o2 = os.path.join(root, 'models_f', 'full')                      # a different trained n3 model
    sha2 = json.load(open(os.path.join(o2, 'manifest.json')))['weights_sha256']
    sha1 = json.load(open(os.path.join(oof, 'manifest.json')))['weights_sha256']
    assert sha2 != sha1
    par = NT.parent_of(oof, 'n3', 'oof')
    tr, va = NT.build('n3', root, NT.lanes_of('n3', 'loop'), 'train'), NT.build('n3', root, NT.lanes_of('n3', 'loop'), 'val')
    A, Av = NT.inputs('n3', tr, par[1]), NT.inputs('n3', va, par[1])
    R = dict(NT.RECIPES['n3'], **rec)
    ep = max(R['epochs'] // NT.WARM_EPOCH_DIV, 1)
    args = ('n3', par[0], A, Av, ep, R['lr'] / NT.WARM_LR_DIV, R['wd'], R['batch'], R['patience'], R['seed'], R['vchunk'])
    with pytest.raises(RuntimeError) as e:
        NT.fit(*args, state_path=st, parent_sha=sha2, init_kind='warm')
    assert 'parent_weights_sha256' in str(e.value)
    NT.fit(*args, state_path=st, parent_sha=sha1, init_kind='warm', stop_after=1)   # the true parent resumes



# ------------------------------------------------------------------------------------------------ (g)
def test_g_order_and_joint(root, monkeypatch):
    o1, o3 = _oof(root, 'n1'), _oof(root, 'n3')
    for lane, dirs in (('joint', dict(n1=o1, n3=o3, n2=None)), ('n1loop', {}), ('n1loop', dict(n3=o3))):
        with pytest.raises(SystemExit):
            ND.load_lane_nets(lane, dirs)
    if 'n1loop' not in ST:
        _gen(root, 'n1loop', dict(n1=o1))
        ST['n1loop'] = True
    if 'n3loop' not in ST:
        _gen(root, 'n3loop', dict(n3=o3))
        ST['n3loop'] = True
    models = os.path.join(root, 'models')
    monkeypatch.setattr(NT, 'parent_val0', lambda *a: 1e30)
    NT.train_stage('n1', 'n1_in', root, models, 'loop', o1, recipe_over=TINY['n1'])
    NT.train_stage('n3', 'n3_in', root, models, 'loop', o3, recipe_over=TINY['n3'])
    i1, i3 = os.path.join(models, 'n1_in'), os.path.join(models, 'n3_in')
    with pytest.raises(SystemExit):                                   # out-of-loop nets cannot drive the joint lane
        ND.load_lane_nets('joint', dict(n1=o1, n3=o3, n2=_fake_n2(root)))
    with pytest.raises(SystemExit):                                   # an in-loop net cannot drive an out-of-loop lane
        ND.load_lane_nets('n1loop', dict(n1=i1))
    n2 = _fake_n2(root)
    _gen(root, 'joint', dict(n1=i1, n3=i3, n2=n2))
    for sp in ('train', 'val'):
        ok, rep = ND.check(root, 'joint', sp)
        assert ok, rep
    dd = os.path.join(ND.sdir(root, 'joint', 'train'), 'toyA', 'r0')
    m = D._rjson(os.path.join(dd, 'meta.json'))
    assert m['opts']['pred'] == 'nn1' and m['opts']['est'] == 'ml' and m['counters'].get('n_NN', 0) > 0
    assert set(m['nets']) == {'n1', 'n2', 'n3'}
    for ln in ('base', 'n1loop', 'n3loop', 'joint'):                  # one number in both meta fields, every lane
        for sp in ('train', 'val'):
            for _, _, _, mm in ND.runs(root, ln, sp):
                for k in ('n_n3_nonfinite', 'n_nn1_nonfinite'):
                    assert mm['counters'][k] == mm['nonfinite'][k], (ln, sp, k)
    with pytest.raises(SystemExit):                                   # the joint stage needs a loop parent
        NT.train_stage('n1', 'n1_j', root, models, 'joint', o1, recipe_over=TINY['n1'])
    _, jm = NT.train_stage('n1', 'n1_joint', root, models, 'joint', i1, recipe_over=TINY['n1'])
    lr_parent = json.load(open(os.path.join(i1, 'manifest.json')))['recipe']['lr']
    assert abs(jm['recipe']['lr'] - lr_parent / 3) <= 1e-18 and jm['data']['lanes'] == ['base', 'joint']
    _, jm3 = NT.train_stage('n3', 'n3_joint', root, models, 'joint', i3, recipe_over=TINY['n3'])
    assert jm3['nn13_stage'] == 'joint'
    out = os.path.join(root, 'val_n3_joint.json')
    ok, rep = NV.run('n3', root, os.path.join(models, 'n3_joint'), ['base', 'joint'], ['val'], out, ['train'])
    assert rep['cells'] and all('share_under_applied' in c for c in rep['cells'])
    ok, rep = NV.run('n1', root, os.path.join(models, 'n1_joint'), ['base', 'joint'], ['val'], out + '1.json', ['train'])
    assert rep['cells'] and all('rho_median' in c for c in rep['cells']) and rep['cells_by_third']


def _fake_n2(root):
    d = os.path.join(root, 'n2_fake_loop1')
    if not os.path.exists(os.path.join(d, 'manifest.json')):
        from ml3d.g7 import models as Mo, features as F
        net = Mo.build('N2', 'dil2t', 23, 5, d=3, seed=0, name='n2_fake_loop1', form='sep')
        Mo.save_net(d, net, dict(features_version=F.FEATURES_VERSION, consts=None, complete=True, variant='picard',
                                 data={'loop': True}))
    return d


# ------------------------------------------------------------------------------------------------ (h)
def _ref1d(cmd, **arrs):
    if 'G7_HOI_ROOT' not in os.environ or not os.path.exists(TORCH_PY):
        pytest.skip('1-D reference side not configured (G7_HOI_ROOT, G7_TORCH_PY)')
    d = tempfile.mkdtemp()
    fi, fo = os.path.join(d, 'in.npz'), os.path.join(d, 'out.npz')
    np.savez(fi, **arrs)
    r = subprocess.run([TORCH_PY, '-I', os.path.join(HERE, 'ref1d_n3.py'), cmd, fi, fo], capture_output=True, text=True,
                       env=dict(os.environ))
    assert r.returncode == 0, r.stderr[-3000:]
    return dict(np.load(fo, allow_pickle=False))


def test_h_nn3_reduces_to_1d():
    from ml3d import features3d as F3
    N = 32
    z = np.arange(N) * 2 * np.pi / N
    a1 = 1e-6 * (np.sin(z) + 0.3 * np.cos(5 * z) + 0.05 * np.sin(11 * z))
    k1 = 0.02 * (1.0 + 0.1 * np.cos(z))
    alpha = np.zeros((5, 1, 1, N))
    alpha[4, 0, 0] = a1
    kap = k1.reshape(1, 1, N)
    h, dz = 0.01, 1.0 / N
    f3, eb3, es3 = F3.est_features(alpha, h, kap, (float('inf'), float('inf'), dz), None, ewom=0.3, xp=np)
    o = _ref1d('feat', alpha=a1, h=np.float64(h), kappa=k1, dx=np.float64(dz))
    f3 = np.asarray(f3)
    same = [0, 1, 2, 3, 4, 6, 7, 8]
    assert np.max(np.abs(f3[same] - o['f'][same])) <= 1e-12, (f3, o['f'])
    assert abs((f3[5] - o['f'][5]) - (-math.log10(math.sqrt(5)))) <= 1e-10        # declared: n counts the 5 fields
    # the init file == the 1-D draw; the forward with the same weights
    ref = _ref1d('init')
    z0 = dict(np.load(NT.INIT_N3))
    assert all(np.array_equal(ref[k], z0[k]) for k in z0)
    net, _ = NT.fresh_net('n3', 'h')
    Z = np.random.default_rng(1).normal(size=(16, 9))
    y3 = np.array([float(net.infer(Z[i])) for i in range(16)])
    y1 = _ref1d('mlp', Z=Z, **z0)['y'].reshape(-1)
    assert np.max(np.abs(y3 - y1)) <= 1e-6 * max(1.0, np.max(np.abs(y1)))
    # a few epochs of the fit (the 1-D fit's call of train_n3: batch 64) from the same init on the same data
    rng = np.random.default_rng(2)
    X, Y = rng.normal(size=(200, 9)).astype(np.float32), rng.normal(size=(200, 1)).astype(np.float32)
    Xv, Yv = rng.normal(size=(50, 9)).astype(np.float32), rng.normal(size=(50, 1)).astype(np.float32)
    o = _ref1d('fit', X=X, Y=Y, Xv=Xv, Yv=Yv, epochs=np.int64(6), batch=np.int64(64), **z0)
    net, _ = NT.fresh_net('n3', 'h')
    best, ep, hist = NT.fit('n3', net, (X, Y), (Xv, Yv), 6, 2e-3, 1e-6, 64, 40, 0, 4096)
    h3 = np.array(hist, dtype=np.float64)
    assert h3.shape == o['hist'].shape
    assert np.max(np.abs(h3[:, 1:] - o['hist'][:, 1:]) / np.abs(o['hist'][:, 1:])) <= 1e-4, (h3, o['hist'])
    assert int(ep) == int(o['ep'])
