"""ml3d/g7/tests/test_nn1u.py -- tests of the 3-D NN1 that predicts the starting iterate u0 itself (plan
experiments/S5_3d/spec/NN1_3d_u0_direct_PLAN.md sections 9-10), laptop CPU, the 4^3 toy (ml3d/toy3d.py), real modules:
  (1) output form identity: u0 = m + sigma g (A) / u_n + s g (I), no predictor field; target round trip; the sigma floor of
      a field at rest; at scheme level the fed u0 == nn1u.start(form, g) of the captured net output, bit for bit;
  (2) loss = log rho^2: the trainer's per-record loss == log(|u0 - u*|_w^2 / |u_R - u*|_w^2 + 1e-30) computed directly;
  (3) record = fed value = trainer input (float64 channels and constants, bit for bit) in the in-loop lane;
  (4) inputs 'free' make NO E^-1 call: the builder never receives u_R, and the 'pred' E^-1 actions of a step == its lazy u_R
      count (0 when no fallback fires); inputs 'R' pay exactly one per NN1 step;
  (5) the lazy fallback is charged: a NaN net -> guard fallback to u_R on every NN1 step (counted, one 'pred' action each)
      and the trajectory equals the plain rules-'g7' rational scheme bit for bit; the thunk attempt sequence equals the
      base _solve_g7 with the eager u_R on a forced rate fallback;
  (6) first-step override: the estimate formula == the base class's first-step estimate bit for bit; a step after a
      fallback runs NN1 with the switch on (the record says so), the rational start with it off;
  (7) the record reader / gate on the toy lanes, the cell selection reader on REAL fetched Job 1 files (fixtures_nn1u:
      meta.json + steps.json.gz of 4 ORCD runs, 29 Oct), the selection rules;
  (8) models3d float32 path byte-identical to the deployed HEAD (3f9ffb32) builds; the float64 build;
  (9) training: oof tiny runs, check_model, the winner, the in-loop stage (warm, gate, selection, reproducible).
  python -m pytest -q ml3d/g7/tests/test_nn1u.py      (from the SI root, the jax venv; (8) needs NN1U_HEAD_MODELS3D = a
  copy of models3d.py at 3f9ffb32, else skipped)"""
import json
import math
import os
import sys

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
from ml3d import nn1u as N1U  # noqa: E402
from ml3d.g7 import data as D, nn1u_data as UD, nn1u_scheme as US, nn1u_train as UT, nn1u_validate as UV  # noqa: E402
from integrators.scheme import rhem3 as R3, march3 as M3m  # noqa: E402

TINY = dict(epochs=40, batch=2, vchunk=2, patience=40, lr=1e-2)   # enough for the toy gate (best < zero net)
ST = {}
FIX = os.path.join(HERE, 'fixtures_nn1u')


@pytest.fixture(scope='module')
def root(tmp_path_factory):
    return str(tmp_path_factory.mktemp('nn1u'))


def _sel(root):
    if 'sel' not in ST:
        j1 = os.path.join(root, 'job1')
        D.generate_run(j1, 'train', 'toyA', 'r0', 0)
        D.generate_run(j1, 'val', 'toyB', 'r0', 0)
        s = UD.select(j1, 'all')
        p = os.path.join(root, 'sel.json')
        D._wjson(p, s)
        ST['sel'] = p
    return ST['sel']


def _base(root):
    if 'base' not in ST:
        p = _sel(root)
        UD.generate(root, 'base', 'train', 'toyA', p)
        UD.generate(root, 'base', 'val', 'toyB', p)
        ST['base'] = True


def _oof(root, arm, seed=0):
    key = 'oof_%s_%d' % (arm, seed)
    if key not in ST:
        _base(root)
        UT.train_arm(arm, [seed], root, os.path.join(root, 'models'), _sel(root), recipe_over=TINY)
        ST[key] = os.path.join(root, 'models', UT.model_name(arm, seed))
    return ST[key]


def _rand_state(rng, N=4, rest=False):
    un = rng.normal(size=(5, N, N, N))
    un[0] += 3.0
    un[4] += 5.0
    if rest:
        un[1:4] = 0.0
    um = un + 1e-3 * rng.normal(size=un.shape)
    if rest:
        um[1:4] = 0.0
    return un, um


# ------------------------------------------------------------------------------------------------ (1)
def test_1_output_form_identity_pure():
    rng = np.random.default_rng(0)
    w = np.array([1.0, 0.5, 0.5, 0.5, 0.2]).reshape(5, 1, 1, 1)
    for rest in (False, True):
        un, um = _rand_state(rng, rest=rest)
        g = rng.normal(size=un.shape)
        ust = un + 1e-2 * rng.normal(size=un.shape)
        for form in N1U.FORMS:
            base, sc = N1U.units(form, un, um, w, np)
            u0 = N1U.start(form, g, un, um, w, np)
            assert np.array_equal(u0, base + sc[:, None, None, None] * g)
            if form == 'A':                                   # base is the flat mean per field: no field of u_R / u_Q / u_n
                assert np.all(np.ptp(np.broadcast_to(base, un.shape).reshape(5, -1), axis=1) == 0)
            y = N1U.target(form, ust, un, um, w, np)
            assert np.allclose(N1U.start(form, y, un, um, w, np), ust, rtol=0, atol=1e-12)
            assert np.all(np.isfinite(sc)) and np.all(sc > 0)
        if rest:                                              # a field at rest: the cross-field floor, not 1e-30
            m, sig = N1U.abs_units(un, w, np)
            assert np.all(sig[1:4] > 1e-6)
    import inspect
    assert 'uR' not in inspect.signature(N1U.start).parameters      # the output formula cannot take a predictor


# ------------------------------------------------------------------------------------------------ (2)
def test_2_loss_is_log_rho2(root):
    from ml3d import models3d as M3
    for arm in ('A-free', 'I-R'):
        d = _oof(root, arm)
        net = M3.load_net(d)
        m = M3.load_manifest(d)
        recs = [r for r in UD.iter_records(root, ['base'], 'val') if 'ustar' in r]
        assert recs
        ds = UT.build(arm, root, ['base'], 'val')
        A = UT.inputs(ds, m['consts'])
        jper, Pf = UT._jper(net)
        got = np.asarray(jper(Pf, *[jax.numpy.asarray(a) for a in A]))
        for i, r in enumerate(recs):
            x, c = N1U.channels(arm, *UD.builder_args(r), consts=m['consts'], xp=np)
            g = np.asarray(net.infer(x, c))
            u0 = N1U.start(arm[0], g, r['un'], r['um'], r.get('w'), np)
            rho = N1U.rho(u0, r['ustar'], r['uR'], r.get('w'), np)
            assert abs(got[i] - N1U.log_rho2(rho)) <= 1e-9 * max(1.0, abs(got[i])), (arm, i, got[i], N1U.log_rho2(rho))


# ------------------------------------------------------------------------------------------------ (3) + (1) scheme level
def _loop(root, arm, cap, monkeypatch, first_step=True, lane='loop', net=None, which=(('train', 'toyA'), ('val', 'toyB'))):
    d = net or _oof(root, arm)
    orig_nn = R3.RHEM3._nn

    def nn(self, net_, *x):
        out = orig_nn(self, net_, *x)
        if getattr(self, 'arm', None) is not None:
            cap.append(dict(t=float(self._S_cur['t']), x=np.array(np.asarray(x[0])), c=np.array(np.asarray(x[1])),
                            g=np.array(np.asarray(out))))
        return out
    monkeypatch.setattr(R3.RHEM3, '_nn', nn)
    monkeypatch.setattr(UD, 'NN1_PER_RUN', 10 ** 6)
    p = _sel(root)
    for sp, c in which:
        UD.generate(root, lane, sp, c, p, d, first_step)
    monkeypatch.undo()
    return d


def test_3_record_is_fed_value_and_u0_is_net_output(root, monkeypatch):
    from ml3d import models3d as M3
    from ml3d import nn12 as N12
    arm = 'A-free'
    n = 0
    for sp, case in (('train', 'toyA'), ('val', 'toyB')):
      cap = []
      d = _loop(root, arm, cap, monkeypatch, which=((sp, case),))
      m = M3.load_manifest(d)
      recs = list(UD.iter_records(root, ['loop'], sp))
      assert recs and cap
      by_t = {}
      for c in cap:
        by_t.setdefault(c['t'], []).append(c)
      for r in recs:
        cs = by_t.get(float(r['t_step']))
        assert cs and len(cs) == 1, r['t_step']
        c = cs[0]
        o = UT.record(arm, r)
        assert o[0] == 'keep', o[0]
        x, craw = UT.raw_as_fed(arm, r)                  # the trainer's builder path
        assert np.array_equal(c['x'], x), 'channels: fed != trainer input'
        assert np.array_equal(o[2], craw)                 # (o[1] is x by construction: the trainer's path)
        assert np.array_equal(c['c'], np.asarray(N12.standardise(craw, m['consts'], np))), 'FiLM constants differ'
        xn, _ = N1U.raw(arm, *UD.builder_args(r), xp=np)  # a numpy build: the same up to the reduction order
        assert float(np.max(np.abs(np.asarray(xn) - x))) <= 1e-12 * max(1.0, float(np.max(np.abs(x))))
        jn = jax.numpy
        w_ = None if r.get('w') is None else jn.asarray(r['w'])
        u0 = N1U.start(arm[0], jn.asarray(c['g']), jn.asarray(r['un']), jn.asarray(r['um']), w_, jn)
        assert np.array_equal(r['u0_fed'], np.asarray(u0)), 'the fed start is not m + sigma g of the net output'
        n += 1
    ST['loop_' + arm] = d
    assert n > 0


# ------------------------------------------------------------------------------------------------ (4)
def _count_pred_einv(monkeypatch):
    calls = []
    orig = R3.RHEM3.einv

    def einv(self, v, dt, tan=False):
        if not getattr(self, '_defer', False):
            calls.append((getattr(self, '_S_cur', {}) or {}).get('t') if hasattr(self, '_S_cur') else None)
            calls[-1] = (calls[-1], self._role())
        return orig(self, v, dt, tan)
    monkeypatch.setattr(R3.RHEM3, 'einv', einv)
    return calls


def _toy_march(arm, net_dir, first_step, monkeypatch=None, raw_spy=None):
    from ml3d import models3d as M3
    C = D.make_case('toyA', None)
    R = C['plan']['rungs'][0]
    net = M3.load_net(net_dir)
    sch = US.make_scheme(C['prob'], C['fields'], 'loop', net=net, arm=arm, first_step=first_step)
    res = M3m.march(sch, C['u0'], 0.0, R['dt'], R['Nt'] * R['dt'], start='ramp1d')
    return sch, res


def test_4_free_inputs_make_no_einv_call(root, monkeypatch):
    seen = []
    orig_raw = N1U.raw

    def raw(arm, uR, *a, **k):
        seen.append((arm, uR is None))
        return orig_raw(arm, uR, *a, **k)
    monkeypatch.setattr(N1U, 'raw', raw)
    calls = _count_pred_einv(monkeypatch)
    for arm in ('A-free', 'I-R'):
        d = _oof(root, arm)
        calls.clear()
        sch, res = _toy_march(arm, d, False)
        assert res['status'] == 'ok'
        steps = [r for r in res['records'] if isinstance(r, dict) and r.get('kind') == 'three_step' and r['nn1u'].get('nn1_start')]
        assert steps
        pred = {}
        for t, role in calls:
            if role == 'pred' and t is not None:
                pred[t] = pred.get(t, 0) + 1
        for r in steps:
            k = pred.get(float(r['t_from']), 0)
            if arm == 'A-free':
                assert k == r['nn1u']['lazy_uR'], (r['t_from'], k, r['nn1u'])
            else:
                assert k == 1 + r['nn1u']['lazy_uR']
    assert any(a == 'A-free' for a, _ in seen) and all(none for a, none in seen if a == 'A-free')
    assert all(not none for a, none in seen if a == 'I-R')
    with pytest.raises(ValueError):
        orig_raw('A-R', None, *([np.zeros((5, 4, 4, 4))] * 7), 1.0, np.ones((4, 4, 4)), np.ones((4, 4, 4)), (1.0,) * 3,
                 None, 1.0)


# ------------------------------------------------------------------------------------------------ (5)
class _NaNNet:
    def __init__(self, net):
        self.net, self.meta, self.name = net, net.meta, net.name

    def infer(self, x, c=None):
        y = self.net.infer(x, c)
        return y * np.nan


def test_5_lazy_fallback_charged_and_equals_rational_scheme(root, monkeypatch):
    from ml3d import models3d as M3
    d = _oof(root, 'A-free')
    C = D.make_case('toyA', None)
    R = C['plan']['rungs'][0]
    calls = _count_pred_einv(monkeypatch)
    sch = US.make_scheme(C['prob'], C['fields'], 'loop', net=_NaNNet(M3.load_net(d)), arm='A-free', first_step=False)
    res = M3m.march(sch, C['u0'], 0.0, R['dt'], R['Nt'] * R['dt'], start='ramp1d')
    assert res['status'] == 'ok'
    st = [r for r in res['records'] if isinstance(r, dict) and r.get('kind') == 'three_step']
    nn = [r for r in st if r['nn1u'].get('nn1_start')]
    assert nn and all(r['nn1u']['guard_fb'] == 1 and r['nn1u']['nonfinite'] == 1 and r['nn1u']['lazy_uR'] == 1 for r in nn)
    pred = {}
    for t, role in calls:
        if role == 'pred' and t is not None:
            pred[t] = pred.get(t, 0) + 1
    assert all(pred.get(float(r['t_from']), 0) == 1 for r in nn)          # one E^-1 action, charged to that step
    assert sch.n1u_tot['lazy_uR'] == len(nn)
    plain = R3.RHEM3(C['prob'], fields=C['fields'], rules='g7')
    ref = M3m.march(plain, C['u0'], 0.0, R['dt'], R['Nt'] * R['dt'], start='ramp1d')
    mine = [(float(r['t']), float(r['e_est'])) for r in st]
    theirs = [(float(r['t']), float(r['e_est'])) for r in ref['records'] if isinstance(r, dict) and r.get('kind') == 'three_step']
    assert mine == theirs
    assert np.array_equal(np.asarray(res['u']), np.asarray(ref['u']))


def test_5b_lazy_uR_on_rate_fallback_equals_eager(root, monkeypatch):
    """a REAL toy step (real setup, L re-formed per pass) with the first-attempt rate test forced to fire: the lazy u_R
    (free inputs, deferred action, L re-formed at u_n) == the eager u_R of the base _solve_g7 (the same net with the
    deferral off), bit for bit: the accepted state, the estimate and the attempt sequence (review D1, 30 Oct)"""
    from ml3d import models3d as M3
    d = _oof(root, 'A-free')
    C = D.make_case('toyA', None)
    h = C['plan']['rungs'][0]['dt']
    orig = R3.RHEM3._g7_rate

    def rate(self, rho, slow, k, st, fb, ent):
        if fb:                                          # the learned-start rate test fires on the first pass
            ent['reject'] = 'rate_fallback_to_rational'
            raise R3._PredFallback()
        return orig(self, rho, slow, k, st, fb, ent)
    out = {}
    for mode in ('lazy', 'eager'):
        sch = US.make_scheme(C['prob'], C['fields'], 'loop', net=M3.load_net(d), arm='A-free', first_step=False)
        if mode == 'eager':
            sch.ins = 'R'                                # the deferral off: rhem3 computes u_R eagerly (same free net)
        S, _ = sch.start_ramp1d(C['u0'], 0.0, h)
        S1, r1 = sch.step(S, h)                          # the rational first step (gives e_prev)
        monkeypatch.setattr(R3.RHEM3, '_g7_rate', rate)
        S2, r2 = sch.step(S1, h)
        monkeypatch.setattr(R3.RHEM3, '_g7_rate', orig)
        assert r2['kind'] == 'three_step' and r2['nn1u']['nn1_start'] == 1 and r2['nn1u']['rate_fb_R'] == 1
        out[mode] = (np.asarray(S2['u']), float(r2['e_est']), [a['attempt'] for a in r2['g7']['attempts']], r2['nn1u'])
    assert np.array_equal(out['lazy'][0], out['eager'][0]), 'lazy u_R start differs from the eager u_R'
    assert out['lazy'][1] == out['eager'][1] and out['lazy'][2] == out['eager'][2] == ['main', 'rational_fallback']
    assert out['lazy'][3]['lazy_uR'] == 1 and out['lazy'][3]['lazy_uR_Lreform'] == 1 and out['eager'][3]['lazy_uR'] == 0


# ------------------------------------------------------------------------------------------------ (6)
def test_6_first_step_estimate_and_override(root):
    from ml3d import models3d as M3
    d = _oof(root, 'A-free')
    C = D.make_case('toyA', None)
    R = C['plan']['rungs'][0]
    h = R['dt']
    plain = R3.RHEM3(C['prob'], fields=C['fields'], rules='g7')
    S, _ = plain.start_ramp1d(C['u0'], 0.0, h)
    _, rec = plain.step(S, h)
    assert rec['first'] and rec['kind'] == 'three_step'
    sch = US.make_scheme(C['prob'], C['fields'], 'loop', net=M3.load_net(d), arm='A-free', first_step=True)
    S2, _ = sch.start_ramp1d(C['u0'], 0.0, h)
    uR, _ = sch.rational_predictor(S2, h)
    sch._S_cur = S2
    assert sch._first_estimate(uR, h) == float(rec['e_prev_used'])          # the base formula, bit for bit
    # a step right after a sub-step fallback: switch on -> NN1 sets the start; switch off -> the rational first step
    for on in (True, False):
        sch = US.make_scheme(C['prob'], C['fields'], 'loop', net=M3.load_net(d), arm='A-free', first_step=on)
        S3, _ = sch.start_ramp1d(C['u0'], 0.0, h)
        sch._after_fb = True
        _, r3 = sch.step(S3, h)
        fl = r3['nn1u']
        if on:
            assert fl['first_override'] == 1 and fl['nn1_start'] == 1 and fl['after_fallback'] == 1 and not r3.get('first')
            assert fl['e_first'] == float(r3['e_prev_used']) and fl['e_first'] > 0
        else:
            assert fl.get('nn1_start') == 0 and r3.get('first')


# ------------------------------------------------------------------------------------------------ (7)
def test_7_reader_gate_and_selection(root):
    _base(root)
    p = _sel(root)
    for sp in ('train', 'val'):
        ok, rep = UD.check(root, 'base', sp, p)
        assert ok, rep
    r = next(UD.iter_records(root, ['base'], 'train'))
    for k in ('uR', 'uQ', 'uq', 'um', 'un', 'fq', 'fm', 'fn', 'kappa', 'speed', 'ustar'):
        assert k in r and np.asarray(r[k]).dtype == np.float64, k
    for k in ('after_fallback', 'q_geo', 'crate_p', 'has_target', 'third', 'h', 'dx'):
        assert k in r, k
    # the selection reader on REAL Job 1 files (fetched from ORCD 30 Oct): the measured fractions and the rules
    want = {'TGV_V00.475_k0.2094/r1': (1.00, True, False), 'SLABp_Ts0.875_w0.05542_k2.619/r2': (0.07, False, True),
            'HOT_A4_s0.055_k0.009448/r0': (0.00, False, False), 'HOT_A6.667_s0.075_k9.126e-05/r2': (1.00, True, True)}
    for k, (f, q, c) in want.items():
        cs = UD.cell_stats(os.path.join(FIX, 'n2_v3_3d_base', 'train', k))
        assert abs(cs['f_rate_reject'] - f) < 0.005, (k, cs['f_rate_reject'])
        assert UD.q_gt1(cs) == q and UD.cfl_gt1(cs) == c, (k, cs)
        assert UD.selected(cs, 'q_or_cfl') == (q or c) and UD.selected(cs, 'q_and_cfl') == (q and c)


# ------------------------------------------------------------------------------------------------ (8)
def test_8_models3d_float32_unchanged_and_float64():
    import importlib.util
    from ml3d import models3d as M3
    head = os.environ.get('NN1U_HEAD_MODELS3D')
    if not head or not os.path.exists(head):
        pytest.skip('NN1U_HEAD_MODELS3D not set')
    spec = importlib.util.spec_from_file_location('models3d_head', head)
    H = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(H)
    rng = np.random.default_rng(1)
    for kind, kw in (('P1', dict(arch='nn1d7', cin=37, cout=5, variant='sep', nconst=4)),
                     ('N2', dict(arch='dil4', cin=19, cout=5, variant='sep', nconst=5)), ('N3', {})):
        a, b = M3.build(kind, seed=3, **kw), H.build(kind, seed=3, **kw)
        la, lb = jax.tree_util.tree_leaves(a.params), jax.tree_util.tree_leaves(b.params)
        assert all(np.array_equal(np.asarray(x), np.asarray(y)) and x.dtype == y.dtype for x, y in zip(la, lb))
        assert a.meta == b.meta
        if kind == 'N3':
            f = rng.normal(size=9)
            assert np.array_equal(a.infer(f), b.infer(f))
        else:
            x = rng.normal(size=(kw['cin'], 4, 4, 4))
            c = rng.normal(size=kw['nconst'])
            assert np.array_equal(a.infer(x, c), b.infer(x, c))
    n64 = M3.build('P1', arch='nn1d7', cin=42, cout=5, variant='sep', nconst=4, seed=0, dtype='float64')
    assert n64.meta['dtype'] == 'float64' and all(l.dtype == np.float64 for l in jax.tree_util.tree_leaves(n64.params))
    y = n64.infer(rng.normal(size=(42, 4, 4, 4)), rng.normal(size=4))
    assert y.dtype == np.float64


# ------------------------------------------------------------------------------------------------ (9)
def test_9_training_winner_and_loop_stage(root, monkeypatch):
    from ml3d import models3d as M3
    models = os.path.join(root, 'models')
    names = []
    for arm in ('A-free', 'I-R'):
        d = _oof(root, arm)
        ok, why = UT.check_model(d, 'oof')
        assert ok, why
        names.append(os.path.basename(d))
    w = UT.winner(models, root, _sel(root), names=names)
    assert w['winner'] in names and w['candidates'][0]['common_val'] <= w['candidates'][-1]['common_val']
    W = _oof(root, 'A-free')                             # the loop lane of test 3 was made with this net
    if 'loop_A-free' not in ST:
        _loop(root, 'A-free', [], monkeypatch, net=W)
        ST['loop_A-free'] = W
    net, m = UT.train_stage(root, models, _sel(root), W, recipe_over=TINY)
    ok, why = UT.check_model(os.path.join(models, 'n1u_loop1'), 'loop', W, root, _sel(root))
    assert ok, why
    assert m['selection']['selected_weights_sha256'] == m['weights_sha256']
    os.rename(os.path.join(models, 'n1u_loop1'), os.path.join(models, 'n1u_loop1_moved'))   # the stage model recomputed
    net2, m2 = UT.train_stage(root, models, _sel(root), W, recipe_over=TINY)        # from the complete sub-models
    assert m2['selection']['selected_weights_sha256'] == m['selection']['selected_weights_sha256']
    assert m2['selection']['selected_model'] == m['selection']['selected_model']
    # the online validation lane (val split, N1_in) and the reports run on the toy
    UD.generate(root, 'val', 'val', 'toyB', _sel(root), os.path.join(models, 'n1u_loop1'), True)
    O = UV.online(root, _sel(root), 'val', ('val',))
    assert O['table']
    F = UV.feas(root, _sel(root))
    assert F['table'] and all(r['rho_n_med'] >= 0 for r in F['table'])
    A = UV.apriori(root, _sel(root), os.path.join(models, 'n1u_loop1'), ['base', 'loop'], ('val',))
    assert A['table'] and A['n_nonfinite_rho'] == 0
