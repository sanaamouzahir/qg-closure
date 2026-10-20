"""True resume of the JAX trainers (19 Oct, R12) and the D.5.3 harness in the repo (one-sided cost rule, R12) with the
row-level + stamp checks of `acceptance_jax mark`.
Resume: an interrupted fit continued from its per-epoch state equals the uninterrupted fit BIT FOR BIT (history, best
params, best epoch, Adam steps, Generator state), at every interruption epoch (before / at / after the lr drop, inside a
patience run); without a state the loop is the 673d8444 loop bit for bit. The jax tests skip when jax is not installed."""
import os, json, copy, tempfile, numpy as np, pytest
try:
    import jax  # noqa: F401
    from HighOrderIntegration.ml import models_jax as mj
    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False
from HighOrderIntegration import paths
from HighOrderIntegration.ml.training import d53 as D, acceptance_jax as acc

HERE = os.path.dirname(os.path.abspath(__file__))

def _skip():
    if HAVE_JAX: return False
    if hasattr(pytest, 'skip'): pytest.skip('jax not installed')
    return True

class _Stop(Exception): pass

# ---------------------------------------------------------------- the 673d8444 loop, verbatim (models_jax.fit at that commit)
def _fit_673d8444(params, spec, groups, val_groups, rng, batch, epochs=400, lr=2e-3, wd=1e-6, patience=40, lr_drop_epoch=80, lr_drop=0.3):
    jnp = mj.jnp; step = mj.make_step(spec, wd=wd); sse = mj.make_sse(spec)
    p = mj.to_device(params); st = mj.adam_init(p); m, v, t = st['m'], st['v'], 0
    best, best_p, best_ep, bad, hist = np.inf, None, -1, 0, []
    for ep in range(epochs):
        losses = []; sizes = []
        for gi, (A, B) in enumerate(groups):
            perm = rng.permutation(len(A))
            for i in range(0, len(A), batch):
                idx = perm[i:i + batch]; t += 1
                p, m, v, loss = step(p, m, v, jnp.float64(t), jnp.float64(lr), jnp.asarray(A[idx]), jnp.asarray(B[idx]))
                losses.append(loss); sizes.append(len(idx))
        L = np.array([float(x) for x in losses])
        tl = float(np.sum(L * np.array(sizes)) / max(np.sum(sizes), 1))
        vg = mj.group_mse(p, val_groups, sse); vl = float(np.mean(vg))
        hist.append((tl, vl))
        if vl < best - 1e-12: best, best_p, best_ep, bad = vl, [jnp.array(q) for q in p], ep, 0
        else:
            bad += 1
            if patience is not None and bad >= patience: break
        if ep == lr_drop_epoch: lr *= lr_drop
    return mj.to_numpy(best_p), dict(best_val=best, best_epoch=best_ep, epochs_run=len(hist), history=hist, steps=t)

def _est_data(seed=2, n=300):
    rng = np.random.default_rng(seed); X = rng.standard_normal((n, 9)); Y = np.tanh(X[:, :1]) * 0.3 + 0.05 * rng.standard_normal((n, 1))
    Xv = rng.standard_normal((60, 9)); Yv = np.tanh(Xv[:, :1]) * 0.3
    return [(X, Y)], [(Xv, Yv)]

def _pred_data():
    rng = np.random.default_rng(5)
    G = [(rng.standard_normal((27, 10, 24)), 0.1 * rng.standard_normal((27, 1, 24))), (rng.standard_normal((25, 10, 16)), 0.1 * rng.standard_normal((25, 1, 16)))]
    Gv = [(rng.standard_normal((3, 10, 16)), 0.1 * rng.standard_normal((3, 1, 16))), (rng.standard_normal((11, 10, 24)), 0.1 * rng.standard_normal((11, 1, 24)))]
    return G, Gv

EST = dict(epochs=20, lr=3e-2, patience=3, lr_drop_epoch=3, batch=64)       # big lr: non-improving epochs -> the patience counter runs

def _same(a, b):
    """bit-for-bit equality of two fit results"""
    (pa, ia), (pb, ib) = a, b
    assert [tuple(h) for h in ia['history']] == [tuple(h) for h in ib['history']], (ia['history'], ib['history'])
    assert ia['best_epoch'] == ib['best_epoch'] and ia['steps'] == ib['steps'] and ia['best_val'] == ib['best_val']
    assert len(pa) == len(pb) and all(np.array_equal(x, y) for x, y in zip(pa, pb))

def test_fit_without_state_is_the_673d8444_loop():
    if _skip(): return
    G, Gv = _est_data(); spec = mj.arch('estimator'); c = dict(EST); batch = c.pop('batch')
    ref = _fit_673d8444(mj.init(spec, np.random.default_rng(4)), spec, G, Gv, np.random.default_rng(0), batch, **c)
    new = mj.fit(mj.init(spec, np.random.default_rng(4)), spec, G, Gv, np.random.default_rng(0), batch, **c)
    _same(ref, new); assert ref[1]['epochs_run'] < EST['epochs']                   # the case early-stops (patience exercised)
    G, Gv = _pred_data(); spec = mj.arch('small', 10)
    r1 = np.random.default_rng(0); ref = _fit_673d8444(mj.init(spec, r1), spec, G, Gv, r1, 32, epochs=6, patience=50, lr_drop_epoch=2)
    r2 = np.random.default_rng(0); new = mj.fit(mj.init(spec, r2), spec, G, Gv, r2, 32, epochs=6, patience=50, lr_drop_epoch=2)
    _same(ref, new)

def _interrupted(spec, G, Gv, make_rng, init_seed, batch, k, state, **c):
    """run fit with a state, raise after epoch k (state already written), then resume in a FRESH call with garbage params
    and a fresh Generator (both must be ignored / overwritten by the state)"""
    def stop(e):
        if e['epoch'] == k: raise _Stop()
    r = make_rng(); p0 = mj.init(spec, r if init_seed is None else np.random.default_rng(init_seed))
    try: mj.fit(p0, spec, G, Gv, r, batch, state_path=state, on_epoch=stop, **c); finished_before = True
    except _Stop: finished_before = False
    S = mj.load_state(state)
    junk = [np.full_like(q, 7.0) for q in p0]; r2 = np.random.default_rng(12345)
    out = mj.fit(junk, spec, G, Gv, r2, batch, state_path=state, resume=True, **c)
    return out, S, finished_before, r2

def test_resume_is_bit_identical_at_every_epoch_estimator():
    if _skip(): return
    G, Gv = _est_data(); spec = mj.arch('estimator'); c = dict(EST); batch = c.pop('batch')
    r_ref = np.random.default_rng(0); ref = mj.fit(mj.init(spec, np.random.default_rng(4)), spec, G, Gv, r_ref, batch, **c)
    n = ref[1]['epochs_run']; saw_bad = saw_after_drop = False
    with tempfile.TemporaryDirectory() as d:
        for k in range(n):
            st = os.path.join(d, f's{k}.pkl')
            out, S, fin, r2 = _interrupted(spec, G, Gv, lambda: np.random.default_rng(0), 4, batch, k, st, **c)
            _same(ref, out); assert r2.bit_generator.state == r_ref.bit_generator.state     # the permutation stream continues exactly
            assert out[1]['resumed_from'] == S['next_epoch'] == k + 1 and len(out[1]['segments']) == 2
            saw_bad |= S['bad'] > 0; saw_after_drop |= S['next_epoch'] > EST['lr_drop_epoch'] + 1 and S['lr'] != EST['lr']
    assert saw_bad and saw_after_drop                                                   # patience counter and lr drop both carried

def test_resume_is_bit_identical_predictor_shared_generator():
    """the predictor draws init AND permutations from one Generator: the saved bit_generator state carries the stream"""
    if _skip(): return
    G, Gv = _pred_data(); spec = mj.arch('small', 10); c = dict(epochs=6, patience=50, lr_drop_epoch=2)
    r = np.random.default_rng(0); ref = mj.fit(mj.init(spec, r), spec, G, Gv, r, 32, **c)
    with tempfile.TemporaryDirectory() as d:
        for k in (0, 2, 3, 4):
            out, S, _, _ = _interrupted(spec, G, Gv, lambda: np.random.default_rng(0), None, 32, k, os.path.join(d, f'p{k}.pkl'), **c)
            _same(ref, out)

# ---------------------------------------------------------------- R20a: default path vs golden bytes of 673d8444
GOLDEN = os.path.join(HERE, 'golden', 'r20a_673d8444.json')

def _golden_module():
    import importlib.util
    sp = importlib.util.spec_from_file_location('r20a_golden', os.path.join(HERE, 'golden', 'r20a_golden.py'))
    g = importlib.util.module_from_spec(sp); sp.loader.exec_module(g); return g

def test_default_path_bit_identical_to_673d8444_golden():
    """R20a + R20b: every ML2 option at its default, a short fixed-seed f64 run of the estimator and the predictor (tests/golden/
    r20a_golden.py) gives loss curves and final parameters BIT-identical to the golden bytes that the 673d8444 code wrote
    in a separate clone (L008: independent operand, not a recomputation through this tree). Checked twice: without a
    resume state, and with one as the trainers call fit (state_path + resume=True on a fresh path + their config_extra).
    R20c (Sanaa 2026-10-20, replaces R20b's 4 ulp, which ORCD exceeded with 7-19 ulp, |diff| <= 1.9e-16): the golden bytes
    were made on the laptop; on another host XLA CPU code generation moves the last bits, so each float64 value may differ
    by a RELATIVE 1e-10 (REL_TOL_R20C; keys, shapes, ints exact; non-finite fails). Sensitivity: a 1e-6 relative change of
    every init weight must still FAIL the comparison (check below; its gap is reported)."""
    if _skip(): return
    g = _golden_module()
    with open(GOLDEN) as fh: G0 = json.load(fh)
    assert G0['source_commit'].startswith('673d8444'), G0['source_commit']
    gold = g.decode(G0['arrays'])
    from HighOrderIntegration.ml.training import train_estimator_jax as E, train_predictor_jax as P
    ce = E.resume_config('mse', None, 0, 0); cp = P.resume_config('small', 'small', None, P.E_PREV_EST_DEFAULT, 'u1', 0)
    extra = dict(est_a=ce, est_b=ce, pred_a=cp, pred_b=cp)
    keys = sorted(gold); worst = 0.0
    with tempfile.TemporaryDirectory() as d:
        for label, kw in (('no state', lambda run: {}),
                          ('trainer call', lambda run: dict(state_path=os.path.join(d, run + '.pkl'), resume=True, on_epoch=lambda e: None,
                                                            config_extra=extra[run]))):
            new = g.to_arrays(g.runs(kw))
            assert keys == sorted(new), (label, sorted(set(keys) ^ set(new)))
            probs, w = g.compare(gold, new, rel_tol=g.REL_TOL_R20C)                  # R20c: <= 1e-10 relative per value
            assert not probs, (label, probs[:5]); worst = max(worst, w)
    sc = {r: gold[f'{r}/scalars'] for r in g.RUNS}; hb = gold['est_b/history'][:, 1]
    assert sc['est_a'][1] == 6 and sc['pred_a'][1] == 4 and sc['pred_b'][1] == 6 and sc['est_b'][1] > 4      # past the lr drops
    assert np.any(np.diff(hb) > 0) and sc['est_b'][0] < sc['est_b'][1] - 1     # non-improving epochs: the patience counter ran
    # sensitivity (R20c): the tolerant comparison still FAILS on a 1e-6 relative change of every init weight
    sprobs, sens = g.compare(gold, g.to_arrays(g.runs(init_map=lambda P: [np.asarray(q, float) * (1 + g.SENS_REL_R20C) for q in P])),
                             rel_tol=g.REL_TOL_R20C)
    print(f'R20c: max relative gap {worst:.3e} (tolerance {g.REL_TOL_R20C:g}); sensitivity 1e-6 rel init -> gap {sens:.3e}, {len(sprobs)} keys fail')
    assert sprobs and sens > g.REL_TOL_R20C, ('1e-6 rel init change not detected', sens)
    rep = os.environ.get('HOI_CARRY_REPORT')                                           # read by acceptance_jax.carry (R20c record)
    if rep:
        import socket
        with open(rep, 'w') as fh: json.dump(dict(max_rel_gap=worst, rel_tol=g.REL_TOL_R20C, sensitivity_rel_init=g.SENS_REL_R20C,
                                                  sensitivity_rel_gap=sens, sensitivity_failed_keys=len(sprobs), host=socket.gethostname(),
                                                  golden=os.path.abspath(GOLDEN), golden_commit=G0['source_commit']), fh)

def test_r20c_rel_compare():
    """R20c tolerance: 1e-10 relative per value. 20 ulp and 1e-11 relative pass, 1e-9 relative fails, non-finite fails
    (inf == inf bit-identical passes), keys / shapes / dtypes / ints exact, +-0 equal"""
    g = _golden_module(); x = np.array([1.0, -3.5, 0.0, 1e-300, 2.5e-17]); T = g.REL_TOL_R20C
    assert T == 1e-10
    def step(v, n):
        for _ in range(n): v = np.nextafter(v, np.inf)
        return v
    assert g.compare({'a': x}, {'a': x}) == ([], 0.0) and g.compare({'a': x}, {'a': x}, T) == ([], 0.0)
    p, w = g.compare({'a': x}, {'a': step(x, 20)}, T); assert p == [] and 0 < w < 1e-14       # 20 ulp everywhere (0 -> subnormal: / tiny)
    nz = x[x != 0]
    assert g.compare({'a': nz}, {'a': step(nz, 1)})[0]                                        # rel_tol 0 = exact
    assert g.compare({'a': nz}, {'a': nz * (1 + 1e-11)}, T)[0] == [] and g.compare({'a': nz}, {'a': nz * (1 + 1e-9)}, T)[0]
    assert g.compare({'a': x}, {'a': -x}, T)[0] and g.compare({'a': x}, {'a': np.where(x == 1.0, np.nan, x)}, T)[0]
    assert g.compare({'a': x}, {'a': np.where(x == 1.0, np.inf, x)}, T)[0]
    y = np.where(x == 1.0, np.inf, x); assert g.compare({'a': y}, {'a': y.copy()}, T) == ([], 0.0)
    assert g.compare({'a': x}, {'b': x}, T)[0] and g.compare({'a': x}, {'a': x[:3]}, T)[0]
    assert g.compare({'i': np.array([1])}, {'i': np.array([2])}, T)[0] and g.compare({'a': x}, {'a': x.astype(np.float32)}, T)[0]
    assert g.rel_gap(np.array([0.0]), np.array([-0.0]))[0] == 0 and g.ulp_gap(np.array([0.0]), np.array([-0.0]))[0] == 0

def test_resume_refuses_changed_ml2_options():
    """R20a fix 1: a resume with any training-changing ML2 option changed raises ResumeMismatch. Estimator: loss,
    under_weight (in fit's own config and in config_extra), seed. Predictor: features, e_prev_est, target, size / layer spec."""
    if _skip(): return
    from HighOrderIntegration.ml.training import train_estimator_jax as E, train_predictor_jax as P
    G, Gv = _est_data(); spec = mj.arch('estimator'); c = dict(epochs=2, patience=None)
    def mismatch(st, spec_, G_, Gv_, batch=64, **kw):
        try: mj.fit(mj.init(spec_, np.random.default_rng(4)), spec_, G_, Gv_, np.random.default_rng(0), batch, state_path=st, resume=True, **c, **kw)
        except mj.ResumeMismatch: return True
        return False
    with tempfile.TemporaryDirectory() as d:
        st = os.path.join(d, 'e.pkl'); mse = E.resume_config('mse', None, 0, 0)
        mj.fit(mj.init(spec, np.random.default_rng(4)), spec, G, Gv, np.random.default_rng(0), 64, state_path=st, **c, config_extra=mse)
        assert not mismatch(st, spec, G, Gv, config_extra=mse)                                               # same options: resumes
        assert mismatch(st, spec, G, Gv, under_weight=3.0, config_extra=E.resume_config('asym', 3.0, 0, 0))  # loss + under_weight
        assert mismatch(st, spec, G, Gv, config_extra=E.resume_config('asym', 3.0, 0, 0))                   # config_extra alone
        assert mismatch(st, spec, G, Gv, under_weight=3.0, config_extra=mse)                                # under_weight alone (fit)
        assert mismatch(st, spec, G, Gv, config_extra=E.resume_config('mse', None, 1, 1))                   # seed
        assert mismatch(st, spec, G, Gv)                                                                     # no config_extra at all
        st2 = os.path.join(d, 'e2.pkl')
        mj.fit(mj.init(spec, np.random.default_rng(4)), spec, G, Gv, np.random.default_rng(0), 64, state_path=st2, under_weight=3.0, **c,
               config_extra=E.resume_config('asym', 3.0, 0, 0))
        assert not mismatch(st2, spec, G, Gv, under_weight=3.0, config_extra=E.resume_config('asym', 3.0, 0, 0))
        assert mismatch(st2, spec, G, Gv, under_weight=2.0, config_extra=E.resume_config('asym', 2.0, 0, 0))  # another under_weight
        assert mismatch(st2, spec, G, Gv, config_extra=mse)                                                  # back to mse
        H, Hv = _pred_data(); ps = mj.arch('small', 10)
        base = P.resume_config('small', 'small', None, P.E_PREV_EST_DEFAULT, 'u1', 0)
        st3 = os.path.join(d, 'p.pkl')
        mj.fit(mj.init(ps, np.random.default_rng(0)), ps, H, Hv, np.random.default_rng(0), 32, state_path=st3, **c, config_extra=base)
        assert not mismatch(st3, ps, H, Hv, batch=32, config_extra=base)
        for k, v in (('features', 'reg'), ('e_prev_est', 'exact'), ('target', 'u1_tight'), ('size', 's180'), ('arch', 'tiny2'), ('seed', 1)):
            assert mismatch(st3, ps, H, Hv, batch=32, config_extra=dict(base, **{k: v})), k
        assert P.resume_config('small', 'small', 'reg', 'exact', 'u1', 0) != P.resume_config('small', 'small', 'reg', P.E_PREV_EST_DEFAULT, 'u1', 0)
        for sz in ('tiny2', 's24', 's8'):                                                # another size: shapes / spec differ
            a = mj.SIZE_SWEEP.get(sz, sz)
            if a == 'small': continue
            assert mismatch(st3, mj.arch(a, 10), H, Hv, batch=32, config_extra=dict(base, size=sz, arch=a)), sz
            assert mismatch(st3, ps, H, Hv, batch=32, config_extra=dict(base, size=sz, arch=a)), sz           # config alone
        # the trainers pass the real options through to fit (source check: the call sites)
        for f, needles in (('train_estimator_jax.py', ('config_extra=resume_config(loss, uw, seed, perm_seed)', 'dict(under_weight=uw)')),
                           ('train_predictor_jax.py', ('config_extra=resume_config(size_req, size, features, e_prev_est, target, seed, **({} if variant is None else dict(variant=variant, hinge_lambda=hl)))',))):
            src = open(os.path.join(HERE, '..', 'HighOrderIntegration', 'ml', 'training', f)).read()
            for n in needles: assert n in src, (f, n)

def test_d5_scope_manifest_line():
    """R20a: a run with an ML2 opt-in records 'D.5 scope: default path; option <x> not acceptance-tested'; defaults record nothing"""
    from HighOrderIntegration.ml.training.train_estimator_jax import d5_scope, D5_SCOPE_OPTIONS
    assert list(D5_SCOPE_OPTIONS) == acc.CARRY_NOT_COVERED == ['loss/under_weight', 'features/e_prev_est', 'target', 'predictor sizes', 'predictor variant']
    assert d5_scope(**{k: None for k in D5_SCOPE_OPTIONS}) == ''
    s = d5_scope(**{'loss/under_weight': 'asym (under_weight 3.0)', 'target': None})
    assert s == 'D.5 scope: default path; option loss/under_weight=asym (under_weight 3.0) not acceptance-tested', s
    s = d5_scope(**{'features/e_prev_est': 'reg (e_prev_est exact)', 'target': 'u1_tight', 'predictor sizes': 's24'})
    assert s.count('D.5 scope: default path; option ') == 3 and 'target=u1_tight not acceptance-tested' in s
    try: d5_scope(lr=1.0); raise AssertionError('unknown option accepted')
    except ValueError: pass
    for f in ('train_estimator_jax.py', 'train_predictor_jax.py'):                       # both trainers write it into the manifest
        src = open(os.path.join(HERE, '..', 'HighOrderIntegration', 'ml', 'training', f)).read()
        assert "man['d5_scope'] = sc" in src, f

def test_resume_refuses_other_config_and_finished_state_is_a_no_op():
    if _skip(): return
    G, Gv = _est_data(); spec = mj.arch('estimator'); c = dict(EST); batch = c.pop('batch')
    with tempfile.TemporaryDirectory() as d:
        st = os.path.join(d, 's.pkl')
        full = mj.fit(mj.init(spec, np.random.default_rng(4)), spec, G, Gv, np.random.default_rng(0), batch, state_path=st, **c)
        assert mj.load_state(st)['finished'] is True
        again = mj.fit(mj.init(spec, np.random.default_rng(9)), spec, G, Gv, np.random.default_rng(9), batch, state_path=st, resume=True, **c)
        _same(full, again)                                                              # nothing retrained
        for bad in (dict(c, lr=1e-3), dict(c, patience=5), dict(c, epochs=30)):
            try: mj.fit(mj.init(spec, np.random.default_rng(4)), spec, G, Gv, np.random.default_rng(0), batch, state_path=st, resume=True, **bad); raise AssertionError(bad)
            except mj.ResumeMismatch: pass
        G2 = [(G[0][0] + 1e-9, G[0][1])]
        try: mj.fit(mj.init(spec, np.random.default_rng(4)), spec, G2, Gv, np.random.default_rng(0), batch, state_path=st, resume=True, **c); raise AssertionError('other data')
        except mj.ResumeMismatch: pass

def test_trainer_resume_policy():
    """resume_setup: a state without --resume/--fresh is refused; --fresh moves it aside; --resume on a finished state with a
    complete manifest is a no-op; --resume without a state starts from scratch"""
    if _skip(): return
    from HighOrderIntegration.ml.training.train_estimator_jax import resume_setup, STATE
    with tempfile.TemporaryDirectory() as d:
        st, done = resume_setup(d, resume=True); assert done is None and not os.path.exists(st)
        G, Gv = _est_data(); spec = mj.arch('estimator')
        mj.fit(mj.init(spec, np.random.default_rng(4)), spec, G, Gv, np.random.default_rng(0), 64, epochs=2, patience=None, state_path=os.path.join(d, STATE))
        try: resume_setup(d); raise AssertionError('state silently overwritten')
        except SystemExit: pass
        try: resume_setup(d, resume=True, fresh=True); raise AssertionError('exclusive flags accepted')
        except SystemExit: pass
        assert resume_setup(d, resume=True)[1] is None                                  # manifest absent: not complete -> resume
        json.dump(dict(complete=True, best_epoch=1), open(os.path.join(d, 'manifest.json'), 'w'))
        assert resume_setup(d, resume=True)[1]['complete'] is True                      # finished + complete -> nothing to do
        st, done = resume_setup(d, fresh=True); assert done is None and not os.path.exists(st)
        assert any(f.startswith(STATE + '.replaced-') for f in os.listdir(d))

def test_sbatch_passes_resume_by_default():
    s = open(os.path.join(HERE, '..', 'scripts', 'orcd_train.sbatch')).read()
    assert 'if [ "${FRESH:-0}" = 1 ]; then X+=(--fresh); elif [ "${RESUME:-1}" = 1 ]; then X+=(--resume); fi' in s
    assert s.count('--no-gate --fresh') == 2                                            # accept-mode jaxlegacy nets always from scratch

def _carry_block(s):
    i = s.index('if [ "$MODE" = carry ]; then'); return s[i:s.index('\nfi\n', i) + 4]

def test_sbatch_carry_mode_static():
    """MODE=carry (R20/R20a as a Slurm job): FROM required, the module is called (no inline python, no heredoc: L017),
    CPU JAX forced (golden bytes are CPU f64), the marker is re-checked, LF endings, accept/train branches still reached."""
    b = open(os.path.join(HERE, '..', 'scripts', 'orcd_train.sbatch'), 'rb').read()
    assert b'\r' not in b                                                               # LF only (bash breaks on CRLF)
    s = b.decode(); blk = _carry_block(s)
    assert '<<' not in s and 'python -c' not in s and 'python - ' not in s              # L017: no heredoc / inline python
    assert '[ -n "${FROM:-}" ] ||' in blk and 'exit 2; }' in blk.split('\n')[1]          # FROM required, refused before anything runs
    assert '[ -f "$FROM" ] ||' in blk
    assert 'ACC="python -m HighOrderIntegration.ml.training.acceptance_jax"' in s
    assert '$ACC carry --from "$FROM" ||' in blk and '$ACC check-marker ||' in blk
    assert blk.index('$ACC carry') < blk.index('$ACC check-marker')
    assert 'export JAX_PLATFORMS=cpu' in blk and blk.index('JAX_PLATFORMS') < blk.index('$ACC carry')
    assert 'MARKER' not in blk.replace('D5_ACCEPTED', '')                               # no marker override: fixed path
    assert '--marker' not in blk and '--to' not in blk
    i_acc, i_carry, i_train = s.index('if [ "$MODE" = accept ]'), s.index('if [ "$MODE" = carry ]'), s.index('[ "$MODE" = train ] ||')
    assert i_acc < i_carry < i_train and blk.rstrip().endswith('exit 0\nfi')            # carry never falls through to train
    assert s.index('source "$VENV/bin/activate"') < i_acc and s.index('export HOI_MODELS=') < i_acc   # same env setup as accept

def _git_bash():
    import shutil
    if os.name == 'nt':                                                                 # not System32 bash.exe (WSL)
        for c in (r'C:\Program Files\Git\bin\bash.exe', r'C:\Program Files (x86)\Git\bin\bash.exe'):
            if os.path.exists(c): return c
        return None
    return shutil.which('bash')

def test_sbatch_carry_mode_refuses_without_from():
    """run the script: MODE=carry without FROM (or with a missing file) exits 2 with a clear message, before any python."""
    import subprocess
    bash = _git_bash()
    if bash is None:
        if hasattr(pytest, 'skip'): pytest.skip('no bash')
        return
    sb = os.path.abspath(os.path.join(HERE, '..', 'scripts', 'orcd_train.sbatch'))
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, 'venv', 'bin')); open(os.path.join(d, 'venv', 'bin', 'activate'), 'w').close()
        env = {k: v for k, v in os.environ.items() if k not in ('FROM', 'MARKER', 'HOI_MODELS')}
        env.update(MODE='carry', SLURM_SUBMIT_DIR=d.replace('\\', '/'), VENV=os.path.join(d, 'venv').replace('\\', '/'), HOI_ROOT=d.replace('\\', '/'))
        r = subprocess.run([bash, sb.replace('\\', '/')], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 2 and 'MODE=carry needs FROM=' in r.stdout, (r.returncode, r.stdout, r.stderr)
        env['FROM'] = os.path.join(d, 'missing.json').replace('\\', '/')
        r = subprocess.run([bash, sb.replace('\\', '/')], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 2 and 'is not a file' in r.stdout, (r.returncode, r.stdout, r.stderr)

# ---------------------------------------------------------------- D.5.3 (R12)
# the 19 Oct ORCD run (job 26416442, d53_26416442.out): S1 cheaper by 6.72 % -> passes under the one-sided rule
ROWS_19OCT = [('Heater1D(S=50.0)', 16, 1.7140e-05, 1333.0, 1.7058e-05, 1333.0), ('HotSpot1D(S=None)', 16, 1.4648e-06, 1485.7, 1.4679e-06, 1446.7),
              ('Heater1D(S=150.0)', 16, 1.5606e-06, 1750.6, 1.5656e-06, 1633.0)]

def _res(rows=ROWS_19OCT, commit='abcdef1234567890', models=None):
    out = []
    for lab, N, ec, cc, ej, cj in rows:
        v = D.row_verdict(ec, cc, ej, cj, True)
        out.append(dict(setting=lab, Nt=N, err_clean=ec, cost_clean=cc, err_clean_pinned=ec, cost_clean_pinned=cc, clean_matches_pinned=True,
                        err_jaxlegacy=ej, cost_jaxlegacy=cj, **v))
    return {'pass': all(r['passed'] for r in out), 'check': 'D.5.3', 'rule': D.RULE, 'ruling': D.RULING, 'rows': out,
            'models': models or paths.MODELS, 'deployed_commit': commit, 'commit_source': 'test', 'd53_sha256': D.sha256_file(D.__file__),
            'test_regression_sha256': D.sha256_file(D.regression_module_path()), 'date': 'test'}

def test_d53_cost_rule_is_one_sided():
    v = D.row_verdict(1.5606e-06, 1750.6, 1.5656e-06, 1633.0, True)                    # S1: -6.72 % cost, +0.32 % error
    assert v['passed'] and abs(v['rel_cost_diff'] + 0.0672) < 1e-3
    assert D.row_verdict(1.0, 100.0, 1.0, 104.99, True)["passed"]                       # +4.99 % cost passes (bound: <= 5 %)
    assert not D.row_verdict(1.0, 100.0, 1.0, 105.1, True)['passed']                    # > 5 % MORE costly fails
    assert D.row_verdict(1.0, 100.0, 1.0, 50.0, True)['passed']                         # any cheaper row passes
    for ej in (0.949, 1.051): assert not D.row_verdict(1.0, 100.0, ej, 100.0, True)['passed']   # error stays two-sided
    assert not D.row_verdict(1.0, 100.0, float('nan'), 100.0, True)['passed']
    assert not D.row_verdict(1.0, 100.0, 1.0, 100.0, False)['passed']                   # -clean must reproduce its pinned row

def test_d53_result_needs_row_level_fields():
    good = _res(); assert D.problems(good) == []
    bad = copy.deepcopy(good); del bad['rows'][1]['cost_jaxlegacy']; assert any('lacks' in p for p in D.problems(bad))
    bad = copy.deepcopy(good); bad['rows'] = bad['rows'][:2]; assert D.problems(bad)                         # row count
    bad = copy.deepcopy(good); bad['rows'][2]['cost_jaxlegacy'] = 1900.0; assert D.problems(bad)              # pass:true, row fails
    bad = copy.deepcopy(good); bad['rows'][0]['passed'] = False; assert D.problems(bad)                      # recorded != recomputed
    bad = copy.deepcopy(good); bad['rule'] = '|err| and |cost| within 5 %'; assert D.problems(bad)          # not the R12 rule
    bad = copy.deepcopy(good); del bad['deployed_commit']; assert D.problems(bad)                           # no commit stamp
    assert D.problems({'pass': True}) and D.problems([1])                                                    # "pass": true alone is not enough
    two_sided = _res([ROWS_19OCT[2]] * 3)                                                                    # still distinct settings required
    assert any('distinct' in p for p in D.problems(two_sided))

def test_mark_checks_d53_stamps_against_this_tree():
    st = dict(commit='abcdef1234567890', source='test', dirty=False, manifest_problems=[])
    assert acc.d53_problems(_res(), st) == []
    assert acc.d53_problems(_res(commit='abcdef1'), st) == []                           # short id = prefix match
    assert acc.d53_problems(_res(commit='1234567'), st)                                 # ran on another commit
    assert acc.d53_problems(_res(models='/elsewhere/models'), st)                       # other nets
    r = _res(); r['d53_sha256'] = '0' * 64; assert acc.d53_problems(r, st)              # made by another d53.py (e.g. the ORCD harness)
    r = _res(); r['test_regression_sha256'] = '0' * 64; assert acc.d53_problems(r, st)
    assert acc.stamp_problems(dict(commit=None, manifest_problems=['none'])) and acc.stamp_problems(dict(commit='abcdef1', source='git', dirty=True))
    assert acc.same_commit('673d8444', '673d8444f714a050b2af9ebf612216c75ec1621a') and not acc.same_commit('673d', '673d8444')

def test_commit_stamp_from_deploy_manifest():
    from test_models_jax import deploy_stamp
    old = os.environ.get('HOI_DEPLOYED_COMMIT')
    with tempfile.TemporaryDirectory() as d:
        try:
            f = deploy_stamp(d, '673d8444'); s = acc.commit_stamp()
            assert s['commit'] == '673d8444' and s['manifest_problems'] == [] and acc.stamp_problems(s) == []
            lines = open(f).read().splitlines(); open(f, 'w').write('\n'.join([lines[0], lines[1].replace(lines[1][:4], 'ffff')] + lines[2:]) + '\n')
            s = acc.commit_stamp(); assert s['manifest_problems'] and acc.stamp_problems(s)              # a code file differs from the deploy
            open(f, 'w').write('\n'.join(lines[:1] + lines[2:]) + '\n'); assert acc.stamp_problems(acc.commit_stamp())   # a code file missing
        finally:
            if old is None: os.environ.pop('HOI_DEPLOYED_COMMIT', None)
            else: os.environ['HOI_DEPLOYED_COMMIT'] = old

# ---------------------------------------------------------------- R20 carry-forward
def test_carry_forward_marker():
    """carry writes a marker valid for THIS code that records the old marker sha, both code hashes, the R20 ruling and the
    bit-identity test names; it refuses on failing tests, other data, a non-accepted old marker, unchanged code"""
    import hashlib
    from test_models_jax import deploy_stamp
    old_models, old_env = paths.MODELS, os.environ.get('HOI_DEPLOYED_COMMIT')
    with tempfile.TemporaryDirectory() as d:
        try:
            src = os.path.join(d, 'old'); os.makedirs(src); paths.MODELS = os.path.join(d, 'new'); os.makedirs(paths.MODELS)
            f53 = os.path.join(d, 'D53.json'); open(f53, 'w').write('{"pass": true}')
            fp = acc.fingerprint(); oldfp = dict(fp, code_sha256='0' * 64)
            om = dict(accepted=True, rule='D.5.2 R1', curves={'pred': {'onset_epoch': 26}}, band_exceptions={}, fingerprint=oldfp, models=src,
                      model_names=acc.MODEL_NAMES, d53=f53, date='2026-10-19 18:51')
            of = os.path.join(src, acc.MARKER); json.dump(om, open(of, 'w'), indent=1)
            deploy_stamp(d, 'feedbeef12345')
            def refused(m=None, tests=(True, 'ok')):
                if m is not None: json.dump(m, open(of, 'w'))
                try: acc.carry(of, run_tests=lambda: tests); return False
                except SystemExit: return True
                finally: json.dump(om, open(of, 'w'), indent=1)
            assert refused(tests=(False, '1 failed'))                                   # the bit-identity tests must pass
            assert refused(dict(om, accepted=False))
            assert refused(dict(om, fingerprint=dict(oldfp, data='/other/data')))       # a carry covers code only
            assert refused(dict(om, fingerprint=fp))                                    # code unchanged: nothing to carry
            assert refused(dict(om, d53=os.path.join(d, 'missing.json')))
            assert not os.path.exists(acc._p(acc.MARKER))                               # nothing written by a refusal
            out = acc.carry(of, run_tests=lambda: (True, '3 passed'))
            m = json.load(open(out)); c = m['carried_forward']
            assert c['ruling'] == acc.CARRY_RULING == 'Sanaa 2026-10-19: resume patch, acceptance carried forward'
            assert c['from_marker_sha256'] == hashlib.sha256(open(of, 'rb').read()).hexdigest() and c['from_code_sha256'] == '0' * 64
            assert c['to_code_sha256'] == fp['code_sha256'] and c['to_commit'] == m['commit'] == 'feedbeef12345'
            assert set(c['tests']) == {'training without resume bit-identical to 673d8444', 'resume bit-identical to an uninterrupted run',
                                       'default-path training bit-identical to 673d8444 (stored golden bytes, R20a)'}
            assert c['scope'] == 'default path' and c['not_covered'] == ['loss/under_weight', 'features/e_prev_est', 'target', 'predictor sizes', 'predictor variant']
            assert 'R20a' in c['scope_ruling']
            assert c['golden_comparison']['ruling'] == acc.R20C == 'R20c: relative tolerance 1e-10 (Sanaa 2026-10-20)'
            assert m['curves'] == om['curves'] and acc.marker_problems() == [], acc.marker_problems()
            for v in acc.CARRY_TESTS.values():                                          # the named tests exist in this file
                for t in v: assert t.split('::')[1] in globals(), t
        finally:
            paths.MODELS = old_models
            if old_env is None: os.environ.pop('HOI_DEPLOYED_COMMIT', None)
            else: os.environ['HOI_DEPLOYED_COMMIT'] = old_env
