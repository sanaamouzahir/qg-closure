"""ml3d/g7/tests/test_job2_fixes.py -- the tests of the Job 2 fixes (spec experiments/S5_3d/spec/
NN2_3d_g7port_job2_fixes_spec.md v1, Sanaa 28 Oct), laptop CPU, a 4^3 toy, seconds per trace:
  (1) defect 1: bit-identical to Job 1's code (48ad6384, exported with git archive) whenever every rate is finite -- with
      no net and with a net in the loop -- and a NaN pass-1 secant now rejects at once with p and m untouched (the old code
      makes up p = 0.3 p: shown, so the test can fail, L008);
  (2) ruling 3 (spec v2 3' / 3'', 28 Oct pass-0 ruling): ONE function gives q_in (the 1-D g7 net q with pass0_q='train':
      k = 0 min(1, p); min(1, s_k) after a net pass; qphi_k after a pass with no net); the net is fed it, the record stores
      it as q_in, the trainer reads it -- bit for bit on traces with the net in the loop at gate 0 and gate 0.2 (k = 0,
      gate-on, gate-off, net after a gate-off pass): q, every float32 net-input channel, the output scale; Job 1's base
      rows: q_in == g7_q_in at k >= 1, rate == g7_q_in(0, p) at k = 0;
  (3) ruling 1 (placeholder = p still its seed) and the pass-0 q_in = min(1, p) rebuilt with the fixed p: the loader's
      rebuild on records WRITTEN BY JOB 1's CODE with a NaN pass 1, against the attempt truth logged independently by the
      driver; zero changes on fixed-code records;
  (4) the rebuild's corner cases on synthetic traces (unseen attempts, contradictions STOP, missing traces STOP);
  (5) audit 5 / 6 / 7 and L026: the constants' population = the trained population, the q >= 1 band, trainable counts,
      a missing placeholder flag refused.
  python -m pytest -q ml3d/g7/tests/test_job2_fixes.py      (from the SI root, the jax venv; needs git for the 48ad6384 tree)"""
import gzip
import json
import math
import os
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
from ml3d.g7 import features as F, train as T, data as D  # noqa: E402

JOB1_COMMIT = '48ad6384'                    # the code ORCD Job 1 27092384 runs
TRACE = os.path.join(HERE, 'g7_trace.py')
LABELS_NEW = ('q_carried', 'placeholder_rule')   # record labels added on 28 Oct (new records only)


def _git_top():
    r = subprocess.run(['git', 'rev-parse', '--show-toplevel', '--show-prefix'], cwd=SI, capture_output=True, text=True)
    if r.returncode:
        pytest.skip('git not available: %s' % r.stderr)
    top, pre = r.stdout.strip().split('\n')
    return top, pre.strip().rstrip('/')


@pytest.fixture(scope='module')
def old_tree():
    """Job 1's code (48ad6384): integrators + ml3d, exported read-only with git archive into a fresh temp dir"""
    top, pre = _git_top()
    d = tempfile.mkdtemp(prefix='g7old_')
    p1 = subprocess.Popen(['git', '-C', top, 'archive', '--format=tar', '%s:%s' % (JOB1_COMMIT, pre), 'integrators', 'ml3d'],
                          stdout=subprocess.PIPE)
    r = subprocess.run(['tar', '-x', '-C', d], stdin=p1.stdout, capture_output=True)
    p1.wait()
    assert p1.returncode == 0 and r.returncode == 0, r.stderr
    assert os.path.exists(os.path.join(d, 'integrators', 'scheme', 'rhem3.py'))
    return d


def _run(*a):
    r = subprocess.run([sys.executable, '-I', TRACE] + [str(x) for x in a], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-4000:]


def _trace(tree, net=False, inject=-1, gate=0.0, uncap=False):
    out = os.path.join(tempfile.mkdtemp(prefix='g7tr_'), 't.json')
    _run('trace', tree, out, int(net), inject, gate, int(uncap))
    with open(out) as fh:
        return json.load(fh)


def _num(v):
    return None if v is None else (float('nan') if isinstance(v, float) and math.isnan(v) else v)


def _same(a, b):
    """bit equality of two JSON values, NaN == NaN"""
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _compare(old, new, net, uncap=False):
    """old (48ad6384) vs new trace: the numerics bit for bit; only the 28 Oct record labels may differ"""
    assert old['status'] == new['status'] == 'ok'
    assert old['u'] == new['u'], 'final state differs'
    assert _same(old['steps'], new['steps']), 'step records differ'
    assert _same(old['attempts'], new['attempts']), 'attempts (p, m, measured flag) differ'
    oc, nc = old['counters'], new['counters']
    assert set(nc) - set(oc) == {'n_reject_nonfinite_rate'} and nc['n_reject_nonfinite_rate'] == 0
    assert all(oc[k] == nc[k] for k in oc), [(k, oc[k], nc[k]) for k in oc if oc[k] != nc[k]]
    assert len(old['rows']) == len(new['rows'])
    nlab = 0
    for ro, rn in zip(old['rows'], new['rows']):
        k = ro['k']
        assert _same(ro['ent'], rn['ent']), (k, ro['ent'], rn['ent'])
        for key in set(ro) | set(rn):
            if key == 'ent' or key in LABELS_NEW:
                continue
            if k == 0 and key == 'q_in' and not uncap:            # 28 Oct ruling: pass-0 q_in = min(1, p) = the rate
                assert rn['q_in'] == rn['rate'], rn
                continue
            if k == 0 and key in ('q_unc', 'rho'):                # pass-0 labels (28 Oct): None instead of NaN / capped m
                nlab += 1
                continue
            assert _same(ro.get(key), rn.get(key)), (k, key, ro.get(key), rn.get(key))   # rate and q_in included
        if k == 0:
            assert rn.get('q_unc') is None and rn.get('rho') is None
    assert nlab > 0
    if net:
        assert _same(old['netcalls'], new['netcalls']), 'net calls differ'


# ------------------------------------------------------------------------------------------------ (1) defect 1
def test_1a_bit_identical_when_finite_no_net(old_tree):
    old, new = _trace(old_tree), _trace(SI)
    assert not old['has_g7_q'] and new['has_g7_q']        # the two trees are what they claim
    assert len(old['attempts']) >= 4 and any(a['reached1'] for a in old['attempts'])
    _compare(old, new, net=False)
    print('(1a) no net: 48ad6384 vs fixed, %d rows, %d attempts: bit-identical (state, steps, p, m, counters, pass logs)' % (
        len(new['rows']), len(new['attempts'])))


def test_1b_bit_identical_when_finite_with_net(old_tree):
    """the net in the loop (gates 0 and 0.2, a tame random g7 net); the fixed tree with the 48ad6384 net q (uncap: s_k
    uncapped) so that only the defect-1 fix differs -- it must change nothing while every rate is finite (net calls, their
    q, records incl. rate and q_in, state, counters)"""
    for gate in (0.0, 0.2):
        old, new = _trace(old_tree, net=True, gate=gate), _trace(SI, net=True, gate=gate, uncap=True)
        _compare(old, new, net=True, uncap=True)
    ks = {c['k'] for c in new['netcalls']}
    assert 0 in ks and any(k > 0 for k in ks), ks         # non-vacuous: net calls at k = 0 and k > 0
    print('(1b) net in the loop: %d net calls, bit-identical' % len(new['netcalls']))


def test_1c_nan_rate_rejects_and_carries_nothing(old_tree):
    for inject in (0, 1):                                 # the run's first pass 1 (first step) / the 2nd (a normal step)
        old, new = _trace(old_tree, inject=inject), _trace(SI, inject=inject)
        ao = next(a for a in old['attempts'] if a['injected'])
        an = next(a for a in new['attempts'] if a['injected'])
        # the old code: the defect (a made-up p = 0.3 p, the flag set, m = min(1, nan) = 1)
        assert ao['p_after'] == 0.3 * ao['p_before'] and ao['meas_after'] and ao['exc'] == '_Reject:diverged'
        assert ao['q_meas_after'] == 1.0
        # the fixed code: rejected at once, nothing carried
        assert an['exc'] == '_Reject:rate_nonfinite', an
        assert an['p_after'] == an['p_before'] and an['meas_after'] == an['meas_before']
        assert an['q_meas_after'] == an['q_meas_before']
        assert new['counters']['n_reject_nonfinite_rate'] == 1 and new['counters']['n_reject_diverged'] == 0
        row = [r for r in new['rows'] if r['ent'].get('reject') == 'rate_nonfinite']
        assert len(row) == 1 and row[0]['k'] == 1 and math.isnan(row[0]['rate']), row
    print('(1c) NaN pass 1: old p -> 0.3 p (defect shown); fixed: rejected rate_nonfinite, p, m, flag untouched')


def test_1e_nan_d0_and_nan_net_correction(old_tree):
    """with the net in the loop: d_0 = NaN (pass 0) and a NaN net correction at k = 0 and at k = 1 reject at once with p and
    m untouched; the old code calls the net on the NaN pass 0 and, at k = 1, passes the NaN rate test and makes up p"""
    base = _trace(SI, net=True, uncap=True)
    j1 = next(i for i, c in enumerate(base['netcalls']) if c['k'] == 1)
    assert base['netcalls'][0]['k'] == 0
    for spec in ('p0:0', 'net:0', 'net:%d' % j1):
        old, new = _trace(old_tree, net=True, inject=spec), _trace(SI, net=True, inject=spec, uncap=True)
        an = next(a for a in new['attempts'] if 'exc' in a)
        ao = next(a for a in old['attempts'] if 'exc' in a)
        assert an['exc'] == '_Reject:rate_nonfinite' and ao['exc'] == '_Reject:diverged', (spec, an, ao)
        assert an['p_after'] == an['p_before'] and an['meas_after'] == an['meas_before'], (spec, an)
        if spec == 'net:%d' % j1:                         # m took pass 1's FINITE gate secant (formed before the net): legit
            assert an['q_meas_after'] is not None and math.isfinite(an['q_meas_after']), (spec, an)
        else:
            assert an['q_meas_after'] == an['q_meas_before'], (spec, an)
        assert new['counters']['n_reject_nonfinite_rate'] == 1
        if spec == 'p0:0':                                # no net call on the NaN pass (the old code makes one)
            assert len(old['netcalls']) == len(new['netcalls']) + 1, (len(old['netcalls']), len(new['netcalls']))
        if spec == 'net:%d' % j1:                         # the old code: the NaN post-net rate passed, p made up
            assert ao['p_after'] == 0.3 * ao['p_before'], ao
    print('(1e) NaN d_0, NaN net correction at k = 0 and k = 1: rejected rate_nonfinite, nothing carried')


def test_1d_rate_test_nonfinite_unit():
    """_g7_rate (the tested rate, before or after the net): NaN and inf reject at once; a finite rate is unchanged"""
    from ml3d.toy3d import ToyProb3D
    from integrators.scheme import rhem3 as R3
    P = ToyProb3D(N=4, kappa0=0.05)
    sch = R3.RHEM3(P, fields=P.fields(), rules='g7')
    st = {'crate_p': 1.0}
    for bad in (float('nan'), float('inf')):
        ent = {}
        with pytest.raises(R3._Reject) as ex:
            sch._g7_rate(bad, 0, 1, st, True, ent)
        assert ex.value.kind == 'rate_nonfinite' and ent['reject'] == 'rate_nonfinite'
    assert sch._g7_rate(0.5, 0, 1, st, False, {}) == 0 and sch._g7_rate(0.99, 0, 1, st, False, {}) == 1
    with pytest.raises(R3._Reject) as ex:
        sch._g7_rate(1.5, 0, 1, st, False, {})
    assert ex.value.kind == 'rate_gt1'
    assert sch.cnt.d['n_reject_nonfinite_rate'] == 2


# ------------------------------------------------------------------------------------------------ (2) ruling 3 (spec v2)
def test_2a_q_in_function():
    """g7_q_in = the 1-D g7 net q with pass0_q='train' (spec v2 3'' + the 28 Oct pass-0 ruling): k = 0: min(1, p); after a
    net pass min(1, s_k); after a pass with no net qphi_k uncapped; NaN / inf stay themselves (never a made-up 1)"""
    from integrators.scheme import rhem3 as R3
    q = R3.g7_q_in
    assert q(0, 0.37, 123.0, False) == 0.37 and q(0, 1.7, 0.1, True) == 1.0 and q(0, 0.09, None, False) == 0.09
    assert q(1, 1.0, 1.7, True) == 1.0 and q(2, 1.0, 0.4, True) == 0.4                # after a net pass: min(1, s_k)
    assert q(1, 1.0, 1.7, False) == 1.7 and q(1, 1.0, 1e-5, False) == 1e-5            # no net before: qphi_k uncapped
    for pn in (True, False):
        assert math.isnan(q(1, 1.0, float('nan'), pn)) and math.isinf(q(1, 1.0, float('inf'), pn))
    for p in (1.0, 0.3, 0.09, 1.4):                     # = the 48ad6384 record `rate` at pass 0: min(1, crate_p)
        assert q(0, p, None, False) == float(min(1.0, float(p)))


def _check_net_vs_row(tr):
    """every net call of a fixed-code trace: q fed == record q_in == trainer q (record_q) bit for bit; EVERY net input
    channel (the float32 tensor models.Net.infer feeds the net) and the output scale s (float64) bit for bit between the
    run time and the trainer's own builder call on the record; the q rule: k = 0 min(1, p) (= the row's rate), after a net
    pass min(1, s_k), after a gate-off pass qphi_k"""
    chk = tr['net_vs_row']
    for c in chk:
        assert c['q_in'] == c['q_in_row'] == c['rate_arg'] == c['trainer_q'], c
        assert c['channels32_equal'] and c['scale_equal'] and c['q_channel_equal'] and c['same_d'] and c['same_u'], c
        if c['k'] == 0:
            assert c['prev_net'] is None and c['q_in'] == c['rate'], c
        elif c['prev_net']:
            assert c['q_in'] == min(1.0, c['q_phi_uncapped']), c
        else:
            assert c['q_in'] == c['q_phi_uncapped'], c
    return chk


def test_2b_net_fed_the_record_q_in_and_the_trainer_reads_it():
    """fixed code, the net in the loop: gate 0 and gate 0.2 (the deployed gate: gate-on AND gate-off passes, the net on
    after a gate-off pass, pass 0 included) -- everything the net sees is identical at run time and in training"""
    c0 = _check_net_vs_row(_trace(SI, net=True))
    tr2 = _trace(SI, net=True, gate=0.2)
    c2 = _check_net_vs_row(tr2)
    assert any(c['k'] == 0 for c in c0) and any(c['k'] > 0 and c['prev_net'] for c in c0)
    off = [r for r in tr2['rows'] if r['k'] > 0 and not r['net_on']]
    assert off, 'gate 0.2: no gate-off pass'
    assert any(c['k'] > 0 and c['prev_net'] == 0 for c in c2), 'gate 0.2: no net pass after a gate-off pass'
    assert any(c['k'] > 0 and c['prev_net'] == 1 for c in c2) and any(c['k'] == 0 for c in c2), 'gate 0.2: no k = 0 net call'
    worst = max(c['channels_max_abs_diff'] for c in c0 + c2)
    print('(2b) gate 0: %d net calls, gate 0.2: %d net calls (%d at k = 0, %d gate-off passes, %d net-after-gate-off): q '
          'fed == record q_in == trainer q; all 23 float32 net-input channels and s bit-equal (float64 builder |diff| <= '
          '%.1e, jax vs numpy, below float32 resolution)' % (
              len(c0), len(c2), sum(c['k'] == 0 for c in c2), len(off), sum(c['k'] > 0 and c['prev_net'] == 0 for c in c2),
              worst))


def test_2c_job1_records_and_the_q_function(old_tree):
    """Job 1's code (48ad6384), no net: at k >= 1 its q_in == g7_q_in (qphi_k uncapped); at k = 0 its `rate` ==
    g7_q_in(0, p) with p the scheme's crate_p at the attempt start (logged by the driver) -- the value the loader feeds the
    trainer (its stored pass-0 q_in is the old m-based value and is NOT used)"""
    from integrators.scheme import rhem3 as R3
    base = _trace(old_tree)
    att = iter(base['attempts'])
    n0 = 0
    for r in base['rows']:
        if r['k'] == 0:
            a = next(att)
            assert r['rate'] == R3.g7_q_in(0, a['p_before'], None, False), (r, a)
            n0 += 1
        else:
            assert r['q_in'] == R3.g7_q_in(r['k'], None, r['ent']['q_phi_uncapped'], False), r
    assert n0 == len(base['attempts'])
    print('(2c) 48ad6384 base rows: k >= 1 q_in == g7_q_in on %d rows, k = 0 rate == min(1, p) on %d rows' % (
        len(base['rows']) - n0, n0))


# ------------------------------------------------------------------------------------------------ (3) ruling 1 on Job 1 records
def _job1(tree, inject):
    root = tempfile.mkdtemp(prefix='g7j1_')
    _run('job1', tree, root, inject)
    dd = os.path.join(root, 'n2_v3_3d_base', 'train', 'toyA', 'r0')
    with gzip.open(os.path.join(dd, 'candidates.json.gz'), 'rt') as fh:
        cand = json.load(fh)
    with open(os.path.join(root, '_truth.json')) as fh:
        truth = json.load(fh)
    return root, dd, cand, truth


def _rows_of(cand, a):
    return [x for x in cand if x['kind'] == 'three' and int(x['k']) == 0 and x['attempt'] == a['attempt']
            and abs(float(x['t_step']) - a['t_from']) <= 1e-12 * (1.0 + abs(a['t_from']))]


def _truth(cand, truth):
    """the expected (placeholder, q_in) of every three-step pass-0 candidate, from the driver's attempt log only (the
    scheme's crate_p before / after every attempt; independent of the traces the rebuild reads): a REAL measurement =
    reached pass 1, not the injected NaN, p changed; its pass-1 rate q1 = p_after when p_after > 0.3 p_before (else
    p_fixed = p_after, asserted only with p_fixed == p_before); p_fixed <- max(0.3 p_fixed, q1) at real measurements only; placeholder = 1 iff none before; q_in = min(1, p_fixed)"""
    out, meas, pf = {}, False, 1.0
    for a in truth:
        for x in _rows_of(cand, a):
            out[int(x['pos'])] = (0 if meas else 1, float(min(1.0, pf)))
        if a['reached1'] and not a['injected'] and a['p_after'] != a['p_before']:
            if a['p_after'] > 0.3 * a['p_before']:        # p_after = max(0.3 p_before, q1) = q1: q1 known
                pf = max(0.3 * pf, a['p_after'])
            else:                                          # q1 <= 0.3 p_before: decidable only with the two p in step
                assert pf == a['p_before'], ('truth undecidable', a, pf)
                pf = a['p_after']
            meas = True
    return out


WIR = {'splits': {'train': {'toyA': ['r0']}, 'val': {'toyB': ['r0']}}, 'toy': {'N': 4, 'cend_h': 8, 'M': [1.0], 'n_dt': 1}}


def _wiring():
    import importlib
    os.environ['G7_WIRING'] = json.dumps(WIR)          # = g7_trace.job1's wiring (the data gate reads the split list)
    importlib.reload(D)


def test_3a_rebuild_on_job1_written_records(old_tree):
    """records WRITTEN BY 48ad6384 with a NaN pass 1 (inject 0: the run's first pass 1; inject 1: a later one): the
    rebuilt placeholder and pass-0 q_in = min(1, p_fixed) == the driver truth; Job 1's stored flags, p starts and pass-0
    rates reproduced by replaying Job 1's own rule; loader, trainer filter, gate, report"""
    _wiring()
    for inject in (0, 1):
        root, dd, cand, truth = _job1(old_tree, inject)
        assert any(a['injected'] for a in truth)
        want = _truth(cand, truth)
        k0 = [x for x in cand if x['kind'] == 'three' and int(x['k']) == 0]
        assert set(want) == {int(x['pos']) for x in k0}, 'every pass-0 candidate mapped to a logged attempt'
        stored = {int(x['pos']): (int(x['placeholder']), float(x['rate'])) for x in k0}
        D.REBUILD_LOG.clear()
        flags, S = D.rebuild_placeholders(dd)
        got = {p: (v[0], v[3]) for p, v in flags.items()}
        assert got == want, (inject, got, want)
        assert S['fake_events'] == 1 and S['compared_flags'] == len(k0) and S['compared_rate'] == len(k0)
        assert S['rule_rows'] == {'job1_p_seed': len(k0)} and S['compared_p0'] >= 1 and S['q_in_unknown'] == 0
        assert S['changed'] == sum(stored[p][0] != want[p][0] for p in want)
        assert S['q_in_rebuilt_differs'] == sum(stored[p][1] != want[p][1] for p in want) >= 1, 'a NaN-made p (non-vacuous)'
        if inject == 0:
            assert S['changed_0_to_1'] >= 1, 'the Job 1 code wrote a wrong flag here (non-vacuous)'
        R = D.load_passes('train', root)
        r0 = [r for r in R if r['kind'] == 'three' and int(r['k']) == 0]
        assert r0 and all((r['placeholder'], r['q_in']) == want[int(r['pos'])] and r['q_in_unknown'] == 0 and
                          r['placeholder_stored'] == stored[int(r['pos'])][0] for r in r0)
        assert all(T.record_q(r) == want[int(r['pos'])][1] for r in r0)      # the trainer reads the rebuilt min(1, p)
        assert not any(T.keep_record(r, 6) for r in r0 if r['placeholder'])
        ok, rep = D.check(root, 'train', 'picard', 'g7')
        assert rep.get('rebuild_fake_events') == 1 and not any('placeholder rebuild' in p for p in rep['problems']), rep
        nan_rows = [r for r in R if not np.all(np.isfinite(r['dup']))]
        # the drawn NaN pass itself (its dup is NaN) is a data-gate problem, as in Job 1 (audit 9.2); nothing else is
        assert ok == (not nan_rows) and len(rep['problems']) == len(nan_rows), (rep['problems'], len(nan_rows))
        rr = D.report(root, 'train')[0]
        row = rr['drawn_vs_trainable']
        assert row['drawn'] == len(R) and row['placeholder_rebuilt'] == sum(r['placeholder'] for r in R)
        assert row['trainable'] == sum(T.keep_record(r, 6) for r in R)
        assert rr['reject_diverged_job1_equiv'] == rr['reject_diverged'] + rr['reject_rate_nonfinite'] >= 1
        print('(3a) inject %d, Job-1-written records: %d pass-0 candidates, flags changed %d (0 -> 1), pass-0 q_in rebuilt '
              '!= stored rate on %d (a NaN-made p) = the driver truth; Job 1 flags / rates / p starts reproduced %d / %d / '
              '%d; trainable %d of %d drawn' % (inject, len(k0), S['changed'], S['q_in_rebuilt_differs'],
                                                S['compared_flags'], S['compared_rate'], S['compared_p0'], row['trainable'],
                                                row['drawn']))


def test_3b_rebuild_is_identity_on_fixed_code_records():
    _wiring()
    for inject in (0, 1):
        root, dd, cand, truth = _job1(SI, inject)
        assert any(a['injected'] for a in truth)
        want = _truth(cand, truth)
        k0 = [x for x in cand if x['kind'] == 'three' and int(x['k']) == 0]
        stored = {int(x['pos']): (int(x['placeholder']), float(x['q_in'])) for x in k0}
        assert stored == want                             # the fixed code writes the flag and min(1, p) itself
        assert all(float(x['q_in']) == float(x['rate']) for x in k0)
        D.REBUILD_LOG.clear()
        flags, S = D.rebuild_placeholders(dd)
        assert S['changed'] == 0 and S['fake_events'] == 0 and S['q_in_rebuilt_differs'] == 0 and S['q_in_unknown'] == 0, S
        assert S['rule_rows'] == {'p_seed': len(k0)} and S['compared_flags'] == len(k0)
        assert {p: (v[0], v[3]) for p, v in flags.items()} == stored
        assert all(x.get('q_unc') is None and x.get('rho') is None and x['placeholder_rule'] == 'p_seed' for x in k0)
    print('(3b) fixed-code records with the same NaNs: rebuild changes nothing (flags and pass-0 q_in reproduced)')


# ------------------------------------------------------------------------------------------------ (4) rebuild corner cases
def _write_run(cand, steps):
    dd = tempfile.mkdtemp(prefix='g7rb_')
    for name, obj in (('candidates.json.gz', cand), ('steps.json.gz', steps)):
        with gzip.open(os.path.join(dd, name), 'wt') as fh:
            json.dump(obj, fh)
    return dd


def _c(pos, t, att, k, ph=0, qD=None, rate=1.0, qin=None, rule=None):
    x = dict(pos=pos, t_step=t, attempt=att, k=k, kind='three', placeholder=ph, rate=rate, q_in=rate if qin is None else qin)
    if qD is not None:
        x['q_D'] = qD
    if rule is not None:
        x['placeholder_rule'] = rule
    return x


def _step(t, atts):
    """a formula step; atts = [(attempt, pass-1 q_D (float, NaN) or 'none', crate_p_start or None)]"""
    out = []
    for a, q, p0 in atts:
        ps = [dict(k=0, q_D=1.0)] + ([dict(k=1, q_D=q)] if q != 'none' else [])
        d = dict(attempt=a, passes=ps)
        if p0 is not None:
            d['crate_p_start'] = p0
        out.append(d)
    return dict(kind='three_step', t_from=t, g7=dict(attempts=out))


def _rb(cand, steps):
    D.REBUILD_LOG.clear()
    f, S = D.rebuild_placeholders(_write_run(cand, steps))
    return {p: (v[0], v[3], v[4]) for p, v in f.items()}, S


def test_4_rebuild_corner_cases():
    nan = float('nan')
    # (A) a non-stored sub-step-fallback step with a retry before any real event: unseen -> the flag stays 1 (ambiguous)
    # unless a later stored flag 1 proves nothing happened; p is re-read from the next stored rate (< 1)
    fb = dict(kind='three_step_substep_fallback', t_from=1.0, n_retry=1, n_predfb=0, attempt_rates=[0.1], n_phi_first=0)
    for st2, amb in ((1, 0), (0, 1)):
        cand = [_c(0, 0.0, 'main', 0, 1), _c(2, 2.0, 'main', 0, st2, rate=1.0), _c(3, 2.0, 'main', 1, qD=0.3),
                _c(4, 3.0, 'main', 0, 0, rate=0.3)]
        steps = [_step(0.0, [('main', 'none', 1.0)]), fb, _step(2.0, [('main', 0.3, None)]), _step(3.0, [('main', 'none', 0.3)])]
        if st2 == 0:                                      # an unseen NaN event: Job 1's p = 0.3 there, the fixed p unknown
            cand[1]['rate'] = cand[1]['q_in'] = 0.3
            cand[3]['rate'] = cand[3]['q_in'] = 0.3      # max(0.09, 0.3)
        got, S = _rb(cand, steps)
        if st2 == 1:
            assert got == {0: (1, 1.0, 0), 2: (1, 1.0, 0), 4: (0, 0.3, 0)} and S['ambiguous'] == 0, (got, S)
        else:                                             # p_fixed undecidable after the unseen attempts: q_in unknown
            assert got[0] == (1, 1.0, 0) and got[2][0] == 1 and got[2][2] == 1 and S['ambiguous'] == 1, (got, S)
        assert S['unknown_events'] == 1
    # (B) Job 1: a NaN pass 1 first (p 1 -> 0.3 made up), then a real q1 = 0.2: Job 1 p = max(0.09, 0.2) = 0.2, the fixed
    # p = max(0.3, 0.2) = 0.3 -> the next pass-0 q_in is rebuilt 0.3 (stored rate 0.2); the flag 0 -> 1 in between
    cand = [_c(0, 0.0, 'main', 0, 1), _c(1, 0.0, 'main', 1, qD=nan), _c(2, 1.0, 'main', 0, 0, rate=0.3),
            _c(3, 1.0, 'main', 1, qD=0.2), _c(4, 2.0, 'main', 0, 0, rate=0.2), _c(5, 2.0, 'main', 1, qD=0.25),
            _c(6, 3.0, 'main', 0, 0, rate=0.25)]
    steps = [dict(kind='three_step_substep_fallback', t_from=0.0, n_retry=0, attempt_rates=[0.1, nan]),
             _step(1.0, [('main', 0.2, 0.3)]), _step(2.0, [('main', 0.25, 0.2)]), _step(3.0, [('main', 'none', 0.25)])]
    got, S = _rb(cand, steps)
    assert got == {0: (1, 1.0, 0), 2: (1, 1.0, 0), 4: (0, 0.3, 0), 6: (0, 0.25, 0)}, (got, S)   # max(0.09, 0.25): washed out
    assert S['changed_0_to_1'] == 1 and S['q_in_rebuilt_differs'] == 2 and S['fake_events'] == 1 and S['compared_p0'] == 3
    # (E) a NON-stored one-attempt sub-step-fallback step (the first step after a fallback, e_prev None) whose last
    # attempt's pass history carries a real pass-1 rate 0.25: p = max(0.3, 0.25) = 0.3, the next flag 0
    cand = [_c(0, 0.0, 'main', 0, 1), _c(2, 2.0, 'main', 0, 0, rate=0.3)]
    steps = [_step(0.0, [('main', 'none', 1.0)]),
             dict(kind='three_step_substep_fallback', t_from=1.0, n_retry=0, attempt_rates=[0.1, 0.25], n_phi_first=0),
             _step(2.0, [('main', 'none', 0.3)])]
    got, S = _rb(cand, steps)
    assert got == {0: (1, 1.0, 0), 2: (0, 0.3, 0)} and S['real_events'] == 1 and S['compared_p0'] == 2, (got, S)
    # STOPs: the Job-1 flag rule contradicted; the stored rate != min(1, p) of the replay; a crate_p_start contradicted;
    # the fixed rule contradicted; traces disagree; an attempt missing from the steps trace; a missing trace
    with pytest.raises(ValueError, match='not understood'):
        _rb([_c(0, 0.0, 'main', 0, 0)], [_step(0.0, [('main', 'none', None)])])
    with pytest.raises(ValueError, match='stored rate'):
        _rb([_c(0, 0.0, 'main', 0, 1, rate=0.5)], [_step(0.0, [('main', 'none', None)])])
    with pytest.raises(ValueError, match='steps trace 0.7'):
        _rb([_c(0, 0.0, 'main', 0, 1)], [_step(0.0, [('main', 'none', 0.7)])])
    with pytest.raises(ValueError, match='fixed-code flag'):
        _rb([_c(0, 0.0, 'main', 0, 0, rule='p_seed')], [_step(0.0, [('main', 'none', None)])])
    with pytest.raises(ValueError, match='fixed-code q_in'):
        _rb([_c(0, 0.0, 'main', 0, 1, qin=0.4, rule='p_seed')], [_step(0.0, [('main', 'none', None)])])
    two = [_c(0, 0.0, 'main', 0, 1), _c(1, 0.0, 'main', 1, qD=0.5)]
    with pytest.raises(ValueError, match='steps trace says'):
        _rb(two, [_step(0.0, [('main', nan, None)])])
    with pytest.raises(ValueError, match='attempts the steps trace does not have'):
        _rb(two, [_step(0.0, [('retry', 0.5, None)])])
    with pytest.raises(ValueError, match='missing'):
        D.rebuild_placeholders(tempfile.mkdtemp(prefix='g7rb_'))
    print('(4) rebuild: unseen attempts conservative, NaN-made p rebuilt and washed out, every STOP path')


# ------------------------------------------------------------------------------------------------ (5) audit 5 / 6 / 7, L026
def _rec(seed, nan_target=False, q=0.5, k=1):
    rng = np.random.default_rng(seed)
    u = np.ones((5, 4, 4, 4)) + 0.01 * rng.standard_normal((5, 4, 4, 4))
    u[4] += 3.0
    dup = 1e-3 * rng.standard_normal((5, 4, 4, 4))
    us = u + dup + 1e-4 * rng.standard_normal((5, 4, 4, 4))
    if nan_target:
        us[0, 0, 0, 0] = np.nan
    return dict(k=k, rate=0.77, h=1e-3, dx=(0.25, 0.25, 0.25), u=u, un=u - 1e-3, dup=dup, dup_prev=0.5 * dup,
                kappa=0.05 * np.ones((4, 4, 4)), gamma=5.0 / 3.0, ustar=us, placeholder=0, has_target=1, kind='three', q_in=q,
                split='train', case='c', label='r0', pos=seed)


def test_5_population_bands_l026_tight():
    recs = [_rec(1), _rec(2, nan_target=True), _rec(3, q=2.5)]
    ids_c, ids_t = [], []
    mu, sd = T._consts_n2(recs, 6, 'picard', ids_c)
    X, Y, Q, M = T.build_n2(recs, (mu, sd), 6, {}, 'picard', ids_t)
    assert ids_c == ids_t and len(ids_t) == 2              # the NaN-target record is out of BOTH (audit 5)
    assert Q.tolist() == [0.5, 2.5]                        # the trainer's q is q_in, never rate (0.77 here)
    C = np.array([F.raw_consts(r['h'], float(np.max(r['kappa'])), F.axis_speeds(r['u'], r['gamma'], np), r['dx'],
                               max(float(r['q_in']), 1e-3), np) for r in (recs[0], recs[2])])
    assert np.array_equal(mu, C.mean(0))
    assert T.BANDS_ALL[-1] == (1.0, float('inf')) and T.BANDS_ALL[:-1] == T.BANDS

    class _Z:
        def infer(self, x):
            return np.zeros((5,) + x.shape[1:])
    bt = T.band_table(_Z(), X, Y, Q, M)
    assert bt['all']['q[1.0,inf)'][1] == 1, bt              # the q = 2.5 record is in the table (audit 6)
    r = _rec(4)
    del r['placeholder']
    with pytest.raises(ValueError, match='placeholder'):    # L026: a missing flag is refused, never trained
        T.keep_record(r, 6)
    r = _rec(4)
    del r['q_in']
    with pytest.raises(ValueError, match='q_in'):           # the trainer reads q_in only
        T.n2_record(r, None, 6, 'picard')
    r = dict(_rec(5), k=0, data_rule='g7')
    with pytest.raises(ValueError, match='loader rebuild'):  # a g7 pass-0 record that skipped the loader's rebuild
        T.keep_record(r, 6)
    with pytest.raises(SystemExit, match='tight'):          # the tight off switch refuses loudly
        T.n2_record(dict(_rec(6), data_rule='tight'), None, 6, 'picard')
    tally = {}
    T.build_n2(recs, (mu, sd), 6, {}, 'picard', None, tally)
    assert tally == {'train/c/r0': [3, 2]}                  # audit 7: drawn vs trained per run
    print('(5) constants over the trained population; q = q_in; q >= 1 band; missing flags refused; tight refused')
