"""benchmark/retime_prices.py: tiny laptop test (F1 M = 16, one feat key + one nn control + one base control; fake capture so
no trained net is needed). Checks the merged folder, the untouched source, the provenance json and the hard fails."""
import csv, hashlib, json, os
import numpy as np
import pytest

from HighOrderIntegration.benchmark import prices as PZ, retime_prices as RT, ledger as LG

TINY = dict(n_warm=1, n_trials=3, min_batch_s=1e-4)

def _sha(p):
    with open(p, 'rb') as fh: return hashlib.sha256(fh.read()).hexdigest()

@pytest.fixture
def src(tmp_path):
    d = str(tmp_path / 'prices')
    PZ.measure_prices('F1', 16, d, keys=['f', 'kappa', 'vop[n=16]'], state='u0', gmres_m_max=0, gmres_m_cap=0, protocol=TINY)
    p = os.path.join(d, 'csv', 'prices_F1_M16.csv')
    with open(p, 'a', newline='') as fh:                                       # the old (too high) appended rows
        w = csv.DictWriter(fh, fieldnames=list(PZ.COLUMNS), lineterminator='\r\n')
        for k, v in (('feat[_fake]', 1.0), ('nn[Fake]', 2.0)):
            w.writerow(dict(key=k, median_s=v, min_s=v, max_s=v, q25_s=v, q75_s=v, K_per_batch=1, n_trials=10, n_warm=3, node='oldnode', warning=''))
    return d

def fake_capture(table, M, groups, arms_spec, want):
    x = np.random.default_rng(0).standard_normal(M)
    build = lambda *a: np.cumsum(np.abs(x)) + np.abs(x)                     # 'inner' = 1 kappa call, subtracted at the OLD price
    return dict(family=table, setting={'M': M}), {'feat[_fake]': ('feat', 'A', (build, (), {'kappa': 1})),
                                                   'nn[Fake]': ('nn', 'A', (lambda xx: xx @ xx, x))}

def test_retime_tiny(src, tmp_path):
    out = str(tmp_path / 'prices_retimed_20261022')
    p_old = os.path.join(src, 'csv', 'prices_F1_M16.csv'); sha_old = _sha(p_old)
    prov = RT.retime(src, out, ['F1'], [16], ['feat[_fake]'], ['f'], ('val',), None, 1.5, protocol=TINY, capture=fake_capture)
    assert _sha(p_old) == sha_old                                               # old folder untouched
    old = LG.load_prices('F1', 16, src); new = LG.load_prices('F1', 16, out)
    assert set(old) == set(new)
    assert new['feat[_fake]'] != old['feat[_fake]'] and 0 <= new['feat[_fake]'] < 1.0
    for k in old:
        if k != 'feat[_fake]': assert new[k] == old[k], k                       # only the target row changes (controls never written)
    with open(os.path.join(out, 'retime_provenance.json')) as fh: pj = json.load(fh)
    for f in ('node', 'time_utc_start', 'time_utc_end', 'git_hash', 'method', 'protocol', 'verdict', 'keys_detail', 'src', 'out'):
        assert f in pj, f
    d = {(r['key'], r['role']): r for r in pj['keys_detail']}
    t = d[('feat[_fake]', 'target')]
    assert t['old_s'] == 1.0 and t['new_s'] == new['feat[_fake]'] and t['old_node'] == 'oldnode'
    assert t['ratio_new_over_old'] == pytest.approx(t['new_s'] / t['old_s'])
    assert t['inner_old_s'] == pytest.approx(old['kappa']) and t['gross_build_s'] > 0
    assert ('nn[Fake]', 'control') in d and ('f', 'control') in d and ('kappa', 'control(inner)') in d
    c = d[('f', 'control')]; assert c['ratio_new_over_old'] == pytest.approx(c['new_s'] / c['old_s'])
    assert pj['verdict']['node_differs'] is True                                # nn[Fake] old = 2 s: ratio far outside the band
    assert os.path.isfile(os.path.join(out, 'NODE_DIFFERS.txt')) and os.path.isfile(os.path.join(out, 'retimed_rows.csv'))
    with open(os.path.join(out, 'json', 'prices_F1_M16.json')) as fh: assert json.load(fh)['retimed'][0]['keys'] == ['feat[_fake]']
    with open(os.path.join(out, 'csv', 'prices_F1_M16.csv'), newline='') as fh:
        row = [r for r in csv.DictReader(fh) if r['key'] == 'feat[_fake]'][0]
    assert row['warning'].startswith('retimed 20261022: old 1.0 s on oldnode')
    RT.summary(prov)

def test_hard_fails(src, tmp_path):
    out = str(tmp_path / 'new')
    with pytest.raises(RT.RetimeError, match='not reached'):                    # key not captured: no fallback to the old value
        RT.retime(src, out, ['F1'], [16], ['feat[_fake]'], ['f'], protocol=TINY,
                  capture=lambda *a: ({}, {}))
    assert not os.path.exists(out)
    with pytest.raises(RT.RetimeError, match='not in the old table'):
        RT.retime(src, out, ['F1'], [16], ['feat[_absent]'], ['f'], protocol=TINY, capture=fake_capture)
    with pytest.raises(RT.RetimeError, match='differ'):
        RT.retime(src, src, ['F1'], [16], ['feat[_fake]'], ['f'], protocol=TINY, capture=fake_capture)
    os.makedirs(out)
    with pytest.raises(RT.RetimeError, match='exists'):
        RT.retime(src, out, ['F1'], [16], ['feat[_fake]'], ['f'], protocol=TINY, capture=fake_capture)
    assert RT._split_keys('feat[_ef_v3],gbtrs[bw=1,r]') == ['feat[_ef_v3]', 'gbtrs[bw=1,r]']
