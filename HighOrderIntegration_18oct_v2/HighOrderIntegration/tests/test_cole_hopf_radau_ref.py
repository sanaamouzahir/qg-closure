"""Sanaa ruling 2026-10-20 (option A): on F3 sindecay n = 0 the comparator ERROR reference is the semi-discrete Radau
(rtol 1e-12, atol 1e-13, as everywhere: time error only); the Cole-Hopf series is a recorded extra (err_coleHopf,
ref_coleHopf_dist) on those rows only; every other setting's rows are unchanged."""
import tempfile, numpy as np, pytest
from HighOrderIntegration import paths
from HighOrderIntegration.equations import Heater1D, BurgersConduction1D
from HighOrderIntegration.equations.base import rel_err
from HighOrderIntegration.benchmark import group, instrument, refcache, protocols
from HighOrderIntegration.io.records import read_rows

CH = dict(case='sindecay', mean=2.0, amp=1.0, kappa0=0.2, n_exp=0.0)
NEW = ('err_coleHopf', 'ref_coleHopf_dist')

@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(paths, 'RESULTS', tempfile.mkdtemp())
    for v in instrument.THREAD_VARS: monkeypatch.setenv(v, '1')
    monkeypatch.setenv('HOI_EXPECT_BACKEND', 'banded'); monkeypatch.delenv('HOI_EXPECT_GIT', raising=False)
    monkeypatch.setattr(group, 'REPEATS', 1); monkeypatch.setattr(group, 'WARMUP', 0)
    return paths.RESULTS

def test_cole_hopf_setting_err_is_against_radau(env):
    p = BurgersConduction1D(M=32, **CH); prov = refcache.prepare(p)
    assert protocols.has_cole_hopf(p) and prov['ref_kind'] == 'radau' and prov['ref_rtol'] == 1e-12 and prov['ref_atol'] == 1e-13
    assert prov['ref_path'].startswith('in-memory') and 'Radau' in prov['ref_solver'] and 0 < prov['ref_floor'] < 1e-8
    r = group.run_one_counted(p, 'ARK3', 64, group='g', refprov=prov)
    assert instrument.check_row(r, raise_on_fail=False) == []
    u = np.load(r['state_path'])['u']; radau_T = p.reference().sol(p.T); ch_T = p.cole_hopf(p.T)
    assert r['err'] == rel_err(u, radau_T)                                    # the error is the time error against Radau
    assert r['err_coleHopf'] == rel_err(u, ch_T) and r['ref_coleHopf_dist'] == rel_err(radau_T, ch_T)
    assert all(np.isfinite(r[k]) and r[k] > 0 for k in NEW) and r['ref_kind'] == 'radau'
    assert r['err'] < 1e-2 * r['err_coleHopf']                                # the spatial error is no longer in err
    assert abs(r['ref_coleHopf_dist'] - prov['ref_semidisc_dist']) <= 1e-12 * prov['ref_semidisc_dist']

def test_cole_hopf_ladder_stops_on_the_radau_error(env):
    group.run_pair('T2', ('F3', dict(M=32, **CH), None), 'ARK3', verbose=False)
    rows = sorted(read_rows(paths.rows_dir('T2')), key=lambda r: int(r['Nt']))
    below = [r for r in rows if r['stable'] and float(r['err']) <= protocols.FLOOR]
    assert len(below) == 2 and int(rows[-1]['Nt']) < 2 ** 15                 # stopped at two rungs <= 1e-9 (unreachable against CH)
    for r in rows:
        assert all(k in r for k in NEW) and r['ref_kind'] == 'radau'
        if r['stable']: assert np.isfinite(float(r['err_coleHopf'])) and np.isfinite(float(r['ref_coleHopf_dist']))
    assert all(float(r['err_coleHopf']) > 1e-5 for r in below)               # the series distance is the spatial error (~2.7e-4 at M = 32)

def test_cache_meta_radau_primary_and_old_format_refused(env, monkeypatch):
    p = BurgersConduction1D(M=32, **CH); path, how = refcache.build(p); assert how.startswith('built')
    q = BurgersConduction1D(M=32, **CH); prov = refcache.prepare(q, mmin=32); sol, m = refcache.compute(BurgersConduction1D(M=32, **CH))
    assert prov['ref_path'] == path and prov['ref_kind'] == 'radau' and prov['ref_hash'] == m['radau_hash'] and prov['ref_floor'] == m['radau_floor']
    assert m['kind'] == 'radau' and np.isfinite(m['semidisc_dist']) and m['coleHopf_floor'] < 1e-12 and m['coleHopf_hash'] != m['radau_hash']
    assert np.array_equal(protocols.error_ref(q, q.T), sol.sol(q.T))
    import pickle
    with open(path, 'rb') as fh: d = pickle.load(fh)
    d['meta']['kind'] = 'cole_hopf'
    with open(path, 'wb') as fh: pickle.dump(d, fh)
    with pytest.raises(RuntimeError, match='rebuild'): refcache.install(BurgersConduction1D(M=32, **CH))

@pytest.mark.parametrize('mk', [lambda: Heater1D(M=32), lambda: BurgersConduction1D(M=32),
                                lambda: BurgersConduction1D(M=32, case='sindecay', mean=2.0, amp=1.0, kappa0=0.2, n_exp=1.0)])
def test_other_settings_rows_unchanged(env, mk):
    p = mk(); prov = refcache.prepare(p); assert not protocols.has_cole_hopf(p) and np.isnan(prov['ref_semidisc_dist'])
    r = group.run_one_counted(p, 'ARK3', 64, group='g', refprov=prov)
    assert not any(k in r for k in NEW) and r['ref_kind'] == 'radau' and instrument.check_row(r, raise_on_fail=False) == []
    u = np.load(r['state_path'])['u']; assert r['err'] == rel_err(u, p.ref_at(p.T))      # the pre-ruling code path: equation.ref_at
    assert np.array_equal(protocols.error_ref(p, p.T), p.ref_at(p.T))
    assert set(protocols.ref_provenance(p)) == {'ref_kind', 'ref_path', 'ref_rtol', 'ref_atol'}
