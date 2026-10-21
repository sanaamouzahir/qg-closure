"""cost lane Phase B: the price benchmark (benchmark/prices.py) writes a table load_prices reads; tiny M, short protocol."""
import csv, json, math, os
import numpy as np, pytest
from HighOrderIntegration.benchmark import prices
from HighOrderIntegration.benchmark.ledger import load_prices

FAST = dict(n_warm=1, n_trials=3, min_batch_s=2e-4)

def _rows(root, fam, M):
    with open(os.path.join(root, 'csv', f'prices_{fam}_M{M}.csv'), newline='') as fh:
        rd = csv.DictReader(fh); cols = rd.fieldnames; return cols, list(rd)

@pytest.mark.parametrize('fam,M', [('F1', 32), ('F3', 32), ('F5', 16), ('F6', 32)])
def test_price_table(tmp_path, fam, M):
    keys = ['f', 'jv', 'L_apply', 'L_form', 'kappa', 'cond', 'admissible', 'a_face', 'jrem', 'jac_assemble', 'bmatvec', 'gbtrf',
            'gbtrs', 'wood_', 'dense_', 'dot', 'axpy', 'caxpy', 'norm', 'scale', 'vop', 'fft', 'rfft', 'expm_phi[m=1,', 'expm_phi[m=5,',
            'gmres_small[m=1]', 'gmres_small[m=3]', 'feat[toy]', 'op_', 'aug_build', 'dense_', 'lstsq']
    def build(x): return np.fft.rfft(x) * 2.0 + np.abs(x).sum()
    rows, prov = prices.measure_prices(fam, M, str(tmp_path), keys=keys, state='u0', expm_m_max=6, kmax_set=(1, 3),
                                       gmres_m_max=3, protocol=FAST, featuresets={'toy': (build, (np.ones(M),), {f'rfft[n={M}]': 1})})
    cols, rs = _rows(str(tmp_path), fam, M)
    for c in ('key', 'median_s', 'min_s', 'max_s', 'q25_s', 'q75_s', 'K_per_batch', 'n_trials', 'n_warm', 'node'): assert c in cols
    got = {r['key'] for r in rs}
    for k in ('f', 'jv', 'L_apply', 'kappa', 'admissible', f'dot[n={M}]', f'axpy[n={M}]', f'norm[n={M}]', f'fft[n={M}]',
              'expm_phi[m=5,k=3]', 'gmres_small[m=3]', 'feat[toy]'):
        assert k in got, (k, sorted(got))
    if fam in ('F1', 'F3', 'F6'):
        assert {'L_form[bw=1]', 'gbtrf[bw=1,r]', 'gbtrs[bw=1,c]', 'bmatvec[bw=1,c]'} <= got, sorted(got)
        assert any(k.startswith('wood_setup[bw=1,s=') for k in got) and any(k.startswith('wood_apply[') for k in got)
    n = M + 1 if fam == 'F5' else M
    assert {f'dot[n={n + 1}]', f'axpy[n={n + 1}]', f'vop[n={n + 1}]', 'op_scale[bw=1]', 'op_add[bw=1]'} <= got, sorted(got)
    assert {f'lstsq[n={n},m=1]', f'lstsq[n={n},m=10]'} <= got
    if fam != 'F5': assert f'aug_build[n={n}]' in got
    else: assert {f'aug_build_dense[n={n}]', f'dense_scale[n={n}]', f'dense_add[n={n}]', f'dense_matvec[n={n}]', f'dense_matvec[n={n + 1}]', f'dense_scale[n={n + 1}]', f'dense_add[n={n + 1}]'} <= got
    if fam in ('F3', 'F6'): assert {'jrem', 'jac_assemble[bw=3]', 'gbtrf[bw=3,r]'} <= got
    if fam == 'F6': assert 'a_face' in got
    if fam == 'F5': assert {f'jac_assemble[dense,n={M + 1}]', f'dense_lu[n={M + 1},r]', f'dense_solve[n={M + 1},c]', 'cond'} <= got
    for r in rs:
        md, lo, hi = float(r['median_s']), float(r['min_s']), float(r['max_s'])
        assert all(math.isfinite(x) for x in (md, lo, hi, float(r['q25_s']), float(r['q75_s'])))
        assert lo <= md <= hi and lo <= float(r['q25_s']) <= float(r['q75_s']) <= hi
        assert int(r['n_trials']) == 3 and int(r['n_warm']) == 1 and int(r['K_per_batch']) >= 1
        assert r['key'] == 'feat[toy]' or md > 0
    P = load_prices(fam, M, str(tmp_path)); assert set(P) == got
    with open(os.path.join(str(tmp_path), 'json', f'prices_{fam}_M{M}.json')) as fh: J = json.load(fh)['provenance']
    for k in ('git_hash', 'node', 'python', 'numpy', 'scipy', 'torch', 'threads', 'time_utc', 'protocol'): assert k in J

def test_feat_inner_unpriced_fails(tmp_path):
    with pytest.raises(ValueError, match='inner keys not priced'):
        prices.measure_prices('F1', 16, str(tmp_path), keys=['f', 'feat'], state='u0', protocol=FAST, gmres_m_max=0,
                              featuresets={'x': (lambda: None, (), {'rfft[n=16]': 1})})

def test_ref_state_small_M():
    eq = prices.build_problem('F2', 16); u, t, src = prices.realistic_state(eq, 'ref')
    assert t == pytest.approx(0.5 * eq.T) and np.all(np.isfinite(u)) and 'radau' in src

@pytest.mark.parametrize('scheme', ['SANAA5-ML', 'SANAA5-ML-v2'])
def test_price_arm_nets_ml(tmp_path, scheme):
    """lane B7: group.price_arm_nets appends finite nn/feat rows, and a short run of the arm prices with no missing key"""
    from HighOrderIntegration import paths
    from HighOrderIntegration.integrators import registry
    from HighOrderIntegration.benchmark import group as G, ledger as LG, protocols as PRO
    fam, M = 'F1', 64; eq = prices.build_problem(fam, M)
    try: s = registry.REGISTRY[scheme](eq, backend=PRO.BACKEND)
    except (FileNotFoundError, OSError, ImportError) as e: pytest.skip(f'{scheme}: nets not on this machine ({e})')
    prices.measure_prices(fam, M, str(tmp_path), state='u0', expm_m_max=4, gmres_m_max=4, protocol=FAST)
    tab = os.path.join(str(tmp_path), 'csv', f'prices_{fam}_M{M}.csv'); n0 = len(_rows(str(tmp_path), fam, M)[1])
    keys = G.price_arm_nets(scheme, prices.build_problem(fam, M), tab, protocol=FAST)
    assert any(k.startswith('nn[') for k in keys) and any(k.startswith('feat[') for k in keys), keys
    cols, rs = _rows(str(tmp_path), fam, M); assert len(rs) == n0 + len(keys)
    P = load_prices(fam, M, str(tmp_path))
    for k in keys: assert math.isfinite(P[k]) and P[k] >= 0, (k, P[k])
    assert G.price_arm_nets(scheme, prices.build_problem(fam, M), tab, protocol=FAST) == []       # idempotent
    dt = float(eq.T) / 256; s.advance(eq.u0(), dt, 16 * dt, start=PRO.START)
    assert any(k.startswith('nn[') for k in s.c.led.totals_by_key())
    pr = LG.price_run(s.c.led.counts, P); assert math.isfinite(pr['Cmeas']) and pr['Cmeas'] > 0
    with open(os.path.join(str(tmp_path), 'json', f'prices_{fam}_M{M}.json')) as fh: J = json.load(fh)
    assert J['arm_nets'][-1]['keys'] == keys
