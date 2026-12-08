"""benchmark/recost_rows.py (job 1903709 recost): rows re-priced from their ledger sidecars by the REAL group.ledger_cost_fields
(no stub), the identity / independent checks, the refusals, and the stage-4 breakdown on the output (--bk-parts-optional).
Synthetic fixture: tiny price tables + 0c39176f-style sidecars (counts_by_component, no counts_bk_by_kind) + the real N2 manifest.
Optional real-data test: HOI_RECOST_FIXTURE=<dir with src/csv, src/json/ledger, prices/csv, models> (fetched read-only)."""
import csv, json, math, os, shutil
import pytest
from HighOrderIntegration.benchmark import recost_rows as R, group as BG, ledger as LG, cost_convention_breakdown as CB
from HighOrderIntegration import paths

FAM, MS = 'F2', (64, 128, 256)

def _nn_key():
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import models as MD
    return LG.net_key(MD.build('N2', 'dil2t', 9, 1))

def _models(tmp):
    d = tmp / 'models' / 'n2_v3'; d.mkdir(parents=True)
    (d / 'manifest.json').write_text(json.dumps(dict(kind='N2', arch='dil2t', cin=9, cout=1, macs_per_point=72, framework='torch')))
    return str(tmp / 'models')

def _prices(tmp, nk):
    d = tmp / 'prices' / 'csv'; d.mkdir(parents=True)
    for M in MS:
        rows = dict(f=1e-5, **{f'axpy[n={M}]': 2e-9 * M + 1e-7, f'axpy[n={M + 1}]': 2e-9 * (M + 1) + 1e-7, f'norm[n={M}]': 1e-6,
                    f'vop[n={M}]': 3e-7, 'feat[_pc_v3]': 4e-6, nk: 5e-5})
        with open(d / f'prices_{FAM}_M{M}.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['key', 'median_s']); w.writerows(rows.items())
    return str(tmp / 'prices')

def _src(tmp, price_dir, nk, arms=('base', 'N2'), M=128):
    """rows + sidecars as the 0c39176f group.py wrote them (old Cmeas = every count at the timed price)"""
    src = tmp / 'src'; (src / 'csv').mkdir(parents=True); (src / 'json' / 'ledger').mkdir(parents=True)
    prices, p, sha = BG.load_price_table(price_dir, FAM, M)
    rows = []
    for i, arm in enumerate(arms):
        lab = f'{FAM}_toy__N{M}_Nt4_t1'; rid = f'{arm}__{lab}'
        c = {('main', 'f'): 10 + i, ('main', f'axpy[n={M}]'): 40, ('bk', f'norm[n={M}]'): 7 + i, ('bk', f'axpy[n={M}]'): 3}
        if arm != 'base': c.update({('main', nk): 5, ('feat', f'vop[n={M}]'): 11, ('feat', 'feat[_pc_v3]'): 5})
        old = LG.price_run(c, prices)
        by = {}
        for (comp, key), n in c.items(): by.setdefault(comp, {})[key] = n
        sp = src / 'json' / 'ledger' / f'ledger_{rid}.json'
        sp.write_text(json.dumps(dict(run_id=rid, family=FAM, M=M, definition='ledger_v1', price_table=p, price_table_sha256=sha,
                                      counts_by_component=by, Cmeas=old['Cmeas'], wall=0.5, arm=arm, scheme='rHEM3-base', mode='ladder')))
        rows.append(dict(label=lab, family=FAM, M=M, arm=arm, stable='True', wall=0.5, Cmeas=repr(old['Cmeas']), T_model=repr(old['T_model']),
                         C_bk=repr(old['C_bk']), C_feat=repr(old.get('C_feat', 0.0)), Cmeas_def='ledger_v1', price_table=os.path.basename(p),
                         price_table_sha256=sha, ledger_json=f'/gdata/elsewhere/json/ledger/ledger_{rid}.json'))
    with open(src / 'csv' / f'rows_T1hiM_M{M}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    return str(src)

@pytest.fixture
def toy(tmp_path):
    nk = _nn_key(); md = _models(tmp_path); pd = _prices(tmp_path, nk); src = _src(tmp_path, pd, nk)
    return dict(tmp=tmp_path, nk=nk, models=md, prices=pd, src=src, dst=str(tmp_path / 'dst'))

def _run(t, **kw):
    return R.run(t['src'], t['dst'], t['prices'], models_dir=t['models'], echo=lambda *a: None, **kw)

def test_recost_real_cost_code(toy, monkeypatch):
    monkeypatch.setattr(paths, 'MODELS', toy['models']); BG._ARITH_SPECS.clear()
    s = _run(toy, expect_rows=2)
    assert s['rows'] == 2 and s['cost_convention'] == R.REQUIRED_CONVENTION == BG.COST_CONVENTION
    assert s['identity_b_max_rel'] < 1e-12 and s['independent_c_max_rel'] < 1e-12
    rows = list(csv.DictReader(open(os.path.join(toy['dst'], 'csv', 'rows_T1hiM_M128.csv'))))
    by = {r['arm']: r for r in rows}
    M = 128; pr = LG.load_prices(FAM, M, toy['prices'])
    # base: Cmeas = main counts only (bk excluded); old kept as Cmeas_ledgerv1
    assert math.isclose(float(by['base']['Cmeas']), (10 * pr['f'] + 40 * pr[f'axpy[n={M}]']) / pr['f'], rel_tol=1e-12)
    assert float(by['base']['Cmeas_ledgerv1']) > float(by['base']['Cmeas'])
    assert math.isclose(float(by['base']['C_bookkeeping_excluded']), (7 * pr[f'norm[n={M}]'] + 3 * pr[f'axpy[n={M}]']) / pr['f'], rel_tol=1e-12)
    # N2: the ConvNet forward at (72 + 4) x n x b, b = slope 2e-9 of axpy[n] (exact linear tables)
    want = (11 * pr['f'] + 40 * pr[f'axpy[n={M}]'] + 5 * 76 * M * 2e-9) / pr['f']
    assert math.isclose(float(by['N2']['Cmeas']), want, rel_tol=1e-9)
    assert math.isclose(float(by['N2']['C_feat_excluded']), (11 * pr[f'vop[n={M}]'] + 5 * pr['feat[_pc_v3]']) / pr['f'], rel_tol=1e-12)
    for r in rows:
        assert r['cost_convention'] == R.REQUIRED_CONVENTION and r['recost'] == 'sidecar' and r['Cmeas_def'] == 'ledger_v1'
        assert all(r[f'C_bk_{k}'] == 'nan' for k in LG.BK_KINDS)          # no kind split in the old sidecars: NaN, said
        assert os.path.isfile(r['ledger_json']) and r['ledger_json'].startswith(toy['dst'])
    assert R.verify(toy['dst'], echo=lambda *a: None) == 2
    # stage 4 on the output: refused without the flag (bk kinds all NaN), OK with it
    with pytest.raises(CB.Fail):
        CB.breakdown(CB.load(os.path.join(toy['dst'], 'csv')))
    res = CB.breakdown(CB.load(os.path.join(toy['dst'], 'csv')), bk_optional=True)
    assert len(res) == 1 and res[0]['arm'] == 'N2' and math.isclose(res[0]['ratio_final_median'], float(by['N2']['Cmeas']) / float(by['base']['Cmeas']))
    assert math.isclose(res[0]['ratio_old_median'], float(by['N2']['Cmeas_ledgerv1']) / float(by['base']['Cmeas_ledgerv1']), rel_tol=1e-12)
    # a second run never overwrites
    with pytest.raises(R.Fail) as e: _run(toy)
    assert e.value.code == 2

def test_dry_run_writes_nothing(toy, monkeypatch):
    monkeypatch.setattr(paths, 'MODELS', toy['models']); BG._ARITH_SPECS.clear()
    _run(toy, dry_run=True)
    assert not os.path.exists(toy['dst'])

def test_stale_convention_refused(toy, monkeypatch):
    monkeypatch.setattr(BG, 'COST_CONVENTION', 'ledger_v1')
    with pytest.raises(R.Fail) as e: _run(toy)
    assert e.value.code == 3 and 'stale group.py' in str(e.value)
    assert not os.path.exists(toy['dst'])

def test_price_sha_mismatch_refused(toy, monkeypatch):
    monkeypatch.setattr(paths, 'MODELS', toy['models']); BG._ARITH_SPECS.clear()
    p = os.path.join(toy['prices'], 'csv', f'prices_{FAM}_M128.csv')
    with open(p, 'a', newline='') as fh: fh.write('extra_key,1e-9\n')              # the table changed since the run
    with pytest.raises(R.Fail) as e: _run(toy)
    assert e.value.code == 3 and 'price table sha' in str(e.value)

def test_identity_break_refused(toy, monkeypatch):
    monkeypatch.setattr(paths, 'MODELS', toy['models']); BG._ARITH_SPECS.clear()
    p = os.path.join(toy['src'], 'csv', 'rows_T1hiM_M128.csv')
    rows = list(csv.DictReader(open(p))); rows[1]['Cmeas'] = repr(float(rows[1]['Cmeas']) * 1.001)   # old Cmeas not from these counts
    with open(p, 'w', newline='') as fh: w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    with pytest.raises(R.Fail) as e: _run(toy)
    assert e.value.code == 3 and 'identity (b)' in str(e.value)

def test_missing_sidecar_refused(toy, monkeypatch):
    monkeypatch.setattr(paths, 'MODELS', toy['models']); BG._ARITH_SPECS.clear()
    d = os.path.join(toy['src'], 'json', 'ledger'); os.remove(os.path.join(d, sorted(os.listdir(d))[0]))
    with pytest.raises(R.Fail) as e: _run(toy)
    assert e.value.code == 2 and 'sidecar not found' in str(e.value)

def test_cli_exit_codes(toy, monkeypatch, capsys):
    monkeypatch.setattr(paths, 'MODELS', toy['models']); BG._ARITH_SPECS.clear()
    a = ['--src', toy['src'], '--dst', toy['dst'], '--price-dir', toy['prices'], '--models-dir', toy['models']]
    assert R.main(a + ['--expect-rows', '3']) == 3                                 # row count contract
    assert R.main(a + ['--expect-rows', '2']) == 0
    assert R.main(['--dst', toy['dst'], '--verify-only']) == 0
    assert R.main(a) == 2                                                          # refuses to overwrite

@pytest.mark.skipif(not os.environ.get('HOI_RECOST_FIXTURE'), reason='HOI_RECOST_FIXTURE (fetched job-1903709 data) not set')
def test_real_1903709_fixture(tmp_path, monkeypatch):
    fx = os.path.abspath(os.environ['HOI_RECOST_FIXTURE'])
    if os.name == 'nt' and not fx.startswith('\\\\?\\'): fx = '\\\\?\\' + fx        # Windows: the sidecar names exceed MAX_PATH
    md = os.path.join(fx, 'models')
    monkeypatch.setattr(paths, 'MODELS', md); BG._ARITH_SPECS.clear()
    s = R.run(os.path.join(fx, 'src'), str(tmp_path / 'dst'), os.path.join(fx, 'prices'), models_dir=md, dry_run=True, echo=lambda *a: None,
              expect_rows=int(os.environ.get('HOI_RECOST_EXPECT', '0')) or None)
    assert s['identity_b_max_rel'] < 1e-9 and s['independent_c_max_rel'] < 1e-9 and s['cmeas_ratio_new_over_old_max'] <= 1.0
