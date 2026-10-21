"""cost lane (Ledger API v1): synthetic tests of the per-run cost outputs (no time stepping, no real data).
Fake ledger + fake price table -> row columns, coverage, fail-loud on an unpriced key / missing table, old-definition labelling
and the never-mix guard of compare, plot_cost_v1 (Cmeas + wall only, no declared currency)."""
import csv, json, os, tempfile
import numpy as np
import pytest
from HighOrderIntegration.benchmark import group as BG
from HighOrderIntegration.benchmark import ledger as LG
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E

def _table(d, fam, M, prices):
    os.makedirs(os.path.join(d, 'csv'), exist_ok=True); p = os.path.join(d, 'csv', f'prices_{fam}_M{M}.csv')
    with open(p, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['key', 'median_s', 'min_s', 'max_s', 'q25_s', 'q75_s', 'K_per_batch', 'n_trials', 'n_warm', 'node'])
        for k, v in prices.items(): w.writerow([k, v, v, v, v, v, 10, 10, 3, 'fake'])
    return p

def _ledger():
    L = LG.Ledger(); L.charge('f', 10)
    with L.component('gmres'): L.charge('dot[n=8]', 4); L.charge('bsolve[bw=3,r]', 2)
    with L.component('phi'): L.charge('expm_phi[m=4,k=3]', 1)
    return L

def test_row_columns_and_coverage(tmp_path):
    pd = str(tmp_path / 'prices'); _table(pd, 'F1', 512, {'f': 1e-3, 'dot[n=8]': 1e-6, 'bsolve[bw=3,r]': 2e-4, 'expm_phi[m=4,k=3]': 5e-4})
    row = BG.ledger_cost_fields(_ledger(), 'F1', 512, 0.02, 'arm__lab', str(tmp_path / 'json' / 'ledger'), price_dir=pd)
    T = 10 * 1e-3 + 4 * 1e-6 + 2 * 2e-4 + 5e-4
    assert abs(row['T_model'] - T) < 1e-15 and abs(row['Cmeas'] - T / 1e-3) < 1e-12 and abs(row['coverage'] - T / 0.02) < 1e-12
    assert abs(row['C_gmres_bookkeeping'] - 4e-6 / 1e-3) < 1e-12 and abs(row['C_phi_internal'] - 0.5) < 1e-12 and abs(row['C_gmres'] - (4e-6 + 4e-4) / 1e-3) < 1e-12
    assert row['Cmeas_def'] == BG.LEDGER_DEF and row['price_table'] == 'prices_F1_M512.csv' and len(row['price_table_sha256']) == 64
    assert not any(k.startswith('n_') for k in row) and not (set(BG.DECLARED) & set(row))
    doc = json.load(open(row['ledger_json'])); assert doc['totals_by_key']['f'] == 10 and doc['counts_by_component']['gmres']['dot[n=8]'] == 4
    # family -> table mapping
    r2 = BG.ledger_cost_fields(_ledger(), 'F6', 512, 0.02, 'x', str(tmp_path / 'j'), price_dir=pd, mapping={'F6': 'F1'}); assert r2['Cmeas'] == row['Cmeas']

def test_fail_loud(tmp_path):
    pd = str(tmp_path / 'prices'); _table(pd, 'F1', 512, {'f': 1e-3, 'dot[n=8]': 1e-6})
    with pytest.raises(BG.PricingError, match='bsolve'): BG.ledger_cost_fields(_ledger(), 'F1', 512, 0.02, 'r', str(tmp_path / 'j'), price_dir=pd)
    with pytest.raises(BG.PricingError, match='missing'): BG.ledger_cost_fields(_ledger(), 'F2', 512, 0.02, 'r', str(tmp_path / 'j'), price_dir=pd)
    with pytest.raises(BG.PricingError): BG.ledger_cost_fields(_ledger(), 'F1', 512, 0.02, 'r', str(tmp_path / 'j'), price_dir='')
    with pytest.raises(SystemExit, match='price table'): E.cost_setup(str(tmp_path / 'csv' / 'rows.csv'), [('F9', 512)], price_dir=pd)

def test_stage0_reuses_and_measures(tmp_path):
    pd = str(tmp_path / 'p'); _table(pd, 'F1', 512, {'f': 1.0}); calls = []
    def runner(argv, env):
        calls.append((argv, env['OMP_NUM_THREADS'])); _table(pd, argv[argv.index('--family') + 1], int(argv[argv.index('--M') + 1]), {'f': 1.0}); return 0
    st = BG.measure_prices_stage0([('F1', 512), ('F2', 1024)], pd, runner=runner, echo=lambda *a, **k: None)
    assert [x[2] for x in st] == ['present', 'measured'] and len(calls) == 1 and calls[0][1] == '1' and 'HighOrderIntegration.benchmark.prices' in calls[0][0]

def test_old_definition_labelled_and_never_mixed(monkeypatch, tmp_path):
    from HighOrderIntegration.io.records import write_row
    from HighOrderIntegration.io.naming import run_label
    st = ('F3', dict(M=32, case='smooth', mean=1.4, amp=0.45, kappa0=0.15, n_exp=0)); eq = splits.make_equation(*st)
    monkeypatch.setattr(E, 'group_settings', lambda g, M, fam=None, mode='ladder': [(st[0], st[1], splits.CAMPAIGN_LADDER)] if M == 32 else [])
    arms = str(tmp_path / 'csv' / 'arms.csv'); sink = E.RowSink(arms); cdir = str(tmp_path / 'rows')
    for Nt in (4, 8, 16, 32):
        dt = eq.T / Nt; lab = run_label(eq, Nt=Nt)
        sink.append(dict(arm='base', scheme_name='rHEM3-base', label=lab, family='F3', M=32, Nt=Nt, dt=dt, err=1e-1 * dt ** 3, stable=True, rejected_regime=False,
                         Cmeas=100.0 * Nt, Cmeas_def=BG.LEDGER_DEF, Cmeas_source=BG.CMEAS_SOURCE_LEDGER, Cmeas_olddef=90.0 * Nt, T_model=0.009 * Nt, coverage=0.9, wall=0.01 * Nt))
        old = dict(label=lab, family='F3', M=32, scheme='ARK3', N=Nt, Nt=Nt, dt=dt, err=4e-1 * dt ** 3, stable=True, rejected_regime=False, nf=10 * Nt, t_f=1e-3 * Nt,
                   nS=0, nlin=0, nSJ=0, nphi=0, nJ=0, nft=0, nL=0, nNN=0, nfeat=0, nfft=0, nrfft=0, wall=0.02 * Nt, threads_omp='1')   # old row: no Cmeas_def
        write_row(os.path.join(cdir, f'{lab}__ARK3.csv'), old)
        write_row(os.path.join(cdir, f'{lab}__SDIRK3.csv'), dict(old, scheme='SDIRK3', Cmeas=50.0 * Nt, Cmeas_def=BG.LEDGER_DEF, Cmeas_source=BG.CMEAS_SOURCE_LEDGER,
                                                                  T_model=0.01 * Nt, coverage=0.5, C_main=50.0 * Nt))
    t = E.compare(arms, 'T1hiM', 32, cdir, str(tmp_path / 'csv' / 'cmp'), print_=False)
    ark = [c for c in t['cells'] if c['method'] == 'ARK3']
    assert all(np.isnan(c['Cmeas']) and c['Cmeas_source'] == BG.OLD_DEF and c['Cmeas_def'] == BG.OLD_DEF and abs(c['Cmeas_olddef'] - 10 * c['Nt']) < 1e-9 for c in ark)
    sd = [c for c in t['cells'] if c['method'] == 'SDIRK3']; assert all(c['Cmeas'] == 50.0 * c['Nt'] and c['coverage'] == 0.5 for c in sd)
    ee = {r['comparator']: r for r in t['equal_error']}
    assert np.isnan(ee['ARK3']['Cmeas_ratio_arm_over_comp']) and 'never mixed' in ee['ARK3']['Cmeas_def_skip']
    assert np.isfinite(ee['SDIRK3']['Cmeas_ratio_arm_over_comp']) and ee['SDIRK3']['Cmeas_def_skip'] == '' and np.isfinite(ee['ARK3']['wall_ratio_arm_over_comp'])
    for n in ('cells', 'order', 'stability_limits', 'equal_error'):
        hdr = next(csv.reader(open(str(tmp_path / 'csv' / f'cmp_{n}.csv')))); assert not (set(BG.DECLARED) & set(hdr)), (n, hdr)
    # a legacy evaluate row (old Cmeas column, no Cmeas_def) is relabelled on read
    r = E.cost_def_normalize(dict(Cmeas=5.0)); assert np.isnan(r['Cmeas']) and r['Cmeas_olddef'] == 5.0 and r['Cmeas_def'] == BG.OLD_DEF
    # move-aside of old rows before a resume
    p = str(tmp_path / 'csv' / 'mix.csv'); s2 = E.RowSink(p); s2.append(dict(arm='a', label='x', Cmeas=1.0)); s2.append(dict(arm='a', label='y', Cmeas=2.0, Cmeas_def=BG.LEDGER_DEF))
    assert E.move_olddef_rows(p, False) == 1 and [r['label'] for r in E.read_rows(p)] == ['y'] and [r['label'] for r in E.read_rows(p[:-4] + '_olddef.csv')] == ['x']
    # plot_cost_v1: tables + png/pdf, Cmeas + wall only
    from HighOrderIntegration.benchmark import perf_plots as PP
    o = PP.plot_cost_v1([arms, cdir], str(tmp_path / 'pc'))
    assert len(o['tables']['cells']) == 12 and any(f.endswith('.png') for f in o['files']) and any(f.endswith('.pdf') for f in o['files'])
    hdr = next(csv.reader(open(str(tmp_path / 'pc' / 'csv' / 'cost_v1_cells.csv')))); assert 'Cmeas' in hdr and 'wall' in hdr and not (set(BG.DECLARED) & set(hdr))
