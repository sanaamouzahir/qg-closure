"""tests for benchmark/recost_old_bigM.py (driver) and benchmark/recost_old_bigM_summary.py (summary): synthetic only, no time stepping.
Planner cell list, reference filtering, task env, the price stage with a fake shared dir, ratio tables on fabricated rows."""
import os, sys, json, math, csv, hashlib
import pytest
from HighOrderIntegration.benchmark import recost_old_bigM as D
from HighOrderIntegration.benchmark import recost_old_bigM_summary as S
from HighOrderIntegration.benchmark import group as G
from HighOrderIntegration.benchmark import refcache as RC
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration import paths

def _sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()

@pytest.fixture
def lane(tmp_path_factory, monkeypatch):
    """a fake bundle: BUNDLE/data/{comparators (old rows), benchmark/references}; OUT = the lane's own folder; process state restored"""
    B = tmp_path_factory.mktemp('r') / 'b'; (B / 'data' / 'comparators').mkdir(parents=True); ref = B / 'data' / 'benchmark' / 'references'; ref.mkdir(parents=True)
    out = B / 'data' / 'comparators' / 'testing' / D.RUN
    monkeypatch.setenv('HOI_BUNDLE', str(B)); monkeypatch.setenv('HOI_GIT_HASH', 'abc1234')
    for k in ('HOI_REF_INLINE', 'HOI_RERUN_MMIN', 'HOI_RERUN_256', 'HOI_NET_MAP'): monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('HOI_RESULTS', str(B.parent / 'untouched')); monkeypatch.setenv('HOI_REF_DIR', str(ref))
    monkeypatch.setattr(paths, 'RESULTS', paths.RESULTS)                       # setup() overwrites it: restore after the test
    return dict(B=B, out=out, ref=ref)

def _plan(L, groups=('T3', 'T3sweep'), schemes=None, Ms=D.M_DEFAULT):
    D.setup(str(L['out']), str(L['ref']))
    return D.cells(list(groups), schemes or D.schemes_of(), list(Ms), str(L['ref']))

def _touch_refs(L, rows, keep):
    """create the reference cache file for the settings (group, index) in keep"""
    for r in rows:
        if (r['group'], r['index']) in keep and r['status'] != 'excluded':
            open(r['ref_path'], 'wb').write(b'x')

# ------------------------------------------------------------------ (1) the cell list -------------------------------------
EXPECT = {('T3', 4), ('T3', 5)} | {('T3sweep', i) for i in (2, 3, 4, 5, 8, 9, 10, 11, 14, 15, 16, 17, 20, 21, 22, 23, 26, 27, 28)}

def test_planner_cell_list_is_the_21_settings(lane):
    rows = _plan(lane)
    live = {(r['group'], r['index']) for r in rows if r['status'] != 'excluded'}
    assert live == EXPECT and len(live) == 21
    assert all(r['M'] >= 512 for r in rows)
    fams = {}
    for (g, i) in live:
        r = next(x for x in rows if x['group'] == g and x['index'] == i); fams.setdefault((g, r['family']), []).append(r['M'])
    assert sorted(fams[('T3', 'F3')]) == [2048, 4096]
    assert ('T3', 'F1') not in fams and ('T3', 'F2') not in fams                    # duplicates of T3sweep: not live T3 cells
    assert sorted(fams[('T3sweep', 'F5')]) == [512, 1024, 2048]                      # F5 only up to 2048
    assert sum(len(v) for k, v in fams.items() if k[0] == 'T3sweep' and k[1] in ('F1', 'F2')) == 16

def test_planner_marks_duplicates_and_f5_cap_excluded(lane):
    rows = _plan(lane)
    dup = [r for r in rows if r['group'] == 'T3' and r['family'] in ('F1', 'F2')]
    assert dup and all(r['status'] == 'excluded' and 'DUPLICATE_OF' in r['reason'] for r in dup)
    f5 = [r for r in rows if r['group'] == 'T3sweep' and r['family'] == 'F5' and r['M'] > 512 and r['scheme'] == 'EXPRB43']
    assert f5 and all(r['status'] == 'excluded' for r in f5)
    assert not any(r['group'] == 'T3sweep' and r['family'] == 'F5' and r['M'] == 4096 for r in rows)   # no F5 4096 setting exists
    names = {r['scheme'] for r in rows}
    assert {'SANAA5-ML-v2', 'rHEM3-samenode', 'rHEM3', 'SANAA5-num', 'ARK3', 'BDF4'} <= names

def test_planner_refuses_t7_and_small_M(lane, capsys):
    with pytest.raises(SystemExit): D.check_groups(['T3', 'T7'])
    with pytest.raises(SystemExit): D.check_M([256])
    with pytest.raises(SystemExit): D.main(['plan', '--out', str(lane['out']), '--groups', 'T7'])
    with pytest.raises(SystemExit): D.main(['plan', '--out', str(lane['out']), '--groups', 'T3', '--M', '256'])
    assert not (lane['out'] / 'csv' / 'plan.csv').exists()                          # refused before anything is written

def test_planner_small_M_settings_are_not_cells(lane):
    rows = _plan(lane, groups=('T1', 'T5'))
    assert all(r['M'] >= 512 for r in rows)                                          # T1/T5 are M <= 256 in the old plan
    assert not [r for r in rows if r['status'] == 'todo']

def test_out_guards(lane):
    with pytest.raises(SystemExit): D.guard_out(str(lane['B'] / 'data' / 'comparators'))                    # old rows root
    with pytest.raises(SystemExit): D.guard_out(str(lane['B'] / 'data' / 'comparators' / 'testing' / 'Step1_NoML_Step2_NNcorrection_Step3_NNest'))
    res = D.guard_out(str(lane['out']))
    assert res == os.path.join(str(lane['out']), 'results') and res != str(lane['B'] / 'data' / 'comparators')

# ------------------------------------------------------------------ (2) references -----------------------------------------
def test_missing_references_are_listed_and_not_tasks(lane):
    rows = _plan(lane)
    have = {('T3sweep', 2), ('T3sweep', 8), ('T3', 4)}
    _touch_refs(lane, rows, have)
    rows = _plan(lane)                                                              # statuses re-read from the folder
    live = [r for r in rows if r['status'] != 'excluded']
    for r in live:
        want = 'todo' if (r['group'], r['index']) in have else 'no_reference'
        assert r['status'] == want, (r['group'], r['index'], r['status'])
    miss = D.missing_references(rows)
    assert {(m['group'], m['index']) for m in miss} == EXPECT - have
    assert all(not os.path.exists(m['ref_path']) for m in miss)
    ts = D.tasks_of(rows, str(lane['out']), str(lane['ref']), 'abc1234')
    assert ts and all(t.row['status'] == 'todo' and (t.row['group'], t.row['index']) in have for t in ts)
    assert not any(os.path.exists(m['ref_path']) for m in miss)                      # nothing was built

def test_done_marker_makes_a_cell_not_a_task(lane, monkeypatch):
    # the real marker path is longer than Windows MAX_PATH with the long RUN name: shorten it (same OUT/results root) for the existence check
    short = lambda group, eq, scheme: os.path.join(str(lane['out']), 'results', 'd', f'{group}_{eq.family}_{int(eq.M)}_{scheme}.json')
    monkeypatch.setattr(G, 'done_path', short)
    rows = _plan(lane); _touch_refs(lane, rows, {('T3sweep', 2)})
    rows = _plan(lane); r0 = next(r for r in rows if r['status'] == 'todo' and r['scheme'] == 'rHEM3')
    assert r0['done_path'].startswith(os.path.join(str(lane['out']), 'results'))                  # markers live under OUT/results
    os.makedirs(os.path.dirname(r0['done_path']), exist_ok=True); open(r0['done_path'], 'w').write('{}')
    rows = _plan(lane)
    same = lambda r: r['scheme'] == 'rHEM3' and r['index'] == r0['index'] and r['group'] == r0['group']
    assert next(r for r in rows if same(r))['status'] == 'done'
    ts = D.tasks_of(rows, str(lane['out']), str(lane['ref']), 'abc1234')
    assert not [t for t in ts if same(t.row)]

# ------------------------------------------------------------------ (3) the task env ---------------------------------------
def test_task_env(lane, monkeypatch):
    rows = _plan(lane); _touch_refs(lane, rows, {('T3sweep', 2)}); rows = _plan(lane)
    monkeypatch.setenv('HOI_REF_INLINE', '1')                                       # an inherited inline flag must not reach the tasks
    ts = D.tasks_of(rows, str(lane['out']), str(lane['ref']), 'abc1234')
    assert ts
    old = str(lane['B'] / 'data' / 'comparators')
    for t in ts:
        e = t.env
        assert e['HOI_TIMING_REPEATS'] == '3' and e['HOI_TIMING_WARMUP'] == '1' and e['HOI_REF_NOBUILD'] == '1'
        assert 'HOI_REF_INLINE' not in e
        assert e['HOI_RESULTS'] == os.path.join(str(lane['out']), 'results') and os.path.abspath(e['HOI_RESULTS']) != os.path.abspath(old)
        assert e['HOI_PRICE_DIR'] == os.path.join(str(lane['out']), 'prices') and e['HOI_REF_DIR'] == str(lane['ref'])
        assert e['OMP_NUM_THREADS'] == e['MKL_NUM_THREADS'] == e['OPENBLAS_NUM_THREADS'] == '1'
        assert e['HOI_GIT_HASH'].startswith('abc1234+' + D.RUN + ':')
        assert t.argv[1:5] == ['-m', 'HighOrderIntegration.benchmark.nnpred_nnest_runs', 'exec', 'group'] and 'run-setting' in t.argv
    sam = [t for t in ts if t.row['scheme'] == 'rHEM3-samenode']
    assert sam and all(t.env['HOI_GIT_HASH'].endswith('+alias:rHEM3-samenode=rHEM3') for t in sam)
    ml = [t for t in ts if t.row['scheme'] == 'SANAA5-ML-v2']
    assert ml
    # k is the index into group.setting_tasks(G, [scheme], None)
    for t in ts:
        r = t.row; assert [i for i, _, _ in G.setting_tasks(r['group'], [r['scheme']], None)][r['k']] == r['index']
        assert t.argv[-3:] == [r['scheme'], str(r['k']), 'all']
    # heaviest first: the pool sorts by size; the sizes are attached
    assert all(t.size == t.row['size'] for t in ts)

def test_dry_run_drops_inline_flags_from_process_env(lane, monkeypatch, capsys):
    rows = _plan(lane); _touch_refs(lane, rows, {('T3sweep', 2)}); rows = _plan(lane)
    monkeypatch.setenv('HOI_REF_INLINE', '1'); monkeypatch.setenv('HOI_RERUN_MMIN', '1')
    D.stage_runs(str(lane['out']), rows, str(lane['ref']), 2, dry_run=True)
    assert 'HOI_REF_INLINE' not in os.environ and 'HOI_RERUN_MMIN' not in os.environ
    txt = capsys.readouterr().out
    assert 'dry run' in txt and 'HOI_REF_NOBUILD' in txt and '"HOI_TIMING_REPEATS": "3"' in txt

# ------------------------------------------------------------------ (4) the price stage ------------------------------------
def _todo_row(fam, M, scheme='rHEM3', group='T3sweep', index=0):
    return dict(status='todo', family=fam, M=M, scheme=scheme, group=group, index=index)

def test_prices_copy_keep_measure_and_shared_dir_untouched(lane, monkeypatch):
    src = lane['B'] / 'data' / 'comparators' / 'testing' / 'Step1_NoML_Step2_NNcorrection_Step3_NNest' / 'prices'
    out = lane['out']; pdir = out / 'prices'
    (src / 'csv').mkdir(parents=True); (src / 'json').mkdir(parents=True)
    (src / 'csv' / 'prices_F1_M512.csv').write_bytes(b'key,median_s\r\nf,1.5\n\x00\xff')            # arbitrary bytes: must be copied byte-identical
    (src / 'json' / 'prices_F1_M512.json').write_text('{"a": 1}')
    (src / 'csv' / 'prices_F2_M512.csv').write_bytes(b'shared F2')
    (src / 'csv' / 'prices_F5_M512.csv').write_bytes(b'shared F5, unused')
    (pdir / 'csv').mkdir(parents=True); (pdir / 'csv' / 'prices_F2_M512.csv').write_bytes(b'OUT F2 existing')   # never overwritten
    snap = {str(p.relative_to(src)): _sha(p) for p in src.rglob('*') if p.is_file()}
    measured = []
    def fake_measure(needs, price_dir, mapping=None, python=None, dry_run=False, echo=print, runner=None):
        for fam, M in needs:
            p = G.price_table_path(price_dir, fam, M, mapping); os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, 'wb').write(b'measured'); measured.append((fam, M))
        return [(f, M, 'measured') for f, M in needs]
    monkeypatch.setattr(G, 'measure_prices_stage0', fake_measure)
    calls = []
    def runner(argv, env): calls.append(argv); return 0
    rows = [_todo_row('F1', 512), _todo_row('F2', 512), _todo_row('F3', 512), _todo_row('F3', 512, scheme='SANAA5-ML-v2')]
    rc = D.stage_prices(str(out), rows, str(src), runner=runner)
    assert rc == 0
    assert (pdir / 'csv' / 'prices_F1_M512.csv').read_bytes() == (src / 'csv' / 'prices_F1_M512.csv').read_bytes()         # copied
    assert _sha(pdir / 'csv' / 'prices_F1_M512.csv') == snap[os.path.join('csv', 'prices_F1_M512.csv')]
    assert (pdir / 'json' / 'prices_F1_M512.json').read_text() == '{"a": 1}'
    assert (pdir / 'csv' / 'prices_F2_M512.csv').read_bytes() == b'OUT F2 existing'                                          # kept
    assert measured == [('F3', 512)] and (pdir / 'csv' / 'prices_F3_M512.csv').read_bytes() == b'measured'                  # only the missing one
    assert not (pdir / 'csv' / 'prices_F5_M512.csv').exists()                                                                # not needed -> not copied
    assert {str(p.relative_to(src)): _sha(p) for p in src.rglob('*') if p.is_file()} == snap                                  # shared dir unchanged
    prov = json.load(open(out / 'json' / 'prices_provenance.json'))
    acts = {(e['table'], e['M']): e['action'] for e in prov['tables']}
    assert acts == {('F1', 512): 'copy', ('F2', 512): 'kept', ('F3', 512): 'measure'}
    e1 = next(e for e in prov['tables'] if e['table'] == 'F1')
    assert e1['src'] == str(src / 'csv' / 'prices_F1_M512.csv') and e1['sha256_src'] == e1['sha256_out'] == snap[os.path.join('csv', 'prices_F1_M512.csv')]
    assert prov['shared_unchanged'] is True
    # the ML arm got its nn/feat append through the netprices subprocess, pointed at OUT/prices only
    assert len(calls) == 1 and 'netprices' in calls[0] and calls[0][calls[0].index('--price-dir') + 1] == str(pdir)

def test_prices_never_overwrite_out_table_even_when_shared_differs(lane, monkeypatch):
    src = lane['B'] / 'shared_prices'; (src / 'csv').mkdir(parents=True); (src / 'csv' / 'prices_F1_M512.csv').write_bytes(b'S')
    pdir = lane['out'] / 'prices'; (pdir / 'csv').mkdir(parents=True); (pdir / 'csv' / 'prices_F1_M512.csv').write_bytes(b'O')
    monkeypatch.setattr(G, 'measure_prices_stage0', lambda *a, **k: pytest.fail('must not measure a present table'))
    D.stage_prices(str(lane['out']), [_todo_row('F1', 512)], str(src))
    assert (pdir / 'csv' / 'prices_F1_M512.csv').read_bytes() == b'O'

def test_prices_dry_run_writes_nothing_and_overlap_refused(lane, monkeypatch):
    src = lane['B'] / 'shared_prices'; (src / 'csv').mkdir(parents=True); (src / 'csv' / 'prices_F1_M512.csv').write_bytes(b'S')
    monkeypatch.setattr(G, 'measure_prices_stage0', lambda *a, **k: [])
    D.stage_prices(str(lane['out']), [_todo_row('F1', 512)], str(src), dry_run=True)
    assert not (lane['out'] / 'prices').exists() and not (lane['out'] / 'json' / 'prices_provenance.json').exists()
    with pytest.raises(SystemExit): D.stage_prices(str(lane['out']), [_todo_row('F1', 512)], str(lane['out'] / 'prices'))

def test_netprices_refuses_the_shared_dir(lane):
    with pytest.raises(SystemExit): D.netprices('T3sweep', 2, 'SANAA5-ML-v2', D.default_price_src())

# ------------------------------------------------------------------ (5) the summary ----------------------------------------
SET = '{"M": 512}'
def _row(scheme, Nt, cmeas, wall, **kw):
    r = dict(family='F1', setting=SET, M=512, Nt=Nt, dt=1.0 / Nt, scheme=scheme, err=1e-3, stable='True', Cmeas=cmeas, Cmeas_def='ledger_v1',
             wall=wall, wall_rule='warmup1_median3', n_repeats=3)
    r.update(kw); return r

def test_ratio_table_cmeas_and_wall_per_Nt_and_old_column_named():
    new = []
    for Nt, (a, b, c) in {8: (30., 10., 12.), 16: (50., 20., 24.)}.items():
        new += [_row('SANAA5-ML-v2', Nt, a, a / 10), _row('rHEM3-samenode', Nt, b, b / 10), _row('rHEM3', Nt, c, c / 10)]
    old = [_row('SANAA5-ML-v2', 8, math.nan, 4.0, Cmeas_def='', costm=40.0, n_repeats=1), _row('rHEM3-samenode', 8, math.nan, 2.0, Cmeas_def='', costm=10.0, n_repeats=1)]
    t = S.ratio_table('T3sweep', new, old)
    assert [x['Nt'] for x in t] == [8, 16]
    x8, x16 = t
    assert x8['Cmeas_ratio_ML_over_samenode'] == pytest.approx(3.0) and x16['Cmeas_ratio_ML_over_samenode'] == pytest.approx(2.5)
    assert x8['wall_ratio_ML_over_samenode'] == pytest.approx(3.0) and x16['wall_ratio_ML_over_samenode'] == pytest.approx(2.5)
    assert x8['Cmeas_ratio_ML_over_rHEM3'] == pytest.approx(2.5) and x16['wall_ratio_ML_over_rHEM3'] == pytest.approx(50 / 24)
    assert x8['Cmeas_rule'] == 'ledger_v1' and x8['wall_rule'] == 'warmup1_median3'
    # the old currency is named in its column; Nt=16 has no old rows -> reason, no old columns
    assert x8['costm_old_declared_ratio_ML_over_samenode'] == pytest.approx(4.0)
    assert x8['wall_old_1run_ratio_ML_over_samenode'] == pytest.approx(2.0)
    assert 'costm_old_declared_ratio_ML_over_samenode' not in x16 and 'old:' in x16['reason']
    # no declared column anywhere in the new table (exact names), and the guard fires on one
    S.check_no_declared('ratio', t)
    with pytest.raises(ValueError): S.check_no_declared('bad', [dict(Nt=8, C_5=1.0)])
    with pytest.raises(ValueError): S.check_no_declared('bad', [dict(Nt=8, costm=1.0)])

def test_ratio_table_refuses_non_ledger_cmeas_and_reports_reason():
    new = [_row('SANAA5-ML-v2', 8, 30., 3.0), _row('rHEM3-samenode', 8, 10., 1.0, Cmeas_def='')]          # samenode priced with an old definition
    x = S.ratio_table('T3sweep', new, [])[0]
    assert math.isnan(x['Cmeas_ratio_ML_over_samenode']) and x['wall_ratio_ML_over_samenode'] == pytest.approx(3.0)
    assert 'Cmeas' in x['reason']
    t = S.new_table('T3sweep', new)
    assert math.isnan([r for r in t if r['scheme'] == 'rHEM3-samenode'][0]['Cmeas']) and 'not ledger_v1' in [r for r in t if r['scheme'] == 'rHEM3-samenode'][0]['Cmeas_source']
    S.check_no_declared('all_rows', t)

def test_summary_refuses_t7_and_equal_roots(tmp_path):
    with pytest.raises(ValueError): S.summarize_group('T7', str(tmp_path))
    with pytest.raises(SystemExit): S.main(['--out', str(tmp_path), '--groups', 'T7'])
    with pytest.raises(SystemExit): S.main(['--out', str(tmp_path), '--old-root', str(tmp_path / 'results')])

def test_summary_only_reads_M_ge_512_rows(tmp_path):
    d = tmp_path / 'rows'; d.mkdir()
    (d / 'F1_x__N256_t1_Nt8__rHEM3.csv').write_text('M,Nt\n256,8\n')
    (d / 'F1_x__N512_t1_Nt8__rHEM3.csv').write_text('M,Nt\n512,8\n')
    names = [os.path.basename(p) for p in S.row_files(str(d))]
    assert names == ['F1_x__N512_t1_Nt8__rHEM3.csv']
    assert [int(r['M']) for r in S.read_dir(str(d))] == [512]

def test_no_nn_price_cells_are_not_tasks(lane):
    rows = _plan(lane); _touch_refs(lane, rows, {('T3sweep', 2)}); rows = _plan(lane)
    r = next(x for x in rows if x['status'] == 'todo' and x['scheme'] == 'SANAA5-ML-v2')
    os.makedirs(lane['out'] / 'json', exist_ok=True)
    json.dump(dict(nn_feat=[dict(table=G.price_table_name(r['family'], {}), M=r['M'], scheme='SANAA5-ML-v2', rc=1)]), open(lane['out'] / 'json' / 'prices_provenance.json', 'w'))
    assert D.mark_no_nn_price(rows, str(lane['out'])) == 1
    assert r['status'] == 'no_nn_price'
    ts = D.tasks_of(rows, str(lane['out']), str(lane['ref']), 'abc1234')
    assert not [t for t in ts if t.row['scheme'] == 'SANAA5-ML-v2'] and [t for t in ts if t.row['scheme'] == 'rHEM3']      # comparators still run
