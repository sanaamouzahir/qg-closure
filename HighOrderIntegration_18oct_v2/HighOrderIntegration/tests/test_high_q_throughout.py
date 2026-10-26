"""tests/test_high_q_throughout.py -- the high-q-throughout campaign (benchmark/high_q_throughout.py, splits.HQ_CASES, the F4 two-front
start) on the REAL modules: labels of existing runs unchanged, groups / cells resolve through the production paths, the arm strings,
and the q / equal-error tables on synthetic rows and traces."""
import os, csv, json, math
import numpy as np
import pytest

from HighOrderIntegration.equations import FAMILIES
from HighOrderIntegration.io.naming import run_label
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.benchmark import high_q_throughout as H

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_f4_default_label_and_u0_unchanged():
    eq = FAMILIES['F4'](M=1024, r=5.0, a=1.35, eps=0.04, kappa0=0.04, n_exp=1.0)     # a T1hiM cell of fullT_cells_20261022.json
    assert run_label(eq, Nt=128) == 'F4_bistable_r5_a1.35_eps0.04_kappa0.04T1_diff2_arith_Lexact_upw5__N1024_Nt128_t5'
    x = eq.x; assert np.array_equal(eq.u0(), 1.35 + 0.04 * (np.sin(x) + 0.5 * np.sin(2 * x)))


def test_f4_two_front_start():
    eq = FAMILIES['F4'](M=256, r=8.0, a=1.5, kappa0=0.05, T=2.0, ic='fronts', fw=0.25)
    lab = run_label(eq, Nt=48)
    assert '_icfronts_fw0.25_' in lab and lab.startswith('F4_bistable_r8_a1.5_eps0.05_')
    u = eq.u0(); x = eq.x
    assert abs(u[np.argmin(abs(x - np.pi))] - 2.0) < 1e-4 and abs(u[0] - 1.0) < 1e-4 and eq.admissible(u)     # tanh tails: 1 - tanh(6.3) ~ 7e-6
    assert u.min() >= 1.0 - 1e-12 and u.max() <= 2.0 + 1e-12
    with pytest.raises(ValueError): FAMILIES['F4'](M=64, ic='nope')


def test_groups_in_splits_and_disjoint_from_training():
    T = splits.test_settings()
    for g in H.all_groups(): assert g in T and T[g], g
    assert len(H.group_ms()) == 10 and len(H.hq_cases()) == 7
    train = {lab.split('__N')[0] for lab in splits.physics_labels('train')}
    mine = {lab.split('__N')[0] for g in H.all_groups() for lab in [x for x in splits.labels(g)]}
    assert not (train & mine)


def test_cells_resolve_and_file_matches():
    H.install()
    from HighOrderIntegration.ml.validation import fullT as FT
    c = H.cells(); assert len(c) == 61
    for x in c: FT._cell_setting(x)
    p = os.path.join(HERE, 'HighOrderIntegration', 'benchmark', H.CELLS_FILE)
    assert json.load(open(p)) == c
    assert all(x['q_pred'] is not None for x in c), 'every cell carries its predicted q'


def test_install_words_and_256_groups():
    E = H.install()
    from HighOrderIntegration.benchmark import arm_tree as AT
    assert set(E.CHECK256_GROUPS) == {'QBLA', 'QBB', 'QZR'}
    assert E.check_group_M('QBLA', 256, True) == 256 and E.check_group_M('QBShiM', 512) == 512
    assert AT.group_words('QBLAhiM', 1024) == 'buckley_leverett_dense_step_ladder_high_resolution_M1024'
    assert H.campaign_path('burgers_steep_shock').endswith('Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/high_q_throughout_test_cases/burgers_steep_shock')


def test_arm_specs():
    s = H.arm_specs()
    assert s == ('base=rHEM3-base:rules_v=g6_20261023;'
                 'N2loop_Drate_gate20=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_gate=0.2,rules_v=g6_20261023')
    from HighOrderIntegration.benchmark import arm_guard as AG
    AG.check_arms('base=rHEM3-base:rules_v=g6_20261023', 'g6_20261023', echo=lambda *a, **k: None)


def _w(p, rows):
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def test_q_thirds_and_tables(tmp_path):
    # trace: 2 steps per third, passes with d_k = 0.5^k (q = 0.5) in the first two thirds and 0.8^k in the last
    lab = H.cells()[0]['label']; g = H.cells()[0]['group']; cell = f'{g}__{lab}'
    steps, passes = [], []
    for st in range(6):
        t = (st + 0.5) / 6.0; q = 0.5 if st < 4 else 0.8
        steps.append(dict(cell=cell, arm='base', step=st, trace_t=t))
        for k in range(4): passes.append(dict(cell=cell, arm='base', step=st, attempt=0, k=k, trace_d_norm=q ** k))
    qt = H.q_thirds(passes, steps)
    qa, th, n = qt[(cell, 'base')]
    assert n == [2, 2, 2] and th[0] == pytest.approx(0.5) and th[1] == pytest.approx(0.5) and th[2] == pytest.approx(0.8)
    tr = tmp_path / 'trace' / 'csv'; tr.mkdir(parents=True); _w(tr / 'passes.csv', passes); _w(tr / 'steps.csv', steps)
    # rows: base err = dt^4 at cost 1/dt; the net arm: same error at 0.6 x the cost
    c0 = H.cells()[0]; fam, M = c0['family'], c0['M']
    rd = tmp_path / 'rows'; rd.mkdir(); R = []
    for x in [c for c in H.cells() if c['group'] == g and c['M'] == M][:4]:
        dt = 0.25 / x['Nt']
        for arm, f in (('base', 1.0), ('N2loop_Drate_gate20', 0.6)):
            R.append(dict(label=x['label'], family=fam, M=M, Nt=x['Nt'], dt=dt, err=dt ** 4, stable='True', rejected_regime='False', nsubfb=0,
                          nNN=0, passes_per_step=3.0, q_map=0.7, q_iter=0.5, Cmeas=f / dt, arm=arm, setting=x['setting']))
    _w(rd / f'rows_{g}_M{M}.csv', R)
    out = tmp_path / 'out'
    assert H.q_tables(str(rd), str(tmp_path / 'trace'), c0['case'], str(out), echo=lambda *a, **k: None) == 0
    ee = list(csv.DictReader(open(out / 'equal_error_per_rung.csv')))
    assert len(ee) == 4 and all(float(r["cost_ratio_at_equal_error"]) == pytest.approx(0.6) for r in ee)
    qq = list(csv.DictReader(open(out / 'q_per_rung_and_time_thirds.csv')))
    first = [r for r in qq if r['label' if 'label' in r else 'Nt'] and int(r['Nt']) == c0['Nt'] and r['arm'] == 'base'][0]
    assert float(first['q_last_third']) == pytest.approx(0.8) and float(first['q_predicted']) == pytest.approx(c0['q_pred'])
    assert (out / 'equal_error_per_rung.md').is_file()


def test_job_script_present_and_linted():
    p = os.path.join(HERE, 'scripts', 'submit_nn2_high_q_throughout.sh'); s = open(p, encoding='utf-8').read()
    import re
    assert '\r' not in s and '#$ -q ib.q' in s and not re.search(r'-q\s+ibamd', s) and not re.search(r'-l\s+h_vmem', s)
    import importlib, sys
    sys.path.insert(0, os.path.join(HERE, 'tests'))
    L = importlib.import_module('test_job_script_lint')
    L.test_compare_at_256_carries_the_permission(p); L.test_prices_never_measure_new_tables_outside_the_creators(p)


def test_plots_on_real_tables(tmp_path):
    """the plot driver end to end on REAL compare / rows tables (the recost fixture of job 1903713, test group 5 at M 256), the in-loop
    D_k arm renamed to the gated key: both arm folders get PNGs under high_q_throughout_test_cases/<case>/<arm>/<run>/"""
    import glob, shutil
    src = os.path.join(HERE, 'tests', 'arm_plots_fixture_recost_1903713'); tab = tmp_path / 'tables'; tab.mkdir()
    for fp in glob.glob(os.path.join(src, '*T5_M256*')):
        rows = list(csv.DictReader(open(fp, newline='')))
        keep = [r for r in rows if r.get('arm', r.get('method')) in ('base', 'N2loop_Drate') or r.get('kind') not in (None, 'v3_arm')]
        for r in keep:
            for c in ('arm', 'method'):
                if r.get(c) == 'N2loop_Drate': r[c] = 'N2loop_Drate_gate20'
            if os.path.basename(fp).startswith('rows_'): r['scheme_rules'] = 'g6_20261023'     # the fixture predates the column
        if keep: _w(tab / os.path.basename(fp), keep)
    root = tmp_path / 'R'
    spec = H.arm_specs(); case = 'burgers_steep_shock'
    rc = H.plots(str(tab), case, str(root), 'TEST', '2026-10-26', '1200', spec)
    from HighOrderIntegration.benchmark import arm_tree as AT, arm_plots as AP
    for k in ('base', 'N2loop_Drate_gate20'):
        d = os.path.normpath(os.path.abspath(AT.arm_dir(str(root), 'png', H.campaign_path(case), k)))
        if os.name == 'nt': d = '\\\\?\\' + d          # extended-length prefix: the PNGs sit below Windows MAX_PATH depth
        n = sum(1 for _, _, fs in os.walk(d) for f in fs if f.endswith('.png'))
        assert n > 0, k
    assert rc in (0, None)


def _mock_tables(tmp_path):
    """the recost fixture of job 1903713 (test group 5, M 256), in-loop D_k arm renamed to the gated key, scheme_rules g6"""
    import glob
    src = os.path.join(HERE, 'tests', 'arm_plots_fixture_recost_1903713'); tab = tmp_path / 'tables'; tab.mkdir()
    for fp in glob.glob(os.path.join(src, '*T5_M256*')):
        keep = [r for r in csv.DictReader(open(fp, newline='')) if r.get('arm', r.get('method')) in ('base', 'N2loop_Drate')
                or r.get('kind') not in (None, 'v3_arm')]
        for r in keep:
            for c in ('arm', 'method'):
                if r.get(c) == 'N2loop_Drate': r[c] = 'N2loop_Drate_gate20'
            if os.path.basename(fp).startswith('rows_'): r['scheme_rules'] = 'g6_20261023'
        if keep: _w(tab / os.path.basename(fp), keep)
    return tab


def _npng(root, case, key):
    from HighOrderIntegration.benchmark import arm_tree as AT
    d = H._xp(AT.arm_dir(str(root), 'png', H.campaign_path(case), key))
    return sum(1 for _, _, fs in os.walk(d) for f in fs if f.endswith('.png'))


def _side(root, case, run='run_2026-10-26_2001_rules_g6_20261023'):
    from HighOrderIntegration.benchmark import arm_tree as AT
    return AT.arm_dir(str(root), 'csv', H.campaign_path(case), AT.ALL_ARMS, run)


def test_full_stage_order_on_a_mock(tmp_path):
    """MACHINE CHECK of incident 2026-10-26 (job 1904083: every plot stage refused the run folder its own breakdown / q-table stages had
    just written). The job's per-case stage ORDER on a tiny mock: stamp -> cost_convention_breakdown -> q-tables -> plots, same job id:
    PNGs in both arm folders and the own files back byte for byte; then every refusal (second plot run, foreign stamp, foreign file,
    no stamp without adoption) and the plots-only adoption of the 1904083 folder (own files, no stamp)."""
    import hashlib
    from HighOrderIntegration.benchmark import cost_convention_breakdown as CB
    tab = _mock_tables(tmp_path); case = 'burgers_steep_shock'; spec = H.arm_specs(); q = lambda *a, **k: None
    root = tmp_path / 'R'; sb = _side(root, case); os.makedirs(H._xp(sb))
    open(H._xp(os.path.join(sb, H.STAMP)), 'w').write('1904999\n')                                   # job script: mkdir BK + stamp
    assert CB.main(['--rows', str(tab), '--out', H._xp(os.path.join(sb, 'cost_breakdown_by_convention.csv')), '--bk-parts-optional']) in (0, None)
    assert H.q_tables(str(tab), str(tmp_path / 'no_trace'), case, H._xp(sb), echo=q) == 0
    before = {n: hashlib.sha256(open(os.path.join(H._xp(sb), n), 'rb').read()).hexdigest() for n in os.listdir(H._xp(sb))}
    assert set(before) <= set(H.OWN_SIDE_FILES) and len(before) >= 6
    assert H.plots(str(tab), case, str(root), '1904999', '2026-10-26', '2001', spec, echo=q) in (0, None)
    assert _npng(root, case, 'base') > 0 and _npng(root, case, 'N2loop_Drate_gate20') > 0
    after = {n: hashlib.sha256(open(os.path.join(H._xp(sb), n), 'rb').read()).hexdigest() for n in before}
    assert after == before and not os.path.exists(H._xp(os.path.normpath(sb) + '.own_files_stash_job_1904999'))
    with pytest.raises(H.OwnFolderError, match='earlier plot run'):          # never overwrite PNGs / tables of a plot run
        H.plots(str(tab), case, str(root), '1904999', '2026-10-26', '2001', spec, echo=q)
    for i, (stamp, extra, adopt, msg) in enumerate((('1904111', None, None, 'stamped by job'), (None, 'foreign.csv', '1904083', 'not files'),
                                                    (None, None, None, 'no written_by_job'))):
        r2 = tmp_path / f'R{i}'; s2 = _side(r2, case); os.makedirs(H._xp(s2))
        open(H._xp(os.path.join(s2, 'equal_error_per_rung.csv')), 'w').write('x\n')
        if stamp: open(H._xp(os.path.join(s2, H.STAMP)), 'w').write(stamp + '\n')
        if extra: open(H._xp(os.path.join(s2, extra)), 'w').write('x\n')
        with pytest.raises(H.OwnFolderError, match=msg):
            H.plots(str(tab), case, str(r2), '1904555', '2026-10-26', '2001', spec, echo=q, adopt_job=adopt)
    r3 = tmp_path / 'R_adopt'; s3 = _side(r3, case); os.makedirs(H._xp(s3))           # the plots-only rerun of job 1904083's run
    for n in ('equal_error_per_rung.csv', 'q_per_rung_and_time_thirds.csv', 'cost_breakdown_by_convention.csv'):
        open(H._xp(os.path.join(s3, n)), 'w').write(n + '\n')
    from HighOrderIntegration.benchmark import arm_tree as AT
    os.makedirs(H._xp(AT.arm_dir(str(r3), 'png', H.campaign_path(case), 'base', 'run_2026-10-26_2001_rules_g6_20261023')))   # empty: allowed
    assert H.plots(str(tab), case, str(r3), '1905000', '2026-10-26', '2001', spec, echo=q, adopt_job='1904083') in (0, None)
    assert _npng(r3, case, 'base') > 0 and open(H._xp(os.path.join(s3, 'equal_error_per_rung.csv'))).read() == 'equal_error_per_rung.csv\n'
