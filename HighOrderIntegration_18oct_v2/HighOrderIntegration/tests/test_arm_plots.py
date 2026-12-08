"""benchmark/arm_tree.py + arm_plots.py (OUTPUT_TREE_SPEC v2, 23 Oct): the type-first per-arm tree. Real rows: a slice of the
recost job 1903713 tables (2 settings each of T1hiM M512 and T5 M256, the 5 arms of the final table present in job 1903709 + the
comparators) in tests/arm_plots_fixture_recost_1903713. Laptop only, no simulation."""
import csv, json, os, re, shutil, subprocess
import pytest
from HighOrderIntegration.benchmark import arm_tree as AT
from HighOrderIntegration.benchmark import arm_plots as AP
from HighOrderIntegration.ml.training import splits

DATA = os.path.join(os.path.dirname(__file__), 'arm_plots_fixture_recost_1903713')
C = AT.campaign_path()          # <model>/full_T_test_groups_1_and_5
RUNF = 'run_2026-10-23_1200_rules_legacy_1903709'
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL = ['base_picard_no_net', 'offline_net_old_stop', 'inloop_net_old_stop', 'offline_net_Dk_stop', 'inloop_net_Dk_stop',
         'inloop_net_trust_weighted_ck_charge', 'inloop_net_change_in_correction_charge', 'inloop_net_eps_weighted_phi_bound',
         'inloop_net_Dk_stop_gate_q0p2']
VS_COMP = [k for k in AT.KIND_FOLDERS if k.endswith('_vs_comparators')]


def _tables(tmp_path, edit=None):
    d = tmp_path / 'tables'; shutil.copytree(DATA, d)
    if edit: edit(str(d))
    return str(d)


def _run(tables, root, arms=('base', 'N2loop_Drate'), **kw):
    canv = []
    def hook(fig, path):
        fig.canvas.draw()          # tick labels are only formatted on a draw
        ticks = [[t.get_text() for t in ax.get_yticklabels() if t.get_text() and ax.get_ylim()[0] <= t.get_position()[1] <= ax.get_ylim()[1]]
                 for ax in fig.axes]
        xt = [[t.get_text() for t in ax.get_xticklabels()] for ax in fig.axes]
        leg = [t.get_text() for lg in fig.legends for t in lg.get_texts()]
        canv.append((path, AP.canvas_labels(fig), dict(title=fig._suptitle.get_text() if fig._suptitle else '', yticks=ticks, xticks=xt, legend=leg)))
    AP._SAVE_HOOKS.append(hook)
    try:
        rc, res = AP.run(tables, str(root), 'test1', '2026-10-23', arms=list(arms) if arms else None, scheme_rules='legacy_1903709',
                         echo=lambda s: None, run_time='1200', **kw)
    finally:
        AP._SAVE_HOOKS.remove(hook)
    return rc, res, canv


def _files(root, suffix=''):
    """every file under root (Windows: through the extended-length prefix, the pytest tmp paths pass 260 characters)"""
    r = os.path.abspath(str(root)); pre = '\\\\?\\' if os.name == 'nt' else ''
    out = []
    for dp, _, fs in os.walk(pre + r):
        out += [os.path.join(dp, x)[len(pre):] for x in fs if x.endswith(suffix)]
    return sorted(out)


def _read(path):
    with open(AP.lp(str(path)), encoding='utf-8') as fh: return fh.read()


def _rw(path, fn):
    with open(path, newline='') as fh: R = list(csv.DictReader(fh))
    R = fn(R)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(R[0].keys())); w.writeheader(); w.writerows(R)


# ------------------------------------------------------------------------------------------------ the table / names
def test_table_is_the_final_nine():
    AT.check_table()
    assert [a['folder'] for k, a in AT.ARMS.items() if k not in AT.RETRAINED_JOB_KEYS[2:]] == FINAL     # the g6 nine, in order
    assert [AT.ARMS[k]['folder'] for k in AT.RETRAINED_JOB_KEYS[2:]] == ['offline_sampled_design_A_net_Dk_stop_gate_q0p2', 'offline_sampled_design_A_net_Dk_stop',
                                                                  'offline_sampled_design_B_net_Dk_stop_gate_q0p2', 'offline_sampled_design_B_net_Dk_stop']   # 25 Oct
    assert 'N2loop_eps_phi' in {k for k in AT.ARMS if AT.is_placeholder(k)}
    assert AT.job_keys() == [k for k in AT.ARMS if k != 'N2loop_eps_phi' and k not in AT.RETRAINED_JOB_KEYS[2:]]   # Sanaa 23 Oct: not in these zips; 25 Oct retrained-net arms: their own campaign


def test_campaign_levels():
    assert AT.campaign_path() == os.path.join('Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only', 'full_T_test_groups_1_and_5')
    g = AT.campaign_path(AT.GENERALISATION_CAMPAIGN, 'lowmach')
    assert g == os.path.join(AT.MODEL, 'NN2_generalisation_high_q_test_cases', 'lowmach')
    p = AT.kind_dir('R', g, 'N2loop_Drate', 'cost_vs_error_vs_base', 'run_2026-10-23_1200_rules_x')
    assert p.endswith(os.path.join('png', AT.MODEL, AT.GENERALISATION_CAMPAIGN, 'lowmach', 'inloop_net_Dk_stop', 'run_2026-10-23_1200_rules_x', 'cost_vs_error_vs_base'))
    assert AT.log_dir('R', g, '7').endswith(os.path.join('log', AT.MODEL, AT.GENERALISATION_CAMPAIGN, 'lowmach', 'job_7'))
    with pytest.raises(AT.TreeError): AT.campaign_path('bad name')


def test_check_table_refuses_duplicate_and_reserved_folders():
    t = dict(AT.ARMS); t['x'] = dict(t['N2'])
    with pytest.raises(AT.TreeError): AT.check_table(t)
    t = dict(AT.ARMS); t['x'] = dict(t['N2'], folder=AT.ALL_ARMS)
    with pytest.raises(AT.TreeError): AT.check_table(t)


def test_group_words_match_the_split_definitions():
    # the words are claims about splits.test_settings: T1 = the training families at M <= 256, T5 = F5 only, hiM = 512/1024/2048
    T = splits.test_settings()
    assert {kw['M'] for _, kw, _ in T['T1']} == {128, 256} and {kw['M'] for _, kw, _ in T['T1hiM']} == {512, 1024, 2048}
    assert {f for f, _, _ in T['T5']} == {'F5'} and {f for f, _, _ in T['T5hiM']} == {'F5'} and 'F5' not in {f for f, _, _ in T['T1']}
    assert AT.group_words('T1', 256) == 'test_group_1_M256'
    assert AT.group_words('T1hiM', 1024) == 'test_group_1_high_resolution_M1024'
    assert AT.group_words('T5hiM', 512) == 'test_group_5_high_resolution_M512'
    assert AT.group_words('T5') == 'test_group_5_all_resolutions'
    with pytest.raises(AT.TreeError): AT.group_words('T3', 128)


def test_specs_and_check_cli(capsys):
    rc = AT.main(['--specs']); out = capsys.readouterr()
    ph = [k for k in AT.job_keys() if AT.is_placeholder(k)]
    assert rc == (3 if ph else 0) and (('NOT READY' in out.err) == bool(ph))     # a placeholder among the JOB arms = NOT READY
    assert set(AT.arm_keys(out.out.strip().splitlines()[-1])) == {k for k in AT.job_keys() if not AT.is_placeholder(k)}
    assert 'N2loop_eps_phi' not in out.out + out.err                              # kept in the table, not in the job lists
    assert AT.main(['--check', 'N2drop=rHEM3-base']) == 2
    assert AT.main(['--check', 'N2loop_eps_phi=x']) == 2
    assert AT.main(['--check', 'base=rHEM3-base;N2loop_Drate=x']) == 0


def test_pps_definition_is_evaluates():
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    assert AP.PPS_DEF == E.PPS_DEF


# ------------------------------------------------------------------------------------------------ dry run
def test_dry_run_prints_every_folder_and_writes_nothing(tmp_path):
    lines = []
    rc, _ = AP.run(DATA, str(tmp_path / 'R'), 'test1', '2026-10-23', scheme_rules='legacy_1903709', dry_run=True, echo=lines.append, run_time='1200')
    assert rc == 0 and not (tmp_path / 'R').exists()
    txt = '\n'.join(lines)
    keys = [k for k in AT.ARMS if k in ('base', 'N2', 'N2loop', 'N2_Drate', 'N2loop_Drate')]
    for d in [p for t, ps in AT.plan(str(tmp_path / 'R'), C, keys, 'test1', RUNF).items() for p in ps]:
        assert d in txt, d
    assert os.path.join('log', C, 'job_test1') in txt


# ------------------------------------------------------------------------------------------------ the tree + canvases
def test_tree_canvases_readme_manifest(tmp_path):
    root = tmp_path / 'R'
    rc, res, canv = _run(DATA, root)
    assert rc == 0, res
    pngs = _files(root, '.png')
    assert pngs and set(p for p, *_ in canv) == set(pngs), (set(p for p, *_ in canv) ^ set(pngs))   # every PNG on disk went through the hook
    pat = re.compile(re.escape(str(root)) + r'[\\/]png[\\/]' + re.escape(C) + r'[\\/](?P<arm>[a-z0-9A-Z_]+)[\\/]' + RUNF +
                     r'[\\/](?P<kind>[a-zA-Z_]+)[\\/](?P<group>test_group_[15][a-z_]*(M\d+|all_resolutions))[\\/][^\\/]+\.png$')
    by_folder = {AT.ARMS[k]['folder']: k for k in AT.ARMS}
    kinds_seen = {}
    for path, labs, info in canv:
        m = pat.match(path); assert m, path
        key = by_folder[m['arm']]; kind = m['kind']; kinds_seen.setdefault(key, set()).add(kind)
        assert kind in AT.kinds_for(key), (key, kind)
        assert info['title'].splitlines()[0] == AT.ARMS[key]['title'], (path, info['title'])     # the arm opens every title
        assert not any(re.search(r'C_[a-z]|mathrm\{(einv|est|pred|pass|main|start|newton)\}', t) for t in info['legend']), info['legend']
        if kind == 'largest_stable_step_vs_comparators':
            assert all(len(x) >= 3 and all(x) for x in info['xticks']), info['xticks']                # method names under the dots
        if kind in ('cost_vs_M_at_equal_error_vs_comparators', 'largest_stable_step_vs_comparators'):
            assert all(len(t) >= 3 for t in info['yticks']), (path, info['yticks'])                  # >= 3 labelled y values per panel
        ml = labs - set(AP.COMPARATORS)
        if kind.endswith('_vs_comparators'):
            assert key in ml and ml <= {key, 'base'}, (path, labs)       # this arm (+ base) + comparators, no other ML arm
            if kind != 'cost_vs_M_at_equal_error_vs_comparators': assert labs & set(AP.COMPARATORS), path
        elif kind == 'net_calls_per_step': assert labs == {key}, (path, labs)
        else: assert labs == {key, 'base'}, (path, labs)
    assert kinds_seen['base'] == set(VS_COMP)                               # base folder: comparator plots only
    assert kinds_seen['N2loop_Drate'] == set(AT.KIND_FOLDERS)
    for key in ('base', 'N2loop_Drate'):
        fd = AT.ARMS[key]['folder']
        rd = root / 'png' / C / fd / 'README.txt'
        assert os.path.isfile(AP.lp(str(rd))) and AT.ARMS[key]['formula'] in _read(rd)
        assert not _files(root / 'png' / C / fd, 'captions.md')
        man = json.loads(_read(root / 'json' / C / fd / RUNF / 'outputs_test1.json'))
        assert man['png_total'] == sum(1 for p in pngs if os.sep + fd + os.sep in p)
        on_disk = {p for t in ('png', 'csv', 'json') for p in _files(root / t / C / fd)}
        assert set(man['files']) == on_disk
        assert os.path.isfile(AP.lp(str(root / 'json' / C / fd / RUNF / 'run_identity.json')))
        assert os.path.isfile(AP.lp(str(root / 'json' / C / fd / RUNF / 'skipped_comparators.json')))
        csvs = sorted(os.path.basename(p) for p in _files(root / 'csv' / C / fd / RUNF, '.csv'))
        assert 'runs_test_group_1_high_resolution_M512.csv' in csvs and 'error_and_cost_per_run_test_group_5_M256.csv' in csvs
    assert os.path.isfile(AP.lp(str(root / 'csv' / C / AT.ALL_ARMS / RUNF / 'runs_test_group_5_M256.csv')))
    log = _read(root / 'log' / C / 'job_test1' / 'arm_plots.log')
    assert 'OUTPUTS:' in log and str(root / 'png' / C / 'inloop_net_Dk_stop' / RUNF) in log
    assert all('cost_v1' not in p and 'compare_' not in p and 'fig_' not in p for p in pngs)


def test_default_arms_are_the_table_arms_in_the_rows(tmp_path):
    lines = []
    rc, _ = AP.run(DATA, str(tmp_path / 'R'), 'test1', '2026-10-23', scheme_rules='legacy_1903709', dry_run=True, echo=lines.append, run_time='1200')
    txt = '\n'.join(lines)
    for k in ('base', 'N2', 'N2loop', 'N2_Drate', 'N2loop_Drate'): assert f'-> {AT.ARMS[k]["folder"]}' in txt
    assert 'inloop_net_Dk_stop_gate_q0p2' not in txt.split('output tree:')[0]   # not in these rows


def test_missing_comparator_is_skipped_and_listed(tmp_path):
    def drop(d):
        _rw(os.path.join(d, 'compare_T1hiM_M512_cells.csv'), lambda R: [r for r in R if r['method'] != 'ARK3'])
    root = tmp_path / 'R'
    rc, res, canv = _run(_tables(tmp_path, drop), root)
    assert rc == 0
    sk = json.loads(_read(root / 'json' / C / 'inloop_net_Dk_stop' / RUNF / 'skipped_comparators.json'))
    hit = [x for x in sk['skipped'] if x['comparator'] == 'ARK3' and x['group'] == 'T1hiM']
    assert hit and {x['kind'] for x in hit} == {'cost_vs_error_vs_comparators', 'order_of_accuracy_vs_comparators'}
    assert {x['reason'] for x in hit} == {'no row for this setting'}
    # M = 256: the comparators' cost is on the old definition only -> listed with that reason, never drawn against C_meas
    # M = 256: the comparators' cost is on the old definition only -> plotted as stored (not skipped)
    assert not [x for x in sk['skipped'] if x['group'] == 'T5' and x['kind'] == 'cost_vs_error_vs_comparators']
    t5c = [labs for p, labs, _ in canv if 'test_group_5_M256' in p and 'cost_vs_error_vs_comparators' in p]
    assert t5c and all(labs & set(AP.COMPARATORS) for labs in t5c)
    t5 = [labs for p, labs, _ in canv if 'test_group_1_high_resolution_M512' in p and 'cost_vs_error_vs_comparators' in p]
    assert t5 and all('ARK3' not in labs and 'ARK3-NI' in labs for labs in t5)


def test_equal_error_ratio_reproduces_the_table():
    # L003: the old-definition fallback goes through the SAME code path as evaluate.compare; on ledger-definition comparators
    # (T1hiM M512) it must give the table's own ratio
    D = AP.load(DATA); e = D['stems'][('T1hiM', 512)]; n = 0
    for r in e['equal_error']:
        v = AP.f(r['Cmeas_ratio_arm_over_comp'])
        if not v > 0: continue
        w = AP.equal_error_ratio(e['cells'], r['family'], r['setting'], r['arm'], r['comparator'], col='Cmeas')
        assert w == pytest.approx(v, rel=1e-12), r; n += 1
    assert n > 20
    t5 = D['stems'][('T5', 256)]
    assert all(not AP.f(r['Cmeas_ratio_arm_over_comp']) > 0 for r in t5['equal_error'])        # the table: NaN at M = 256
    assert any(AP.equal_error_ratio(t5['cells'], r['family'], r['setting'], r['arm'], r['comparator']) > 0 for r in t5['equal_error'])


def test_breakdown_legend_in_words_and_zero_components_dropped(tmp_path):
    rc, res, canv = _run(DATA, tmp_path / 'R', arms=('N2loop_Drate',), kinds=['cost_breakdown'])
    assert rc == 0 and canv
    words = set(AT.COST_COMPONENT_WORDS.values())
    for path, labs, info in canv:
        comp = [t for t in info['legend'] if t not in (AP.shown('base'), AP.shown('N2loop_Drate'))]
        assert comp and set(comp) <= words, comp
        assert AT.COST_COMPONENT_WORDS['gmres'] not in comp          # zero on every bar of these runs (no Krylov): dropped
    with pytest.raises(AP.InputError): AP.component_words('C_unknown_part')


def test_run_folder_never_overwritten(tmp_path):
    root = tmp_path / 'R'
    rc, _, _ = _run(DATA, root, arms=('N2loop_Drate',), kinds=['net_calls_per_step'])
    assert rc == 0
    with pytest.raises(AP.InputError, match='never overwritten'):
        _run(DATA, root, arms=('N2loop_Drate',), kinds=['net_calls_per_step'])
    assert AT.run_folder('2026-10-23', 'g6_20261023', '0905') == 'run_2026-10-23_0905_rules_g6_20261023'
    with pytest.raises(AT.TreeError): AT.run_folder('2026-10-23', 'g6', '2560')


def test_kind_with_data_but_no_png_fails(tmp_path, monkeypatch):
    # the expected kinds come from the tables BEFORE drawing: a plotter that silently writes nothing is caught (exit 3)
    monkeypatch.setattr(AP, 'row_kind', lambda *a, **k: ([], False))
    rc, res, _ = _run(DATA, tmp_path / 'R', arms=('N2loop_Drate',), kinds=['passes_per_step_vs_base', 'cost_vs_error_vs_base'])
    assert rc == 3 and 'passes_per_step_vs_base' in res[0]['expected'] and res[0]['png'].get('passes_per_step_vs_base', 0) == 0


# ------------------------------------------------------------------------------------------------ never a silent success
def test_zero_png_for_an_arm_with_rows_fails(tmp_path):
    def unstable(d):
        for fn in os.listdir(d):
            col = 'arm' if fn.startswith('rows_') else 'method'
            if fn.endswith(('_cells.csv', '.csv')) and (fn.startswith('rows_') or fn.endswith('_cells.csv')):
                _rw(os.path.join(d, fn), lambda R: [dict(r, stable='False') if r.get(col) == 'N2' else r for r in R])
            elif fn.endswith(('_stability_limits.csv', '_equal_error.csv')):
                c2 = 'arm' if fn.endswith('_equal_error.csv') else 'method'
                _rw(os.path.join(d, fn), lambda R: [r for r in R if r.get(c2) != 'N2'])
    rc, res, _ = _run(_tables(tmp_path, unstable), tmp_path / 'R', arms=('N2',))
    assert rc == 3 and sum(res[0]['png'].values()) == 0 and res[0]['has_rows']
    assert AP.main(['--tables', str(tmp_path / 'tables'), '--root', str(tmp_path / 'R2'),
                    '--job-id', 't', '--run-date', '2026-10-23', '--run-time', '1200', '--scheme-rules', 'legacy_1903709', '--arms', 'N2',
                    '--kinds', 'cost_vs_error_vs_base']) == 3


def test_cost_breakdown_sum_check_refuses(tmp_path):
    def bad(d):
        _rw(os.path.join(d, 'rows_T5_M256.csv'), lambda R: [dict(r, C_main=str(float(r['C_main']) * 2)) if r['arm'] == 'N2loop_Drate' else r for r in R])
    rc, res, _ = _run(_tables(tmp_path, bad), tmp_path / 'R', arms=('N2loop_Drate',), kinds=['cost_breakdown'])
    assert rc == 3 and res[0]['bad']


def test_inputs_refused(tmp_path):
    assert AP.main(['--tables', DATA, '--root', str(tmp_path), '--job-id', 't', '--run-date', '2026-10-23', '--run-time', '1200',
                    '--scheme-rules', 'legacy_1903709', '--arms', 'N2drop']) == 2           # not in the table
    assert AP.main(['--tables', str(tmp_path / 'none'), '--root', str(tmp_path), '--job-id', 't', '--run-date', '2026-10-23', '--run-time', '1200',
                    '--scheme-rules', 'x']) == 2
    assert AP.main(['--tables', DATA, '--root', str(tmp_path), '--job-id', 't', '--run-date', '2026-10-23']) == 2   # no rules tag
    assert AP.main(['--tables', DATA, '--root', str(tmp_path), '--job-id', 't', '--run-date', '23 Oct', '--scheme-rules', 'x']) == 2


# ------------------------------------------------------------------------------------------------ the job scripts
@pytest.mark.skipif(shutil.which('bash') is None, reason='no bash')
@pytest.mark.parametrize('script', ['submit_nn2_fullT_v2.sh', 'submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_fullT.sh'])
def test_scripts_parse_and_use_the_tree(script):
    p = os.path.join(HERE, 'scripts', script)
    assert subprocess.run([shutil.which('bash'), '-n', p]).returncode == 0      # the PATH bash (Git bash on Windows, not WSL)
    s = open(p, encoding='utf-8', newline='').read()
    assert '\r' not in s
    if script == 'submit_nn2_fullT_v2.sh':
        assert 'benchmark.arm_tree' in s and 'benchmark.arm_plots' in s and 'main_plots_v3' not in s
        assert 'all_arms_side_by_side' in s and 'OUTPUTS:' in s
    else:
        assert '--work-dir' in s and '--log-dir' in s and '--per-arm-plots' in s and 'FT_WORK_DIR_HEX' in s
