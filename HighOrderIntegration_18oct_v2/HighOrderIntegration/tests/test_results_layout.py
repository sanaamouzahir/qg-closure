"""R7 (Sanaa 19 Oct): results/<stage>/<ext>/<sub...>, one helper (paths.results_dir) builds every result path.
Static check: no module except paths.py touches paths.RESULTS or hard-codes an old result folder name; the history /
D.5 writers go through the helper. Runtime check: a tiny ladder + limits + compare table + figures + training plots,
written with RESULTS moved to a temp dir, leave every file at <stage>/<ext>/... with a matching extension."""
import os, ast, json, tempfile, numpy as np, pytest
from HighOrderIntegration import paths

PKG = os.path.join(paths.PKG_ROOT, 'HighOrderIntegration')
OLD = {'rows', 'figures', 'limits', 'tables', 'ref_cache', 'results'}

def _modules():
    for root, dirs, files in os.walk(PKG):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for f in files:
            if f.endswith('.py'): yield os.path.join(root, f)

def test_no_module_builds_result_paths_by_hand():
    bad = []
    for f in _modules():
        rel = os.path.relpath(f, PKG)
        if rel == 'paths.py': continue
        tree = ast.parse(open(f, encoding='utf-8').read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == 'RESULTS': bad.append(f'{rel}:{node.lineno} uses paths.RESULTS')
            if isinstance(node, ast.Name) and node.id == 'RESULTS': bad.append(f'{rel}:{node.lineno} uses RESULTS')
            if isinstance(node, ast.Call) and getattr(node.func, 'attr', None) == 'join':          # os.path.join(..., 'rows', ...)
                for a in node.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value in OLD:
                        bad.append(f'{rel}:{node.lineno} joins the literal folder {a.value!r}')
    assert not bad, 'result paths built outside paths.results_dir:\n  ' + '\n  '.join(bad)

def test_history_and_d5_writers_use_the_helper():
    tr = os.path.join(PKG, 'ml', 'training')
    for f in ('train_estimator_jax.py', 'train_predictor_jax.py', 'train_predictor.py'):
        lines = [ln for ln in open(os.path.join(tr, f), encoding='utf-8') if "'history.json'" in ln and ('write' in ln or 'dump' in ln)]
        assert lines and all('results_file(' in ln or 'results_dir(' in ln for ln in lines), (f, lines)
    src = open(os.path.join(tr, 'acceptance_jax.py'), encoding='utf-8').read()
    assert "paths.results_file('training', name, 'D5')" in src and "_p(f'D5_fixed_epoch_" not in src

def test_results_dir_contract():
    with tempfile.TemporaryDirectory() as d:
        assert paths.results_dir('testing', '.PNG', 'T0campaign', root=d) == os.path.join(d, 'testing', 'png', 'T0campaign')
        f = paths.results_file('training', 'history.json', 'net', root=d); assert f == os.path.join(d, 'training', 'json', 'net', 'history.json') and os.path.isdir(os.path.dirname(f))
        assert paths.rows_dir('g', root=d) == os.path.join(d, 'testing', 'csv', 'rows', 'g')
        for bad in (('figures', 'png'), ('testing', 'p/ng'), ('testing', 'png', '..'), ('testing', 'png', 'a/../b')):
            with pytest.raises(ValueError): paths.results_dir(*bad, root=d)
        with pytest.raises(ValueError): paths.results_file('testing', 'noext', root=d)
    assert paths.stage_of_split('val') == 'validation' and paths.stage_of_split('legacy_val_clean,legacy_burgers_val') == 'validation'
    assert paths.stage_of_split('T1') == 'testing' and paths.stage_of_split('train') == 'training'
    with pytest.raises(ValueError): paths.stage_of_split('val,T1')

def test_every_writer_lands_in_stage_ext_folders():
    from HighOrderIntegration.equations import Heater1D
    from HighOrderIntegration.benchmark.protocols import run_one, save_row, save_limit, stability_limit
    from HighOrderIntegration.benchmark import figures as F, compare
    from HighOrderIntegration.ml.validation import plots
    saved = paths.RESULTS; paths.RESULTS = tempfile.mkdtemp()
    try:
        for M in (32, 64):
            p = Heater1D(M=M)
            for name, Ns in (('SANAA5-ML', (4, 8)), ('ARK3', (16, 32))):
                rows = [run_one(p, name, N) for N in Ns]
                for r in rows: save_row(r, 'tiny')
                save_limit(stability_limit(p, name, rows), p, name, 'tiny')
        F.fig_M('tiny', 'cost'); F.fig_E('tiny', 'cost'); F.fig_D('tiny')
        compare.table('tiny', 'SANAA5-ML', 'ARK3', out=paths.results_file('testing', 'tiny.md', 'tables'))
        m = os.path.join(paths.RESULTS, '..', os.path.basename(paths.RESULTS) + '_model', 'net'); os.makedirs(m)
        json.dump(dict(train_val_mse=[[1.0, 1.2], [0.5, 0.6]]), open(os.path.join(m, 'history.json'), 'w'))
        plots.curves([m])
        found = []
        for root, _, files in os.walk(paths.RESULTS):
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), paths.RESULTS).replace('\\', '/').split('/')
                found.append(rel)
                assert len(rel) >= 3 and rel[0] in paths.STAGES, rel
                assert f.lower().endswith('.' + rel[1]), f'{rel}: a .{f.rsplit(".", 1)[-1]} file in the {rel[1]}/ folder'
        exts = {r[1] for r in found}
        assert {'csv', 'json', 'png', 'pdf', 'md', 'txt'} <= exts, exts
    finally: paths.RESULTS = saved

def test_migration_dry_run_then_apply():
    import importlib.util
    spec = importlib.util.spec_from_file_location('mig', os.path.join(paths.PKG_ROOT, 'scripts', 'migrate_results_r7.py'))
    mig = importlib.util.module_from_spec(spec); spec.loader.exec_module(mig)
    with tempfile.TemporaryDirectory() as d:
        R, Mo = os.path.join(d, 'results'), os.path.join(d, 'models')
        old = {('rows', 'T0', 'a__ARK3.csv'): 'x', ('limits', 'T0', 'a.json'): '{}', ('tables', 'T0.md'): '#', ('ref_cache', 'r.pkl'): 'p',
               ('figures', 'T0', 'F-E_a.png'): 'i', ('figures', 'T0', 'F-E_a.csv'): 'c', ('figures', 'training', 'net', 'curves.txt'): 't',
               ('odd', 'z.dat'): 'u'}
        for parts, txt in old.items():
            f = os.path.join(R, *parts); os.makedirs(os.path.dirname(f), exist_ok=True); open(f, 'w').write(txt)
        os.makedirs(os.path.join(Mo, 'net')); open(os.path.join(Mo, 'net', 'history.json'), 'w').write('{}')
        for f in ('D5_seedspread.json', 'D5_fixed_epoch_est.csv', 'D5_ACCEPTED.json'): open(os.path.join(Mo, f), 'w').write('1')
        os.makedirs(os.path.join(R, 'testing', 'csv', 'rows', 'T0')); open(os.path.join(R, 'testing', 'csv', 'rows', 'T0', 'a__ARK3.csv'), 'w').write('x')  # identical dup
        r = mig.migrate(R, Mo, apply=False, log=lambda *a: None)
        assert len(r['moves']) == 10 and len(r['unmapped']) == 1 and os.path.exists(os.path.join(R, 'rows', 'T0', 'a__ARK3.csv'))     # dry run: nothing moved
        r = mig.migrate(R, Mo, apply=True, log=lambda *a: None)
        assert r['moved'] == 9 and r['duplicates'] == 1 and r['conflicts'] == 0
        for exp in (('testing', 'json', 'limits', 'T0', 'a.json'), ('testing', 'md', 'tables', 'T0.md'), ('testing', 'pkl', 'ref_cache', 'r.pkl'),
                    ('testing', 'png', 'T0', 'F-E_a.png'), ('testing', 'csv', 'T0', 'F-E_a.csv'), ('training', 'txt', 'net', 'curves.txt'),
                    ('training', 'json', 'net', 'history.json'), ('training', 'json', 'D5', 'D5_seedspread.json'), ('training', 'csv', 'D5', 'D5_fixed_epoch_est.csv')):
            assert os.path.exists(os.path.join(R, *exp)), exp
        assert os.path.exists(os.path.join(Mo, 'D5_ACCEPTED.json')) and not os.path.exists(os.path.join(R, 'rows'))     # marker stays; old dirs pruned
        assert os.path.exists(os.path.join(R, 'odd', 'z.dat'))
