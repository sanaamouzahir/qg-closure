"""B8 (Sanaa rulings, 21 Oct) on the v3 fullT evaluation: adaptive off by default (evaluate CLI + submit script), references read
from the refcache only (never built: missing -> err empty, status no_ref, cost columns kept), stability-attribution columns per
row and one attribution table per (family, setting, M). Tiny synthetic runs only (F3, M = 32). Run from T: python -m pytest tests/test_fullT_rulings.py -q"""
import csv, glob, os, sys
import numpy as np
import pytest
from HighOrderIntegration.benchmark import refcache as RC
from HighOrderIntegration.equations.base import Equation
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E

ST = ('F3', dict(M=32, case='smooth', mean=1.4, amp=0.45, kappa0=0.15, n_exp=0))
ATTR = ('passes_per_step', 'q_map', 'q_iter', 'q_attempts', 'nnewton_start') + tuple(f'fb_{k}' for k in E.FALLBACK_FIELDS)


def _boom(*a, **k):
    raise AssertionError('a reference builder was called (fullT must never build Radau references)')


@pytest.fixture
def nobuild(monkeypatch, tmp_path):
    monkeypatch.setattr(E, 'REF_BUILD', False); monkeypatch.setattr(E, 'PRICES_REQUIRED', False)
    monkeypatch.setenv('HOI_REF_NOBUILD', '1'); monkeypatch.setenv('HOI_REF_DIR', str(tmp_path / 'refs'))
    monkeypatch.setenv('HOI_LEDGER_DIR', str(tmp_path / 'ledger'))
    for mod, name in ((Equation, 'reference'), (RC, 'compute'), (RC, 'radau'), (RC, 'build')):
        monkeypatch.setattr(mod, name, _boom)
    return monkeypatch


def test_adaptive_off_by_default_cli(tmp_path):
    with pytest.raises(SystemExit, match='with-adaptive'):
        E.main(['adaptive', str(tmp_path / 'csv' / 'rows_tol.csv'), '--M', '512'])


def test_no_ref_marked_without_building(nobuild):
    eq = splits.make_equation(*ST)
    row = E.timed_run(eq, 'rHEM3-base', {}, 'ladder', 8, arm='base')
    assert row['ref_status'] == 'no_ref' and row['status'] == 'no_ref' and row['err'] is None
    assert row['stable'] is True and row['nsteps'] > 0 and 'Cmeas' in row and np.isfinite(row['wall'])
    for k in ATTR: assert k in row, k
    assert np.isfinite(row['passes_per_step']) and row['passes_per_step'] >= 1.0
    assert row['q_attempts'] > 0 and np.isfinite(row['q_map']) and np.isfinite(row['q_iter'])
    assert abs(row['q_map'] - row['q_iter']) < 1e-12        # base: the corrected iteration IS the Picard map
    assert row['same_as_instrumented'] is True                # the record-only trace changes nothing


def test_cached_reference_used(monkeypatch, tmp_path):
    ref = splits.make_equation(*ST).reference()               # the true Radau of the tiny setting, computed BEFORE the builders are blocked
    monkeypatch.setattr(E, 'REF_BUILD', False); monkeypatch.setattr(E, 'PRICES_REQUIRED', False); monkeypatch.setenv('HOI_REF_NOBUILD', '1')
    monkeypatch.setenv('HOI_LEDGER_DIR', str(tmp_path / 'ledger'))
    for mod, name in ((Equation, 'reference'), (RC, 'compute'), (RC, 'radau'), (RC, 'build')):
        monkeypatch.setattr(mod, name, _boom)
    def install(eq):                                           # a refcache hit (as the comparator job's cache would give)
        eq._cache = {RC.KEY(eq): ref}; return dict(path='fake', kind='radau')
    monkeypatch.setattr(RC, 'install', install)
    row = E.timed_run(splits.make_equation(*ST), 'rHEM3-base', {}, 'ladder', 8, arm='base')
    assert row['ref_status'] == 'ok' and row['ref_source'] == 'refcache' and np.isfinite(row['err']) and row['err'] < 1


def test_attribution_table_per_setting(tmp_path):
    rows = []
    for st in ('{"a": 1}', '{"a": 2}'):
        for arm, ok4 in (('base', False), ('NE', True)):
            for Nt in (4, 8):
                stable = ok4 or Nt == 8
                rows.append(dict(family='F3', setting=st, M=512, arm=arm, scheme_name='rHEM3-x', label=f'{st}_{arm}_{Nt}', Nt=Nt, dt=1.0 / Nt,
                                 err=(1e-3 / Nt if stable else np.inf), stable=stable, rejected_regime=False, nsteps=Nt, nnewton=3 * Nt,
                                 passes_per_step=3.0, q_map=0.4, q_iter=(0.4 if arm == 'base' else 0.1), q_attempts=Nt,
                                 Cmeas=10.0 * Nt, Cmeas_def='ledger_v1', wall=0.1 * Nt, status='ok' if stable else 'failed',
                                 **{f'fb_{k}': 0 for k in E.FALLBACK_FIELDS}))
    t = E.summarize(rows, print_=False, csv_prefix=str(tmp_path / 'csv' / 'summary_val_M512'))
    files = sorted(glob.glob(str(tmp_path / 'csv' / 'summary_val_M512_attribution_F3_M512_*.csv')))
    assert len(files) == 2 and len(t['attribution']) == 2                    # one table per (family, setting, M), nothing pooled
    for f in files:
        R = list(csv.DictReader(open(f)))
        for c in E.ATTR_COLS: assert c in R[0], c
        flag = {(r['arm'], r['Nt']): r['nn_converges_base_fails'] for r in R}
        assert flag[('NE', '4')] == 'True' and flag[('NE', '8')] == 'False' and flag[('base', '4')] == 'False'


from test_v3_scripts import tree, run, qsub_lines, BASH   # noqa: E402,F401  (the fake-bundle fixture)


@pytest.mark.skipif(BASH is None, reason='bash not available')
def test_fullT_script_adaptive_off_by_default(tree):
    p = run(tree, 'fullT', '--dry-run')
    assert p.returncode == 0, p.stdout + p.stderr
    assert len(qsub_lines(p.stdout)) == 1
    assert not [ln for ln in p.stdout.splitlines() if '.evaluate adaptive' in ln]
    assert 'WITH_ADAPT=0' in qsub_lines(p.stdout)[0] and 'HOI_REF_INLINE' not in qsub_lines(p.stdout)[0]
    p1 = run(tree, 'fullT', '--dry-run', '--with-adaptive')
    ad = [ln for ln in p1.stdout.splitlines() if '.evaluate adaptive' in ln]
    assert p1.returncode == 0 and ad and all('--with-adaptive' in ln for ln in ad)
    p2 = run(tree, 'fullT', '--dry-run', '--adaptive-groups', 'val')
    assert p2.returncode != 0 and not qsub_lines(p2.stdout)
    s = open(os.path.join(tree['B'], 'scripts', os.path.basename(_script_name()))).read()
    assert 'HOI_REF_INLINE=1' not in s and 'export HOI_REF_INLINE' not in s and 'export HOI_REF_NOBUILD=1' in s


def _script_name():
    return 'submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_fullT.sh'
