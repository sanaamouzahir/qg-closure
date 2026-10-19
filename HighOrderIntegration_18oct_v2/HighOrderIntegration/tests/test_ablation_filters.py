"""ablation filters of the JAX trainers (spec D.4 item 3, trainer 19 Oct): --exclude-M drops runs of that grid size from
train AND val, BEFORE the balanced subsample (the K records all come from the kept M); --families and --exclude-M parse in
both CLIs. iter_records is replaced by a synthetic stream (no data on disk needed)."""
import numpy as np
from HighOrderIntegration.ml.training import datasets, train_estimator_jax as tej, train_predictor_jax as tpj

def _fake(split, families=None, per_setting=None, keys=None, clean_records=True, select=None, stats=None, role='train'):
    for M in (128, 512, 1024):
        for N in (16, 32):
            folder = f'/fake/{split}/F1/M{M}_Nt{N}'
            for i in range(10):
                if select is not None and i not in select.get(folder, ()): continue
                yield dict(kind='F1', M=M, N=N, label=f'M{M}_Nt{N}', split=split, _folder=folder, _idx=i)

def _with_fake(fn):
    old = datasets.iter_records; datasets.iter_records = _fake
    try: return fn()
    finally: datasets.iter_records = old

def test_exclude_M_all_records():
    def run():
        it, info, bal = datasets.load_for_training('train', exclude_M=[1024]); recs = list(it)
        assert len(recs) == 40 and {r['M'] for r in recs} == {128, 512} and info['exclude_M'] == [1024] and bal is None
        it, info, _ = datasets.load_for_training('train'); assert len(list(it)) == 60 and info['exclude_M'] == []
    _with_fake(run)

def test_exclude_M_before_subsample():
    def run():
        it, info, bal = datasets.load_for_training('train', max_records=20, seed=0, exclude_M=[1024]); recs = list(it)
        assert len(recs) == 20 and all(r['M'] != 1024 for r in recs)          # K comes from the kept M only
        assert info['n_available'] == 40 and info['n_excluded_M'] == 20 and info['exclude_M'] == [1024]
        it, info, _ = datasets.load_for_training('train', max_records=20, seed=0, exclude_M=['512', 1024])
        assert {r['M'] for r in it} == {128} and info['n_excluded_M'] == 40
    _with_fake(run)

def test_cli_filters_both_trainers():
    a = ['estimator3_x', '--families', 'F1,F3', '--exclude-M', '1024', '--max-records', '3e4']
    e = tej._cli(a); p = tpj._cli(a + ['--size', 'tiny2'])
    for d in (e, p): assert d['families'] == ['F1', 'F3'] and d['exclude_M'] == [1024] and d['max_records'] == 30000
    assert p['size'] == 'tiny2' and tpj._cli(['p'])['exclude_M'] is None and tej.parse_M('512,1024') == [512, 1024]
    assert tej._cli(['e'])['exclude_M'] is None and tej._cli(['e'])['families'] is None
