"""mseas bundle switches (Sanaa 20 Oct): (a) HOI_REF_DIR moves the reference cache folder (default unchanged);
(b) the cache meta records host / git_hash / built_utc and install() never compares them; (c) datasets qc saves its
tables as CSV in qc_dir (HOI_QC_DIR) and always rewrites the empty-run tsv; (d) HOI_DATA_BACKEND=banded selects the
Banded back-end for train / val records below M = 2048 (default = the frozen Krylov choice) and meta.json records the
back-end actually used."""
import os, json, pickle, tempfile, shutil, contextlib
import pytest
from HighOrderIntegration import paths
from HighOrderIntegration.equations import Heater1D
from HighOrderIntegration.benchmark import refcache
from HighOrderIntegration.integrators.linear.banded import Banded
from HighOrderIntegration.integrators.linear.solvers import KrylovRational
from HighOrderIntegration.ml.training import datasets

@contextlib.contextmanager
def _data_root():
    tmp = tempfile.mkdtemp(prefix='hoi_b_'); old = paths.DATA
    paths.DATA = os.path.join(tmp, 'data')
    try: yield tmp
    finally: paths.DATA = old; shutil.rmtree(tmp, ignore_errors=True)

def test_ref_dir_env(monkeypatch):
    p = Heater1D(M=32)
    monkeypatch.delenv('HOI_REF_DIR', raising=False)
    assert os.path.dirname(refcache.cache_path(p)) == paths.results_dir('testing', 'pkl', 'ref_cache')
    d = tempfile.mkdtemp(); monkeypatch.setenv('HOI_REF_DIR', d)
    assert os.path.dirname(refcache.cache_path(p)) == d

def test_ref_meta_provenance_not_compared(monkeypatch):
    d = tempfile.mkdtemp(); monkeypatch.setenv('HOI_REF_DIR', d); monkeypatch.setenv('HOI_GIT_HASH', 'abc123')
    from HighOrderIntegration.benchmark import instrument; monkeypatch.setattr(instrument, '_GIT', None)
    try:
        path, how = refcache.build(Heater1D(M=32)); assert how.startswith('built') and os.path.dirname(path) == d
        with open(path, 'rb') as fh: dd = pickle.load(fh)
        m = dd['meta']; assert m['git_hash'] == 'abc123' and m['host'] and m['built_utc'].endswith('+00:00')
        assert not {'host', 'git_hash', 'built_utc'} & set(refcache._meta(Heater1D(M=32)))
        dd['meta'].update(host='elsewhere', git_hash='other', built_utc='2000-01-01T00:00:00+00:00')
        with open(path, 'wb') as fh: pickle.dump(dd, fh)
        assert refcache.install(Heater1D(M=32))['host'] == 'elsewhere'         # provenance differs: still accepted
    finally: shutil.rmtree(d, ignore_errors=True)

def test_qc_tables_saved_and_tsv_always_written(monkeypatch):
    with _data_root() as tmp:
        qd = os.path.join(tmp, 'qcout'); monkeypatch.setenv('HOI_QC_DIR', qd)
        tsv = os.path.join(paths.data_root('val'), 'val.qc_empty.tsv'); os.makedirs(os.path.dirname(tsv), exist_ok=True)
        with open(tsv, 'w') as fh: fh.write('stale\n')
        datasets.qc('val')                                                     # nothing on disk: every run missing
        assert open(tsv).read() == 'family\tM\tNt\tlabel\tverdict\treason\n'    # the stale list is gone
        for f in ('val_qc_family_M.csv', 'val_qc_records.csv', 'val_qc_empty_family_M_Nt.csv', 'val_qc_empty_runs.tsv'):
            assert os.path.exists(os.path.join(qd, f)), f
        rows = open(os.path.join(qd, 'val_qc_family_M.csv')).read().splitlines()
        assert rows[0] == 'family,M,done,empty,failed,missing' and len(rows) > 1
        monkeypatch.delenv('HOI_QC_DIR'); assert datasets.qc_dir('val') == os.path.join(tmp, 'qc')   # next to HOI_DATA

def test_data_backend_switch(monkeypatch):
    monkeypatch.delenv('HOI_DATA_BACKEND', raising=False)
    assert datasets.generator_backend('train', 512) is KrylovRational and datasets.generator_backend('train', 2048) is Banded
    monkeypatch.setenv('HOI_DATA_BACKEND', 'banded')
    assert datasets.generator_backend('train', 64) is Banded and datasets.generator_backend('val', 1024) is Banded
    monkeypatch.setenv('HOI_DATA_BACKEND', 'nonsense')
    with pytest.raises(ValueError): datasets.generator_backend('train', 64)

@pytest.mark.parametrize('mode,want', [(None, 'KrylovRational'), ('banded', 'Banded')])
def test_meta_records_actual_backend(monkeypatch, mode, want):
    if mode: monkeypatch.setenv('HOI_DATA_BACKEND', mode)
    else: monkeypatch.delenv('HOI_DATA_BACKEND', raising=False)
    monkeypatch.delenv('HOI_STOP_BOUND', raising=False)
    with _data_root():
        d = datasets.generate_setting('F1', dict(M=32), (8,), 'val', verbose=False)[0]
        m = json.load(open(os.path.join(d, 'meta.json'))); assert m['backend'] == want and m['finished']
