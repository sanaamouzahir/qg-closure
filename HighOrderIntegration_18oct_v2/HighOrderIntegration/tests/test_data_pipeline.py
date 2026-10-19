"""data-pipeline guards (datacoder, S2 18 Oct): the on-disk audit fails on a missing/empty data root and keeps the legacy
root apart; a failed run records its fail message and is rerun only on --retry-failed; qc survives a group with no
records by design; the Slurm chunk plan covers a split exactly once. No real integration: a stub scheme stands in."""
import os, json, shutil, tempfile, contextlib
import numpy as np
from HighOrderIntegration import paths
from HighOrderIntegration.integrators.base import Counters
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.ml.training import datasets, splits
from HighOrderIntegration.ml.validation.leak_audit import audit_on_disk

@contextlib.contextmanager
def _roots():
    """temporary DATA / DATA_LEGACY roots, restored afterwards"""
    tmp = tempfile.mkdtemp(prefix='hoi_t_'); old = (paths.DATA, paths.DATA_LEGACY)
    paths.DATA, paths.DATA_LEGACY = os.path.join(tmp, 'data'), os.path.join(tmp, 'data_legacy')
    try: yield tmp
    finally: paths.DATA, paths.DATA_LEGACY = old; shutil.rmtree(tmp, ignore_errors=True)

def _folder(root, split, fam, lab): os.makedirs(os.path.join(root, split, fam, lab))

def test_on_disk_audit_fails_on_missing_or_empty_data():
    with _roots():
        assert audit_on_disk(verbose=False) != []                     # root does not exist
        os.makedirs(paths.DATA); assert audit_on_disk(verbose=False) != []    # exists, no run folder
        _folder(paths.DATA, 'val', 'F1', 'labA'); assert audit_on_disk(verbose=False) == []

def test_on_disk_audit_legacy_root_apart():
    with _roots():
        _folder(paths.DATA, 'val', 'F1', 'labA'); _folder(paths.DATA_LEGACY, 'legacy_val_clean', 'F1', 'labA')
        assert audit_on_disk(verbose=False) == []                     # same label, separate roots: fine
        _folder(paths.DATA, 'legacy_val_clean', 'F1', 'labA')
        assert audit_on_disk(verbose=False) != []                     # a legacy split inside the main root: fails
        _folder(paths.DATA, 'train', 'F1', 'labA'); assert len(audit_on_disk(verbose=False)) >= 2   # a real cross-split label

def test_legacy_splits_route_to_legacy_root():
    with _roots():
        assert paths.data_dir('legacy_val_clean').startswith(paths.DATA_LEGACY)
        assert paths.data_dir('val', 'F1').startswith(paths.DATA) and not paths.data_dir('val').startswith(paths.DATA_LEGACY)

class _Stub:
    """stand-in scheme: fails while _Stub.fail is set, else returns u0 with one record"""
    fail = True; calls = 0
    def __init__(self, eq, backend=None, record=None, **kw): self.c = Counters(); self.rec = record
    def advance(self, u0, dt, T, start='ramp'):
        _Stub.calls += 1
        if _Stub.fail: raise RuntimeError('corrections do not contract (stub)')
        self.rec.append(dict(h=dt, u1=u0.copy())); return u0

def test_failed_run_records_message_and_retries_only_on_flag():
    REGISTRY['_stub'] = _Stub; _Stub.fail = True; _Stub.calls = 0
    try:
        with _roots():
            args = ('F1', dict(M=64), (4,), 'stubsplit', '_stub', False)
            d = datasets.generate_setting(*args)[0]; m = json.load(open(os.path.join(d, 'meta.json')))
            assert m['finished'] is False and 'corrections do not contract' in m['fail'] and m['attempt'] == 1
            datasets.generate_setting(*args); assert _Stub.calls == 1          # default: a failed run is skipped
            _Stub.fail = False; datasets.generate_setting(*args, retry_failed=True); assert _Stub.calls == 2
            m = json.load(open(os.path.join(d, 'meta.json')))
            assert m['finished'] is True and m['fail'] == '' and m['attempt'] == 2 and 'corrections do not contract' in m['previous_fails'][0]
            assert os.path.exists(os.path.join(d, 'records.npz'))
            datasets.generate_setting(*args, retry_failed=True); assert _Stub.calls == 2   # finished runs are never rerun
    finally: REGISTRY.pop('_stub', None)

def test_qc_and_count_on_groups_without_records():
    with _roots():
        q = datasets.qc('T7'); assert q['expected'] == 0 and q['fails'] == []     # adaptive group: no records by design
        q = datasets.qc('T2'); assert q['expected'] == 60 and sum(q['missing'].values()) == 60
        assert datasets.count_on_disk('T2') == 0

def test_array_plan_covers_split_once():
    for sp in ('train', 'val', 'T1', 'T2', 'T5'):
        S = splits.settings(sp); rows = datasets.array_plan(sp)
        idx = sorted(r['offset'] + r['stride'] * k for r in rows for k in range(r['ntasks']))
        assert idx == list(range(len(S))) and all(r['ntasks'] <= 400 for r in rows)
        for r in rows:
            for k in range(r['ntasks']):
                M = S[r['offset'] + r['stride'] * k][1].get('M', 128); assert (r['mem'] == '8G') == (M >= 1024)
    assert [len(datasets.array_plan(s)) for s in ('T1', 'T2', 'T5')] == [1, 1, 1] and datasets.array_plan('T7') == []
