"""test-data gate and R3 empty-run QC (datacoder, stage 3b, rulings R2 + R3 of 19 Oct). Test groups are written to
data/test/<group>/; every training-side loader path (role train / val / early_stopping / model_selection) that would
touch data/test raises TestDataAccess before reading; role 'eval' may read it. The on-disk audit lists test folders as
present and untouched. qc tables empty runs per (family, M, Nt) and raises the R3 STOP flags. Stub scheme only."""
import os, json, shutil, tempfile, contextlib
from HighOrderIntegration import paths
from HighOrderIntegration.integrators.base import Counters
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.ml.training import datasets, splits
from HighOrderIntegration.ml.validation.leak_audit import audit_on_disk
from HighOrderIntegration.io.naming import run_label

@contextlib.contextmanager
def _roots():
    tmp = tempfile.mkdtemp(prefix='hoi_g_'); old = (paths.DATA, paths.DATA_LEGACY, paths.MODELS)
    paths.DATA, paths.DATA_LEGACY, paths.MODELS = os.path.join(tmp, 'data'), os.path.join(tmp, 'data_legacy'), os.path.join(tmp, 'models')
    try: yield tmp
    finally: paths.DATA, paths.DATA_LEGACY, paths.MODELS = old; shutil.rmtree(tmp, ignore_errors=True)

class _Stub:
    """stand-in scheme: one record per run, or none when the run's Nt is in _Stub.empty_at"""
    empty_at = (); first_step = True          # empty runs: every step rejected in first-step mode (R3b) or not
    def __init__(self, eq, backend=None, record=None, **kw): self.c = Counters(); self.rec = record
    def advance(self, u0, dt, T, start='ramp'):
        Nt = round(T / dt); self.c.nsteps = max(Nt - 3, 1)
        if Nt not in _Stub.empty_at: self.rec.append(dict(h=dt, un=u0.copy(), um=u0.copy(), u1=u0.copy()))
        else: self.c.nsubfb = self.c.nsteps; self.c.nfirstest = self.c.nsteps if _Stub.first_step else 0
        return u0

def _raises(fn, exc=datasets.TestDataAccess):
    try: fn()
    except exc: return True
    return False

def test_test_groups_route_to_data_test():
    with _roots():
        for g in ('T1', 'T2', 'T3', 'T5', 'T0campaign', 'T3sweep'):
            assert paths.data_dir(g).startswith(os.path.join(paths.DATA, 'test')) and paths.under_test_root(paths.data_dir(g, 'F1'))
        for sp in ('train', 'val'): assert not paths.under_test_root(paths.data_dir(sp))
        assert paths.data_dir('legacy_val_clean').startswith(paths.DATA_LEGACY)

def test_training_paths_touching_data_test_raise():
    REGISTRY['_stub'] = _Stub; _Stub.empty_at = ()
    try:
        with _roots():
            for sp in ('T1', 'val'): datasets.generate_setting('F1', dict(M=64), (4,), sp, '_stub', False)
            assert os.path.isdir(os.path.join(paths.DATA, 'test', 'T1', 'F1'))
            for role in datasets.TRAINING_ROLES:
                assert _raises(lambda: datasets.load('T1', role=role))
                assert _raises(lambda: datasets.load_many('val,T1', role=role))           # one test split in a list is enough
                assert _raises(lambda: next(datasets.iter_records('T1', role=role)))
                assert _raises(lambda: datasets.load_for_training('val,T1', role=role))
                assert _raises(lambda: datasets.load_for_training('T1', max_records=5, role=role))
                assert _raises(lambda: datasets.load(os.path.join('test', 'T1'), role=role))   # by path, not only by name
            assert _raises(lambda: datasets.load('T1'))                                      # default role = train: fail closed
            assert _raises(lambda: datasets.load_many('T1'))
            assert _raises(lambda: list(datasets.iter_records('T1')))
            assert _raises(lambda: datasets.load_for_training('T1'))
            tf = os.path.join(paths.DATA, 'test', 'T1', 'F1', os.listdir(os.path.join(paths.DATA, 'test', 'T1', 'F1'))[0])
            assert _raises(lambda: next(datasets.iter_records('val', select={tf: {0}})))   # a test folder smuggled in via select
            assert _raises(lambda: datasets.load_for_training('val', role='eval'), ValueError)   # eval is not a training role
            assert _raises(lambda: datasets.load('val', role='bogus'), ValueError)
            assert len(datasets.load('T1', role='eval')) == 1 and len(datasets.load('val')) == 1   # eval reads test; train reads val
            assert len(list(datasets.iter_records('val', role='val'))) == 1
    finally: REGISTRY.pop('_stub', None)

def test_record_groups_only_T1_T2_T3_T5_T6():
    assert datasets.RECORD_TEST_GROUPS == ('T1', 'T2', 'T3', 'T5', 'T6')
    assert datasets.array_plan('T6') and paths.data_dir('T6').endswith(os.path.join('test', 'T6'))
    for g in ('T0', 'T4', 'T0campaign', 'T3sweep'):
        assert _raises(lambda: datasets.generate_index(g, 0), ValueError)
        assert _raises(lambda: datasets.generate(g), ValueError)
    for g in datasets.RECORD_TEST_GROUPS: datasets.check_record_split(g)
    rows = datasets.array_plan('T3'); assert len(rows) == 1 and rows[0]['mem'] == '8G' and rows[0]['time'] == '12:00:00'
    assert all(r['time'] == '02:00:00' for g in ('T1', 'T2', 'T5', 'val') for r in datasets.array_plan(g))

def test_on_disk_audit_lists_test_folders_and_flags_misplacement():
    REGISTRY['_stub'] = _Stub; _Stub.empty_at = ()
    try:
        with _roots():
            datasets.generate_setting('F1', dict(M=64), (4,), 'val', '_stub', False)
            datasets.generate_setting('F2', dict(M=64), (4,), 'T2', '_stub', False)
            assert audit_on_disk(verbose=False) == []                                         # test/T2 present, untouched
            os.makedirs(os.path.join(paths.MODELS, 'net')); json.dump(dict(train='train', val='val,T2'), open(os.path.join(paths.MODELS, 'net', 'manifest.json'), 'w'))
            assert any('manifest' in b[2] for b in audit_on_disk(verbose=False))             # a model trained/validated on T2
            shutil.rmtree(paths.MODELS)
            os.makedirs(os.path.join(paths.DATA, 'T1', 'F1', 'labX')); assert audit_on_disk(verbose=False) != []   # T1 outside data/test
            shutil.rmtree(os.path.join(paths.DATA, 'T1'))
            os.makedirs(os.path.join(paths.DATA, 'test', 'T6', 'F1', 'labY')); assert audit_on_disk(verbose=False) == []   # T6 records allowed (19 Oct)
            shutil.rmtree(os.path.join(paths.DATA, 'test', 'T6'))
            os.makedirs(os.path.join(paths.DATA, 'test', 'T4', 'F1', 'labY')); assert audit_on_disk(verbose=False) != []   # T4: rows, no records
            shutil.rmtree(os.path.join(paths.DATA, 'test', 'T4'))
            os.makedirs(os.path.join(paths.DATA, 'test', 'train', 'F1', 'labZ')); assert audit_on_disk(verbose=False) != []
            shutil.rmtree(os.path.join(paths.DATA, 'test', 'train')); assert audit_on_disk(verbose=False) == []
    finally: REGISTRY.pop('_stub', None)

def test_inexact_L_never_in_train_or_val():
    from HighOrderIntegration.ml.validation.leak_audit import audit
    assert audit(verbose=False) == []
    old = splits.SPLITS['val']; splits.SPLITS['val'] = lambda: old() + [('F1', dict(M=128, Lvar='frozen'), (4,))]
    try: assert any(b[1] == 'inexact L' for b in audit(verbose=False))
    finally: splits.SPLITS['val'] = old

def _fake_split(name, S):
    splits.SPLITS[name] = lambda: S

def test_qc_r3_r3b_empty_runs():
    REGISTRY['_stub'] = _Stub; names = []
    def run(name, setting, empty_at, first_step=True, ladder=None, gen=None):
        """split = setting with `ladder` (default its own); generate the rungs `gen` (default all of them)"""
        lad = ladder or setting[2]; _fake_split(name, [(setting[0], setting[1], lad)]); names.append(name)
        _Stub.empty_at = empty_at; _Stub.first_step = first_step
        datasets.generate_setting(setting[0], setting[1], gen or lad, name, '_stub', False); return datasets.qc(name)
    f3 = ('F3', dict(M=64, case='sindecay', mean=2.5, amp=1.2, kappa0=0.2, n_exp=0.0), (4, 8, 16, 32))
    f4 = ('F4', dict(M=64, r=3.0, a=1.45, eps=0.07, kappa0=0.07, n_exp=1.0), (8, 16, 32))
    f6 = ('F6', dict(M=64, A=1.0, nu=0.5, b=0.5, kappa0=0.05, n_exp=1.0), (8, 16, 32))
    f1 = ('F1', dict(M=64), (4, 8))
    try:
        with _roots():
            q = run('_a', f3, (4,)); assert q['stop'] == [] and q['empty_table']['F3|M64|Nt4'] == dict(empty=1, finished=1)
            assert q['next_rung'][0]['next_state'] == 'records'
            # R3(a): generator writes the reason; qc derives it for an old meta with fail = ''
            d = os.path.join(paths.data_dir('_a', 'F3'), q['empties'][0]); m = json.load(open(os.path.join(d, 'meta.json')))
            assert m['finished'] and m['fail'].startswith('empty run: all 1 steps rejected in first-step mode')
            m['fail'] = ''; json.dump(m, open(os.path.join(d, 'meta.json'), 'w'))
            q = datasets.qc('_a'); assert 'all 1 steps rejected in first-step mode' in q['next_rung'][0]['reason'] and 'derived' in q['next_rung'][0]['reason']
            q = run('_b', f3, (4, 8), ladder=(4, 8)); assert sum('no finer rung' in x for x in q['stop']) == 2   # R3 c: setting lost
            q = run('_b2', f3, (4, 8)); assert q['stop'] == []                                         # chain of empty coarse rungs, Nt16 has records
            q = run('_c', f3, (16,)); assert q['stop'] == []                                            # R3b allowed: F3, all first-step, Nt32 has records
            q = run('_d', f4, (16,)); assert q['stop'] == []                                            # R3b allowed in F4
            q = run('_e', f3, (16,), first_step=False); assert any('not all-first-step' in x for x in q['stop'])
            q = run('_f', f3, (16, 32)); assert any('no finer rung' in x for x in q['stop'])             # no finer rung with records
            q = run('_g', f6, (16,)); assert any('allowed only in F3 / F4' in x for x in q['stop'])      # F6 at Nt >= 16
            q = run('_h', f1, (4,)); assert any('conduction' in x for x in q['stop'])                    # any empty run in F1 / F2
            q = run('_i', f3, (16,), ladder=(16, 32), gen=(16,)); assert q['stop'] == [] and q['next_rung'][0]['verdict'].startswith('pending')
            q = run('_j', f3, (4, 8, 16), ladder=(4, 8, 16)); assert len(q['next_rung']) == 3           # list not truncated ...
            rows = open(os.path.join(paths.data_root('_j'), '_j.qc_empty.tsv')).read().strip().split('\n')
            assert len(rows) == 4 and rows[0].startswith('family')                                     # ... and written in full
            many = ('F3', f3[1], tuple(range(4, 30)))
            q = run('_k', many, tuple(range(4, 29))); assert len(q['empties']) == 25 and len(q['next_rung']) == 25   # > 20 empties, all kept
            assert len(open(os.path.join(paths.data_root('_k'), '_k.qc_empty.tsv')).read().strip().split('\n')) == 26
    finally:
        REGISTRY.pop('_stub', None); _Stub.empty_at = (); _Stub.first_step = True
        for k in names: splits.SPLITS.pop(k, None)

class _FailStub(_Stub):
    """stand-in scheme whose run raises (a failed run: meta finished = false)"""
    def advance(self, u0, dt, T, start='ramp'): raise RuntimeError('stub failure')

def test_qc_exit_code_nonzero_on_failed_missing_pending():
    """stage-3b review (19 Oct): qc exits 3 on STOP, 4 on failed / missing / pending runs, 0 only when complete and clean"""
    assert (datasets.QC_OK, datasets.QC_STOP, datasets.QC_INCOMPLETE) == (0, 3, 4)
    f3 = ('F3', dict(M=64, case='sindecay', mean=2.5, amp=1.2, kappa0=0.2, n_exp=0.0), (4, 8))
    f1 = ('F1', dict(M=64), (4, 8)); names = []
    def split(name, setting): _fake_split(name, [setting]); names.append(name)
    try:
        with _roots():
            REGISTRY['_stub'] = _Stub; REGISTRY['_fail'] = _FailStub
            split('_q0', f3); datasets.generate_setting(*f3, '_q0', '_stub', False)
            assert datasets.qc_exit_code(datasets.qc('_q0')) == 0                                  # complete, clean
            split('_q1', f3); assert datasets.qc_exit_code(datasets.qc('_q1')) == 4                # nothing on disk: missing
            split('_q2', f3); datasets.generate_setting(f3[0], f3[1], (4,), '_q2', '_stub', False)
            q = datasets.qc('_q2'); assert sum(q['missing'].values()) == 1 and datasets.qc_exit_code(q) == 4   # one rung pending
            split('_q3', f3); datasets.generate_setting(*f3, '_q3', '_fail', False)
            q = datasets.qc('_q3'); assert sum(q['failed'].values()) == 2 and datasets.qc_exit_code(q) == 4    # failed runs
            split('_q4', f1); _Stub.empty_at = (4,); datasets.generate_setting(*f1, '_q4', '_stub', False)
            assert datasets.qc_exit_code(datasets.qc('_q4')) == 3                                  # STOP wins (empty run in F1)
    finally:
        REGISTRY.pop('_stub', None); REGISTRY.pop('_fail', None); _Stub.empty_at = (); _Stub.first_step = True
        for k in names: splits.SPLITS.pop(k, None)
