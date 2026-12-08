"""tests/test_nn2_missing_base.py — job 1903876 (26 Oct): a base setting folder without records.npz must never kill stage 1.

Real modules end to end (ml/nn2/sample.py, io/records.py, a real rHEM3 base run of F3 written with the production writer):
  - classify_source: ok / source_empty (0 step records -> no records.npz BY DESIGN of write_records) / base_missing (folder or
    meta.json absent, meta.json unreadable, records.npz absent although step records are claimed);
  - generate (serial AND a 2-worker Pool) over a base tree holding every kind: the good settings are written, the empty one is a
    counted skip (meta.json skip_reason), the missing ones are listed with a reason and NOT written (a resubmission retries
    them), and the split's summary fails above --max-missing-frac / passes below;
  - preflight lists the same classes and refuses above the limit;
  - resume: a rerun keeps the settings already written (bytes unchanged) and redoes a setting left half-written by a kill."""
import os, sys, json, numpy as np, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from HighOrderIntegration import paths
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.linear.solvers import KrylovRational
from HighOrderIntegration.equations.burgers import BurgersConduction1D
from HighOrderIntegration.io.records import write_records
from HighOrderIntegration.ml.nn2 import sample

KW = dict(M=48, case='smooth', kappa0=0.1, T=0.5)

def _base_run():
    eq = BurgersConduction1D(**KW); rec = []
    s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec); s.advance(eq.u0(), eq.T / 12, eq.T, start='ramp'); return rec

def _meta(label, n):
    return dict(label=label, family='F3', split='train', kwargs=KW, Nt=12, scheme='rHEM3', finished=True, fail='', n_step_records=n,
                record_fields=dict(kind='F3', N=12, label=label))

@pytest.fixture
def base(tmp_path, monkeypatch):
    """data/train/F3/{good_a, good_b, empty, claims_but_no_npz, no_meta, bad_meta} + data/train/F9 (a stray FILE at family level)"""
    root = tmp_path / 'data'; R = _base_run()[:6]; fam = root / 'train' / 'F3'
    for lab in ('good_a', 'good_b'): write_records(str(fam / lab), R, _meta(lab, len(R)))
    write_records(str(fam / 'empty'), [], _meta('empty', 0))                                  # the 1903876 case: meta.json only
    assert not (fam / 'empty' / 'records.npz').exists()
    write_records(str(fam / 'claims_but_no_npz'), R, _meta('claims_but_no_npz', len(R))); os.remove(fam / 'claims_but_no_npz' / 'records.npz')
    os.makedirs(fam / 'no_meta'); (fam / 'no_meta' / 'trace.npz').write_bytes(b'x')
    write_records(str(fam / 'bad_meta'), R, _meta('bad_meta', len(R))); (fam / 'bad_meta' / 'meta.json').write_text('{"label": "bad_')
    (root / 'train' / 'README').write_text('stray file at family level')
    monkeypatch.setattr(paths, 'data_dir', lambda split, family=None: str(root / split / family) if family else str(root / split))
    return root

def test_classify_source(base):
    f = base / 'train' / 'F3'; c = lambda n: sample.classify_source(str(f / n))[0]
    assert (c('good_a'), c('empty'), c('claims_but_no_npz'), c('no_meta'), c('bad_meta'), c('absent')) == \
           ('ok', 'source_empty', 'base_missing', 'base_missing', 'base_missing', 'base_missing')
    with pytest.raises(sample.BaseMissing): sample.generate_setting(str(f / 'claims_but_no_npz'), 'train', root=str(base / 'out'))

@pytest.mark.parametrize('workers', [1, 2])
def test_generate_continues_and_counts(base, tmp_path, workers):
    out = str(tmp_path / f'out{workers}'); summ = str(tmp_path / f'summary{workers}.json')
    S = sample.generate('train', per_step=4, workers=workers, root=out, max_missing_frac=0.01, summary=summ)
    o = os.path.join(out, 'train', 'F3')
    for lab in ('good_a', 'good_b'):
        m = json.load(open(os.path.join(o, lab, 'meta.json'))); assert m['sampled'] and m['nrecords'] > 0 and os.path.exists(os.path.join(o, lab, 'records.npz'))
    me = json.load(open(os.path.join(o, 'empty', 'meta.json'))); assert me['nrecords'] == 0 and 'no step records' in me['skip_reason']
    for lab in ('claims_but_no_npz', 'no_meta', 'bad_meta'): assert not os.path.exists(os.path.join(o, lab))   # nothing written: retried on resubmit
    assert S['n'] == 6 and S['done'] == 3 and S['base_missing'] == 3 and S['errors'] == 0 and not S['ok']        # 3/6 > 1 % -> the split FAILS (at the end)
    assert {os.path.basename(m['setting']) for m in S['missing']} == {'claims_but_no_npz', 'no_meta', 'bad_meta'}
    assert json.load(open(summ))['base_missing'] == 3
    S2 = sample.generate('train', per_step=4, workers=workers, root=out, max_missing_frac=0.5)
    assert S2['ok'] and S2['base_missing'] == 3 and S2['done'] == 3                                              # under the limit -> OK

def test_preflight(base):
    P = sample.preflight('train', max_missing_frac=0.01); assert P['counts'] == {'ok': 2, 'source_empty': 1, 'base_missing': 3} and not P['ok']
    assert sample.preflight('train', max_missing_frac=0.5)['ok']

def test_resume_keeps_done_and_redoes_half_written(base, tmp_path):
    out = str(tmp_path / 'out'); sample.generate('train', per_step=4, root=out, max_missing_frac=1.0)
    o = os.path.join(out, 'train', 'F3'); a = open(os.path.join(o, 'good_a', 'records.npz'), 'rb').read()
    os.remove(os.path.join(o, 'good_b', 'records.npz'))                                       # killed between the two writes
    st = os.stat(os.path.join(o, 'good_a', 'meta.json')).st_mtime_ns
    sample.generate('train', per_step=4, root=out, max_missing_frac=1.0)
    assert open(os.path.join(o, 'good_a', 'records.npz'), 'rb').read() == a and os.stat(os.path.join(o, 'good_a', 'meta.json')).st_mtime_ns == st
    assert os.path.exists(os.path.join(o, 'good_b', 'records.npz'))                            # redone
    (open(os.path.join(o, 'good_b', 'meta.json'), 'w')).write('{"nrec')                         # a truncated meta.json -> redone too
    sample.generate('train', per_step=4, root=out, max_missing_frac=1.0); assert json.load(open(os.path.join(o, 'good_b', 'meta.json')))['sampled']

def test_same_records_as_before_for_good_settings(base, tmp_path):
    """the fix does not change the records of a usable setting (the 4,813 settings of job 1903876 stay valid): same seed path"""
    out1, out2 = str(tmp_path / 'o1'), str(tmp_path / 'o2'); src = str(base / 'train' / 'F3' / 'good_a')
    sample.generate_setting(src, 'train', per_step=4, root=out1, verbose=False); sample.generate('train', per_step=4, workers=2, root=out2, max_missing_frac=1.0)
    z1 = np.load(os.path.join(out1, 'train', 'F3', 'good_a', 'records.npz')); z2 = np.load(os.path.join(out2, 'train', 'F3', 'good_a', 'records.npz'))
    bad = [k for k in z1.keys() if not np.array_equal(z1[k], z2[k], equal_nan=True)]; assert sorted(z1.keys()) == sorted(z2.keys()) and not bad, (bad, [float(np.abs(z1[k] - z2[k]).max()) for k in bad])

def test_unexpected_error_is_counted_not_fatal(base, tmp_path, monkeypatch):
    real = sample.generate_setting
    def boom(src, *a, **k):
        if src.endswith('good_b'): raise RuntimeError('synthetic')
        return real(src, *a, **k)
    monkeypatch.setattr(sample, 'generate_setting', boom)
    S = sample.generate('train', per_step=4, root=str(tmp_path / 'o'), max_missing_frac=1.0)
    assert S['errors'] == 1 and not S['ok'] and S['done'] == 2 and 'synthetic' in S['error_list'][0]['reason']

# ------------------------------------------------------------------ 26 Oct (approved): Banded step map + high-q-first ordering ----
def test_banded_stepmap_agrees_with_dense():
    """u* and every sampled record (u, d, c*) from the Banded step map == the dense-LU KrylovRational one, to round-off, tiny cell"""
    from HighOrderIntegration.integrators.linear.banded import Banded
    from HighOrderIntegration.ml.nn2 import stepmap
    assert sample.STEPMAP_BACKEND is Banded
    eq = BurgersConduction1D(**KW); R = _base_run(); n = 0
    sB, sK = REGISTRY['rHEM3'](eq, backend=Banded), REGISTRY['rHEM3'](eq, backend=KrylovRational)
    for i in (2, 4, 6):
        r = R[i]; uB, _, okB = stepmap.from_record(sB, r).solve_exact(r['u1']); uK, _, okK = stepmap.from_record(sK, r).solve_exact(r['u1'])
        assert okB and okK and np.abs(uB - uK).max() <= 1e-12 * np.abs(uK).max()
        rb, _ = sample.records_for_step(stepmap.from_record(sB, r), r, np.random.default_rng(i), 8, 0.6, 0.0, i)
        rk, _ = sample.records_for_step(stepmap.from_record(sK, r), r, np.random.default_rng(i), 8, 0.6, 0.0, i)
        assert len(rb) == len(rk) > 0
        for x, y in zip(rb, rk):
            for k in ('u', 'd', 'cstar'): assert np.linalg.norm(x[k] - y[k]) <= 1e-12 * np.linalg.norm(y['u']), k      # round-off of G(u) ~ eps |u| (d, c* are differences)
            n += 1
    assert n >= 10

def test_meta_and_summary_record_backend(base, tmp_path):
    out = str(tmp_path / 'o'); o = os.path.join(out, 'train', 'F3')
    write_records(os.path.join(o, 'good_b'), [], dict(nrecords=0, sampled=True, label='good_b'))     # a pre-change setting: no key
    S = sample.generate('train', per_step=4, root=out, max_missing_frac=1.0)
    m = json.load(open(os.path.join(o, 'good_a', 'meta.json'))); assert m['stepmap_backend'] == 'Banded'
    assert json.load(open(os.path.join(o, 'empty', 'meta.json')))['stepmap_backend'] == 'Banded'
    assert S['stepmap_backend'] == 'Banded' and S['settings_by_stepmap_backend'] == {'Banded': 2, 'KrylovRational': 1}
    assert 'KrylovRational' in S['stepmap_backend_note']

def test_order_high_q_is_a_pure_reordering(tmp_path):
    root = tmp_path / 'b'; spec = [('F1', 'a', 9), ('F1', 'b', 1), ('F2', 'c', 50), ('F3', 'd', 2), ('F3', 'e', 7), ('F4', 'f', 3), ('F6', 'g', 4), ('F7', 'h', 99)]
    dirs = []
    for fam, lab, npic in spec:
        d = root / fam / lab; os.makedirs(d); json.dump(dict(counters=dict(npicard=npic, nsteps=1)), open(d / 'meta.json', 'w')); dirs.append(str(d))
    os.makedirs(root / 'F3' / 'nometa'); dirs.append(str(root / 'F3' / 'nometa'))
    got = [os.path.basename(d) for d in sample.order_high_q(list(reversed(dirs)))]
    assert got == ['f', 'e', 'd', 'nometa', 'g', 'a', 'b', 'c', 'h']                 # F4, F3 (7, 2, unreadable), F6, then F1, F2, F7
    assert sorted(sample.order_high_q(dirs)) == sorted(dirs)

def test_family_filter_is_recorded_not_an_error(base, tmp_path):
    """--families F4 (F3 excluded): nothing of F3 sampled, the exclusion is listed as a deliberate filter, the split is OK,
    and settings already written for the excluded family are kept"""
    out = str(tmp_path / 'o'); sample.generate('train', per_step=4, root=out, max_missing_frac=1.0, families=['F3'])
    a = open(os.path.join(out, 'train', 'F3', 'good_a', 'records.npz'), 'rb').read()
    S = sample.generate('train', per_step=4, root=out, max_missing_frac=0.01, families=['F4', 'F6'])
    assert S['n'] == 0 and S['base_missing'] == 0 and S['errors'] == 0          # no F4 / F6 base here: nothing planned
    ff = S['family_filter']; assert ff['families'] == ['F4', 'F6'] and 'deliberate' in ff['reason']
    assert ff['excluded']['F3'] == dict(base_settings=6, already_written_kept=3, not_sampled_by_this_run=3)
    assert open(os.path.join(out, 'train', 'F3', 'good_a', 'records.npz'), 'rb').read() == a

# ------------------------------------------------------------------ job 1904080: a diverging exact-root iterate ----
FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures_nn2_nonfinite_1904080')
F6LAB = 'F6_advection_A2_nu0.2_b0.6_kappa0.02T3_diff2_arith_Lexact_upw5__N512_Nt64_t1'   # real base records (mseas, sha256 b791dbfe...)

def test_real_f6_step_diverges_on_both_backends_and_is_a_counted_skip(tmp_path):
    """the 1904080 failure on its real base records: step 1's exact-root Picard/Anderson iterate blows up on BOTH back-ends (data,
    not a Banded defect: G(u1) agrees between them); sample now counts it 'nonfinite_iterate' and keeps steps 0 and 2"""
    from HighOrderIntegration.io.records import read_records
    from HighOrderIntegration.integrators.linear.banded import Banded
    from HighOrderIntegration.ml.training import splits
    from HighOrderIntegration.ml.nn2 import stepmap
    src = os.path.join(FIX, 'F6', F6LAB); recs, meta = read_records(src); eq = splits.make_equation('F6', meta['kwargs'])
    assert all(np.isfinite(np.asarray(r[k], float)).all() for r in recs for k in sample.SOURCE_KEYS if k in r)     # the source is finite
    for B in (Banded, KrylovRational):
        sm = stepmap.from_record(REGISTRY['rHEM3'](eq, backend=B), recs[1])
        with pytest.raises(ValueError, match='infs or NaNs'): sm.solve_exact(recs[1]['u1'])                         # raw blow-up, both
        rs, info = sample.records_for_step(stepmap.from_record(REGISTRY['rHEM3'](eq, backend=B), recs[1]), recs[1], np.random.default_rng(0))
        assert rs == [] and info['reason'] == 'nonfinite_iterate' and 'infs or NaNs' in info['detail']
    gB = stepmap.from_record(REGISTRY['rHEM3'](eq, backend=Banded), recs[1]).G(recs[1]['u1'])
    gK = stepmap.from_record(REGISTRY['rHEM3'](eq, backend=KrylovRational), recs[1]).G(recs[1]['u1'])
    assert np.abs(gB - gK).max() <= 1e-10 * np.abs(gK).max()
    d = sample.generate_setting(src, 'train', per_step=4, root=str(tmp_path), verbose=False); m = json.load(open(os.path.join(d, 'meta.json')))
    assert m['steps_skipped']['nonfinite_iterate'] == 1 and m['nrecords'] > 0 and m['steps_nonfinite_detail'][0]['step'] == 1

def test_nonfinite_source_is_a_counted_step_skip():
    R = _base_run(); r = dict(R[3]); r['u1'] = np.array(r['u1'], float); r['u1'][5] = np.nan
    from HighOrderIntegration.ml.nn2 import stepmap
    rs, info = sample.records_for_step(stepmap.from_record(REGISTRY['rHEM3'](BurgersConduction1D(**KW), backend=sample.STEPMAP_BACKEND), r), r, np.random.default_rng(0))
    assert rs == [] and info['reason'] == 'nonfinite_source' and 'u1' in info['detail']

def test_setting_with_no_record_and_error_fraction(base, tmp_path, monkeypatch):
    """a setting whose every step is skipped is a counted setting skip (listed); unexpected errors pass up to max_error_frac"""
    real = sample.records_for_step
    monkeypatch.setattr(sample, 'records_for_step', lambda sm, r, *a, **k: ([], dict(ok=False, passes=0, reason='nonfinite_iterate', detail='x')))
    S = sample.generate('train', per_step=4, root=str(tmp_path / 'o'), max_missing_frac=1.0)
    assert S['ok'] and S['settings_no_records'] == 3 and S['steps_skipped_total']['nonfinite_iterate'] == 12      # good_a/b 6 steps each
    assert {os.path.basename(x['setting']) for x in S['settings_no_records_list']} == {'good_a', 'good_b', 'empty'}
    monkeypatch.setattr(sample, 'records_for_step', real); rg = sample.generate_setting
    monkeypatch.setattr(sample, 'generate_setting', lambda src, *a, **k: (_ for _ in ()).throw(RuntimeError('boom')) if src.endswith('good_b') else rg(src, *a, **k))
    S2 = sample.generate('train', per_step=4, root=str(tmp_path / 'o2'), max_missing_frac=1.0, max_error_frac=0.2)
    assert S2['errors'] == 1 and S2['ok'] and 'boom' in S2['error_list'][0]['reason']                                   # 1/6 <= 20 %
