"""tests/test_reference_fields.py — tiny synthetic test of benchmark/reference_fields.py (M_override = 32, 5 frames, scratch dir).
Run from the stage root: python tests/test_reference_fields.py [path/to/subset_preview.py]"""
import os, sys, json, io, tempfile, contextlib, runpy
sys.path.insert(0, os.getcwd())
import numpy as np
from HighOrderIntegration.benchmark import reference_fields as RF

def main(preview=None):
    pool = RF.settings()
    assert len(pool) == RF.EXPECTED_POOL, len(pool)
    fam_tot = {f: sum(1 for r in pool if r['family'] == f) for f in RF.FAMILY_ORDER}
    assert fam_tot == {'F1': 224, 'F2': 117, 'F3': 166, 'F4': 54, 'F5': 18, 'F6': 70}, fam_tot
    # subset rule: deterministic, 4-8 per family, val and T1 included where the family has them
    s1, s2 = RF.subset_settings(pool), RF.subset_settings(pool)
    assert s1 == s2
    for f in RF.FAMILY_ORDER:
        n = sum(1 for r in s1 if r['family'] == f); assert 4 <= n <= 8, (f, n)
        picks = {r['pick'] for r in s1 if r['family'] == f}
        if f != 'F5': assert {'val', 'T1'} <= picks, (f, picks)
    assert len(s1) == 35, len(s1)
    if preview and os.path.exists(preview):
        with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(preview)
        ref = [(fam, pick, list(kw.items())) for fam, pick, kw in g['out']]
        mine = [(r['family'], r['pick'], list(r['kwargs'].items())) for r in s1]
        assert mine == ref, 'subset differs from subset_preview.py'
        print('subset matches subset_preview.py exactly (35, same kwargs / picks / order)')
    keys = RF.subset_physics_keys(); assert len(keys) == len(s1)
    # run on 3 settings (F2 hot spot, F6 with velocity, F5 two-field) at M = 32, 5 frames
    tmp = tempfile.mkdtemp(prefix='rf_test_')
    sf = os.path.join(tmp, 'settings.json')
    pick = [next(r for r in s1 if r['family'] == f) for f in ('F2', 'F6', 'F5')]
    with open(sf, 'w') as fh: json.dump([{'family': r['family'], 'kwargs': r['kwargs']} for r in pick[:2]] + [RF.key_str(pick[2]['physics_label'], pick[2]['T'])], fh)
    try: RF.run(out=tmp, settings_file=sf, M_override=32, frames=5); raise AssertionError('ran without allow_M256')
    except SystemExit: pass
    ok, bad, skip = RF.run(pool_n=1, frames=5, out=tmp, settings_file=sf, allow_M256=True, M_override=32)
    assert (ok, bad, skip) == (3, 0, 0), (ok, bad, skip)
    for r in pick:
        p = RF.npz_path(tmp, r, 32); good, why = RF.verify(p, frames=5, M=32); assert good, why
        with np.load(p, allow_pickle=False) as z:
            assert z['u'].shape == (5, 32) and z['t'][0] == 0.0 and z['t'][-1] == float(z['T'])
            fields = json.loads(str(z['fields'])); ch = json.loads(str(z['checks']))
            assert ch['hash_ok'] and ch['end_ok'] and ch['u0_maxdiff'] == 0.0, ch
            assert 'kappa' in fields
            assert ('vel' in fields) == (r['family'] in ('F5', 'F6')), (r['family'], fields)
            assert ('p0' in fields) == (r['family'] == 'F5')
            json.loads(str(z['provenance'])); json.loads(str(z['ref_meta'])); assert json.loads(str(z['groups']))
    assert not RF.verify(p, frames=7)[0]
    ok, bad, skip = RF.run(pool_n=1, frames=5, out=tmp, settings_file=sf, allow_M256=True, M_override=32)
    assert (ok, bad, skip) == (0, 0, 3), (ok, bad, skip)                  # resume: all skipped
    # corrupt one -> recomputed
    with open(RF.npz_path(tmp, pick[0], 32), 'wb') as fh: fh.write(b'junk')
    ok, bad, skip = RF.run(pool_n=1, frames=5, out=tmp, settings_file=sf, allow_M256=True, M_override=32)
    assert (ok, bad, skip) == (1, 0, 2), (ok, bad, skip)
    # pool of 2 workers on a fresh dir
    tmp2 = tempfile.mkdtemp(prefix='rf_test_pool_')
    assert RF.run(pool_n=2, frames=5, out=tmp2, settings_file=sf, allow_M256=True, M_override=32)[:2] == (3, 0)
    # dry-run: prints both breakdowns, asserts agreement
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): RF.main(['run', '--dry-run', '--out', tmp])
    txt = buf.getvalue()
    assert f'ASSERT ok: owner x family sum = family sum = {RF.EXPECTED_POOL}' in txt and 'SELECTED (35 settings)' in txt, txt
    print('test_reference_fields: PASS')

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
