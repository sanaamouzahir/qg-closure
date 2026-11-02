"""ml3d/g7/tests/test_famfilter_nn1u.py -- the family filter in the NN1 u0-direct cell selection (nn1u_data.select) on the
REAL fetched Job 1 fixtures (fixtures_nn1u).  Sanaa 30 Oct: the slab (SLABp) removed from the 3-D lane, ruling (i).
  python -m pytest -q ml3d/g7/tests/test_famfilter_nn1u.py        (from the SI root, the jax venv, a short path)"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if SI not in sys.path:
    sys.path.insert(0, SI)


def test_nn1u_selection_excludes_slab_cells(monkeypatch, tmp_path):
    """the NN1 cell selection on the REAL fetched Job 1 files (fixtures_nn1u): the SLABp cell is listed, never selected"""
    from ml3d.g7 import data as D, nn1u_data as UD
    fix = os.path.join(HERE, 'fixtures_nn1u')
    cells = [('HOT_A4_s0.055_k0.009448', 'r0', 0), ('HOT_A6.667_s0.075_k9.126e-05', 'r2', 2),
             ('SLABp_Ts0.875_w0.05542_k2.619', 'r2', 2), ('TGV_V00.475_k0.2094', 'r1', 1)]
    monkeypatch.setattr(D, 'labels', lambda sp: cells if sp == 'train' else [])
    s0 = UD.select(fix, 'q_or_cfl', exclude_families='none')
    s1 = UD.select(fix, 'q_or_cfl')                                            # the default
    assert s1['rule'] == UD.SELECT_RULE == 'nn1u_select_v2_30oct_famfilter' and s1['family_filter']['exclude'] == ['SLABp']
    sel0 = set(s0['selected'])
    assert 'train/SLABp_Ts0.875_w0.05542_k2.619/r2' in sel0                   # CFL 1.4 rung: selected without the filter
    assert set(s1['selected']) == sel0 - {'train/SLABp_Ts0.875_w0.05542_k2.619/r2'}   # exactly the slab cell removed
    assert s1['n_selected'] == s0['n_selected'] - 1 == s1['n_selected_without_filter'] - 1
    assert s1['n_selected_by_family'] == {'KH': 0, 'TGV': 1, 'SLABp': 0, 'HOT': 1}
    slab = [c for c in s1['cells'] if c['family'] == 'SLABp']
    assert len(slab) == 1 and slab[0]['family_excluded'] and not slab[0]['selected'] and slab[0]['cfl_sel']
    assert len(s1['cells']) == 4 and all(not c['family_excluded'] for c in s1['cells'] if c['family'] != 'SLABp')
    assert ('SLABp_Ts0.875_w0.05542_k2.619', 'r2') not in UD.selected_cells(s1, 'train')
    p = os.path.join(str(tmp_path), 'sel.json')
    D._wjson(p, dict(s1, rule='nn1u_select_v1_30oct'))                         # an old (unfiltered-rule) selection file
    with pytest.raises(SystemExit, match='selection rule'):
        UD.load_selection(p)


def test_nn1u_stages_never_see_slab_runs(monkeypatch, tmp_path, capsys):
    """every later stage reads its cells through selected_cells / runs: on a lane set holding a run of EVERY fixture cell
    the filtered selection yields exactly the non-slab runs (records loader), generate skips the slab case without
    building anything, check flags a slab run present in the set, and a tampered selection is refused"""
    import json
    from ml3d.g7 import data as D, nn1u_data as UD
    fix = os.path.join(HERE, 'fixtures_nn1u')
    cells = [('HOT_A4_s0.055_k0.009448', 'r0', 0), ('HOT_A6.667_s0.075_k9.126e-05', 'r2', 2),
             ('SLABp_Ts0.875_w0.05542_k2.619', 'r2', 2), ('TGV_V00.475_k0.2094', 'r1', 1)]
    monkeypatch.setattr(D, 'labels', lambda sp: cells if sp == 'train' else [])
    s0, s1 = UD.select(fix, 'all', exclude_families='none'), UD.select(fix, 'all')
    assert len(s0['selected']) == 4 and len(s1['selected']) == 3
    root = str(tmp_path / 'root')
    for case, lab, _ in cells:                            # a finished base-lane run (no records) of every cell, slab incl.
        d = os.path.join(UD.sdir(root, 'base', 'train'), case, lab)
        os.makedirs(d)
        D._wjson(os.path.join(d, 'meta.json'), dict(lane='base', draw_rule=UD.DRAW_RULE, finished=True, n_selected=0,
                                                    family=case.split('_')[0], dt=1.0))
    got = [(c, l) for c, l, _, _ in UD.runs(root, 'base', 'train', UD.selected_cells(s1, 'train'))]
    assert got == [(c, l) for c, l, _ in cells if not c.startswith('SLABp')]
    assert list(UD.iter_records(root, ['base'], 'train', UD.selected_cells(s1, 'train'))) == []
    p1 = str(tmp_path / 'sel1.json')
    D._wjson(p1, s1)
    UD.generate(root, 'base', 'train', 'SLABp_Ts0.875_w0.05542_k2.619', p1)   # no selected cell: returns before make_case
    assert 'no selected cell (skipped)' in capsys.readouterr().out
    ok, rep = UD.check(root, 'base', 'train', p1)
    assert not ok and any('excluded family SLABp' in x for x in rep['problems']), rep['problems']
    assert rep['runs'] == 3 and rep['runs_per_family'] == {'HOT': 2, 'SLABp': 1, 'TGV': 1}
    assert rep['family_filter']['exclude'] == ['SLABp']
    bad = json.loads(json.dumps(s1))                       # tampered: the slab cell marked selected under the filter
    for c in bad['cells']:
        if c['family'] == 'SLABp':
            c['selected'] = True
    with pytest.raises(SystemExit, match='REFUSED'):
        UD.selected_cells(bad, 'train')
    nofilt = dict(s1)
    nofilt.pop('family_filter')
    pn = str(tmp_path / 'seln.json')
    D._wjson(pn, nofilt)
    with pytest.raises(SystemExit, match='family_filter'):
        UD.load_selection(pn)


def test_nn1u_job_gates_famfilter():
    """the NN1 job's sha gates include the filter module it imports (reviewer finding 1)"""
    job = os.path.join(SI, 'experiments', 'S5_3d', 'g7port', 'job')
    assert 'chk $D/ml3d/g7/famfilter.py ' in open(os.path.join(job, 'nn1u_job.slurm'), encoding='utf-8').read()
