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
