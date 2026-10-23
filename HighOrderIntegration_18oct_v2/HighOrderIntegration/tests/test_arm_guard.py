"""tests/test_arm_guard.py -- benchmark/arm_guard.py against the real package (L011): option-name scan, key checks, row tags."""
import csv, os
import pytest
from HighOrderIntegration.benchmark import arm_guard as AG


def test_known_options_scan_real_package():
    k = AG.known_options()
    for o in ('pass_net', 'pass_stop', 'pass_gate', 'pass_floor', 'pass_prestop', 'rules_v', 'picard_rate', 'stop_bound'):
        assert o in k, o
    assert 'pass_stopp' not in k and 'pass_gat' not in k


def test_unknown_option_refused(monkeypatch):
    from HighOrderIntegration.benchmark import arm_tree as AT
    monkeypatch.setitem(AT.ARMS, 'zz_typo', dict(AT.ARMS['base'], folder='zz_typo_folder', spec='rHEM3-base:pass_gat=0.2'))
    with pytest.raises(AG.Refuse, match='unknown option'):
        AG.check_arms('zz_typo=rHEM3-base:pass_gat=0.2', 'g6_20261023', echo=lambda s: None)


def test_spec_must_match_table():
    with pytest.raises(AG.Refuse, match='differs from arm_tree'):
        AG.check_arms('base=rHEM3-base:pass_stop=corrected_rate', 'g6_20261023', echo=lambda s: None)


@pytest.mark.parametrize('spec,msg', [('a-b=rHEM3-base', 'only'), ('base=rHEM3-base;base=rHEM3-base', 'duplicate')])
def test_keys(spec, msg):
    with pytest.raises(AG.Refuse, match=msg):
        AG._parse(spec)


def _rows(d, rows):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'rows_T1hiM_M512.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['label', 'arm', 'cost_convention', 'scheme_rules']); w.writeheader(); w.writerows(rows)


def test_rows_tags(tmp_path):
    ok = dict(label='x', cost_convention='nofeat_nobk_arith_v1', scheme_rules='g6_20261023')
    _rows(tmp_path, [dict(ok, arm='base'), dict(ok, arm='N2')])
    assert AG.check_rows(str(tmp_path), 'base=rHEM3-base;N2=rHEM3-base:pass_net=n2_v3', 'nofeat_nobk_arith_v1', 'g6_20261023', echo=lambda s: None) == 2
    _rows(tmp_path, [dict(ok, arm='base'), dict(ok, arm='N2', scheme_rules='legacy_1903709')])
    with pytest.raises(AG.Refuse, match='not on scheme rules'):
        AG.check_rows(str(tmp_path), 'base=rHEM3-base;N2=rHEM3-base:pass_net=n2_v3', 'nofeat_nobk_arith_v1', 'g6_20261023', echo=lambda s: None)
    _rows(tmp_path, [dict(ok, arm='base')])
    with pytest.raises(AG.Refuse, match='no row'):
        AG.check_rows(str(tmp_path), 'base=rHEM3-base;N2=rHEM3-base:pass_net=n2_v3', 'nofeat_nobk_arith_v1', 'g6_20261023', echo=lambda s: None)
