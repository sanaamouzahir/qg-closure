"""config resolution, refusal on missing / ambiguous config, the schema writer (CPU, no jax)"""
import json
import os

import pytest

import _cfg
from p2d import config as C
from p2d import schema as SC


def test_example_loads_and_overrides(tmp_path):
    c = _cfg.cfg(str(tmp_path), ["protocols.P5.eps_min=3e-13", "protocols.P2.sdiag.every=7"])
    assert c.get_float("protocols.P5.eps_min") == 3e-13           # '3e-13' (a YAML string) cast explicitly
    assert c.get_int("protocols.P2.sdiag.every") == 7
    assert c.case("TGVL_64")["ladder_N"][-1] == 1040
    assert c.get_list("cases.0.ladder_N") == [20, 40, 80, 160, 320, 640, 1280]
    assert "nets.1.dir" in c.placeholders()                       # round-6 / retrain nets are still placeholders


def test_refusals(tmp_path):
    with pytest.raises(C.Refused):
        C.load(None)
    with pytest.raises(C.Refused):
        C.load(str(tmp_path / "missing.yaml"))
    c = _cfg.cfg(str(tmp_path))
    with pytest.raises(C.Refused) as ex:
        c.need(["protocols.P8.N.KHr_128", "nets.1.dir", "protocols.P1.cases"], "p8")
    assert "placeholder" in str(ex.value) and "P8.N.KHr_128" in str(ex.value)
    with pytest.raises(C.Refused):
        c.net("n2lin_zm")                                        # a net with placeholder values is refused
    with pytest.raises(C.Refused):
        c.get_float("campaign.tag")                              # not a number
    with pytest.raises(C.Refused):
        C.from_dict({"campaign": {}, "typo_section": {}})       # unknown section
    with pytest.raises(C.Refused):
        C.from_dict({"cases": [{"name": "A"}, {"name": "A"}]})  # a case defined twice
    with pytest.raises(C.Refused):
        C.from_dict({"protocols": {"x": 1, "x_list": [1]}})     # one input given two ways
    with pytest.raises(C.Refused):
        C.from_dict({"campaign": {"tag": "a"}}, ["campaign.tag.sub=1"])   # override through a non-section


def test_extends(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("campaign: {tag: a, seed: 0}\ncases: [{name: X, grid_n: 64}]\n")
    child = tmp_path / "child.yaml"
    child.write_text("extends: base.yaml\ncampaign: {tag: b}\n")
    c = C.load(str(child))
    assert c.get("campaign.tag") == "b" and c.get_int("campaign.seed") == 0 and c.case_names() == ["X"]
    cyc = tmp_path / "cyc.yaml"
    cyc.write_text("extends: cyc.yaml\n")
    with pytest.raises(C.Refused):
        C.load(str(cyc))


def test_round6_placeholder_config_refuses(tmp_path):
    p = os.path.join(_cfg.PKG, "config", "placeholder_round6_sweep.yaml")
    c = C.load(p, ["code.tree_root=%s" % _cfg.SI])
    ph = c.placeholders()
    assert any(k.startswith("nets.0") for k in ph) and any(k.startswith("cases") for k in ph)
    with pytest.raises(C.Refused):
        c.need(["nets.0.dir", "nets.0.weights_sha256", "protocols.P1.cases"], "same-state")


def test_schema_write_read(tmp_path):
    rows = [dict(campaign="c", kind="herm_vs_hermes", case="KHr_64", grid_n=64, N=80, dt=0.009586, step=5, t=None,
                 diff_S=1.0 / 3.0, ref_S=float("inf"), source="new")]
    p = str(tmp_path / "divergence.csv")
    SC.write(p, "divergence", rows)
    h, rs = SC.read(p)
    assert h == SC.header("divergence")
    r = dict(zip(h, rs[0]))
    assert r["diff_S"] == "3.3333333333e-01" and r["ref_S"] == "inf" and r["t"] == "" and r["step"] == "5"
    with pytest.raises(SC.SchemaError):
        SC.write(p, "divergence", [dict(rows[0], diff_S=None)])          # non-nullable
    with pytest.raises(SC.SchemaError):
        SC.write(p, "divergence", [dict(rows[0], bogus=1)])              # a column not in the schema
    b = SC.fmt(True, "bool", False), SC.fmt(False, "bool", False)
    assert b == ("True", "False")
    assert SC.fmt(float("nan"), "float", True) == ""                    # NaN is NA, never written


def test_schema_fields_and_override(tmp_path):
    h = SC.header("record_stats", fields=["rho", "E"])
    assert "rms_x[rho]" in h and "kurt_x[E]" in h and "rms_x[{field}]" not in h
    ov = tmp_path / "s6.json"
    ov.write_text(json.dumps({"divergence": [["kind", "str", False], ["diff_S", "float", False]]}))
    c = C.from_dict({"schema": {"override_file": str(ov)}})
    assert SC.header("divergence", c) == ["kind", "diff_S"]
