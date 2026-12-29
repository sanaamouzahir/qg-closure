"""pure-python tests of s8_locked_pf / s8_locked (no jax): partial fractions, predictors, grid sizes, switches-off import.
python -B -m pytest -q test_s8_locked.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def test_pf_all():
    import s8_locked_pf as PF
    res = PF.check_all()
    assert res["ok"], [r["why"] for r in res["members"]] + [res["predictor"]["why"]]
    assert res["worst_rel"] <= 1e-13
    assert res["predictor"]["herm31_equals_locked"]
    assert res["predictor"]["herm62_exact"]["ok"]


def test_pass_atoms_sum_to_step_equation():
    """sum over the pass atoms at u = f = J = 1 (all levels) equals (P + sum EW (1 - X) + sum EWd (1 - X)) / E exactly"""
    from fractions import Fraction as F
    import s8_locked_pf as PF
    for name in PF.MEMBERS:
        m = PF.member(name)
        X = F(-3, 7)
        h = F(1)
        tot = sum(PF.CF.pval(num, X) for num in PF.context_atoms(name, "pass").values())
        want = PF.CF.pval(m["P"], X) + sum(PF.CF.pval(q, X) * (1 - X) for q in m["EW"].values()) + \
            sum(PF.CF.pval(q, X) * (1 - X) for q in m["EWd"].values())
        assert tot == want, name
        del h


def test_grid_sizes():
    import s8_locked as SL
    G = SL.grid()
    n = {}
    for x in G:
        n[x["block"]] = n.get(x["block"], 0) + 1
    assert n == {"G4": 60, "G5": 57, "G6": 5}
    assert not any(x["block"] == "G5" and x["scheme"] == "HERM31" and x["rules"] == "RL" and x["case"] != "K4" for x in G)
    assert sum(1 for x in G if x["scheme"] == "HERM62") == 24


def test_switch_off_import_side_effect_free():
    os.environ.pop("S8_LOCKED", None)
    import importlib
    import s8_stage3 as S3
    before = {k: id(v) for k, v in vars(S3).items()}
    import s8_locked as SL
    importlib.reload(SL)
    assert not SL.ENABLE
    after = {k: id(v) for k, v in vars(S3).items()}
    assert before == after
