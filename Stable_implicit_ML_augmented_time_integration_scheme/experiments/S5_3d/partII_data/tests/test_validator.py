"""the validator on small synthetic tables: every check passes on a coherent campaign and names the failure when
an identity is broken (CPU)"""
import os

import _cfg  # noqa: F401  (puts the package on sys.path)
from p2d import config as C
from p2d import schema as SC
from p2d import validate as VD

CFG = C.from_dict({"validate": {"children_per_rejection": 2, "replay_variant": "HERM",
                                "racc_variants": ["Aitken"], "verdict_words": ["better", "worse"]},
                   "protocols": {"P7": {"m_max": 8}}})
ID = dict(campaign="t", run_id="r1", case="KHr_64", grid_n=4, variant="HERM")


def _base():
    runs = [dict(ID, method="HERM", N=2, dt=0.1, completed=True, n_full_attempted=2, n_full_accepted=1, n_rejected=1,
                 source="new")]
    steps = [dict(ID, step=0, t_from=0.0, t=0.1, dt=0.1, fell_back=True, n_full_attempted=1, n_full_accepted=0,
                  n_full_rejected=1, npass_full=3, n_pieces=4, n_pieces_rejected=1, npass_pieces=20, source="new"),
             dict(ID, step=1, t_from=0.1, t=0.2, dt=0.1, fell_back=False, n_full_attempted=1, n_full_accepted=1,
                  n_full_rejected=0, npass_full=4, n_pieces=0, n_pieces_rejected=0, npass_pieces=0, source="new")]
    att = dict(ID, rule="R-std", stop_mode="standard", shadow=False, step=0, attempt_id="a0", t_from=0.0, dt=0.1,
               nu_n=1.5, eps_n=4.5e-10, accepted=False, npass=3, q_ref_reject=1.2, cos_ref_reject=0.9, source="new")
    sh = dict(att, shadow=True, attempt_id="a0s", replay_identical=True)
    acc = dict(att, step=1, attempt_id="a1", accepted=True, npass=4, q_ref_reject=None, cos_ref_reject=None,
               d_over_D_acc=1.0)
    fl = dict(acc, shadow=True, attempt_id="a1f", stop_mode="floor_only", eps_min=3e-13, variant="HERMES")
    passes = [dict(ID, variant="HERMES@floor", rule="R-std", shadow=True, step=1, attempt_id="a1f", piece="full",
                   depth=0, h_over_dt=1.0, k=0, nu=1.5, d_S=1e-5, D_S=1e-5, c_S=0.0, corr_on=False, source="new")]
    svd = [dict(ID, step=0, attempt_id="a0", k_reject=2, m=3, index=j, sigma=s, source="new")
           for j, s in enumerate([1.5, 0.8, 0.1])]
    shells = [dict(ID, step=0, attempt_id="a0", k=0, s=s, E_e=1.0, E_d=2.0, E_c=0.0, source="new") for s in range(3)]
    ee = [dict(campaign="t", case="KHr_64", family="3d", variant="HERM", norm="scheme norm", eps_target=1e-8, C=10.0,
               rule="pareto_point", all_runs_below_target=False, rule_bracket_superseded="superseded:no_run", n_runs=1,
               source="new"),
          dict(campaign="t", case="KHr_64", family="3d", variant="HERM", norm="scheme norm", eps_target=1e-10, C=None,
               rule="extrap_none", all_runs_below_target=False, rule_bracket_superseded="superseded:no_run", n_runs=1,
               source="new")]
    sc = [dict(campaign="t", check="p2_bit_identity_20", passed=True, source="new")]
    return dict(runs=runs, steps=steps, attempts=[att, sh, acc, fl], passes=passes, svd=svd, shells=shells,
                equal_error=ee, selfcheck=sc)


def _write(d, T):
    for t, rows in T.items():
        SC.write(os.path.join(d, t + ".csv"), t, rows)


def _status(rep, name):
    return [s for n, s, _d in rep.items if n == name]


def test_coherent_campaign_passes(tmp_path):
    _write(str(tmp_path), _base())
    rep = VD.write(CFG, str(tmp_path))
    assert rep.ok(), rep.text()
    for n in ("steps_ident", "runs_ident", "attempts", "ref_reject", "shadow_ident", "bit_identity", "equal_error",
              "svd", "shells", "ids", "source", "words"):
        assert "PASS" in _status(rep, n), (n, rep.text())
    assert os.path.exists(tmp_path / "validate.txt")


def test_each_break_is_named(tmp_path):
    cases = {
        "steps_ident": lambda T: T["steps"][0].update(n_pieces=3),
        "runs_ident": lambda T: T["runs"][0].update(n_rejected=2),
        "shadow_ident": lambda T: T["attempts"][1].update(replay_identical=False),
        "bit_identity": lambda T: T["selfcheck"][0].update(passed=False),
        "attempts": lambda T: T["passes"][0].update(variant="HERMES"),
        "ref_reject": lambda T: T["attempts"][0].update(q_ref_reject=None),
        "equal_error": lambda T: T["equal_error"][1].update(C=5.0),
        "svd": lambda T: T["svd"][2].update(sigma=2.0),
        "shells": lambda T: T["shells"].pop(),
        "ids": lambda T: T["steps"][0].update(run_id="nope"),
        "source": lambda T: T["runs"][0].update(source="old"),
        "words": lambda T: T["runs"][0].update(status="better_run"),
    }
    for name, brk in cases.items():
        d = tmp_path / name
        d.mkdir()
        T = _base()
        brk(T)
        _write(str(d), T)
        rep = VD.run(CFG, str(d))
        assert "FAIL" in _status(rep, name), (name, rep.text())


def test_header_and_types(tmp_path):
    _write(str(tmp_path), _base())
    p = tmp_path / "runs.csv"
    txt = p.read_text().splitlines()
    p.write_text("\n".join([txt[0].replace("variant", "arm")] + txt[1:]) + "\n")
    rep = VD.run(CFG, str(tmp_path))
    assert "FAIL" in _status(rep, "header")
    _write(str(tmp_path), _base())
    p.write_text(p.read_text().replace("1.0000000000e-01", "0.1"))
    rep = VD.run(CFG, str(tmp_path))
    assert "FAIL" in _status(rep, "types")
