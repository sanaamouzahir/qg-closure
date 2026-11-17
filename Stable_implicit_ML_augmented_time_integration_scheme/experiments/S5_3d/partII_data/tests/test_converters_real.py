"""the converters on small samples of the REAL laptop records (read only; skipped when absent): the 16 Nov
work-precision runs (D1, D9, D10) and the round-5 / round-2 selection logs (D14); then schema + validator"""
import os

import pytest

import _cfg
from p2d import converters as CV
from p2d import schema as SC
from p2d import stages as ST
from p2d import validate as VD

pytestmark = pytest.mark.skipif(not _cfg.have_laptop(), reason="laptop records (ORCD runs) not present")


def _pricer(c, case):
    from p2d import wiring
    from p2d.pricing import Pricer
    wiring.setup_paths(c)
    return Pricer(c, case)


def test_convert_one_herm_run(tmp_path):
    c = _cfg.cfg(str(tmp_path))
    pr = _pricer(c, "KHr_64")
    d = os.path.join(_cfg.WP16, "solver", "HERM", "KHr_64", "N0080", "plain")
    rf = CV.RunFolder(d)
    ra = CV.runs_all_rows(os.path.join(_cfg.WP16, "report", "runs_all.csv"))
    head = [CV._f(r["C_headline"]) for r in ra if r["case"] == "KHr_64" and r["arm"] == "HERM" and r["N"] == "80"][0]
    ids = dict(campaign="t", case="KHr_64", grid_n=64)
    run, steps, passes = CV.convert_run(rf, ids, pr, "HERM", "HERM", headline=head, max_passes=400,
                                        source="converted:%s" % d)
    assert run["C_total"] == head and run["n_steps"] == len(rf.steps) == 77
    assert run["n_full_attempted"] == run["n_full_accepted"] + run["n_rejected"]
    # the steps of the halves fallback: children = 2 x (rejected full attempt + rejected pieces)
    for s in steps:
        assert s["n_full_attempted"] == s["n_full_accepted"] + s["n_full_rejected"]
        if s["fell_back"]:
            assert s["n_pieces"] == 2 * (s["n_full_rejected"] + s["n_pieces_rejected"]), s
    s0 = steps[0]
    assert s0["fell_back"] and abs(s0["q_reject"] - 1.378571888855239) < 1e-15        # the rejecting q of step 0
    assert passes and passes[0]["piece"] == "full" and passes[0]["d_S"] == 2.0463942499029333e-05
    assert all(p["C_pass"] is not None and p["C_pass"] >= 0 for p in passes)
    # the per-pass V2 prices add up to the solve's: step 0's full attempt (4 passes)
    full0 = [p for p in passes if p["step"] == 0 and p["piece"] == "full"]
    sv = [s for s in rf.solves if s["step"] == "0" and s["kind"] == "full"][0]
    c_solve = pr.price(CV._jl(sv["ledger"]), 80)["C"]
    assert abs(sum(p["C_pass"] for p in full0) - c_solve) < 1e-9 * c_solve
    for t, rows in (("runs", [run]), ("steps", steps), ("passes", passes)):
        SC.write(str(tmp_path / ("%s.csv" % t)), t, rows)


def test_convert_wp16_stage_and_validate(tmp_path):
    c = _cfg.cfg(str(tmp_path), ["converters.wp16.max_passes_per_run=300", "converters.wp16.cases=[\"KHr_64\"]"])
    ctx = ST.Ctx(c)
    assert ST.convert_wp16(ctx) == 0
    for t in ("runs", "steps", "passes", "equal_error"):
        assert os.path.exists(os.path.join(ctx.camp, "parts", "convert_wp16", t + ".csv")), t
    c2 = _cfg.cfg(str(tmp_path), ["assemble.stage_order=[\"convert_wp16\"]"])
    ctx2 = ST.Ctx(c2)
    assert ST.assemble(ctx2) == 0
    h, rows = SC.read(os.path.join(ctx.camp, "runs.csv"))
    R = [dict(zip(h, r)) for r in rows]
    herm = [r for r in R if r["variant"] == "HERM"]
    assert len(herm) == 7 and all(r["source"].startswith("converted:") for r in R)
    arms = set(r["variant"] for r in R)
    assert {"HERM", "HERMES", "ARK3 warm", "ARK4 warm", "RK4 cold"} <= arms
    rep = VD.write(c2, ctx.camp, ctx.fields())
    txt = open(os.path.join(ctx.camp, "validate.txt")).read()
    assert rep.ok(), txt
    h, rows = SC.read(os.path.join(ctx.camp, "equal_error.csv"))
    E = [dict(zip(h, r)) for r in rows]
    he = [e for e in E if e["variant"] == "HERM" and e["norm"] == "scheme norm" and e["eps_target"] == "1.0000000000e-08"]
    assert he and he[0]["rule"] in ("pareto_interp", "pareto_point")
    # the 16 Nov envelope (wp_report6) for HERM KH 1e-8 in the scheme norm: 14,955 f per the coordinator note
    # (interpolated on the front); ours must agree with the production envelope file
    import csv
    env = list(csv.DictReader(open(os.path.join(_cfg.WP16, "report", "equal_error_envelope.csv"))))
    prod = [r for r in env if r["case"] == "KHr_64" and r["norm"] == "scheme norm" and r["other"] == "HERM"
            and abs(float(r["eps_target"]) - 1e-8) < 1e-20]
    if prod and prod[0]["C_other"]:
        assert abs(float(he[0]["C"]) - float(prod[0]["C_other"])) < 1e-6 * float(prod[0]["C_other"])


def test_checkpoints_converters(tmp_path):
    rows = CV.checkpoints_from_selection(os.path.join(_cfg.R5, "select", "selection.csv"), "5",
                                         os.path.join(_cfg.R5, "train"))
    assert len(rows) == 12 and sum(r["selected"] for r in rows) == 3
    b = [r for r in rows if r["ckpt"] == "b8x64_ep20"][0]
    assert b["net_sha256"] == "6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364"
    r2 = CV.checkpoints_from_train_csv(os.path.join(_cfg.R2, "report", "train.csv"), "2")
    assert r2 and all(r["S_theta"] is None for r in r2)
    SC.write(str(tmp_path / "checkpoints.csv"), "checkpoints", rows + r2)
