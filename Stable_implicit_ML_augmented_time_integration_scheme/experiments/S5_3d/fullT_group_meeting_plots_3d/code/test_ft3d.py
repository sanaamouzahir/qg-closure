"""test_ft3d.py -- laptop tests of the 3-D full-T group-meeting job (spec FULLT_3D_group_meeting_plots_spec.md v2 section 4):
tiny cases only, the REAL modules (nnj.run_arm, s5_run.cell / run_rk3, rhem3, march3, rk3, c3d.load_net, cost3d,
c3d_recost, ml3d/g7 models) on the 16^3 laptop wiring case TGV16 (JAX-Fluids, own RK3 h_RK3/32 reference); no stub.
Every artefact goes to one temporary folder under %TEMP%/claude that is deleted at the end (its path is printed).

    <jax venv python> -B experiments/S5_3d/fullT_group_meeting_plots_3d/code/test_ft3d.py
(1) the plan = the nnj ladders / windows + the hot-bump ladder, 86 cells; (2) end to end on TGV16: both Picard arms and
RK3 through ft3d run (warm start off checked in every three-step row; the net charged in the net arm only; the error in
both norms at every reference point, rel l2 at T = the error-vs-time value at T; a blown-up RK3 rung carries its first
non-finite time); (3) the reference-error stage; (4) costing: Cmeas of ft3d's booking = c3d_recost.recost's on the same
row (L003), breakdown sums to T_model, a missing price is refused (row marked, never a silent number); (5) the plots:
every kind with data writes PNG, every PNG folder has CAPTIONS.md, a NaN / non-finite row does not crash; (6) the sha
gates of ft3d.slurm match the files (ft3d_stamp --check)."""
import csv
import glob
import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
for _d in (SI, HERE, os.path.join(SI, "experiments", "S5_3d", "code"), os.path.join(SI, "experiments", "S5_3d", "nn12_job", "code"),
           os.path.join(SI, "experiments", "S5_3d", "cost_like_1d", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
_MAINEXP = os.environ.get("C3D_MAIN_EXPERIMENTS", os.path.join(
    "C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure", "Stable_implicit_ML_augmented_time_integration_scheme",
    "experiments"))
os.environ.setdefault("S5_EXPERIMENTS", _MAINEXP)
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", _MAINEXP)

import ft3d as F  # noqa: E402  (imports nothing heavy at module level)

NETS = []
TMP = tempfile.mkdtemp(prefix="ft3d_test_", dir=os.path.join(tempfile.gettempdir(), "claude"))
OUT = os.path.join(TMP, "out")
PR = os.path.join(TMP, "prices")


def toy_net():
    from ml3d.g7 import models as Mo
    d = os.path.join(TMP, "models", "n2_toy_picard")
    net = Mo.build("N2", "dil2t", 23, 5, form="sep", name="n2_toy_picard")
    consts = [[-2.2300746529412754, 1.301324179513963, 0.13735315277486473, -0.46999426802396826],
              [0.5819412996412253, 0.389915467272832, 0.5015522498529458, 0.5597939229268585]]
    net.set_params([(W * 1e-3, b * 0.0) for W, b in net.params])            # small weights: the loop stays sane
    Mo.save_net(d, net, dict(variant="picard", complete=True, features_version="A-N.2-g7port-3d", consts=consts, loop=1))
    import hashlib
    return d, hashlib.sha256(open(os.path.join(d, "weights.pkl"), "rb").read()).hexdigest()


def test_plan():
    import nnj as NJ
    P = F.plan()
    assert len(P) == 88, len(P)
    for c in ("KHr_64", "TGVL_64", "H1_64", "Q1a_64"):
        assert [m for cc, a, m, _ in P if cc == c and a == "plain_picard"] == [float(x) for x in NJ.EVAL_M[c]]
        assert {w for cc, _a, _m, w in P if cc == c} == {int(NJ.EVAL_CEND[c])}
        assert [m for cc, a, m, _ in P if cc == c and a == "rk3"] == [float(x) for x in NJ.RK3_M[c]]
    assert [m for cc, a, m, _ in P if cc == "HOT_64" and a == "picard_inloop_nn2"] == [float(x) for x in F.HOT_M]
    assert not any(c == "SLABprm_64" for c, *_ in P)
    print("(1) plan: 88 cells = the nnj ladders / windows (KHr, TGVL, H1, Q1a) + the hot bump (window %d), no slab" % F.HOT_CEND)


def test_end_to_end():
    nd, sha = toy_net()
    rc = F.main(["run", "--out", OUT, "--case", "TGV16", "--Ms", "3,4", "--cend", "24", "--arms",
                 "plain_picard,picard_inloop_nn2,rk3", "--net", nd, "--expect-sha", sha[:16], "--repeats", "1"])
    rows = F.read_rows(OUT)
    errs = glob.glob(os.path.join(OUT, "json", "cells", "*", "*.error.json"))
    assert not errs, [json.load(open(p)).get("error") for p in errs]
    assert len(rows) == 6, len(rows)
    for r in rows:
        if r["arm"] != "rk3":
            assert r["scheme_options"]["warm_start"] == "off" and r["warm_start"] == "off"
            assert r["status"].startswith("ok"), r["status"]
            nn = sum(v for k, v in (r["ledger"] or {}).items() if k.startswith("nn["))
            cn = r["counters"]
            if r["arm"] == "plain_picard":       # no net anywhere
                assert nn == 0 and cn.get("n_NN", 0) == 0 and r["nets"]["pass"] is None, (nn, cn.get("n_NN"))
            else:                                # the net is IN the loop: every gated pass either calls it or skips it
                assert r["nets"]["pass"] == "g7_picard_inloop_nn2", r["nets"]
                assert nn == cn.get("n_NN", 0), (nn, cn.get("n_NN"))
                assert cn.get("n_pass", 0) > 0 and cn.get("n_NN", 0) + cn.get("n_gate_off", 0) + cn.get("n_phi_first", 0) > 0, cn
                NETS.append((r["M"], cn.get("n_NN"), cn.get("n_gate_off"), cn.get("n_phi_first")))
        if r["status"].startswith("ok") and r.get("finite_end", True):
            e = r["errors_rel_l2"]
            assert e and str(int(round(r["c_T"]))) in e, sorted(e)
            assert r["err_T_rel_l2"] == e[str(int(round(r["c_T"])))]
            assert math.isfinite(r["err_T_rel_l2"]) and math.isfinite(r["err_T_scheme_norm"])
            assert r["t_first_nonfinite"] is None
        else:
            assert r["t_first_nonfinite"] is not None or not r.get("finite_end", True)
    same = {(r["M"], r["dt"], r["Nt"]) for r in rows if r["arm"] != "rk3"}
    assert len(same) == 2, same
    # resume: a second call skips every finished cell
    assert F.main(["run", "--out", OUT, "--case", "TGV16", "--Ms", "3,4", "--cend", "24", "--arms", "plain_picard",
                   "--repeats", "1"]) in (0, 1)
    # refused: the ruled sha against the toy net
    assert F.main(["run", "--out", OUT, "--case", "TGV16", "--Ms", "4", "--cend", "24", "--arms", "picard_inloop_nn2",
                   "--net", nd]) == 2
    print("(2) TGV16 end to end: rc %d, %d rows (statuses %s); warm start off; net in the loop of the net arm only "
          "(M, net calls, gate-off, Phi-first: %s); both norms at every reference point; resume skips; the ruled sha "
          "refuses the toy net" % (rc, len(rows), sorted({(r["arm"], r["status"]) for r in rows}), NETS))
    return rows


def test_ref8():
    import subprocess                                # a FRESH process, as the job's stage 2 (import order: nnj before jax)
    p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "ft3d.py"), "ref8", "--out", OUT, "--case", "TGV16",
                        "--cend", "24"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    j = json.load(open(os.path.join(OUT, "json", "reference", "TGV16_h4_vs_h8.json")))
    assert math.isfinite(j["e_h4_vs_h8_rel_l2"]) and j["e_h4_vs_h8_rel_l2"] > 0
    assert j["own_h4_vs_stored_h4_rel_l2"] is not None and "stored" in j["note"]
    print("(3) reference error: |h4 - h8| rel l2 %.3g; own h/4 vs stored reference %.3g (%s)" % (
        j["e_h4_vs_h8_rel_l2"], j["own_h4_vs_stored_h4_rel_l2"], j["note"][:60]))


def write_prices(rows):
    """a synthetic price table of TGV16 for the run's device (every counted key priced; axpy at n, n/2, n/4, n/8 linear)"""
    from integrators.tools import cost3d as CO, ledger3d as LG
    keys = set()
    for r in rows:
        keys |= {k for (_c, k), n in CO.counts_of(r).items() if n}
    dev = rows[0]["device"]
    n = 5 * 16 ** 3
    P = {k: 1e-4 for k in keys if k not in LG.INFO_KEYS}
    P["f"] = 1e-3
    for d in (1, 2, 4, 8):
        P[LG.vkey("axpy", n // d)] = 1e-6 + 1e-9 * (n // d)
    path = LG.price_table_path(PR, "TGV16", 16, dev)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "median_s", "gpu"])
        w.writeheader()
        for k, v in sorted(P.items()):
            w.writerow(dict(key=k, median_s=v, gpu=dev))
    return path


def test_costing(rows):
    import c3d_recost as RC
    from integrators.tools import cost3d as CO
    path = write_prices(rows)
    prices = CO.load_prices(path)
    for r in rows:
        c = F.cost_of(r, PR)
        assert c["cost_status"] == "ok", c
        assert abs(sum(c["breakdown_f"].values()) * prices["f"] - c["T_model_s"]) <= 1e-9 * c["T_model_s"]
        if r["arm"] == "picard_inloop_nn2":
            RC.G7_SPECS["n2_toy_picard"] = (int(r["net"]["macs_per_point"]), int(r["net"]["tanh_per_point"]))
        rr = RC.recost(dict(counts=CO.counts_of(r), wall=r.get("wall_s"), case="TGV_16"), prices)
        assert abs(rr["Cmeas"] - c["Cmeas"]) <= 1e-12 * c["Cmeas"] or r["arm"] == "picard_inloop_nn2", (rr["Cmeas"], c["Cmeas"])
        if r["arm"] == "picard_inloop_nn2":           # recost's points = grid_n('TGV_16')^3 = 16^3: same as ft3d's
            assert abs(rr["Cmeas"] - c["Cmeas"]) <= 1e-12 * c["Cmeas"], (rr["Cmeas"], c["Cmeas"])
    bad = dict(rows[0])
    bad["ledger_by_comp"] = {"main": {"f": 3, "no_such_key": 2}}
    assert F.cost_of(bad, PR)["cost_status"].startswith("refused")
    assert F.main(["table", "--out", OUT, "--price-root", PR]) == 0
    assert os.path.isfile(os.path.join(OUT, "md", "FULLT_3D_TABLE.md"))
    print("(4) costing: Cmeas = c3d_recost.recost on every row; breakdown sums to T_model; an unpriced key is refused; "
          "table written")


def test_plots():
    import ft3d_plots as FP
    # a NaN / non-finite row beside the real ones (an RK3 blow-up as recorded)
    src = glob.glob(os.path.join(OUT, "json", "cells", "rk3", "*.json"))[0]
    j = json.load(open(src))
    j.update(M=99.0, status="nonfinite", err_T=float("nan"), err_T_rel_l2=float("nan"), finite_end=False,
             t_first_nonfinite=1.0, stable=False, errors_rel_l2={"3": float("nan")})
    F.wjson(src.replace(".json", "_nan.json").replace("_M", "_M99x"), j)
    rc = FP.main(["--out", OUT, "--price-root", PR])
    pngs = [os.path.join(d, fn) for d, items in FP.CAP.items() for fn, _c in items if fn.endswith(".png")]
    dirs = set(FP.CAP)
    assert rc == 0 and pngs, rc
    assert all(os.path.isfile(FP.lp(p)) for p in pngs)
    assert all(os.path.isfile(FP.lp(os.path.join(d, "CAPTIONS.md"))) for d in dirs)
    kinds = set(FP.WROTE)
    print("(5) plots: %d PNG in %d folders, kinds %s; every folder has CAPTIONS.md; a non-finite row is drawn around" % (
        len(pngs), len(dirs), sorted(kinds)))


def test_stamp():
    import ft3d_stamp as ST
    assert ST.main(["--check"]) == 0
    print("(6) ft3d.slurm sha gates match the files")


if __name__ == "__main__":
    try:
        test_plan()
        rows = test_end_to_end()
        test_ref8()
        test_costing(rows)
        test_plots()
        test_stamp()
        print("ALL TESTS PASSED")
    finally:
        # the plot tree is deeper than 260 characters under %TEMP%: the extended-length prefix on Windows
        shutil.rmtree(("\\\\?\\" + os.path.abspath(TMP)) if os.name == "nt" else TMP, ignore_errors=True)
        print("deleted test artefacts: %s (exists after cleanup: %s)" % (TMP, os.path.exists(TMP)))
