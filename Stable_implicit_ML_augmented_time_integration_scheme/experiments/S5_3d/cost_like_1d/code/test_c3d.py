"""test_c3d.py -- laptop tests of the 3-D cost study (spec experiments/S5_3d/spec/COST_3D_like_1D_spec.md v1, section 5):
tiny toys only, against the REAL modules (integrators/scheme/rhem3.py, march3, baseline rk3 / ark3, tools ledger3d /
cost3d, ml3d/g7 models / features / data, ml3d/toy3d on a 4^3 toy; no stub).  Every artefact goes to a temporary folder
that is deleted at the end (the list is printed).

    <jax venv python> -B experiments/S5_3d/cost_like_1d/code/test_c3d.py        (from any directory)
Tests: (1) the 1-D core is the 1-D file, byte for byte; (2) cumulative-cost identity, break-even finder (exists / not
exists / exactly equal), NaN safety (L016); (3) the cost convention: feature-build exclusion (feat component, feat[...]
keys, the net's kappa), bookkeeping exclusion, net forward at the arithmetic price, unit consistency f vs wall
(Cmeas price_f = T_model, coverage), coverage refusal; (4) competitor per-step accounting (RK3, ARK3 on the toy);
(5) the counted Picard / Picard + NN2 pass = the production g7 pass, key by key (ledger snapshots of the real loop);
(6) end to end on the toy: select -> measure (every check) -> report (identity, tables, figures); (7) ARK3 is refused
inside a Slurm job without the ruling flag."""
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
for _d in (SI, HERE, os.path.join(SI, "experiments", "S5_3d", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
# the experiments tree the job scripts export (S5_EXPERIMENTS = $MAIN/experiments on ORCD): here the laptop main tree, read
# only (the worktree is sparse: the E31 runner that s5_run preloads at import needs the E19 / E26 / E27 code)
_MAINEXP = os.environ.get("C3D_MAIN_EXPERIMENTS", os.path.join(
    "C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure", "Stable_implicit_ML_augmented_time_integration_scheme",
    "experiments"))
os.environ.setdefault("S5_EXPERIMENTS", _MAINEXP)
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", _MAINEXP)
import numpy as np  # noqa: E402

import breakeven_core as BC  # noqa: E402
import c3d as C  # noqa: E402
import c3d_gaps as GP  # noqa: E402  (imports nnj -> s5_run before jax)
import c3d_recost as RC  # noqa: E402

TMP = tempfile.mkdtemp(prefix="c3d_test_", dir=os.path.join(tempfile.gettempdir(), "claude"))   # a deletable folder
MADE = []
HOI_1D = os.environ.get("C3D_HOI_1D", r"C:\Users\mouza\Downloads\qg-closure\HighOrderIntegration_18oct_v2\HighOrderIntegration"
                                      r"\HighOrderIntegration\ml\nn2_1d_cost_breakeven\breakeven_core.py")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------------------------------------ (1)
def test_core_verbatim():
    pin = {}
    for ln in open(os.path.join(os.path.dirname(HERE), "REUSED_1D.sha256")):
        p = ln.split()
        if len(p) == 2 and not ln.startswith("#"):
            pin[p[1]] = p[0]
    assert sha(os.path.join(HERE, "breakeven_core.py")) == pin["breakeven_core.py"], "the copy changed"
    if os.path.exists(HOI_1D):
        assert sha(HOI_1D) == pin["breakeven_core.py"], "the 1-D file changed since the copy"
        print("(1) breakeven_core.py = the 1-D file byte for byte (sha256 %s)" % pin["breakeven_core.py"][:16])
    else:
        print("(1) breakeven_core.py = the pinned sha256 (1-D file not on this machine)")


# ------------------------------------------------------------------------------------------------ (2)
def test_core_identities():
    c0, c = 2.0, [1.0, 1.5, 0.5]
    Cc = BC.cumulative(c0, c)
    assert Cc == [0.0, 3.0, 4.5, 5.0]
    assert BC.identity_ok(Cc, c0, c, 2, 4.5) and not BC.identity_ok(Cc, c0, c, 2, 4.6)
    # break-even: exists (Newton cheaper per pass), not (one Newton pass costs more), exactly equal (tie)
    b = BC.breakeven(BC.cumulative(1.0, [1.0, 1.0, 1.0]), 2.5)
    assert b["exists"] and abs(b["n_star"] - 1.5) < 1e-15 and not b["tie"], b
    b = BC.breakeven(BC.cumulative(5.0, [1.0, 1.0]), 2.0)
    assert b["exists"] is False, b
    b = BC.breakeven(BC.cumulative(1.0, [1.0, 1.0, 1.0]), 3.0)
    assert b["exists"] and b["tie"] and b["n_star"] == 2.0, b
    # NaN safety (L016): never an exception, never a silent number
    b = BC.breakeven([0.0, float("nan"), 3.0], 2.0)
    assert b["exists"] is None and "not finite" in b["reason"]
    assert BC.k_conv([1.0, float("nan"), 0.1], 0.5) == 2
    assert math.isnan(BC.mean_min_max([1.0, float("nan")])[0])
    qm, rmax, _ = C.q_map_of([[1.0, 0.5, float("nan"), 0.1], [float("nan")], []])
    assert abs(qm - 0.5) < 1e-15 and rmax == 0.5, (qm, rmax)
    rows = [dict(err=float("inf"), cost=1.0, stable=False, dt=1.0), dict(err=1e-3, cost=4.0, stable=True, dt=0.5),
            dict(err=1e-5, cost=16.0, stable=True, dt=0.25)]
    v, how = C.cost_at_ladder(rows, 1e-4)
    assert how == "interp" and abs(v - 8.0) < 1e-9, (v, how)       # log-log midpoint of (1e-3, 4) and (1e-5, 16)
    assert math.isnan(C.cost_at_ladder(rows, 1e-9)[0])
    assert math.isnan(C.cost_at_ladder([dict(err=float("nan"), cost=1.0, stable=True, dt=1.0)], 1.0)[0])
    print("(2) cumulative identity, break-even exists / not / tie, NaN safety: ok")


# ------------------------------------------------------------------------------------------------ (3)
def _prices():
    return {"f": 1e-3, "jv": 2e-3, "hv": 4e-3, "L_apply": 5e-4, "L_form[3d]": 1e-3, "solve_r": 1e-4, "solve_c": 2e-4,
            "gmres_it_r": 5e-4, "gmres_it_c": 1e-3, "solve_setup_r": 1e-4, "solve_setup_c": 2e-4, "kappa": 3e-4,
            "speed": 3e-4, "admissible": 1e-5, "dL_apply": 2e-3, "feat[pass_channels_g7]": 7e-3,
            "axpy[n=320]": 1e-5 + 320e-8, "axpy[n=160]": 1e-5 + 160e-8, "axpy[n=80]": 1e-5 + 80e-8,
            "axpy[n=40]": 1e-5 + 40e-8, "scale[n=320]": 1e-5, "vop[n=320]": 1e-5, "norm[n=320]": 2e-5,
            "dot[n=320]": 2e-5, "nn[n2_toy]": 9e-3}


def test_cost_convention():
    from integrators.tools import cost3d as CO
    P = _prices()
    specs = {"nn[n2_toy]": dict(macs_per_point=540, tanh_per_point=4, points=64)}
    cnt = {("pass", "f"): 1, ("pass", "jv"): 1, ("einv", "solve_r"): 1, ("einv", "gmres_it_r"): 7,
           ("einv", "vcycle_r"): 7, ("pass", "axpy[n=320]"): 5, ("netpass", "nn[n2_toy]"): 1,
           ("netpass", "scale[n=320]"): 1, ("feat", "feat[pass_channels_g7]"): 1, ("feat", "kappa"): 1,
           ("feat", "norm[n=320]"): 3, ("bk", "norm[n=320]"): 2, ("bk", "axpy[n=320]"): 2, ("pass", "feat[x]"): 1}
    r = CO.cost_fields(cnt, dict(P, **{"feat[x]": 1.0}), wall=0.05, nn_specs=specs)
    b = 1e-8                                              # the axpy slope of the table (s per entry)
    nn = (540 + 4) * 64 * b
    kept = 1e-3 + 2e-3 + 1e-4 + 7 * 5e-4 + 5 * (1e-5 + 320e-8) + nn + 1e-5
    assert abs(r["T_model"] - kept) <= 1e-15, (r["T_model"], kept)
    assert abs(r["Cmeas"] * P["f"] - r["T_model"]) <= 1e-15                      # f-equivalent vs seconds: one price
    assert abs(r["coverage"] - r["T_model"] / 0.05) <= 1e-15
    assert r["f_count"] == 1
    fx = (7e-3 + 3e-4 + 3 * 2e-5 + 1.0) / P["f"]
    assert abs(r["C_feat_excluded"] - fx) <= 1e-9, (r["C_feat_excluded"], fx)    # feat comp + feat[...] in any comp
    assert abs(r["C_bookkeeping_excluded"] - (2 * 2e-5 + 2 * (1e-5 + 320e-8)) / P["f"]) <= 1e-12
    assert abs(r["C_nn_arith"] - nn / P["f"]) <= 1e-15 and abs(r["C_nn_timed"] - 9e-3 / P["f"]) <= 1e-15
    try:
        CO.cost_fields({("pass", "hv_unpriced"): 1}, P)
        raise AssertionError("an unpriced kept key must be refused")
    except CO.PriceCoverageError:
        pass
    r2 = CO.cost_fields({("pass", "f"): 1, ("feat", "feat[nope]"): 1}, P)                # unpriced EXCLUDED key: listed
    assert r2["C_feat_excluded_unpriced"] == "feat[nope]" and r2["Cmeas"] == 1.0
    try:
        CO.cost_fields({("netpass", "nn[other]"): 1}, P, nn_specs=specs)
        raise AssertionError("a net key without a spec must be refused")
    except CO.PricingError:
        pass
    c = C.relabel_key({("netpass", "kappa"): 1, ("netpass", "nn[a]"): 1}, "kappa", "feat")
    assert c == {("feat", "kappa"): 1, ("netpass", "nn[a]"): 1}
    print("(3) cost convention: kept %.4g s = Cmeas x price(f); feature build (incl. kappa) %.4g f and bookkeeping "
          "excluded; net at arithmetic price %.3g s (timed %.3g s); unpriced kept key refused: ok" % (
              r["T_model"], r["C_feat_excluded"], nn, 9e-3))


# ------------------------------------------------------------------------------------------------ toy helpers
def toy_ctx(N=4, M=3.0, Nt=7):
    os.environ["C3D_TOY"] = json.dumps({"N": N, "M": [M], "Nt": Nt})
    return C.context("toy:toyA:0", None)


def toy_net(variant="picard"):
    from ml3d.g7 import models as Mo
    d = os.path.join(TMP, "models", "n2_toy_%s" % variant)
    net = Mo.build("N2", "dil2t", 23, 5, form="sep", name="n2_toy")
    consts = [[-2.2300746529412754, 1.301324179513963, 0.13735315277486473, -0.46999426802396826],
              [0.5819412996412253, 0.389915467272832, 0.5015522498529458, 0.5597939229268585]]   # the deployed picard net's
    P = [(W * 1e-3, b * 0.0) for W, b in net.params]                                           # small net: the loop stays sane
    net.set_params(P)
    Mo.save_net(d, net, dict(variant=variant, complete=True, features_version="A-N.2-g7port-3d", consts=consts, loop=0))
    MADE.append(d)
    return d


# ------------------------------------------------------------------------------------------------ (4)
def test_competitors():
    from integrators.baseline import rk3 as RK, ark3 as A3
    from integrators.tools import ledger3d as LG
    cx = toy_ctx()
    P = cx["prob"]
    led = LG.Ledger()
    RK.count_step(led, int(P.u0.size))
    tot = led.totals_by_key()
    assert tot["f"] == 3 and tot[LG.vkey("axpy", P.u0.size)] == 5 and tot[LG.vkey("scale", P.u0.size)] == 2, tot
    h = cx["dt"]
    uref, info = C.reference(cx, P.u0, 0.0, h, P.norm)
    assert info["n_sub"] == math.ceil(4 * h / cx["h_rk3"] - 1e-12) and info["e_ref_own"] >= 0.0
    rows = C.rk3_ladder(cx, P.u0, 0.0, h, uref, P.norm, lambda v: float(np.linalg.norm(np.ravel(v))))
    for r in rows:
        per = C.unck(r["counts_per_step"])
        assert sum(v for (c_, k), v in per.items() if k == "f") == 3, per
        tot = C.unck(r["counts"])
        assert sum(v for (c_, k), v in tot.items() if k == "f") == 3 * r["n_sub"], (r["n_sub"], tot)
        assert abs(r["wall"] - r["wall_per_step"] * r["n_sub"]) <= 1e-15
    s = A3.ARK3(P)
    s.step(P.u0, 0.0, h)
    t = s.led.totals_by_key()
    assert (t["f"], t["L_form[3d]"], t["L_apply"], t["solve_r"]) == (4, 1, 8, 3), t
    ra = C.ark3_ladder(cx, P.u0, 0.0, h, uref, P.norm, lambda v: float(np.linalg.norm(np.ravel(v))))
    for r in ra:
        tot = C.unck(r["counts"])
        assert sum(v for (c_, k), v in tot.items() if k == "solve_r") == 3 * r["n_sub"]
    print("(4) competitors: RK3 3 f / 5 axpy / 2 scale per step, ladder = n_sub x step (M %s -> n_sub %s); ARK3 4 f, 1 L "
          "form, 8 L applications, 3 real solves per step: ok" % ([r["M"] for r in rows], [r["n_sub"] for r in rows]))


# ------------------------------------------------------------------------------------------------ (5)
class SnapGrab(C.Grab):
    """the real g7 loop with a recorder that snapshots the scheme's ledger at every pass row"""

    def __init__(self, led):
        C.Grab.__init__(self, sel={0, 1, 2, 3, 4, 5, 6, 7})
        self.led, self.snaps = led, []

    def row(self, r):
        C.Grab.row(self, r)
        self.snaps.append((self.cur, self.att["attempt"] if self.att else None, int(r["k"]), dict(self.led.counts)))


def test_pass_counts_equal_production():
    from integrators.tools import ledger3d as LG
    for variant, net_dir in (("plain", None), ("net", toy_net())):
        cx = toy_ctx()
        net = C.load_net(net_dir)[0] if net_dir else None
        prod = C.make_scheme(cx, net)
        grab = SnapGrab(prod.led)
        prod.data_recorder = grab
        steps = {}
        C.march_with(cx, prod, grab, lambda i, S, Sn, sr, att: steps.__setitem__(i, (S, att)))
        n = int(cx["u0"].size)
        checked = 0
        for i, (S, att) in steps.items():
            if not att or len(att[0]["rows"]) < 3:
                continue
            rows = att[0]["rows"]
            sn = [x[3] for x in grab.snaps if x[0] == i and x[1] == att[0]["attempt"]][:len(rows)]
            msch = C.make_scheme(cx, net)
            CT = C.Counter(msch)
            setup, G = msch.hist_ops(S, cx["dt"])
            for k in range(len(rows) - 1):
                prod_d = {kk: v - sn[k].get(kk, 0) for kk, v in sn[k + 1].items() if v - sn[k].get(kk, 0)}
                # pass k's update + pass k+1's map: mine = c_P(u_(k+1)) (+ the net extra of pass k), the recorder's kappa
                # (one per row) removed from the production side
                _, d1, c = C.picard_pass(msch, CT, setup, G, rows[k + 1]["u"], n)
                called_k = net is not None and bool(rows[k]["net_on"]) and rows[k]["ent"].get("stop") != "phi_first"
                if called_k:
                    _, cn = C.net_extra(msch, CT, rows[k]["dup"], rows[k - 1]["dup"] if k > 0 else None, rows[k]["u"],
                                        S["u"], cx["dt"], rows[k]["q_in"], n)
                    c = C.add(c, cn)
                    c = C.add(c, C.gate_secant(n))     # computed at the top of pass k + 1 (inside this window)
                tp, tm = {}, {}
                for (c_, kk), v in prod_d.items():
                    if kk != "kappa":
                        tp[kk] = tp.get(kk, 0) + v
                for (c_, kk), v in c.items():
                    if kk != "kappa":
                        tm[kk] = tm.get(kk, 0) + v
                assert tp == tm, (variant, i, k, tp, tm)
                checked += 1
        assert checked >= 2, (variant, checked)
        print("(5) %s: the counted pass equals the production g7 pass key by key on %d pass pairs" % (variant, checked))


# ------------------------------------------------------------------------------------------------ (6)
def test_end_to_end_toy():
    import c3d_report as RP
    out = os.path.join(TMP, "run")
    MADE.append(out)
    os.environ["C3D_TOY"] = json.dumps({"N": 4, "M": [3.0], "Nt": 6})
    keep = (C.PICARD_PASSES, C.WALL_REPS, C.NEWTON_REPS, C.STEPS_PER_CELL)
    C.PICARD_PASSES, C.WALL_REPS, C.NEWTON_REPS, C.STEPS_PER_CELL = 12, 1, 1, 2
    try:
        assert C.main(["select", "--out", out, "--cell", "toy:toyA:0"]) == 0
        nd = toy_net()
        rc = C.main(["measure", "--out", out, "--cell", "toy:toyA:0", "--arm", "picard_net", "--net", nd, "--force",
                     "--allow-ark3"])
        assert rc == 0, rc
    finally:
        C.PICARD_PASSES, C.WALL_REPS, C.NEWTON_REPS, C.STEPS_PER_CELL = keep
    d = os.path.join(out, "json", C.CAMPAIGN, "picard_net", "items")
    items = [C.load(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".json")]
    assert items, os.listdir(d)
    for it in items:
        assert "skip" not in it, it.get("skip")
        bad = [k for k, v in it["checks"].items() if not v and k != "root_unique"]
        assert not bad, (it["step"], bad, it.get("map_relerr_max"), it.get("net_correction_relerr_max"))
        # feature build excluded: the net passes carry 'feat' charges (incl. kappa), plain passes none
        for c, called in zip(it["counts"]["c_PN"], it["series"]["picard_nn2"]["net_called"]):
            fk = [k for k in c if k.startswith("feat|")]
            assert bool(fk) == bool(called), (fk, called)
            if called:
                assert "feat|kappa" in c and not any(k.endswith("|kappa") and not k.startswith("feat|") for k in c)
    P = _prices()
    n = int(items[0]["n_vec"])
    for kk in list(P):
        if "[n=" in kk:
            del P[kk]
    for kind in ("axpy", "scale", "vop", "norm", "dot"):
        P["%s[n=%d]" % (kind, n)] = 1e-5 + n * 1e-8
    for div in (2, 4, 8):
        P["axpy[n=%d]" % (n // div)] = 1e-5 + (n // div) * 1e-8
    P["nn[n2_toy_picard]"] = 9e-3
    rc = RP.report(out, prices_for=lambda it: P)
    md = open(os.path.join(out, "md", C.CAMPAIGN, "BREAKEVEN_3D.md")).read()
    assert "identity" not in " ".join(r for r in md.splitlines() if r.startswith("| toy")), md[-2000:]
    rows = RP.collect(out, prices_for=lambda it: P)
    for r in rows:
        an = r["analysis"]
        for u in RP.UNITS:
            for m in RP.METHODS:
                assert an["units"][u][m]["identity_ok"], (u, m)
        # C(k_conv) on the curve == the table value (the consistency check of spec 2)
        k = an["units"]["f"]["picard_nn2"]["k_conv"]
        if k is not None:
            assert an["units"]["f"]["picard_nn2"]["C"][k] == an["units"]["f"]["picard_nn2"]["cost"]
    pngs = []
    for root, _, fs in os.walk(os.path.join(out, "png")):
        pngs += [f for f in fs if f.endswith(".png")]
    assert len(pngs) >= 4 and os.path.exists(os.path.join(out, "png", C.CAMPAIGN, "CAPTIONS.md")), pngs
    assert os.path.exists(os.path.join(out, "md", C.CAMPAIGN, "COST_AT_EQUAL_ERROR_3D.md"))
    print("(6) end to end on the 4^3 toy: select -> measure (%d steps, every check passes; root uniqueness reported) -> report "
          "(rc %d, %d figures, identity ok in 3 units)" % (len(items), rc, len(pngs)))
    for it in items:
        print("    step %d: roots distinct-converged %d, k Picard series %d, PN passes %d, Newton its %d, ARK3 rungs %d" % (
            it["step"], it["root_n_distinct_converged"], len(it["series"]["picard"]["e"]) - 1,
            len(it["series"]["picard_nn2"]["e"]) - 1, it["series"]["newton"]["iterations"],
            sum(1 for r in it["competitors"] if r["method"] == "ark3")))


# ------------------------------------------------------------------------------------------------ (7)
def test_ark3_refused_in_slurm():
    os.environ["SLURM_JOB_ID"] = "123"
    try:
        rc = C.main(["measure", "--out", TMP, "--cell", "toy:toyA:0", "--arm", "picard_net", "--net", TMP, "--allow-ark3"])
    finally:
        del os.environ["SLURM_JOB_ID"]
    assert rc == 2, rc
    print("(7) ARK3 refused inside a Slurm job without C3D_ARK3_RULED=1: ok")


# ------------------------------------------------------------------------------------------------ (8)
def test_real_contexts_16():
    """the two production context paths on the REAL JAX-Fluids stack at 16^3 (no march; each study price key evaluated
    once): s5_run.Case (the CPU smoke's TGV16) and ml3d/g7/data.make_case (a val family point at G7_N_GRID=16, tests
    only); every key the study adds is one the cost code prices"""
    from integrators.tools import ledger3d as LG
    os.environ["G7_N_GRID"] = "16"
    from ml3d.g7 import families as Fm
    nd = toy_net()
    kh = next(p for p, _f, _q in Fm.points("val") if p.startswith("KH"))
    MADE.append(os.path.join(TMP, "setup"))
    for cell in ("e31:TGV16:0", "fam:%s:r2" % kh):
        cx = C.context(cell, os.path.join(TMP, "setup"))
        assert cx["dt"] > 0 and cx["Nt"] >= 4 and cx["h_rk3"] > 0 and cx["N"] == 16, (cell, cx["dt"], cx["Nt"], cx["N"])
        assert hasattr(cx["fields"], "g") and len(cx["fields"].dx) == 3
        ex = C.price_extras(cx, [nd])
        for k, fn in ex.items():
            C._block(fn())
        want = {"dL_apply", "feat[pass_channels_g7]", "nn[n2_toy_picard]"} | {
            LG.vkey("axpy", int(cx["u0"].size) // d) for d in (2, 4, 8)}
        assert set(ex) == want, sorted(ex)
        print("(8) real context %s: dt %.4g, Nt %d, h_RK3 %.3g, N %d; %d study price keys evaluate" % (
            cell, cx["dt"], cx["Nt"], cx["h_rk3"], cx["N"], len(ex)))


# ------------------------------------------------------------------------------------------------ (9) recost from records
def test_recost_real_records():
    """the recost on REAL fetched records (laptop copies of nn12_job, read only): its kept-part model time with the
    timed net prices equals nn12_job's own T_model_s (nnj.price_cell: the same table, feature builds / kappa / speed
    excluded) to rounding, run by run (L003); and a synthetic g7port run folder (meta.json + steps.json.gz) is read,
    its steps' ledgers summed, its recorder flag set and its ramp wall kept apart"""
    import gzip
    root = os.path.join(_MAINEXP, "S5_3d", "nn12_job", "run_20261026")
    if not os.path.isdir(root):
        print("(9) SKIP: no nn12_job copy on this machine")
        return
    out = os.path.join(TMP, "recost")
    MADE.append(out)
    g7 = os.path.join(TMP, "pool")
    MADE.append(g7)
    d = os.path.join(g7, "n2_v3_3d_picard_loop1", "val", "KH_dU0.88_a0.032_k0.002143", "r2")
    os.makedirs(d)
    json.dump(dict(dt=0.00895, wall=10.0, finished=True, counters={"n_subfb": 1},
                   loop_net={"weights_sha256": "58901b3c"}), open(os.path.join(d, "meta.json"), "w"))
    steps = [dict(kind="start_ramp1d", wall_s=0.5),
             dict(kind="three_step", wall_s=1.0, ledger={"pass|f": 3, "einv|solve_r": 2, "einv|gmres_it_r": 7,
                                                        "einv|vcycle_r": 7, "main|kappa": 4, "netpass|nn[n2_v3_3d_picard]": 2}),
             dict(kind="three_step_substep_fallback", wall_s=2.0, ledger={"pass|f": 5, "main|L_form[3d]": 1})]
    with gzip.open(os.path.join(d, "steps.json.gz"), "wt") as fh:
        json.dump(steps, fh)
    runs = RC.read_cells([root]) + RC.read_g7port(g7)
    assert RC.grid_n("KHr_128") == 128 and RC.grid_n("KH_dU0.88_a0.032_k0.002143") == 64 and RC.grid_n("TGVL_64") == 64
    pr_roots = [os.path.join(root, "prices")]
    n_cmp = 0
    for r in runs:
        pr, path, flag = RC.find_price(r["case"], pr_roots)
        if r["source"] == "g7port":
            assert r["recorder"] and r["wall"] == 3.0 and r["wall_no_ledger_steps"] == 0.5 and r["steps_with_ledger"] == 2
            tot = {}
            for (c_, k_), v in r["counts"].items():
                tot[k_] = tot.get(k_, 0) + v
            assert tot == {"f": 8, "solve_r": 2, "gmres_it_r": 7, "vcycle_r": 7, "kappa": 4, "nn[n2_v3_3d_picard]": 2,
                           "L_form[3d]": 1}, tot
            assert flag.startswith("family fallback"), flag
            continue
        f = json.load(open(r["file"]))
        if pr is None or f.get("cost_status") != "ok":
            continue
        rc = RC.recost(r, pr)
        if rc.get("nn_price") == "arithmetic":
            continue
        t_nofeat = sum(x["t"] for x in rc["rows"] if not x["part"].startswith("feature build"))   # nnj: all but feat/kappa/speed
        assert abs(t_nofeat - f["T_model_s"]) <= 1e-9 * max(1.0, f["T_model_s"]), (r["file"], t_nofeat, f["T_model_s"])
        assert not rc["missing"] and abs(rc["T_all"] - sum(x["t"] for x in rc["rows"])) <= 1e-12 * max(1.0, rc["T_all"])
        n_cmp += 1
    assert n_cmp >= 50, n_cmp
    RC.write(out, RC.attach(runs, pr_roots), pr_roots)
    md = open(os.path.join(out, "md", RC.CAMPAIGN, "COST_BREAKDOWN_3D.md"), encoding="utf-8").read()
    assert "INCLUDE THE DATA RECORDER" in md and "| yes (recorder + compile in the wall) |" in md
    print("(9) recost from records: sum n_i p_i without the feature builds = nn12_job's own T_model_s on %d real runs; g7port reader (steps summed, "
          "recorder flagged, ramp wall apart, family table fallback) ok; COST_BREAKDOWN_3D.md written" % n_cmp)


# ------------------------------------------------------------------------------------------------ (10) the gap runs
def test_gap_runs_16():
    """gap 1 and gap 3 entry points on the REAL JAX-Fluids stack at 16^3 (tiny): g7eval through nnj.run_arm + S5R.cell on
    TGV16 (6 steps, a toy-weight g7 net, 1 timed repeat) and rk3fam on a val family point over a 3-step window; both
    write rows the recost reads and prices"""
    os.environ["G7_N_GRID"] = "16"
    nd = toy_net()
    out = os.path.join(TMP, "gaps")
    MADE.append(out)
    assert GP.main(["g7eval", "--out", out, "--case", "TGV16", "--arm", "g7picard", "--net", nd, "--Ms", "4",
                    "--repeats", "1"]) == 0
    row = json.load(open(os.path.join(out, "json", "cells", "g7picard", "TGV16_M4.json")))
    assert row["status"].startswith("ok") and row["ledger"].get("nn[n2_toy_picard]", 0) > 0, (row["status"], row["ledger"])
    assert row["wall_s"] > 0 and row["counts_identical_over_repeats"] is not False
    from ml3d.g7 import families as Fm
    kh = next(p for p, _f, _q in Fm.points("val") if p.startswith("KH"))
    X = __import__("ml3d.g7.data", fromlist=["x"]).make_case(kh, C.setup_root(out))
    assert GP.main(["rk3fam", "--out", out, "--point", kh, "--repeats", "1", "--T", repr(3.0 * float(X["h_rk3"]))]) == 0
    rr = [json.load(open(os.path.join(out, "json", "rk3_family", f))) for f in sorted(os.listdir(os.path.join(
        out, "json", "rk3_family"))) if "_M" in f]
    assert len(rr) == len(GP.RK3_FAM_M) and all(r["ledger"]["f"] == 3 * r["Nt"] for r in rr), [r.get("ledger") for r in rr]
    runs = RC.read_cells([out])
    assert {r["method"] for r in runs} == {"g7picard", "rk3_family"}, {r["method"] for r in runs}
    print("(10) gap runs at 16^3: g7eval (nnj path) row with the g7 net charged, %d RK3 family rungs (3 f per step), both "
          "read by the recost" % len(rr))


# ------------------------------------------------------------------------------------------------ (11) high-q study
NN1U = os.environ.get("C3D_NN1U", r"C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-Stable"
                      r"-implicit-ML-augmented-time-integration-scheme\dee26a7a-e962-40bd-bc46-30a09a61cb0e\scratchpad"
                      r"\wt_nn1u\Stable_implicit_ML_augmented_time_integration_scheme\ml3d\g7\nn1u_data.py")
NNJ_BASE = os.path.join(_MAINEXP, "S5_3d", "nn12_job", "run_20261026", "json", "cells", "base")


def _literal(path, name):
    import ast
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def test_highq_cell_rule():
    """the NN1 rule port: the reject kinds equal nn1u_data.py's literals (read, not imported; branch nn1u-3d-20261030),
    rate_reject on synthetic records, nn1_rule thresholds, nnj_literal == the imported nnj values, and the PRE-REGISTERED
    list HQ_CELLS reproduces from the laptop copies of the measured plain g7 runs (every case of the scope without slab,
    every rung: selected iff listed, with the listed counts and CFL)"""
    if os.path.exists(NN1U):
        assert tuple(_literal(NN1U, "REJ_PASS")) == C.REJ_PASS and tuple(_literal(NN1U, "REJ_FB")) == C.REJ_FB
        assert _literal(NN1U, "Q_FRAC") == C.HQ_Q_FRAC and _literal(NN1U, "HOT_CFL_TOL") == C.HQ_CFL_TOL
        src = "nn1u_data.py literals equal"
    else:
        src = "nn1u_data.py not on this laptop (literals not compared)"
    fb = dict(kind="three_step_substep_fallback", attempt_reason="StepFail: g7: the retry from uH was rejected too "
              "(rate_gt1 at pass 7 (rate 1.01))", attempt_rates=[0.9, 0.95])
    assert C.rate_reject(fb)
    assert not C.rate_reject(dict(fb, attempt_reason="StepFail: inadmissible", attempt_rates=[1.5, 0.9]))   # pass 0 ignored
    assert C.rate_reject(dict(fb, attempt_reason="x", attempt_rates=[0.5, float("nan")]))
    ok3 = dict(kind="three_step", g7=dict(attempts=[dict(passes=[dict(k=0), dict(k=1, reject="rate_gt1")]),
                                                    dict(passes=[dict(k=0)])]))
    assert C.rate_reject(ok3) and not C.rate_reject(dict(kind="three_step", g7=dict(attempts=[dict(passes=[dict(k=0)])])))
    r = C.nn1_rule("hq", 1, 10, 0.5)
    assert r["q_sel"] and not r["cfl_sel"] and r["high_q"]                         # 10 % is selected (>=)
    assert not C.nn1_rule("hq", 0, 10, 1.01)["high_q"] and C.nn1_rule("hq", 0, 10, 1.0101)["cfl_sel"]
    assert C.nn1_rule("fam", 0, 10, 2.0, rung_value=1.0, family="KH")["high_q"] is False
    assert C.nn1_rule("fam", 0, 10, 0.5, rung_value=1.4, family="TGV")["cfl_sel"]
    assert not C.nn1_rule("hq", 0, 0, 0.5)["high_q"]                              # no steps: nan fraction, not selected
    assert C.nnj_literal("EVAL_CEND") == GP.NJ.EVAL_CEND and C.nnj_literal("EVAL_M") == GP.NJ.EVAL_M
    if not os.path.isdir(NNJ_BASE):
        print("(11) NN1 rule port ok (%s); laptop nnj records missing: HQ_CELLS not re-derived" % src)
        return
    sel = []
    for f in sorted(os.listdir(NNJ_BASE)):
        d = json.load(open(os.path.join(NNJ_BASE, f)))
        d = d[0] if isinstance(d, list) else d
        if d["case"] not in ("H1_64", "Q1a_64", "TGVL_64", "KHr_64"):
            continue
        st = [dict(x, g7=dict(attempts=x.get("attempts"))) for x in d["steps_log"]
              if x.get("kind") in ("three_step", "three_step_substep_fallback")]      # compact_step keeps g7.attempts
        n_rate = sum(1 for x in st if C.rate_reject(x))
        rule = C.nn1_rule("hq", n_rate, len(st), d["acoustic_cfl_u0"])
        cell = "hq:%s:%s" % (d["case"], ("%g" % d["M"]).replace(".", "p"))
        if rule["high_q"]:
            sel.append(dict(cell=cell, n_rate=n_rate, n=len(st), acfl=round(d["acoustic_cfl_u0"], 3)))
    hot = os.path.join(_MAINEXP, "S5_3d", "cost_like_1d", "run_reuse", "json", "cells", "base")
    for f in sorted(os.listdir(hot)) if os.path.isdir(hot) else []:
        d = json.load(open(os.path.join(hot, f)))
        d = d[0] if isinstance(d, list) else d
        if d["case"] == "HOT_64":
            st = [dict(x, g7=dict(attempts=x.get("attempts"))) for x in d["steps_log"]]
            assert not C.nn1_rule("hq", sum(1 for x in st if C.rate_reject(x)), len(st), d["acoustic_cfl_u0"])["high_q"]
    want = [dict(c) for c in C.HQ_CELLS]
    assert sel == want, (sel, want)
    print("(11) NN1 rule port ok (%s); HQ_CELLS re-derived from the %d laptop plain g7 runs: %d cells, equal" % (
        src, len(os.listdir(NNJ_BASE)), len(sel)))


def test_highq_toy_end_to_end():
    """the high-q measurement on the 4^3 toy, real modules: every formula step (--all-steps), each step's three methods
    COMPLETED and AS PAID (the production replay equals the recorded step: end state and ledger), the cheap second arm
    (--light), a forced attempt-0-rejected step analysed with the completed step (finite cost, break-even defined, not
    n/a), a never-completed step costed n/a and counted; the report writes COMPLETED_STEPS_3D.md / FALLBACK_3D.md"""
    import copy
    import c3d_report as RP
    out = os.path.join(TMP, "run_hq")
    MADE.append(out)
    os.environ["C3D_TOY"] = json.dumps({"N": 4, "M": [3.0], "Nt": 6})
    keep = (C.PICARD_PASSES, C.WALL_REPS, C.NEWTON_REPS, C.REPLAY_REPS)
    C.PICARD_PASSES, C.WALL_REPS, C.NEWTON_REPS, C.REPLAY_REPS = 12, 1, 1, 1
    try:
        assert C.main(["select", "--out", out, "--cell", "toy:toyA:0"]) == 0
        nd = toy_net()
        rc = C.main(["measure", "--out", out, "--cell", "toy:toyA:0", "--arm", "picard_loop1", "--net", nd, "--force",
                     "--all-steps"])
        assert rc == 0, rc
        rc = C.main(["measure", "--out", out, "--cell", "toy:toyA:0", "--arm", "picard_net", "--net", nd, "--force",
                     "--all-steps", "--light"])
        assert rc == 0, rc
    finally:
        C.PICARD_PASSES, C.WALL_REPS, C.NEWTON_REPS, C.REPLAY_REPS = keep
    sel = C.load(os.path.join(out, "json", C.CAMPAIGN, "select", "toy__toyA__0.json"))
    assert "nn1_rule" in sel and len(sel["per_step"]) == sel["Nt"] - 3, sel.get("per_step")
    d = os.path.join(out, "json", C.CAMPAIGN, "picard_loop1", "items")
    items = [C.load(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".json")]
    dn = C.load(os.path.join(out, "json", C.CAMPAIGN, "picard_loop1", "done", "toy__toyA__0.json"))
    assert len(items) == dn["n_formula_planned"] == dn["n_formula_completed"] == 3, (len(items), dn)
    kinds = []
    for it in items:
        comp = it["completed"]
        assert set(comp) == {"picard", "picard_nn2", "newton"}, sorted(comp)
        assert comp["picard_nn2"]["replay_equals_recorded"], (it["step"], comp["picard_nn2"].get("replay_state_relerr"))
        assert comp["picard_nn2"]["kind"] == it["completed_kind_recorded"]
        for m in ("picard", "picard_nn2"):
            assert comp[m]["kind"] != "never_completed" and _fin_all([comp[m]["wall"], comp[m]["e_ref"]]), (m, comp[m])
        kinds.append(comp["picard_nn2"]["kind"])
        assert it["after_fallback"] == (it["prev_step_kind"] == "three_step_substep_fallback")
    dl = os.path.join(out, "json", C.CAMPAIGN, "picard_net", "items")
    light = [C.load(os.path.join(dl, f)) for f in sorted(os.listdir(dl)) if f.endswith(".json")]
    assert len(light) == 3 and all(x["light"] and set(x["completed"]) == {"picard_nn2"} and
                                   x["completed"]["picard_nn2"]["replay_equals_recorded"] for x in light)
    P = _prices()
    n = int(items[0]["n_vec"])
    for kk in list(P):
        if "[n=" in kk:
            del P[kk]
    for kind in ("axpy", "scale", "vop", "norm", "dot"):
        P["%s[n=%d]" % (kind, n)] = 1e-5 + n * 1e-8
    for div in (2, 4, 8):
        P["axpy[n=%d]" % (n // div)] = 1e-5 + (n // div) * 1e-8
    P["nn[n2_toy_picard]"] = 9e-3
    pf = lambda it: P                                     # noqa: E731
    # (a) a forced attempt-0-rejected step: the completed step as paid decides (spec section 3), never n/a
    it = copy.deepcopy(items[0])
    it["attempt0"]["accepted"] = False
    it["series"]["picard_nn2"]["accepted_state_appended"] = False
    it["series"]["picard_nn2"]["e"] = it["series"]["picard_nn2"]["e"][:-1]
    it["series"]["picard_nn2"]["e_ref"] = it["series"]["picard_nn2"]["e_ref"][:-1]
    it["completed"]["picard_nn2"]["kind"] = "fallback"
    pc = RP.price_item(it, P)
    an = RP.analyse(it, pc)
    for u in RP.UNITS:
        U = an["units"][u]
        paid = pc["completed"]["picard_nn2"]["cost"][u]
        assert _fin_all([paid]) and U["picard_nn2"]["cost"] == paid and U["picard_nn2"]["completed"] == "fallback"
        assert U["breakeven"]["exists"] is not None or "does not reach" in U["breakeven"]["reason"], U["breakeven"]
        assert (U["newton"]["k_conv"] is not None) == _fin_all([U["newton"]["cost"]])
        assert U["picard"]["cost"] == pc["completed"]["picard"]["cost"][u] or not _fin_all([U["picard"]["cost"]])
    assert an["e_target"] == it["completed"]["picard_nn2"]["e_ref"] and "u_ref" in an["error_kind"]
    assert any(lv["level"] == "Picard + NN2 completed step" for lv in an["equal_error_ref"])
    # (b) a step that never completes: n/a, counted
    it2 = copy.deepcopy(it)
    it2["completed"]["picard_nn2"] = dict(kind="never_completed", why="StepFail: test", counts={}, wall=float("nan"),
                                          e=float("nan"), e_ref=float("nan"), e_raw=float("nan"))
    an2 = RP.analyse(it2, RP.price_item(it2, P))
    assert not _fin_all([an2["units"]["f"]["picard_nn2"]["cost"]]) and an2["units"]["f"]["breakeven"]["exists"] is None
    # (c) the report: every table, the completed rows, the fallback summary
    rc = RP.report(out, prices_for=pf)
    md = os.path.join(out, "md", C.CAMPAIGN)
    comp_md = open(os.path.join(md, "COMPLETED_STEPS_3D.md")).read()
    fb_md = open(os.path.join(md, "FALLBACK_3D.md")).read()
    assert comp_md.count("| toy toyA |") == 3 * 3 + 3, comp_md[-1500:]          # 3 steps x 3 methods + 3 light steps
    assert "recorded run (arm's own march)" in fb_md and "measured steps" in fb_md, fb_md
    assert "nan" not in comp_md.replace("n/a", ""), comp_md[-800:]
    for r in RP.collect(out, prices_for=pf):
        if r["analysis"]:
            for u in RP.UNITS:
                for m in RP.METHODS:
                    assert r["analysis"]["units"][u][m]["identity_ok"], (u, m)
    print("(12) high-q toy end to end: %d steps measured (completed: %s), replay = record on every step and both arms, "
          "light arm %d steps; forced fallback step -> Picard + NN2 cost = paid (finite in 3 units), break-even "
          "defined; never-completed -> n/a; report rc %d, COMPLETED_STEPS_3D / FALLBACK_3D written" % (
              len(items), ", ".join(kinds), len(light), rc))


def _fin_all(xs):
    return all(C._fin(x) for x in xs)


if __name__ == "__main__":
    import jax
    jax.config.update("jax_enable_x64", True)
    try:
        for t in (test_core_verbatim, test_core_identities, test_cost_convention, test_competitors,
                  test_pass_counts_equal_production, test_end_to_end_toy, test_ark3_refused_in_slurm,
                  test_real_contexts_16, test_recost_real_records, test_gap_runs_16, test_highq_cell_rule,
                  test_highq_toy_end_to_end):
            t()
        print("ALL PASS")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
        print("deleted test artefacts: %s (%s)" % (TMP, ", ".join(os.path.relpath(m, TMP) for m in MADE) or "nothing else"))
