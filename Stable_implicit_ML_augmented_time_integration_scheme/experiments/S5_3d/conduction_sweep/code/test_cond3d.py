"""test_cond3d.py -- laptop tests of the 3-D conduction sweep (spec experiments/S5_3d/spec/CONDUCTION_SWEEP_3D_spec.md v1):
tiny toys against the REAL modules (ml3d/g7/families case JSONs, ctx16 contexts of the real JAX-Fluids stack, rhem3 g7
scheme, march3, baseline rk3, ledger3d / prices3d / cost3d, c3d's cost machinery); no stub.  Every artefact goes to one
temporary folder under %TEMP%/claude that is deleted at the end (printed).

    <jax venv python> -B experiments/S5_3d/conduction_sweep/code/test_cond3d.py
Tests: (1) cells, Peclet numbers round-tripped through families.params_of, the NN2 marks of the spec; (2) the CFL ladder
lands on the window end; (3) the RKL2 stage count identity + NaN safety; (4) the cost relabel (kappa -> feat, norms -> bk
except GMRES norms); (5) the L018 guard: a poisoned RK3 march stops at the first guard and reports the last clean state;
(6) L025 completeness stamps; (7) end to end on the REAL Kelvin-Helmholtz context at 8^3 (kappa0 x 4): base (spin-up,
rebuilt context, prices with a toy-weight g7 net, reference, RK3 ladder) -> plain Picard, Picard + NN2, Newton -> report:
every run priced (no unpriced key), counted run = timed run, f-eq x pi_f = T_model, errors finite, the verdict and every
table written; (8) the report is NaN safe (a never-completed run gives n/a, never a win); (9) a FRESH interpreter (x64 not
pre-enabled, as each stage of the job) runs march()'s path to the ramp start's first jvp in float64 (job 27576175)."""
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
for _d in (SI, HERE, os.path.join(SI, "experiments", "S5_3d", "code"),
           os.path.join(SI, "experiments", "S5_3d", "cost_like_1d", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
_MAINEXP = os.environ.get("C3D_MAIN_EXPERIMENTS", os.path.join(
    "C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure", "Stable_implicit_ML_augmented_time_integration_scheme",
    "experiments"))
os.environ.setdefault("S5_EXPERIMENTS", _MAINEXP)
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", _MAINEXP)
os.environ["COND3D_TEST_NET"] = "1"                  # the toy net's sha is not the deployed net's (tests only)
os.makedirs(os.path.join(tempfile.gettempdir(), "claude"), exist_ok=True)
TMP = tempfile.mkdtemp(prefix="cond3d_test_", dir=os.path.join(tempfile.gettempdir(), "claude"))
MADE = []

import cond3d as K  # noqa: E402
import c3d as C  # noqa: E402,F401  (imported for its order: s5_run before jax)


def test_cells_peclet():
    from ml3d.g7 import families as Fm
    assert K.cells() == ["KH:1", "KH:4", "KH:16", "TGV:1", "TGV:4", "TGV:16"], K.cells()
    for case in K.CASES:
        for F in K.FACTORS:
            fam, p = K.point(case, F)
            pe = K.peclet(case, F)
            dv = dict((k, v) for k, v in p.items() if k != "kappa0")
            dv["Pe"] = pe
            back, _ = Fm.params_of(fam, dv)
            assert abs(back["kappa0"] / p["kappa0"] - 1.0) < 1e-12, (case, F, back, p)
    marks = {(c, F): K.nn2_dist(c, F)["mark"] for c in K.CASES for F in K.FACTORS}
    assert marks[("KH", 4)] == "OUT" and marks[("KH", 16)] == "OUT" and marks[("TGV", 16)] == "OUT", marks
    assert marks[("KH", 1)] == "in" and marks[("TGV", 1)] == "in", marks
    assert marks[("TGV", 4)].startswith("in per spec"), marks[("TGV", 4)]
    print("(1) cells %s; Peclet %s round-trip through families.params_of; marks %s" % (
        K.cells(), ", ".join("%s:%d %.4g" % (c, F, K.peclet(c, F)) for c in K.CASES for F in K.FACTORS),
        {"%s:%d" % k: v for k, v in marks.items()}))


def test_ladder():
    for case in K.CASES:
        sm = {"KH": 2.5, "TGV": 1.421}[case]
        rs = K.rungs(case, sm, 1.0 / 64)
        assert len(rs) == len(K.LADDER[case]) == 4
        for r, cfl in zip(rs, (0.25, 0.4, 0.6, 0.8)):
            assert r["Nt"] >= 20 and abs(r["Nt"] * r["dt"] - K.twin(case)) < 1e-15, r
            assert abs(r["acfl"] / cfl - 1.0) < 0.05, (case, r, cfl)
    print("(2) ladder: absolute %s, acoustic CFL 0.25-0.8 at the builder's max(|v| + c), >= 20 steps per rung, every rung "
          "lands on t0 + T (T %s)" % (K.LADDER, K.TWIN))


def test_rkl2():
    import cond3d_report as RP
    for ratio in (0.5, 1.0, 1.01, 7.3, 100.0, 1234.5):
        s = RP.rkl2_stages(ratio, 1.0)
        assert (s * s + s - 2) / 4.0 >= ratio and (s == 2 or ((s - 1) ** 2 + (s - 1) - 2) / 4.0 < ratio), (ratio, s)
    assert not K._fin(RP.rkl2_stages(float("nan"), 1.0)) and not K._fin(RP.rkl2_stages(1.0, 0.0))
    e = RP.rkl2_estimate(10, 5.0, 1.0, {"f": 2.0, "L_apply": 1.0})
    assert e["s"] == 5 and abs(e["f"] - 10 * (3 + 5 * 0.5)) < 1e-12, e      # (4^2 + 4 - 2)/4 = 4.5 < 5 <= 7
    assert not K._fin(RP.rkl2_estimate(10, 5.0, 1.0, {"f": 2.0})["f"])
    print("(3) RKL2 stages: (s^2 + s - 2) / 4 >= dt / dt_FE with s minimal; NaN inputs -> n/a")


def test_relabel():
    c = {("pass", "kappa"): 2, ("pass", "norm[n=10]"): 3, ("gmres", "norm[n=10]"): 4, ("newton", "norm[n=10]"): 1,
         ("pass", "f"): 5}
    r = K.relabel(c)
    assert r == {("feat", "kappa"): 2, ("bk", "norm[n=10]"): 4, ("gmres", "norm[n=10]"): 4, ("pass", "f"): 5}, r
    assert sum(r.values()) == sum(c.values())
    print("(4) relabel: kappa -> feat, stop / guard norms -> bk, GMRES Krylov norms kept; totals unchanged")


def test_guard():
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    u0 = jnp.ones((5, 2, 2, 2)).at[4].set(10.0)          # rho 1, |m| 1 each, E 10: p = (2/3)(10 - 1.5) > 0
    calls = {"n": 0}

    def step(u, dt):
        calls["n"] += 1
        return u * jnp.nan if calls["n"] == 73 else u
    adm = K.admissible_fn(5.0 / 3.0)
    u, k, ok, bad, (last, kl) = K.rk3_march(step, u0, 500, 0.1, adm, guard=50)
    assert not ok and bad == 100 and kl == 50 and k == 100 and bool(jnp.all(jnp.isfinite(last))), (ok, bad, kl, k)
    u, k, ok, bad, _ = K.rk3_march(lambda u, dt: u, u0, 120, 0.1, adm, guard=50)
    assert ok and bad is None and k == 120
    print("(5) L018 guard: NaN at step 73 caught at the step-100 guard, last clean state = step 50; a clean march passes")


def test_stamps():
    p = os.path.join(TMP, "stamp", "x.json")
    K.dump(p, dict(a=float("nan"), complete=False))
    assert not K.done(p) and math.isnan(K.load(p)["a"])
    K.dump(p, dict(a=1.0, complete=True))
    assert K.done(p) and not K.done(p + ".missing")
    MADE.append(os.path.dirname(p))
    print("(6) L025: complete only by the explicit stamp; NaN round-trips through json as 'nan'")


def toy_net():
    from ml3d.g7 import models as Mo
    d = os.path.join(TMP, "models", "n2_toy_picard")
    net = Mo.build("N2", "dil2t", 23, 5, form="sep", name="n2_toy")
    consts = [[-2.2300746529412754, 1.301324179513963, 0.13735315277486473, -0.46999426802396826],
              [0.5819412996412253, 0.389915467272832, 0.5015522498529458, 0.5597939229268585]]
    net.set_params([(W * 1e-3, b * 0.0) for W, b in net.params])
    Mo.save_net(d, net, dict(variant="picard", complete=True, features_version="A-N.2-g7port-3d", consts=consts, loop=0))
    MADE.append(os.path.dirname(d))
    return d


def test_end_to_end_8():
    """the REAL KH context at 8^3, kappa0 x 4 (cell KH:4), tiny window"""
    import cond3d_report as RP
    os.environ["COND3D_N"] = "8"
    keep = (K.T0, K.TWIN, K.LADDER, K.RK3_MULTS, K.SPIN_CHUNK)
    K.T0, K.TWIN, K.LADDER, K.RK3_MULTS, K.SPIN_CHUNK = 0.01, {"KH": 0.06, "TGV": 0.06},         {"KH": (0.012, 0.015), "TGV": (0.012, 0.015)}, (1.0, 2.5), 7
    out = os.path.join(TMP, "run")
    MADE.append(out)
    try:
        nd = toy_net()
        cell = "KH:4"
        assert K.main(["base", "--out", out, "--cell", cell, "--net", nd]) == 0
        prep = K.load(K.jpath(out, cell, "prep.json"))
        assert prep["complete"] and abs(prep["spin"]["t_end"] - K.T0) < 1e-12 and len(prep["spin"]["chunks"]) >= 2, prep["spin"]
        assert prep["h_rebuilt_rel_diff"] < 1e-6, prep["h_rebuilt_rel_diff"]
        for arm in ("picard", "nn2", "newton"):
            rc = K.main(["march", "--out", out, "--cell", cell, "--arm", arm] + (["--net", nd] if arm == "nn2" else []))
            assert rc == 0, (arm, rc)
        # resumable: a second call skips every done item
        assert K.main(["march", "--out", out, "--cell", cell, "--arm", "picard"]) == 0
        assert K.main(["base", "--out", out, "--cell", cell, "--net", nd]) == 0      # base resume: all stamped, skipped
        for arm in ("picard", "nn2"):
            for i in range(2):
                it = K.load(K.jpath(out, cell, arm, "r%d.json" % i))
                assert it["completed"] and it["counts_equal"] and it["end_state_dev"] <= K.MATCH_REL, (arm, i, it.get("flag"))
                assert K._fin(it["err"]) and it["err"] > 0
        nw = K.load(K.jpath(out, cell, "newton", "r0.json"))
        assert nw["completed"] and K._fin(nw["err"]), nw.get("fail_reason")
        rc = RP.report(out)
        rows = [r for r in K.load(os.path.join(out, "json", K.CAMPAIGN, "report.json"))["rows"]]
        assert rows and all(r["price_error"] is None for r in rows), [r["price_error"] for r in rows]
        from integrators.tools import cost3d as CO
        pz = CO.load_prices(K.load(K.jpath(out, cell, "prices.json"))["table"])
        for r in rows:
            assert abs(r["priced"]["f"] * pz["f"] - r["priced"]["T_model"]) <= 1e-9 * r["priced"]["T_model"], r["arm"]
            assert K._fin(r["f"]) and K._fin(r["wall"]) and r["n_f"] > 0
        nn = [r for r in rows if r["arm"] == "nn2"]
        assert nn and all(r["priced"]["nn_arith"] > 0 and r["priced"]["feat_excl"] > 0 for r in nn), nn[0]["priced"]
        rk = K.load(K.jpath(out, cell, "rk3.json"))["rows"]
        assert rk[0]["stable"], rk[0]
        for name in ("CELLS_3D.md", "RESULTS_3D.md", "RK3_STABILITY_3D.md", "VERDICT_3D.md", "CHECKS_3D.md"):
            assert os.path.getsize(os.path.join(out, "md", K.CAMPAIGN, name)) > 0
        assert os.path.exists(os.path.join(out, "png", K.CAMPAIGN, "f", "KH.png"))
        assert os.path.exists(os.path.join(out, "png", K.CAMPAIGN, "fields", "KH_F4.png"))
        print("(7) end to end, REAL KH 8^3 kappa0 x 4: h_RK3(0) %.3g, h_RK3(t0) %.3g (rebuilt diff %.1e), %d spin chunks; "
              "RK3 1 x h stable %s, 2.5 x h stable %s; %d rows priced (rc %d), counted = timed on every Picard / NN2 run, "
              "net forward arithmetic-priced, feature build excluded; ratios wall %s" % (
                  prep["h_rk3_0"], prep["h_rk3"], prep["h_rebuilt_rel_diff"], len(prep["spin"]["chunks"]),
                  rk[0]["stable"], rk[-1]["stable"], len(rows), rc,
                  ", ".join("%s %s" % (r["arm"], RP.g(r["ratio_wall"])) for r in rows)))
        return out
    finally:
        K.T0, K.TWIN, K.LADDER, K.RK3_MULTS, K.SPIN_CHUNK = keep


FRESH = r"""
import os, sys
sys.dont_write_bytecode = True
for d in sys.argv[1].split(os.pathsep):
    sys.path.insert(0, d)
import cond3d as K
C = K._C()                                    # what march() does first (c3d: s5_run before jax)
out, cell, netdir = sys.argv[2], sys.argv[3], (sys.argv[4] if len(sys.argv) > 4 else None)
net = C.load_net(netdir)[0] if netdir else None   # = march() arm nn2: the net loaded BEFORE cell_context (numpy only)
cxd, prep = K.cell_context(out, cell)         # = march(): the stored u(t0) -> the rebuilt context
import jax, jax.numpy as jnp
u0 = cxd["u0"]
assert jax.config.read("jax_enable_x64"), "x64 off after cell_context"
assert u0.dtype == jnp.float64, "u0 is %s" % u0.dtype
sch = C.make_scheme(cxd, net, None)
S, _ = sch.start_ramp1d(u0, cxd["t0"], float(prep["rungs"][0]["dt"]))   # the job's failing call (e6_core jvp)
assert S["u"].dtype == jnp.float64 and bool(jnp.all(jnp.isfinite(S["u"]))), S["u"].dtype
print("FRESH OK", "nn2" if net else "picard", u0.dtype, S["u"].dtype)
"""


def test_fresh_process_march(out, netdir):
    """(9) regression of ORCD job 27576175 (every Picard / NN2 cell: jax.jvp primal float32 vs tangent float64): the job
    runs each stage in its OWN python process, so march() starts with x64 off and must not convert the stored u(t0)
    before x64 is on.  The in-process tests above enable x64 globally at __main__ and never saw that order.  Here: a fresh
    interpreter with JAX_ENABLE_X64 unset, march()'s path (c3d import, cell_context, make_scheme, the ramp start's first
    jvp) on the base-stage output of test (7)."""
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    env["COND3D_N"] = "8"
    paths = os.pathsep.join([os.path.join(SI, "experiments", "S5_3d", "cost_like_1d", "code"),
                             os.path.join(SI, "experiments", "S5_3d", "code"), HERE, SI])
    got = []
    for extra in ([], [netdir]):                 # plain Picard (no net), Picard + NN2 (the toy net, loaded first)
        p = subprocess.run([sys.executable, "-B", "-c", FRESH, paths, out, "KH:4"] + extra, env=env, cwd=SI,
                           capture_output=True, text=True, timeout=1800)
        tail = (p.stdout + p.stderr)[-3000:]
        assert p.returncode == 0 and "FRESH OK" in p.stdout, tail
        got.append(p.stdout.strip().splitlines()[-1])
    print("(9) fresh process per stage (x64 not pre-enabled, as the job): march path u0 float64, ramp start jvp ok: %s"
          % "; ".join(got))


def test_report_nan_safe(out):
    import cond3d_report as RP
    cell = "KH:4"
    p = K.jpath(out, cell, "picard", "r1.json")
    it = K.load(p)
    it.update(completed=False, status="failed_run", err=float("nan"), err_raw=float("nan"))
    K.dump(p, it)
    RP.report(out, plots=False)
    rows = K.load(os.path.join(out, "json", K.CAMPAIGN, "report.json"))["rows"]
    r = next(x for x in rows if x["arm"] == "picard" and x["rung"] == 1)
    assert not K._fin(r["ratio_wall"]) and r["win_wall"] is False and r["rk3_how_wall"] == "arm not completed", r
    vd = RP.verdict([dict(case="KH", F=4, arm="picard", dt=1.0, win_wall=False, ratio_wall=float("nan"))])
    assert vd[("KH", 4, "picard")]["win"] is False and vd[("KH", 4, "picard")]["nan"] == 1
    print("(8) NaN safety: a never-completed run -> ratio n/a, no win, counted as 'without a ratio'")


if __name__ == "__main__":
    import jax
    jax.config.update("jax_enable_x64", True)
    try:
        test_cells_peclet()
        test_ladder()
        test_rkl2()
        test_relabel()
        test_guard()
        test_stamps()
        o = test_end_to_end_8()
        test_fresh_process_march(o, os.path.join(TMP, "models", "n2_toy_picard"))
        test_report_nan_safe(o)
        print("ALL PASS")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
        print("deleted test artefacts: %s (%s)" % (TMP, ", ".join(os.path.relpath(m, TMP) for m in MADE) or "nothing else"))
