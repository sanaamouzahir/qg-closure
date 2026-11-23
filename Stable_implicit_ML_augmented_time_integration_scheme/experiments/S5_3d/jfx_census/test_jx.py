"""test_jx.py -- laptop tests of the J1 census on the REAL modules (jx_case, jx_job, jx_s0, jx_tables, jx_entry, cs_case,
ljc, cs, cs9, cs_wire, bn_lock_run, bn_census, cmp20_cmp, cmp20_price, hl_price10i, hl_job8; no jax, no GPU):
 (a) config: lock6 twin, no NN1, <= 9 processes, alt17; the lock code bytes in THIS tree == the A' / sweep10 shas;
     bn_lock_run accepts the config; the fixtures (the JAX-Fluids 819edcd example files) == the pinned shas
 (b) registration: the 5 HIT labels in cs_case.CASES / FLOWS and, after cs_case.extend, in ljc.LABELS / SRC / T_PHYS
     (window 0.5); cs_wire's job entry lists them
 (c) the case dicts: hit_setup changes EXACTLY the config's keys (cells 64, Pr, convective block = the TGVL lock block,
     save_path, case_name); a changed stock block is refused; the lock-case block equals the TGVL setup's verbatim
 (d) ladders: HERM 12 rungs 0.5 N_s .. 16 N_s, distinct, ascending; plan before / after the bisection (cmp20 format:
     rk3 only, then rk4 + ARK rungs + extensions with deps); ARK caps; cmp20's own plan readers accept it
 (e) S0 comparison: identical series reproduces; a +20 % peak error is a STOP; points beyond the end time skipped
 (f) rewindow: W halves, the old record kept, rungs strictly descending; refused when not shorter
 (g) divergence rule on synthetic reference records (ok / halve / not at the window end)
 (h) jx_entry's sub-step parsing; flow numbers of a synthetic state (Pe(rho0, T0) = Re Pr exactly)
 (i) the census config construction (bn_census.cases_of / rungs_of read it back) and the dry mode (rc 0, packing ok)
    python -B test_jx.py"""
import copy
import json
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jx_case as JC  # noqa: E402
import jx_job as JJ  # noqa: E402
import jx_s0 as S0  # noqa: E402

CFG = os.path.join(HERE, "jx_config.json")
FIX = os.path.join(HERE, "fixtures", "02_hit")
NFAIL = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NFAIL[0] += 1


def cfg():
    return JC.load_cfg(CFG)


def test_config():
    c = cfg()
    ok, why = JJ.config_ok(c)
    check("(a) config ok %s" % why, ok)
    okl, rows = JJ.lock_code_ok(c)
    check("(a) lock code bytes == A' shas: %s" % [r["file"] for r in rows if not r["ok"]], okl)
    import bn_lock_run as LR
    check("(a) bn_lock_run accepts the config", LR.check_config(c)[0])
    bad = copy.deepcopy(c)
    bad["use_nn1"] = True
    check("(a) use_nn1 true refused (job and bn_lock_run)", not JJ.config_ok(bad)[0] and not LR.check_config(bad)[0])
    bad = copy.deepcopy(c)
    bad["job"]["max_procs"] = 10
    check("(a) 10 processes refused", not JJ.config_ok(bad)[0])
    for rel, want in c["jaxfluids"]["files_sha256"].items():
        p = os.path.join(FIX, *rel.split("/"))
        if os.path.isfile(p):
            check("(a) fixture %s == pin" % rel, JJ.sha(p) == want)
    d = tempfile.mkdtemp()
    try:
        ok, rows = JJ.stage_inputs(c, os.path.join(d, "in"), src=FIX)
        got = [r["file"] for r in rows if r["ok"]]
        check("(a) staging copies the present pinned files sha-checked (%s)" % got,
              set(got) == {"HIT_decay.json", "numerical_setup.json", "reference_data/spyropoulos_case2.txt"} and not ok)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_register():
    import cs_case as CC
    import ljc
    c = cfg()
    labs = JC.register(c)
    check("(b) 5 labels %s" % labs, labs == ["HITpr0p72_64", "HITpr0p1_64", "HITpr0p025_64", "HITpr0p01_64",
                                              "HITpr0p005_64"])
    check("(b) in cs_case.CASES with flow HIT", all(CC.CASES[x]["flow"] == "HIT" for x in labs))
    CC.extend(labs)
    check("(b) ljc registries extended", all(x in ljc.LABELS and x in ljc.SRC for x in labs))
    check("(b) T_PHYS = the window 0.5", all(abs(ljc.T_PHYS[x] - 0.5) < 1e-15 for x in labs))
    import cs_wire
    check("(b) cs_wire job entry lists them", all(x in cs_wire.job_entry()["cases"] for x in labs))
    check("(b) pr_of round trip", all(JC.label_of(JC.pr_of(x, c)) == x for x in labs))


def test_setup_dicts():
    c = cfg()
    case, num, ch = JC.hit_setup(c, 0.025, "HITpr0p025_64", "/x/results", FIX)
    stock_c, stock_n = json.load(open(os.path.join(FIX, "HIT_decay.json"))), json.load(
        open(os.path.join(FIX, "numerical_setup.json")))
    dk = set(JC.diff_keys(stock_c, case))
    check("(c) case diff = cells, Pr, save_path, case_name: %s" % sorted(dk), dk == {
        "domain.x.cells", "domain.y.cells", "domain.z.cells",
        "material_properties.transport.thermal_conductivity.prandtl_number", "general.save_path", "general.case_name"})
    dn = set(JC.diff_keys(stock_n, num))
    check("(c) numerical diff = the convective block + the positivity block only: %s" % sorted(dn),
          all(k.startswith(("conservatives.convective_fluxes", "conservatives.positivity")) for k in dn) and dn)
    check("(c) Pr set", case["material_properties"]["transport"]["thermal_conductivity"]["prandtl_number"] == 0.025)
    check("(c) viscosity unchanged", case["material_properties"]["transport"]["dynamic_viscosity"] ==
          stock_c["material_properties"]["transport"]["dynamic_viscosity"])
    check("(c) changed-key list covers the diff", {x["key"] for x in ch} >= {"conservatives.convective_fluxes"})
    tgvl = os.path.join(JJ.SI, "experiments", "P3_physics_variety", "cases", "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6",
                        "runs", "N64_t4.5", "setup", "numerical_setup.json")
    if os.name == "nt":
        tgvl = "\\\\?\\" + os.path.abspath(tgvl)             # long path (MAX_PATH) on the laptop
    if os.path.isfile(tgvl):
        check("(c) the new block == the TGVL lock case's block verbatim",
              json.load(open(tgvl))["conservatives"]["convective_fluxes"] == num["conservatives"]["convective_fluxes"])
    else:
        print("SKIP (c) TGVL setup not in this tree")
    bad = copy.deepcopy(c)
    [x for x in bad["changes"] if x["key"] == "conservatives.convective_fluxes"][0]["stock"] = {"x": 1}
    try:
        JC.hit_setup(bad, 0.72, "HITpr0p72_64", "/x", FIX)
        check("(c) a changed stock block is refused", False)
    except Exception as ex:                                     # noqa: BLE001
        check("(c) a changed stock block is refused", "Refused" in type(ex).__name__)


def test_ladders_plan():
    c = cfg()
    L = JJ.herm_ladder(c, 80)
    check("(d) HERM ladder 12 rungs %s" % L, len(L) == 12 and L[0] == 40 and L[-1] == 1280 and L == sorted(set(L)))
    labs = JC.labels(c)
    ce = {x: dict(group="cs16", flow="HIT", kappa0=JC.pr_of(x, c), W=60, h=0.5 / 60, floor=None) for x in labs}
    p0, j0 = JJ.make_plan(c, ce, {})
    check("(d) plan before the bisection: rk3 only", [t["scheme"] for t in p0["tasks"]] == ["rk3"] * 5 and not j0["cases"])
    p1, j1 = JJ.make_plan(c, ce, {x: 400 for x in labs})
    ids = [t["id"] for t in p1["tasks"]]
    check("(d) task ids unique", len(ids) == len(set(ids)))
    a3 = [t["N"] for t in p1["tasks"] if t["scheme"] == "ark3" and t["kind"] == "rung" and t["case"] == labs[0]]
    a4 = [t["N"] for t in p1["tasks"] if t["scheme"] == "ark4" and t["kind"] == "rung" and t["case"] == labs[0]]
    check("(d) ARK3 rungs capped at 6000 %s" % a3, max(a3) == 6000 and min(a3) == 200)
    check("(d) ARK4 rungs capped at 4000 %s" % a4, max(a4) == 4000)
    ext = [t for t in p1["tasks"] if t["kind"] == "extend"]
    check("(d) extension tasks depend on their rungs", all(t["deps"] and all(d in ids for d in t["deps"]) for t in ext))
    check("(d) rk3 tasks keep the SAME ids before / after", [t for t in p0["tasks"]] ==
          [t for t in p1["tasks"] if t["scheme"] == "rk3"])
    if JJ.CMP20 not in sys.path:
        sys.path.insert(1, JJ.CMP20)
    import cmp20_cmp as CM
    seq = iter([False, False, True, True, False, True, False])
    Ns, probes, verdict = CM.stab_search(lambda N: dict(completed=True, err_T_rel_l2=0.01 if N >= 100 else 1.0), 90, 400)
    check("(d) cmp20 stab_search runs on this plan's N_first rule (N_s %s, %s)" % (Ns, verdict), Ns == 100)
    del seq


def test_s0():
    ref = S0.load_ref(os.path.join(FIX, "reference_data", "spyropoulos_case2.txt"))
    tau = 0.85
    ser = sorted([(tau * t, y) for t, y in ref] + [(0.0, ref[0][1])])
    r = S0.compare(ser, ref, tau, 5.0, 0.15)
    check("(e) identical series reproduces (%d points)" % r["n_points"], r["ok"] and r["max_abs_diff"] < 1e-15)
    pk = max(y for _t, y in ref)
    ser2 = [(t, y + (0.2 * pk if abs(y - pk) < 1e-15 else 0.0)) for t, y in ser]
    check("(e) +20 % at the peak is a STOP", not S0.compare(ser2, ref, tau, 5.0, 0.15)["ok"])
    r3 = S0.compare(ser, ref, tau, 1.0, 0.15)
    check("(e) points beyond the end time skipped", r3["n_points"] < r["n_points"])


def test_rewindow_divergence():
    import ljc
    c = cfg()
    JC.register(c)
    d = tempfile.mkdtemp()
    try:
        lab = "HITpr0p72_64"
        rec = dict(label=lab, window=100, h_rk3=0.005, T_window_target=0.5, acfl_per_dt=150.0, kappa_max_cv_start=0.05,
                   dx=[0.098] * 3, t0=0.76, rungs=[100, 50], complete=True)
        ljc.wjson(ljc.record_path(d, lab), rec)
        W = JC.rewindow(d, lab, 0.25, "test")
        r2 = json.load(open(ljc.record_path(d, lab)))
        check("(f) W 100 -> 50, history kept", W == 50 and r2["window"] == 50 and len(r2["window_history"]) == 1)
        check("(f) old record kept", os.path.isfile(ljc.record_path(d, lab)[:-5] + ".W100.json"))
        check("(f) rungs strictly descending", r2["rungs"] == sorted(set(r2["rungs"]), reverse=True))
        try:
            JC.rewindow(d, lab, 0.5, "test")
            check("(f) a longer window is refused", False)
        except ljc.Refused:
            check("(f) a longer window is refused", True)
        out = os.path.join(d, "run")
        rp = JJ.ref_record(out, lab)
        for v, csub, W_, want in ((5e-7, 50, 50, True), (5e-6, 50, 50, False), (5e-7, 40, 50, False)):
            JJ.wjson(rp, dict(complete=True, window=W_, self_convergence=dict(c_sub=csub, h4_vs_h8_at_T=dict(rel_l2=v))))
            got = JJ.divergence(out, c, lab)[1]
            check("(g) divergence %g at c %d of W %d -> ok %s" % (v, csub, W_, want), got == want)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_entry_flow():
    import jx_entry as JE
    os.environ["JX_REF_SUBS"] = "8,16,4"
    check("(h) JX_REF_SUBS 8,16,4", JE.ref_subs() == [8, 16, 4])
    os.environ["JX_REF_SUBS"] = "8,12,4"
    try:
        JE.ref_subs()
        check("(h) inconsistent sub-steps refused", False)
    except SystemExit:
        check("(h) inconsistent sub-steps refused", True)
    os.environ.pop("JX_REF_SUBS")
    import numpy as np
    import jx_tables as JT
    c, _n, _ch = JC.hit_setup(cfg(), 0.01, "HITpr0p01_64", "/x", FIX)
    C = JT.constants(c)
    rng = np.random.default_rng(0)
    rho = 1.0 + 0.01 * rng.standard_normal((8, 8, 8))
    vel = 0.5 * rng.standard_normal((3, 8, 8, 8))
    p = 1.0 / 1.4 + 0.01 * rng.standard_normal((8, 8, 8))
    u = np.stack([rho, rho * vel[0], rho * vel[1], rho * vel[2], p / 0.4 + 0.5 * rho * np.sum(vel * vel, axis=0)])
    s = JT.state_numbers(u, C)
    U = s["u_rms"]
    Re = U / float(C["mu"](1.0))
    Pe0 = U / (C["lam"](1.0) / C["cp"])
    check("(h) Pe(rho0, T0) = Re Pr (rel %.2g)" % (abs(Pe0 - Re * C["Pr"]) / Pe0), abs(Pe0 - Re * C["Pr"]) <= 1e-12 * Pe0)
    check("(h) Pr from the setup = 0.01", C["Pr"] == 0.01)


def test_census_cfg_dry():
    import bn_census as BN
    c = cfg()
    labs = JC.labels(c)
    cc = dict(c, split=dict(FIT={}, SELECT={}, TEST={x[:-3]: [JC.pr_of(x, c)] for x in labs}),
              case_labels={x[:-3]: {repr(JC.pr_of(x, c)): x} for x in labs}, ladders={x[:-3]: [10, 20] for x in labs},
              build_optional={"KH_0p0101": True})
    got = BN.cases_of(cc)
    check("(i) bn_census.cases_of reads the census config: %s" % [g[0] for g in got],
          [g[0] for g in got] == labs and all(g[3] == "TEST" for g in got))
    check("(i) rungs per case", BN.rungs_of(cc, labs[0][:-3]) == [10, 20])
    d = tempfile.mkdtemp()
    try:
        os.environ["CS_CARD_MIB"] = "46068"
        rc = JJ.main(["dry", "--config", CFG, "--out", d])
        dp = json.load(open(os.path.join(d, "dry_plan.json")))
        check("(i) dry rc 0, packing ok, %s" % dp["counts"], rc == 0 and dp["packing"]["ok"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_spos_regression():
    """(j) job 29901775: every reference was REFUSED by spos.check_target ('the interpolation limiter is OFF in this
    setup').  The J1 numerical setup must carry the lock cases' positivity block, so the lock stack's own check passes;
    the stock setup (no block) must still fail it (the check is real, not bypassed)."""
    import types
    sys.path.insert(1, os.path.join(JJ.S5, "smooth_positivity", "code"))
    import spos
    c = cfg()
    _case, num, ch = JC.hit_setup(c, 0.72, "HITpr0p72_64", "/x", FIX)
    stock = json.load(open(os.path.join(FIX, "numerical_setup.json")))

    def fake(n):
        pos = n["conservatives"].get("positivity") or {}
        cfs = types.SimpleNamespace(is_interpolation_limiter=bool(pos.get("is_interpolation_limiter", False)))
        lim = types.SimpleNamespace(equation_type="SINGLE-PHASE",
                                    equation_information=types.SimpleNamespace(is_solid_levelset=False))
        return cfs, lim

    def passes(n):
        try:
            spos.check_target(*fake(n))
            return True
        except spos.Refused:
            return False
    check("(j) the stock HIT setup fails spos.check_target (the job 29901775 failure)", not passes(stock))
    check("(j) the J1 setup passes spos.check_target", passes(num))
    check("(j) changed keys record the positivity block", any(x["key"] == "conservatives.positivity" for x in ch))
    check("(j) ctx16's lane-limiter rule reads 'on' (positivity block present)", "positivity" in num["conservatives"])
    tgvl = os.path.join(JJ.SI, "experiments", "P3_physics_variety", "cases", "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6",
                        "runs", "N64_t4.5", "setup", "numerical_setup.json")
    if os.name == "nt":
        tgvl = "\\\\?\\" + os.path.abspath(tgvl)
    if os.path.isfile(tgvl):
        check("(j) the positivity block == the TGVL lock case's verbatim",
              json.load(open(tgvl))["conservatives"]["positivity"] == num["conservatives"]["positivity"])


def test_poscount():
    """(k) jx_poscount (record only, order 22 Nov): the counted f is E2Residual.f statement for statement plus the
    counter callback; heat-only residuals are not wrapped; counts recorded for scalars and vmapped arrays; the job tags
    every task; jx_tables sums per tag and lists every activation"""
    import types
    import inspect
    import numpy as np
    import jx_poscount as PC
    e2 = os.path.join(JJ.SI, "experiments", "cost_step_count_run_stats", "code", "e2_wrapper.py")
    src = open(e2).read()
    body = src[src.index("    def f(self, u):"):src.index("# jvp rules of every residual")]
    want = [ln.strip().replace("self.", "R.") for ln in body.splitlines()[1:]
            if ln.strip() and not ln.strip().startswith("#")]
    got = [ln.strip() for ln in inspect.getsource(PC.counted_f).splitlines()]
    miss = [w for w in want if w not in got and not w.startswith("rhs, _, _ =")]
    check("(k) counted f carries every statement of E2Residual.f (missing %s)" % miss, not miss)
    check("(k) the only changed statement keeps the counter: compute_rhs -> (rhs, pc, _dc)",
          any(g.startswith("rhs, pc, _dc = R.ss.compute_rhs(cons, prim, T, R.t, R.dt") for g in got))
    fj = types.ModuleType("jax")
    fj.debug = types.SimpleNamespace(callback=lambda fn, **kw: fn(**kw))
    fjnp = types.ModuleType("jax.numpy")
    fjnp.pad, fjnp.asarray, fjnp.int64 = np.pad, np.asarray, np.int64
    fj.numpy = fjnp
    saved = {k: sys.modules.get(k) for k in ("jax", "jax.numpy")}
    sys.modules["jax"], sys.modules["jax.numpy"] = fj, fjnp
    try:
        n, nh = 4, 1
        rhs_val = np.arange(5 * n ** 3, dtype=float).reshape(5, n, n, n)
        pc = types.SimpleNamespace(interpolation_limiter=np.int64(3), flux_limiter=np.int64(0), thinc_limiter=None,
                                   acdi_limiter=None, volume_fraction_limiter=None)
        R = types.SimpleNamespace(
            nh=nh, padded_shape=(5, n + 2, n + 2, n + 2), t=0.0, dt=1.0, ml_setup=None, forcing_buffers=None,
            is_T=False, em=types.SimpleNamespace(get_primitives_from_conservatives=lambda c: c),
            hm=types.SimpleNamespace(fill_edge_halos_material=1, fill_vertex_halos_material=1,
                                     perform_halo_update_material=lambda p, t, a, b, c, ml_setup: (p, c)),
            ss=types.SimpleNamespace(compute_rhs=lambda *a, **k: (types.SimpleNamespace(
                euler_buffers=types.SimpleNamespace(conservatives=rhs_val)), pc, None)),
            interior=lambda o: o)
        before = PC.BOX["calls"]
        out = PC.counted_f(R)(np.zeros((5, n, n, n)))
        b = PC.BOX["by_kind"]
        check("(k) f value unchanged by the counter", np.array_equal(out, rhs_val))
        check("(k) counts recorded (interp 3, flux 0)", PC.BOX["calls"] == before + 1 and
              b["interpolation_limiter"]["total"] >= 3 and b["flux_limiter"]["total"] == 0)
        PC.record(dict(flux_limiter=np.array([0, 2, 5])))
        check("(k) a vmapped (array) count is summed, max per member", b["flux_limiter"]["total"] == 7 and
              b["flux_limiter"]["max"] == 5)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    if os.path.join(JJ.S5, "code") not in sys.path:
        sys.path.insert(1, os.path.join(JJ.S5, "code"))
    import ctx16
    orig = ctx16.State16.residual
    d = tempfile.mkdtemp()
    try:
        ctx16.State16.residual = lambda self, ts, st: types.SimpleNamespace(f="production", ts=ts)
        PC.install(tag="t", outdir=d)
        r_g = ctx16.State16.residual(None, "G", False)
        check("(k) heat-only residual not wrapped", r_g.f == "production")
        r_c = ctx16.State16.residual(None, "C", False)
        check("(k) the full residual is wrapped (or the failure recorded, f kept)",
              callable(r_c.f) or (r_c.f == "production" and PC.BOX["err"]))
    finally:
        ctx16.State16.residual = orig
    t = JJ.Task("herm_HITpr0p72_64_N00040", ["x"], JJ.case_env("/R", cfg()), "solver")
    check("(k) every job task carries its positivity tag", t.env.get("JX_POSCOUNT_TAG") == t.id and
          t.env.get("JX_POSCOUNT_DIR") == os.path.join("/R", "poscount"))
    import jx_tables as JT
    os.makedirs(os.path.join(d, "poscount"))
    for i, (tag, it, fl) in enumerate((("ref:HITpr0p72_64:a0", 0, 0), ("herm_HITpr0p005_64_N00195", 0, 4),
                                       ("herm_HITpr0p005_64_N00195", 0, 1))):
        JJ.wjson(os.path.join(d, "poscount", "%d.json" % i), dict(tag=tag, f_calls=10, by_kind=dict(
            interpolation_limiter=dict(calls_active=0, total=it, max=it),
            flux_limiter=dict(calls_active=int(fl > 0), total=fl, max=fl))))
    rows = JT.pos_rows(d, cfg())
    h = [r for r in rows if r["category"] == "herm"][0]
    check("(k) per-tag sums over processes (flux 5 over 2 processes)", h["flux_total"] == 5 and h["processes"] == 2
          and h["case"] == "HITpr0p005_64")
    check("(k) categories", sorted(r["category"] for r in rows) == ["herm", "ref"])


def test_gate_logic():
    """(l) the GPU gate's verdict (jx_rhsgate.verdict / mode_ok, pure) and its hand-off to every task (JX_POSCOUNT_MODE)"""
    import jx_rhsgate as G

    def rec(**kw):
        r = dict(f_equal=True, jvp_equal=True, hvp_equal=True, vmap_equal=True, ratio_f=1.02, ratio_jvp=1.05,
                 count_ok=True, hvp_orig_supported=True, vmap_orig_supported=True)
        r.update(kw)
        return r
    labs = JC.labels(cfg())
    ok_all = {c: dict(all=rec(), plain=rec()) for c in labs}
    v = G.verdict(ok_all)
    check("(l) every case passes 'all' -> mode all", v["ok"] and v["mode"] == "all")
    jv = {c: dict(all=rec(jvp_equal=False, jvp_max_abs_diff=1e-16), plain=rec()) for c in labs}
    v = G.verdict(jv)
    check("(l) a 1-ulp jvp mismatch in 'all' -> fallback 'plain'", v["ok"] and v["mode"] == "plain")
    bad = {c: dict(all=rec(f_equal=False), plain=rec(f_equal=False)) for c in labs}
    check("(l) f mismatch in both modes -> FAIL", not G.verdict(bad)["ok"])
    one = dict(ok_all)
    one[labs[-1]] = dict(all=rec(error="NotImplementedError: transpose"), plain=rec(error="x"))
    check("(l) one case erroring in both modes -> FAIL (no partial pass)", not G.verdict(one)["ok"])
    slow = {c: dict(all=rec(ratio_f=1.6), plain=rec(ratio_jvp=1.51)) for c in labs}
    check("(l) wrapped > 1.5x slower -> FAIL", not G.verdict(slow)["ok"])
    na = {c: dict(all=rec(vmap_equal=None, vmap_orig_supported=False, hvp_equal=None, hvp_orig_supported=False),
                  plain=rec()) for c in labs}
    check("(l) vmap / hvp n/a where the ORIGINAL f does not support them -> still 'all'", G.verdict(na)["mode"] == "all")
    miss = {c: dict(all=rec(vmap_equal=None), plain=rec(vmap_equal=None)) for c in labs}
    check("(l) a missing comparison where the original DOES support it -> FAIL", not G.verdict(miss)["ok"])
    cnt = {c: dict(all=rec(count_ok=False), plain=rec()) for c in labs}
    check("(l) the counter not recording in 'all' -> 'plain'", G.verdict(cnt)["mode"] == "plain")
    check("(l) no case at all -> FAIL", not G.verdict({})["ok"])
    d = tempfile.mkdtemp()
    try:
        JJ.wjson(os.path.join(d, "checks", "rhs_identity.json"), dict(ok=True, mode="plain"))
        e = JJ.case_env(d, cfg())
        check("(l) every task inherits the gate's mode", e.get("JX_POSCOUNT_MODE") == "plain")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check("(l) the job runs the gate before S0 (phase order)", list(JJ.PHASES)[:3] == ["stage", "gate", "s0"])
    sl = open(os.path.join(HERE, "jx_census.slurm")).read()
    check("(l) the slurm runs the gate before s0 and stops on its failure",
          sl.index("ok gate;") < sl.index("ok s0;") < sl.index("ok build;") and "no S0, no build\" 7" in sl)


def test_smoke_regression():
    """(m) job 30083974: the HERM smoke of Pr 0.025 / 0.01 / 0.005 was rejected only because a 3-step run at the middle
    rung (one pass per step) has no scalar row; the folder of the real failed run is mirrored here.  The fix accepts it
    (hl_job.nof_accept, lock ok, records, finite) and uses the coarsest rung; a guard abort / a bad rc still fail."""
    import bn_aprime as BA
    import bn_herm as BH
    c = cfg()
    d = tempfile.mkdtemp()
    try:
        os.makedirs(os.path.join(d, "hl_records"))
        JJ.wjson(os.path.join(d, "summary.json"), dict(rc=5, smoke_checks=[dict(check="cost priced: cost_status ok",
                                                                                ok=False)]))
        JJ.wjson(os.path.join(d, "bn_lock.json"), dict(ok=True))
        JJ.wjson(os.path.join(d, "row.json"), dict(peak_memory=dict(peak_bytes_in_use=1514505984)))
        open(os.path.join(d, "hl_records", "runs.csv"), "w").write("run\n1\n")
        open(os.path.join(d, "bn_scalars.csv"), "w").write(",".join(BH.COLS) + "\n")
        check("(m) the old smoke check rejects the job 30083974 folder (0 scalar rows)", not BA.run_checks(d, c, True)[0])
        ok, r = JJ.smoke_herm_ok(BA, d, c)
        check("(m) the fixed check accepts it (rows %s, nof %s)" % (r.get("n_scalar_rows"), r.get("nof")), ok)
        open(os.path.join(d, "bn_guard.json"), "w").write("{}")
        check("(m) a guard abort still fails", not JJ.smoke_herm_ok(BA, d, c)[0])
        os.remove(os.path.join(d, "bn_guard.json"))
        JJ.wjson(os.path.join(d, "summary.json"), dict(rc=5, smoke_checks=[dict(check="finite", ok=False)]))
        check("(m) an rc 5 with a non-pricing failure still fails", not JJ.smoke_herm_ok(BA, d, c)[0])
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check("(m) smoke rung = the coarsest ladder rung", JJ.smoke_rung([98, 134, 507, 3120]) == 98)


if __name__ == "__main__":
    test_smoke_regression()
    test_gate_logic()
    test_poscount()
    test_spos_regression()
    test_config()
    test_register()
    test_setup_dicts()
    test_ladders_plan()
    test_s0()
    test_rewindow_divergence()
    test_entry_flow()
    test_census_cfg_dry()
    print("== %d failed" % NFAIL[0])
    sys.exit(1 if NFAIL[0] else 0)
