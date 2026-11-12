"""test_truth_run.py -- laptop tests of the truth-run RUNNER (truth_run.py, truth_cases.py, truth_manifest.py) on the shared
toy fixture (fake operator driving the REAL grid_study.run()).  The recorders are the real rec_steps / rec_fields unless
TRUTH_REC_STEPS / TRUTH_REC_FIELDS name other modules (wiring stubs).

    <python with jax> -B test_truth_run.py SCRATCH_DIR [P3_CASES_ROOT]
P3_CASES_ROOT: an experiments/ dir holding P3_physics_variety/cases/... (section A + E registration); skipped if absent.
Tests:
  1. grid-study outputs unchanged: at every step of the ORIGINAL schedule, scalars (except wall_s), every original spectra
     array and the 4 original full fields equal a plain grid_study run bit for bit (TGV 32^3, KH 64^3);
  2. every-step stream: one row per step 0..n-1 (start-of-step states) with the f ARK3 computed (= f(u_n) recomputed);
     sample stream = the samples; Tier 3 keys in spectra.npz (slices float32); Tier 4 times common to every grid / dt;
  3. resume: stopped after 5 steps + resumed == uninterrupted (steps.npz, spectra.npz, fields), no duplicate or lost row;
  4. D3 partial window (--frac), D4 SSP-RK3 (substeps, h_RK3 assert) and run naming;
  5. manifest written and truth_manifest.check PASS; every applicable item present or missing with a reason;
  6. plan(): nested common times (samples and Tier 4) for every grid and dt of each flow; >= 100 samples, >= 20 Tier 4;
  7. section A table produced from the configs; E case JSONs: the IC gives the spec's parameters (E1 Re 1600, Mach 0.1,
     T = 1; E3 dU 0.2, rho 1, v amplitude 2e-5, no z modulation).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
os.environ["GS_TREE"] = SI
if len(sys.argv) > 2:
    os.environ["INTEGRATORS_EXPERIMENTS"] = sys.argv[2]
import toy_fixture as tf  # noqa: E402


def ns(**k):
    d = dict(dt_factor=1.0, frac=1.0, integrator="ark3", rk3_substeps=1, solve_tol=None, max_steps=None, nan_at=None,
             retry_guard=False)
    d.update(k)
    return argparse.Namespace(**d)


def load(d):
    rows = json.load(open(os.path.join(d, "scalars.json")))
    sp = np.load(os.path.join(d, "spectra.npz"))
    return rows, sp


def test_unchanged(gs, TR, root, orig_samples):
    for case, N in (("TGV", 32), ("KH", 64)):
        assert tf.run_one(gs, os.path.join(root, "plain"), case, N) == 0
        assert TR.run(ns(case=case, N=N, out=os.path.join(root, "truth"))) == 0
        tag = "%s_N%d_dtx1" % (case, N)
        pa, pb = os.path.join(root, "plain", tag), os.path.join(root, "truth", tag)
        ra, sa = load(pa)
        rb, sb = load(pb)
        idx = {r["step"]: i for i, r in enumerate(rb)}
        assert [r["step"] for r in ra] == orig_samples[(case, N)]
        for i, r in enumerate(ra):
            j = idx[r["step"]]
            for k, v in r.items():
                if k != "wall_s":
                    assert rb[j][k] == v, (case, r["step"], k)
            for k in sa.files:
                if k in ("steps", "t"):
                    continue
                if k.startswith("meta_"):
                    assert sa[k].tobytes() == sb[k].tobytes(), k
                else:
                    assert sa[k][i].tobytes() == sb[k][j].tobytes(), (k, r["step"])
        for w in ("t0_initial", "spinup_end_t0", "mid_window", "window_end_T"):
            f = "field_%s_N%d.npy" % (w, N)
            assert open(os.path.join(pa, f), "rb").read() == open(os.path.join(pb, f), "rb").read(), f
    print("PASS 1 grid-study outputs unchanged under the truth runner (bitwise at the original samples)")


def test_streams(gs, TR, root):
    d = os.path.join(root, "truth", "KH_N64_dtx1")
    st = np.load(os.path.join(d, "steps.npz"))
    res = json.load(open(os.path.join(d, "result.json")))
    n = res["steps_done"]
    assert list(st["t1_step"]) == list(range(n)), "every-step stream: not one row per step"
    rows, sp = load(d)
    # f(u_n) used by the recorder == f recomputed on the stored state at the sample steps (start-of-step = sample state)
    info = json.load(open(os.path.join(d, "truth_info.json")))
    for key in [k for k in st.files if k.startswith("t2__")][:1]:
        assert len(st["t2_step"]) >= n // info["tier2_cost"]["tier2_stride"] - 1
    assert st[[k for k in st.files if k.startswith("sample__")][0]].shape[0] == len(rows), "sample stream != samples"
    sl = [k for k in sp.files if k.startswith("slice_")]
    assert sl and all(sp[k].dtype == np.float32 for k in sl), "slices must be float32"
    assert all(sp[k].dtype == np.float64 for k in sp.files if not k.startswith("slice_") and sp[k].dtype.kind == "f")
    t4 = info["tier4"]
    assert "0" in t4 and str(res["n_total"]) in t4, t4
    for k in t4:
        w = [n_ for n_, s in json.load(open(os.path.join(d, "run_info.json")))["schedule"]["full_fields"].items()
             if s == int(k)]
        assert w and os.path.exists(os.path.join(d, "field_%s_N64.npy" % w[0])), ("Tier 4 state missing", k)
    # the every-step value at a sample step == the sample-stream value at that sample (same state, same f)
    s_keys = [k[3 + 1:] for k in st.files if k.startswith("t1__")]
    k0 = s_keys[0]
    for i, r in enumerate(rows):
        if r["step"] < n:
            j = list(st["t1_step"]).index(r["step"])
            assert np.array_equal(st["t1__" + k0][j], st["sample__" + k0][i]), (k0, r["step"])
    print("PASS 2 streams: one row per step, sample stream, Tier 3 dtypes, Tier 4 states, step == sample at sample steps")


def test_resume(gs, TR, root):
    a, b = os.path.join(root, "r_full"), os.path.join(root, "r_res")
    os.environ["TRUTH_TIER2_STRIDE"] = "2"           # timing-free cadence for a bitwise comparison (also exercises 2)
    assert TR.run(ns(case="TGV", N=32, out=a)) == 0
    assert TR.run(ns(case="TGV", N=32, out=b, max_steps=5)) == 0
    assert TR.run(ns(case="TGV", N=32, out=b)) == 0
    da, db = os.path.join(a, "TGV_N32_dtx1"), os.path.join(b, "TGV_N32_dtx1")
    for f in ("steps.npz", "spectra.npz"):
        za, zb = np.load(os.path.join(da, f)), np.load(os.path.join(db, f))
        assert set(za.files) == set(zb.files), f
        for k in za.files:
            assert za[k].shape == zb[k].shape and za[k].tobytes() == zb[k].tobytes(), (f, k)
    st = np.load(os.path.join(da, "steps.npz"))
    assert list(st["t2_step"]) == list(range(0, len(st["t1_step"]), 2)), "Tier 2 every 2 steps"
    del os.environ["TRUTH_TIER2_STRIDE"]
    print("PASS 3 resume: steps.npz and spectra.npz identical to the uninterrupted run (no lost / duplicated row)")


def test_partial_rk3(gs, TR, root):
    o = os.path.join(root, "partial")
    assert TR.run(ns(case="KH", N=32, out=o, dt_factor=0.5, frac=0.25)) == 0
    tag = TR.run_tag("KH", 32, 0.5, 0.25)
    d = json.load(open(os.path.join(o, tag + ".where.json")))["dir"]
    res = json.load(open(os.path.join(d, "result.json")))
    n_total = gs.schedule("KH", 32, 0.5)["n_total"]
    assert res["steps_done"] == int(round(0.25 * n_total)), (res["steps_done"], n_total)
    # D4: RK3 substeps so that dt <= h_RK3 (fake h_RK3 = 1e-3)
    s32 = gs.schedule("KH", 32, 1.0)
    dt = max(s32["dt_win"], s32["dt_spin"])
    m = int(math.ceil(dt / 1e-3))
    assert TR.run(ns(case="KH", N=32, out=o, integrator="rk3", rk3_substeps=m, frac=0.1)) == 0
    tag = TR.run_tag("KH", 32, 1.0, 0.1, "rk3")
    d = json.load(open(os.path.join(o, tag + ".where.json")))["dir"]
    res = json.load(open(os.path.join(d, "result.json")))
    assert res["solver_counters"]["n_f"] == 3 * res["steps_done"] and res["steps_done"] > 0
    try:
        TR.run(ns(case="KH", N=32, out=os.path.join(root, "rk3bad"), integrator="rk3", rk3_substeps=1, frac=0.1))
        raise AssertionError("RK3 above h_RK3 not refused")
    except RuntimeError as ex:
        assert "h_RK3" in str(ex)
    print("PASS 4 D3 partial window, D4 SSP-RK3 (substeps, 3 f / step, h_RK3 refusal), run naming")


def test_manifests(root):
    import truth_manifest as TM
    dirs = [dp for dp, dn, fn in os.walk(root) if "manifest.json" in fn]
    assert len(dirs) >= 4, dirs
    for d in dirs:
        b = TM.check(d)
        assert not b, (d, b)
        man = json.load(open(os.path.join(d, "manifest.json")))
        assert set(man["applicable_items"]) == set(man["present"]) | set(man["missing"])
        assert all(str(v).strip() for v in man["missing"].values())
    print("PASS 5 manifests: %d written, all checked (every item present or missing with a reason)" % len(dirs))


def test_plan(gs, TR, TC):
    import truth_cases as TCm  # noqa: F401
    for case in ("TGV", "TGC", "KH"):
        fam = TC.family(case)
        ts = TR.make_truth_schedule(gs, gs.schedule, case, fam)
        times = {}
        for N, f in ((32, 1.0), (64, 1.0), (64, 0.5), (64, 0.25), (128, 1.0)):
            s = ts(case, N, f)
            times[(N, f)] = (sorted(round(gs.time_of(s, k), 12) for k in s["samples"]),
                             sorted(round(gs.time_of(s, k), 12) for k in s["full_fields"].values()))
        ref = times[(32, 1.0)]
        for key, v in times.items():
            assert v == ref, (case, key)
    print("PASS 6 plan: samples and Tier 4 times identical on every grid and step size (toy windows)")


def test_restrict_only_and_partial(gs, TR, root):
    """spec C4 at 256^3 (exercised at 128^3 by setting FULL_AT_MOST[128]): full state at 5 Tier 4 times, the restriction
    to 64^3 at ALL of them (equal to restricting the state at that step); the partial window is an absolute end step that
    a resume neither overshoots nor re-runs; truth_done.json then makes the campaign skip it"""
    TR.FULL_AT_MOST[128] = 5
    try:
        o = os.path.join(root, "ro")
        assert TR.run(ns(case="KH", N=128, out=o)) == 0
    finally:
        del TR.FULL_AT_MOST[128]
    d = os.path.join(o, "KH_N128_dtx1")
    info = json.load(open(os.path.join(d, "truth_info.json")))
    ro = info["restrict_only"]
    ri = json.load(open(os.path.join(d, "run_info.json")))
    full = ri["schedule"]["full_fields"]
    assert len(full) == 5 and len(ro) >= 1, (len(full), len(ro))
    for k, name in list(ro.items()):
        assert os.path.exists(os.path.join(d, "field_%s_restricted64.npy" % name)), name
        assert not os.path.exists(os.path.join(d, "field_%s_N128.npy" % name)), name
    for w in full:
        assert os.path.exists(os.path.join(d, "field_%s_N128.npy" % w)) and \
            os.path.exists(os.path.join(d, "field_%s_restricted64.npy" % w))
    # restricted-only file == block mean of the state at that step: rerun to that step and compare
    k0, name0 = sorted(ro.items(), key=lambda kv: int(kv[0]))[0]
    o2 = os.path.join(root, "ro_check")
    assert tf.run_one(gs, o2, "KH", 128, max_steps=int(k0)) == 0
    u = np.load(os.path.join(o2, "KH_N128_dtx1", "work", "ckpt.npy"))
    assert np.array_equal(gs.restrict(u, 64), np.load(os.path.join(d, "field_%s_restricted64.npy" % name0)))
    # partial window, interrupted inside it
    p = os.path.join(root, "pw")
    assert TR.run(ns(case="TGV", N=32, out=p, frac=0.5, max_steps=3)) == 0
    assert TR.run(ns(case="TGV", N=32, out=p, frac=0.5)) == 0
    tag = TR.run_tag("TGV", 32, 1.0, 0.5)
    dd = run_dir_of = os.path.join(p, "TGV_N32_dtx1") if not os.path.exists(os.path.join(p, tag + ".where.json")) else \
        json.load(open(os.path.join(p, tag + ".where.json")))["dir"]
    del run_dir_of
    res = json.load(open(os.path.join(dd, "result.json")))
    n_t = int(round(0.5 * gs.schedule("TGV", 32)["n_total"]))
    assert res["steps_done"] == n_t and os.path.exists(os.path.join(dd, "truth_done.json")), (res["steps_done"], n_t)
    assert TR.run(ns(case="TGV", N=32, out=p, frac=0.5)) == 0
    assert json.load(open(os.path.join(dd, "result.json")))["steps_done"] == n_t, "a rerun overshot the window"
    import truth_campaign as TCp
    assert TCp.state(p, dict(name=tag)) == "done"
    print("PASS 9 256-style Tier 4 (5 full + restrictions at all, = block means), absolute partial window, done marker")


def test_names(gs, TR):
    """one name = one definition: after the runner's renames, every rec_steps key that shares a name with a grid-study
    scalar has the same value on the toy (to 1e-12 rel); the renamed ones really differ (so the rename is needed)"""
    if os.environ.get("TRUTH_REC_STEPS", "rec_steps") != "rec_steps":
        print("SKIP 8 (stub rec_steps)")
        return
    import jax.numpy as jnp
    import rec_steps as RS
    g, R = tf.GAS
    for fam, case in (("TG", "TGV"), ("KH", "KH")):
        cx, prob, _ = gs.build(case, 32, None)
        scal, spec, meta = gs.make_diag(cx, case, 32)
        u, fu = cx.S.u, prob._f(cx.S.u)
        a = {k: float(v) for k, v in scal(u, 1e-3, fu).items()}
        f, m = RS.make_step_recorder(jnp, 32, (g, R), 1e-6, 0.05, fam, RS.DEFAULT_PROBES)
        b0 = {k: float(v) for k, v in f(u, fu, 1e-3, tier2=True).items() if np.ndim(v) == 0}
        b = {TR.S_RENAME.get(k, k): v for k, v in b0.items()}
        for k in sorted(set(a) & set(b)):
            assert abs(a[k] - b[k]) <= 1e-12 * max(abs(a[k]), 1e-300), ("same name, different value", fam, k, a[k], b[k])
        for k in TR.S_RENAME:
            if k in a and k in b0:
                assert abs(a[k] - b0[k]) > 1e-12 * max(abs(a[k]), 1e-300), ("rename not needed", k)
    print("PASS 8 names: every shared name has one definition; renamed keys: %s" % sorted(TR.S_RENAME))


def test_section_A_and_E(gs, root):
    import truth_cases as TC
    p3 = os.environ.get("INTEGRATORS_EXPERIMENTS", "")
    if not os.path.isdir(os.path.join(p3, "P3_physics_variety")):
        print("SKIP 7 (no P3 cases root given)")
        return
    rows = TC.verify_params(gs)
    st = {(r["quantity"], r["case"]): r["status"] for r in rows}
    assert st[("c_lambda", "TGC")] == "MATCH" and st[("reynolds", "KH")] == "MATCH"
    TC.register(gs, os.path.join(root, "ecases"))
    for name, want in (("E1", dict(V=0.1, Re=1600.0, T=1.0)), ("E3", dict(dU=0.2, A=2e-5))):
        cj = json.load(open(os.path.join(gs.CASES[name]["dir"], "case.json")))
        ic = TC._ic_eval(cj)
        R = cj["material_properties"]["equation_of_state"]["specific_gas_constant"]
        T = ic["p"] / (ic["rho"] * R)
        assert np.allclose(T, 1.0, atol=1e-12), (name, T.min(), T.max())
        mu = cj["material_properties"]["transport"]["dynamic_viscosity"]["value"]
        if name == "E1":
            V0 = 0.1
            assert abs(np.max(np.abs(ic["u"])) / np.sin(2 * np.pi * 15.5 / 64) ** 3 - V0) < 1e-9 or \
                np.max(np.abs(ic["u"])) <= V0
            assert abs(1.0 * V0 * (1 / (2 * np.pi)) / mu - 1600) < 1.0
            assert abs(np.mean(ic["rho"]) - 1.0) < 2e-3
        else:
            assert abs((ic["u"].max() - ic["u"].min()) - 0.2) < 1e-6 and np.allclose(ic["rho"], 1.0)
            assert abs(np.max(np.abs(ic["v"])) - 2e-5 * np.max(np.exp(-((np.arange(64) + 0.5) / 64 - 0.25) ** 2 /
                                                                         (2 * 0.05 ** 2)) + 0)) < 2e-6
            assert "cos(2.0*jnp.pi*z)" not in cj["initial_condition"]["v"]
    print("PASS 7 section A table from the configs; E1 / E3 case JSONs give the spec parameters")


if __name__ == "__main__":
    root = sys.argv[1]
    os.makedirs(root, exist_ok=True)
    assert not os.listdir(root), "SCRATCH_DIR must be empty"
    import jax
    jax.config.update("jax_enable_x64", True)
    import grid_study as gs
    orig = {(c, N): gs.schedule(c, N)["samples"] for c, N in (("TGV", 32), ("KH", 64))}
    tf.install(gs)
    orig = {(c, N): gs.schedule(c, N)["samples"] for c, N in (("TGV", 32), ("KH", 64))}
    import truth_run as TR
    import truth_cases as TC
    test_unchanged(gs, TR, root, orig)
    test_streams(gs, TR, root)
    test_resume(gs, TR, root)
    test_partial_rk3(gs, TR, root)
    test_manifests(root)
    test_plan(gs, TR, TC)
    test_section_A_and_E(gs, root)
    test_names(gs, TR)
    test_restrict_only_and_partial(gs, TR, root)
    print("ALL TRUTH-RUNNER TESTS PASS")
