"""test_lk_chain.py -- the pure (no jax) checks of the slab sweep wiring (lk_chain / lk_job); the layer runs on real
modules are driven by lk_job's own phases (laptop: LK_CHAIN_TEST_GRIDS=16, CS_DRY_T0_H / CS_DRY_W, LK_TEST_*), recorded in
checks/lk_chain_laptop_<date>.json.
  labels      LKHc<chi>_<N>: cost3d.grid_of (trailing digits, unchanged) == N for all 18; lk_phys label kept beside
  registry    cs_case / ljc / cs registrations through the import hook: CASES, FLOWS['LKH'] (T_phys 1.0), QRUNGS['LKH']
              == QRUNGS['KH']; hf_fraction on the cube == cs_case's original; ljc.ic_rel_diff on a numpy slab IC == 0
  gate        V_VERDICT with V_PASS true -> ok; V_PASS false / missing -> refused; no H key consulted
  identity    identity_check: consistent records ok; a wrong dz/dx, transport, MG mode, flux at build or a second d per
              case -> not ok
  ark         ark_ladder: 6 rungs, dt span = ARK_SPAN x h_ac, capped at NCAP
  config      lk_config.json == build_config(); dry plans of the three grids (counts)
    python -B test_lk_chain.py"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lk_chain as LKC  # noqa: E402
import lk_phys as PH  # noqa: E402

RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-10s %s  %s" % (name, "ok  " if ok else "FAIL", {k: v for k, v in info.items()}), flush=True)
    return ok


def t_labels():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
    from integrators.tools import cost3d
    labs = LKC.all_cases()
    bad = [lab for lab, c in labs.items() if cost3d.grid_of(lab) != c["N"]]
    old = [PH.label(c["N"], c["chi"]) for c in labs.values()]
    bad_old = [x for x in old if cost3d.grid_of(x) == int(x.split("_")[1])]
    check("labels", len(labs) == 18 and not bad, n=len(labs), bad=bad,
          old_labels_misparsed=len(old) - len(bad_old), example=sorted(labs)[0])


def t_registry():
    LKC.install_hooks()
    sys.path.insert(1, LKC.CS16)
    import numpy as np
    import cs_case as CC
    import cs
    lab = LKC.label(128, 4e-2)
    ok = lab in CC.CASES and CC.FLOWS["LKH"]["win"] * CC.FLOWS["LKH"]["h_parent"] == 1.0 and \
        cs.QRUNGS["LKH"] == cs.QRUNGS["KH"]
    CC.extend([lab])
    ljc = CC.ljc
    ok = ok and lab in ljc.LABELS and ljc.T_PHYS[lab] == 1.0
    rng = np.random.default_rng(1)
    u = rng.standard_normal((5, 64, 64, 64))           # the 64^3 box (cs_case kcut 24 = 24/64 of it)
    import lk_patch as LP
    cube_same = np.allclose(LP.hf_fraction(u, np), CC.hf_fraction(u, np))       # lk_patch: == cs_case's on the cube
    slab = rng.standard_normal((5, 16, 32, 5))
    hs = CC.hf_fraction(slab, np)
    cube_same = cube_same and np.allclose(hs, LP.hf_fraction(slab, np, dx=PH.dx_of(16), kcut_frac=24 / 64.0))
    case = PH.strip_lk(PH.case_json(16, 4e-2))
    xs = [(np.arange(m) + 0.5) * (r[1] - r[0]) / m for m, r in ((16, (0, 1)), (32, (0, 2)), (5, (0, 5 * 4 / 16.0)))]
    X, Y, Z = np.meshgrid(*xs, indexing="ij")
    P = PH.PAPER
    rho = 1.0 + 0 * X
    vx = P["u_flow"] * (np.tanh((Y - P["z1"]) / P["a"]) - np.tanh((Y - P["z2"]) / P["a"]) - 1.0)
    vy = P["A"] * np.sin(2 * np.pi * X) * (np.exp(-(Y - P["z1"]) ** 2 / P["sigma"] ** 2) +
                                           np.exp(-(Y - P["z2"]) ** 2 / P["sigma"] ** 2))
    E = P["P0"] / (P["gamma"] - 1) + 0.5 * rho * (vx ** 2 + vy ** 2)
    U = np.stack([rho, rho * vx, rho * vy, 0 * X, E])
    icd = ljc.ic_rel_diff(U, case)
    check("registry", ok and cube_same and len(hs) == 5 and icd["max"] < 1e-14, cube_hf_same=cube_same,
          ic_rel_diff_max=icd["max"], installed=sorted(LKC.STATE["installed"]))


def t_gate():
    import lk_sweep as SW
    d = tempfile.mkdtemp()
    out = {}
    for name, v in (("pass", {"V_PASS": True}), ("fail", {"V_PASS": False, "H": {"ok": True}}),
                    ("pass_noH", {"V_PASS": True, "P1": {"ok": True}})):
        p = os.path.join(d, name)
        os.makedirs(p)
        json.dump(v, open(os.path.join(p, "V_VERDICT.json"), "w"))
        out[name] = SW.gate(p)["ok"]
    out["missing"] = SW.gate(os.path.join(d, "none"))["ok"]
    check("gate", out == dict(**{"pass": True, "fail": False, "pass_noH": True, "missing": False}), got=out)


def _rec(**kw):
    r = dict(case=LKC.label(128, 2e-5), N=128, chi=2e-5, shape=[128, 256, 5], shape_rule="N x 2N x 5", shape_ok=True,
             dx=[1 / 128., 1 / 128., 4 / 128.], dz_over_dx=4.0, dy_over_dx=1.0,
             transport="mu = nu rho_f, K = chi rho_f (rho_f = reconstruct_stencil_ui of rho)", nu=PH.NU,
             chi_transport=2e-5, scalar="x", mg=dict(mode="xy", x3_sha_ok=True), flux_kind="hllc", norm="n", R=1.0,
             gamma=5 / 3., task="t")
    r.update(kw)
    return r


def t_identity():
    def run(recs):
        d = tempfile.mkdtemp()
        for i, r in enumerate(recs):
            json.dump(r, open(os.path.join(d, "r%d.json" % i), "w"))
        return LKC.identity_check(d)["ok"]
    good = run([_rec(task="herm"), _rec(task="rk3", smooth_flux_d="0.4"), _rec(task="ark3", smooth_flux_d="0.4")])
    bad = dict(dz=run([_rec(), _rec(dz_over_dx=2.0)]), mg=run([_rec(), _rec(mg=dict(mode="locked", x3_sha_ok=True))]),
               transport=run([_rec(), _rec(transport="T^3")]), flux=run([_rec(), _rec(flux_kind="smooth")]),
               d=run([_rec(smooth_flux_d="0.4"), _rec(smooth_flux_d="0.41")]), chi=run([_rec(chi_transport=1e-4)]),
               empty=run([]))
    check("identity", good and not any(bad.values()), good=good, bad_cases_ok=bad)


def t_ark():
    import lk_job as J
    sys.path.insert(1, os.path.join(J.S5, "lean_two_jobs", "code"))
    Ns, info = J.ark_ladder(1000, 1e-3, 2000.0, "ark3", 6000)
    dt0 = info["T"] / Ns[0] / info["h_ac"]
    dt1 = info["T"] / Ns[-1] / info["h_ac"]
    Nc, _ = J.ark_ladder(10 ** 6, 1e-3, 2000.0, "ark3", 6000)
    c = LKC.label(128, 4e-2)
    pl = J.make_plan({c: dict(W=1000, h=1e-3, lam_ac=2000.0, floor_rel_l2=1e-10, floor_scheme=1e-10, chi=4e-2, N=128)})
    rk = {(t["scheme"], t["dt_over_h_est"]): t for t in pl["tasks"] if t["scheme"] in ("rk3", "rk4")}
    rk_ok = (len(rk) == 8 and rk[("rk3", 0.9)]["N"] == 1112 and rk[("rk3", 0.5)]["N"] == 2000 and
             rk[("rk3", 0.25)]["N"] == 4000 and rk[("rk3", 0.7)]["fallback"] and
             rk[("rk3", 0.7)]["deps"] == [rk[("rk3", 0.9)]["id"]] and abs(rk[("rk4", 0.9)]["h_est_over_h_rk3"] -
                                                                          2.785 / 2.51) < 1e-12 and
             not any(t["kind"] == "explicit" for t in pl["tasks"]))
    check("rk_fixed", rk_ok, N={"%s@%g" % k: v["N"] for k, v in sorted(rk.items())})
    check("ark", len(Ns) == 6 and abs(dt0 - 10.2) < 0.2 and abs(dt1 - 0.6) < 0.01 and max(Nc) == 6000,
          Ns=Ns, dt_over_hac=(round(dt0, 3), round(dt1, 3)), capped=Nc)


def t_config():
    import lk_job as J
    cfg = J.load_cfg()
    ok, why = J.config_ok(cfg)
    import argparse
    est = {}
    d = tempfile.mkdtemp()
    for g in PH.GRIDS_SWEEP:
        J.dry(argparse.Namespace(grid=g, out=d), cfg)
        e = json.load(open(os.path.join(d, "dry_plan_%d.json" % g)))["estimate"]
        est[g] = (e["n_herm_runs"], e["n_cmp_tasks"], round(e["process_hours_alone"], 1))
    check("config", ok and all(v[0] == 114 and v[1] == 132 for v in est.values()), why=why, dry=est)


def t_norm():
    """main's ruling Q1: the slab norm weights are identical whether the z momentum is exactly 0 or ~1e-15 round-off
    (and the plain e6_scheme.Norm is NOT: the defect the rule removes)"""
    import numpy as np
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
    except ImportError:
        check("norm", True, skipped="no jax here")
        return
    sys.path.insert(0, os.path.join(LKC.SI, "experiments", "E6_scheme_ml_free", "code"))
    import e6_scheme as S6
    rng = np.random.default_rng(3)
    u = rng.standard_normal((5, 16, 32, 5)) + 2.0
    u0, u1 = u.copy(), u.copy()
    u0[3] = 0.0
    u1[3] = 1e-15 * rng.standard_normal(u[3].shape)
    sl = LKC.S6Slab(S6)
    w0, w1 = np.asarray(sl.Norm(jnp.asarray(u0)).w), np.asarray(sl.Norm(jnp.asarray(u1)).w)
    p0, p1 = np.asarray(S6.Norm(jnp.asarray(u0)).w), np.asarray(S6.Norm(jnp.asarray(u1)).w)
    check("norm", np.array_equal(w0, w1) and np.array_equal(w0, p0) and not np.array_equal(p0, p1),
          slab_equal=bool(np.array_equal(w0, w1)), plain_ratio_field3=float(p1.ravel()[3] / p0.ravel()[3]))


def t_subset_ext():
    """LK_CHI_SUBSET selects conductions (default all six, unknown value refused); the HERM extension's stop rule on
    synthetic run folders (no child is launched when the finest completed rung is <= 5e-10 in both norms, or the next
    N exceeds 4 W)"""
    import argparse
    import lk_job as J
    a = argparse.Namespace(grid=128)
    os.environ["LK_CHI_SUBSET"] = "2e-05,0.04"
    sub = [c for c, _k in J.cases_of(a)]
    os.environ["LK_CHI_SUBSET"] = "3e-3"
    try:
        J.cases_of(a)
        refused = False
    except SystemExit:
        refused = True
    os.environ.pop("LK_CHI_SUBSET")
    allc = len(J.cases_of(a))
    out = tempfile.mkdtemp()
    c = LKC.label(128, 2e-5)
    res = {}
    for name, W, err in (("floor", 1000, 1e-10), ("cap", 400, 1e-6), ("ref", 1000, 1e-6)):
        o = os.path.join(out, name)
        os.makedirs(os.path.join(o, "cases", c))
        if name == "ref":                                    # the reference's own error 4e-7: 1e-6 <= 5 x it -> stop
            rp = os.path.join(o, "ref_out", "json", J.CAMP, "reference", c + ".json")
            os.makedirs(os.path.dirname(rp))
            json.dump(dict(self_convergence=dict(richardson_err_h4_at_T=dict(rel_l2=4e-7, scheme_norm=4e-7))),
                      open(rp, "w"))
        json.dump(dict(window=W), open(os.path.join(o, "cases", c, "setup.json"), "w"))
        d = J.herm_dir(o, c, 1810)
        os.makedirs(d)
        json.dump(dict(err_T_rel_l2=err, err_T_scheme_norm=err), open(os.path.join(d, "row.json"), "w"))
        json.dump(dict(rc=0), open(os.path.join(d, "summary.json"), "w"))
        json.dump(dict(ok=True), open(os.path.join(d, "bn_lock.json"), "w"))
        J.hermext(argparse.Namespace(case=c, out=o, grid=128), dict(_path="x"))
        res[name] = (json.load(open(os.path.join(o, "runs", J.ARM, c, "herm_extension.json"))).get("stop") or "")[:40]
    check("subset_ext", sub == [LKC.label(128, 2e-5), LKC.label(128, 4e-2)] and refused and allc == 6 and
          res["floor"].startswith("both norms") and res["cap"].startswith("next N") and
          res["ref"].startswith("at the reference floor"), subset=sub, refused=refused,
          ext=res)


def main():
    for t in (t_labels, t_registry, t_gate, t_identity, t_ark, t_config, t_norm, t_subset_ext):
        try:
            t()
        except Exception as ex:                                      # noqa: BLE001
            import traceback
            check(t.__name__[2:], False, error="%s: %s" % (type(ex).__name__, ex), tb=traceback.format_exc()[-800:])
    bad = [k for k, v in RES.items() if not v["ok"]]
    print("test_lk_chain: %d checks, failed %s" % (len(RES), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
