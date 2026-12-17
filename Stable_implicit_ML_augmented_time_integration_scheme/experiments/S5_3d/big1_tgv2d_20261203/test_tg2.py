"""test_tg2.py -- laptop tests of the 2-D TGV march + record path (no GPU).  --pure = the tests that need neither jax nor a
laptop run folder (the slurm's env -i line runs exactly these); the others read the REAL laptop run made by the real
writers (TG2_TEST_RUN = a RUN of `tg2_job.py ... --grid 16` on WSL CPU: lk_chain setup, cs_ltj ref, bn_lock_run march,
bn_census, v2_stageb select / gen / index) and are SKIPPED (reported, never counted as passed) when it is absent.
  phys        the case JSON against the 3-D parent (gas, mu, the T^3 law, BCs, refs, numerical setup), the IC strings ==
              the independent numpy formulas, the 2-D pressure balance grad p = -rho0 (u . grad) u, z-uniform IC with
              rho w == 0, t0 / window / ladder / eval rungs == cs_case.FLOWS['TGV'] / bn_config_v2.json, labels parse
  config      tg2_config.json == build_config(); overlay keys only vs lk_config.json; scheme keys == bn_config_v2.json;
              cell quotas 150 / 200 / 150 / 150, tail 17, SELECT case 100 (bn_select.cell_quota on the derived config);
              the run config differs from the committed bytes only by the RUN token
  registry    tg2_chain.apply + lk_chain's import hooks: cs_case.CASES / FLOWS['TG2'] / cs.QRUNGS['TG2'], lk_phys geometry,
              the spin-up guard leaves out the symmetry-zero field for TG2 only
  guard       RUN location rules (Slurm: scratch only; stored roots refused), W() refuses writes outside RUN, the laptop
              test switches are refused inside Slurm, size arithmetic at 64^2
  run_*       (laptop run) identity records, census, selection (reproducible, the section 7 rules on every pick), records
              (appended columns, MANIFEST sha256), gates (all records pass; a perturbed copy fails |e|_S), z / rho w report
    python -B test_tg2.py [--pure]"""
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tg2_job as J  # noqa: E402  (applies tg2_chain; numpy only)
import tg2_phys as TP  # noqa: E402
import tg2_config as TC  # noqa: E402
import tg2_chain as TCH  # noqa: E402

RES = {}
SKIP = {}
S5 = J.S5
SI = os.path.dirname(os.path.dirname(S5))
PARENT = os.path.join(SI, "experiments", "P3_physics_variety", "cases", "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6",
                      "runs", "N64_t4.5", "setup")


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-22s %s  %s" % (name, "ok  " if ok else "FAIL", {k: (("%.3e" % v) if isinstance(v, float) else v)
                                                                for k, v in info.items()}), flush=True)
    return ok


def skip(name, why):
    SKIP[name] = why
    print("  %-22s SKIP  %s" % (name, why), flush=True)


# ------------------------------------------------------------------------------------------------ phys
def t_phys():
    import numpy as np
    par = json.load(open(os.path.join(PARENT, "case_TGV_k2_64.json")))
    for k in TP.KAPPAS:
        c = TP.strip_lk(TP.case_json(64, k))
        mp, pp = c["material_properties"], par["material_properties"]
        same = (mp["equation_of_state"] == pp["equation_of_state"] and mp["transport"]["dynamic_viscosity"] ==
                pp["transport"]["dynamic_viscosity"] and mp["transport"]["bulk_viscosity"] ==
                pp["transport"]["bulk_viscosity"] and mp["transport"]["thermal_conductivity"]["value"] ==
                pp["transport"]["thermal_conductivity"]["value"].replace("0.05", repr(float(k))) and
                c["boundary_conditions"] == par["boundary_conditions"] and c["nondimensionalization_parameters"] ==
                par["nondimensionalization_parameters"] and c["domain"]["x"] == par["domain"]["x"] and
                c["domain"]["y"] == par["domain"]["y"] and c["domain"]["z"]["cells"] == 5 and
                abs(c["domain"]["z"]["range"][1] - 5 * 4.0 / 64) < 1e-15)
        if not check("phys_case_k%s" % k, same, law=mp["transport"]["thermal_conductivity"]["value"]):
            return
    num_same = json.load(open(os.path.join(PARENT, "numerical_setup.json"))) == json.load(open(os.path.join(
        SI, "experiments", "P3_physics_variety", "cases", "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6", "runs",
        "N64_t2.0", "setup", "numerical_setup.json")))
    check("phys_numsetup_tgv_eq_kh", num_same)
    rng = np.random.default_rng(3)
    x, y, z = rng.random(4000), rng.random(4000), rng.random(4000)
    ic = TP.ic_strings()
    got = [eval(ic[f], {"jnp": np})(x, y, z) for f in ("rho", "u", "v", "p")]
    want = TP.ic_numpy(np, x, y)
    d = max(float(np.max(np.abs(g - w))) for g, w in zip(got, (want[0], want[1], want[2], want[4])))
    check("phys_ic_strings", d <= 1e-14 and ic["w"] == 0.0, max_abs_diff=d)
    # 2-D balance: dp/dx = -rho0 (u u_x + v u_y), dp/dy = -rho0 (u v_x + v v_y) (central differences, h 1e-5)
    h = 1e-5
    f = lambda xx, yy: TP.ic_numpy(np, xx, yy)                                   # noqa: E731
    _, u, v, _, _ = f(x, y)
    px = (f(x + h, y)[4] - f(x - h, y)[4]) / (2 * h)
    py = (f(x, y + h)[4] - f(x, y - h)[4]) / (2 * h)
    ux, uy = (f(x + h, y)[1] - f(x - h, y)[1]) / (2 * h), (f(x, y + h)[1] - f(x, y - h)[1]) / (2 * h)
    vx, vy = (f(x + h, y)[2] - f(x - h, y)[2]) / (2 * h), (f(x, y + h)[2] - f(x, y - h)[2]) / (2 * h)
    rx = np.max(np.abs(px + TP.RHO0 * (u * ux + v * uy))) / np.max(np.abs(px))
    ry = np.max(np.abs(py + TP.RHO0 * (u * vx + v * vy))) / np.max(np.abs(py))
    div = np.max(np.abs(ux + vy))
    check("phys_2d_balance", rx < 1e-8 and ry < 1e-8 and div < 1e-8, rel_x=float(rx), rel_y=float(ry), div=float(div))
    N = 16
    xs = (np.arange(N) + 0.5) / N
    zs = (np.arange(5) + 0.5) * 4.0 / N
    X, Y, Z = np.meshgrid(xs, xs, zs, indexing="ij")
    rho, uu, vv, ww, p = [eval(ic[k], {"jnp": np})(X, Y, Z) if isinstance(ic[k], str) else ic[k] + 0 * X
                          for k in ("rho", "u", "v", "w", "p")]
    zdev = max(float(np.max(np.abs(a - a[:, :, :1]))) for a in (rho, uu, vv, p))
    check("phys_ic_slab_z", zdev == 0.0 and bool(np.all(ww == 0)), z_dev=zdev)
    import cs_case as CC
    fl = CC.FLOWS["TGV"]
    bn = json.load(open(os.path.join(S5, "nn2_inloop1", "benign_v1", "bn_config_v2.json")))
    check("phys_window_ladder", TP.T0 == fl["t0"] and TP.T_PHYS == fl["win"] * fl["h_parent"] and
          list(TP.LADDER) == bn["ladders"]["TGV"] and list(TP.EVAL_RUNGS) == bn["eval_extra_rungs"]["TGV"] and
          TP.KAPPAS_TRAIN == (0.2, 0.317, 0.8) and TP.KAPPAS_VAL == (0.252, 0.4),
          t0=TP.T0, T_phys=TP.T_PHYS, rungs=list(TP.CENSUS_RUNGS))
    from integrators.tools import cost3d
    labs = [TP.label(64, k) for k in TP.KAPPAS]
    check("phys_labels", all(cost3d.grid_of(x_) == 64 for x_ in labs) and len(set(labs)) == 5 and
          not any(x_.startswith("TGV") for x_ in labs), labels=labs)


# ------------------------------------------------------------------------------------------------ config
SCHEME_KEYS = ("twin", "use_nn1", "floor_over_nu", "pass_cap", "gate", "classes", "classes_alt17", "stage_b", "stage_c",
               "stage_d")


def t_config():
    import bn_select as BS
    import v2_stageb as SB
    txt = TC.text(TC.build_config())
    check("config_bytes", open(TC.CONFIG, "rb").read() == txt.encode("utf-8"), sha=J.sha(TC.CONFIG)[:16])
    lk = json.load(open(TC.LK_CONFIG))
    import lk_job as LJ
    check("config_lk_base", open(TC.LK_CONFIG, newline="").read() == LJ.config_text(_lk_build_config_unpatched()),
          note="lk_config.json == lk_job.build_config() (unpatched, child process)")
    c = json.load(open(TC.CONFIG))
    top = {k for k in set(lk) | set(c) if lk.get(k) != c.get(k)}
    want_top = {"split", "case_labels", "ladders", "eval_extra_rungs", "a_prime", "selection", "pass_criteria_test",
                "quotas", "tg2"}
    sub = dict(a_prime={k for k in set(lk["a_prime"]) | set(c["a_prime"]) if lk["a_prime"].get(k) != c["a_prime"].get(k)},
               selection={k for k in set(lk["selection"]) | set(c["selection"]) if lk["selection"].get(k) !=
                          c["selection"].get(k)},
               pass_criteria_test={k for k in lk["pass_criteria_test"] if lk["pass_criteria_test"][k] !=
                                   c["pass_criteria_test"].get(k)},
               quotas_select={k for k in lk["quotas"]["select"] if lk["quotas"]["select"][k] != c["quotas"]["select"][k]})
    ok = (top == want_top and sub["a_prime"] == {"case_roots"} and sub["selection"] <= {"ladder", "case"} and
          sub["pass_criteria_test"] == {"cases"} and sub["quotas_select"] == {"tail_netoff"} and
          lk["quotas"]["fit_per_case_per_round"] == c["quotas"]["fit_per_case_per_round"])
    check("config_overlay_only", ok, top=sorted(top), sub={k: sorted(v) for k, v in sub.items()})
    bn = json.load(open(os.path.join(S5, "nn2_inloop1", "benign_v1", "bn_config_v2.json")))
    bad = [k for k in SCHEME_KEYS if bn.get(k) != c.get(k)]
    bad += ["a_prime.%s" % k for k in ("flagset", "arm", "lock_code_sha256") if bn["a_prime"][k] != c["a_prime"][k]]
    check("config_scheme_eq_3d", not bad, bad=bad)
    dc = SB.derived_config(c)
    q = {("FIT", cls): BS.cell_quota(dc, "FIT", False, cls) for cls in "MSLE"}
    q.update({("tail", cls): BS.cell_quota(dc, "SELECT", False, cls) for cls in "MSLE"})
    q.update({("case", cls): BS.cell_quota(dc, "SELECT", True, cls) for cls in "MSLE"})
    want = {("FIT", "M"): 150, ("FIT", "S"): 200, ("FIT", "L"): 150, ("FIT", "E"): 150}
    want.update({("tail", x): 17 for x in "MSLE"})
    want.update({("case", x): 100 for x in "MSLE"})
    check("config_quotas_3d_per_case", q == want, quotas={"%s|%s" % k: v for k, v in sorted(q.items())})
    run = "/orcd/scratch/orcd/010/sanaamz/tg2_x"
    rt = TC.run_text(run, open(TC.CONFIG, "rb").read())
    rc_ = json.loads(rt)
    same_else = json.loads(open(TC.CONFIG).read().replace(TC.RUN_TOKEN, run)) == rc_ and TC.RUN_TOKEN not in rt
    roots_ok = all(v["LTJ_CASE_ROOT"] == run + "/cases" and v["G10P_SRC_OUT"] == run + "/ref_out"
                   for v in rc_["a_prime"]["case_roots"].values())
    check("config_run_token", same_else and roots_ok and rt.count(run) == open(TC.CONFIG).read().count(TC.RUN_TOKEN),
          n_tokens=open(TC.CONFIG).read().count(TC.RUN_TOKEN))
    num = [ln for ln in open(TC.CONFIG) if TC._NUM.match(ln.rstrip("\n")) and '"tg2"' not in ln]
    tg2_part = open(TC.CONFIG).read().split('"tg2": {')[1]
    check("config_mantissa_tg2", not any(TC._NUM.match(ln) for ln in tg2_part.split("\n")),
          note="every exponent number of the tg2 block has a mantissa dot", n_lk_exponent_lines_kept=len(num))


def _lk_build_config_unpatched():
    """lk_job.build_config() in a CHILD process without tg2_chain.apply() (this process is patched)"""
    import subprocess
    code = ("import sys, json; sys.path.insert(0, %r); import lk_job as LJ; sys.stdout.write(json.dumps(LJ.build_config()))"
            % os.path.join(S5, "lecoanet_kh2d"))
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout)


# ------------------------------------------------------------------------------------------------ registry
def t_registry():
    import lk_chain as LKC
    import lk_phys as PH
    LKC.install_hooks()
    sys.path.insert(1, LKC.CS16)
    import cs_case as CC
    import cs
    import cs_spinguard2 as G2
    labs = [TP.label(64, k) for k in TP.KAPPAS]
    ok = all(CC.CASES.get(x, {}).get("flow") == "TG2" for x in labs) and \
        CC.FLOWS["TG2"]["win"] * CC.FLOWS["TG2"]["h_parent"] == TP.T_PHYS and CC.FLOWS["TG2"]["t0"] == TP.T0 and \
        cs.QRUNGS["TG2"] == cs.QRUNGS["TGV"] and CC.FLOWS["TGV"]["t0"] == 1.2 and "TGVk0p2_64" in CC.CASES
    check("registry_cs", ok, flows=sorted(CC.FLOWS))
    geo = PH.shape_of(64) == (64, 64, 5) and PH.dx_of(64) == (1 / 64, 1 / 64, 4 / 64) and LKC.is_lk("TG2k0p8_64") and \
        not LKC.is_lk("TGVk0p8_64") and LKC.cells_of("TG2k0p2_64") == 64 * 64 * 5 and LKC.T0 == 1.2 and \
        PH.PAPER["R"] == 0.6 and abs(LKC.CV - 0.9) < 1e-15
    check("registry_geometry", geo, shape=PH.shape_of(64), dx=PH.dx_of(64), cv=LKC.CV, R=PH.PAPER["R"])
    G2.STATE["label"] = "TG2k0p2_64"
    a = G2.abs_guard([0.0, 0.0, 0.0, 0.53, 0.0])
    G2.STATE["label"] = "KHk0p0336_64"
    b = G2.abs_guard([0.0, 0.0, 0.0, 0.53, 0.0])
    G2.STATE["label"] = "TG2k0p2_64"
    c = G2.abs_guard([0.0, 0.2, 0.0, 0.0, 0.0])
    G2.STATE["label"] = None
    check("registry_spinguard", a[0] and not b[0] and not c[0], tg2_rhow=a, kh_rhow=b, tg2_rhou=c)


# ------------------------------------------------------------------------------------------------ guard
def t_guard():
    import argparse
    cfg = J.LJ.load_cfg(TC.CONFIG)
    old = os.environ.pop("SLURM_JOB_ID", None)
    try:
        os.environ["SLURM_JOB_ID"] = "1"
        w1 = J.location_why("/home/sanaamz/tg2_run", cfg)
        w2 = J.location_why("/orcd/scratch/orcd/010/sanaamz/v2_trainer/x", cfg)
        w3 = J.location_why("/orcd/pool/005/sanaamz/x", cfg)
        w4 = J.location_why("/orcd/scratch/orcd/010/sanaamz/big1_tgv2d_smoke_20261203", cfg)
        os.environ["TG2_TEST_RUNGS"] = "20"
        try:
            J.test_switches()
            sw = False
        except SystemExit:
            sw = True
        os.environ.pop("TG2_TEST_RUNGS")
    finally:
        os.environ.pop("SLURM_JOB_ID", None)
        if old:
            os.environ["SLURM_JOB_ID"] = old
    d = tempfile.mkdtemp(prefix="tg2_guard_")
    try:
        J.W(d, os.path.join(d, "x"))
        try:
            J.W(d, os.path.join(os.path.dirname(d), "y"))
            wr = False
        except RuntimeError:
            wr = True
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check("guard_location", w1 and w2 and w3 and not w4 and sw and wr, home=bool(w1), v2tr=bool(w2), pool=bool(w3),
          new_scratch_ok=not w4, test_switch_refused=sw, write_outside_refused=wr)
    E = 5 * 64 * 64 * 5
    tot, per = J.size_bytes([dict(case="TG2k0p2_64")], [dict(case="TG2k0p2_64")] * 2)
    check("guard_size_64", E == 102400 and per["step"] == 9 * E * 8 + 3676 == 7376476 and
          per["record"] == 2 * (5 * E * 8 + 1232) == 2 * 4097232, step=per["step"], rec2=per["record"])
    a = argparse.Namespace(mode="smoke")
    M = J.mode_of(cfg, "smoke", 64)
    F = J.mode_of(cfg, "full", 64)
    check("guard_modes", M["kappas"] == [0.2] and M["rungs"] == [123, 220] and M["max_steps"] == 12 and
          F["kappas"] == [0.2, 0.317, 0.8, 0.252, 0.4] and F["rungs"] == list(TP.CENSUS_RUNGS) and F["max_steps"] is None,
          smoke=M["rungs"], full_n=len(F["rungs"]), mode=a.mode)


# ------------------------------------------------------------------------------------------------ the laptop run
def run_dir():
    r = os.environ.get("TG2_TEST_RUN")
    return r if r and os.path.isdir(r) else None


def t_run():
    r = run_dir()
    if not r:
        for n in ("run_identity", "run_census", "run_select", "run_records", "run_gates", "run_perturbed"):
            skip(n, "TG2_TEST_RUN absent (laptop run folder)")
        return
    import numpy as np
    import lk_chain as LKC
    import v2_stageb as SB
    P = J.R(r)
    grid = int(json.load(open(os.path.join(P["done"], "guard.json")))["grid"])
    if grid != TP.N_GRID and not os.environ.get("SLURM_JOB_ID"):     # the run's test grid registered (its own switch)
        os.environ["LK_CHAIN_TEST_GRIDS"] = str(grid)
    idc = LKC.identity_check(P["identity"])
    check("run_identity", idc["ok"], n=idc["n"], tasks=idc["tasks"][:6], bad=idc["bad"], tg2_bad=idc.get("tg2_bad"))
    rows = J.rcsv(P["census"])
    cfg = J.LJ.load_cfg(P["runcfg"])
    cls = {}
    for x in rows:
        k = SB.class_v2(x, cfg, "index")
        cls[k] = cls.get(k, 0) + 1
    check("run_census", bool(rows) and all(x["case"].startswith("TG2k") and x["flow"] == "TG2" for x in rows),
          steps=len(rows), classes=cls)
    d = tempfile.mkdtemp(prefix="tg2_sel_")
    try:
        SB.select(cfg, P["census"], d)
        same = all(open(os.path.join(d, f), "rb").read() == open(os.path.join(P["sel"], f), "rb").read()
                   for f in ("selected_steps.csv", "selected_passes_netoff.csv"))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    passes = J.rcsv(os.path.join(P["sel"], "selected_passes_netoff.csv"))
    by = {(x["case"], x["rung"], x["n"]): x for x in rows}
    bad = []
    for p in passes:
        c = by[(p["case"], p["rung"], p["n"])]
        k = int(p["k"])
        q = json.loads(c["rates"])[k]
        dof = json.loads(c["d_over_floor"])[k]
        if not (k >= 2 and 0.4 < q <= 2.5 and dof >= 2.0 and int(p["n"]) >= 5 and p["class"] in "MSLE"
                and k in json.loads(c["gate_open_ks"])):
            bad.append(p)
    check("run_select", same and bool(passes) and not bad, reproducible=same, passes=len(passes), bad=len(bad),
          firsts=sum(p["pick"] == "first" for p in passes))
    idx = J.rcsv(os.path.join(P["data"], "record_index.csv"))
    cols_ok = list(idx[0].keys()) == list(SB.INDEX_COLS) + list(J.APPEND_COLS) if idx else False
    man = {x["path"]: x for x in J.rcsv(os.path.join(P["data"], "MANIFEST.csv"))}
    sha_ok = all(man[x["rec_file"].replace(os.sep, "/")]["sha256"] == x["rec_sha256"] == J.sha(
        os.path.join(P["data"], x["rec_file"])) for x in idx)
    vals = all(x["d"] == "2" and x["n_f"] == "4" and x["attempt"] in ("accepted", "rejected") and x["pick"] in
               ("first", "random") and x["part"] in ("FIT", "SELECT_tail", "SELECT_case") for x in idx)
    s0 = np.load(os.path.join(P["data"], idx[0]["step_file"])) if idx else None
    shp = s0 is not None and tuple(s0["S_u"].shape) == (5, 16, 16, 5) and tuple(s0["ustar"].shape) == (5, 16, 16, 5)
    check("run_records", bool(idx) and cols_ok and sha_ok and vals and shp, records=len(idx), cols_ok=cols_ok,
          sha_ok=sha_ok, values_ok=vals, slab_shape_stored=shp)
    gj = json.load(open(os.path.join(P["report"], "gates.json")))
    check("run_gates", gj["ok"] and gj["records"] == len(idx), records=gj["records"], z_max=gj["z_max_all"],
          rhow_rel_max=gj.get("rhow_rel_max_all"), rhow_bitwise_zero_records=gj.get("rhow_bitwise_zero_records"))
    t = tempfile.mkdtemp(prefix="tg2_pert_")
    try:
        x = dict(idx[0])
        z = dict(np.load(os.path.join(P["data"], x["rec_file"])))
        z["d_tight"] = z["d_tight"] * (1.0 + 1e-3)
        np.savez(os.path.join(t, "r.npz"), **z)
        s = np.load(os.path.join(P["data"], x["step_file"]))
        o, _ = J.gate_one(x, s, np.load(os.path.join(t, "r.npz")), True, cfg["tg2"]["gates"], P["data"])
        o2, _ = J.gate_one(x, s, np.load(os.path.join(P["data"], x["rec_file"])), True, cfg["tg2"]["gates"], P["data"])
        z3 = dict(z)
        z3["u"] = np.array(z3["u"])
        z3["u"][3, 0, 0, 0] = 1.0
        np.savez(os.path.join(t, "r3.npz"), **z3)
        o3, _ = J.gate_one(x, s, np.load(os.path.join(t, "r3.npz")), True, cfg["tg2"]["gates"], P["data"])
    finally:
        shutil.rmtree(t, ignore_errors=True)
    check("run_perturbed", o2["ok"] and not o["ne_ok"] and not o3["rhow_ok"] and not o3["z_ok"],
          clean_ok=o2["ok"], perturbed_ne_rel=o["ne_rel"], rhow_perturbed=o3["rhow_rel_max"])


def t_git():
    """no existing file touched: git status of the worktree lists only this new folder (skipped outside a git tree)"""
    import subprocess
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=HERE, capture_output=True,
                             text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as ex:
        skip("git_only_new_folder", "git not available (%s)" % ex)
        return
    if out.returncode != 0:
        skip("git_only_new_folder", "not a git tree")
        return
    lines = [ln for ln in out.stdout.splitlines() if ln.strip()]
    rel = "experiments/S5_3d/big1_tgv2d_20261203/"
    bad = [ln for ln in lines if rel not in ln.replace(os.sep, "/") or not (ln.startswith("??") or ln.startswith("A "))]
    check("git_only_new_folder", not bad, changed=len(lines), outside_or_modified=bad[:5])


def main(argv=None):
    if "--git-only" in (argv or sys.argv[1:]):
        t_git()
        print("test_tg2 git: %d/%d ok, %d skipped" % (sum(v["ok"] for v in RES.values()), len(RES), len(SKIP)))
        return 0 if all(v["ok"] for v in RES.values()) and RES else 1
    pure = "--pure" in (argv or sys.argv[1:])
    print("test_tg2 (%s)" % ("pure" if pure else "all"), flush=True)
    for fn in (t_phys, t_config, t_registry, t_guard) + (() if pure else (t_run, t_git)):
        try:
            fn()
        except Exception as ex:                          # noqa: BLE001  a crashed test is a failed test
            import traceback
            check(fn.__name__ + "_crashed", False, err="%s: %s" % (type(ex).__name__, str(ex)[:300]))
            traceback.print_exc()
    n_ok = sum(v["ok"] for v in RES.values())
    print("test_tg2: %d/%d ok, %d skipped %s" % (n_ok, len(RES), len(SKIP), sorted(SKIP)), flush=True)
    return 0 if n_ok == len(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
