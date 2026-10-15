"""E31 DXA state preparation: the hot conduction bump at 128^3 ('HOTCOND', 128) -- GPU job only (imports jax through
the E8 production modules; NEVER the ORCD login node).

Builder = a copy of e8b_gpu2.build_hotcond (E8b Addendum 2 part 4; the builder of HOTCOND_64 that E11 trackD ran,
state sha 66e4703a), with exactly these declared changes (ONE change = the grid, same physical bump):
  (1) grid 128; the case / numerics files come from the weak heater at 128^3 (Q1a_128, E4 L7 state) instead of
      Q1a_64 -- asserted identical to Q1a_64's apart from the cell counts (domain.x/y/z.cells) and general.save_path;
  (2) the bump parameters are HOTCOND_64's RECORDED values (not recomputed from the 128^3 base): T_background
      0.392556133496859 (= max T of Q1a_64; recomputed here from Q1a_64 as a control, must be bit-equal), p 6e-4
      (= median p of Q1a_64, same control), sigma = 6 dx_64 = 12 dx_128 = 0.09375 (same PHYSICAL width), centre
      (0.5, 0.5, 0.5) (the builder's formula on the 128^3 centres gives the same point);
  (3) the step unit h_RK3 = h_64 / 4 exactly (8.076197536638303e-09): the 128^3 times are then exact multiples of the
      64^3 reference checkpoints (c_128 = 4 c_64).  The builder's own rule (0.9 x 2.51 / |lambda_max(J_G)|, power
      iteration, seed 5903) is still evaluated and recorded with the acoustic step; PASS requires
      dt_cond_128 < h_ac (conduction binds, as at 64^3) and h_unit <= dt_cond_128 / 0.9 (RK3 at the unit step inside
      its stability bound 2.51 / |lambda|).
Everything else is build_hotcond's: point values at the cell centres, rho = p / (R T), zero velocity,
E = p / (gamma - 1), active forcings switched off, f_C_lane.npy = f(u0) with the case's own (stock, WENO5-Z) f.
Output folder: /orcd/pool/005/sanaamz/E31/states/prep/HOTCOND_128 (never overwritten: an existing state.json is kept
and only the checks run).  Nothing of E8 / E8b / E11 is written (E8's output paths redirected in memory).
Checks, written to results/R/dxa/hot_prep.json:
  (a) control: Tbg / p recomputed from Q1a_64 == HOTCOND_64's recorded desc (bit-equal);
  (b) case / numerics of Q1a_128 vs Q1a_64: only the cell counts and save_path differ;
  (c) state sanity: p uniform (max |p - p0| / p0), velocity 0, T max / Tbg, mass and E_total vs HOTCOND_64's
      (point-sampled Gaussian: O(dx^2) difference expected, reported);
  (d) restriction R(u_128) vs HOTCOND_64's u per conserved variable (a measured O(dx^2) sampling difference);
  (e) h: dt_cond_128, h_ac, h_unit, ratios (PASS rule above).
    sbatch -J e31_DXAprep -o <E31 logs>/%x.%j.log run_py_gpu.slurm <abs path>/dxa_prep_hot.py   (FROM E4 code/)
"""
import copy
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
E31 = os.path.dirname(CODE)
EXP = os.path.dirname(E31)
E8B_CODE = os.path.join(EXP, "E8b_order_diagnosis", "code")
HOT64_DIR = os.path.join(EXP, "E11_overnight_autonomy", "results", "trackD", "states", "HOTCOND_64")   # read-only
sys.path.insert(0, HERE)
import dxa_state as DXA  # noqa: E402
OUT = os.path.join(E31, "results", "R", "dxa", "hot_prep.json")
RED = os.path.join(DXA.P31, "DXA", "e8_redirect")


def case_diff(a, b, path=""):
    """Leaf paths where two json trees differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += case_diff(a.get(k), b.get(k), path + "." + str(k))
        return out
    return [] if a == b else [path]


def main():
    sys.path.insert(0, E8B_CODE)
    import e8b_gpu as G
    G._jax_imports()                                   # E8 production modules (read-only); paths redirected below
    np, P, C, S6, WK, E = G.np, G.P, G.C, G.S6, G.WK, G.E
    for k, v in (("RESULTS_DIR", RED), ("ENTRIES_DIR", os.path.join(RED, "entries")),
                 ("HIST_DIR", os.path.join(RED, "histories")), ("STEPS_DIR", os.path.join(RED, "steps")),
                 ("ATTEMPTS_DIR", os.path.join(RED, "attempts")), ("CLAIMS_DIR", os.path.join(RED, "claims")),
                 ("LOGS_DIR", os.path.join(RED, "logs")), ("PROGRESS_LOG", os.path.join(RED, "logs", "e8.log")),
                 ("REPORT_DIR", os.path.join(RED, "report")), ("STOP_FILE", os.path.join(RED, "STOP"))):
        setattr(P, k, v)                               # in-memory redirect: E8 / E8b files never written
    import e6_state as ST
    fs = DXA.register_e6(ST)                           # ('HOTCOND', 128) -> E31 pool; source e8 entry
    assert fs["dir"] == DXA.HOT_DIR, fs
    E.assert_l40s()
    rec = {"what": "E31 DXA state prep (HOTCOND_128)", "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "job": os.environ.get("SLURM_JOB_ID"), "state_dir": DXA.HOT_DIR, "checks": {}}
    Ck = rec["checks"]
    name, grid = DXA.HOT_STATE, DXA.HOT_GRID
    h_unit = DXA.ST_[(name, grid)][1]
    B = ST.State("Q1a", 128)
    B64 = ST.State("Q1a", 64)
    case, num = copy.deepcopy(B.case), copy.deepcopy(B.num)
    dk = case_diff(B.case, B64.case)
    allowed = {".domain.x.cells", ".domain.y.cells", ".domain.z.cells", ".general.save_path"}
    phys = (".material_properties", ".boundary_conditions", ".domain", ".forcings")   # must be equal (bar the cells)
    bad = [p for p in dk if p not in allowed and p.startswith(phys)]
    Ck["b_case_num_vs_Q1a_64"] = {"case_paths_differing": dk, "expected_only": sorted(allowed),
                                  "physics_paths_differing": bad, "num_equal": B.num == B64.num,
                                  "pass": not bad and B.num == B64.num,
                                  "rule": "material / boundary / domain (bar cells) / forcings and the numerics file "
                                          "equal; other differing paths (names, output) recorded"}
    eos = case["material_properties"]["equation_of_state"]
    g, R = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
    _, _, p64b, T64b = (np.asarray(x) for x in WK._prims(np.asarray(B64.u), g, R))
    D = DXA.HOT64_DESC
    Tbg, pbg = float(D["T_background"]), float(D["p_uniform"])
    Ck["a_control_Tbg_p_from_Q1a_64"] = {"Tbg_recomputed": float(np.max(T64b)), "p_recomputed": float(np.median(p64b)),
                                         "Tbg_recorded": Tbg, "p_recorded": pbg,
                                         "pass": float(np.max(T64b)) == Tbg and float(np.median(p64b)) == pbg}
    xs, dxs, Ls = zip(*[WK._centers(case, ax, grid) for ax in ("x", "y", "z")])
    dx64 = Ls[0] / 64.0
    sig = D["sigma_cells_64"] * dx64
    assert sig == 12.0 * dxs[0], (sig, dxs)
    cx_ = [float(xx[0] - 0.5 * d + 0.5 * L) for xx, d, L in zip(xs, dxs, Ls)]
    assert cx_ == D["center"], (cx_, D["center"])
    meta_path = fs["meta"]
    if os.path.exists(meta_path):
        rec["build"] = "skipped: state.json present (never overwritten)"
    else:
        changes = {}
        r2 = ((xs[0] - cx_[0]) ** 2)[:, None, None] + ((xs[1] - cx_[1]) ** 2)[None, :, None] + \
            ((xs[2] - cx_[2]) ** 2)[None, None, :]
        T = Tbg * (1.0 + 3.0 * np.exp(-r2 / (2.0 * sig ** 2)))
        rho = pbg / (R * T)
        u = np.stack([rho, 0 * rho, 0 * rho, 0 * rho, pbg / (g - 1.0) + 0 * rho])
        af = num.get("active_forcings")
        if isinstance(af, dict):
            changes["active_forcings_original"] = copy.deepcopy(af)
            for kk, vv in af.items():
                if vv is True:
                    af[kk] = False
        desc = {"T_background": Tbg, "T_background_rule": "HOTCOND_64 recorded value (max T of Q1a_64)",
                "p_uniform": pbg, "p_rule": "HOTCOND_64 recorded value (median p of Q1a_64)",
                "peak_over_background": 4.0, "sigma_cells": 12.0, "sigma_cells_64": D["sigma_cells_64"],
                "sigma_physical": sig, "center": cx_,
                "kappa": case["material_properties"]["transport"]["thermal_conductivity"]}
        rho_, vel_, p_, T_ = WK._prims(u, g, R)
        cmax = float(np.max(np.sqrt(g * p_ / rho_) + np.max(np.abs(vel_), axis=0)))
        h_ac = 0.9 * min(dxs) / cmax
        meta0 = {"t": 0.0, "h_RK3": h_unit, "lane_limiters": B.meta.get("lane_limiters"), "synthetic": name,
                 "base_state": "Q1a_128 (case / numerics); bump parameters of HOTCOND_64 (E31 DXA)", "desc": desc,
                 "changes": changes, "builder": "copy of e8b_gpu2.build_hotcond with the DXA changes (1)-(3)"}
        WK._write_state(name, grid, u, case, num, meta0)
        S = ST.State(name, grid)
        ops = C.Ops(S)
        assert ops.sc is not None, ops.scalar_error
        uj = S.u
        pw = C.K2.power_iteration(lambda v: ops._jG(uj, v), E.random_unit(uj.shape, 5903), rtol=1e-3, maxit=300)
        lam = pw.get("lambda")
        lam_re = lam.get("re") if isinstance(lam, dict) else pw.get("rq")
        h_cond = 0.9 * 2.51 / abs(float(lam_re))
        srcs = {"acoustic_CFL0.9": h_ac, "cmax": cmax, "lambda_max_JG": lam_re,
                "conduction_RK3_0.9x2.51/|lambda|": h_cond, "power_status": pw.get("status"),
                "power_its": pw.get("its"), "unit_rule": "h_64 / 4 exactly (DXA declared change 3)",
                "h_unit_over_dt_cond_128": h_unit / h_cond}
        meta = dict(meta0, h_RK3=h_unit, h_RK3_sources=srcs)
        WK._write_state(name, grid, u, case, num, meta)
        S = ST.State(name, grid)
        ops = C.Ops(S)
        fC = S6.sync(ops._f(S.u))
        pf = fs["f_ref"]
        np.save(pf + ".tmp.npy", np.asarray(fC))
        os.replace(pf + ".tmp.npy", pf)
        rec["build"] = {"h_sources": srcs, "desc": desc, "changes": changes}
    meta = json.load(open(meta_path))
    srcs = meta.get("h_RK3_sources") or {}
    hc, hac = srcs.get("conduction_RK3_0.9x2.51/|lambda|"), srcs.get("acoustic_CFL0.9")
    Ck["e_step_unit"] = {"h_unit": meta["h_RK3"], "h_unit_expected": h_unit, "dt_cond_128": hc, "h_ac": hac,
                         "dt_cond_64": DXA.HOT_H64, "dt_cond_64_over_128": (DXA.HOT_H64 / hc) if hc else None,
                         "pass": bool(meta["h_RK3"] == h_unit and hc and hac and hc < hac
                                      and h_unit <= hc / 0.9 * (1.0 + 1e-12))}
    u = np.load(fs["u"])
    assert u.dtype == np.float64 and u.shape == (5, 128, 128, 128), (u.dtype, u.shape)
    u64 = np.load(os.path.join(HOT64_DIR, "output", "state.npy"))
    m64 = json.load(open(os.path.join(HOT64_DIR, "output", "state.json")))
    assert m64.get("u_sha256") == D["u_sha256_64"], m64.get("u_sha256")
    rho_, vel_, p_, T_ = (np.asarray(x) for x in WK._prims(u, g, R))
    t128, t64 = DXA.totals(u, dxs[0]), DXA.totals(u64, dx64)
    Ck["c_state_sanity"] = {"p_uniform_max_rel": float(np.max(np.abs(p_ - pbg)) / pbg),
                            "velocity_max_abs": float(np.max(np.abs(vel_))), "T_max_over_Tbg": float(np.max(T_)) / Tbg,
                            "totals_128": t128, "totals_64": t64,
                            "mass_rel_128_vs_64": abs(t128["mass"] - t64["mass"]) / abs(t64["mass"]),
                            "E_total_rel_128_vs_64": abs(t128["E_total"] - t64["E_total"]) / abs(t64["E_total"]),
                            "note": "point-sampled Gaussian on two grids: O(dx^2) mass difference expected; E is "
                                    "uniform (p / (gamma - 1)) so E_total agrees to round-off"}
    Ck["c_state_sanity"]["pass"] = bool(Ck["c_state_sanity"]["p_uniform_max_rel"] <= 1e-14
                                        and Ck["c_state_sanity"]["velocity_max_abs"] == 0.0
                                        and Ck["c_state_sanity"]["E_total_rel_128_vs_64"] <= 1e-12
                                        and Ck["c_state_sanity"]["mass_rel_128_vs_64"] <= 1e-2)
    ur = DXA.restrict2(u)
    sys.path.insert(0, CODE)
    from e31_rescore import norm_err
    Ck["d_restricted_128_vs_HOTCOND_64"] = {"rel_l2_per_var": DXA.rel_l2_per_var(ur, u64),
                                            "scheme_norm_vs_64": norm_err(ur, u64),
                                            "note": "point values vs point values on two grids: a measured O(dx^2) "
                                                    "sampling difference, not an identity"}
    rec["meta"] = {k: meta.get(k) for k in ("t", "h_RK3", "verified", "u_sha256", "synthetic", "base_state")}
    rec["pass"] = bool(meta.get("verified") is True and all(Ck[k]["pass"] for k in
                       ("a_control_Tbg_p_from_Q1a_64", "b_case_num_vs_Q1a_64", "c_state_sanity", "e_step_unit")))
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1, default=str)
        fh.write("\n")
    os.replace(OUT + ".tmp", OUT)
    print(json.dumps(rec, indent=1, default=str))
    print("== DXA HOT PREP %s" % ("PASS" if rec["pass"] else "FAIL"))
    return 0 if rec["pass"] else 4


if __name__ == "__main__":
    sys.exit(main())
