"""check_outputs.py -- asserts that a grid_study.py run wrote EVERY recorded quantity: present, finite, right shape, right
cadence (the sample steps of the run's own schedule; a partial smoke run: the prefix of it).  numpy only.
11 Nov late fixes: every new name (A1 A2 A3 A4 A6 B5 B8) and the identities Parseval (sum E_u = 1/2 v_rms^2),
E_u_sol + E_u_dil = E_u, mode counts = a direct count (sum N^3), mass rate ~ 0, KH slab = row at 64^3.
The required lists below are Sanaa's 11 Nov list, written out independently of grid_study.py (a quantity silently dropped
from the run code fails here).
    python -B check_outputs.py RUN_DIR [RUN_DIR ...]      exit 0 all pass, 1 any failure (each failure printed)
"""
import json
import math
import os
import sys

import numpy as np

SCALARS = [  # energy, enstrophy, dissipation budget
    "E_kin", "E_th", "E_tot", "mass", "enstrophy", "eps_visc", "p_dilatation", "dEkin_dt", "eps_num", "eps_num_simple",
    "numerical_share", "numerical_share_simple", "dEtot_dt", "dEth_dt",
    # velocity
    "v_rms", "v_max", "u_rms", "v_rms_comp", "w_rms", "v_mean_x", "v_mean_y", "v_mean_z", "speed_min", "speed_mean",
    # temperature, density, pressure, entropy
    "T_min", "T_max", "T_mean", "T_rms", "rho_min", "rho_max", "rho_mean", "rho_rms", "p_min", "p_mean", "p_rms", "p_max",
    "entropy_mean", "entropy_rms", "entropy_min", "entropy_max",
    # Mach, dimensionless numbers
    "mach_max", "mach_mean", "c_mean", "Re_global", "Ma_global", "Pr", "Pe_global", "Pe_local_gradlength",
    # heat
    "heat_flux_mean", "heat_flux_max", "kappa_mean", "kappa_max", "kappa_min", "alpha_cp_mean", "alpha_cv_max",
    "grad_T_rms", "grad_T_max", "Pe_cell_max", "Pe_cell_mean", "Pe_cell_min",
    # CFL
    "cfl_acoustic", "cfl_advective", "cfl_thermal_cv_3d", "cfl_viscous_3d",
    # gradients
    "dilatation_rms", "dilatation_max", "vorticity_max", "grad_v_rms", "grad_v_max",
    # bookkeeping
    "step", "t", "dt", "wall_s",
    # 11 Nov late fixes: momentum means + mass-rate identity (A1), spectral-derivative enstrophy (B8 / B7)
    "mom_mean_x", "mom_mean_y", "mom_mean_z", "dmass_dt", "enstrophy_spectral"]
SCALARS_KH = ["theta_momentum", "theta_thermal", "delta_vorticity_lower", "delta_vorticity_upper", "mixing_width_T_10_90",
              "v_rms_transverse", "cells_across_layer_vorticity", "cells_across_layer_momentum", "cells_across_layer_mixing"]
SHELL = ["E_u", "E_sqrtrho_u", "enstrophy_spectrum", "E_uu", "E_vv", "E_ww", "E_dilatational", "E_T", "E_rho",
         # B8: pressure, entropy, total-energy and momentum spectra; solenoidal / dilatational split of E_u
         "E_p", "E_entropy", "E_Etot", "E_mom", "E_u_sol", "E_u_dil"]
HIST = {"Pe_cell_hist": 56, "Pe_local_hist": 80, "pdf_dudx_norm": 80, "pdf_dvdx_norm": 80, "pdf_vorticity_mag_norm": 80,
        "pdf_dilatation_norm": 80, "pdf_T": 80, "pdf_rho": 80, "pdf_mach": 80}
KH1D = ["E1x_%s_%s" % (v, y) for y in ("y025", "y075") for v in ("u", "v", "w", "T")]
KH1D_SLAB = ["E1x_slab_%s_%s" % (v, y) for y in ("y025", "y075") for v in ("u", "v", "w", "T")]       # B5
META = ["meta_k_phys_shell", "meta_k_phys_1d", "meta_log10_Pe_cell_edges", "meta_log10_Pe_local_edges", "meta_mode_count"]
META_KH = ["meta_kh_slab_rows", "meta_kh_slab_bounds_target", "meta_kh_slab_bounds_covered"]
RESULT = ["status", "steps_done", "n_total", "complete", "wall_s", "solver_counters", "profile", "gmres_iters_per_solve",
          "ledger", "n_segments", "segments", "wall_s_this_segment"]                                  # A2, A3
LEDGER_NA = ["picard_passes", "J_f", "accepted", "rejected", "pieces", "depth"]
PROVENANCE = ["main_root", "deploy_commit_txt", "deploy_manifest_sha256", "hostname", "jax_version", "jaxlib_version",
              "modules"]                                                                              # A4
SOLVE_COLS = ["step", "stage", "kind", "iterations", "rel_true", "nB"]                                 # A6


def direct_mode_count(N):
    """modes per shell by direct enumeration (independent of the run's binning code)"""
    nb = int(math.ceil(math.sqrt(3.0) * N / 2.0)) + 2
    cnt = np.zeros(nb, dtype=np.int64)
    ks = np.array([k if k < N - N // 2 else k - N for k in range(N)])
    k2 = np.add.outer(np.add.outer(ks ** 2, ks ** 2), ks ** 2)
    for s_, c_ in zip(*np.unique(np.rint(np.sqrt(k2)).astype(np.int64), return_counts=True)):
        cnt[s_] += c_
    return cnt
FULL = ("t0_initial", "spinup_end_t0", "mid_window", "window_end_T")


def check(d):
    bad = []
    ok = lambda c, msg: c or bad.append(msg)                          # noqa: E731
    info = json.load(open(os.path.join(d, "run_info.json")))
    res = json.load(open(os.path.join(d, "result.json")))
    rows = json.load(open(os.path.join(d, "scalars.json")))
    sp = np.load(os.path.join(d, "spectra.npz"))
    N, case = int(info["N"]), info["case"]
    samples = info["samples"]
    done = int(res["steps_done"])
    want = [s for s in samples if s <= done]
    steps = [int(r["step"]) for r in rows]
    ok(steps == want, "cadence: steps %s... != schedule %s..." % (steps[:6], want[:6]))
    ok(list(sp["steps"]) == want, "spectra cadence differs from the schedule")
    req = SCALARS + (SCALARS_KH if case == "KH" else [])
    for k in req:
        vals = [r.get(k) for r in rows]
        ok(all(v is not None for v in vals), "scalar %s missing" % k)
        if all(isinstance(v, (int, float)) for v in vals):
            ok(all(math.isfinite(v) for v in vals), "scalar %s not finite" % k)
    ts = [r["t"] for r in rows]
    ok(all(b > a for a, b in zip(ts, ts[1:])), "sample times not increasing")
    nb = int(math.ceil(math.sqrt(3.0) * N / 2.0)) + 2
    for k in SHELL:
        ok(k in sp.files and sp[k].shape == (len(want), nb), "shell spectrum %s shape %s" % (
            k, sp[k].shape if k in sp.files else None))
        if k in sp.files:
            floor = -1e-13 * float(np.max(np.abs(sp[k]))) if k == "E_u_sol" else 0.0       # E_u - E_u_dil: round-off
            ok(bool(np.all(np.isfinite(sp[k]))) and bool(np.all(sp[k] >= floor)), "shell spectrum %s not finite / negative" % k)
    for k, n in HIST.items():
        ok(k in sp.files and sp[k].shape == (len(want), n), "histogram %s shape" % k)
        if k in sp.files:
            ok(bool(np.allclose(sp[k].sum(axis=1), 1.0, atol=1e-9)), "histogram %s does not sum to 1 (out of range?)" % k)
    if case == "KH":
        for k in KH1D + KH1D_SLAB:
            ok(k in sp.files and sp[k].shape == (len(want), N // 2 + 1), "KH 1-D spectrum %s shape" % k)
        for k in META_KH:
            ok(k in sp.files and sp[k].shape == (2, 2), "meta %s missing / shape" % k)
        if "meta_kh_slab_bounds_target" in sp.files and N >= 64:
            ok(bool(np.allclose(sp["meta_kh_slab_bounds_target"], sp["meta_kh_slab_bounds_covered"], rtol=0, atol=1e-15)),
               "KH slab: covered rows != the target slab at N >= 64")
        if N == 64:                                     # one row = the slab at 64^3: the slab spectra equal the row ones
            for a_, b_ in zip(KH1D, KH1D_SLAB):
                if a_ in sp.files and b_ in sp.files:
                    ok(bool(np.allclose(sp[a_], sp[b_], rtol=1e-12, atol=1e-300)), "KH slab != row at 64^3 (%s)" % b_)
    for k in META:
        ok(k in sp.files, "meta %s missing" % k)
    if "meta_mode_count" in sp.files:
        ok(bool(np.array_equal(np.rint(sp["meta_mode_count"]).astype(np.int64), direct_mode_count(N))),
           "mode count per shell != direct count")
        ok(int(round(float(sp["meta_mode_count"].sum()))) == N ** 3, "mode counts do not sum to N^3")
    # B7 Parseval: sum of E_u over shells = 1/2 mean |v|^2 = 1/2 v_rms^2; B8 split: E_u_sol + E_u_dil = E_u
    if "E_u" in sp.files and len(rows) == sp["E_u"].shape[0]:
        for i, r in enumerate(rows):
            ok(abs(float(sp["E_u"][i].sum()) - 0.5 * r["v_rms"] ** 2) <= 1e-10 * 0.5 * r["v_rms"] ** 2,
               "Parseval: sum E_u != 1/2 v_rms^2 at step %d" % r["step"])
            if "E_u_sol" in sp.files and "E_u_dil" in sp.files:
                ok(bool(np.allclose(sp["E_u_sol"][i] + sp["E_u_dil"][i], sp["E_u"][i], rtol=0,
                                    atol=1e-12 * float(sp["E_u"][i].sum()))), "E_u_sol + E_u_dil != E_u at step %d" % r["step"])
    for r in rows:
        if "dmass_dt" in r:
            ok(abs(r["dmass_dt"]) <= 1e-8 * max(1.0, abs(r["mass"])), "mass rate not ~0 at step %d" % r["step"])
    # run records: ledger, segments (A2, A3), provenance (A4), solves (A6)
    for k in RESULT:
        ok(k in res, "result.json: %s missing" % k)
    led = res.get("ledger") or {}
    ok(isinstance(led.get("counts"), dict) and isinstance(led.get("totals_by_key"), dict), "ledger counts missing")
    ok(all(k in (led.get("not_applicable") or {}) for k in LEDGER_NA), "ledger n/a fields missing")
    ok(isinstance(res.get("segments"), list) and len(res.get("segments") or []) == res.get("n_segments"),
       "segments list != n_segments")
    prov = info.get("provenance") or {}
    for k in PROVENANCE:
        ok(k in prov, "run_info provenance: %s missing" % k)
    ok(isinstance(info.get("gas"), list) and len(info["gas"]) == 2, "run_info gas missing")
    sp_ = os.path.join(d, "solves.json")
    ok(os.path.exists(sp_), "solves.json missing")
    if os.path.exists(sp_):
        sj = json.load(open(sp_))
        ok(sj.get("columns") == SOLVE_COLS, "solves.json columns")
        srows = sj.get("rows", [])
        ok(all(all(c in s_ for c in SOLVE_COLS) and 1 <= int(s_["stage"]) <= 3 and 1 <= int(s_["step"]) <= done
               for s_ in srows), "solves.json rows malformed")
        ok(len(srows) == 3 * done, "solves.json: %d rows for %d steps (ARK3: 3 solves per step)" % (len(srows), done))
        ok(len(srows) == (res.get("gmres_iters_per_solve") or {}).get("n", 0), "solves.json != GMRES summary n")
    if "meta_k_phys_shell" in sp.files:
        ok(abs(sp["meta_k_phys_shell"][1] - 2 * math.pi) < 1e-12, "k_phys not 2 pi index / L")
    # identity checks (lesson 3): energy split and Parseval of the kinetic spectrum (u-weighted, all shells)
    for r in rows:
        ok(abs(r["E_th"] + r["E_kin"] - r["E_tot"]) <= 1e-10 * abs(r["E_tot"]), "E_th + E_kin != E_tot at step %d" % r["step"])
    ok(abs(rows[0]["dEtot_dt"]) <= 1e-8 * max(1.0, abs(rows[0]["E_tot"])), "total energy rate not ~0 (periodic, no source)")
    sched = info["schedule"]["full_fields"]
    for w in FULL:
        if sched[w] <= done:
            p = os.path.join(d, "field_%s_N%d.npy" % (w, N))
            ok(os.path.exists(p), "full field %s missing" % w)
            if os.path.exists(p):
                a = np.load(p, mmap_mode="r")
                ok(a.shape == (5, N, N, N) and bool(np.all(np.isfinite(a))), "full field %s shape/finite" % w)
                for m in (64, 128):
                    if m < N:
                        q = os.path.join(d, "field_%s_restricted%d.npy" % (w, m))
                        ok(os.path.exists(q) and np.load(q, mmap_mode="r").shape == (5, m, m, m), "restricted %s %d" % (w, m))
                        if os.path.exists(q):
                            b = np.load(q)
                            ok(abs(b[0].mean() - float(np.asarray(a[0]).mean())) <= 1e-12 * abs(b[0].mean()),
                               "restriction does not conserve mass (%s, %d)" % (w, m))
    ok(res.get("profile", {}).get("step_mean_s") is not None or done < 3, "no step timing in result.json")
    return bad


def main(argv):
    fails = 0
    for d in argv:
        if os.path.exists(os.path.join(d, "guard_stopped.json")):
            print("NOTE %s stopped by the guard: %s" % (d, json.load(open(os.path.join(d, "guard_stopped.json"))).get("status")))
        try:
            b = check(d)
        except Exception as ex:                                      # noqa: BLE001
            b = ["%s: %s" % (type(ex).__name__, ex)]
        print("%s %s" % ("PASS" if not b else "FAIL", d))
        for m in b:
            print("   - " + m)
        fails += bool(b)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
