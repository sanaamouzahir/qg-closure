"""E31 CDX state preparation (GPU job only: E4's builder imports jax; NEVER the ORCD login node).

Builds the 128^3 cloud state 'BLOBcm64t_128' (cdx_state.py docstring: the P3 N128_t1.0 output nearest BLOBcm_64's
t0) with E4's OWN builder, imported read-only and unedited: e4_states.build(state, 128) = JAX-Fluids' restart path on
the archived h5 + E2's verification checks (restored primitives bitwise = h5, snapshot compare, h_RK3 = steps.csv
dt_next at the output time = the restart's time-control dt, dt limits reproduce it, wrapper vs EULER stepper, E2 vs
E1 residual bitwise, worker-path f_ref).  The only adaptation is in memory: the registry gets one entry (source
'archive', lane BLOBc, t_target[128] = 0.15003715857914204) and its folder is the E31 pool
(/orcd/pool/005/sanaamz/E31/states/prep/BLOBcm64t_128), not E4's.  Nothing of E4 is written or changed.

Then (numpy only) the CDX state checks, written to results/R/cdx/state_prep.json:
  (1) t and h_RK3 of the built state = the constants the runner / lane DS assert (cdx_state.T0_128, H_128);
  (2) mass / momenta / E_total (P3 diagnostics.py convention: sum * dx^3) vs the P3 run's own record
      (tables/diagnostics.csv, the row at that t) -- for the new 128^3 state AND, as a control of the check itself,
      for BLOBcm_64 (E4 state) vs the 64^3 run's row;
  (3) identity: the conservative restriction preserves the totals (sum R(u) (2dx)^3 = sum u dx^3);
  (4) restriction R(u_128) (2x2x2 average) vs BLOBcm_64's state, per conserved variable relative L2 and in the
      scheme norm (e8_scheme.Norm with BLOBcm_64's scales, e31_rescore.norm_err); the two grids evolved independently
      from t = 0 and t differs by 2.0e-5, so this is a measured difference, not an identity.
A state folder that already holds state.json is NOT rebuilt (never overwritten); the checks run on it.
    sbatch -J e31_CDXprep -o <E31 logs>/%x.%j.log run_py_gpu.slurm <abs path>/cdx_prep_state.py   (FROM E4 code/)
"""
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
E31 = os.path.dirname(CODE)
EXP = os.path.dirname(E31)
E4C = os.path.join(EXP, "E4_followups", "code")
sys.path.insert(0, HERE)
sys.path.insert(0, CODE)
import cdx_state as CS  # noqa: E402
OUT = os.path.join(E31, "results", "R", "cdx", "state_prep.json")


def patch_e4():
    """In-memory registry entry + folder redirect for ('BLOBcm64t', 128) in e4_paths, rebound in e4_states and
    e4_common (they import the names).  Every other state resolves as before."""
    sys.path.insert(0, E4C)
    import e4_paths as EP
    if getattr(EP.all_states, "_cdx", False):
        return EP
    orig_all, orig_dir = EP.all_states, EP.state_dir
    info = {"source": "archive", "lane": "BLOBc", "lane_stem": EP.P3_LANES["BLOBc"][2], "limiters": "on",
            "heater": False, "roles": ["cdx: the 64^3 mmax output time (BLOBcm_64 t0)"],
            "t_target": {CS.GRID: CS.T_TARGET}, "run": {CS.GRID: EP.p3_run("BLOBc", CS.GRID)}, "family": "P3"}

    def all_states():
        d = orig_all()
        d[CS.STATE] = info
        return d

    def state_dir(state, grid):
        if state == CS.STATE:
            assert int(grid) == CS.GRID, grid
            return CS.STATE_DIR
        return orig_dir(state, grid)
    all_states._cdx = state_dir._cdx = True
    EP.all_states, EP.state_dir = all_states, state_dir   # EP.state_files calls the module-global state_dir
    return EP


def p3_row(run, t):
    p = os.path.join(run, "tables", "diagnostics.csv")
    with open(p) as fh:
        rows = [r for r in csv.DictReader(fh)
                if r.get("t") not in (None, "") and abs(float(r["t"]) - t) <= 1e-12 * abs(t)]   # L024: tolerance
    assert len(rows) == 1, (p, t, len(rows))
    return p, rows[0]


def check_totals(u, dx, run, t):
    tot = CS.totals(u, dx)
    p, r = p3_row(run, t)
    out = {"diagnostics_csv": p, "t": t, "t_row": float(r["t"]), "here": tot, "p3": {}, "rel": {}}
    for k in ("mass", "E_total", "momx", "momy", "momz"):
        if r.get(k) not in (None, ""):
            v = float(r[k])
            out["p3"][k] = v
            out["rel"][k] = abs(tot[k] - v) / abs(v) if k in ("mass", "E_total") else abs(tot[k] - v) / abs(out["p3"].get("mass", 1.0) or 1.0)
    out["pass"] = bool(out["rel"].get("mass", 1.0) <= 1e-12 and out["rel"].get("E_total", 1.0) <= 1e-12)
    return out


def main():
    EP = patch_e4()
    import numpy as np
    fs = EP.state_files(CS.STATE, CS.GRID)
    assert fs["dir"] == CS.STATE_DIR, fs
    rec = {"what": "E31 CDX state prep (BLOBcm64t_128)", "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "job": os.environ.get("SLURM_JOB_ID"), "state_dir": CS.STATE_DIR}
    if os.path.exists(fs["meta"]):
        rec["build"] = "skipped: state.json present (never overwritten)"
    else:
        import e4_states as BS                           # imports jax (x64) -> GPU job only
        import e4_common as EC
        BS.all_states, BS.state_dir, BS.state_files = EP.all_states, EP.state_dir, EP.state_files
        EC.all_states, EC.state_files = EP.all_states, EP.state_files
        rec["build"] = {"verified": bool(BS.build(CS.STATE, CS.GRID))}
    meta = json.load(open(fs["meta"]))
    rec["meta"] = {k: meta.get(k) for k in ("t", "h_RK3", "verified", "u_sha256", "f_ref_sha256", "failures")}
    rec["meta"]["source"] = meta.get("source")
    C = rec["checks"] = {}
    C["t_h_vs_runner_constants"] = {"t": meta["t"], "T0_128": CS.T0_128, "h_RK3": meta["h_RK3"], "H_128": CS.H_128,
                                    "t_equal": meta["t"] == CS.T0_128, "h_equal": meta["h_RK3"] == CS.H_128}
    C["t_h_vs_runner_constants"]["pass"] = C["t_h_vs_runner_constants"]["t_equal"] and C["t_h_vs_runner_constants"]["h_equal"]
    case = json.load(open(fs["case"]))
    dx = (float(case["domain"]["x"]["range"][1]) - float(case["domain"]["x"]["range"][0])) / int(case["domain"]["x"]["cells"])
    u = np.load(fs["u"])
    assert u.dtype == np.float64 and u.shape == (5, 128, 128, 128), (u.dtype, u.shape)
    run128 = EP.p3_run("BLOBc", 128)
    C["totals_128_vs_P3"] = check_totals(u, dx, run128, float(meta["t"]))
    f64 = EP.state_files("BLOBcm", 64)
    m64 = json.load(open(f64["meta"]))
    assert m64["t"] == CS.T0_64 and m64["h_RK3"] == CS.H_64, (m64["t"], m64["h_RK3"])
    u64 = np.load(f64["u"])
    C["totals_64_vs_P3_control"] = check_totals(u64, 2.0 * dx, EP.p3_run("BLOBc", 64), float(m64["t"]))
    ur = CS.restrict2(u)
    t_r, t_u = CS.totals(ur, 2.0 * dx), CS.totals(u, dx)
    C["restriction_preserves_totals"] = {k: abs(t_r[k] - t_u[k]) / max(abs(t_u[k]), 1e-300) for k in ("mass", "E_total")}
    C["restriction_preserves_totals"]["pass"] = max(C["restriction_preserves_totals"].values()) <= 1e-13
    sys.path.insert(0, CODE)
    from e31_rescore import norm_err
    C["restricted_128_vs_BLOBcm_64"] = {"rel_l2_per_var": CS.rel_l2_per_var(ur, u64),
                                        "scheme_norm_vs_64": norm_err(ur, u64), "t_128": meta["t"], "t_64": m64["t"],
                                        "dt_mismatch": meta["t"] - m64["t"],
                                        "note": "independent evolutions from t = 0 at two grids; not an identity"}
    rec["pass"] = bool(meta.get("verified") is True and C["t_h_vs_runner_constants"]["pass"]
                       and C["totals_128_vs_P3"]["pass"] and C["totals_64_vs_P3_control"]["pass"]
                       and C["restriction_preserves_totals"]["pass"])
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1, default=str)
        fh.write("\n")
    os.replace(tmp, OUT)
    print(json.dumps(rec, indent=1, default=str))
    print("== CDX STATE PREP %s" % ("PASS" if rec["pass"] else "FAIL"))
    return 0 if rec["pass"] else 4


if __name__ == "__main__":
    sys.exit(main())
