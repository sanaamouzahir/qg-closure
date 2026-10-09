"""Smoke test of every new code path (E5b, E5c, E5d, E5e, E5f) on one small state before the production launch.
Records nothing (entries are not written).  GPU job only:  sbatch -J e5_smoke run_py_gpu.slurm e5_smoke.py [state grid]
"""
import sys
import time
import traceback

import e5_worker as W
import e5_paths as P

state = sys.argv[1] if len(sys.argv) > 1 else "H1"
grid = int(sys.argv[2]) if len(sys.argv) > 2 else 64
cx = W.Ctx(state, grid)
g = W.scalar_gate(cx)
print("gate", g, flush=True)
DW, EW, FW = W._mods()
BW = W._e5b()
import e5d_scheme as D  # noqa: E402
import e5e_krylov as KE  # noqa: E402

results = {}


def run(name, fn, *a, **k):
    t0 = time.perf_counter()
    try:
        out = fn(*a, **k)
        row = out[0] if isinstance(out, tuple) else out
        st = row.get("status") if isinstance(row, dict) else "?"
        short = {kk: vv for kk, vv in row.items() if isinstance(vv, (int, float, str, bool))} if isinstance(row, dict) else {}
        print("SMOKE %-28s %-14s %6.1fs %s" % (name, st, time.perf_counter() - t0, str(short)[:600]), flush=True)
        results[name] = st
    except Exception:
        print("SMOKE %-28s RAISED %6.1fs\n%s" % (name, time.perf_counter() - t0, traceback.format_exc()), flush=True)
        results[name] = "RAISED"


run("BSELF", BW.run_BSELF, cx, {})
run("P1", BW.run_P1, cx, {})
run("P2_x20", BW.run_P2, cx, {"h_mult": 20})
run("P3_x20", BW.run_P3, cx, {"h_mult": 20})
run("P4_rus", BW.run_P4, cx, {"flux": "rus"})
run("P4_hllc", BW.run_P4, cx, {"flux": "hllc"})
run("C2", DW.run_C2, cx, {})
run("C3", DW.run_C3, cx, {})
run("C1_x20", DW.run_C1, cx, {"h_mult": 20})
run("C4_x20", DW.run_C4, cx, {"h_mult": 20})
run("C5", DW.run_C5, cx, {})
run("EESTD", DW.run_EESTD, cx, {"h_mult": 20})
run("CAD_M8b", DW.run_CAD, cx, {"h_mult": 20, "prec": "M8b"})
run("CAD_M8c", DW.run_CAD, cx, {"h_mult": 20, "prec": "M8c"})
run("KVAL", DW.run_KVAL, cx, {"h_mult": 20})
for c in ({"prec": "M8a", "stencil": "H4", "flux": "rus", "restart": 10, "outer": "fgmres", "eta": 0.1, "tol": None},
          {"prec": "M8a", "stencil": "H2", "flux": "hllc", "restart": 20, "outer": "fgmres", "eta": 0.01, "tol": None},
          {"prec": "M8b", "stencil": "H4", "flux": None, "restart": 10, "outer": "fgmres", "eta": 1.0, "tol": None},
          {"prec": "M8c", "stencil": None, "flux": "rus", "restart": 10, "outer": "fgmres", "eta": 0.1, "tol": None},
          {"prec": "M8f", "stencil": None, "flux": "rus", "restart": 10, "outer": "fgmres", "eta": 0.1, "tol": None},
          {"prec": "M8a", "stencil": "H4", "flux": "rus", "restart": 10, "outer": "gcr", "eta": 0.1, "tol": None},
          {"prec": "M8a", "stencil": "H4", "flux": "rus", "restart": 10, "outer": "bicgstab", "eta": 0.1, "tol": None},
          {"prec": "M8a", "stencil": "H4", "flux": "rus", "restart": 10, "outer": "fgmres", "eta": 0.1, "tol": None,
           "flow_c": 0.375},
          {"prec": "M8a", "stencil": "H4", "flux": "rus", "restart": 10, "outer": "fgmres", "eta": 0.1, "tol": None,
           "fd": {"mode": "all", "kind": "one", "eps": 1e-7}},
          {"prec": "M8a", "stencil": "H4", "flux": "rus", "restart": 10, "outer": "fgmres", "eta": None, "tol": 1e-8,
           "fd": {"mode": "rungs", "kind": "central", "eps": 1e-5}}):
    run("DSOLVE " + D.d_cfg_name(c)[:40], DW.run_DSOLVE, cx, {"h_mult": 20, "cfg": c, "calib": True}, ntimed=1)
run("DSOLVE_x30", DW.run_DSOLVE, cx, {"h_mult": 30, "cfg": dict(EW.F5)}, ntimed=1)
run("ES1_3steps", EW.run_S1, cx, {"h_mult": 20, "cfg": dict(EW.F5), "nsteps": 3})
run("OM_gcrodr2", lambda: EW.march(cx, 20, dict(EW.F5, outer="gcrodr", restart=10, k=2), 3, recycle_k=2) and
    ({"status": "ok"},))
run("OM_extrap", lambda: EW.march(cx, 20, dict(EW.F5), 3, guess="extrap") and ({"status": "ok"},))
run("OM_rebuild2", lambda: EW.march(cx, 20, dict(EW.F5), 3, rebuild=2) and ({"status": "ok"},))
run("D1_on64", EW.run_D1, cx, {"h_mult": 20})
run("D3", EW.run_D3, cx, {})
run("F1_x20", FW.run_F1, cx, {"h_mult": 20})
run("F2_x20", FW.run_F2, cx, {"h_mult": 20})
run("DMARCH_2", DW.run_DMARCH, cx, {"h_mult": 20, "cfg": dict(EW.F5), "nsteps": 2})
old = P.old_comparison_cfgs()[-1]
run("OLD_M7b_eta", W.run_solve, cx, {"entry_id": "smoke", "kind": "solve", "phase": "E5d|OLD", "h_mult": 20, "cfg": old})
run("C8_Rexact", DW.run_C8, cx, {"variant": "Rexact_Ndot_new"})
run("C6", DW.run_C6, cx, {})
run("C7", DW.run_C7, cx, {})
print("SMOKE SUMMARY", results, flush=True)
