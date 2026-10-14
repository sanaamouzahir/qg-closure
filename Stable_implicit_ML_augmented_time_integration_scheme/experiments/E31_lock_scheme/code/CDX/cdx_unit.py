"""E31 CDX laptop unit checks (pure python / numpy; no jax, no ORCD).
  1 restrict2: exact on analytic cell averages; totals preserved on a random field
  2 register_e6 on a stand-in e6_state module: ('BLOBcm64t', 128) -> E31 pool, every other state unchanged, idempotent
  3 cdx_prep_state.patch_e4 on the real e4_paths: the new state's folder / run / t_target; other states unchanged
  4 cdx_prep_state.check_totals against a synthetic diagnostics.csv (pass and fail cases)
  5 cdx_dx_diff on synthetic references: 128 = prolongation of a 64 field linear in time -> interpolated difference at
    round-off, nearest-state difference = the time offset (non-zero), missing files reported, identity held
    python cdx_unit.py      -> prints PASS / FAIL per item; exit 0 only if all pass
"""
import csv
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import cdx_state as CS  # noqa: E402

RES = {}


def item(name, ok, detail=""):
    RES[name] = bool(ok)
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))


def cellavg_sin(N, k=1):
    e = np.linspace(0.0, 1.0, N + 1)
    return (np.cos(2 * np.pi * k * e[:-1]) - np.cos(2 * np.pi * k * e[1:])) / (2 * np.pi * k * (1.0 / N))


def t1():
    a16, a8 = cellavg_sin(16), cellavg_sin(8)
    u = np.empty((5, 16, 16, 16))
    for i in range(5):
        u[i] = (1 + i) * a16[:, None, None] * a16[None, :, None] + 2.0 + a16[None, None, :]
    w = np.empty((5, 8, 8, 8))
    for i in range(5):
        w[i] = (1 + i) * a8[:, None, None] * a8[None, :, None] + 2.0 + a8[None, None, :]
    e = float(np.max(np.abs(CS.restrict2(u) - w)) / np.max(np.abs(w)))      # relative to the field maximum
    rng = np.random.default_rng(7)
    r = rng.standard_normal((5, 16, 16, 16)) + 3.0
    tr, tu = CS.totals(CS.restrict2(r), 2.0 / 16), CS.totals(r, 1.0 / 16)
    d = max(abs(tr[k] - tu[k]) / abs(tu[k]) for k in ("mass", "E_total"))
    item("1_restrict2", e <= 1e-15 and d <= 1e-14, "analytic max rel err %.2e, totals rel %.2e" % (e, d))


def t2():
    ST = types.ModuleType("e6_state_standin")
    ST.STATES = {"BLOBcm": {"source": "e4"}}
    exec("import os\n"
         "def state_dir(state, grid):\n    return os.path.join('/E4/states', '%s_%d' % (state, grid))\n"
         "def state_files(state, grid):\n    d = state_dir(state, grid)\n"
         "    return {'dir': d, 'u': os.path.join(d, 'output', 'state.npy')}\n", ST.__dict__)
    f1 = CS.register_e6(ST)
    f2 = CS.register_e6(ST)
    other = ST.state_files("BLOBcm", 64)["dir"]
    ok = (f1 == f2 and f1["dir"] == CS.STATE_DIR and other == os.path.join("/E4/states", "BLOBcm_64")
          and ST.STATES[CS.STATE]["source"] == "e4" and ST.state_dir._orig.__name__ == "state_dir"
          and not getattr(ST.state_dir._orig, "_cdx", False))
    item("2_register_e6", ok, "%s | other %s" % (f1["dir"], other))


def t3():
    import cdx_prep_state as PS
    EP = PS.patch_e4()
    EP2 = PS.patch_e4()                                   # idempotent
    fs = EP.state_files(CS.STATE, CS.GRID)
    info = EP.all_states()[CS.STATE]
    h1 = EP.state_files("H1", 128)["dir"]
    ok = (EP is EP2 and fs["dir"] == CS.STATE_DIR and info["t_target"] == {128: CS.T_TARGET}
          and info["run"][128].replace("\\", "/").endswith("BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/runs/N128_t1.0")
          and info["lane_stem"] == "BLOBc_k1" and info["limiters"] == "on" and info["heater"] is False
          and h1.replace("\\", "/").endswith("cost_step_count_run_stats/states/H1_128"))
    item("3_patch_e4", ok, "%s | run %s | H1 %s" % (fs["dir"], info["run"][128][-40:], h1[-40:]))


def t4():
    import cdx_prep_state as PS
    rng = np.random.default_rng(3)
    u = rng.random((5, 8, 8, 8)) + 1.0
    tot = CS.totals(u, 1.0 / 8)
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "tables"))
        t = 0.1500170202785043
        with open(os.path.join(d, "tables", "diagnostics.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "status", "mass", "E_total", "momx", "momy", "momz"])
            w.writerow([0.125, "ok", 1, 1, 0, 0, 0])
            w.writerow([repr(t), "ok", repr(tot["mass"]), repr(tot["E_total"]), repr(tot["momx"]), repr(tot["momy"]),
                        repr(tot["momz"])])
        good = PS.check_totals(u, 1.0 / 8, d, t)
        bad = PS.check_totals(u * (1 + 1e-9), 1.0 / 8, d, t)
    item("4_check_totals", good["pass"] and not bad["pass"] and good["rel"]["mass"] == 0.0,
         "good rel %s, perturbed 1e-9 -> pass=%s" % (good["rel"]["mass"], bad["pass"]))


def t5():
    import cdx_dx_diff as DD
    rng = np.random.default_rng(11)
    A, B = rng.random((5, 4, 4, 4)) + 2.0, 1e-3 * rng.standard_normal((5, 4, 4, 4))
    prolong = lambda w: np.repeat(np.repeat(np.repeat(w, 2, axis=1), 2, axis=2), 2, axis=3)
    with tempfile.TemporaryDirectory() as d:
        d64, d128 = os.path.join(d, "r64"), os.path.join(d, "r128")
        os.makedirs(d64)
        os.makedirs(d128)
        for c in range(0, CS.K64 + 1):
            np.save(os.path.join(d64, "h4_%06d.npy" % c), A + c * B)
        pts = [0, 200, 1000, 1762, 999]
        for c in pts[:-1]:
            x = (CS.T0_128 + c * CS.H_128 - CS.T0_64) / CS.H_64
            np.save(os.path.join(d128, "h4_%06d.npy" % c), prolong(A + x * B))
        DD.ARMS = {"synthetic": (d128, d64, 1e-9)}
        DD.OUT, DD.REP = os.path.join(d, "o.json"), os.path.join(d, "o.md")
        sys.argv = ["cdx_dx_diff.py", "--points", ",".join(str(p) for p in pts)]
        rc = DD.main()
        import json
        o = json.load(open(DD.OUT))
    rows = {r["c128"]: r for r in o["arms"]["synthetic"]["rows"]}
    interp_ok = all(rows[c]["interp"]["scheme_norm"] <= 1e-14 for c in (200, 1000, 1762))
    near_nz = all(rows[c]["nearest"]["scheme_norm"] > 1e-8 for c in (200, 1000))
    c0 = rows[0]["interp"] is None and abs(rows[0]["nearest"]["t_offset"] - (CS.T0_128 - CS.T0_64)) < 1e-15
    item("5_dx_diff_synthetic", rc == 3 and interp_ok and near_nz and c0 and rows[999]["status"] == "missing_128_ref"
         and o["identity_max"] <= 1e-14,
         "interp %s | nearest %s | rc %d (one missing on purpose)" % (
             [("%.1e" % rows[c]["interp"]["scheme_norm"]) for c in (200, 1000, 1762)],
             [("%.1e" % rows[c]["nearest"]["scheme_norm"]) for c in (200, 1000)], rc))


if __name__ == "__main__":
    for f in (t1, t2, t3, t4, t5):
        try:
            f()
        except Exception as ex:                         # noqa: BLE001
            item(f.__name__, False, "%s: %s" % (type(ex).__name__, ex))
    print("CDX unit: %d/%d PASS" % (sum(RES.values()), len(RES)))
    sys.exit(0 if all(RES.values()) and len(RES) == 5 else 1)
