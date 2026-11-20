"""test_p2_flow_numbers.py -- tests of p2_flow_numbers.py (J3) and p2_regime.py (J10).  Numpy only.

REAL-STATE test (required before deploy): set P2_STATE_ROOT to a folder holding a fetched copy of the Kelvin-Helmholtz
kappa0 0.003 reference record and its two states, laid out as on ORCD below 'inloop1/' (or run on ORCD with
P2_STATE_ROOT unset: the record's absolute paths are read directly):
  run_1/ladder/stage_pool/run_ltj2_out/json/halves_fullT_vs_ark3_3d/reference/KHr_64.json
  run_1/ladder/stage_pool/mirror/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2/reference_start/KHr_64/h4_000000.npy
  run_1/ladder/stage_pool/mirror/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2/reference/KHr_64/h4_002000.npy
    python -B test_p2_flow_numbers.py
Exit 0 all pass; 1 a failure; 3 the real state is not reachable (the real-state test did NOT run)."""
import csv
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p2_flow_numbers as P  # noqa: E402
import p2_regime as G  # noqa: E402

KH_REC = "/orcd/scratch/orcd/010/sanaamz/inloop1/run_1/ladder/stage_pool/run_ltj2_out/json/halves_fullT_vs_ark3_3d/" \
         "reference/KHr_64.json"
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else "  " + str(detail)), flush=True)
    if not ok:
        FAILS.append(name)


def test_setups():
    """constants come from the setup files; the sweep swap changes only lambda"""
    for flow, k0 in (("TGV", 0.05), ("TGV", 0.2), ("KH", 0.003), ("KH", 0.0336)):
        case, p, s = P.setup_of(flow, k0)
        C = P.constants_of(case)
        check("setup %s %g: lambda(1) = kappa0" % (flow, k0), abs(C["lam"](1.0) - k0) <= 1e-15, C["lam"](1.0))
        check("setup %s %g: gamma 5/3, R 0.6, mu 1e-6, dx 1/64" % (flow, k0),
              abs(C["gamma"] - 5 / 3) < 1e-15 and C["R"] == 0.6 and C["mu"] == 1e-6 and
              all(abs(d - 1 / 64) < 1e-15 for d in C["dx"]), (C["gamma"], C["R"], C["mu"], C["dx"]))
        nm = P.nominal(flow, case, C)
        check("nominal %s: rho0 = 1, T0 = 1" % flow, abs(nm["rho0"] - 1) < 1e-12 and abs(nm["T0"] - 1) < 1e-12, nm)
        if flow == "KH":
            check("nominal KH: T1 = 4 (Th4_Tc1)", abs(nm["T1"] - 4.0) < 1e-9, nm)


def test_synthetic_identities():
    """speed and Ma on a uniform state: |u| + c and |u| / c exactly; chi_cv / chi = gamma"""
    case, _p, _s = P.setup_of("TGV", 0.2)
    C = P.constants_of(case)
    N, rho, vx, p = 8, 1.3, 0.2, 0.7
    u = np.zeros((5, N, N, N))
    u[0], u[1], u[4] = rho, rho * vx, p / (C["gamma"] - 1) + 0.5 * rho * vx * vx
    s = P.state_numbers(u, C)
    c = np.sqrt(C["gamma"] * p / rho)
    check("uniform state: speed = |u| + c", abs(s["speed_max"] - (vx + c)) < 1e-14, s["speed_max"])
    check("uniform state: Ma = |u| / c", abs(s["Ma_max"] - vx / c) < 1e-14, s["Ma_max"])
    check("chi_cv / chi = gamma", abs(s["chi_cv_max"] / s["chi_max"] - C["gamma"]) < 1e-13,
          s["chi_cv_max"] / s["chi_max"])


def real_state():
    root = os.environ.get("P2_STATE_ROOT")
    rec = P.local_path(KH_REC, root)
    if not os.path.isfile(rec):
        print("REAL STATE NOT REACHABLE: set P2_STATE_ROOT (see the docstring)")
        return None
    return rec, root


def test_real_state(rec, root):
    row = dict(case="KHr_64", flow="KH", kappa0="0.003", record=KH_REC, N_list="20 160 1280")
    shas = {}
    rows, cfl = P.case_rows(row, root, shas)
    check("real KH: both states sha-checked against the record", len([k for k in shas if k.endswith(".npy")]) == 2,
          list(shas))
    t0, T = rows
    check("real KH: times = record t0, T", abs(t0["t"] - 1.6187622828852974) < 1e-15 and
          abs(T["t"] - 2.3856809932000007) < 1e-15, (t0["t"], T["t"]))
    check("real KH: Pe(rho0, T0) = Re Pr", t0["Pe_check_rel"] <= 1e-12, t0["Pe_check_rel"])
    check("real KH: Re = 1e6 (rho0 1, U 1, L 1, mu 1e-6)", abs(t0["Re"] - 1e6) < 1e-6, t0["Re"])
    check("real KH: Pr = c_p mu / lambda(1) = 1.5e-6 / 3e-3", abs(t0["Pr"] - 1.5e-6 / 3e-3) < 1e-18, t0["Pr"])
    check("real KH: temperatures inside the streams [1, 4]", 0.99 < t0["T_min"] and t0["T_max"] < 4.01,
          (t0["T_min"], t0["T_max"]))
    check("real KH: Pe_a = speed dx / chi_max, Pe = U L / chi_max",
          abs(t0["Pe_a"] - t0["max_speed_plus_sound"] / 64 / t0["chi_max"]) < 1e-9 * t0["Pe_a"] and
          abs(t0["Pe"] - 1.0 / t0["chi_max"]) < 1e-9 * t0["Pe"], (t0["Pe_a"], t0["Pe"]))
    check("real KH: subsonic (Ma_max < 1)", 0 < t0["Ma_max"] < 1 and 0 < T["Ma_max"] < 1, (t0["Ma_max"], T["Ma_max"]))
    check("real KH: KH extras present", all(k in t0 for k in ("Re_delta", "Pe_cold", "Pe_hot", "Pe_delta")))
    check("real KH: Pe_hot < Pe_cold (lambda T^3 / rho grows with T)", t0["Pe_hot"] < t0["Pe_cold"],
          (t0["Pe_hot"], t0["Pe_cold"]))
    c = {r["N"]: r for r in cfl}
    W = 2.3856809932000007 - 1.6187622828852974
    check("real KH: CFL_a(N) = speed (W / N) / dx, max of t0 and T",
          all(abs(c[n]["CFL_a"] - max(t0["max_speed_plus_sound"], T["max_speed_plus_sound"]) * (W / n) * 64)
              < 1e-12 for n in (20, 160, 1280)), c)
    # a tampered sha must STOP
    bad = dict(json.load(open(rec)))
    bad["files_read_sha256"] = {"0": dict(bad["files_read_sha256"]["0"], sha256="0" * 64)}
    try:
        P.load_state(bad, "t0", root, {})
        check("real KH: a wrong sha STOPs", False)
    except P.Stop:
        check("real KH: a wrong sha STOPs", True)
    return rows, cfl


def test_regime(rows, cfl):
    with tempfile.TemporaryDirectory() as d:
        fl = os.path.join(d, "flow")
        os.makedirs(fl)
        for name, data in (("flow_numbers.csv", rows), ("cfl.csv", cfl)):
            keys = []
            for r in data:
                keys += [k for k in r if k not in keys]
            with open(os.path.join(fl, name), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(data)
        runs = [dict(arm="herm_lock6", case="KHr_64", N="160", kappa0="0.003", dt="0.0047", predictor="quintic",
                     rules="lock6", source="t", completed="yes", steps="157", steps_fell_back="10", full_att="157",
                     full_acc="147", full_rejected_pass_cap="0", q_k_median_full_passes="0.9",
                     max_passes_full_attempt="20"),
                dict(arm="herm_lock6", case="KHr_64", N="999", kappa0="0.003", dt="0.001", predictor="quintic",
                     rules="lock6", source="t", completed="yes", steps="996", steps_fell_back="0", full_att="996",
                     full_acc="996", full_rejected_pass_cap="0", q_k_median_full_passes="0.5",
                     max_passes_full_attempt="5"),
                dict(arm="hermes_lock6", case="KHr_64", N="160")]
        out, missing = G.build(runs, rows, cfl, G.HERM_ARMS)
        check("regime: HERM arms only", len(out) == 2, len(out))
        r0 = out[0]
        check("regime: rejected flags and share", r0["any_full_step_rejected"] == 1 and r0["n_full_steps_rejected"] == 10
              and abs(r0["share_rejected"] - 10 / 157) < 1e-15, r0)
        check("regime: Pe_a / CFL_a joined from J3", r0["Pe_a_t0"] == rows[0]["Pe_a"] and
              r0["CFL_a"] == [c for c in cfl if c["N"] == 160][0]["CFL_a"], r0)
        check("regime: an N with no J3 row stays EMPTY and is listed", out[1]["CFL_a"] == "" and len(missing) == 1,
              (out[1]["CFL_a"], missing))


def main():
    test_setups()
    test_synthetic_identities()
    rs = real_state()
    if rs is None:
        print("%d failures; REAL-STATE TEST NOT RUN" % len(FAILS))
        return 1 if FAILS else 3
    rows, cfl = test_real_state(*rs)
    test_regime(rows, cfl)
    print("%d failures" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
