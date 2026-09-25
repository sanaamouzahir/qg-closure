"""P2 lane C3_T0 (C3_mu1em6 rerun with T_0 = 1e-4): write the JAX-Fluids case + numerical setup JSONs (P2_SPEC.md sec. 2-5).

Only change vs lane C3_mu1em6's build_case.py (old path ../C3_mu1em6/build_case.py, pre-2026-09-25) (P2_VARIANTS_SPEC.md lane C3_T0, 2026-09-24): ambient temperature
T_0 1e-3 -> 1e-4 in the p lambda (T0 literal 1.0e-3 -> 1.0e-4, (Ts - T0) literal 0.999 -> 0.9999); p_0 = 6e-5,
c_0 = 0.01.  Both literals are module constants; preflight.py / run_pilot.py re-parse them from the case JSON.
gamma, R, kappa0, mu, T_s, r0, delta, numerics unchanged.

Pure json, no jax (safe anywhere).  The numerical setup is DERIVED from JAX-Fluids' own
examples/examples_3D/01_tgv/numerical_setup.json (read from the clone, not re-typed, L011);
changed: the three physics flags (true), double precision (already true), the positivity block
and the logging block.  The positivity keys are the ones read_positivity.py reads at 819edcd:
  flux_limiter (str in TUPLE_POSITIVITY_FIXES = SIMPLE|NASA|HAS; default False = off),
  flux_partition (UNIFORM|CELLSIZE|WAVESPEED; default UNIFORM),
  is_interpolation_limiter (bool; default False), limit_velocity (bool; default False),
  is_thinc_interpolation_limiter / is_volume_fraction_limiter / is_acdi_flux_limiter
  (diffuse-interface only; left at their defaults, i.e. absent).
"NASA" (Wong et al. 2021) is the single-phase flux limiter; "HAS" is marked
"TODO NEEDS UPDATE" in limiter_flux.py at 819edcd and is not used.
Logging: is_positivity true (reader default) and is_only_last_stage false, so the step
information carries one PositivityStateInformation per RK stage (all three stages counted).

Usage:
  python build_case.py --tgv <path to 01_tgv/numerical_setup.json> [--out DIR (default ../setup)] [--check]
--check: rebuild into a temp dir and byte-compare against the JSONs already in --out.
"""
import argparse, copy, filecmp, json, os, sys, tempfile

LANE = "C3_T0"
KAPPA0_LITERAL = "0.216"           # sec. 4, lane C3 (beta = 13.9*kappa0 = 3); unchanged
MU = 1.0e-6                        # as C3_mu1em6 (SUPERSEDES sec. 4 0.7*kappa0/c_p): viscosity decoupled from conduction, user-approved 2026-09-24
T0_LITERAL = "1.0e-4"              # SUPERSEDES sec. 3 T0 = 1e-3 (lane C3_T0, P2_VARIANTS_SPEC.md 2026-09-24)
DT_LITERAL = "0.9999"              # Ts - T0 with Ts = 1 (was 0.999)
assert float(T0_LITERAL) + float(DT_LITERAL) == 1.0, "T0 + (Ts - T0) must equal Ts = 1 exactly"
GRIDS = (32, 64, 128)              # 32 pre-flight, 64 production, 128 only on instruction (sec. 7.3)

# sec. 3 profile: T = T0 + (Ts-T0)*0.5*(1-tanh((r-r0)/delta)), p = 0.6*T, rho = 1; T0 = 1e-4 in this lane
P_LAMBDA = (f"lambda x, y, z: 0.6*({T0_LITERAL} + {DT_LITERAL}*0.5*(1.0 - jnp.tanh((jnp.sqrt((x-0.5)**2+(y-0.5)**2"
            "+(z-0.5)**2) - 0.08)*128.0)))")

POSITIVITY = {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
              "is_interpolation_limiter": True, "limit_velocity": False}
LOGGING = {"is_positivity": True, "is_only_last_stage": False}


def case_dict(n: int, save_path: str) -> dict:
    return {
        "general": {"case_name": f"point_explosion_{LANE}_{n}", "end_time": 1.2,
                    "save_path": save_path, "save_dt": 0.05},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": {**{a: {"cells": n, "range": [0.0, 1.0]} for a in "xyz"},
                   "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1}},
        # periodic box as P1; the shock stays inside r < 0.36 < 0.5 up to t_end = 1.2 (sec. 3)
        "boundary_conditions": {s: {"type": "PERIODIC"} for s in
                                ("east", "west", "north", "south", "top", "bottom")},
        "initial_condition": {"rho": 1.0, "u": 0.0, "v": 0.0, "w": 0.0, "p": P_LAMBDA},
        "material_properties": {
            "equation_of_state": {"model": "IdealGas",
                                  "specific_heat_ratio": 1.6666666666666667,
                                  "specific_gas_constant": 0.6},
            "transport": {
                "dynamic_viscosity": {"model": "CUSTOM", "value": MU},
                "bulk_viscosity": 0.0,
                "thermal_conductivity": {"model": "CUSTOM",
                                         "value": f"lambda T: {KAPPA0_LITERAL} * T**3"}}},
        "nondimensionalization_parameters": {"density_reference": 1.0, "length_reference": 1.0,
                                             "velocity_reference": 1.0,
                                             "temperature_reference": 1.0},
        "output": {"primitives": ["density", "velocity", "pressure", "temperature"]},
    }


def numerical_dict(tgv: dict) -> dict:
    d = copy.deepcopy(tgv)
    d["active_physics"].update({"is_convective_flux": True, "is_viscous_flux": True,
                                "is_heat_flux": True, "is_volume_force": False})
    d["precision"].update({"is_double_precision_compute": True,
                           "is_double_precision_output": True})
    assert "positivity" not in d["conservatives"], "TGV file changed: positivity already set"
    assert "logging" not in d["output"], "TGV file changed: logging already set"
    d["conservatives"]["positivity"] = dict(POSITIVITY)
    d["output"]["logging"] = dict(LOGGING)
    return d


def write_all(tgv_path: str, out: str) -> list:
    tgv = json.load(open(tgv_path))
    files = []
    for n in GRIDS:
        p = os.path.join(out, f"case_{LANE}_{n}.json")
        with open(p, "w", newline="\n") as fh:   # LF on every OS (sha256 must match remote)
            json.dump(case_dict(n, f"./results_{n}"), fh, indent=2)   # historical save_path (old path, pre-2026-09-25) kept: case bytes are sha-pinned; run_pilot/preflight override it at runtime
            fh.write("\n")   # trailing LF: deploy.sh's heredoc terminator must start a line
        files.append(p)
    p = os.path.join(out, "numerical_setup.json")
    with open(p, "w", newline="\n") as fh:
        json.dump(numerical_dict(tgv), fh, indent=2)
        fh.write("\n")
    files.append(p)
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tgv", required=True)
    ap.add_argument("--out", default=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                               "..", "setup")))   # layout v2: <run>/setup
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not a.check:
        for f in write_all(a.tgv, a.out):
            print("wrote", f)
        sys.exit(0)
    with tempfile.TemporaryDirectory() as td:
        bad = [os.path.basename(f) for f in write_all(a.tgv, td)
               if not filecmp.cmp(f, os.path.join(a.out, os.path.basename(f)), shallow=False)]
    print("build_case --check:", "IDENTICAL" if not bad else f"MISMATCH {bad}")
    sys.exit(1 if bad else 0)
