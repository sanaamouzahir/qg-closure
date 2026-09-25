"""P2 lane C03_mu1em6 (= lane C03 with mu = 1.0e-6): write the JAX-Fluids case + numerical setup JSONs (P2_SPEC.md sec. 2-5).

Pure json, no jax (safe anywhere).  The numerical setup is DERIVED from JAX-Fluids' own
examples/examples_3D/01_tgv/numerical_setup.json (read from the clone, not re-typed, L011).
Changes vs the TGV file (all recorded in README.md):
  - active_physics: convective, viscous, heat flux true; volume force false (spec sec. 5)
  - precision: double compute + output
  - conservatives.positivity = POSITIVITY (spec sec. 5).  Keys/values read from
    input/numerical_setup/read_positivity.py at 819edcd: flux_limiter in
    TUPLE_POSITIVITY_FIXES = (SIMPLE, NASA, HAS) (solvers/positivity/__init__.py); HAS is marked
    "TODO NEEDS UPDATE" at limiter_flux.py:211 and is not used; flux_partition default UNIFORM;
    limit_velocity false = the interpolation limiter blends only (rho, p) to WENO1
    (limiter_interpolation.py get_limit_ids, SINGLE-PHASE).  THINC / volume-fraction / ACDI
    limiters are multiphase-only and stay at their reader default (false).
  - output.logging: is_positivity true, is_only_last_stage false, so step_information.positivity
    holds one PositivityStateInformation per RK stage (simulation_manager.py:771-1018).

Usage:
  python build_case.py --tgv <path to 01_tgv/numerical_setup.json> [--out DIR (default ../setup)] [--check]
--check: rebuild into a temp dir and byte-compare against the JSONs already in --out
(the Slurm jobs run this against the REMOTE clone).
"""
import argparse, copy, filecmp, json, os, sys, tempfile

LANE = "C03_mu1em6"
KAPPA0_LITERAL = "0.0216"          # spec sec. 4, lane C03 (beta = 13.9*kappa0 = 0.3)
MU = 1.0e-6                        # SUPERSEDES spec sec. 4 (0.7*kappa0/1.5 = 1.008e-2): viscosity decoupled from conduction (user-approved rerun of lane C03)
GRIDS = (32, 64, 128)              # 32 = CPU pre-flight (sec. 7.1), 64 = GPU run (7.2), 128 = only on instruction
END_TIME, SAVE_DT = 1.2, 0.05      # spec sec. 3

# spec sec. 3, verbatim: T0=1e-3, Ts-T0=0.999, r0=0.08, 1/delta=128, p = 0.6*T
P_LAMBDA = ("lambda x, y, z: 0.6*(1.0e-3 + 0.999*0.5*(1.0 - jnp.tanh((jnp.sqrt((x-0.5)**2+(y-0.5)**2"
            "+(z-0.5)**2) - 0.08)*128.0)))")

POSITIVITY = {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
              "is_interpolation_limiter": True, "limit_velocity": False}
LOGGING = {"is_positivity": True, "is_only_last_stage": False}


def case_dict(n: int, save_path: str) -> dict:
    return {
        "general": {"case_name": f"point_explosion_{LANE}_{n}", "end_time": END_TIME,
                    "save_path": save_path, "save_dt": SAVE_DT},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": {**{a: {"cells": n, "range": [0.0, 1.0]} for a in "xyz"},
                   "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1}},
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
    d["conservatives"]["positivity"] = dict(POSITIVITY)
    assert "logging" not in d["output"], "TGV file changed: logging already set"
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
