"""P1 lane 10k0: write the JAX-Fluids case + numerical setup JSONs (P1_SPEC.md sec. 3-4).

Pure json, no jax (safe anywhere).  The numerical setup is DERIVED from JAX-Fluids' own
examples/examples_3D/01_tgv/numerical_setup.json (read from the clone, not re-typed, L011);
only active_physics flags are changed.  Positivity keys are absent in the TGV file, so the
reader's defaults apply (flux_limiter None / interpolation limiter off) -- recorded in README.

Usage:
  python build_case.py --tgv <path to 01_tgv/numerical_setup.json> [--out DIR (default ../setup)] [--check]
--check: rebuild into a temp dir and byte-compare against the JSONs already in --out
(used by the Slurm jobs to prove the committed JSONs == a rebuild from the REMOTE clone).
"""
import argparse, copy, filecmp, json, os, sys, tempfile

LANE = "10k0"
KAPPA0_LITERAL = "4.5e-6"          # lane 10k0 (lane k0: 4.5e-7); only this differs between lanes
MU = 2.1e-7                        # spec sec. 3: kept 2.1e-7 in BOTH lanes
GRIDS = (32, 64)                   # 32 = CPU pre-flight (sec. 6), 64 = production (sec. 7)

T_EXPR = ("1.0 + 9.0*(jnp.exp(-((x-0.30)**2+(y-0.30)**2+(z-0.30)**2)/0.0128)"
          " + jnp.exp(-((x-0.70)**2+(y-0.50)**2+(z-0.40)**2)/0.0128)"
          " + jnp.exp(-((x-0.40)**2+(y-0.70)**2+(z-0.70)**2)/0.0128))")
RHO_LAMBDA = "lambda x, y, z: 1.0/(" + T_EXPR + ")"   # == the spec sec. 3 string verbatim


def case_dict(n: int, save_path: str) -> dict:
    return {
        "general": {"case_name": f"thermal_wave_pilot_{LANE}_{n}", "end_time": 2.0,
                    "save_path": save_path, "save_dt": 0.1},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": {**{a: {"cells": n, "range": [0.0, 1.0]} for a in "xyz"},
                   "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1}},
        "boundary_conditions": {s: {"type": "PERIODIC"} for s in
                                ("east", "west", "north", "south", "top", "bottom")},
        "initial_condition": {"rho": RHO_LAMBDA, "u": 0.0, "v": 0.0, "w": 0.0, "p": 0.6},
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
    assert "positivity" not in d["conservatives"], "TGV file changed: positivity now set"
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
