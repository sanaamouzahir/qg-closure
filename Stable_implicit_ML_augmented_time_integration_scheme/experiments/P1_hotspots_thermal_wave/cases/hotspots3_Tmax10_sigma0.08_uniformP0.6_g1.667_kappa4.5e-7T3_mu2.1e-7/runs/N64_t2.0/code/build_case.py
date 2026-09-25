"""P1 lane k0: write the JAX-Fluids case + numerical setup JSONs (spec P1_SPEC.md sections 2-4).

Plain python (no jax).  Run once locally; the JSONs are committed and deployed with the lane.
  python build_case.py --jxf-root <JAX-Fluids clone at 819edcd> [--out DIR] [--check]
Writes case_thermal_wave_pilot_k0_<N>.json for N in 32 (pre-flight), 64, 128 and numerical_setup.json into
--out (default ../setup, layout v2 2026-09-25).  --check: rebuild into a temp dir and byte-compare against
the JSONs in --out (added 2026-09-25 for the restructure verification; the written bytes are unchanged:
save_path strings stay the historical "./results_*" from GRIDS; old path, pre-2026-09-25).
"""
import argparse, copy, filecmp, json, os, sys, tempfile

LANE = "k0"
KAPPA0 = "4.5e-7"                 # literal inside the lambda (spec section 3)
MU = 2.1e-7                       # constant, identical in both lanes
GRIDS = {32: "results_preflight_32", 64: "results_64", 128: "results_128"}   # historical save_path strings (old path, pre-2026-09-25), kept so the case bytes stay identical; run_pilot/preflight override save_path at runtime
CENTRES = [(0.30, 0.30, 0.30), (0.70, 0.50, 0.40), (0.40, 0.70, 0.70)]
TWO_SIGMA2 = "0.0128"             # 2*0.08**2

HERE = os.path.dirname(os.path.abspath(__file__))


def rho_lambda() -> str:
    g = " + ".join(
        f"jnp.exp(-((x-{a:.2f})**2+(y-{b:.2f})**2+(z-{c:.2f})**2)/{TWO_SIGMA2})" for a, b, c in CENTRES)
    return f"lambda x, y, z: 1.0/(1.0 + 9.0*({g}))"


SPEC_RHO = ("lambda x, y, z: 1.0/(1.0 + 9.0*(jnp.exp(-((x-0.30)**2+(y-0.30)**2+(z-0.30)**2)/0.0128) + "
            "jnp.exp(-((x-0.70)**2+(y-0.50)**2+(z-0.40)**2)/0.0128) + "
            "jnp.exp(-((x-0.40)**2+(y-0.70)**2+(z-0.70)**2)/0.0128)))")


def case(n: int) -> dict:
    dom = {"cells": n, "range": [0.0, 1.0]}
    return {
        "general": {"case_name": f"thermal_wave_pilot_{LANE}_{n}", "end_time": 2.0,
                    "save_path": f"./{GRIDS[n]}", "save_dt": 0.1},
        "restart": {"is_restart": False},
        "domain": {"x": dict(dom), "y": dict(dom), "z": dict(dom),
                   "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1}},
        "boundary_conditions": {s: {"type": "PERIODIC"}
                                for s in ("east", "west", "north", "south", "top", "bottom")},
        "initial_condition": {"rho": rho_lambda(), "u": 0.0, "v": 0.0, "w": 0.0, "p": 0.6},
        "material_properties": {
            "equation_of_state": {"model": "IdealGas", "specific_heat_ratio": 1.6666666666666667,
                                  "specific_gas_constant": 0.6},
            "transport": {"dynamic_viscosity": {"model": "CUSTOM", "value": MU},
                          "bulk_viscosity": 0.0,
                          "thermal_conductivity": {"model": "CUSTOM",
                                                   "value": f"lambda T: {KAPPA0} * T**3"}}},
        "nondimensionalization_parameters": {"density_reference": 1.0, "length_reference": 1.0,
                                             "velocity_reference": 1.0, "temperature_reference": 1.0},
        "output": {"primitives": ["density", "velocity", "pressure", "temperature"]},
    }


def numerical(jxf_root: str) -> dict:
    src = os.path.join(jxf_root, "examples", "examples_3D", "01_tgv", "numerical_setup.json")
    d = copy.deepcopy(json.load(open(src)))
    ap = d["active_physics"]
    ap["is_convective_flux"] = True
    ap["is_viscous_flux"] = True
    ap["is_heat_flux"] = True
    ap["is_volume_force"] = False
    d["precision"] = {"is_double_precision_compute": True, "is_double_precision_output": True}
    # Positivity: the TGV file has no "positivity" block -> JAX-Fluids defaults (off). Recorded in README.
    assert "positivity" not in d["conservatives"] and "positivity" not in d, "TGV file changed?"
    return d


def write_all(jxf_root: str, out: str) -> list:
    files = []
    for n in GRIDS:
        p = os.path.join(out, f"case_thermal_wave_pilot_{LANE}_{n}.json")
        with open(p, "w", newline="\n") as f:
            json.dump(case(n), f, indent=2)
            f.write("\n")     # trailing newline: deploy.sh heredoc markers need it
        files.append(p)
    p = os.path.join(out, "numerical_setup.json")
    with open(p, "w", newline="\n") as f:
        json.dump(numerical(jxf_root), f, indent=2)
        f.write("\n")
    files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jxf-root", required=True)
    ap.add_argument("--out", default=os.path.normpath(os.path.join(HERE, "..", "setup")))   # layout v2: <run>/setup
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    assert rho_lambda() == SPEC_RHO, (rho_lambda(), SPEC_RHO)   # byte-equal to the spec's string
    if not a.check:
        print("wrote", write_all(a.jxf_root, a.out))
        return
    with tempfile.TemporaryDirectory() as td:
        bad = [os.path.basename(f) for f in write_all(a.jxf_root, td)
               if not filecmp.cmp(f, os.path.join(a.out, os.path.basename(f)), shallow=False)]
    print("build_case --check:", "IDENTICAL" if not bad else f"MISMATCH {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
