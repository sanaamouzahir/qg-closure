"""P2 lane Q10_128 (lane Q10 = baseline C3_mu1em6 + sustained Gaussian heat source, rerun at 128^3 to t_end = 1.1):
write the JAX-Fluids case + numerical setup JSONs.

Q10_128 vs lane Q10's build_case.py (old path ../Q10/build_case.py, pre-2026-09-25): END_TIME = 1.1 (was 1.2; see README: at 64^3 the driven shock reached r = 0.49 at
t ~ 1.2 and the interpolation limiter fired from t = 1.175, so data past ~1.1 are periodic-image contaminated) and
GRIDS = (32, 128) (32 = CPU restart test, 128 = production).  LANE = "Q10" is kept, so the case files are
case_Q10_{32,128}.json with case names point_explosion_Q10_{N}: case_Q10_128.json differs from
lane Q10's case_Q10_128.json (old path ../Q10/case_Q10_128.json, pre-2026-09-25) ONLY in end_time.  Restart fields for continuation segments are added in memory by
run_pilot.py (never written here).

Changes vs the baseline C3_mu1em6 (P2_VARIANTS_SPEC.md; README.md of this folder):
  case:      "forcings": {"custom_forcing": {rho,u,v,w: 0.0, p: SOURCE_LAMBDA}} (JAX-Fluids 819edcd
             read_forcing.py:320-360: all five primitive keys required, float or "lambda x, y, z, t: ..." string;
             the stack is added straight to the CONSERVATIVE rhs, forcing.py:700-720 + space_solver.py:394-410,
             so the "p" slot is a total-energy source dE/dt).
  numerics:  "active_forcings": {"is_custom_forcing": true} (data_types/numerical_setup/active_forcings.py:3-13;
             read_active_forcings.py).  A NUMERICS-SETUP CHANGE vs the baseline (recorded in README.md).
  label/paths only otherwise.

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

LANE = "Q10"
KAPPA0_LITERAL = "0.216"           # sec. 4, lane C3 (beta = 13.9*kappa0 = 3); unchanged
MU = 1.0e-6                        # SUPERSEDES sec. 4 (0.7*kappa0/1.5 = 1.008e-1): viscosity decoupled from conduction, user-approved 2026-09-24; see README
GRIDS = (32, 128)                  # Q10_128: 32 = CPU restart test, 128 = production (coordinator-approved)
END_TIME = 1.1                     # Q10_128: 64^3 shock at r = 0.49 (1 cell from the periodic face) at t ~ 1.2; limiter from t = 1.175

# sec. 3 verbatim: T = T0 + (Ts-T0)*0.5*(1-tanh((r-r0)/delta)), p = 0.6*T, rho = 1
P_LAMBDA = ("lambda x, y, z: 0.6*(1.0e-3 + 0.999*0.5*(1.0 - jnp.tanh((jnp.sqrt((x-0.5)**2+(y-0.5)**2"
            "+(z-0.5)**2) - 0.08)*128.0)))")

# Q(x) = Q0 exp(-r^2/(2 s^2)), s = 0.05, centre (0.5,0.5,0.5); P = 10*E0/t_end = 1.646e-2 (E0 = 1.975e-3, baseline
# tanh-profile blast energy); Q0 = P/((2 pi)^1.5 s^3) = 8.36 (literal); 2 s^2 = 0.005.  Discrete sum(Q dV) = 1.6458342e-2
# on 32^3 and 64^3 (= the continuum value of the 8.36 literal to 1e-15; computed in preflight/run_pilot, README).
SOURCE_Q0_LITERAL = "8.36"
SOURCE_TWO_S2_LITERAL = "0.005"
SOURCE_LAMBDA = (f"lambda x, y, z, t: {SOURCE_Q0_LITERAL} * jnp.exp(-((x-0.5)**2 + (y-0.5)**2 + (z-0.5)**2) "
                 f"/ {SOURCE_TWO_S2_LITERAL})")
FORCINGS = {"custom_forcing": {"rho": 0.0, "u": 0.0, "v": 0.0, "w": 0.0, "p": SOURCE_LAMBDA}}
ACTIVE_FORCINGS = {"is_custom_forcing": True}

POSITIVITY = {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
              "is_interpolation_limiter": True, "limit_velocity": False}
LOGGING = {"is_positivity": True, "is_only_last_stage": False}


def case_dict(n: int, save_path: str) -> dict:
    return {
        "general": {"case_name": f"point_explosion_{LANE}_{n}", "end_time": END_TIME,
                    "save_path": save_path, "save_dt": 0.05},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": {**{a: {"cells": n, "range": [0.0, 1.0]} for a in "xyz"},
                   "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1}},
        # periodic box as P1; the shock stays inside r < 0.36 < 0.5 up to t_end = 1.2 (sec. 3)
        "boundary_conditions": {s: {"type": "PERIODIC"} for s in
                                ("east", "west", "north", "south", "top", "bottom")},
        "initial_condition": {"rho": 1.0, "u": 0.0, "v": 0.0, "w": 0.0, "p": P_LAMBDA},
        "forcings": copy.deepcopy(FORCINGS),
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
    assert "active_forcings" not in d, "TGV file changed: active_forcings already set"
    d["active_forcings"] = dict(ACTIVE_FORCINGS)          # Q10: the one numerics-setup change vs the baseline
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
