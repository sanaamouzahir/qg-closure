"""P3 physics-variety: write the JAX-Fluids case + numerical setup JSONs of ONE try (P3_DESIGN.md sec. 0-1, 6).

Pure json (+ p3_cases, pure python/numpy), no jax (safe anywhere).  Generalises the P2 build_case.py (lane K1):
  * the case JSONs (N = 32, 64, 128) take EVERYTHING case-specific from p3_cases.spec(family, try) -- the IC lambda
    strings, kappa law "lambda T: <kappa0> * T**3", t_end, save_dt (single source, L009);
  * the numerical setup is DERIVED from JAX-Fluids' own examples/examples_3D/01_tgv/numerical_setup.json (read from
    the clone, not re-typed, L011) exactly as in P2: the three physics flags (true), double precision, the positivity
    block {flux_limiter NASA, flux_partition UNIFORM, is_interpolation_limiter true, limit_velocity false} and the
    logging block {is_positivity true, is_only_last_stage false}.  The result is byte-identical to P2's
    cases/blast_g1.667_kappa0.216T1_mu1e-6_T01e-3/runs/N64_t1.2/setup/numerical_setup.json (P3_DESIGN sec. 0;
    the preflight job cmp's it against that file).
Which try: from --case (the case folder name, e.g. TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6), else from this
file's location (<case>/runs/<run>/code/build_case.py), via p3_cases.by_case_name.

Usage:
  python build_case.py --tgv <path to 01_tgv/numerical_setup.json> [--out DIR (default ../setup)] [--case NAME] [--check]
--check: rebuild into a temp dir and byte-compare against the JSONs already in --out.
"""
import argparse, copy, filecmp, json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3_cases  # noqa: E402  (single source of the P3 ICs and parameters)

POSITIVITY = {"flux_limiter": "NASA", "flux_partition": "UNIFORM",
              "is_interpolation_limiter": True, "limit_velocity": False}
LOGGING = {"is_positivity": True, "is_only_last_stage": False}


def case_from_path():
    """<case>/runs/<run>/code -> <case> folder name."""
    run_root = os.path.dirname(HERE)
    return os.path.basename(os.path.dirname(os.path.dirname(run_root)))


def grids_for_run():
    """p3_cases.GRIDS, plus the run folder's own N when it is not one of them (e.g. N256_t0.6 -> 32, 64, 128, 256)."""
    import re
    m = re.fullmatch(r"N(\d+)_t[0-9.]+", os.path.basename(os.path.dirname(HERE)))
    g = tuple(p3_cases.GRIDS)
    return g + ((int(m.group(1)),) if m and int(m.group(1)) not in g else ())


def case_dict(sp: dict, n: int, save_path: str) -> dict:
    ics = sp["ic_strings"]
    return {
        "general": {"case_name": f"p3_{sp['lane']}_{n}", "end_time": sp["t_end"],
                    "save_path": save_path, "save_dt": sp["save_dt"]},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": {**{a: {"cells": n, "range": [0.0, 1.0]} for a in "xyz"},
                   "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1}},
        "boundary_conditions": {s: {"type": "PERIODIC"} for s in
                                ("east", "west", "north", "south", "top", "bottom")},
        "initial_condition": {k: ics[k] for k in ("rho", "u", "v", "w", "p")},
        "material_properties": {
            "equation_of_state": {"model": "IdealGas",
                                  "specific_heat_ratio": p3_cases.GAMMA,
                                  "specific_gas_constant": p3_cases.R_GAS},
            "transport": {
                "dynamic_viscosity": {"model": "CUSTOM", "value": p3_cases.MU},
                "bulk_viscosity": 0.0,
                "thermal_conductivity": {"model": "CUSTOM", "value": sp["kappa"]}}},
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


def write_all(tgv_path: str, out: str, sp: dict) -> list:
    tgv = json.load(open(tgv_path))
    files = []
    for n in grids_for_run():
        p = os.path.join(out, f"case_{sp['lane']}_{n}.json")
        with open(p, "w", newline="\n") as fh:   # LF on every OS (sha256 must match remote)
            json.dump(case_dict(sp, n, f"./results_{n}"), fh, indent=2)   # run_pilot/preflight override save_path at runtime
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
    ap.add_argument("--out", default=os.path.normpath(os.path.join(HERE, "..", "setup")))
    ap.add_argument("--case", default=None, help="case folder name (default: from this file's path)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    fam, i = p3_cases.by_case_name(a.case or case_from_path())
    # t_end from the run folder name N<N>_t<t_end> (default: the design value); every grid JSON of the run uses it
    sp = p3_cases.spec(fam, i, t_end=p3_cases.t_end_from_run_folder(os.path.join(HERE, "..")))
    if not a.check:
        os.makedirs(a.out, exist_ok=True)
        for f in write_all(a.tgv, a.out, sp):
            print("wrote", f)
        sys.exit(0)
    with tempfile.TemporaryDirectory() as td:
        bad = [os.path.basename(f) for f in write_all(a.tgv, td, sp)
               if not (os.path.exists(os.path.join(a.out, os.path.basename(f)))
                       and filecmp.cmp(f, os.path.join(a.out, os.path.basename(f)), shallow=False))]
    print(f"build_case --check ({sp['case']}, lane {sp['lane']}):", "IDENTICAL" if not bad else f"MISMATCH {bad}")
    sys.exit(1 if bad else 0)
