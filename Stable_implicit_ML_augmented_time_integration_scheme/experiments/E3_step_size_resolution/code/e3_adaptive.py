"""E3 adaptive reference log for cases without an archived adaptive 64^3 run (T1):  python e3_adaptive.py --case T1

Runs the case's OWN adaptive setup (JAX-Fluids CFL control, numerics unchanged) at N^3 from its IC to the E3 horizon
t_end (registry) with the same step loop as e3_ladder.py, and writes setup/<case>/tables/steps.csv with columns
t, dt_used, dt_next, dtlim_acoustic, dtlim_viscous, dtlim_heat_cp (JAX-Fluids formula forms as in the P2
recorder: CFL dx / max sum_i(|u_i|+c); CFL (3/14) dx^2 / max(mu/rho); CFL 0.1 dx^2 / max(kappa/(rho c_p)), with
mu(T) parsed from the case's CUSTOM law "lambda T: a * T**b" and kappa = mu c_p / Pr), then runs e3_plan for it.
Guard: non-finite state or non-positive dt aborts (exit 3).
"""
import argparse
import copy
import json
import os
import re
import sys

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import e3_common as C          # noqa: E402
import e3_ladder as L          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--N", type=int, default=64)
    a = ap.parse_args()
    cid, N = a.case, a.N
    c = C.CASES[cid]
    assert c.get("own_adaptive"), cid
    case = json.load(open(C.case_json_path(cid, N)))
    for ax_ in "xyz":
        case["domain"][ax_]["cells"] = N
    num = json.load(open(C.num_json_path(cid)))
    t_end = float(c["t_end"])
    gamma, Rg = C.eos_of_case(case)
    cp = gamma * Rg / (gamma - 1.0)
    tr = case["material_properties"]["transport"]
    mm = re.fullmatch(r"lambda T: ([0-9.eE+-]+) \* T\*\*([0-9.eE+-]+)", tr["dynamic_viscosity"]["value"])
    assert mm, tr["dynamic_viscosity"]
    mu0, mub = float(mm.group(1)), float(mm.group(2))
    assert tr["thermal_conductivity"]["model"] == "PRANDTL", tr["thermal_conductivity"]
    Pr = float(tr["thermal_conductivity"]["prandtl_number"])
    CFL = float(num["conservatives"]["time_integration"]["CFL"])
    dx = min(float(case["domain"][ax_]["range"][1] - case["domain"][ax_]["range"][0]) / N for ax_ in "xyz")
    sd = os.path.join(C.E3, "setup", cid)
    os.makedirs(os.path.join(sd, "tables"), exist_ok=True)
    im, sm, jxf = L.build(case, num, None, save_path=os.path.join(sd, "unused"))
    ei = sm.equation_information
    idr, idp, idv = ei.ids_mass, ei.ids_energy, list(ei.ids_velocity)

    @jax.jit
    def red(prim):
        P = L.interior(sm, prim)
        rho, p = P[idr], P[idp]
        T = p / (rho * Rg)
        cs = jnp.sqrt(gamma * p / rho)
        mu = mu0 * T ** mub
        return (jnp.all(jnp.isfinite(P)), jnp.max(sum(jnp.abs(P[i]) + cs for i in idv)), jnp.max(mu / rho),
                jnp.max(mu * cp / Pr / (rho * cp)))
    rows = []
    t = 0.0
    while t < t_end:
        dt_used = float(jxf.time_control_variables.physical_timestep_size)
        jxf = L.step(sm, jxf)
        t = float(jxf.time_control_variables.physical_simulation_time)
        fin, suc, nu, acp = [x for x in red(jxf.simulation_buffers.material_fields.primitives)]
        dtn = float(jxf.time_control_variables.physical_timestep_size)
        if not (bool(fin) and np.isfinite(dtn) and dtn > 0):
            print("== E3 adaptive ABORT at t=%r" % t, flush=True)
            sys.exit(3)
        rows.append((t, dt_used, dtn, CFL * dx / float(suc), CFL * (3.0 / 14.0) * dx ** 2 / float(nu),
                     CFL * 0.1 * dx ** 2 / float(acp)))
    with open(os.path.join(sd, "tables", "steps.csv"), "w", newline="\n") as fh:
        fh.write("t,dt_used,dt_next,dtlim_acoustic,dtlim_viscous,dtlim_heat_cp\n")
        for r in rows:
            fh.write(",".join("%.17g" % x for x in r) + "\n")
    print("== E3 adaptive %s: %d steps to t=%.6f, dt in [%.4e, %.4e]" % (
        cid, len(rows), t, min(r[1] for r in rows), max(r[1] for r in rows)), flush=True)
    from e3_plan import plan_case
    p = plan_case(cid, N)
    print("== E3 plan %s dt0=%.6e n0=%d n_out=%d steps(all)=%d" % (cid, p["dt0"], p["n0"], p["n_out"],
                                                                p["total_steps_all_rungs"]), flush=True)


if __name__ == "__main__":
    main()
