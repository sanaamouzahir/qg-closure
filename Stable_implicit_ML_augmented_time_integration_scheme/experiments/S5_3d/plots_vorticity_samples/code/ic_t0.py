"""ic_t0.py -- the t = 0 conserved state of a 3-D case, rebuilt from the case's own JAX-Fluids setup JSON.

The analytic initial condition is the "initial_condition" block of the case JSON the archived run was started from
(primitive lambdas rho, u, v, w, p of x, y, z, or constants), evaluated at the cell centres x_i = (i + 1/2) / N of the
unit periodic box, converted to the conserved state as JAX-Fluids' ideal gas does:
    (rho, rho u, rho v, rho w, E),  E = p / (gamma - 1) + 1/2 rho (u^2 + v^2 + w^2),
array axes (x, y, z), float64 -- the layout of the P3 snapshots (cons_t*.npy) and of the E31 states.
Pure python + an array module (numpy on the laptop / the CPU dry run, numpy in the job too: the run converts once).

    python ic_t0.py CASE [STORED_NPY]      build, and compare with a stored t = 0 snapshot when given
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))     # .../code -> the SI root
EXP = os.environ.get("VMT0_SETUP_EXPERIMENTS") or os.path.join(SI, "experiments")   # default: the deployed (gated) JSONs

# case -> the setup JSON of the archived run the E31 state was cut from (same physics: gamma, R, lambda(T), mu, source)
SETUP = {
    "KHr_64": "P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/setup/"
              "case_KH_k2_64.json",
    "TGVL_64": "P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/"
               "case_TGV_k2_64.json",
    "Q1a_64": "P2_point_explosion/cases/blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3/runs/N64_t1.2/setup/"
              "case_Q1_64.json",
}


def setup_path(case):
    return os.path.join(EXP, SETUP[case])


def load_setup(case):
    with open(setup_path(case), encoding="utf-8") as fh:
        return json.load(fh)


def _field(spec, X, Y, Z):
    if isinstance(spec, (int, float)):
        return np.full(X.shape, float(spec))
    f = eval(spec, {"jnp": np, "np": np})                    # the case JSON's own lambda, jnp -> numpy (float64)
    out = np.asarray(f(X, Y, Z), dtype=np.float64)
    return np.broadcast_to(out, X.shape).astype(np.float64)


def build(case):
    """(u0 float64 (5, N, N, N), info dict) at t = 0"""
    d = load_setup(case)
    dom = d["domain"]
    N = int(dom["x"]["cells"])
    axes = []
    for a in ("x", "y", "z"):
        n = int(dom[a]["cells"])
        lo, hi = (float(v) for v in dom[a]["range"])
        assert n == N and (lo, hi) == (0.0, 1.0), (case, a, n, lo, hi)
        h = (hi - lo) / n
        axes.append(lo + (np.arange(n, dtype=np.float64) + 0.5) * h)
    for side in ("east", "west", "north", "south", "top", "bottom"):
        assert d["boundary_conditions"][side]["type"] == "PERIODIC", (case, side)
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    ic = d["initial_condition"]
    rho, u, v, w, p = (_field(ic[k], X, Y, Z) for k in ("rho", "u", "v", "w", "p"))
    eos = d["material_properties"]["equation_of_state"]
    assert eos["model"] == "IdealGas", eos
    g = float(eos["specific_heat_ratio"])
    nd = d.get("nondimensionalization_parameters", {})
    assert all(float(nd.get(k, 1.0)) == 1.0 for k in ("density_reference", "length_reference", "velocity_reference",
                                                       "temperature_reference")), nd
    E = p / (g - 1.0) + 0.5 * rho * (u * u + v * v + w * w)
    U = np.stack([rho, rho * u, rho * v, rho * w, E]).astype(np.float64)
    assert U.shape == (5, N, N, N) and np.isfinite(U).all() and (rho > 0).all() and (p > 0).all()
    info = dict(case=case, setup=SETUP[case], gamma=g, R=float(eos["specific_gas_constant"]), N=N,
                initial_condition={k: ic[k] for k in ("rho", "u", "v", "w", "p")},
                rule="case-JSON lambdas at cell centres (i + 1/2)/N, E = p/(gamma-1) + rho|u|^2/2, float64")
    return U, info


def compare(U, ref):
    """per-field relative l2 and max abs difference (fields rho, rho u, rho v, rho w, E)"""
    names = ("rho", "rho_u", "rho_v", "rho_w", "E")
    ref = np.asarray(ref, dtype=np.float64)
    assert ref.shape == U.shape, (ref.shape, U.shape)
    out = {}
    for i, n in enumerate(names):
        dd = U[i] - ref[i]
        nr = float(np.sqrt(np.sum(ref[i] * ref[i])))
        out[n] = dict(rel_l2=(float(np.sqrt(np.sum(dd * dd))) / nr) if nr > 0 else None,
                      abs_l2=float(np.sqrt(np.sum(dd * dd))), max_abs=float(np.max(np.abs(dd))),
                      ref_l2=nr, bit_equal=bool(np.array_equal(U[i], ref[i])))
    dd = U - ref
    out["all"] = dict(rel_l2=float(np.linalg.norm(dd) / np.linalg.norm(ref)), max_abs=float(np.max(np.abs(dd))),
                      bit_equal=bool(np.array_equal(U, ref)))
    return out


if __name__ == "__main__":
    U, info = build(sys.argv[1])
    print(json.dumps(info))
    if len(sys.argv) > 2:
        print(json.dumps(compare(U, np.load(sys.argv[2])), indent=1))
