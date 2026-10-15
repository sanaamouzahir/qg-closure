"""X3 item 2(a), spec 8.1: laptop JAX (CPU) check of the numpy twin x3_spectrum.Heat against the PRODUCTION heat residual
jvp, i.e. the operator L of the scheme: kb_common / e2_wrapper.build_residual(case, num, 'G', limiters, heater=False,
t, h) -> R.f, and L v = jax.jvp(R.f, (u,), (v,)) (e6_core.Ops._jG).  The H1_128 state is conservatively restricted to
N^3 (default 32^3, block average) with the case's domain cells set to N, so the comparison is on a real heater field at a
laptop size.  Checks: energy row of L v vs the twin's L_EE w on 3 random energy-only directions (rel <= 1e-12), rho / m
rows exactly 0; and a full five-field direction (rho, m, E) vs the twin's chain rule through T(u).
Run with the u1venv python (JAX CPU):  /c/Users/mouza/u1venv/Scripts/python.exe x3_spectrum_cpucheck.py [N]
"""
import copy
import json
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(EXP, "E8_implicit_slope_first_march", "code"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import e8_paths as P  # noqa: E402
sys.path.insert(0, P.KB_CODE)
import kb_common  # noqa: E402,F401  (enables x64)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from e2_wrapper import build_residual  # noqa: E402
import x3_spectrum as XS  # noqa: E402

TOL = 1e-12


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    d = XS.STATES["H1_128"]
    U = np.load(os.path.join(d, "output", "state.npy"))
    r = U.shape[1] // N
    U = U.reshape(5, N, r, N, r, N, r).mean(axis=(2, 4, 6))
    case = json.load(open(os.path.join(d, "setup", "case.json")))
    num = json.load(open(os.path.join(d, "setup", "numerical_setup.json")))
    meta = json.load(open(os.path.join(d, "output", "state.json")))
    case = copy.deepcopy(case)
    for ax in ("x", "y", "z"):
        case["domain"][ax]["cells"] = N
    assert jax.config.read("jax_enable_x64")
    R = build_residual(case, num, "G", "on", False, float(meta.get("t", 0.0)), float(meta.get("h_RK3", 1e-6)))
    u = jnp.asarray(U)
    jG = jax.jit(lambda uu, vv: jax.jvp(R.f, (uu,), (vv,))[1])
    mp = case["material_properties"]
    k0 = float(mp["transport"]["thermal_conductivity"]["value"].split(":")[1].split("*")[0])
    dx = [1.0 / N] * 3
    Hm = XS.Heat(U, float(mp["equation_of_state"]["specific_heat_ratio"]),
                 float(mp["equation_of_state"]["specific_gas_constant"]), k0, dx)
    rng = np.random.default_rng(3)
    out = {"N": N, "energy_only": [], "five_field": None}
    for _ in range(3):
        w = rng.standard_normal((N, N, N))
        v = np.zeros_like(U)
        v[4] = w
        o = np.asarray(jG(u, jnp.asarray(v)))
        tw = Hm.LEE(w)
        out["energy_only"].append({"rel": float(np.linalg.norm(o[4] - tw) / np.linalg.norm(tw)),
                                   "other_rows_max": float(np.max(np.abs(o[:4])))})
    # five-field direction: L v = K(dT), dT = T'(u) v (ideal gas, T = (g-1)(E - |m|^2/(2 rho))/(rho R))
    v = rng.standard_normal(U.shape) * np.abs(U).mean(axis=(1, 2, 3))[:, None, None, None] * 1e-2
    o = np.asarray(jG(u, jnp.asarray(v)))
    g, Rg = Hm.g, Hm.R
    rho, m, E = U[0], U[1:4], U[4]
    ke = 0.5 * np.sum(m * m, axis=0) / rho
    dT = (g - 1.0) / Rg * ((v[4] - np.sum(m * v[1:4], axis=0) / rho + ke / rho * v[0]) / rho
                           - (E - ke) * v[0] / rho ** 2)
    tw = Hm.K(dT)
    out["five_field"] = {"rel": float(np.linalg.norm(o[4] - tw) / np.linalg.norm(tw)),
                         "other_rows_max": float(np.max(np.abs(o[:4])))}
    ok = all(e["rel"] <= TOL and e["other_rows_max"] == 0.0 for e in out["energy_only"]) \
        and out["five_field"]["rel"] <= TOL * 10 and out["five_field"]["other_rows_max"] == 0.0
    out["pass"] = bool(ok)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "cpucheck_N%d.json" % N), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out))
    print("CPU JAX vs numpy twin:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
