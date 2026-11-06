"""lq_cases.py -- the NEW low-q 3-D candidate cases (Sanaa, 5 Nov: low-q cases that do not suffer from what limits the
heaters).  Pure python at import (no jax): the case and numerical setup dicts, the analytic initial conditions as
JAX-Fluids lambda strings, a numpy evaluator of the same strings (laptop tests), and build(name, N) -> a case object
with the interface the S5 drivers read (prob, cx, u0, t0, h, dx, smax), made on the GPU node.

Why new cases.  The strong / weak heaters are order 1 for every method: their positivity limiters fire on every state
(ambient p 6e-4, x1000 pressure jump across a front narrower than one cell; job 28030008: 289 of 289 states limited)
and their start states come from a WENO5-Z run (17 % f mismatch).  Every candidate here has p = O(1) (the limiters'
thresholds, face p < 1e-10 / rho < 1e-12 and the NASA pseudo-step, are never approached), NO heater source, a smooth
periodic analytic initial state evaluated by JAX-Fluids itself at the cell centres (no WENO-made state), and strong
conduction lambda(T) = lambda0 T^3, so that the scheme's L (the exact heat Jacobian) carries the stiffness and the
rest (acoustics, convection, viscosity) is slow at our dt: low q.

Same equations and f as every E31 case: compressible Navier-Stokes with heat conduction (JAX-Fluids residual of
e2_wrapper.build_residual), ideal gas gamma = 5/3, R = 0.6 (c_v = 0.9), unit periodic box, 64^3, convective flux HLLC
with Einfeldt signal speeds on the linear upwind-5 reconstruction (char-primitive), CENTRAL4 dissipative fluxes,
positivity limiters ON (NASA flux limiter + interpolation limiter), float64.  The numerical setup below is the hot
bump's (E11 trackD HOTCOND_64 setup/numerical_setup.json, read on ORCD 5 Nov) verbatim; the reconstruction is
switched to UPWIND5 in memory by ctx16.make_ctx exactly as E17's LinState does for every E31 case.

Context path (declared difference from an E31 case): the context is built by experiments/S5_3d/code/ctx16.py
make_ctx(name, N=64) (the S5 wiring builder: e2_wrapper.build_residual + e6_core.Ops + install_temperature_jvp +
e17_gpu.register_upwind5, unchanged), not by the E31 runner (which needs a stored state folder).  The state is the
case's initial condition at t = 0; h_RK3 = 0.9 x 2.51 / |lambda_max(J(u0))| (40 power iterations, the hot bump's
dt_cond rule).  The case / numerical setup files are written by write_setup() into the run folder and registered in
ctx16.CASES16 at run time (ctx16.py itself unchanged).

Candidates (T in units where T = p / (rho R); c = sqrt(gamma R T) = 1 at T = 1):
  LQ1 multi-mode temperature relaxation: quiescent gas (u = 0), uniform p = 0.6, T = 1 + 0.15 cos(2 pi x) cos(2 pi y)
      cos(2 pi z) + 0.07 sin(2 pi (x + 2 z) + 0.3) cos(2 pi y) (T in [0.78, 1.22]), rho = p / (R T); lambda = 1.0 T^3,
      mu = 1e-6.  Heat diffuses (two mode families, k^2 = 3 and 6 (2 pi)^2), the pressure it creates drives weak sound.
  LQ2 gentle hot bump at O(1) pressure: quiescent, uniform p = 0.6, T = 1 + 0.5 exp(-s^2 / (2 sigma^2)), sigma = 0.1
      (6.4 cells), s^2 = sum_d sin^2(pi (x_d - 1/2)) / pi^2 (the periodic C-infinity distance to the centre); the
      production conductivity law lambda = 0.216 T^3, mu = 1e-6.  A nonlinear (T^3) thermal wave from a hot core.
  LQ3 low-Mach conductive Taylor-Green: u = U sin(2 pi x') cos(2 pi y') cos(2 pi z'), v = -U cos sin cos, w = 0,
      x' = x - 0.05 (zero planes off the cell faces), U = 0.1 (Mach 0.1), p = 0.6 + (U^2 / 16)(cos 4 pi x' + cos 4 pi y')
      (cos 4 pi z' + 2), T = 1 + 0.15 cos(2 pi x + 0.4) cos(2 pi y + 0.2) cos(2 pi z), rho = p / (R T); lambda = 1.0 T^3,
      mu = 5e-4 (Re = U L / nu ~ 32 with L = 1 / (2 pi)): vortical convection + viscosity + strong conduction.
"""
import json
import os

GAMMA, RGAS = 5.0 / 3.0, 0.6

# numerical setup: HOTCOND_64 setup/numerical_setup.json (E11 trackD, the hot bump; read on ORCD 5 Nov) verbatim
NUM = {
    "conservatives": {
        "halo_cells": 5,
        "time_integration": {"integrator": "RK3", "CFL": 0.5},
        "convective_fluxes": {"convective_solver": "GODUNOV",
                              "godunov": {"riemann_solver": "HLLC", "signal_speed": "EINFELDT",
                                          "reconstruction_stencil": "WENO5-Z",
                                          "reconstruction_variable": "CHAR-PRIMITIVE"}},
        "dissipative_fluxes": {"reconstruction_stencil": "CENTRAL4", "derivative_stencil_center": "CENTRAL4",
                               "derivative_stencil_face": "CENTRAL4"},
        "positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM", "is_interpolation_limiter": True,
                       "limit_velocity": False}},
    "active_physics": {"is_convective_flux": True, "is_viscous_flux": True, "is_heat_flux": True,
                       "is_volume_force": False},
    "precision": {"is_double_precision_compute": True, "is_double_precision_output": True},
    "output": {"is_xdmf": False, "derivative_stencil": "CENTRAL4",
               "logging": {"is_positivity": True, "is_only_last_stage": False}},
    "active_forcings": {"is_custom_forcing": False},
}

def _T_lq1():
    return ("(1.0 + 0.15*jnp.cos(2*jnp.pi*x)*jnp.cos(2*jnp.pi*y)*jnp.cos(2*jnp.pi*z)"
            " + 0.07*jnp.sin(2*jnp.pi*(x + 2*z) + 0.3)*jnp.cos(2*jnp.pi*y))")


def _T_lq2():
    s2 = "((jnp.sin(jnp.pi*(x-0.5))**2 + jnp.sin(jnp.pi*(y-0.5))**2 + jnp.sin(jnp.pi*(z-0.5))**2)/jnp.pi**2)"
    return "(1.0 + 0.5*jnp.exp(-%s/(2*0.1**2)))" % s2


def _T_lq3():
    return "(1.0 + 0.15*jnp.cos(2*jnp.pi*x + 0.4)*jnp.cos(2*jnp.pi*y + 0.2)*jnp.cos(2*jnp.pi*z))"


_U3, _D3 = 0.1, 0.05
_P3 = ("(0.6 + (%r**2/16.0)*(jnp.cos(4*jnp.pi*(x-%r)) + jnp.cos(4*jnp.pi*(y-%r)))*(jnp.cos(4*jnp.pi*(z-%r)) + 2.0))"
       % (_U3, _D3, _D3, _D3))

CASES = {
    "LQ1": dict(name="multi-mode temperature relaxation, quiescent, p 0.6, lambda 1.0 T^3",
                T=_T_lq1(), p="0.6", u="0.0", v="0.0", w="0.0", lam0=1.0, mu=1e-6),
    "LQ2": dict(name="gentle hot bump (T peak 1.5), quiescent, p 0.6, lambda 0.216 T^3 (production law)",
                T=_T_lq2(), p="0.6", u="0.0", v="0.0", w="0.0", lam0=0.216, mu=1e-6),
    "LQ3": dict(name="low-Mach (0.1) conductive Taylor-Green, mu 5e-4, lambda 1.0 T^3",
                T=_T_lq3(), p=_P3,
                u="(%r*jnp.sin(2*jnp.pi*(x-%r))*jnp.cos(2*jnp.pi*(y-%r))*jnp.cos(2*jnp.pi*(z-%r)))" % (
                    _U3, _D3, _D3, _D3),
                v="(-%r*jnp.cos(2*jnp.pi*(x-%r))*jnp.sin(2*jnp.pi*(y-%r))*jnp.cos(2*jnp.pi*(z-%r)))" % (
                    _U3, _D3, _D3, _D3),
                w="0.0", lam0=1.0, mu=5e-4),
}


def _lam(expr):
    return "lambda x, y, z: " + expr


def case_dict(name, N=64):
    """the JAX-Fluids case setup of candidate `name` at N cells per axis (unit periodic box, no forcing)"""
    c = CASES[name]
    rho = "(%s)/(%r*%s)" % (c["p"], RGAS, c["T"])
    ic = {"rho": _lam(rho), "u": _lam(c["u"]) if c["u"] != "0.0" else 0.0,
          "v": _lam(c["v"]) if c["v"] != "0.0" else 0.0, "w": 0.0,
          "p": _lam(c["p"]) if c["p"] != "0.6" else 0.6}
    dom = {ax: {"cells": int(N), "range": [0.0, 1.0]} for ax in ("x", "y", "z")}
    dom["decomposition"] = {"split_x": 1, "split_y": 1, "split_z": 1}
    return {
        "general": {"case_name": "%s_%d" % (name, N), "end_time": 1.0, "save_path": "./results_%s" % name,
                    "save_dt": 1.0},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": dom,
        "boundary_conditions": {k: {"type": "PERIODIC"} for k in ("east", "west", "north", "south", "top", "bottom")},
        "initial_condition": ic,
        "forcings": {"custom_forcing": {"rho": 0.0, "u": 0.0, "v": 0.0, "w": 0.0, "p": 0.0}},
        "material_properties": {
            "equation_of_state": {"model": "IdealGas", "specific_heat_ratio": GAMMA, "specific_gas_constant": RGAS},
            "transport": {"dynamic_viscosity": {"model": "CUSTOM", "value": float(c["mu"])}, "bulk_viscosity": 0.0,
                          "thermal_conductivity": {"model": "CUSTOM", "value": "lambda T: %r * T**3" % c["lam0"]}}},
        "nondimensionalization_parameters": {"density_reference": 1.0, "length_reference": 1.0,
                                             "velocity_reference": 1.0, "temperature_reference": 1.0},
        "output": {"primitives": ["density", "velocity", "pressure", "temperature"]},
    }


def write_setup(name, root, N=64):
    """case_<name>.json + numerical_setup.json under root/<name>/ (atomic); returns the ctx16.CASES16 entry"""
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    for fn, obj in (("case_%s.json" % name, case_dict(name, N)), ("numerical_setup.json", NUM)):
        p = os.path.join(d, fn)
        with open(p + ".tmp", "w", newline="\n") as fh:
            json.dump(obj, fh, indent=1)
            fh.write("\n")
        os.replace(p + ".tmp", p)
    return {"dir": d, "case": "case_%s.json" % name, "family": "heat", "name": CASES[name]["name"]}


# ------------------------------------------------------------------------------------------------ numpy evaluator
def eval_ic(name, N=64):
    """the primitive initial state on the cell centres with numpy (same strings as JAX-Fluids evaluates; jnp -> numpy):
    dict rho, u, v, w, p, T (arrays N^3).  Laptop tests and the in-job cross-check against JAX-Fluids' own u0."""
    import numpy as np
    xc = (np.arange(N) + 0.5) / N
    x, y, z = np.meshgrid(xc, xc, xc, indexing="ij")
    ic = case_dict(name, N)["initial_condition"]
    out = {}
    for k in ("rho", "u", "v", "w", "p"):
        v = ic[k]
        out[k] = (eval(v, {"jnp": np})(x, y, z) if isinstance(v, str) else float(v) + 0.0 * x)
        out[k] = np.broadcast_to(out[k], x.shape).astype(np.float64)
    out["T"] = out["p"] / (out["rho"] * RGAS)
    return out


def conserved(prim):
    import numpy as np
    rho = prim["rho"]
    m = [rho * prim[k] for k in ("u", "v", "w")]
    E = prim["p"] / (GAMMA - 1.0) + 0.5 * rho * (prim["u"] ** 2 + prim["v"] ** 2 + prim["w"] ** 2)
    return np.stack([rho] + m + [E])


def estimates(name, N=64):
    """design numbers (no jax): T range, p range, c_max, kappa_max = lambda0 T^3 / (rho c_v), the explicit heat rate
    ~ 14 kappa_max / dx^2 (CENTRAL4 Laplacian bound, the hot bump's measured ratio), the acoustic CFL per unit dt"""
    import numpy as np
    pr = eval_ic(name, N)
    c = CASES[name]
    cv = RGAS / (GAMMA - 1.0)
    kap = c["lam0"] * pr["T"] ** 3 / (pr["rho"] * cv)
    cs = np.sqrt(GAMMA * pr["p"] / pr["rho"]) + np.sqrt(pr["u"] ** 2 + pr["v"] ** 2 + pr["w"] ** 2)
    dx = 1.0 / N
    lam_heat = 14.0 * float(kap.max()) / dx ** 2
    return dict(T_min=float(pr["T"].min()), T_max=float(pr["T"].max()), p_min=float(pr["p"].min()),
                p_max=float(pr["p"].max()), rho_min=float(pr["rho"].min()), c_max=float(cs.max()),
                kappa_max=float(kap.max()), kappa_min=float(kap.min()), h_rk3_est=0.9 * 2.51 / lam_heat,
                acfl_per_dt=float(cs.max()) / dx,
                stiff_ratio_est=(1.0 / (float(cs.max()) / dx)) / (0.9 * 2.51 / lam_heat),
                mach_max=float((np.sqrt(pr["u"] ** 2 + pr["v"] ** 2 + pr["w"] ** 2) /
                                np.sqrt(GAMMA * pr["p"] / pr["rho"])).max()),
                mu=c["mu"], lam0=c["lam0"])


# ------------------------------------------------------------------------------------------------ GPU-side build
class LQCase:
    """the case object of the S5 drivers for an LQ candidate (the attributes ol / nnj / fs read): name, cx, prob, u0,
    t0, h, dx, smax, info.  ref_state(0) = u0 (the analytic state); no stored reference exists."""

    def ref_state(self, c):
        return self.u0 if abs(c) < 1e-12 else None


def build(name, root, N=64):
    """the context through ctx16.make_ctx (registry entry added at run time, ctx16.py unchanged) and the problem
    adapter Prob3D, as s5_run.Case._ctx16 builds them (no reference computed here).  GPU / CPU job only."""
    import ctx16
    from integrators.rhs import jaxfluids_heat as JH
    import jax
    ctx16.CASES16[name] = write_setup(name, root, N)
    cx = ctx16.make_ctx(name, N=N)
    cs = LQCase()
    cs.name, cs.cx, cs.N = name, cx, int(N)
    cs.u0, cs.t0, cs.h = cx.S.u, cx.S.t, cx.S.h_rk3
    cs.prob = JH.Prob3D(cx, cx.norm_weights)
    cs.smax = ctx16.smax_fn(cx)
    cs.dx = [float(x) for x in cx.ops.sc.dx]
    import e6_core
    cs.info = dict(cx.info, recon=cx.recon_info["flag"], context="ctx16.make_ctx (S5 wiring builder) at N=%d" % N,
                   setup_dir=ctx16.CASES16[name]["dir"], e6_core_file=getattr(e6_core, "__file__", None),
                   jax=jax.__version__, candidate=CASES[name])
    return cs


def check_u0(cs):
    """JAX-Fluids' own u0 vs the numpy evaluation of the same strings (rel l2 per field): the IC is what we wrote"""
    import numpy as np
    ref = conserved(eval_ic(cs.name, cs.N))
    u = np.asarray(cs.u0)
    out = {}
    for i, f in enumerate(("rho", "rho_u", "rho_v", "rho_w", "E")):
        n = float(np.linalg.norm(ref[i]))
        out[f] = float(np.linalg.norm(u[i] - ref[i])) / n if n > 0 else float(np.linalg.norm(u[i] - ref[i]))
    out["max"] = max(out.values())
    return out


if __name__ == "__main__":
    for nm in CASES:
        print(nm, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in estimates(nm).items()}))
