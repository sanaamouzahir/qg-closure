"""E29 laptop/cluster cases on the REAL JAX-Fluids residual with LINEAR reconstruction weights (UPWIND5, E17's
registration, imported read-only), built at any grid N from the production case JSONs:
  TGV    : P3 TGV_k2 case (gamma 5/3, R 0.6, mu 1e-6, kappa 0.05 T^3), initial condition at t = 0 (V0 = 0.35).
           (The 128^3 production state is the restart at t ~ 1.2; at small N the t = 0 IC is used - declared.)
  Q1, Q10: P2 heater cases (weak / strong heater: kappa 0.216 T^3, steady Gaussian pressure source 0.836 / 8.36),
           initial condition at t = 0 (cold gas, hot r < 0.08 core) unless advanced.
Lane numerics: E3 setup K0 (HLLC + Einfeldt, char-primitive reconstruction, CENTRAL4 dissipative fluxes, positivity
limiters ON) with reconstruction_stencil = UPWIND5 (linear weights d = 1/10, 6/10, 3/10).
Ops built with production e6_core.Ops on a laptop State (no file I/O, no GPU assertion).  The viscous-only residual
(term set 'V') is built too: L_visc v = jvp of R_V.f at u_n (the production viscous discretisation, exactly).
h_RK3 = JAX-Fluids' own time step at CFL 0.5 (acoustic + viscous + heat limits) at the start state.
"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E29 = os.path.dirname(HERE)
EXP = os.path.dirname(E29)
for p in (os.path.join(EXP, "E8_implicit_slope_first_march", "code"), os.path.join(EXP, "cost_step_count_run_stats", "code"),
          os.path.join(EXP, "E17_tgv_linear_weights", "code"), os.path.join(EXP, "E10_step_reuse", "code")):
    if p not in sys.path:
        sys.path.append(p)

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)

CASE_FILES = {
    "TGV": os.path.join(EXP, "P3_physics_variety", "cases", "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", "runs",
                        "N32_t4.5", "setup", "case_TGV_k2_32.json"),
    "Q1": os.path.join(EXP, "P2_point_explosion", "cases", "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3",
                       "runs", "N64_t1.2", "setup", "case_Q1_128.json"),
    "Q10": os.path.join(EXP, "P2_point_explosion", "cases", "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2",
                        "runs", "N64_t1.2", "setup", "case_Q10_128.json"),
}
NUM_FILE = os.path.join(EXP, "E3_step_size_resolution", "setup", "K0", "numerical_setup.json")
SCR = os.path.join(E29, "results", "jxf_scratch")


def case_at(name, N, kappa_scale=1.0):
    c = json.load(open(CASE_FILES[name]))
    c = copy.deepcopy(c)
    for a in "xyz":
        c["domain"][a]["cells"] = int(N)
    c["general"]["save_path"] = SCR
    if kappa_scale != 1.0:
        tc = c["material_properties"]["transport"]["thermal_conductivity"]
        tc["value"] = "lambda T: %r*(%s)(T)" % (float(kappa_scale), tc["value"])
    return c


def lin_num():
    import e17_gpu as E17
    E17.register_upwind5()
    num = copy.deepcopy(json.load(open(NUM_FILE)))
    num["conservatives"]["convective_fluxes"]["godunov"]["reconstruction_stencil"] = E17.UPW
    return num


class LapState:
    """Laptop State with the production State interface used by e6_core.Ops / e8 step code."""

    def __init__(self, name, N, u=None, t=0.0, h_rk3=None, kappa_scale=1.0):
        from e2_wrapper import build_residual
        self._build = build_residual
        self.state, self.grid = name, int(N)
        self.case = case_at(name, N, kappa_scale)
        self.num = lin_num()
        if name.startswith("Q"):                       # heater lane numerics = K0 + active custom forcing (P2 setup)
            self.num["active_forcings"] = {"is_custom_forcing": True}
        self.lane_limiters = "on"
        self.has_heater = name.startswith("Q")
        os.makedirs(SCR, exist_ok=True)
        R0 = build_residual(self.case, self.num, "C", "on", self.has_heater, 0.0, 1.0)
        self.u = jnp.asarray(R0.state()) if u is None else jnp.asarray(u)
        self.t = float(t)
        self._R0 = R0
        self.h_rk3 = jxf_dt(R0, self.u) if h_rk3 is None else float(h_rk3)

    def residual(self, term_set, stable_tangent=False):
        heater = self.has_heater and term_set == "C"
        return self._build(self.case, self.num, term_set, self.lane_limiters, heater, self.t, self.h_rk3,
                           stable_tangent=False)


def jxf_dt(R, u):
    """JAX-Fluids' own time step (CFL of the numerical setup = 0.5; acoustic, viscous and heat limits) at state u."""
    from jaxfluids.time_integration.time_step_size import compute_time_step_size
    sm = R.sm
    nh = R.nh
    cons = jnp.pad(jnp.asarray(u), ((0, 0), (nh, nh), (nh, nh), (nh, nh)), mode="wrap")
    prim = R.em.get_primitives_from_conservatives(cons)
    fe, fv = R.hm.fill_edge_halos_material, R.hm.fill_vertex_halos_material
    prim, cons = R.hm.perform_halo_update_material(prim, 0.0, fe, fv, cons, ml_setup=R.ml_setup)
    T = R.mm.get_temperature(prim)
    T = R.hm.perform_outer_halo_update_temperature(T, 0.0, fe, fv)
    return float(compute_time_step_size(prim, T, None, None, None, sm.domain_information, sm.equation_information,
                                        sm.material_manager, sm.solid_properties_manager, sm.numerical_setup))


STATES = os.path.join(E29, "results", "states")
T_TARGET = {"TGV": 1.2, "Q1": 0.6, "Q10": 1.1}      # production restart times (TGVr t0 1.20, Q1a 0.60, H1 1.10)


def developed_state(name, N, kappa_scale=1.0, t_target=None):
    """Advance the case IC with JAX-Fluids' own RK3 (CFL 0.5, the lane numerics with linear weights) to t_target
    (default: the production restart time).  Cached in results/states/<name>_<N>_ks<k>.npz with t and h_RK3 = JAX-Fluids'
    time step at the cached state.  Returns a LapState at that state."""
    import time as _t
    t_target = T_TARGET[name] if t_target is None else float(t_target)
    os.makedirs(STATES, exist_ok=True)
    fn = os.path.join(STATES, "%s_%d_ks%g_t%g.npz" % (name, N, kappa_scale, t_target))
    if os.path.exists(fn):
        d = np.load(fn)
        return LapState(name, N, u=d["u"], t=float(d["t"]), h_rk3=float(d["h_rk3"]), kappa_scale=kappa_scale)
    S = LapState(name, N, kappa_scale=kappa_scale)
    R = S._R0
    t0 = _t.perf_counter()
    nst = 0
    while R.t < t_target - 1e-14:
        R.advance(1)
        nst += 1
    u = np.asarray(R.state())
    h = jxf_dt(R, u)
    np.savez(fn, u=u, t=R.t, h_rk3=h, n_steps=nst, wall_s=_t.perf_counter() - t0)
    return LapState(name, N, u=u, t=R.t, h_rk3=h, kappa_scale=kappa_scale)


def make_ops(S):
    import e6_core as C
    ops = C.Ops(S)
    RV = S.residual("V")
    ops._fV = jax.jit(RV.f)
    ops._jV = jax.jit(lambda u, v: jax.jvp(RV.f, (u,), (v,))[1])
    C.install_temperature_jvp(ops.sc)
    return ops


def gas_of(S):
    eos = S.case["material_properties"]["equation_of_state"]
    return float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])


if __name__ == "__main__":
    import time
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    name = sys.argv[1] if len(sys.argv) > 1 else "TGV"
    t0 = time.perf_counter()
    S = LapState(name, N)
    ops = make_ops(S)
    u = S.u
    print("built", name, N, "h_rk3", S.h_rk3, "wall %.1f" % (time.perf_counter() - t0), flush=True)
    for nm, fn in (("f", lambda: ops._f(u)), ("jG", lambda: ops._jG(u, u)), ("jV", lambda: ops._jV(u, u)),
                   ("fV", lambda: ops._fV(u))):
        fn().block_until_ready()
        ts = []
        for _ in range(10):
            a = time.perf_counter()
            fn().block_until_ready()
            ts.append(time.perf_counter() - a)
        print(nm, "%.2f ms" % (1e3 * np.median(ts)), flush=True)
