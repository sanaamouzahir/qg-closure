"""E1: pure residual f(u) of the JAX-Fluids space solver on the interior conservative state.

f reproduces the sequence one RK stage executes in
jaxfluids/simulation_manager.py::_do_integration_step (commit 819edcd, lines 943-979 and
the compute_rhs call at line 796): conservatives -> primitives -> halo update -> temperature
(only when viscous or heat flux is active, exactly as the stepper) -> space_solver.compute_rhs.
JAX-Fluids itself is not modified.  Verified against the stepper by check 0 in audit_jet.py
(one EULER step of the SimulationManager on the same state must equal u + dt*f(u)).
"""
import copy
import jax
import jax.numpy as jnp
from jaxfluids import InputManager, InitializationManager, SimulationManager
from jaxfluids.data_types.ml_buffers import (ParametersSetup, CallablesSetup,
                                             combine_callables_and_params)

TERM_SETS = {"A": (True, False, False), "B": (False, True, True), "C": (True, True, True)}


def make_case_setup(base_case: dict, n: int, save_path: str) -> dict:
    d = copy.deepcopy(base_case)
    for a in "xyz":
        d["domain"][a]["cells"] = n
    d["general"]["save_path"] = save_path
    return d


def make_numerical_setup(base_num: dict, term_set: str, integrator: str | None = None) -> dict:
    d = copy.deepcopy(base_num)
    ap = d["active_physics"]
    ap["is_convective_flux"], ap["is_viscous_flux"], ap["is_heat_flux"] = TERM_SETS[term_set]
    if integrator is not None:
        d["conservatives"]["time_integration"]["integrator"] = integrator
    return d


class Residual:
    """Builds the JAX-Fluids managers once; exposes f(u) as a pure function of the interior state."""

    def __init__(self, case_setup: dict, numerical_setup: dict):
        self.im = InputManager(case_setup, numerical_setup)
        self.init = InitializationManager(self.im)
        self.sm = SimulationManager(self.im)
        di = self.sm.domain_information
        self.nh = int(di.nh_conservatives)
        self.slices = di.domain_slices_conservatives
        self.is_T = bool(self.sm.equation_information.is_compute_temperature)
        self.ml_setup = combine_callables_and_params(CallablesSetup(), ParametersSetup())
        self.hm, self.em = self.sm.halo_manager, self.sm.equation_manager
        self.mm, self.ss = self.sm.material_manager, self.sm.space_solver
        self.jxf = self.init.initialization()
        self.t = float(self.jxf.time_control_variables.physical_simulation_time)
        self.dt = float(self.jxf.time_control_variables.physical_timestep_size or 0.0)
        self.padded_shape = self.jxf.simulation_buffers.material_fields.conservatives.shape

    # ---- state handling -------------------------------------------------------------
    def interior(self, cons_padded):
        nhx, nhy, nhz = self.slices
        return cons_padded[..., nhx, nhy, nhz]

    def state(self):
        return self.interior(self.jxf.simulation_buffers.material_fields.conservatives)

    def set_state_from(self, other: "Residual"):
        """Adopt another Residual's buffers (same case, possibly different integrator)."""
        self.jxf = other.jxf
        self.t, self.dt = other.t, other.dt

    def advance(self, n_steps: int):
        """n_steps of JAX-Fluids' own integrator (CFL from the numerical setup)."""
        jxf = self.jxf
        for _ in range(n_steps):
            cfp = self.sm.compute_control_flow_params(jxf.time_control_variables,
                                                      jxf.step_information)
            jxf, _ = self.sm.do_integration_step(jxf, cfp, ParametersSetup(), CallablesSetup())
        self.jxf = jxf
        self.t = float(jxf.time_control_variables.physical_simulation_time)
        self.dt = float(jxf.time_control_variables.physical_timestep_size)
        return self.state()

    # ---- the residual ---------------------------------------------------------------
    def f(self, u):
        nh = self.nh
        # Periodic wrap-pad, NOT zero-pad: JAX-Fluids' halo fill is buffer*(1-mask)+halo*mask, so a
        # NaN in a ghost cell (rho=0 -> primitives NaN) survives the fill (NaN*0 = NaN). Observed in
        # audit job 23588361 (f NaN in all 6 configs while the stepper's own dt stayed finite). For a
        # periodic box wrap == the exact halo content; the fill then overwrites it with identical values.
        cons = jnp.pad(u, ((0, 0), (nh, nh), (nh, nh), (nh, nh)), mode="wrap")
        assert cons.shape == self.padded_shape, (cons.shape, self.padded_shape)
        prim = self.em.get_primitives_from_conservatives(cons)
        fe, fv = self.hm.fill_edge_halos_material, self.hm.fill_vertex_halos_material
        prim, cons = self.hm.perform_halo_update_material(prim, self.t, fe, fv, cons,
                                                          ml_setup=self.ml_setup)
        T = None
        if self.is_T:
            T = self.mm.get_temperature(prim)
            T = self.hm.perform_outer_halo_update_temperature(T, self.t, fe, fv)
        rhs, _, _ = self.ss.compute_rhs(cons, prim, T, self.t, self.dt, ml_setup=self.ml_setup)
        out = rhs.euler_buffers.conservatives  # IntegrationBuffers.euler_buffers (buffers.py:120); the spec's ".euler" does not exist at 819edcd
        if out.shape == self.padded_shape:
            out = self.interior(out)
        return out
