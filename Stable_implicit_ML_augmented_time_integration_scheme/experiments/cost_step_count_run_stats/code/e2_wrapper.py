"""E2 wrapper: E1's Residual (experiments/E1_ad_rung_cost/code/e1_wrapper.py, imported, never modified)
extended with
  * the five E2 term sets (spec 4.2) through numerical_setup.active_physics only,
  * the positivity-limiter toggle ("on" = lane block kept, "off" = block removed -> JAX-Fluids 819edcd
    read_positivity defaults flux_limiter=False, is_interpolation_limiter=False; "none" = lane has no block),
  * the heater forcing buffer (decision 5): ForcingBuffers from JAX-Fluids' own Forcing.compute_forcings,
    passed to space_solver.compute_rhs(forcing_buffers=...), which adds them to rhs_conservatives
    (solvers/space_solver.py l.394-410 at 819edcd).

E2Residual.f is E1's Residual.f with ONE addition, the forcing_buffers keyword.  With heater=False it must be
bitwise E1's f: states/build checks this against e1_wrapper.Residual.f (independent object, L008).
"""
import copy
import inspect
import os
import sys

import jax
import jax.numpy as jnp

from e2_paths import E1_CODE

sys.path.insert(0, E1_CODE)  # read-only
from e1_wrapper import Residual  # noqa: E402

# (is_convective_flux, is_viscous_flux, is_heat_flux) -- decision 6: independent booleans at 819edcd
TERM_SETS = {"C": (True, True, True),     # full f
             "E": (True, True, False),    # convective + viscous (IMEX explicit part)
             "G": (False, False, True),   # heat only (L = J_G)
             "A": (True, False, False),   # convective only
             "V": (False, True, False)}   # viscous only
LIMITER_SETTINGS = ("on", "off", "none")


def numerical_setup_for(base_num: dict, term_set: str, limiters: str, integrator: str = None) -> dict:
    """Lane numerical setup with the term set applied and the positivity block per `limiters`."""
    d = copy.deepcopy(base_num)
    ap = d["active_physics"]
    ap["is_convective_flux"], ap["is_viscous_flux"], ap["is_heat_flux"] = TERM_SETS[term_set]
    has = "positivity" in d["conservatives"]
    if limiters == "on":
        assert has, "limiters=on but the lane numerical setup has no positivity block"
    elif limiters == "off":
        assert has, "limiters=off requested for a lane without limiters (use 'none')"
        d["conservatives"].pop("positivity")
    elif limiters == "none":
        assert not has, "limiters=none but the lane numerical setup HAS a positivity block"
    else:
        raise ValueError(limiters)
    assert d["precision"]["is_double_precision_compute"] is True
    if integrator is not None:
        d["conservatives"]["time_integration"]["integrator"] = integrator
    return d


def positivity_readback(R) -> dict:
    """The positivity setup as JAX-Fluids parsed it (independent of our dict edit)."""
    return {k: v for k, v in R.im.numerical_setup.conservatives.positivity._asdict().items()}


# L012: pin the compute_rhs signature we rely on (forcing_buffers keyword).
def _pin_signature(ss):
    params = list(inspect.signature(ss.compute_rhs).parameters)
    assert "forcing_buffers" in params and "ml_setup" in params, params


class E2Residual(Residual):
    """E1 Residual + optional heater forcing buffer.  `heater` only for set C of the H states."""

    def __init__(self, case_setup: dict, numerical_setup: dict, heater: bool = False):
        super().__init__(case_setup, numerical_setup)
        _pin_signature(self.ss)
        self.heater = bool(heater)
        self.forcing_buffers = None
        if self.heater:
            assert self.sm.numerical_setup.active_forcings.is_custom_forcing, "heater requested, no custom forcing"
            fb, _, _ = self.sm.forcings_computer.compute_forcings(
                self.jxf.simulation_buffers, self.jxf.time_control_variables, self.jxf.forcing_parameters,
                self.sm.do_runge_kutta_stages, ml_setup=self.ml_setup)
            self.forcing_buffers = fb

    def source_array(self):
        """The (5,N,N,N) custom-forcing array inside the forcing buffers (None without heater)."""
        if self.forcing_buffers is None:
            return None
        arrs = [getattr(self.forcing_buffers, k) for k in self.forcing_buffers._fields
                if getattr(self.forcing_buffers, k) is not None]
        assert len(arrs) == 1, [k for k in self.forcing_buffers._fields]
        return arrs[0]

    def set_point(self, t: float, dt: float):
        """Closed-over constants of f (spec 4.1)."""
        self.t, self.dt = float(t), float(dt)

    def f(self, u):
        # identical sequence to e1_wrapper.Residual.f (819edcd stage sequence); only forcing_buffers added
        nh = self.nh
        cons = jnp.pad(u, ((0, 0), (nh, nh), (nh, nh), (nh, nh)), mode="wrap")
        assert cons.shape == self.padded_shape, (cons.shape, self.padded_shape)
        prim = self.em.get_primitives_from_conservatives(cons)
        fe, fv = self.hm.fill_edge_halos_material, self.hm.fill_vertex_halos_material
        prim, cons = self.hm.perform_halo_update_material(prim, self.t, fe, fv, cons, ml_setup=self.ml_setup)
        T = None
        if self.is_T:
            T = self.mm.get_temperature(prim)
            T = self.hm.perform_outer_halo_update_temperature(T, self.t, fe, fv)
        rhs, _, _ = self.ss.compute_rhs(cons, prim, T, self.t, self.dt,
                                        forcing_buffers=self.forcing_buffers, ml_setup=self.ml_setup)
        out = rhs.euler_buffers.conservatives
        if out.shape == self.padded_shape:
            out = self.interior(out)
        return out


# jvp rules of every residual built in this process (read back from the instances; e2_results records it)
RULES_BUILT = []


def jvp_rule_in_effect() -> str:
    """'stock_jvp' | 'stable_tangent' | 'mixed:...' over the convective residuals built in this process;
    'none' when no convective residual was built (sets G/V: no WENO, the rule does not apply)."""
    conv = sorted(set(r for r, c in RULES_BUILT if c))
    if not conv:
        return "none"
    return conv[0] if len(conv) == 1 else "mixed:" + ",".join(conv)


def build_residual(case: dict, lane_num: dict, term_set: str, limiters: str, heater: bool,
                   t: float, dt: float, stable_tangent: bool = False) -> E2Residual:
    """One residual for (term set, limiter setting, heater), evaluated at the state's (t, dt).
    stable_tangent=True installs the cancellation-free WENO5-Z tangent (e2_weno_tangent.py; primal unchanged)."""
    if heater:
        assert term_set == "C", "decision 5: the heater belongs to set C only"
    R = E2Residual(case, numerical_setup_for(lane_num, term_set, limiters), heater=heater)
    R.set_point(t, dt)
    conv = bool(TERM_SETS[term_set][0])
    R.jvp_rule = "stock_jvp"
    if stable_tangent:
        from e2_weno_tangent import install
        R.jvp_rule = install(R)
    elif conv:
        from e2_weno_tangent import is_installed
        assert not is_installed(R.ss.convective_flux_solver.reconstruction_stencil)
    RULES_BUILT.append((R.jvp_rule, conv))
    return R
