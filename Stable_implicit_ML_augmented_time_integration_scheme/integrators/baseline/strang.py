"""integrators.baseline.strang -- the corrected Strang split of the experiments (E19 arm ii / E23 / E26 'SPL'):
conduction dt/2 (two-stage L-stable SDIRK2, gamma = 1 - 1/sqrt2) -> flow dt (RK3 on f - f_heat) -> conduction dt/2,
the interval of length T split into acoustic-CFL sub-steps.

Integrator parts only.  The physics (the conduction stage solve on the energy row with kappa re-evaluated per stage,
the flow RHS, the acoustic step limit) comes from an adapter: integrators/rhs/jaxfluids_split.py.
Sources (arithmetic copied statement for statement; identity: tests/gpu/identity_3d.py):
  sdirk2           experiments/E19_split_order/code/e19_gpu.py make_cond_nl.cond (stage 2 right side
                   en + ((1 - g)/g) (e1 - en), e1 = the stage-1 value)
  strang_substep   experiments/E12_cheap_variant_decisive/code/e12_gpu.py split_substep
  split_interval   experiments/E26_linear_weights_fair/code/e26_gpu.py run_split (the E15 subdivision loop)
"""
import math

GAMMA = 1.0 - 1.0 / math.sqrt(2.0)


def sdirk2(stage_solve, en, gamma=GAMMA):
    """Two-stage SDIRK2 for e' = A e (A stiff, linear in the stage): stage_solve(rhs, k) returns the stage value e_k
    solving (I - gamma h A_k) e_k = rhs (k = 1, 2; the adapter holds h and may re-evaluate A per stage)."""
    e1 = stage_solve(en, 1)
    return stage_solve(en + ((1.0 - gamma) / gamma) * (e1 - en), 2)


def strang_substep(cond, flow, u, dt, sync=None, on_flow=None):
    """cond(u, dt/2) -> flow(u, dt) -> cond(u, dt/2); sync: device sync of the result (e8 S6.sync)."""
    u = cond(u, 0.5 * dt)
    if on_flow is not None:
        on_flow()
    u = flow(u, dt)
    u = cond(u, 0.5 * dt)
    return sync(u) if sync is not None else u


def split_interval(substep, dt_max, u, T_int, finite=None):
    """One interval of length T_int in n equal sub-steps, n = ceil(T_int / dt_max(u)); dt_max re-evaluated before
    every sub-step after the first and the remaining sub-steps re-gridded when one would exceed it.
    Returns (u, info) with x = T_int / dt_max(u at the start), n_substeps, n_substeps_planned, regrid, finite."""
    dmax0 = dt_max(u)
    x = T_int / dmax0
    n = max(1, int(math.ceil(x - 1e-12)))
    n0, nsub, t_done, regrid = n, 0, 0.0, 0
    while nsub < n:
        dmax = dmax0 if nsub == 0 else dt_max(u)
        sub = (T_int - t_done) / (n - nsub)
        if sub > dmax * (1.0 + 1e-12):
            n = nsub + int(math.ceil((T_int - t_done) / dmax - 1e-12))
            sub = (T_int - t_done) / (n - nsub)
            regrid += 1
        u = substep(u, sub)
        t_done += sub
        nsub += 1
        if finite is not None and not finite(u):
            break
    return u, {"x": x, "n_substeps": nsub, "n_substeps_planned": n0, "regrid": regrid,
               "finite": (finite(u) if finite is not None else None)}
