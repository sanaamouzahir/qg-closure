"""integrators.baseline.sbdf2 -- second-order semi-implicit BDF (SBDF2, IMEX) with the linear operator L implicit:

    ((3/2) I - dt L) u_{n+1} = 2 u_n - u_{n-1}/2 + dt (2 N_n - N_{n-1}),   N = f - L u

solved as (I - (2/3) dt L) u_{n+1} = (2/3) rhs.  In the experiments it is the exact-L predictor of the RETIRED E-form
scheme (E7 X / E8 pred_sbdf2_exact, E26 arm gt, E27 / E31 locked E: 'exact-L SBDF2 predictor tau_P 1e-3') and the
ramp-step predictor (E31 ruling 9).  Not part of the W-form scheme.
Source (arithmetic copied): experiments/E8_implicit_slope_first_march/code/e8_scheme.py pred_sbdf2_exact.
RHS only: the caller supplies Lx(v) = L v and solve(b, coeffs) for (coeffs[0] I + coeffs[1] dt L) u = b (the 3-D
energy-row GMRES(10) solve: integrators/rhs/jaxfluids_split.py sbdf2_solver).
"""

COEFFS = (1.0, -2.0 / 3.0)


def sbdf2_rhs(un, un1, fn, fn1, dt, Lx):
    rhs = 2.0 * un - 0.5 * un1 + dt * (2.0 * (fn - Lx(un)) - (fn1 - Lx(un1)))
    return (2.0 / 3.0) * rhs


def sbdf2_step(un, un1, fn, fn1, dt, Lx, solve):
    """Returns (u_{n+1}, b, solve's extra outputs as a tuple)."""
    b = sbdf2_rhs(un, un1, fn, fn1, dt, Lx)
    out = solve(b, COEFFS)
    if isinstance(out, tuple):
        return out[0], b, out[1:]
    return out, b, ()
