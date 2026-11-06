"""spos.py -- the SMOOTH positivity treatment of the JAX-Fluids interpolation limiter (spec
experiments/S5_3d/spec/SMOOTH_POSITIVITY_HEATERS_spec.md v1; formulas and parameters: ../PLAN.md section 2).

Production (jaxfluids 0.2.1, solvers/positivity/limiter_interpolation.py, single phase): a face value of the upwind-5
reconstruction whose density is < 1e-12 or whose pressure is < 1e-10 is REPLACED by the first-order (WENO1) value, a
0/1 mask, so f jumps when a face crosses the threshold.  Here the mask becomes a C-infinity blend:

    s_rho = rho_hi / rho_lo,   s_p = (p_hi + p_b) / (p_lo + p_b)       (w_lo = the first-order face value, the upwind cell)
    phi(x) = exp(-1/x) (x > 0), 0 (x <= 0);   S(x) = phi(x) / (phi(x) + phi(1 - x))
    theta  = S(s_rho / sigma) * S(s_p / sigma)
    w_face = theta w_hi + (1 - theta) w_lo             on (rho, p) (every primitive when the setup limits the velocity)

theta = 1 (bit-identical production face) where both margins are >= sigma; theta = 0 (the first-order value, as in
production) where a margin is <= 0; a convex combination of two positive values in between, never below
floor_ratio(sigma) x w_lo.  Installed on the solver INSTANCE (the method limit_interpolation_xi of the case's
PositivityLimiterInterpolation object); the installed package is never edited.  Every jit cache is cleared so f, J v and
the nested tangent retrace through it.  The flux limiter is not touched (it never fires on the heater windows; it is
counted by the validation).

Pure functions take the array module (numpy for the laptop toys, jax.numpy in the jobs); no jax import here."""
SIGMA = 0.5                       # the chain's width (PLAN section 2); the validation's sensitivity arm uses 0.25
RULE = ("smooth positivity (spos.py): theta = S(s_rho/sigma) S(s_p/sigma), S(x) = phi(x)/(phi(x)+phi(1-x)), "
        "phi(x) = exp(-1/x) for x > 0 else 0, s = face value / first-order face value; w = theta w_hi + (1-theta) w_lo "
        "on (rho, p); replaces the 0/1 interpolation limiter (eps 1e-12 / 1e-10); flux limiter unchanged")


class Refused(Exception):
    pass


def phi(x, xp):
    """exp(-1/x) for x > 0, 0 otherwise; safe for autodiff (the inner where keeps the untaken branch finite)"""
    pos = x > 0
    return xp.where(pos, xp.exp(-1.0 / xp.where(pos, x, 1.0)), 0.0)


def smooth_step(x, xp):
    """C-infinity step: exactly 0 for x <= 0, exactly 1 for x >= 1, monotone in between"""
    a = phi(x, xp)
    b = phi(1.0 - x, xp)
    return a / (a + b)


def margin(hi, lo, xp):
    """hi / lo where lo > 0; -1 (theta 0, the first-order value) where the first-order value itself is not positive"""
    ok = lo > 0
    return xp.where(ok, hi / xp.where(ok, lo, 1.0), -1.0)


def face_theta(rho_hi, rho_lo, p_hi, p_lo, sigma, xp):
    """(theta, min margin) at every face; p_* include the background pressure"""
    s_r = margin(rho_hi, rho_lo, xp)
    s_p = margin(p_hi, p_lo, xp)
    th = smooth_step(s_r / sigma, xp) * smooth_step(s_p / sigma, xp)
    return th, xp.minimum(s_r, s_p)


def blend(w_hi, w_lo, theta, rows, xp):
    """theta w_hi + (1 - theta) w_lo on the primitive rows flagged in `rows` (a length-n 0/1 sequence), w_hi elsewhere.
    Exact at both ends: theta 1 gives w_hi and theta 0 gives w_lo bit for bit (as the production mask
    w_hi (1 - m) + w_lo m); theta broadcasts over the leading (primitive) axis"""
    m = xp.asarray([bool(r) for r in rows]).reshape((-1,) + (1,) * (w_hi.ndim - 1))
    return xp.where(m, theta * w_hi + (1.0 - theta) * w_lo, w_hi)


def floor_ratio(sigma, n=200001):
    """min over s in (0, 1] of the blended face value / w_lo = 1 - theta(s)(1 - s) (one margin active): the smooth floor
    (numpy, a numerical minimum on a fine grid)"""
    import numpy as np
    s = np.linspace(1e-9, 1.0, n)
    th = smooth_step(s / sigma, np)
    return float(np.min(1.0 - th * (1.0 - s)))


def limit_rows(lim, n_prim):
    """the 0/1 rows the production limiter overwrites: every primitive when limit_velocity, else (mass, energy)"""
    if lim.limit_velocity:
        return [1] * n_prim
    ids = {int(lim.ids_mass), int(lim.ids_energy)}
    return [1 if i in ids else 0 for i in range(n_prim)]


def make_limiter(lim, xp, sigma, census=None):
    """the replacement of lim.limit_interpolation_xi (the production signature and return: conservatives, primitives,
    counter).  counter = faces with theta < 1 (record only), or, in census mode (census = a threshold), faces with
    min(s_rho, s_p) < census"""
    sig = float(sigma)
    if not sig > 0:
        raise Refused("sigma must be > 0 (got %r)" % sigma)

    def limit_interpolation_xi(primitives, primitives_xi_j, j, cell_sizes, axis, apertures=None):
        lo = lim.first_order_stencil.reconstruct_xi(primitives, axis, j, dx=cell_sizes[axis])
        pb = lim.material_manager.get_background_pressure()
        im, ie = lim.ids_mass, lim.ids_energy
        th, smin = face_theta(primitives_xi_j[im], lo[im], primitives_xi_j[ie] + pb, lo[ie] + pb, sig, xp)
        w = blend(primitives_xi_j, lo, th, limit_rows(lim, primitives_xi_j.shape[0]), xp)
        cnt = xp.sum(smin < census) if census is not None else xp.sum(th < 1.0)
        cons = lim.equation_manager.get_conservatives_from_primitives(w)
        return cons, w, cnt
    limit_interpolation_xi.spos_sigma = sig
    limit_interpolation_xi.spos_census = census
    return limit_interpolation_xi


def limiter_of(case):
    """(the convective flux solver, its PositivityLimiterInterpolation instance) of the case's full residual RC"""
    cfs = case.cx.ops.RC.ss.convective_flux_solver
    ph = getattr(cfs, "positivity_handler", None)
    lim = getattr(ph, "positivity_limiter_interpolation", None)
    return cfs, lim


def check_target(cfs, lim):
    if lim is None:
        raise Refused("no PositivityLimiterInterpolation on the convective flux solver")
    if not getattr(cfs, "is_interpolation_limiter", False):
        raise Refused("the interpolation limiter is OFF in this setup (the treatment replaces it; nothing to smooth)")
    if lim.equation_type != "SINGLE-PHASE":
        raise Refused("equation type %s (only SINGLE-PHASE is implemented)" % lim.equation_type)
    if lim.equation_information.is_solid_levelset:
        raise Refused("solid level set present (the aperture mask is not implemented)")


def install(case, jax, xp, sigma=SIGMA, u_at=None, census=None):
    """install the smooth treatment on the case's solver instance (once per process; the validation's aux may re-set
    it with reset).  u_at given: f before / after at u_at (rel change, finite) recorded.  Returns the info dict."""
    cfs, lim = limiter_of(case)
    check_target(cfs, lim)
    if getattr(lim, "_spos_sigma", None) is not None:
        raise Refused("smooth positivity already installed (sigma %r)" % lim._spos_sigma)
    f_b = case.prob._f(u_at) if u_at is not None else None
    lim.limit_interpolation_xi = make_limiter(lim, xp, sigma, census)
    lim._spos_sigma = float(sigma)
    jax.clear_caches()
    ss = case.cx.ops.RC.ss
    info = dict(sigma=float(sigma), sigma_repr=repr(float(sigma)), floor_ratio=floor_ratio(sigma), rule=RULE,
                limit_velocity=bool(lim.limit_velocity), eps_production=[float(lim.eps.density), float(lim.eps.pressure)],
                flux_limiter_on=bool(getattr(ss, "is_flux_limiter", False)), census=census,
                limiter_class=type(lim).__name__)
    if u_at is not None:
        f_a = case.prob._f(u_at)
        nb = float(xp.linalg.norm(f_b))
        info.update(rel_change_of_f=float(xp.linalg.norm(f_a - f_b)) / nb if nb > 0 else None,
                    finite=bool(xp.all(xp.isfinite(f_a))))
        if not info["finite"]:
            raise Refused("f is non-finite with the smooth positivity treatment at the install state")
    return info


def reset(case, jax, xp, sigma=None, census=None):
    """VALIDATION ONLY (aux): re-install with another sigma (None: keep) and / or a census threshold (None: the
    theta < 1 count); jit caches cleared.  Never used by a run whose rows are compared (one sigma per process)."""
    _, lim = limiter_of(case)
    sig = getattr(lim, "_spos_sigma", None)
    if sig is None:
        raise Refused("reset before install")
    sig = float(sigma) if sigma is not None else sig
    lim.limit_interpolation_xi = make_limiter(lim, xp, sig, census)
    lim._spos_sigma = sig
    jax.clear_caches()


def installed_sigma(case):
    _, lim = limiter_of(case)
    return getattr(lim, "_spos_sigma", None)
