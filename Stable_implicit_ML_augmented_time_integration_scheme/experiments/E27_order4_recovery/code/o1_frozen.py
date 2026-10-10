"""E27 lane O1 DIAGNOSTIC (coordinator 2026-10-10, third stop-rule-side candidate): positivity-interpolation-limiter
decisions FROZEN within one step's Newton iteration, so the residual G is smooth inside the iteration.

Flag: install() must be called explicitly (OFF by default; nothing in the gate imports this module otherwise).
Mechanism: the JAX-Fluids SINGLE-PHASE interpolation limiter (positivity/limiter_interpolation.py:
  mask_rho = rho_face < eps_rho ; mask_p = p_face + pb < eps_p ; limited faces -> first-order (WENO1) values)
is replaced on the live instance by a copy with three modes, chosen at TRACE time inside our own jitted functions:
  off     -> the original method (unchanged code path)
  capture -> the original decisions, returned as arrays (masks keyed (axis, j, k), k = 0 density, 1 pressure)
  apply   -> the masks passed in as arguments are used instead of the computed ones
f_cap(u) = (f(u), counts, masks) and f_app(u, masks) = (f with frozen decisions, counts) are traced from E17's pure
counted residual (make_counted), so no earlier trace of the production f is reused.
Step integration (wrap_ops_f): the first concrete f call of each step captures the masks; every later f call of the
step uses them; at the next step start the last frozen evaluation is re-evaluated with the TRUE f and the relative
difference is logged ('final unfrozen check').  Tracer inputs (f inside another jit) use the true f (counted).
Self-checks (selftest): with the limiter patched but mode off, f(u) is bitwise identical to the production f;
f_app(u, masks captured at u) is bitwise identical to f(u)."""
import jax
import jax.numpy as jnp

FZ = {"mode": "off", "masks": None, "captured": None}
STEP = {"masks": None, "last_u": None, "last_f": None, "n_frozen": 0, "n_capture": 0, "n_tracer": 0, "checks": []}


def install(RC, make_counted):
    lim = RC.ss.convective_flux_solver.positivity_handler.positivity_limiter_interpolation
    assert lim.equation_type == "SINGLE-PHASE", lim.equation_type
    assert not lim.equation_information.is_solid_levelset
    orig = lim.limit_interpolation_xi

    def method(primitives, primitives_xi_j, j, cell_sizes, axis, apertures=None):
        mode = FZ["mode"]
        if mode == "off":
            return orig(primitives, primitives_xi_j, j, cell_sizes, axis, apertures=apertures)
        prim1 = lim.first_order_stencil.reconstruct_xi(primitives, axis, j, dx=cell_sizes[axis])
        rho_j = primitives_xi_j[lim.ids_mass]
        m0 = jnp.where(rho_j < lim.eps.density, 1, 0)
        if mode == "apply":
            m0 = FZ["masks"][(axis, j, 0)].astype(m0.dtype)
        else:
            FZ["captured"][(axis, j, 0)] = m0
        counter = jnp.sum(m0)
        p1 = lim.apply_limiter(m0, primitives_xi_j, prim1)
        pb = lim.material_manager.get_background_pressure()
        p_j = p1[lim.ids_energy]
        m1 = jnp.where(p_j + pb < lim.eps.pressure, 1, 0)
        if mode == "apply":
            m1 = FZ["masks"][(axis, j, 1)].astype(m1.dtype)
        else:
            FZ["captured"][(axis, j, 1)] = m1
        counter = counter + jnp.sum(m1)
        p2 = lim.apply_limiter(m1, p1, prim1)
        return lim.equation_manager.get_conservatives_from_primitives(p2), p2, counter
    lim.limit_interpolation_xi = method
    fc = make_counted(RC)

    def _cap(u):
        FZ["mode"], FZ["captured"] = "capture", {}
        try:
            out, c = fc(u)
            masks = dict(FZ["captured"])
        finally:
            FZ["mode"] = "off"
        return out, c, masks

    def _app(u, masks):
        FZ["mode"], FZ["masks"] = "apply", masks
        try:
            out, c = fc(u)
        finally:
            FZ["mode"], FZ["masks"] = "off", None
        return out, c

    def _off(u):
        return fc(u)
    return {"cap": jax.jit(_cap), "app": jax.jit(_app), "off": jax.jit(_off), "lim": lim}


def selftest(fns, f_prod, u):
    a = f_prod(u)
    b, _ = fns["off"](u)
    out, c, m = fns["cap"](u)
    d, _ = fns["app"](u, m)
    import numpy as np
    A, B, O, D = (np.asarray(x) for x in (a, b, out, d))
    return {"off_vs_production_bitwise": bool(A.tobytes() == B.tobytes()),
            "capture_vs_production_bitwise": bool(A.tobytes() == O.tobytes()),
            "apply_own_masks_vs_production_bitwise": bool(A.tobytes() == D.tobytes()),
            "limited_faces_at_u": float(c[0]), "n_mask_arrays": len(m)}


def wrap_ops_f(ops, fns, log=None):
    f_true = ops._f

    def f_step(u):
        if isinstance(u, jax.core.Tracer):
            STEP["n_tracer"] += 1
            return f_true(u)
        if STEP["masks"] is None:
            out, c, m = fns["cap"](u)
            STEP["masks"] = m
            STEP["n_capture"] += 1
            return out
        out, c = fns["app"](u, STEP["masks"])
        STEP["n_frozen"] += 1
        STEP["last_u"], STEP["last_f"] = u, out
        return out
    ops._f = f_step
    return f_true


def new_step(f_true):
    """Call at every step start: final unfrozen check of the previous step's last frozen evaluation, then reset."""
    if STEP["last_u"] is not None:
        ft = f_true(STEP["last_u"])
        num = float(jnp.sqrt(jnp.sum((ft - STEP["last_f"]) ** 2)))
        den = float(jnp.sqrt(jnp.sum(ft ** 2)))
        STEP["checks"].append(num / den if den > 0 else None)
    STEP["masks"], STEP["last_u"], STEP["last_f"] = None, None, None
