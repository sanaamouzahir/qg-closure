"""E9 Part G item 3 (v2, Part H fix): the frozen-at-u_n PRIMAL flux for the GPU, as a wrapper (no solver file edited) -- PROTOTYPE,
NOT SUBMITTED.  Same mechanism as the lever-3a tangent patch (E10 patch_frozen): the bound method reconstruct_xi of
ONE WENO5Z instance (belonging to a SEPARATE residual object) is replaced in memory.  Two modes, chosen per trace:
  capture : primal unchanged (WENO5Z.weno5z), and the weights (omega_0, omega_1, omega_2) of every call are appended,
            in call order, to holder.out -> jitted  capture(u) = (f(u), W)  returns them as outputs;
  use     : weights read from holder.W[k] (k = call counter) -> jitted  fwn(u, W) = f with the weights W held fixed.
W is an explicit ARGUMENT of the jitted function, so changing u_n (hence W) every step does not recompile.  The call
order of reconstruct_xi inside one residual evaluation is deterministic, so capture order == use order (asserted by
count).  The tangent of fwn w.r.t. u is automatically the frozen-weight tangent sum_k omega_k dp_k (= lever 3a).
Functions:
  patch_stencil(rs) -> holder        (works on any WENO5Z-like object with s_, weno5z, polynomials)
  make_frozen_primal(cx) -> dict(capture=..., fwn=..., jvp=...)   for a production Ctx (JAX-Fluids residual)
The same holder logic is used by the laptop toy (e9_toy_g.py) on its own WENO5-Z."""
import jax
import jax.numpy as jnp


class Holder:
    def __init__(self):
        self.mode, self.out, self.W, self.k = "off", [], None, 0


def patch_stencil(rs):
    holder = Holder()
    orig = rs.reconstruct_xi

    def new(buffer, axis, j, dx=None, **kwargs):
        if holder.mode == "off":
            return orig(buffer, axis, j, dx=dx, **kwargs)
        s1_ = rs.s_[j][axis]
        u0, u1, u2, u3, u4 = [buffer[s] for s in s1_]
        cr = rs._cr                                   # candidate polynomials (same attributes lever 3a uses)
        p0 = cr[0][0] * u0 + cr[0][1] * u1 + cr[0][2] * u2
        p1 = cr[1][0] * u1 + cr[1][1] * u2 + cr[1][2] * u3
        p2 = cr[2][0] * u2 + cr[2][1] * u3 + cr[2][2] * u4
        if holder.mode == "capture":
            # WENO5-Z weights computed here from s_, _dr, eps (the formulas of E10 patch_frozen), NOT via a
            # version-specific method: the lane's JAX-Fluids WENO5Z has no 'weno5z' method (Part H job 25112506)
            b0 = 13.0 / 12.0 * jnp.square(u0 - 2 * u1 + u2) + 0.25 * jnp.square(u0 - 4 * u1 + 3 * u2)
            b1 = 13.0 / 12.0 * jnp.square(u1 - 2 * u2 + u3) + 0.25 * jnp.square(u1 - u3)
            b2 = 13.0 / 12.0 * jnp.square(u2 - 2 * u3 + u4) + 0.25 * jnp.square(3 * u2 - 4 * u3 + u4)
            tau = jnp.abs(b0 - b2)
            a0 = rs._dr[0] * (1.0 + tau / (b0 + rs.eps))
            a1 = rs._dr[1] * (1.0 + tau / (b1 + rs.eps))
            a2 = rs._dr[2] * (1.0 + tau / (b2 + rs.eps))
            sa = a0 + a1 + a2
            om = (a0 / sa, a1 / sa, a2 / sa)
            holder.out.append(jnp.stack(om))
            # primal value = the ORIGINAL method's output (bit-identical production f in capture mode)
            return orig(buffer, axis, j, dx=dx, **kwargs)
        om = holder.W[holder.k]
        holder.k += 1
        return om[0] * p0 + om[1] * p1 + om[2] * p2
    new._e9_frozen_primal = True
    rs.reconstruct_xi = new
    holder.orig = orig
    return holder


def make_from_residual_fn(fres, holder):
    """fres(u) = a residual whose WENO5Z stencil was patched with this holder."""
    def cap(u):
        holder.mode, holder.out = "capture", []
        y = fres(u)
        W = tuple(holder.out)
        holder.mode = "off"
        return y, W

    def fwn_raw(u, W):
        holder.mode, holder.W, holder.k = "use", W, 0
        y = fres(u)
        n = holder.k
        holder.mode = "off"
        assert n == len(W), ("reconstruct_xi call count differs between capture and use", n, len(W))
        return y

    capture = jax.jit(cap)
    fwn = jax.jit(fwn_raw)
    jvp = jax.jit(lambda u, v, W: jax.jvp(lambda x: fwn_raw(x, W), (u,), (v,))[1])
    return {"capture": capture, "fwn": fwn, "jvp": jvp}


def make_frozen_primal(cx):
    """Production Ctx: a SEPARATE residual instance (same case / state / limiters) with its WENO5Z patched."""
    Rf = cx.S.residual("C", False)
    rs = Rf.ss.convective_flux_solver.reconstruction_stencil
    assert type(rs).__name__ == "WENO5Z", type(rs).__name__
    holder = patch_stencil(rs)
    d = make_from_residual_fn(Rf.f, holder)
    u = cx.S.u
    y, W = d["capture"](u)
    y0 = cx.ops._f(u)
    d["self_check"] = {"capture_equals_production_f_rel": float(jnp.linalg.norm(y - y0) / jnp.linalg.norm(y0)),
                       "fwn_at_capture_point_rel": float(jnp.linalg.norm(d["fwn"](u, W) - y0) / jnp.linalg.norm(y0)),
                       "n_weight_arrays": len(W)}
    return d
