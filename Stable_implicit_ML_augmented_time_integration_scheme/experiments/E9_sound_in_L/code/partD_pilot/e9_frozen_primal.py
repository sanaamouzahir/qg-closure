"""E9 Part G item 3: the frozen-at-u_n PRIMAL flux for the GPU, as a wrapper (no solver file edited) -- PROTOTYPE,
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
        u = [buffer[s] for s in s1_]
        if holder.mode == "capture":
            val, om = rs.weno5z(*u)
            holder.out.append(jnp.stack(om))
            return val
        om = holder.W[holder.k]
        holder.k += 1
        p0, p1, p2 = rs.polynomials(*u)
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
