"""jx_poscount.py -- RECORD ONLY: the positivity limiters' activation counts of every right-hand side a lock-stack process
evaluates (order 22 Nov: the J1 setup carries the lock cases' positivity block; whether the limiters fire is measured,
not assumed).  Installed by jx_entry.py when JX_POSCOUNT_DIR is set, before any case is built.

How: ctx16.State16.residual (the builder every lock-stack context uses: make_ctx, ljc._ctx_at, cs_case's spin-up
operators) is wrapped so each residual it returns gets an instance f = E2Residual.f statement for statement, except that
the PositivityCounter that JAX-Fluids' compute_rhs already returns (and E2Residual.f discards) is sent to the host by
jax.debug.callback.  The values f returns are unchanged (the callback has no output); jit / jvp / vmap trace through it.
Counts per f evaluation (primal evaluations, incl. those inside jvp / Hessian products and probes):
  interpolation_limiter = faces whose smooth positivity blend is active (spos: theta < 1; production: the 0/1 limiter)
  flux_limiter          = cells where the NASA flux limiter acted
At exit: JX_POSCOUNT_DIR/<tag>__<pid>.json with the totals (calls, calls with an activation, sum, max per kind).
Tag = JX_POSCOUNT_TAG (the job's task id) or the script name."""
import atexit
import json
import os
import sys
import threading
import time

KINDS = ("interpolation_limiter", "flux_limiter", "thinc_limiter", "acdi_limiter", "volume_fraction_limiter")
CONVECTIVE_SETS = ("C", "E", "A")
BOX = dict(calls=0, residuals=0, by_kind={k: dict(calls_active=0, total=0, max=0) for k in KINDS}, err=None)
_LOCK = threading.Lock()


def record(vals):
    """host side: one f evaluation's counts {kind: int}"""
    with _LOCK:
        BOX["calls"] += 1
        for k, v in vals.items():
            import numpy as np
            a = np.asarray(v)                      # a scalar; an array when traced under vmap (one count per member)
            v, vmax = int(a.sum()), int(a.max()) if a.size else 0
            b = BOX["by_kind"][k]
            b["total"] += v
            b["max"] = max(b["max"], vmax)
            if v > 0:
                b["calls_active"] += 1


def summary(tag):
    return dict(tag=tag, pid=os.getpid(), argv=sys.argv, job=os.environ.get("SLURM_JOB_ID"),
                utc=time.strftime("%FT%TZ", time.gmtime()), f_calls=BOX["calls"], residuals_wrapped=BOX["residuals"],
                by_kind=BOX["by_kind"], mode=BOX.get("mode"), any_activation=any(b["total"] > 0 for b in BOX["by_kind"].values()),
                error=BOX["err"], rule=__doc__.split("\n\n")[0][:300])


MODES = ("all", "plain")


def counted_f(R, mode="all"):
    """E2Residual.f of R (e2_wrapper, 819edcd stage sequence) + the counter callback.
    mode 'all': the callback in every evaluation, incl. those traced inside jvp / nested jvp / vmap;
    mode 'plain' (the fallback when the callback does not survive the transforms, chosen by the GPU gate
    jx_rhsgate.py): a custom_jvp whose primal is the counted f and whose jvp rule is jax.jvp of the ORIGINAL production f
    (R.f as built), so the tangent paths never see the callback; only plain f evaluations are counted."""
    import jax
    import jax.numpy as jnp
    if mode not in MODES:
        raise ValueError("jx_poscount mode %r" % mode)
    orig = getattr(R, "f", None)

    def emit(**kw):
        record(kw)

    def f(u):
        nh = R.nh
        cons = jnp.pad(u, ((0, 0), (nh, nh), (nh, nh), (nh, nh)), mode="wrap")
        assert cons.shape == R.padded_shape, (cons.shape, R.padded_shape)
        prim = R.em.get_primitives_from_conservatives(cons)
        fe, fv = R.hm.fill_edge_halos_material, R.hm.fill_vertex_halos_material
        prim, cons = R.hm.perform_halo_update_material(prim, R.t, fe, fv, cons, ml_setup=R.ml_setup)
        T = None
        if R.is_T:
            T = R.mm.get_temperature(prim)
            T = R.hm.perform_outer_halo_update_temperature(T, R.t, fe, fv)
        rhs, pc, _dc = R.ss.compute_rhs(cons, prim, T, R.t, R.dt,
                                        forcing_buffers=R.forcing_buffers, ml_setup=R.ml_setup)
        vals = {k: getattr(pc, k, None) for k in KINDS}
        vals = {k: jnp.asarray(v, dtype=jnp.int64) for k, v in vals.items() if v is not None}
        if vals:
            jax.debug.callback(emit, **vals)
        out = rhs.euler_buffers.conservatives
        if out.shape == R.padded_shape:
            out = R.interior(out)
        return out
    if mode == "all":
        return f
    if not callable(orig):
        raise ValueError("mode plain needs the production f (R.f)")
    g = jax.custom_jvp(f)

    @g.defjvp
    def _jvp(primals, tangents):
        return jax.jvp(orig, primals, tangents)
    return g


def install(tag=None, outdir=None, mode=None):
    outdir = outdir or os.environ.get("JX_POSCOUNT_DIR")
    mode = mode or os.environ.get("JX_POSCOUNT_MODE") or "all"
    BOX["mode"] = mode
    tag = tag or os.environ.get("JX_POSCOUNT_TAG") or os.path.basename(sys.argv[0] if sys.argv else "x")
    if not outdir:
        return False
    s5code = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")
    if s5code not in sys.path:
        sys.path.insert(1, s5code)
    import ctx16
    if getattr(ctx16.State16.residual, "_jx_poscount", False):
        return True
    orig = ctx16.State16.residual

    def residual(self, term_set, stable_tangent):
        R = orig(self, term_set, stable_tangent)
        if term_set not in CONVECTIVE_SETS:                  # heat / viscous-only residuals call no limiter
            return R
        try:
            R.f = counted_f(R, mode)
            BOX["residuals"] += 1
        except Exception as ex:                                 # noqa: BLE001  record only: the production f stays
            BOX["err"] = "%s: %s" % (type(ex).__name__, ex)
        return R
    residual._jx_poscount = True
    ctx16.State16.residual = residual

    def write():
        try:
            os.makedirs(outdir, exist_ok=True)
            p = os.path.join(outdir, "%s__%d.json" % (str(tag).replace(":", "_").replace("/", "_"), os.getpid()))
            with open(p, "w") as fh:
                json.dump(summary(tag), fh, indent=1, default=str)
        except Exception:                                       # noqa: BLE001  record only
            pass
    atexit.register(write)
    return True
