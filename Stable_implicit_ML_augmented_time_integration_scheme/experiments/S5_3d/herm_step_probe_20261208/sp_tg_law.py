"""sp_tg_law.py -- the conduction law of a Taylor-Green probe run (2-D tg2 slab and 3-D 64^3), entered through the
EXISTING transport hooks, in memory, in THIS process only (ADDITIVE: nothing on disk changes).

Laws  K(T, rho)  (python lambda strings, jnp):
  t3     K = c T**3        the training law (written exactly as the case JSON's 'lambda T: c * T**3')
  const  K = c + 0.0*T     constant (pa_spec.k_law_str's form: array-shaped)
  rho    K = c*rho         kappa0 rho (pa_spec.k_law_str's 'P' form)
  orig   nothing installed: the case JSON's own CUSTOM law, the census path unchanged

What is swapped (the paper-anchored lane's pa_ctx pieces, imported, never edited):
  transport  JAX-Fluids SourceTermSolver.compute_heat_flux_xi: the material's thermal_conductivity_fun is K(T_f, rho_f)
             for the call (rho_f = the call's own CENTRAL4 face density, pa_ctx's rule).  The viscosity is NOT touched
             (mu = 1e-6 constant, the case JSON's CUSTOM value): pa_ctx.install_transport also swaps mu, so its heat
             half is re-implemented here line for line, the viscous half left out.
  scalar     e6_core.ScalarAny -> pa_ctx's PAScalar (kf = K(face T, face rho), anisotropic dx, the EnergyRow density hook)
             = the frozen-coefficient heat operator of the preconditioner / Picard row.  pa_ctx._kfun and pa_ctx.P are
             re-pointed (in memory) to this law, then pa_ctx.install_scalar / install_fields are called unchanged.
  fields     ml3d Fields.kappa = K / (rho c_v) (records only; pa_ctx.install_fields).
WHEN: before any operator exists and after nnj's 'no jax yet' assert --
  2-D  lk_patch.install_all (= tg2_patch.install_all after tg2_chain.apply), which lk_ctx.make_ctx calls first, is
       wrapped: law first, then lk_patch.install_mg (x-y multigrid) and the tg2 record, as tg2_patch.install_all does;
       tg2_patch.install_scalar (TScalar) is NOT installed (PAScalar takes its place).
  3-D  ctx16.make_ctx (ljc._make_ctx's builder) is wrapped: law first, then the original.
  both ljc.H_TOL (the rebuilt-h_RK3 check against the setup record, 1e-12) is relaxed to inf for a law run: the new law
       changes lambda_max(J) at the start state, so the measured h differs; the RECORD's h_RK3 is still pinned bit for
       bit (ljc._ctx_at), so the window, dt = W h / N and the span are the census case's.  The measured h is recorded.
Nothing here imports jax at import time (pure python): the child imports it, wires the hooks, then the solver runs."""
import os
import sys

LAWS = ("orig", "t3", "const", "rho")
STATE = {"law": None, "coef": None, "installed": [], "h_tol_relaxed": False}


def k_law_str(law, coef):
    c = float(coef)
    if law == "t3":
        return "lambda T, rho: %r * T**3" % c
    if law == "const":
        return "lambda T, rho: %r + 0.0*T" % c
    if law == "rho":
        return "lambda T, rho: %r*rho" % c
    raise ValueError("sp_tg_law: law %r (one of %s; 'orig' installs nothing)" % (law, LAWS[1:]))


def k_fun(law, coef, xp):
    return eval(k_law_str(law, coef), {"jnp": xp, "np": xp})


def law_words(law, coef):
    if law == "orig":
        return "the case JSON's own law (census path, nothing installed)"
    return "K = %s (sp_tg_law: heat flux + PAScalar + Fields), mu unchanged" % k_law_str(law, coef).split(": ", 1)[1]


def _pa():
    here = os.path.dirname(os.path.abspath(__file__))
    pa_dir = os.path.join(os.path.dirname(here), "paper_anchored_herm_20261206")
    if pa_dir not in sys.path:
        sys.path.insert(1, pa_dir)
    import pa_ctx
    return pa_ctx


def install_heat_flux(law, coef):
    from jaxfluids.solvers.source_term_solver import SourceTermSolver as STS
    import jax.numpy as jnp
    if getattr(STS.compute_heat_flux_xi, "_sp_tg", None) is not None:
        if STS.compute_heat_flux_xi._sp_tg != (law, float(coef)):
            raise RuntimeError("sp_tg_law: heat flux already installed with %s" % (STS.compute_heat_flux_xi._sp_tg,))
        return
    h0 = STS.compute_heat_flux_xi
    K = k_fun(law, coef, jnp)

    def compute_heat_flux_xi(self, temperature, primitives, axis, ml_setup=None):
        mat = self.material_manager.material
        rf = self.reconstruct_stencil_ui.reconstruct_xi(primitives[self.ids_mass], axis)
        old = mat.thermal_conductivity_fun
        mat.thermal_conductivity_fun = lambda T, _r=rf: K(T, _r)
        try:
            return h0(self, temperature, primitives, axis, ml_setup)
        finally:
            mat.thermal_conductivity_fun = old
    compute_heat_flux_xi._sp_tg = (law, float(coef))
    STS.compute_heat_flux_xi = compute_heat_flux_xi
    STATE["installed"].append("heat_flux")


def install_scalar_fields(law, coef):
    import types
    PA = _pa()
    import jax.numpy as jnp
    PA._kfun = lambda _cid, _coef: k_fun(law, coef, jnp)
    PA.P = types.SimpleNamespace(k_law_str=lambda _cid, _coef: k_law_str(law, coef))
    PA.install_scalar("sp_tg_%s" % law, float(coef))
    PA.install_fields("sp_tg_%s" % law, float(coef))
    STATE["installed"] += ["scalar:PAScalar", "fields"]


def relax_h_tol():
    L = sys.modules.get("ljc")
    if L is not None and not STATE["h_tol_relaxed"]:
        STATE["h_tol_before"] = getattr(L, "H_TOL", None)
        L.H_TOL = float("inf")
        STATE["h_tol_relaxed"] = True


def install_now(law, coef):
    if STATE["law"] is not None:
        return
    import ctx16
    ctx16._paths()
    install_heat_flux(law, coef)
    install_scalar_fields(law, coef)
    if STATE.get("relax_h", True):
        relax_h_tol()
    STATE.update(law=law, coef=float(coef), k=k_law_str(law, coef))


def wire(law, coef, dim, relax_h=True):
    """register the lazy install (no jax imported here).  relax_h False: ljc.H_TOL is kept (a case DEVELOPED under
    this law: its setup record's h_RK3 was measured under the same law, so the 1e-12 rebuild check holds)"""
    STATE["relax_h"] = bool(relax_h)
    if law == "orig":
        return STATE
    if law not in LAWS:
        raise ValueError(law)
    STATE["wired"] = dict(law=law, coef=float(coef), dim=int(dim))
    if int(dim) == 2:
        import lk_patch as LP

        def install_all(nu, chi, mg=True):
            install_now(law, coef)
            if mg:
                LP.install_mg()
            LP.STATE["scalar"] = dict(chi=float(chi), kappa0=float(chi), tg2=True, sp_tg=True,
                                      rule="sp_tg_law: PAScalar, K = %s" % k_law_str(law, coef))
            LP.STATE["transport"] = dict(nu=nu, mu=1e-6, chi=float(chi), tg2=True, native=False, sp_tg=True,
                                         law="mu = 1e-6 constant, K = %s (sp_tg_law heat flux)" % k_law_str(law, coef))
            LP.STATE["tg2"] = dict(kappa0=float(chi), law=LP.STATE["transport"]["law"], nu_arg_ignored=nu)
            return LP.summary()
        LP.install_all = install_all
    else:
        import ctx16
        mk0 = ctx16.make_ctx

        def make_ctx(*a, **k):
            install_now(law, coef)
            return mk0(*a, **k)
        ctx16.make_ctx = make_ctx
    return STATE
