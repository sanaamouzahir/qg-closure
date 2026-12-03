"""rc_patch.py -- in-process installers for the radiative-conduction slab, beside lk_patch (unchanged on disk; its STATE
is shared so lk_chain.record_identity / lk_patch.summary read this law).  Installed ONCE per process, before any operator
exists, identically for every method (RK3 / RK4 / ARK3 / ARK4 / HERM share one RHS and one heat operator).

install_transport(nu, lam)  JAX-Fluids SourceTermSolver.compute_viscous_flux_xi: mu = nu rho_f exactly as lk_patch;
                compute_heat_flux_xi: the material's conductivity function swapped, for the call, by
                K(T_f) = lam T_f^3 / rho_f, rho_f = the CENTRAL4 face density (reconstruct_stencil_ui) of the SAME call,
                T_f = JAX-Fluids' own CENTRAL4 face temperature (clamped to eps where <= 0).
install_scalar(lam)         e6_core.ScalarAny -> RScalar: the Picard row / MG preconditioner operator with
                kf = lam T_f^3 / rho_f (same face stencils, same clamp, 4th-order face gradient, FV difference, periodic,
                dx per axis).  Its T-only entry points read the density of the EnergyRow being built (lk_patch's rule;
                they raise outside it).  The solves' exact row is the JVP of the residual above (L3D exact_5field).
install_fields(lam)         ml3d.fields3d.Fields.kappa = K / (rho c_v) = lam T^3 / (rho^2 c_v) (records only).
install_all(nu, lam, mg)    all of the above + lk_patch.install_mg; signature = lk_patch.install_all's."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LKD = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
for _d in (LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import lk_patch as LP  # noqa: E402
import rc_phys as RP  # noqa: E402

STATE = LP.STATE


def face(xp, a, ax):
    return (-xp.roll(a, 1, ax) + 9.0 * a + 9.0 * xp.roll(a, -1, ax) - xp.roll(a, -2, ax)) / 16.0


def install_transport(nu, lam):
    from jaxfluids.solvers.source_term_solver import SourceTermSolver as STS
    if STATE.get("transport"):
        tr = STATE["transport"]
        if tr.get("nu") != float(nu) or tr.get("lam") != float(lam) or tr.get("radiative") is not True:
            raise RuntimeError("rc_patch: transport already installed with %s" % {k: v for k, v in tr.items()
                                                                                  if k != "orig"})
        return tr
    v0, h0 = STS.compute_viscous_flux_xi, STS.compute_heat_flux_xi
    NU, LAM = float(nu), float(lam)

    def _rho_f(self, primitives, axis):
        return self.reconstruct_stencil_ui.reconstruct_xi(primitives[self.ids_mass], axis)

    def compute_viscous_flux_xi(self, primitives, temperature, axis, ml_setup=None):
        mat = self.material_manager.material
        rf = _rho_f(self, primitives, axis)
        old = mat.dynamic_viscosity_fun
        mat.dynamic_viscosity_fun = lambda T, _r=rf: NU * _r
        try:
            return v0(self, primitives, temperature, axis, ml_setup)
        finally:
            mat.dynamic_viscosity_fun = old

    def compute_heat_flux_xi(self, temperature, primitives, axis, ml_setup=None):
        mat = self.material_manager.material
        rf = _rho_f(self, primitives, axis)
        old = mat.thermal_conductivity_fun
        mat.thermal_conductivity_fun = lambda T, _r=rf: LAM * T ** 3 / _r
        try:
            return h0(self, temperature, primitives, axis, ml_setup)
        finally:
            mat.thermal_conductivity_fun = old

    STS.compute_viscous_flux_xi = compute_viscous_flux_xi
    STS.compute_heat_flux_xi = compute_heat_flux_xi
    STATE["transport"] = dict(nu=NU, chi=LAM, lam=LAM, radiative=True,
                              law="mu = nu rho_f, K = lambda T_f^3 / rho_f (rho_f = reconstruct_stencil_ui of rho, T_f "
                                  "JAX-Fluids' face temperature; radiative conduction, constant opacity)",
                              orig=(v0, h0))
    return STATE["transport"]


def make_rscalar(C, lam):
    import jax
    import jax.numpy as jnp
    LAM = float(lam)

    class RScalar(object):
        """e6_core.ScalarAny's operator with kf = lam T_f^3 / rho_f on the anisotropic slab"""

        lk = True
        radiative = True

        def __init__(self, S):
            mp = S.case["material_properties"]
            eos = mp["equation_of_state"]
            assert eos["model"] == "IdealGas", eos
            tc = mp["transport"]["thermal_conductivity"]
            assert tc["model"] == "CUSTOM" and tc["value"] == RP.PLACEHOLDER % LAM, tc
            self.g = float(eos["specific_heat_ratio"])
            self.R = float(eos["specific_gas_constant"])
            self.cv = self.R / (self.g - 1.0)
            self.cp = self.g * self.cv
            self.chi = self.lam = LAM
            self.kappa_src = "radiative: K = %r T_f^3 / rho_f (rc_patch)" % LAM
            bc = S.case["boundary_conditions"]
            assert all(v.get("type") == "PERIODIC" for v in bc.values()), bc
            dom = S.case["domain"]
            self.dx, self.shape = [], []
            for ax in ("x", "y", "z"):
                lo, hi = dom[ax]["range"]
                n = int(dom[ax]["cells"])
                self.shape.append(n)
                self.dx.append((float(hi) - float(lo)) / n)
            try:
                from jaxfluids.config import precision
                self.clamp = float(precision.get_eps())
            except Exception:
                self.clamp = C.EPS
            dx, g, R, clamp = self.dx, self.g, self.R, self.clamp
            self._rho = None

            def temperature(U):
                rho = U[0]
                ke = 0.5 * (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) / rho
                return (g - 1.0) * (U[4] - ke) / (rho * R)

            def grad4(T, a):
                return (jnp.roll(T, 1, a) - 27.0 * T + 27.0 * jnp.roll(T, -1, a) - jnp.roll(T, -2, a)) / (24.0 * dx[a])

            def kf_of(T, rho):
                out = []
                for a in range(3):
                    tf = face(jnp, T, a)
                    tf = jnp.where(tf <= 0.0, clamp, tf)
                    out.append(LAM * tf ** 3 / face(jnp, rho, a))
                return tuple(out)

            def Lk(kf, v):
                acc = jnp.zeros_like(v)
                for a in range(3):
                    fl = kf[a] * grad4(v, a)
                    acc = acc + (fl - jnp.roll(fl, 1, a)) / dx[a]
                return acc

            def diagK(kf):
                acc = jnp.zeros_like(kf[0])
                for a in range(3):
                    acc = acc + (kf[a] + jnp.roll(kf[a], 1, a)) / (dx[a] ** 2)
                return -(27.0 / 24.0) * acc

            def Hrho(T, rho):
                return Lk(kf_of(T, rho), T)

            self.temperature_pure = temperature
            self.temperature = jax.jit(temperature)
            self.kf_of_pure = kf_of
            self.kf_of = jax.jit(kf_of)
            self.Lk_pure = Lk
            self.Lk = jax.jit(Lk)
            self.Hrho_pure = Hrho
            self.Hrho = jax.jit(Hrho)
            self.diagK = jax.jit(diagK)

        def _need_rho(self, what):
            if self._rho is None:
                raise RuntimeError("rc: %s(T) called outside an EnergyRow build (K = lam T^3 / rho needs rho)" % what)
            return self._rho

        def kappa_faces(self, T):
            return self.kf_of(T, self._need_rho("kappa_faces"))

        def kappa_faces_pure(self, T):
            return self.kf_of_pure(T, self._need_rho("kappa_faces_pure"))

        def H(self, T):
            return self.Hrho(T, self._need_rho("H"))

        def H_pure(self, T):
            return self.Hrho_pure(T, self._need_rho("H_pure"))

        def flux_scale(self, T):
            raise RuntimeError("rc: flux_scale is not used by the HERM / ARK solves")

        def kappa(self, T):
            raise RuntimeError("rc: kappa(T) needs rho (use Fields.kappa)")

    return RScalar


def install_scalar(lam):
    import e6_core as C
    if STATE.get("scalar"):
        s = STATE["scalar"]
        if s.get("lam") != float(lam):
            raise RuntimeError("rc_patch: scalar already installed with %s" % {k: v for k, v in s.items() if k != "orig"})
        return s
    orig_cls, orig_init = C.ScalarAny, C.EnergyRow.__init__
    C.ScalarAny = make_rscalar(C, lam)

    def er_init(self, ops, un, family):
        sc = ops.sc
        rad = getattr(sc, "radiative", False)
        if rad:
            sc._rho = un[0]
        try:
            orig_init(self, ops, un, family)
        finally:
            if rad:
                sc._rho = None
    C.EnergyRow.__init__ = er_init
    STATE["scalar"] = dict(chi=float(lam), lam=float(lam), module=C.__file__, orig=(orig_cls, orig_init),
                           rule="e6_core.ScalarAny -> RScalar (anisotropic dx, kf = lambda T_f^3 / rho_f); EnergyRow "
                                "builds carry their density to the T-only entry points")
    return STATE["scalar"]


def install_fields(lam):
    from ml3d import fields3d as F3
    if STATE.get("fields"):
        return STATE["fields"]
    fc = F3.Fields.from_context.__func__
    LAM = float(lam)

    def from_context(cls, cx, w=None):
        sc = cx.ops.sc
        if not getattr(sc, "radiative", False):
            return fc(cls, cx, w)
        f = cls(sc.g, sc.R, (lambda T: None), sc.dx, w=w, clamp=getattr(sc, "clamp", 1e-30), source=sc.kappa_src)
        g, Rg, cv = float(sc.g), float(sc.R), float(sc.cv)

        def kappa(u):
            rho = u[0]
            T = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho) / (rho * Rg)
            return LAM * T ** 3 / (rho * rho * cv)
        f.kappa = kappa
        return f
    F3.Fields.from_context = classmethod(from_context)
    STATE["fields"] = dict(chi=LAM, lam=LAM, rule="Fields.kappa = lambda T^3 / (rho^2 c_v) (records / nets only)")
    return STATE["fields"]


def install_all(nu, chi, mg=True):
    """lk_patch.install_all's signature (chi = lambda); lk_ctx.make_ctx calls it"""
    install_transport(nu, chi)
    install_scalar(chi)
    try:
        install_fields(chi)
    except ImportError as ex:
        STATE["fields"] = dict(error=str(ex))
    if mg:
        LP.install_mg()
    STATE["radiative"] = dict(lam=float(chi), law=RP.LAW)
    return LP.summary()
