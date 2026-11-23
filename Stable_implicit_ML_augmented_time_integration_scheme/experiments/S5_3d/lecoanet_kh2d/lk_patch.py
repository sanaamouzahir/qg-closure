"""lk_patch.py -- in-process installers for the Lecoanet slab (rulings 1-2, 23 Nov).  Additive: no file on disk changes;
every swap is a module attribute of an already-imported module, recorded in STATE, applied once per process, before any
operator is built, IDENTICALLY for every method (RK3, RK4, ARK3, ARK4, HERM share one RHS and one heat operator).

install_transport(nu, chi)   JAX-Fluids SourceTermSolver.compute_viscous_flux_xi / compute_heat_flux_xi: the CUSTOM
                             material functions are swapped, for the duration of each call, by mu = nu rho_f and
                             K = chi rho_f, rho_f = the SAME cell-face reconstruction (reconstruct_stencil_ui, CENTRAL4)
                             of the density that the call uses for the temperature.  The paper's law (Eq. 1-2, 9) exactly.
                             Every residual (term sets C, E, G, ...) and its exact tangents inherit it (one class).
install_scalar(chi)          e6_core.ScalarAny -> LKScalar: the frozen-coefficient heat operator the PRECONDITIONER and
                             the Picard energy row use, (i) on an anisotropic grid (dx per axis; the cubic `n == S.grid`
                             assert dropped) and (ii) with kf = chi rho_f (CENTRAL4 face density, as JAX-Fluids).  The
                             T-only entry points of ScalarAny (kappa_faces(T), H, flux_scale) cannot know rho: they read
                             the density of the EnergyRow being built (EnergyRow.__init__ wrapped) and raise outside it,
                             so any hidden use fails loudly.  The exact operator of the solves is NOT this one: it is the
                             JVP of the patched JAX-Fluids heat residual (L3D: exact_5field), checked by test_lk_transport.
install_fields(chi)          ml3d.fields3d.Fields.kappa (records / nets only; HERM plain never reads it numerically):
                             kappa = K / (rho c_v) = chi / c_v exactly.
install_mg()                 lk_mg.install (x-y multigrid, ruling 1).
grid_of(label) / hf_fraction(u, np)   the anisotropic replacements of cost3d.grid_of and cs_case.hf_fraction (new
                             entries; the originals are untouched and still serve every cubic case).
install_all(nu, chi)         all of the above; STATE records what was swapped (provenance)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = {}


# ------------------------------------------------------------------------------------------------ JAX-Fluids transport
def install_transport(nu, chi):
    from jaxfluids.solvers.source_term_solver import SourceTermSolver as STS
    if STATE.get("transport"):
        if STATE["transport"]["nu"] != float(nu) or STATE["transport"]["chi"] != float(chi):
            raise RuntimeError("lk_patch: transport already installed with %s" % STATE["transport"])
        return STATE["transport"]
    v0, h0 = STS.compute_viscous_flux_xi, STS.compute_heat_flux_xi
    NU, CHI = float(nu), float(chi)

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
        mat.thermal_conductivity_fun = lambda T, _r=rf: CHI * _r
        try:
            return h0(self, temperature, primitives, axis, ml_setup)
        finally:
            mat.thermal_conductivity_fun = old

    STS.compute_viscous_flux_xi = compute_viscous_flux_xi
    STS.compute_heat_flux_xi = compute_heat_flux_xi
    STATE["transport"] = dict(nu=NU, chi=CHI, law="mu = nu rho_f, K = chi rho_f (rho_f = reconstruct_stencil_ui of rho)",
                              orig=(v0, h0))
    return STATE["transport"]


# ------------------------------------------------------------------------------------------------ e6_core scalar term
def make_lkscalar(C, chi):
    """the LKScalar class against the imported e6_core module C (its jax / EPS)"""
    import jax
    import jax.numpy as jnp
    CHI = float(chi)

    class LKScalar(object):
        """e6_core.ScalarAny for the slab with K = chi rho: same face stencils (CENTRAL4 face value with the same clamp,
        4th-order face gradient, FV flux difference, periodic), dx per axis"""

        lk = True

        def __init__(self, S):
            mp = S.case["material_properties"]
            eos = mp["equation_of_state"]
            assert eos["model"] == "IdealGas", eos
            self.g = float(eos["specific_heat_ratio"])
            self.R = float(eos["specific_gas_constant"])
            self.cv = self.R / (self.g - 1.0)
            self.cp = self.g * self.cv
            self.chi = CHI
            self.kappa_src = "lk: K = %r rho_f (chi rho, Lecoanet Eq. 1)" % CHI
            bc = S.case["boundary_conditions"]
            assert all(v.get("type") == "PERIODIC" for v in bc.values()), bc
            dom = S.case["domain"]
            self.dx = []
            self.shape = []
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
            dx, g, R = self.dx, self.g, self.R
            self._rho = None

            def temperature(U):
                rho = U[0]
                ke = 0.5 * (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) / rho
                return (g - 1.0) * (U[4] - ke) / (rho * R)

            def face(a_, ax):
                return (-jnp.roll(a_, 1, ax) + 9.0 * a_ + 9.0 * jnp.roll(a_, -1, ax) - jnp.roll(a_, -2, ax)) / 16.0

            def grad4(T, ax):
                return (jnp.roll(T, 1, ax) - 27.0 * T + 27.0 * jnp.roll(T, -1, ax) - jnp.roll(T, -2, ax)) / (24.0 * dx[ax])

            def kf_rho(rho):
                return tuple(CHI * face(rho, ax) for ax in range(3))

            def Lk(kf, v):
                acc = jnp.zeros_like(v)
                for ax in range(3):
                    fl = kf[ax] * grad4(v, ax)
                    acc = acc + (fl - jnp.roll(fl, 1, ax)) / dx[ax]
                return acc

            def diagK(kf):
                acc = jnp.zeros_like(kf[0])
                for ax in range(3):
                    acc = acc + (kf[ax] + jnp.roll(kf[ax], 1, ax)) / (dx[ax] ** 2)
                return -(27.0 / 24.0) * acc

            def Hrho(T, rho):
                return Lk(kf_rho(rho), T)

            self.temperature_pure = temperature
            self.temperature = jax.jit(temperature)
            self.kf_rho = jax.jit(kf_rho)
            self.kf_rho_pure = kf_rho
            self.Lk_pure = Lk
            self.Lk = jax.jit(Lk)
            self.Hrho = jax.jit(Hrho)
            self.diagK = jax.jit(diagK)

        # T-only entry points of ScalarAny: valid only inside an EnergyRow build (its density), else loud
        def _need_rho(self, what):
            if self._rho is None:
                raise RuntimeError("lk: %s(T) called outside an EnergyRow build (K = chi rho needs the density)" % what)
            return self._rho

        def kappa_faces(self, T):
            return self.kf_rho(self._need_rho("kappa_faces"))

        def kappa_faces_pure(self, T):
            return self.kf_rho_pure(self._need_rho("kappa_faces_pure"))

        def H(self, T):
            return self.Hrho(T, self._need_rho("H"))

        def H_pure(self, T):
            return self.Lk_pure(self.kf_rho_pure(self._need_rho("H_pure")), T)

        def flux_scale(self, T):
            raise RuntimeError("lk: flux_scale is not defined for K = chi rho (not used by the HERM / ARK solves)")

        def kappa(self, T):
            raise RuntimeError("lk: kappa(T) is not defined for K = chi rho (use Fields.kappa: chi / c_v)")

    return LKScalar


def install_scalar(chi):
    import e6_core as C
    if STATE.get("scalar"):
        return STATE["scalar"]
    orig_cls, orig_init = C.ScalarAny, C.EnergyRow.__init__
    C.ScalarAny = make_lkscalar(C, chi)

    def er_init(self, ops, un, family):
        sc = ops.sc
        lk = getattr(sc, "lk", False)
        if lk:
            sc._rho = un[0]
        try:
            orig_init(self, ops, un, family)
        finally:
            if lk:
                sc._rho = None
        if lk and getattr(self, "kf", None) is not None:
            assert len(self.kf) == 3 and tuple(self.kf[0].shape) == tuple(un[0].shape)
    C.EnergyRow.__init__ = er_init
    STATE["scalar"] = dict(chi=float(chi), module=C.__file__, orig=(orig_cls, orig_init),
                           rule="e6_core.ScalarAny -> LKScalar (anisotropic dx, kf = chi rho_f); EnergyRow builds "
                                "carry their density to the T-only entry points")
    return STATE["scalar"]


def install_fields(chi):
    from ml3d import fields3d as F3
    if STATE.get("fields"):
        return STATE["fields"]
    fc = F3.Fields.from_context.__func__

    def from_context(cls, cx, w=None):
        sc = cx.ops.sc
        if not getattr(sc, "lk", False):
            return fc(cls, cx, w)
        f = cls(sc.g, sc.R, (lambda T: None), sc.dx, w=w, clamp=getattr(sc, "clamp", 1e-30), source=sc.kappa_src)
        cv = float(sc.cv)

        def kappa(u, _c=float(sc.chi) / cv):
            return 0.0 * u[0] + _c
        f.kappa = kappa
        return f
    F3.Fields.from_context = classmethod(from_context)
    STATE["fields"] = dict(chi=float(chi), rule="Fields.kappa = K / (rho c_v) = chi / c_v (records / nets only)")
    return STATE["fields"]


def install_mg():
    sys.path.insert(0, HERE) if HERE not in sys.path else None
    import lk_mg
    st = lk_mg.install()
    STATE["mg"] = dict(mode=st["mode"], x3_sha=st["x3_sha"], x3_sha_ok=st["x3_sha_ok"])
    return STATE["mg"]


def install_all(nu, chi, mg=True):
    install_transport(nu, chi)
    install_scalar(chi)
    try:
        install_fields(chi)
    except ImportError as ex:                    # ml3d absent in a bare test: recorded, the solves do not need it
        STATE["fields"] = dict(error=str(ex))
    if mg:
        install_mg()
    return summary()


def summary():
    return {k: {kk: vv for kk, vv in v.items() if kk != "orig"} for k, v in STATE.items()}


# ------------------------------------------------------------------------------------------------ anisotropic helpers
def grid_of(label):
    """cost3d.grid_of for the slab labels LKH_<N>_c<chi> -> N (the x cells; the grid is N x 2N x 5); any other label ->
    cost3d.grid_of unchanged"""
    s = str(label)
    if s.startswith("LKH_"):
        return int(s.split("_")[1])
    from integrators.tools import cost3d
    return cost3d.grid_of(label)


def cells_of(label):
    n = grid_of(label)
    return n * 2 * n * 5 if str(label).startswith("LKH_") else n ** 3


def hf_fraction(u, np, dx=None, kcut_frac=24.0 / 64.0):
    """cs_case.hf_fraction on any periodic box: per field (mean removed) the fluctuation-energy fraction with
    |k| > kcut_frac / dx_x, k in cycles per unit length (fftfreq(n, dx) per axis; dx None = equal spacing, the cube).
    For the 64^3 unit cube kcut = 24 cycles: equal to cs_case.hf_fraction(u, np) (test_lk_mg)"""
    a = np.asarray(u, dtype=np.float64)
    nx, ny, nz = a.shape[-3:]
    d = (1.0 / nx,) * 3 if dx is None else tuple(float(x) for x in dx)
    kx, ky, kz = (np.fft.fftfreq(n, dd) for n, dd in zip((nx, ny, nz), d))
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    hi = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2) > kcut_frac / d[0]
    out = []
    for f in a:
        F = np.abs(np.fft.fftn(f - f.mean())) ** 2
        tot = float(F.sum())
        out.append(float(F[hi].sum()) / tot if tot > 0 else 0.0)
    return out
