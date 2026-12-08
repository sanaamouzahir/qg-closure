"""pa_ctx.py -- the case context of a paper-anchored case (pa_spec), the same object shape every S5 3-D path reads
(cx.ops._f / _jC / _jG / RC.f / RG.f / sc, cx.gas, cx.S.u / t / h_rk3, cx.norm_weights), built EXACTLY as
lecoanet_kh2d/lk_ctx.make_ctx builds the Lecoanet slab (imported pieces, nothing edited): e2_wrapper.build_residual,
lk_ctx.numerical_setup (the KH parent's numerical setup + the linear upwind-5 swap), lk_ctx.install_soft_flux (the
sweep's smooth Rusanov flux, d = 0.1 x mean sound speed at u(0)), e6_core.Ops + install_temperature_jvp, kcache,
e6_scheme.Norm, lk_ctx.lambda_max (h_RK3 = 0.9 sqrt(3) / |lambda_max|).
Generalised from lk_patch (ADDITIVE, in-process, once per process, identical for every method):
  transport   JAX-Fluids compute_viscous_flux_xi / compute_heat_flux_xi: mu = nu rho_f and K = K(T_f, rho_f) of the case
              (pa_spec.k_law_str), rho_f = the call's own CENTRAL4 face density (lk_patch's rule).  For C0 this is
              lk_patch's K = chi rho_f, mu = nu rho_f exactly (test_pa: f equal to lk_ctx's bit for bit).
  scalar      e6_core.ScalarAny -> PAScalar: the frozen-coefficient heat operator of the PRECONDITIONER / Picard row,
              kf = K(face T clamped, face rho) (anisotropic dx; the EnergyRow density hook of lk_patch).  The solves'
              exact operator is the JVP of the patched JAX-Fluids heat residual (unchanged L3D).
  fields      ml3d Fields.kappa = K / (rho c_v) (records only).
  mg          slab (family C): lk_mg (x-y multigrid, the Lecoanet sweep's); cubes: the stock 3-D multigrid.
Imports jax: GPU job children / laptop CPU tests only."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
LK = os.path.join(S5, "lecoanet_kh2d")
for _d in (HERE, LK, os.path.join(S5, "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import pa_spec as P  # noqa: E402

STATE = {}


def _kfun(cid, coef):
    import jax.numpy as jnp
    return eval(P.k_law_str(cid, coef), {"jnp": jnp})


def install_transport(cid, coef, nu):
    from jaxfluids.solvers.source_term_solver import SourceTermSolver as STS
    key = (cid, float(coef), float(nu))
    if STATE.get("transport"):
        if STATE["transport"]["key"] != key:
            raise RuntimeError("pa_ctx: transport already installed with %s" % (STATE["transport"]["key"],))
        return STATE["transport"]
    v0, h0 = STS.compute_viscous_flux_xi, STS.compute_heat_flux_xi
    NU = float(nu)
    K = _kfun(cid, coef)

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
        mat.thermal_conductivity_fun = lambda T, _r=rf: K(T, _r)
        try:
            return h0(self, temperature, primitives, axis, ml_setup)
        finally:
            mat.thermal_conductivity_fun = old

    STS.compute_viscous_flux_xi = compute_viscous_flux_xi
    STS.compute_heat_flux_xi = compute_heat_flux_xi
    STATE["transport"] = dict(key=key, nu=NU, K=P.k_law_str(cid, coef),
                              law="mu = nu rho_f, K = K(T_f, rho_f) (rho_f = reconstruct_stencil_ui of rho)")
    return STATE["transport"]


def make_pascalar(C, cid, coef):
    import jax
    import jax.numpy as jnp
    Kf = _kfun(cid, coef)

    class PAScalar(object):
        """e6_core.ScalarAny for K = K(T, rho): ScalarAny's face stencils (CENTRAL4 face T with the same clamp, 4th-order
        face gradient, FV flux difference, periodic), dx per axis; the face density as lk_patch.LKScalar"""
        lk = True
        pa = True

        def __init__(self, S):
            mp = S.case["material_properties"]
            eos = mp["equation_of_state"]
            assert eos["model"] == "IdealGas", eos
            self.g = float(eos["specific_heat_ratio"])
            self.R = float(eos["specific_gas_constant"])
            self.cv = self.R / (self.g - 1.0)
            self.cp = self.g * self.cv
            self.kappa_src = "pa: K = %s (T_f, rho_f)" % P.k_law_str(cid, coef)
            self.chi = None
            assert all(v.get("type") == "PERIODIC" for v in S.case["boundary_conditions"].values())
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

            def face(a_, ax):
                return (-jnp.roll(a_, 1, ax) + 9.0 * a_ + 9.0 * jnp.roll(a_, -1, ax) - jnp.roll(a_, -2, ax)) / 16.0

            def grad4(T, ax):
                return (jnp.roll(T, 1, ax) - 27.0 * T + 27.0 * jnp.roll(T, -1, ax) - jnp.roll(T, -2, ax)) / (24.0 * dx[ax])

            def kf_of(T, rho):
                out = []
                for ax in range(3):
                    tf = face(T, ax)
                    tf = jnp.where(tf <= 0.0, clamp, tf)
                    out.append(Kf(tf, face(rho, ax)))
                return tuple(out)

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

            self.temperature_pure = temperature
            self.temperature = jax.jit(temperature)
            self.kf_of_pure = kf_of
            self.kf_of = jax.jit(kf_of)
            self.Lk_pure = Lk
            self.Lk = jax.jit(Lk)
            self.Hrho = jax.jit(lambda T, rho: Lk(kf_of(T, rho), T))
            self.Hrho_pure = lambda T, rho: Lk(kf_of(T, rho), T)
            self.diagK = jax.jit(diagK)
            self.Kf = Kf

        def _need_rho(self, what):
            if self._rho is None:
                raise RuntimeError("pa: %s(T) called outside an EnergyRow build (K(T, rho) needs the density)" % what)
            return self._rho

        def kappa_faces(self, T):
            return self.kf_of(T, self._need_rho("kappa_faces"))

        def kappa_faces_pure(self, T):
            return self.kf_of_pure(T, self._need_rho("kappa_faces_pure"))

        def H(self, T):
            return self.Hrho(T, self._need_rho("H"))

        def H_pure(self, T):
            rho = self._need_rho("H_pure")
            return self.Hrho_pure(T, rho)

        def flux_scale(self, T):
            raise RuntimeError("pa: flux_scale is not defined (not used by the HERM / RK3 paths)")

        def kappa(self, T):
            raise RuntimeError("pa: kappa(T) needs rho (use Fields.kappa)")

    return PAScalar


def install_scalar(cid, coef):
    import e6_core as C
    if STATE.get("scalar"):
        return STATE["scalar"]
    orig_cls, orig_init = C.ScalarAny, C.EnergyRow.__init__
    C.ScalarAny = make_pascalar(C, cid, coef)

    def er_init(self, ops, un, family):
        sc = ops.sc
        pa = getattr(sc, "pa", False)
        if pa:
            sc._rho = un[0]
        try:
            orig_init(self, ops, un, family)
        finally:
            if pa:
                sc._rho = None
        if pa and getattr(self, "mode", None) == "exact_scalar":
            # the exact_scalar K closes over H_pure, which reads the density at TRACE time: bind it to u_n here
            rho_n = un[0]
            Hn = (lambda T, _r=rho_n, _s=sc: _s.Hrho_pure(T, _r))
            import jax
            import jax.numpy as jnp

            def Kr(Pm, y):
                return jax.jvp(Hn, (Pm[0],), (y,))[1]

            def K(Pm, y):
                if jnp.iscomplexobj(y):
                    return Kr(Pm, jnp.real(y)) + 1j * Kr(Pm, jnp.imag(y))
                return Kr(Pm, y)
            self._K = K
    C.EnergyRow.__init__ = er_init
    STATE["scalar"] = dict(cid=cid, coef=float(coef), rule="ScalarAny -> PAScalar (kf = K(face T, face rho))")
    return STATE["scalar"]


def install_fields(cid, coef):
    try:
        from ml3d import fields3d as F3
    except ImportError as ex:
        STATE["fields"] = dict(error=str(ex))
        return STATE["fields"]
    if STATE.get("fields"):
        return STATE["fields"]
    fc = F3.Fields.from_context.__func__
    Kf = _kfun(cid, coef)

    def from_context(cls, cx, w=None):
        sc = cx.ops.sc
        if not getattr(sc, "pa", False):
            return fc(cls, cx, w)
        f = cls(sc.g, sc.R, (lambda T: None), sc.dx, w=w, clamp=getattr(sc, "clamp", 1e-30), source=sc.kappa_src)
        cv, tp = float(sc.cv), sc.temperature_pure

        def kappa(u):
            return Kf(tp(u), u[0]) / (u[0] * cv)
        f.kappa = kappa
        return f
    F3.Fields.from_context = classmethod(from_context)
    STATE["fields"] = dict(rule="Fields.kappa = K(T, rho) / (rho c_v) (records only)")
    return STATE["fields"]


def install_all(cid, coef, nu, slab):
    install_transport(cid, coef, nu)
    install_scalar(cid, coef)
    install_fields(cid, coef)
    if slab:
        import lk_mg
        st = lk_mg.install()
        STATE["mg"] = dict(mode=st["mode"], x3_sha=st["x3_sha"], x3_sha_ok=st["x3_sha_ok"])
    else:
        STATE["mg"] = dict(mode="stock 3-D")
    return {k: {kk: vv for kk, vv in v.items() if kk != "orig"} for k, v in STATE.items()}


class PAState(object):
    def __init__(self, case, num, nx):
        self.case, self.num = case, num
        self.grid = int(nx)
        self.lane_limiters = "on" if "positivity" in num["conservatives"] else "none"
        self.has_heater = False
        self.t, self.h_rk3 = 0.0, 1.0
        self.state = "pa"

    def residual(self, term_set, stable_tangent):
        from e2_wrapper import build_residual
        return build_residual(self.case, self.num, term_set, self.lane_limiters, False, self.t, self.h_rk3,
                              stable_tangent=False)


class PACtx(object):
    pass


def _ops(S, flux_d, gamma):
    import e6_core as C
    import lk_ctx as LC
    ops = C.Ops(S)
    if flux_d is not None:                    # None = the stock HLLC of the numerical setup (diagnostic only)
        ops.flux = LC.install_soft_flux(ops, flux_d, gamma)
    else:
        ops.flux = dict(riemann="stock HLLC (numerical setup)", d=None)
    assert ops.sc is not None, ops.scalar_error
    assert getattr(ops.sc, "pa", False), "pa: e6_core.ScalarAny was not swapped"
    C.install_temperature_jvp(ops.sc)
    import kcache
    kcache.new_context(ops)
    return ops


def make_ctx(cid, coef, u=None, t=0.0, h=None, flux_d=None, n_scale=1.0, flux="smooth"):
    """the context of case cid at conduction coefficient coef; u None = the paper's u(0)"""
    import ctx16
    ctx16._paths()
    import lk_ctx as LC
    LC.enable_x64()
    import jax.numpy as jnp
    c = P.case(cid)
    case = P.case_json(cid, coef, n_scale=n_scale)
    nu = case["pa"]["nu"]
    patches = install_all(cid, coef, nu, slab=(c["dim"] == 2))
    import e6_scheme as S6
    num, recon = LC.numerical_setup()
    case_run = {k: v for k, v in case.items() if k != "pa"}
    S = PAState(case_run, num, case["domain"]["x"]["cells"])
    R0 = S.residual("C", False)
    u0 = R0.state()
    S.t = float(R0.t)
    if u is not None:
        assert tuple(u.shape) == tuple(u0.shape), (u.shape, u0.shape)
        S.u, S.t = jnp.asarray(u), float(t)
    else:
        S.u = u0
    assert flux in ("smooth", "hllc"), flux
    if flux == "hllc":
        flux_d = None
    elif flux_d is None:
        flux_d = LC.SOFT_D * LC.mean_sound_speed(u0, gamma=c["gamma"])
    lam = None
    if h is None:
        ops0 = _ops(S, flux_d, c["gamma"])
        lam = LC.lambda_max(ops0, S.u)
        del ops0
        S.h_rk3 = LC.H_FAC / lam
    else:
        S.h_rk3 = float(h)
    ops = _ops(S, flux_d, c["gamma"])
    cx = PACtx()
    cx.case_name, cx.cid, cx.coef, cx.S, cx.ops = "PA_%s" % cid, cid, float(coef), S, ops
    cx.N = case["domain"]["x"]["cells"]
    cx.gas = (ops.sc.g, ops.sc.R)
    cx.S6 = S6
    cx.norm_weights = S6.Norm(S.u).w
    cx.lambda_max = lam
    cx.flux_d = None if flux_d is None else float(flux_d)
    cx.case_json = case
    cx.info = {"name": "%s (%s)" % (cid, c["paper"]), "case": cid, "coef": float(coef), "nu": nu,
               "K": case["pa"]["K"], "grid": case["pa"]["grid"], "h_rk3": S.h_rk3, "lambda_max": lam,
               "dx": [float(x) for x in ops.sc.dx], "patches": patches, "flux": dict(ops.flux),
               "recon": recon}
    return cx


def rho_heat(cx, npower=60, seed=7002):
    """spectral radius of the solver's own exact heat Jacobian (ops._jG = jvp of the patched JAX-Fluids heat residual)
    at the context's state, by power iteration (the lambda_max rule of lk_ctx on _jG); returns (rho, history)"""
    import jax.numpy as jnp
    import numpy as np
    u = cx.S.u
    v = jnp.asarray(np.random.default_rng(seed).standard_normal(u.shape))
    hist = []
    lam = 0.0
    for _ in range(int(npower)):
        w = cx.ops._jG(u, v)
        nw = float(jnp.linalg.norm(w))
        if nw == 0.0:
            return 0.0, hist
        lam = nw / float(jnp.linalg.norm(v))
        hist.append(lam)
        v = w / nw
    return lam, hist


def smax0(cx):
    import ctx16
    return float(ctx16.smax_fn(cx)(cx.S.u))
