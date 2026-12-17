"""tg2_patch.py -- in-process installers for the 2-D TGV slab, beside lk_patch / rc_patch (both unchanged on disk; lk_patch's
STATE is shared so lk_chain.record_identity / lk_patch.summary read this law).  Installed ONCE per process, before any
operator exists, identically for every method (every residual and its tangents are JAX-Fluids').

install_transport(k)   NOTHING is swapped: mu = 1e-6 and K = kappa0 T^3 are the case JSON's own CUSTOM material functions,
                       exactly as in the 3-D TGV cases (JAX-Fluids SourceTermSolver unchanged).  Refused when lk_patch's
                       or rc_patch's transport swap is already installed in this process (a different law).
install_scalar(k)      e6_core.ScalarAny -> TScalar: the 3-D TGV's ScalarAny operator (kappa(T_f) of the case JSON's
                       CUSTOM lambda at the CENTRAL4 face temperature with the same clamp, 4th-order face gradient, FV
                       difference, periodic) with ONE change: dx per axis (the slab is anisotropic in z; ScalarAny asserts
                       a cube).  T-only, as ScalarAny (no density needed: K does not depend on rho).  lk = True so
                       lk_ctx's swap assert holds; tg2 = True marks it.
install_all(nu, chi)   lk_patch.install_all's signature (chi = kappa0; nu ignored: mu is the case JSON's constant);
                       + lk_patch.install_mg (x-y multigrid, unchanged).  ml3d Fields: the stock from_context reads
                       sc.kappa (T -> K) / (rho c_v), the 3-D rule, so no Fields swap is needed."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LKD = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
for _d in (LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import lk_patch as LP  # noqa: E402
import tg2_phys as TP  # noqa: E402

STATE = LP.STATE
SCALAR_RULE = ("e6_core.ScalarAny -> TScalar (the 3-D TGV operator: kf = kappa(T_f) of the case JSON's CUSTOM lambda, "
               "CENTRAL4 face T with the clamp, anisotropic dx; T-only)")


def install_transport(k):
    tr = STATE.get("transport")
    if tr:
        if not tr.get("tg2") or tr.get("chi") != float(k):
            raise RuntimeError("tg2_patch: transport already installed with %s" % {a: b for a, b in tr.items()
                                                                                    if a != "orig"})
        return tr
    STATE["transport"] = dict(nu=TP.MU, mu=TP.MU, chi=float(k), kappa0=float(k), tg2=True, native=True, law=TP.LAW)
    return STATE["transport"]


def make_tscalar(C, k):
    import jax
    import jax.numpy as jnp
    import numpy as np
    K0 = float(k)
    WANT = TP.conductivity_string(K0)

    class TScalar(object):
        """e6_core.ScalarAny (CUSTOM lambda kappa(T)) on the anisotropic slab"""

        lk = True
        tg2 = True

        def __init__(self, S):
            mp = S.case["material_properties"]
            eos = mp["equation_of_state"]
            assert eos["model"] == "IdealGas", eos
            tc = mp["transport"]["thermal_conductivity"]
            assert tc["model"] == "CUSTOM" and tc["value"] == WANT, (tc, WANT)
            self.g = float(eos["specific_heat_ratio"])
            self.R = float(eos["specific_gas_constant"])
            self.cv = self.R / (self.g - 1.0)
            self.cp = self.g * self.cv
            self.chi = self.kappa0 = K0
            self.kappa_src = tc["value"]
            self.kappa = eval(tc["value"], {"jnp": jnp, "np": np})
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
            dx, kap, clamp, g, R = self.dx, self.kappa, self.clamp, self.g, self.R

            def temperature(U):
                rho = U[0]
                ke = 0.5 * (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) / rho
                return (g - 1.0) * (U[4] - ke) / (rho * R)

            def face_T(T, a):
                return (-jnp.roll(T, 1, a) + 9.0 * T + 9.0 * jnp.roll(T, -1, a) - jnp.roll(T, -2, a)) / 16.0

            def grad4(T, a):
                return (jnp.roll(T, 1, a) - 27.0 * T + 27.0 * jnp.roll(T, -1, a) - jnp.roll(T, -2, a)) / (24.0 * dx[a])

            def kappa_faces(T):
                out = []
                for a in range(3):
                    tf = face_T(T, a)
                    tf = jnp.where(tf <= 0.0, clamp, tf)
                    out.append(kap(tf))
                return tuple(out)

            def Lk(kf, v):
                acc = jnp.zeros_like(v)
                for a in range(3):
                    fl = kf[a] * grad4(v, a)
                    acc = acc + (fl - jnp.roll(fl, 1, a)) / dx[a]
                return acc

            def H(T):
                return Lk(kappa_faces(T), T)

            def flux_scale(T):
                kf = kappa_faces(T)
                aT = jnp.abs(T)
                acc = jnp.zeros_like(T)
                for a in range(3):
                    m = jnp.abs(kf[a]) * (jnp.roll(aT, 1, a) + 27.0 * aT + 27.0 * jnp.roll(aT, -1, a)
                                          + jnp.roll(aT, -2, a)) / (24.0 * dx[a])
                    acc = acc + (m + jnp.roll(m, 1, a)) / dx[a]
                return acc

            def diagK(kf):
                acc = jnp.zeros_like(kf[0])
                for a in range(3):
                    acc = acc + (kf[a] + jnp.roll(kf[a], 1, a)) / (dx[a] ** 2)
                return -(27.0 / 24.0) * acc

            self.temperature_pure = temperature
            self.temperature = jax.jit(temperature)
            self.kappa_faces_pure = kappa_faces
            self.kappa_faces = jax.jit(kappa_faces)
            self.Lk_pure = Lk
            self.Lk = jax.jit(Lk)
            self.H_pure = H
            self.H = jax.jit(H)
            self.flux_scale = jax.jit(flux_scale)
            self.diagK = jax.jit(diagK)

    return TScalar


def install_scalar(k):
    import e6_core as C
    s = STATE.get("scalar")
    if s:
        if not s.get("tg2") or s.get("chi") != float(k):
            raise RuntimeError("tg2_patch: scalar already installed with %s" % {a: b for a, b in s.items() if a != "orig"})
        return s
    orig = C.ScalarAny
    C.ScalarAny = make_tscalar(C, k)
    STATE["scalar"] = dict(chi=float(k), kappa0=float(k), tg2=True, module=C.__file__, orig=(orig,), rule=SCALAR_RULE)
    return STATE["scalar"]


def install_all(nu, chi, mg=True):
    """lk_patch.install_all's signature; lk_ctx.make_ctx calls it (nu = lk_phys.NU: ignored, see the header)"""
    install_transport(chi)
    install_scalar(chi)
    if mg:
        LP.install_mg()
    STATE["tg2"] = dict(kappa0=float(chi), law=TP.LAW, nu_arg_ignored=nu)
    return LP.summary()
