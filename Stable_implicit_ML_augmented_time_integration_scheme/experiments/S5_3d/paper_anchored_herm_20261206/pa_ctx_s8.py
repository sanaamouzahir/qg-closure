"""pa_ctx_s8.py -- Section 8 (spec of 28 Dec 2026, section 5): the VISCOUS Taylor-Green family of the Johnsen A case, for
d = 3 (64^3 on [0, 2 pi)^3) and d = 2 (64^2 on [0, 2 pi)^2), built BESIDE pa_ctx.py with pa_ctx's own pieces (ADDITIVE: no
existing file is edited; pa_ctx / pa_spec are imported, never changed).

SAME AS THE A FAMILY (pa_spec family A, pa_ctx.make_ctx):
  initial data  d = 3: Johnsen et al. 2010 eqs. 5a-5e exactly (pa_spec.ic_strings('A1')): rho 1, u = sin x cos y cos z,
                v = -cos x sin y cos z, w = 0, p = 100 + ((cos 2z + 2)(cos 2x + cos 2y) - 2)/16; gamma 5/3, R = 1 (T0 = 100).
                d = 2 (spec 5): the same case restricted to two dimensions: u = V0 sin x cos y, v = -V0 cos x sin y, w = 0,
                p = p0 + rho0 V0^2 (cos 2x + cos 2y)/4, with p0 = 100, rho0 = 1, V0 = 1 (Johnsen's), gamma 5/3, T0 = 100.
  grid          d = 3: 64^3 cells on [0, 2 pi)^3 (pa_spec.case_json('A1')).  d = 2: 64 x 64 cells on [0, 2 pi)^2 on the 2-D
                chain's thin periodic slab: z = 5 cells of dz = 4 dx, state uniform in z, w = 0 (pa_spec family C /
                tg2_phys: JAX-Fluids refuses fewer cells than halo cells).  x-y multigrid (lk_mg) on the slab, stock 3-D
                multigrid on the cube -- pa_ctx.install_all's rule (slab = dim 2).
  discretisation lk_ctx.numerical_setup (the KH parent's numerical setup + the linear upwind-5 swap), the smooth Rusanov
                flux d = 0.1 x mean sound speed at u(0) (lk_ctx.install_soft_flux), e6_core.Ops + install_temperature_jvp,
                kcache, e6_scheme.Norm weights, h_RK3 = 0.9 sqrt 3 / lambda_max(J(u0)) -- all through pa_ctx._ops /
                pa_ctx.PAState exactly as pa_ctx.make_ctx.
  conduction    K = lambda0 (T/T0)^3, T0 = 100: the A family's law R; the face rule of pa_ctx.install_transport
                (K evaluated at the call's own face temperature) and the preconditioner scalar pa_ctx.install_scalar('A1',
                lambda0) (PAScalar, law R, T0 = 100) -- unchanged pieces.
ONE CHANGE (the viscous family, spec 5): a CONSTANT dynamic viscosity mu (spec: 'mu' is the varied coefficient, nu = mu/rho at
  t = 0 only for t_f).  The viscous flux is JAX-Fluids compute_viscous_flux_xi with dynamic_viscosity_fun = mu (the same
  in-process swap mechanism as pa_ctx.install_transport, whose A-family rule is mu = nu rho_f with nu = 0).  Declared choice:
  constant mu, not mu = nu rho_f (the two differ only through rho - 1, which is O(Mach^2) ~ 1e-3 here).
Calibration helpers: rho by ts_spec.power_ritz2 (the spectral records' rule, Part B), restricted for d = 2 to the
  z-uniform subspace (the slab's state, every tangent and every solve stay z-uniform exactly; the full-space value with the
  slab's spurious z modes, dz = 4 dx, is recorded beside it).
Imports jax only inside functions (GPU job children / laptop CPU tests)."""
import math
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
import pa_ctx as X  # noqa: E402

GAMMA = 5.0 / 3.0
T0 = 100.0
P0, RHO0, V0 = 100.0, 1.0, 1.0
N_GRID = 64
LAW_CID = "A1"                 # pa_spec case whose law is R = lambda0 (T/T0)^3 with T0 = 100 (only its law string is used)
LAW_CIDS = {"R": "A1", "C": "A5"}   # law R (the viscous family; the conduction family) / law C (K = lambda0 constant: the
                                    # constant-law conduction row of Table 6(b), calibration only)
STATE = X.STATE                # shared with pa_ctx (one transport / scalar per process)


def case_id(d):
    return "S8V%d" % int(d)


def ic_strings(d):
    if int(d) == 3:
        return P.ic_strings(LAW_CID)
    return {"rho": "lambda x,y,z: 1.0 + 0.0*x",
            "u": "lambda x,y,z: jnp.sin(x)*jnp.cos(y) + 0.0*z",
            "v": "lambda x,y,z: -jnp.cos(x)*jnp.sin(y) + 0.0*z",
            "w": "lambda x,y,z: 0.0*x",
            "p": "lambda x,y,z: 100.0 + (jnp.cos(2.0*x) + jnp.cos(2.0*y))/4.0 + 0.0*z"}


def ic_numpy(np, d, X_, Y, Z):
    if int(d) == 3:
        return P.ic_numpy(np, LAW_CID, X_, Y, Z)
    return dict(rho=1.0 + 0 * X_, u=V0 * np.sin(X_) * np.cos(Y), v=-V0 * np.cos(X_) * np.sin(Y), w=0 * X_,
                p=P0 + RHO0 * V0 * V0 * (np.cos(2 * X_) + np.cos(2 * Y)) / 4.0)


def case_json(d, lambda0, mu, n_scale=1.0, law="R"):
    """the JAX-Fluids case (pa_spec.case_json('A1') for d = 3; its 2-D slab restriction for d = 2); the transport lambdas
    are placeholders (provenance): the actual mu and K are installed by install_transport (as in pa_ctx)"""
    d = int(d)
    lc = LAW_CIDS[law]
    case = P.case_json(lc, coef=float(lambda0), n_scale=n_scale)
    n = max(4, int(round(N_GRID * n_scale)))
    L = 2.0 * math.pi
    if d == 2:
        case["domain"] = {"x": {"cells": n, "range": [0.0, L]}, "y": {"cells": n, "range": [0.0, L]},
                          "z": {"cells": 5, "range": [0.0, 5 * 4 * L / n]},             # dz = 4 dx (the slab rule)
                          "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1}}
    case["initial_condition"] = ic_strings(d)
    case["general"]["case_name"] = "PA_%s" % case_id(d)
    tr = case["material_properties"]["transport"]
    tr["dynamic_viscosity"] = {"model": "CUSTOM", "value": "lambda T: %r + 0.0*T" % float(mu)}
    grid = [case["domain"][a]["cells"] for a in "xyz"]
    case["pa"] = dict(case=case_id(d), family="S8 viscous (Johnsen A data)", law=law, D_target=None,
                      coef=float(lambda0), nu=float(mu) / RHO0, mu=float(mu), lambda0=float(lambda0),
                      K=P.k_law_str(lc, float(lambda0)), mu_rule="constant mu = %r" % float(mu),
                      paper=P.FAM["A"]["paper"] + ("" if d == 3 else "; restricted to 2-D (spec 5)"),
                      role="Section 8 viscous family, d = %d" % d, T0=T0, grid=grid, dim=d)
    return case


def install_transport(lambda0, mu, law="R"):
    """pa_ctx.install_transport's swap with ONE change: dynamic viscosity = mu (constant) in place of nu rho_f; the heat
    flux K(T_f) = lambda0 (T_f/T0)^3 exactly as pa_ctx (law R of 'A1')"""
    from jaxfluids.solvers.source_term_solver import SourceTermSolver as STS
    key = ("s8", float(lambda0), float(mu), law)
    lc = LAW_CIDS[law]
    if STATE.get("transport"):
        if STATE["transport"]["key"] != key:
            raise RuntimeError("pa_ctx_s8: transport already installed with %s" % (STATE["transport"]["key"],))
        return STATE["transport"]
    v0, h0 = STS.compute_viscous_flux_xi, STS.compute_heat_flux_xi
    MU = float(mu)
    K = X._kfun(lc, float(lambda0))

    def compute_viscous_flux_xi(self, primitives, temperature, axis, ml_setup=None):
        mat = self.material_manager.material
        old = mat.dynamic_viscosity_fun
        mat.dynamic_viscosity_fun = lambda T: MU + 0.0 * T
        try:
            return v0(self, primitives, temperature, axis, ml_setup)
        finally:
            mat.dynamic_viscosity_fun = old

    def compute_heat_flux_xi(self, temperature, primitives, axis, ml_setup=None):
        mat = self.material_manager.material
        rf = self.reconstruct_stencil_ui.reconstruct_xi(primitives[self.ids_mass], axis)
        old = mat.thermal_conductivity_fun
        mat.thermal_conductivity_fun = lambda T, _r=rf: K(T, _r)
        try:
            return h0(self, temperature, primitives, axis, ml_setup)
        finally:
            mat.thermal_conductivity_fun = old

    STS.compute_viscous_flux_xi = compute_viscous_flux_xi
    STS.compute_heat_flux_xi = compute_heat_flux_xi
    STATE["transport"] = dict(key=key, nu=MU / RHO0, mu=MU, lambda0=float(lambda0), K=P.k_law_str(lc, lambda0),
                              law="mu = %r constant; K = %s (pa_ctx face rule, law %s of %s)" % (
                                  MU, P.k_law_str(lc, lambda0), law, lc))
    return STATE["transport"]


def install_all(d, lambda0, mu, law="R"):
    install_transport(lambda0, mu, law)
    X.install_scalar(LAW_CIDS[law], lambda0)
    sc = STATE.get("scalar") or {}
    if sc.get("coef") != float(lambda0):
        raise RuntimeError("pa_ctx_s8: scalar already installed with lambda0 %s (one coefficient per process)" % sc)
    X.install_fields(LAW_CIDS[law], lambda0)
    if int(d) == 2:
        import lk_mg
        st = lk_mg.install()
        STATE["mg"] = dict(mode=st["mode"], x3_sha=st["x3_sha"], x3_sha_ok=st["x3_sha_ok"])
    else:
        STATE["mg"] = dict(mode="stock 3-D")
    return {k: {kk: vv for kk, vv in v.items() if kk != "orig"} for k, v in STATE.items()}


def make_ctx(d, lambda0, mu, u=None, t=0.0, h=None, flux_d=None, n_scale=1.0, law="R"):
    """the context of the viscous case of dimension d at (lambda0, mu): pa_ctx.make_ctx's body on case_json above"""
    import ctx16
    ctx16._paths()
    import lk_ctx as LC
    LC.enable_x64()
    import jax.numpy as jnp
    d = int(d)
    case = case_json(d, lambda0, mu, n_scale=n_scale, law=law)
    patches = install_all(d, lambda0, mu, law)
    import e6_scheme as S6
    num, recon = LC.numerical_setup()
    case_run = {k: v for k, v in case.items() if k != "pa"}
    S = X.PAState(case_run, num, case["domain"]["x"]["cells"])
    R0 = S.residual("C", False)
    u0 = R0.state()
    S.t = float(R0.t)
    if u is not None:
        assert tuple(u.shape) == tuple(u0.shape), (u.shape, u0.shape)
        S.u, S.t = jnp.asarray(u), float(t)
    else:
        S.u = u0
    if flux_d is None:
        flux_d = LC.SOFT_D * LC.mean_sound_speed(u0, gamma=GAMMA)
    lam = None
    if h is None:
        ops0 = X._ops(S, flux_d, GAMMA)
        lam = LC.lambda_max(ops0, S.u)
        del ops0
        S.h_rk3 = LC.H_FAC / lam
    else:
        S.h_rk3 = float(h)
    ops = X._ops(S, flux_d, GAMMA)
    cx = X.PACtx()
    cx.case_name, cx.cid, cx.coef, cx.S, cx.ops = "PA_%s" % case_id(d), case_id(d), float(lambda0), S, ops
    cx.dim, cx.mu, cx.lambda0 = d, float(mu), float(lambda0)
    cx.N = case["domain"]["x"]["cells"]
    cx.gas = (ops.sc.g, ops.sc.R)
    cx.S6 = S6
    cx.norm_weights = S6.Norm(S.u).w
    cx.lambda_max = lam
    cx.flux_d = float(flux_d)
    cx.case_json = case
    cx.info = {"name": "%s (d = %d, %s)" % (case_id(d), d, case["pa"]["paper"]), "case": case_id(d), "dim": d,
               "lambda0": float(lambda0), "mu": float(mu), "nu": float(mu) / RHO0, "K": case["pa"]["K"],
               "mu_rule": case["pa"]["mu_rule"], "grid": case["pa"]["grid"], "h_rk3": S.h_rk3, "lambda_max": lam,
               "dx": [float(x) for x in ops.sc.dx], "patches": patches, "flux": dict(ops.flux), "recon": recon}
    return cx


def ic_check(np, cx):
    """the built u(0) against the formulas typed independently (ic_numpy): max abs difference per primitive"""
    u = np.asarray(cx.S.u)
    dom = cx.case_json["domain"]
    ax = []
    for k in "xyz":
        lo, hi = dom[k]["range"]
        n = dom[k]["cells"]
        ax.append(lo + (np.arange(n) + 0.5) * (hi - lo) / n)
    Xg, Yg, Zg = np.meshgrid(ax[0], ax[1], ax[2], indexing="ij")
    want = ic_numpy(np, cx.dim, Xg, Yg, Zg)
    g = GAMMA
    rho = u[0]
    vx, vy, vz = u[1] / rho, u[2] / rho, u[3] / rho
    p = (g - 1.0) * (u[4] - 0.5 * rho * (vx * vx + vy * vy + vz * vz))
    got = dict(rho=rho, u=vx, v=vy, w=vz, p=p)
    return {k: float(np.max(np.abs(got[k] - want[k]))) for k in want}


def smax0(cx):
    return X.smax0(cx)


def dx_min(cx):
    return min(float(v) for v in cx.ops.sc.dx[:2]) if cx.dim == 2 else min(float(v) for v in cx.ops.sc.dx)


# ------------------------------------------------------------------------------------------------ the pa_run hook
def herm_scheme_s8(cx, part, piece_exit=True):
    """lk_valid.herm_scheme (the locked HERM exactly as the production wiring builds it: RULES_G7, warm_start on then the
    hfa overrides, preset g10p, hermlocked FLAGS_LOCK6, ml3d Fields of the context) with ONE change: the problem is
    s8_linear.make_prob(cx, part) (part 'lambda0' = the locked L3D unchanged; 'mu'; 'lambda0+mu'); then the NEW HERM(3,1)
    piece rule (s8_herm31new.install_piece_exit, switch on/off) installed on the locked scheme"""
    from integrators.scheme import rhem3 as R3
    from integrators.scheme import hermlocked as HL
    from ml3d.fields3d import Fields
    s8 = os.path.join(S5, "section8_20261228")
    if s8 not in sys.path:
        sys.path.insert(0, s8)
    import s8_linear as SL
    import s8_herm31new as HN
    prob = SL.make_prob(cx, part)
    o = dict(R3.RULES_G7)
    o["warm_start"] = "on"
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(preset="g10p")
    sch = R3.RHEM3(prob, fields=Fields.from_context(cx, prob.w), **o)
    HL.install(sch, HL.FLAGS_LOCK6)
    HN.install_piece_exit(sch, on=bool(piece_exit))
    sch.s8_linear_part = part
    return sch, prob


def install_pa_run_hook(part, piece_exit=True):
    """make pa_run.scheme_checked (production-options check, live lock settings, hermlocked_rec recorder) build the
    Section 8 scheme: lk_valid.herm_scheme -> herm_scheme_s8(., part) in this process (in memory only)"""
    import lk_valid as LV
    if not hasattr(LV, "_s8_orig_herm_scheme"):
        LV._s8_orig_herm_scheme = LV.herm_scheme
    LV.herm_scheme = lambda cx: herm_scheme_s8(cx, part, piece_exit=piece_exit)
    return dict(hook="lk_valid.herm_scheme -> pa_ctx_s8.herm_scheme_s8", part=part, piece_exit=bool(piece_exit))
