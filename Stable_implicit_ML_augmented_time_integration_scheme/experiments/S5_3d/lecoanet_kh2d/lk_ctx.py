"""lk_ctx.py -- the case context of the Lecoanet slab (N x 2N x 5), the same object shape every S5 3-D path reads
(ctx16.Ctx16: cx.ops._f / _jC / _jG / RC.f / RG.f / sc, cx.gas, cx.S.u / t / h_rk3, cx.norm_weights), built by the SAME
pieces as ctx16.make_ctx (imported, never edited): e2_wrapper.build_residual (JAX-Fluids residual, positivity limiters as
the KH numerical setup), e17_gpu.register_upwind5 + the linear upwind-5 swap (every E31 / KH case), e6_core.Ops,
e6_core.install_temperature_jvp, kcache.new_context, e6_scheme.Norm.  Differences from ctx16 (declared): the grid is
anisotropic (ctx16 scales every axis to N); lk_patch.install_all runs FIRST (K = chi rho, mu = nu rho, LKScalar, x-y MG).
Numerical setup = the KH parent's numerical_setup.json (P3 KH_dU1_..., N64_t2.0) verbatim but the upwind-5 swap.
h_RK3 rule: h = 0.9 sqrt(3) / |lambda_max(J(u))| (RK3's imaginary-axis limit; the 16 Nov spin-up bug fix: KH turns
convective), lambda_max by 40 power iterations (seed 7001) on operators traced at dt 1.0, then the operators are rebuilt
at the final h (the positivity limiter closes over dt; ctx16's rule).  Imports jax: GPU job children / laptop CPU tests."""
import copy
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
EXP = os.path.join(SI, "experiments")
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", EXP)       # the ORCD jobs set it to their experiments overlay
# the KH parent's numerical setup: shipped in the deployed tree (deploy_extra.txt), read from THIS tree
KH_NUM = os.path.join(EXP, "P3_physics_variety", "cases", "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6", "runs",
                      "N64_t2.0", "setup", "numerical_setup.json")
for _d in (HERE, os.path.join(S5, "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import lk_phys as PH  # noqa: E402

H_FAC = 0.9 * math.sqrt(3.0)
NPOWER, SEED = 40, 7001
SFC = os.path.join(S5, "smooth_flux_cmp", "code", "sfc.py")
SOFT_D = 0.1                       # sfc.SOFT_D: d = 0.1 x mean sound speed at the start state (checked against sfc.py)


def sfc_source(names=("soft_flux",), consts=("SOFT_D", "RULE_FLUX")):
    """the sweep's smooth flux (sfc.soft_flux, sfc.SOFT_D, sfc.RULE_FLUX) taken from sfc.py's OWN source by ast, without
    importing sfc (its import pulls the whole foc / lowq / hfa stack); returns (namespace, sha256 of sfc.py)"""
    import ast
    import hashlib
    src = open(SFC, "rb").read()
    tree = ast.parse(src.decode("utf-8"))
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), SFC, "exec"), ns)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and                 node.targets[0].id in consts:
            ns[node.targets[0].id] = eval(compile(ast.Expression(node.value), SFC, "eval"), {}, ns)
    assert all(n in ns for n in names + consts), sorted(ns)
    assert float(ns["SOFT_D"]) == SOFT_D, ns["SOFT_D"]
    return ns, hashlib.sha256(src).hexdigest()


def mean_sound_speed(u, gamma=None):
    import numpy as np
    g = PH.PAPER["gamma"] if gamma is None else gamma
    a = np.asarray(u, dtype=np.float64)
    rho = a[0]
    p = (g - 1.0) * (a[4] - 0.5 * (a[1] ** 2 + a[2] ** 2 + a[3] ** 2) / rho)
    return float(np.mean(np.sqrt(g * p / rho)))


def install_soft_flux(ops, d, gamma):
    """sfc.install_smooth_flux(verify=False)'s statements on this context's set-C residual: the single-phase Riemann
    solve -> sfc.soft_flux(d); jax caches cleared (f and its tangents retrace through it)"""
    import jax
    import jax.numpy as jnp
    ns, sha = sfc_source()
    rsol = ops.RC.ss.convective_flux_solver.riemann_solver
    if getattr(rsol, "_sfc_d", None) is not None:
        raise RuntimeError("smooth flux already installed (d %r)" % rsol._sfc_d)
    rsol._solve_riemann_problem_xi_single_phase = ns["soft_flux"](rsol.equation_manager, float(gamma), float(d),
                                                                   jnp.sqrt)
    rsol._sfc_d = float(d)
    jax.clear_caches()
    return dict(riemann_solver_class=type(rsol).__name__, d=float(d), d_repr=repr(float(d)), gamma=float(gamma),
                rule=ns["RULE_FLUX"], source="sfc.py soft_flux (ast, not imported)", sfc_sha256=sha)


class LKState(object):
    """the State interface e6_core.Ops reads (ctx16.State16's, anisotropic): case, num, grid, t, h_rk3, u,
    lane_limiters, has_heater, residual()"""

    def __init__(self, case, num, N):
        self.case, self.num = case, num
        self.grid = int(N)                       # the x cells (LKScalar reads dx per axis from the domain)
        self.lane_limiters = "on" if "positivity" in num["conservatives"] else "none"
        self.has_heater = False
        self.t, self.h_rk3 = 0.0, 1.0
        self.state = "lk"

    def residual(self, term_set, stable_tangent):
        from e2_wrapper import build_residual
        return build_residual(self.case, self.num, term_set, self.lane_limiters, False, self.t, self.h_rk3,
                              stable_tangent=False)


class LKCtx(object):
    pass


def numerical_setup():
    import e17_gpu as L17
    num = json.load(open(KH_NUM))
    L17.register_upwind5()
    gd = num["conservatives"]["convective_fluxes"]["godunov"]
    orig = gd["reconstruction_stencil"]
    gd["reconstruction_stencil"] = L17.UPW
    return num, dict(flag={"class": L17.UPW, "dr": [0.1, 0.6, 0.3]}, setup_original=orig, file=KH_NUM)


def _ops(S, flux_d=None):
    import e6_core as C
    ops = C.Ops(S)
    if flux_d is not None:
        ops.flux = install_soft_flux(ops, flux_d, PH.PAPER["gamma"])
    assert ops.sc is not None, ops.scalar_error
    assert getattr(ops.sc, "lk", False), "lk: e6_core.ScalarAny was not swapped (lk_patch.install_scalar first)"
    C.install_temperature_jvp(ops.sc)
    import kcache
    kcache.new_context(ops)
    return ops


def lambda_max(ops, u, npower=NPOWER, seed=SEED):
    import jax.numpy as jnp
    import numpy as np
    v = jnp.asarray(np.random.default_rng(seed).standard_normal(u.shape))
    lam = 0.0
    for _ in range(int(npower)):
        w = ops._jC(u, v)
        nw = float(jnp.linalg.norm(w))
        lam = nw / float(jnp.linalg.norm(v))
        v = w / nw
    return lam


def enable_x64():
    """float64 everywhere (the e2_common rule): set BEFORE any array is made.  Job 30355373 (V_2): the smoke children
    died on make_ctx's float64 assert -- the laptop wrapper exported JAX_ENABLE_X64=1, the ORCD job does not, and the
    slab path imports jax before e2_common could switch it on.  Returns the jax module."""
    import jax
    jax.config.update("jax_enable_x64", True)
    assert jax.config.read("jax_enable_x64"), "float64 required"
    return jax


def make_ctx(N, chi, u=None, t=0.0, h=None, mg=True, end_time=8.0, flux="smooth", flux_d=None):
    """the slab context at grid N (N x 2N x 5) and conduction chi; u None = the paper's initial condition at t = 0;
    h None = measured by the h_RK3 rule at u, else pinned (bit for bit).  flux 'smooth' (the sweep's f: sfc's smooth
    Rusanov, d = flux_d, or SOFT_D x the mean sound speed at the paper's u(0) when None) | 'hllc' (the stock HLLC
    of the numerical setup; diagnostic only)"""
    assert flux in ("smooth", "hllc"), flux
    import ctx16
    ctx16._paths()
    jax = enable_x64()
    import jax.numpy as jnp
    import lk_patch
    lk_patch.install_all(PH.NU, chi, mg=mg)
    import e6_scheme as S6
    case = PH.strip_lk(PH.case_json(N, chi, end_time))
    num, recon = numerical_setup()
    S = LKState(case, num, N)
    R0 = S.residual("C", False)
    u0 = R0.state()
    S.t = float(R0.t)
    if u is not None:
        assert tuple(u.shape) == tuple(u0.shape), (u.shape, u0.shape)
        S.u, S.t = jnp.asarray(u), float(t)
    else:
        S.u = u0
    if flux == "smooth" and flux_d is None:
        flux_d = SOFT_D * mean_sound_speed(u0)
    fd = flux_d if flux == "smooth" else None
    lam = None
    if h is None:
        ops0 = _ops(S, fd)
        lam = lambda_max(ops0, S.u)
        del ops0
        S.h_rk3 = H_FAC / lam
    else:
        S.h_rk3 = float(h)
    ops = _ops(S, fd)
    cx = LKCtx()
    cx.case_name, cx.N, cx.chi, cx.S, cx.ops = PH.label(N, chi), int(N), float(chi), S, ops
    cx.gas = (ops.sc.g, ops.sc.R)
    cx.S6 = S6
    cx.norm_weights = S6.Norm(S.u).w
    cx.lambda_max = lam
    cx.recon_info = dict(recon, limiters=S.lane_limiters)
    cx.info = {"name": "Lecoanet 2016 KH (Re 1e5, drho 0), chi %r" % float(chi), "N": int(N),
               "shape": list(PH.shape_of(N)), "h_rk3": S.h_rk3, "t0": S.t, "lambda_max": lam,
               "dx": [float(x) for x in ops.sc.dx], "kappa": ops.sc.kappa_src, "nu": PH.NU,
               "h_rule": "0.9 sqrt(3) / |lambda_max(J(u))| (40 power its, seed 7001)" if h is None else "pinned",
               "patches": lk_patch.summary(), "flux": flux,
               "smooth_flux": {k: v for k, v in getattr(ops, "flux", {}).items()} if fd is not None else None}
    cx.flux_d = fd
    return cx


def smax_fn(cx):
    return ctx16_smax(cx)


def ctx16_smax(cx):
    import ctx16
    return ctx16.smax_fn(cx)


def prim_of(u, gamma=PH.PAPER["gamma"]):
    """(rho, vx, vy, vz, p) from a conservative state (numpy or jax arrays)"""
    rho = u[0]
    vx, vy, vz = u[1] / rho, u[2] / rho, u[3] / rho
    p = (gamma - 1.0) * (u[4] - 0.5 * rho * (vx * vx + vy * vy + vz * vz))
    return rho, vx, vy, vz, p


def ic_check(cx, np):
    """the built u(0) against Eq. 8 evaluated in numpy at the cell centres (max abs difference per primitive)"""
    u = np.asarray(cx.S.u)
    nx, ny, nz = u.shape[1:]
    dx = cx.ops.sc.dx
    x = (np.arange(nx) + 0.5) * dx[0]
    y = (np.arange(ny) + 0.5) * dx[1]
    X, Y = np.meshgrid(x, y, indexing="ij")
    P = PH.PAPER
    sh = 0.5 * (np.tanh((Y - P["z1"]) / P["a"]) - np.tanh((Y - P["z2"]) / P["a"]))
    want = dict(rho=1.0 + P["drho"] * sh, vx=P["u_flow"] * (np.tanh((Y - P["z1"]) / P["a"]) -
                                                            np.tanh((Y - P["z2"]) / P["a"]) - 1.0),
                vy=P["A"] * np.sin(2 * np.pi * X) * (np.exp(-(Y - P["z1"]) ** 2 / P["sigma"] ** 2) +
                                                      np.exp(-(Y - P["z2"]) ** 2 / P["sigma"] ** 2)),
                p=P["P0"] + 0.0 * X)
    rho, vx, vy, vz, p = prim_of(u)
    got = dict(rho=rho, vx=vx, vy=vy, p=p)
    out = {k: float(np.max(np.abs(got[k] - want[k][:, :, None]))) for k in want}
    out["vz"] = float(np.max(np.abs(vz)))
    out["z_uniform"] = float(np.max(np.abs(u - u[:, :, :, :1])))
    return out
