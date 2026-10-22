"""ctx16 -- a small-grid (default 16^3) case context for laptop wiring runs of the S5 driver: the same object shape the
3-D problem adapter (integrators/rhs/jaxfluids_heat.Prob3D, L3D) reads from an E31 context, built from a case setup JSON
of experiments/P3_physics_variety scaled to N cells per axis.

    cx = ctx16.make_ctx("TGV16")          # or "SLAB16"; ctx16.CASES16 lists them
    cx.ops._f / _jC / _jG / RC.f / RG.f / sc (scalar heat term, dx) ; cx.gas ; cx.S.u, cx.S.t, cx.S.h_rk3 ; cx.norm(u)

What it reuses (read-only imports from the main-tree experiments, nothing copied or edited):
  e2_wrapper.build_residual  the JAX-Fluids residual of the case + numerical setup (positivity limiters on, as the lanes)
  e6_core.Ops / ScalarAny    the operators the adapter needs (f, exact tangent, exact heat Jacobian, scalar heat term)
  e6_core.install_temperature_jvp, e6_scheme.Norm (the scheme norm)
  e17_gpu.register_upwind5   the linear upwind-5 reconstruction (d = 1/10, 6/10, 3/10) of every E31 case
Differences from an E31 context (declared): the state is the case's initial condition at t = 0 (no developed-flow
restart file exists on the laptop); h_RK3 = 0.9 * 2.51 / |lambda_max(J(u0))| by 40 power iterations (the dt_cond rule of
the hot bump, E26 run_setup_hot); no heater forcing.  For wiring tests only, never for a reported number.
The experiments folder is the env INTEGRATORS_EXPERIMENTS or the laptop main tree (read-only).
"""
import copy
import json
import os
import sys

_OWN = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))     # this tree's experiments/
EXP = os.environ.get("INTEGRATORS_EXPERIMENTS") or (
    _OWN if os.path.isdir(os.path.join(_OWN, "P3_physics_variety")) else
    r"C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\experiments")
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", EXP)
P3 = os.path.join(EXP, "P3_physics_variety", "cases")
CASES16 = {
    "TGV16": {"dir": os.path.join(P3, "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", "runs", "N64_t4.5", "setup"),
              "case": "case_TGV_k2_64.json", "family": "taylor_green", "name": "Taylor-Green (Mach 0.35, kappa 0.05 T^3)"},
    "SLAB16": {"dir": os.path.join(P3, "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.216T3_mu1e-6", "runs", "N32_t1.0",
                                   "setup"),
               "case": "case_SLABp_k1_64.json", "family": "heat", "name": "hot slab with pressure (kappa 0.216 T^3)"},
}


def _paths():
    for d in (os.path.join(EXP, "E6_scheme_ml_free", "code"), os.path.join(EXP, "E17_tgv_linear_weights", "code")):
        if d not in sys.path:
            sys.path.insert(0, d)


class State16:
    """the State interface e6_core.Ops reads: case, num, grid, t, h_rk3, u, lane_limiters, has_heater, residual()"""

    def __init__(self, case, num, grid):
        self.case, self.num, self.grid = case, num, int(grid)
        self.lane_limiters = "on" if "positivity" in num["conservatives"] else "none"
        self.has_heater = False
        self.t, self.h_rk3 = 0.0, 1.0
        self.state = "ctx16"

    def residual(self, term_set, stable_tangent):
        from e2_wrapper import build_residual
        return build_residual(self.case, self.num, term_set, self.lane_limiters, False, self.t, self.h_rk3,
                              stable_tangent=False)


class Ctx16:
    pass


def scaled_setup(name, N):
    d = CASES16[name]
    case = json.load(open(os.path.join(d["dir"], d["case"])))
    num = json.load(open(os.path.join(d["dir"], "numerical_setup.json")))
    case = copy.deepcopy(case)
    for ax in ("x", "y", "z"):
        case["domain"][ax]["cells"] = int(N)
    case["general"]["case_name"] = "%s_%d" % (name, N)
    num = copy.deepcopy(num)
    return case, num


def make_ctx(name, N=16, npower=40):
    _paths()
    import e6_core as C
    import e6_scheme as S6
    import e17_gpu as L17
    import jax
    import jax.numpy as jnp
    import numpy as np
    assert jax.config.read("jax_enable_x64"), "float64 required"
    L17.register_upwind5()
    case, num = scaled_setup(name, N)
    gd = num["conservatives"]["convective_fluxes"]["godunov"]
    recon_original = gd["reconstruction_stencil"]
    gd["reconstruction_stencil"] = L17.UPW                 # linear upwind-5, as every E31 case (E17 LinState)
    S = State16(case, num, N)
    R0 = S.residual("C", False)
    S.u = R0.state()
    S.t = float(R0.t)
    ops0 = C.Ops(S)                                        # provisional operators (dt closed over = 1.0)
    u0 = S.u
    v = jnp.asarray(np.random.default_rng(7001).standard_normal(u0.shape))
    lam = 0.0
    for _ in range(int(npower)):                           # power iteration on the exact tangent of f
        w = ops0._jC(u0, v)
        nw = float(jnp.linalg.norm(w))
        lam = nw / float(jnp.linalg.norm(v))
        v = w / nw
    del ops0
    S.h_rk3 = 0.9 * 2.51 / lam
    # the residual closes over (t, dt) at construction (JAX-Fluids' positivity flux limiter reads dt), and its jitted f /
    # tangent trace the value they see on first call: build the operators only now, with the final h, so f and its exact
    # tangent are the same function (a provisional object traced at dt = 1.0 gave |J v - FD| / |J v| = 0.23)
    ops = C.Ops(S)
    assert ops.sc is not None, ops.scalar_error
    C.install_temperature_jvp(ops.sc)
    import kcache                                          # a second context in this process: drop the first one's
    kcache.new_context(ops)                                # compiled energy-row / multigrid kernels (kcache.py)
    cx = Ctx16()
    cx.case_name, cx.N, cx.S, cx.ops = name, N, S, ops
    cx.gas = (ops.sc.g, ops.sc.R)
    cx.S6 = S6
    cx.norm_weights = S6.Norm(u0).w
    cx.lambda_max = lam
    cx.recon_info = {"flag": {"class": L17.UPW, "dr": [0.1, 0.6, 0.3], "limiters": S.lane_limiters},
                     "setup_original": recon_original}
    cx.info = {"name": CASES16[name]["name"], "N": N, "h_rk3": S.h_rk3, "t0": S.t, "lambda_max": lam,
               "dx": [float(x) for x in ops.sc.dx], "kappa": ops.sc.kappa_src,
               "declared": "initial condition at t = 0; h = 0.9 * 2.51 / |lambda_max| (power iteration); no heater"}
    return cx


def smax_fn(cx):
    """the acoustic speed bound max(c + |v|) (e31 make_smax)"""
    import jax
    import jax.numpy as jnp
    g = float(cx.gas[0])

    def smax(u):
        rho = u[0]
        vv = u[1:4] / rho
        v2 = jnp.sum(vv * vv, axis=0)
        p = (g - 1.0) * (u[4] - 0.5 * rho * v2)
        c = jnp.sqrt(jnp.where(p > 0, g * p / rho, jnp.nan))
        return jnp.max(c + jnp.sqrt(v2))
    return jax.jit(smax)


# ------------------------------------------------------------------------------------------------ resampled contexts
def resample_state(u, N, gamma, floor_frac=0.5):
    """Fourier resampling of a periodic conservative state (5, n, n, n) to (5, N, N, N): the modes |k_d| < min(n, N)/2 are
    copied (the Nyquist plane dropped), amplitudes rescaled by (N/n)^3.  Positivity: density and pressure are clipped to
    floor_frac x their minima in the source state (the velocity kept, the energy rebuilt); returns (u_N, n_clipped).
    Used ONLY to build price states at another N: the price of a call does not depend on the values, the solves are
    priced per iteration."""
    import numpy as np
    a = np.asarray(u, dtype=np.float64)
    n = a.shape[-1]
    m = min(n, int(N))
    A = np.fft.fftn(a, axes=(1, 2, 3))
    src = list(range(0, m // 2)) + list(range(n - m // 2 + 1, n))
    dst = list(range(0, m // 2)) + list(range(int(N) - m // 2 + 1, int(N)))
    B = np.zeros((a.shape[0], N, N, N), dtype=complex)
    B[np.ix_(range(a.shape[0]), dst, dst, dst)] = A[np.ix_(range(a.shape[0]), src, src, src)]
    out = np.real(np.fft.ifftn(B, axes=(1, 2, 3))) * (float(N) / n) ** 3

    def prim(x):
        rho = x[0]
        vel = x[1:4] / rho
        p = (gamma - 1.0) * (x[4] - 0.5 * rho * np.sum(vel * vel, axis=0))
        return rho, vel, p
    rho0, _, p0 = prim(a)
    rho, vel, p = prim(out)
    rmin, pmin = floor_frac * rho0.min(), floor_frac * p0.min()
    bad = (rho < rmin) | (p < pmin) | ~np.isfinite(p)
    nclip = int(bad.sum())
    if nclip:
        rho = np.where(rho < rmin, rmin, rho)
        vel = np.where(np.isfinite(vel), vel, 0.0)
        p = np.where((p < pmin) | ~np.isfinite(p), pmin, p)
        out = np.concatenate([rho[None], rho[None] * vel, (p / (gamma - 1.0) + 0.5 * rho * np.sum(vel * vel, axis=0))[None]])
    return out, nclip


def context_at(cx, uN, N):
    """the case context of `cx` rebuilt at N cells per axis around the state uN (same case and numerical setups, the
    case's t and h_RK3, linear upwind-5 as the source context's): a shallow copy of cx.S with the case's cells set to N,
    new operators (e6_core.Ops), the stale-kernel guard called.  Works for every state class that builds its residual
    from (case, num, t, h_rk3) (the E31 LinState and ctx16's State16)."""
    import copy as _copy
    _paths()                                  # E6 code dir on sys.path, as for the 16^3 contexts (ORCD job 26623829 stage
    import e6_core as C                       # 3: "No module named e6_scheme" when the source context was an E31 one)
    import e6_scheme as S6
    import jax.numpy as jnp
    S = _copy.copy(cx.S)
    S.case = _copy.deepcopy(cx.S.case)
    for ax in ("x", "y", "z"):
        S.case["domain"][ax]["cells"] = int(N)
    S.grid = int(N)
    S.u = jnp.asarray(uN)
    ops = C.Ops(S)
    assert ops.sc is not None, ops.scalar_error
    C.install_temperature_jvp(ops.sc)
    import kcache
    kcache.new_context(ops)
    out = Ctx16()
    out.case_name, out.N, out.S, out.ops = getattr(cx, "case_name", "resampled"), int(N), S, ops
    out.gas = (ops.sc.g, ops.sc.R)
    out.S6 = S6
    out.norm_weights = S6.Norm(S.u).w
    out.recon_info = getattr(cx, "recon_info", None)
    out.info = {"N": int(N), "h_rk3": S.h_rk3, "t0": S.t, "dx": [float(x) for x in ops.sc.dx],
                "declared": "state Fourier-resampled from the source context's state (price state only)"}
    return out
