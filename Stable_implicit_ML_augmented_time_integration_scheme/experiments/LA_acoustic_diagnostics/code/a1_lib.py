"""L-A1 3D library (Taylor-Green copies).  E29 code imported READ-ONLY (e29_jxf, e29_step, e29_ops); E29's state /
scratch paths are redirected into this study before any call, so nothing is written in E29.

setup(N, ks, cfl, wname) -> ctx: state S (cached developed state in results/A1/states), ops, Step29 st at the step's
  u_n (RK3 start interval of ceil(M) substeps, E29 convention, M = cfl / CFL(h_RK3)), isolated setup (predictor, G0),
  weights from E27 sets (pe_pfloor | pe_run).
Arms (exact inner solves, tau 1e-10, so Ritz values describe operators):
  'H'  heat-only block in TEMPERATURE form (E29 AcPrec form 'HT', k = 1, heat='T', heat CG 1e-10)
  'P'  the product mu0(B_P)^-1 M_heat^-1, B_P heat-consistent at rest, central-6 (E29 'AC', k = 1, bp 'c6', COCG 1e-10)
  'P2' declared diagnostic (from L-A5): B_P boosted to the local velocity (E29 bp 'f2k' = E28 F2 boost + candidate-(a)
       dissipation; NB two differences from 'c6': boost AND the (a) dissipation - E29's only boosted operator)
  'X'  per-mode exact inverse at the mean state: F^-1 Ahat(Ubar, k)^-1 F (optional arm), Ahat from the code's own
       Jacobians at the uniform mean state (JVP columns of a delta = exact circulant symbols)
Operator for the run side: A v = A8w(ws, L, dt, v, Jv, J(Jv)) with EXACT JVPs J = ops._jC(u_n, .) (labelled; the
production chord uses FD products, used only for the GCRO counts)."""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LA_DIR = os.path.dirname(HERE)
EXP = os.path.dirname(LA_DIR)
sys.path.insert(0, os.path.join(EXP, "E29_acoustic_factor_3D", "code"))
import numpy as np  # noqa: E402
import e29_jxf as JX  # noqa: E402

JX.STATES = os.path.join(LA_DIR, "results", "A1", "states")
JX.SCR = os.path.join(LA_DIR, "results", "A1", "jxf_scratch")
os.makedirs(JX.SCR, exist_ok=True)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import e29_step as ST  # noqa: E402
import e29_ops as O  # noqa: E402
from e28_weights import WeightSet, polyval_asc  # noqa: E402

SETS = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets")
RES = os.path.join(LA_DIR, "results", "A1")
B_EDGES = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, np.inf])
B_LABELS = ["[0,0.5)", "[0.5,1)", "[1,2)", "[2,3)", "[3,4)", "[4,6)", "[6,8)", "[8,inf)"]


def weights(name):
    return WeightSet.from_json(os.path.join(SETS, name + ".json"))


def band_of_B(B):
    return np.clip(np.searchsorted(B_EDGES, np.asarray(B), side="right") - 1, 0, 7)


def variant_state(S, variant, gas):
    """One-change state variants of the developed state (spec L-A2 section 1):
      'base'      the developed state itself
      'zerovel'   velocity set to zero, rho and p kept (E = p/(gamma-1))
      'rip<a>'    uniform rho = mean rho, p = mean p (no TGV field), plus a pure velocity ripple of amplitude a * c_bar
                  with the Taylor-Green shape (sin x cos y cos z, -cos x sin y cos z, 0), x = 2 pi X; a = 0, 1e-3, 1e-2"""
    u = jnp.asarray(S.u)
    if variant == "base":
        return u
    rho, vel, p = gas.prim(u)
    g = gas.gamma
    if variant == "zerovel":
        z = jnp.zeros_like(rho)
        return jnp.stack([rho, z, z, z, p / (g - 1)])
    if variant.startswith("rip"):
        a = float(variant[3:])
        N = u.shape[1]
        rb, pb = float(jnp.mean(rho)), float(jnp.mean(p))
        cb = math.sqrt(g * pb / rb)
        x = (jnp.arange(N) + 0.5) / N * 2 * math.pi
        X, Y, Z = jnp.meshgrid(x, x, x, indexing="ij")
        ux = a * cb * jnp.sin(X) * jnp.cos(Y) * jnp.cos(Z)
        uy = -a * cb * jnp.cos(X) * jnp.sin(Y) * jnp.cos(Z)
        one = jnp.ones_like(X)
        return jnp.stack([rb * one, rb * ux, rb * uy, 0 * one, pb / (g - 1) * one + 0.5 * rb * (ux ** 2 + uy ** 2)])
    raise ValueError(variant)


def setup(N, ks, cfl, wname="pe_pfloor", light=False, variant="base"):
    ws = weights(wname)
    own = os.path.join(RES, "states", "TGV_%d_ks%g_t1.2.npz" % (N, ks))
    e29 = os.path.join(EXP, "E29_acoustic_factor_3D", "results", "states", "TGV_%d_ks%g_t1.2.npz" % (N, ks))
    if not os.path.exists(own) and os.path.exists(e29):    # one copy rule: read E29's identical copy (read-only)
        JX.STATES = os.path.dirname(e29)
    S = JX.developed_state("TGV", N, ks)
    JX.STATES = os.path.join(RES, "states")
    ops = JX.make_ops(S)
    cx = ST.Cx(S, ops)
    u0 = variant_state(S, variant, O.Gas(*cx.gas))
    cfl_h, vmax = ST.acoustic_cfl(cx.gas, S.u, S.h_rk3)    # dt (M) from the BASE state for every variant: one change
    M = cfl / cfl_h
    dt = M * S.h_rk3
    ns = int(math.ceil(M - 1e-12))
    un = ST.rk3(ops, u0, dt / ns, ns)
    fn, fn1 = ops._f(un), ops._f(u0)
    e = ST.S8.EPS_C * (1.0 + ST.S6.f_(ST.S6._n2(un))) / ST.S6.f_(ST.S6._n2(fn))
    hist = {"un": un, "un1": u0, "fn": fn, "fn1": fn1, "Jfn": (ops._f(un + e * fn) - fn) / e}
    st = ST.Step29(cx, hist, dt, ws, "TGV")
    ops.un = un
    su = None if light else ST.isolated_setup(st)
    gas = O.Gas(*cx.gas)
    rho, vel, p = gas.prim(un)
    smax = float(jnp.max(jnp.sqrt(gas.gamma * p / rho) + jnp.sqrt(jnp.sum(vel ** 2, axis=0))))
    return {"variant": variant, "N": N, "ks": ks, "cfl": cfl, "M": M, "dt": dt, "ns": ns, "S": S, "ops": ops, "cx": cx, "st": st, "su": su,
            "ws": ws, "wname": wname, "un": un, "gas": gas, "smax": smax, "w": st.norm.w}


def A_exact(ctx):
    st, ws, dt, ops, un = ctx["st"], ctx["ws"], ctx["dt"], ctx["ops"], ctx["un"]
    L = lambda v: ops._jG(un, v)  # noqa
    J = lambda v: ops._jC(un, v)  # noqa

    def A(v):
        Jv = J(v)
        return ST.A8w(ws, L, dt, v, Jv, J(Jv))
    return A


# ------------------------------------------------------------------------------------------------ symbols
def mean_uniform(un, gas):
    rho, vel, p = gas.prim(un)
    rb, pb = float(jnp.mean(rho)), float(jnp.mean(p))
    ub = [float(jnp.mean(v)) for v in vel]
    N = un.shape[1]
    one = jnp.ones((N, N, N))
    E = pb / (gas.gamma - 1) + 0.5 * rb * sum(x * x for x in ub)
    Ub = jnp.stack([rb * one, rb * ub[0] * one, rb * ub[1] * one, rb * ub[2] * one, E * one])
    return Ub, (rb, ub, pb)


def circ_symbol(apply, N):
    """(N^3, 5, 5) symbol of a translation-invariant linear operator from its response to deltas at the origin."""
    Sy = np.zeros((N, N, N, 5, 5), complex)
    for b in range(5):
        e = jnp.zeros((5, N, N, N)).at[b, 0, 0, 0].set(1.0)
        col = np.asarray(apply(e))
        Sy[..., :, b] = np.moveaxis(np.fft.fftn(col, axes=(1, 2, 3)), 0, -1)
    return Sy.reshape(-1, 5, 5)


def sym_poly(cs, Xh):
    I = np.broadcast_to(np.eye(5), Xh.shape).astype(complex)
    acc = cs[-1] * I
    for c in cs[-2::-1]:
        acc = Xh @ acc + c * I
    return acc


def symbols(ctx):
    """Ahat, Ehat, Bhat_P at the uniform mean state of u_n; per-mode |B_k| (exact wavenumber), x_k (heat eigenvalue)."""
    N, dt, ops, gas, ws = ctx["N"], ctx["dt"], ctx["ops"], ctx["gas"], ctx["ws"]
    Ub, (rb, ub, pb) = mean_uniform(ctx["un"], gas)
    dx = 1.0 / N
    Jh = circ_symbol(lambda v: ops._jC(Ub, v), N)
    Lh = circ_symbol(lambda v: ops._jG(Ub, v), N)
    Xh, Kh = dt * Lh, dt * (Jh - Lh)
    E, W1, Wd = (sym_poly(c, Xh) for c in (ws.E, ws.Wnp1, ws.Wd))
    Ah = E - W1 @ Kh - Wd @ Kh @ (Xh + Kh)
    # L-A2 section 4 control (one change): the weights W = EW/E replaced by their x = 0 values, EW(xh) -> E(xh) W(0)
    Ah0 = E - ws.Wnp1[0] * (E @ Kh) - ws.Wd[0] * (E @ Kh @ (Xh + Kh))
    sc = ops.sc
    kf = sc.kappa_faces(sc.temperature(Ub))
    diagLEE = sc.diagK(kf) / (Ub[0] * sc.cv)
    ac = O.AcRest(gas, Ub, dx, dt, diagLEE=diagLEE)
    Bh = circ_symbol(ac.apply, N)
    n = np.fft.fftfreq(N) * N
    nx, ny, nz = np.meshgrid(n, n, n, indexing="ij")
    kab = 2 * np.pi * np.sqrt(nx ** 2 + ny ** 2 + nz ** 2).ravel()
    kinf = np.maximum(np.maximum(np.abs(nx), np.abs(ny)), np.abs(nz)).ravel().astype(int)
    Bk = dt * ctx["smax"] * kab
    th = 2 * np.pi * np.stack([nx, ny, nz]) / N
    s6 = (45 * np.sin(th) - 9 * np.sin(2 * th) + np.sin(3 * th)) / 30.0
    Bs6 = (dt * ctx["smax"] * np.sqrt(np.sum(s6 ** 2, axis=0)) * N).ravel()   # central-6 acoustic symbol, (c+|u|)_max
    # heat eigenvalue of the mode = the single nonzero eigenvalue of Xh (rank one): trace
    xk = np.real(np.trace(Xh, axis1=1, axis2=2))
    return {"Ah": Ah, "Ah0": Ah0, "Eh": E, "Bh": Bh, "Kh": Kh, "Xh": Xh, "Bk": Bk, "Bs6": Bs6, "kinf": kinf, "xk": xk, "Ub": Ub,
            "mean": (rb, ub, pb), "w_mean_BP": float(jnp.mean(ac.w))}


def X_apply(Ainv, N):
    """v -> real(F^-1 Ahat^-1 F v), Ainv (N^3, 5, 5)."""
    Ai = jnp.asarray(Ainv.reshape(N, N, N, 5, 5))

    @jax.jit
    def f(v):
        vh = jnp.fft.fftn(v, axes=(1, 2, 3))
        zh = jnp.einsum("xyzab,bxyz->axyz", Ai, vh)
        return jnp.real(jnp.fft.ifftn(zh, axes=(1, 2, 3)))
    return f


def band_energy(v, bands_k, w):
    vh = np.fft.fftn(np.asarray(v * w), axes=(1, 2, 3))
    e = np.sum(np.abs(vh) ** 2, axis=0).ravel()
    out = np.array([e[bands_k == j].sum() for j in range(8)])
    return out / out.sum()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o
