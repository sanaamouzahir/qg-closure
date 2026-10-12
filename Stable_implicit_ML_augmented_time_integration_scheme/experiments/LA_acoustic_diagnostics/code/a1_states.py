"""L-A1 states: develop the P3 Taylor-Green IC with JAX-Fluids RK3 (linear weights, lane numerics; E29 e29_jxf imported
READ-ONLY) to t0 = 1.20, cached in THIS study's results/A1/states (E29's STATES / scratch paths are redirected here, so
nothing is written in E29).  Then record: h_RK3, the acoustic CFL of h_RK3, |x|_max of the heat Jacobian (power
iteration on the step's exact heat JVP, dt = h_RK3), and the stiffness ratio |x_k|/|B_k| at the critical mode from the
mean coefficients (3D symbols: sigma2 summed over directions, s6 for B; critical mode = |B_k| = 2 at CFL 2 along a
coordinate axis and along the diagonal).
Usage: python a1_states.py N kappa_scale [verify]   (verify: also compare with E29's cached state of the same name)"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LA_DIR = os.path.dirname(HERE)
EXP = os.path.dirname(LA_DIR)
sys.path.insert(0, os.path.join(EXP, "E29_acoustic_factor_3D", "code"))
import numpy as np  # noqa: E402
import e29_jxf as JX  # noqa: E402

OUT = os.path.join(LA_DIR, "results", "A1", "states")
os.makedirs(OUT, exist_ok=True)
E29_STATES = JX.STATES
JX.STATES = OUT
JX.SCR = os.path.join(LA_DIR, "results", "A1", "jxf_scratch")
os.makedirs(JX.SCR, exist_ok=True)

GAM, RG = 5.0 / 3.0, 0.6
CV = RG / (GAM - 1)


def s6(th):
    return (45 * np.sin(th) - 9 * np.sin(2 * th) + np.sin(3 * th)) / 30.0


def sig2_1d(th, dx):
    G = -(np.sin(th / 2) / 6.0) * (27 * np.sin(th / 2) - np.sin(1.5 * th))
    return -G / dx ** 2


def ratio_at_cfl(N, kap_bar, rho_bar, cbar_plus_u, smax, cfl=2.0):
    """|x_k|/|B_k| at the mode with |B_k| = 2 (mean-state central-6 symbol, dt = cfl dx / smax), axis and diagonal."""
    dx = 1.0 / N
    dt = cfl * dx / smax
    out = {}
    th = np.linspace(1e-6, np.pi, 200001)
    for lab, nd in (("axis", 1), ("diag", 3)):
        B = dt * cbar_plus_u * np.sqrt(nd) * s6(th) / dx
        i = np.argmax(B >= 2.0)
        if B[i] < 2.0:
            out[lab] = None
            continue
        x = dt * kap_bar * nd * sig2_1d(th[i], dx) / (rho_bar * CV)
        out[lab] = {"theta": float(th[i]), "k_index": float(th[i] * N / (2 * np.pi)), "x": float(x), "ratio": float(x / 2.0)}
    return out


def main():
    N, ks = int(sys.argv[1]), float(sys.argv[2])
    t0 = time.perf_counter()
    S = JX.developed_state("TGV", N, ks)
    wall = time.perf_counter() - t0
    u = np.asarray(S.u)
    rho = u[0]
    vel = u[1:4] / rho
    p = (GAM - 1) * (u[4] - 0.5 * rho * np.sum(vel ** 2, axis=0))
    c = np.sqrt(GAM * p / rho)
    smax = float(np.max(np.sqrt(np.sum(vel ** 2, axis=0)) + c))
    T = p / (RG * rho)
    kap0 = 0.05 * ks
    rb, pb = float(rho.mean()), float(p.mean())
    ub = [float(v.mean()) for v in vel]
    Tb = pb / (RG * rb)
    cb = np.sqrt(GAM * pb / rb)
    rec = {"N": N, "kappa_scale": ks, "kappa0": kap0, "t": S.t, "h_rk3": S.h_rk3, "wall_s": wall,
           "acoustic_cfl_of_h": S.h_rk3 * smax * N, "smax": smax, "mean": {"rho": rb, "u": ub, "p": pb, "T": Tb},
           "c_bar": float(cb), "T_range": [float(T.min()), float(T.max())],
           "kappa_ratio": float((T.max() / T.min()) ** 3), "u_over_c_max": float(np.max(np.sqrt(np.sum(vel ** 2, axis=0)) / c))}
    kb = kap0 * Tb ** 3
    rec["ratio_meancoef"] = {str(cfl): ratio_at_cfl(N, kb, rb, cb + float(np.linalg.norm(ub)), smax, cfl)
                             for cfl in (1, 2, 3, 4)}
    # |x|_max (power estimate) of dt L, dt = h_RK3 and per CFL, with the production exact heat JVP
    try:   # E29 Step29.heat_xmax convention: power iteration of the exact heat JVP (ops._jG) on the energy row
        import jax.numpy as jnp
        ops = JX.make_ops(S)
        un = jnp.asarray(u)
        sc = ops.sc
        kf = sc.kappa_faces(sc.temperature(un))
        dg = float(jnp.max(jnp.abs(sc.diagK(kf) / (un[0] * sc.cv))))
        v = jnp.zeros_like(un).at[4].set(jnp.asarray(np.random.default_rng(1).standard_normal(un.shape[1:])))
        lam = 0.0
        for _ in range(40):
            y = ops._jG(un, v)
            y = jnp.zeros_like(y).at[4].set(y[4])
            lam = float(jnp.linalg.norm(y) / jnp.linalg.norm(v))
            v = y / jnp.linalg.norm(y)
        rec["lambda_heat_max_power"] = lam
        rec["x_max_at_h"] = lam * S.h_rk3
        rec["x_max_per_cfl"] = {str(c_): lam * c_ / (smax * N) for c_ in (1, 2, 3, 4)}
        rec["x_max_stencil_per_cfl"] = {str(c_): dg * 56.0 / 27.0 * c_ / (smax * N) for c_ in (1, 2, 3, 4)}
    except Exception as e:  # noqa
        import traceback
        traceback.print_exc()
        rec["power_error"] = repr(e)
    if len(sys.argv) > 3:
        fn = os.path.join(E29_STATES, "TGV_%d_ks%g_t1.2.npz" % (N, ks))
        d = np.load(fn)
        rec["verify_vs_E29"] = {"t_E29": float(d["t"]), "h_E29": float(d["h_rk3"]),
                                "max_rel_diff": float(np.max(np.abs(d["u"] - u)) / np.max(np.abs(d["u"])))}
    json.dump(rec, open(os.path.join(OUT, "TGV_%d_ks%g_info.json" % (N, ks)), "w"), indent=1)
    print(json.dumps(rec, indent=1), flush=True)


if __name__ == "__main__":
    main()
