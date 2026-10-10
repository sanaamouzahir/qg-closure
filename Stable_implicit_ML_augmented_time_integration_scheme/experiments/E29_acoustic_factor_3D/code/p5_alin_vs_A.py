"""E29 diagnosis: how close is A_lin to the production chord A at a given CFL?  |(A - A_lin) v| / |A v| for v = smooth,
white, G0 (step-1 right side), and the same for the pieces: |dt(J - L)v - B v|/|dt(J-L)v|.  Also |A v| vs |v| scale.
Usage: python p5_alin_vs_A.py CASE N KS "cfl,cfl" """
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); E29 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e29_step as ST, e29_jxf as JX, e29_ops as O
import jax, jax.numpy as jnp
case, N, ks = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
S = JX.developed_state(case, N, ks); ops = JX.make_ops(S); cx = ST.Cx(S, ops); ws = ST.WeightSet.from_env()
cfl_h, vmax = ST.acoustic_cfl(cx.gas, S.u, S.h_rk3)
rng = np.random.default_rng(5)
for cfl in [float(x) for x in sys.argv[4].split(",")]:
    M = cfl / cfl_h; dt = M * S.h_rk3
    ns = int(math.ceil(M - 1e-12)); un = ST.rk3(ops, S.u, dt / ns, ns); fn, fn1 = ops._f(un), ops._f(S.u)
    e = ST.S8.EPS_C * (1.0 + ST.S6.f_(ST.S6._n2(un))) / ST.S6.f_(ST.S6._n2(fn))
    hist = {"un": un, "un1": S.u, "fn": fn, "fn1": fn1, "Jfn": (ops._f(un + e * fn) - fn) / e}
    st = ST.Step29(cx, hist, dt, ws, "TGV" if case == "TGV" else "Q1a"); ops.un = un
    setup = ST.isolated_setup(st)
    mh = ST.heat_block_class()(ops, un, dt, 1e-3)
    pc = ST.AcPrec(st, mh, "AC", k=2)
    w = st.norm.w
    x = (np.arange(N) + 0.5) / N; X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    sc = np.asarray(jnp.max(jnp.abs(un.reshape(5, -1)), axis=1)).reshape(5, 1, 1, 1)
    vs = {"smooth": jnp.asarray(sc * np.stack([np.sin(2*np.pi*(X+Y)+k)*np.cos(2*np.pi*Z) for k in range(5)])),
          "white": jnp.asarray(sc * rng.standard_normal(un.shape)), "G0": setup["G0"]}
    for nm, v in vs.items():
        Av = st.A(v); Alv = pc.alin(v)
        Jv = st.jfd_n(v); h1 = dt * (Jv - st.L(v)); Bv = pc.alin.__closure__ if False else None
        Bv = dt * pc.Llin(v)
        r = {"cfl": cfl, "M": M, "v": nm, "A_vs_Alin": float(jnp.linalg.norm((Av - Alv) * w) / jnp.linalg.norm(Av * w)),
             "B_vs_dtJmL": float(jnp.linalg.norm((h1 - Bv) * w) / jnp.linalg.norm(h1 * w)),
             "Av_over_v": float(jnp.linalg.norm(Av * w) / jnp.linalg.norm(v * w)), "g0": setup["g0"]}
        Lv = st.L(v); Jlv = Lv + pc.Llin(v)
        JJv = st.jfd_n(Jv); h2 = JJv - st.L(Jv)
        r["h2_vs_lin"] = float(jnp.linalg.norm((h2 - pc.Llin(Jlv)) * w) / jnp.linalg.norm(h2 * w))
        r["op_mismatch_on_Jv"] = float(jnp.linalg.norm((h2 - pc.Llin(Jv)) * w) / jnp.linalg.norm(h2 * w))
        r["Jv_vs_Jlinv"] = float(jnp.linalg.norm((Jv - Jlv) * w) / jnp.linalg.norm(Jv * w))
        r["Lv_over_Jv"] = float(jnp.linalg.norm(Lv * w) / jnp.linalg.norm(Jv * w))
        r["dt2h2_over_Av"] = float(dt * dt * jnp.linalg.norm(h2 * w) / jnp.linalg.norm(Av * w))
        r["Ev_over_Av"] = float(jnp.linalg.norm(O.polymat(ws.E, lambda q: dt * st.L(q), v) * w) / jnp.linalg.norm(Av * w))
        print(json.dumps(r), flush=True)
