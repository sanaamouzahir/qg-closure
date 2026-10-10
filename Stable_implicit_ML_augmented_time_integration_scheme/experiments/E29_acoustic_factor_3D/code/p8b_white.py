"""E29: why does GMRES on A_lin P^-1 make no progress on a white-noise right side at CFL 8?  Per-field norms of v,
P^-1 v, A_lin P^-1 v and the pieces of A_lin (E(x)z, EW1(x)Bz, EWd(x)B(xz + Bz)) in the scaled space."""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e29_step as ST, e29_jxf as JX, e29_ops as O
import jax.numpy as jnp
cfl = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
S = JX.developed_state("TGV", 16, 1.0); ops = JX.make_ops(S); cx = ST.Cx(S, ops); ws = ST.WeightSet.from_env()
cfl_h, vmax = ST.acoustic_cfl(cx.gas, S.u, S.h_rk3); M = cfl / cfl_h; dt = M * S.h_rk3
ns = int(math.ceil(M - 1e-12)); un = ST.rk3(ops, S.u, dt / ns, ns); fn, fn1 = ops._f(un), ops._f(S.u)
e = ST.S8.EPS_C * (1.0 + ST.S6.f_(ST.S6._n2(un))) / ST.S6.f_(ST.S6._n2(fn))
st = ST.Step29(cx, {"un": un, "un1": S.u, "fn": fn, "fn1": fn1, "Jfn": (ops._f(un + e * fn) - fn) / e}, dt, ws, "TGV"); ops.un = un
w = st.norm.w
mh = ST.heat_block_class()(ops, un, dt, 1e-10)
pc = ST.AcPrec(st, mh, "AC", k=1, tau_cg=1e-10, tau_ac=1e-10, llin="face")
rng = np.random.default_rng(3)
fn_ = lambda x: ["%.2e" % float(jnp.linalg.norm(x[i])) for i in range(5)]
for name, vs in (("white", jnp.asarray(rng.standard_normal(un.shape))),):
    v = vs / w
    h = mh.apply(v); z = pc.Pinv(v)
    X = lambda q: dt * st.L(q)
    Bz = dt * pc.Llin(z); t = dt * pc.Llin(X(z) + Bz)
    Ez = O.polymat(ws.E, X, z); W1 = O.polymat(ws.Wnp1, X, Bz); Wd = O.polymat(ws.Wd, X, t)
    r = Ez - W1 - Wd
    print("scaled per-field norms (rho, mx, my, mz, E)")
    for lab, q in (("v", v), ("heat^-1 v", h), ("P^-1 v", z), ("E(x)z", Ez), ("EW1 B z", W1), ("EWd B(x+B) z", Wd), ("A_lin P^-1 v", r)):
        print("%-14s %s" % (lab, fn_(q * w)))
    print("Rayleigh <v, A P v>/<v,v> = %.3e ; |A P v|/|v| = %.3e" % (float(jnp.vdot(vs, r * w) / jnp.vdot(vs, vs)), float(jnp.linalg.norm(r * w) / jnp.linalg.norm(vs))))
    print("heat-only: |A_lin H v|/|v| = %.3e, Rayleigh %.3e" % (float(jnp.linalg.norm(pc.alin(h) * w) / jnp.linalg.norm(vs)), float(jnp.vdot(vs, pc.alin(h) * w) / jnp.vdot(vs, vs))))
# direct heat-block check: E(x) M_heat^-1 v ~ v ?  and (I - gamma dt L_k) per factor
Eh = O.polymat(ws.E, X, h)
print("E(x) H v vs v (scaled per field):", fn_((Eh - v) * w), " |v|:", fn_(v * w))
print("max |x| proxy: |X v|/|v| per field", fn_(X(v) * w))
sc = ops.sc
Tn = sc.temperature(un); kf = sc.kappa_faces(Tn)
print("kappa faces mean %.3e  T mean %.3e  diagK/(rho cv) mean %.3e  dt %.3e gamma %.4f" % (float(jnp.mean(kf[0])), float(jnp.mean(Tn)), float(jnp.mean(jnp.abs(sc.diagK(kf) / (un[0] * sc.cv)))), dt, ST.S6.GAMMA))
print("mh.log last:", mh.log[-1] if mh.log else None)
for lab, mask in (("E-noise only", [0, 0, 0, 0, 1]), ("rho-noise only", [1, 0, 0, 0, 0]), ("m-noise only", [0, 1, 1, 1, 0])):
    mk = jnp.asarray(mask, dtype=float).reshape(5, 1, 1, 1)
    vv = v * mk
    hv = mh.apply(vv)
    r = O.polymat(ws.E, X, hv) - vv
    print("%-16s |E(x)Hv - v|/|v| = %.3e  per field %s" % (lab, float(jnp.linalg.norm(r * w) / jnp.linalg.norm(vv * w)), fn_(r * w)))

pcT = ST.AcPrec(st, mh, "AC", k=1, tau_cg=1e-10, tau_ac=1e-10, llin="face", heat="T")
for lab, mask in (("T-form E-noise", [0, 0, 0, 0, 1]), ("T-form rho-noise", [1, 0, 0, 0, 0]), ("T-form m-noise", [0, 1, 1, 1, 0]), ("T-form all", [1, 1, 1, 1, 1])):
    mk = jnp.asarray(mask, dtype=float).reshape(5, 1, 1, 1)
    vv = v * mk
    hv = pcT.heat(vv)
    r = O.polymat(ws.E, X, hv) - vv
    print("%-16s |E(x)Hv - v|/|v| = %.3e" % (lab, float(jnp.linalg.norm(r * w) / jnp.linalg.norm(vv * w))))
