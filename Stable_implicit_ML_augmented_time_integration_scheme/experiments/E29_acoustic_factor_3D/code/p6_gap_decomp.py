"""E29 decomposition of the gap between L_lin and the linear part of J on a developed state (coordinator 2026-10-09).
Telescoping chain of convective Jacobians, each the EXACT jvp at u_n of a flux-divergence residual, one change per link:
  J0  real JAX-Fluids residual, term set C minus heat (jvp)  [= the operator L_lin should match]
  J1  real, convective only (term set A), limiters on   (J0 - J1 - J_visc measures additivity; J_visc exact in L_lin)
  J2  real, convective only, positivity limiters OFF
  J3  replica: primitive-variable linear upwind-5 reconstruction + HLLC with Einfeldt speeds (JAX-Fluids formulas)
  J4  replica with the Roe flux 1/2(F_L + F_R) - 1/2 |A_roe(U_L, U_R)| (U_R - U_L)          [(i) HLLC vs Roe]
  J5  replica Roe with |A| FROZEN at the base state's face Roe average (no d|A|/du)              [(ii) frozen |A|]
  J6  replica frozen Roe with CONSERVED-variable reconstruction                                   [(iii) recon variable]
  J7  L_conv (cell-centred: -D6(A v) + delta6(|A| v)/(60 dx), cell |A|)                          [(iii') placement]
Reported per link: |J_k v - J_{k+1} v| / |J0 v|, for v smooth / white / step-1 right side shape; and the total.
Usage: python p6_gap_decomp.py CASE N [KS]  -> results/P6/gap_<CASE>_<N>.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E29 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e29_jxf as JX  # noqa: E402
import e29_ops as O  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

UP5 = (2.0, -13.0, 47.0, 27.0, -3.0)          # left state at i+1/2 from w_{i-2..i+2} (linear weights 1/10, 6/10, 3/10)


def face_LR(w, ax):
    """Left / right linear upwind-5 states at faces i+1/2 (index i), periodic."""
    sh = lambda k: jnp.roll(w, -k, ax)  # noqa: E731
    L = sum(c * sh(k) for c, k in zip(UP5, (-2, -1, 0, 1, 2))) / 60.0
    R = sum(c * sh(k) for c, k in zip(UP5, (3, 2, 1, 0, -1))) / 60.0
    return L, R


class Replica:
    def __init__(self, gas, dx, flux="hllc", recon="prim", ubase=None):
        self.g, self.dx, self.flux, self.recon = gas.gamma, dx, flux, recon
        self.gas = gas
        self.ubase = ubase

    def prim(self, u):
        rho, vel, p = self.gas.prim(u)
        return jnp.stack([rho, vel[0], vel[1], vel[2], p])

    def cons(self, w):
        rho, p = w[0], w[4]
        v = w[1:4]
        return jnp.stack([rho, rho * v[0], rho * v[1], rho * v[2], p / (self.g - 1) + 0.5 * rho * jnp.sum(v * v, axis=0)])

    def F(self, U, W, d):
        rho, vel, p = W[0], W[1:4], W[4]
        Fx = jnp.stack([U[1 + d], U[1] * vel[d], U[2] * vel[d], U[3] * vel[d], (U[4] + p) * vel[d]])
        return Fx.at[1 + d].add(p)

    def roe_abs(self, WL, WR, UL, UR, d, dU):
        """|A_roe| dU at Roe-average states (eigen-decomposition free: quadratic in A_roe interpolating |lambda|)."""
        g = self.g
        sL, sR = jnp.sqrt(WL[0]), jnp.sqrt(WR[0])
        vb = (sL * WL[1:4] + sR * WR[1:4]) / (sL + sR)
        HL = (UL[4] + WL[4]) / WL[0]
        HR = (UR[4] + WR[4]) / WR[0]
        Hb = (sL * HL + sR * HR) / (sL + sR)
        cb = jnp.sqrt((g - 1) * (Hb - 0.5 * jnp.sum(vb * vb, axis=0)))
        rhob = sL * sR
        pb = rhob * cb * cb / g
        Ub = self.cons(jnp.stack([rhob, vb[0], vb[1], vb[2], pb]))
        Av = lambda x: jax.jvp(lambda q: O.Gas(g, self.gas.R).flux(q, d), (Ub,), (x,))[1]  # noqa: E731
        l1, l2, l3 = vb[d] - cb, vb[d], vb[d] + cb
        f1, f2, f3 = jnp.abs(l1), jnp.abs(l2), jnp.abs(l3)
        d12 = (f2 - f1) / (l2 - l1)
        d23 = (f3 - f2) / (l3 - l2)
        d123 = (d23 - d12) / (l3 - l1)
        c2 = d123
        c1 = d12 - d123 * (l1 + l2)
        c0 = f1 - d12 * l1 + d123 * l1 * l2
        a1 = Av(dU)
        return c0 * dU + c1 * a1 + c2 * Av(a1)

    def hllc(self, WL, WR, UL, UR, d):
        g = self.g
        uL, uR = WL[1 + d], WR[1 + d]
        aL, aR = jnp.sqrt(g * WL[4] / WL[0]), jnp.sqrt(g * WR[4] / WR[0])
        sL, sR = jnp.sqrt(WL[0]), jnp.sqrt(WR[0])
        one = 1.0 / (sL + sR)
        eta2 = 0.5 * sL * sR * one * one
        ub = (sL * uL + sR * uR) * one
        db = jnp.sqrt((sL * aL * aL + sR * aR * aR) * one + eta2 * (uR - uL) ** 2)
        SL = jnp.minimum(ub - db, uL - aL)
        SR = jnp.maximum(ub + db, uR + aR)
        rL, rR, pL, pR = WL[0], WR[0], WL[4], WR[4]
        Ss = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR))

        def star(W, U, S, side):
            pre = (S - W[1 + d]) / (S - Ss) * W[0]
            st = [pre, pre, pre, pre, pre * (U[4] / U[0] + (Ss - W[1 + d]) * (Ss + W[4] / W[0] / (S - W[1 + d])))]
            for i in range(3):
                st[1 + i] = st[1 + i] * (Ss if i == d else W[1 + i])
            Us = jnp.stack(st)
            Sk = jnp.minimum(S, 0.0) if side == "L" else jnp.maximum(S, 0.0)
            return self.F(U, W, d) + Sk * (Us - U)
        FL, FR = star(WL, UL, SL, "L"), star(WR, UR, SR, "R")
        return 0.5 * (1 + jnp.sign(Ss)) * FL + 0.5 * (1 - jnp.sign(Ss)) * FR

    def faces(self, u, d):
        ax = d + 1
        if self.recon == "prim":
            WL, WR = face_LR(self.prim(u), ax)
            UL, UR = self.cons(WL), self.cons(WR)
        else:
            UL, UR = face_LR(u, ax)
            WL, WR = self.prim(UL), self.prim(UR)
        return WL, WR, UL, UR

    def f(self, u):
        out = 0.0
        for d in range(3):
            ax = d + 1
            WL, WR, UL, UR = self.faces(u, d)
            if self.flux == "hllc":
                Fh = self.hllc(WL, WR, UL, UR, d)
            else:
                cen = 0.5 * (self.F(UL, WL, d) + self.F(UR, WR, d))
                if self.flux == "roe":
                    Fh = cen - 0.5 * self.roe_abs(WL, WR, UL, UR, d, UR - UL)
                else:                                     # 'roe_frozen': |A| at the BASE state's face Roe average
                    bWL, bWR, bUL, bUR = self.faces(self.ubase, d)
                    # positivity fallback (E29 2026-10-10, heaters): where a reconstructed BASE face state has rho <= 0
                    # or p <= 0 (linear upwind-5 overshoot at a cold/hot contact; the real f's interpolation limiter
                    # acts there), the frozen |A| uses the Roe average of the two adjacent CELL states instead.
                    # Identical wherever the face states are positive (every Taylor-Green face).
                    ub = self.ubase
                    cW = self.prim(ub)
                    ok = (bWL[0] > 0) & (bWR[0] > 0) & (bWL[4] > 0) & (bWR[4] > 0)
                    sel = lambda a, b: jnp.where(ok[None], a, b)  # noqa: E731
                    Fh = cen - 0.5 * self.roe_abs(sel(bWL, cW), sel(bWR, jnp.roll(cW, -1, ax)), sel(bUL, ub),
                                                  sel(bUR, jnp.roll(ub, -1, ax)), d, UR - UL)
            out = out - (Fh - jnp.roll(Fh, 1, ax)) / self.dx
        return out


def main():
    case, N = sys.argv[1], int(sys.argv[2])
    ks = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    S = JX.developed_state(case, N, ks)
    ops = JX.make_ops(S)
    g, Rg = JX.gas_of(S)
    gas = O.Gas(g, Rg)
    un = S.u
    dx = 1.0 / N
    RA = S.residual("A")
    jA = jax.jit(lambda u, v: jax.jvp(RA.f, (u,), (v,))[1])
    import e2_wrapper as E2W
    RAo = E2W.E2Residual(S.case, E2W.numerical_setup_for(S.num, "A", "off"), heater=False)
    RAo.set_point(S.t, S.h_rk3)
    jAo = jax.jit(lambda u, v: jax.jvp(RAo.f, (u,), (v,))[1])
    reps = {nm: Replica(gas, dx, fl, rc, ubase=un) for nm, fl, rc in
            (("J3_hllc_prim", "hllc", "prim"), ("J4_roe_prim", "roe", "prim"), ("J5_roefrozen_prim", "roe_frozen", "prim"),
             ("J6_roefrozen_cons", "roe_frozen", "cons"))}
    jrep = {nm: jax.jit(lambda u, v, r=r: jax.jvp(r.f, (u,), (v,))[1]) for nm, r in reps.items()}
    cl = O.ConvLin(gas, un, dx)
    conv = jax.jit(cl.apply_real)
    rng = np.random.default_rng(11)
    x = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    sc = np.asarray(jnp.max(jnp.abs(un.reshape(5, -1)), axis=1)).reshape(5, 1, 1, 1)
    dirs = {"smooth": sc * np.stack([np.sin(2 * np.pi * (X + 2 * Y) + k) * np.cos(2 * np.pi * Z * (k + 1)) for k in range(5)]),
            "white": sc * rng.standard_normal(un.shape)}
    # replica primal check
    out = {"case": case, "N": N, "ks": ks, "t": S.t, "primal_replica_vs_real_A_limiters_off":
           float(jnp.linalg.norm(reps["J3_hllc_prim"].f(un) - RAo.f(un)) / jnp.linalg.norm(RAo.f(un))), "dirs": {}}
    print("primal replica vs real (A, limiters off): %.2e" % out["primal_replica_vs_real_A_limiters_off"], flush=True)
    for nm, v in dirs.items():
        v = jnp.asarray(v)
        J0 = ops._jC(un, v) - ops._jG(un, v)
        chain = [("J0_real_C_minus_heat", J0), ("J1_real_A_plus_visc", jA(un, v) + ops._jV(un, v)),
                 ("J2_real_A_lim_off_plus_visc", jAo(un, v) + ops._jV(un, v))]
        for k, f in jrep.items():
            chain.append((k + "_plus_visc", f(un, v) + ops._jV(un, v)))
        chain.append(("J7_Lconv_plus_visc (= L_lin)", conv(v) + ops._jV(un, v)))
        n0 = float(jnp.linalg.norm(J0))
        rows = []
        for (a, Ja), (b, Jb) in zip(chain[:-1], chain[1:]):
            rows.append({"from": a, "to": b, "rel": float(jnp.linalg.norm(Ja - Jb)) / n0})
        rows.append({"from": chain[0][0], "to": chain[-1][0], "rel": float(jnp.linalg.norm(chain[0][1] - chain[-1][1])) / n0})
        out["dirs"][nm] = rows
        for r in rows:
            print("%-7s %-34s -> %-34s %.3e" % (nm, r["from"], r["to"], r["rel"]), flush=True)
    os.makedirs(os.path.join(E29, "results", "P6"), exist_ok=True)
    json.dump(out, open(os.path.join(E29, "results", "P6", "gap_%s_%d_ks%g.json" % (case, N, ks)), "w"), indent=1)


if __name__ == "__main__":
    main()
