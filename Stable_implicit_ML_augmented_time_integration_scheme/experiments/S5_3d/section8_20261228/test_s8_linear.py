"""test_s8_linear.py -- L_mu and L_lambda0 + L_mu (s8_linear.py) on the REAL modules (JAX-Fluids residual, e6_core.Ops,
rhs/jaxfluids_heat L3D) at laptop scale: the ctx16 Taylor-Green context (P3 case TGV kappa 0.05 T^3) at N^3 cells, with mu
raised in memory (set_transport) so the viscous term is not negligible.  CPU, float64.  Wiring / correctness only; the
walls are laptop walls (c_k ratios indicative, the ORCD values come from the Stage-2 calibration on the L40S).
    python -B test_s8_linear.py [N] [mu] [outdir]
Checks: (1) L_mu has a zero E column and a zero rho row (the triangular structure the solve relies on) -- measured as
|L_mu [0,0,0,0,e]| / |L_mu v| and |(L_mu v)_rho|; L_lambda0 zero rho and m rows; (2) L_mu v = FD of f_V (tangent check);
(3) (I - g dt L) y = b with the full tangent, relative residual <= 1e-9 (SOLVE_TOL 1e-12), real g and complex g, each part;
(4) GMRES iteration counts (momentum block, energy row) and walls of one shifted solve per part next to L_lambda0's,
at dt = h, 10 h, 100 h (h = the RK3 step); (5) rho(L_mu), rho(L_lambda0) by power iteration (record)."""
import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for d in (SI, os.path.join(SI, "integrators", "rhs"), os.path.join(SI, "experiments", "S5_3d", "code"), HERE):
    if d not in sys.path:
        sys.path.insert(0, d)
os.environ.setdefault("S5_SOLVE_TOL", "1e-12")
import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import ctx16 as C16  # noqa: E402
import s8_linear as SL  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print("%-4s %s %s" % ("OK" if cond else "FAIL", name, info), flush=True)
    if not cond:
        FAILS.append(name)


def make_ctx_mu(N, mu):
    orig = C16.scaled_setup

    def ss(name, n):
        case, num = orig(name, n)
        SL.set_transport(case, mu=mu)
        return case, num
    C16.scaled_setup = ss
    try:
        return C16.make_ctx("TGV16", N=N)
    finally:
        C16.scaled_setup = orig


def nrm(x):
    return float(jnp.sqrt(jnp.real(jnp.vdot(x, x))))


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    mu = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-2
    out = sys.argv[3] if len(sys.argv) > 3 else None
    import jaxfluids_heat as JH
    print("SOLVE_TOL %g  N %d  mu %g" % (JH.SOLVE_TOL, N, mu), flush=True)
    cx = make_ctx_mu(N, mu)
    u0 = cx.S.u
    h = float(cx.S.h_rk3)
    rng = np.random.default_rng(3)
    v = jnp.asarray(rng.standard_normal(u0.shape)) * jnp.asarray(cx.norm_weights) ** -1 * 1e-3
    pG = SL.make_prob(cx, "lambda0")
    pM = SL.make_prob(cx, "mu")
    pGM = SL.make_prob(cx, "lambda0+mu")
    LG, LM, LGM = pG.Lmake(u0), pM.Lmake(u0), pGM.Lmake(u0)
    lin = LM.lin
    # (1) structure
    e = jnp.zeros_like(v).at[4].set(v[4])
    Vv, VE = lin.V(u0, v), lin.V(u0, e)
    Gv = lin.G(u0, v)
    check("(1) L_mu E column zero: |L_mu[0,0,0,0,v_E]| / |L_mu v| = %.2e; |(L_mu v)_rho| / |L_mu v| = %.2e" % (
        nrm(VE) / nrm(Vv), nrm(Vv[0]) / nrm(Vv)), nrm(VE) <= 1e-12 * nrm(Vv) and nrm(Vv[0]) <= 1e-12 * nrm(Vv))
    check("(1) L_lambda0 rho, m rows zero: %.2e" % (nrm(Gv[0:4]) / nrm(Gv)), nrm(Gv[0:4]) <= 1e-12 * nrm(Gv))
    print("     |L_mu v| / |L_lambda0 v| = %.3g (mu %g)" % (nrm(Vv) / nrm(Gv), mu))
    # (2) tangent vs FD of f_V
    fV = jax.jit(lin.RV.f)
    eps = 1e-6
    fd = (fV(u0 + eps * v) - fV(u0 - eps * v)) / (2 * eps)
    check("(2) L_mu v vs central FD of f_V: rel %.2e" % (nrm(fd - Vv) / nrm(Vv)), nrm(fd - Vv) <= 1e-6 * nrm(Vv))
    # (3)-(4) shifted solves
    rows = []
    for dtf in (1.0, 10.0, 100.0):
        dt = dtf * h
        for gname, g in (("real", 0.3), ("complex", complex(0.2, 0.15))):
            for nm, L, p, full in (("lambda0", LG, pG, lambda w: lin.G(u0, w)), ("mu", LM, pM, lambda w: lin.V(u0, w)),
                                   ("lambda0+mu", LGM, pGM, lambda w: lin.G(u0, w) + lin.V(u0, w))):
                L.solve(g, v, dt)                                  # compile
                p.solves = []
                walls = []
                for _ in range(3):
                    t1 = time.perf_counter()
                    y, its = L.solve(g, v, dt)
                    jax.block_until_ready(y)
                    walls.append(time.perf_counter() - t1)
                rec = p.solves[-1]
                res = (y - g * dt * full(y)) - v
                rel = nrm(res) / nrm(v)
                row = dict(dt_over_h=dtf, g=gname, part=nm, rel_residual_full=rel, wall_s=sorted(walls)[1],
                           its_total=int(its), mom_its=rec.get("mom_its"), energy_its=rec.get("energy_its", rec.get("vcycles")))
                rows.append(row)
                check("(3) %-10s %-7s dt %5.0f h: |(I - g dt L) y - b| / |b| = %.2e; GMRES its momentum %s energy %s; "
                      "wall %.4f s" % (nm, gname, dtf, rel, row["mom_its"], row["energy_its"], row["wall_s"]), rel <= 1e-9)
    tf = []
    for _ in range(5):
        t1 = time.perf_counter()
        jax.block_until_ready(pG.f(u0, 0.0))
        tf.append(time.perf_counter() - t1)
    tf = sorted(tf)[2]
    print("(4) c_k of one shifted solve in f-equivalents (laptop CPU, N %d; t_f %.4f s):" % (N, tf))
    for r in rows:
        r["c_k_f"] = r["wall_s"] / tf
        base = [x for x in rows if x["dt_over_h"] == r["dt_over_h"] and x["g"] == r["g"] and x["part"] == "lambda0"][0]
        r["ratio_to_lambda0"] = r["wall_s"] / base["wall_s"]
        print("     dt %5.0f h  %-7s %-10s c_k %8.1f f  (x %.2f of L_lambda0)  its %s" % (
            r["dt_over_h"], r["g"], r["part"], r["c_k_f"], r["ratio_to_lambda0"], r["its_total"]))
    # (5) spectral radii
    rV = SL.power_rho(lambda w: lin.V(u0, w), u0.shape, jnp)
    rG = SL.power_rho(lambda w: lin.G(u0, w), u0.shape, jnp)
    print("(5) rho(L_mu) = %.4g (= %.4g per unit mu), rho(L_lambda0) = %.4g, h_RK3 = %.4g: h rho(L_mu) = %.3g" % (
        rV, rV / mu, rG, h, h * rV))
    if out:
        os.makedirs(out, exist_ok=True)
        json.dump(dict(N=N, mu=mu, h=h, t_f_s=tf, rho_mu=rV, rho_lambda0=rG, rows=rows, fails=FAILS,
                       solve_tol=JH.SOLVE_TOL), open(os.path.join(out, "linear_stage0.json"), "w"), indent=1)
    print("FAILS: %s" % FAILS if FAILS else "all OK")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
