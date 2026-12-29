"""test_s8_lref.py -- laptop checks (i)-(iii) of s8_lref.py (L_ref, spec 'third linear part', 2.1-2.2) on the REAL modules
(pa_ctx_s8 context of Stage 3 / 4: JAX-Fluids residual, smooth Rusanov flux, e6_core.Ops), CPU, float64.
    python -B test_s8_lref.py D_DIM N_SCALE D_LEVEL OUT_JSON
(i)   symbol check: L_ref applied by FFT-symbol multiply = the code's own jvp at u_ref (two independent paths, lesson L008),
      random real and complex vectors, variants a and b; f(u_ref) = 0 to round-off.
(ii)  physics check: eigenvalues of the discrete symbol at small k = eigenvalues of the CONTINUOUS linearised
      Navier-Stokes symbol at rest (s8_lref.analytic_symbol: acoustics +- i c_ref |k| plus viscous and conductive damping,
      shear and entropy modes), both variants (variant b: c_ref = max(|u| + c) at t = 0, conductivity K(T_a)); the effective
      acoustic wavenumber |Im lambda| / c_ref vs |k|; grid-scale eigenvalues (max Re, min Re, max |Im|, max |lambda|).
(iii) shifted solves (I - g dt L_ref) w = b by the dense per-wavenumber inverse: residual by the DIRECT jvp, every scheme
      shift (rhem3 G1, G2 = HERM(3,1) / Pade(2,3) pieces; rhem2 G1, G2 = two-step start members), dt = the Courant-0.6
      step x 1, 10, 100; set-up and solve walls.
Also: Mach numbers at t = 0 (max, mean) of the built state and of the d = 2 and d = 3 Section 8 initial data on their
production grids (64^2 slab, 64^3) from the typed formulas (pa_ctx_s8.ic_numpy).
Laptop walls only (indicative)."""
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(SI, "integrators", "rhs"), os.path.join(S5, "hermlocked"), os.path.join(S5, "lecoanet_kh2d"),
           os.path.join(S5, "code"), os.path.join(S5, "paper_anchored_herm_20261206"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
os.environ.setdefault("S5_SOLVE_TOL", "1e-12")

FAILS = []
OUT = {}


def check(name, cond, info=""):
    print("%-4s %s %s" % ("OK" if cond else "FAIL", name, info), flush=True)
    OUT.setdefault("checks", []).append(dict(name=name, ok=bool(cond), info=str(info)))
    if not cond:
        FAILS.append(name)


def mach_formula(np, d, n=64):
    import pa_ctx_s8 as X8
    L = 2.0 * math.pi
    x = (np.arange(n) + 0.5) * L / n
    if d == 3:
        Xg, Yg, Zg = np.meshgrid(x, x, x, indexing="ij")
    else:
        Xg, Yg = np.meshgrid(x, x, indexing="ij")
        Zg = 0 * Xg
    w = X8.ic_numpy(np, d, Xg, Yg, Zg)
    c = np.sqrt(X8.GAMMA * w["p"] / w["rho"])
    sp = np.sqrt(w["u"] ** 2 + w["v"] ** 2 + w["w"] ** 2)
    M = sp / c
    return dict(d=d, grid=n, mach_max=float(M.max()), mach_mean=float(M.mean()), umax=float(sp.max()),
                c_min=float(c.min()), c_max=float(c.max()), smax=float((sp + c).max()))


def wavevec(cx, m):
    """physical wave vector of FFT index m (3 ints) on the context grid"""
    sh = cx.S.u.shape[1:]
    dx = [float(v) for v in cx.ops.sc.dx]
    return [2.0 * math.pi * (m[i] if m[i] <= sh[i] // 2 else m[i] - sh[i]) / (sh[i] * dx[i]) for i in range(3)]


def main(argv):
    d, ns, Dlev, outp = int(argv[0]), float(argv[1]), float(argv[2]), argv[3]
    import numpy as np
    import pa_ctx_s8 as X8
    import s8_decisions_20261228 as D8
    import s8_lref as LR
    OUT.update(d=d, n_scale=ns, D=Dlev)
    OUT["mach_t0_formula"] = {"d2_64x64": mach_formula(np, 2), "d3_64^3": mach_formula(np, 3)}
    mu = D8.MU_QUOTED[d][list(D8.LEVELS).index(Dlev)]
    lam0 = D8.LAMBDA0_FIXED[d]
    t0 = time.time()
    cx = X8.make_ctx(d, lam0, mu, n_scale=ns)
    import jax
    import jax.numpy as jnp
    OUT["ctx"] = dict(build_s=time.time() - t0, grid=list(cx.S.u.shape), mu=mu, lambda0=lam0, flux=cx.info["flux"],
                      recon=str(cx.info.get("recon"))[:300], dx=cx.info["dx"])
    g, R = float(cx.gas[0]), float(cx.gas[1])
    OUT["mach_t0_built"] = LR.mach_stats(np, cx.S.u, g)
    s0, dxm = X8.smax0(cx), X8.dx_min(cx)
    dt06 = 0.6 * dxm / s0
    OUT["dt_courant06"] = dt06
    rng = np.random.default_rng(20261228)
    K = LR.k_law(cx)
    for var in LR.VARIANTS:
        R_ = OUT.setdefault(var, {})
        prob = LR.make_prob(cx, var)
        L = prob.Lmake(cx.S.u)
        check("Lmake returns the same object (formed once)", prob.Lmake(cx.S.u * 1.1) is L)
        R_["ref"] = L.rec
        R_["form"] = L.form
        check("(%s) f(u_ref) = 0 to round-off" % var, L.rec["f_at_ref_maxabs"] < 1e-9 * L.rec["p_ref"],
              L.rec["f_at_ref_maxabs"])
        # (i) symbol vs direct jvp
        errs = []
        for s in range(3):
            v = jnp.asarray(rng.standard_normal(cx.S.u.shape))
            a, b = L.apply(v), L.jvp_ref(v)
            errs.append(float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b))))
        vc = jnp.asarray(rng.standard_normal(cx.S.u.shape) + 1j * rng.standard_normal(cx.S.u.shape))
        a, b = L.apply(vc), L.jvp_ref(vc)
        errs.append(float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b))))
        R_["i_symbol_vs_jvp_rel_maxabs"] = errs
        check("(i)(%s) FFT-symbol apply = direct jvp, 3 real + 1 complex vectors" % var, max(errs) < 1e-11,
              ["%.2e" % e for e in errs])
        # (ii) physics
        S = np.asarray(L.S)
        rho0, p0, cref = L.rec["rho_ref"], L.rec["p_ref"], L.rec["c_ref"]
        Ka = L.rec["K_a"]
        ms = [(1, 0, 0), (0, 1, 0), (1, 1, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0), (8, 0, 0)]
        if d == 3:
            ms += [(0, 0, 1), (1, 1, 1)]
        rows = []
        for m in ms:
            kv = wavevec(cx, m)
            kk = math.sqrt(sum(x * x for x in kv))
            ed = np.linalg.eigvals(S[m])
            ea = np.linalg.eigvals(LR.analytic_symbol(np, kv, rho0, p0, g, R, mu, Ka))
            err, eap = LR.match_eigs(list(ed), list(ea))
            ac = sorted(ed, key=lambda z: -abs(z.imag))[0]
            aa = sorted(ea, key=lambda z: -abs(z.imag))[0]
            # k_eff / |k| := Im lambda_acoustic(discrete) / Im lambda_acoustic(continuous): the discrete operator's
            # effective acoustic wavenumber (the continuous Im already carries the damping's frequency shift)
            rows.append(dict(m=m, k=kv, absk=kk, eig_discrete=[[z.real, z.imag] for z in ed],
                             eig_analytic=[[z.real, z.imag] for z in eap], maxabs_diff=float(err),
                             rel_diff=float(err / max(abs(z) for z in ea)),
                             acoustic_im=float(abs(ac.imag)), acoustic_im_analytic=float(abs(aa.imag)),
                             acoustic_damp=float(-ac.real), acoustic_damp_analytic=float(-aa.real),
                             k_eff_over_k=(float(abs(ac.imag) / abs(aa.imag)) if abs(aa.imag) > 0 else None),
                             c_ref_absk=cref * kk))
        R_["ii_small_k"] = rows
        r1 = rows[0]
        ktol = 1e-3 if ns >= 1.0 else 1e-2                 # production grid / the 16^2 test grid (k dx 4x larger)
        check("(ii)(%s) k = 1: discrete eigenvalues = continuous NS-at-rest eigenvalues (rel diff < %.0e)" % (var, ktol),
              r1["rel_diff"] < ktol, "rel %.2e; acoustic Im %.6f vs %.6f (c_ref |k| %.6f); acoustic damping %.4e vs %.4e" % (
                  r1["rel_diff"], r1["acoustic_im"], r1["acoustic_im_analytic"], r1["c_ref_absk"], r1["acoustic_damp"],
                  r1["acoustic_damp_analytic"]))
        trend = [r["rel_diff"] for r in rows if r["m"][1] == 0 and r["m"][2] == 0 and r["m"][0] in (1, 2, 4, 8)]
        check("(ii)(%s) discretisation error grows with k (k = 1, 2, 4, 8)" % var,
              all(trend[i] <= trend[i + 1] * 1.0001 for i in range(len(trend) - 1)), ["%.2e" % x for x in trend])
        if var == "b":
            st = L.rec["t0_stats"]
            check("(ii)(b) c_ref = max(|u| + c) at t = 0; the symbol's acoustic eigenvalue at k = 1 = the continuous one "
                  "at that c_ref (|Im| to 1e-3)",
                  abs(cref - st["smax"]) < 1e-12 * st["smax"] and abs(r1["k_eff_over_k"] - 1) < 1e-3,
                  "c_ref %.8f, max(|u|+c) %.8f, Im(k=1) %.8f vs %.8f" % (cref, st["smax"], r1["acoustic_im"],
                                                                     r1["acoustic_im_analytic"]))
            check("(ii)(b) conductivity of L_ref_b = K(T_a) (kappa = K(T_a)/K(T_b))",
                  abs(L.rec["kappa"] - (L.rec["T_a"] / L.rec["T_ref"]) ** 3) < 1e-12, L.rec["kappa"])
        allz = np.linalg.eigvals(S.reshape(-1, S.shape[-2], S.shape[-1])).ravel()
        R_["ii_grid"] = dict(max_re=float(allz.real.max()), min_re=float(allz.real.min()),
                             max_abs_im=float(np.abs(allz.imag).max()), max_abs=float(np.abs(allz).max()),
                             n_eigs=int(allz.size))
        R_["ii_grid"]["max_re_over_max_abs"] = R_["ii_grid"]["max_re"] / R_["ii_grid"]["max_abs"]
        R_["ii_grid"]["dt06_x_max_abs"] = dt06 * R_["ii_grid"]["max_abs"]
        R_["ii_grid"]["dt06_x_max_abs_im"] = dt06 * R_["ii_grid"]["max_abs_im"]
        check("(ii)(%s) no growing mode: max Re lambda <= 1e-10 max |lambda|" % var,
              R_["ii_grid"]["max_re_over_max_abs"] <= 1e-10, R_["ii_grid"])
        # (iii) shifted solves
        res = []
        for gg in LR.scheme_shifts():
            for fac in (1.0, 10.0, 100.0):
                dt = dt06 * fac
                b = jnp.asarray(rng.standard_normal(cx.S.u.shape))
                t1 = time.perf_counter()
                w, _ = L.solve(gg, b, dt)
                ws = time.perf_counter() - t1
                rr = b - (w - gg * dt * L.jvp_ref(w))
                rel = float(jnp.linalg.norm(rr.ravel()) / jnp.linalg.norm(b.ravel()))
                cond = 1.0 + abs(gg) * dt * R_["ii_grid"]["max_abs"]          # bound of |I - g dt S(k)|
                res.append(dict(g=str(gg), dt=dt, rel_res_direct_jvp=rel, solve_wall_incl_setup_s=ws,
                                real_out=not bool(jnp.iscomplexobj(w)), cond_bound=cond,
                                roundoff_bound=100.0 * 2.2e-16 * cond))
        R_["iii_solves"] = res
        R_["iii_setup"] = L.setup_cost()
        check("(iii)(%s) |b - (I - g dt L)w| / |b| at round-off (<= 100 eps (1 + |g| dt max|lambda|)), 4 shifts x 3 dt"
              % var, all(r["rel_res_direct_jvp"] <= r["roundoff_bound"] for r in res),
              "max %.2e (bound at that dt %.2e)" % max((r["rel_res_direct_jvp"], r["roundoff_bound"]) for r in res))
        t1 = time.perf_counter()
        for _ in range(5):
            jax.block_until_ready(L.apply(b))
        R_["wall_apply_s"] = (time.perf_counter() - t1) / 5
        t1 = time.perf_counter()
        for _ in range(5):
            jax.block_until_ready(prob.f(cx.S.u, 0.0))
        R_["wall_f_s"] = (time.perf_counter() - t1) / 5
        t1 = time.perf_counter()
        for _ in range(5):
            jax.block_until_ready(L.jvp_ref(b))
        R_["wall_jvp_s"] = (time.perf_counter() - t1) / 5
    OUT["fails"] = FAILS
    with open(outp, "w") as fh:
        json.dump(OUT, fh, indent=1, default=str)
    print("FAILS:", FAILS)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
