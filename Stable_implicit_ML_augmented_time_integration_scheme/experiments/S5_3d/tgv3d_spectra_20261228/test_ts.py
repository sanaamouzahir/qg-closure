"""test_ts.py -- tests of the 3-D spectral diagnostic before any GPU submit.
    python -B test_ts.py pure          numpy only: the eigen-estimators on operators with KNOWN spectra
    python -B test_ts.py real          the REAL modules on CPU (WSL venv + JAX-Fluids on PYTHONPATH): a small TGV context
                                       (ctx16.make_ctx, the context builder of every S5 3-D case), Prob3D, the smooth flux
                                       (sfc.install_smooth_flux) and the smooth positivity (spos.install, sigma 0.5)
                                       installed as the HERM runs do, then ts_case.spectra on its state
    python -B test_ts.py job           ts_job.collect on a synthetic case record (the csv writer, no jax)
Env for 'real': TS_TEST_CASEDIR = the folder holding case_TGV_k2_64.json + numerical_setup.json (P3 TGV setup; the
case files are not in git), optional TS_TEST_N (default 8).
Checks ('pure'):
  power_ritz2 on a diagonal operator with a negative dominant entry -> |lambda_max| (rel 1e-8), converged, residual
  <= tol; power_ritz2 on a matrix whose dominant pair is complex (rotation block r R(phi) + smaller diagonal) -> r, Re,
  Im (plain power iteration's direction does not settle there); not converged at maxit: converged False, residual
  reported (> tol), never replaced; arnoldi with m = n on a normal matrix -> all eigenvalues (rel 1e-9); m < n: the
  residual formula h_(m+1,m)|e_m^T s| equals |A y - theta y| computed directly; rayleigh on a complex eigenvector of a
  real matrix -> its eigenvalue; pick_oscillatory one per conjugate pair.
Checks ('real'): J v (jax.jvp of prob.f) vs central FD rel <= 1e-6 and vs prob.jvp (ops._jC) <= 1e-12; L v
(prob.Lmake(u).apply) vs an independent jit of jax.jvp of the heat-only residual RG.f <= 1e-12; rho(L), rho(J-L)
power estimates vs a dense eigen-decomposition of the same operators (N = 8; rel 1e-6 when converged); Arnoldi
max |theta| <= rho(J - L)(1 + 1e-6)."""
import json
import math
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ts_spec as TS  # noqa: E402

dot_np = lambda a, b: float(np.sum(a * b))  # noqa: E731


def _ok(name, cond, info=""):
    print("%-4s %s %s" % ("OK" if cond else "FAIL", name, info), flush=True)
    if not cond:
        raise SystemExit("FAILED: %s %s" % (name, info))


def test_pure():
    rng = np.random.default_rng(1)
    n = 200
    d = np.linspace(0.1, 3.0, n)
    d[17] = -3.5                                                 # dominant, negative
    r = TS.power_ritz2(TS.Counted(lambda v: d * v, "D"), rng.standard_normal(n), dot_np, 3000, 1e-9)
    _ok("power diag rho", abs(r["rho"] - 3.5) <= 1e-8 * 3.5 and r["converged"] and r["relres"] <= 1e-9,
        "rho %.12g res %.2g it %d" % (r["rho"], r["relres"], r["iters"]))
    _ok("power diag sign", abs(r["theta_re"] + 3.5) <= 1e-7 and abs(r["theta_im"]) <= 1e-9, str(r["theta_re"]))
    # complex dominant pair: block r R(phi) in the first two coordinates, rotated by a random orthogonal Q
    rr, phi = 5.0, 1.1
    M = np.diag(np.concatenate([[0, 0], np.linspace(-4.0, 4.0, n - 2)]))
    M[:2, :2] = rr * np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    B = Q @ M @ Q.T
    r = TS.power_ritz2(lambda v: B @ v, rng.standard_normal(n), dot_np, 5000, 1e-9)
    _ok("power complex pair", abs(r["rho"] - rr) <= 1e-8 * rr and r["converged"],
        "rho %.12g theta %.6g%+.6gi it %d" % (r["rho"], r["theta_re"], r["theta_im"], r["iters"]))
    _ok("power complex pair Re/Im", abs(r["theta_re"] - rr * math.cos(phi)) <= 1e-7 and
        abs(abs(r["theta_im"]) - rr * math.sin(phi)) <= 1e-7, "")
    # plain power iteration does not settle here: the iterate keeps rotating in the pair's plane (the reason for the
    # 2-vector extraction; |A v| / |v| alone tends to r for this NORMAL test matrix, so the direction is checked)
    v = rng.standard_normal(n)
    v = v / np.linalg.norm(v)
    step = 0.0
    for _ in range(400):
        w = B @ v
        v_new = w / np.linalg.norm(w)
        step = min(np.linalg.norm(v_new - v), np.linalg.norm(v_new + v))
        v = v_new
    _ok("plain power direction does not converge on the pair", step > 0.1, "|v_k - v_k-1| %.3g" % step)
    # not converged: reported with its residual, never replaced
    d2 = np.linspace(0.1, 3.0, n)
    d2[3] = 3.0 - 1e-4
    r = TS.power_ritz2(lambda v: d2 * v, rng.standard_normal(n), dot_np, 30, 1e-12)
    _ok("power not converged reported", (not r["converged"]) and r["relres"] > 1e-12 and r["iters"] == 30,
        "res %.2g" % r["relres"])
    # Arnoldi, m = n on a normal matrix with known eigenvalues
    k = 40
    ev = rng.standard_normal(k // 2) + 1j * rng.standard_normal(k // 2) * 3
    Mn = np.zeros((k, k))
    for i, e in enumerate(ev):
        Mn[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[e.real, -e.imag], [e.imag, e.real]]
    Qk, _ = np.linalg.qr(rng.standard_normal((k, k)))
    Bn = Qk @ Mn @ Qk.T
    ar = TS.arnoldi(lambda v: Bn @ v, rng.standard_normal(k), k, dot_np)
    tru = np.sort_complex(np.concatenate([ev, ev.conj()]))
    got = np.sort_complex(ar["ritz"])
    _ok("arnoldi m=n eigenvalues", np.max(np.abs(got - tru)) <= 1e-9 * np.max(np.abs(tru)),
        "max err %.2g m_eff %d" % (np.max(np.abs(got - tru)), ar["m_eff"]))
    # m < n: residual formula vs direct
    ar = TS.arnoldi(lambda v: B @ v, rng.standard_normal(n), 30, dot_np)
    errs = []
    for i in range(len(ar["ritz"])):
        re, im = TS.ritz_vector(ar["V"], ar["S"][:, i])
        y = re + 1j * im
        direct = np.linalg.norm(B @ y - ar["ritz"][i] * y)
        errs.append(abs(direct - ar["res"][i]) / max(np.linalg.norm(B, 2), 1e-300))
    _ok("arnoldi residual formula", max(errs) <= 1e-8, "max |direct - formula| / |B| %.2g" % max(errs))
    sm = TS.summarize_arnoldi(ar)
    _ok("arnoldi max|theta| <= rho", sm["max_abs"]["abs"] <= rr * (1 + 1e-10), str(sm["max_abs"]["abs"]))
    # rayleigh on an exact complex eigenvector of a real matrix
    w, V = np.linalg.eig(B)
    i = int(np.argmax(np.abs(w)))
    q = TS.rayleigh(lambda x: B @ x, V[:, i].real.copy(), V[:, i].imag.copy(), dot_np)
    _ok("rayleigh complex eigvec", abs(q - w[i]) <= 1e-10 * abs(w[i]), "%s vs %s" % (q, w[i]))
    th = np.array([1 + 5j, 1 - 5j, 2 + 1j, 2 - 1j, 3.0 + 0j, 0 + 9j, 0 - 9j])
    _ok("pick_oscillatory", TS.pick_oscillatory(th, 3) == [5, 0, 2], str(TS.pick_oscillatory(th, 3)))
    print("pure: all OK")


def _real_ctx():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    S5 = os.path.dirname(HERE)
    sys.path.insert(0, os.path.join(S5, "code"))
    sys.path.insert(0, os.path.dirname(os.path.dirname(S5)))
    import ctx16
    cd = os.environ.get("TS_TEST_CASEDIR")
    if cd:
        ctx16.CASES16["TGV16"]["dir"] = cd
    import jax
    jax.config.update("jax_enable_x64", True)
    cx = ctx16.make_ctx("TGV16", N=int(os.environ.get("TS_TEST_N", "8")))
    return cx, ctx16


class _Case:
    pass


def test_real():
    import importlib.util
    if importlib.util.find_spec("jax") is None or importlib.util.find_spec("jaxfluids") is None:
        print("SKIP real: jax / jaxfluids not importable")
        return
    # the production modules first (s5_run asserts that jax is not yet imported; sfc -> foc -> lowq -> hfa -> s5_run)
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "smooth_flux_cmp", "code"))
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "smooth_positivity", "code"))
    import sfc
    import spos as SP
    import jax
    cx, ctx16 = _real_ctx()
    import jax.numpy as jnp
    from integrators.rhs import jaxfluids_heat as JH
    prob = JH.Prob3D(cx, cx.norm_weights)
    case = _Case()
    case.cx, case.prob, case.dx = cx, prob, [float(x) for x in cx.ops.sc.dx]
    case.smax = ctx16.smax_fn(cx)
    u = cx.S.u
    # verify False = every campaign process's call (sfc's own verify probes the hvp along u, which the patch cannot
    # change -- ltj.install_flux_verified's note); the patch is proven active here by the change of f and J f
    f_b = prob._f(u)
    j_b = prob.jvp(u, f_b)
    sfc.install_smooth_flux(case, jax, jnp, 0.0982, u, False)
    df = float(jnp.linalg.norm(prob._f(u) - f_b) / jnp.linalg.norm(f_b))
    dj = float(jnp.linalg.norm(prob.jvp(u, f_b) - j_b) / jnp.linalg.norm(j_b))
    _ok("smooth flux active", df > 1e-10 and dj > 1e-10, "rel change of f %.3g, J f %.3g" % (df, dj))
    try:
        pinfo = SP.install(case, jax, jnp, 0.5, u_at=u)
        print("smooth positivity installed: sigma %r, rel change of f %s" % (SP.installed_sigma(case),
                                                                          pinfo.get("rel_change_of_f")))
    except Exception as ex:                                      # noqa: BLE001
        print("NOTE smooth positivity not installable on this test setup: %s" % ex)
    import ts_case as TC
    v = jnp.asarray(np.random.default_rng(3).standard_normal(u.shape))
    lv = prob.Lmake(u).apply(v)
    fG = cx.ops.RG.f
    lv2 = jax.jit(lambda x, y: jax.jvp(fG, (x,), (y,))[1])(u, v)
    rel = float(jnp.linalg.norm(lv - lv2) / jnp.linalg.norm(lv2))
    _ok("L apply = jvp of the heat residual", rel <= 1e-12, "%.2g" % rel)

    class A:
        maxit_L, maxit_R, m, tol, fd_only = 5000, 1500, 30, 1e-6, False
    s = TC.spectra(case, u, float(cx.S.t), A, (np, jax, jnp), "test")
    jc = s["jvp_check"]
    _ok("jvp vs FD", jc["fd_rel_diff_min"] <= 1e-6, "%.2g" % jc["fd_rel_diff_min"])
    _ok("jvp vs code tangent", jc["vs_code_tangent_rel_diff"] <= 1e-12, "%.2g" % jc["vs_code_tangent_rel_diff"])
    for k in ("rho_L", "rho_R"):
        s[k] = {kk: vv for kk, vv in s[k].items() if kk != "history"}
    print("arnoldi on L:", json.dumps({k: s["arnoldi_L"][k] for k in ("m_eff", "max_abs")}, default=str))
    print(json.dumps({k: s[k] for k in ("rho_L", "rho_R", "rq4", "rq4w", "smax_over_dx", "heat_rate", "rates_source",
                                        "consistency", "counts", "wall_s")}, indent=1, default=str)[:3000])
    print("arnoldi:", json.dumps({k: s["arnoldi"][k] for k in ("m_eff", "max_im", "max_re", "max_abs")}, default=str))
    print("rq5:", json.dumps(s["rq5"], default=str)[:1500])
    _ok("arnoldi max|theta| <= rho(J-L)", s["arnoldi"]["max_abs"]["abs"] <= s["rho_R"]["rho"] * (1 + 1e-6) or
        not s["rho_R"]["converged"], "")
    n = int(np.prod(u.shape))
    if n <= 5 * 8 ** 3:
        E = jnp.eye(n)
        Lo = prob.Lmake(u)
        Lm = np.array(jax.vmap(lambda e: Lo.apply(e.reshape(u.shape)).ravel())(E)).T
        Jm = np.array(jax.vmap(lambda e: prob.jvp(u, e.reshape(u.shape)).ravel())(E)).T
        rL = np.max(np.abs(np.linalg.eigvals(Lm)))
        eR = np.linalg.eigvals(Jm - Lm)
        rR = np.max(np.abs(eR))
        print("dense: rho(L) %.10g, rho(J-L) %.10g, max Im(J-L) %.10g, max Re(J-L) %.10g" % (
            rL, rR, np.max(eR.imag), np.max(eR.real)))
        _ok("dense rho(L)", abs(s["rho_L"]["rho"] - rL) <= 1e-6 * rL or not s["rho_L"]["converged"],
            "power %.10g dense %.10g conv %s" % (s["rho_L"]["rho"], rL, s["rho_L"]["converged"]))
        _ok("dense rho(J-L)", abs(s["rho_R"]["rho"] - rR) <= 1e-6 * rR or not s["rho_R"]["converged"],
            "power %.10g dense %.10g conv %s" % (s["rho_R"]["rho"], rR, s["rho_R"]["converged"]))
    else:
        print("dense check skipped (n = %d)" % n)
    print("real: all OK")


def test_job():
    import ts_job as TJ
    st = dict(state="start", t=1.2, state_sha256="x", state_source="s",
              rho_L=dict(rho=2.0, iters=10, relres=1e-8, converged=True, theta_re=-2.0, theta_im=0.0),
              rho_R=dict(rho=3.0, iters=20, relres=1e-3, converged=False, theta_re=-1.0, theta_im=2.8),
              arnoldi=dict(m=60, m_eff=60, breakdown=False, matvecs=60, max_im=dict(re=0, im=2.9, relres=1e-3),
                           max_re=dict(re=0.1, im=0, relres=1e-2), max_abs=dict(abs=2.95, relres=1e-3)),
              rq4=dict(re=-1, im=0, abs=1), rq4w=dict(re=-1, im=0, abs=1),
              rq5=[dict(ritz_re=0, ritz_im=2, relres=1e-2, rq_re=-1, rq_abs=1, rqw_re=-1, rqw_abs=1)] * 5,
              smax=1.0, min_dx=0.1, smax_over_dx=10.0, heat_rate=5.0,
              arnoldi_L=dict(max_abs=dict(abs=2.0, relres=1e-9)),
              consistency=dict(rhoL_power_over_arnoldi_maxabs=1.0, rhoL_over_heat_rate=0.4, rhoR_over_smax_dx=0.3, rhoR_power_over_arnoldi_maxabs=1.017),
              jvp_check=dict(fd_rel_diff_min=1e-9, vs_code_tangent_rel_diff=0.0), f_norm=1.0,
              counts=dict(f=3, Jv=10, L=10), wall_s=1.0)
    rec = dict(case="TGVk0p1_64", kappa0="0.1", states=[st, dict(st, state="end_ref_T")],
               herm=dict(folder="f", N=1040, herm_set="x", end_state_stored=False, err_T_rel_l2=7.8e-11),
               gates=dict(fingerprint_label="PASS", fingerprint_rel_diff=0.0, reference_record_sha256="r"),
               settings=dict(tol=1e-6, maxit_L=5000, maxit_R=1500, seeds=dict(L=1)), rk3_step=dict(h_rk3=4e-4, source="s"))
    with tempfile.TemporaryDirectory(prefix="ts_test_") as d:        # removed on exit
        os.makedirs(os.path.join(d, "cases"))
        json.dump(rec, open(os.path.join(d, "cases", "TGVk0p1_64.json"), "w"))
        rc = TJ.collect(d)
        rows = open(os.path.join(d, "tgv3d_spectra.csv")).read().splitlines()
        chk = json.load(open(os.path.join(d, "checks.json")))
        _ok("collect rc 4 (6 cases missing)", rc == 4 and len(chk["missing_cases"]) == 6, str(rc))
        _ok("collect rows", len(rows) == 3 and rows[0].startswith("case,kappa0,state"), str(len(rows)))
        _ok("collect flags non-converged + mismatch", any("NOT converged" in f for f in chk["flags_record_only"]) and
            any("Arnoldi" in f for f in chk["flags_record_only"]), str(chk["flags_record_only"]))
        print("job: all OK (%s)" % d)


if __name__ == "__main__":
    for w in sys.argv[1:] or ["pure", "job"]:
        dict(pure=test_pure, real=test_real, job=test_job)[w]()
