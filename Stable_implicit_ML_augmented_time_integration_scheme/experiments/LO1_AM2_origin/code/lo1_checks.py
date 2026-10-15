"""L-O1 unit and identity checks (run before any cell; a failure stops the queue).

  python lo1_checks.py 1d   -> results/checks/checks_1d.json
  python lo1_checks.py 3d   -> results/checks/checks_3d.json   (needs PYTHONPATH to the stock JAX-Fluids)

1D
  phi_x0_scalar      exact weights at x = 0 (e27_step1d.exact_weights_scalar) vs pe_pfloor's x -> 0 values EW(0)/E(0),
                     P(0)/E(0): max |diff| <= 1e-14  (spec arm (a) check)
  phi_x0_matrix      kap0 = 0 library state (X = 0): StepPhi's dense R, W1, Wn, Wm, Wd vs StepSet's: <= 1e-14
  phi_dense_vs_quad  dense phi weights (augmented expm, block form) vs an INDEPENDENT quadrature of
                     int_0^1 e^{X(1-s)} l(s) ds (composite Gauss-Legendre, geometrically graded toward s = 1, expm of X(1-s)
                     at every node), X at the largest |x| of the study (wave_rest_r5, M = 20, kappa x 3): rel <= 1e-12
  krylov_vs_dense    E27 Krylov phi forms at the 3D arm's estimate tolerance (lo1_3d.PHI_TOL = 1e-13; the 3D code path,
                     numpy vectors, random right sides = worst case) vs the dense ones, same X: <= 1e-12 (the spec's value)
  hllc_parts         HLLC parts derived from the production source rebuild euler1dh.hllc bit for bit
  smooth_delta0      smooth-dissipation form with delta = 0 vs euler1dh.hllc: rel <= 1e-13 (identity of the |S| form);
                     with delta = 1e-3 c the flux change is reported
  smooth_off_bitwise switch off -> euler1dh.hllc is the production object and f is bitwise the base f
  dconv_1d           the 1D adapter decides as e31_run's rule on synthetic update sequences
  ref_delta0_bitwise ORDERS: the delta-arm reference path with delta = 0 bitwise equals the kinked (base) reference
  ref_delta_smoothed the delta = 1e-2 c reference is integrated with that flux (recorded), differs from the kinked one,
                     and a reference file of one flux is refused under another
  switch_off_step    one oracle step of the base through the L-O1 path (instrument on) vs a bare StepSet step (no
                     instrument, kfac 1 written as kap0 * 1.0): bitwise equal u
3D (Taylor-Green 16^3 kappa x 8, M = 20)
  phi_x0_forms       L = 0: the Krylov phi forms vs the production Horner forms (pe_pfloor): rel <= 1e-14
  krylov_tol         phi forms at PHI_TOL vs tol 1e-14 at M = 20, kappa x 3 (largest |x|): rel <= 1e-12
  switch_off_step    one oracle step through lo1_3d.step (phi switched on then off, kink hook installed) vs a2_march.run_step
                     before any L-O1 switch was touched: bitwise equal u (sha256); f(u) bitwise equal with the hook
  f_law              n_f = 2 (n_p + 1) + 2 n_K + 2 n_true on that step
  conv_rule          the live rule class is E31's DconvRule (DTOL 1e-12, STALL 1e-9) and the pass cap is 50
"""
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lo1_common as C  # noqa: E402

OUTD = os.path.join(C.RES, "checks")


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def fmax(vals):
    """L016: max of check metrics, NaN when any is non-finite (so every `fmax(...) <= tol` gate FAILS) -- a NaN
    behind a finite max would otherwise pass the gate.  Announced on stderr."""
    v = list(vals)
    bad = [x for x in v if not np.isfinite(float(x))]
    if bad:
        print("L016 NON-FINITE check metric(s): %r" % (bad,), file=sys.stderr)
        return float("nan")
    return max(v)  # lesson-ok: L016 all finite (checked above)


def gl_quad_weights(X, HB, nlev=46, npt=16):
    """Independent route: W_X = int_0^1 e^{X(1-s)} l_X(s) ds by composite Gauss-Legendre on [0, 1 - 2^-nlev] split at
    s_k = 1 - 2^-k, plus the last piece, every node with scipy expm(X (1 - s)).  Returns (e^X, {name: W})."""
    import scipy.linalg as sla
    xg, wg = np.polynomial.legendre.leggauss(npt)
    edges = [0.0] + [1.0 - 2.0 ** -k for k in range(1, nlev)] + [1.0]
    n = X.shape[0]
    W = {k: np.zeros((n, n)) for k in HB}
    for a, b in zip(edges[:-1], edges[1:]):
        for x, wq in zip(xg, wg):
            s = 0.5 * (b - a) * x + 0.5 * (a + b)
            Es = sla.expm(X * (1.0 - s)) * (0.5 * (b - a) * wq)
            for k, c in HB.items():
                W[k] += Es * (c[0] + c[1] * s + c[2] * s * s + c[3] * s ** 3)
    return sla.expm(X), W


def checks_1d():
    import lo1_1d as D
    import lo1_kink as KK
    import e27_krylov as K
    S27, EH, SE = D.S27, D.EH, D.SE
    out = {}
    S = D.set_classes()
    D.install_rule()
    # phi at x = 0, scalar
    e0, W0 = S27.exact_weights_scalar(0.0)
    E0 = S["E"][0]
    diffs = {"P": abs(e0 - S["P"][0] / E0)}
    for k in ("Wnp1", "Wn", "Wnm1", "Wd"):
        diffs[k] = abs(W0[k] - S[k][0] / E0)
    out["phi_x0_scalar"] = {"diffs": diffs, "max": fmax(diffs.values()), "ok": fmax(diffs.values()) <= 1e-14}
    # phi at x = 0, matrix (kap0 = 0 state)
    st0 = D.LL.build("wave_rest_h0")
    assert st0["kap0"] == 0.0
    u = st0["U0"]
    f = D.f_of(st0, 0.0)
    cfg = D.cfg_of(st0)
    a = D.H1.StepSet(u, u, f(u), f(u), 1e-3, st0["dx"], 0.0, cfg)
    b = D.StepPhi(u, u, f(u), f(u), 1e-3, st0["dx"], 0.0, cfg)
    md = fmax(float(np.max(np.abs(getattr(a, k) - getattr(b, k)))) for k in ("Pm", "M1", "Mn", "Mm", "Md"))
    out["phi_x0_matrix"] = {"max_abs": md, "ok": md <= 1e-14}
    # dense vs independent quadrature at the largest |x|
    st = D.state("wave_rest_r5")
    udev = D.developed("wave_rest_r5", st)
    kap = 3.0 * st["kap0"]
    dt = 20 * st["h_rk3"]
    s = D.StepPhi(udev, udev, f(udev), f(udev), dt, st["dx"], kap, D.cfg_of(st))
    X = s.X
    eX, Wx = S27.exact_weight_mats(X, ntop=2 * s.shape[1])
    qe, qW = gl_quad_weights(X, S27.HB)
    r = {"eX": rel(eX, qe)}
    r.update({k: rel(Wx[k], qW[k]) for k in Wx})
    xmax = float(np.max(np.abs(np.linalg.eigvals(X))))
    out["phi_dense_vs_quad"] = {"x_max": xmax, "rel": r, "max": fmax(r.values()), "ok": fmax(r.values()) <= 1e-12}
    # Krylov (tol 1e-12) vs dense on the same X
    rng = np.random.default_rng(0)
    shp = udev.shape
    Lm = s.Lmat
    Lop = lambda v: (Lm @ v.ravel()).reshape(shp)  # noqa: E731
    un, Nn, Nn1, Nu, Ndu = (rng.standard_normal(shp) for _ in range(5))
    w = SE.CS.Norm(udev).w
    import functools
    orig = K.phi_comb
    PHI_TOL = 1e-13                                   # = lo1_3d.PHI_TOL (asserted in the 3D checks)
    K.phi_comb = functools.partial(orig, tol=PHI_TOL)
    try:
        F8x, Lhs8x, A8x = K.make_exact_forms(None, scale_fn=lambda: w, unmultiplied=True)
        kF = F8x(Lop, dt, un, Nn, Nn1)
        kL = Lhs8x(Lop, dt, Nu, Nu, Ndu)
    finally:
        K.phi_comb = orig
    mv = lambda M_, v: (M_ @ v.ravel()).reshape(shp)  # noqa: E731
    dF = mv(eX, un) + dt * mv(Wx["Wn"], Nn) + dt * mv(Wx["Wnm1"], Nn1)
    dL = Nu - dt * mv(Wx["Wnp1"], Nu) - dt ** 2 * mv(Wx["Wd"], Ndu)
    rk = {"F": rel(kF, dF), "Lhs": rel(kL, dL)}
    out["krylov_vs_dense"] = {"tol": PHI_TOL, "rel": rk, "max": fmax(rk.values()), "ok": fmax(rk.values()) <= 1e-12}
    # HLLC parts / smooth form
    WL, WR = EH.reconstruct(udev, EH.linear5_left)
    p = KK.hllc_parts(EH, WL, WR)
    Fh = EH.hllc(WL, WR)
    out["hllc_parts"] = {"bitwise": bool(np.array_equal(KK.parts_flux(p), Fh)), "ok": bool(np.array_equal(KK.parts_flux(p), Fh))}
    for nm in ("wave_rest_h30", "wave_m03_r5"):
        stx = D.state(nm)
        WL, WR = EH.reconstruct(stx["U0"], EH.linear5_left)
        Fh = EH.hllc(WL, WR)
        F0 = KK.smooth_flux_from_parts(EH, KK.hllc_parts(EH, WL, WR), 0.0)
        Fd = KK.smooth_flux_from_parts(EH, KK.hllc_parts(EH, WL, WR), 1e-3)
        out["smooth_delta0_" + nm] = {"rel_delta0": rel(F0, Fh), "rel_delta1e-3": rel(Fd, Fh),
                                      "ok": rel(F0, Fh) <= 1e-13}
    u0 = D.state("wave_rest_h30")["U0"]
    fb = EH.f_full(u0, 1 / 128, 1e-3, EH.linear5_left)
    KK.install_smooth(EH, True)
    fs = EH.f_full(u0, 1 / 128, 1e-3, EH.linear5_left)
    KK.install_smooth(EH, False)
    fb2 = EH.f_full(u0, 1 / 128, 1e-3, EH.linear5_left)
    out["smooth_off_bitwise"] = {"orig_object": EH.hllc is KK.SMOOTH["orig"], "f_bitwise": bool(np.array_equal(fb, fb2)),
                                 "on_changes_f_rel": rel(fs, fb),
                                 "ok": bool(EH.hllc is KK.SMOOTH["orig"] and np.array_equal(fb, fb2) and rel(fs, fb) > 0)}
    # dconv adapter
    seqs = {"roundoff": ([1e-3, 1e-6, 5e-13], [False, False, True]),
            "stall": ([1e-3, 8e-10, 6e-10], [False, False, True]),
            "no_stall_fast": ([1e-3, 8e-10, 1e-10], [False, False, False])}
    res = {}
    for nm, (ds, want) in seqs.items():
        rr = D.Dconv1D(1.0, None)
        got = [rr.update(1e-3, d, None)[0] for d in ds]
        res[nm] = {"got": got, "want": want}
    out["dconv_1d"] = {"cases": res, "ok": all(v["got"] == v["want"] for v in res.values())}
    # switch-off identity: one oracle step, L-O1 path (instrument on, kfac 1) vs bare StepSet
    st = D.state("wave_rest_h30")
    udev = D.developed("wave_rest_h30", st)
    ref, _ = D.reference("wave_rest_h30", st, udev, st["kap0"], "base")
    w = SE.CS.Norm(udev).w
    M = 20
    u1 = ref[float(M)]
    fK = D.f_of(st, st["kap0"] * 1.0)
    dt = M * st["h_rk3"]
    ua, _, ia = D.one_step_run(D.step_class("base"), u1, udev, fK(u1), fK(udev), dt, st, st["kap0"] * 1.0, D.cfg_of(st))
    D.KK.faces1d(EH, ua)
    fB = lambda V: EH.f_full(V, st["dx"], st["kap0"], EH.linear5_left)  # noqa: E731
    sb = D.H1.StepSet(u1, udev, fB(u1), fB(udev), dt, st["dx"], st["kap0"], D.cfg_of(st))
    ub, _, ib = sb.run(wall_limit=1800.0)
    out["switch_off_step"] = {"sha_lo1": sha(ua), "sha_bare": sha(ub), "stop": [ia["stop"], ib["stop"]],
                              "ok": sha(ua) == sha(ub)}
    # ORDERS (Sanaa 14 Oct): each delta arm's reference is RK4 h/32 of the SAME smoothed flux
    KK.install_smooth(EH, False)
    rb, _ = D.reference("wave_rest_h30", st, udev, st["kap0"], "base")
    KK.install_smooth(EH, True, 0.0)
    r0, i0 = D.reference("wave_rest_h30", st, udev, st["kap0"], "smooth0")
    same = all(np.array_equal(r0[m], rb[m]) for m in rb)
    out["ref_delta0_bitwise"] = {"marks": len(rb), "bitwise": bool(same), "flux_delta": i0["flux_delta"], "ok": bool(same)}
    KK.install_smooth(EH, True, 1e-2)
    r2, i2 = D.reference("wave_rest_h30", st, udev, st["kap0"], "smooth1e-2")
    d2 = rel(r2[D.T_W], rb[D.T_W])
    KK.install_smooth(EH, False)
    try:
        D.reference("wave_rest_h30", st, udev, st["kap0"], "smooth1e-2")
        guard = False
    except RuntimeError:
        guard = True
    out["ref_delta_smoothed"] = {"flux_delta": i2["flux_delta"], "rel_diff_vs_kinked_ref_at_T": d2,
                                 "mixed_flux_refused": guard,
                                 "ok": bool(i2["flux_delta"] == 1e-2 and d2 > 0 and guard)}
    out["f_law"] = {"note": "1D: not applicable (StepA counts FGMRES products and the first-step FD product in its own "
                            "counters; the f-law is checked on the 3D path)", "ok": True}
    return out


def checks_3d():
    import lo1_3d as D
    import e27_krylov as K
    ST, S6, A2M, AL = D.ST, D.S6, D.A2M, D.AL
    jnp = D.jnp
    out = {}
    F_ = D.install_conv()
    out["conv_rule"] = {"class": F_.E1Rule.__name__, "DTOL": F_.E1Rule.DTOL, "STALL": F_.E1Rule.STALL,
                        "cap": ST.Step29.__name__, "ok": F_.E1Rule.__name__ == "DconvRule" and F_.E1Rule.DTOL == 1e-12
                        and F_.E1Rule.STALL == 1e-9 and ST.Step29 is D.Step29Cap}
    ws = AL.weights(C.SETNAME)
    S0, S, ops, cx, gas = D.setup(16, 1.0)
    M = 20
    ref, _ = D.reference(16, 1.0, S, ops)
    dt = M * S.h_rk3
    u0, u1 = S.u, ref[float(M)]
    f0, f1 = ops._f(u0), ops._f(u1)
    hist = {"un1": u0, "fn1": f0, "un": u1, "fn": f1, "Jfn": D.fd_slope(ops, u1, f1)}
    # bare base step first (no L-O1 switch touched yet)
    ub, fub, _, ib = A2M.run_step(cx, dict(hist), dt, ws, "H", gas, F_)
    fu_before = ops._f(u1)
    # phi at x = 0 (L = 0): Krylov forms vs production forms
    rng = np.random.default_rng(0)
    vs = [jnp.asarray(rng.standard_normal(u0.shape)) for _ in range(5)]
    L0 = lambda v: 0.0 * v  # noqa: E731
    w = S6.Norm(u1).w
    D.CUR["w"] = w
    D.install_phi(True, ws)
    F8x, Lhs8x, A8x = D.PHI["forms"]
    pF, pL, pA = D.PHI["orig"]
    r0 = {"F": rel(F8x(L0, dt, vs[0], vs[1], vs[2]), pF(ws, L0, dt, vs[0], vs[1], vs[2])),
          "Lhs": rel(Lhs8x(L0, dt, vs[0], vs[3], vs[4]), pL(ws, L0, dt, vs[0], vs[3], vs[4])),
          "A": rel(A8x(L0, dt, vs[0], vs[3], vs[4]), pA(ws, L0, dt, vs[0], vs[3], vs[4]))}
    out["phi_x0_forms"] = {"rel": r0, "max": fmax(r0.values()), "ok": fmax(r0.values()) <= 1e-14}
    D.install_phi(False, ws)
    # Krylov tolerance self-check at the largest |x| (kappa x 3, M = 20)
    S3 = D.scaled_state(S0, 16, 3.0)
    ops3 = AL.JX.make_ops(S3)
    un = u0
    L3 = lambda v: ops3._jG(un, v)  # noqa: E731
    fn3 = ops3._f(un)
    Nn = fn3 - L3(un)
    import functools
    orig = D._ORIG_PHI_COMB
    res = {}
    assert D.PHI_TOL == 1e-13, D.PHI_TOL
    for tol in (D.PHI_TOL, 1e-14):
        K.phi_comb = functools.partial(orig, tol=tol)
        Fx, Lx, _ = K.make_exact_forms(list(ws.E), scale_fn=lambda: w, unmultiplied=True)
        res[tol] = (np.asarray(Fx(L3, dt, un, Nn, Nn)), np.asarray(Lx(L3, dt, un, Nn, Nn)))
    K.phi_comb = orig
    rt = {"F": rel(res[D.PHI_TOL][0], res[1e-14][0]), "Lhs": rel(res[D.PHI_TOL][1], res[1e-14][1])}
    out["krylov_tol"] = {"rel": rt, "max": fmax(rt.values()), "m_max": K.STATS["m_max"], "ok": fmax(rt.values()) <= 1e-12}
    # switch-off identity: phi on -> off, kink hook installed, then the L-O1 step
    D.install_phi(True, ws)
    D.install_phi(False, ws)
    faces = D.KK.Faces3D(cx, gas)
    fu_after = ops._f(u1)
    ua, fua, _, ia = D.step(cx, dict(hist), dt, ws, gas, F_)
    faces.codes(ua)
    out["switch_off_step"] = {"sha_lo1": sha(ua), "sha_bare": sha(ub), "f_hook_bitwise": sha(fu_before) == sha(fu_after),
                              "stops": [ia["stop"], ib["stop"]], "hook": faces.info,
                              "ok": sha(ua) == sha(ub) and sha(fu_before) == sha(fu_after)}
    out["f_law"] = dict(ia["f_law"])
    out["kappa_x1_is_base"] = {"ok": D.scaled_state(S0, 16, 1.0) is S0}
    return out


def main():
    which = sys.argv[1]
    os.makedirs(OUTD, exist_ok=True)
    if which == "3d":
        import lo1_3d  # noqa: F401  (e31_run before jax)
    out = checks_1d() if which == "1d" else checks_3d()
    out["ALL_OK"] = all(v.get("ok", True) for v in out.values() if isinstance(v, dict))
    out["code_shas"] = C.code_shas()
    C.atomic_json(os.path.join(OUTD, "checks_%s.json" % which), out)
    for k, v in out.items():
        if isinstance(v, dict) and "ok" in v:
            print("%-22s %s" % (k, "PASS" if v["ok"] else "FAIL"), {kk: vv for kk, vv in v.items()
                                                                     if kk in ("max", "max_abs", "rel", "bitwise")})
    print("ALL_OK", out["ALL_OK"], flush=True)
    return 0 if out["ALL_OK"] else 1


if __name__ == "__main__":
    sys.exit(main())
