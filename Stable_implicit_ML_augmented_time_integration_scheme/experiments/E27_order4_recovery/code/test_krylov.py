"""E27 machine check of e27_krylov (laptop, numpy): Krylov phi-combinations and the exact-weight F8/Lhs8/A8 forms (UNMULTIPLIED form)
against the dense matrix-function versions of e27_step1d (expm of the augmented block matrix), on the 1D heat Jacobian
of both A2 cases at |x|_max in {2, 20, 150, 600}.  Pass: relative difference <= 1e-9 everywhere."""
import sys
import numpy as np
import e27_step1d as S27
import e27_krylov as K
import a2_ladder as A

S27.SE.set_weights("B")
for name, c in S27.HB.items():
    assert np.allclose(c, K.HB[name], atol=1e-15), (name, c, K.HB[name])
worst = 0.0
rng = np.random.default_rng(0)
for case in ("ewave", "hpulse"):
    P = A.build_case(case)
    for X in (2.0, 20.0, 150.0, 600.0):
        dt = X / P["lambda_max"]
        u = P["U0"]
        f = lambda V: S27.EH.f_full(V, P["dx"], P["kap0"], S27.EH.linear5_left)
        st = S27.Step27(u, u, f(u), f(u), dt, P["dx"], P["kap0"], dict(S27.SA.ADOPTED, wmode="exact_u"))
        L = lambda v: st.hj.apply(v)
        w = S27.SE.CS.Norm(u).w
        F8x, Lhs8x, A8x = K.make_exact_forms(None, lambda: w, unmultiplied=True)
        vs = [rng.standard_normal(u.shape) * np.abs(u).max(axis=1, keepdims=True) for _ in range(5)]
        pairs = [(F8x(L, dt, vs[0], vs[1], vs[2]), st._F8(L, dt, vs[0], vs[1], vs[2])),
                 (Lhs8x(L, dt, vs[0], vs[1], vs[2]), st._Lhs8(L, dt, vs[0], vs[1], vs[2])),
                 (A8x(L, dt, vs[0], vs[3], vs[4]), st._A8(L, dt, vs[0], vs[3], vs[4]))]
        if X <= 20.0:                                     # rational_u via fun_apply vs dense (3D isolating arm; |x| <= 25 in 3D)
            st2 = S27.Step27(u, u, f(u), f(u), dt, P["dx"], P["kap0"], dict(S27.SA.ADOPTED, wmode="rational_u"))
            F8u, Lhs8u, A8u = K.make_rational_u_forms(S27.W8, lambda: w)
            pairs += [(F8u(L, dt, vs[0], vs[1], vs[2]), st2._F8(L, dt, vs[0], vs[1], vs[2])),
                      (Lhs8u(L, dt, vs[0], vs[1], vs[2]), st2._Lhs8(L, dt, vs[0], vs[1], vs[2])),
                      (A8u(L, dt, vs[0], vs[3], vs[4]), st2._A8(L, dt, vs[0], vs[3], vs[4]))]
        for a, b in pairs:
            r = np.linalg.norm((a - b) * w) / np.linalg.norm(b * w)
            worst = max(worst, r)
        print(case, "x", X, "rel diffs", ["%.1e" % (np.linalg.norm((a - b) * w) / np.linalg.norm(b * w)) for a, b in pairs],
              "stats", dict(K.STATS))
print("WORST", worst, "PASS" if worst <= 1e-9 else "FAIL")
sys.exit(0 if worst <= 1e-9 else 1)
