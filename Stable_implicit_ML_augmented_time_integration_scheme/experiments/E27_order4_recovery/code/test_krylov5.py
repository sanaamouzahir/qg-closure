"""E27 lane O2 machine check (laptop, numpy): the quartic exact-weight Krylov forms (o2_krylov5) against the dense
quartic matrices of o2_h5.StepH5, on the 1D heat Jacobian of both A2 cases at |x|_max in {2, 20, 150, 600}.
F8 includes the dt^2 Wdn Ndot_n term (Ndot_n supplied directly here).  Pass: relative difference <= 1e-9."""
import sys

import numpy as np

import a2_ladder as A
import e27_krylov as K
import e27_step1d as S27
import o2_h5 as H5
import o2_krylov5 as K5

S27.SE.set_weights("B")
for name, c in H5.QB.items():
    assert np.allclose(c, K5.QB[name], atol=1e-15), name
worst = 0.0
rng = np.random.default_rng(1)
for case in ("ewave", "hpulse"):
    P = A.build_case(case)
    for X in (2.0, 20.0, 150.0, 600.0):
        dt = X / P["lambda_max"]
        u = P["U0"]
        f = lambda V: S27.EH.f_full(V, P["dx"], P["kap0"], S27.EH.linear5_left)
        st = H5.StepH5(u, u, f(u), f(u), dt, P["dx"], P["kap0"], dict(S27.SA.ADOPTED, wmode="exact_u"))
        L = lambda v: st.hj.apply(v)
        w = S27.SE.CS.Norm(u).w
        vs = [rng.standard_normal(u.shape) * np.abs(u).max(axis=1, keepdims=True) for _ in range(6)]
        st.Ndn_ext = vs[5]

        class FakeSt:
            _o2_ndn = vs[5]
        F8x, Lhs8x, A8x = K5.make_forms_h5(lambda: FakeSt, lambda: w)
        pairs = [(F8x(L, dt, vs[0], vs[1], vs[2]), st._F8(L, dt, vs[0], vs[1], vs[2])),
                 (Lhs8x(L, dt, vs[0], vs[1], vs[2]), st._Lhs8(L, dt, vs[0], vs[1], vs[2])),
                 (A8x(L, dt, vs[0], vs[3], vs[4]), st._A8(L, dt, vs[0], vs[3], vs[4]))]
        rs = [np.linalg.norm((a - b) * w) / np.linalg.norm(b * w) for a, b in pairs]
        worst = max(worst, max(rs))
        print(case, "x", X, "rel diffs", ["%.1e" % r for r in rs], "m_max", K.STATS["m_max"])
print("WORST", worst, "PASS" if worst <= 1e-9 else "FAIL")
sys.exit(0 if worst <= 1e-9 else 1)
