"""T1 self-test of the shared library e28_precond.py (run before every sweep; writes results/T1/selftest.json).
Checks: (1) ws-parameterised step algebra == production e8_formulas (option B) bitwise; (2) mu^-1 by the two shifted
eliminations (partial fractions, scalar LU) vs dense mu(B)^-1 (relative <= 1e-12) for hc / ad / iso; (3) F2-direct
the same; (4) FD chord product vs dense linear-weight chord (expected ~1e-6, FD truncation); (5) matrix-free A_lin vs
dense; (6) heat block H vs dense E(X)^-1 v (6c = frozen-kappa CG + one exact Richardson correction: inexact by design); (7) GCRO true residual <= tol on
the real chord.  Usage: python t1_selftest.py"""
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e28_precond as P  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "results", "T1")
os.makedirs(RES, exist_ok=True)


def rel(a, b):
    return float(np.linalg.norm(np.ravel(a - b)) / max(np.linalg.norm(np.ravel(b)), 1e-300))


def main():
    ws = P.get_ws()
    out = {"ws": ws.name, "checks": {}}
    ck = out["checks"]
    rng = np.random.default_rng(1)
    for name, cfl in (("spot_rest_h30", 4.0), ("wave_m03_h30", 2.0), ("wave_rest_h0", 3.0)):
        st = P.build_state(name)
        dt = P.dt_of_cfl(st, cfl)
        un1, un, _ = P.start_pair(st, dt)
        fn, fn1 = P.f_lin(un, st["dx"], st["kap0"]), P.f_lin(un1, st["dx"], st["kap0"])
        s = P.Step28(un, un1, fn, fn1, dt, st["dx"], st["kap0"], ws)
        v = rng.standard_normal(un.shape)
        tag = "%s_cfl%g" % (name, cfl)
        # (1) algebra vs production
        if ws.name == "optionB":
            Jv = s.jfd_n(v)
            JJv = s.jfd_n(Jv)
            a = P.A8w(ws, s.L, dt, v, Jv, JJv)
            b = P.SA.FM.A8(s.L, dt, v, Jv, JJv)
            ck[tag + "_A8_vs_prod"] = rel(a, b)
            ck[tag + "_Lhs8_vs_prod"] = rel(P.Lhs8w(ws, s.L, dt, un, fn, Jv), P.SA.FM.Lhs8(s.L, dt, un, fn, Jv))
            ck[tag + "_F8_vs_prod"] = rel(P.F8w(ws, s.L, dt, un, fn, fn1), P.SA.FM.F8(s.L, dt, un, fn, fn1))
        # (2)/(3) mu^-1 vs dense
        n = un.size
        for ac in ("hc", "ad", "iso", "dop"):
            form = "F2" if ac == "dop" else "F1"
            pr = s.make_prec(form, ac=ac, scalar="lu", f2_route="direct")
            Bd = pr.Bm.toarray()
            mu = np.eye(n) - ws.a1 * Bd + ws.a2 * Bd @ Bd
            z = pr.mu_inv(v)
            ck["%s_muinv_%s_vs_dense" % (tag, ac)] = rel(mu @ z.ravel(), v.ravel())
            if ac == "dop":
                prt = s.make_prec("F2", scalar="lu", f2_route="t6")
                ck[tag + "_muinv_dop_t6direct_vs_F2direct"] = rel(prt.mu_inv(v), z)
                prt = s.make_prec("F2", tau_S=1e-10, f2_route="t6")
                ck[tag + "_muinv_dop_t6gmres1e-10_vs_F2direct"] = rel(prt.mu_inv(v), z)
            if ac == "hc":
                T6 = P._t6()
                Bt6 = T6.B_sparse(T6.build_lac(un, dt, st["dx"], "F1", ws, kap0=st["kap0"])).toarray()
                ck[tag + "_F1_B_vs_T6_F1_B"] = rel(Bd, Bt6)
                prc = s.make_prec("F1", ac="hc", scalar="cocg", tau_S=1e-10)
                ck[tag + "_muinv_hc_cocg1e-10_vs_lu"] = rel(prc.mu_inv(v), z)
        # (4) FD chord vs dense chord
        Ad = s.Adense()
        ck[tag + "_chordFD_vs_dense"] = rel(s.A(v), (Ad @ v.ravel()).reshape(v.shape))
        # (5) A_lin matrix-free vs dense
        pa = s.make_prec("ALIN", ac="hc")
        p3 = s.make_prec("F3", base="F1", k=1)
        ck[tag + "_Alin_mf_vs_dense"] = rel(p3.Alin_mv(v), (pa.Alin @ v.ravel()).reshape(v.shape))
        # (6) H vs dense E(X)^-1
        if st["kap0"] > 0:
            X = dt * s.Ldense()
            Em = P.EW.polymat_asc(ws.E, X, np.eye(n))
            ph = s.make_prec("H")
            zt = np.linalg.solve(Em, v.ravel())
            ck[tag + "_H_vs_denseEinv_tau_cg1e-3"] = rel(ph.apply(v).ravel(), zt)
            ck[tag + "_H_vs_denseEinv_tau_cg1e-12"] = rel(s.make_prec("H", tau_cg=1e-12).apply(v).ravel(), zt)
        # (7) GCRO on the real chord
        for form in ("H", "F1"):
            pr = s.make_prec(form)
            d, rec = s.inner_solve(pr, 1e-6, cap=300)
            ck["%s_gcro_%s_its" % (tag, form)] = rec["its"]
            ck["%s_gcro_%s_true_rel" % (tag, form)] = rec["true_rel"]
            ck["%s_gcro_%s_status" % (tag, form)] = rec["status"]
    for k, v in ck.items():
        print(k, v)
    json.dump(out, open(os.path.join(RES, "selftest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
