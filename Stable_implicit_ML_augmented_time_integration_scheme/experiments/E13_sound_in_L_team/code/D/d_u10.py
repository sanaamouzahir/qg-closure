"""E13 PART_D task D4 (U10): why the pilot's frozen-at-u_n residual ('Gwn', through Step9 on the 1D-equivalent 64x2x2
toy) needed 10 passes at rest y = 2 where the 1D numpy step (Part F 'G frozen at u_n') needed 3, although the answers
agree to 1e-9.  Both paths are instrumented on IDENTICAL states (rest wave, 16 cells/wavelength, amplitude 1e-4,
relaxed weights, sound in L, floored norm, production tolerances e8_paths.NEW / c4_step.CFG, production stop rule).
Stage-by-stage comparison at step 1 (first difference wins):
  (s1) the history pieces N_n, N_{n-1}; (s2) F; (s3) the predictor u^P; (s4) G at the SAME u (the 1D u^P);
  (s5) the chord product A v and (s6) M^-1 v on the same random v; (s7) the per-pass G/G0 sequence and the distance of
  every iterate from the converged root u* (pilot Gwn, tight solve).
Hypothesis arms on the pilot (one change each): 'pred_scaled' (predictor FGMRES in Norm-scaled variables, as the 1D
step), 'chordFD' (chord product = FD of fwn at u_n with epsA = 1e-7, as the 1D step instead of the exact JVP), and the
swap test (pilot started from the 1D u^P; 1D started from the pilot u^P).  Then 5-step marches of every arm.
Usage: python d_u10.py [--y 2.0]  -> results/D/d_u10_y<y>.json"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d_toy_g as TG  # noqa: E402
import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402

DT = TG.DT
C, S6, S8, WK, P, ST, AC, W8, W9 = DT.C, DT.S6, DT.S8, DT.WK, DT.P, DT.ST, DT.AC, DT.W8, DT.W9
sys.path.insert(0, os.path.join(DT.E13, "code", "base"))
import stepF as SF  # noqa: E402
SF.install_relaxed_weights()            # in memory, into the shared e8_weights module (Step9 also installs relaxed)
CS, EU = SF.CS, SF.EU
FM = CS.B.FM
assert W8.WD == W9.WD, "relaxed weights not installed in the shared weights module"
OUT = DT.OUT
N, dx = TG.N1, 1.0 / TG.N1


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


class Rec:
    """Mixin: record every iterate passed to Geval (u^P first, then one per pass) and the predictor output."""
    def Geval(self, u, F):
        self.iters = getattr(self, "iters", [])
        self.iters.append(u)
        return super().Geval(u, F)


def pilot_class(chordFD=False, uP_override=None):
    S9 = ST.make_step_class()

    class Pil(Rec, S9):
        def jfd_n(self, v):
            if not chordFD:
                return S9.jfd_n(self, v)
            nv = float(jnp.linalg.norm(v))
            if nv == 0.0:
                return jnp.zeros_like(v)
            self.n_jvpz += 1
            e = 1e-7 * (1.0 + self.unl2) / nv          # unl2 = |u_n|_2 (Step8), the 1D epsA formula
            return (self.fp["fwn"](self.un + e * v, self.Wn) - self.fn) / e

        def run(self, phase_diag=True):
            if uP_override is not None:
                saved = ST.make_pred

                def mp(step, scaled=False):
                    def pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
                        return uP_override, {"fgmres_its": 0, "kind_detail": "override"}, None
                    return pred
                ST.make_pred = mp
                try:
                    return S9.run(self, phase_diag)
                finally:
                    ST.make_pred = saved
            return S9.run(self, phase_diag)
    return Pil


def oned_class(uP_override=None):
    Base = SF.make_step_g("un")

    class One(Rec, Base):
        def predictor(self, Nn, Nn1):
            if uP_override is not None:
                return uP_override.copy(), {"fgmres_its": 0, "status": "override", "pc_cg_its": []}
            x, info = Base.predictor(self, Nn, Nn1)
            return x, info
    return One


def run_pilot(cx, hist, dt, c, cls):
    st = cls(cx, hist, dt, c)
    u, f, _, info = st.run(phase_diag=False)
    return st, u, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--y", type=float, default=2.0)
    ap.add_argument("--nsteps", type=int, default=5)
    a = ap.parse_args()
    TG.install()
    y = a.y
    s6 = DT.s6_of(N)
    dt = y / s6 * dx
    un1_1, un_1 = TG.wave_state(N, -dt, 0.0, 1), TG.wave_state(N, 0.0, 0.0, 1)
    fn1_1, fn_1 = EU.f_euler(un1_1, dx), EU.f_euler(un_1, dx)
    cx = TG.Ctx1D(un_1, 0.0)
    hist = cx.start_hist(TG.to3d(un1_1), TG.to3d(un_1))
    c9 = dict(P.NEW, resid="Gwn", mfloor=True)
    out = {"doc": __doc__, "y": y, "dt": dt, "stages": {}}
    S = out["stages"]
    # ---- (s1) history pieces
    S["f_n_pilot_vs_1D"] = rel(TG.to1d(hist["fn"]), fn_1)
    S["f_n-1_pilot_vs_1D"] = rel(TG.to1d(hist["fn1"]), fn1_1)
    # ---- build both steps (no run yet) to compare the operators
    Pil = pilot_class()
    st9 = Pil(cx, hist, dt, c9)
    One = oned_class()
    st1 = One(un_1, un1_1, fn_1, fn1_1, dt, dx, mfloor=1.0)
    S["norm_scales_pilot"] = st9.norm.scales
    S["norm_floor_pilot"] = st9.norm_floor
    S["norm_w_ratio_pilot_over_1D_(rho,m,E)"] = [float(np.asarray(st9.norm.w)[i].ravel()[0] / st1.norm.w[j, 0])
                                                  for i, j in ((0, 0), (1, 1), (4, 2))]
    old = W9.install(W8)[0]
    try:
        L9, L1 = st9.L, st1.L
        Nn9, Nn19 = hist["fn"] - L9(hist["un"]), hist["fn1"] - L9(hist["un1"])
        Nn1_, Nn11_ = fn_1 - L1(un_1), fn1_1 - L1(un1_1)
        S["N_n_pilot_vs_1D"] = rel(TG.to1d(Nn9), Nn1_)
        F9 = FM.F8(L9, dt, hist["un"], Nn9, Nn19)
        F1 = FM.F8(L1, dt, un_1, Nn1_, Nn11_)
        S["F_pilot_vs_1D"] = rel(TG.to1d(F9), F1)
        rng = np.random.default_rng(5)
        v1 = rng.standard_normal(un_1.shape) * np.array([[1e-4], [1e-4], [1e-4]])
        v3 = TG.to3d(v1)
        S["L_tot_v_pilot_vs_1D"] = rel(TG.to1d(L9(v3)), L1(v1))
        S["chord_Av_pilot_vs_1D"] = rel(TG.to1d(st9.A(v3)), st1.A(v1))
        mh = ST.MAc(st9.ac, dt, 1e-3, W8.GAMMA)
        S["Minv_v_pilot_vs_1D_(tau_cg 1e-3)"] = rel(TG.to1d(mh.apply(v3)), st1.Minv(v1))
        mh10 = ST.MAc(st9.ac, dt, 1e-10, W8.GAMMA)
        st1.c = dict(st1.c, tau_cg=1e-10)
        S["Minv_v_pilot_vs_1D_(tau_cg 1e-10)"] = rel(TG.to1d(mh10.apply(v3)), st1.Minv(v1))
        st1.c = dict(st1.c, tau_cg=1e-3)
    finally:
        W9.restore(W8, old)
    print("stages", json.dumps(S, default=str), flush=True)
    # ---- converged root u* (pilot Gwn, tight)
    saved, sr1 = S8.S0Rule, CS.S0Rule
    S8.S0Rule = DT.TightS0
    try:
        stT, uT, iT = run_pilot(cx, hist, dt, dict(c9, tau_in=1e-9, inner_cap=200, outer_cap=15), pilot_class())
    finally:
        S8.S0Rule = saved
    out["tight_Gwn"] = {"stop": iT["stop_fired"], "passes": iT["m_outer"], "G": [o["G_over_G0"] for o in iT["outer"]]}
    nrm = stT.norm

    def trace(st, info, threeD=True):
        it = [x if threeD else TG.to3d(x) for x in st.iters]
        if threeD:
            Gs = [o["G_over_G0"] for o in info["outer"]]
            inner = [o["fgmres_its"] for o in info["outer"]]
            g0 = info["G0"]
            stop = info["stop_fired"]
            pred = info["pred"].get("fgmres_its")
        else:
            Gs = [o["G_over_G0"] for o in info["outer"]]
            inner = info["inner_its_per_pass"]
            g0 = info["G0"]
            stop = info["stop"]
            pred = info["pred"].get("fgmres_its")
        return {"stop": stop, "passes": len(Gs), "G0": g0, "G_over_G0": Gs, "inner": inner, "pred_its": pred,
                "dist_to_root_per_iterate": [nrm(x - uT) for x in it],
                "dist_uP_to_root": nrm(it[0] - uT)}
    arms = {}
    # 1D production
    st1 = One(un_1, un1_1, fn_1, fn1_1, dt, dx, mfloor=1.0)
    u1, _, i1 = st1.run()
    arms["1D"] = trace(st1, i1, threeD=False)
    uP1 = st1.iters[0]
    # pilot production / variants
    for nm, cls, cc in (("pilot", pilot_class(), c9), ("pilot_pred_scaled", pilot_class(), dict(c9, pred_scaled=True)),
                        ("pilot_chordFD", pilot_class(chordFD=True), c9),
                        ("pilot_from_1D_uP", pilot_class(uP_override=TG.to3d(uP1)), c9)):
        st, u, inf = run_pilot(cx, hist, dt, cc, cls)
        arms[nm] = trace(st, inf)
        arms[nm]["answer_vs_1D_rel_step"] = rel(TG.to1d(u), u1) * np.linalg.norm(u1) / np.linalg.norm(u1 - un_1)
        if nm == "pilot":
            uP9 = np.asarray(st.iters[0])
        print(nm, json.dumps(arms[nm], default=str)[:600], flush=True)
    st1b = oned_class(uP_override=TG.to1d(uP9))(un_1, un1_1, fn_1, fn1_1, dt, dx, mfloor=1.0)
    u1b, _, i1b = st1b.run()
    arms["1D_from_pilot_uP"] = trace(st1b, i1b, threeD=False)
    S["uP_pilot_vs_1D"] = rel(TG.to1d(uP9), uP1)
    S["uP_dist_to_root_pilot"] = arms["pilot"]["dist_uP_to_root"]
    S["uP_dist_to_root_1D"] = arms["1D"]["dist_uP_to_root"]
    out["arms_step1"] = arms
    print("1D", json.dumps(arms["1D"], default=str)[:600], flush=True)
    print("1D_from_pilot_uP", json.dumps(arms["1D_from_pilot_uP"], default=str)[:600], flush=True)
    json.dump(out, open(os.path.join(OUT, "d_u10_y%g.json" % y), "w"), indent=1, default=str)
    # ---- 5-step marches, production stop rule (pass counts per step)
    mar = {}
    for nm, cls, cc in (("pilot", pilot_class(), c9), ("pilot_pred_scaled", pilot_class(), dict(c9, pred_scaled=True)),
                        ("pilot_chordFD", pilot_class(chordFD=True), c9)):
        h = dict(hist)
        rows = []
        for k in range(a.nsteps):
            st = cls(cx, h, dt, cc)
            u, f, _, inf = st.run(phase_diag=False)
            rows.append({"passes": inf["m_outer"], "stop": inf["stop_fired"], "inner": [o["fgmres_its"] for o in inf["outer"]],
                         "G": [o["G_over_G0"] for o in inf["outer"]], "pred_its": inf["pred"].get("fgmres_its")})
            if not bool(S6._isfin(u)):
                break
            h = {"un1": h["un"], "un": u, "fn1": h["fn"], "fn": f, "Jfn": cx.jf(u, f)}
        mar[nm] = rows
        print("march", nm, [(r["passes"], r["stop"]) for r in rows], flush=True)
    U, U1, F_, F1_ = un_1, un1_1, fn_1, fn1_1
    rows = []
    for k in range(a.nsteps):
        st = One(U, U1, F_, F1_, dt, dx, mfloor=1.0)
        u, f, inf = st.run()
        rows.append({"passes": inf["passes"], "stop": inf["stop"], "inner": inf["inner_its_per_pass"],
                     "G": [o["G_over_G0"] for o in inf["outer"]], "pred_its": inf["pred"].get("fgmres_its")})
        U1, U, F1_, F_ = U, u, F_, f
    mar["1D"] = rows
    print("march 1D", [(r["passes"], r["stop"]) for r in rows], flush=True)
    out["marches"] = mar
    json.dump(out, open(os.path.join(OUT, "d_u10_y%g.json" % y), "w"), indent=1, default=str)
    print("done", flush=True)


if __name__ == "__main__":
    main()
