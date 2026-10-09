"""PART_W copy of PART_E code/E/stepE.py (sha aa7f4004...): adds weight set "W" from env W_SET.
E13 PART_E: one configurable 1D step = the heat-only production step OR the sound-in-L step, both WITH heat.

Built from base/c4_step.Step1D (sound-in-L prototype) and E8 e8_step.Step8 / e8_scheme.MHeat / pred_exactL_pc (production
heat-only step), mirrored in 1D numpy.  Step algebra imported unchanged from production e8_formulas (F8, Lhs8, NNd, A8);
FGMRES, S0Rule and Norm imported unchanged from base/c4_step (line-for-line ports of production).

cfg keys (one change at a time; every arm is a cfg):
  L     'heat'     : L = exact heat Jacobian at u_n (E row, incl. the kappa' part and the rho/m coupling)    [production]
        'heat+ac'  : L = exact heat Jacobian + L_ac at rest (lac1d D6 operator, velocity dropped)              [sound in L]
  M     'heat_er'  : (I - gamma dt L_kappa)^5 by five energy-row Jacobi-CG solves (frozen kappa, no rho/m coupling, other
                     rows pass through; symmetric form (D_cv - g Lk) y = r_E, r_E <- D_cv y; initial residual applied as
                     production does, so CG matvecs = its + 1 per solve)                                         [production]
        'elim'     : five lac1d elimination solves of (I - gamma dt (L_ac + K_sym)) (Jacobi-CG on S, 'sym' heat)  [sound in L]
  pred  'er'       : exact-L SBDF2 on the energy-row reduction (rho, m rows pass through; B w = w - (2/3) dt L_EE w,
                     L_EE exact; FGMRES(10) unscaled, right-preconditioned by the energy-row Jacobi-CG of (I - (2/3) dt
                     L_kappa) at tau_cg_pred)                                                                    [production]
        'full3'    : FGMRES(10) on the full 3-field (I - (2/3) dt L) in norm-scaled variables, preconditioned by the
                     elimination of (I - (2/3) dt (L_ac + K_sym))                                                [sound in L]
  resid 'full'     : full WENO5-Z f (+ heat) inside G; chord product = FD of the full f at u_n                  [production]
        'frozen_un': WENO5-Z nonlinear weights captured at u_n and held inside G and the chord product (heat term is
                     smooth and stays exact); the full f(u_{n+1}) is returned for the history (1 extra f)         [sound in L]
  norm  'prod'     : production per-field max of u_n;  'floor': momentum scale max(max|m|, mean(rho) mean(c))
  weights 'B' | 'relaxed'  (switched in memory in the production weights module; restored by set_weights('B'))
Counting (every operation actually performed is counted; cost.py converts with measured laptop time ratios):
  f (full f or frozen-weight f, each with heat), wcap (WENO weight capture), Lh (exact heat Jacobian, 3 fields),
  LEE (exact energy-row heat products in the energy-row predictor), Lac (L_ac application = 3 D6), Sh (heat-only CG
  matvec), Sel (elimination CG matvec), elim (fixed part of one elimination factor solve: 3 D6 + scalings)."""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, "..", "base"))
sys.path.insert(0, HERE)
sys.path.insert(1, BASE)
import bc_common as B  # noqa: E402  (read-only import of production e8_weights / e8_formulas)
import c4_step as CS  # noqa: E402
import lac1d as LA  # noqa: E402
import stepF as SF  # noqa: E402  (weights_at, f_frozen only; does NOT install relaxed weights on import)
import wE_euler1dh as EH  # noqa: E402
sys.path.insert(2, os.path.abspath(os.path.join(HERE, '..', 'tools')))
import stop_rule as SR  # noqa: E402  (USER RULING 2026-10-07 stop rule, shared E13 implementation)

W, FM = B.W, B.FM
GAM = EH.GAM
OPTB = {k: tuple(getattr(W, k)) for k in ("WNP1", "WN", "WNM1", "WD")}
_co = json.load(open(os.path.join(BASE, "partE_res", "partE_b4_4_0.json")))["coeffs"]
RELAXED = {"WNP1": tuple(_co["n1"]), "WN": tuple(_co["nn"]), "WNM1": tuple(_co["nm"]), "WD": tuple(_co["nd"])}
assert abs(RELAXED["WNP1"][1] - (-0.6463455772362057)) < 1e-15 and abs(OPTB["WNP1"][1] - (-0.6274543117664)) < 1e-12
_cq = json.load(open(os.path.join(HERE, "..", "..", "results", "C", "weights_ssp_R2_d4.json")))   # PART_C q==0 set (read-only)
Q0 = {"WNP1": tuple(_cq["n1"]), "WN": tuple(_cq["nn"]), "WNM1": tuple(_cq["nm"]), "WD": tuple(_cq["nd"])}
WSETS = {"B": OPTB, "relaxed": RELAXED, "q0": Q0}
# PART_W: an extra set "W" from the JSON named by env W_SET (n1, nn, nm, nd; gamma must be production; P5 must be 0).
# Machine checks: joint order conditions, q == 0, production-formula compatibility (w_lin.assert_set / assert_prod_compatible).
if os.environ.get("W_SET"):
    import w_lin as _WL
    _ws = _WL.load_set(os.environ["W_SET"])
    assert abs(_ws["gamma"] - float(W.GAMMA)) < 1e-15, "wE_stepE supports the production gamma only"
    _WL.assert_set(_ws, need_q0=True)
    _WL.assert_prod_compatible(_ws)
    WSETS["W"] = {"WNP1": tuple(_ws["n1"]), "WN": tuple(_ws["nn"]), "WNM1": tuple(_ws["nm"]), "WD": tuple(_ws["nd"])}
    W_NAME = _ws["name"]
_CUR = ["B"]


def set_weights(name):
    src = WSETS[name]
    for k, v in src.items():
        setattr(W, k, v)
    _CUR[0] = name


def cur_weights():
    assert tuple(W.WNP1) == WSETS[_CUR[0]]["WNP1"]
    return _CUR[0]


PROD = {"tau_P": 1e-3, "tau_cg_pred": 1e-3, "tau_in": 1e-3, "inner_cap": 100, "outer_cap": 10, "restart": 10,
        "tau_cg": 1e-3, "pred_maxit": 3000, "cg_maxit": 3000, "fx_maxit": 300}
HEATONLY = dict(PROD, L="heat", M="heat_er", pred="er", resid="full", norm="prod", weights="B")
SIL = dict(PROD, L="heat+ac", M="elim", pred="full3", resid="frozen_un", norm="floor", weights="relaxed")


def f_frozen_h(U, dx, wts, kap0):
    out = SF.f_frozen(U, dx, wts)
    if kap0 != 0.0:
        out[2] = out[2] + EH.heat_term(U, dx, kap0)
    return out


class StepE:
    def __init__(self, un, un1, fn, fn1, dt, dx, kap0, cfg):
        self.c = dict(cfg)
        assert cur_weights() == self.c["weights"], "weights in memory != cfg"
        self.un, self.un1, self.fn, self.fn1 = un, un1, fn, fn1
        self.dt, self.dx, self.kap0 = float(dt), dx, float(kap0)
        self.cnt = {k: 0 for k in ("f", "wcap", "Lh", "LEE", "Lac", "Sh", "Sel", "elim")}
        Ls = self.c.get("L_at_state")            # DIAGNOSTIC: build L (and M's operators) at a fixed state instead of u_n
        Ls = un if Ls is None else Ls
        self.hj = EH.HeatJac(Ls, dx, self.kap0)
        rho, u, p = EH.prim(Ls)
        self.rho, self.Dcv = rho, rho * EH.CV
        need_ac = self.c["L"] == "heat+ac" or self.c["M"] in ("elim", "elim_x") or self.c["pred"] == "full3"
        if need_ac:
            kap = (lambda T: self.kap0 * T ** 3) if self.kap0 > 0 else None
            self.ac = LA.Acoustic(LA.Background(rho, u, p, dx, kap), "sym" if self.kap0 > 0 else None)
        if self.c["M"] in ("heat_er", "heat_x") or self.c["pred"] == "er":
            self.kf = self.hj.kf                       # frozen-kappa faces at u_n (production L_kappa)
            self.dK = LA.diagLk(self.kf, dx)
        mfl = None
        if self.c["norm"] == "floor":
            rn_, _, pn_ = EH.prim(un)
            mfl = float(np.mean(rn_) * np.mean(np.sqrt(GAM * pn_ / rn_)))
        self.norm = CS.Norm(un, mfl)
        self.mfloor = mfl
        self.unl2 = float(np.linalg.norm(un))
        if self.c["resid"] == "frozen_un":
            self.cnt["wcap"] += 1
            self.wG = SF.weights_at(un)
            self.fz_n = self.fG(un)
        self.cg_its = []          # CG iterations per factor solve (M and predictor preconditioner)
        self.fx_its = []          # FGMRES iterations per exact factor solve (M = heat_x / elim_x)

    # ------------------------------------------------------------------ operators
    def f(self, u):
        self.cnt["f"] += 1
        return EH.f_full(u, self.dx, self.kap0)

    def fG(self, u):
        self.cnt["f"] += 1
        return f_frozen_h(u, self.dx, self.wG, self.kap0)

    def Lac(self, v):
        self.cnt["Lac"] += 1
        dx, h = self.dx, self.ac.bg.h
        return np.stack([-LA.D6(v[1], dx), -(GAM - 1.0) * LA.D6(v[2], dx), -LA.D6(h * v[1], dx)])

    def L(self, v):
        self.cnt["Lh"] += 1
        out = self.hj.apply(v)
        if self.c["L"] == "heat+ac":
            out = out + self.Lac(v)
        return out

    # heat-only energy-row CG (production kern.cg on S y = D y - g Lk y, Jacobi dS = D - g dK, y0 = 0, r = b - S(y0))
    def cg_heat(self, b, g, tol):
        D, kf, dx = self.Dcv, self.kf, self.dx

        def S(y):
            self.cnt["Sh"] += 1
            return D * y - g * LA.Lk(kf, y, dx)
        dS = D - g * self.dK
        y = np.zeros_like(b)
        bn = np.linalg.norm(b)
        r = b - S(y)
        z = r / dS
        p = z.copy()
        rz = r @ z
        rn = np.linalg.norm(r)
        k = 0
        while k < self.c["cg_maxit"] and rn > tol * bn and np.isfinite(rn):
            q = S(p)
            al = rz / (p @ q)
            y = y + al * p
            r = r - al * q
            z = r / dS
            rz2 = r @ z
            p = z + (rz2 / rz) * p
            rz = rz2
            rn = np.linalg.norm(r)
            k += 1
        self.cg_its.append(k)
        return y

    def elim(self, r, g, tol):
        self.cnt["elim"] += 1
        z, info = self.ac.factor_solve(r, g, tol=tol)
        self.cnt["Sel"] += info["cg_its"]
        self.cg_its.append(info["cg_its"])
        return z

    def factor_heat_x(self, r, g, tol):
        """EXACT heat factor (I - g L_heat) z = r by the energy-row reduction (D1.6 identity, as e6_core.FactorSolver /
        pred_exactL_pc): z_rho = r_rho, z_m = r_m, (I - g L_EE) z_E = r_E + g (L [r_rho, r_m, 0])_E, L_EE exact (kappa'),
        FGMRES(10) to tol, right-preconditioned by D_cv * (frozen-kappa Jacobi-CG) at tol."""
        self.cnt["LEE"] += 1
        rhs = r[2] + g * self.hj.coupling(r)

        def Bop(w):
            self.cnt["LEE"] += 1
            return w - g * self.hj.LEE(w)
        x, rec = CS.fgmres(Bop, lambda q: self.Dcv * self.cg_heat(q, g, tol), rhs, 10, tol, self.c["fx_maxit"])
        self.fx_its.append(rec["its"])
        z = r.copy()
        z[2] = x
        return z

    def factor_sil_x(self, r, g, tol):
        """EXACT sound-in-L factor (I - g (L_ac + L_heat)) z = r (L_heat exact: kappa' and rho/m coupling): 3-field
        FGMRES(10) to tol, right-preconditioned by the lac1d elimination ('sym' frozen-kappa heat) at tol."""
        n = r.shape

        def Aop(y):
            y = y.reshape(n)
            return (y - g * self.L(y)).ravel()
        x, rec = CS.fgmres(Aop, lambda q: self.elim(q.reshape(n), g, tol).ravel(), r.ravel(), 10, tol, self.c["fx_maxit"])
        self.fx_its.append(rec["its"])
        return x.reshape(n)

    def Minv(self, v):
        g = B.GAMMA_W * self.dt
        z = v
        for _ in range(5):
            if self.c["M"] == "heat_er":
                z = z.copy()
                z[2] = self.Dcv * self.cg_heat(z[2], g, self.c["tau_cg"])
            elif self.c["M"] == "heat_x":
                z = self.factor_heat_x(z, g, self.c["tau_cg"])
            elif self.c["M"] == "elim_x":
                z = self.factor_sil_x(z, g, self.c["tau_cg"])
            else:
                z = self.elim(z, g, self.c["tau_cg"])
        return z

    def jfd_n(self, v):
        nv = np.linalg.norm(v)
        if nv == 0.0:
            return np.zeros_like(v)
        e = CS.EPS_C * (1.0 + self.unl2) / nv
        if self.c["resid"] == "frozen_un":
            return (self.fG(self.un + e * v) - self.fz_n) / e
        return (self.f(self.un + e * v) - self.fn) / e

    def A(self, v):
        Jv = self.jfd_n(v)
        return FM.A8(self.L, self.dt, v, Jv, self.jfd_n(Jv))

    def Geval(self, u, F):
        ff = self.fG if self.c["resid"] == "frozen_un" else self.f
        fu = ff(u)
        nfu = np.linalg.norm(fu)
        e = CS.EPS_C * (1.0 + np.linalg.norm(u)) / nfu if nfu > 0 else 0.0
        Jfu = (ff(u + e * fu) - fu) / e if e > 0 else np.zeros_like(fu)
        N, Nd = FM.NNd(self.L, u, fu, Jfu)
        return F - FM.Lhs8(self.L, self.dt, u, N, Nd), fu

    # ------------------------------------------------------------------ predictors
    def predictor(self, Nn, Nn1):
        dt = self.dt
        b = (2.0 / 3.0) * (2.0 * self.un - 0.5 * self.un1 + dt * (2.0 * Nn - Nn1))
        g = (2.0 / 3.0) * dt
        ncg0 = len(self.cg_its)
        if self.c["pred"] == "er":
            c0 = self.hj.coupling(b)
            self.cnt["LEE"] += 1
            rhsE = b[2] + g * c0

            def Bop(w):
                self.cnt["LEE"] += 1
                return w - g * self.hj.LEE(w)
            x, rec = CS.fgmres(Bop, lambda r: self.Dcv * self.cg_heat(r, g, self.c["tau_cg_pred"]), rhsE, 10,
                               self.c["tau_P"], self.c["pred_maxit"])
            uP = b.copy()
            uP[2] = x
        else:
            w = self.norm.w
            x, rec = CS.fgmres(lambda y: (y / w - g * self.L(y / w)) * w,
                               lambda y: self.elim(y / w, g, self.c["tau_cg_pred"]) * w, b * w, 10, self.c["tau_P"],
                               self.c["pred_maxit"])
            uP = x / w
        return uP, {"fgmres_its": rec["its"], "status": rec["status"], "pc_cg_its": self.cg_its[ncg0:]}

    # ------------------------------------------------------------------ the step
    def run(self, wall_limit=None):
        t0 = time.perf_counter()
        c, dt, L, nrm, w = self.c, self.dt, self.L, self.norm, self.norm.w
        Nn, Nn1 = self.fn - L(self.un), self.fn1 - L(self.un1)
        uP, pinfo = self.predictor(Nn, Nn1)
        F = FM.F8(L, dt, self.un, Nn, Nn1)
        u = uP
        Gk, fu = self.Geval(u, F)
        g0 = nrm(Gk)
        s0 = SR.RulingRule(g0)
        outer = []
        status, fired = "not_converged", "cap_hit"
        if not np.isfinite(g0):
            status, fired = "nonfinite", "nonfinite_before_solve"
        else:
            for k in range(c["outer_cap"]):
                ncg0 = len(self.cg_its)
                xs, rec = CS.fgmres(lambda x: self.A(x / w) * w, lambda y: self.Minv(y / w) * w, Gk * w, c["restart"],
                                    c["tau_in"], c["inner_cap"])
                u = u + xs / w
                Gk, fu = self.Geval(u, F)
                g1 = nrm(Gk)
                st, kind = s0.update(g1)
                cgp = self.cg_its[ncg0:]
                outer.append({"k": k + 1, "fgmres_its": rec["its"], "fgmres_status": rec["status"],
                              "G_over_G0": g1 / g0 if g0 > 0 else None,
                              "cg_mean": float(np.mean(cgp)) if cgp else 0.0})
                if not np.all(np.isfinite(u)) or not np.isfinite(g1):
                    status, fired = "nonfinite", "nonfinite"
                    break
                if st:
                    status, fired = ("failed_stop_rule" if s0.failed else "ok"), kind
                    break
                if wall_limit is not None and time.perf_counter() - t0 > wall_limit:
                    fired = "wall_limit"
                    break
        inner_hit = any(o["fgmres_its"] >= c["inner_cap"] and o["fgmres_status"] != "ok" for o in outer)
        capped = bool(inner_hit or fired in ("cap_hit", "wall_limit"))
        if c["resid"] == "frozen_un" and np.all(np.isfinite(u)):
            fu = self.f(u)                               # full f(u_{n+1}) for the next step's history
        info = {"status": status, "stop": fired, "passes": len(outer), "capped": capped, "inner_cap_hit": inner_hit,
                "G0": g0, "final_G_over_G0": outer[-1]["G_over_G0"] if outer else None,
                                "inner_its": [o["fgmres_its"] for o in outer], "Ghist": [o["G_over_G0"] for o in outer], "pred_its": pinfo["fgmres_its"],
                "pred_status": pinfo["status"], "cnt": dict(self.cnt),
                "cg_its_mean": float(np.mean(self.cg_its)) if self.cg_its else 0.0, "n_cg_solves": len(self.cg_its),
                "fx_its_mean": float(np.mean(self.fx_its)) if self.fx_its else 0.0, "n_fx": len(self.fx_its),
                "rule_floor_over_G0": (s0.floor / g0) if (s0.floor is not None and g0 > 0) else None,
                "wall_s": time.perf_counter() - t0}
        return u, fu, info
