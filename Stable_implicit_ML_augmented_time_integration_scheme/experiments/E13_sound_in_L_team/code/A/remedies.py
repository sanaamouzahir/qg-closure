"""E13 PART_A: residual forms ("remedies") for the frozen-weight lag of the 1D sound-in-L step.

Built on code/base (read-only): stepF.StepF (chord products), c4_step (Step1D, fgmres, Norm, S0Rule), gcommon (relaxed
weights installed on import, TIGHT cfg).  One class StepA; the remedy is a class attribute.

Common to every remedy: sound in L at rest, relaxed weights, floored norm (mfloor passed by the driver), slope by FD
c = 1e-7, predictor = the step's own (I - 2/3 dt L) FGMRES solve, chord = FGMRES(10) right-preconditioned by the five
elimination factor solves.  The chord matrix A is the frozen-weight one (products = FD through the flux with the
WENO5-Z weights of the solve, at u_n) for every remedy except R0, whose chord is the production FD through full WENO5-Z.

Remedies (G = residual; f_w = flux with the WENO5-Z nonlinear weights w held fixed; f = full WENO5-Z):
  R0   full residual: f in N and in the slope (production).                              chord: FD through f
  R1   weights frozen at u_n inside G:  N = f_{w_n}(u) - L u, Ndot = (f_{w_n}(u + e f_{w_n}(u)) - f_{w_n}(u))/e - L f
  R2   weights frozen at the predictor u^P (captured at the first residual evaluation)
  R3   R1 solve, then capture w* = w(u*) at the converged iterate, recompute G with w*, one chord pass (R3-1);
       R3-k repeats capture + pass until |G_{w(u)}(u)| <= thr ("weights of the answer" fixed point);
       thr = 'est': 0.1 * e_est2 (the S2 stop arm's acceptance level), 'tight': the solve rule's rel * G0.
  R4   R1 solve, then up to r4_max chord passes (same frozen chord matrix) on the TRUE residual; stop when
       |G_true| <= rel * G0; safeguard: a pass that increases |G_true| is reverted and the correction stops.
  R5   R1 solve; lag l = |G_true(u*) - G_R1(u*)| (1 extra f: f(u*) is needed for the history anyway);
       apply R4 (passes on G_true) only if l > r5_frac * e_est2  (r5_frac = 0.1, the S2 acceptance fraction).
  RX1  weights linearly extrapolated in time from captured history: w = 2 w_n - w_{n-1}            (lag O(dt^2))
  RX1s RX1 plus the weight rate in the slope: Ndot = (f_{w + e wdot}(u + e f_w(u)) - f_w(u))/e - L f_w(u),
       wdot = (w_n - w_{n-1})/dt                                                                  (lag O(dt^2), slope O(dt))
  RX2s quadratic extrapolation w = 3 w_n - 3 w_{n-1} + w_{n-2}, wdot = (5 w_n - 8 w_{n-1} + 3 w_{n-2})/(2 dt)
                                                                                                 (lag O(dt^3), slope O(dt^2))
  R4N  (diagnostic) R1 solve, then up to r4_max true-residual passes with the chord matrix re-linearised at the
       current iterate (weights of the iterate, 1 capture + 1 frozen f per pass) and a backtracking line search
  R1t  frozen flux at u_n in N, slope through the TRUE flux (2 full f per residual): slope-lag-only removal
  R1s  weights at u_n plus the weight rate wdot = (w_n - w_{n-1})/dt in the slope only (ablation of RX1s's slope part)

Cost counting (every evaluation, honest): f_full, f_frozen (residual, slope FD, chord FD products, capture-free),
captures (weights_at; ~0.6 of an f), reported separately; 'f_equiv' = f_full + f_frozen + captures.
The history needs the full f(u_{n+1}) for every remedy (R0: the last residual's f is reused).
Captured weights are returned (info['w_n']) so the driver can pass them to the next step (cache: no recapture)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(os.path.dirname(HERE), "base")
sys.path.insert(0, BASE)
import gcommon as G  # noqa: E402  (installs the relaxed weights)

SF, CS, EU, B = G.SF, G.CS, G.EU, G.B
FM = CS.FM
EPS_C = 1e-7


def wcomb(ws, coefs):
    """sum_k coefs[k] * ws[k] for weight tuples (wl, wr)."""
    return tuple(sum(c * w[i] for c, w in zip(coefs, ws)) for i in range(2))


class TightRuleA:
    """Tight stop (gcommon.TightRule: |G| <= 1e-8 |G0|, no floor clause) plus stall detection (declared deviation):
    after pass 3, if two consecutive passes each fail to halve the best |G|, stop as 'tight_stall' (the FD round-off
    floor; the base rule would run to the 15-pass cap at the same level)."""
    def __init__(self, g0, rel=None, fac=10.0):
        self.g0, self.rel = float(g0), G.TIGHT_REL if rel is None else rel
        self.hist = [float(g0)]
        self.floor = None
        self.nbad = 0

    def update(self, g):
        best = min(self.hist)
        self.hist.append(float(g))
        if not np.isfinite(g):
            return False, None
        if g <= self.rel * self.g0:
            return True, G.TIGHT_NAME
        self.nbad = self.nbad + 1 if g > 0.5 * best else 0
        if len(self.hist) > 3 and self.nbad >= 2:
            return True, "tight_stall"
        return False, None


sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import stop_rule  # noqa: E402  (USER RULING 2026-10-07: floor over passes only, accept on it only if <= 1e-3 G0)


def use_tight_a(on=True):
    """on: tight order-test rule; off: the ruled production stop rule (stop_rule.RulingRule)."""
    CS.S0Rule = TightRuleA if on else stop_rule.RulingRule


class StepA(SF.StepF):
    remedy = "R1"
    r3_max = 1
    r3_thr = "est"
    r4_max = 2
    r5_frac = 0.1
    jmode = "frozen"
    epsA = 1e-7

    def __init__(self, un, un1, fn, fn1, dt, dx, cfg=CS.CFG, mfloor=None, hist=None):
        # NOTE: bypass StepF.__init__'s frozen-weight capture (we count captures ourselves)
        CS.Step1D.__init__(self, un, un1, fn, fn1, dt, dx, cfg=cfg, mfloor=mfloor)
        self.nAf = 0
        self.cnt = {"f_full": 0, "f_frozen": 0, "captures": 0}
        self.hist = hist or {}          # optional: 'w_n','w_nm1','w_nm2' (cached captures), 'un2','fn2','Jfn'
        self.wG = None
        self.wdot = None
        self.wA = None
        self.post = {}

    # ------------------------------------------------------------------ evaluations (all counted)
    def capture(self, u):
        self.cnt["captures"] += 1
        return SF.weights_at(u)

    def f(self, u):
        self.cnt["f_full"] += 1
        return EU.f_euler(u, self.dx)

    def ffz(self, u, w):
        self.cnt["f_frozen"] += 1
        return SF.f_frozen(u, self.dx, w)

    def jfd_n(self, v):
        nv = np.linalg.norm(v)
        if nv == 0.0:
            return np.zeros_like(v)
        e = self.epsA * (1.0 + self.unl2) / nv
        self.nAf += 1
        if self.remedy == "R0":
            return (self.f(self.un + e * v) - self.fn) / e
        uA = getattr(self, "uA", None)
        if uA is not None:                      # R4N: chord re-linearised at the current iterate
            e = self.epsA * (1.0 + self.uAl2) / nv
            return (self.ffz(uA + e * v, self.wA) - self._fA) / e
        if getattr(self, "_fA", None) is None:
            # f_{wA}(u_n): equals f(u_n) exactly only when wA = w(u_n); otherwise one frozen evaluation
            self._fA = self.fn if self.wA_is_wn else self.ffz(self.un, self.wA)
        return (self.ffz(self.un + e * v, self.wA) - self._fA) / e

    def _hw(self, key, u):
        w = self.hist.get(key)
        if w is None:
            w = self.capture(u)
        return w

    def setup_weights(self, uP):
        r = self.remedy
        if r == "R0":
            return
        wn = self._hw("w_n", self.un)
        self.w_n = wn
        if r in ("R1", "R3", "R4", "R5", "R4N", "R1t"):
            self.wG = wn
        elif r == "R2":
            self.wG = self.capture(uP)
        elif r in ("RX1", "RX1s", "R1s"):
            wm1 = self._hw("w_nm1", self.un1)
            self.wG = wn if r == "R1s" else wcomb((wn, wm1), (2.0, -1.0))
            if r in ("RX1s", "R1s"):
                self.wdot = wcomb((wn, wm1), (1.0 / self.dt, -1.0 / self.dt))
        elif r == "RX2s":
            wm1 = self._hw("w_nm1", self.un1)
            if self.hist.get("w_nm2") is None and self.hist.get("un2") is None:
                # first step of a march (no u_{n-2}): fall back to the RX1s formulas for this step (recorded)
                self.post_fallback = True
                self.wG = wcomb((wn, wm1), (2.0, -1.0))
                self.wdot = wcomb((wn, wm1), (1.0 / self.dt, -1.0 / self.dt))
            else:
                wm2 = self._hw("w_nm2", self.hist.get("un2"))
                self.wG = wcomb((wn, wm1, wm2), (3.0, -3.0, 1.0))
                self.wdot = wcomb((wn, wm1, wm2), (2.5 / self.dt, -4.0 / self.dt, 1.5 / self.dt))
        else:
            raise ValueError(r)
        self.wA = self.wG
        self.wA_is_wn = self.wG is wn

    def Geval(self, u, F, kind=None):
        """Residual (code sign) and the f used for N.  kind: None -> the remedy's frozen G (R0: full); 'true' -> full."""
        if kind == "true" or self.remedy == "R0":
            fu = self.f(u)
            nfu = np.linalg.norm(fu)
            e = EPS_C * (1.0 + np.linalg.norm(u)) / nfu if nfu > 0 else 0.0
            Jfu = (self.f(u + e * fu) - fu) / e if e > 0 else np.zeros_like(fu)
        else:
            w = self.wG
            fu = self.ffz(u, w)
            nfu = np.linalg.norm(fu)
            e = EPS_C * (1.0 + np.linalg.norm(u)) / nfu if nfu > 0 else 0.0
            if e > 0 and self.remedy == "R1t":    # frozen flux in N, TRUE-weight slope: J f_w by FD through f
                Jfu = (self.f(u + e * fu) - self.f(u)) / e
            elif e > 0:
                w2 = w if self.wdot is None else wcomb((w, self.wdot), (1.0, e))
                Jfu = (self.ffz(u + e * fu, w2) - fu) / e
            else:
                Jfu = np.zeros_like(fu)
        N, Nd = FM.NNd(self.L, u, fu, Jfu)
        self._last = (fu, Jfu)
        return F - FM.Lhs8(self.L, self.dt, u, N, Nd), fu

    # ------------------------------------------------------------------ one chord pass
    def chord(self, u, Gk):
        c, w = self.c, self.norm.w
        xs, rec = CS.fgmres(lambda x: self.A(x / w) * w, lambda y: self.Minv(y / w) * w, Gk * w, c["restart"],
                            c["tau_in"], c["inner_cap"])
        return u + xs / w, rec

    def eest2(self, u, fu, Jfu, Nn, Nn1):
        """S2 error estimate |(7/1440) dt^5 N^(4)| (production norm) from N_{n+1}, Ndot_{n+1} at u and stored N."""
        L = self.L
        N1, Nd1 = FM.NNd(L, u, fu, Jfu)
        if self.hist.get("fn2") is not None:
            Nn2 = self.hist["fn2"] - L(self.hist["un2"])
            v, _ = FM.eest2_vec(self.dt, N1, Nd1, Nn, Nn1, Nn2=Nn2)
        else:
            Ndn = self.hist["Jfn"] - L(self.fn)        # true slope at u_n (raw J f stored by the driver)
            v, _ = FM.eest2_vec(self.dt, N1, Nd1, Nn, Nn1, Ndn=Ndn)
        return self.norm(v)

    # ------------------------------------------------------------------ the step
    def run(self):
        c, dt, L, nrm = self.c, self.dt, self.L, self.norm
        Nn, Nn1 = self.fn - L(self.un), self.fn1 - L(self.un1)
        uP, pinfo = self.predictor(Nn, Nn1)
        F = FM.F8(L, dt, self.un, Nn, Nn1)
        self.setup_weights(uP)
        u = uP
        Gk, fu = self.Geval(u, F)
        g0 = nrm(Gk)
        rule = CS.S0Rule(g0)
        outer = []
        status, fired = "not_converged", "cap_hit"
        for k in range(c["outer_cap"]):
            u, rec = self.chord(u, Gk)
            Gk, fu = self.Geval(u, F)
            g1 = nrm(Gk)
            st, kind = rule.update(g1)
            outer.append({"k": k + 1, "fgmres_its": rec["its"], "fgmres_status": rec["status"], "G_over_G0": g1 / g0})
            if not np.all(np.isfinite(u)) or not np.isfinite(g1):
                status, fired = "nonfinite", "nonfinite"
                break
            if st:
                status, fired = ("failed_stop_rule" if kind == "S0fix_FAIL_floor" else "ok"), kind
                break
        inner_hit = any(o["fgmres_its"] >= c["inner_cap"] and o["fgmres_status"] != "ok" for o in outer)
        capped = inner_hit or (fired == "cap_hit")
        rel = getattr(rule, "rel", 1e-6)
        fu_hist = fu if self.remedy == "R0" else None
        post = {}
        if status == "ok" or (status == "not_converged" and np.all(np.isfinite(u))):
            u, fu_hist, post = self.postphase(u, Gk, F, g0, rel, Nn, Nn1, fu_hist)
        if fu_hist is None and np.all(np.isfinite(u)):
            fu_hist = self.f(u)
        inner = [o["fgmres_its"] for o in outer] + post.get("inner", [])
        return u, fu_hist, {"status": status, "stop": fired, "passes": len(outer), "outer": outer, "G0": g0,
                            "inner_its_per_pass": [o["fgmres_its"] for o in outer], "capped": capped,
                            "post": post, "passes_total": len(outer) + post.get("passes", 0),
                            "inner_total": int(sum(inner)), "pred_its": pinfo["fgmres_its"],
                            "cnt": dict(self.cnt), "nAf": self.nAf,
                            "f_equiv": self.cnt["f_full"] + self.cnt["f_frozen"] + self.cnt["captures"],
                            "w_n": getattr(self, "w_n", None), "fallback": getattr(self, "post_fallback", False)}

    def postphase(self, u, Gk, F, g0, rel, Nn, Nn1, fu_hist):
        r, nrm = self.remedy, self.norm
        post = {"passes": 0, "inner": []}
        if r == "R3":
            thr_tight = rel * g0
            for k in range(self.r3_max):
                wnew = self.capture(u)
                self.wG = wnew                      # chord matrix (self.wA) is kept
                Gk, fu = self.Geval(u, F)
                gl = nrm(Gk)
                post.setdefault("G_after_capture_over_G0", []).append(gl / g0)
                if self.r3_max > 1:
                    if self.r3_thr == "est":
                        thr = 0.1 * self.eest2(u, fu, self._last[1], Nn, Nn1)
                    else:
                        thr = thr_tight
                    post.setdefault("thr_over_G0", []).append(thr / g0)
                    if gl <= thr:
                        break
                u, rec = self.chord(u, Gk)
                post["passes"] += 1
                post["inner"].append(rec["its"])
            Gk, fu = self.Geval(u, F)
            post["final_G_over_G0"] = nrm(Gk) / g0
            return u, None, post
        if r in ("R4", "R5", "R4N"):
            Gt, ft = self.Geval(u, F, "true")
            gt = nrm(Gt)
            post["Gtrue0_over_G0"] = gt / g0
            if r == "R5":
                lag = nrm(Gt - Gk)
                est = self.eest2(u, ft, self._last[1], Nn, Nn1)
                post.update({"lag": lag, "eest2": est, "lag_over_est": lag / est if est > 0 else None})
                if lag <= self.r5_frac * est:
                    post["applied"] = False
                    return u, ft, post
                post["applied"] = True
            best_u, best_g, best_f = u, gt, ft
            for k in range(self.r4_max):
                if best_g <= rel * g0:
                    post["stop"] = "met"
                    break
                if r == "R4N":                    # re-linearise the chord at the current iterate (frozen weights of it)
                    self.uA, self.uAl2 = best_u, float(np.linalg.norm(best_u))
                    self.wA = self.capture(best_u)
                    self._fA = self.ffz(best_u, self.wA)
                un_, rec = self.chord(best_u, Gt)
                post["passes"] += 1
                post["inner"].append(rec["its"])
                Gt2, ft2 = self.Geval(un_, F, "true")
                g2 = nrm(Gt2)
                if r == "R4N" and not (np.isfinite(g2) and g2 <= best_g):   # backtracking line search on |G_true|
                    d = un_ - best_u
                    for sc in (0.5, 0.25, 0.125, 0.0625):
                        un_ = best_u + sc * d
                        Gt2, ft2 = self.Geval(un_, F, "true")
                        g2 = nrm(Gt2)
                        if np.isfinite(g2) and g2 <= best_g:
                            post.setdefault("ls_scale", []).append(sc)
                            break
                post.setdefault("Gtrue_over_G0", []).append(g2 / g0)
                if not np.isfinite(g2) or g2 > best_g:
                    post["stop"] = "reverted"
                    break
                best_u, best_g, best_f, Gt = un_, g2, ft2, Gt2
            else:
                post["stop"] = "met" if best_g <= rel * g0 else "cap"
            post.setdefault("stop", "met" if best_g <= rel * g0 else "cap")
            post["final_Gtrue_over_G0"] = best_g / g0
            return best_u, best_f, post
        return u, fu_hist, post


def make(remedy, **kw):
    attrs = {"remedy": remedy}
    attrs.update(kw)
    if remedy == "R0":
        attrs["jmode"] = "fd"
    name = remedy + "".join("_%s%s" % (k, v) for k, v in kw.items())
    return type("StepA_" + name, (StepA,), attrs)


# the named arms used in the tests
ARMS = {
    "R0": make("R0"),
    "R1": make("R1"),
    "R2": make("R2"),
    "R3-1": make("R3", r3_max=1),
    "R3-k": make("R3", r3_max=6, r3_thr="est"),
    "R3-inf": make("R3", r3_max=6, r3_thr="tight"),
    "R4-2": make("R4", r4_max=2),
    "R4-3": make("R4", r4_max=3),
    "R5": make("R5", r4_max=2),
    "RX1": make("RX1"),
    "RX1s": make("RX1s"),
    "RX2s": make("RX2s"),
    "R1s": make("R1s"),
    # diagnostic search for the TRUE root from the R1 root: true-residual Newton-like passes with the chord matrix
    # re-linearised (frozen-weight JVP) at the current iterate + backtracking line search on |G_true|
    "R4N-15": make("R4N", r4_max=15),
    "R4N-3": make("R4N", r4_max=3),
    # (c) frozen flux at u_n in N, true-weight slope Ndot = (J f_w(u) by FD through the full f) - L f_w: removes the
    # slope lag only (theory, section 0: still first order, lag constant (29/48)/(23/48) = 1.26 x R1, same sign)
    "R1t": make("R1t"),
    "R4-1": make("R4", r4_max=1),
}


def with_pred(StepCls, pred, cfg):
    """predictor variant: 'tauP1e-3', 'tauP1e-6' (the step's own predictor at that tolerance) or 'un' (u^P = u_n)."""
    tau = {"tauP1e-3": 1e-3, "tauP1e-6": 1e-6}.get(pred, 1e-3)

    class P(StepCls):
        def __init__(self, *a, **k):
            k = dict(k)
            k["cfg"] = dict(cfg, tau_P=tau)
            super().__init__(*a, **k)

        def predictor(self, Nn, Nn1):
            if pred == "un":
                return self.un.copy(), {"fgmres_its": 0, "status": "u^P = u_n", "pc_cg_its": []}
            return super().predictor(Nn, Nn1)
    P.__name__ = "%s_%s" % (StepCls.__name__, pred)
    return P
