"""E28 T8: arm definitions (one named change each from the parent P = T7's chosen arm F3adA-k2-F2(a)) and the
guarded step with the E25 floor-band rescue pass mirrored in 1D.

Parent P = F3adA-k2-F2(a): F3 (k = 2 inner GMRES, x0 = 0, scaled variables) on A_lin = E(X) - EW1(X) B - EWd(X) B (X + B)
with B = candidate (a) at w = 0 (frozen-coefficient linear-weight J), preconditioned by F2(a) = mu(B_a)^-1 H^-1 (B_a =
candidate (a), heat-consistent, boosted; mu^-1 by the two shifts + partial fractions, each by exact sparse LU in 1D),
heat block H = production kappa' 6c with heat CG tau_cg 1e-3; scalar tolerance 1e-6 where applicable.

ARMS (name -> (change, kwargs)):
  P            parent
  ac           item 1: adiabatic c in the base's dissipation eigenvalues (t8_ops diss_c='c')
  cg5/cg7/cg10 item 2: heat CG tau_cg 1e-5 / 1e-7 / 1e-10 (in H inside the base)
  absu         item 3A: base boost with |u|
  offsc        item 3B: base boost off in cells whose +-3 neighbourhood has a sign change of u
  k3 / k4      extra lever (declared): k = 3 / 4 inner GMRES iterations
  adbase       coordinator item: the base F2(a) also built with the adiabatic B (w = 0)
  TH           3D-defect item: the heat block in temperature form (t8_heatblock.tform_factor) inside P
  Hprod / TH-H heat-only H with the production 6c / with the temperature-form block
  F2a          informative: the F2(a) product alone (T7)
  F2a-cg7      informative: F2(a) with tau_cg 1e-7
Band (item 4): Step28Band.run = e28_precond.Step28.run plus the E25 Ruling-A tolerance band, mirrored from
experiments/E25_e1_guard/code/e25_guard.py (read-only): if the step would fail on the floor rule with
1e-3 < floor <= 2e-3 |G0| and the pass cap is not reached, ONE rescue pass with tau_in / 10 (inner cap unchanged); accept
if E1 + guard (or 1e-6) accepts it, or if |G| <= 1e-3 |G0| ('S0_band_rescue'); otherwise fail ('rescue_failed').
floor > 2e-3 |G0| fails unchanged ('floor_gt_hi_fail').
Kept-space reset (T3 finding relayed 2026-10-09: the kept U loses A U = C across passes on heated states): option
kept_reset empties the GCRO kept space at the start of every pass (one change; arm suffix '+reset')."""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e28_precond as P  # noqa: E402
import t8_ops as O8  # noqa: E402

TAU_S = 1e-6
ARMS = {
    "P": ("parent F3adA-k2-F2(a)", {}),
    "ac": ("item 1: adiabatic c in the base dissipation", {"base_kw": {"diss_c": "c"}}),
    "cg5": ("item 2: heat CG 1e-5", {"tau_cg": 1e-5}),
    "cg7": ("item 2: heat CG 1e-7", {"tau_cg": 1e-7}),
    "cg10": ("item 2: heat CG 1e-10 (exact reference)", {"tau_cg": 1e-10}),
    "absu": ("item 3A: base boost with |u|", {"base_kw": {"boost": "absu"}}),
    "offsc": ("item 3B: base boost off near sign changes of u", {"base_kw": {"boost": "off_sc"}}),
    "k3": ("extra lever: k = 3", {"k": 3}),
    "k4": ("extra lever: k = 4", {"k": 4}),
    "adbase": ("coordinator item (T1 report): the F2(a) BASE also adiabatic (w = 0 in the base's B)", {"base_w0": True}),
    "TH": ("3D-defect item (b): temperature-form heat block (exact block-triangular inverse per factor, CG 1e-3)", {"heat": "T"}),
    "Hprod": ("heat-only H (production 6c)", {"form": "H"}),
    "TH-H": ("heat-only H with the temperature-form block", {"form": "H", "heat": "T"}),
    "F2a": ("informative: F2(a) product", {"form": "F2"}),
    "F2a-cg7": ("informative: F2(a) product, heat CG 1e-7", {"form": "F2", "tau_cg": 1e-7}),
}


def make(s, arm):
    _, kw = ARMS[arm]
    tau_cg = kw.get("tau_cg", 1e-3)
    if kw.get("heat") == "T":                            # one change: the heat block's factors in temperature form
        import t8_heatblock as HB
        s.factor_6c = lambda r, g, tol, _s=s: HB.tform_factor(_s, r, g, tol)
    if kw.get("form") == "H":
        p = s.make_prec("H", tau_cg=tau_cg)
        p.label = "H-%s-cg%g" % ("Tform" if kw.get("heat") == "T" else "6c", tau_cg)
        return p
    bkw = kw.get("base_kw", {})
    if kw.get("form") == "F2":
        p = s.make_prec("F2", B_fn=O8.B_fn("F2", **bkw), tau_S=TAU_S, tau_cg=tau_cg)
        p.label = "F2(a)%s[LU]-cg%g" % ("".join("-%s=%s" % i for i in bkw.items()), tau_cg)
        return p
    p = s.make_prec("F3", k=kw.get("k", 2), base="F2", B_fn=O8.B_fn("F2", w0=kw.get("base_w0", False), **bkw),
                    tau_S=TAU_S, tau_cg=tau_cg)
    p.Bm = O8.B_fn("F2", w0=True)(s)                     # A_lin's B = candidate (a) at w = 0 (as T7's chosen arm)
    p.label = "F3adA-k%d-F2(a)%s%s[LU]-cg%g" % (p.k, "-w0" if kw.get("base_w0") else "",
                                                "".join("-%s=%s" % i for i in bkw.items()), tau_cg)
    return p


class Step28T8(P.Step28):
    band_on = False
    kept_reset = False          # T3 finding (kept-space drift): True = empty GCRO kept space at the start of every pass

    def make_prec(self, form, **opts):
        if form in ARMS:
            return make(self, form)
        return super().make_prec(form, **opts)

    def run(self, prec_form="H", prec_opts=None, wall_limit=None):
        """e28_precond.Step28.run (copied logic) + the E25 floor band when self.band_on."""
        t0 = time.perf_counter()
        c, dt, L, nrm, w = self.c, self.dt, self.L, self.norm, self.w
        Nn, Nn1 = self.fn - L(self.un), self.fn1 - L(self.un1)
        if self.un2 is None:
            fn = self.fn
            e = P.EPS_C * (1.0 + self.unl2) / np.linalg.norm(fn)
            self.Ndn = (self.f(self.un + e * fn) - fn) / e - L(fn)
        uP, pinfo = self.predictor(Nn, Nn1)
        F = P.F8w(self.ws, L, dt, self.un, Nn, Nn1)
        u = uP
        Gk, fu, Nu, Ndu = self.Geval(u, F)
        g0 = nrm(Gk)
        e0 = self.eest(u, Nu, Ndu, Nn, Nn1) if np.isfinite(g0) else None
        rule = P.E1Guard(g0, e0)
        prec = self.make_prec(prec_form, **(prec_opts or {}))
        As = lambda z: self.A(z / w) * w  # noqa: E731
        Ms = lambda v: prec.apply(v / w) * w  # noqa: E731
        solver = P.GCRO(As, Ms, c["restart"], c["tau_in"], c["inner_cap"], 200)
        kept = P.Kept()
        outer = []
        band = {"on": self.band_on, "fired": False, "floor_over_G0": None, "rescue_G_over_G0": None, "outcome": None}
        status, fired = "not_converged", "cap_hit"
        if not np.isfinite(g0):
            status, fired = "nonfinite", "nonfinite_before_solve"
        else:
            rescue = False
            for k in range(c["outer_cap"]):
                solver.tol = c["tau_in"] * (0.1 if rescue else 1.0)
                if self.kept_reset:
                    kept = P.Kept()
                xs, _, rec = solver.solve(Gk * w, kept)
                dk = float(np.linalg.norm(xs))
                u = u + xs / w
                Gk, fu, Nu, Ndu = self.Geval(u, F)
                g1 = nrm(Gk)
                ek = self.eest(u, Nu, Ndu, Nn, Nn1) if np.isfinite(g1) else None
                st, kind = rule.update(g1, dk, ek)
                if rescue:                                   # this pass was the band's rescue pass
                    band["rescue_G_over_G0"] = g1 / g0
                    if kind in ("E1", "S0_rel1e-6"):
                        band["outcome"] = "rescue_accepted_" + kind
                        rule.failed = False
                    elif math.isfinite(g1) and g1 <= 1e-3 * g0:
                        kind, st = "S0_band_rescue", True
                        band["outcome"] = "rescue_accepted_G_le_1e-3"
                        rule.failed = False
                    else:
                        kind, st = "FAIL_floor_gt_1e-3", True
                        band["outcome"] = "rescue_failed"
                        rule.failed = True
                    rescue = False
                elif (self.band_on and kind == "FAIL_floor_gt_1e-3" and not band["fired"] and rule.floor is not None
                      and g0 > 0):
                    f = rule.floor / g0
                    band["floor_over_G0"] = f
                    if 1e-3 < f <= 2e-3:
                        band["fired"] = True
                        if k + 1 < c["outer_cap"]:
                            band["outcome"] = "armed"
                            rescue, st, kind = True, False, None
                            rule.failed = False
                        else:
                            band["outcome"] = "armed_not_run"
                    else:
                        band["outcome"] = "floor_gt_hi_fail"
                outer.append({"k": k + 1, "its": rec["its"], "status": rec["status"], "tol": solver.tol,
                              "G_over_G0": g1 / g0 if g0 > 0 else None, "d": dk, "e_est": ek, "kept": kept.n,
                              "clause": kind})
                if not np.all(np.isfinite(u)) or not np.isfinite(g1):
                    status, fired = "nonfinite", "nonfinite"
                    break
                if st:
                    status, fired = ("failed_stop_rule" if rule.failed else "ok"), kind
                    break
                if wall_limit is not None and time.perf_counter() - t0 > wall_limit:
                    fired = "wall_limit"
                    break
        inner_hit = any(o["its"] >= c["inner_cap"] and o["status"] != "ok" for o in outer)
        capped = bool(inner_hit or fired in ("cap_hit", "wall_limit"))
        if fired == "cap_hit":
            status = "failed_stop_rule"
        info = {"status": status, "stop": fired, "passes": len(outer), "capped": capped, "inner_cap_hit": inner_hit,
                "G0": g0, "e0": e0, "final_G_over_G0": outer[-1]["G_over_G0"] if outer else None,
                "inner_its": [o["its"] for o in outer], "Ghist": [o["G_over_G0"] for o in outer],
                "dhist": [o["d"] for o in outer], "ehist": [o["e_est"] for o in outer], "guard_refusals": rule.refusals,
                "rule_floor_over_G0": (rule.floor / g0) if (rule.floor is not None and g0 > 0) else None,
                "pred_its": pinfo["fgmres_its"], "prec": prec.label, "w_mean": getattr(prec, "w_mean", None),
                "cnt": dict(self.cnt), "tim": dict(self.tim), "wall_s": time.perf_counter() - t0, "ws": self.ws.name,
                "band": band, "kept_reset": self.kept_reset, "clauses": [o["clause"] for o in outer]}
        return u, fu, info
