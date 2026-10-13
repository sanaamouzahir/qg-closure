"""E35 arms (spec/E35_spec.md v1, sections 1.3-1.5): every arm is a switch, OFF by default, installed in-process around the
E31 Stage-0 runner (e31_run.py imported READ-ONLY, never edited; no runner hook needed).  Pure python at import (jax only
inside the install functions), so the pure parts are unit-tested on any machine (e35_checks.py --unit).

How each switch reaches the scheme (the runner and the solver modules resolve these names at call time):
  cfg arms        R1, M2, M3, M4    e31_run.step_setup wrapped (the Table-1 check runs on the unchanged config first,
                                    as in X1), then outer_cap / restart / tau_in / tau_P changed in the step's cfg
  step-loop arms  R2, R5, R6, R9    e10_reuse.StepR replaced by StepR35 = StepR + hook methods whose run() is the
                                    VERBATIM source of e10_reuse.StepR.run with four marked insertions (PATCHES), compiled
                                    in e10_reuse's own module namespace (so MHeat, GCRO, S8, FM ... resolve exactly as in
                                    the original, including every runtime monkeypatch); with every switch off each hook
                                    returns its inputs unchanged (identity check: e35_checks.py --identity)
  predictor       R3 (+ recorder)   the S8-shim predictor (after e31_run.install_ramp_predictor) wrapped: records
                                    |u^P - u_n|, min rho, min p of u^P (all arms, pass-through); R3 = convex safeguard
  heat block      R7, M6, M7        o1_gpu.make_mheat_r2 wrapped (resolved at call time by install_set's wrapper, the X1
                                    fftpc route): two Richardson corrections / float32 CG + float64 correction / warm start
                  R8                e8_scheme.MHeat.__init__ wrapped: the frozen-kappa factor built at u^P (exact-L
                                    Richardson operator and the temperature-form map stay at u_n)
  chord           R4                E33 code (e33_arms.apply_class_arms 'T3a', imported read-only): chord rebuilt every
                                    pass, kept space cleared; item 3 off on H (2 f per Krylov vector, CV['H'] = 2)
                  R11               e31_run's own '+jvp' option (JVP['on'], jvp_cls): chord products by the exact tangent
  limiter (C)     R10               L1's class-level switch (l1_common.install_limiter, imported read-only), C2, delta
                                    0.01 / 0.02, set BEFORE the context is built, plus R11; history re-evaluated with the
                                    arm's f (L1 finding 2026-10-12 17:29)
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------------------------------------ registry
REPLAY_ARMS = ("base", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R9d", "R11", "R10_d001", "R10_d002",
               "R10_rh")
MARCH_ARMS = ("base", "M1", "M2_m5", "M2_m20", "M3", "M4", "M5", "M6", "M7")
ARM_DOC = {
    "base": "Stage-0 scheme as coded (E31 v2.3 Table 1), no switch",
    "R1": "pass cap 10 -> 20",
    "R2": "damped Newton: u^{k+1} = u^k + a d_k, a the largest of {1, 1/2, 1/4} with |G(u^k + a d)| <= (1 - 1e-4 a)|G(u^k)|"
          " (if none: a = 1/4, flagged); d_k = the Newton correction (E1's update norm stays |d_k|)",
    "R3": "safeguarded predictor: if rho^P <= 0 or p^P <= 0 anywhere, u^0 = u_n + theta (u^P - u_n), theta the largest "
          "admissible (bisection, 60 halvings, pointwise checks, no f)",
    "R4": "chord rebuilt every pass at the iterate, kept space cleared (E33 T3a code); H: item 3 off, c_v = 2",
    "R5": "Eisenstat-Walker choice 2: eta_k = min(tau_in, 0.9 (|G_k|/|G_{k-1}|)^2), safeguard eta_k >= 0.9 eta_{k-1}^2 "
          "when 0.9 eta_{k-1}^2 > 0.1; pass 0 at tau_in",
    "R6": "lagged slope: Ndot from pass 0 reused at intermediate passes (1 f per pass); a terminating decision on a "
          "lagged residual is re-taken on the fresh residual (slope recomputed: +1 f) after restoring the rule state",
    "R7": "heat block: two exact-L Richardson corrections per factor (instead of one)",
    "R8": "heat block: frozen kappa (and D) of the factors at u^P instead of u_n",
    "R9": "cycle -> two half steps (single-pass test: |G_k|/|G_{k-2}| in [0.9, 1.1] and <d_k, d_{k-1}> < 0 at pass k)",
    "R9d": "as R9 with the literal two-consecutive-passes test (both pass k-1 and pass k satisfy it)",
    "R11": "chord products by the exact forward-mode tangent (e31_run +jvp)",
    "R10_d001": "class C: L1 continuous C2 limiter delta 0.01 + exact-tangent chord products; history re-evaluated",
    "R10_d002": "class C: as R10 with delta 0.02",
    "R10_rh": "control of R10: hard limiter with the history re-evaluated on this machine + exact tangent (= R11 on a "
              "re-evaluated history)",
    "M1": "= R6 over a march", "M2_m5": "GCRO(m) restart m 10 -> 5", "M2_m20": "GCRO(m) restart m 10 -> 20",
    "M3": "tau_in 3e-3 -> 1e-2 on S and K", "M4": "predictor FGMRES tolerance tau_P 1e-3 -> 1e-2", "M5": "= R5 over a march",
    "M6": "heat-block Jacobi-CG in float32 (operator, rhs, preconditioner); the exact-L Richardson residual and the "
          "correction in float64",
    "M7": "pe_run factor warm start: factor j+1's first CG solve starts from factor j's solution (y = z_E / D)",
}
LOOP_ARMS = {"R2": "R2", "R5": "R5", "R6": "R6", "R9": "R9", "R9d": "R9", "M1": "R6", "M5": "R5"}
FAMILIES = {   # where an arm is a change at all (spec rows); elsewhere the replay is refused as 'n/a = base'
    "R4": ("S", "H"), "R7": ("H",), "R8": ("H",), "R11": ("K", "S"), "M3": ("S", "K"),
}
SW = {"arm": "base", "params": {}}
REC = {"pred": [], "r3": [], "r2": [], "r5": [], "r6": [], "r9": [], "heat": {"n_solve32": 0, "n_warm": 0,
                                                                            "n_rich_extra": 0}}
PARAMS = {"R1_cap": 20, "R2_alphas": (1.0, 0.5, 0.25), "R2_c": 1e-4, "R3_halvings": 60, "R5_gamma": 0.9,
          "R5_alpha": 2.0, "R5_safe": 0.1, "R9_lo": 0.9, "R9_hi": 1.1, "M2_m": {"M2_m5": 5, "M2_m20": 20},
          "M3_tau_in": 1e-2, "M4_tau_P": 1e-2, "R10_delta": {"R10_d001": 0.01, "R10_d002": 0.02}}
CYCLE_KIND = "R9_cycle"
# TEST MODE ONLY (e35_checks.py code-path tests on the toy; never set by the queue; recorded in every output):
#   E35_TEST_R9_FORCE=1   the R9 per-pass condition is True whenever it can be evaluated (exercises the rescue)
#   E35_TEST_R3_SCALE=s   u^P - u_n is multiplied by s before the R3 admissibility test (exercises the bisection)
TEST = {"r9_force": os.environ.get("E35_TEST_R9_FORCE") == "1",
        "r3_scale": float(os.environ.get("E35_TEST_R3_SCALE", "0") or 0.0)}


# ------------------------------------------------------------------------------------------------ pure parts (unit-tested)
def ew_eta(k, gn, eta_prev, tau_in, gamma=0.9, alpha=2.0, safe=0.1):
    """R5 forcing term for the solve at loop index k (rhs = G(u^k), |G_j| = gn[j]).  Eisenstat & Walker 1996 choice 2
    with eta_max = tau_in: raw = gamma (|G_k|/|G_{k-1}|)^alpha; if gamma eta_{k-1}^alpha > safe: raw = max(raw, that);
    eta = min(tau_in, raw).  Pass 0 (k = 0) and any non-finite / zero ratio: tau_in."""
    if k == 0 or k >= len(gn) or not (gn[k - 1] and math.isfinite(gn[k - 1]) and math.isfinite(gn[k])):
        return float(tau_in), "pass0_or_undefined"
    raw = gamma * (gn[k] / gn[k - 1]) ** alpha
    why = "ratio"
    if eta_prev is not None and gamma * eta_prev ** alpha > safe:
        sg = gamma * eta_prev ** alpha
        if sg > raw:
            raw, why = sg, "safeguard"
    if not (raw > 0.0 and math.isfinite(raw)):
        return float(tau_in), "nonpositive"
    if raw >= tau_in:
        return float(tau_in), "capped_tau_in"
    return float(raw), why


def armijo_ok(g_new, g_old, alpha, c=1e-4):
    """R2 sufficient decrease: |G(u + a d)| <= (1 - c a) |G(u)| (False for non-finite values)."""
    return bool(math.isfinite(g_new) and math.isfinite(g_old) and g_new <= (1.0 - c * alpha) * g_old)


def cycle_test(gk, gk2, dot_dd, lo=0.9, hi=1.1):
    """R9 per-pass condition: |G_k| / |G_{k-2}| in [lo, hi] and <d_k, d_{k-1}> < 0."""
    if not (gk2 and math.isfinite(gk) and math.isfinite(gk2) and math.isfinite(dot_dd)):
        return False
    r = gk / gk2
    return bool(lo <= r <= hi and dot_dd < 0.0)


def bisect_theta(admissible, halvings=60):
    """R3: the largest theta in (0, 1] with admissible(theta) True, given admissible(0) True and admissible(1) False;
    returns the last admissible bracket end (so the returned theta is always admissible) and the bracket."""
    lo, hi = 0.0, 1.0
    for _ in range(int(halvings)):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if admissible(mid):
            lo = mid
        else:
            hi = mid
    return lo, hi


def f_law_arm(rec, arm, fam, cv):
    """Expected f of a step under the arm (spec section 2 law and the arm's stated change).  rec = the step record after
    e31_run.post_step (rec['f_law'] = the base law, already adapted for R11 / R10 by post_step's JVP branch)."""
    lw = dict(rec.get("f_law") or {})
    nf = rec.get("n_f")
    if not lw:                                   # L1-path records (o2_stall step summary): rebuild the base law
        lg = rec.get("e1_log") or [{}]
        i5 = bool(rec.get("item5_applied")) or str((lg[0] or {}).get("pass0_slope", "")).startswith("item-5")
        npas = int(rec.get("passes") or 0)
        nK = sum(int(x or 0) for x in (rec.get("inner_its_per_pass") or []))
        lw = {"n_p": npas, "n_K": nK, "delta": 1 if i5 else 0, "c_v": cv, "rebuilt": True}
        lw["pred"] = 2 * (npas + 1) - lw["delta"] + cv * nK
        lw["ok"] = (nf is not None and int(nf) == lw["pred"])
    npas, nK = int(lw.get("n_p") or 0), int(lw.get("n_K") or 0)
    delta = int(lw.get("delta") or 0)
    la = LOOP_ARMS.get(arm)
    if arm == "R4" and fam == "H" and lw.get("c_v") != 2:   # item 3 off: 2 f per Krylov vector on H
        pred = 2 * (npas + 1) - delta + 2 * nK
        return dict(lw, arm=arm, pred=pred, c_v=2, ok=(nf == pred), law="2(n_p+1) - delta + 2 n_K (R4 on H)")
    if (arm == "R11" or arm.startswith("R10")) and lw.get("mode") != "chord by exact tangent":
        pred = 2 * (npas + 1) - delta                 # chord products by the tangent leave n_f (post_step's JVP law)
        return dict(lw, arm=arm, pred=pred, ok=(nf == pred), law="2(n_p+1) - delta (chord by the exact tangent)")
    if la == "R2":
        nrej = int(rec.get("e35_r2_rejected") or 0)
        pred = 2 * (npas + 1) - delta + cv * nK + 2 * nrej
        return dict(lw, arm=arm, pred=pred, ok=(nf == pred), law="2(n_p+1) - delta + c_v n_K + 2 n_rejected")
    if la == "R6":
        nfresh = int(rec.get("e35_r6_fresh") or 0)
        extra = 2 if rec.get("e35_final_true_G_extra") else 0
        pred = (2 - delta) + npas + nfresh + cv * nK + extra
        return dict(lw, arm=arm, pred=pred, ok=(nf == pred),
                    law="(2 - delta) + n_p + n_fresh + c_v n_K (+2 if the returned f/q needed a final residual)")
    return dict(lw, arm=arm, law=lw.get("mode", "base law"))


# ------------------------------------------------------------------------------------------------ StepR35 (step-loop arms)
PATCHES = (   # (old text, new text): each old text must occur exactly once in e10_reuse.StepR.run (drift check)
    ("        uP = uP0\n        shift = None\n",
     "        uP = uP0\n        self._e35_pred_done(uP0)\n        shift = None\n"),
    ("            t1 = time.perf_counter()\n            dS, rS, dh1, dh2, srec = solver.solve(r * w, kept)\n",
     "            t1 = time.perf_counter()\n            self._e35_before_solve(solver, k, Gn_true)\n"
     "            dS, rS, dh1, dh2, srec = solver.solve(r * w, kept)\n"),
    ("            if true_counted:\n                G1, Gd1 = T(\"k_G\", lambda: self.geval_cat(u1, F))\n"
     "                last_true_counted = (u1, Gd1)\n",
     "            if true_counted:\n                G1, Gd1 = T(\"k_G\", lambda: self._e35_geval_pass(u1, F))\n"
     "                u1, G1, Gd1, rlin = self._e35_after_G(u, d, u1, G1, Gd1, F, r, rlin, Gtrue_u, o)\n"
     "                if Gd1.get(\"true\"):\n                    last_true_counted = (u1, Gd1)\n"),
    ("            elif 2 not in self.items:\n                st0, kind0, thr0 = s0.update(g1)\n"
     "                Gn_true.append(g1)\n",
     "            elif 2 not in self.items:\n                _e35_snap = self._e35_snap(s0)\n"
     "                st0, kind0, thr0 = s0.update(g1)\n"
     "                st0, kind0, thr0, u1, G1, Gd1, g1 = self._e35_after_update(s0, _e35_snap, st0, kind0, thr0, u1, "
     "G1, Gd1, g1, F, k, o)\n"
     "                if Gd1 is not None and Gd1.get(\"true\"):\n                    last_true_counted = (u1, Gd1)\n"
     "                Gn_true.append(g1)\n"),
)


def patched_run_source(R):
    """The source of e10_reuse.StepR.run with the PATCHES applied (each old text exactly once), dedented."""
    import inspect
    import textwrap
    src = inspect.getsource(R.StepR.run)
    for old, new in PATCHES:
        n = src.count(old)
        assert n == 1, ("E35 drift check: e10_reuse.StepR.run changed (patch anchor found %d times)" % n, old[:80])
        src = src.replace(old, new)
    assert "super()" not in src and "__class__" not in src
    return textwrap.dedent(src)


def make_stepr35(R, F, R31):
    """StepR35(R.StepR): run() = the patched verbatim copy compiled with e10_reuse's globals; hooks act per SW."""
    import numpy as np
    src = patched_run_source(R)
    loc = {}
    exec(compile(src, "<e10_reuse.StepR.run + E35 hooks>", "exec"), R.__dict__, loc)
    run35 = loc["run"]
    S8m = sys.modules["e8_step"]
    FM = R.FM
    f_, _n2, jnp = R.f_, R._n2, R.jnp

    class StepR35(R.StepR):
        run = run35

        # ---- bookkeeping shared by the hooks (no numerics on the off path)
        def _e35_pred_done(self, uP0):
            self._e35_uP = uP0
            self._e35_nfresh = 0
            self._e35_nrej = 0
            self._e35_eta = None
            self._e35_d = []
            self._e35_c = []
            if SW["arm"] == "R8":
                E35ST["uP"] = uP0

        def geval_cat(self, u, F_):
            G_, Gd = super().geval_cat(u, F_)
            self._e35_Nd_last = Gd.get("Nd")
            return G_, Gd

        def geval_extrap(self, u, F_, q, f_hist):
            G_, Gd = super().geval_extrap(u, F_, q, f_hist)
            self._e35_Nd_last = Gd.get("Nd")
            return G_, Gd

        # ---- R5
        def _e35_before_solve(self, solver, k, Gn_true):
            if LOOP_ARMS.get(SW["arm"]) != "R5":
                return
            tau_in = float(self.c.get("tau_in", 1e-3))
            eta, why = ew_eta(k, Gn_true, self._e35_eta, tau_in, PARAMS["R5_gamma"], PARAMS["R5_alpha"],
                              PARAMS["R5_safe"])
            self._e35_eta = eta
            solver.tol = eta
            REC["r5"].append({"pass": k + 1, "eta": eta, "why": why, "tau_in": tau_in})

        # ---- R6 (lagged slope)
        def _e35_geval_pass(self, u1, F_):
            if LOOP_ARMS.get(SW["arm"]) != "R6" or getattr(self, "_e35_Nd_last", None) is None:
                return self.geval_cat(u1, F_)
            fu = self.fcat(u1, "res_base")
            L = self.L
            N = fu - L(u1)
            Nd = self._e35_Nd_last
            lhs = FM.Lhs8(L, self.dt, u1, N, Nd)
            Gd = {"fu": fu, "Jfu": None, "N": N, "Nd": Nd, "lhs": lhs, "e": None, "true": False, "lagged": True}
            self._e35_set_last(u1, fu, Gd)
            return F_ - lhs, Gd

        def _e35_set_last(self, u, fu, Gd):
            if hasattr(self, "_lastGd"):
                self._lastGd = Gd                     # E12 make_s2_class: e_est at this iterate
            if hasattr(type(self), "n_clear"):
                self._last = (u, fu)                  # E12 arm b / E33 T3a: chord point of the next rebuild

        def _e35_fresh(self, u, F_, fu):
            """The production true residual at u with f(u) already known: bitwise e8_step.Step8.Geval's formulas."""
            nfu = f_(_n2(fu))
            e = S8m.EPS_C * (1.0 + f_(_n2(u))) / nfu if nfu > 0 else 0.0
            Jfu = (self.fcat(u + e * fu, "res_slope") - fu) / e if e > 0 else jnp.zeros_like(fu)
            N, Nd = FM.NNd(self.L, u, fu, Jfu)
            lhs = FM.Lhs8(self.L, self.dt, u, N, Nd)
            Gd = {"fu": fu, "Jfu": Jfu, "N": N, "Nd": Nd, "lhs": lhs, "e": e, "true": True}
            self._e35_set_last(u, fu, Gd)
            self._e35_Nd_last = Nd
            self._e35_nfresh += 1
            return F_ - lhs, Gd

        def _e35_snap(self, s0):
            if LOOP_ARMS.get(SW["arm"]) != "R6":
                return None
            snap = {}
            for k_, v in vars(s0).items():
                if isinstance(v, list):
                    snap[k_] = list(v)
                elif isinstance(v, dict):
                    snap[k_] = dict(v)
                elif isinstance(v, set):
                    snap[k_] = set(v)
                else:
                    snap[k_] = v
            return {"rule": snap, "stall": dict(R31.STALL), "forced": set(self._e1_forced)}

        def _e35_restore(self, s0, snap):
            vars(s0).clear()
            vars(s0).update({k_: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else
                                  set(v) if isinstance(v, set) else v) for k_, v in snap["rule"].items()})
            R31.STALL.clear()
            R31.STALL.update(snap["stall"])
            self._e1_forced = set(snap["forced"])

        # ---- R2 (damped Newton) and the R9 update record
        def _e35_after_G(self, u, d, u1, G1, Gd1, F_, r, rlin, Gtrue_u, o):
            arm = LOOP_ARMS.get(SW["arm"])
            if arm == "R9":
                self._e35_d.append(d)
                del self._e35_d[:-2]
            if arm != "R2":
                return u1, G1, Gd1, rlin
            nrm = self.norm
            g_old = float(nrm(Gtrue_u))
            alphas = PARAMS["R2_alphas"]
            tried = [{"alpha": 1.0, "G": float(nrm(G1))}]
            ok = armijo_ok(tried[0]["G"], g_old, 1.0, PARAMS["R2_c"])
            a = 1.0
            for a in alphas[1:]:
                if ok:
                    break
                self._e35_nrej += 1
                u1 = u + a * d
                G1, Gd1 = self.geval_cat(u1, F_)
                tried.append({"alpha": a, "G": float(nrm(G1))})
                ok = armijo_ok(tried[-1]["G"], g_old, a, PARAMS["R2_c"])
            a_used = tried[-1]["alpha"]
            if a_used != 1.0:
                rlin = (1.0 - a_used) * r + a_used * rlin             # exact linear residual of the damped update
            o["e35_alpha"] = a_used
            o["e35_armijo_ok"] = bool(ok)
            REC["r2"].append({"pass": o.get("k"), "G_old": g_old, "tried": tried, "alpha": a_used, "armijo_ok": ok})
            return u1, G1, Gd1, rlin

        # ---- R6 re-check and R9 detection after the rule's update
        def _e35_after_update(self, s0, snap, st0, kind0, thr0, u1, G1, Gd1, g1, F_, k, o):
            arm = LOOP_ARMS.get(SW["arm"])
            if arm == "R6" and Gd1 is not None and Gd1.get("lagged"):
                REC["r6"].append({"pass": k + 1, "G_lagged": g1, "decision_lagged": kind0})
                if st0:
                    self._e35_restore(s0, snap)
                    G1, Gd1 = self._e35_fresh(u1, F_, Gd1["fu"])
                    g1 = float(self.norm(G1))
                    st0, kind0, thr0 = s0.update(g1)
                    o["G_true"] = g1
                    o["e35_fresh_recheck"] = True
                    REC["r6"][-1].update(G_fresh=g1, decision_fresh=kind0)
                return st0, kind0, thr0, u1, G1, Gd1, g1
            if arm == "R9":
                if st0 and kind0 not in tuple(F.FAIL_KINDS):      # the rule accepted (E1 / 1e-6 / floor-passes)
                    return st0, kind0, thr0, u1, G1, Gd1, g1
                hist = list(s0.hist)                         # [g0, g1, ..., g_k+1] after this update
                c = False
                dot = None
                if len(hist) >= 3 and len(self._e35_d) >= 2:
                    w = self.norm.w
                    dot = float(jnp.sum((self._e35_d[-1] * w) * (self._e35_d[-2] * w)))
                    c = cycle_test(hist[-1], hist[-3], dot, PARAMS["R9_lo"], PARAMS["R9_hi"]) or TEST["r9_force"]
                self._e35_c.append(bool(c))
                fire = c and (SW["arm"] == "R9" or (len(self._e35_c) >= 2 and self._e35_c[-2]))
                REC["r9"].append({"pass": k + 1, "ratio_k_over_k2": (hist[-1] / hist[-3]) if len(hist) >= 3 and
                                  hist[-3] else None, "dot_dk_dk1": dot, "cond": bool(c), "fired": bool(fire),
                                  "rule_clause": kind0})
                if fire:
                    o["e35_r9_fired"] = True
                    return True, CYCLE_KIND, thr0, u1, G1, Gd1, g1
            return st0, kind0, thr0, u1, G1, Gd1, g1
    StepR35.__name__ = "StepR35"
    StepR35._e35_src = src
    return StepR35


E35ST = {"uP": None}


# ------------------------------------------------------------------------------------------------ installers
def install_loop_class(R31):
    """e10_reuse.StepR -> StepR35 (make_step_classes reads R.StepR at call time).  Adds CYCLE_KIND to FAIL_KINDS."""
    F, Z = R31.F, R31.Z
    R = F.R
    if getattr(R.StepR, "__name__", "") == "StepR35":
        return R.StepR
    cls = make_stepr35(R, F, R31)
    R._e35_orig_StepR = R.StepR
    R.StepR = cls
    for mod in (F, Z.X):
        if CYCLE_KIND not in mod.FAIL_KINDS:
            mod.FAIL_KINDS = tuple(mod.FAIL_KINDS) + (CYCLE_KIND,)
    return cls


def install_pred_wrapper(R31, cx):
    """Pass-through recorder of the Newton start (every replay) + the R3 safeguard (only when SW arm == R3)."""
    import jax
    jnp = R31.Z.jnp
    S8m = R31.F.R.S8
    if getattr(S8m.pred_exactL_pc, "_e35", False):
        return
    orig = S8m.pred_exactL_pc
    g = float(cx.gas[0])

    def mins(u):
        rho = u[0]
        v2 = (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho
        p = (g - 1.0) * (u[4] - 0.5 * v2)
        bad = jnp.sum(~jnp.isfinite(u))
        return jnp.min(rho), jnp.min(p), bad
    mins_j = jax.jit(mins)

    def admissible_j(un, du, th):
        rmin, pmin, bad = mins(un + th * du)
        return (rmin > 0.0) & (pmin > 0.0) & (bad == 0)
    adm_j = jax.jit(admissible_j)

    def pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
        uP, info, b = orig(ops, un, un1, Nn, Nn1, dt, tau, tau_cg)
        if TEST["r3_scale"] > 0 and SW["arm"] == "R3":
            uP = un + TEST["r3_scale"] * (uP - un)               # TEST MODE only (see TEST)
        rmin, pmin, bad = (float(x) for x in mins_j(uP))
        nrm = R31.Z.S6.Norm(un)
        rec = {"min_rho_uP": rmin, "min_p_uP": pmin, "n_nonfinite_uP": int(bad),
               "dist_uP_un": float(nrm(uP - un)) if bad == 0 else None}
        if SW["arm"] == "R3" and not (rmin > 0.0 and pmin > 0.0 and bad == 0):
            du = uP - un
            if bad:
                du = jnp.where(jnp.isfinite(du), du, 0.0)          # non-finite entries: no move there (theta -> 0)
            assert bool(adm_j(un, du, 0.0)), "R3: u_n itself is not admissible"
            th, hi = bisect_theta(lambda t: bool(adm_j(un, du, t)), PARAMS["R3_halvings"])
            uP = un + th * du
            r2 = tuple(float(x) for x in mins_j(uP))
            rec.update(r3_fired=True, theta=th, theta_bracket_hi=hi, min_rho_u0=r2[0], min_p_u0=r2[1],
                       n_nonfinite_u0=int(r2[2]), dist_u0_un=float(nrm(uP - un)), nonfinite_masked=int(bad))
            info = dict(info, e35_R3=rec)
            REC["r3"].append(rec)
        REC["pred"].append(rec)
        return uP, info, b
    pred._e35 = True
    S8m.pred_exactL_pc = pred


def install_heat(R31, setname, force=False):
    """R7 / M6 / M7 on the Route-2 heat block (o1_gpu.make_mheat_r2 wrapped; resolved at call time).  force: install
    the wrapper with the switch off (identity check: every method then defers to the original class)."""
    O = R31.O
    arm = SW["arm"]
    if (arm not in ("R7", "M6", "M7") and not force) or getattr(O.make_mheat_r2, "_e35", False):
        return None
    jnp = R31.Z.jnp
    import jax
    import e6_core as C
    S6 = R31.Z.S6
    orig = O.make_mheat_r2

    def mk(Base, poles):
        if arm == "M7":
            assert all(abs(p.imag) == 0.0 for p in poles) and len({p.real for p in poles}) == 1, (
                "M7 (warm start) needs five identical real factors (pe_run): %s" % poles)
        cls = orig(Base, poles)

        class MHeatE35(cls):
            def apply(self, v, tau=None):
                self._e35_y = None
                return cls.apply(self, v, tau)

            def _solve(self, z, c, dS, rec):
                if arm == "M6":
                    return self._solve32(z, c, dS, rec)
                if arm == "M7" and getattr(self, "_e35_first", False) and getattr(self, "_e35_y", None) is not None:
                    self._e35_first = False
                    rhs = z[4]
                    y0 = self._e35_y
                    y, its, rel = self.kern.cg(self.er.params, c, self.dt, rhs, y0, jnp.asarray(self.tau),
                                               jnp.asarray(C.INNER_MAXIT), dS, jnp.asarray(True))
                    its = int(its)
                    rec.append([its, S6.f_(rel)])
                    self.n_real += 1
                    self.real_its += its
                    REC["heat"]["n_warm"] += 1
                    return z.at[4].set(self.er.D * y)
                self._e35_first = False
                return cls._solve(self, z, c, dS, rec)

            def _solve32(self, z, c, dS, rec):
                cplx = jnp.iscomplexobj(c)
                rhs = z[4].astype(jnp.complex128) if cplx else z[4]

                def lo(a):
                    a = jnp.asarray(a)
                    if jnp.iscomplexobj(a):
                        return a.astype(jnp.complex64)
                    return a.astype(jnp.float32) if jnp.issubdtype(a.dtype, jnp.floating) else a
                P32 = jax.tree_util.tree_map(lo, self.er.params)
                r32 = lo(rhs)
                y, its, rel = self.kern.cg(P32, lo(c), self.dt, r32, jnp.zeros_like(r32), jnp.asarray(self.tau,
                                           dtype=jnp.float32), jnp.asarray(C.INNER_MAXIT), lo(dS), jnp.asarray(True))
                assert y.dtype in (jnp.float32, jnp.complex64), ("M6: the CG did not run in single precision", y.dtype)
                y = y.astype(jnp.complex128 if cplx else jnp.float64)
                its = int(its)
                rec.append([its, S6.f_(rel)])
                REC["heat"]["n_solve32"] += 1
                if cplx:
                    self.n_cplx += 1
                    self.cplx_its += its
                    z = z.astype(jnp.complex128)
                else:
                    self.n_real += 1
                    self.real_its += its
                return z.at[4].set(self.er.D * y)

            def _fac(self, z, c, dS, s, rec):
                self._e35_first = True
                if arm != "R7":
                    out = cls._fac(self, z, c, dS, s, rec)
                else:
                    rich = self.rich if self.rich is not None else (self.arm[1] == "richardson")
                    w = self._solve(z, c, dS, rec)
                    if rich:
                        w = w + self._solve(z - self._F(w, s), c, dS, rec)
                        w = w + self._solve(z - self._F(w, s), c, dS, rec)     # R7: the second correction
                        REC["heat"]["n_rich_extra"] += 1
                    out = w
                if arm == "M7":
                    self._e35_y = out[4] / self.er.D
                return out
        MHeatE35.arm = getattr(cls, "arm", None)
        MHeatE35.rich = getattr(cls, "rich", None)
        MHeatE35.form = getattr(cls, "form", "pf")
        return MHeatE35
    mk._e35 = True
    O.make_mheat_r2 = mk
    return {"heat_arm": arm, "set": setname}


def install_r8():
    """R8: e8_scheme.MHeat.__init__ builds the frozen-kappa EnergyRow (Tn, D, kappa faces) at u^P when StepR35's
    predictor hook has stored it (consumed once, at the step's MHeat construction); MHeatX keeps un_ = u_n for its exact-L
    Richardson operator and MHeatW keeps u_n for the temperature-form map."""
    S6m = sys.modules["e8_scheme"]
    if getattr(S6m.MHeat.__init__, "_e35", False):
        return
    orig = S6m.MHeat.__init__

    def init(self, ops, un, dt, tau):
        st = E35ST["uP"]
        E35ST["uP"] = None
        if st is not None:
            REC["heat"]["r8_frozen_at_uP"] = REC["heat"].get("r8_frozen_at_uP", 0) + 1
            return orig(self, ops, st, dt, tau)
        return orig(self, ops, un, dt, tau)
    init._e35 = True
    S6m.MHeat.__init__ = init


def install_step_setup(R31, arm, fam):
    """cfg arms and the R4 class arm over e31_run.step_setup (Table-1 check runs first on the unchanged config)."""
    orig = R31.step_setup
    if getattr(orig, "_e35", False):
        return
    ns = None
    if arm == "R4":
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        e33c = os.path.join(os.path.dirname(os.path.dirname(HERE)), "E33_additional_elements", "code")
        if e33c not in sys.path:
            sys.path.append(e33c)
        import types
        R = R31.F.R
        ns = types.SimpleNamespace(R=R, S8=R.S8, f_=R.f_, _n2=R._n2, jnp=R.jnp, isfin=R._isfin)

    def step_setup(cx, case):
        S = orig(cx, case)
        cfg = dict(S["cfg"])
        ch = {}
        if arm == "R1":
            cfg["outer_cap"] = PARAMS["R1_cap"]
            ch["outer_cap"] = cfg["outer_cap"]
        elif arm in ("M2_m5", "M2_m20"):
            cfg["restart"] = PARAMS["M2_m"][arm]
            ch["restart"] = cfg["restart"]
        elif arm == "M3":
            assert S["fam"] in ("S", "K"), "M3 is an S / K arm"
            cfg["tau_in"] = PARAMS["M3_tau_in"]
            S["conf"] = dict(S["conf"], tau_in=cfg["tau_in"])
            ch["tau_in"] = cfg["tau_in"]
        elif arm == "M4":
            cfg["tau_P"] = PARAMS["M4_tau_P"]
            ch["tau_P"] = cfg["tau_P"]
        elif arm == "R4":
            import e33_arms as A33
            S = A33.apply_class_arms(S, {"T3a"}, S["fam"], ns=ns)
            if S["fam"] == "H":
                R31.CV["H"] = 2
            ch["R4"] = "E33 T3a class; items %s; CV %s" % (list(S["vcfg"]["items"]), dict(R31.CV))
        S["cfg"] = cfg
        S["table1"] = dict(S["table1"], e35={"arm": arm, "changes": ch})
        return S
    step_setup._e35 = True
    R31.step_setup = step_setup


def install(R31, cx, arm, fam, setname):
    """Install the arm's machinery AFTER base_install (context built).  Returns a description dict."""
    assert arm in REPLAY_ARMS + MARCH_ARMS + ("off_all",), arm
    if arm in FAMILIES and fam not in FAMILIES[arm]:
        raise ValueError("E35: arm %s is not a change on family %s (spec row) - refused, it would be the base" % (arm, fam))
    SW["arm"] = arm
    desc = {"arm": arm, "doc": ARM_DOC.get(arm, "machinery installed, every switch off"), "family": fam}
    install_pred_wrapper(R31, cx)                       # recorder (pass-through) on every replay / march
    if arm in LOOP_ARMS or arm in ("off_all", "R8"):
        install_loop_class(R31)
        desc["step_class"] = "StepR35 (patched verbatim copy of e10_reuse.StepR.run)"
    if arm == "off_all":                                # every machinery, every switch off (identity check)
        SW["arm"] = "off_all"
        install_r8()
        install_heat(R31, setname, force=True)
        install_step_setup(R31, "off_all", fam)
        return desc
    if arm in ("R7", "M6", "M7"):
        desc["heat"] = install_heat(R31, setname)
    if arm == "R8":
        install_r8()
    if arm in ("R1", "M2_m5", "M2_m20", "M3", "M4", "R4"):
        install_step_setup(R31, arm, fam)
    if arm in ("R11", "R10_d001", "R10_d002", "R10_rh"):
        R31.JVP["on"] = True
        desc["products"] = "chord by the exact forward-mode tangent (e31_run JVP option)"
    return desc


def pre_ctx_limiter(arm, l1code):
    """R10 (before the context is built): L1's switchable limiter at class level, mode set before any trace."""
    if l1code not in sys.path:
        sys.path.insert(0, l1code)
    import l1_common as L1C
    L1C.install_limiter()
    if arm in PARAMS["R10_delta"]:
        L1C.MODE.update(kind="cont", S="C2", delta=float(PARAMS["R10_delta"][arm]), stats=False)
    else:
        L1C.MODE.update(kind="hard", stats=False)
    return {"limiter_mode": dict(L1C.MODE)}


def reset_records():
    for k in ("pred", "r3", "r2", "r5", "r6", "r9"):
        REC[k] = []
    REC["heat"] = {"n_solve32": 0, "n_warm": 0, "n_rich_extra": 0}


# ------------------------------------------------------------------------------------------------ R9 rescue (two halves)
def install_r9_rescue(F, Z):
    """R9 / R9d: when a step ends on CYCLE_KIND, it is redone as two steps of dt/2 by the ramp's own construction
    (e31_run.ramp_start / taylor_hist): ts1 history at h = dt/2 from u_n (Jf_n = one FD product, 1 f; f_n reused), item-5
    memory with that one slope, e-floor history cleared; then the second half with history (t_n, t_n + h).  e15_gpu.run_step
    is wrapped (resolved at call time by e31_run.run_one_step and by l1_rep.job_rep).  No recursion: a cycle inside a half
    step fails the rescue.  The ts1 defect (1/96) h^3 |Ndot-dot| is estimated with Ndot-dot ~ (Ndot(u_h) - Ndot(u_n)) / h,
    Ndot = q - L f, L = the exact heat Jacobian at u_n (diagnostic L, not counted)."""
    if getattr(F.run_step, "_e35_r9", False):
        return "installed"
    orig = F.run_step

    def run_step(cls, cap, cx, hist, dt, cfg, vcfg, mem, e_hist, j, M, arm):
        out = orig(cls, cap, cx, hist, dt, cfg, vcfg, mem, e_hist, j, M, arm)
        u, fu, q, info, mo, rec, st = out
        if rec.get("stop_fired") != CYCLE_KIND:
            return out
        S6 = Z.S6
        h = 0.5 * float(dt)
        un, fn = hist["un"], hist["fn"]
        Jfn = S6.sync(cx.jf(un, fn))
        items = vcfg.get("items", (1,))
        h1 = {"un1": un - h * fn, "fn1": fn - h * Jfn, "un": un, "fn": fn, "Jfn": Jfn}
        o1 = orig(cls, cap, cx, h1, h, cfg, vcfg, Z.X.init_mem(items, {"Jfn": Jfn}), [], j, M, arm)
        keep = ("stop_fired", "failed", "passes", "inner_its_per_pass", "G0", "G_norms_true", "n_f", "d_per_pass",
                "e_raw_final", "deferred_passes")
        r9 = {"aborted": {k: rec.get(k) for k in keep}, "f_ts1_history": 1, "half": [{k: o1[5].get(k) for k in keep}]}
        res = o1
        ok = not o1[5].get("failed") and bool(Z.F.finite(o1[0]))
        if ok:
            uh, fh, qh = o1[0], o1[1], o1[2]
            h2 = {"un1": un, "fn1": fn, "un": uh, "fn": fh, "Jfn": qh}
            o2 = orig(cls, cap, cx, h2, h, cfg, vcfg, Z.X.init_mem(items, {"Jfn": qh}), [], j, M, arm)
            r9["half"].append({k: o2[5].get(k) for k in keep})
            ok = not o2[5].get("failed") and bool(Z.F.finite(o2[0]))
            res = o2
            try:
                L = F.R.Lop(cx.ops, un, "exact")
                nrm = S6.Norm(un)
                Nd_n = Jfn - L(fn)
                Nd_h = qh - L(fh)
                nddot = nrm((Nd_h - Nd_n) / h)
                r9["ts1_defect_estimate"] = {"value": h ** 3 * nddot / 96.0, "Nddot_norm": nddot,
                                             "formula": "(1/96) h^3 |Nddot|, Nddot ~ (Ndot(u_h) - Ndot(u_n))/h"}
            except Exception as ex:                      # noqa: BLE001  (diagnostic only)
                r9["ts1_defect_estimate"] = {"error": repr(ex)}
        r9["n_f_total"] = int(rec.get("n_f") or 0) + 1 + sum(int(x.get("n_f") or 0) for x in r9["half"])
        r9["rescued"] = bool(ok)
        rec2 = dict(rec)
        rec2["e35_r9"] = r9
        rec2["stop_fired"] = "R9_rescued" if ok else "R9_rescue_failed"
        rec2["failed"] = not ok
        rec2["n_f_rescue_total"] = r9["n_f_total"]
        REC["r9"].append({"rescue": r9})
        return (res[0], res[1], res[2], res[3], res[4], rec2, res[6])
    run_step._e35_r9 = True
    F.run_step = run_step
    return "installed"


# ------------------------------------------------------------------------------------------------ exact tangent (L1 path)
def jvp_cls_copy(base, cx):
    """VERBATIM copy of e31_run.jvp_cls's class body (drift-checked by e35_checks.py --unit) for the L1-source replays,
    where e31_run cannot be imported (its import re-binds o1_gate's GATE_RES before L1's configuration)."""
    jC = cx.ops._jC

    class JvpStep(base):
        def jfd(self, v, cat, diag=False):
            if diag:
                return base.jfd(self, v, cat, diag)
            self._e31_njvp = getattr(self, "_e31_njvp", 0) + 1
            pt = self.Au if hasattr(type(self), "n_clear") else self.un        # arm b: the rebuilt chord point
            return jC(pt, v)
    JvpStep.__name__ = "JvpStep_" + base.__name__
    return JvpStep


def install_l1(ns, cx, arm, fam):
    """The E35 switch inside l1_rep.job_rep (O2-31 configuration).  ns carries F, Z, O, STALL, CV, JVP.  The step class,
    items and cfg are built by job_rep from F.make_e15_class / F.arm_conf / F.P.cfg: those three are wrapped here."""
    if arm in FAMILIES and fam not in FAMILIES[arm] and not arm.startswith("R10"):
        raise ValueError("E35: arm %s is not a change on family %s" % (arm, fam))
    assert arm not in ("R7", "R11") and not arm.startswith("M"), ("not an L1-source arm", arm)
    F = ns.F
    SW["arm"] = arm
    desc = {"arm": arm, "doc": ARM_DOC.get(arm), "path": "l1_rep.job_rep + E35 switch"}
    install_pred_wrapper(ns, cx)
    if arm in LOOP_ARMS or arm == "R8":
        install_loop_class(ns)
    if arm == "R8":
        install_r8()
    if arm in ("R9", "R9d"):
        install_r9_rescue(F, ns.Z)
    if arm == "R1":
        P = F.P
        oc = P.cfg

        def cfg(base, **kw):
            c = oc(base, **kw)
            c["outer_cap"] = PARAMS["R1_cap"]
            return c
        P.cfg = cfg
        desc["outer_cap"] = PARAMS["R1_cap"]
    if arm == "R4" or arm.startswith("R10"):
        omc, oac = F.make_e15_class, F.arm_conf
        e33c = os.path.join(os.path.dirname(os.path.dirname(HERE)), "E33_additional_elements", "code")
        if e33c not in sys.path:
            sys.path.append(e33c)

        def make_e15_class(case, carm):
            cls, cap = omc(case, carm)
            if arm == "R4":
                import types
                import e33_arms as A33
                R = F.R
                cls = A33.make_rebuild_class(cls, types.SimpleNamespace(R=R, S8=R.S8, f_=R.f_, _n2=R._n2, jnp=R.jnp))
            else:
                cls = jvp_cls_copy(cls, cx)
            return cls, cap
        F.make_e15_class = make_e15_class
        if arm == "R4" and fam == "H":
            def arm_conf(case, carm):
                c = dict(oac(case, carm))
                c["items"] = tuple(i for i in c["items"] if i != 3)
                return c
            F.arm_conf = arm_conf
        desc["class"] = "E33 T3a rebuild (item 3 off on H)" if arm == "R4" else "exact-tangent chord products"
    return desc
