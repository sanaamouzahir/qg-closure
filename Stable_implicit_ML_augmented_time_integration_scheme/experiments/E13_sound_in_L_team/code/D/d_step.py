"""E13 PART_D copy of base3d/e9_step.py (changes marked "E13-D"): Gwn is first-class (built from the portable v2
frozen primal when the context has none; fwn and frozen-JVP calls counted separately); optional floored norm for any
arm via floor_norm(); optional U10 diagnostic 'pred_scaled' (predictor FGMRES in Norm-scaled variables, as the 1D
step) -- default OFF, diagnostic only.
E9 pilot step: the production implicit-slope step (e8_step.Step8, IMPORTED, not copied) with sound in L.
Changes, all in memory (no production file is edited):
  1. L_tot = L_heat (production exact heat JVP, Lop 'exact') + L_ac (e9_ac, 6th-order central, at u_n).
  2. M^-1 = five factor solves of (I - gamma dt (L_kappa,E + L_ac)) by elimination + Jacobi-CG (e9_ac.AcFactor),
     replacing the energy-row heat CG (MHeat).  Same tolerance tau_cg.
  3. Predictor (I - (2/3) dt L_tot) u^P = (2/3) rhs by FGMRES(10) to tau_P (production e4_krylov.fgmres), right-
     preconditioned by the elimination solve with theta = 2/3 at tau_cg_pred (coordinator note; the energy-row
     reduction no longer applies once L_ac couples the rows).
  4. Weights: the relaxed option-2 numerators (e9_weights.install into the imported e8_weights module, for the
     duration of the step only).
  5. resid = 'Glin' (the part-F winner): the residual uses the LINEARISED frozen-weight flux about u* = u^P,
        f_G(u) = f(u*) + Jfz(u*) (u - u*),   slope = Jfz(u*) f_G(u)  (the production FD slope of an affine f is exact),
     and the chord product is Jfz(u*) v; Jfz = the lever-3a frozen-weight JVP (E10 patch_frozen, imported read-only,
     supplied by the context as cx.jvp_frozen(u, v)).  After the step the FULL f(u_{n+1}) is returned for the history.
     resid = 'full' keeps the production residual (control).
Items 2/3 are injected by temporarily rebinding e8_step.MHeat / e8_step.pred_exactL_pc around Step8.run (the E8b-toy
precedent: in-memory redirect, restored in a finally block)."""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import e9_ac as AC  # noqa: E402
import e9_weights as W9  # noqa: E402


def _imports():
    import e8_step as S8
    import e8_scheme as S6
    import e8_weights as W8
    import e6_core as C
    import jax
    import jax.numpy as jnp
    return S8, S6, W8, C, jax, jnp


class LtotOp:
    def __init__(self, Lh, ac):
        self.Lh, self.ac, self.n = Lh, ac, 0

    def __call__(self, v):
        self.n += 1
        return self.Lh(v) + self.ac.L(v)


class MAc:
    """Drop-in for e8_scheme.MHeat: apply(v) = five elimination solves; log entries [[its, rel] x 5] per apply."""

    class _ER:
        pass

    def __init__(self, ac, dt, tau, gamma_w):
        self.ac, self.dt, self.tau, self.g = ac, float(dt), float(tau), float(gamma_w) * float(dt)
        self.log = []
        self.dS = ac.h
        self.er = MAc._ER()
        self.er.D, self.er.kf = ac.D, ac.kf

    def apply(self, v, tau=None):
        tau = self.tau if tau is None else float(tau)
        z = v
        rec = []
        for _ in range(5):
            z, its, rel = self.ac.solve(z, self.g, tau)
            rec.append([its, rel])
        self.log.append(rec)
        return z


def make_pred(step, scaled=False):
    """scaled=True (E13-D, U10 diagnostic): FGMRES on the Norm-scaled system, as the 1D c4_step predictor does."""
    S8, S6, W8, C, jax, jnp = _imports()

    def pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
        rhs = 2.0 * un - 0.5 * un1 + dt * (2.0 * Nn - Nn1)
        b = (2.0 / 3.0) * rhs
        g = (2.0 / 3.0) * dt
        L = step.L
        cg = []

        def M(r):
            z, its, rel = step.ac.solve(r, g, tau_cg)
            cg.append(its)
            return z
        if scaled:
            w = step.norm.w
            xs, rec = C.K4.fgmres(lambda y: (y / w - g * L(y / w)) * w, lambda y: M(y / w) * w, b * w, restart=10,
                                  tol=float(tau), maxiter=C.INNER_MAXIT, wall_limit_s=C.INNER_WALL, warmup=False)
            x = xs / w
        else:
            x, rec = C.K4.fgmres(lambda v: v - g * L(v), M, b, restart=10, tol=float(tau), maxiter=C.INNER_MAXIT,
                                 wall_limit_s=C.INNER_WALL, warmup=False)
        info = {"kind_detail": "E9: (I - (2/3) dt L_tot) by FGMRES(10), right-preconditioned by the acoustic+heat "
                               "elimination (Jacobi-CG) at theta = 2/3", "fgmres_its": rec.get("its"),
                "fgmres_status": rec.get("status"), "fgmres_true_final": rec.get("true_final_residual"),
                "tau_P": float(tau), "tau_cg_pred": float(tau_cg), "pc_cg_its": cg, "pc_cg_solves": len(cg),
                "pc_cg_its_total": int(sum(cg))}
        return x, info, b
    return pred


def floor_norm(st):
    """E13-D (moved out of Step9 so any arm, incl. the production Step8, can use it): momentum scales of the production
    Norm floored at rho_bar * c_bar (part F); in place on st.norm."""
    S8, S6, W8, C, jax, jnp = _imports()
    un = st.un
    g = float(st.cx.gas[0])
    rho, p, h = AC.background(un, g)
    fl = float(jnp.mean(rho) * jnp.mean(jnp.sqrt(g * p / rho)))
    s = np.asarray(st.norm.scales, dtype=float)
    for i in (1, 2, 3):
        s[i] = max(s[i], fl)
    ncell = int(np.prod(un.shape[1:]))
    w = 1.0 / (s * np.sqrt(5.0 * ncell))
    st.norm.scales = [float(x) for x in s]
    st.norm.w = jnp.asarray(w).reshape((5,) + (1,) * (un.ndim - 1))
    st.norm_floor = fl


def make_step_class():
    S8, S6, W8, C, jax, jnp = _imports()

    class Step9(S8.Step8):
        """c keys (in addition to Step8's): resid ('Glin' | 'Gwn' | 'full'), weights ('relaxed' | 'optionB'), mfloor.
        'Gwn' (Part G): f in G = WENO5-Z flux with the weights captured at u_n and held fixed (cx.frozen_primal from
        e9_frozen_primal.make_frozen_primal); chord product = its exact JVP at u_n (= frozen-weight JVP)."""

        def __init__(self, cx, hist, dt, c):
            super().__init__(cx, hist, dt, c)
            self.ac = AC.AcFactor(self.ops, self.un, float(cx.gas[0]))
            self.L = LtotOp(self.L, self.ac)
            self.resid = self.c.get("resid", "Glin")
            self.jvpz = getattr(cx, "jvp_frozen", None)
            if self.resid == "Glin":
                assert self.jvpz is not None, "resid 'Glin' needs cx.jvp_frozen (lever-3a frozen-weight JVP)"
            if self.resid == "Gwn":            # Part G: frozen-at-u_n PRIMAL flux (e9_frozen_primal wrapper)
                if getattr(cx, "frozen_primal", None) is None:     # E13-D: GPU context -> portable v2 wrapper
                    import e9_frozen_primal_v2 as FP2
                    cx.frozen_primal = FP2.make_frozen_primal(cx)
                    sc = cx.frozen_primal["self_check"]
                    assert sc["capture_equals_production_f_rel"] <= 1e-10 and sc["fwn_at_capture_point_rel"] <= 1e-10, sc
                self.fp = cx.frozen_primal
                _, self.Wn = self.fp["capture"](self.un)
            self.us = None
            self.n_jvpz = 0
            self.n_fwn = 0                     # E13-D
            if self.c.get("mfloor", False):
                self._floor_norm()

        def _floor_norm(self):
            floor_norm(self)

        # --- residual-side: linearised frozen-weight flux about u^P (first f call of run() is f(u^P))
        def f(self, u):
            if self.resid == "Gwn":
                self.nf += 1
                self.n_fwn += 1                # E13-D
                return self.fp["fwn"](u, self.Wn)
            if self.resid != "Glin":
                return S8.Step8.f(self, u)
            if self.us is None:
                self.us = u
                self.nf += 1
                self.fs = self.ops._f(u)
                return self.fs
            self.n_jvpz += 1
            return self.fs + self.jvpz(self.us, u - self.us)

        def jfd_n(self, v):
            if self.resid == "Gwn":
                self.n_jvpz += 1
                return self.fp["jvp"](self.un, v, self.Wn)
            if self.resid != "Glin":
                return S8.Step8.jfd_n(self, v)
            if self.us is None:                      # A before any residual (not reached in run(); safe default)
                self.us = self.un
                self.fs = self.fn
            self.n_jvpz += 1
            return self.jvpz(self.us, v)

        def run(self, phase_diag=True):
            old_w = None
            if self.c.get("weights", "relaxed") == "relaxed":
                old_w, _ = W9.install(W8)
            saved = (S8.MHeat, S8.pred_exactL_pc)
            ac = self.ac
            S8.MHeat = lambda ops, un, dt, tau: MAc(ac, dt, tau, W8.GAMMA)
            S8.pred_exactL_pc = make_pred(self, scaled=bool(self.c.get("pred_scaled", False)))
            try:
                u, fu, Jfu, info = S8.Step8.run(self, phase_diag)
            finally:
                S8.MHeat, S8.pred_exactL_pc = saved
                if old_w is not None:
                    W9.restore(W8, old_w)
            if self.resid in ("Glin", "Gwn") and bool(S6._isfin(u)):
                fu = self.ops._f(u)                   # full f(u_{n+1}) for the next step's history
                self.nf += 1
                info["n_f"] = self.nf
            info["e9"] = {"resid": self.resid, "weights": self.c.get("weights", "relaxed"), "n_jvp_frozen": self.n_jvpz, "n_fwn": self.n_fwn,
                          "pred_scaled": bool(self.c.get("pred_scaled", False)),
                          "n_Lac": self.ac.n_L, "slope": "FD (c = 1e-7) of the residual's f (exact for the affine "
                                                          "f_G in 'Glin')"}
            return u, fu, Jfu, info
    return Step9


# ------------------------------------------------------------------------------------------- E13-D: user ruling stop rule
def _stop_rule_module():
    import importlib.util
    p = os.path.join(os.path.dirname(os.path.dirname(HERE)), "code", "tools", "stop_rule.py") \
        if os.path.basename(HERE) == "D" else None
    p = os.path.join(os.path.dirname(HERE), "tools", "stop_rule.py")
    spec = importlib.util.spec_from_file_location("e13_stop_rule", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SR = _stop_rule_module()


class PilotRulingRule(SR.RulingRule):
    """The E13 shared RulingRule (code/tools/stop_rule.py, user ruling 2026-10-07) with the e8_step.S0Rule interface:
    update(g) -> (stop, kind, thr) and the attribute stall_pass (used by e8_step.cap_flags).  Logic = RulingRule's,
    inherited unchanged; only the return tuple is adapted."""

    def __init__(self, g0, rel=1e-6, fac=10.0):
        super().__init__(g0, rel, fac)
        self.stall_pass = None

    def update(self, g):
        had = self.floor is not None
        st, kind = SR.RulingRule.update(self, g)
        if not had and self.floor is not None:
            self.stall_pass = len(self.hist) - 1
        thr = max(self.rel * self.g0, self.fac * self.floor if self.floor is not None else 0.0)
        return st, kind, thr


FAIL_KIND = "S0fix_FAIL_floor"


def install_ruling(S8):
    """In memory: e8_step.S0Rule -> PilotRulingRule (no E8 file edited).  Returns the previous class."""
    old = S8.S0Rule
    S8.S0Rule = PilotRulingRule
    return old


def ruling_unit_test(n=2000, seed=0):
    """PilotRulingRule == RulingRule on identical residual histories (random geometric/stalling sequences)."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        g0 = 10 ** rng.uniform(-8, 2)
        a, b = SR.RulingRule(g0), PilotRulingRule(g0)
        g = g0
        for k in range(10):
            g = g * 10 ** rng.uniform(-3, 0.3) if rng.random() > 0.05 else float("nan")
            ra, rb = a.update(g), b.update(g)
            assert ra == rb[:2] and a.floor == b.floor and a.failed == b.failed, (ra, rb, a.floor, b.floor)
            if ra[0]:
                break
    return True
