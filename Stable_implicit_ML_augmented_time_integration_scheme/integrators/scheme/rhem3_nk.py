"""integrators.scheme.rhem3_nk -- the three-step scheme (scheme/rhem3.py) with its inner iteration as a chord
Newton-Krylov loop, an OPTION for the 3-D Newton-Krylov pilot (design note ML3D_OPTIONS.md, addendum (g''), pilot steps
0-1).  Default inner='picard': the class IS rhem3.RHEM3 (no method of the Picard path is touched; the off test asserts
bit-identity), so rhem3.py stays unchanged and every existing job's sha gate stays valid.

DEPARTURE FROM "NO NEWTON" (22 Oct ruling): Newton-Krylov in the three-step step is a departure from the "no Newton
anywhere" rule of the S5 arms and the data lane.  Sanaa approved it for this pilot only (2026-10-22, via the
coordinator).  It is never a default.

The inner loop (inner='nk'), ported from the E31 lane-S chord Newton-Krylov (E8 e8_step / E10 e10_reuse GCRO(10), E15
E1 stop, E25 guard, E27 stall2g; the copies read are in the session scratchpad tgv_high_M/orcd):
  residual  the E-form of the W-form residual, ACTION-FREE:  Ghat(u) = E(X) G(u)
            = E(X)u - r - h EW1(X) N(u) - h^2 EWd(X) Ndot(u),   X = h L_P with ONE L per step at the predictor
            (nk_L='pred', default: a fixed residual function as in the old chord; its fixed point differs from the
            1-D-rule Picard loop's (L at every iterate) at O(h^6) -- the data's u*, Picard increments and shadow Picard
            loop all use this same L).  nk_L='iterate' is an ablation.  Cost: f, one tangent (J f), 3 L applications.
            No E^-1 action.
  operator  chord, the FULL Jacobian frozen at u_n (advection, pressure, acoustics, heat):
            A v = E(X)v - h EW1(X)(J_n v - L v) - h^2 EWd(X)(J_n J_n v - L J_n v), X = h L, L = L_P   (old item 3 off: 2
            tangents per vector, the Hessian term dropped as in the old chord; nk_hess=True adds it)
  precond.  right, heat-only: M^-1 = E(X)^-1 by ONE real + ONE complex shifted solve with nk_pc_cycles FIXED
            stationary multigrid cycles each (rhem2's tcyc path, L3D.solve(cycles=m)): the "cheap heat solve" of the old
            chord vector, NOT one converged E^-1 action per vector.  nk_pc='exact' (converged action per vector) and
            'none' are ablations.
  Krylov    GCRO(10) with the kept space (U, C), A U = C, C orthonormal in the problem's weighted inner product
            (= the old scaled-space Euclidean product), every cycle appended, the kept space carried across the NK
            passes of one step (A is fixed for the step); inner tolerance nk_tau_in = 3e-3 (old family S), inner cap 100
            new vectors per solve, outer cap 10 passes.
  stop      E1 + guard + stall2g + fail-safes, clause order of E15 E1Rule / E25 make_guarded / E27 stall2g:
              d_k = |delta_k|, rho = d_k / d_{k-1}, s_hat = rho / (1 - rho) d_k (inf if rho >= 0.9 or < 2 passes)
              E1 accept  s_hat <= 0.1 e   AND the guard |Ghat_k| <= c |Ghat_0| (c = 1e-3, family S)
              accept     |Ghat_k| <= 1e-6 |Ghat_0|
              floor      registered (= min |Ghat| over the passes) only after TWO consecutive passes without a 10 %
                         decrease (stall2g); floor <= 1e-3 |Ghat_0|: accept at |Ghat_k| <= 10 floor; else FAIL
              FAIL       |Ghat_k| > 10 |Ghat_0| or non-finite (divergence guard); 10 passes without a stop
            e = the lagged estimate e_prev of the three-step step (the Picard stop's theta e_prev; the old E1 used the
            step's own embedded estimate at the iterate, which costs an action here).  A failed NK step raises StepFail:
            under rules '1d' the step is redone by the one-step-member sub-steps, exactly as a failed Picard step.
Counting: every primitive goes through RHEM3's counted primitives; the roles are sticky ledger components
  nk_setup (L at the iterate + r), nk_resid (Ghat), nk_krylov (A v: tangents + L applications), nk_pc (the cheap heat
  solves), nk_gcro (orthogonalisation / combinations), nk_chord (L at u_n, only when the step did not already form it),
  record (data recording: never part of the scheme's cost).
Recording (nk_recorder, step 1 of the pilot; OFF by default, never changes the march): per NK iterate u_k the iterate,
the NK correction delta_k, |Ghat_k| and the Picard increment at the same state dup_k = -E^-1(X_k) Ghat(u_k) (one action,
role 'record'); a tight NK continuation from the accepted state to |delta| <= 1e-12 (1 + |u|) (u*, the target); a shadow
Picard loop from the same predictor (the production 1-D-rule passes, L at the iterate, at most 6), its iterates and
increments ((g') inputs).  The recorder writes them; this module only hands them over.
Host-driven control flow as rhem3.  Pure python at import.
"""
import math
import time

import numpy as np

from integrators.scheme import rhem3 as R3
from integrators.scheme import rhem2 as R2

StepFail = R3.StepFail

NK_OPTIONS = {
    "inner": "picard",        # 'picard' (= rhem3.RHEM3, bit-identical) | 'nk' (this module's loop)
    "nk_L": "pred",           # L of the step: 'pred' (ONE L at the predictor for the residual, the chord operator
                              # and the preconditioner: a fixed residual function, the old chord's form) | 'iterate'
                              # (ablation: residual L re-formed at every NK iterate, chord L at u_n; the ignored dL/du
                              # term then limits the NK rate -- 1-D laptop test: rate ~0.5, NK fails its stop)
    "nk_pc": "cycles",        # 'cycles' (cheap heat-only E^-1, fixed cycles) | 'exact' (converged action) | 'none'
    "nk_pc_cycles": 2,        # stationary multigrid cycles per pole solve of the preconditioner
    "nk_J": "un",             # chord: the full Jacobian frozen at u_n (default, the pilot's order) | 'iterate'
                              # (ablation: J re-formed at every NK iterate, the kept space cleared; = old family K)
    "nk_hess": False,         # chord operator: the Hessian term of dNdot/du (old chord: dropped)
    "nk_restart": 10,         # GCRO(m)
    "nk_tau_in": 3e-3,        # inner relative tolerance (old family S, E26 arm gt)
    "nk_inner_cap": 100,      # new Krylov vectors per solve
    "nk_outer_cap": 10,       # NK passes per step
    "nk_guard_c": 1e-3,       # E25 guard constant, family S (TG, KH)
    "nk_cap_bytes": 10e9,     # kept-space memory budget (pairs U, C)
    "nk_tight": 1e-12,        # recording only: the tight continuation's target |delta| <= tol (1 + |u|)
    "nk_tight_tau_in": 1e-6,  # recording only: inner tolerance of the tight continuation
    "nk_tight_cap": 8,        # recording only: passes of the tight continuation
    "nk_shadow_passes": 6,    # recording only: passes of the shadow Picard loop ((g') inputs)
    "nk_guess": "off",        # GMRES initial guess x0 of every NK linear solve (NK pilot step 2-3, 23 Oct):
                              # 'off' (x0 = 0: the pilot, bit for bit) | 'dup' (x0 = the Picard increment
                              # dup_k = -E^-1(X) Ghat(u_k): ONE converged action, the non-ML ablation) | 'net'
                              # (x0 = dup_k + s * N2(features): the N_2 recipe as a Krylov initial guess, net = guess_net)
}
STALL_RATIO = 0.9
FLOOR_MAX = 1e-3
REL0 = 1e-6
DIVERGE = 10.0


class NKStop:
    """E1 + guard + stall2g + fail-safes on the true residual norms (clause order of e15 E1Rule.update, e25
    make_guarded.update, e27 stall2g Stall2Rule.update; band OFF as in E31).  update(g, d) -> (done, clause)."""

    ACCEPT = ("E1", "S0_rel1e-6", "S0_floor_passes")

    def __init__(self, g0, e, c):
        self.g0, self.e, self.c = float(g0), e, float(c)
        self.hist = [float(g0)]
        self.ds = []
        self.floor = None
        self.stall_pass = None
        self.run2 = 0
        self.deferred = 0
        self.refusals = 0
        self.log = [{"pass": 0, "G": self.g0, "e": e}]

    def shat(self):
        ds = self.ds
        if len(ds) < 2 or not (ds[-2] > 0) or not math.isfinite(ds[-1]):
            return None, math.inf
        rho = ds[-1] / ds[-2]
        return rho, (rho / (1.0 - rho) * ds[-1] if rho < 0.9 else math.inf)

    def update(self, g, d):
        g = float(g)
        self.ds.append(float(d))
        rho, sh = self.shat()
        rec = {"pass": len(self.ds), "G": g, "G_over_G0": g / self.g0 if self.g0 > 0 else None, "d": float(d),
               "rho": rho, "s_hat": sh, "e": self.e}
        if not math.isfinite(g) or g > DIVERGE * self.g0:             # stall2g divergence guard (fails at once)
            self.hist.append(g)
            rec["clause"] = "FAIL_divergence_guard"
            self.log.append(rec)
            return True, rec["clause"]
        prev = self.hist[-1]
        defer = False                                                # stall2g: floor only after TWO stalled passes
        if self.floor is None and math.isfinite(prev) and g >= STALL_RATIO * prev:
            self.run2 += 1
            defer = self.run2 < 2
        else:
            self.run2 = 0
        self.hist.append(g)
        if defer:
            self.deferred += 1
            rec["stall_deferred"] = True
        elif self.floor is None and math.isfinite(prev) and g >= STALL_RATIO * prev:
            self.floor = float(min(x for x in self.hist[1:] if math.isfinite(x)))
            self.stall_pass = len(self.hist) - 1
        ok_floor = self.floor is not None and self.floor <= FLOOR_MAX * self.g0
        kind = None
        e1 = self.e is not None and math.isfinite(self.e) and sh <= 0.1 * self.e
        guard_ok = self.g0 > 0 and g <= self.c * self.g0
        rec["e1_test_passed"] = bool(e1)
        rec["guard_ok"] = bool(guard_ok)
        if e1 and guard_ok:
            kind = "E1"
        else:
            if e1:
                self.refusals += 1
                rec["guard_refused"] = "|G| > c |G0|"
            if g <= REL0 * self.g0:
                kind = "S0_rel1e-6"
            elif self.floor is not None:
                if ok_floor:
                    if g <= 10.0 * self.floor:
                        kind = "S0_floor_passes"
                else:
                    kind = "FAIL_floor_gt_1e-3"
        rec["floor"] = self.floor
        rec["clause"] = kind
        self.log.append(rec)
        return kind is not None, kind


class Kept:
    def __init__(self):
        self.U, self.C = [], []
        self.cap_hit = False

    @property
    def n(self):
        return len(self.C)


class GCRO:
    """GCRO(m) with kept-space deflation and recycling of every cycle: e10_reuse.GCRO (Parks, de Sturler, Mackey,
    Johnson, Maiti 2006, no truncation), statement for statement except (1) the inner product is the problem's weighted
    dot (= the old scaled-space Euclidean dot), (2) no item-2 tracking (H1, H2), (3) vector ops charged through the
    scheme.  A(z) -> A z, M(v) -> M^-1 v (right preconditioner, flexible: Z stored)."""

    def __init__(self, sch, A, M, restart, tol, maxnew, cap_pairs):
        self.s, self.A, self.M = sch, A, M
        self.m, self.tol, self.maxnew, self.cap_pairs = int(restart), float(tol), int(maxnew), int(cap_pairs)

    def _lc(self, cs, vs, acc=None):
        n = None
        for c, v in zip(cs, vs):
            c = float(c)
            if c != 0.0:
                n = R3._size(v)
                if acc is None:
                    acc = c * v
                    self.s._V("scale", n)
                else:
                    acc = acc + c * v
                    self.s._V("axpy", n)
        return acc

    def solve(self, b, kept, x0=None):
        """x0 (optional): an initial guess; r = b - A x0 costs ONE operator application (counted as a Krylov vector,
        rec['guess_A'] = 1); the tolerance stays relative to |b| (a good guess saves vectors, never loosens the solve).
        x0 None: the pilot's statements, bit for bit."""
        p = self.s.p
        m, tol = self.m, self.tol
        bn = p.norm(b)
        rec = {"bnorm": bn, "new": 0, "cycles": 0, "orth": 0, "kept_at_start": kept.n, "status": None}
        delta = None
        r = b
        if x0 is not None:
            r = b - self.A(x0)
            self.s._V("axpy", R3._size(b))
            delta = x0
            rec["guess_A"] = 1
            rec["r0_rel"] = p.norm(r) / bn if bn > 0 else None
        if kept.n:
            cb = [p.dot(c, r) for c in kept.C]
            delta = self._lc(cb, kept.U, acc=delta)
            r = self._lc([-x for x in cb], kept.C, acc=r)
            rec["orth"] += kept.n
        rn = p.norm(r)
        rec["proj_ratio"] = rn / bn if bn > 0 else None
        if not math.isfinite(rn):
            rec["status"] = "nonfinite"
        elif rn <= tol * bn:
            rec["status"] = "ok"
        while rec["status"] is None:
            if rec["new"] >= self.maxnew:
                rec["status"] = "inner_cap"
                break
            rec["cycles"] += 1
            beta = rn
            V = [(1.0 / beta) * r]
            Z = []
            nk = kept.n
            Hb = np.zeros((m + 1, m))
            Bm = np.zeros((nk, m))
            k = 0
            bad = False
            for j in range(m):
                if rec["new"] >= self.maxnew:
                    break
                z = self.M(V[j])
                Z.append(z)
                w = self.A(z)
                rec["new"] += 1
                for i in range(nk):
                    sv = p.dot(kept.C[i], w)
                    w = w - sv * kept.C[i]
                    Bm[i, j] = sv
                hj = []
                for i in range(j + 1):
                    sv = p.dot(V[i], w)
                    w = w - sv * V[i]
                    hj.append(sv)
                self.s._V("axpy", R3._size(w), nk + j + 1)
                hn = p.norm(w)
                rec["orth"] += nk + j + 1
                Hb[:j + 1, j] = hj
                Hb[j + 1, j] = hn
                k = j + 1
                if not (math.isfinite(hn) and np.all(np.isfinite(Hb[:k + 1, :k]))):
                    bad = True
                    break
                V.append((1.0 / hn) * w if hn > 0 else 0.0 * w)
                e1 = np.zeros(k + 1)
                e1[0] = beta
                y, *_ = np.linalg.lstsq(Hb[:k + 1, :k], e1, rcond=None)
                est = float(np.linalg.norm(e1 - Hb[:k + 1, :k] @ y))
                if hn == 0.0 or est <= tol * bn:
                    break
            if bad or k == 0:
                rec["status"] = "nonfinite" if bad else "inner_cap"
                break
            e1 = np.zeros(k + 1)
            e1[0] = beta
            y, *_ = np.linalg.lstsq(Hb[:k + 1, :k], e1, rcond=None)
            By = Bm[:, :k] @ y if nk else np.zeros(0)
            delta = self._lc(y, Z, acc=delta)
            delta = self._lc(-By, kept.U, acc=delta)
            Hy = Hb[:k + 1, :k] @ y
            r = self._lc(-Hy, V[:k + 1], acc=r)                  # explicit: r - V_{k+1} H_bar y
            rn = p.norm(r)
            self._append(kept, V[:k + 1], Z, Hb[:k + 1, :k], Bm[:, :k], rec)
            del V, Z
            if not math.isfinite(rn):
                rec["status"] = "nonfinite"
            elif rn <= tol * bn:
                rec["status"] = "ok"
        rec["final_rel"] = rn / bn if bn > 0 else None
        if delta is None:
            delta = 0.0 * b
        return delta, rec

    def _append(self, kept, V, Z, Hb, Bm, rec):
        p = self.s.p
        k = Hb.shape[1]
        if kept.n + k > self.cap_pairs:
            kept.cap_hit = True
            return
        Q, R = np.linalg.qr(Hb)
        if not np.all(np.isfinite(R)) or np.min(np.abs(np.diag(R))) <= 1e-14 * np.max(np.abs(np.diag(R))):
            rec["append_skipped_singular"] = True
            return
        Ri = np.linalg.inv(R)
        nk = kept.n
        Zt = [self._lc(-Bm[:, j], kept.U, acc=Z[j]) if nk else Z[j] for j in range(k)]
        newC = [self._lc(Q[:, l_], V) for l_ in range(k)]
        newU = [self._lc(Ri[:, l_], Zt) for l_ in range(k)]
        del Zt
        for l_ in range(k):                                     # re-orthogonalise (same transform on U)
            for i in range(nk):
                sv = -p.dot(kept.C[i], newC[l_])
                newC[l_] = newC[l_] + sv * kept.C[i]
                newU[l_] = newU[l_] + sv * kept.U[i]
            for i in range(l_):
                if newC[i] is None:
                    continue
                sv = -p.dot(newC[i], newC[l_])
                newC[l_] = newC[l_] + sv * newC[i]
                newU[l_] = newU[l_] + sv * newU[i]
            self.s._V("axpy", R3._size(newC[l_]), 2 * (nk + l_))
            nn = p.norm(newC[l_])
            if not (math.isfinite(nn) and nn > 1e-10):
                newC[l_] = newU[l_] = None
                continue
            newC[l_] = (1.0 / nn) * newC[l_]
            newU[l_] = (1.0 / nn) * newU[l_]
            rec["orth"] += nk + l_
        for l_ in range(k):
            if newC[l_] is not None:
                kept.C.append(newC[l_])
                kept.U.append(newU[l_])


class RHEM3NK(R3.RHEM3):
    """rhem3.RHEM3 + the inner option 'nk'.  Extra keyword nk_recorder: an object with the methods
    step_begin(info), nk_iterate(k, u, delta, G_norm, dup), nk_tight(ustar, res, hist), shadow(k, u, dup, rate),
    step_end(info) (all optional)."""

    def __init__(self, prob, nk_recorder=None, guess_net=None, **opts):
        nk = {k: opts.pop(k) for k in list(opts) if k in NK_OPTIONS}
        self.nk = dict(NK_OPTIONS, **nk)
        assert self.nk["inner"] in ("picard", "nk"), self.nk["inner"]
        assert self.nk["nk_L"] in ("iterate", "pred"), self.nk["nk_L"]
        assert self.nk["nk_pc"] in ("cycles", "exact", "none"), self.nk["nk_pc"]
        assert self.nk["nk_guess"] in ("off", "dup", "net"), self.nk["nk_guess"]
        R3.RHEM3.__init__(self, prob, **opts)
        self.guess_net = guess_net
        if self.nk["nk_guess"] == "net":
            assert guess_net is not None and self.fields is not None, "nk_guess='net' needs guess_net and fields"
        self.nk_recorder = nk_recorder
        self._un_cur = None
        self._Lun = None
        self.nk_steps = []                                   # per accepted-or-failed NK loop: the summary

    # --------------------------------------------------------------------------------------- picard: untouched
    def step(self, S, dt, tight=False):
        if self.nk["inner"] != "nk":
            return R3.RHEM3.step(self, S, dt, tight)
        self._un_cur, self._Lun = S["u"], None
        try:
            return R3.RHEM3.step(self, S, dt, tight)
        finally:
            self._un_cur, self._Lun = None, None

    def setL(self, u):
        R3.RHEM3.setL(self, u)
        if self.nk["inner"] == "nk" and self._un_cur is not None and u is self._un_cur:
            self._Lun = self.L                               # the step's L at u_n (setup0): reused as the chord's L

    def _passes(self, uP, fb_on_switch, st, Sd, setup, use, G, un, h, tn, tn1, theta, what="passes"):
        if self.nk["inner"] != "nk" or what != "passes":
            return R3.RHEM3._passes(self, uP, fb_on_switch, st, Sd, setup, use, G, un, h, tn, tn1, theta, what)
        return self._nk_loop(uP, st, Sd, setup, use, G, un, h, tn, tn1, theta)

    # --------------------------------------------------------------------------------------- the NK loop
    def _act(self, Lobj):
        """make Lobj the active L, including the E31 ops.un it reads at CALL time (EnergyRow('exact').coupling reads
        ops.L = J_G at ops.un; an L object formed earlier is only consistent when ops.un is its own point again)"""
        self.L = Lobj
        ops = getattr(self.prob_raw, "ops", None)
        up = getattr(Lobj, "uP", None)
        if ops is not None and up is not None:
            ops.un = up

    def _nk_loop(self, uP, st, Sd, setup, use, G, un, h, tn, tn1, theta):
        p, xp, o, nk = self.p, self.p.xp, self.o, self.nk
        led = self.led
        n = R3._size(uP)
        E, EW1, EWd = R3.HEM3["E"], R3.HEM3["EW1"], R3.HEM3["EWd"]
        st["stop"].clear()
        st["pass_buf"] = []
        st["hist"] = hist = []
        st["Lref_at"] = []
        st["refreshed"] = 0
        e_prev = st["e_prev"]
        assert e_prev is not None and e_prev > 0.0, ("NK needs the lagged estimate", e_prev)
        self._att = {"loop": "nk", "corr": hist, "fail_corr": None}
        rec = self.nk_recorder
        t_loop = time.perf_counter()

        # ---- chord: J at u_n; L = the step's L at the predictor ('pred') or at u_n ('iterate')
        if nk["nk_L"] == "pred":
            self._Lun = Sd[0]["L"]
        elif self._Lun is None:
            with led.component("nk_chord", sticky=True):
                d_now = Sd[0]
                self.setL(un)
                self._Lun = self.L
                self._act(d_now["L"])
        Ln = self._Lun

        def Ghat(u, d):
            with led.component("nk_resid", sticky=True):
                self._act(d["L"])
                self.Lpoint = d["Lpt"]
                self.cnt.d["n_resid"] += 1
                fu = self.f(u, tn1)
                Jfu = self.jvp(u, fu, tn1) + self.ft(u, tn1)
                self._V("axpy", n, 2)
                R = self._hornerX(h, self._comb([(E, u, 1.0), (EW1, fu, -h), ([0.0] + list(EW1), u, 1.0),
                                                 (EWd, Jfu, -h * h), ([0.0] + list(EWd), fu, h)])) - d["r"]
                return R

        Jpt = {"u": un, "t": tn}

        def Aop(v):
            with led.component("nk_krylov", sticky=True):
                self._act(Ln)
                ua, ta = Jpt["u"], Jpt["t"]
                Jv = self.jvp(ua, v, ta)
                h1 = Jv - self.Lap(v)
                JJv = self.jvp(ua, Jv, ta)
                h2 = JJv - self.Lap(Jv)
                if nk["nk_hess"]:
                    h2 = h2 + self.hvp(ua, v, Jpt["f"], ta)
                self._V("axpy", n, 3)
                return self._hornerX(h, self._comb([(E, v, 1.0), (EW1, h1, -h), (EWd, h2, -h * h)]))

        def Mop(v):
            if nk["nk_pc"] == "none":
                return v
            with led.component("nk_pc", sticky=True):
                self._act(Ln)
                keep = self.tcyc
                self.tcyc = int(nk["nk_pc_cycles"]) if nk["nk_pc"] == "cycles" else None
                try:
                    out = self.einv(v, h, tan=(nk["nk_pc"] == "cycles"))
                finally:
                    self.tcyc = keep
                self.cnt.d["n_actions"] -= 1                 # a preconditioner apply is NOT an E^-1 action
                self.nk_cnt["pc_applies"] += 1
                return out

        if nk["nk_hess"]:
            Jpt["f"] = self.f(un, tn)
        vec_bytes = n * 8
        cap_pairs = max(10, min(200, int(nk["nk_cap_bytes"] // (2 * vec_bytes))))
        kept = Kept()

        def mk_solver(tol):
            return GCRO(self, lambda z: self._count_vec(Aop, z), Mop, nk["nk_restart"], tol, nk["nk_inner_cap"],
                        cap_pairs)

        solver = mk_solver(nk["nk_tau_in"])
        self.nk_cnt = {"vectors": 0, "pc_applies": 0}

        d = Sd[0]
        u = uP
        Gk = Ghat(u, d)
        g0 = p.norm(Gk)
        if rec is not None:
            rec_start = {"t": float(tn), "h": float(h), "uP": uP, "un": un, "G0": float(g0)}
        stop = NKStop(g0, float(e_prev), nk["nk_guard_c"])
        status, clause = "not_converged", "cap_hit"
        iters = []                                           # recording: (u_k, delta_k, |Ghat_k|, d_k)
        if not math.isfinite(g0):
            raise self._fail3("NK: non-finite residual at the predictor", {"k": 0, "mode": "nk"})
        nd_prev = None
        dup_prev = None
        for it in range(int(nk["nk_outer_cap"])):
            self.cnt.d["n_corr"] += 1
            self.cnt.d["n_corr_newton"] += 1
            if nk["nk_J"] == "iterate" and it > 0:           # ablation: J at the iterate, kept space invalid -> cleared
                Jpt.update(u=u, t=tn1)
                if nk["nk_hess"]:
                    Jpt["f"] = self.f(u, tn1)
                kept = Kept()
            x0 = None
            if nk["nk_guess"] != "off":
                x0, dup_prev = self._nk_guess(u, Gk, d, un, h, dup_prev)
            with led.component("nk_gcro"):                  # not sticky: A v / M^-1 v inside keep their own roles
                delta, srec = solver.solve(-1.0 * Gk, kept, x0=x0)
            u1 = u + delta
            self._V("axpy", n)
            self._last_iter = u1
            dn = p.norm(delta)
            if rec is not None:
                iters.append((u, delta, Gk, d))
            if not bool(xp.all(xp.isfinite(u1))):
                hist.append({"k": it, "mode": "nk", "du": dn, "rate": None, "gmres_its": srec["new"],
                             "inner": srec["status"], "clause": "nonfinite"})
                raise self._fail3("NK: non-finite iterate at pass %d" % it, {"k": it, "mode": "nk"})
            if nk["nk_L"] == "iterate":
                with led.component("nk_setup", sticky=True):
                    d = setup(u1)
            G1 = Ghat(u1, d)
            g1 = p.norm(G1)
            done, clause_k = stop.update(g1, dn)
            rate = dn / nd_prev if (nd_prev and nd_prev > 0) else None
            sl = stop.log[-1]
            hist.append({"k": it, "mode": "nk", "rho": None, "du": dn, "rate": rate, "gmres_its": srec["new"],
                         "switch": False, "bound": sl.get("s_hat"), "thr": 0.1 * float(e_prev), "G": g1,
                         "G_over_G0": sl.get("G_over_G0"), "clause": clause_k, "inner": srec["status"],
                         "inner_rel": srec.get("final_rel"), "cycles": srec["cycles"],
                         "kept_at_start": srec["kept_at_start"], "proj_ratio": srec.get("proj_ratio"),
                         "r0": srec.get("r0_rel"),
                         "contraction": g1 / p.norm(Gk) if p.norm(Gk) > 0 else None})
            if it == 0:
                st["stop"]["rate0"] = 1.0
                st["stop"]["nd1"] = float(dn)
            if it == 1 and rate is not None:
                st["crate_p"] = max(0.3 * st["crate_p"], rate)
            nd_prev = dn
            u, Gk = u1, G1
            if done:
                status = "ok" if clause_k in NKStop.ACCEPT else "fail"
                clause = clause_k
                break
        npass = len(hist)
        summ = {"t": float(tn1), "npass": npass, "clause": clause, "status": status, "G0": float(g0),
                "vectors_per_pass": [c["gmres_its"] for c in hist], "vectors": sum(c["gmres_its"] for c in hist),
                "pc_applies": self.nk_cnt["pc_applies"], "kept_final": kept.n, "kept_cap_hit": kept.cap_hit,
                "inner_status": [c["inner"] for c in hist], "G_over_G0": [c["G_over_G0"] for c in hist],
                "contraction": [c["contraction"] for c in hist], "d": [c["du"] for c in hist],
                "r0": [c.get("r0") for c in hist], "proj_ratio": [c.get("proj_ratio") for c in hist],
                "e_prev": float(e_prev), "guard_refusals": stop.refusals, "stall_deferred": stop.deferred,
                "floor": stop.floor, "wall_s": time.perf_counter() - t_loop}
        self.nk_steps.append(summ)
        st["npass_step"] = npass
        if status != "ok":
            raise self._fail3("NK %s at pass %d (%s)" % ("failed" if status == "fail" else "did not converge in %d passes"
                                                        % npass, npass, clause),
                              {"k": npass, "mode": "nk", "clause": clause})
        st["stop"].update(kind="nk_" + clause, npass=npass, e_prev_used=float(e_prev),
                          rate_stop=float(hist[-1]["rate"] or float("nan")), stop_fac=float("nan"))
        if rec is not None:
            self._record(rec, rec_start, iters, u, d, Gk, kept, Sd, setup, G, h, tn1, mk_solver, Ghat)
        self._act(d["L"])                                    # the accepted state's L for the estimate (as Picard)
        Sd[0] = d
        return u

    def _nk_guess(self, u, Gk, d, un, h, dup_prev):
        """the GMRES initial guess of one NK solve (option nk_guess), charged to the sticky component 'nk_guess':
        dup = -E^-1(X) Ghat(u) with the step's L (one converged action; the same vector the pilot recorded as
        picard_increment_at_nk_iterate); 'net': + s * N2(pass_channels(dup, dup_prev, u, u_n, kappa(u), speed(u), h, dx,
        rate = 1)), s = max|dup| per field (q = 1).  Returns (x0, dup)."""
        p, xp, nk = self.p, self.p.xp, self.nk
        n = R3._size(u)
        with self.led.component("nk_guess", sticky=True):
            self._act(d["L"])
            dup = -1.0 * self.einv(Gk, h)
            self._V("scale", n)
            if nk["nk_guess"] == "dup":
                return dup, dup
            pass_channels = R3._features3d().pass_channels   # local name = the builder's: ledger key feat[pass_channels]
            net = self.guess_net
            kap, spd = self.kappa(u), self.speed(u)
            x, c, sc = self._feat(lambda: pass_channels(dup, dup_prev, u, un, kap, spd, h, self.fields.dx,
                                                           consts=net.meta.get("consts"), rate=1.0, xp=xp),
                                    key="feat[pass_channels]")
            y = self._nn(net, x, c)
            x0 = dup + R3._bcast(xp, sc, y) * y
            self.cnt.d["n_MAC"] += int(net.meta["macs_per_point"]) * R3._cells(x)
            self._V("scale", n)
            self._V("axpy", n)
        return x0, dup

    def _count_vec(self, Aop, z):
        self.nk_cnt["vectors"] += 1
        self.cnt.d["n_krylov"] += 1
        return Aop(z)

    # --------------------------------------------------------------------------------------- recording (data only)
    def _record(self, rec, start, iters, u_acc, d_acc, G_acc, kept, Sd, setup, G, h, tn1, mk_solver, Ghat):
        """the pilot's step-1 data; everything charged to the sticky component 'record' and restored after (the march
        continues from u_acc with d_acc, bit-for-bit as without recording)"""
        p, xp, nk, led = self.p, self.p.xp, self.nk, self.led
        snap_cnt = self.cnt.snap()
        with led.component("record", sticky=True):
            getattr(rec, "step_begin", lambda i: None)(dict(start, t_next=float(tn1)))
            # (1) every production NK iterate, its correction, and the Picard increment at the SAME state (same L)
            for k, (uk, dk, Gk, dd) in enumerate(iters):
                self._act(dd["L"])
                dup = -1.0 * self.einv(Gk, h)               # = Phi(u_k) - u_k = -E^-1(X_k) Ghat(u_k), same L
                getattr(rec, "nk_iterate", lambda *a: None)(k, uk, dk, float(p.norm(Gk)), dup)
            # the accepted production state and its Picard increment
            self._act(d_acc["L"])
            dup_acc = -1.0 * self.einv(G_acc, h)
            getattr(rec, "nk_accepted", lambda *a: None)(u_acc, float(p.norm(G_acc)), dup_acc)
            # (2) tight NK continuation from the accepted state -> u* (same chord, same kept space, tighter inner tol)
            solver = mk_solver(nk["nk_tight_tau_in"])
            u, d, Gc = u_acc, d_acc, G_acc
            th = []
            nu = 1.0 + p.norm(u)
            res = float("nan")
            for it in range(int(nk["nk_tight_cap"])):
                delta, srec = solver.solve(-1.0 * Gc, kept)
                u = u + delta
                dn = p.norm(delta)
                if nk["nk_L"] == "iterate":
                    d = setup(u)
                Gc = Ghat(u, d)
                th.append({"pass": it + 1, "d_rel": dn / nu, "G": float(p.norm(Gc)), "vectors": srec["new"],
                           "inner": srec["status"]})
                res = dn / nu
                if not bool(xp.all(xp.isfinite(u))):
                    break
                if res <= nk["nk_tight"]:
                    break
                if len(th) >= 3 and th[-1]["d_rel"] > 0.5 * th[-2]["d_rel"] and th[-2]["d_rel"] > 0.5 * th[-3]["d_rel"]:
                    break                                    # stalled (round-off floor): u* at that floor
            getattr(rec, "nk_tight", lambda *a: None)(u, res, th)
            # (3) shadow Picard loop from the same predictor ((g') inputs): the production 1-D-rule passes
            u = start["uP"]
            ds = setup(u) if nk["nk_L"] == "iterate" else d_acc          # the SAME L policy as the NK loop
            nd0 = None
            for k in range(int(nk["nk_shadow_passes"])):
                Sd[0] = ds                                   # G(u) reads Sd[0] (restored by the caller)
                self._act(ds["L"])
                self.Lpoint = ds["Lpt"]
                g = G(u)
                dup = -1.0 * g
                nd = p.norm(dup)
                nd0 = nd if nd0 is None else nd0
                getattr(rec, "shadow", lambda *a: None)(k, u, dup, nd)
                if not math.isfinite(nd) or nd > 1e3 * nd0 or nd <= 1e-12 * (1.0 + p.norm(u)):
                    break
                u = u + dup
                if not bool(xp.all(xp.isfinite(u))) or not p.admissible(u):
                    break
                if nk["nk_L"] == "iterate":
                    ds = setup(u)
            getattr(rec, "step_end", lambda i: None)({"t": float(tn1)})
        # recording never enters the scheme's counters (only the ledger component 'record')
        diff = self.cnt.diff(snap_cnt)
        for k_, v_ in diff.items():
            if isinstance(v_, (int, float)) and k_ in self.cnt.d:
                self.cnt.d[k_] -= v_
        self.rec_cnt = getattr(self, "rec_cnt", {})
        for k_, v_ in diff.items():
            if isinstance(v_, (int, float)):
                self.rec_cnt[k_] = self.rec_cnt.get(k_, 0) + v_


def build(prob, **kw):
    return RHEM3NK(prob, **kw)
