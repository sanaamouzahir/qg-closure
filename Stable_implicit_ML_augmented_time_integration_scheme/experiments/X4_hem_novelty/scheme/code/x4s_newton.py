"""X4 Newton-corrector switches (2026-10-15 evening, after Sanaa's 1-D finding ~19:40 and design update ~19:50).
Imported by the versioned runner e31_run_x4n.py ONLY when one of TOKENS is in the entry id; every switch OFF by default.

Step (unchanged):  G(u) = F - [E u - h EW_{n+1} N(u) - h^2 EW_d Ndot(u)],  N = f - L u,  Ndot = (J - L) f,  L = the exact
heat Jacobian at u_n (fixed inside the step, part of the scheme).  The exact tangent of the left side is
    A_ex(u) v = E v - h EW_{n+1} (J(u) - L) v - h^2 EW_d [ (J(u) - L) J(u) v + f''(u)[f(u), v] ]
because d/du [(J - L) f] v = f''[v, f] + J J v - L J v.  Production (e10_reuse.py StepR.Aparts) uses the chord operator
frozen at u_n WITHOUT f''[f, .] (item 3 on, H family: also without the whole h^2 EW_d term).

Tokens (one change each; the two macros are declared combinations):
  +xhess    Newton tangent: A_ex at the CURRENT iterate (re-linearised every pass, kept Krylov space cleared at every
            solve because the operator changed), J v and f''[f, v] + J J v from ONE nested forward-mode tangent of
            g(u) = (f(u), J(u) f(u)).  Needs the exact base (+e36: exact slope, items 3 and 5 off).
  +xnohess  the same at the current iterate but WITHOUT f''[f, v] (two plain tangents J v, J J v) -- the ablation
            "minus Hessian".
  +e1r      (a) preconditioned-residual clause: at any pass k >= 1 the step is accepted when
            s_k = |M^-1 G(u_k)| <= 0.1 e_est(u_k) (M = the step's heat-block preconditioner, one application; and the
            ruled guard |G_k| <= c |G0| holds).  s_k predicts the NEXT Newton update (A^-1 ~ M^-1 on the stiff heat
            modes, ~ identity on the rest).  The raw |G_k| is NOT usable: it carries the factor E(x) on stiff modes
            and overstates the solution error by up to 2.5e5 (x4_newton_1d.py caveat table, pe_pfloor x ~ 1e3, where
            the true next update is <= 7e-3 e_est).  E1's own clause needs two update norms (s_hat = inf before pass
            2, e15_gpu.py E1Rule.shat), so without (a) no step can stop after one correction.
            (b) inexact-Newton forcing tied to the same target: the GCRO tolerance of the next solve is
            eta = clip(min(0.05 e_est / s_k, 0.3 c), 1e-10, tau_in).  (a) and (b) are BUNDLED (declared): a 3e-2
            relative linear solve cannot deliver (a).  The M^-1 applications are counted apart (rec x4n pres_cost;
            the production heat counters are restored, as the embedded estimator does).
  +onecorr  macro = +hpred +xhess +embest +e1r, and EXACTLY ONE correction: after pass 1 the step is accepted by the
            rule's clauses or REJECTED (clause FAIL_onecorr, a FAIL kind: the step fails as a cap hit does).
  +adaptcorr macro = +hpred +xhess +embest +e1r (correct until accepted; Sanaa's main line).
Records per step: rec["x4n"] (passes, Krylov vectors per pass, nested / plain tangents, slope tangents, f, heat
preconditioner applications and factor solves, eta per pass, |G_k|, e_est per pass, the e1r / guard decisions, the
counterfactual 'one correction would have been accepted' at pass 1, and the f-law of this tangent).
"""
import hashlib
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NUMLF = os.path.join(HERE, "..", "sets", "numerics_lf")
EWOM_DEG3 = os.path.join(NUMLF, "rHEM2_Edeg3_numerators_v2.json")   # EW_om = [7/48] for E_deg3 (numerics v2)
TOKENS = ("xhess", "xnohess", "e1r", "onecorr", "adaptcorr")
MACRO = ("hpred", "xhess", "embest", "e1r")
FAC = 0.1                      # e1r residual clause factor (= E1's 0.1)
ETA_E = 0.05                   # forcing: linear residual target 0.05 e_est (half the clause, leaves room for the
ETA_C = 0.3                    # quadratic remainder); and <= 0.3 c so the ruled guard |G_1| <= c |G0| is reachable
ETA_MIN = 1e-10
X4N = {"on": False, "tan": None, "e1r": False, "onecorr": False, "macro": None, "info": None}
FAIL = "FAIL_onecorr"
ACCEPT = "E1r"
_TAN = {}


def sha_self():
    with open(os.path.abspath(__file__), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def expand(opts):
    """Expand the macros (kept in the list so the runner's allowed-set check and the record see them)."""
    opts = list(opts)
    mac = [o for o in ("onecorr", "adaptcorr") if o in opts]
    assert len(mac) <= 1, ("+onecorr and +adaptcorr are alternatives", opts)
    if mac:
        for t in MACRO:
            if t not in opts:
                opts.append(t)
    return opts, (mac[0] if mac else None)


def refuse(opts, kind):
    tan = [o for o in ("xhess", "xnohess") if o in opts]
    assert len(tan) <= 1, ("+xhess and +xnohess are alternatives", opts)
    if tan:
        assert "e36" in opts, "+xhess/+xnohess run on the exact base (+e36: exact slope, items 3 and 5 off)"
        for o in ("weno5z", "jvp", "fw", "fwh", "lin", "mech", "p9pc", "p9pc20", "psbdf2", "x3r"):
            assert o not in opts, ("+xhess/+xnohess: not with +%s (smooth f / one change)" % o, opts)
        assert not any(o.startswith(("fwr", "sweno", "eps", "c5", "c7")) for o in opts), opts
    if "e1r" in opts:
        assert tan, "+e1r runs with a Newton tangent (+xhess or +xnohess): every ablation arm keeps one"
        assert "conv" not in opts, "+e1r is a stop clause: not with +conv (the converged-solve stop)"
        assert not any(o.startswith("e1f") for o in opts), ("+e1r: not with the E1 factor arms", opts)
    if "onecorr" in opts:
        assert tan == ["xhess"] and "e1r" in opts and "hpred" in opts, opts
    assert kind not in ("XDUMP", "XREPLAY") or not any(o in opts for o in TOKENS), kind


def parse(opts, kind, others=()):
    """others = the tokens the runner split off before this point (WINS arms such as +e1f1), refused against here."""
    opts, mac = expand(opts)
    refuse(list(opts) + list(others), kind)
    tan = "hess" if "xhess" in opts else ("nohess" if "xnohess" in opts else None)
    X4N.update(on=bool(tan or "e1r" in opts), tan=tan, e1r="e1r" in opts, onecorr=mac == "onecorr", macro=mac)
    return opts


def unlock_deg3_estimator(X4S, opts):
    """+edeg3 with +embest/+embnd: the numerics lane's EW_om for E_deg3 (v2 file, EW_om = [7/48], built on the exact E
    [1, -11/16, 5/24, -1/32]).  x4s_switch.refuse() refuses the pair because no file was wired when it was written;
    this process (e31_run_x4n.py only) adds the source and drops that one assertion.  x4s_switch.py is NOT edited
    (its live copy on ORCD is read by the e31_run_x3.py chains)."""
    if not ("edeg3" in opts and ("embest" in opts or "embnd" in opts)):
        return None
    assert os.path.exists(EWOM_DEG3), EWOM_DEG3
    X4S.EWOM_SOURCES = dict(X4S.EWOM_SOURCES, pe_deg3=[EWOM_DEG3])
    orig = X4S.refuse

    def refuse2(opts_, kind, starter, setname):
        assert not ("embest" in opts_ and "embnd" in opts_), opts_
        return orig([o for o in opts_ if o not in ("embest", "embnd")], kind, starter, setname)
    X4S.refuse = refuse2
    return {"pe_deg3": os.path.relpath(EWOM_DEG3, os.path.join(HERE, "..", "..", "..")).replace("\\", "/"),
            "sha256": hashlib.sha256(open(EWOM_DEG3, "rb").read()).hexdigest()}


# ------------------------------------------------------------------------------------------------ tangents
def tangent_fns(cx, jax):
    """jC(u, v) = J(u) v (the runner's ops._jC); hJ(u, v) = (J v, f''[v, f] + J J v) by ONE nested jvp of
    g(u) = (f(u), J(u) f(u)) (f = ops.RC.f, the lane residual the step's f evaluates)."""
    if "hJ" in _TAN and _TAN["cx"] is cx:
        return _TAN["jC"], _TAN["hJ"]
    fC = cx.ops.RC.f

    def g(u):
        fu = fC(u)
        return fu, jax.jvp(fC, (u,), (fu,))[1]
    hJ = jax.jit(lambda u, v: jax.jvp(g, (u,), (v,))[1])
    _TAN.update(cx=cx, jC=cx.ops._jC, hJ=hJ)
    return cx.ops._jC, hJ


def newton_cls(base, cx, R, jax, tan, cap, X4S):
    """Outermost step subclass: StepR.Aparts -> A_ex (or A without f'') at the latest counted true-residual iterate;
    GCRO wrapper clears the kept space at every solve and applies the e1r forcing eta (when set by the rule).
    cap = the step classes' capture box (cap['mh'] = this step's heat preconditioner); X4S = x4s_switch (its
    counter snapshot / restore helpers, shared with the embedded estimator)."""
    jC, hJ = tangent_fns(cx, jax)
    FMm = R.FM
    if X4S is None:                                   # no other X4 token imported it (same directory)
        import x4s_switch as X4S

    class X4NStep(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._x4n_lin = None
            self._x4n_c = {"nested": 0, "plain": 0, "cleared": 0, "eta": [], "tau_in": None, "pres": [],
                           "pres_cost": {}}
            self._x4n_eta = None
            self._x4n_G = None

        def geval_cat(self, u, F):
            G_, Gd = super().geval_cat(u, F)
            self._x4n_lin = u                     # every counted true residual (items 2/5 off: pass 0 and every pass)
            self._x4n_G = G_
            return G_, Gd

        def x4n_pres(self):
            """s = |M^-1 G(u_k)| (scheme norm) at the latest counted true residual; production counters restored."""
            mh = cap.get("mh")
            if mh is None or self._x4n_G is None:
                return None
            snap = X4S._mh_snap(mh)
            z = mh.apply(self._x4n_G)
            d = X4S._mh_restore(mh, snap)
            for k, v in d.items():
                self._x4n_c["pres_cost"][k] = self._x4n_c["pres_cost"].get(k, 0) + v
            s_ = float(self.norm(z))
            self._x4n_c["pres"].append(s_)
            return s_

        def Aparts(self, v, refresh=False, diag=False):
            if diag or refresh:
                return base.Aparts(self, v, refresh, diag)
            u = self._x4n_lin
            assert u is not None, "X4N: no linearisation point (no counted true residual before the solve)"
            L, dt = self.L, self.dt
            if tan == "hess":
                Jv, JJHv = hJ(u, v)
                self._x4n_c["nested"] += 1
            else:
                Jv = jC(u, v)
                JJHv = jC(u, Jv)
                self._x4n_c["plain"] += 2
            h1 = Jv - L(v)
            h2 = JJHv - L(Jv)
            return FMm.Lhs8(L, dt, v, h1, h2), h1, h2

        def run(self, mem=None):
            me = self
            base0 = R.GCRO

            class GCRON(base0):
                def solve(self, b, kept):
                    if kept.n:                           # A changed with the linearisation point: old A U are stale
                        for nm in ("U", "C", "H1", "H2"):
                            getattr(kept, nm).clear()
                        me._x4n_c["cleared"] += 1
                    if me._x4n_c["tau_in"] is None:
                        me._x4n_c["tau_in"] = self.tol
                    eta = me._x4n_eta
                    self.tol = min(me._x4n_c["tau_in"], eta) if (eta is not None and math.isfinite(eta)) else \
                        me._x4n_c["tau_in"]
                    me._x4n_c["eta"].append(self.tol)
                    return base0.solve(self, b, kept)
            R.GCRO = GCRON
            try:
                return super().run(mem)
            finally:
                R.GCRO = base0
    X4NStep.__name__ = "X4NStep_%s_%s" % (tan or "chord", base.__name__)
    return X4NStep


# ------------------------------------------------------------------------------------------------ stop rule
def eta_of(e, g, c):
    if e is None or not (math.isfinite(e) and e > 0 and math.isfinite(g) and g > 0):
        return None
    t = ETA_E * e / g
    if c is not None and math.isfinite(c):
        t = min(t, ETA_C * c)
    return max(ETA_MIN, t)


def install_rule(F, X, onecorr):
    """Wrap F.E1Rule (after the guard and stall2g wrappers).  The base rule decides first (E1 / 1e-6 / floor / FAIL
    clauses and stall2g, unchanged); if it does not accept, the e1r clause may accept; with +onecorr a step not
    accepted after pass 1 is rejected (FAIL_onecorr)."""
    base = F.E1Rule
    if getattr(base, "_x4n_e1r", False):
        return base
    if FAIL not in X.FAIL_KINDS:
        X.FAIL_KINDS = tuple(X.FAIL_KINDS) + (FAIL,)
        F.FAIL_KINDS = tuple(F.FAIL_KINDS) + (FAIL,)
    if ACCEPT not in F.CONVERGED:
        F.CONVERGED = tuple(F.CONVERGED) + (ACCEPT,)

    class E1RRule(base):
        _x4n_e1r = True

        def __init__(self, g0, st):
            super().__init__(g0, st)
            e0 = self.log[0].get("e_raw")
            s0 = st.x4n_pres()
            st._x4n_eta = eta_of(e0, s0 if s0 is not None else self.g0, getattr(self, "guard_c", None))
            self.log[0]["x4n_eta_next"] = st._x4n_eta
            self.log[0]["x4n_pres"] = s0

        def update(self, g):
            accept, kind, thr = super().update(g)
            rec = self.log[-1]
            k = rec.get("pass")
            e = rec.get("e_raw")
            gc = getattr(self, "guard_c", None)
            sk = self.st.x4n_pres() if math.isfinite(g) else None
            fin = sk is not None and math.isfinite(sk) and e is not None and math.isfinite(e) and e > 0
            r_ok = bool(fin and sk <= FAC * e)
            g_ok = bool(gc is None or (math.isfinite(g) and g <= gc * self.g0))
            d = {"pass": k, "G": float(g), "pres": sk, "e": e, "pres_over_e": (sk / e) if fin else None,
                 "G_over_e": (float(g) / e) if (fin and e > 0) else None, "pres_ok": r_ok, "guard_ok": g_ok,
                 "base_clause": kind}
            if not accept and r_ok and g_ok:
                accept, kind = True, ACCEPT
            if onecorr and k == 1 and not accept:
                accept, kind = True, FAIL
            d["clause"] = kind
            if k == 1:
                d["one_correction_would_accept"] = bool(r_ok and g_ok) or kind in ("E1", "S0_rel1e-6")
                d["one_correction_would_accept_without_guard"] = bool(r_ok)
            self.st._x4n_eta = eta_of(e, sk if sk is not None else float(g), gc)
            d["eta_next"] = self.st._x4n_eta
            rec["x4n"] = d
            rec["clause"] = kind
            return accept, kind, thr
    E1RRule.__name__ = "E1RRule"
    F.E1Rule = E1RRule
    return E1RRule


# ------------------------------------------------------------------------------------------------ records
def post(rec, st):
    """Per-step record (additive key rec['x4n']) and the f-law of this tangent (overrides the E36 law, whose chord count
    no longer applies): n_f = n_p + 1 (exact slope: 1 f per true residual), slope tangents = n_p + 1, chord tangents =
    n_K nested (+xhess) or 2 n_K plain (+xnohess)."""
    c = getattr(st, "_x4n_c", None) or {}
    nK = sum(int(x or 0) for x in (rec.get("inner_its_per_pass") or []))
    npas = int(rec.get("passes") or 0)
    lg = [x.get("x4n") for x in (rec.get("e1_log") or []) if x.get("x4n")]
    out = {"tangent": X4N["tan"], "e1r": X4N["e1r"], "onecorr": X4N["onecorr"], "passes": npas,
           "krylov_vectors_per_pass": rec.get("inner_its_per_pass"), "krylov_vectors": nK,
           "nested_tangents": c.get("nested", 0), "plain_chord_tangents": c.get("plain", 0),
           "slope_tangents": int(getattr(st, "_e31_ntan", 0)), "n_f": rec.get("n_f"),
           "n_Minv": rec.get("n_Minv"), "heat_factor_solves": rec.get("cg_solves"),
           "heat_cg_its": rec.get("cg_its_total"), "kept_cleared": c.get("cleared", 0),
           "eta_per_solve": c.get("eta"), "tau_in": c.get("tau_in"), "G_true_per_pass": rec.get("G_norms_true"),
           "pres_per_eval": c.get("pres"), "pres_cost": c.get("pres_cost"),
           "e_raw_per_pass": [x.get("e_raw") for x in (rec.get("e1_log") or [])], "e1r_log": lg,
           "post_correction_G": (rec.get("G_norms_true") or [None, None])[1] if npas >= 1 else None}
    if lg:
        out["one_correction_would_accept"] = lg[0].get("one_correction_would_accept")
        out["one_correction_would_accept_without_guard"] = lg[0].get("one_correction_would_accept_without_guard")
    if X4N["tan"] is not None:
        lw = dict(rec.get("f_law") or {})
        pf, pt = npas + 1, npas + 1
        pc = nK if X4N["tan"] == "hess" else 2 * nK
        got = c.get("nested", 0) if X4N["tan"] == "hess" else c.get("plain", 0)
        rec["f_law"] = dict(lw, mode="X4N %s tangent at the current iterate" % X4N["tan"], pred=pf, pred_tan=pt,
                            pred_chord_tan=pc, n_tan=out["slope_tangents"], n_chord_tan=got,
                            ok=(rec.get("n_f") == pf and out["slope_tangents"] == pt and got == pc))
    rec["x4n"] = out
    return rec


def summary(info):
    return dict(info or {}, x4s_newton_sha256=sha_self(), FAC=FAC, ETA_E=ETA_E, ETA_C=ETA_C, ETA_MIN=ETA_MIN)
