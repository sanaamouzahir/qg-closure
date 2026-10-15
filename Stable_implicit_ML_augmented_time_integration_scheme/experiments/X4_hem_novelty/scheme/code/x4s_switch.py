"""X4 scheme lane: two E31 runner switches, both OFF by default.  e31_run.run_entry imports this module ONLY when an
entry id carries '+hems' or '+embest'; ids without them never import it (static off check: x4s_check_off.py).

+hems  (plan v2 Prop 6, section 5.2 item 1)  the one-step Hermite exponential (HEMS) start:
    E(x) u1 - h EW1(x) N(u1) - h^2 EWd1(x) Ndot(u1) = P(x) u0 + h EW0(x) N0 + h^2 EWd0(x) Ndot0,     x = h L(u0),
    ONE implicit solve from u0 at the full step h = dt, with the production chord operator (W8.WNP1 <- EW1,
    W8.WD <- EWd1: A v = E v - h EW1 (J - L) v - h^2 EWd1 (J - L) J v) and the extra Ndot0 term on the right through the
    history slot (u_{-1}, f_{-1}) := (h f0, h J f0), so that StepR's N_{n-1} = h (J f0 - L f0) = h Ndot0 exactly and
    F8's h EW_{n-1} N_{n-1} = h^2 EWd0 Ndot0.  J f0 is ONE exact tangent (E36 slope).  The solve supplies
    (u1, N1, Ndot1); the two-step march then runs at dt from t0 + dt.  NO ramp and NO ramp fallback: a failed HEMS
    step is a failed start.  The runner path is e31_run.hermite_step (the Stage-1 '+hermite' machinery) with this
    module's weights context (which also swaps P), so the step code itself is the GPU-verified one.
    Numerators: numerics lane numerics/coef/rHEM1_locked_E_numerators_v1.json (pe_pfloor); pe_run from the numerics
    lane if present, else lane P's E31/code/hermite/hermite_pe_run.json AFTER it passes the defining conditions below.

+embest  (plan v2 Prop 5, section 5.2 item 2)  the embedded, stiffness-consistent error estimate.  Data of the step:
    N_{n-1}, N_n, Ndot_n, N_{n+1}, Ndot_{n+1} (all re-formed with the step's L_n).  p3 = the cubic Hermite interpolant
    through N_{n-1}, N_n, N_{n+1}, h Ndot_{n+1} on s = (t - t_n)/h in {-1, 0, 1};  p3'(0) = (5/4) N_{n+1} - N_n
    - (1/4) N_{n-1} - (1/2) h Ndot_{n+1}.  alpha = h Ndot_n - p3'(0)  (the quartic Hermite-Birkhoff correction
    p4 = p3 + alpha w3(s), w3 = (s+1) s (s-1)^2, w3'(0) = 1).  Estimate vector  e = h W_om(X) alpha,  X = h L_n,
    W_om = EW_om / E, applied as ONE Horner pass of EW_om (deg 2: 2 L) and ONE application of the step's own
    heat-block E(X)^{-1} (the partial-fraction factor preconditioner M, 6c temperature form, tau_CG 1e-3 + one exact-L
    Richardson; its counters are restored after the call and the estimator's own cost is recorded apart).  |e| (scheme
    norm) replaces e_est = |(7/1440) dt D4| in the E1 clause (E1Rule reads st.s2_eest(); it is the only clause that reads
    an estimate, so this is also the step-acceptance estimate).
    Ndot_n is free: StepR.run returns q = J f(u_{n+1}) of the last counted true residual AT the returned u
    (E10 e10_reuse.py:531-537, 574; under +e36 it is the exact tangent, e31_run.py:1337-1343).  The march carries it
    as hist['Jfn_emb'] (a key no other code reads); Ndot_n = Jfn_emb - L_n f_n costs one L, the same count as the
    7/1440 form's extra L u_{n-2} (which +embest no longer forms).  On steps whose history has no N_{n-2} (ramp steps,
    the first step at dt, one-step cells, the HEMS step) Ndot_n comes from the history's own Jfn, as the 7/1440 step-1
    form already does.  The 7/1440 value is still computed as a DIAGNOSTIC (diagnostic L, timed apart, read by no
    clause) so every pass logs both.
Pure python at import (no jax, no numpy at import)."""
import hashlib
import json
import math
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
X4 = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.dirname(X4)
NUMC = os.path.join(X4, "numerics", "coef")
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
NUMLF = os.path.join(HERE, "..", "sets", "numerics_lf")   # LF copies of the numerics lane's CRLF files (deployable)


def _same_as_numerics(path):
    """A numerics_lf copy must hold the same JSON as the numerics lane's original when that original is present
    (laptop); on ORCD only the deployed copy exists.  Returns the original's sha256 or None."""
    if os.path.dirname(os.path.abspath(path)) != os.path.abspath(NUMLF):
        return None
    orig = os.path.join(NUMC, os.path.basename(path))
    if not os.path.exists(orig):
        return None
    assert json.load(open(orig)) == json.load(open(path)), ("numerics_lf copy differs from the numerics file", path)
    return _sha(orig)
TOKENS = ("hems", "embest", "embnd", "hpred", "psbdf2", "edeg3", "p9pc", "p9pc20")

HEMS_SOURCES = {
    "pe_deg3": [(os.path.join(NUMC, "rHEMS_pe_deg3_numerators_v1.json"), "numerics", {"Wd1": "Wd1"}),
                (os.path.join(HERE, "..", "sets", "hems_pe_deg3.json"), "numerics",   # = rHEM2_Edeg3 HEM_S, repackaged
                 {"Wd1": "Wd1"})],
    "pe_pfloor": [(os.path.join(NUMLF, "rHEM1_locked_E_numerators_v1.json"), "numerics", {"Wd1": "Wd1"})],
    "pe_run": [(os.path.join(NUMC, "rHEM1_pe_run_numerators_v1.json"), "numerics", {"Wd1": "Wd1"}),
               (os.path.join(HERE, "..", "sets", "hems_pe_run_v1.json"),
                "exact",   # one_step(E_full): exact_hem Fractions of the exact float64 pe_run E (x4s_build_hems_perun.py)
                {"Wd1": "Wd1"})],
}
EWOM_SOURCES = {
    "pe_pfloor": [os.path.join(NUMLF, "rHEM2_estimator_EWomega_v1.json")],
    "pe_run": [os.path.join(NUMC, "rHEM2_estimator_EWomega_pe_run_v1.json")],
}
P3P0 = (-0.25, -1.0, 1.25, -0.5)          # p3'(0) coefficients of N_{n-1}, N_n, N_{n+1}, h Ndot_{n+1}
INFO = {}


def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _formulas():
    import sys
    if "e8_formulas" not in sys.modules:
        e8c = os.path.join(EXP, "E8_implicit_slope_first_march", "code")
        if e8c not in sys.path:
            sys.path.append(e8c)                      # appended: never shadows a runner module
    import e8_formulas
    return e8_formulas


def refuse(opts, kind, starter, setname):
    """Combinations the switches cannot honour (raised at id parsing, before any claim / GPU work)."""
    emb = [o for o in ("embest", "embnd") if o in opts]
    assert len(emb) <= 1, ("+embest (rational form) and +embnd (bound form) are alternatives", opts)
    assert not (emb and kind in ("XDUMP", "XREPLAY")), "+embest/+embnd: XDUMP/XREPLAY do not carry Jfn_emb"
    assert not ("hpred" in opts and "psbdf2" in opts), ("+hpred and +psbdf2 are alternative predictors", opts)
    assert not ("hpred" in opts and kind in ("XDUMP", "XREPLAY")), "+hpred: XDUMP/XREPLAY do not carry Jfn_emb"
    assert not ("hpred" in opts and "rampie" in opts), ("+hpred replaces the ramp predictor too", opts)
    assert not ("p9pc" in opts and "p9pc20" in opts), ("+p9pc and +p9pc20 are alternatives", opts)
    assert not (("p9pc" in opts or "p9pc20" in opts) and "e36" not in opts), "+p9pc needs the exact base (+e36)"
    if "edeg3" in opts:
        assert starter not in ("hermite", "herm2"), "+edeg3 has no lane-P Hermite numerators: use +hems"
        assert not ("embest" in opts or "embnd" in opts), "+edeg3 has no EW_omega numerator yet"
    if "hems" in opts:
        assert starter == "hems", ("+hems is a starter: no second starter in the same cell", opts)
        assert "x3r" not in opts, "+hems has no pe_x3r numerators"
        assert setname in HEMS_SOURCES, setname


# ------------------------------------------------------------------------------------------------ HEMS numerators
def hems_conditions(c, FMl=None):
    """The defining conditions of the HEMS numerators, checked THROUGH THE PRODUCTION FORMULAS (e8_formulas F8 / Lhs8
    with W swapped exactly as the runner's weights context swaps them; history slot (h f0, h J f0)):
      (a) x = 0 values W1 = W0 = 1/2, Wd1 = -1/12, Wd0 = 1/12, P(0) = E(0) = 1 (Obreshkov / Pade(2,2));
      (b) exact on u = t^J, J = 0..3, for x in {0, -0.5, -1, -10, -100, -1000, -1e4} (strict accuracy);
      (c) exact on u = t^4 at x = 0 (order 4 at x = 0).
    Scalar test u' = lam u + N(t), u = t^J, t0 = 0.6, h = 0.37; the step is affine in u1, so the implied error of u1 is
    (Lhs(u_exact) - F) / dLhs/du."""
    FMl = FMl or _formulas()
    W = FMl.W
    out = {"x0": {k: float(c[k][0]) for k in ("P", "W1", "W0", "Wd", "Wd0")}}
    x0 = out["x0"]
    ok_a = (abs(x0["P"] - 1) < 1e-15 and abs(x0["W1"] - 0.5) < 1e-14 and abs(x0["W0"] - 0.5) < 1e-14
            and abs(x0["Wd"] + 1 / 12) < 1e-14 and abs(x0["Wd0"] - 1 / 12) < 1e-14 and float(c["E"][0]) == 1.0)
    keys = ("ECO", "PCO", "WNP1", "WN", "WNM1", "WD")
    old = {k: getattr(W, k) for k in keys}
    worst3, worst4 = 0.0, 0.0
    try:
        W.ECO, W.PCO = tuple(float(v) for v in c["E"]), tuple(float(v) for v in c["P"])
        W.WNP1, W.WD = tuple(float(v) for v in c["W1"]), tuple(float(v) for v in c["Wd"])
        W.WN, W.WNM1 = tuple(float(v) for v in c["W0"]), tuple(float(v) for v in c["Wd0"])
        for x in (0.0, -0.5, -1.0, -10.0, -100.0, -1000.0, -1e4):
            for J in range(5):
                if J == 4 and x != 0.0:
                    continue
                h, t0 = 0.37, 0.6
                lam = x / h
                L = (lambda v, lam=lam: lam * v)
                u = lambda t, J=J: t ** J
                du = lambda t, J=J: J * t ** (J - 1) if J else 0.0
                d2u = lambda t, J=J: J * (J - 1) * t ** (J - 2) if J > 1 else 0.0
                N = lambda t, lam=lam: du(t) - lam * u(t)
                dN = lambda t, lam=lam: d2u(t) - lam * du(t)
                u0 = u(t0)
                f0 = lam * u0 + N(t0)
                Jf0 = lam * f0 + dN(t0)                       # d f / dt along the solution = J f0
                un1, fn1 = h * f0, h * Jf0                     # the history slot of the weights context
                Nn, Nn1 = f0 - L(u0), fn1 - L(un1)
                F_ = FMl.F8(L, h, u0, Nn, Nn1)
                u1 = u(t0 + h)
                lhs = FMl.Lhs8(L, h, u1, N(t0 + h), dN(t0 + h))
                dG = FMl.Lhs8(L, h, u1 + 1.0, N(t0 + h) - lam, dN(t0 + h) - lam * lam) - lhs
                err = abs(lhs - F_) / abs(dG) / max(1.0, abs(u1))
                if J <= 3:
                    worst3 = max(worst3, err)
                else:
                    worst4 = max(worst4, err)
    finally:
        for k, v in old.items():
            setattr(W, k, v)
    out.update(x0_ok=bool(ok_a), cubic_exact_all_x=worst3, quartic_exact_x0=worst4,
               ok=bool(ok_a and worst3 <= 1e-12 and worst4 <= 1e-12))
    return out


def load_hems(setname, sets_dir):
    """HEMS numerators for the installed set, mapped to the runner's Hermite keys (W1, W0, Wd = Wd1, Wd0) plus P, E.
    E must equal the set's E bit for bit (the heat preconditioner's poles come from the set)."""
    srcs = HEMS_SOURCES[setname]
    path = kind = mp = None
    for p, k, m in srcs:
        if os.path.exists(p):
            path, kind, mp = p, k, m
            break
    assert path is not None, ("no HEMS numerators for", setname, [s[0] for s in srcs])
    d = json.load(open(path))
    w = json.load(open(os.path.join(sets_dir, setname + ".json")))
    assert [float(v) for v in d["E"]] == [float(v) for v in w["E"]], ("HEMS numerators built on another E", path)
    c = {"E": [float(v) for v in d["E"]], "P": [float(v) for v in d["P"]], "W1": [float(v) for v in d["W1"]],
         "W0": [float(v) for v in d["W0"]], "Wd": [float(v) for v in d[mp["Wd1"]]], "Wd0": [float(v) for v in d["Wd0"]]}
    assert len(c["P"]) <= 5 and len(c["W0"]) <= 5 and len(c["Wd0"]) <= 5 and len(c["W1"]) <= 6 and len(c["Wd"]) <= 6
    assert all(math.isfinite(v) for k in c for v in c[k])
    chk = hems_conditions(c)
    assert chk["ok"], ("HEMS numerators fail their defining conditions", path, chk)
    info = {"set": setname, "file": os.path.relpath(path, EXP).replace("\\", "/"), "sha256": _sha(path),
            "numerics_original_sha256": _same_as_numerics(path), "hems_source": kind, "conditions": chk,
            "provisional": kind not in ("numerics", "exact") or bool((d.get("provenance") or {}).get("provisional", False)),
            "file_provenance": d.get("provenance"),
            "switch_sha256": _sha(os.path.abspath(__file__))}
    INFO["hems"] = info
    return c, info


def hems_weights_cls(R31):
    """The runner's Hermite weights context (W8.WNP1 / WD / WN / WNM1 swapped, HERM['on'] -> implicit-Euler predictor)
    extended by ONE swap: W8.PCO <- the HEMS P (equal to the set's P to rounding for pe_pfloor; asserted E unchanged)."""
    base = R31.hermite_weights

    class hems_weights(base):
        def __enter__(self):
            W8 = R31.F.R.W8
            assert tuple(W8.ECO) == tuple(float(v) for v in self.c["E"]), "HEMS: E differs from the installed set"
            self.oldP = W8.PCO
            W8.PCO = tuple(float(v) for v in self.c["P"])
            return base.__enter__(self)

        def __exit__(self, *a):
            try:
                return base.__exit__(self, *a)
            finally:
                R31.F.R.W8.PCO = self.oldP
    return hems_weights


# ------------------------------------------------------------------------------------------------ embedded estimator
def w_bound(ew, E, xs=None):
    """sup over x <= 0 of W_om = EW_om/E (scanned on 0 and -logspace(-6, 7)); asserted attained at x = 0."""
    xs = xs or [0.0] + [-(10.0 ** (k / 20.0)) for k in range(-120, 141)]
    pv = lambda c, x: sum(a * x ** i for i, a in enumerate(c))
    vals = [pv(ew, x) / pv(E, x) for x in xs]
    assert all(math.isfinite(v) for v in vals)
    m = max(vals)
    assert m == vals[0], ("W_om is not maximal at x = 0", m, vals[0])
    return m


def load_ewom(setname, sets_dir):
    srcs = [p for p in EWOM_SOURCES.get(setname, []) if os.path.exists(p)]
    assert srcs, ("no EW_omega numerator for", setname)
    path = srcs[0]
    d = json.load(open(path))
    w = json.load(open(os.path.join(sets_dir, setname + ".json")))
    assert [float(v) for v in d["E"]] == [float(v) for v in w["E"]], ("EW_omega built on another E", path)
    ew = [float(v) for v in d["EW_om"]]
    assert 1 <= len(ew) <= 5 and all(math.isfinite(v) for v in ew), ew
    info = {"set": setname, "file": os.path.relpath(path, EXP).replace("\\", "/"), "sha256": _sha(path),
            "numerics_original_sha256": _same_as_numerics(path), "EW_om": ew, "W_om_at_0": ew[0] / float(w["E"][0]), "ratio_to_7_60_at_0": ew[0] / (7.0 / 60.0),
            "W_bound_sup_x_le_0": w_bound(ew, [float(v) for v in w["E"]]),
            "switch_sha256": _sha(os.path.abspath(__file__))}
    INFO["embest"] = info
    return tuple(ew), info


def alpha_vec(dt, N1, Nd1, Nn, Nn1, Ndn):
    """alpha = h Ndot_n - p3'(0) (backend-agnostic: numpy or jax arrays, or floats)."""
    return dt * Ndn - (P3P0[0] * Nn1 + P3P0[1] * Nn + P3P0[2] * N1 + P3P0[3] * dt * Nd1)


MH_KEYS = ("n_real", "n_cplx", "real_its", "cplx_its", "n_Lx")


def _mh_snap(mh):
    return {k: getattr(mh, k) for k in MH_KEYS if hasattr(mh, k)}, len(mh.log)


def _mh_restore(mh, snap):
    c0, n0 = snap
    new = list(mh.log[n0:])
    del mh.log[n0:]
    d = {k: int(getattr(mh, k) - v) for k, v in c0.items()}
    for k, v in c0.items():
        setattr(mh, k, v)
    d["cg_solves"] = sum(len(app) for app in new)
    d["cg_its"] = sum(int(x[0]) for app in new for x in app)
    return d


def emb_cls(base, cap, FM, ewom, mode="rational", wb=None):
    """Step class with the embedded estimator (see the module docstring).  cap = the step classes' capture box:
    cap['mh'] is the CURRENT step's heat preconditioner instance (set by its __init__, E12 make_step_classes).
    mode 'rational' (+embest): e = h |E(X)^-1 EW_om(X) alpha|;  mode 'bound' (+embnd, plan v2 Part II F5):
    e = W_b h |alpha|, W_b = sup_{x<=0} EW_om/E = EW_om(0) (0.11585 for pe_pfloor; the current estimator's 7/60 times
    0.99304 at x = 0): no Horner, no preconditioner application, no N_{n-2}."""
    EW = tuple(float(v) for v in ewom)
    assert mode in ("rational", "bound"), mode
    if mode == "bound":
        assert wb is not None and math.isfinite(wb) and wb > 0, wb

    class EmbStep(base):
        def s2_hist(self):
            h = self.h
            if h.get("un2") is None:                  # ramp / first step at dt / one-step cells: base form (h Jfn)
                return base.s2_hist(self)
            if self._Nh is None:
                assert h.get("Jfn_emb") is not None, "+embest: the march did not carry J f_n (hist['Jfn_emb'])"
                L = self.L
                n0 = L.n
                Nn = h["fn"] - L(h["un"])
                Nn1 = h["fn1"] - L(h["un1"])
                Ndn = h["Jfn_emb"] - L(h["fn"])
                self._Nh = (Nn, Nn1, None, Ndn)
                self.s2_extra_L = L.n - n0
            return self._Nh

        def _emb_old(self, Gd, Nn, Nn1, Ndn):
            """Diagnostic only: the 7/1440 estimate the E1 clause used before (+embest off), on the diagnostic L."""
            h = self.h
            if h.get("un2") is not None:
                if getattr(self, "_emb_Nn2", None) is None:
                    self._emb_Nn2 = h["fn2"] - self.Ld(h["un2"])
                vec, _ = FM.eest2_vec(self.dt, Gd["N"], Gd["Nd"], Nn, Nn1, Nn2=self._emb_Nn2)
            else:
                vec, _ = FM.eest2_vec(self.dt, Gd["N"], Gd["Nd"], Nn, Nn1, Ndn=Ndn)
            return float(self.norm(vec))

        def s2_eest(self):
            Gd = self._lastGd
            if Gd is None or Gd.get("N") is None or Gd.get("Nd") is None:
                return None
            if not hasattr(self, "_emb_log"):
                self._emb_log, self._emb_cost = [], {"n_apply": 0, "n_L_horner": 0}
            Nn, Nn1, _Nn2, Ndn = self.s2_hist()
            dt = self.dt
            al = alpha_vec(dt, Gd["N"], Gd["Nd"], Nn, Nn1, Ndn)
            if mode == "bound":
                e = float(wb * dt * self.norm(al))
                return self._emb_diag(e, Gd, Nn, Nn1, Ndn, al)
            L = self.L
            n0 = L.n
            v = FM.horner(L, [c * al for c in EW], dt)                      # EW_om(X) alpha
            self._emb_cost["n_L_horner"] += L.n - n0
            mh = cap["mh"]
            assert mh is not None, "+embest: no heat preconditioner instance for this step"
            snap = _mh_snap(mh)
            z = mh.apply(v)                                                 # E(X)^{-1} EW_om(X) alpha
            dc = _mh_restore(mh, snap)
            self._emb_cost["n_apply"] += 1
            for k, val in dc.items():
                self._emb_cost[k] = self._emb_cost.get(k, 0) + val
            e = float(self.norm(dt * z))
            return self._emb_diag(e, Gd, Nn, Nn1, Ndn, al)

        def _emb_diag(self, e, Gd, Nn, Nn1, Ndn, al):
            t1 = time.perf_counter()
            try:
                e_old = self._emb_old(Gd, Nn, Nn1, Ndn)
            except Exception as ex:                                          # noqa: BLE001  diagnostic: fail-soft
                e_old = "unavailable: %s" % type(ex).__name__
            self.t_diag += time.perf_counter() - t1
            self._emb_log.append({"e_emb": e, "e_7_1440_diag": e_old, "alpha_norm": float(self.norm(al)),
                                  "ratio_emb_over_old": (e / e_old) if (isinstance(e_old, float) and e_old > 0
                                                                        and math.isfinite(e_old)) else None})
            return e

        @property
        def emb_record(self):
            lg = getattr(self, "_emb_log", [])
            return {"mode": mode, "per_eval": lg, "e_emb": [x["e_emb"] for x in lg],
                    "cost": dict(getattr(self, "_emb_cost", {})),
                    "history": "N_{n-2}-free: Ndot_n from %s" % ("Jfn_emb (carried q)" if self.h.get("un2") is not None
                                                                 else "the history's Jfn")}
    EmbStep.__name__ = "EmbStep_" + base.__name__
    return EmbStep


# ------------------------------------------------------------------------------------------------ P10 predictor
HP = {"on": False, "installed": False, "n": 0}


def hpred_vectors(Nn, Nn1, hNdn):
    """Quadratic Hermite extrapolation of N from N_{n-1}, N_n, h Ndot_n to t_{n+1} (plan v2 Part III, P10):
    N^P = N_{n-1} + 2 h Ndot_n,  h Ndot^P = 2 N_{n-1} - 2 N_n + 3 h Ndot_n  (exact on quadratics in t)."""
    return Nn1 + 2.0 * hNdn, 2.0 * Nn1 - 2.0 * Nn + 3.0 * hNdn


def install_hpred(R31):
    """+hpred: the outermost wrapper of StepR's predictor (R.S8.pred_exactL_pc; installed after the ramp predictor, so
    it replaces the SBDF2 solve on every step that has Ndot_n -- march steps (Jfn_emb carried by the march) and ramp
    steps (the history's Jfn) -- and on the hot bump replaces 'start from u_n').  Inactive (original predictor) on the
    Hermite / HEMS step (HERM['on']: its history slot is h Ndot0, not N_{n-1}).
        u^P = E(X)^{-1} [ F + h EW_{n+1}(X) N^P + h EW_d(X) (h Ndot^P) ],   F = the step's right side (F8),
    E(X)^{-1} by ONE application of a heat-block preconditioner instance built for this predictor (the production
    partial-fraction factors, 6c temperature form, tau_CG of the predictor); no FGMRES.  Its CG iterations are
    reported as the predictor's pc_cg_its_total / pc_cg_solves (so they enter cg_its_total and n_Lk as SBDF2's do)."""
    F, Z = R31.F, R31.Z
    S8m = F.R.S8
    if getattr(S8m.pred_exactL_pc, "_x4_hpred", False):
        HP["on"] = True
        return {"installed": "already"}
    orig = S8m.pred_exactL_pc
    FMm = F.R.FM
    W8 = F.R.W8

    def pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
        st = F.CUR["st"]
        if not HP["on"] or st is None or R31.HERM["on"]:
            return orig(ops, un, un1, Nn, Nn1, dt, tau, tau_cg)
        h = st.h
        Jf = h.get("Jfn_emb") if h.get("un2") is not None else h.get("Jfn")
        assert Jf is not None, "+hpred: no J f_n in the step history"
        t1 = time.perf_counter()
        ops.un = un                                     # the side effect the SBDF2 predictor has (EnergyRow point)
        L = st.L
        hNdn = dt * (Jf - L(h["fn"]))
        NP, hNdP = hpred_vectors(Nn, Nn1, hNdn)
        F_ = FMm.F8(L, dt, un, Nn, Nn1)
        v = F_ + FMm.horner(L, [dt * FMm._c(W8.WNP1, k) * NP + dt * FMm._c(W8.WD, k) * hNdP for k in range(6)], dt)
        mh = F.R.MHeat(ops, un, dt, float(tau_cg))
        uP = mh.apply(v)
        its = [int(x[0]) for app in mh.log for x in app]
        HP["n"] += 1
        info = {"kind_detail": "explicit Hermite predictor (X4 P10): u^P = E^-1 [F + h EW_{n+1} N^P + h^2 EW_d Ndot^P], "
                               "one partial-fraction application, no FGMRES", "n_A": 0, "fgmres_its": 0,
                "pc_cg_its": its, "pc_cg_solves": len(its), "pc_cg_its_total": int(sum(its)),
                "hpred_wall_s": time.perf_counter() - t1,
                "hpred_Ndot_source": "Jfn_emb (carried q)" if h.get("un2") is not None else "history Jfn"}
        if hasattr(st, "_e16_pass"):                    # hot-bump class: the positivity diagnostics pred16 records
            t2 = time.perf_counter()
            st._e16_u = uP
            st._e16_pred = Z.G.pos_info(uP, st.e16_gas)
            st.t_diag += time.perf_counter() - t2
        return uP, info, None
    pred._x4_hpred = True
    S8m.pred_exactL_pc = pred
    HP.update(on=True, installed=True)
    return {"installed": True}
