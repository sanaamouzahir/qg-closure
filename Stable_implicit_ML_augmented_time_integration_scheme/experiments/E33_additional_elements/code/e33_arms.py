"""E33 arms (spec/E33_spec.md): one switch per arm, default OFF, composable (T8).  PURE PYTHON at import (no jax): the
laptop unit tests (test_e33.py) exercise every factory below with the real E31 rule classes or with numpy fakes; the
GPU driver (e33_run.py) feeds the same factories the jax objects of the E31 runner.

Switch registry (arm -> the ONE change; every switch False by default; the entry records the full switch set):
  T1   instrumented base: per f call the positivity-limiter mask summary (faces limited, newly limited and released
       since the previous f call, pressure-limiter count; iterate-to-iterate as well) and, on K, the HLLC wave-speed
       selection changes; per pass GCRO claimed vs true linear residual; Ritz extremes of M^-1 A (Arnoldi, 40
       vectors) at the first pass of the first scheme step.  Diagnostics only: their f / wall are on separate counters
       or subtracted (t_diag); costs of a T1 entry are not reported (spec T1).
  T2a  stall2g off: the floor is registered at the first pass with |G_k| >= 0.9 |G_{k-1}|; divergence guard kept
  T2b  one-pass rule (a): after pass 1 accept if |G_1| <= 1e-2 |G0|
  T2c  one-pass rule (b): after pass 1 accept if d2_hat = d_1 |G_1| / |G0| <= 0.1 e_est
  T2d  one-pass rule (b) with factor 0.05
       (T2b-T2d: pass 2 run in a SHADOW on every 10th firing step -> |delta_2| / e_est; the shadow is a separate step
       object whose f / wall / counters never enter the cell)
  T3a  chord rebuilt every pass (E12 arm b logic: kept space cleared at each rebuild); item 3 off on H; = base on K
  T3b  chord frozen, item 3 off (H only; = base on S and K)
  T4a  predictor as base; if f(u^P) is non-finite, the step restarts from u0 = u_n (logged; the failed attempt's f
       and wall are charged to the step)
  T4b  u0 = u_n on every case and every step (ramp steps included; = base on the hot bump)
  T7   h_ramp = 32 units instead of 8 (conditional on the ramp being the start; = base where both give K = 1)
"""
import math

ARMS = ("T1", "T2a", "T2b", "T2c", "T2d", "T3a", "T3b", "T4a", "T4b", "T7")
SWITCH_DOC = {
    "T1": "instrumented base (limiter mask per f call, HLLC changes on K, per-pass GCRO claimed vs true, Ritz of M^-1 A)",
    "T2a": "stall2g off (floor at the first pass with |G_k| >= 0.9 |G_k-1|; divergence guard kept)",
    "T2b": "one-pass rule (a): accept after pass 1 if |G1| <= 1e-2 |G0|",
    "T2c": "one-pass rule (b): accept after pass 1 if d1 |G1|/|G0| <= 0.1 e_est",
    "T2d": "one-pass rule (b): accept after pass 1 if d1 |G1|/|G0| <= 0.05 e_est",
    "T3a": "chord rebuilt every pass (kept space cleared; item 3 off on H)",
    "T3b": "chord frozen, item 3 off (H only)",
    "T4a": "restart the step from u0 = u_n if f(u^P) is non-finite (logged)",
    "T4b": "u0 = u_n on every step",
    "T7": "h_ramp = 32 units (base 8)",
}
PARAMS = {"T2b_rel": 1e-2, "T2c_fac": 0.1, "T2d_fac": 0.05, "T2_shadow_every": 10, "T7_h_ramp": 32.0,
          "T1_ritz_m": 40, "base_h_ramp": 8.0}
EXCLUSIVE = (frozenset(("T2b", "T2c", "T2d")), frozenset(("T3a", "T3b")), frozenset(("T4a", "T4b")))
RULE_ARMS = ("T2a", "T2b", "T2c", "T2d")
ONEPASS = {"T2b": "T2b_onepass_G", "T2c": "T2c_onepass_dhat", "T2d": "T2d_onepass_dhat"}
SHADOW_CLAUSE = "T2_shadow_pass2"
E33_CONVERGED = tuple(ONEPASS.values()) + (SHADOW_CLAUSE,)
SHADOW = {"on": False}


# ------------------------------------------------------------------------------------------------ switches / combiner
def parse_arms(tok):
    """'base' -> frozenset(); 'T2c+T4a' -> frozenset({'T2c', 'T4a'}).  Validates names, exclusivity, T1 alone."""
    if tok in ("base", "", None):
        return frozenset()
    arms = tok.split("+")
    bad = [a for a in arms if a not in ARMS]
    if bad:
        raise ValueError("E33: unknown arm(s) %s (known: %s)" % (bad, ", ".join(ARMS)))
    if len(set(arms)) != len(arms):
        raise ValueError("E33: arm repeated in %r" % tok)
    s = frozenset(arms)
    for ex in EXCLUSIVE:
        if len(s & ex) > 1:
            raise ValueError("E33: arms %s are alternatives to each other (T8 runs them side by side, never "
                             "together)" % sorted(s & ex))
    if "T1" in s and len(s) > 1:
        raise ValueError("E33: T1 is the instrumented BASE run (spec T1); it is not combined with other arms")
    return s


def arms_token(arms):
    return "+".join(a for a in ARMS if a in arms) or "base"


def switch_record(arms):
    """The full switch set as recorded in every entry (every arm listed, on or off) + the parameters in force."""
    return {"switches": {a: (a in arms) for a in ARMS}, "params": dict(PARAMS),
            "doc": {a: SWITCH_DOC[a] for a in ARMS if a in arms}}


def noop_arms(arms, case, M, fam, starter, ramp_sizes=None, conv=False, kind="OURS"):
    """Arms that are the base on this cell BY CONSTRUCTION (spec T3a 'on K this is the base', T3b 'on S and K T3b
    equals the base', T4b 'the hot bump already does this'), plus T4a on the hot bump (u0 = u_n already, so f(u^0) is
    the accepted state's f) and T7 where the ramp sizes coincide (K = 1 under both).  Returns (noop dict arm -> reason,
    not_applicable reason or None)."""
    out = {}
    if "T3a" in arms and fam == "K":
        out["T3a"] = "K family: chord already rebuilt every pass (spec T3a: on K this is the base)"
    if "T3b" in arms and fam != "H":
        out["T3b"] = "S/K family: item 3 is H-only, chord frozen is the base on S (K rebuilds)"
    if "T4b" in arms and case == "HOT_64":
        out["T4b"] = "hot bump: u0 = u_n is the base (Table 1)"
    if "T4a" in arms and case == "HOT_64":
        out["T4a"] = "hot bump: u0 = u_n is the base; f(u0) = f(u_n) is the accepted state's f"
    if "T7" in arms:
        if kind == "ONE":
            out["T7"] = "one-step cell: no ramp"
        elif ramp_sizes is not None:
            a = ramp_sizes(M, float(M), PARAMS["base_h_ramp"])
            b = ramp_sizes(M, float(M), PARAMS["T7_h_ramp"])
            if a == b:
                out["T7"] = "ramp sizes identical for h_ramp 8 and 32 (K = 1 under both at M = %s)" % M
    na = None
    if conv and arms & set(RULE_ARMS):
        na = "conv mode (ruling 8) replaces the stop rule: a stop-rule arm has nothing to change"
    if "T7" in arms and starter != "ramp":
        na = "T7 is conditional on the ramp being the start (E31 Stage 1)"
    if "T1" in arms and (conv or kind == "ONE"):
        na = "T1 instruments the production ladder cells only"
    return out, na


def ramp_sizes_h(M, dt, h_ramp):
    """E31 spec 4.2 sizes for a given h_ramp (same formula as e31_run.ramp_sizes, with h_ramp explicit)."""
    K = max(1, int(math.ceil(math.log2(max(M / h_ramp, 1.0000001)))))
    hr = dt / 2.0 ** K
    return [hr] + [hr * 2.0 ** k for k in range(K)]


# ------------------------------------------------------------------------------------------------ T2 stop-rule arms
def make_t2a_rule(stall2g_cls, STALL):
    """T2a: the guarded E1 rule (the base of E31's Stall2Rule) with the divergence guard copied VERBATIM from
    e31_run.stall2g_install, and NO deferral: the floor is registered by E1Rule at the first pass with
    |G_k| >= 0.9 |G_{k-1}|.  Counts the passes where stall2g WOULD have deferred (same test, same counter) = the
    arm's 'fired' events (none -> the arm is the base bit for bit)."""
    import math as _m
    assert stall2g_cls.__dict__.get("_c1_stall2g", False), "T2a: install over E31's Stall2Rule"
    guarded = stall2g_cls.__bases__[0]
    assert getattr(guarded, "_e25_guarded", False), "T2a: the base of Stall2Rule must be the guarded rule"

    class NoStall2Rule(guarded):
        _e33_arm = "T2a"

        def __init__(self, g0, st):
            super().__init__(g0, st)
            self._e33_run = 0
            self.e33_would_defer = 0

        def update(self, g):
            if not _m.isfinite(g) or g > 10.0 * self.g0:
                acc, kind, thr = super().update(g)
                if self.log:
                    self.log[-1]["clause_base"] = kind
                    self.log[-1]["clause"] = "FAIL_divergence_guard"
                STALL["guard_fired"] = STALL.get("guard_fired", 0) + 1
                return True, "FAIL_divergence_guard", thr
            prev = self.hist[-1]
            would = False
            if self.floor is None and _m.isfinite(g) and _m.isfinite(prev) and g >= 0.9 * prev:
                self._e33_run += 1
                would = self._e33_run < 2
            else:
                self._e33_run = 0
            out = super().update(g)
            if would:
                self.e33_would_defer += 1
                if self.log:
                    self.log[-1]["e33_t2a_would_defer"] = True
            return out
    NoStall2Rule.__name__ = "NoStall2Rule"
    return NoStall2Rule


def make_onepass_rule(base, arm, params=None, shadow=None):
    """T2b / T2c / T2d over the current rule (E31's Stall2Rule): every clause of the base kept; after pass 1, when the
    base neither accepted nor failed, accept if
        T2b: |G1| <= T2b_rel |G0|                                  (clause 'T2b_onepass_G')
        T2c/T2d: d2_hat = d1 |G1| / |G0| <= fac e_est,   fac 0.1 / 0.05   (clause 'T2c_onepass_dhat' / 'T2d_...')
    e_est = the raw estimate E1 uses at that iterate (the log's e_raw).  No guard |G1| <= c |G0| is imposed (the spec
    lists none for these clauses); whether the E1 guard would have held is recorded at every evaluation.
    SHADOW['on'] (diagnostic re-run of a fired step): pass 1 never accepts; pass 2 accepts ('T2_shadow_pass2')."""
    P = dict(PARAMS, **(params or {}))
    sh = SHADOW if shadow is None else shadow
    clause = ONEPASS[arm]

    class OnePassRule(base):
        _e33_arm = arm

        def __init__(self, g0, st):
            super().__init__(g0, st)
            self.e33_fired = False
            self.e33_stat = None

        def update(self, g):
            k = len(self.st._e1_d)
            acc, kind, thr = super().update(g)
            rec = self.log[-1] if self.log else {}
            if sh["on"]:
                if k >= 2 and not acc:
                    rec["clause_base"] = kind
                    rec["clause"] = SHADOW_CLAUSE
                    return True, SHADOW_CLAUSE, thr
                return acc, kind, thr
            if acc or k != 1:
                return acc, kind, thr
            g0 = self.g0
            stat = {"pass": 1, "G1_over_G0": (g / g0) if g0 > 0 else None,
                    "guard_c": getattr(self, "guard_c", None)}
            stat["e1_guard_would_hold"] = bool(stat["guard_c"] is not None and math.isfinite(g)
                                               and g <= stat["guard_c"] * g0)
            fire = False
            if math.isfinite(g) and g0 > 0:
                if arm == "T2b":
                    stat["rel"] = P["T2b_rel"]
                    fire = g <= P["T2b_rel"] * g0
                else:
                    fac = P["T2c_fac"] if arm == "T2c" else P["T2d_fac"]
                    d1 = self.st._e1_d[-1] if self.st._e1_d else None
                    e = rec.get("e_raw")
                    stat.update(fac=fac, d1=d1, e_est=e)
                    if d1 is not None and math.isfinite(d1) and e is not None and math.isfinite(e):
                        stat["d2_hat"] = d1 * g / g0
                        stat["d2_hat_over_e_est"] = stat["d2_hat"] / e if e > 0 else None
                        fire = stat["d2_hat"] <= fac * e
            stat["fired"] = bool(fire)
            self.e33_stat = stat
            rec["e33_t2"] = stat
            if not fire:
                return acc, kind, thr
            self.e33_fired = True
            rec["clause_base"] = kind
            rec["clause"] = clause
            return True, clause, thr
    OnePassRule.__name__ = "OnePass_%s" % arm
    return OnePassRule


def shadow_selected(n_fired, every=None):
    """10 % sample of the firing steps, deterministic: the 1st, 11th, 21st ... firing step of the cell."""
    every = PARAMS["T2_shadow_every"] if every is None else every
    return n_fired >= 1 and (n_fired - 1) % every == 0


def median(xs):
    xs = sorted(x for x in xs if x is not None and math.isfinite(x))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


# ------------------------------------------------------------------------------------------------ T3 chord arms
def make_rebuild_class(base, ns):
    """T3a on S and H: e12_gpu.make_step_classes' StepRB (chord rebuilt at the iterate at every pass, kept space cleared
    at each rebuild) applied over the family's own step class.  jfd / geval_cat / run are copied VERBATIM from E12
    (test_e33 checks the text); ONE addition: geval_extrap also records the chord point, so that a pass-0 residual
    formed with the extrapolated slope (item 5, H family) gives the first rebuild its point u^0 and f(u^0) (E12 arm b
    never ran with item 5).  ns: R (e10_reuse), S8 (e8_step), f_, _n2, jnp."""
    R, S8, f_, _n2, jnp = ns.R, ns.S8, ns.f_, ns._n2, ns.jnp

    class StepRB(base):
        n_clear = 0
        _last = None

        def jfd(self, v, cat, diag=False):
            """As e10_reuse.StepR.jfd (= e8_step.Step8.jfd_n) with the chord point u_A and its reused f(u_A)."""
            nv = f_(_n2(v))
            if nv == 0.0:
                return jnp.zeros_like(v)
            e = S8.EPS_C * (1.0 + self.Aul2) / nv
            fp = self.fdiag(self.Au + e * v) if diag else self.fcat(self.Au + e * v, cat)
            return (fp - self.Af) / e

        def geval_cat(self, u, F):
            G_, Gd = super().geval_cat(u, F)
            self._last = (u, Gd["fu"])
            return G_, Gd

        def run(self, mem=None):
            me = self
            base = R.GCRO

            class GCRORefresh(base):
                def solve(self, b, kept):
                    me.refresh_A(*me._last)                    # f(u^k) reused from this pass's residual: no extra f
                    for nm in ("U", "C", "H1", "H2"):
                        getattr(kept, nm).clear()
                    me.n_clear += 1
                    return base.solve(self, b, kept)
            R.GCRO = GCRORefresh
            try:
                return super().run(mem)
            finally:
                R.GCRO = base

        def geval_extrap(self, u, F, q, f_hist):
            G_, Gd = super().geval_extrap(u, F, q, f_hist)
            self._last = (u, Gd["fu"])                         # E33 addition: item-5 pass-0 residual -> chord point
            return G_, Gd
    StepRB.__name__ = "StepRB_E33T3a"
    return StepRB


# ------------------------------------------------------------------------------------------------ T4 start arms
def make_fu0_class(base, isfin):
    """T4a: records whether f(u^0) (the first residual's f, plain or item-5 form) was finite.  No numerics change."""
    class StepFu0(base):
        _e33_fu0_finite = None

        def geval_cat(self, u, F):
            G_, Gd = super().geval_cat(u, F)
            if self._e33_fu0_finite is None:
                self._e33_fu0_finite = bool(isfin(Gd["fu"]))
            return G_, Gd

        def geval_extrap(self, u, F, q, f_hist):
            G_, Gd = super().geval_extrap(u, F, q, f_hist)
            if self._e33_fu0_finite is None:
                self._e33_fu0_finite = bool(isfin(Gd["fu"]))
            return G_, Gd
    StepFu0.__name__ = base.__name__ + "_fu0"
    return StepFu0


PRED = {"force_un": False, "n_un": 0, "n_orig": 0}


def make_pred_wrapper(orig, t4b, state=None):
    """Predictor in StepR's namespace (e10_reuse.S8 shim).  T4b: u0 = u_n always.  T4a restart: u0 = u_n while
    state['force_un'].  Otherwise the original (E31's ramp-aware predictor) unchanged.  The u_n branch copies the
    hot-bump path of e16_gpu.pred16 arm ii (ops.un side effect, zero-cost info)."""
    st = PRED if state is None else state

    def pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
        if t4b or st["force_un"]:
            st["n_un"] += 1
            ops.un = un
            return un, {"kind_detail": "E33 %s: u0 = u_n (no predictor)" % ("T4b" if t4b else "T4a restart"),
                        "n_A": 0, "fgmres_its": 0, "pc_cg_its": [], "pc_cg_solves": 0, "pc_cg_its_total": 0}, None
        st["n_orig"] += 1
        return orig(ops, un, un1, Nn, Nn1, dt, tau, tau_cg)
    pred._e33 = True
    pred._e33_orig = orig
    return pred


# ------------------------------------------------------------------------------------------------ T1 instruments
CAT_RES = ("res_base", "res_slope")


def mask_stats(m, pm, xp):
    """Limiter masks m, pm: dicts (axis, j, k) -> 0/1 arrays (k = 0 density, 1 pressure; o1_frozen capture keys).
    A face (axis, j) is limited if either mask says so.  Returns [n_limited_faces, n_pressure_limited, n_newly_limited,
    n_released] (new / released counted on the face union vs pm; pm None -> 0, 0).  xp = numpy or jax.numpy."""
    faces = sorted({(a, j) for (a, j, k) in m})
    nl = npres = new = rel = 0
    for (a, j) in faces:
        u = xp.maximum(m[(a, j, 0)], m[(a, j, 1)]) if (a, j, 1) in m else m[(a, j, 0)]
        nl = nl + xp.sum(u)
        if (a, j, 1) in m:
            npres = npres + xp.sum(m[(a, j, 1)])
        if pm is not None:
            v = xp.maximum(pm[(a, j, 0)], pm[(a, j, 1)]) if (a, j, 1) in pm else pm[(a, j, 0)]
            new = new + xp.sum((u > 0) & (v == 0))
            rel = rel + xp.sum((u == 0) & (v > 0))
    return [nl, npres, new, rel]


def hllc_changes(codes, prev, xp):
    """Faces whose HLLC selection code changed (per axis; codes stacked [axis, ...]).  prev None -> None."""
    if prev is None:
        return None
    return [xp.sum(codes[a] != prev[a]) for a in range(codes.shape[0])]


def snapshot_counters(obj):
    """Numeric attributes and list lengths of obj (the heat preconditioner): restored after diagnostic applications so
    that n_Minv / heat-CG counters of the step are those of the scheme alone."""
    snap = {}
    for k, v in list(vars(obj).items()):
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            snap[k] = ("num", v)
        elif isinstance(v, list):
            snap[k] = ("list", len(v))
    return snap


def restore_counters(obj, snap):
    for k, (kind, v) in snap.items():
        if kind == "num":
            setattr(obj, k, v)
        else:
            del getattr(obj, k)[v:]


def arnoldi_ritz(apply, b, m, dot, tol=1e-14):
    """Arnoldi (MGS, one re-orthogonalisation) on apply = M^-1 A from b, m vectors; Ritz values = eigenvalues of the
    square Hessenberg block.  Works on numpy or jax arrays (only +, -, scalar * and dot are used).  Returns the extremes
    the spec asks for (smallest / largest |lambda|, smallest real part) and the full Ritz list."""
    import numpy as np
    beta = math.sqrt(dot(b, b))
    if not (beta > 0 and math.isfinite(beta)):
        return {"m": 0, "status": "zero or non-finite start vector"}
    V = [b * (1.0 / beta)]
    H = np.zeros((m + 1, m))
    k = m
    status = "ok"
    for j in range(m):
        w = apply(V[j])
        for _ in range(2):
            for i in range(j + 1):
                h = dot(V[i], w)
                H[i, j] += h
                w = w - h * V[i]
        hn = math.sqrt(max(dot(w, w), 0.0))
        H[j + 1, j] = hn
        if not math.isfinite(hn) or not np.all(np.isfinite(H[:j + 2, :j + 1])):
            k, status = j + 1, "non-finite"
            break
        if hn <= tol * max(1.0, float(np.linalg.norm(H[:j + 2, :j + 1]))):
            k, status = j + 1, "invariant subspace (breakdown)"
            break
        if j + 1 < m:
            V.append(w * (1.0 / hn))
    del V
    Hk = H[:k, :k]
    if not np.all(np.isfinite(Hk)):
        return {"m": k, "status": status}
    ev = np.linalg.eigvals(Hk)
    a = np.abs(ev)
    return {"m": k, "status": status, "abs_min": float(a.min()), "abs_max": float(a.max()),
            "re_min": float(ev.real.min()), "re_max": float(ev.real.max()),
            "lam_abs_min": [float(ev[a.argmin()].real), float(ev[a.argmin()].imag)],
            "lam_abs_max": [float(ev[a.argmax()].real), float(ev[a.argmax()].imag)],
            "ritz": [[float(z.real), float(z.imag)] for z in ev]}


def make_t1_class(base, tools, ritz_state, cap):
    """T1 instruments over the step class (outermost).  tools: R (e10_reuse; its GCRO is wrapped during run), lim(u)
    -> masks (o1_frozen capture, its own counted f, not n_f), mstats(m, pm) -> 4 ints, hllc(u) -> codes or None (K
    family only), hdiff(c, pc) -> list or None, ritz(step, b, cap) -> dict, true_rel(step, b, out) -> float.
    Every diagnostic is timed into t_diag (subtracted from the step wall by E15's run_step); diagnostic f / L go to
    the separate counters (fdiag / Ld); the heat preconditioner's counters are restored after the Ritz run."""
    class StepT1(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._e33_t1 = {"fcalls": [], "iterates": [], "passes": [], "ritz": None,
                            "fcall_fields": ["pass", "cat", "n_limited", "n_pressure", "new_vs_prev_call",
                                             "released_vs_prev_call", "hllc_changes_vs_prev_call"]}
            self._e33_cat = None
            self._e33_resk = None
            self._e33_pass = 0
            self._e33_prev = None
            self._e33_prev_iter = None
            self._e33_ritz_done = False
            if not hasattr(self, "t_diag"):
                self.t_diag = 0.0

        def fcat(self, u, cat):
            self._e33_cat = cat
            try:
                return super().fcat(u, cat)
            finally:
                self._e33_cat = None

        def geval_cat(self, u, F):
            self._e33_resk = 0
            try:
                return super().geval_cat(u, F)
            finally:
                self._e33_resk = None

        def f(self, u):
            out = super().f(u)
            import time as _t
            t1 = _t.perf_counter()
            cat = self._e33_cat
            if cat is None and self._e33_resk is not None:
                cat = CAT_RES[min(self._e33_resk, 1)]
                self._e33_resk += 1
            m = tools.lim(u)
            c = tools.hllc(u)
            pm, pc = (self._e33_prev if self._e33_prev is not None else (None, None))
            s = tools.mstats(m, pm)
            hc = tools.hdiff(c, pc)
            self._e33_t1["fcalls"].append([self._e33_pass, cat, s[0], s[1], s[2] if pm is not None else None,
                                           s[3] if pm is not None else None, (sum(hc) if hc is not None else None)])
            if cat == "res_base":
                pim, pic = (self._e33_prev_iter if self._e33_prev_iter is not None else (None, None))
                si = tools.mstats(m, pim)
                hi = tools.hdiff(c, pic)
                self._e33_t1["iterates"].append({"pass": self._e33_pass, "n_limited": si[0], "n_pressure": si[1],
                                                 "new": si[2] if pim is not None else None,
                                                 "released": si[3] if pim is not None else None,
                                                 "hllc_changes": hi})
                self._e33_prev_iter = (m, c)
            self._e33_prev = (m, c)
            self.t_diag += _t.perf_counter() - t1
            return out

        def run(self, mem=None):
            me = self
            base_g = tools.R.GCRO

            class GCROT1(base_g):
                def solve(self, b, kept):
                    import time as _t
                    me._e33_pass += 1
                    if ritz_state.get("armed") and not me._e33_ritz_done:
                        me._e33_ritz_done = True
                        ritz_state["armed"] = False
                        t1 = _t.perf_counter()
                        try:
                            me._e33_t1["ritz"] = tools.ritz(me, b, cap)
                        except Exception as ex:                  # a diagnostic never fails the step
                            me._e33_t1["ritz"] = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:300]}
                        me.t_diag += _t.perf_counter() - t1
                    out = base_g.solve(self, b, kept)
                    t1 = _t.perf_counter()
                    rec = out[4]
                    me._e33_t1["passes"].append({"pass": me._e33_pass, "claimed_rel": rec.get("final_rel"),
                                                 "true_rel": tools.true_rel(me, b, out), "new": rec.get("new"),
                                                 "kept_in": rec.get("kept_at_start"), "status": rec.get("status")})
                    me.t_diag += _t.perf_counter() - t1
                    return out
            tools.R.GCRO = GCROT1
            try:
                return super().run(mem)
            finally:
                tools.R.GCRO = base_g
    StepT1.__name__ = base.__name__ + "_T1"
    return StepT1


def to_host(x):
    """Scalars from numpy / jax arrays -> python numbers (JSON); lists recursively; None kept."""
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, (list, tuple)):
        return [to_host(v) for v in x]
    if isinstance(x, dict):
        return {k: to_host(v) for k, v in x.items()}
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return int(v) if v == int(v) and abs(v) < 2 ** 53 else v


def apply_class_arms(S, arms, fam, ns=None, tools=None, ritz_state=None):
    """Step-setup changes of T3a / T3b / T4a / T1 on the dict E31.step_setup returns.  No class or item switch on ->
    S itself is returned (the same object: the base bit for bit by construction)."""
    cls = S["cls"]
    items = tuple(S["vcfg"]["items"])
    ch = {}
    if "T3a" in arms and fam != "K":
        cls = make_rebuild_class(cls, ns)
        ch["chord"] = "rebuilt at the iterate every pass, kept space cleared (E12 arm b logic)"
    if ("T3a" in arms or "T3b" in arms) and fam == "H":
        items = tuple(i for i in items if i != 3)
        ch["item3"] = "off (second product evaluated, not lagged: 2 f per Krylov vector)"
    if "T4a" in arms:
        cls = make_fu0_class(cls, ns.isfin)
        ch["fu0_capture"] = "f(u^0) finiteness recorded (T4a restart test)"
    if "T1" in arms:
        cls = make_t1_class(cls, tools, ritz_state, S["cap"])
        ch["instruments"] = "T1"
    if not ch:
        return S
    S2 = dict(S)
    S2["cls"] = cls
    S2["vcfg"] = dict(S["vcfg"], items=items)
    S2["table1"] = dict(S["table1"], e33=dict(ch, items=list(items)))
    return S2
