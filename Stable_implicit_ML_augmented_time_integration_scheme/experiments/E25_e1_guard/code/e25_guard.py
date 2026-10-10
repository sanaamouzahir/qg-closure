"""E25: the E1 guard (Sanaa ruling 2026-10-09, combined form) and the item-2-off default.  Pure python (no jax).

Ruling 1: reuse item 2 (the linear-residual update between true residuals) is OFF whenever the E1 stop is used.  Items
1, 3, 5 stay on.  Default for every heater configuration that uses E1: items (1, 3, 5).  Any attempt to run E1 with
item 2 raises, unless allow_item2=True is passed explicitly (machine check, lesson rule 4).

Ruling 2 (as amended by Sanaa 2026-10-09 afternoon): E1 may accept a step at pass k ONLY IF
    |G_k| <= c |G0|    with c = 1e-3 on heaters and Taylor-Green, c = 1e-2 (provisional) on blasts.
The earlier combined form also required theta_k < 1 (theta_k = rho_k = |delta_k| / |delta_{k-1}|).  That half is
DROPPED: E1's own test sets s_hat = inf for rho >= 0.9 (or rho undefined), so whenever E1's test passes rho < 0.9 and
theta_k < 1 can never bind.  The behaviour is identical (test_e25_guard.py checks it); GUARD["theta_clause"] = False is
the default and True restores the combined form for reproduction of the first E25 records.
DEPLOYMENT NOTE: the E25 chains on ORCD submitted 2026-10-09 13:39 run the combined-form copy (sha in their logs); this
laptop edit is documentation/config only and is NOT redeployed under their feet.  E26 carries this form in its own copy.
If the guard fails, E1 does not accept and the pass continues to the ruled clauses (unchanged): accept at 1e-6 |G0|;
on the floor (floor over the passes only) at 10 x floor only if floor <= 1e-3 |G0|, a floor > 1e-3 |G0| fails the step;
the pass cap (10) fails the step; inner cap 100.

Use:  install(F, c)  with F = the imported e15_gpu module: F.E1Rule is replaced by a subclass (F.rule_factory looks up
E1Rule at call time, so StepR's S8.S0Rule = F.rule_factory now builds the guarded rule).  The guard constant lives in
GUARD["c"]; set_case(kind_or_state) picks the family default.

RULING A (Sanaa 2026-10-09, evening): the floor fail-safe gets a TOLERANCE BAND, so that a floor sitting on the 1e-3
edge (strong heater 1000 h_RK3: floor 1.029e-3 |G0| in 3 of 4 runs, GPU run-to-run non-determinism of G0 ~1e-8) is not
a round-off cliff.  Option BAND["on"] (default True for new studies; False reproduces the E25 behaviour bit for bit):
    floor <= 1e-3 |G0|           unchanged (accept at <= 10 floor);
    1e-3 < floor <= 2e-3 |G0|    ONE rescue pass with the inner tolerance tau_in / 10 (inner cap unchanged), then accept
                                 if |G| <= 1e-3 |G0| after it ("S0_band_rescue") OR if E1 + guard accepts it ("E1");
                                 otherwise the step fails ("FAIL_floor_gt_1e-3", band outcome "rescue_failed");
    floor > 2e-3 |G0|            the step fails (unchanged).
The rescue pass is an ordinary pass of the same loop (it counts against the pass cap 10; if the band fires at the cap
pass there is no rescue pass and the step fails on the cap, outcome "armed_not_run").  The tightened tolerance reaches
the inner solver through install_band_solver(R): e10_reuse.GCRO is replaced by a subclass whose solve() multiplies tol
by BAND["tau_scale"] (1 except during the rescue pass).  Arming without that patch raises (machine check).
Per pass the E1 log gets band_armed / band_rescue_pass; per step guard_summary()["band"] gives fired, floor_over_G0,
rescue G/G0, tau factor, outcome.  "S0_band_rescue" is a fail-safe acceptance (like "S0_floor_passes"): it is NOT in
e15's CONVERGED and NOT a failure.

RULING B (Sanaa 2026-10-09, evening): hot-bump family default = start from u0 = u_n (no predictor; E16 arm ii, E25 arm
ii5g) + reuse item 2 off (items 1, 3, 5) + E1 with guard |G_k| <= 1e-3 |G0|.  Heaters keep the predictor start (u_n start
dropped on heaters).  FAMILY_DEFAULTS below is the registry; to be rechecked with the new weights once order 4 is
recovered.
"""
import math

# Per-family defaults (the registry new studies read).  "start": how the chord iteration starts ("predictor" = u0 = u^P,
# the exact-L SBDF2 predictor = E16 arm i; "u_n" = u0 = u_n, no predictor = E16 arm ii; None = not ruled, the study keeps
# its own).  "arm": the E25 step-class label carrying that configuration.
FAMILY_DEFAULTS = {
    "heater": {"c": 1e-3, "items": (1, 3, 5), "start": "predictor", "arm": "g",
               "ruling": "E25 rulings 1+2 (2026-10-09); u_n start dropped on heaters (Ruling B 2026-10-09)"},
    "taylor_green": {"c": 1e-3, "items": (1,), "start": None, "arm": None, "ruling": "E25 ruling 2 (2026-10-09)"},
    "blast": {"c": 1e-2, "items": (1,), "start": None, "arm": "gb",
              "ruling": "E25 ruling 2 (2026-10-09), c provisional"},
    "hot_bump": {"c": 1e-3, "items": (1, 3, 5), "start": "u_n", "arm": "ii5g", "e16_arm": "ii",
                 "ruling": "Ruling B (Sanaa 2026-10-09): u0 = u_n + item 2 off + E1 guard 1e-3 ADOPTED (E25: converges "
                           "at 50/100/200/500/1000 dt_cond with 0/1/2/7/12 refusals, fails at 3000); recheck with the "
                           "new weights after order 4 is recovered"},
}
# Multistep history at t0 ("history_start"; how u_{n-1}, N_{n-1} are made before the first scheme step).  "rk3" = RK3 at
# h_RK3 over the first interval (3M f; the gate default); "ts1" = first-order Taylor history from u0 alone
# (u_{-1} = u0 - dt f0, f_{-1} = f0 - dt Jf0  =>  N_{-1} = N0 - dt Ndot0 for any L; 2 f; E27 code/c1_gate.py).
# ADOPTED for the heater family 2026-10-10 (lane C1, coordinator under the phase-2 autonomy; E27 report/C1_starter_
# tables.md): strong heater 450 h 216 f / 51 s vs 1562 f / 122 s at +2.1 % end error, 90 h unchanged error; weak heater
# 300 h 172 vs 1049 f (+2.4 %), 90 h 267 vs 524 f (+0.7 %); ceilings unchanged.  Hot bump keeps "rk3" (every history at
# full dt fails its start layer at t0 = 0; the ramp "tsr" is under test); Taylor-Green keeps "rk3" (ts1's one-step
# O(dt^3) defect would show on a smooth case; ts2 / tsr to be checked for order 4 first).
FAMILY_DEFAULTS["heater"]["history_start"] = "ts1"
for _f in ("taylor_green", "blast", "hot_bump"):
    FAMILY_DEFAULTS[_f]["history_start"] = "rk3"
# Hot bump: "tsr" ADOPTED 2026-10-10 (lane C1; E27 report/C1_starter_tables.md, folder C1_pf_tsr): geometric ramp with
# the scheme's own step over the first interval (sizes hr, hr, 2hr, ..., dt/2, hr <= 8 dt_cond; every ramp step after
# the first has N_{n-1} = N(t0) exactly), then the march from t0 + dt with history (u0, f0).  pe_pfloor + T form:
# 200 / 500 / 1000 dt_cond complete with 403 / 455 / 519 f, 10.4 / 12.9 / 16.7 s (RK3 start: 915 / 1833 / 3368 f,
# 12.4 / 18.7 / 31.2 s); end error +15 / +21 / +28 % (start-layer error 2-5e-4 after the first interval, damped).
FAMILY_DEFAULTS["hot_bump"]["history_start"] = "tsr"
FAMILY_DEFAULTS["hot_bump"]["h_ramp"] = 8.0
# Per-family weight set + heat-block form ("weights", "heat_form"); coordinator decision 2026-10-10 (provisional, for
# Sanaa's review; lane C1 evidence E27 report/C1_starter_tables.md): heaters pe_run + T form (same error as pe_pfloor at
# less wall: strong heater 450 h 38.1 s vs 51.1 s, both 7.20e-5; reaches 1000 h with ts1); hot bump pe_pfloor (needed
# for 1000 dt_cond); Taylor-Green pe_pfloor for A1's current ladder (a pe_run arm follows; cheaper at equal error wins).
FAMILY_DEFAULTS["heater"].update(weights="pe_run", heat_form="T")
FAMILY_DEFAULTS["hot_bump"].update(weights="pe_pfloor", heat_form="T")
FAMILY_DEFAULTS["taylor_green"].update(weights="pe_pfloor", heat_form="T")
FAMILY_DEFAULTS["blast"].update(weights=None, heat_form=None)
C_FAMILY = {k: v["c"] for k, v in FAMILY_DEFAULTS.items()}
STATE_FAMILY = {"Q1a": "heater", "H1": "heater", "TGVr": "taylor_green", "TGV": "taylor_green", "B2": "blast",
                "HOTCOND": "hot_bump"}
ITEMS_E1 = (1, 3, 5)              # ruling 1: E1 default on the heaters (item 2 off)
GUARD = {"c": None, "family": None, "on": True, "theta_clause": False}
# Ruling A tolerance band on the floor fail-safe.  "on" True = default for new studies; False = E25 as run.
BAND = {"on": True, "lo": 1e-3, "hi": 2e-3, "tau_factor": 0.1, "tau_scale": 1.0, "gcro_patched": False,
        "require_patch": True, "rescue_solves": 0, "last_rescue_tol": None}


def family_of(state):
    if state not in STATE_FAMILY:
        raise KeyError("E25: no guard family for state %r (add it to STATE_FAMILY)" % (state,))
    return STATE_FAMILY[state]


def default_c(state):
    return C_FAMILY[family_of(state)]


def family_defaults(state):
    """The registry entry (FAMILY_DEFAULTS) of the state's family."""
    return dict(FAMILY_DEFAULTS[family_of(state)])


def default_start(state):
    """'predictor' / 'u_n' / None (not ruled) for the state's family (Ruling B: hot bump -> 'u_n')."""
    return FAMILY_DEFAULTS[family_of(state)]["start"]


def default_arm(state):
    return FAMILY_DEFAULTS[family_of(state)]["arm"]


def set_band(on):
    """Ruling A option: True = tolerance band on the floor fail-safe (default), False = E25 behaviour as run."""
    BAND["on"] = bool(on)
    BAND["tau_scale"] = 1.0
    return BAND["on"]


def install_band_solver(R):
    """Replace R.GCRO (R = e10_reuse) once by a subclass whose solve() uses tol * BAND['tau_scale'] (the band's rescue
    pass; 1 otherwise, and then the call is the base solve unchanged).  E12 arm b wraps R.GCRO at run() time and calls
    base.solve, so the subclass is honoured there too."""
    if getattr(R.GCRO, "_e25_band", False):
        BAND["gcro_patched"] = True
        return R.GCRO
    base = R.GCRO

    class GCROBand(base):
        _e25_band = True

        def solve(self, b, kept):
            s = BAND["tau_scale"]
            if s == 1.0:
                return base.solve(self, b, kept)
            tol0 = self.tol
            self.tol = tol0 * s
            BAND["rescue_solves"] += 1
            BAND["last_rescue_tol"] = self.tol
            try:
                return base.solve(self, b, kept)
            finally:
                self.tol = tol0

    R.GCRO = GCROBand
    BAND["gcro_patched"] = True
    return GCROBand


def band_decision(floor_over_g0, lo=None, hi=None):
    """Ruling A on a registered floor (in units of |G0|): 'unchanged' (<= lo: accept at 10 floor as before), 'band'
    (lo < f <= hi: one rescue pass), 'fail' (> hi).  Used by the rule and by the offline replay."""
    lo = BAND["lo"] if lo is None else lo
    hi = BAND["hi"] if hi is None else hi
    if floor_over_g0 <= lo:
        return "unchanged"
    if floor_over_g0 <= hi:
        return "band"
    return "fail"


def set_case(state, c=None):
    """Set the guard constant for this process: the family default, or an explicit override."""
    fam = family_of(state)
    GUARD["family"] = fam
    GUARD["c"] = float(c) if c is not None else C_FAMILY[fam]
    return GUARD["c"]


def e1_items(kind, items=None, allow_item2=False):
    """Reuse items for a configuration that uses the E1 stop.  Heaters default to (1, 3, 5) (ruling 1); flow keeps its
    own items (item 1).  Item 2 together with E1 raises unless allow_item2=True."""
    if items is None:
        items = ITEMS_E1 if kind == "heater" else (1,)
    items = tuple(items)
    if 2 in items and not allow_item2:
        raise ValueError("E25 ruling 1: reuse item 2 must be OFF whenever the E1 stop is used (items %r)" % (items,))
    return items


def guard_ok(rho, g, g0, c, theta_clause=None):
    """The ruling-2 test (amended: |G_k| <= c |G0| alone).  Returns (ok, reason).  theta_clause=None reads
    GUARD["theta_clause"] (default False); True restores the dropped combined form (theta_k < 1 as well)."""
    if theta_clause is None:
        theta_clause = GUARD.get("theta_clause", False)
    if theta_clause:
        if rho is None or not math.isfinite(rho):
            return False, "theta undefined"
        if not rho < 1.0:
            return False, "theta >= 1"
    if not (math.isfinite(g) and g0 > 0 and g <= c * g0):
        return False, "|G| > c |G0|"
    return True, None


def make_guarded(E1Rule):
    """Subclass of e15_gpu.E1Rule.  E1's own test (s_hat <= 0.1 e_est, s_hat = inf for rho >= 0.9) is unchanged; when
    it would accept and the guard fails, the clause falls through to the ruled clauses exactly as E1Rule orders them."""

    class E1GuardRule(E1Rule):
        def __init__(self, g0, st):
            self.guard_c = GUARD["c"]
            if self.guard_c is None:
                raise RuntimeError("E25: guard constant not set (call e25_guard.set_case first)")
            self.refusals = 0
            self.refused = []
            self.band_on = bool(BAND["on"])
            BAND["tau_scale"] = 1.0                              # a new step never inherits an armed rescue
            self.band = {"on": self.band_on, "fired": False, "floor_over_G0": None, "armed_at_pass": None,
                         "rescue_pass": None, "rescue_G_over_G0": None, "tau_factor": BAND["tau_factor"],
                         "outcome": None}
            super().__init__(g0, st)
            self.log[0]["guard_c"] = self.guard_c
            self.log[0]["band_on"] = self.band_on

        def update(self, g):
            accept, kind, thr = super().update(g)
            rec = self.log[-1]
            rho = rec.get("rho")
            ok, why = guard_ok(rho, float(g), self.g0, self.guard_c)
            rec["guard_c"] = self.guard_c
            rec["guard_theta"] = rho
            rec["guard_ok"] = ok
            rec["e1_test_passed"] = kind == "E1"
            if kind == "E1" and GUARD["on"] and not ok:
                self.refusals += 1
                self.refused.append({"pass": rec.get("pass"), "theta": rho, "G_over_G0": rec.get("G_over_G0"),
                                     "s_hat": rec.get("s_hat"), "e_raw": rec.get("e_raw"), "reason": why})
                rec["guard_refused"] = why
                kind = None                                      # the ruled clauses, in E1Rule's order
                if math.isfinite(g):
                    if g <= self.rel0 * self.g0:
                        kind = "S0_rel1e-6"
                    elif self.floor is not None:
                        if self.floor <= self.FLOOR_MAX * self.g0:
                            if g <= self.fac * self.floor:
                                kind = "S0_floor_passes"
                        else:
                            kind = "FAIL_floor_gt_1e-3"
                rec["clause"] = kind
                accept = kind is not None
            if self.band_on:
                kind = self._band(g, kind, rec)
                rec["clause"] = kind
                accept = kind is not None
            return accept, kind, thr

        def _band(self, g, kind, rec):
            """Ruling A.  kind = the clause after E1 + guard + the ruled clauses (E25 as run)."""
            b = self.band
            if b["outcome"] == "armed_not_run":                  # this update is the rescue pass
                BAND["tau_scale"] = 1.0
                b["rescue_pass"] = rec.get("pass")
                b["rescue_G_over_G0"] = float(g) / self.g0 if self.g0 > 0 else None
                rec["band_rescue_pass"] = True
                if kind in ("E1", "S0_rel1e-6"):                 # E1 + guard (or 1e-6, which implies <= 1e-3) accepts
                    b["outcome"] = "rescue_accepted_" + kind
                elif math.isfinite(g) and g <= BAND["lo"] * self.g0:
                    kind = "S0_band_rescue"
                    b["outcome"] = "rescue_accepted_G_le_1e-3"
                else:
                    kind = "FAIL_floor_gt_1e-3"
                    b["outcome"] = "rescue_failed"
                return kind
            if kind == "FAIL_floor_gt_1e-3" and not b["fired"] and self.floor is not None and self.g0 > 0:
                f = self.floor / self.g0
                b["floor_over_G0"] = f
                if band_decision(f) == "band":
                    if BAND["require_patch"] and not BAND["gcro_patched"]:
                        raise RuntimeError("E25 band: the rescue tolerance cannot reach the solver (call "
                                           "install_band_solver(e10_reuse) / install(F, ...) after F._imports())")
                    b["fired"] = True
                    b["armed_at_pass"] = rec.get("pass")
                    b["outcome"] = "armed_not_run"
                    BAND["tau_scale"] = BAND["tau_factor"]
                    rec["band_armed"] = True
                    return None                                  # not accepted: the next pass is the rescue pass
                b["outcome"] = "floor_gt_hi_fail"
            return kind

        def guard_summary(self):
            last = self.log[-1] if len(self.log) > 1 else {}
            acc = last.get("clause")
            return {"c": self.guard_c, "family": GUARD["family"], "refusals": self.refusals, "refused": list(self.refused),
                    "accept_clause": acc, "theta_at_accept": last.get("rho") if acc else None,
                    "G_over_G0_at_accept": last.get("G_over_G0") if acc else None,
                    "theta_last": last.get("rho"), "G_over_G0_last": last.get("G_over_G0"),
                    "passes_logged": len(self.log) - 1, "band": dict(self.band)}

    return E1GuardRule


def install(F, state, c=None, band=None):
    """Replace F.E1Rule (e15_gpu) by the guarded subclass, once, and set c for this process.  band = None keeps
    BAND['on'] (default True), True/False sets it.  With the band on and F's jax part imported (F.R = e10_reuse), the
    rescue-tolerance solver patch is installed too (the rule raises if the band arms without it)."""
    set_case(state, c)
    if band is not None:
        set_band(band)
    if not getattr(F.E1Rule, "_e25_guarded", False):
        cls = make_guarded(F.E1Rule)
        cls._e25_guarded = True
        F.E1Rule = cls
    R = getattr(F, "R", None)
    if BAND["on"] and R is not None and hasattr(R, "GCRO"):
        install_band_solver(R)
    return F.E1Rule
