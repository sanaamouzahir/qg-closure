"""E26 copy of E25 code/e25_guard.py (amended 2026-10-09: guard = |G_k| <= c|G0| ALONE, theta clause dropped, default off).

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
"""
import math

C_FAMILY = {"heater": 1e-3, "taylor_green": 1e-3, "blast": 1e-2, "hot_bump": 1e-3}
STATE_FAMILY = {"Q1a": "heater", "H1": "heater", "TGVr": "taylor_green", "TGV": "taylor_green", "B2": "blast",
                "HOTCOND": "hot_bump"}
ITEMS_E1 = (1, 3, 5)              # ruling 1: E1 default on the heaters (item 2 off)
GUARD = {"c": None, "family": None, "on": True, "theta_clause": False}


def family_of(state):
    if state not in STATE_FAMILY:
        raise KeyError("E25: no guard family for state %r (add it to STATE_FAMILY)" % (state,))
    return STATE_FAMILY[state]


def default_c(state):
    return C_FAMILY[family_of(state)]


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
            super().__init__(g0, st)
            self.log[0]["guard_c"] = self.guard_c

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
            return accept, kind, thr

        def guard_summary(self):
            last = self.log[-1] if len(self.log) > 1 else {}
            acc = last.get("clause")
            return {"c": self.guard_c, "family": GUARD["family"], "refusals": self.refusals, "refused": list(self.refused),
                    "accept_clause": acc, "theta_at_accept": last.get("rho") if acc else None,
                    "G_over_G0_at_accept": last.get("G_over_G0") if acc else None,
                    "theta_last": last.get("rho"), "G_over_G0_last": last.get("G_over_G0"),
                    "passes_logged": len(self.log) - 1}

    return E1GuardRule


def install(F, state, c=None):
    """Replace F.E1Rule (e15_gpu) by the guarded subclass, once, and set c for this process."""
    set_case(state, c)
    if not getattr(F.E1Rule, "_e25_guarded", False):
        cls = make_guarded(F.E1Rule)
        cls._e25_guarded = True
        F.E1Rule = cls
    return F.E1Rule
