"""Ruling A (Sanaa 2026-10-09) laptop unit checks of the floor tolerance band.  NOT standalone: exec'd at the end of
test_e25_guard.py (shares its harness: F, GD, PLAIN, FakeSt, drive, check).  Run:  python test_e25_guard.py
Checks: (A1) the logged 1.03e-3 strong-heater pattern arms the band, the rescue pass runs at tau_in / 10 (inner cap
unchanged) and is accepted when it reaches <= 1e-3 |G0| (or by E1 + guard); (A2) a band case whose rescue misses -> the
step fails; (A3) floor 2.5e-3 |G0| -> fails, no rescue, tolerance never touched; (A4) boundaries 1e-3 / 2e-3; (A5) band
OFF reproduces the E25 failure; (A6) band ON == band OFF on random sequences where the band never fires, and the
firing sequences differ only from the arming pass on; (A7) arming without the solver patch raises; (A8) registry
(Ruling B)."""
import types

GD.set_case("H1")
TAU_HEATER = 3e-2                          # E12 CONF heater tau_in (the inner cap is not touched by the band)


class FakeGCRO:
    """Stands in for e10_reuse.GCRO: records the tol each solve runs with."""

    def __init__(self, tol, maxnew=100):
        self.tol, self.maxnew = tol, maxnew
        self.seen = []

    def solve(self, b, kept):
        self.seen.append((self.tol, self.maxnew))
        return self.tol


FAKE_R = types.SimpleNamespace(GCRO=FakeGCRO)
GD.set_band(True)
GD.install_band_solver(FAKE_R)
BandGCRO = FAKE_R.GCRO
check("A0 install_band_solver wraps GCRO once", BandGCRO.__mro__[1] is FakeGCRO and GD.BAND["gcro_patched"]
      and GD.install_band_solver(FAKE_R) is BandGCRO)


def drive_band(seq, e_est, g0=1.0, shat=None):
    """As drive() but one inner solve per pass BEFORE the residual (StepR's order), with the patched fake solver.
    Returns (outcomes, rule, solver)."""
    st = FakeSt(e_est)
    r = GUARDED_BAND(g0, st)
    sol = BandGCRO(TAU_HEATER)                       # StepR builds the solver after the rule, once per step
    if shat is not None:
        r.shat = lambda: shat() if len(st._e1_d) >= 2 else (None, math.inf)
    out = []
    for d, g in seq:
        sol.solve(None, None)
        st._e1_d.append(d)
        acc, kind, thr = r.update(g)
        out.append((acc, kind))
        if acc:
            break
    return out, r, sol


GUARDED_BAND = GD.make_guarded(PLAIN)
# the logged strong-heater 1000 h_RK3 step 2 (ladder cell, E25 results/steps/NEW__H1_128__x1000__g/step_00002.json):
# |G|/|G0| per pass 2.0587e-2, 1.3042e-2, 1.0579e-3, 1.0294e-3 (stall: floor 1.0294e-3); update norms with the logged
# contraction (rho 0.0744, 0.279, 0.741); e_est 3.87e-6 |G0|-units so E1's own test never passes (as logged).
H1_SEQ = [(1.0, 2.0587e-2), (0.0744, 1.3042e-2), (0.0744 * 0.279, 1.0579e-3), (0.0744 * 0.279 * 0.741, 1.0294e-3)]
E_H1 = 3.87e-6
D_NOE1 = H1_SEQ[-1][0] * 0.95                # rescue update norm with rho = 0.95 >= 0.9: E1 test cannot pass

# (A5) band OFF: exactly the E25 record (fails at pass 4 on the floor clause)
GD.set_band(False)
o, r, s_ = drive_band(H1_SEQ, E_H1)
check("A5 band OFF: logged 1.03e-3 pattern fails at pass 4 (as E25 ran)", o[-1] == (True, "FAIL_floor_gt_1e-3")
      and len(o) == 4 and not r.band["fired"] and all(t == TAU_HEATER for t, _ in s_.seen), o)
GD.set_band(True)

# (A1) band ON, rescue reaches 9.5e-4 <= 1e-3 -> accepted on the band clause; rescue solve ran at tau_in / 10
o, r, s_ = drive_band(H1_SEQ + [(D_NOE1, 9.5e-4)], E_H1)
b = r.guard_summary()["band"]
check("A1 1.03e-3 pattern: band arms at pass 4 (not accepted, not failed)", o[3] == (False, None) and b["armed_at_pass"] == 4,
      o)
check("A1 rescue pass solved at tau_in/10 = 3e-3, inner cap unchanged, other passes at tau_in",
      [t for t, _ in s_.seen] == [TAU_HEATER] * 4 + [TAU_HEATER * 0.1] and all(m == 100 for _, m in s_.seen)
      and s_.tol == TAU_HEATER, s_.seen)
check("A1 rescue 9.5e-4 <= 1e-3: accepted 'S0_band_rescue'", o[-1] == (True, "S0_band_rescue")
      and b["outcome"] == "rescue_accepted_G_le_1e-3" and abs(b["rescue_G_over_G0"] - 9.5e-4) < 1e-18, (o, b))
check("A1 tolerance back to 1 after the rescue pass", GD.BAND["tau_scale"] == 1.0)
check("A1 per-pass log carries band_armed / band_rescue_pass", r.log[4].get("band_armed") and r.log[5].get(
    "band_rescue_pass"))
check("A1 band floor logged 1.0294e-3", abs(b["floor_over_G0"] - 1.0294e-3) < 1e-15, b)
# rescue at exactly 1e-3 |G0| is accepted (<=)
o, r, _ = drive_band(H1_SEQ + [(D_NOE1, 1e-3)], E_H1)
check("A1 rescue |G| = 1e-3 |G0| exactly: accepted", o[-1] == (True, "S0_band_rescue"), o)
# rescue accepted by E1 + guard (blast family c = 1e-2: E1 passes at |G|/|G0| = 1.5e-3 > 1e-3 but <= c)
GD.set_case("B2")
GUARDED_BAND = GD.make_guarded(PLAIN)
seq = [(1.0, 2e-2), (0.5, 1.2e-2), (0.45, 1.15e-2), (1e-9, 1.5e-3)]   # stall at pass 3? 1.15e-2 >= 0.9*1.2e-2: floor 1.15e-2
o, r, _ = drive_band(seq, 1e-30)
check("A1b (blast) floor 1.15e-2 > 2e-3: no rescue even with c = 1e-2", o[-1] == (True, "FAIL_floor_gt_1e-3")
      and not r.band["fired"], o)
GD.set_case("H1")
GUARDED_BAND = GD.make_guarded(PLAIN)

# E1 + guard on the rescue pass (heater c = 1e-3): E1's test forced true from pass 5 on, |G| = 8e-4
st_force = {"on": False}


def shat_rescue():
    return (0.01, 0.0) if st_force["on"] else (0.5, math.inf)


st = FakeSt(E_H1)
r = GUARDED_BAND(1.0, st)
r.shat = lambda: shat_rescue() if len(st._e1_d) >= 2 else (None, math.inf)
out = []
for d, g in H1_SEQ:
    st._e1_d.append(d)
    out.append(r.update(g)[:2])
st_force["on"] = True
st._e1_d.append(1e-7)
out.append(r.update(8e-4)[:2])
check("A1c rescue accepted by E1 + guard: clause 'E1', outcome rescue_accepted_E1",
      out[-1] == (True, "E1") and r.band["outcome"] == "rescue_accepted_E1", (out, r.band))
# E1's test passing at |G| = 1.5e-3 with heater c = 1e-3 is refused by the guard -> rescue failed
st_force["on"] = False
st = FakeSt(E_H1)
r = GUARDED_BAND(1.0, st)
r.shat = lambda: shat_rescue() if len(st._e1_d) >= 2 else (None, math.inf)
out = []
for d, g in H1_SEQ:
    st._e1_d.append(d)
    out.append(r.update(g)[:2])
st_force["on"] = True
st._e1_d.append(1e-7)
out.append(r.update(1.5e-3)[:2])
check("A1d rescue E1 test passes at 1.5e-3 but guard (c 1e-3) refuses: step fails", out[-1] == (True, "FAIL_floor_gt_1e-3")
      and r.band["outcome"] == "rescue_failed" and r.refusals == 1, (out, r.band))

# (A2) band case where the rescue misses (1.01e-3 > 1e-3) -> fails; nonfinite rescue -> fails
o, r, s_ = drive_band(H1_SEQ + [(D_NOE1, 1.01e-3)], E_H1)
check("A2 rescue reaches 1.01e-3 > 1e-3: step FAILS (FAIL_floor_gt_1e-3, outcome rescue_failed)",
      o[-1] == (True, "FAIL_floor_gt_1e-3") and r.band["outcome"] == "rescue_failed" and len(o) == 5, (o, r.band))
o, r, s_ = drive_band(H1_SEQ + [(D_NOE1, float("nan"))], E_H1)
check("A2 nonfinite rescue: step fails", o[-1][1] == "FAIL_floor_gt_1e-3" or o[-1][0] is False, o)
check("A2 only ONE rescue pass: a 6th pass is never offered", r.band["rescue_pass"] == 5 and GD.BAND["tau_scale"] == 1.0)

# (A3) floor 2.5e-3 |G0|: fails at the stall, no rescue, tolerance untouched
seq = [(1.0, 2e-2), (0.1, 2.6e-3), (0.05, 2.5e-3)]
o, r, s_ = drive_band(seq, E_H1)
check("A3 floor 2.5e-3: fails at once, no rescue", o[-1] == (True, "FAIL_floor_gt_1e-3") and len(o) == 3
      and not r.band["fired"] and r.band["outcome"] == "floor_gt_hi_fail"
      and all(t == TAU_HEATER for t, _ in s_.seen), (o, r.band, s_.seen))

# (A4) boundaries
seq = [(1.0, 2e-2), (0.1, 2.05e-3), (0.05, 2e-3)]
o, r, _ = drive_band(seq, E_H1)
check("A4 floor = 2e-3 exactly: band (rescue armed)", o[-1] == (False, None) and r.band["fired"], (o, r.band))
seq = [(1.0, 2e-2), (0.1, 1.05e-3), (0.05, 1e-3)]
o, r, _ = drive_band(seq, E_H1)
check("A4 floor = 1e-3 exactly: unchanged clause (accept at 10 floor), no band", o[-1] == (True, "S0_floor_passes")
      and not r.band["fired"], o)
check("A4 band_decision table", (GD.band_decision(1e-3), GD.band_decision(1.03e-3), GD.band_decision(2e-3),
                                 GD.band_decision(2.5e-3)) == ("unchanged", "band", "band", "fail"))

# (A9) band armed at the cap pass: no rescue pass left -> outcome armed_not_run (StepR then ends on cap_hit = failure)
o, r, _ = drive_band(H1_SEQ, E_H1)
check("A9 band armed on the last available pass: outcome 'armed_not_run'",
      o[-1] == (False, None) and r.guard_summary()["band"]["outcome"] == "armed_not_run")
r2 = GUARDED_BAND(1.0, FakeSt(E_H1))
check("A9 a new step resets the tolerance (no inherited rescue)", GD.BAND["tau_scale"] == 1.0 and not r2.band["fired"])

# (A6) band ON == band OFF whenever the band does not fire (random sequences, incl. floors in every range)
random.seed(2611)
N6 = 4000
n_nofire = n_same = n_fire = n_fire_prefix = 0
for t in range(N6):
    g0 = 10 ** random.uniform(-2, 3)
    npass = random.randint(1, 10)
    d = 10 ** random.uniform(-3, 0)
    seq = []
    lev = 10 ** random.uniform(-4, -1)
    for k in range(npass):
        d *= 10 ** random.uniform(-3, 0.3)
        lev *= 10 ** random.uniform(-1.0, 0.05)       # frequent stalls: floors spread over 1e-6 .. 1e-1 |G0|
        seq.append((d, g0 * lev))
    e = 10 ** random.uniform(-12, -1)
    GD.set_band(False)
    a, ra, sa = drive_band(seq, e, g0)
    GD.set_band(True)
    b_, rb, sb = drive_band(seq, e, g0)
    if not rb.band["fired"]:
        n_nofire += 1
        n_same += a == b_ and [x.get("clause") for x in ra.log] == [x.get("clause") for x in rb.log] and sa.seen == sb.seen
    else:
        n_fire += 1
        k = rb.band["armed_at_pass"]
        n_fire_prefix += a[:k - 1] == b_[:k - 1] and a[k - 1] == (True, "FAIL_floor_gt_1e-3")
check("A6 band never fires -> identical to band OFF (clauses + solver tolerances) on %d random sequences" % n_nofire,
      n_same == n_nofire and n_nofire > 1000, "%d/%d" % (n_same, n_nofire))
check("A6 band fires -> identical up to the arming pass, where band OFF had failed (%d sequences)" % n_fire,
      n_fire_prefix == n_fire and n_fire > 20, "%d/%d" % (n_fire_prefix, n_fire))

# (A7) arming without the solver patch raises (machine check)
GD.BAND["gcro_patched"] = False
try:
    drive_band(H1_SEQ, E_H1)
    raised = False
except RuntimeError:
    raised = True
GD.BAND["gcro_patched"] = True
GD.BAND["tau_scale"] = 1.0
check("A7 band arming without install_band_solver raises", raised)

# (A8) Ruling B registry
check("A8 hot bump default start u0 = u_n (E25 arm ii5g, E16 arm ii)", GD.default_start("HOTCOND") == "u_n"
      and GD.default_arm("HOTCOND") == "ii5g" and GD.family_defaults("HOTCOND")["e16_arm"] == "ii")
check("A8 hot bump items (1, 3, 5), c = 1e-3", GD.family_defaults("HOTCOND")["items"] == (1, 3, 5)
      and GD.default_c("HOTCOND") == 1e-3)
check("A8 heaters keep the predictor start", GD.default_start("H1") == "predictor" and GD.default_start("Q1a") == "predictor")
check("A8 c table unchanged by the registry", GD.C_FAMILY == {"heater": 1e-3, "taylor_green": 1e-3, "blast": 1e-2,
                                                              "hot_bump": 1e-3})
_src = open(os.path.join(HERE, "e25_guard.py"), encoding="utf-8").read()
check("A8 band default ON in the module source; lo 1e-3, hi 2e-3, tau factor 0.1",
      'BAND = {"on": True, "lo": 1e-3, "hi": 2e-3, "tau_factor": 0.1' in _src)
