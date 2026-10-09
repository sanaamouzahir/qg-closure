"""Laptop unit check of the E1 guard (CPU, no jax, no GPU).  python test_e25_guard.py
Checks: (1) the guard refuses when theta >= 1; (2) it refuses when |G| > c |G0|; (3) after a refusal the ruled clauses
decide exactly as E1Rule orders them (1e-6, floor accept, floor > 1e-3 fails); (4) when the guard is satisfied the
guarded rule returns exactly what e15_gpu.E1Rule returns, on 2000 random pass sequences; (5) item 2 + E1 raises."""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(EXP, "E15_final_config_validation", "code"))
sys.path.insert(0, HERE)
import e15_gpu as F  # noqa: E402  (pure python at import)
import e25_guard as GD  # noqa: E402

PLAIN = F.E1Rule
GD.set_band(False)                        # sections (1)-(5): the guard exactly as E25 ran it (Ruling A band OFF)
GD.set_case("Q1a")
GUARDED = GD.make_guarded(PLAIN)


class FakeSt:
    """The attributes E1Rule reads from the step: s2_eest(), e_hist, _e1_d (update norms), _e1_forced."""

    def __init__(self, e_est):
        self.e = e_est
        self.e_hist = []
        self._e1_d = []
        self._e1_forced = set()

    def s2_eest(self):
        return self.e


def drive(cls, g0, seq, e_est, shat=None):
    """seq = [(d_k, g_k), ...]; returns [(accept, kind), ...] up to and including the first accept, and the rule."""
    st = FakeSt(e_est)
    r = cls(g0, st)
    if shat is not None:                  # forced E1 test from pass 2 on (pass 1 has no contraction estimate)
        r.shat = lambda: shat() if len(st._e1_d) >= 2 else (None, math.inf)
    out = []
    for d, g in seq:
        st._e1_d.append(d)
        acc, kind, thr = r.update(g)
        out.append((acc, kind))
        if acc:
            break
    return out, r


fails = []


def check(name, cond, info=""):
    print("%-70s %s %s" % (name, "PASS" if cond else "FAIL", info))
    if not cond:
        fails.append(name)


c = GD.GUARD["c"]
check("family default c on the weak heater", c == 1e-3, c)
check("family default c on Taylor-Green", GD.default_c("TGVr") == 1e-3)
check("family default c on the blast", GD.default_c("B2") == 1e-2)
check("family default c on the hot bump", GD.default_c("HOTCOND") == 1e-3)

# (1) guard satisfied: E1 accepts at pass 2 with |G|/|G0| = 1e-4, theta = 0.01 -> identical to the plain rule
seq = [(1.0, 1e-2), (1e-2, 1e-4)]
a, _ = drive(PLAIN, 1.0, seq, 1.0)
b, rb = drive(GUARDED, 1.0, seq, 1.0)
check("satisfied guard: same clause as E1Rule", a == b and b[-1] == (True, "E1"), (a, b))
check("satisfied guard: zero refusals", rb.refusals == 0)
s = rb.guard_summary()
check("satisfied guard: theta and |G|/|G0| at acceptance logged",
      abs(s["theta_at_accept"] - 0.01) < 1e-15 and abs(s["G_over_G0_at_accept"] - 1e-4) < 1e-18, s)

# (2) |G| > c |G0|: E1's own test passes (theta 0.01, s_hat tiny vs e_est) but |G|/|G0| = 5e-3 > 1e-3 -> refused
seq = [(1.0, 2e-2), (1e-2, 5e-3), (1e-4, 5e-7)]
a, _ = drive(PLAIN, 1.0, seq, 1.0)
b, rb = drive(GUARDED, 1.0, seq, 1.0)
check("plain E1Rule accepts at pass 2 with |G|/|G0| = 5e-3", a == [(False, None), (True, "E1")], a)
check("guard refuses at pass 2 (|G| > c|G0|) and the pass continues", b[1] == (False, None), b)
check("guard accepts at pass 3 (|G|/|G0| = 5e-7 <= c, E1)", b[-1] == (True, "E1"), b)
check("one refusal recorded with its reason", rb.refusals == 1 and rb.refused[0]["reason"] == "|G| > c |G0|", rb.refused)

# boundary: |G| = c |G0| exactly is allowed (<=)
b, rb = drive(GUARDED, 1.0, [(1.0, 2e-2), (1e-2, 1e-3)], 1.0)
check("|G| = c|G0| exactly: accepted", b[-1] == (True, "E1") and rb.refusals == 0, b)

# (3) theta >= 1 (DROPPED combined form, reproduced with theta_clause=True): force E1's own test to pass with rho = 1.05
GD.GUARD["theta_clause"] = True
b, rb = drive(GUARDED, 1.0, [(1.0, 1e-2), (1.05, 1e-5)], 1.0, shat=lambda: (1.05, 0.0))
check("theta = 1.05 with E1's test forced true: refused", b[-1] == (False, None) and rb.refusals == 1
      and rb.refused[0]["reason"] == "theta >= 1", (b, rb.refused))
b, rb = drive(GUARDED, 1.0, [(1.0, 1e-2), (1.0, 1e-5)], 1.0, shat=lambda: (1.0, 0.0))
check("theta = 1 exactly: refused (strict <)", rb.refusals == 1, rb.refused)
check("guard_ok(0.999, ...) true / guard_ok(1.0, ...) false",
      GD.guard_ok(0.999, 1e-4, 1.0, 1e-3)[0] and not GD.guard_ok(1.0, 1e-4, 1.0, 1e-3)[0])
check("guard_ok(None, ...) false (theta undefined)", not GD.guard_ok(None, 1e-9, 1.0, 1e-3)[0])
GD.GUARD["theta_clause"] = False
check("amended guard (|G| <= c|G0| alone) is the default", GD.guard_ok(1.0, 1e-4, 1.0, 1e-3)[0]
      and GD.guard_ok(None, 1e-4, 1.0, 1e-3)[0] and not GD.guard_ok(0.5, 2e-3, 1.0, 1e-3)[0])

# (3b) after a refusal the ruled clauses decide: refused at 1e-6 is impossible (1e-6 < c), so test the floor paths.
#   stall at pass 2 (g >= 0.9 prev) registers floor = min = 5e-4 (<= 1e-3) -> 10 x floor accept would apply
b, rb = drive(GUARDED, 1.0, [(1.0, 5e-4), (0.5, 4.9e-4)], 1e30, shat=lambda: (0.5, 0.0))
check("refused at |G|/|G0|=4.9e-4? no: 4.9e-4 <= c, accepted by E1", b[-1] == (True, "E1"), b)
b, rb = drive(GUARDED, 1.0, [(1.0, 5e-3), (0.5, 4.9e-3)], 1e30, shat=lambda: (0.5, 0.0))
check("refused with floor 4.9e-3 > 1e-3 |G0|: step FAILS (ruled clause)", b[-1] == (True, "FAIL_floor_gt_1e-3")
      and rb.refusals == 1, b)
GD.set_case("B2")                         # c = 1e-2: E1 test true at 5e-3 -> accepted
b, rb = drive(GD.make_guarded(PLAIN), 1.0, [(1.0, 2e-2), (1e-2, 5e-3)], 1.0)
check("blast c = 1e-2: |G|/|G0| = 5e-3 accepted by E1", b[-1] == (True, "E1") and rb.refusals == 0, b)
b, rb = drive(GD.make_guarded(PLAIN), 1.0, [(1.0, 5e-2), (1e-2, 1.06e-2), (1e-4, 1e-4)], 1.0)
check("blast c = 1e-2: |G|/|G0| = 1.06e-2 refused, next pass accepted", b == [(False, None), (False, None), (True, "E1")]
      and rb.refusals == 1, b)
GD.set_case("Q1a")

# (4) behaviour unchanged when the guard is satisfied: random sequences with every |G| <= c |G0|
random.seed(25)
n_same = n_e1 = 0
N = 2000
for t in range(N):
    g0 = 10 ** random.uniform(-2, 3)
    npass = random.randint(1, 10)
    d = 10 ** random.uniform(-3, 0)
    seq = []
    for k in range(npass):
        d *= 10 ** random.uniform(-3, 0.3)
        seq.append((d, g0 * 10 ** random.uniform(-9, -3)))
    e = 10 ** random.uniform(-9, -1)
    a, _ = drive(PLAIN, g0, seq, e)
    b, rb = drive(GUARDED, g0, seq, e)
    # identical unless the guard could have refused: rho >= 1 can occur here (d grows by up to 10^0.3), but E1's own
    # test is inf for rho >= 0.9, so any E1 acceptance has rho < 0.9 < 1 and |G| <= c|G0| -> never refused
    n_same += a == b and rb.refusals == 0
    n_e1 += b[-1][1] == "E1"
check("satisfied guard: identical to E1Rule on %d random sequences" % N, n_same == N, "%d/%d (E1 accepts: %d)" % (
    n_same, N, n_e1))

# (4b) amended (G alone) == combined form on real E1 behaviour (no forced test), incl. sequences that violate |G|<=c|G0|
random.seed(2510)
n_eq = 0
for t in range(N):
    g0 = 10 ** random.uniform(-2, 3)
    npass = random.randint(1, 10)
    d = 10 ** random.uniform(-3, 0)
    seq = []
    for k in range(npass):
        d *= 10 ** random.uniform(-3, 0.5)
        seq.append((d, g0 * 10 ** random.uniform(-9, 0)))
    e = 10 ** random.uniform(-9, 1)
    GD.GUARD["theta_clause"] = True
    a, ra = drive(GUARDED, g0, seq, e)
    GD.GUARD["theta_clause"] = False
    b, rb = drive(GUARDED, g0, seq, e)
    n_eq += a == b and ra.refusals == rb.refusals
check("amended guard identical to the combined form on %d random sequences" % N, n_eq == N, "%d/%d" % (n_eq, N))

# (5) ruling 1
try:
    GD.e1_items("heater", (1, 2, 3, 5))
    ok = False
except ValueError:
    ok = True
check("item 2 with E1 raises", ok)
check("heater default items with E1 = (1, 3, 5)", GD.e1_items("heater") == (1, 3, 5))
check("flow default items with E1 = (1,)", GD.e1_items("flow") == (1,))
check("explicit override allows item 2", GD.e1_items("heater", (1, 2, 3, 5), allow_item2=True) == (1, 2, 3, 5))

# install() swaps F.E1Rule and rule_factory builds the guarded rule
GD.install(F, "H1")
st = FakeSt(1.0)
F.CUR["st"] = st
r = F.rule_factory(1.0)
F.CUR["st"] = None
check("install: F.rule_factory now builds the guarded rule", type(r).__name__ == "E1GuardRule" and r.guard_c == 1e-3)
GD.install(F, "B2")
check("install twice does not double-wrap; c follows the case", F.E1Rule.__mro__[1] is PLAIN and GD.GUARD["c"] == 1e-2)

exec(open(os.path.join(HERE, "test_e25_band.py"), encoding="utf-8").read())   # Ruling A band checks, same harness

print("\nRESULT:", "ALL PASS" if not fails else "FAIL: %s" % fails)
sys.exit(1 if fails else 0)
