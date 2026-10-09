"""Laptop / login-node unit check of the E26 guard (CPU, no jax).  python test_e26_guard.py
Checks:
 (1) the amended guard |G_k| <= c|G0| ALONE is the default (theta clause off) and refuses |G| > c|G0|;
 (2) coordinator item 3 (2026-10-09): the E17 Taylor-Green 150 h_RK3 pattern -- E1's own test passes at |G|/|G0| = 4e-3
     and 3e-2 while the floor over the passes is > 1e-3 |G0| -- is REFUSED by the guard (c = 1e-3), and after the refusal
     the ruled fail-safe is evaluated in E1Rule's order: no floor yet -> the pass continues; floor registered and
     > 1e-3 |G0| -> the step FAILS (clause FAIL_floor_gt_1e-3); floor <= 1e-3 |G0| and |G| <= 10 floor -> floor accept;
 (3) with the guard satisfied the guarded rule is identical to e15_gpu.E1Rule on 2000 random sequences;
 (4) the tight diagnostic rule of E26 (accept only at 1e-10 |G0|) never accepts above 1e-10 and never fails by floor;
 (5) ruling 1 (item 2 + E1 raises)."""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(EXP, "E15_final_config_validation", "code"))
sys.path.insert(0, HERE)
import e15_gpu as F  # noqa: E402  (pure python at import)
import e26_guard as GD  # noqa: E402

PLAIN = F.E1Rule
GD.set_case("TGVr")
GUARDED = GD.make_guarded(PLAIN)


class FakeSt:
    def __init__(self, e_est):
        self.e = e_est
        self.e_hist = []
        self._e1_d = []
        self._e1_forced = set()

    def s2_eest(self):
        return self.e


def drive(cls, g0, seq, e_est, shat=None):
    st = FakeSt(e_est)
    r = cls(g0, st)
    if shat is not None:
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
    print("%-78s %s %s" % (name, "PASS" if cond else "FAIL", info))
    if not cond:
        fails.append(name)


# (1)
check("amended guard is the default (theta clause off)", GD.GUARD["theta_clause"] is False)
check("guard_ok ignores theta (rho = 1.5 with |G| <= c|G0| passes)", GD.guard_ok(1.5, 1e-4, 1.0, 1e-3)[0])
check("guard_ok refuses |G| = 2e-3 > c|G0| = 1e-3", not GD.guard_ok(0.1, 2e-3, 1.0, 1e-3)[0])
check("Taylor-Green family c = 1e-3", GD.GUARD["c"] == 1e-3)

# (2) E17 150 h-like: E1's own test passes (theta 0.1, s_hat tiny against a huge e_est) at |G|/|G0| = 4e-3
plain, _ = drive(PLAIN, 1.0, [(1.0, 5e-2), (0.1, 4e-3)], 1e30)
check("unguarded E1 ACCEPTS at |G|/|G0| = 4e-3 (the E17 bypass)", plain[-1] == (True, "E1"), plain)
b, rb = drive(GUARDED, 1.0, [(1.0, 5e-2), (0.1, 4e-3)], 1e30)
check("guard REFUSES the E1 acceptance at 4e-3 (no floor yet -> pass continues)", b == [(False, None), (False, None)]
      and rb.refusals == 1, (b, rb.refused))
# the next pass stalls (g >= 0.9 prev) at 3.9e-3: floor = 3.9e-3 > 1e-3 |G0| -> the fail-safe FAILS the step
b, rb = drive(GUARDED, 1.0, [(1.0, 5e-2), (0.1, 4e-3), (0.01, 3.9e-3)], 1e30)
check("after the refusal the fail-safe runs: floor 3.9e-3 > 1e-3 -> FAIL_floor_gt_1e-3",
      b[-1] == (True, "FAIL_floor_gt_1e-3") and rb.refusals == 2, (b, rb.refused))
plain, _ = drive(PLAIN, 1.0, [(1.0, 5e-2), (0.1, 3e-2)], 1e30)
b, rb = drive(GUARDED, 1.0, [(1.0, 5e-2), (0.1, 3e-2), (0.01, 2.9e-2)], 1e30)
check("3e-2 pattern: unguarded accepts, guarded refuses then fails on the floor (2.9e-2 > 1e-3)",
      plain[-1] == (True, "E1") and b[-1] == (True, "FAIL_floor_gt_1e-3"), (plain, b))
# a refused pass where the floor is <= 1e-3 |G0|: the ruled floor clause decides (10 x floor), unchanged by the guard
b, rb = drive(GUARDED, 1.0, [(1.0, 9e-4), (0.5, 8.5e-4)], 1e30, shat=lambda: (0.5, 0.0))
check("refused at 8.5e-4? no: 8.5e-4 <= c -> E1 accepts", b[-1] == (True, "E1"), b)
b, rb = drive(GUARDED, 1.0, [(1.0, 2e-3), (0.5, 1.95e-3)], 1e30, shat=lambda: (0.5, 0.0))
check("refused at 1.95e-3 with floor 1.95e-3 > 1e-3 -> FAIL (fail-safe evaluated whenever E1 is refused)",
      b[-1] == (True, "FAIL_floor_gt_1e-3") and rb.refusals == 1, b)

# (3)
random.seed(26)
N, n_same = 2000, 0
for t in range(N):
    g0 = 10 ** random.uniform(-2, 3)
    d = 10 ** random.uniform(-3, 0)
    seq = []
    for k in range(random.randint(1, 10)):
        d *= 10 ** random.uniform(-3, 0.3)
        seq.append((d, g0 * 10 ** random.uniform(-9, -3)))
    e = 10 ** random.uniform(-9, -1)
    a, _ = drive(PLAIN, g0, seq, e)
    b, rb = drive(GUARDED, g0, seq, e)
    n_same += a == b and rb.refusals == 0
check("guard satisfied: identical to E1Rule on %d random sequences" % N, n_same == N, "%d/%d" % (n_same, N))

# (4) the tight diagnostic rule (defined in e26_gpu, pure python part)
sys.path.insert(0, HERE)
import importlib  # noqa: E402
os.environ.setdefault("E26_RES", os.path.join(HERE, "_test_res_unused"))
T = importlib.import_module("e26_gpu").make_tight_rule(PLAIN)
b, rt = drive(T, 1.0, [(1.0, 1e-3), (0.1, 1e-6), (0.01, 9e-7), (1e-3, 2e-10), (1e-4, 9e-11)], 1e30)
check("tight rule: no acceptance above 1e-10 |G0| (E1 / 1e-6 / floor ignored), accepts at 9e-11",
      b == [(False, None)] * 4 + [(True, "S0_rel1e-10_diag")], b)
check("tight rule: rel = 1e-10 (StepR threshold), fac = 0", rt.rel == 1e-10 and rt.fac == 0.0)

# (5)
try:
    GD.e1_items("heater", (1, 2, 3, 5))
    ok = False
except ValueError:
    ok = True
check("item 2 with E1 raises", ok)
check("heater default items with E1 = (1, 3, 5)", GD.e1_items("heater") == (1, 3, 5))

print("\nRESULT:", "ALL PASS" if not fails else "FAIL: %s" % fails)
sys.exit(1 if fails else 0)
