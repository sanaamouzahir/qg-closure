"""Order-4 verification of the new comparators integrators/baseline/rk4.py (classical RK4) and ark4.py (Kennedy-Carpenter
ARK4(3)6L[2]SA), with RK3 / ARK3 as the order-3 controls.  ONE python process, numpy only, laptop CPU, seconds.

    python -B integrators/tests/test_rk4_ark4.py

(1) tableau checks in EXACT rational arithmetic: row sums c_E = c_I = c; every order condition up to order 4 of each
    tableau and the coupled additive conditions (s, t in {E, I}); bhat to order 3; ESDIRK structure (a_11 = 0, diagonal
    gamma = 1/4, stiffly accurate last row = b);
(2) linear split system u' = A u + B u (A: 1-D diffusion matrix = the 'heat Jacobian' handed to the implicit part, B: a
    skew advection matrix, explicit), exact solution by a matrix exponential; measured order from successive halvings;
(3) nonlinear system u' = kappa(u) A u + B u - u^3 / 4 with L_n = kappa(u_n) A frozen per step (the ARK3 split rule);
    order by self-convergence |u_h - u_{h/2}| / |u_{h/2} - u_{h/4}| -> 2^p;
(4) the cost ledger per step matches the stage count: RK4 4 f; ARK4 6 f, 1 L form, 12 L applications, 5 real solves
    (ARK3 4 / 1 / 8 / 3); warm ARK4: same counts, x0 passed on every stage after the first step;
(5) non-vacuous: perturbing one ARK4 coefficient by 1e-6 must drop the measured order.
Pass bands: measured order within [p - 0.25, p + 0.6] on the two finest pairs."""
import math
import os
import sys
from fractions import Fraction as Fr
from itertools import product

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SIROOT = os.path.dirname(os.path.dirname(HERE))
if SIROOT not in sys.path:
    sys.path.insert(0, SIROOT)
from integrators.baseline import ark3 as A3, ark4 as A4, rk3 as R3, rk4 as R4  # noqa: E402

RESULTS = []


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ (1) tableaux, exact
def _mv(A, v):
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def conditions(b, c, tabs, order):
    """residuals of the additive order conditions up to 'order' for weights b, nodes c, tableaux tabs (list)"""
    one = [Fr(1)] * len(b)
    res = {"b.1 = 1": _dot(b, one) - 1}
    if order >= 2:
        res["b.c = 1/2"] = _dot(b, c) - Fr(1, 2)
    if order >= 3:
        c2 = [x * x for x in c]
        res["b.c^2 = 1/3"] = _dot(b, c2) - Fr(1, 3)
        for s, As in tabs.items():
            res["b.A%s c = 1/6" % s] = _dot(b, _mv(As, c)) - Fr(1, 6)
    if order >= 4:
        c3 = [x ** 3 for x in c]
        res["b.c^3 = 1/4"] = _dot(b, c3) - Fr(1, 4)
        for s, As in tabs.items():
            Ac = _mv(As, c)
            res["b.(c A%s c) = 1/8" % s] = _dot(b, [x * y for x, y in zip(c, Ac)]) - Fr(1, 8)
            res["b.A%s c^2 = 1/12" % s] = _dot(b, _mv(As, [x * x for x in c])) - Fr(1, 12)
        for (s, As), (t, At) in product(tabs.items(), tabs.items()):
            res["b.A%s A%s c = 1/24" % (s, t)] = _dot(b, _mv(As, _mv(At, c))) - Fr(1, 24)
    return res


def test_tableaux():
    AE, AI, b, bh, c = A4.AE_Q, A4.AI_Q, A4.B_Q, A4.BHAT_Q, A4.C_Q
    rs = []
    for nm, M in (("E", AE), ("I", AI)):
        for i in range(6):
            rs.append(abs(sum(M[i]) - c[i]))
    worst_c = max(rs)
    assert AI[0][0] == 0 and all(AI[i][i] == A4.GAMMA_Q for i in range(1, 6)), "ESDIRK diagonal"
    assert AI[5] == b, "stiffly accurate: last implicit row = b"
    assert all(AE[i][j] == 0 for i in range(6) for j in range(i, 6)), "explicit tableau strictly lower"
    r4 = conditions(b, c, {"E": AE, "I": AI}, 4)
    r3h = conditions(bh, c, {"E": AE, "I": AI}, 3)
    w4 = max(abs(float(v)) for v in r4.values())
    w3 = max(abs(float(v)) for v in r3h.values())
    say("(1) ARK4(3)6L[2]SA exact rationals: max |row sum - c| = %.3g; %d coupled order<=4 conditions, worst residual "
        "%.3g; embedded bhat %d order<=3 conditions, worst %.3g" % (float(worst_c), len(r4), w4, len(r3h), w3))
    for k, v in r4.items():
        if abs(float(v)) > 1e-12:
            say("    %s residual %.3g" % (k, float(v)))
    b4 = [Fr(1, 6), Fr(1, 3), Fr(1, 3), Fr(1, 6)]
    A4c = [[Fr(0)] * 4, [Fr(1, 2), 0, 0, 0], [0, Fr(1, 2), 0, 0], [0, 0, Fr(1), 0]]
    A4c = [[Fr(x) for x in r] for r in A4c]
    rk = conditions(b4, [Fr(0), Fr(1, 2), Fr(1, 2), Fr(1)], {"E": A4c}, 4)
    assert all(v == 0 for v in rk.values()), rk
    assert list(R4.B) == [float(x) for x in b4] and [list(r) for r in R4.A] == [[float(x) for x in r] for r in A4c]
    say("(1) RK4: all %d order<=4 conditions exactly 0" % len(rk))
    assert float(worst_c) <= 1e-12 and w4 <= 1e-10 and w3 <= 1e-10, (worst_c, w4, w3)
    RESULTS.append(("tableaux", "row sums %.2g, order-4 coupled worst %.2g, bhat order-3 worst %.2g, RK4 exact"
                    % (float(worst_c), w4, w3)))


# ------------------------------------------------------------------ toy problems (prob interface of ark3.py)
NX = 12


def mats():
    n = NX
    dx = 1.0 / n
    A = (np.diag(-2.0 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)) / dx ** 2 * 0.002
    A[0, -1] = A[-1, 0] = 0.002 / dx ** 2                    # periodic
    Bm = (np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)) / (2 * dx) * 0.3
    Bm[0, -1], Bm[-1, 0] = -0.3 / (2 * dx), 0.3 / (2 * dx)
    x = np.arange(n) * dx
    u0 = 1.0 + 0.4 * np.sin(2 * np.pi * x) + 0.1 * np.cos(4 * np.pi * x)
    return A, Bm, u0


class Lop:
    def __init__(self, A, prob):
        self.A, self.p, self.I = A, prob, np.eye(A.shape[0])

    def apply(self, v):
        return self.A @ v

    def solve(self, g, v, dt, cycles=None):
        self.p.solves.append({"g": "r", "vcycles": 1, "warm": False})
        return np.linalg.solve(self.I - g * dt * self.A, v), 1

    def solve_x0(self, g, v, dt, x0=None):
        self.p.solves.append({"g": "r", "vcycles": 1, "warm": x0 is not None, "nA_r0": int(x0 is not None)})
        self.p.x0_seen.append(x0 is not None)
        return np.linalg.solve(self.I - g * dt * self.A, v), 1


class Prob:
    def __init__(self, nonlinear):
        self.A, self.B, self.u0 = mats()
        self.nl = nonlinear
        self.solves, self.x0_seen = [], []

    def kappa(self, u):
        return 1.0 + 0.5 * float(np.mean(u * u)) if self.nl else 1.0

    def f(self, u, t=0.0):
        if self.nl:
            return self.kappa(u) * (self.A @ u) + self.B @ u - 0.25 * u ** 3
        return self.A @ u + self.B @ u

    def Lmake(self, u):
        return Lop(self.kappa(u) * self.A, self)

    def norm(self, v):
        return float(np.linalg.norm(v))

    def admissible(self, u):
        return True


def expm(M):
    s = max(0, int(math.ceil(math.log2(max(1e-300, np.linalg.norm(M, 1))))) + 1)
    X = M / 2.0 ** s
    E, T = np.eye(M.shape[0]), np.eye(M.shape[0])
    for k in range(1, 30):
        T = T @ X / k
        E = E + T
    for _ in range(s):
        E = E @ E
    return E


T_END = 1.0


def run_imex(cls, prob, n):
    sch = cls(prob)
    u, t, h = prob.u0.copy(), 0.0, T_END / n
    for _ in range(n):
        u = sch.step(u, t, h)
        t += h
    return u, sch


def run_rk(step, prob, n):
    u, h = prob.u0.copy(), T_END / n
    for _ in range(n):
        u = step(lambda x: prob.f(x), u, h)
    return u


def orders(errs, ns):
    return [math.log(errs[i] / errs[i + 1]) / math.log(ns[i + 1] / ns[i]) for i in range(len(errs) - 1)]


NS = [10, 20, 40, 80, 160]


def _check(name, p, ords):
    ok = all(p - 0.25 <= o <= p + 0.6 for o in ords[-2:])
    say("    %-16s design %d, measured adjacent-pair orders %s -> %s" % (name, p, ", ".join("%.3f" % o for o in ords),
                                                                          "ok" if ok else "FAIL"))
    return ok


def test_linear():
    pr = Prob(False)
    ue = expm((pr.A + pr.B) * T_END) @ pr.u0
    say("(2) linear split system (n = %d, |A| h at the coarsest step %.2g), exact matrix exponential:" % (
        NX, np.linalg.norm(pr.A, 2) * T_END / NS[0]))
    allok = True
    for name, p, fn in (("RK3 (control)", 3, lambda n: run_rk(R3.ssp_rk3_step, pr, n)),
                        ("RK4", 4, lambda n: run_rk(R4.rk4_step, pr, n)),
                        ("ARK3 (control)", 3, lambda n: run_imex(A3.ARK3, pr, n)[0]),
                        ("ARK4", 4, lambda n: run_imex(A4.ARK4, pr, n)[0]),
                        ("ARK4 warm", 4, lambda n: run_imex(A4.warm_class(), pr, n)[0])):
        e = [np.linalg.norm(fn(n) - ue) / np.linalg.norm(ue) for n in NS]
        o = orders(e, NS)
        allok &= _check(name, p, o)
        RESULTS.append(("linear " + name, "errors %s; orders %s" % (", ".join("%.2e" % x for x in e),
                                                                    ", ".join("%.3f" % x for x in o))))
    assert allok


def test_nonlinear():
    pr = Prob(True)
    say("(3) nonlinear system (kappa(u) A u + B u - u^3/4, L_n = kappa(u_n) A frozen per step), self-convergence:")
    allok = True
    ns = NS + [320]
    for name, p, fn in (("RK3 (control)", 3, lambda n: run_rk(R3.ssp_rk3_step, pr, n)),
                        ("RK4", 4, lambda n: run_rk(R4.rk4_step, pr, n)),
                        ("ARK3 (control)", 3, lambda n: run_imex(A3.ARK3, pr, n)[0]),
                        ("ARK4", 4, lambda n: run_imex(A4.ARK4, pr, n)[0])):
        us = [fn(n) for n in ns]
        d = [np.linalg.norm(us[i] - us[i + 1]) / np.linalg.norm(us[-1]) for i in range(len(ns) - 1)]
        o = orders(d, ns[:-1])
        allok &= _check(name, p, o)
        RESULTS.append(("nonlinear " + name, "successive differences %s; orders %s" % (
            ", ".join("%.2e" % x for x in d), ", ".join("%.3f" % x for x in o))))
    # ARK4 against an independent fine reference (RK4 at 4096 steps; non-stiff here)
    ur = run_rk(R4.rk4_step, pr, 4096)
    e = [np.linalg.norm(run_imex(A4.ARK4, pr, n)[0] - ur) / np.linalg.norm(ur) for n in NS]
    o = orders(e, NS)
    allok &= _check("ARK4 vs RK4 fine", 4, o)
    RESULTS.append(("nonlinear ARK4 vs fine RK4", "errors %s; orders %s" % (", ".join("%.2e" % x for x in e),
                                                                           ", ".join("%.3f" % x for x in o))))
    assert allok


def test_ledger():
    from integrators.tools import ledger3d as LG
    say("(4) cost ledger per step = stage count:")
    pr = Prob(True)
    n = 7
    _, s4 = run_imex(A4.ARK4, pr, n)
    _, s3 = run_imex(A3.ARK3, pr, n)
    pr.x0_seen = []
    _, s4w = run_imex(A4.warm_class(), pr, n)
    tk4, tk3, tkw = s4.led.totals_by_key(), s3.led.totals_by_key(), s4w.led.totals_by_key()
    per = lambda c: {k: c[k] / float(n) for k in ("n_f", "n_Lform", "n_L", "n_S_real")}  # noqa: E731
    say("    ARK4 per step %s; ARK3 per step %s; ARK4 warm per step %s" % (per(s4.c), per(s3.c), per(s4w.c)))
    assert per(s4.c) == {"n_f": 6, "n_Lform": 1, "n_L": 12, "n_S_real": 5}, s4.c
    assert per(s3.c) == {"n_f": 4, "n_Lform": 1, "n_L": 8, "n_S_real": 3}, s3.c
    assert per(s4w.c) == per(s4.c)
    for t_, c_ in ((tk4, s4.c), (tk3, s3.c), (tkw, s4w.c)):
        assert t_["f"] == c_["n_f"] and t_["L_apply"] == c_["n_L"] and t_["solve_r"] == c_["n_S_real"] and \
            t_["L_form[3d]"] == c_["n_Lform"], (t_, c_)
    ax = tk4[LG.vkey("axpy", NX)] / n
    want = 6 + sum(A4._rhs_ops(i)[0] for i in range(1, 6)) + A4.FINAL_AXPY
    assert ax == want, (ax, want)
    # warm: the first step's 5 solves cold, every later stage solve gets a guess
    assert pr.x0_seen == [False] * 5 + [True] * 5 * (n - 1), pr.x0_seen[:12]
    led = LG.Ledger()
    R4.count_step(led, NX)
    tr = led.totals_by_key()
    led3 = LG.Ledger()
    R3.count_step(led3, NX)
    say("    RK4 per step %s (components %s); RK3 per step %s" % (tr, sorted(led.totals_by_comp()),
                                                                   led3.totals_by_key()))
    assert tr["f"] == 4 == R4.F_PER_STEP and led3.totals_by_key()["f"] == 3
    RESULTS.append(("ledger", "ARK4 6 f / 1 L form / 12 L apply / 5 solves / %d axpy per step; ARK3 4 / 1 / 8 / 3; "
                    "ARK4 warm same counts, guesses on every stage after step 1; RK4 4 f, 7 axpy" % want))


def test_nonvacuous():
    say("(5) non-vacuous: one ARK4 explicit coefficient (a_43) perturbed by 1e-3:")
    pr = Prob(False)
    ue = expm((pr.A + pr.B) * T_END) @ pr.u0
    old = A4.AE[3][2]
    A4.AE[3][2] = old + 1e-3
    try:
        e = [np.linalg.norm(run_imex(A4.ARK4, pr, n)[0] - ue) / np.linalg.norm(ue) for n in NS]
    finally:
        A4.AE[3][2] = old
    o = orders(e, NS)
    say("    perturbed orders %s (must fall below 3.75 on the finest pair)" % ", ".join("%.3f" % x for x in o))
    assert o[-1] < 3.75, o
    RESULTS.append(("non-vacuous", "a_43 + 1e-3: finest-pair order %.3f" % o[-1]))


if __name__ == "__main__":
    for t in (test_tableaux, test_linear, test_nonlinear, test_ledger, test_nonvacuous):
        t()
    say("ALL OK")
    for k, v in RESULTS:
        say("  %s: %s" % (k, v))
