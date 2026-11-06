"""ol_toy1d.py -- order-loss investigation, hypothesis H1 on the laptop (numpy, no jax, no JAX-Fluids, one process).

The 3-D three-step scheme (integrators/scheme/rhem3.py) is driven through its problem interface by the 1-D HOI
Burgers-conduction equation F3 (smooth case; the same adapter as integrators/tests/test_rhem3_id1d.py) with the rule
sets the 3-D jobs use:
  g10      rules 'g7' + preset 'g10' (FD J.f, quintic predictor, inexact + warm solves, action-free estimate, ...)
  order    the order-arm setting of jobs 27859760 / 27911326 probes (g7 + every g10 switch except FD J.f / inexact,
           tight 1e-12 stops, theta 0.001)  = hfa ff_A2 without the net
  member   'order' with the one-step member alone (member_only, schedule 'whole')
  L0       'order' with L = 0 (L_mode 'zero')
each from the 1-D practical start (ramp1d) and from the exact history (start_exact, Radau reference levels), march3 to
T = 0.48 at h = 0.04 / 0.02 / 0.01; error vs the Radau reference.  The 1-D code itself (HOI rhem3, g7 default rules,
practical start) on the same cells is the comparator.  Prints one line per (arm, start, h) and the observed orders.
    python -B -I experiments/S5_3d/order_loss/code/ol_toy1d.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, SIROOT)
sys.path.insert(0, os.path.join(SIROOT, "integrators", "tests"))
import test_rhem3_id1d as T  # noqa: E402  (Prob1D, _L1, _hoi)
from integrators.scheme import rhem3 as P3, march3 as M3  # noqa: E402


class _L1w(T._L1):
    """the dense L of the toy with the warm / tolerance entry points of rhs/jaxfluids_heat.L3D (exact dense solves)"""

    def solve_x0(self, g, v, dt, x0=None):
        return self.solve(g, v, dt)

    def solve_tx(self, g, v, dt, tol, x0=None, warm=False):
        return self.solve(g, v, dt)


class ProbW(T.Prob1D):
    def Lmake(self, u):
        return _L1w(self, np.asarray(self.as_dense(self.eq.L(self._np(u)))))


TIGHT = {"start_tol": 1.0e-12, "piece_floor": 1.0e-12, "piece_abs_tol": 1.0e-12, "newton_tol": 1.0e-12,
         "theta": 1.0e-3, "piece_theta": 1.0e-3, "piece_eref": "capped", "piece_stop_cap": 1.0e-7}
G10_NOFD = {k: v for k, v in P3.PRESETS["g10"].items() if k not in ("jf", "inexact")}
ARMS = {"g10": dict(rules="g7", preset="g10", fallback_schedule="halves"),
        "order": dict(dict(rules="g7", fallback_schedule="halves", **G10_NOFD), **TIGHT),
        "member": dict(dict(rules="g7", **G10_NOFD), **dict(TIGHT, member_only="on", fallback_schedule="whole",
                                                           piece_halve="off")),
        "L0": dict(dict(rules="g7", fallback_schedule="halves", **G10_NOFD), **dict(TIGHT, L_mode="zero"))}
CELL = ("F3", dict(M=32, case="smooth", mean=1.4, amp=0.45, kappa0=0.15, n_exp=3.0))
TEND = 0.48
HS = (0.04, 0.02, 0.01)


def run_3d(eq, as_dense, arm, start, h):
    sch = P3.RHEM3(ProbW(eq, as_dense), **dict(ARMS[arm], start_exact="on" if start == "exact" else "off"))
    sch.exact_start_fn = lambda t0, dt: (np.array(eq.ref_at(t0 + dt)), np.array(eq.ref_at(t0 + 2 * dt)))
    res = M3.march(sch, np.array(eq.u0()), 0.0, h, TEND, start="ramp1d")
    nfb = sch.cnt.d.get("n_subfb", 0)
    return res, nfb


def run_hoi(H3, DE, eq, h):
    s = H3(eq, backend=DE)
    s.hist = s.practical_start(0.0, np.array(eq.u0()), h)
    s.dt = h
    t = s.hist[-1][0]
    while t < TEND - 0.5 * h:
        u = s.step(t, h)
        t = t + h
        s.hist = (list(s.hist) + [(t, u)])[-3:]
    return np.array(s.hist[-1][1]), t


def order(es, hs):
    return [math.log(es[i] / es[i + 1]) / math.log(hs[i] / hs[i + 1]) for i in range(len(es) - 1)]


def main():
    H3, DE, FAM, as_dense = T._hoi()
    eq = FAM[CELL[0]](**CELL[1])
    uT = np.array(eq.ref_at(TEND))
    nr = float(np.linalg.norm(uT))
    out = {}
    es = []
    for h in HS:
        u, t = run_hoi(H3, DE, eq, h)
        es.append(float(np.linalg.norm(u - uT)) / nr)
        print("1-D code (HOI rhem3, default g7 rules, practical start) h %.3f  t %.6f  err %.3e" % (h, t, es[-1]))
    out["1-D code"] = es
    for arm in ARMS:
        for start in ("ramp1d", "exact"):
            es = []
            for h in HS:
                res, nfb = run_3d(eq, as_dense, arm, start, h)
                e = float(np.linalg.norm(np.asarray(res["u"]) - uT)) / nr
                es.append(e)
                print("3-D code %-6s start %-6s h %.3f  status %s  t %.6f  fallbacks %d  err %.3e"
                      % (arm, start, h, res["status"], res["t"], nfb, e))
            out["3-D %s %s" % (arm, start)] = es
    print("\nobserved orders (h 0.04 -> 0.02, 0.02 -> 0.01):")
    for k, es in out.items():
        print("  %-24s %s" % (k, ", ".join("%.2f" % p for p in order(es, HS))))
    return out


if __name__ == "__main__":
    main()
