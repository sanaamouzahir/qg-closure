"""test_eq_arms.py -- eq_arms switches (pure numpy).  python -B test_eq_arms.py"""
import math
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eq_arms as A  # noqa: E402

NF = [0]


def check(name, c):
    print("%s %s" % ("PASS" if c else "FAIL", name))
    if not c:
        NF[0] += 1


def main():
    check("one lever per arm (spec table: C = precision, D = placement)", all(len(A.changes(a)) == 1 for a in "BE") and A.changes("A") == [] and A.changes("D") == ["noharm_mu_factor", "single_fire"] and
          A.changes("C") == ["f64_scaled", "k_reweight"] and A.changes("F") == ["nn1"])
    check("gate A: k>=2, q in (0.4, 2.5], full only", A.gate_open("A", 2, 0.41) and not A.gate_open("A", 2, 0.4) and
          not A.gate_open("A", 1, 0.6) and A.gate_open("A", 3, 2.5) and not A.gate_open("A", 3, 2.6) and
          not A.gate_open("A", 3, 0.6, level="piece"))
    check("gate E: k>=1 on 0.4..0.8, else A", A.gate_open("E", 1, 0.6) and A.gate_open("E", 1, 0.4) and
          not A.gate_open("E", 1, 0.9) and A.gate_open("E", 2, 0.9) and not A.gate_open("E", 0, 0.6))
    e = np.array([1.0, 2.0, 4.0]); r = np.array([0.5, 1.0, 2.0])
    check("L_rho = mean log rho", abs(A.loss_rho(e, r) - math.log(0.5)) < 1e-15)
    check("calibrate", abs(A.calibrate(3.0, -0.5) * 0.5 - 3.0) < 1e-15)
    k = np.array([0, 1, 2, 2, 3, 4, 1, 2, 2, 2])
    w = A.pass_weights(k)
    check("pass weights: k>=3 half, mean 1", abs(w[k >= 3].sum() / w.sum() - 0.5) < 1e-12 and abs(w.mean() - 1) < 1e-12)
    x = np.full((2, 3), 1e-9); t = np.full((2, 3), 3e-9); dn = np.array([1e-9, 2e-9])
    x32, t32, s = A.scaled_f32(x, t, dn)
    check("scaled f32: O(1) and float32", x32.dtype == np.float32 and abs(x32[1, 0] - 0.5) < 1e-7 and abs(t32[0, 0] - 3) < 1e-6)
    lab = A.single_fire([0, 0, 0, 1, 1], [0.1, 0.5, 0.2, 0.01, 0.005], 0.02)
    check("single fire: argmax per attempt, none below c_n/c_p", list(lab) == [0, 1, 0, 0, 0])
    check("nn1 rule f >= 1/q", A.use_nn1(3.0, 0.34) and not A.use_nn1(2.0, 0.34) and not A.use_nn1(5, 1.2))
    a = dict(rho_by_qbin={"0.2-0.4": 1.8, "0.4-0.6": 1.0}, rho_k3=0.9, P_acc=-1.0)
    check("kill B / C / D / F / G", A.kill("B", dict(rho_by_qbin={"0.2-0.4": 1.9, "0.4-0.6": 1.1}), a)[0] and
          not A.kill("B", dict(rho_by_qbin={"0.2-0.4": 1.9, "0.4-0.6": 0.8}), a)[0] and
          A.kill("C", dict(rho_k3=0.95), a)[0] and A.kill("D", dict(P_acc=-1.0), a)[0] and
          not A.kill("E", dict(P_acc=0.2), a)[0] and A.kill("F", dict(f_median=1.2), a)[0] and
          not A.kill("G", dict(S_acc=0.9, S_acc_parents=[0.95, 0.93]), a)[0])
    check("rank by S_eq then S_acc, killed out", A.rank({"A": (1.2, 1.2), "B": (1.0, 0.99), "C": (1.0, 0.98),
                                                       "D": (0.8, 0.8)}, {"D": True}) == ["C", "B"])
    rng = np.random.default_rng(0)
    recs = []
    for kk in (1, 3, 6):
        us = rng.standard_normal(1000) + 1.0
        dk = 1e-3 * rng.standard_normal(1000)
        uk = us - dk - 10.0 ** (-2 - kk) * rng.standard_normal(1000)
        recs.append((kk, us, uk, dk))
    pa = A.precision_audit(recs)
    check("precision audit grows with pass index (smaller e)", pa[6]["median"] > pa[3]["median"] > pa[1]["median"] and
          pa[6]["median"] > 1e-2)
    print("test_eq_arms: %d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
