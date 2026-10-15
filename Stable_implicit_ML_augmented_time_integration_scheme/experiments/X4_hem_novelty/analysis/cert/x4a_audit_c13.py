import sys, runpy, os
from fractions import Fraction as Fr
SRC = r"C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\experiments\X4_hem_novelty\inputs\bundle_v4\zip_novelty_calculations_3"
sys.path.insert(0, SRC)
import numpy as np
from c12_sumstab_exact import build, bp_div_1mc, bp_eval, bp_deg, bp_coeff_c
from c11_sumstab_setup import locus_roots
from hem_coefficients import E_LOCKED
from exact_hem import pev
d = build(E_LOCKED); H, M, num = d['H'], d['M'], d['num']
q1, r1 = bp_div_1mc(H); q2, r2 = bp_div_1mc(q1)
print("deg_c H, q1, q2:", bp_deg(H)[0], bp_deg(q1)[0], bp_deg(q2)[0])
nz = lambda r: (r if isinstance(r, dict) else r)
print("remainder of H/(1-c):", r1 if not isinstance(r1, dict) else {k: float(v) for k, v in r1.items()} if r1 else 0)
print("remainder of q1/(1-c) (discarded by c13):", ({k: float(v) for k, v in r2.items()} if isinstance(r2, dict) else r2))
numf = {k: [float(v) for v in vv] for k, vv in num.items()}
rng = np.random.default_rng(1)
w2 = w3 = 0; a2 = a3 = 0; worstnz = 0
for _ in range(2000):
    x = -rng.exponential(30); th = rng.uniform(0.01, 2*np.pi-0.01)
    s1, s2 = locus_roots(E_LOCKED, numf, x, th)
    Mv = float(pev(M, Fr(x))); c = np.cos(th)
    lhs = Mv**3 * s1.real * s2.real * abs(s1 + np.conj(s2))**2
    G = (1-c) * float(bp_eval(H, Fr(c), Fr(x)))                  # G = (1-c) H exactly by construction
    rhs2 = (1-c)**2 * float(bp_eval(q1, Fr(c), Fr(x)))           # doc: G = (1-c)^2 K, K = H/(1-c)
    rhs3 = (1-c)**3 * float(bp_eval(q2, Fr(c), Fr(x)))           # c13: (1-c)^3 K'
    sc = max(abs(lhs), 1e-300)
    w2 = max(w2, abs(lhs-rhs2)/sc); w3 = max(w3, abs(lhs-rhs3)/sc)
    a2 = max(a2, abs(lhs-rhs2)); a3 = max(a3, abs(lhs-rhs3)); worstnz = max(worstnz, abs(lhs-G)/sc)
print("rel err vs lhs:  G=(1-c)H: %.2e   (1-c)^2*q1: %.2e   (1-c)^3*q2 [c13]: %.2e" % (worstnz, w2, w3))
print("abs err:          (1-c)^2*q1: %.2e   (1-c)^3*q2 [c13]: %.2e" % (a2, a3))
