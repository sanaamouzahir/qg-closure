"""X4 (d) addendum: sign of |zeta(iy)| - 1 at z_L = 0 near y -> 0 with EXACT x = 0 weights (29/48, 5/12, -1/48, -1/8)
versus the float64-rounded coefficients. Decides whether the 1e-24-level excess seen in x4_d_stability is real.
Also the series: |zeta(iy)|^2 - 1 = c6 y^6 + ... (exact rational c6 by sympy). Run: python -I x4_d_origin_exact.py"""
import json, os, sys
import mpmath as mp
import sympy as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_exact as X
mp.mp.dps = 80
S = json.load(open(os.path.join(X.NUM, "coef", "rHEM2_locked_E_numerators_v1.json")))
EX = {"W1": mp.mpf(29) / 48, "W0": mp.mpf(5) / 12, "Wm": -mp.mpf(1) / 48, "Wd": -mp.mpf(1) / 8}
FL = {k: mp.mpf(S[k][0]) for k in EX}
def rho(W, y):
    z = mp.mpc(0, y)
    a = 1 - z * W["W1"] - z * z * W["Wd"]; b = -(1 + z * W["W0"]); c = -z * W["Wm"]
    d = mp.sqrt(b * b - 4 * a * c)
    return max(abs((-b + d) / (2 * a)), abs((-b - d) / (2 * a)))
out = {"exact": [], "float64": []}
for y in [1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1e4]:
    out["exact"].append((y, mp.nstr(rho(EX, y) - 1, 6)))
    out["float64"].append((y, mp.nstr(rho(FL, y) - 1, 6)))
out["float64_minus_exact_W0"] = {k: mp.nstr(FL[k] - EX[k], 5) for k in EX}
# exact series of |zeta(iy)|^2 - 1 for the principal root
y = sp.symbols('y', real=True); z = sp.I * y; zeta = sp.symbols('zeta')
W1, W0, Wm, Wd = sp.Rational(29, 48), sp.Rational(5, 12), sp.Rational(-1, 48), sp.Rational(-1, 8)
a = 1 - z * W1 - z * z * Wd; b = -(1 + z * W0); c = -z * Wm
# principal root as series in y via fixed-point on zeta = 1 + ...
t = sp.symbols('t')
ser = 1
for _ in range(9):
    ser = sp.series(sp.expand(ser - (a * ser**2 + b * ser + c) / sp.diff(a * zeta**2 + b * zeta + c, zeta).subs(zeta, ser)), y, 0, 9).removeO()
mod2 = sp.series(sp.expand(ser * sp.conjugate(ser)), y, 0, 9).removeO()
out["principal_root_|zeta|^2-1_series"] = str(sp.nsimplify(sp.expand(mod2 - 1)))
json.dump(out, open(os.path.join(X.NUM, "out", "x4_d_origin_exact.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
