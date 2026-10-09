"""E6 §2.7: independent symbolic re-derivation of the rational weights (sympy, 40 digits).

Derivation (spec §2.7):
  exact psi_m(x) = int_0^1 e^{theta x} theta^m/m! dtheta;   weight of N^(m)(t_{n+1}) = (-1)^m dt^{m+1} psi_m
  Hermite rungs (FD - true): N2 err -(1/6)dt^2 N4, N3 err -(3/4) dt N4 (verified symbolically below)
  P_m = Taylor_{4-m}(E*psi_m), P = Taylor_4(E*e^x), E=(1-gamma x)^5, gamma: [x^5](E e^x)=0.
Writes e6_weights.json (coefficients as 30-digit strings) and exits non-zero on any table mismatch > 1e-12.
"""
import json, sys, os
import sympy as sp

DIG = 40
x, s, h, th = sp.symbols('x s h theta')
a = sp.symbols('a0:5')

# --- Hermite rung check (fit through N_{n+1}, Ndot, N_n, N_{n-1}) with a quartic truth
N = lambda t: sum(a[k] * t**k / sp.factorial(k) for k in range(5))
Nn, Nm1 = N(-h), N(-2*h)
N2 = (-sp.Rational(7, 2)*a[0] + 4*Nn - sp.Rational(1, 2)*Nm1)/h**2 + 3*a[1]/h
N3 = (-sp.Rational(9, 2)*a[0] + 6*Nn - sp.Rational(3, 2)*Nm1)/h**3 + 3*a[1]/h**2
e2 = sp.simplify(sp.expand(N2 - a[2])); e3 = sp.simplify(sp.expand(N3 - a[3]))
assert sp.simplify(e2 + sp.Rational(1, 6)*h**2*a[4]) == 0, e2
assert sp.simplify(e3 + sp.Rational(3, 4)*h*a[4]) == 0, e3

# --- gamma: degree-5 coefficient of (1-g x)^5 e^x vanishes; pick the root 0.278...
g = sp.symbols('g')
c5 = sp.expand(sp.series((1 - g*x)**5*sp.exp(x), x, 0, 6).removeO()).coeff(x, 5)
roots = [sp.nsimplify(r) for r in sp.Poly(c5, g).nroots(n=DIG)]
gam = [r for r in sp.Poly(c5, g).nroots(n=DIG) if abs(sp.re(r) - 0.2780538411364523) < 1e-12 and abs(sp.im(r)) < 1e-30]
assert len(gam) == 1, sp.Poly(c5, g).nroots(n=20)
gamma = sp.re(gam[0])
E = sp.expand((1 - gamma*x)**5)

def psi(m):
    return sp.integrate(sp.exp(th*x)*th**m/sp.factorial(m), (th, 0, 1))

def taylor(expr, deg):
    ser = sp.series(expr, x, 0, deg + 1).removeO()
    return sp.Poly(sp.expand(ser), x)

P = taylor(E*sp.exp(x), 4)
Pm = {m: taylor(E*psi(m), 4 - m) for m in range(5)}
R = sp.Rational
EW = {
    'Wnp1': Pm[0] - R(7, 2)*Pm[2] + R(9, 2)*Pm[3],
    'Wn':   4*Pm[2] - 6*Pm[3],
    'Wnm1': -R(1, 2)*Pm[2] + R(3, 2)*Pm[3],
    'Wd':   -Pm[1] + 3*Pm[2] - 3*Pm[3],
    'W4':   Pm[4] + R(1, 6)*Pm[2] - R(3, 4)*Pm[3],
}
def coeffs(p):
    c = p.all_coeffs()[::-1]
    return [sp.N(ci, DIG) for ci in c]

TABLE = {
 'E':    [1, -1.390269205682, 0.7731393857074, -0.2149743759298, 0.02988722548660, -0.001662051569492],
 'P':    [1, -0.3902692056823, -0.1171298199749, 0.02969707360308, 0.01143767479676],
 'Wnp1': [29/48, -0.6274543117664, 0.2269162520229, -0.01844955068984, 0.001662051569492],
 'Wn':   [5/12, -0.2792788357009, 0.02029165429711],
 'Wnm1': [-1/48, 0.01646394178505, -0.002536456787138],
 'Wd':   [-1/8, 0.1154503173769, -0.03292788357009, -0.009775623227265],
 'W4':   [7/1440, 0.0006606569641745, 0.0008454855957127],
}
out = {'gamma': str(sp.N(gamma, DIG)), 'coeffs': {}}
derived = {'E': coeffs(sp.Poly(E, x)), 'P': coeffs(P)}
derived.update({k: coeffs(v) for k, v in EW.items()})
worst = 0.0; ok = True
for k, tab in TABLE.items():
    d = derived[k]
    # strip trailing exact zeros
    while len(d) > len(tab) and abs(d[-1]) < 1e-35: d = d[:-1]
    if len(d) != len(tab):
        print('DEGREE MISMATCH', k, len(d), len(tab)); ok = False; continue
    for i, (di, ti) in enumerate(zip(d, tab)):
        # table gives 13 significant digits; compare to 12 significant digits
        rel = abs(float(di) - ti)/max(abs(ti), 1e-300)
        worst = max(worst, rel)
        flag = 'OK' if rel < 5e-12 else 'MISMATCH'
        if flag != 'OK': ok = False
        print(f'{k:5s} x^{i}: derived {sp.N(di, 30)}  table {ti!r}  rel {rel:.2e} {flag}')
    out['coeffs'][k] = [str(sp.N(di, 30)) for di in d]
print('gamma =', out['gamma'])
print('worst relative difference vs table:', f'{worst:.3e}')
# L=0 checks
l0 = {k: derived[k][0] for k in EW}
print('L=0 weights:', {k: str(sp.nsimplify(sp.N(v, 30), rational=True, tolerance=1e-25)) for k, v in l0.items()})
assert abs(l0['Wnp1'] + l0['Wn'] + l0['Wnm1'] - 1) < 1e-30
out['worst_rel_vs_table'] = worst; out['pass'] = ok
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, 'e6_weights.json'), 'w', newline='\n') as f:
    json.dump(out, f, indent=1)
    f.write(chr(10))
print('PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
