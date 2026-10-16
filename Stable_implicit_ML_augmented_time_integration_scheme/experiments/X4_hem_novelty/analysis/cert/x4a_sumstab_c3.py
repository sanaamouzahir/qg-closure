"""X4A 2026-10-16: Sanaa's order on sum-stability (spec C.3).
Either a witness (z_L, z_N) with Re(z_L + z_N) < 0 and max|zeta| > 1 + 1e-9 for the cubic denominator
E = [1, -11/16, 5/24, -1/32] (e = -1/32), or retire the '88.8 deg' sentence.

What this script does (independent of the certificate scripts):
 1. Exact rational strict-accuracy numerators (sympy) for: cubic e = -1/32, cubic lane point
    e = -0.032761268057629855 (as the exact rational of that double), locked degree-5 E (pe_pfloor, exact rationals
    of the stored doubles). Exactness identities checked to exact zero.
 2. Characteristic polynomial chi(zeta) = (E - zN W1 - zN (zL+zN) Wd) zeta^2 - (P + zN W0) zeta - zN Wm,
    all numerators evaluated at x = zL (same form as x4a_Dtriple_check.py, Lemma-1 cross-checked there).
 3. Adversarial search for the cubics: dense grid + random + Nelder-Mead local maximisation of max|zeta| over
    zL = r e^{i(pi - phi)}, phi in [0, 90] deg (incl. exactly 90 = imaginary axis), r in [1e-4, 1e6],
    s = zL + zN = -delta + i y, delta > 0. Top candidates re-evaluated in mpmath at 60 digits.
 4. Re-verification at 60 digits of the locked-E witnesses quoted in X4A sec. 17 / X4N (85 deg sum-stability,
    87 deg A-stability-in-zN, P/E alone beyond 88.8 deg).
Usage: python -I x4a_sumstab_c3.py
"""
import json, sys, time
from fractions import Fraction as Fr
import numpy as np
import sympy as sp
import mpmath as mp

mp.mp.dps = 60
x, t = sp.symbols('x t')
RNG = np.random.default_rng(20261016)


# ---------------------------------------------------------------- exact numerators
def numerators(E_coeffs, degs):
    """Strict accuracy (u = 1, t, t^2, t^3 for every x) + order 4 at x = 0, exact rationals."""
    unk = {q: [sp.Symbol(f'{q}{i}') for i in range(d + 1)] for q, d in degs.items()}
    poly = {q: sum(a * x ** i for i, a in enumerate(v)) for q, v in unk.items()}
    E = sum(sp.Rational(c) * x ** i for i, c in enumerate(E_coeffs))

    def resid(u):
        N = sp.diff(u, t) - x * u
        Nd = sp.diff(u, t, 2) - x * sp.diff(u, t)
        return sp.expand(E * u.subs(t, 1) - poly['W1'] * N.subs(t, 1) - poly['Wd'] * Nd.subs(t, 1)
                         - poly['P'] * u.subs(t, 0) - poly['W0'] * N.subs(t, 0) - poly['Wm'] * N.subs(t, -1))
    eqs = []
    for j in range(4):
        eqs += sp.Poly(resid(t ** j), x).all_coeffs()
    eqs.append(resid(t ** 4).subs(x, 0))
    syms = sum(unk.values(), [])
    sol = sp.solve(eqs, syms, dict=True)
    assert len(sol) == 1 and len(sol[0]) == len(syms), "numerators not unique"
    out = {q: sp.Poly(sp.expand(poly[q].subs(sol[0])), x) for q in poly}
    out['E'] = sp.Poly(E, x)
    # exactness identities, exact zero
    S = out['W1'] + out['W0'] + out['Wm']
    id0 = (out['E'] - out['P'] + sp.Poly(x, x) * S)
    id1 = (out['E'] - S + sp.Poly(x, x) * (out['W1'] - out['Wm'] + out['Wd']))
    assert id0.is_zero and id1.is_zero, "exactness identities fail"
    return out


def cubic_E(e):
    e = sp.Rational(e)
    return [1, -sp.Rational(1, 2) + 6 * e, sp.Rational(1, 12) - 4 * e, e]   # E_e = 1 - x/2 + x^2/12 + e x(x^2 - 4x + 6)


DEG3 = dict(P=2, W1=2, W0=1, Wm=0, Wd=1)
DEG5 = dict(P=4, W1=4, W0=3, Wm=2, Wd=3)
E_LOCKED = [1.0, -0.7006085568297601, 0.23240144373267047, -0.04743911428204897, 0.006357145324864983,
            -0.00047864309651467636]


class Scheme:
    def __init__(self, name, num):
        self.name = name
        self.num = num
        self.f = {q: np.array([float(c) for c in reversed(p.all_coeffs())]) for q, p in num.items()}
        self.m = {q: [mp.mpf(sp.Rational(c).p) / mp.mpf(sp.Rational(c).q) for c in reversed(p.all_coeffs())]
                  for q, p in num.items()}

    @staticmethod
    def _ev(c, z):
        r = 0 * z
        for v in reversed(c):
            r = r * z + v
        return r

    def rho_np(self, zL, zN):
        """vectorised float64 max root modulus"""
        f = {q: self._ev(c, zL) for q, c in self.f.items()}
        s = zL + zN
        a = f['E'] - zN * f['W1'] - zN * s * f['Wd']
        b = -(f['P'] + zN * f['W0'])
        c = -zN * f['Wm']
        d = np.sqrt(b * b - 4 * a * c + 0j)
        r1 = (-b + d) / (2 * a); r2 = (-b - d) / (2 * a)
        return np.maximum(np.abs(r1), np.abs(r2))

    def rho_mp(self, zL, zN):
        zL = mp.mpc(zL); zN = mp.mpc(zN)
        f = {q: self._ev(c, zL) for q, c in self.m.items()}
        s = zL + zN
        a = f['E'] - zN * f['W1'] - zN * s * f['Wd']
        b = -(f['P'] + zN * f['W0'])
        c = -zN * f['Wm']
        d = mp.sqrt(b * b - 4 * a * c)
        return max(abs((-b + d) / (2 * a)), abs((-b - d) / (2 * a)))


def zl_of(phi_deg, r):
    return r * np.exp(1j * np.radians(180.0 - phi_deg))   # arg(-zL) = -phi; conjugate symmetry covers +phi


# ---------------------------------------------------------------- adversarial search
def search(S, n_rand=400000, n_local=300):
    best = []
    # (a) structured grid on and near the imaginary axis and across the wedge
    phis = np.concatenate([np.linspace(0, 85, 18), np.linspace(85, 88, 13), np.linspace(88, 90, 41)])
    rs = np.logspace(-4, 6, 161)
    ys = np.concatenate([-np.logspace(-6, 7, 400), np.logspace(-6, 7, 400)])
    deltas = np.array([1e-12, 1e-9, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 1e3])
    R, Y = np.meshgrid(rs, ys, indexing='ij')
    gmax = -1.0; gpt = None
    for ph in phis:
        zL = zl_of(ph, R)
        for dl in deltas:
            rho = S.rho_np(zL, (-dl + 1j * Y) - zL)
            i = np.nanargmax(rho)
            if rho.flat[i] > gmax:
                gmax = float(rho.flat[i]); gpt = (float(ph), float(R.flat[i]), float(Y.flat[i]), dl)
            idx = np.argsort(np.nan_to_num(rho.ravel(), nan=-1))[-3:]
            best += [(float(rho.flat[j]), float(ph), float(R.flat[j]), float(Y.flat[j]), dl) for j in idx]
    ngrid = len(phis) * R.size * len(deltas)
    # (b) random interior points
    ph = RNG.uniform(0, 90, n_rand); ph[: n_rand // 4] = RNG.uniform(88, 90, n_rand // 4)
    r = 10 ** RNG.uniform(-4, 6, n_rand)
    sm = 10 ** RNG.uniform(-8, 6, n_rand); sa = RNG.uniform(np.pi / 2, 3 * np.pi / 2, n_rand)
    s = sm * np.exp(1j * sa)
    s = np.where(s.real < 0, s, -1e-15 + 1j * s.imag)
    zLr = zl_of(ph, r)
    rho = S.rho_np(zLr, s - zLr)
    idx = np.argsort(np.nan_to_num(rho, nan=-1))[-100:]
    best += [(float(rho[j]), float(ph[j]), float(r[j]), float(s[j].imag), float(-s[j].real)) for j in idx]
    if np.nanmax(rho) > gmax:
        j = int(np.nanargmax(rho)); gmax = float(rho[j]); gpt = (float(ph[j]), float(r[j]), float(s[j].imag), float(-s[j].real))
    # (c) local maximisation (Nelder-Mead), params (phi, log10 r, y, log10 delta), phi clipped to [0, 90]
    from scipy.optimize import minimize
    best.sort(key=lambda q: -q[0])
    seeds = best[:n_local]

    def obj(p):
        phi = min(90.0, max(0.0, p[0])); rr = 10 ** p[1]; dl = 10 ** p[3]
        zl = zl_of(phi, rr); zn = (-dl + 1j * p[2]) - zl
        v = S.rho_np(np.array([zl]), np.array([zn]))[0]
        return -v if np.isfinite(v) else 0.0
    loc = []
    for (_, phi, rr, yy, dl) in seeds:
        res = minimize(obj, [phi, np.log10(rr), yy, np.log10(max(dl, 1e-15))], method='Nelder-Mead',
                       options=dict(xatol=1e-12, fatol=1e-16, maxiter=4000))
        p = res.x; loc.append((-res.fun, min(90.0, max(0.0, p[0])), 10 ** p[1], p[2], 10 ** p[3]))
    loc.sort(key=lambda q: -q[0])
    # (d) 60-digit re-evaluation of the top local maxima
    top = []
    for (v, phi, rr, yy, dl) in loc[:20]:
        zl = mp.mpf(rr) * mp.expj(mp.radians(180 - mp.mpf(phi)))
        zn = mp.mpc(-dl, yy) - zl
        top.append(dict(rho_float=v, rho_mp=mp.nstr(S.rho_mp(zl, zn), 25), phi_deg=phi, r=rr, y=yy, delta=dl,
                        rho_minus_1_mp=mp.nstr(S.rho_mp(zl, zn) - 1, 6)))
    return dict(grid_points=int(ngrid), random_points=n_rand, local_runs=len(seeds),
                grid_random_max=gmax, grid_random_argmax=gpt, top_local_mp=top)


def axis_band_scan(S, n_phi=201, n_r=241, n_y=2001):
    """Sanaa-style: zL within 2 deg of the imaginary axis and on it, s on the line Re s = 0 (y != 0) and Re s = -1e-9."""
    phis = np.linspace(88, 90, n_phi); rs = np.logspace(-3, 5, n_r)
    ys = np.concatenate([-np.logspace(-5, 6, n_y // 2), np.logspace(-5, 6, n_y // 2)])
    out = {}
    for tag, dl in (('Re s = 0', 0.0), ('Re s = -1e-9', 1e-9)):
        mx = -1; arg = None
        for ph in phis:
            zl = zl_of(ph, rs)[:, None]
            rho = S.rho_np(zl, (-dl + 1j * ys)[None, :] - zl)
            i = np.nanargmax(rho)
            if rho.flat[i] > mx:
                a, b = np.unravel_index(i, rho.shape); mx = float(rho.flat[i]); arg = (float(ph), float(rs[a]), float(ys[b]))
        zl = mp.mpf(arg[1]) * mp.expj(mp.radians(180 - mp.mpf(arg[0])))
        out[tag] = dict(points=int(n_phi * n_r * len(ys)), max_float=mx, argmax_phi_r_y=arg,
                        max_mp=mp.nstr(S.rho_mp(zl, mp.mpc(-dl, arg[2]) - zl), 20))
    return out


def main():
    t0 = time.time()
    rep = {}
    e_lane = Fr(-0.032761268057629855)        # exact rational of the double
    schemes = {
        'cubic e=-1/32': Scheme('cubic e=-1/32', numerators(cubic_E(sp.Rational(-1, 32)), DEG3)),
        'cubic lane e=-0.0327613': Scheme('cubic lane', numerators(cubic_E(sp.Rational(e_lane.numerator, e_lane.denominator)), DEG3)),
        'locked deg5': Scheme('locked', numerators([sp.Rational(Fr(c).numerator, Fr(c).denominator) for c in E_LOCKED], DEG5)),
    }
    E3 = schemes['cubic e=-1/32'].num['E'].all_coeffs()[::-1]
    assert E3 == [1, sp.Rational(-11, 16), sp.Rational(5, 24), sp.Rational(-1, 32)], E3
    rep['cubic_E'] = [str(c) for c in E3]
    rep['cubic_P'] = [str(c) for c in schemes['cubic e=-1/32'].num['P'].all_coeffs()[::-1]]
    print('numerators built, exactness identities exact zero', flush=True)

    # sanity: theta = 0 root at s = 0, and |zeta| -> 1 from below as s -> 0 along Re s < 0
    S = schemes['cubic e=-1/32']
    zl = mp.mpf(4) * mp.expj(mp.radians(180 - 89.5))
    rep['approach_to_s0'] = {f'{d:g}': mp.nstr(S.rho_mp(zl, mp.mpc(-d, 0) - zl), 20) for d in (1e-1, 1e-3, 1e-6, 1e-9)}

    for name in ('cubic e=-1/32', 'cubic lane e=-0.0327613'):
        print('search', name, flush=True)
        rep[name] = dict(search=search(schemes[name]), axis_band=axis_band_scan(schemes[name]))
        print(json.dumps(rep[name]['search']['top_local_mp'][:3], indent=1), flush=True)
        print(json.dumps(rep[name]['axis_band'], indent=1), flush=True)

    # outside the hypothesis: Re zL > 0 (not claimed) -- one witness to show the hypothesis matters
    zl = mp.mpc(2.84, 0) ; zn = mp.mpc(-3.0, 0)          # near the real pole of E3, Re(zL+zN) = -0.16
    rep['outside_hypothesis_ReZL_pos'] = dict(zL=str(zl), zN=str(zn), rho=mp.nstr(S.rho_mp(zl, zn), 15))

    # locked-E witnesses, 60 digits
    L = schemes['locked deg5']
    w = {}
    zl = -3 * mp.expj(mp.radians(85)); nu = mp.mpc('-0.002691', '-1.87965')
    w['sumstab_85deg_X4A_sec17'] = dict(zL=mp.nstr(zl, 12), zN=mp.nstr(nu - zl, 12), Re_sum=mp.nstr(nu.real, 6),
                                        rho=mp.nstr(L.rho_mp(zl, nu - zl), 20))
    zl = mp.mpf('5.14') * mp.expj(mp.radians(95)); zn = mp.mpc('0.376', '-2.229')
    w['sumstab_85deg_X4N'] = dict(zL=mp.nstr(zl, 12), zN=str(zn), Re_sum=mp.nstr((zl + zn).real, 6),
                                  rho=mp.nstr(L.rho_mp(zl, zn), 20))
    # A-stability in zN (Re zN <= 0) at phi = 86.5, 87 deg: maximise over r, Re zN = 0 line and slightly inside
    for ph in (86.0, 86.2, 86.3, 86.5, 87.0):
        rs = np.linspace(4.0, 8.0, 801); ys = np.linspace(-6, 0, 6001)
        zlv = zl_of(ph, rs)[:, None]; znv = (-1e-9 + 1j * ys)[None, :]
        rho = L.rho_np(zlv, znv + 0 * zlv); i = np.nanargmax(rho); a, b = np.unravel_index(i, rho.shape)
        zl = mp.mpf(rs[a]) * mp.expj(mp.radians(180 - ph)); zn = mp.mpc(-1e-9, ys[b])
        w[f'Astab_zN_phi{ph}'] = dict(zL=mp.nstr(zl, 15), zN=mp.nstr(zn, 15), Re_zN=-1e-9, Re_sum=mp.nstr((zl + zn).real, 8),
                                       rho=mp.nstr(L.rho_mp(zl, zn), 20))
    # sum-stability just beyond 78.79 deg (80 deg) and inside the certified 74.88 deg
    for ph in (74.88, 78.0, 79.0, 80.0):
        rs = np.linspace(3.0, 6.0, 601); best = (-1, None)
        for rr in rs:
            zlv = zl_of(ph, rr); ys = np.linspace(-8, 8, 16001)
            for dl in (1e-12, 1e-6, 1e-4):
                rho = L.rho_np(zlv + 0 * ys, (-dl + 1j * ys) - zlv); i = int(np.nanargmax(rho))
                if rho[i] > best[0]: best = (float(rho[i]), (rr, ys[i], dl))
        rr, yy, dl = best[1]; zl = mp.mpf(rr) * mp.expj(mp.radians(180 - ph)); zn = mp.mpc(-dl, yy) - zl
        w[f'sumstab_phi{ph}'] = dict(zL=mp.nstr(zl, 15), zN=mp.nstr(zn, 15), Re_sum=-dl, rho=mp.nstr(L.rho_mp(zl, zn), 20))
    # P/E alone (zN = 0) beyond 88.8 deg
    for ph in (88.5, 89.0, 89.5, 90.0):
        rs = np.logspace(-2, 3, 20001); v = np.abs(L._ev(L.f['P'], zl_of(ph, rs)) / L._ev(L.f['E'], zl_of(ph, rs)))
        i = int(np.argmax(v)); zl = mp.mpf(rs[i]) * mp.expj(mp.radians(180 - ph))
        w[f'PE_alone_phi{ph}'] = dict(zL=mp.nstr(zl, 15), absPE=mp.nstr(abs(L._ev(L.m['P'], zl) / L._ev(L.m['E'], zl)), 20))
    rep['locked_witnesses'] = w
    print(json.dumps(w, indent=1))
    rep['runtime_s'] = time.time() - t0
    with open(__file__.replace('.py', '.json'), 'w') as fh:
        json.dump(rep, fh, indent=1, default=str)
    print('done', rep['runtime_s'])


if __name__ == '__main__':
    main()
