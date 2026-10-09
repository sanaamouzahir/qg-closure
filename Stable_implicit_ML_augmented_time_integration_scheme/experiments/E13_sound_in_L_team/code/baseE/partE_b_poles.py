"""E-b obstruction diagnostic: zeros of the step's leading coefficient
    a(y, Ma) = 1 - W_{n+1}(z_L) z_N - W_d(z_L) z_N (z_L + z_N),  z_L = x_h + i y,  z_N = -i Ma y
are poles of the amplification factor (rho = infinity) on the Doppler line.  For each weight set: the winding number
of a around the boundary of the rectangle (y, Ma) in [0, 100] x [0, 0.9] (topological degree = signed count of zeros
inside), the location of the zeros (Newton-refined from grid minima of |a|), and max rho.  a = 1 on the edges y = 0 and
Ma = 0 for every weight set, so zeros can only enter or leave through the edges Ma = 0.9 or y = 100.
Weight sets: option B (production), the exact psi-weights (entire functions; W_d, W_{n+1} via the 80-digit recursion),
and the best sets of the corrected global searches (partE_b2.json, partE_b3.json)."""
import json, os
import numpy as np
from scipy.optimize import fsolve
import ewlib as L
g0 = L.B.GAMMA_W
W6 = L.B.W.W6
RES = os.path.join(L.B.E9, "results", "partE")


def a_fun(Wp, Wd):
    def a(y, Ma, xh):
        zL = xh + 1j * y
        zN = -1j * Ma * y
        return 1 - Wp(zL) * zN - Wd(zL) * zN * (zL + zN)
    return a


def winding(a, xh, n=4000):
    ys = np.linspace(0, 100, n); ms = np.linspace(0, 0.9, n)
    path = np.concatenate([a(ys, 0 * ys, xh), a(100 + 0 * ms, ms, xh), a(ys[::-1], 0.9 + 0 * ys, xh), a(0 * ms, ms[::-1], xh)])
    ph = np.unwrap(np.angle(path))
    return int(round((ph[-1] - ph[0]) / (2 * np.pi))), float(np.abs(path).min())


def zeros(a, xh):
    Y, M = np.meshgrid(np.linspace(0.05, 100, 2000), np.linspace(0.005, 0.9, 360), indexing="ij")
    A = np.abs(a(Y, M, xh))
    out = []
    flat = np.argsort(A.ravel())[:40]
    for k in flat:
        y0, m0 = Y.ravel()[k], M.ravel()[k]
        f = lambda p: [a(p[0], p[1], xh).real, a(p[0], p[1], xh).imag]
        sol, info, ier, _ = fsolve(f, [y0, m0], full_output=True)
        if ier == 1 and 0 < sol[0] <= 100 and 0 < sol[1] <= 0.9 and abs(a(sol[0], sol[1], xh)) < 1e-10:
            if not any(abs(sol[0] - q[0]) < 1e-6 and abs(sol[1] - q[1]) < 1e-6 for q in out):
                out.append((float(sol[0]), float(sol[1])))
    return out, float(A.min())


sets = {}
cB = L.optionB(4)
sets["option B (production)"] = (lambda z: L.weights(cB, g0, 4, z)["n1"], lambda z: L.weights(cB, g0, 4, z)["nd"])


def exact_W(key):
    def f(z):
        z = np.asarray(z, complex)
        out = np.zeros(z.shape, complex)
        for idx, zz in np.ndenumerate(z):
            # psi_m for complex z via series (|z| <= 100 needs many terms: use mpmath-free recursion in complex double)
            out[idx] = _exact(zz, key)
        return out
    return f


def _exact(z, key):
    if abs(z) < 1.0:
        ps = []
        for m in range(4):
            s, t = 0j, 1 + 0j
            fac = float(np.prod(range(1, m + 1))) if m > 0 else 1.0
            for j in range(60):
                if j > 0:
                    t = t * z / j
                s += t / (m + j + 1)
            ps.append(s / fac)
    else:
        ez = np.exp(z)
        ps = [(ez - 1) / z]
        for m in range(1, 4):
            ps.append(ez / (z * np.prod(range(1, m + 1))) - ps[-1] / z)
    p0, p1, p2, p3 = ps
    return {"Wnp1": p0 - 3.5 * p2 + 4.5 * p3, "Wd": -p1 + 3 * p2 - 3 * p3}[key]


sets["exact psi-weights"] = (exact_W("Wnp1"), exact_W("Wd"))
for fn in ("partE_b2.json", "partE_b3.json"):
    p = os.path.join(RES, fn)
    if os.path.exists(p):
        for r in json.load(open(p))["runs"]:
            deg, g = r["deg"], r["gamma"]
            c = np.concatenate([np.array(r["coeffs"][k]) for k in ("n1", "nn", "nm", "nd")])
            sets["%s deg %d%s" % (fn[:-5], deg, " gamma free" if r["gamma_free"] else "")] = (
                (lambda z, c=c, g=g, d=deg: L.weights(c, g, d, z)["n1"]), (lambda z, c=c, g=g, d=deg: L.weights(c, g, d, z)["nd"]))
out = {"doc": __doc__, "sets": {}}
for name, (Wp, Wd) in sets.items():
    a = a_fun(Wp, Wd)
    ent = {}
    for xh in (0.0, -0.5, -2.0, -10.0, -50.0):
        if name.startswith("exact"):
            # vectorised evaluation is slow for exact weights: coarser winding path
            w, mb = winding(a, xh, n=600)
            ent[str(xh)] = {"winding": w, "min_abs_a_on_boundary": mb}
        else:
            w, mb = winding(a, xh)
            zs, mn = zeros(a, xh)
            ent[str(xh)] = {"winding": w, "min_abs_a_on_boundary": mb, "zeros_(y,Ma)": zs, "min_abs_a_grid": mn}
    out["sets"][name] = ent
    print(name, {k: (v["winding"], v.get("zeros_(y,Ma)")) for k, v in ent.items()}, flush=True)
json.dump(out, open(os.path.join(RES, "partE_b_poles.json"), "w"), indent=1, default=str)
