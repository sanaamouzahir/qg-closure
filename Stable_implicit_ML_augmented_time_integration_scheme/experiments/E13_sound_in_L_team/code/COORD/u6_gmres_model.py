"""E13 coordinator, U6: does the LINEAR spectrum of the chord operator explain the GPU solver cap on seeded waves?
Model: 3D gas at rest on a 64^3 periodic grid, linear acoustics in symmetric variables (p/(rho c), u, v, w) with c = 1,
semi-discretised exactly as the production flux does at rest in its linear-weight limit: per direction d, characteristic
upwind-5 reconstruction (left/right biased) and the upwind (HLLC == Roe at rest for the acoustic fields) flux
    F_d = A_d^+ U_L + A_d^- U_R  ->  symbol  J(k) = -sum_d (1 - e^{-i th_d}) [A_d^+ sL(th_d) + A_d^- sR(th_d)] / dx.
(Entropy/shear fields have zero speed: zero symbol; they are dropped.)  z = dt J, dt = M h_RK3, h_RK3 = 0.9 dx / c.
Scheme without sound in L, kappa = 0: L = 0, M = I, chord operator = a(Z) = I - (29/48) Z + Z^2 / 8, Z = dt J (4x4 per k).
FGMRES(10), tau_in 1e-3, x0 = 0 (production settings; the numpy port of e4_krylov.fgmres from code/base/c4_step.py), cap
300 here to see the count past 100.  Right-hand sides: (a) white noise in all modes; (b) the seeded right-going x-wave at
n cells per wavelength plus white noise 1e-3 of it (a pass-1 residual is the wave's residual plus solver noise).
Output: iterations vs M; first M with > 50 iterations; spectrum facts (min Re a, max |Im z|).
Units/population: all 64^3 wavevectors, 4 acoustic-system components each."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "base"))
import c4_step  # noqa: E402
import inspect, textwrap
# complex-safe copy of the production-port FGMRES: H, g, cs, sn complex/real as needed (the base port is real-only;
# using it on complex vectors silently drops imaginary parts -- the first run of this script did that and was discarded)
_src = inspect.getsource(c4_step.fgmres).replace("H = np.zeros((m + 1, m))", "H = np.zeros((m + 1, m), complex)").replace("g = np.zeros(m + 1); g[0] = beta", "g = np.zeros(m + 1, complex); g[0] = beta").replace("cs = np.zeros(m); sn = np.zeros(m)", "cs = np.zeros(m, complex); sn = np.zeros(m, complex)")
_src = _src.replace("t = cs[i] * H[i, j] + sn[i] * H[i + 1, j]", "t = np.conj(cs[i]) * H[i, j] + np.conj(sn[i]) * H[i + 1, j]").replace("rr = np.hypot(H[j, j], H[j + 1, j])", "rr = np.sqrt(abs(H[j, j]) ** 2 + abs(H[j + 1, j]) ** 2)").replace("g[j + 1] = -sn[j] * g[j]; g[j] = cs[j] * g[j]", "g[j + 1] = -sn[j] * g[j]; g[j] = np.conj(cs[j]) * g[j]")
ns = {"np": np}
exec(_src, ns)
fgmres = ns["fgmres"]
assert "complex" in _src

N = 64
th = 2 * np.pi * np.fft.fftfreq(N) * 1.0          # theta = k dx in [-pi, pi)


def sL(t):
    e = np.exp(1j * t)
    return (2 * e ** -2 - 13 * e ** -1 + 47 + 27 * e - 3 * e ** 2) / 60.0


def sR(t):
    e = np.exp(1j * t)
    return (-3 * e ** -1 + 27 + 47 * e - 13 * e ** 2 + 2 * e ** 3) / 60.0


def Ad(d):
    A = np.zeros((4, 4))
    A[0, 1 + d] = A[1 + d, 0] = 1.0
    w, V = np.linalg.eigh(A)
    Ap = V @ np.diag(np.maximum(w, 0)) @ V.T
    Am = V @ np.diag(np.minimum(w, 0)) @ V.T
    return Ap, Am


TX, TY, TZ = np.meshgrid(th, th, th, indexing="ij")
J = np.zeros(TX.shape + (4, 4), complex)                # unit symbol: dx/c * J
for d, T in enumerate((TX, TY, TZ)):
    Ap, Am = Ad(d)
    fac = (1 - np.exp(-1j * T))
    J -= (fac * sL(T))[..., None, None] * Ap + (fac * sR(T))[..., None, None] * Am
J = J.reshape(-1, 4, 4)
lam = np.linalg.eigvals(J)
out = {"doc": __doc__, "unit_symbol": {"max_abs_im": float(np.abs(lam.imag).max()), "min_re": float(lam.real.min())}}
zl = 0.9 * lam.ravel()
i = np.argmax(np.abs(zl.imag))
out["per_hRK3_largest_abs_im"] = [float(zl[i].real), float(zl[i].imag)]
print("largest |Im| per h_RK3:", zl[i], " min Re per h_RK3:", zl.real.min(), flush=True)

rng = np.random.default_rng(0)
noise = rng.standard_normal((N ** 3, 4)) + 0j


def seeded(n):
    v = np.zeros((N, N, N, 4), complex)
    kx = N // n
    # right-going x-wave: p = u (symmetric variables); its Fourier coefficients sit at (+-kx, 0, 0)
    v[kx, 0, 0, 0] = v[kx, 0, 0, 1] = 1.0
    v[-kx, 0, 0, 0] = v[-kx, 0, 0, 1] = 1.0
    v = v.reshape(-1, 4)
    return v / np.linalg.norm(v)


rows = []
for M in (0.25, 0.5, 0.75, 0.85, 1.0, 1.2, 1.42, 1.6, 1.8, 2.0, 2.2, 2.5, 2.83, 3.2):
    Z = (0.9 * M) * J
    A = np.eye(4)[None] - (29.0 / 48.0) * Z + 0.125 * (Z @ Z)
    ea = np.linalg.eigvals(A).ravel()

    def apply(x):
        return np.einsum("kij,kj->ki", A, x.reshape(-1, 4)).ravel()
    row = {"M": M, "min_Re_a": float(ea.real.min()), "max_abs_a": float(np.abs(ea).max()),
           "min_abs_a": float(np.abs(ea).min())}
    for name, b in (("white", noise.ravel() / np.linalg.norm(noise)),
                    ("seed16", (seeded(16) + 1e-3 * noise / np.linalg.norm(noise)).ravel()),
                    ("seed8", (seeded(8) + 1e-3 * noise / np.linalg.norm(noise)).ravel()),
                    ("seed4", (seeded(4) + 1e-3 * noise / np.linalg.norm(noise)).ravel())):
        x, rec = fgmres(apply, lambda y: y, b, 10, 1e-3, 300)
        row[name] = rec["its"]
    rows.append(row)
    print(row, flush=True)
    out["rows"] = rows
    json.dump(out, open(os.path.join(HERE, "..", "..", "results", "COORD", "u6_gmres_model_v2.json"), "w"), indent=1)
