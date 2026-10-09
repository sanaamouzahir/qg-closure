"""E6 weights (spec 2.7) and the scalar checks W0 (gate) and W3 (reported, H4).  Pure python + numpy (no jax, no
sympy, no mpmath -- E5d incident 2026-10-02: mpmath is not in the ORCD env).

The coefficients come from e6_weights.json, written on the laptop by e6_weights_derive.py (sympy, 40 digits; every
coefficient confirmed against the spec table to <= 4.3e-13 relative, i.e. 12 digits).  This module re-checks the json
against the spec table at import (fail-loud) and recomputes the L = 0 values in exact rationals.

Exact weights (W0 reference): psi_m(z) = int_0^1 e^{theta z} theta^m/m! dtheta in 80-digit decimal arithmetic by the
recursion psi_0 = (e^z - 1)/z, psi_m = e^z/(z m!) - psi_{m-1}/z (z != 0), psi_m(0) = 1/(m+1)!; then
  W_{n+1} = psi0 - 7/2 psi2 + 9/2 psi3,  W_n = 4 psi2 - 6 psi3,  W_{n-1} = -1/2 psi2 + 3/2 psi3,
  W_d = -psi1 + 3 psi2 - 3 psi3,        W_4 = psi4 + 1/6 psi2 - 3/4 psi3                 (Hermite errors included)
"""
import json
import os
from decimal import Decimal as Dm, getcontext
from fractions import Fraction as Fr

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WJSON = os.path.join(HERE, "e6_weights.json")

TABLE = {   # spec 2.7, constant term first (x = dt L)
    "E": [1, -1.390269205682, 0.7731393857074, -0.2149743759298, 0.02988722548660, -0.001662051569492],
    "P": [1, -0.3902692056823, -0.1171298199749, 0.02969707360308, 0.01143767479676],
    "Wnp1": [29 / 48, -0.6274543117664, 0.2269162520229, -0.01844955068984, 0.001662051569492],
    "Wn": [5 / 12, -0.2792788357009, 0.02029165429711],
    "Wnm1": [-1 / 48, 0.01646394178505, -0.002536456787138],
    "Wd": [-1 / 8, 0.1154503173769, -0.03292788357009, -0.009775623227265],
    "W4": [7 / 1440, 0.0006606569641745, 0.0008454855957127],
}
L0 = {"Wnp1": Fr(29, 48), "Wn": Fr(5, 12), "Wnm1": Fr(-1, 48), "Wd": Fr(-1, 8), "W4": Fr(7, 1440)}
WNAMES = ("Wnp1", "Wn", "Wnm1", "Wd", "W4")
EXPECTED = {   # spec 3 W0 table: (rational, exact)
    -1.0: {"Wnp1": ("0.434", "0.437"), "Wn": ("0.210", "0.207"), "Wnm1": ("-0.0117", "-0.0117"),
           "Wd": ("-0.0773", "-0.0803"), "W4": ("0.00148", "0.0028"), "PE": ("0.368", "0.368")},
    -22.0: {"Wnp1": ("0.0389", "0.0451"), "Wn": ("8.97e-4", "3.5e-4"), "Wnm1": ("-8.8e-5", "-4.1e-5"),
            "Wd": ("4.7e-3", "-1.8e-3"), "W4": ("2.2e-5", "1.3e-5"), "PE": ("0.127", "2.8e-10")},
    -1000.0: {"Wnp1": ("9.93e-4", "1.0e-3"), "Wn": ("1.2e-8", "4.0e-9"), "Wnm1": ("-1.5e-9", "-5.0e-10"),
              "Wd": ("5.8e-6", "-1.0e-6"), "W4": ("5.0e-10", "1.7e-10"), "PE": ("0.0067", "0")},
}


def _load():
    d = json.load(open(WJSON))
    co = {k: tuple(float(x) for x in v) for k, v in d["coeffs"].items()}
    codec = {k: tuple(Dm(x) for x in v) for k, v in d["coeffs"].items()}
    worst = 0.0
    for k, tab in TABLE.items():
        assert len(co[k]) == len(tab), (k, len(co[k]), len(tab))
        for a, b in zip(co[k], tab):
            worst = max(worst, abs(a - b) / max(abs(b), 1e-300))
    assert worst < 5e-12, ("e6_weights.json disagrees with the spec table", worst)
    for k, v in L0.items():
        assert abs(Fr(codec[k][0]) - v) < Fr(1, 10 ** 25), (k, codec[k][0], v)
    assert abs(Fr(codec["Wnp1"][0] + codec["Wn"][0] + codec["Wnm1"][0]) - 1) < Fr(1, 10 ** 25)
    return d, co, codec, worst


JSON, CO, CODEC, WORST_VS_TABLE = _load()
GAMMA = float(JSON["gamma"])
ECO, PCO = CO["E"], CO["P"]
WNP1, WN, WNM1, WD, W4 = (CO[k] for k in WNAMES)
assert abs(GAMMA - 0.2780538411364523) < 1e-15
for _k in range(6):                                               # E = (1 - gamma x)^5 binomially
    from math import comb as _comb
    assert abs(ECO[_k] - _comb(5, _k) * (-GAMMA) ** _k) <= 1e-15 * max(1.0, abs(ECO[_k])), _k


def pv(cs, z):
    """sum_k cs[k] z^k (numpy, Horner)."""
    acc = np.zeros_like(np.asarray(z, dtype=complex if np.iscomplexobj(z) else float)) + cs[-1]
    for c in cs[-2::-1]:
        acc = acc * z + c
    return acc


def rational_weights(z):
    E = pv(ECO, z)
    out = {k: pv(CO[k], z) / E for k in WNAMES}
    out["PE"] = pv(PCO, z) / E
    return out


# ---------------------------------------------------------------------------------------------- exact weights
def _psi_dec(z, prec=80):
    getcontext().prec = prec
    zz = Dm(repr(float(z)))
    fac = [Dm(1), Dm(1), Dm(2), Dm(6), Dm(24), Dm(120)]
    if zz == 0:
        return [Dm(1) / fac[m + 1] for m in range(5)]
    ez = zz.exp()
    ps = [(ez - 1) / zz]
    for m in range(1, 5):
        ps.append(ez / (zz * fac[m]) - ps[-1] / zz)
    return ps


def _psi_series(z, prec=80, nterms=200):
    """psi_m(z) = sum_j z^j / (j! (m + j + 1) m!)  -- cross-check for |z| <= 1."""
    getcontext().prec = prec
    zz = Dm(repr(float(z)))
    out = []
    for m in range(5):
        mf = Dm(1)
        for i in range(2, m + 1):
            mf *= i
        s, t = Dm(0), Dm(1)
        for j in range(nterms):
            if j > 0:
                t = t * zz / j
            s += t / (m + j + 1)
        out.append(s / mf)
    return out


def exact_weights(z):
    p = _psi_dec(z)
    R = lambda a, b: Dm(a) / Dm(b)
    w = {"Wnp1": p[0] - R(7, 2) * p[2] + R(9, 2) * p[3], "Wn": 4 * p[2] - 6 * p[3],
         "Wnm1": -R(1, 2) * p[2] + R(3, 2) * p[3], "Wd": -p[1] + 3 * p[2] - 3 * p[3],
         "W4": p[4] + R(1, 6) * p[2] - R(3, 4) * p[3]}
    getcontext().prec = 80
    out = {k: float(v) for k, v in w.items()}
    out["PE"] = float(Dm(repr(float(z))).exp())
    return out


def _agrees(val, printed):
    """True when val rounded to the printed number of significant digits equals the printed value (spec: 'agree with
    the table to 3 digits'; entries printed with 2 digits are compared at 2).  Printed '0' = |val| < 1e-300."""
    p = float(printed)
    if p == 0.0:
        return abs(val) < 1e-300, 0
    mant = printed.lower().split("e")[0].lstrip("-").replace(".", "").lstrip("0")
    nd = max(len(mant), 1)
    rv = float("%.*e" % (nd - 1, val))
    return bool(rv == float("%.*e" % (nd - 1, p))), nd


def run_W0():
    """Spec 3 W0 (gate): rational vs exact weights on z in [-1000, 0]; pass = every weight bounded (no growth with
    |z|) and the table values reproduced to their printed digits."""
    zs = sorted(set([float(-x) for x in np.logspace(-3, 3, 200)] + [-0.1, -1.0, -5.0, -22.0, -100.0, -1000.0, 0.0]))
    rows = []
    for z in zs:
        r = {k: float(np.real(v)) for k, v in rational_weights(z).items()}
        e = exact_weights(z)
        rows.append({"z": z, "rational": r, "exact": e})
    # series cross-check of the exact psi for |z| <= 1
    worst_series = 0.0
    for z in [x for x in zs if abs(x) <= 1.0]:
        a, b = _psi_dec(z), _psi_series(z)
        for u, v in zip(a, b):
            worst_series = max(worst_series, float(abs(u - v) / max(abs(v), Dm("1e-300"))))
    # table agreement
    tab = {}
    ok_table = True
    for z, exp in EXPECTED.items():
        r = rational_weights(z)
        e = exact_weights(z)
        tz = {}
        for k, (pr, pe) in exp.items():
            vr, ve = float(np.real(r[k])), float(e[k])
            ar, nr = _agrees(vr, pr)
            ae, ne = _agrees(ve, pe)
            tz[k] = {"rational": vr, "exact": ve, "printed": [pr, pe], "digits_compared": [nr, ne],
                     "agree": [ar, ae]}
            ok_table = ok_table and ar and ae
        tab[str(z)] = tz
    # boundedness: |W| on |z| in [100, 1000] never exceeds its max on |z| <= 100, the tail is non-increasing in |z|,
    # and |W(-1000)| <= |W(-100)|; also the log-log tail slope over [100, 1000]
    bounded = {}
    ok_bnd = True
    order = np.argsort([-x["z"] for x in rows])                    # ascending |z|
    za = np.array([-rows[i]["z"] for i in order])
    for k in WNAMES + ("PE",):
        v = np.array([abs(rows[i]["rational"][k]) for i in order])
        head = v[za <= 100.0].max()
        tail = v[za >= 100.0]
        tail_inc = bool(np.all(np.diff(tail) <= 1e-15 * tail[:-1] + 0.0))
        i100, i1k = int(np.argmin(abs(za - 100.0))), int(np.argmin(abs(za - 1000.0)))
        slope = float(np.log(v[i1k] / v[i100]) / np.log(10.0)) if v[i100] > 0 and v[i1k] > 0 else None
        okk = bool(np.isfinite(v).all() and tail.max() <= head and tail_inc and v[i1k] <= v[i100])
        bounded[k] = {"max_|W|_|z|<=100": float(head), "max_|W|_|z|>=100": float(tail.max()),
                      "tail_nonincreasing": tail_inc, "|W(-100)|": float(v[i100]), "|W(-1000)|": float(v[i1k]),
                      "loglog_slope_100_to_1000": slope, "ok": okk}
        ok_bnd = ok_bnd and okk
    ok = bool(ok_table and ok_bnd and WORST_VS_TABLE < 5e-12)
    return {"status": "pass" if ok else "fail", "table_agreement_ok": ok_table, "bounded_ok": ok_bnd,
            "table": tab, "boundedness": bounded, "json_vs_spec_coeffs_worst_rel": WORST_VS_TABLE,
            "exact_psi_series_crosscheck_worst_rel": worst_series, "n_points": len(rows)}, {
        "rows": rows, "criterion": "every |W| bounded (tail max <= head max, non-increasing for |z| >= 100) and the "
                                   "spec table reproduced to its printed digits (3, or 2 where printed so)",
        "grid": "200 log-spaced |z| in [1e-3, 1e3] + {0, -0.1, -1, -5, -22, -100, -1000}",
        "coefficients": "e6_weights.json (sympy 40-digit derivation, e6_weights_derive.py, laptop)"}


# ---------------------------------------------------------------------------------------------- W3 (H4)
def scalar_step(zL, zN, un, un1):
    """The E6 step on u' = lamL u + lamN u (dt = 1; zL real <= 0, zN complex), R = 0, chord iteration converged
    (G = 0 with the true linear f).  Vectorised over numpy arrays."""
    lam = zL + zN
    fn, fn1 = lam * un, lam * un1
    uP = un + 1.5 * fn - 0.5 * fn1
    fP = lam * uP
    NP, Nn, Nn1 = zN * uP, zN * un, zN * un1
    Nd = zN * fP                                   # J_FD exact for linear f: f'(u^P)[f^P] - L f^P = zN f^P
    N2 = -3.5 * NP + 4.0 * Nn - 0.5 * Nn1 + 3.0 * Nd
    N3 = -4.5 * NP + 6.0 * Nn - 1.5 * Nn1 + 3.0 * Nd
    u2 = zL * fP + Nd
    u3 = zL * u2 + N2
    u4 = zL * u3 + N3
    N4 = zN * u4
    F = pv(WD, zL) * Nd + pv(W4, zL) * N4 + pv(PCO, zL) * un + pv(WN, zL) * Nn + pv(WNM1, zL) * Nn1
    return F / (pv(ECO, zL) - pv(WNP1, zL) * zN)


def spectral_radius(zL, zN):
    a = scalar_step(zL, zN, 1.0, 0.0)
    b = scalar_step(zL, zN, 0.0, 1.0)
    disc = np.sqrt(a * a + 4.0 * b + 0j)
    return np.maximum(np.abs(0.5 * (a + disc)), np.abs(0.5 * (a - disc)))


def run_W3(state_marks, fig_path=None):
    """Stability regions rho <= 1 in the z_N plane at z_L in {0, -5.5, -11, -22}; markers = each case's (z_L, z_N)."""
    zLs = (0.0, -5.5, -11.0, -22.0)
    xr = np.linspace(-8.0, 2.0, 501)
    yi = np.linspace(-8.0, 8.0, 801)
    X, Y = np.meshgrid(xr, yi)
    Z = X + 1j * Y
    rho = {zL: spectral_radius(zL, Z) for zL in zLs}
    marks = {}
    for k, rec in state_marks.items():
        if "z_N" in rec and rec.get("z_L") is not None:
            zN = complex(*rec["z_N"])
            marks[k] = dict(rec, rho=float(spectral_radius(rec["z_L"], np.array(zN))),
                            nearest_panel_z_L=min(zLs, key=lambda q: abs(q - rec["z_L"])))
        else:
            marks[k] = rec
    frac = {str(zL): float((rho[zL] <= 1.0 + 1e-12).mean()) for zL in zLs}
    # stable interval on the real and imaginary z_N axes through 0 (numbers for the report)
    axes = {}
    for zL in zLs:
        re_ok = spectral_radius(zL, xr + 0j) <= 1.0 + 1e-12
        im_ok = spectral_radius(zL, 1j * yi) <= 1.0 + 1e-12
        axes[str(zL)] = {"real_axis_stable_min": float(xr[re_ok].min()) if re_ok.any() else None,
                         "imag_axis_stable_max": float(yi[im_ok].max()) if im_ok.any() else None,
                         "rho_at_zN_0": float(spectral_radius(zL, np.array(0j)))}
    if fig_path:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            os.makedirs(os.path.dirname(fig_path), exist_ok=True)
            fig, axs = plt.subplots(1, 4, figsize=(17, 5.2), constrained_layout=True)
            for ax, zL in zip(axs, zLs):
                ax.contourf(xr, yi, (rho[zL] <= 1.0 + 1e-12).astype(float), levels=[0.5, 1.5], colors=["#9ecae1"])
                ax.contour(xr, yi, rho[zL], levels=[1.0], colors="k", linewidths=0.8)
                for k, mk in marks.items():
                    if "z_N" in mk and mk.get("nearest_panel_z_L") == zL:
                        sym = {"x10": "s", "x20": "o", "x30": "^"}[k.rsplit("_", 1)[1]]
                        ax.plot(mk["z_N"][0], mk["z_N"][1], sym, ms=4, color="#d62728")
                ax.set_title("z_L = %g" % zL)
                ax.set_xlabel("Re z_N")
                ax.set_ylabel("Im z_N")
                ax.set_aspect("equal")
            fig.savefig(fig_path, dpi=150)
            plt.close(fig)
        except Exception as ex:
            fig_path = "figure failed: %s" % ex
    return {"status": "ok", "stable_fraction_of_window": frac, "axes": axes, "state_marks": marks,
            "figure": fig_path, "window": {"Re": [-8, 2], "Im": [-8, 8]}}, {
        "model": "u' = lamL u + lamN u, dt = 1; new weights; Ndot^P from its formula (exact for linear f); N4 with "
                 "R = 0; chord iteration converged (u_{n+1} = F / (E - (EW_{n+1}) zN)); amplification matrix on "
                 "(u_n, u_{n-1}); markers: squares 10x, circles 20x, triangles 30x, on the panel with the nearest z_L "
                 "(exact rho per case in state_marks)"}


def l0_constants():
    return {k: float(v) for k, v in L0.items()}
