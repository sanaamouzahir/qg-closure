"""truth_predictions.py -- TRUTH_RUNS_SPEC.md section F: back-of-the-envelope predictions stored BESIDE their measured
counterparts, one table per run (never pooled).  numpy only; records numbers, judges nothing.

Predictions are computed from the case parameters READ FROM THE CONFIG (the run's case JSON: material_properties for
gamma, R, mu, lambda = c T^3; the initial_condition lambda strings for V0, the TG wavenumber and T amplitude, the KH dU,
delta, layer centres, T_cold / T_hot, p0 and the seeded kx).  Numbers that exist in no config are the spec's literature
constants (CONST below, each with its source).  Every parameter row records where it came from (params_<run>.csv).

Measured counterparts (spec F, last line), from the run's recorded arrays (rec_steps.py every-step series, rec_fields.py
Tier-3 spectra), each with its fitting / search window stated in the row:
  t_peak_enstrophy, t_peak_dissipation  (max over the whole record; flagged when the max sits on the record's edge)
  growth_rate_A20_<layer>              (least-squares slope of ln A(2,0) on the exponential window, see exp_window)
  decay_rate_T111                      (least-squares slope of -ln A_T(1,1,1) on the decay window, see decay_window)
  t_thickness_0p125_<kind>_<layer>     (first sample with thickness >= 0.125; linear interpolation between the bracketing
                                        samples, stated)
  k_smallest_resolved                  (per Tier-3 time: first shell k above the peak shell with E(k) < 1e-10 max E)

    python -B truth_predictions.py --run RUN_DIR [--case-json FILE] [--out DIR]
Writes predictions_<tag>.csv (quantity, formula, predicted, measured, window, ...), params_<tag>.csv.
"""
import argparse
import csv
import json
import math
import os
import re
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

CONST = dict(
    tg_eps_coef=(0.0127, "peak -dK/dt = 0.0127 V0^3/L_ref (TG Re 1600: van Rees et al. 2011; spec E1 / F)"),
    tg_peak_time_tc=(9.0, "peak -dK/dt near t = 9 t_c (TG Re 1600; spec E1)"),
    kh_alpha_delta_max=(0.4446, "most amplified alpha delta, tanh layer, uniform density (Michalke 1964)"),
    kh_growth_coef=(0.0949, "max growth rate 0.0949 dU/delta, uniform density, incompressible (Michalke 1964)"),
    kmax_eta_targets=((1.0, 1.5), "k_max eta = 1 to 1.5 (spec F)"),
    thickness_level=(0.125, "layer thickness level of the measured crossing time (spec F)"),
    spectrum_floor=(1e-10, "smallest resolved scale: E(k) below 1e-10 of its peak (spec F)"),
)
NUM = r"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"


# ------------------------------------------------------------------------------------------------ parameters (config)
def _f(s):
    return float(s)


def case_params(cj, kind):
    """{name: (value, source)} from a JAX-Fluids case dict.  kind: 'TG' | 'KH'.  Raises ValueError naming the field it
    could not read (never falls back to a hard-coded number for something the config holds)"""
    P = {}
    mp = cj["material_properties"]
    eos, tr = mp["equation_of_state"], mp["transport"]
    P["gamma"] = (_f(eos["specific_heat_ratio"]), "material_properties.equation_of_state.specific_heat_ratio")
    P["R"] = (_f(eos["specific_gas_constant"]), "material_properties.equation_of_state.specific_gas_constant")
    P["mu"] = (_f(tr["dynamic_viscosity"]["value"]), "material_properties.transport.dynamic_viscosity.value")
    ks = str(tr["thermal_conductivity"]["value"])
    m = re.search(r"lambda\s+T\s*:\s*" + NUM + r"\s*\*\s*T\s*\*\*\s*3", ks)
    if not m:
        raise ValueError("thermal_conductivity is not 'c * T**3': %r" % ks)
    P["c_lambda"] = (_f(m.group(1)), "material_properties.transport.thermal_conductivity.value (c in c*T**3)")
    g, R = P["gamma"][0], P["R"][0]
    P["c_v"] = (R / (g - 1.0), "R/(gamma-1)")
    P["c_p"] = (g * R / (g - 1.0), "gamma R/(gamma-1)")
    ic = cj["initial_condition"]
    src = "initial_condition.%s lambda"
    if kind == "TG":
        u = str(ic["u"])
        m = re.search(r"lambda x, y, z:\s*" + NUM + r"\*jnp\.sin\(" + NUM + r"\*jnp\.pi\*x\)", u)
        if not m:
            raise ValueError("TG u lambda not 'V0*jnp.sin(a*jnp.pi*x)...': %r" % u)
        P["V0"] = (_f(m.group(1)), src % "u" + " (amplitude)")
        P["k_tg"] = (_f(m.group(2)) * math.pi, src % "u" + " (wavenumber a*pi)")
        rho = str(ic["rho"])
        m = re.search(r"\(\s*" + NUM + r"\s*\+\s*\(\s*" + NUM + r"\*" + NUM + r"\*\*2/16\.0\)", rho)
        if not m:
            raise ValueError("TG rho lambda: no '(p0 + (rho0*V0**2/16.0)' term: %r" % rho)
        P["p0"] = (_f(m.group(1)), src % "rho" + " (p0)")
        P["rho0"] = (_f(m.group(2)), src % "rho" + " (rho0 in rho0 V0^2/16)")
        m = re.search(r"\*\(" + NUM + r"\*\(1\.0 \+ " + NUM + r"\*jnp\.cos", rho)
        P["T0"] = (_f(m.group(1)), src % "rho" + " (T0)") if m else (P["p0"][0] / (P["rho0"][0] * R), "p0/(rho0 R)")
        P["T_amp"] = (_f(m.group(2)), src % "rho" + " (relative T amplitude)") if m else (0.0, "no T perturbation term")
        P["L_ref"] = (1.0 / P["k_tg"][0], "1/k_tg")
        P["t_c"] = (P["L_ref"][0] / P["V0"][0], "L_ref/V0")
    else:
        u = str(ic["u"])
        m = re.search(r"lambda x, y, z:\s*" + NUM + r"\*\(\(0\.5\*\(jnp\.tanh\(\(y - " + NUM + r"\)/" + NUM +
                      r"\) - jnp\.tanh\(\(y - " + NUM + r"\)/" + NUM + r"\)\)\)", u)
        if not m:
            raise ValueError("KH u lambda not 'dU*((0.5*(tanh((y - y1)/d) - tanh((y - y2)/d)))...': %r" % u)
        P["dU"] = (_f(m.group(1)), src % "u" + " (dU)")
        P["y1"] = (_f(m.group(2)), src % "u" + " (lower layer centre)")
        P["delta"] = (_f(m.group(3)), src % "u" + " (delta)")
        P["y2"] = (_f(m.group(4)), src % "u" + " (upper layer centre)")
        rho = str(ic["rho"])
        m = re.search(r"lambda x, y, z:\s*" + NUM + r"/\(" + NUM + r"\*\(" + NUM + r" \+ \(" + NUM + r" - " + NUM + r"\)\*",
                      rho)
        if m:
            P["p0"] = (_f(m.group(1)), src % "rho" + " (p0)")
            P["T_cold"] = (_f(m.group(3)), src % "rho" + " (T_cold)")
            P["T_hot"] = (_f(m.group(4)), src % "rho" + " (T_hot)")
        else:                                            # uniform-T variants (spec E3/E4): T = p/(rho R) from constants
            p0 = _f(ic["p"])
            r0 = re.fullmatch(r"\s*" + NUM + r"\s*", str(ic["rho"]))
            if not r0:
                raise ValueError("KH rho lambda: neither the two-temperature form nor a constant: %r" % rho)
            T = p0 / (_f(r0.group(1)) * R)
            P["p0"] = (p0, src % "p")
            P["T_cold"] = (T, "p0/(rho R), uniform")
            P["T_hot"] = (T, "p0/(rho R), uniform")
        v = str(ic["v"])
        m = re.search(r"jnp\.sin\(" + NUM + r"\*jnp\.pi\*x\)", v)
        if not m:
            raise ValueError("KH v lambda: no seeded 'sin(a*jnp.pi*x)': %r" % v)
        P["kx_seed_index"] = (_f(m.group(1)) / 2.0, src % "v" + " (seeded kx/(2 pi))")
        P["delta_omega"] = (2.0 * P["delta"][0], "2 delta (tanh profile)")
        P["t_kh"] = (P["delta"][0] / P["dU"][0], "delta/dU")
    return P


def _v(P, k):
    return P[k][0]


def predictions(P, kind, grids=(64, 128, 256)):
    """section F rows for this flow: (quantity, formula, predicted, units, note).  Every number from P or CONST"""
    rows = []
    add = lambda q, f, val, units, note="": rows.append(dict(quantity=q, formula=f, predicted=val, units=units,  # noqa
                                                             note=note))
    g, R, mu, cl, cp = (_v(P, k) for k in ("gamma", "R", "mu", "c_lambda", "c_p"))
    if kind == "TG":
        V0, L, T0, rho0 = _v(P, "V0"), _v(P, "L_ref"), _v(P, "T0"), _v(P, "rho0")
        nu = mu / rho0
        alpha = cl * T0 ** 3 / (rho0 * cp)
        c = math.sqrt(g * R * T0)
        tc = L / V0
        eps = CONST["tg_eps_coef"][0] * V0 ** 3 / L
        eta = (nu ** 3 / eps) ** 0.25
        add("TG viscous time", "L_ref^2/nu", L * L / nu, "time")
        add("TG Kolmogorov length at peak dissipation", "(nu^3/eps)^(1/4), eps = 0.0127 V0^3/L_ref", eta, "length",
            CONST["tg_eps_coef"][1])
        for N in grids:
            add("TG k_max*eta N=%d" % N, "pi N eta", math.pi * N * eta, "-")
        for tgt in CONST["kmax_eta_targets"][0]:
            add("TG cells for k_max*eta = %g" % tgt, "%g/(pi eta)" % tgt, tgt / (math.pi * eta), "cells per direction")
        k2 = 3.0 * _v(P, "k_tg") ** 2
        add("TG decay time of the T mode (1,1,1)", "1/(alpha |k|^2), |k|^2 = 3 k_tg^2, alpha = c T0^3/(rho0 c_p)",
            1.0 / (alpha * k2), "time", "linearised at T = T0")
        add("TG decay rate of the T mode (1,1,1)", "alpha |k|^2", alpha * k2, "1/time", "counterpart of the measured rate")
        add("TG thermal relaxation / acoustic frequency at k = k_tg", "alpha k_tg / c, c = sqrt(gamma R T0)",
            alpha * _v(P, "k_tg") / c, "-", "isothermal sound speed sqrt(R T0) = %.4g" % math.sqrt(R * T0))
        add("TG Peclet number", "V0 L_ref / alpha", V0 * L / alpha, "-")
        add("TG peak -dK/dt", "0.0127 rho0 V0^3/L_ref", CONST["tg_eps_coef"][0] * rho0 * V0 ** 3 / L, "energy/time",
            CONST["tg_eps_coef"][1] + "; Re 1600 reference, applies to the E1 run")
        add("TG time of peak dissipation", "9 t_c", CONST["tg_peak_time_tc"][0] * tc, "time",
            CONST["tg_peak_time_tc"][1] + "; Re 1600 reference, applies to the E1 run")
        add("Acoustic box-crossing time", "1/c, c = sqrt(gamma R T0)", 1.0 / c, "time", "T = %g" % T0)
        add("TG t_c", "L_ref/V0", tc, "time")
    else:
        dU, d, dw = _v(P, "dU"), _v(P, "delta"), _v(P, "delta_omega")
        Tc, Th, p0 = _v(P, "T_cold"), _v(P, "T_hot"), _v(P, "p0")
        for N in grids:
            add("KH cells across delta_omega N=%d" % N, "N delta_omega", N * dw, "cells")
        add("KH most amplified wavelength, uniform density", "2 pi delta / 0.4446", 2 * math.pi * d /
            CONST["kh_alpha_delta_max"][0], "length", CONST["kh_alpha_delta_max"][1])
        add("KH seeded wavelength", "1 / kx_seed", 1.0 / _v(P, "kx_seed_index"), "length", "from the v lambda")
        sig = CONST["kh_growth_coef"][0] * dU / d
        add("KH growth rate, uniform density, incompressible", "0.0949 dU/delta", sig, "1/time",
            CONST["kh_growth_coef"][1] + "; counterpart of the measured A(2,0) growth rate")
        add("KH e-fold time", "delta / (0.0949 dU)", 1.0 / sig, "time")
        for lab, T in (("cold", Tc), ("hot", Th)):
            rho = p0 / (R * T)
            a = cl * T ** 3 / (rho * cp)
            add("KH thermal diffusion length at t = 1 (%s side)" % lab, "sqrt(alpha t), alpha = c T^3/(rho c_p), "
                "rho = p0/(R T)", math.sqrt(a * 1.0), "length", "T = %g, alpha = %.4g" % (T, a))
        sp = _v(P, "y2") - _v(P, "y1")
        add("KH layer spacing", "y2 - y1", sp, "length", "= %.3g delta_omega" % (sp / dw))
        add("KH layer spacing in delta_omega", "(y2 - y1)/delta_omega", sp / dw, "-")
        for lab, T in (("T_cold", Tc), ("T_hot", Th)):
            add("Acoustic box-crossing time (%s)" % lab, "1/sqrt(gamma R T)", 1.0 / math.sqrt(g * R * T), "time",
                "T = %g" % T)
        add("KH delta/dU", "delta/dU", d / dU, "time")
    return rows


# ------------------------------------------------------------------------------------------------ measurements (numpy)
def peak_time(t, q):
    """(t_peak, q_peak, window text, edge flag): max over the whole record"""
    t, q = np.asarray(t, float), np.asarray(q, float)
    ok = np.isfinite(q)
    if not ok.any():
        return float("nan"), float("nan"), "no finite samples", ""
    i = int(np.nanargmax(np.where(ok, q, -np.inf)))
    edge = "max at the record's %s edge (peak may lie outside)" % ("first" if i == 0 else "last") \
        if i in (0, len(q) - 1) else ""
    return float(t[i]), float(q[i]), "whole record t in [%.6g, %.6g], %d samples" % (t[0], t[-1], len(t)), edge


def lsq_slope(t, y):
    t, y = np.asarray(t, float), np.asarray(y, float)
    A = np.vstack([t, np.ones_like(t)]).T
    (s, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - (s * t + b)
    ss = float(np.sum((y - y.mean()) ** 2))
    return float(s), float(b), (1.0 - float(np.sum(res ** 2)) / ss) if ss > 0 else float("nan")


def exp_window(t, A, lo=3.0, hi=0.3):
    """exponential-growth window: samples before the first maximum of A with lo*A(t_first) <= A <= hi*max A"""
    t, A = np.asarray(t, float), np.asarray(A, float)
    im = int(np.nanargmax(A))
    sel = np.arange(im + 1)
    sel = sel[(A[sel] >= lo * A[0]) & (A[sel] <= hi * A[im])]
    return sel, "samples before the max of A (t <= %.6g) with %g A(t_first) <= A <= %g max A" % (t[im], lo, hi)


def decay_window(t, A, floor=1e-2):
    """decay window: from the first sample until A first falls below floor * A(t_first) (that sample excluded)"""
    t, A = np.asarray(t, float), np.asarray(A, float)
    below = np.flatnonzero(A < floor * A[0])
    end = int(below[0]) if below.size else len(A)
    return np.arange(end), "from t = %.6g until A < %g A(t_first) (t < %.6g)" % (t[0], floor, t[end] if end < len(t)
                                                                                    else float("inf"))


def rate_fit(t, A, window, sign=1.0):
    """sign * slope of ln A over the window -> (rate, window text, n, r2)"""
    sel, txt = window(t, A)
    t, A = np.asarray(t, float), np.asarray(A, float)
    sel = sel[A[sel] > 0]
    if sel.size < 3:
        return float("nan"), txt + "; fewer than 3 samples in it", int(sel.size), float("nan")
    s, _, r2 = lsq_slope(t[sel], np.log(A[sel]))
    return sign * s, txt + "; fit on t in [%.6g, %.6g]" % (t[sel[0]], t[sel[-1]]), int(sel.size), r2


def first_crossing(t, q, level):
    """first time q >= level: (t_cross by linear interpolation between the bracketing samples, text)"""
    t, q = np.asarray(t, float), np.asarray(q, float)
    j = np.flatnonzero(q >= level)
    if not j.size:
        return float("nan"), "never reached in t in [%.6g, %.6g] (max %.6g)" % (t[0], t[-1], np.nanmax(q))
    j = int(j[0])
    if j == 0:
        return float(t[0]), "already >= level at the first sample t = %.6g" % t[0]
    tc = t[j - 1] + (level - q[j - 1]) * (t[j] - t[j - 1]) / (q[j] - q[j - 1])
    return float(tc), "linear interpolation between samples t = %.6g and %.6g" % (t[j - 1], t[j])


def smallest_resolved_k(E, floor=CONST["spectrum_floor"][0]):
    """first shell index above the peak shell (k >= 1) with E(k) < floor * max E; nan when never below"""
    E = np.asarray(E, float)
    if E.size < 2 or not np.isfinite(E[1:]).any():
        return float("nan")
    kp = 1 + int(np.nanargmax(E[1:]))
    j = np.flatnonzero(E[kp:] < floor * E[kp])
    return float(kp + j[0]) if j.size else float("nan")


# ------------------------------------------------------------------------------------------------ one run's table
LAYERS = ("lower", "upper")                       # rec_steps.LAYERS (names of its per-layer keys)


def family(case):
    import truth_cases as TC                     # R's rule, imported (not copied)
    return TC.family(case)


def series(Z, key):
    """(t, values, stream) of a recorded key from steps.npz (assemble_steps layout: t1_t / t1__key every step, t2_t /
    t2__key at the Tier-2 cadence); the every-step stream first.  (None, None, reason) when absent"""
    for s in ("t1", "t2"):
        if "%s__%s" % (s, key) in Z.files and "%s_t" % s in Z.files:
            return np.asarray(Z["%s_t" % s], float), np.asarray(Z["%s__%s" % (s, key)], float), s
    return None, None, "missing: %s not in steps.npz (t1__/t2__)" % key


def measured_rows(Z, S, P, kind, N):
    """[dict(key, measured, units, definition, window, n_fit, r2, flag)] from steps.npz Z and spectra.npz S"""
    out = []

    def miss(key, why):
        out.append(dict(key=key, measured="", window=why))

    def peak(key, lab, units):
        t, q, s = series(Z, key)
        if t is None:
            miss("t_peak_" + lab, s)
            return None
        tp, qp, w, edge = peak_time(t, q)
        out.append(dict(key="t_peak_" + lab, measured=tp, units="time", definition="time of max of %s (%s stream)" % (key, s),
                        window=w, flag=edge))
        out.append(dict(key="peak_" + lab, measured=qp, units=units, definition="max of %s" % key, window=w, flag=edge))
        return qp
    peak("enstrophy", "enstrophy", "1/time^2 (<|omega|^2>/2)")
    eps_pk = peak("eps", "eps", "energy/time (<tau:grad u>, volume mean)")
    peak("minus_dK_dt", "minus_dK_dt", "energy/time")
    rho0 = _v(P, "rho0") if "rho0" in P else _v(P, "p0") / (_v(P, "R") * _v(P, "T_cold"))
    if eps_pk is not None and eps_pk > 0:
        nu = _v(P, "mu") / rho0
        eta = (nu ** 3 / (eps_pk / rho0)) ** 0.25
        out.append(dict(key="eta_at_peak_eps", measured=eta, units="length",
                        definition="(nu^3/eps)^(1/4), nu = mu/rho0, eps = peak eps / rho0 (rho0 = %g)" % rho0,
                        window="peak of eps over the whole record"))
        out.append(dict(key="kmax_eta_at_peak_eps", measured=math.pi * N * eta, units="-", definition="pi N eta",
                        window="peak of eps over the whole record"))
    if kind == "TG":
        t, A, s = series(Z, "amp111_T")
        if t is None:
            miss("decay_rate_T111", s)
        else:
            r, w, n, r2 = rate_fit(t, A, decay_window, sign=-1.0)
            out.append(dict(key="decay_rate_T111", measured=r, units="1/time", n_fit=n, r2=r2, window=w,
                            definition="-slope of ln amp111_T (rec_steps: sqrt(8 sum |T^|^2) over (+-1,+-1,+-1))"))
    else:
        ks = int(round(_v(P, "kx_seed_index")))
        lev = CONST["thickness_level"][0]
        for lay in LAYERS:
            t, A, s = series(Z, "A_v_" + lay)
            if t is None:
                miss("growth_rate_A%d0_%s" % (ks, lay), s)
            else:
                r, w, n, r2 = rate_fit(t, A[:, ks, 0], exp_window)
                out.append(dict(key="growth_rate_A%d0_%s" % (ks, lay), measured=r, units="1/time", n_fit=n, r2=r2,
                                window=w, definition="slope of ln A_v(kx=%d, kz=0) of the %s layer" % (ks, lay)))
            for th in ("delta_omega", "delta_theta"):
                t, q, s = series(Z, "%s_%s" % (th, lay))
                if t is None:
                    miss("t_%s_%g_%s" % (th, lev, lay), s)
                    continue
                tc, w = first_crossing(t, q, lev)
                out.append(dict(key="t_%s_%g_%s" % (th, lev, lay), measured=tc, units="time", window=w,
                                definition="first time %s_%s >= %g" % (th, lay, lev)))
    # smallest resolved scale, per Tier-3 time; the table carries the minimum over times
    if S is not None and "E_u" in S.files and "t" in S.files:
        ts, E = np.asarray(S["t"], float), np.asarray(S["E_u"], float)
        kr = np.array([smallest_resolved_k(e) for e in E])
        out.append(dict(key="k_resolved_per_time", per_time=(ts, kr)))
        ok = np.isfinite(kr)
        if ok.any():
            i = int(np.flatnonzero(ok)[np.argmin(kr[ok])])
            out.append(dict(key="k_smallest_resolved", measured=kr[i], units="shell index (k_phys = 2 pi k)",
                            definition="first shell above the peak shell with E_u(k) < %g max E_u (shell SUMS of "
                                       "grid_study.shell_spectra); minimum over the Tier-3 times" % CONST["spectrum_floor"][0],
                            window="all %d Tier-3 times in [%.6g, %.6g]; minimum at t = %.6g; %d times never below" % (
                                len(ts), ts[0], ts[-1], ts[i], int((~ok).sum()))))
        else:
            out.append(dict(key="k_smallest_resolved", measured="", window="E_u never below %g of its peak at any of "
                            "the %d Tier-3 times (all shells, incl. corners)" % (CONST["spectrum_floor"][0], len(ts))))
    else:
        miss("k_smallest_resolved", "missing: spectra.npz E_u / t")
    return out


# prediction quantity -> measured key(s) it is compared with (%d = the seeded kx index read from the config)
PAIRS = {"TG decay rate of the T mode (1,1,1)": ["decay_rate_T111"],
         "TG peak -dK/dt": ["peak_minus_dK_dt", "peak_eps"],
         "TG time of peak dissipation": ["t_peak_minus_dK_dt", "t_peak_eps"],
         "TG Kolmogorov length at peak dissipation": ["eta_at_peak_eps"],
         "KH growth rate, uniform density, incompressible": ["growth_rate_A%d0_lower", "growth_rate_A%d0_upper"]}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def wcsv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def table(run_dir, case_json=None, out=None):
    """the section-F table of ONE run: predictions_<tag>.csv, params_<tag>.csv, k_resolved_<tag>.csv"""
    info = load(os.path.join(run_dir, "run_info.json")) or {}
    case, N = info.get("case"), int(info.get("N"))
    kind = family(case)
    cjp = case_json or os.path.join(run_dir, "work", "setup_%s" % case, "case.json")
    P = case_params(json.load(open(cjp)), kind)
    pred = predictions(P, kind, grids=(N,))
    pz, ps = os.path.join(run_dir, "steps.npz"), os.path.join(run_dir, "spectra.npz")
    Z = np.load(pz) if os.path.exists(pz) else None
    S = np.load(ps) if os.path.exists(ps) else None
    meas = measured_rows(Z, S, P, kind, N) if Z is not None else [dict(key="all", measured="", window="missing: steps.npz")]
    tag = os.path.basename(os.path.normpath(run_dir))
    M = {m["key"]: m for m in meas}
    ks = int(round(_v(P, "kx_seed_index"))) if "kx_seed_index" in P else 0
    rows, used = [], set()
    base = dict(run=tag, case=case, family=kind, N=N, case_json=cjp)

    def row(quantity, formula, predicted, punits, k, m, note):
        return dict(base, quantity=quantity, formula=formula, predicted=predicted, predicted_units=punits,
                    measured_key=k or "", measured=m.get("measured", ""), measured_units=m.get("units", ""),
                    measured_definition=m.get("definition", ""),
                    window=m.get("window", "" if not k else "missing: %s not measured" % k),
                    n_fit=m.get("n_fit", ""), r2=m.get("r2", ""), flag=m.get("flag", ""), note=note)
    for p in pred:
        keys = [k % ks if "%d" in k else k for k in PAIRS.get(p["quantity"], [])] or [None]
        for k in keys:
            if k:
                used.add(k)
            rows.append(row(p["quantity"], p["formula"], p["predicted"], p["units"], k, M.get(k, {}) if k else {},
                            p["note"]))
    for m in meas:                                      # measured counterparts with no F-table prediction
        if m["key"] in used or m["key"] == "k_resolved_per_time":
            continue
        pr, f, pu, nt = "", "", "", "no F-table prediction for this quantity"
        if m["key"] == "k_smallest_resolved":
            if kind == "TG":
                eta = next(p["predicted"] for p in pred if p["quantity"].startswith("TG Kolmogorov"))
                pr, pu = 1.0 / (2.0 * math.pi * eta), "shell index"
                f = "k_eta/(2 pi) = 1/(2 pi eta), eta = the TG Kolmogorov length above; grid limit N/2 = %d" % (N // 2)
                nt = "Kolmogorov shell index beside the measured smallest resolved shell"
            else:
                pr, pu, f, nt = N // 2, "shell index", "grid limit N/2", "no F-table scale for KH: the grid limit only"
        rows.append(row("(measured) " + m["key"], f, pr, pu, m["key"], m, nt))
    pop = ("one run (never pooled); measured from this run's steps.npz (rec_steps: volume means over all N^3 cells; "
           "per-layer keys over the layer's half of the box) and spectra.npz (shell sums, all modes)")
    for r in rows:
        r["population"] = pop
    od = out or run_dir
    os.makedirs(od, exist_ok=True)
    wcsv(os.path.join(od, "predictions_%s.csv" % tag), rows)
    wcsv(os.path.join(od, "params_%s.csv" % tag),
         [dict(run=tag, parameter=k, value=v[0], source=v[1], case_json=cjp) for k, v in P.items()] +
         [dict(run=tag, parameter="CONST." + k, value=json.dumps(v[0]), source=v[1], case_json="") for k, v in CONST.items()])
    per = M.get("k_resolved_per_time")
    if per:
        ts, kr = per["per_time"]
        wcsv(os.path.join(od, "k_resolved_%s.csv" % tag),
             [dict(run=tag, t=float(a), k_resolved=float(b), k_phys=2 * math.pi * float(b),
                   k_over_half_N=float(b) / (N // 2),
                   population="E_u shell sums, all modes; first shell above the peak shell below %g of the peak"
                              % CONST["spectrum_floor"][0]) for a, b in zip(ts, kr)])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, nargs="+", help="grid-study run dir(s) of truth runs; one table per run")
    ap.add_argument("--case-json", default=None, help="case JSON (default <run>/work/setup_<case>/case.json)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    for d in a.run:
        rows = table(d, a.case_json, a.out)
        print("written %d rows for %s" % (len(rows), d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
