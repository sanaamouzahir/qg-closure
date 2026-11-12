"""test_truth_predictions.py -- truth_predictions.py: config parsing, every section-F prediction against the spec's own
table (hand numbers, TRUTH_RUNS_SPEC.md F), the measurement fits against synthetic series with known answers, and (when
the recorders' toy runs are available) the per-run table on the toy fixture.
    <u1venv python> -I -B test_truth_predictions.py          exit 0 all pass
"""
import copy
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import truth_predictions as TP  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


# the production case-file templates (P3 case_TGV_k2_64.json / case_KH_k2_64.json), verbatim lambda strings
MAT = lambda c: {"equation_of_state": {"model": "IdealGas", "specific_heat_ratio": 1.6666666666666667,  # noqa: E731
                                       "specific_gas_constant": 0.6},
                 "transport": {"dynamic_viscosity": {"model": "CUSTOM", "value": 1e-06}, "bulk_viscosity": 0.0,
                               "thermal_conductivity": {"model": "CUSTOM", "value": "lambda T: %s * T**3" % c}}}
TG = {"initial_condition": {
    "rho": "lambda x, y, z: (0.6 + (1.0*0.35**2/16.0)*(jnp.cos(4.0*jnp.pi*x) + jnp.cos(4.0*jnp.pi*y))*(jnp.cos(4.0*jnp.pi*z)"
           " + 2.0))/(0.6*(1.0*(1.0 + 0.5*jnp.cos(2.0*jnp.pi*x)*jnp.cos(2.0*jnp.pi*y)*jnp.cos(2.0*jnp.pi*z))))",
    "u": "lambda x, y, z: 0.35*jnp.sin(2.0*jnp.pi*x)*jnp.cos(2.0*jnp.pi*y)*jnp.cos(2.0*jnp.pi*z)",
    "v": "lambda x, y, z: -0.35*jnp.cos(2.0*jnp.pi*x)*jnp.sin(2.0*jnp.pi*y)*jnp.cos(2.0*jnp.pi*z)", "w": 0.0,
    "p": "lambda x, y, z: (0.6 + (1.0*0.35**2/16.0)*(jnp.cos(4.0*jnp.pi*x) + jnp.cos(4.0*jnp.pi*y))*(jnp.cos(4.0*jnp.pi*z) + "
         "2.0))"}, "material_properties": MAT("0.05")}
KH = {"initial_condition": {
    "rho": "lambda x, y, z: 0.6/(0.6*(1.0 + (4.0 - 1.0)*(0.5*(jnp.tanh((y - 0.25)/0.03) - jnp.tanh((y - 0.75)/0.03)))))",
    "u": "lambda x, y, z: 1.0*((0.5*(jnp.tanh((y - 0.25)/0.03) - jnp.tanh((y - 0.75)/0.03))) - 0.5)",
    "v": "lambda x, y, z: 0.01*jnp.sin(4.0*jnp.pi*x)*(1.0 + 0.25*jnp.cos(2.0*jnp.pi*z))*(jnp.exp(-(y - 0.25)**2/(2.0*0.05**2)) "
         "+ jnp.exp(-(y - 0.75)**2/(2.0*0.05**2)))", "w": 0.0, "p": 0.6}, "material_properties": MAT("3e-3")}

# TRUTH_RUNS_SPEC.md section F, the spec's own rounded numbers: (quantity, value, relative tolerance of its rounding)
SPEC_TG = {"high": [("TG viscous time", 2.5e4, 0.02), ("TG Kolmogorov length at peak dissipation", 1.3e-4, 0.04),
                    ("TG k_max*eta N=64", 0.026, 0.02), ("TG k_max*eta N=128", 0.053, 0.01),
                    ("TG k_max*eta N=256", 0.105, 0.005), ("TG cells for k_max*eta = 1", 2400, 0.02),
                    ("TG cells for k_max*eta = 1.5", 3700, 0.02), ("TG decay time of the T mode (1,1,1)", 0.25, 0.02),
                    ("TG thermal relaxation / acoustic frequency at k = k_tg", 0.21, 0.01), ("TG Peclet number", 1.67, 0.005),
                    ("Acoustic box-crossing time", 1.0, 1e-3), ("TG t_c", 0.4547, 1e-3)],
           "low": [("TG decay time of the T mode (1,1,1)", 0.010, 0.03),
                   ("TG thermal relaxation / acoustic frequency at k = k_tg", 5.2, 0.005), ("TG Peclet number", 0.067, 0.01)]}
SPEC_KH = [("KH cells across delta_omega N=64", 3.8, 0.02), ("KH cells across delta_omega N=128", 7.7, 0.01),
           ("KH cells across delta_omega N=256", 15.4, 0.005), ("KH most amplified wavelength, uniform density", 0.42, 0.01),
           ("KH seeded wavelength", 0.5, 1e-9), ("KH growth rate, uniform density, incompressible", 3.2, 0.02),
           ("KH e-fold time", 0.32, 0.02), ("KH thermal diffusion length at t = 1 (cold side)", 0.045, 0.01),
           ("KH thermal diffusion length at t = 1 (hot side)", 0.72, 0.01), ("KH layer spacing", 0.5, 1e-9),
           ("KH layer spacing in delta_omega", 8.3, 0.005), ("Acoustic box-crossing time (T_cold)", 1.0, 1e-3),
           ("Acoustic box-crossing time (T_hot)", 0.5, 1e-3), ("KH delta/dU", 0.03, 1e-9)]


def by_q(rows):
    return {r["quantity"]: r["predicted"] for r in rows}


def test_spec_table():
    low = copy.deepcopy(TG)
    low["material_properties"]["transport"]["thermal_conductivity"]["value"] = "lambda T: 1.242 * T**3"
    for lab, cj in (("high", TG), ("low", low)):
        P = TP.case_params(cj, "TG")
        pr = by_q(TP.predictions(P, "TG"))
        for q, v, tol in SPEC_TG[lab]:
            check(q in pr and abs(pr[q] - v) <= tol * abs(v), "F (TG %s q) %s = %.4g vs spec %g" % (lab, q, pr.get(q, np.nan),
                                                                                                    v))
    P = TP.case_params(KH, "KH")
    pr = by_q(TP.predictions(P, "KH"))
    for q, v, tol in SPEC_KH:
        check(q in pr and abs(pr[q] - v) <= tol * abs(v), "F (KH) %s = %.4g vs spec %g" % (q, pr.get(q, np.nan), v))
    # config, not constants: change a config value, the prediction follows
    cj = copy.deepcopy(KH)
    cj["initial_condition"]["u"] = cj["initial_condition"]["u"].replace("1.0*((", "0.2*((")
    pr2 = by_q(TP.predictions(TP.case_params(cj, "KH"), "KH"))
    check(abs(pr2["KH growth rate, uniform density, incompressible"] - 0.0949 * 0.2 / 0.03) < 1e-12,
          "KH growth rate follows dU read from the config (E3 dU = 0.2)")
    bad = copy.deepcopy(TG)
    bad["material_properties"]["transport"]["thermal_conductivity"]["value"] = "lambda T: 0.05 * T**2"
    try:
        TP.case_params(bad, "TG")
        check(False, "a non-T^3 conductivity is refused, not guessed")
    except ValueError:
        check(True, "a non-T^3 conductivity is refused, not guessed")


def test_fits():
    t = np.linspace(0.0, 2.0, 201)
    sig = 3.1
    A = 1e-4 * np.exp(sig * t)
    A = np.minimum(A, 1e-4 * math.exp(sig * 1.5)) * (1.0 + 0.0 * t)          # saturates at t = 1.5
    r, win, n, r2 = TP.rate_fit(t, A, TP.exp_window)
    check(abs(r - sig) < 1e-9 and n >= 3 and r2 > 0.999999, "growth rate of a clean exponential: %.12g (n %d)" % (r, n))
    check("fit on t in" in win, "growth window stated: %s" % win)
    lam = 98.06
    B = np.exp(-lam * t)
    r, win, n, _ = TP.rate_fit(t, B, TP.decay_window, sign=-1.0)
    check(abs(r - lam) < 1e-8 and n >= 3, "decay rate of a clean exponential: %.12g (n %d)" % (r, n))
    q = np.sin(np.pi * t / 2.0)                                             # peak at t = 1
    tp, qp, w, edge = TP.peak_time(t, q)
    check(abs(tp - 1.0) < 1e-12 and edge == "", "peak time interior")
    tp, qp, w, edge = TP.peak_time(t, t)
    check(tp == 2.0 and "last" in edge, "peak at the record edge is flagged")
    tc, txt = TP.first_crossing(t, 0.1 * t, 0.125)
    check(abs(tc - 1.25) < 1e-12 and "interpolation" in txt, "thickness crossing time by stated interpolation")
    tc, txt = TP.first_crossing(t, 0.01 * t, 0.125)
    check(math.isnan(tc) and "never" in txt, "crossing never reached is recorded as such")
    k = np.arange(40.0)
    E = np.where(k > 0, np.exp(-k), 0.0)                                   # peak at k = 1; E(k)/E(1) = e^-(k-1) < 1e-10
    check(TP.smallest_resolved_k(E) == 1 + math.ceil(10 * math.log(10.0) + 1e-12), "smallest resolved k (exp spectrum)")
    check(math.isnan(TP.smallest_resolved_k(np.ones(10))), "flat spectrum: never below the floor -> nan")


def test_key_names():
    """the keys the table reads exist in rec_steps' own meta (guards against a silent rename)"""
    import rec_steps as RS
    for fam, prm, keys in (("TG", dict(V0=0.35, L_ref=1 / (2 * math.pi)), ("enstrophy", "eps", "minus_dK_dt", "amp111_T")),
                           ("KH", dict(dU=1.0, T_cold=1.0, T_hot=4.0, rho0=1.0),
                            ("enstrophy", "eps", "minus_dK_dt") + tuple("%s_%s" % (a, l) for l in TP.LAYERS for a in
                                                                       ("A_v", "delta_omega", "delta_theta")))):
        _, m = RS.make_step_recorder(np, 32, (5.0 / 3.0, 0.6), 1e-6, 0.05, fam, **prm)
        miss = [k for k in keys if k not in m["units"]]
        check(not miss, "rec_steps %s meta has every key the table reads (missing %s)" % (fam, miss))
        if fam == "KH":
            check("(9, 5)" in m["units"]["A_v_lower"], "A_v layout (kx 0..8, kz 0..4): %s" % m["units"]["A_v_lower"])


def fake_run(d, case, N, cj, steps, spectra):
    os.makedirs(d, exist_ok=True)
    import json
    json.dump(dict(case=case, N=N), open(os.path.join(d, "run_info.json"), "w"))
    json.dump(cj, open(os.path.join(d, "case.json"), "w"))
    np.savez(os.path.join(d, "steps.npz"), **steps)
    np.savez(os.path.join(d, "spectra.npz"), **spectra)
    return os.path.join(d, "case.json")


def rows_of(rows):
    return {(r["quantity"], r["measured_key"]): r for r in rows}


def test_table(base):
    """synthetic runs in the truth_run layout (steps.npz: t1_t / t1__key, t2_t / t2__key; spectra.npz: t, E_u) with
    known answers"""
    N = 64
    t = np.linspace(0.0, 2.0, 401)
    t2 = t[::2]
    lam = 5.0
    k = np.arange(58.0)
    E = np.array([np.where(k > 0, np.exp(-(k - 1) * (1.0 + s)), 0.3) for s in (0.0, 0.5, 1.0)])   # E(0) = mean flow
    ts = np.array([0.0, 1.0, 2.0])
    steps = {"t1_t": t, "t1__amp111_T": 0.5 * np.exp(-lam * t), "t1__minus_dK_dt": np.exp(-(t - 1.1) ** 2),
             "t2_t": t2, "t2__enstrophy": np.exp(-(t2 - 1.0) ** 2), "t2__eps": 2e-3 * np.exp(-(t2 - 1.2) ** 2)}
    cjp = fake_run(os.path.join(base, "TGV_N64_dtx1"), "TGV", N, TG, steps, dict(t=ts, E_u=E))
    rows = TP.table(os.path.join(base, "TGV_N64_dtx1"), cjp)
    R = rows_of(rows)
    r = R[("TG decay rate of the T mode (1,1,1)", "decay_rate_T111")]
    check(abs(float(r["measured"]) - lam) < 1e-9 and abs(r["predicted"] - 0.05 * 3 * (2 * math.pi) ** 2 / 1.5) < 1e-12,
          "TG T-mode decay rate measured %.10g beside predicted %.6g" % (float(r["measured"]), r["predicted"]))
    check("fit on t in" in r["window"] and "A(t_first)" in r["window"], "decay window stated: %s" % r["window"])
    check(abs(R[("TG time of peak dissipation", "t_peak_minus_dK_dt")]["measured"] - 1.1) < 1e-12 and
          abs(R[("TG time of peak dissipation", "t_peak_eps")]["measured"] - 1.2) < 1e-12,
          "peak dissipation times (-dK/dt every step, eps Tier-2 stream)")
    check(abs(R[("(measured) t_peak_enstrophy", "t_peak_enstrophy")]["measured"] - 1.0) < 1e-12, "peak enstrophy time")
    eta = (1e-6 ** 3 / 2e-3) ** 0.25
    check(abs(R[("TG Kolmogorov length at peak dissipation", "eta_at_peak_eps")]["measured"] - eta) < 1e-15,
          "eta at the measured peak eps beside the predicted one")
    kr = R[("(measured) k_smallest_resolved", "k_smallest_resolved")]
    want = 1 + math.ceil(10 * math.log(10) / 2.0)                   # steepest (latest) spectrum resolves first: rate 2
    check(kr["measured"] == want and "minimum at t = 2" in kr["window"], "smallest resolved shell %s (want %d)" %
          (kr["measured"], want))
    check(abs(kr["predicted"] - 1.0 / (2 * math.pi * TP.predictions(TP.case_params(TG, "TG"), "TG")[1]["predicted"]))
          < 1e-9, "Kolmogorov shell index beside it")
    check(all(r["population"] for r in rows), "population stated on every row")
    check(os.path.exists(os.path.join(base, "TGV_N64_dtx1", "k_resolved_TGV_N64_dtx1.csv")) and
          os.path.exists(os.path.join(base, "TGV_N64_dtx1", "params_TGV_N64_dtx1.csv")), "per-time and params tables")
    # KH
    sig = 3.0
    a20 = np.minimum(1e-5 * np.exp(sig * t), 1e-5 * math.exp(sig * 1.6))
    A = np.zeros((len(t), 9, 5))
    A[:, 2, 0] = a20
    A[:, 1, 0] = 1e-9
    stp = {"t1_t": t, "t1__A_v_lower": A, "t1__A_v_upper": 2.0 * A, "t1__delta_omega_lower": 0.06 + 0.1 * t,
           "t1__delta_omega_upper": 0.06 + 0.2 * t, "t1__delta_theta_lower": 0.015 + 0.01 * t,
           "t1__delta_theta_upper": 0.015 + 0.01 * t, "t1__minus_dK_dt": np.exp(-(t - 1.7) ** 2),
           "t2_t": t2, "t2__enstrophy": np.exp(-(t2 - 1.5) ** 2), "t2__eps": 1e-3 * np.exp(-(t2 - 1.6) ** 2)}
    cjp = fake_run(os.path.join(base, "KH_N64_dtx1"), "KH", N, KH, stp, dict(t=ts, E_u=E))
    R = rows_of(TP.table(os.path.join(base, "KH_N64_dtx1"), cjp))
    for lay in ("lower", "upper"):
        r = R[("KH growth rate, uniform density, incompressible", "growth_rate_A20_%s" % lay)]
        check(abs(float(r["measured"]) - sig) < 1e-9 and abs(r["predicted"] - 0.0949 / 0.03) < 1e-12,
              "KH A(2,0) growth %s measured %.10g beside predicted %.4g; window: %s" % (lay, float(r["measured"]),
                                                                                    r["predicted"], r["window"]))
    check(abs(R[("(measured) t_delta_omega_0.125_lower", "t_delta_omega_0.125_lower")]["measured"] - 0.65) < 1e-9 and
          abs(R[("(measured) t_delta_omega_0.125_upper", "t_delta_omega_0.125_upper")]["measured"] - 0.325) < 1e-9,
          "layer vorticity thickness reaches 0.125 (per layer)")
    check("never" in R[("(measured) t_delta_theta_0.125_lower", "t_delta_theta_0.125_lower")]["window"],
          "momentum thickness never reaching 0.125 is recorded as such")


def main():
    import tempfile
    test_spec_table()
    test_fits()
    test_key_names()
    test_table(tempfile.mkdtemp(prefix="tp_"))
    print("%d FAIL" % len(FAILS) if FAILS else "ALL PASS")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
