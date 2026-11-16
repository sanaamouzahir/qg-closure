"""test_hl_np.py -- numpy tests of HERMES-long (laptop and ORCD): schedules, the dt rule, the diagnostics on the
conserved state (units, M on [0,1) with layers 1/4, 3/4, planes / line, mixing width), the TGV paper scaling, and the
post-processing on a synthetic campaign (incl. a KH run stopped by the guard).   python -B test_hl_np.py"""
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import hl_cases as HC    # noqa: E402
import hl_diag as H      # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print("%-64s %s %s" % (name, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(name)


def cons(rho, vel, p, g):
    return np.concatenate([rho[None], rho[None] * vel, (p / (g - 1) + 0.5 * rho * np.sum(vel * vel, axis=0))[None]])


def test_plan():
    p = HC.step_plan("HT3", 0.004250169567708333, env={})
    check("TGV 64: dt_out = 0.01 L/V0, m = 2, 4000 steps", abs(p["dt_out"] - 0.01 / (2 * math.pi * 0.35)) < 1e-15 and
          p["m_production"] == 2 and p["n_steps"] == 4000 and p["dt"] <= 0.004250169567708333, str(p))
    p = HC.step_plan("HK3", 0.0029063444848484847, env={})
    check("KH 64: m = 4, dt = 0.0025, 2000 steps", p["m_production"] == 4 and abs(p["dt"] - 0.0025) < 1e-15 and
          p["n_steps"] == 2000)
    p = HC.step_plan("HK4", 0.0029063444848484847 / 2, env={})
    check("HK4 (128^3, dt/4): 4 x 7 substeps", p["steps_per_output"] == 28 and p["n_steps"] == 14000, str(p))
    check("TGV end t = 20 L/V0 = 9.0946", abs(HC.end_time("TGV", {}) - 9.094568176) < 1e-8)
    check("end times are parameters", abs(HC.end_time("KH", {"HL_KH_T_END": "3"}) - 3.0) < 1e-15)
    s = HC.schedule("HT1", env={})
    n = lambda e: sum(e in v for v in s.values())                                    # noqa: E731
    check("HT1: 2001 rows, 41 spectra (t* 3,7,9,10 incl.), 21 snaps, 201 truth samples",
          len(s) == 2001 and n("spectra") == 41 and all("spectra" in s[k] for k in (300, 700, 900, 1000)) and
          n("snap64") == 21 and n("truth_sample") == 201)
    check("HT1 planes: fig12 at 3, theta 6 times, x-plane 5, line 2.2/2.5",
          n("plane_y_fig12") == 1 and n("plane_y_theta") == 6 and n("plane_x") == 5 and "line_x" in s[220] and
          "line_x" in s[250])
    check("HT3 has no planes (spec: HT1, HT2)", n("plane_x") == 5 and not any("plane_x" in v for v in
                                                                            HC.schedule("HT3", env={}).values()))
    k = HC.schedule("HK1", env={})
    nk = lambda e: sum(e in v for v in k.values())                                   # noqa: E731
    check("HK1: 501 rows, 11 spectra/fields/snaps, transverse at 2.37 and 5, sf at 5",
          len(k) == 501 and nk("spectra") == 11 and nk("fields") == 11 and nk("snap64") == 11 and
          "spectra_transverse" in k[237] and "spectra_transverse" in k[500] and "sf" in k[500])


def test_diag():
    g, R, mu, V0 = 5 / 3.0, 0.6, 1e-6, 0.35
    N = 32
    x = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    tp = 2 * np.pi
    vel = V0 * np.stack([np.sin(tp * X) * np.cos(tp * Y) * np.cos(tp * Z), -np.cos(tp * X) * np.sin(tp * Y) *
                         np.cos(tp * Z), 0 * X])
    p = 0.6 + (V0 ** 2 / 16) * (np.cos(4 * np.pi * X) + np.cos(4 * np.pi * Y)) * (np.cos(4 * np.pi * Z) + 2)
    T = 1 + 0.5 * np.cos(tp * X) * np.cos(tp * Y) * np.cos(tp * Z)
    rho = p / (R * T)
    u = cons(rho, vel, p, g)
    out, _ = H.common(np, u, 1.0 / N, g, R, mu)
    check("prim round trip: T_min/T_max = 0.5/1.5 (to the grid)", abs(out["T_max"] - np.max(T)) < 1e-12)
    check("u_rms / V0 = 1/2 (TG: <|u|^2>/3 = V0^2/4 ... /3)", abs(out["u_rms"] / V0 - math.sqrt(0.25 / 3 * 3) / math.sqrt(3))
          < 1e-12, "%.6f" % (out["u_rms"] / V0))
    om_exact = 3 * (tp * V0) ** 2 / 4                       # <|w|^2> of the TG field, box 1
    check("enstrophy_half -> (3/8)(2 pi V0)^2 (CENTRAL4)", abs(out["enstrophy_half"] / (0.5 * om_exact) - 1) < 2e-3,
          "%.5f" % (out["enstrophy_half"] / (0.5 * om_exact)))
    check("paper scaling: enstrophy*(L/V0)^2 = 3/8", abs(out["enstrophy_half"] * (1 / (tp * V0)) ** 2 - 0.375) < 1e-3)
    check("eps_s = mu <|w|^2>", abs(out["eps_s"] - mu * out["omega2"]) < 1e-20)
    # KH: layers at 1/4, 3/4 on [0,1); M of the seed v = lambda sin(4 pi x) is lambda
    v = 0.01 * np.sin(4 * np.pi * X)
    velk = np.stack([np.where((Y > 0.25) & (Y < 0.75), -0.5, 0.5), v, 0 * X])
    Tk = np.where((Y > 0.25) & (Y < 0.75), 4.0, 1.0)
    pk = 0.6 + 0 * X
    uk = cons(pk / (R * Tk), velk, pk, g)
    e = H.kh_extra(np, uk, 1.0 / N, g, R)
    check("KH M of the seed = 0.01 (layers 1/4, 3/4)", abs(e["M"] - 0.01) < 1e-14, "%.15f" % e["M"])
    check("KH mixing width of a sharp step = 0", e["mixing_width_T_10_90"] == 0.0)
    f = H.kh_fields(np, uk, 1.0 / N, g, R)
    check("KH fields: 12 faces + 12 mid-planes, N x N", len(f) == 24 and all(a.shape == (N, N) for a in f.values()))
    pl = H.tgv_planes(np, u, 1.0 / N, g, R)
    ln = H.tgv_line_x(np, u, g, R)
    check("TGV planes [N,N] and the line along x [N]", pl["y_u"].shape == (N, N) and ln["u"].shape == (N,))
    check("line along x at y = z = 1/2: u = V0 sin(2 pi x) (cos y cos z ~ 1 there)",
          np.max(np.abs(ln["u"] - V0 * np.sin(tp * x) * np.cos(np.pi / N) ** 2)) < 1e-12)
    s = H.spectra(np, u, "TGV", g, R)
    check("E_T Parseval (all shells) = <T^2>/2", abs(np.sum(s["E_T"]) - 0.5 * np.mean(T ** 2)) < 1e-12)
    sn = H.snap(np, u, g, R, 16)
    check("snap: 6 fields (rho,u,v,w,p,T) at 16^3", sn.shape == (6, 16, 16, 16))


def test_post():
    import hl_post as HP
    root = tempfile.mkdtemp(prefix="hl_post_test_")
    try:
        ts = np.round(np.arange(0, 2001) * 0.01, 2)
        for rid, r in HC.RUNS.items():
            d = os.path.join(root, r["case"], rid)
            os.makedirs(d)
            if r["case"] == "TGV":
                tp = np.maximum(ts, 1e-3)
                Ek = np.where(ts < 8.4, 0.125, 0.125 * (tp / 8.4) ** -1.3)
                Ek = np.where(ts > 10, 0.125 * (10 / 8.4) ** -1.3 * (tp / 10) ** -2.0, Ek)
                cols = ["t_star", "Ek", "eps", "eps_num", "enstrophy", "u_rms", "omega_rms_mag", "rho_rms",
                        "mach_mean", "mach_max"]
                with open(os.path.join(d, "HTGV_%s_scalars.csv" % rid), "w") as fh:
                    fh.write("# s\n" + ",".join(cols) + "\n")
                    for i, t in enumerate(ts):
                        fh.write(",".join("%.17g" % v for v in (t, Ek[i], 0.01, 0.01, 1 + t, 0.2, 1.0, 0.1, 0.1, 0.3)) + "\n")
                np.savez(os.path.join(d, "HTGV_%s_snap64.npz" % rid),
                         **{"%s_t%dp0" % (q, k): np.full((4, 4, 4), 1.0 + (0.1 if rid == "HT3" else 0), np.float32)
                            for q in ("rho", "u") for k in (0, 1)})
                json.dump(dict(final_t=9.09, final_t_star=20.0, steps=1, plan=dict(dt=1e-3, dt_over_truth=0.9),
                               wall_s=3600.0, peak_GB=1.0, rule2_info=dict(max_rel_over_overlap={"E_kin": 1e-4})),
                          open(os.path.join(d, "DONE.json"), "w"))
            else:
                tk = ts[ts <= 5.0] if rid != "HK1" else ts[ts <= 3.1]
                with open(os.path.join(d, "HKH_%s_scalars%s.csv" % (rid, "_partial" if rid == "HK1" else "")), "w") as fh:
                    fh.write("t,M,KEy_max,Ek,urms_ratio,mach_mean,mach_max\n")
                    for t in tk:
                        fh.write("%.17g,%.17g,0.01,0.1,1.0,0.2,0.5\n" % (t, 0.01 * math.exp(t)))
                if rid == "HK1":
                    json.dump(dict(status="rho <= 0 at t = 3.11", t_last_clean=3.1, steps=9),
                              open(os.path.join(d, "FAILED.json"), "w"))
                else:
                    json.dump(dict(final_t=5.0, final_t_star=None, steps=1, plan=dict(dt=1e-3, dt_over_truth=0.9),
                                   wall_s=3600.0, peak_GB=1.0), open(os.path.join(d, "DONE.json"), "w"))
        rc = HP.main(["--out", root])
        check("post rc 0 with a guard-stopped KH run", rc == 0)
        fits = [ln.split(",") for ln in open(os.path.join(root, "post", "TGV_decay_fits.csv")) if ln.startswith("HT1,")]
        check("decay fits recover 1.3 and 2.0", sorted(round(float(f[3]), 9) for f in fits) == [1.3, 2.0], str(fits))
        rep = open(os.path.join(root, "REPORT.md")).read()
        check("REPORT names the KH guard stop and has no paper columns", "HK1 stopped" in rep and "paper" not in
              rep.split("## Runs")[1].split("## Rule 2")[0].lower())
        er = [ln for ln in open(os.path.join(root, "post", "TGV_errors.csv")) if ln.startswith("HT3,HT1,0,rho")]
        check("grid error HT3 vs HT1 = 0.1", len(er) == 1 and abs(float(er[0].split(",")[4]) - 0.1) < 1e-6)
        ta = [ln for ln in open(os.path.join(root, "post", "TGV_time_averages.csv")) if ln.startswith("HT1,")]
        check("time averages over [0,10] and [0,20]", len(ta) == 2)
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    test_plan()
    test_diag()
    test_post()
    print("FAILED: %s" % FAILS if FAILS else "ALL PASS")
    sys.exit(1 if FAILS else 0)
