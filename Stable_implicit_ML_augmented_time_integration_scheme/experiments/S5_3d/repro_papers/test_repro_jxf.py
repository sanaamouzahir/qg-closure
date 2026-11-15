"""test_repro_jxf.py -- end-to-end tests of repro_run against the REAL JAX-Fluids (ORCD venv), on CPU at 32^3 with the
end times shortened to 0.05 (and the probe path for the t = 5 products).   JAX_PLATFORMS=cpu <py> -B test_repro_jxf.py OUT
Checks: forced output times exact; t = 0 checks; Parseval in the spectra header; products present; checkpoint +
resume reproduces an uninterrupted run bit for bit; TP7 fixed dt; KH t = 0 identities; the probe (all products incl.
structure functions and transverse spectra); JAX diagnostics == numpy diagnostics on the same state."""
import csv
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repro_cases as RC     # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print("%-60s %s %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)
    if not ok:
        FAILS.append(name)


def rows(path):
    with open(path) as fh:
        return list(csv.DictReader([ln for ln in fh if not ln.startswith("#")]))


def main(out):
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    import jax
    jax.config.update("jax_enable_x64", True)
    import repro_run as RR
    RC.T_END.update(TGV=0.05, KH=0.05)
    for rid in ("TP10", "TP9", "TP7", "KS5", "TP1", "KS1"):
        RC.RUNS[rid]["N"] = 32
    # 1. TP10 uninterrupted
    rc = RR.main(["run", "--run", "TP10", "--out", out])
    check("TP10 rc 0", rc == 0, str(rc))
    d = os.path.join(out, "TGV_PengYang2018", "TP10")
    sc = rows(os.path.join(d, "TGV_TP10_scalars.csv"))
    ts = [float(r["t"]) for r in sc]
    check("forced output times exact (0, 0.01, .., 0.05)", ts == [k / 100.0 for k in range(6)], str(ts))
    done = json.load(open(os.path.join(d, "DONE.json")))
    c0 = done["t0_checks"]
    check("t0 Ek ~ 0.125", abs(c0["Ek_t0"] - 0.125) < 2e-3, "%.6f" % c0["Ek_t0"])
    check("t0 mach_max ~ Ma", abs(c0["mach_max_t0"] - 0.5) < 0.02, "%.4f" % c0["mach_max_t0"])
    check("t0 mean rho = 1", abs(c0["rho_mean_t0"] - 1.0) < 1e-13)
    check("t0 mu(1) = 1/400", abs(c0["mu_at_T1"] - 1 / 400.) < 1e-18)
    hdr = [ln for ln in open(os.path.join(d, "TGV_TP10_spectra.csv")) if ln.startswith("# t=")]
    rel = max(abs(float(ln.split("rel_err=")[1])) for ln in hdr)
    check("Parseval in spectra header (|rel| < 1e-12)", rel < 1e-12 and len(hdr) == 1, "%.2e, %d times" % (rel, len(hdr)))
    z = np.load(os.path.join(d, "TGV_TP10_planes.npz"))
    check("planes: x_umag_t0p0 (N x N) + coords", "x_umag_t0p0" in z.files and z["x_umag_t0p0"].shape == (32, 32)
          and "z" in z.files, str(sorted(z.files)[:6]))
    check("Ek decreases slowly and eps > 0", float(sc[-1]["eps"]) > 0 and abs(float(sc[-1]["Ek"]) - 0.125) < 0.01)
    # numpy diagnostics on the analytic IC == the run's t = 0 row
    import repro_diag as D
    N = 32
    x = (np.arange(N) + 0.5) * 2 * math.pi / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    pert = (1.0 / 16.0) * (np.cos(2 * X) + np.cos(2 * Y)) * (np.cos(2 * Z) + 2.0)
    P = np.stack([1 + pert, np.sin(X) * np.cos(Y) * np.cos(Z), -np.cos(X) * np.sin(Y) * np.cos(Z), 0 * X,
                  (1 + pert) / (1.4 * 0.25)])
    s = D.tgv_scalars(np, P, 2 * math.pi / N, 1.4, RC.R_gas(0.5))
    worst = max(abs(s[k] - float(sc[0][k])) / max(abs(s[k]), 1e-30) for k in ("Ek", "omega2", "rho_rms", "Etot", "mass"))
    check("JAX-Fluids IC + jitted diag == numpy diag on the analytic IC", worst < 1e-12, "%.2e" % worst)
    # 2. checkpoint + resume (TP9 = same physics at N 32)
    rc1 = RR.main(["run", "--run", "TP9", "--out", out, "--t-stop", "0.02"])
    check("TP9 stops at --t-stop with rc 98", rc1 == 98, str(rc1))
    check("TP9 checkpoint written", os.path.exists(os.path.join(out, "TGV_PengYang2018", "TP9", "work", "ckpt.npz")))
    rc2 = RR.main(["run", "--run", "TP9", "--out", out])
    check("TP9 resume rc 0", rc2 == 0, str(rc2))
    s9 = rows(os.path.join(out, "TGV_PengYang2018", "TP9", "TGV_TP9_scalars.csv"))
    same = len(s9) == len(sc) and all(a[k] == b[k] for a, b in zip(s9, sc) for k in a if k != "wall_s")
    check("resume == uninterrupted, bit for bit (all columns but wall_s)", same)
    d9 = json.load(open(os.path.join(out, "TGV_PengYang2018", "TP9", "DONE.json")))
    check("resume: steps equal, 2 segments", d9["steps"] == done["steps"] and len(d9["segments"]) == 2,
          "%d vs %d, %d seg" % (d9["steps"], done["steps"], len(d9["segments"])))
    rc3 = RR.main(["run", "--run", "TP9", "--out", out])
    check("DONE run is skipped (rc 0)", rc3 == 0)
    # 3. TP7 fixed dt 5e-4
    RR.main(["run", "--run", "TP7", "--out", out])
    d7 = json.load(open(os.path.join(out, "TGV_PengYang2018", "TP7", "DONE.json")))
    check("TP7: 100 steps of 5e-4 to t = 0.05", d7["steps"] == 100 and abs(d7["dt_max"] - 5e-4) < 1e-15 and
          abs(d7["dt_min"] - 5e-4) < 1e-12, "%d steps dt [%r, %r]" % (d7["steps"], d7["dt_min"], d7["dt_max"]))
    # 4. KH
    RR.main(["run", "--run", "KS5", "--out", out])
    dk = os.path.join(out, "KH_SanMaulik2018", "KS5")
    k0 = json.load(open(os.path.join(dk, "DONE.json")))["t0_checks"]
    check("KH t0 Ek = 0.187575", abs(k0["Ek_t0"] - 0.187575) < 1e-13, "%.15f" % k0["Ek_t0"])
    check("KH t0 rho in {1,2} only", k0["rho_cells_not_1_or_2"] == 0)
    ks = rows(os.path.join(dk, "KH_KS5_scalars.csv"))
    check("KH t0 M = 0.01, urms_ratio = 1", abs(float(ks[0]["M"]) - 0.01) < 1e-14 and float(ks[0]["urms_ratio"]) == 1.0)
    check("KH times exact", [float(r["t"]) for r in ks] == [k / 100.0 for k in range(6)])
    zf = np.load(os.path.join(dk, "KH_KS5_fields.npz"))
    check("KH fields: faces + mid planes at t0p0", all(k in zf.files for k in ("rho_xm_t0p0", "rho_zp_t0p0", "v_z0_t0p0",
                                                                               "omag_x0_t0p0")))
    zs = np.load(os.path.join(dk, "KH_KS5_snap64.npz"))
    check("KH snap (block 32 in the test) at t0p0", zs["rho_t0p0"].shape == (32, 32, 32))
    # 5. probes (all products incl. t = 5 ones)
    for rid in ("TP1", "KS1"):
        rc = RR.main(["probe", "--run", rid, "--out", out, "--steps", "3"])
        pj = json.load(open(os.path.join(out, "probes", "%s_N32" % rid, "PROBE.json")))
        check("probe %s rc 0, step_s > 0" % rid, rc == 0 and pj["step_s"] > 0, "%.3f s/step" % pj["step_s"])
    print("FAILED: %s" % FAILS if FAILS else "ALL PASS")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
