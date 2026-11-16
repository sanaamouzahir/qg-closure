"""test_tgvh_jxf.py -- end-to-end tests of tgvh_run against the REAL JAX-Fluids on CPU at 32^3, t_end shortened to
0.05.   JAX_PLATFORMS=cpu <py> -B test_tgvh_jxf.py OUT
Checks: exact output times; t = 0 checks (K = 0.125, Mach within 3 %, <p> = p0); Parseval; planes and snapshot
products; the final restart state at t_end; checkpoint + resume == uninterrupted bit for bit; CFL 0.25 halves dt;
the probe with warm-up steps; JAX diag == numpy diag on the analytic IC."""
import csv
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import tgvh_cases as TC     # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print("%-62s %s %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)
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
    import tgvh_run as TR
    TC.T_END = 0.05
    for rid in TC.RUNS:
        TC.RUNS[rid]["N"] = 32
    rc = TR.main(["run", "--run", "TH3", "--out", out])
    check("TH3 rc 0", rc == 0, str(rc))
    d = os.path.join(out, "TGVH", "TH3")
    sc = rows(os.path.join(d, "TGVH_TH3_scalars.csv"))
    check("output times exact 0..0.05", [float(r["t"]) for r in sc] == [k / 100.0 for k in range(6)])
    c0 = json.load(open(os.path.join(d, "DONE.json")))["t0_checks"]
    check("t0 K = 0.125", abs(c0["K_t0"] - 0.125) < 1e-14, "%.15f" % c0["K_t0"])
    check("t0 Mach within 3 % of 0.28", abs(c0["mach_rel_dev"]) < 0.03, "%+.3f %%" % (100 * c0["mach_rel_dev"]))
    check("t0 <p> = p0", abs(c0["p_mean_t0"] - TC.p0_of(0.28)) < 1e-11)
    check("K_norm(0) = 1, eps_num = -dKdt", float(sc[0]["K_norm"]) == 1.0 and
          float(sc[3]["eps_num"]) == -float(sc[3]["dKdt"]))
    hdr = [ln for ln in open(os.path.join(d, "TGVH_TH3_spectra.csv")) if ln.startswith("# t=")]
    rel = max(abs(float(ln.split("rel_err=")[1])) for ln in hdr)
    check("Parseval in the spectra header", rel < 1e-12, "%.1e" % rel)
    z = np.load(os.path.join(d, "TGVH_TH3_planes.npz"))
    need = ["%s_%s_t0p0" % (f, p) for f in ("umag", "omag", "omz", "rho", "p") for p in ("xpi", "zpi2", "z0")]
    check("planes: 15 arrays at t0p0 + coords", all(k in z.files for k in need) and "x" in z.files)
    zs = np.load(os.path.join(d, "TGVH_TH3_snap64.npz"))
    check("snap (block 32 here) rho_t0p0", zs["rho_t0p0"].shape == (32, 32, 32))
    check("final restart state at t_end kept", os.path.exists(os.path.join(d, "work", "ckpt.npz")))
    # JAX-Fluids IC + jitted diag == numpy diag on the analytic IC
    import tgvh_diag as H
    N, h = 32, 2 * math.pi / 32
    x = (np.arange(N) + 0.5) * h
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    p = TC.p0_of(0.28) + (1 / 16.0) * (2 + np.cos(2 * Z)) * (np.cos(2 * X) + np.cos(2 * Y))
    P = np.stack([np.ones_like(X), np.sin(X) * np.cos(Y) * np.cos(Z), -np.cos(X) * np.sin(Y) * np.cos(Z), 0 * X, p])
    s = H.scalars(np, P, h, 1.4)
    worst = max(abs(s[k] - float(sc[0][k])) / abs(s[k]) for k in ("K", "enstrophy", "Etot", "mass", "p_max"))
    check("JAX-Fluids IC + jitted diag == numpy diag", worst < 1e-12, "%.1e" % worst)
    # resume (TH2 = same physics at N 32)
    r1 = TR.main(["run", "--run", "TH2", "--out", out, "--t-stop", "0.02"])
    r2 = TR.main(["run", "--run", "TH2", "--out", out])
    s2 = rows(os.path.join(out, "TGVH", "TH2", "TGVH_TH2_scalars.csv"))
    same = len(s2) == len(sc) and all(a[k] == b[k] for a, b in zip(s2, sc) for k in a if k != "wall_s")
    check("t-stop rc 98, resume rc 0, == uninterrupted bit for bit", r1 == 98 and r2 == 0 and same)
    # CFL 0.25
    TR.main(["run", "--run", "TH6", "--out", out])
    d6 = json.load(open(os.path.join(out, "TGVH", "TH6", "DONE.json")))
    d3 = json.load(open(os.path.join(out, "TGVH", "TH3", "DONE.json")))
    check("TH6 (CFL 0.25): dt_cfl about half of TH3's", abs(d6["dt_cfl_max"] / d3["dt_cfl_max"] - 0.5) < 0.02,
          "%.4f" % (d6["dt_cfl_max"] / d3["dt_cfl_max"]))
    # probe
    rc = TR.main(["probe", "--run", "TH1", "--out", out, "--warm", "3", "--steps", "3"])
    pj = json.load(open(os.path.join(out, "probes", "TH1_N32", "PROBE.json")))
    check("probe rc 0, steady step > 0, warm-up timed apart", rc == 0 and pj["steady_step_s"] > 0 and pj["warm_s"] > 0,
          "steady %.3f s, warm %.1f s" % (pj["steady_step_s"], pj["warm_s"]))
    print("FAILED: %s" % FAILS if FAILS else "ALL PASS")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
