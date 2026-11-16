"""test_hl_jxf.py -- end-to-end test of hl_run against the REAL truth code (grid_study, ARK3, sfc, recorders) on CPU at
32^3, end times shortened to t* = 0.05 (TGV) / t = 0.05 (KH).  Needs the truth env (hl_env.sh).
    JAX_PLATFORMS=cpu HL_TGV_TSTAR_END=0.05 HL_KH_T_END=0.05 <py> -B test_hl_jxf.py OUT
Checks: output times exact; rule 1 (case.json / numerical_setup.json sha256 == the truth runs' run_info values);
truth recorders' products written; checkpoint + resume == uninterrupted bit for bit; KH products; the probe."""
import csv
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import hl_cases as HC     # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print("%-64s %s %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)
    if not ok:
        FAILS.append(name)


def rows(p):
    with open(p) as fh:
        return list(csv.DictReader([ln for ln in fh if not ln.startswith("#")]))


def main(out):
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    import hl_run as HR
    for rid in ("HT3", "HT2", "HK3", "HT1"):
        HC.RUNS[rid]["N"] = 32
    rc = HR.main(["run", "--run", "HT3", "--out", out])
    check("HT3 (32^3) rc 0", rc == 0, str(rc))
    d = os.path.join(out, "TGV", "HT3")
    sc = rows(os.path.join(d, "HTGV_HT3_scalars.csv"))
    check("t* = 0, 0.01, .., 0.05 exact", [float(r["t_star"]) for r in sc] == [k / 100.0 for k in range(6)],
          str([r["t_star"] for r in sc]))
    check("Ek(0) = 1/8 in paper units (Ek/(rho0 V0^2) of the truth IC)", abs(float(sc[0]["Ek"]) - 0.125) < 0.02,
          sc[0]["Ek"])
    info = json.load(open(os.path.join(d, "run_info.json")))
    tdir = os.environ.get("HL_TRUTH_RUNINFO_DIR")
    if tdir:
        ti = json.load(open(os.path.join(tdir, "TGV_N64_dtx1", "run_info.json")))
        check("rule 1: case.json sha256 == the truth's", info["truth_build_info"]["case_file_sha256"] ==
              ti["case_file_sha256"], info["case_json_sha256"][:16])
        check("rule 1: numerical_setup.json sha256 == the truth's", info["truth_build_info"]["numerical_setup_sha256"]
              == ti["numerical_setup_sha256"])
        check("same smooth-flux d and reconstruction as the truth", info["truth_build_info"]["d"] == ti["d"] and
              info["truth_build_info"]["recon"] == ti["recon"])
    for f in ("steps.npz", "truth_scalars.json", "truth_spectra.npz", "tier3_static.npz", "solves.json",
              "HTGV_HT3_spectra.csv", "HTGV_HT3_snap64.npz", "case.json", "numerical_setup.json", "DONE.json"):
        check("product %s" % f, os.path.exists(os.path.join(d, f)))
    import numpy as np
    z = np.load(os.path.join(d, "steps.npz"))
    check("rec_steps: one Tier 1 row per step", "t1_step" in z.files and len(z["t1_step"]) ==
          json.load(open(os.path.join(d, "DONE.json")))["steps"], str(z.files[:4]))
    rc1 = HR.main(["run", "--run", "HT2", "--out", out, "--t-stop", str(0.02 * HC.TGV_TC)])
    rc2 = HR.main(["run", "--run", "HT2", "--out", out])
    s2 = rows(os.path.join(out, "TGV", "HT2", "HTGV_HT2_scalars.csv"))
    same = len(s2) == len(sc) and all(a[k] == b[k] for a, b in zip(s2, sc) for k in a if k != "wall_s")
    check("t-stop 98, resume 0, == uninterrupted bit for bit", rc1 == 98 and rc2 == 0 and same, "%s %s" % (rc1, rc2))
    rc = HR.main(["run", "--run", "HK3", "--out", out])
    dk = os.path.join(out, "KH", "HK3")
    ks = rows(os.path.join(dk, "HKH_HK3_scalars.csv"))
    check("HK3 rc 0, t exact, urms_ratio(0) = 1", rc == 0 and [float(r["t"]) for r in ks] ==
          [k / 100.0 for k in range(6)] and float(ks[0]["urms_ratio"]) == 1.0)
    fz = np.load(os.path.join(dk, "HKH_HK3_fields.npz"))
    check("KH fields at t0p0: faces rho/T, mid-planes rho/T/v/omag", all(k in fz.files for k in (
        "rho_xm_t0p0", "T_zp_t0p0", "v_z05_t0p0", "omag_x05_t0p0")))
    rc = HR.main(["probe", "--run", "HT1", "--out", out, "--warm", "1", "--steps", "2"])
    pj = json.load(open(os.path.join(out, "probes", "HT1", "PROBE.json")))
    check("probe rc 0, steady step > 0", rc == 0 and pj["steady_step_s"] > 0, "%.2f s" % pj["steady_step_s"])
    print("FAILED: %s" % FAILS if FAILS else "ALL PASS")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
