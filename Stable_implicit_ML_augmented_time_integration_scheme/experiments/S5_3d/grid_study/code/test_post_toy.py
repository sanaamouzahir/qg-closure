"""test_post_toy.py -- postprocess.py on the ONE toy fixture (toy_fixture.make_tree: the REAL grid_study.run() with a fake
operator, CPU jax).  Every new quantity is checked against an independent hand computation (different code path: explicit
slicing restriction, np.histogram shells, python loops); the original tables are checked unchanged against the
postprocess.py of commit 4fc44291 (git show) run on the same tree.

    <u1venv python> -I test_post_toy.py [--tree DIR]       (DIR reused when it holds a finished tree; built once otherwise)
Exit 0 all pass.
"""
import argparse
import csv
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import toy_fixture as TF        # noqa: E402
import postprocess as PP        # noqa: E402

OLD_COMMIT = "4fc44291"
FAILS = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def close(a, b, tol=1e-10):
    a, b = float(a), float(b)
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= tol * max(1.0, abs(b))


def rcsv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------------------------------------ hand computations
def hand_restrict(u, m):
    """block mean by explicit sub-sampling sums (not reshape)"""
    r = u.shape[-1] // m
    acc = np.zeros((u.shape[0], m, m, m))
    for i in range(r):
        for j in range(r):
            for k in range(r):
                acc += u[:, i::r, j::r, k::r]
    return acc / r ** 3


def hand_prim(u, g, R):
    rho = u[0]
    vx, vy, vz = u[1] / rho, u[2] / rho, u[3] / rho
    p = (g - 1.0) * (u[4] - 0.5 * rho * (vx * vx + vy * vy + vz * vz))
    return np.stack([vx, vy, vz]), p / (rho * R)


def hand_E_u(u):
    """kinetic-energy shell spectrum by np.histogram over |k| with half-integer edges"""
    N = u.shape[-1]
    v = u[1:4] / u[0]
    e = np.zeros(N ** 3)
    for c in range(3):
        e += 0.5 * np.abs(np.fft.fftn(v[c]).ravel() / N ** 3) ** 2
    k = np.fft.fftfreq(N) * N
    K = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2).ravel()
    nb = int(math.ceil(math.sqrt(3.0) * N / 2.0)) + 2
    h, _ = np.histogram(K, bins=np.arange(nb + 1) - 0.5, weights=e)
    return h


def l2rel(a, b):
    return math.sqrt(float(np.sum((a - b) ** 2))) / math.sqrt(float(np.sum(b ** 2)))


def linfrel(a, b):
    return float(np.max(np.abs(a - b))) / float(np.max(np.abs(b)))


# ------------------------------------------------------------------------------------------------ tree
def build_tree(base):
    root = os.path.join(base, "runs")
    done = os.path.join(base, "TREE_DONE")
    if not os.path.exists(done):
        # the fixture's explicit fake diffusion at NU = 0.01 is unstable at 128^3 (NU dt / dx^2 = 0.35 > the RK3
        # limit, guard fires at step 24): a smaller NU here, the fixture file itself untouched
        TF.NU = 0.002
        gs = TF.install(TF.load_gs())
        TF.make_tree(root, "TGV", grids=(32, 64, 128), half=(32, 64), gs=gs)
        TF.make_tree(root, "KH", grids=(32, 64), half=(32,), gs=gs)
        open(done, "w").write("ok")
    ss = os.path.join(base, "stored", "run_ltj2", "reference_start", "TGVL_64", "h4_000000.npy")
    if not os.path.exists(ss):
        TF.make_stored_start(ss, 64)
    return root, os.path.join(base, "stored")


def run_old(root, out, case):
    src = subprocess.run(["git", "show", "%s:./postprocess.py" % OLD_COMMIT], cwd=HERE, capture_output=True, text=True)
    if src.returncode != 0:
        return None
    d = tempfile.mkdtemp(prefix="oldpp_", dir=os.path.dirname(out))
    p = os.path.join(d, "postprocess_old.py")
    open(p, "w").write(src.stdout)
    rc = subprocess.run([sys.executable, "-I", "-B", p, "--root", root, "--case", case, "--out", out]).returncode
    return rc


# ------------------------------------------------------------------------------------------------ tests
def test_typed_columns():
    rows = [dict(a=1, b="x", c=None, d=True), dict(a=2.5, b="y", c=3.0, d=False, e=[1])]
    k = PP.typed_columns(rows)
    check(k == dict(a="float", b="str", c="float", d="bool", e="other"), "typed_columns kinds %s" % k)
    check(PP.numeric_columns(rows) == ["a", "c"], "numeric_columns excludes str/bool/other")


def test_tgv(root, stored, outbase):
    case = "TGV"
    new = os.path.join(outbase, "new")
    rc = PP.main(["--root", root, "--case", case, "--out", new, "--stored-start-root", stored, "--no-png"])
    check(rc == 0, "postprocess TGV rc 0")
    o = os.path.join(new, case)
    g, R = TF.GAS
    info64 = json.load(open(os.path.join(root, "TGV_N64_dtx1", "run_info.json")))
    check(list(info64["gas"]) == [g, R], "run_info gas = fixture gas")

    # every table states its population
    for p in glob.glob(os.path.join(o, "*.csv")):
        hdr = open(p).readline().strip().split(",")
        check(hdr[-1] == "population", "population column in %s" % os.path.basename(p))
    popi = {r["file"] for r in rcsv(os.path.join(o, "POPULATION.csv"))}
    check({os.path.basename(p) for p in glob.glob(os.path.join(o, "*.csv"))} - {"POPULATION.csv"} <= popi,
          "POPULATION.csv indexes every table")

    # B1
    ref = np.load(os.path.join(stored, "run_ltj2", "reference_start", "TGVL_64", "h4_000000.npy"))
    for dtx in ("1", "0p5"):
        u = np.load(os.path.join(root, "TGV_N64_dtx%s" % dtx, "field_spinup_end_t0_N64.npy"))
        rows = [r for r in rcsv(os.path.join(o, "t0_vs_stored_start.csv")) if r["run"] == "TGV_N64_dtx%s" % dtx]
        check(len(rows) == 6, "B1 rows per variable + all, dtx %s" % dtx)
        for j, r in enumerate(rows):
            x, y = (u, ref) if r["variable"] == "all" else (u[j], ref[j])
            check(close(r["rel_l2"], l2rel(x, y)) and close(r["rel_linf"], linfrel(x, y)),
                  "B1 %s dtx %s rel l2 / linf vs hand" % (r["variable"], dtx))

    # B3 fields_diff: velocity / temperature / linf, t = 0 included
    fd = rcsv(os.path.join(o, "fields_diff.csv"))
    check(any(r["when"] == "t0_initial" for r in fd), "B3 t = 0 rows present")
    for when in ("t0_initial", "window_end_T"):
        A = np.load(os.path.join(root, "TGV_N64_dtx1", "field_%s_N64.npy" % when))
        B = hand_restrict(np.load(os.path.join(root, "TGV_N128_dtx1", "field_%s_N128.npy" % when)), 64)
        r = [r for r in fd if r["when"] == when and r["common_grid"] == "64" and r["grid"] == "64" and r["against"] == "128"]
        check(len(r) == 1, "B3 row %s 64 vs 128" % when)
        r = r[0]
        va, Ta = hand_prim(A, g, R)
        vb, Tb = hand_prim(B, g, R)
        check(close(r["vel_rel_l2"], l2rel(va, vb), 1e-8) and close(r["vel_rel_linf"], linfrel(va, vb), 1e-8),
              "B3 velocity l2 / linf vs hand (%s)" % when)
        check(close(r["T_rel_l2"], l2rel(Ta, Tb), 1e-8) and close(r["T_rel_linf"], linfrel(Ta, Tb), 1e-8),
              "B3 temperature l2 / linf vs hand (%s)" % when)
        check(close(r["rel_linf_rho"], linfrel(A[0], B[0]), 1e-8) and close(r["rel_linf_all"], linfrel(A, B), 1e-8),
              "B3 conserved linf vs hand (%s)" % when)
        check(close(r["rho"], l2rel(A[0], B[0]), 1e-8), "fields_diff rho l2 vs hand (%s)" % when)

    # B2: restricted spectra vs np.histogram shells; recompute check
    for when in ("spinup_end_t0", "window_end_T"):
        z = np.load(os.path.join(o, "spectra_common64_%s.npz" % when))
        A = np.load(os.path.join(root, "TGV_N64_dtx1", "field_%s_N64.npy" % when))
        B = hand_restrict(np.load(os.path.join(root, "TGV_N128_dtx1", "field_%s_N128.npy" % when)), 64)
        hA, hB = hand_E_u(A), hand_E_u(B)
        at = 1e-13 * hA.sum()                         # FFT round-off floor of the tiny high shells (sum = Parseval total)
        check(np.allclose(z["E_u__N64"], hA, rtol=1e-10, atol=at), "B2 own 64 E_u vs hand shells (%s)" % when)
        check(np.allclose(z["E_u__N128"], hB, rtol=1e-10, atol=at), "B2 restricted 128->64 E_u vs hand (%s)" % when)
        rr = z["ratio_E_u__N64_over_N128"]
        sel = np.arange(1, 33)[hB[1:33] > 1e-8 * hB.sum()]
        check(sel.size >= 1 and np.allclose(rr[sel], hA[sel] / hB[sel], rtol=1e-6),
              "B2 ratio coarse / restricted-fine on %d shells above round-off (%s)" % (sel.size, when))
    br = rcsv(os.path.join(o, "spectral_ratio_restricted.csv"))
    check(len(br) > 0 and {"E_u", "E_p", "E_u_sol"} <= {r["spectrum"] for r in br}, "B2 cutoff table, new spectra in it")
    ck = rcsv(os.path.join(o, "spectra_recompute_check.csv"))
    real = [r for r in ck if abs(float(r["sum_run"])) > 1e-20]      # round-off-only spectra (sum ~ 1e-29) excluded
    check(len(real) > 0 and max(float(r["rel_l2_numpy_vs_run"]) for r in real) < 1e-10,
          "B2 numpy shell_spectra == run spectrum at the same step, %d of %d rows above round-off (max %s)" %
          (len(real), len(ck), max(float(r["rel_l2_numpy_vs_run"]) for r in real) if real else None))

    # B4 / B7 per sample, hand loops
    for N in (32, 64, 128):
        rows = rcsv(os.path.join(o, "scalars_%d.csv" % N))
        sj = json.load(open(os.path.join(root, "TGV_N%d_dtx1" % N, "scalars.json")))
        P = np.load(os.path.join(root, "TGV_N%d_dtx1" % N, "spectra.npz"))
        mu = float(json.load(open(os.path.join(root, "TGV_N%d_dtx1" % N, "run_info.json")))["mu"]["value"])
        worst = 0.0
        ok = True
        for i in (0, len(sj) // 2, len(sj) - 1):
            s, r = sj[i], rows[i]
            E, W = P["E_u"][i], P["enstrophy_spectrum"][i]
            nu = mu / s["rho_mean"]
            e1 = sum(E[k] for k in range(1, E.size))
            hand = dict(
                nu=nu,
                kmax_eta_visc=math.pi * N * (nu ** 3 / (s["eps_visc"] / s["rho_mean"])) ** 0.25
                if s["eps_visc"] > 0 else float("nan"),
                kmax_eta_dEkin=math.pi * N * (nu ** 3 / (-s["dEkin_dt"] / s["rho_mean"])) ** 0.25
                if -s["dEkin_dt"] > 0 else float("nan"),
                L_int=(math.pi / 2) * sum(E[k] / (2 * math.pi * k) for k in range(1, E.size)) / e1,
                lambda_taylor=math.sqrt(5.0 * e1 / (0.5 * sum(W))),
                corner_energy_share=sum(E[k] for k in range(N // 2 + 1, E.size)) / e1,
                diss_range_frac_k_gt_N12=sum(W[k] for k in range(E.size) if k > N / 12.0) / sum(W),
                diss_range_frac_k_gt_5=sum(W[k] for k in range(6, E.size)) / sum(W),
                enstrophy_FD_over_spectral=s["enstrophy"] / s["enstrophy_spectral"],
                gradv2_FD_over_spectral=s["grad_v_rms"] ** 2 / sum(W))
            for k, v in hand.items():
                if not close(r[k], v, 1e-9):
                    ok = False
                    print("   mismatch N %d i %d %s: %s vs %s" % (N, i, k, r[k], v))
            for sp, sc in (("E_u", "v_rms"), ("E_uu", "u_rms"), ("E_T", "T_rms"), ("E_rho", "rho_rms")):
                worst = max(worst, abs(float(r["parseval_rel_%s" % sp])))
        check(ok, "B4/B7 columns vs hand loops, N %d" % N)
        check(worst < 1e-10, "B7 Parseval identity holds on the run's spectra, N %d (max %.2e)" % (N, worst))
        # the original columns of scalars_N unchanged in value against scalars.json
        check(all(close(rows[i]["E_kin"], sj[i]["E_kin"], 1e-15) for i in range(len(sj))), "scalars_%d E_kin = json" % N)

    # B6
    te = rcsv(os.path.join(o, "time_error_scalars.csv"))
    tp = rcsv(os.path.join(o, "time_error_spectra.csv"))
    for N in (32, 64):
        s1 = json.load(open(os.path.join(root, "TGV_N%d_dtx1" % N, "scalars.json")))
        s2 = json.load(open(os.path.join(root, "TGV_N%d_dtx0p5" % N, "scalars.json")))
        t2 = {round(r["t"], 12): r for r in s2}
        r_ = [r for r in te if r["grid"] == str(N) and r["quantity"] == "E_kin"]
        check(len(r_) == len(s1), "B6 every sample of N %d has an E_kin row (%d vs %d)" % (N, len(r_), len(s1)))
        ok = all(close(r["diff"], s1[i]["E_kin"] - t2[round(s1[i]["t"], 12)]["E_kin"], 1e-12) and
                 close(r["est_time_error_dt"], 8.0 / 7.0 * float(r["diff"]), 1e-12) for i, r in enumerate(r_))
        check(ok, "B6 E_kin dt - dt/2 vs hand, N %d" % N)
        qs = {r["quantity"] for r in te if r["grid"] == str(N)}
        check({"enstrophy_spectral", "mom_mean_x", "T_max"} <= qs, "B6 covers new and old scalars, N %d" % N)
        P1 = np.load(os.path.join(root, "TGV_N%d_dtx1" % N, "spectra.npz"))
        P2 = np.load(os.path.join(root, "TGV_N%d_dtx0p5" % N, "spectra.npz"))
        i = len(s1) - 1
        j = list(np.round(P2["t"], 12)).index(round(float(P1["t"][i]), 12))
        rr = [r for r in tp if r["grid"] == str(N) and r["spectrum"] == "E_p" and close(r["t"], P1["t"][i], 1e-12)]
        check(len(rr) == 1 and close(rr[0]["rel_l2_over_bins"], l2rel(P1["E_p"][i], P2["E_p"][j]), 1e-9),
              "B6 E_p spectrum dt vs dt/2 at the last sample vs hand, N %d" % N)

    # new run outputs tabled
    rr = rcsv(os.path.join(o, "run_records.csv"))
    keys = {(r["run"], r["file"], r["key"]) for r in rr}
    check(any(k[2].startswith("ledger.") for k in keys), "run_records holds result.json ledger")
    check(any(k[2] == "n_segments" for k in keys), "run_records holds n_segments")
    check(any(k[2].startswith("provenance") for k in keys), "run_records holds run_info provenance")
    sv = rcsv(os.path.join(o, "solves_TGV_N64_dtx1.csv"))
    sj = json.load(open(os.path.join(root, "TGV_N64_dtx1", "solves.json")))
    check(len(sv) == len(sj["rows"]) and set(sj["columns"]) <= set(sv[0]), "solves table = solves.json rows")
    st = {r["run"]: r for r in rcsv(os.path.join(o, "runs_status.csv"))}
    check(st["TGV_N128_dtx0p5"]["present"] == "False" and st["TGV_N64_dtx1"]["complete"] == "True",
          "runs_status lists missing and complete runs")
    check(os.path.exists(os.path.join(o, "spectral_ratio_E_mom.npz")), "own-spectrum ratios for the new shell spectra")

    # old outputs unchanged
    old = os.path.join(outbase, "old")
    rc = run_old(root, old, case)
    check(rc == 0, "old postprocess (%s) ran on the toy tree, rc %s" % (OLD_COMMIT, rc))
    if rc == 0:
        compare_old(os.path.join(old, case), o)


def compare_old(od, nd):
    for p in sorted(glob.glob(os.path.join(od, "*.csv"))):
        b = os.path.basename(p)
        A, B = rcsv(p), rcsv(os.path.join(nd, b))
        ok = len(B) >= len(A)
        bad = None
        for i, ra in enumerate(A):
            if not ok:
                break
            rb = B[i]
            for k, v in ra.items():
                if rb.get(k) != v:
                    ok, bad = False, (i, k, v, rb.get(k))
                    break
        check(ok, "old table %s unchanged (old rows / columns, %d rows)%s" % (b, len(A), "" if ok else " first diff %s"
                                                                              % (bad,)))
    for p in sorted(glob.glob(os.path.join(od, "*.npz"))):
        b = os.path.basename(p)
        A, B = np.load(p), np.load(os.path.join(nd, b))
        check(all(k in B.files and np.array_equal(A[k], B[k]) for k in A.files), "old %s unchanged" % b)


def test_kh(root, outbase):
    rc = PP.main(["--root", root, "--case", "KH", "--out", os.path.join(outbase, "new"), "--stored-start-root",
                  os.path.join(outbase, "nowhere"), "--no-png"])
    check(rc == 0, "postprocess KH rc 0 (stored start missing, 128 missing)")
    o = os.path.join(outbase, "new", "KH")
    b1 = rcsv(os.path.join(o, "t0_vs_stored_start.csv"))
    check(all(r["status"].startswith("missing") for r in b1), "B1 missing stored start recorded, not crashed")
    c1 = rcsv(os.path.join(o, "spectral_cutoff_1d.csv"))
    names = {r["spectrum"] for r in c1}
    check({"E1x_slab_u_y025", "E1x_u_y025"} <= names, "1-D spectra (row and slab) tabled")
    pop = {r["spectrum"]: r["population"] for r in c1}
    check("same physical slab" in pop["E1x_slab_u_y025"] and "NOT the same" in pop["E1x_u_y025"],
          "1-D population states slab vs row offset")
    P32 = np.load(os.path.join(root, "KH_N32_dtx1", "spectra.npz"))
    P64 = np.load(os.path.join(root, "KH_N64_dtx1", "spectra.npz"))
    z = np.load(os.path.join(o, "spectral_ratio_1d_E1x_slab_T_y075.npz"))
    i = 3
    check(np.allclose(z["ratio_32_over_64"][i], P32["E1x_slab_T_y075"][i, :17] / P64["E1x_slab_T_y075"][i, :17]),
          "1-D slab ratio vs hand")
    s = rcsv(os.path.join(o, "scalars_32.csv"))
    check("theta_momentum_growth_rate" in s[0] and "kmax_eta_visc" in s[0], "KH scalars: growth rate + B4 columns")


def test_missing(root, outbase):
    """one grid only, and a flow with no runs at all: still per flow, no crash"""
    r1 = os.path.join(outbase, "one_grid")
    if not os.path.isdir(os.path.join(r1, "TGV_N32_dtx1")):
        shutil.copytree(os.path.join(root, "TGV_N32_dtx1"), os.path.join(r1, "TGV_N32_dtx1"))
    rc = PP.main(["--root", r1, "--case", "TGV", "--out", os.path.join(outbase, "one"), "--no-png"])
    check(rc == 0 and os.path.exists(os.path.join(outbase, "one", "TGV", "scalars_32.csv")), "one grid: rc 0, scalars")
    rc = PP.main(["--root", r1, "--case", "TGC", "--out", os.path.join(outbase, "one"), "--no-png"])
    st = rcsv(os.path.join(outbase, "one", "TGC", "runs_status.csv"))
    check(rc == 0 and len(st) == 5 and all(r["present"] == "False" for r in st), "no runs: rc 0, status lists all 5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=None)
    a = ap.parse_args()
    base = a.tree or tempfile.mkdtemp(prefix="post_toy_")
    root, stored = build_tree(base)
    outbase = tempfile.mkdtemp(prefix="pp_out_", dir=base)
    test_typed_columns()
    test_tgv(root, stored, outbase)
    test_kh(root, outbase)
    test_missing(root, outbase)
    print("%d FAIL" % len(FAILS) if FAILS else "ALL PASS")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
