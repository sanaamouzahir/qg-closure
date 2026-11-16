"""tgvh_post.py -- spec 4.5 post-processing of the high-Re TGV campaign (numpy only; reads the per-run CSV/npz, the
64^3 snapshots only).   python -B tgvh_post.py --out ROOT [--force]
Writes ROOT/post/TGVH_errors.csv, TGVH_apparent_order.csv, TGVH_decay_fits.csv, TGVH_peaks.csv, TGVH_timestep.csv and
ROOT/REPORT.md.  Lock file post/POST_LOCK (the two jobs never run it twice)."""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
for _p in (HERE, PARENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import repro_post as RP          # noqa: E402  (read_csv, write, apparent_order: unchanged helpers)
import tgvh_cases as TC          # noqa: E402

GOFFREY_TABLE1 = {"TGV0.05": ((1.26, 0.01), (1.828, 0.002)), "TGV10": ((1.27, 0.02), (1.865, 0.004)),
                  "TGV50": ((1.28, 0.05), (1.92, 0.01))}
WINDOWS = (("8.4<=t<=10", 8.4, 10.0, True), ("10<t<=20", 10.0, 20.0, False))


def rdir(root, rid):
    return os.path.join(root, "TGVH", rid)


def scal(root, rid):
    rows = RP.read_csv(os.path.join(rdir(root, rid), "TGVH_%s_scalars.csv" % rid))
    return {round(r["t"], 6): r for r in rows}


def powerfit(t, K):
    """K = A t^-n by least squares on (log t, log K): (n, standard error of n, points)"""
    x, y = np.log(t), np.log(K)
    m = len(x)
    xm = x.mean()
    sxx = np.sum((x - xm) ** 2)
    slope = np.sum((x - xm) * (y - y.mean())) / sxx
    resid = y - (y.mean() + slope * (x - xm))
    se = math.sqrt(np.sum(resid ** 2) / (m - 2) / sxx) if m > 2 else float("nan")
    return -float(slope), float(se), m


def local_peaks(t, y, lo=4.0, hi=16.0, frac=0.7, smooth=21):
    """local maxima of a 21-point (0.2 time unit) running mean in [lo, hi] with value >= frac * its max"""
    k = np.ones(smooth) / smooth
    ys = np.convolve(y, k, mode="same")
    sel = (t >= lo) & (t <= hi)
    idx = [i for i in range(1, len(t) - 1) if sel[i] and ys[i] >= ys[i - 1] and ys[i] > ys[i + 1]]
    top = max(ys[sel]) if np.any(sel) else float("nan")
    return [(float(t[i]), float(ys[i])) for i in idx if ys[i] >= frac * top]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    root = a.out
    post = os.path.join(root, "post")
    os.makedirs(post, exist_ok=True)
    lock = os.path.join(post, "POST_LOCK")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, ("%s job %s\n" % (time.strftime("%c"), os.environ.get("SLURM_JOB_ID"))).encode())
        os.close(fd)
    except FileExistsError:
        if not a.force:
            print("post: %s exists; --force to rerun" % lock)
            return 0
    missing = [r for r in TC.RUNS if not os.path.exists(os.path.join(rdir(root, r), "DONE.json"))]
    if missing:
        print("post: refused, DONE.json missing for %s" % missing)
        os.remove(lock)
        return 4
    S = {rid: scal(root, rid) for rid in TC.RUNS}
    # 1. errors on the 64^3 snapshots
    rows = []
    for run, ref in (("TH3", "TH1"), ("TH2", "TH1"), ("TH5", "TH1"), ("TH6", "TH2")):
        A = np.load(os.path.join(rdir(root, run), "TGVH_%s_snap64.npz" % run))
        B = np.load(os.path.join(rdir(root, ref), "TGVH_%s_snap64.npz" % ref))
        for k in sorted(f for f in A.files if "_t" in f and f in B.files):
            var, tk = k.split("_", 1)
            d = A[k].astype(np.float64) - B[k].astype(np.float64)
            l2 = float(np.sqrt(np.mean(d * d)))
            rms = float(np.sqrt(np.mean(B[k].astype(np.float64) ** 2)))
            rows.append(dict(run=run, ref=ref, t=float(tk[1:].replace("p", ".")), var=var, L2=l2,
                             Linf=float(np.max(np.abs(d))), ref_rms=rms, L2_rel=l2 / rms if rms > 0 else float("nan")))
    rows.sort(key=lambda r: (r["run"], r["t"], r["var"]))
    RP.write(os.path.join(post, "TGVH_errors.csv"), ["run", "ref", "t", "var", "L2", "Linf", "ref_rms", "L2_rel"], rows,
             ["L2 = sqrt(mean (run-ref)^2), Linf = max|run-ref| over the 64^3 block averages of the primitives; "
              "grid rows TH3, TH2 vs TH1 (256^3); time-step rows TH5 vs TH1 (256^3), TH6 vs TH2 (128^3)"])
    # 2. apparent order
    ords = []
    for t in sorted(set(S["TH3"]) & set(S["TH2"]) & set(S["TH1"])):
        for q in ("K", "eps_num", "enstrophy"):
            a3, a2, a1 = S["TH3"][t][q], S["TH2"][t][q], S["TH1"][t][q]
            ords.append(dict(runs="TH3,TH2,TH1", t=t, Q=q, Q64=a3, Q128=a2, Q256=a1, p=RP.apparent_order(a3, a2, a1)))
    RP.write(os.path.join(post, "TGVH_apparent_order.csv"), ["runs", "t", "Q", "Q64", "Q128", "Q256", "p"], ords,
             ["p(t) = ln[(Q64-Q128)/(Q128-Q256)]/ln 2; NaN where the denominator is 0 or the ratio <= 0"])
    # 3. decay fits
    fits = []
    for rid in TC.RUNS:
        ts = np.array(sorted(S[rid]))
        K = np.array([S[rid][t]["K"] for t in ts])
        for lab, lo, hi, closed in WINDOWS:
            sel = ((ts >= lo) if closed else (ts > lo)) & (ts <= hi)
            n, se, m = powerfit(ts[sel], K[sel])
            fits.append(dict(run=rid, N=TC.RUNS[rid]["N"], Ms=TC.RUNS[rid]["Ms"], CFL=TC.RUNS[rid]["CFL"], window=lab,
                             n=n, se=se, points=m))
    for nm, (e1, e2) in GOFFREY_TABLE1.items():
        fits.append(dict(run="Goffrey " + nm, N=256, Ms=0.28, CFL=float("nan"), window="8.4<=t<=10", n=e1[0], se=e1[1],
                         points=0))
        fits.append(dict(run="Goffrey " + nm, N=256, Ms=0.28, CFL=float("nan"), window="t>10 (their end time)",
                         n=e2[0], se=e2[1], points=0))
    RP.write(os.path.join(post, "TGVH_decay_fits.csv"), ["run", "N", "Ms", "CFL", "window", "n", "se", "points"], fits,
             ["K ~ t^-n, least squares on (ln t, ln K) of the 0.01-grid rows in the window; se = formal standard "
              "error of the slope (rows are correlated, so se is a lower bound)",
              "Goffrey Table 1 rows: their 256^3 runs; their t > 10 window runs to their end time (Fig. 8 shows t "
              "up to ~100), ours to t = 20 (spec)"])
    # 4. peaks
    pk = []
    for rid in TC.RUNS:
        ts = np.array(sorted(S[rid]))
        e = np.array([S[rid][t]["eps_num"] for t in ts])
        z = np.array([S[rid][t]["enstrophy"] for t in ts])
        ie, iz = int(np.argmax(e[1:]) + 1), int(np.argmax(z))
        lp = local_peaks(ts, e)
        pk.append(dict(run=rid, N=TC.RUNS[rid]["N"], eps_max=float(e[ie]), t_eps_max=float(ts[ie]),
                       enstrophy_max=float(z[iz]), t_enstrophy_max=float(ts[iz]),
                       eps_smoothed_peaks=";".join("%.2f:%.5f" % p for p in lp), n_eps_peaks=len(lp)))
    RP.write(os.path.join(post, "TGVH_peaks.csv"), ["run", "N", "eps_max", "t_eps_max", "enstrophy_max",
                                                     "t_enstrophy_max", "eps_smoothed_peaks", "n_eps_peaks"], pk,
             ["eps_num = -dK/dt (raw, 0.01 grid); eps_smoothed_peaks = local maxima of its 0.2-time running mean "
              "in 4 <= t <= 16 above 70 % of that range's max (t:value); Goffrey: peak near t = 9, a double peak "
              "at 128^3 and 256^3"])
    # 5. time-step error on the scalars
    ts_rows = []
    for run, ref in (("TH5", "TH1"), ("TH6", "TH2")):
        com = sorted(set(S[run]) & set(S[ref]))
        for q in ("K", "eps_num", "enstrophy"):
            d = np.array([S[run][t][q] - S[ref][t][q] for t in com])
            r = np.array([S[ref][t][q] for t in com])
            ts_rows.append(dict(run=run, ref=ref, Q=q, max_abs_diff=float(np.max(np.abs(d))),
                                max_rel_diff=float(np.max(np.abs(d)) / np.max(np.abs(r))),
                                at_t=float(com[int(np.argmax(np.abs(d)))])))
    RP.write(os.path.join(post, "TGVH_timestep.csv"), ["run", "ref", "Q", "max_abs_diff", "max_rel_diff", "at_t"],
             ts_rows, ["CFL 0.25 minus CFL 0.5 on the scalars over t in [0, 20]; max_rel_diff = max|d| / max|ref|"])
    report(root, fits, pk, ts_rows, rows)
    print("post: done")
    return 0


def report(root, fits, pk, ts_rows, err_rows):
    L = ["# High-Re TGV (DFGY2007 / Goffrey 2017) with JAX-Fluids: REPORT", "",
         "Generated %s by tgvh_post.py. Spec: REPRO_3D_TGV_highRe_DFGY2007_spec.md (v1, 16 Nov; sha256 167b11ee...)."
         % time.strftime("%Y-%m-%d %H:%M"), "",
         "Deviations and choices (details in LOG.md): job A = the three 256^3 runs, one per H200; job B = the three "
         "64^3/128^3 runs on one L40S (same layout as 15 Nov); one rolling scratch-only restart state per run "
         "(kept at t = 20 so a run can be extended); DFGY2007 PDF not available at run time (Goffrey section 5 used).",
         "", "## gamma and p0 actually used", "",
         "gamma = %.1f (spec value; not stated for the TGV in Goffrey section 5), R = 1, rho0 = 1, u0 = 1." % TC.GAMMA,
         "", "| run | Ms | p0 | N | CFL |", "|---|---|---|---|---|"]
    for rid, r in TC.RUNS.items():
        L.append("| %s | %.2f | %.9f | %d | %.2f |" % (rid, r["Ms"], TC.p0_of(r["Ms"]), r["N"], r["CFL"]))
    L += ["", "## Runs", "", "| run | wall (h) | peak GPU (GB) | steps | min dt | max dt | final t |",
          "|---|---|---|---|---|---|---|"]
    t0 = {}
    for rid in TC.RUNS:
        d = json.load(open(os.path.join(rdir(root, rid), "DONE.json")))
        t0[rid] = d["t0_checks"]
        L.append("| %s | %.2f | %s | %d | %.3e | %.3e | %.4f |" % (rid, d["wall_s"] / 3600.0, "%.1f" % d["peak_GB"] if
                                                                    d.get("peak_GB") else "n/a", d["steps"],
                                                                    d["dt_min"], d["dt_max"], d["final_t"]))
    L += ["", "## t = 0 checks (K = 0.125; max|u|/c = Ms within 3 %; <p> = p0)", "",
          "| run | K(0) | max Mach | rel. dev. from Ms | <p>(0) | p0 |", "|---|---|---|---|---|---|"]
    for rid, c in t0.items():
        L.append("| %s | %.6f | %.4f | %+.2f %% | %.9f | %.9f |" % (rid, c["K_t0"], c["mach_max_t0"],
                                                                   100 * c["mach_rel_dev"], c["p_mean_t0"], c["p0"]))
    L += ["", "## Decay exponents K ~ t^-n (Goffrey Table 1: their 256^3 runs)", "",
          "| run | N | Ms | CFL | n, 8.4<=t<=10 | n, 10<t<=20 |", "|---|---|---|---|---|---|"]
    by = {}
    for f in fits:
        by.setdefault(f["run"], {})[f["window"]] = f
    for run, w in by.items():
        f0 = list(w.values())[0]
        cells = ["%.3f +- %.3f" % (x["n"], x["se"]) for x in w.values()]
        L.append("| %s | %s | %s | %s | %s | %s |" % (run, f0["N"], f0["Ms"],
                                                      "-" if not np.isfinite(f0["CFL"]) else f0["CFL"], cells[0],
                                                      cells[1] if len(cells) > 1 else "-"))
    L += ["", "Goffrey's t > 10 window runs to their end time (Fig. 8 extends to t ~ 100); ours ends at t = 20 (spec)."
          " The second exponent is therefore not over the same window.", "",
          "## Peaks of the decay rate eps_num = -dK/dt and of the enstrophy", "",
          "| run | N | max eps_num | at t | max enstrophy | at t | smoothed eps peaks (t:value) |",
          "|---|---|---|---|---|---|---|"]
    for p in pk:
        L.append("| %s | %d | %.5f | %.2f | %.3f | %.2f | %s |" % (p["run"], p["N"], p["eps_max"], p["t_eps_max"],
                                                                   p["enstrophy_max"], p["t_enstrophy_max"],
                                                                   p["eps_smoothed_peaks"]))
    L += ["", "## Time-step error (CFL 0.25 vs 0.5)", "", "| run | ref | Q | max abs diff | max rel diff | at t |",
          "|---|---|---|---|---|---|"]
    for r in ts_rows:
        L.append("| %s | %s | %s | %.3e | %.3e | %.2f |" % (r["run"], r["ref"], r["Q"], r["max_abs_diff"],
                                                             r["max_rel_diff"], r["at_t"]))
    e20 = [r for r in err_rows if r["t"] == 20.0 and r["var"] == "u"]
    if e20:
        L += ["", "Snapshot errors of u at t = 20 (64^3 block averages, L2_rel): " +
              ", ".join("%s vs %s %.3e" % (r["run"], r["ref"], r["L2_rel"]) for r in e20) + "."]
    L += ["", "Tables: post/TGVH_errors.csv, TGVH_apparent_order.csv, TGVH_decay_fits.csv, TGVH_peaks.csv, "
          "TGVH_timestep.csv."]
    with open(os.path.join(root, "REPORT.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
