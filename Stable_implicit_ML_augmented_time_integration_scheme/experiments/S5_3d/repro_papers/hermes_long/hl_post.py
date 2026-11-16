"""hl_post.py -- spec 5 post-processing of HERMES-long (numpy only; reads per-run CSV / npz / DONE / FAILED).
No paper comparison (Sanaa 16 Nov: there is no reference-paper truth for these runs): grid convergence against our
256^3 run, time convergence against the dt/4 run at 128^3, our own Table-I / Table-1-type numbers, and the stored-truth
overlap (information only).  A run that stopped on the guard (FAILED.json) enters with its partial CSV.
    python -B hl_post.py --out ROOT [--force]"""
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
import repro_post as RP          # noqa: E402  (read_csv, write, apparent_order: unchanged)
import hl_cases as HC            # noqa: E402

GRIDS = {"TGV": ("HT3", "HT2", "HT1"), "KH": ("HK3", "HK2", "HK1")}
TSTEP = {"TGV": ("HT2", "HT4"), "KH": ("HK2", "HK4")}
ORDER_Q = {"TGV": ("Ek", "eps", "eps_num", "enstrophy", "u_rms"), "KH": ("M", "KEy_max", "Ek", "urms_ratio")}


def rdir(root, rid):
    return os.path.join(root, HC.RUNS[rid]["case"], rid)


def pre(rid):
    return ("HTGV_%s" if HC.RUNS[rid]["case"] == "TGV" else "HKH_%s") % rid


def status(root, rid):
    d = rdir(root, rid)
    if os.path.exists(os.path.join(d, "DONE.json")):
        return "done", json.load(open(os.path.join(d, "DONE.json")))
    if os.path.exists(os.path.join(d, "FAILED.json")):
        return "failed", json.load(open(os.path.join(d, "FAILED.json")))
    return "missing", None


def scal(root, rid):
    d = rdir(root, rid)
    for n in ("%s_scalars.csv", "%s_scalars_partial.csv"):
        p = os.path.join(d, n % pre(rid))
        if os.path.exists(p):
            xk = "t_star" if HC.RUNS[rid]["case"] == "TGV" else "t"
            return {round(r[xk], 6): r for r in RP.read_csv(p)}
    return {}


def powerfit(t, K):
    x, y = np.log(t), np.log(K)
    m = len(x)
    if m < 3:
        return float("nan"), float("nan"), m
    xm = x.mean()
    sxx = np.sum((x - xm) ** 2)
    sl = np.sum((x - xm) * (y - y.mean())) / sxx
    res = y - (y.mean() + sl * (x - xm))
    return -float(sl), float(math.sqrt(np.sum(res ** 2) / (m - 2) / sxx)), m


def tavg(S, q, lo, hi):
    ts = np.array([t for t in sorted(S) if lo - 1e-9 <= t <= hi + 1e-9])
    if len(ts) < 2 or ts[-1] < hi - 1e-6:
        return float("nan")
    y = np.array([S[t][q] for t in ts])
    trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trap(y, ts) / (ts[-1] - ts[0]))


def errors(root, pairs):
    rows = []
    for run, ref in pairs:
        pa = os.path.join(rdir(root, run), "%s_snap64.npz" % pre(run))
        pb = os.path.join(rdir(root, ref), "%s_snap64.npz" % pre(ref))
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        A, B = np.load(pa), np.load(pb)
        for k in sorted(f for f in A.files if "_t" in f and f in B.files):
            var, tk = k.split("_", 1)
            d = A[k].astype(np.float64) - B[k].astype(np.float64)
            l2 = float(np.sqrt(np.mean(d * d)))
            rms = float(np.sqrt(np.mean(B[k].astype(np.float64) ** 2)))
            rows.append(dict(run=run, ref=ref, t=float(tk[1:].replace("p", ".")), var=var, L2=l2,
                             Linf=float(np.max(np.abs(d))), ref_rms=rms, L2_rel=l2 / rms if rms > 0 else float("nan")))
    rows.sort(key=lambda r: (r["run"], r["t"], r["var"]))
    return rows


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
    st = {rid: status(root, rid) for rid in HC.RUNS}
    if any(s == "missing" for s, _ in st.values()):
        print("post: refused, runs without DONE or FAILED: %s" % [r for r, (s, _) in st.items() if s == "missing"])
        os.remove(lock)
        return 4
    S = {rid: scal(root, rid) for rid in HC.RUNS}
    xcol = {"TGV": "t_star", "KH": "t"}
    # 1. apparent order
    for case in ("TGV", "KH"):
        a3, a2, a1 = GRIDS[case]
        rows = []
        for t in sorted(set(S[a3]) & set(S[a2]) & set(S[a1])):
            for q in ORDER_Q[case]:
                v = (S[a3][t][q], S[a2][t][q], S[a1][t][q])
                rows.append({xcol[case]: t, "Q": q, "Q64": v[0], "Q128": v[1], "Q256": v[2],
                             "p": RP.apparent_order(*v)})
        RP.write(os.path.join(post, "%s_apparent_order.csv" % case), [xcol[case], "Q", "Q64", "Q128", "Q256", "p"],
                 rows, ["p = ln[(Q64-Q128)/(Q128-Q256)]/ln 2 against our own grids (no paper); NaN if not monotone"])
    # 2. errors: grid (vs 256^3) and time (production dt vs dt/4 at 128^3)
    for case in ("TGV", "KH"):
        a3, a2, a1 = GRIDS[case]
        prod, ref = TSTEP[case]
        RP.write(os.path.join(post, "%s_errors.csv" % case), ["run", "ref", "t", "var", "L2", "Linf", "ref_rms", "L2_rel"],
                 errors(root, [(a3, a1), (a2, a1), (prod, ref)]),
                 ["64^3 block averages of rho, u, v, w, p, T (raw units); grid rows vs the 256^3 run; time row: the "
                  "production dt vs the dt/4 run at 128^3 (the truth in time)", "t = t* for TGV, t for KH"])
        trows = []
        com = sorted(set(S[prod]) & set(S[ref]))
        for q in ORDER_Q[case]:
            if not com:
                break
            d = np.array([S[prod][t][q] - S[ref][t][q] for t in com])
            rr = np.array([S[ref][t][q] for t in com])
            trows.append(dict(run=prod, ref=ref, Q=q, max_abs_diff=float(np.max(np.abs(d))),
                              max_rel_diff=float(np.max(np.abs(d)) / max(np.max(np.abs(rr)), 1e-300)),
                              at=float(com[int(np.argmax(np.abs(d)))])))
        RP.write(os.path.join(post, "%s_timestep_scalars.csv" % case), ["run", "ref", "Q", "max_abs_diff",
                                                                         "max_rel_diff", "at"], trows,
                 ["production dt minus dt/4 on the scalars (128^3)"])
    # 3. Table-I-type time averages (TGV)
    tab = []
    for rid in ("HT3", "HT2", "HT1", "HT4"):
        for lo, hi in ((0.0, 10.0), (0.0, 20.0)):
            tab.append(dict(run=rid, N=HC.RUNS[rid]["N"], window="%g<=t*<=%g" % (lo, hi),
                            u_rms=tavg(S[rid], "u_rms", lo, hi), omega_rms_mag=tavg(S[rid], "omega_rms_mag", lo, hi),
                            eps=tavg(S[rid], "eps", lo, hi), eps_num=tavg(S[rid], "eps_num", lo, hi),
                            rho_rms=tavg(S[rid], "rho_rms", lo, hi)))
    RP.write(os.path.join(post, "TGV_time_averages.csv"), ["run", "N", "window", "u_rms", "omega_rms_mag", "eps",
                                                           "eps_num", "rho_rms"], tab,
             ["time averages (trapezoid, 0.01 grid) in paper units; omega_rms_mag = <|w|^2>^1/2; no paper columns"])
    # 4. decay fits + peaks (TGV); peaks (KH)
    fits, peaks = [], []
    for rid in HC.RUNS:
        case = HC.RUNS[rid]["case"]
        ts = np.array(sorted(S[rid]))
        if len(ts) < 3:
            continue
        if case == "TGV":
            K = np.array([S[rid][t]["Ek"] for t in ts])
            for lab, lo, hi, closed in (("8.4<=t*<=10", 8.4, 10.0, True), ("10<t*<=20", 10.0, 20.0, False)):
                sel = ((ts >= lo) if closed else (ts > lo)) & (ts <= hi)
                n, se, m = powerfit(ts[sel], K[sel]) if np.any(sel) else (float("nan"), float("nan"), 0)
                fits.append(dict(run=rid, N=HC.RUNS[rid]["N"], window=lab, n=n, se=se, points=m))
            e = np.array([S[rid][t]["eps_num"] for t in ts])
            z = np.array([S[rid][t]["enstrophy"] for t in ts])
            ie, iz = int(np.argmax(e[1:]) + 1), int(np.argmax(z))
            peaks.append(dict(run=rid, N=HC.RUNS[rid]["N"], eps_num_max=float(e[ie]), at_t_star=float(ts[ie]),
                              enstrophy_max=float(z[iz]), enstrophy_at_t_star=float(ts[iz])))
    RP.write(os.path.join(post, "TGV_decay_fits.csv"), ["run", "N", "window", "n", "se", "points"], fits,
             ["Ek ~ t*^-n, least squares on (ln t*, ln Ek); se = formal standard error (rows correlated)"])
    RP.write(os.path.join(post, "TGV_peaks.csv"), ["run", "N", "eps_num_max", "at_t_star", "enstrophy_max",
                                                   "enstrophy_at_t_star"], peaks, ["paper units; eps_num = -dEk*/dt*"])
    # 5. Mach numbers
    mach = []
    for rid in HC.RUNS:
        case = HC.RUNS[rid]["case"]
        for x in ((10.0, 20.0) if case == "TGV" else (5.0,)):
            row = S[rid].get(round(x, 6))
            mach.append(dict(run=rid, N=HC.RUNS[rid]["N"], at=x, mach_mean=row["mach_mean"] if row else float("nan"),
                             mach_max=row["mach_max"] if row else float("nan")))
    RP.write(os.path.join(post, "mach_numbers.csv"), ["run", "N", "at", "mach_mean", "mach_max"], mach,
             ["TGV at t* = 10, 20; KH at t = 5; NaN = not reached (guard stop)"])
    report(root, st, tab, fits, peaks, mach)
    print("post: done")
    return 0


def report(root, st, tab, fits, peaks, mach):
    L = ["# HERMES truth cases run to the papers' end times: REPORT", "",
         "Generated %s by hl_post.py. Spec REPRO_3D_HERMES_truth_long_spec.md v1 (sha256 50d0207c...) with Sanaa's "
         "rulings of 16 Nov (our HERMES operator; constant dt dividing the output spacing; time reference = dt/4; "
         "rule 2 information only; no paper comparison)." % time.strftime("%Y-%m-%d %H:%M"), "",
         "## Runs", "", "| run | case | N | status | final time | steps | dt | dt / truth window dt | wall (h) | peak GPU (GB) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    fails = []
    for rid, (s, d) in st.items():
        r = HC.RUNS[rid]
        if s == "done":
            L.append("| %s | %s | %d | done | %s | %d | %.6g | %.3f | %.2f | %s |" % (
                rid, r["case"], r["N"], ("t* %.2f" % d["final_t_star"]) if d.get("final_t_star") else "t %.2f" %
                d["final_t"], d["steps"], d["plan"]["dt"], d["plan"]["dt_over_truth"], d["wall_s"] / 3600.0,
                "%.1f" % d["peak_GB"] if d.get("peak_GB") else "n/a"))
        else:
            fails.append((rid, d))
            L.append("| %s | %s | %d | **stopped by the guard** | last clean t %.4f | %s | | | | |" % (
                rid, r["case"], r["N"], d.get("t_last_clean", float("nan")), d.get("steps")))
    L += ["", "## Rule 2 (information only): overlap with the stored truth scalars", "",
          "Max relative difference over the overlap (ours interpolated to the truth times; the truth used a fixed "
          "nested schedule, we use a constant dt, so these are time-step + interpolation differences):", ""]
    for rid, (s, d) in st.items():
        if s == "done" and d.get("rule2_info"):
            L.append("- %s: %s" % (rid, json.dumps(d["rule2_info"].get("max_rel_over_overlap"))))
    L += ["", "## KH stability past t = 2.4", ""]
    L += (["- %s stopped: %s" % (rid, d.get("status")) for rid, d in fails] or ["- every KH run reached t = 5"])
    L += ["", "## TGV time averages (paper units; ours only)", "", "| run | N | window | u' | omega' (magnitude) | eps | "
          "eps_num | rho' |", "|---|---|---|---|---|---|---|---|"]
    for t in tab:
        L.append("| %s | %d | %s | %.4f | %.4f | %.5f | %.5f | %.4f |" % (t["run"], t["N"], t["window"], t["u_rms"],
                                                                         t["omega_rms_mag"], t["eps"], t["eps_num"],
                                                                         t["rho_rms"]))
    L += ["", "## TGV decay exponents Ek ~ t*^-n", "", "| run | N | window | n | se |", "|---|---|---|---|---|"]
    for f in fits:
        L.append("| %s | %d | %s | %.3f | %.3f |" % (f["run"], f["N"], f["window"], f["n"], f["se"]))
    L += ["", "## TGV peaks", "", "| run | N | max eps_num | at t* | max enstrophy | at t* |", "|---|---|---|---|---|---|"]
    for p in peaks:
        L.append("| %s | %d | %.5f | %.2f | %.3f | %.2f |" % (p["run"], p["N"], p["eps_num_max"], p["at_t_star"],
                                                             p["enstrophy_max"], p["enstrophy_at_t_star"]))
    L += ["", "## Mach numbers", "", "| run | N | at | mean | max |", "|---|---|---|---|---|"]
    for m in mach:
        L.append("| %s | %d | %g | %.4f | %.4f |" % (m["run"], m["N"], m["at"], m["mach_mean"], m["mach_max"]))
    L += ["", "Grid / time convergence: post/TGV_apparent_order.csv, KH_apparent_order.csv, *_errors.csv, "
          "*_timestep_scalars.csv."]
    with open(os.path.join(root, "REPORT.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
