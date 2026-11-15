"""repro_post.py -- spec section 5 post-processing (numpy only, reads the per-run files; no 3-D state is read except
the 64^3 block-averaged snapshots).   python -B repro_post.py --out ROOT [--force]

Writes ROOT/post/: TGV_apparent_order.csv, KH_apparent_order.csv, TGV_errors.csv, KH_errors.csv, TGV_tableI.csv,
KH_table1.csv, pressure_reading.csv; ROOT/REPORT.md.  A lock file (post/POST_LOCK) keeps the two jobs from running it
at once; --force reruns it.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repro_cases as RC     # noqa: E402

_trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
PAPER_TABLE_I = {128: (0.229, 1.132, 0.0054, 0.274), 256: (0.229, 1.134, 0.0060, 0.275),
                 512: (0.229, 1.134, 0.0063, 0.275)}
PAPER_TABLE_1 = {1.0: (0.55, 1.40), 0.5: (0.30, 1.28), 0.25: (0.15, 0.73)}
# Peng & Yang Fig. 14, Ma = 0.5 curve, READ BY EYE from the arXiv PDF (page 23) -- indicative only
FIG14_MA05 = dict(Ek_max_t_le_1=0.142, Ek_max_time=0.5, pwork_first_peak=0.057, pwork_first_peak_time=0.15)


def rdir(root, rid):
    return os.path.join(root, "TGV_PengYang2018" if rid.startswith("TP") else "KH_SanMaulik2018", rid)


def read_csv(path):
    with open(path) as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    rd = csv.DictReader(lines)
    rows = []
    for r in rd:
        rows.append({k: (float(v) if k not in ("run", "var") else v) for k, v in r.items()})
    return rows


def scalars(root, rid):
    p = os.path.join(rdir(root, rid), "%s_%s_scalars.csv" % (RC.RUNS[rid]["case"], rid))
    rows = read_csv(p)
    return {round(r["t"], 6): r for r in rows}


def write(path, cols, rows, header=()):
    with open(path + ".tmp", "w", newline="") as fh:
        for h in header:
            fh.write("# %s\n" % h)
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([("%.17g" % r[c]) if isinstance(r[c], float) else r[c] for c in cols])
    os.replace(path + ".tmp", path)


def apparent_order(q64, q128, q256):
    den = q128 - q256
    num = q64 - q128
    if den == 0.0 or not np.isfinite(num) or not np.isfinite(den):
        return float("nan")
    r = num / den
    return math.log(r) / math.log(2.0) if r > 0 else float("nan")


def order_table(root, fams, qs):
    rows = []
    for fam, (r64, r128, r256) in fams.items():
        s64, s128, s256 = scalars(root, r64), scalars(root, r128), scalars(root, r256)
        for t in sorted(set(s64) & set(s128) & set(s256)):
            for q in qs:
                a, b, c = s64[t][q], s128[t][q], s256[t][q]
                rows.append(dict(family=fam, runs="%s,%s,%s" % (r64, r128, r256), t=t, Q=q, Q64=a, Q128=b, Q256=c,
                                 p=apparent_order(a, b, c)))
    return rows


def err_table(root, pairs):
    rows = []
    for run, ref in pairs:
        A = np.load(os.path.join(rdir(root, run), "%s_%s_snap64.npz" % (RC.RUNS[run]["case"], run)))
        B = np.load(os.path.join(rdir(root, ref), "%s_%s_snap64.npz" % (RC.RUNS[ref]["case"], ref)))
        keys = sorted(k for k in A.files if "_t" in k and k in B.files)
        for k in keys:
            var, tk = k.split("_", 1)
            a, b = A[k].astype(np.float64), B[k].astype(np.float64)
            d = a - b
            l2 = float(np.sqrt(np.mean(d * d)))
            rms = float(np.sqrt(np.mean(b * b)))
            rows.append(dict(run=run, ref=ref, t=float(tk[1:].replace("p", ".")), var=var, L2=l2,
                             Linf=float(np.max(np.abs(d))), ref_rms=rms, L2_rel=(l2 / rms if rms > 0 else float("nan"))))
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
            print("post: %s exists (other job running or done); --force to rerun" % lock)
            return 0
    missing = [r for r in RC.RUNS if not os.path.exists(os.path.join(rdir(root, r), "DONE.json"))]
    if missing:
        print("post: refused, DONE.json missing for %s" % missing)
        os.remove(lock)
        return 4
    # 1. apparent order
    tgv = order_table(root, {"Ma2.0": ("TP6", "TP5", "TP4"), "Ma0.5": ("TP10", "TP9", "TP1")},
                      ("Ek", "eps", "u_rms", "omega_rms"))
    kh = order_table(root, {"alpha0.5": ("KS5", "KS4", "KS1")}, ("M", "KEy_max", "Ek", "urms_ratio"))
    hdr = ["p(t) = ln[(Q64-Q128)/(Q128-Q256)]/ln 2 at the common output times; NaN where the denominator is 0 or "
           "the ratio is <= 0 (non-monotone: no real order)"]
    cols = ["family", "runs", "t", "Q", "Q64", "Q128", "Q256", "p"]
    write(os.path.join(post, "TGV_apparent_order.csv"), cols, tgv, hdr)
    write(os.path.join(post, "KH_apparent_order.csv"), cols, kh, hdr)
    # 2. errors on the 64^3 block-averaged snapshots
    ehdr = ["L2 = sqrt(mean over the 64^3 blocks of (run - ref)^2), Linf = max |run - ref|, on the 64^3 block "
            "averages of the primitives; ref_rms = sqrt(mean ref^2); L2_rel = L2/ref_rms",
            "grid rows: coarse run vs the finest (256^3) run; time-step rows: TP7 vs TP5, KS6 vs KS4"]
    ecols = ["run", "ref", "t", "var", "L2", "Linf", "ref_rms", "L2_rel"]
    write(os.path.join(post, "TGV_errors.csv"), ecols,
          err_table(root, [("TP6", "TP4"), ("TP5", "TP4"), ("TP10", "TP1"), ("TP9", "TP1"), ("TP7", "TP5")]), ehdr)
    write(os.path.join(post, "KH_errors.csv"), ecols,
          err_table(root, [("KS5", "KS1"), ("KS4", "KS1"), ("KS6", "KS4")]), ehdr)
    # 3. Table I
    trows = []
    for rid in ("TP6", "TP5", "TP4"):
        s = scalars(root, rid)
        ts = sorted(s)
        first = next((t for t in ts if s[t]["u_rms"] <= 0.229), None)
        tt = np.array(ts)

        def tavg(q):
            y = np.array([s[t][q] for t in ts])
            return float(_trap(y, tt) / (tt[-1] - tt[0]))
        for label, getter in (("t_first_u_rms_le_0.229", (lambda q: s[first][q]) if first is not None else None),
                              ("t_7", lambda q: s[7.0][q]),
                              ("time_average_0_to_10 (paper's overbar)", tavg)):
            if getter is None:
                continue
            trows.append(dict(run=rid, N=RC.RUNS[rid]["N"], when=label,
                              t=(first if label.startswith("t_first") else (7.0 if label == "t_7" else float("nan"))),
                              u_rms=getter("u_rms"), omega_rms=getter("omega_rms"), eps=getter("eps"),
                              rho_rms=getter("rho_rms"), u_rms_mag=getter("u_rms_mag")))
    for n, v in PAPER_TABLE_I.items():
        trows.append(dict(run="paper", N=n, when="paper Table I (time average 0..t_max per their text)", t=float("nan"),
                          u_rms=v[0], omega_rms=v[1], eps=v[2], rho_rms=v[3], u_rms_mag=float("nan")))
    write(os.path.join(post, "TGV_tableI.csv"), ["run", "N", "when", "t", "u_rms", "omega_rms", "eps", "rho_rms",
                                                  "u_rms_mag"], trows,
          ["Peng & Yang Table I, Ma 2.0; f' = rms over the volume; their overbar = time average from t=0 to t_max=10 "
           "(their text below Eq. 18) -- the spec's two readings (first u'=0.229, t=7) are given too"])
    # 4. Table 1
    krows = []
    for rid in ("KS2", "KS1", "KS3"):
        s = scalars(root, rid)
        al = RC.RUNS[rid]["alpha"]
        krows.append(dict(run=rid, alpha=al, N=RC.RUNS[rid]["N"], mach_mean_t5=s[5.0]["mach_mean"],
                          mach_max_t5=s[5.0]["mach_max"], paper_mean_2D=PAPER_TABLE_1[al][0],
                          paper_max_2D=PAPER_TABLE_1[al][1]))
    write(os.path.join(post, "KH_table1.csv"), ["run", "alpha", "N", "mach_mean_t5", "mach_max_t5", "paper_mean_2D",
                                                "paper_max_2D"], krows,
          ["San & Maulik Table 1 is 2-D (16384^2); their 3-D values are not given"])
    # 5. pressure reading (Fig. 14, Ma 0.5)
    prow = []
    for rid in ("TP1", "TP9", "TP8"):
        s = scalars(root, rid)
        e = [(t, s[t]["Ek"]) for t in sorted(s) if t <= 1.0]
        pw = [(t, s[t]["pwork"]) for t in sorted(s) if t <= 0.5]
        te, em = max(e, key=lambda x: x[1])
        tp, pm = max(pw, key=lambda x: x[1])
        prow.append(dict(run=rid, reading=RC.run_spec(rid)["p_reading"], N=RC.RUNS[rid]["N"], Ek0=s[0.0]["Ek"],
                         Ek_max_t_le_1=em, Ek_max_time=te, pwork_first_peak=pm, pwork_first_peak_time=tp))
    prow.append(dict(run="paper Fig.14 (read by eye)", reading="-", N=512, Ek0=0.125, **FIG14_MA05))
    write(os.path.join(post, "pressure_reading.csv"), ["run", "reading", "N", "Ek0", "Ek_max_t_le_1", "Ek_max_time",
                                                       "pwork_first_peak", "pwork_first_peak_time"], prow,
          ["Ma 0.5; rhoRT = their Eq. 17 in rho_inf R T_inf units (primary); rhoU2 = the (1/16) perturbation in "
           "rho_inf U^2 units (TP8)", "paper values READ BY EYE from Fig. 14 (indicative only)"])
    report(root, tgv, kh, trows, krows, prow)
    print("post: done")
    return 0


def report(root, tgv, kh, trows, krows, prow):
    L = ["# Paper reproductions with JAX-Fluids: REPORT", "",
         "Generated %s by repro_post.py. Spec: REPRO_3D_PengYang2018_SanMaulik2018_spec_v1.md (v1, 15 Nov)." %
         time.strftime("%Y-%m-%d %H:%M"), "",
         "Deviations and amendments (details in LOG.md):",
         "- Sanaa's amendment 15 Nov 17:10: two jobs (A = 256^3, B = 64^3 + 128^3) instead of one; post at the end of "
         "whichever finishes last.",
         "- 256^3 runs: one run per GPU on a multi-GPU node (truth_big layout), each alone on its GPU at fraction 0.9; "
         "64^3/128^3 runs packed as parallel processes on one GPU (Sanaa 15 Nov) -- deviation from spec 1.4.",
         "- One rolling scratch-only restart state per in-progress run (work/ckpt.npz), never downloaded.", "",
         "## Runs", "", "| run | case | N | done | wall (h) | peak GPU (GB) | steps | min dt | max dt | final t |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    t0 = {}
    for rid in RC.RUNS:
        d = json.load(open(os.path.join(rdir(root, rid), "DONE.json")))
        t0[rid] = d.get("t0_checks")
        L.append("| %s | %s | %d | %s | %.2f | %s | %d | %.3e | %.3e | %.4f |" % (
            rid, RC.RUNS[rid]["case"], RC.RUNS[rid]["N"], d["status"], d["wall_s"] / 3600.0,
            "%.1f" % d["peak_GB"] if d.get("peak_GB") else "n/a", d["steps"], d["dt_min"], d["dt_max"], d["final_t"]))
    L += ["", "Walls of parallel processes sharing a GPU are shared-GPU walls.", "", "## t = 0 checks", ""]
    for rid, c in t0.items():
        L.append("- %s: %s" % (rid, json.dumps(c, default=float)))
    L += ["", "## Pressure reading (Peng Eq. 17; Fig. 14 at Ma 0.5)", "",
          "| run | reading | N | Ek(0) | max Ek, t<=1 | at t | first max pwork | at t |", "|---|---|---|---|---|---|---|---|"]
    for r in prow:
        L.append("| %s | %s | %s | %.4f | %.4f | %.2f | %.4f | %.2f |" % (
            r["run"], r["reading"], r["N"], r["Ek0"], r["Ek_max_t_le_1"], r["Ek_max_time"], r["pwork_first_peak"],
            r["pwork_first_peak_time"]))
    pap = prow[-1]

    def dist(r):
        return abs(r["Ek_max_t_le_1"] - pap["Ek_max_t_le_1"]) / pap["Ek_max_t_le_1"] + \
            abs(r["pwork_first_peak"] - pap["pwork_first_peak"]) / pap["pwork_first_peak"]
    best = min(prow[1:3], key=dist)
    L += ["", "Closer to the paper's Fig. 14 on these two features (128^3 runs TP9 vs TP8): **%s reading** (%s). "
          "The paper values are read by eye; check the redrawn curves." % (best["reading"], best["run"]), "",
          "## Table I (Peng & Yang, Ma 2.0)", "", "| run | N | when | t | u' | omega' | eps | rho' | |u|_rms |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in trows:
        L.append("| %s | %s | %s | %s | %.4f | %.4f | %.5f | %.4f | %s |" % (
            r["run"], r["N"], r["when"], "-" if not np.isfinite(r["t"]) else "%.2f" % r["t"], r["u_rms"],
            r["omega_rms"], r["eps"], r["rho_rms"], "-" if not np.isfinite(r["u_rms_mag"]) else "%.4f" % r["u_rms_mag"]))
    L += ["", "## Table 1 (San & Maulik, t = 5; paper values are 2-D 16384^2)", "",
          "| run | alpha | N | M_mean | M_max | paper M_mean (2-D) | paper M_max (2-D) |", "|---|---|---|---|---|---|---|"]
    for r in krows:
        L.append("| %s | %.2f | %d | %.3f | %.3f | %.2f | %.2f |" % (r["run"], r["alpha"], r["N"], r["mach_mean_t5"],
                                                                     r["mach_max_t5"], r["paper_mean_2D"],
                                                                     r["paper_max_2D"]))
    L += ["", "Note: a sharp-step KH problem does not converge pointwise under refinement (McNally et al. 2012); the "
          "KS5/KS4/KS1 grid study is reported, not used as pass/fail.", "",
          "Apparent orders: post/TGV_apparent_order.csv, post/KH_apparent_order.csv. Errors: post/*_errors.csv."]
    with open(os.path.join(root, "REPORT.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
