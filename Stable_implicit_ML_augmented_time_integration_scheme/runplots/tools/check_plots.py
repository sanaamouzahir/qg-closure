"""Spec-6 checks on a finished run's plots/ (JSON sidecars only; read-only).  One line per run + details on failure.

    python check_plots.py [--sedov] <results_dir> [...]
Checks: file counts; colour limits identical across the four slice times, the sequence and every frame2d (T, rho);
ratio history at t=0 / t=end vs the raw diagnostics.csv column (independent read); Sedov overlay never on kappa0 != 0,
and PRESENT (history_r_shock + profiles_rho) on kappa0 == 0 whenever --sedov was requested (read from
plots/make_plots_options.json; plots made before that file existed use this script's --sedov flag); frame counts equal
the number of h5 outputs.
"""
import csv, glob, json, os, sys
RATIO_COLS = ["ratio_cv", "ratio_cv_over_ac_3vmag", "ratio_diff_cv_over_ac"]


def rel(a, b): return abs(a - b) / max(abs(b), 1e-300)


def check(res, sedov_cli=False):
    P = os.path.join(res, "plots"); A = os.path.join(P, "animation"); msgs = []; ok = True
    rj = json.load(open(os.path.join(res, "run.json")))
    files = os.listdir(P)
    n = {e: sum(f.endswith(e) for f in files) for e in (".png", ".pdf", ".json")}
    anim = os.listdir(A)
    f2 = sorted(f for f in anim if f.startswith("frame2d_") and f.endswith(".png"))
    f3 = sorted(f for f in anim if f.startswith("frame3d_") and f.endswith(".png"))
    f3p = [f for f in f3 if "mplplaceholder" in f]
    nh5 = len(glob.glob(os.path.join(res, "**", "domain", "data_*.h5"), recursive=True))
    if len(f2) != nh5 or len(f3) != nh5: ok = False; msgs.append(f"frames {len(f2)}/{len(f3)} vs h5 {nh5}")
    # colour limits
    lim = {}
    for fld in ("T", "rho", "p", "mach"):
        vals = set()
        for f in glob.glob(os.path.join(P, f"slice_{fld}_z0.5_t*.json")) + [os.path.join(P, f"slices_{fld}_sequence.json")]:
            d = json.load(open(f)); vals.add((d["vmin"], d["vmax"]))
        lim[fld] = vals
        if len(vals) != 1: ok = False; msgs.append(f"{fld} slice limits differ {vals}")
    for fld in ("T", "rho"):
        fv = {tuple(json.load(open(os.path.join(A, f[:-4] + ".json")))["limits"][fld].values()) for f in f2}
        if len(fv) != 1 or fv != lim[fld]: ok = False; msgs.append(f"{fld} frame limits {fv} vs slices {lim[fld]}")
    # ratio vs raw csv
    rows = list(csv.DictReader(open(os.path.join(res, "diagnostics", "diagnostics.csv"))))
    col = next((c for c in RATIO_COLS if c in rows[0]), None); rtxt = "ratio n/a"
    if col:
        h = json.load(open(os.path.join(P, "history_ratio.json")))["curves"][0]["values"]
        r0, r1 = float(rows[0][col]), float(rows[-1][col])
        if not (abs(h[0] - r0) <= 1e-12 * max(1, abs(r0)) and abs(h[-1] - r1) <= 1e-12 * max(1, abs(r1))):
            ok = False; msgs.append(f"ratio sidecar {h[0]},{h[-1]} vs csv {r0},{r1}")
        rtxt = f"ratio {h[0]:.4g} -> {h[-1]:.4g} ({col})"
    # sedov
    hs = os.path.join(P, "history_r_shock.json")
    has_sedov = os.path.exists(hs) and "exact" in json.load(open(hs))
    prof = json.load(open(os.path.join(P, "profiles_rho.json")))
    has_sedov_p = any("r_exact" in c for c in prof["curves"])
    if (has_sedov or has_sedov_p) and rj["kappa0"] != 0: ok = False; msgs.append("Sedov overlay on a kappa0 != 0 run")
    op = os.path.join(P, "make_plots_options.json")               # written by make_plots; CLI --sedov for older plots
    requested = json.load(open(op))["sedov"] if os.path.exists(op) else sedov_cli
    if requested and rj["kappa0"] == 0 and not (has_sedov and has_sedov_p):
        ok = False; msgs.append(f"--sedov requested but overlay missing (history_r_shock {has_sedov}, profiles_rho {has_sedov_p})")
    mp4 = [f for f in anim if f.endswith(".mp4")]
    print(f"{rj['name']:18s} {'PASS' if ok else 'FAIL'}  png {n['.png']} pdf {n['.pdf']} json {n['.json']}  "
          f"frame2d {len(f2)}  frame3d {len(f3)} ({'placeholder' if f3p else 'pyvista'})  mp4 {sorted(mp4)}  "
          f"{rtxt}  sedov {'yes' if has_sedov and has_sedov_p else 'no'}  "
          f"limits T {sorted(lim['T'])[0] if lim['T'] else None}")
    for m in msgs: print("    !", m)
    return ok


if __name__ == "__main__":
    args = sys.argv[1:]; sedov_cli = "--sedov" in args
    bad = [r for r in args if r != "--sedov" and not check(r, sedov_cli)]
    sys.exit(1 if bad else 0)
