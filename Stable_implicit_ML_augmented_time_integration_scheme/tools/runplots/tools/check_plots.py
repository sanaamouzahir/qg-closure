"""Spec-6 checks on a finished run's plots/ (JSON sidecars only; read-only).  One line per run + details on failure.
Reads layout v2 (runplots/paths.py): plots/{png,pdf,json}, plots/animation/{frames2d,frames3d,json,video}.

    cd <project root>; python tools/runplots/tools/check_plots.py [--sedov] <run_dir> [...]
<run_dir> = run root experiments/<family>/cases/<case>/runs/<run>/ (run.json, diagnostics.csv, fronts.csv and the h5 are
located by runplots/paths.py: setup/, tables/, output/; old-layout results_<N>/ dirs resolve through its fallbacks).
The family plots root checked for layout and front sidecars is <exp_dir>/family_plots/ (paths.experiment_dir).
Checks: file counts; colour limits identical across the four slice times, the sequence and every frame2d (T, rho);
ratio history at t=0 / t=end vs the raw diagnostics.csv column (independent read); Sedov overlay never on kappa0 != 0,
and PRESENT (history_r_shock + profiles_rho) on kappa0 == 0 whenever --sedov was requested (read from
plots/make_plots_options.json; plots made before that file existed use this script's --sedov flag); frame counts equal
the number of h5 outputs; layout: every folder under plots/ (and the family plots root) that holds a .png holds nothing
else, and no figure file is left loose in a plots root or animation/; front radii (L016): for r_shock / r_front in the run's and the family's sidecars, re-derive
from the raw csv column named in the sidecar ('source') and from tables/fronts.csv (axis rays, independent of
runplots) which entries are undefined -- csv NaN/empty/non-numeric, a crossing ray flagged 'none'/'edge', an argmax ray
on the first/last cell, r_shock at t = 0 -- and FAIL if such an entry is plotted as a number (in particular exactly 0 at
t > 0), if a defined entry is plotted as null, or if a defined entry differs from the csv value;
field interpolation (standing rule 2026-09-25): every field-figure sidecar (slice_*, slices_*_sequence) and every
frame2d sidecar must record interpolation == 'gaussian' for each drawn field image (FAIL if missing or different).
"""
import csv, glob, json, math, os, sys
# this file is tools/runplots/tools/check_plots.py; the package is tools/runplots/, so its parent tools/ goes on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from runplots.paths import (run_plots, family_plots, figure_file, MOVES_MANIFEST,           # the one layout definition
                            run_file, h5_files, experiment_dir)                                # (no matplotlib)
RATIO_COLS = ["ratio_cv", "ratio_cv_over_ac_3vmag", "ratio_diff_cv_over_ac"]
AXIS_Q = {"shock_r_neggrad_axis_mean": ("shock_neggrad", "argmax"), "shock_r_absgrad_axis_mean": ("shock_absgrad", "argmax"),
          "shock_r_pjump_axis_mean": ("pjump", "crossing"), "thermal_r_axis_mean": ("thermal", "crossing")}


# the rule as stated by the user order of 2026-09-25, written here independently of the drawing constant
# (conventions.FIELD_INTERPOLATION, which imports matplotlib): the check compares what the sidecars say was drawn
# against the rule, not the code against itself (L008)
REQUIRED_INTERPOLATION = "gaussian"


def interpolation_violations(P, frame_files):
    """(sidecar, recorded value) pairs for field-figure / frame2d sidecars whose recorded interpolation is missing or is not
    REQUIRED_INTERPOLATION; returns (violations, number of sidecars inspected).  Recorded forms: str (slice), list per panel
    (sequence), dict per field (frame2d)."""
    side = sorted(glob.glob(figure_file(P, "slice_*", "json")) + glob.glob(figure_file(P, "slices_*_sequence", "json")))
    side += [os.path.join(P.anim_json, f[:-4] + ".json") for f in frame_files]
    bad = []
    for sp in side:
        v = json.load(open(sp)).get("interpolation") if os.path.exists(sp) else "<sidecar missing>"
        vals = list(v.values()) if isinstance(v, dict) else (v if isinstance(v, list) else [v])
        if not vals or any(x != REQUIRED_INTERPOLATION for x in vals): bad.append((os.path.basename(sp), v))
    return bad, len(side)


def rel(a, b): return abs(a - b) / max(abs(b), 1e-300)


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def undefined_entries(res, rows, col, key, N, L=1.0):
    """{row index: reason} for entries of csv column `col` that are undefined as a front radius"""
    bad = {}
    for i, r in enumerate(rows):
        if _num(r.get(col)) is None: bad[i] = f"csv {r.get(col)!r}"
        elif key == "r_shock" and float(r["t"]) == 0.0: bad[i] = "t = 0"
    fp = os.path.join(os.path.dirname(run_file(res, "diagnostics.csv")), "fronts.csv")    # next to diagnostics.csv, as loaders
    if col in AXIS_Q and os.path.exists(fp):
        q, kind = AXIS_Q[col]; dx = L / N; r_first, r_last = 0.5 * dx, 0.5 * L - 0.5 * dx
        rays = {}
        for fr in csv.DictReader(open(fp)):
            if fr["source"] == "axis_line" and fr["quantity"] == q: rays.setdefault(fr["t"], []).append(fr)
        for i, r in enumerate(rows):
            rr = rays.get(r["t"])
            if rr is None:
                rr = next((v for k, v in rays.items() if abs(float(k) - float(r["t"])) <= 1e-9), None)
            if rr is None: bad.setdefault(i, "no fronts.csv rays"); continue
            if kind == "crossing":
                f = [x["flag"] for x in rr if x["flag"] in ("none", "edge")]
                if f: bad.setdefault(i, f"ray flag {f[0]}")
            else:
                rad = [_num(x["radius"]) for x in rr]
                if any(v is not None and (abs(v - r_first) <= 1e-9 or abs(v - r_last) <= 1e-9) for v in rad):
                    bad.setdefault(i, "argmax on first/last cell")
    return bad


def check_fronts(res, rj, rows):
    """L016 check on history_r_shock / history_r_front (run sidecar + family sidecar); returns (ok, msgs, summary)"""
    ok = True; msgs = []; summ = []
    FP = family_plots(experiment_dir(res))
    for key in ("r_shock", "r_front"):
        sides = [("run", figure_file(run_plots(res), f"history_{key}", "json")), ("family", figure_file(FP, f"history_{key}", "json"))]
        for where, sp in sides:
            if not os.path.exists(sp): continue
            curves = [c for c in json.load(open(sp))["curves"] if c.get("run") == rj["name"]]
            if not curves:
                if where == "run": ok = False; msgs.append(f"{key}: no curve for {rj['name']} in the run sidecar")
                continue
            c = curves[0]; col = c.get("source")
            if col is None or col not in rows[0]:
                ok = False; msgs.append(f"{key} ({where}): sidecar source column {col!r} missing from diagnostics.csv"); continue
            bad = undefined_entries(res, rows, col, key, int(rj["N"]), float(rj.get("L", 1.0)))
            vals, ts = c["values"], c["t"]
            if len(vals) != len(rows): ok = False; msgs.append(f"{key} ({where}): {len(vals)} values vs {len(rows)} csv rows"); continue
            nerr = 0
            for i, (v, t) in enumerate(zip(vals, ts)):
                if i in bad:
                    if v is not None:
                        nerr += 1
                        what = "exactly 0 at t > 0" if (v == 0 and t > 0) else f"number {v}"
                        msgs.append(f"{key} ({where}) t={t:.4g}: {what} where the source is undefined ({bad[i]})")
                else:
                    x = float(rows[i][col])
                    if v is None or abs(v - x) > 1e-12 * max(1.0, abs(x)):
                        nerr += 1; msgs.append(f"{key} ({where}) t={t:.4g}: plotted {v} vs csv {x} ({col})")
            if nerr: ok = False
            if where == "run": summ.append(f"{key}[{col}] gaps {sum(v is None for v in vals)}/{len(vals)}")
    return ok, msgs, summ


def layout_violations(root):
    """(folder, offending file) pairs under a plots root: a folder holding a .png that also holds a non-.png file, or a
    file left loose in the root or in animation/ (layout v2 keeps files only in the leaf folders)"""
    bad = []
    if not os.path.isdir(root): return bad
    for d, _, fs in os.walk(root):
        if any(f.endswith(".png") for f in fs): bad += [(d, f) for f in fs if not f.endswith(".png")]
        if os.path.normpath(d) in (os.path.normpath(root), os.path.normpath(os.path.join(root, "animation"))):
            bad += [(d, f) for f in fs if (d, f) not in bad]
    return bad


def check(res, sedov_cli=False):
    P = run_plots(res); msgs = []; ok = True
    rj = json.load(open(run_file(res, "run.json")))
    ls = lambda d: os.listdir(d) if os.path.isdir(d) else []
    n = {e: sum(f.endswith(e) for f in ls(d)) for e, d in ((".png", P.png), (".pdf", P.pdf), (".json", P.json))}
    for e, d in ((".png", P.png), (".pdf", P.pdf), (".json", P.json)):
        other = [f for f in ls(d) if not f.endswith(e) and not (e == ".json" and f == MOVES_MANIFEST)]   # tolerated, not required
        if other: ok = False; msgs.append(f"{d}: non-{e} files {other[:5]}")
    lv = layout_violations(P.root) + layout_violations(family_plots(experiment_dir(res)).root)
    if lv: ok = False; msgs += [f"layout: {f} in {d}" for d, f in lv[:10]]
    f2 = sorted(f for f in ls(P.frames2d) if f.startswith("frame2d_") and f.endswith(".png"))
    f3 = sorted(f for f in ls(P.frames3d) if f.startswith("frame3d_") and f.endswith(".png"))
    f3p = [f for f in f3 if "mplplaceholder" in f]
    nh5 = len(h5_files(res))                                   # <run>/output/** only (preflight h5 excluded)
    if len(f2) != nh5 or len(f3) != nh5: ok = False; msgs.append(f"frames {len(f2)}/{len(f3)} vs h5 {nh5}")
    # colour limits
    lim = {}
    for fld in ("T", "rho", "p", "mach"):
        vals = set()
        for f in glob.glob(figure_file(P, f"slice_{fld}_z0.5_t*", "json")) + [figure_file(P, f"slices_{fld}_sequence", "json")]:
            d = json.load(open(f)); vals.add((d["vmin"], d["vmax"]))
        lim[fld] = vals
        if len(vals) != 1: ok = False; msgs.append(f"{fld} slice limits differ {vals}")
    for fld in ("T", "rho"):
        fv = {tuple(json.load(open(os.path.join(P.anim_json, f[:-4] + ".json")))["limits"][fld].values()) for f in f2}
        if len(fv) != 1 or fv != lim[fld]: ok = False; msgs.append(f"{fld} frame limits {fv} vs slices {lim[fld]}")
    # field interpolation recorded in the sidecars
    ib, ni = interpolation_violations(P, f2)
    if ib or ni == 0:
        ok = False; msgs += [f"interpolation {v!r} in {f} (required {REQUIRED_INTERPOLATION!r})" for f, v in ib[:10]]
        if len(ib) > 10: msgs.append(f"interpolation: {len(ib) - 10} more sidecars")
        if ni == 0: msgs.append("interpolation: no field-figure or frame2d sidecars found")
    itxt = f"interp {REQUIRED_INTERPOLATION} {ni - len(ib)}/{ni}"
    # ratio vs raw csv
    rows = list(csv.DictReader(open(run_file(res, "diagnostics.csv"))))
    col = next((c for c in RATIO_COLS if c in rows[0]), None); rtxt = "ratio n/a"
    if col:
        h = json.load(open(figure_file(P, "history_ratio", "json")))["curves"][0]["values"]
        r0, r1 = float(rows[0][col]), float(rows[-1][col])
        if not (abs(h[0] - r0) <= 1e-12 * max(1, abs(r0)) and abs(h[-1] - r1) <= 1e-12 * max(1, abs(r1))):
            ok = False; msgs.append(f"ratio sidecar {h[0]},{h[-1]} vs csv {r0},{r1}")
        rtxt = f"ratio {h[0]:.4g} -> {h[-1]:.4g} ({col})"
    okf, mf, summ = check_fronts(res, rj, rows)
    if not okf: ok = False; msgs += mf
    # sedov
    hs = figure_file(P, "history_r_shock", "json")
    has_sedov = os.path.exists(hs) and "exact" in json.load(open(hs))
    prof = json.load(open(figure_file(P, "profiles_rho", "json")))
    has_sedov_p = any("r_exact" in c for c in prof["curves"])
    if (has_sedov or has_sedov_p) and rj["kappa0"] != 0: ok = False; msgs.append("Sedov overlay on a kappa0 != 0 run")
    op = figure_file(P, "make_plots_options", "json")             # written by make_plots; CLI --sedov for older plots
    requested = json.load(open(op))["sedov"] if os.path.exists(op) else sedov_cli
    if requested and rj["kappa0"] == 0 and not (has_sedov and has_sedov_p):
        ok = False; msgs.append(f"--sedov requested but overlay missing (history_r_shock {has_sedov}, profiles_rho {has_sedov_p})")
    mp4 = [f for f in ls(P.video) if f.endswith(".mp4")]
    print(f"{rj['name']:18s} {'PASS' if ok else 'FAIL'}  png {n['.png']} pdf {n['.pdf']} json {n['.json']}  "
          f"frame2d {len(f2)}  frame3d {len(f3)} ({'placeholder' if f3p else 'pyvista'})  mp4 {sorted(mp4)}  "
          f"{rtxt}  sedov {'yes' if has_sedov and has_sedov_p else 'no'}  "
          f"limits T {sorted(lim['T'])[0] if lim['T'] else None}  {itxt}  {'  '.join(summ)}")
    for m in msgs: print("    !", m)
    return ok


if __name__ == "__main__":
    args = sys.argv[1:]; sedov_cli = "--sedov" in args
    bad = [r for r in args if r != "--sedov" and not check(r, sedov_cli)]
    sys.exit(1 if bad else 0)
