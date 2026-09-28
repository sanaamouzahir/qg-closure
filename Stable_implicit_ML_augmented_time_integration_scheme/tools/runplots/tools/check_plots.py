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
frame2d sidecar must record interpolation == 'gaussian' for each drawn field image (FAIL if missing or different);
definitions block (user order 2026-09-25, B): every figure PNG (plots/png, frames2d, frames3d, and the family root's png)
has a sidecar recording 'texts' (every text read back from the drawn figure except the block), 'symbols' and
'definitions' (the block); FAIL if the record is missing, if 'symbols' differs from the symbols re-extracted here from
'texts' (runplots/symbols.py), if any of them is absent from the block, or if the block lacks the parameters every figure
must define (gamma, R, c_s, kappa_0, b, mu, T_0; the P2 ball T_s, r_0, delta, x_c or the P1 spots A, sigma, x_1..x_K; the
heater Q, Q_0, s, P on forced runs -- decided from run.json, read here independently);
slice planes (order A): the slice sidecars record planes equal to run.json slice_planes_z;
shock Mach number (order C): history_shock_mach exists iff diagnostics.csv has a pressure-jump radius column; its R_s
equals the csv column where defined and is null where undefined (the front-radius rules above + a ray within dx/2 of the
last cell for the S/C03 argmax columns); M_s is null wherever R_s is; c_0 = sqrt(gamma R T0) of run.json; every frame2d
sidecar says whether the M_s trace was drawn, consistently with the csv.

P3 runs (run.json "geometry"; P3_DESIGN sec. 5): required definitions per ic kind (tgv, slab, kh, shock_blobs: every IC
parameter with its value); fronts x_T / x_s re-derived from the csv (csv NaN; SLAB x_s at t = 0; SLAB half-width on the
last cell centre |x - x_c| >= L/2 - dx/2) and M_s = (dx_s/dt)/c_0 (planar_x runs with an x_s column; c_0 = sqrt(gamma R T0)
for SLAB, sqrt(gamma p_1/rho_1) for BLOBS, both from run.json); every profiles_* sidecar records the run's geometry; the
family root's profile sidecars list only runs of the geometry they record.

    python tools/runplots/tools/check_plots.py --family <exp_dir> [...]     family roots only (definitions + layout)
    python tools/runplots/tools/check_plots.py --grids <plots_root> [...]   grid-comparison roots (make_plots --grids)
--grids (2026-09-28): every png has a profiles_*_grids sidecar; definitions block as above with the parameters required
by every run drawn (read from the runs' run.json); the runs are P1/P2 (no geometry), of one case, on distinct grids;
every (run, requested time) pair is drawn exactly once with |t - t_requested| <= the recorded tol (<= 1e-4); one colour
per grid, distinct across grids, and the same colour for a grid in every figure of the root; the drawn axis limits
equal the recorded fixed limits and contain every finite plotted value; layout (png/pdf/json only).
"""
import csv, glob, json, math, os, re, sys
# this file is tools/runplots/tools/check_plots.py; the package is tools/runplots/, so its parent tools/ goes on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from runplots.paths import (run_plots, family_plots, figure_file, MOVES_MANIFEST,           # the one layout definition
                            run_file, h5_files, experiment_dir, plot_paths)                                # (no matplotlib)
from runplots.symbols import symbols, symbols_of, math_segments                                             # the measuring instrument (no matplotlib)
RATIO_COLS = ["ratio_cv", "ratio_cv_over_ac_3vmag", "ratio_diff_cv_over_ac"]
AXIS_Q = {"shock_r_neggrad_axis_mean": ("shock_neggrad", "argmax"), "shock_r_absgrad_axis_mean": ("shock_absgrad", "argmax"),
          "shock_r_pjump_axis_mean": ("pjump", "crossing"), "thermal_r_axis_mean": ("thermal", "crossing")}
# pressure-jump radius columns (order C), and per-ray columns of the argmax ones (face rule), written here independently
PJUMP_COLS = ["shock_r_pjump_axis_mean", "pjump_r_mean", "r_shock_p_axes"]
RAY_COLS = {"pjump_r_mean": ["pjump_r_max"], "r_shock_p_axes": ["r_shock_p_px", "r_shock_p_py", "r_shock_p_pz"]}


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
    def flat(v):                                                 # str | list per panel | dict per field of str or list
        if isinstance(v, dict): return [x for u in v.values() for x in flat(u)]
        if isinstance(v, list): return [x for u in v for x in flat(u)]
        return [v]
    for sp in side:
        v = json.load(open(sp)).get("interpolation") if os.path.exists(sp) else "<sidecar missing>"
        vals = flat(v)
        if not vals or any(x != REQUIRED_INTERPOLATION for x in vals): bad.append((os.path.basename(sp), v))
    return bad, len(side)


# P3 initial conditions (P3_DESIGN sec. 1): the parameters every figure's definitions block must give a value, per ic kind,
# written here from the design independently of conventions.py
P3_REQUIRED = {
    "tgv":         {"V_0", "p_0", "\\rho_0", "T_0", "\\epsilon_T", "c_s"},
    "slab":        {"T_s", "T_0", "x_c", "w", "\\delta", "c_0"},
    "kh":          {"\\Delta U", "T_c", "T_h", "a", "y_1", "y_2", "p_0", "A", "\\sigma", "k_x", "\\epsilon_z"},
    "shock_blobs": {"M_1", "\\rho_1", "p_1", "\\rho_2", "p_2", "u_2", "c_1", "x_L", "x_R", "\\delta_s", "T_b", "r_b", "\\delta_b", "T_1",
                    "\\rho_b"},                                  # rho_b = p_1/(R T_b) (sec. 7 ruling: ic gains rhob)
}
GEOMETRY_OF = {"tgv": "periodic_3d", "slab": "planar_x", "kh": "shear_y", "shock_blobs": "planar_x"}


def required_symbols(rj):
    """symbols the definitions block of every figure of this run must define, decided from run.json alone"""
    ic = rj.get("ic") or {}
    if rj.get("geometry") or ic.get("kind") in P3_REQUIRED:
        req = {"\\gamma", "R", "\\kappa_0", "b", "\\mu"}
        k = ic.get("kind")
        if k not in P3_REQUIRED or GEOMETRY_OF[k] != rj.get("geometry"):
            return req | {f"<run.json ic kind {k!r} / geometry {rj.get('geometry')!r} mismatch>"}
        req |= P3_REQUIRED[k]
        if k == "slab": req |= {"p_0"} if ic.get("variant") == "isobaric" else {"\\rho_0"}
        if k == "shock_blobs": req |= {f"x_{j}" for j in range(1, len(ic.get("centres", [])) + 1)}
        return req
    req = {"\\gamma", "R", "\\kappa_0", "b", "\\mu", "T_0", "c_s"}
    if ic.get("kind") == "ball": req |= {"T_s", "r_0", "\\delta", "x_c"}
    elif ic.get("kind") == "blobs": req |= {"A", "\\sigma"} | {f"x_{k}" for k in range(1, len(ic.get("centres", [])) + 1)}
    else: req |= {"<run.json ic missing>"}
    if rj.get("Q_power"): req |= {"Q", "Q_0", "s", "P"}
    return req


def unvalued(definitions, required):
    """required parameters (all but the formula-defined Q) without an item '$<sym>=...<digit>...$' (or a set of values) of
    their own in the block: the block must give each parameter its value, not only mention the symbol"""
    have = set()
    for seg in math_segments(definitions):
        m = re.match(r"(.*?)(=|\\in)(.*)$", seg)
        if m and re.search(r"[0-9]", m.group(3)):
            lhs = symbols("$" + m.group(1) + "$")
            if len(lhs) == 1: have |= lhs
    return sorted(t for t in required if t != "Q" and t not in have)


def symbol_violations(P, frames2d=(), frames3d=(), required=frozenset()):
    """(sidecar, problem) for every figure PNG of a plots root (png/ + the given frames): the sidecar must carry texts,
    symbols, definitions; symbols == symbols(texts); symbols and `required` inside symbols(definitions).  Returns
    (violations, number of figures inspected)."""
    ls = lambda d: sorted(os.listdir(d)) if os.path.isdir(d) else []
    side = [(f, figure_file(P, f[:-4], "json")) for f in ls(P.png) if f.endswith(".png")]
    side += [(f, os.path.join(P.anim_json, f[:-4] + ".json")) for f in frames2d]
    side += [(f, os.path.join(P.anim_json, f[:-4].replace("mplplaceholder_", "") + ".json")) for f in frames3d]
    bad = []
    for png, sp in side:
        if not os.path.exists(sp): bad.append((png, "no sidecar")); continue
        d = json.load(open(sp))
        if not all(k in d for k in ("texts", "symbols", "definitions")): bad.append((png, "no symbol record")); continue
        again = symbols_of(d["texts"]); rec = set(d["symbols"]); defd = symbols(d["definitions"])
        if again != rec: bad.append((png, f"recorded symbols {sorted(rec ^ again)} differ from the recorded texts"))
        miss = sorted((again | set(required)) - defd)
        if miss: bad.append((png, f"undefined {miss}"))
        nv = unvalued(d["definitions"], required)
        if nv: bad.append((png, f"no value for {nv}"))
    return bad, len(side)


def check_family_root(exp_dir):
    """definitions check + layout on <exp_dir>/family_plots (required: the parameters common to every run of the family)"""
    FP = family_plots(exp_dir)
    runs = sorted(glob.glob(os.path.join(exp_dir, "cases", "*", "runs", "*")))
    rjs = [json.load(open(run_file(r, "run.json"))) for r in runs if os.path.exists(run_file(r, "run.json"))]
    req = set.intersection(*[required_symbols(dict(r, Q_power=None)) for r in rjs]) if rjs else set()
    sb, ns = symbol_violations(FP, required=req)
    lv = layout_violations(FP.root)
    gv = []                                                      # P3: a profile figure never mixes geometries
    for f in sorted(glob.glob(figure_file(FP, "profiles_*", "json"))):
        d = json.load(open(f))
        if "geometry" not in d: continue
        gs = {json.load(open(run_file(r, "run.json"))).get("geometry") for r in d.get("run_dirs", [])}
        if not d.get("run_dirs") or gs != {d["geometry"]}: gv.append((os.path.basename(f), sorted(map(str, gs))))
    ok = not sb and not lv and not gv and ns > 0
    print(f"{'family ' + os.path.basename(os.path.normpath(exp_dir)):18s} {'PASS' if ok else 'FAIL'}  png {ns}  "
          f"defs {ns - len({f for f, _ in sb})}/{ns}")
    for f, m in sb[:15]: print(f"    ! defs {f}: {m}")
    for d, f in lv[:10]: print(f"    ! layout: {f} in {d}")
    for f, g in gv[:10]: print(f"    ! geometry: {f} lists runs of geometries {g}")
    return ok


MAX_GRID_TIME_TOL = 1e-4                  # the outputs land one step past the nominal time (0.2% of a 0.05 cadence)


def check_grids_root(root):
    """definitions + layout + grid-overlay rules on a make_plots --grids plots root (module docstring)"""
    P = plot_paths(root)
    ls = lambda d: sorted(os.listdir(d)) if os.path.isdir(d) else []
    pngs = [f for f in ls(P.png) if f.endswith(".png")]
    msgs = []; req = None; colours = {}; ncurves = 0
    for f in pngs:
        sp = figure_file(P, f[:-4], "json")
        if not f.endswith("_grids.png") or not os.path.exists(sp): msgs.append(f"{f}: not a profiles_*_grids figure with sidecar"); continue
        d = json.load(open(sp)); rds = d.get("run_dirs") or []
        rjs = [json.load(open(run_file(r, "run.json"))) for r in rds]
        if len(rjs) < 2: msgs.append(f"{f}: {len(rjs)} runs"); continue
        if any(rj.get("geometry") for rj in rjs): msgs.append(f"{f}: P3 run in a --grids figure")
        if len({rj.get("case") for rj in rjs}) != 1: msgs.append(f"{f}: runs of several cases {sorted({str(rj.get('case')) for rj in rjs})}")
        Ns = [int(rj["N"]) for rj in rjs]
        if len(set(Ns)) != len(Ns): msgs.append(f"{f}: repeated grid N={Ns}")
        r_ = set.intersection(*[required_symbols(rj) for rj in rjs]); req = r_ if req is None else req & r_
        tol = float(d.get("tol", 1.0))
        if tol > MAX_GRID_TIME_TOL: msgs.append(f"{f}: time tolerance {tol} > {MAX_GRID_TIME_TOL}")
        cur = d.get("curves", []); ncurves += len(cur)
        seen = {}
        for c in cur:
            key = (c.get("run_dir"), c.get("t_requested")); seen[key] = seen.get(key, 0) + 1
            if abs(c["t"] - c["t_requested"]) > min(tol, MAX_GRID_TIME_TOL):
                msgs.append(f"{f}: {c.get('run')} t={c['t']} drawn for t_requested={c['t_requested']}")
            colours.setdefault(int(c["N"]), set()).add(c.get("color"))
        want = {(r, t) for r in rds for t in d.get("times_requested", [])}
        if set(seen) != want or any(v != 1 for v in seen.values()):
            msgs.append(f"{f}: (run, time) pairs drawn {sorted(seen.items())} vs required {sorted(want)}")
        for k in ("xlim", "ylim"):
            if d.get(k) is None or any(abs(a - b) > 1e-9 * max(1.0, abs(b)) for a, b in zip(d[k], d.get(k + "_drawn", []))):
                msgs.append(f"{f}: drawn {k} {d.get(k + '_drawn')} vs fixed {d.get(k)}")
        vals = [v for c in cur for v in c["values"] if v is not None]
        rs = [v for c in cur for v in c["r"] if v is not None]
        if vals and d.get("ylim") and not (d["ylim"][0] <= min(vals) and max(vals) <= d["ylim"][1]):
            msgs.append(f"{f}: values [{min(vals)}, {max(vals)}] outside ylim {d['ylim']}")
        if rs and d.get("xlim") and not (d["xlim"][0] <= min(rs) and max(rs) <= d["xlim"][1]):
            msgs.append(f"{f}: r [{min(rs)}, {max(rs)}] outside xlim {d['xlim']}")
    multi = {N: sorted(map(str, c)) for N, c in colours.items() if len(c) != 1}
    if multi: msgs.append(f"grid colours not fixed per grid: {multi}")
    flat = [next(iter(c)) for c in colours.values() if len(c) == 1]
    if len(set(flat)) != len(flat): msgs.append(f"two grids share a colour: {colours}")
    sb, ns = symbol_violations(P, required=req or set())
    lv = layout_violations(P.root)
    ok = not msgs and not sb and not lv and ns > 0
    print(f"{'grids ' + os.path.basename(os.path.normpath(os.path.dirname(os.path.abspath(root)))):18s} {'PASS' if ok else 'FAIL'}  "
          f"png {ns}  defs {ns - len({f for f, _ in sb})}/{ns}  curves {ncurves}  grid colours "
          f"{ {N: next(iter(c)) for N, c in sorted(colours.items()) if len(c) == 1} }")
    for m in msgs[:15]: print(f"    ! {m}")
    for f, m in sb[:15]: print(f"    ! defs {f}: {m}")
    for d_, f in lv[:10]: print(f"    ! layout: {f} in {d_}")
    return ok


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


def geo_undefined(rj, rows, col, key):
    """{row index: reason} for P3 front entries (x_T, x_s) that are undefined: csv NaN/empty/non-numeric; SLAB x_s at
    t = 0 (no shock in the initial state); SLAB half-width on the last cell centre (>= L/2 - dx/2: the fronts collide)"""
    dom = rj["domain"]; L = float(dom[0][1]) - float(dom[0][0]); dx = L / int(rj["N"]); slab = rj["ic"]["kind"] == "slab"
    bad = {}
    for i, r in enumerate(rows):
        v = _num(r.get(col))
        if v is None: bad[i] = f"csv {r.get(col)!r}"
        elif slab and key == "x_s" and float(r["t"]) == 0.0: bad[i] = "t = 0"
        elif slab and v >= 0.5 * L - 0.5 * dx - 1e-12: bad[i] = "last cell (fronts collide)"
    return bad


def check_fronts(res, rj, rows):
    """L016 check on history_r_shock / history_r_front (run sidecar + family sidecar); P3 runs: history_x_T / history_x_s
    (run sidecar + the family group sidecars history_<key>_*); returns (ok, msgs, summary)"""
    ok = True; msgs = []; summ = []
    FP = family_plots(experiment_dir(res))
    geo = bool(rj.get("geometry"))
    for key in (("x_T", "x_s") if geo else ("r_shock", "r_front")):
        sides = [("run", figure_file(run_plots(res), f"history_{key}", "json")), ("family", figure_file(FP, f"history_{key}", "json"))]
        if geo: sides = sides[:1] + [("family", f) for f in sorted(glob.glob(figure_file(FP, f"history_{key}_*", "json")))]
        for where, sp in sides:
            if not os.path.exists(sp): continue
            curves = [c for c in json.load(open(sp))["curves"] if c.get("run") == rj["name"]]
            if not curves:
                if where == "run": ok = False; msgs.append(f"{key}: no curve for {rj['name']} in the run sidecar")
                continue
            c = curves[0]; col = c.get("source")
            if col is None or col not in rows[0]:
                ok = False; msgs.append(f"{key} ({where}): sidecar source column {col!r} missing from diagnostics.csv"); continue
            bad = geo_undefined(rj, rows, col, key) if geo else undefined_entries(res, rows, col, key, int(rj["N"]), float(rj.get("L", 1.0)))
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


def check_shock_mach(res, rj, rows, frames2d):
    """order C checks on history_shock_mach (run + family sidecar) and on the frame2d M_s notes; returns (ok, msgs, summary)"""
    ok = True; msgs = []
    geo = rj.get("geometry")
    if geo: col = "x_s" if (geo == "planar_x" and "x_s" in rows[0]) else None      # P3: M_s = (dx_s/dt)/c_0
    else: col = next((c for c in PJUMP_COLS if c in rows[0]), None)
    sp = figure_file(run_plots(res), "history_shock_mach", "json")
    notes = {json.load(open(os.path.join(run_plots(res).anim_json, f[:-4] + ".json"))).get("shock_mach", {}).get("drawn")
             for f in frames2d if os.path.exists(os.path.join(run_plots(res).anim_json, f[:-4] + ".json"))}
    if col is None:
        if os.path.exists(sp): ok = False; msgs.append("history_shock_mach exists but diagnostics.csv has no pressure-jump column")
        if notes != {False}: ok = False; msgs.append(f"frame2d M_s notes {notes} (expected drawn=False: no blast)")
        return ok, msgs, "Ms absent (no blast)"
    if notes != {True}: ok = False; msgs.append(f"frame2d M_s notes {notes} (expected drawn=True)")
    N = int(rj["N"]); dom = rj.get("domain") or [[0.0, 1.0]]; L = float(dom[0][1]) - float(dom[0][0]); dx = L / N
    if geo: bad = geo_undefined(rj, rows, col, "x_s")
    else: bad = undefined_entries(res, rows, col, "r_shock", N, L)  # csv NaN, fronts.csv flags, t = 0
    for c in RAY_COLS.get(col, []):
        if c not in rows[0]: continue
        for i, r in enumerate(rows):
            v = _num(r.get(c))
            if v is not None and v >= 0.5 * L - 0.5 * dx - 0.5 * dx - 1e-12: bad.setdefault(i, f"ray {c} within dx/2 of the last cell")
    c0 = math.sqrt(float(rj["gamma"]) * float(rj["R"]) * float(rj["T0"]))
    if geo and rj["ic"]["kind"] == "shock_blobs":                     # BLOBS: ambient c_1 = sqrt(gamma p_1/rho_1)
        c0 = math.sqrt(float(rj["gamma"]) * float(rj["ic"]["p1"]) / float(rj["ic"]["rho1"]))
    summ = "Ms ?"
    FPm = family_plots(experiment_dir(res))
    fam = [figure_file(FPm, "history_shock_mach", "json")]
    if geo: fam = sorted(glob.glob(figure_file(FPm, "history_shock_mach_*", "json")))
    for where, path in [("run", sp)] + [("family", f) for f in fam]:
        if not os.path.exists(path):
            if where == "run": ok = False; msgs.append("history_shock_mach missing")
            continue
        d = json.load(open(path))
        cur = [c for c in d["curves"] if c.get("run") == rj["name"]]
        if not cur:
            if where == "run": ok = False; msgs.append("history_shock_mach: no curve for this run")
            continue
        c = cur[0]; Rs, Ms = c.get("R_s"), c.get("values")
        if c.get("source") != col: ok = False; msgs.append(f"M_s ({where}): source {c.get('source')!r} vs csv column {col!r}")
        if c.get("c0") is None or abs(c["c0"] - c0) > 1e-12 * c0: ok = False; msgs.append(f"M_s ({where}): c0 {c.get('c0')} vs {c0}")
        if Rs is None or len(Rs) != len(rows) or len(Ms) != len(rows):
            ok = False; msgs.append(f"M_s ({where}): lengths R_s {None if Rs is None else len(Rs)} M_s {len(Ms)} vs csv {len(rows)}"); continue
        nerr = 0
        for i in range(len(rows)):
            if i in bad:
                if Rs[i] is not None or Ms[i] is not None:
                    nerr += 1; msgs.append(f"M_s ({where}) t={float(rows[i]['t']):.4g}: R_s {Rs[i]} / M_s {Ms[i]} where R_s is undefined ({bad[i]})")
            else:
                x = float(rows[i][col])
                if Rs[i] is None or abs(Rs[i] - x) > 1e-12 * max(1.0, abs(x)):
                    nerr += 1; msgs.append(f"M_s ({where}) t={float(rows[i]['t']):.4g}: R_s {Rs[i]} vs csv {x}")
        if nerr: ok = False
        if where == "run":
            fin = [m for m in Ms if m is not None]
            summ = f"Ms[{col}] gaps {len(Ms) - len(fin)}/{len(Ms)}"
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
    zwant = [float(z) for z in rj.get("slice_planes_z", [])]
    for fld in ("T", "rho", "p", "mach"):
        vals = set()
        for f in glob.glob(figure_file(P, f"slice_{fld}_z*_t*", "json")) + [figure_file(P, f"slices_{fld}_sequence", "json")]:
            d = json.load(open(f)); vals.add((d["vmin"], d["vmax"]))
            zp = [pl.get("z") for pl in d.get("planes", [])]
            if not zwant or any(abs(a - b) > 1e-12 for a, b in zip(zp, zwant)) or len(zp) != len(zwant):
                ok = False; msgs.append(f"slice planes {zp} in {os.path.basename(f)} vs run.json slice_planes_z {zwant}")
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
    # definitions block on every figure and frame (order B)
    sb, ns = symbol_violations(P, f2, f3, required_symbols(rj))
    if sb or ns == 0:
        ok = False; msgs += [f"defs {f}: {m}" for f, m in sb[:12]]
        if len(sb) > 12: msgs.append(f"defs: {len(sb) - 12} more figures")
    dtxt = f"defs {ns - len({f for f, _ in sb})}/{ns}"
    # shock Mach number (order C)
    okm, mm, mtxt = check_shock_mach(res, rj, rows, f2)
    if not okm: ok = False; msgs += mm
    # sedov
    hs = figure_file(P, "history_r_shock", "json")
    has_sedov = os.path.exists(hs) and "exact" in json.load(open(hs))
    prof = json.load(open(figure_file(P, "profiles_rho", "json")))
    gtxt = ""
    if rj.get("geometry"):                                        # P3: every profile sidecar records the run's geometry
        for f in sorted(glob.glob(figure_file(P, "profiles_*", "json"))):
            g = json.load(open(f)).get("geometry")
            if g != rj["geometry"]: ok = False; msgs.append(f"{os.path.basename(f)}: geometry {g!r} vs run.json {rj['geometry']!r}")
        gtxt = f"  geometry {rj['geometry']}"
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
          f"limits T {sorted(lim['T'])[0] if lim['T'] else None}  {itxt}  {dtxt}  {mtxt}  {'  '.join(summ)}{gtxt}")
    for m in msgs: print("    !", m)
    return ok


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--family":
        sys.exit(0 if all([check_family_root(e) for e in args[1:]]) else 1)
    if args and args[0] == "--grids":
        sys.exit(0 if (args[1:] and all([check_grids_root(g) for g in args[1:]])) else 1)
    sedov_cli = "--sedov" in args
    bad = [r for r in args if r != "--sedov" and not check(r, sedov_cli)]
    sys.exit(1 if bad else 0)
