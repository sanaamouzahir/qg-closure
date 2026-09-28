"""Make every figure and animation frame for one run, or the family figures for several runs.

    cd <project root>; export PYTHONPATH=$PWD/tools          (the package is tools/runplots/)
    python -m runplots.make_plots <run_dir> [--no-3d] [--fields T rho p mach] [--sedov] [--history-only]
    python -m runplots.make_plots --family <out_dir> <run_dir1> <run_dir2> ...
    python -m runplots.make_plots --grids <plots_root> <run_dir1> <run_dir2> ... [--times 0.25 0.5 ...]
<run_dir> = a run root experiments/<family>/cases/<case>/runs/<run>/ (inputs located by paths.py: setup/run.json,
tables/diagnostics.csv, output/**/data_*.h5); <out_dir> = the experiment dir, e.g. experiments/P2_point_explosion.

Outputs (one run; layout v2 = runplots/paths.py, every folder holding images holds only .png):
    <run_dir>/plots/png/ pdf/ json/        static figures (png, pdf, json sidecar; json/ also make_plots_options.json);
                                           slice stems slice_<f>_z<planes>_t<t> (planes = run.json slice_planes_z)
    <run_dir>/plots/animation/frames2d/    frame2d_iii.png (one per saved output); animation/json/frame2d_iii.json
    <run_dir>/plots/animation/frames3d/    frame3d_iii.png (one per saved output)
    <run_dir>/plots/animation/video/       animation2d.mp4, animation3d.mp4
Outputs (family):
    <out_dir>/family_plots/png/ pdf/ json/ history_<key> with all lanes, profiles with lane S overlaid on each conduction lane
    (file stems and colours use the OLD lane id from run.json "lane" -- the case names are too long for stems; the legends
    are math-only, i.e. show the parameters, never a lane or case name)
P3 runs (run.json "geometry" in periodic_3d / planar_x / shear_y; P3_DESIGN sec. 5): the same set, with geometry profiles
(figures.geo_profiles_figure: plane averages vs x or y, or the x-line through (y_c, z_c)), the geometry histories
GEO_HISTORY_KEYS and the case iso-surfaces in the 3D frames.  P3 family: history_<key>_<group> per group (TGV, SLABi,
SLABp, KH, BLOB, BLOBc: one IC formula set per figure), history_<key>_all for the case-independent keys (all cases overlaid) and profiles_<field>_<lane>_grids overlaying the grid variants of one case
(same geometry only; mixing geometries is refused).  A family mixing P3 and P1/P2 runs is refused.
Grid comparison of one P1/P2 case (--grids, 2026-09-28): <plots_root>/{png,pdf,json}/profiles_<field>_<base lane>_grids
for field in figures.GRID_PROFILE_FIELDS (T, rho, p, v_r; shell-averaged radial profiles), every grid overlaid at the
requested times (each run must have an output there, figures.GRID_TIME_TOL), colour per grid (conventions.GRID_COLORS)
+ grid line style, alpha per time, axis limits fixed per figure; <plots_root> is e.g. cases/<case>/grid_comparison (never
a run's plots/).  Refused: P3 runs (use --family), one grid only, runs of different cases or different physics.
Checked by tools/check_plots.py --grids <plots_root>.
"""
import argparse, json, os, sys
import numpy as np
from . import conventions as C
from .loaders import Run
from . import figures as FIG
from . import frames as FR

HISTORY_KEYS = [("maxT", True), ("minrho", True), ("minp", True), ("maxmach", False), ("ratio", True),
                ("r_shock", False), ("r_front", False), ("ekin_frac", False), ("mass_drift", True), ("energy_drift", True), ("limiter", False),
                ("shock_mach", False)]                          # M_s = (dR_s/dt)/c_0, blast runs only (user order 2026-09-25, C)
# P3 geometry histories (drawn only for runs with run.json "geometry", in addition to the generic HISTORY_KEYS; M_s of the
# planar_x runs comes through "shock_mach" above, from x_s)
GEO_HISTORY_KEYS = [("x_T", False), ("x_s", False), ("theta", False), ("theta_T", False), ("v_rms", False),
                    ("ekin_ratio", False), ("enstrophy", True), ("T_rms", False), ("V_hot", False), ("V_cold", False), ("M_cold", False),
                    ("planarity", True)]


def sedov_radius(params):
    """r_s(t) = xi0 (E0 t^2 / rho0)^(1/5) from run.json entries E0, rho0, xi0 (xi0 = 1.1517 for gamma = 5/3, spherical)"""
    E0, rho0, xi0 = params.get("E0"), params.get("rho0", 1.0), params.get("xi0", 1.1517)
    if E0 is None: return None
    return lambda t: xi0 * (E0 * t**2 / rho0)**0.2


def pick_indices(run, n=4):
    """t = 0, early, middle, end"""
    nt = len(run.times)
    if nt <= n: return list(range(nt))
    return sorted(set([0, max(1, nt // 10), nt // 2, nt - 1]))


def one_run(run_dir, fields=("T", "rho", "p", "mach"), do_3d=True, sedov=False, fps=C.VIDEO_FPS, history_only=False):
    """history_only: rewrite only the history_* figures and sidecars (e.g. after a HIST_COLUMNS or front-flag change);
    slices, profiles, frames and make_plots_options.json stay as they are."""
    C.apply_style()
    run = Run(run_dir)
    miss = [k for k in C.SETUP_KEYS if k not in run.params]
    if miss: raise KeyError(f"{run_dir}: run.json lacks {miss}; run tools/runplots/tools/make_runjson.py --add-setup-keys first")
    P = C.run_plots(run.dir)
    geo = C.check_geometry(run.params) if run.params.get("geometry") else None      # P3 runs only
    if geo and sedov: raise ValueError(f"--sedov is a P2 blast overlay; {run.name} has geometry {geo}")
    idx = pick_indices(run)
    all_idx = list(range(len(run.times)))
    print(f"[{run.name}] {len(run.times)} outputs, t = {run.times[0]:.3g} .. {run.times[-1]:.3g}")
    exact_label = None; rs = None
    if sedov and run.params.get("kappa0", 0) == 0:
        if sedov_radius(run.params) is None:                    # a requested overlay that would draw nothing is an error
            raise ValueError(f"--sedov on kappa0 = 0 run {run.name} but run.json has no E0")
        exact_label = r"$r_s=\xi_0(E_0t^{2}/\rho_0)^{1/5}$"; rs = sedov_radius(run.params)
    if history_only:
        _histories(run, P, rs, exact_label); print(f"[{run.name}] histories done -> {P.root}"); return
    limits = {name: FIG._limits(run, name, all_idx[:: max(1, len(all_idx) // 8)]) for name in set(fields) | {"T", "rho"}}

    # slices and sequences, on the run's slice planes (run.json slice_planes_z: P2 z0.5, P1 the hot-spot centre planes)
    zs = C.slice_planes(run.params); ztag = "_".join(f"{z:g}" for z in zs)
    for name in fields:
        for i in idx:
            FIG.slice_figure(run, i, name, P, f"slice_{name}_z{ztag}_t{run.times[i]:.2f}", limits=limits[name])
        FIG.slices_sequence(run, name, P, f"slices_{name}_sequence", idx, limits[name])

    # radial profiles (single centred spot); Sedov curve for rho only if the run provides E0 and kappa0 == 0
    exact = None
    os.makedirs(P.json, exist_ok=True)
    opts = dict(sedov=bool(sedov), fields=list(fields), do_3d=bool(do_3d), slice_planes_z=zs,
                shock_mach=("drawn (history_shock_mach, frame2d third trace)" if run.history is not None and "shock_mach" in run.history
                            else "absent: no pressure-jump radius column (no blast), trace not drawn"))
    if geo:
        opts["geometry"] = geo
        opts["profiles"] = list(FIG.GEO_PROFILE_FIELDS[geo])
        if not (run.history is not None and "shock_mach" in run.history):
            opts["shock_mach"] = "absent: no planar shock front column x_s (planar_x runs only), trace not drawn"
    with open(C.figure_file(P, "make_plots_options", "json"), "w") as fh:     # read by tools/check_plots.py
        json.dump(opts, fh)
    if geo:                                                      # P3: geometry profiles (plane averages / x-line)
        for name in FIG.GEO_PROFILE_FIELDS[geo]:
            FIG.geo_profiles_figure(run, name, P, f"profiles_{name}", idx)
    else:
        for name in ("rho", "p", "T", "vr"):
            FIG.profiles_figure(run, name, P, f"profiles_{name}", idx, exact=exact, exact_label=exact_label,
                                vline=rs if name == "rho" else None)

    _histories(run, P, rs, exact_label)

    # animation frames
    for i in all_idx:
        FR.frame2d(run, i, P, limits)
    FR.assemble(P.frames2d, "frame2d_%03d.png", os.path.join(P.video, "animation2d.mp4"), fps=fps)
    if do_3d:
        levels = FR.geo_surfaces(run, all_idx) if geo else FR._levels(run, all_idx)
        az = np.linspace(-150, -60, len(all_idx))
        for i in all_idx:
            FR.frame3d(run, i, P, levels, az[i])
        pat = "frame3d_%03d.png" if os.path.exists(os.path.join(P.frames3d, "frame3d_000.png")) else "frame3d_mplplaceholder_%03d.png"
        FR.assemble(P.frames3d, pat, os.path.join(P.video, "animation3d.mp4"), fps=fps)
    print(f"[{run.name}] done -> {P.root}")


def _histories(run, P, rs, exact_label):
    if run.history is not None:
        for key, logy in HISTORY_KEYS:
            if key in run.history:
                ref = (1.0, r"$\lambda_{\mathrm{diff}}=\lambda_{\mathrm{ac}}$") if key == "ratio" else None
                FIG.history_figure([run], key, P, f"history_{key}", logy=logy, reference=ref,
                                   exact=(rs, exact_label) if (key == "r_shock" and rs is not None) else None)
        if run.params.get("geometry"):
            for key, logy in GEO_HISTORY_KEYS:
                if key in run.history:
                    FIG.history_figure([run], key, P, f"history_{key}", logy=logy)
        if "dt" in run.history:
            FIG.dt_limits_figure(run, P, "history_dt_limits")


def family(out_dir, run_dirs):
    C.apply_style()
    runs = [Run(d) for d in run_dirs]
    cols = {}                                                    # distinct base lanes must get distinct colours
    for r in runs: cols.setdefault(C.lane_color(r.lane), set()).add(C.base_lane(r.lane))
    clash = {c: sorted(b) for c, b in cols.items() if len(b) > 1}
    assert not clash, f"lane colour clash in family: {clash}"
    P = C.family_plots(out_dir)
    ngeo = sum(bool(r.params.get("geometry")) for r in runs)
    if ngeo:
        if ngeo != len(runs): raise ValueError("family mixes P3 (geometry) runs with P1/P2 runs")
        return _geo_family(runs, P)
    for key, logy in HISTORY_KEYS:
        if any(r.history is not None and key in r.history for r in runs):
            ref = (1.0, r"$\lambda_{\mathrm{diff}}=\lambda_{\mathrm{ac}}$") if key == "ratio" else None
            FIG.history_figure(runs, key, P, f"history_{key}", logy=logy, reference=ref)
    base = [r for r in runs if r.params.get("kappa0", 0) == 0]
    if base:
        for r in runs:
            if r is base[0]: continue
            idx = pick_indices(r)
            for name in ("rho", "p", "T"):
                FIG.profiles_figure(r, name, P, f"profiles_{name}_{r.lane}_vs_{base[0].lane}", idx, overlay=base[0])
    print(f"[family] done -> {P.root}")


# generic, case-independent histories overlaid across all P3 cases of a family (history_<key>_all; the definitions
# block then carries the IC formulas of every case drawn).  Front radii / M_s stay per group (their definitions differ).
CROSS_CASE_KEYS = ("maxT", "minrho", "minp", "maxmach", "ratio", "mass_drift", "energy_drift", "limiter", "ekin_ratio",
                   "enstrophy")


def _geo_family(runs, P):
    """P3 family figures: per group (conventions.group_tag: one IC formula set per figure) every history key any of its
    runs has, lanes overlaid (history_<key>_<group>); with several groups, the CROSS_CASE_KEYS histories of all runs
    overlaid (history_<key>_all); per case with several grids, the geometry profiles of the grid
    variants overlaid (profiles_<field>_<base lane>_grids; the finest grid is the base)"""
    groups = {}
    for r in runs: groups.setdefault(C.group_tag(r.params), []).append(r)
    for tag, rs in groups.items():
        for key, logy in HISTORY_KEYS + GEO_HISTORY_KEYS:
            if any(r.history is not None and key in r.history for r in rs):
                ref = (1.0, r"$\lambda_{\mathrm{diff}}=\lambda_{\mathrm{ac}}$") if key == "ratio" else None
                FIG.history_figure(rs, key, P, f"history_{key}_{tag}", logy=logy, reference=ref)
    if len(groups) > 1:                                          # histories may overlay across cases (profiles never do)
        for key, logy in HISTORY_KEYS + GEO_HISTORY_KEYS:
            if key not in CROSS_CASE_KEYS: continue
            rs = [r for r in runs if r.history is not None and key in r.history]
            if len({C.group_tag(r.params) for r in rs}) > 1:
                ref = (1.0, r"$\lambda_{\mathrm{diff}}=\lambda_{\mathrm{ac}}$") if key == "ratio" else None
                FIG.history_figure(rs, key, P, f"history_{key}_all", logy=logy, reference=ref)
    cases = {}
    for r in runs: cases.setdefault(r.params.get("case") or C.base_lane(r.lane), []).append(r)
    for case, rs in cases.items():
        if len(rs) < 2: continue
        rs = sorted(rs, key=lambda r: -int(r.params["N"]))
        geo = C.check_geometry(rs[0].params)
        idx = pick_indices(rs[0])
        for name in FIG.GEO_PROFILE_FIELDS[geo]:
            FIG.geo_profiles_figure(rs[0], name, P, f"profiles_{name}_{C.base_lane(rs[0].lane)}_grids", idx, overlays=rs[1:])
    print(f"[family P3] done -> {P.root}")


GRID_SAME_KEYS = ("gamma", "R", "kappa0", "kappa_exponent", "mu", "T0", "ic", "heater", "domain", "bulk_viscosity", "case")


def grids(out_root, run_dirs, times=None, fields=FIG.GRID_PROFILE_FIELDS):
    """P1/P2 grid comparison of one case (module docstring); times default: the output times common to all runs,
    subsampled to five (t_end included)"""
    C.apply_style()
    runs = sorted([Run(d) for d in run_dirs], key=lambda r: int(r.params["N"]))
    if any(r.params.get("geometry") for r in runs):
        raise ValueError("--grids is the P1/P2 radial path; P3 grid overlays are made by --family")
    Ns = [int(r.params["N"]) for r in runs]
    if len(runs) < 2 or len(set(Ns)) != len(Ns): raise ValueError(f"--grids needs >= 2 runs on distinct grids, got N={Ns}")
    for k in GRID_SAME_KEYS:
        vals = {json.dumps(r.params.get(k), sort_keys=True) for r in runs}
        if len(vals) != 1: raise ValueError(f"--grids: runs differ in run.json {k!r}: {sorted(vals)}")
    qp = [float(r.params.get("Q_power") or 0.0) for r in runs]
    if max(qp) - min(qp) > 1e-12 * max(1e-300, max(abs(q) for q in qp)): raise ValueError(f"--grids: Q_power differs {qp}")
    if times is None:
        common = [t for t in runs[0].times if all(abs(np.asarray(r.times) - t).min() <= FIG.GRID_TIME_TOL for r in runs[1:])]
        common = [float(t) for t in common if t > 0]
        times = sorted({common[int(round(k))] for k in np.linspace(0, len(common) - 1, 5)})
    times = [float(t) for t in times]
    P = C.plot_paths(out_root)
    lane = C.base_lane(runs[-1].lane)
    for name in fields:
        FIG.grid_profiles_figure(runs, name, P, f"profiles_{name}_{lane}_grids", times)
    os.makedirs(P.json, exist_ok=True)
    with open(C.figure_file(P, "grids_options", "json"), "w") as fh:
        json.dump(dict(run_dirs=[r.dir for r in runs], N=Ns, times=times, fields=list(fields), lane=lane), fh)
    print(f"[grids {lane}] N={Ns} t={times} -> {P.root}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--family", metavar="OUT_DIR", help="make family figures into OUT_DIR/family_plots/{png,pdf,json} from the given run dirs")
    ap.add_argument("--grids", metavar="PLOTS_ROOT", help="grid comparison of one P1/P2 case into PLOTS_ROOT/{png,pdf,json}")
    ap.add_argument("--times", nargs="+", type=float, help="--grids: output times to overlay (every run must have them)")
    ap.add_argument("--no-3d", action="store_true")
    ap.add_argument("--sedov", action="store_true", help="overlay the Sedov shock radius on kappa0 = 0 runs (needs E0 in run.json)")
    ap.add_argument("--fields", nargs="+", default=["T", "rho", "p", "mach"])
    ap.add_argument("--fps", type=int, default=C.VIDEO_FPS)
    ap.add_argument("--history-only", action="store_true", help="rewrite only the history_* figures and sidecars")
    a = ap.parse_args(argv)
    if a.family and a.grids: ap.error("--family and --grids are exclusive")
    if a.grids:
        grids(a.grids, a.paths, times=a.times)
    elif a.family:
        family(a.family, a.paths)
    else:
        for d in a.paths:
            one_run(d, fields=a.fields, do_3d=not a.no_3d, sedov=a.sedov, fps=a.fps, history_only=a.history_only)


if __name__ == "__main__":
    main()
