"""The ONE definition of the plot folder layout (layout v2, 2026-09-25: every folder that holds images holds only .png),
and of where a run's input files live (project restructure 2026-09-25).

    <run_dir>/plots/                      <exp_dir>/family_plots/
        png/   figure PNGs                    png/  pdf/  json/
        pdf/   the same figures as PDF
        json/  JSON sidecars (+ make_plots_options.json)
        animation/frames2d/   frame2d_<iii>.png only
        animation/frames3d/   frame3d_<iii>.png (or the flagged frame3d_mplplaceholder_<iii>.png) only
        animation/json/       per-frame JSON sidecars (frame2d_<iii>.json)
        animation/video/      animation2d.mp4, animation3d.mp4

Run directory = the run ROOT, <exp_dir>/cases/<case>/runs/<run>/ (restructure 2026-09-25):
    setup/run.json            runplots parameters (tools/make_runjson.py); setup/run_meta.json, setup/case_*.json
    tables/diagnostics.csv    history; tables/fronts.csv next to it; tables/run_summary.json
    output/**/domain/data_*.h5  JAX-Fluids outputs -- the ONLY place h5 files are searched when output/ exists (the run
                              root also holds preflight/ runs with their own h5, which must not be picked up)
    plots/                    the plots root above
Old-layout run dirs (results_<N>/ with run.json, diagnostics/diagnostics.csv and the h5 tree directly inside; the toy
run of tests/make_toy_run.py) still resolve through the fallbacks in RUN_FILES / h5_files.

Every writer (conventions.save, frames, make_plots) and every reader (tools/check_plots.py, tools/move_to_layout_v2.py)
takes its paths from here; no other module spells these folder names.  No matplotlib import, so light tools can use it.
"""
import glob, os
from collections import namedtuple

LAYOUT_VERSION = 2
MOVES_MANIFEST = "moves.tsv"          # <plots root>/json/moves.tsv: written by tools/move_to_layout_v2.py when old-layout plots
                                      # were moved.  The runs' copies were moved to <run>/tables/plots_moves.tsv by the
                                      # restructure; family_plots/json/moves.tsv stays and is tolerated there.
FAMILY_PLOTS = "family_plots"         # was plots_family before the restructure
# run input files: candidates relative to the run root, first existing wins (new layout first, then the old layouts)
RUN_FILES = {
    "run.json":         ("setup/run.json", "run.json"),
    "run_meta.json":    ("setup/run_meta.json", "run_meta.json"),
    "run_summary.json": ("tables/run_summary.json", "run_summary.json"),
    "diagnostics.csv":  ("tables/diagnostics.csv", "diagnostics.csv", "diagnostics/diagnostics.csv"),
}
PlotPaths = namedtuple("PlotPaths", "root png pdf json anim frames2d frames3d anim_json video")


def plot_paths(root):
    """paths of one plots root (<run_dir>/plots or <exp_dir>/family_plots); nothing is created"""
    a = os.path.join(root, "animation")
    return PlotPaths(root=root, png=os.path.join(root, "png"), pdf=os.path.join(root, "pdf"), json=os.path.join(root, "json"),
                     anim=a, frames2d=os.path.join(a, "frames2d"), frames3d=os.path.join(a, "frames3d"),
                     anim_json=os.path.join(a, "json"), video=os.path.join(a, "video"))


def run_plots(run_dir):
    return plot_paths(os.path.join(run_dir, "plots"))


def family_plots(exp_dir):
    return plot_paths(os.path.join(exp_dir, FAMILY_PLOTS))


def run_file(run_dir, name):
    """path of run input `name` (a RUN_FILES key): the first existing candidate; if none exists, the new-layout path"""
    cands = [os.path.join(run_dir, *c.split("/")) for c in RUN_FILES[name]]
    return next((p for p in cands if os.path.exists(p)), cands[0])


def h5_files(run_dir):
    """JAX-Fluids data_*.h5 of a run, sorted by path (loaders.Run re-sorts by time).  Searched under
    <run_dir>/output/ only when it exists; else recursively under run_dir (old layout).  Per-process files other than
    proc0 are dropped.  The pattern needs a basename starting with data_, so restart copies such as
    output/restart_forced_h5/<case>__domain__data_<t>.h5 are not outputs."""
    top = os.path.join(run_dir, "output")
    if not os.path.isdir(top): top = run_dir
    for p in (os.path.join(top, "**", "domain", "data_*.h5"), os.path.join(top, "**", "data_*.h5")):
        fs = sorted(glob.glob(p, recursive=True))
        fs = [f for f in fs if "proc" not in os.path.basename(f) or "proc0_" in os.path.basename(f)]
        if fs: return fs
    return []


def experiment_dir(run_dir):
    """<exp_dir> of a run root <exp_dir>/cases/<case>/runs/<run>; for any other dir (old results_<N>, a preflight run
    root, the toy) the grandparent, as before the restructure"""
    r = os.path.abspath(run_dir)
    up = lambda p, n: p if n == 0 else up(os.path.dirname(p), n - 1)
    if os.path.basename(up(r, 1)) == "runs" and os.path.basename(up(r, 3)) == "cases": return up(r, 4)
    return up(r, 2)


def figure_file(P, stem, ext):
    """<root>/<ext>/<stem>.<ext> for ext in png, pdf, json"""
    return os.path.join({"png": P.png, "pdf": P.pdf, "json": P.json}[ext], f"{stem}.{ext}")


def destination(P, name):
    """layout-v2 folder for a file named `name` found directly in P.root (a static figure file) or in P.anim (an animation
    file) of an old-layout plots root; None if the name matches no rule (the mover then leaves it and reports it)"""
    if name.startswith(("frame2d_", "frame3d_")):
        kind = "frames2d" if name.startswith("frame2d_") else "frames3d"
        if name.endswith(".png"): return getattr(P, kind)
        if name.endswith(".json"): return P.anim_json
        return None
    if name.endswith(".mp4"): return P.video
    ext = os.path.splitext(name)[1].lstrip(".")
    return {"png": P.png, "pdf": P.pdf, "json": P.json}.get(ext)
