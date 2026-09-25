"""The ONE definition of the plot folder layout (layout v2, 2026-09-25: every folder that holds images holds only .png).

    <run_dir>/plots/                      <exp_dir>/plots_family/
        png/   figure PNGs                    png/  pdf/  json/
        pdf/   the same figures as PDF
        json/  JSON sidecars (+ make_plots_options.json)
        animation/frames2d/   frame2d_<iii>.png only
        animation/frames3d/   frame3d_<iii>.png (or the flagged frame3d_mplplaceholder_<iii>.png) only
        animation/json/       per-frame JSON sidecars (frame2d_<iii>.json)
        animation/video/      animation2d.mp4, animation3d.mp4

Every writer (conventions.save, frames, make_plots) and every reader (tools/check_plots.py, tools/move_to_layout_v2.py)
takes its paths from here; no other module spells these folder names.  No matplotlib import, so light tools can use it.
"""
import os
from collections import namedtuple

LAYOUT_VERSION = 2
MOVES_MANIFEST = "moves.tsv"          # json/moves.tsv: written by tools/move_to_layout_v2.py when old-layout plots were moved
PlotPaths = namedtuple("PlotPaths", "root png pdf json anim frames2d frames3d anim_json video")


def plot_paths(root):
    """paths of one plots root (<run_dir>/plots or <exp_dir>/plots_family); nothing is created"""
    a = os.path.join(root, "animation")
    return PlotPaths(root=root, png=os.path.join(root, "png"), pdf=os.path.join(root, "pdf"), json=os.path.join(root, "json"),
                     anim=a, frames2d=os.path.join(a, "frames2d"), frames3d=os.path.join(a, "frames3d"),
                     anim_json=os.path.join(a, "json"), video=os.path.join(a, "video"))


def run_plots(run_dir):
    return plot_paths(os.path.join(run_dir, "plots"))


def family_plots(exp_dir):
    return plot_paths(os.path.join(exp_dir, "plots_family"))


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
