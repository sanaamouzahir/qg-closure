"""Animation frames, one per saved output, and their assembly.

    plots/animation/frames2d/frame2d_<iii>.png   T slice | rho slice | histories with a moving marker   (layout approved 2026-09-24)
    plots/animation/json/frame2d_<iii>.json      colour limits and imshow interpolation used by that frame
    plots/animation/frames3d/frame3d_<iii>.png   cutaway iso-surfaces: rho at the shock, T at the thermal front, T at the hot core
    plots/animation/video/animation2d.mp4, animation3d.mp4   (ffmpeg, 6 fps; frames are kept for Blender)
Folder names come from runplots/paths.py (layout v2).
The 3D frame uses PyVista (off-screen) when importable; otherwise a matplotlib placeholder (flagged in the file name).
"""
import json, os, subprocess
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from . import conventions as C
from .loaders import HIST_LABELS


def _extent(x, y):
    dx, dy = x[1] - x[0], y[1] - y[0]
    return [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]

def _ticks(ax, x, y):
    e = _extent(x, y)
    ax.set_xticks([e[0], 0.5 * (e[0] + e[1]), e[1]]); ax.set_yticks([e[2], 0.5 * (e[2] + e[3]), e[3]])


def frame2d(run, i, P, limits, hist_keys=("ratio", "maxmach")):
    """P = paths.PlotPaths of the run; writes frames2d/frame2d_<iii>.png and json/frame2d_<iii>.json under P.anim"""
    F = run.fields(i); x, y, z = run.grid(); k = len(z) // 2; t = float(run.times[i])
    fig = plt.figure(figsize=(9.6, 3.9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15], hspace=0.5, wspace=0.55)
    axT = fig.add_subplot(gs[:, 0]); axR = fig.add_subplot(gs[:, 1]); axh = [fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2])]
    used = {}; interp = {}                                       # interp kept out of `limits` (check_plots compares limits as tuples)
    for ax, name in ((axT, "T"), (axR, "rho")):
        im = ax.imshow(F[name][:, :, k].T, origin="lower", extent=_extent(x, y),
                       cmap=C.FIELDS[name]["cmap"], norm=C.norm_for(name, *limits[name]), interpolation=C.FIELD_INTERPOLATION)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label(C.FIELDS[name]["label"])
        ax.set_xlabel(r"$x$"); _ticks(ax, x, y)
        used[name] = dict(vmin=float(im.norm.vmin), vmax=float(im.norm.vmax))
        interp[name] = im.get_interpolation()                    # read back from the drawn image (L008)
    axT.set_ylabel(r"$y$"); axR.set_yticklabels([])
    H = run.history; color = C.lane_color(run.lane)
    for ax, key in zip(axh, hist_keys):
        if H is not None and key in H:
            m = H["t"] <= t + 1e-9                               # NaN entries (undefined values) stay gaps
            ax.plot(H["t"], H[key], color="0.85"); ax.plot(H["t"][m], H[key][m], color=color)
            yv = np.interp(t, H["t"], H[key])                    # NaN if a neighbouring entry is NaN: no marker
            if np.isfinite(yv): ax.plot([t], [yv], "o", color=color, mfc="white")
            if key in ("ratio", "lam_diff", "lam_ac", "dt") and np.any(H[key] > 0): ax.set_yscale("log")   # all-zero stays linear
            ax.set_xlim(0, H["t"][-1])
        ax.axvline(t, color="0.6", lw=0.6, ls=":"); ax.set_ylabel(HIST_LABELS.get(key, key))
    axh[0].set_xticklabels([]); axh[1].set_xlabel(r"$t$")
    C.header(fig, run.params, t=t, sup=True, fontsize=8.5); C.footer(fig, y=0.0)
    os.makedirs(P.frames2d, exist_ok=True); os.makedirs(P.anim_json, exist_ok=True)
    fig.savefig(os.path.join(P.frames2d, f"frame2d_{i:03d}.png"), dpi=150, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
    with open(os.path.join(P.anim_json, f"frame2d_{i:03d}.json"), "w") as fh:                 # colour limits actually used by this frame
        json.dump(dict(t=t, limits=used, interpolation=interp), fh)


# ---- 3D ---------------------------------------------------------------------------------------------------------
def _levels(run, indices):
    """iso-levels fixed over the run: shock = 1.8 rho_0 (or 0.6 max rho if lower), front = 0.05 T_s, core = 0.3 T_s"""
    Ts = max(np.nanmax(run.fields(indices[0])["T"]), 1e-300)
    rho0 = float(np.median(run.fields(indices[0])["rho"]))
    rmax = max(np.nanmax(run.fields(i)["rho"]) for i in indices)
    return dict(rho=min(1.8 * rho0, 0.6 * rmax), Tfront=0.05 * Ts, Tcore=0.3 * Ts)


def frame3d(run, i, P, levels, azim):
    """writes frames3d/frame3d_<iii>.png (pyvista) or frames3d/frame3d_mplplaceholder_<iii>.png under P.anim"""
    os.makedirs(P.frames3d, exist_ok=True)
    out_path = os.path.join(P.frames3d, f"frame3d_{i:03d}.png")
    try:
        import pyvista as pv
        return _frame3d_pyvista(run, i, out_path, levels, azim, pv)
    except ImportError:
        return _frame3d_mpl(run, i, os.path.join(P.frames3d, f"frame3d_mplplaceholder_{i:03d}.png"), levels, azim)


def _frame3d_pyvista(run, i, out_path, levels, azim, pv):
    pv.OFF_SCREEN = True
    F = run.fields(i); x, y, z = run.grid(); t = float(run.times[i])
    n = np.array(F["T"].shape); dx = np.array([x[1] - x[0], y[1] - y[0], z[1] - z[0]])
    grid = pv.ImageData(dimensions=n + 1, spacing=dx, origin=(x[0] - dx[0] / 2, y[0] - dx[1] / 2, z[0] - dx[2] / 2))
    grid.cell_data["T"] = F["T"].ravel(order="F"); grid.cell_data["rho"] = F["rho"].ravel(order="F")
    grid = grid.cell_data_to_point_data()
    xc, yc, zc = 0.5 * (x[0] + x[-1]), 0.5 * (y[0] + y[-1]), 0.5 * (z[0] + z[-1])
    cut = pv.Box(bounds=(xc, x[-1] + 1, y[0] - 1, yc, zc, z[-1] + 1))      # octant x>xc, y<yc, z>zc removed
    pl = pv.Plotter(off_screen=True, window_size=(1400, 1100))
    pl.set_background("white")
    for field, lev, color, opacity in (("rho", levels["rho"], C.LANE_COLORS[0], 0.35),
                                       ("T", levels["Tfront"], "#E69F00", 0.45), ("T", levels["Tcore"], "#D55E00", 0.95)):
        surf = grid.contour([lev], scalars=field)
        if surf.n_points == 0: continue
        surf = surf.clip_box(cut, invert=True)
        pl.add_mesh(surf, color=color, opacity=opacity, smooth_shading=True)
    pl.add_mesh(grid.outline(), color="black", line_width=1)
    pl.camera_position = "iso"; pl.camera.azimuth = azim; pl.camera.elevation = 12
    img = pl.screenshot(return_img=True); pl.close()
    # not a field heat-map: an already-rendered RGB screenshot, left at matplotlib's default interpolation
    # (FIELD_INTERPOLATION would only blur the rendered iso-surfaces and edges; there is no field value per pixel to smooth)
    fig = plt.figure(figsize=(7.0, 6.2)); ax = fig.add_axes([0.02, 0.06, 0.78, 0.80]); ax.imshow(img); ax.axis("off")
    ax.legend(handles=[Patch(color=C.LANE_COLORS[0], alpha=0.5, label=rf"$\rho={levels['rho']:.3g}$"),
                       Patch(color="#E69F00", alpha=0.5, label=rf"$T={levels['Tfront']:.3g}$"),
                       Patch(color="#D55E00", label=rf"$T={levels['Tcore']:.3g}$")],
              loc="upper left", bbox_to_anchor=(1.0, 0.95), borderaxespad=0.0)
    C.header(fig, run.params, t=t, sup=True, fontsize=7.5); C.footer(fig, y=0.01)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.05); plt.close(fig)


def _frame3d_mpl(run, i, out_path, levels, azim):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from skimage import measure
    F = run.fields(i); x, y, z = run.grid(); t = float(run.times[i]); n = F["T"].shape[0]
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    xc, yc, zc = 0.5 * (x[0] + x[-1]), 0.5 * (y[0] + y[-1]), 0.5 * (z[0] + z[-1])
    cut = (X < xc) & (Y < yc) & (Z > zc)
    fig = plt.figure(figsize=(6.4, 5.6)); ax = fig.add_subplot(111, projection="3d")
    for field, lev, color, alpha, bg in (("rho", levels["rho"], C.LANE_COLORS[0], 0.22, 0.0),
                                         ("T", levels["Tfront"], "#E69F00", 0.45, 0.0), ("T", levels["Tcore"], "#D55E00", 0.9, 0.0)):
        f = np.where(cut, bg, F[field])
        try:
            verts, faces, _, _ = measure.marching_cubes(f, level=lev, spacing=(x[1] - x[0], y[1] - y[0], z[1] - z[0]))
        except (ValueError, RuntimeError):
            continue
        mesh = Poly3DCollection(verts[faces] + np.array([x[0], y[0], z[0]]), alpha=alpha, linewidth=0)
        mesh.set_facecolor(color); mesh.set_edgecolor("none"); ax.add_collection3d(mesh)
    ax.set_xlim(x[0], x[-1]); ax.set_ylim(y[0], y[-1]); ax.set_zlim(z[0], z[-1])
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$y$"); ax.set_zlabel(r"$z$"); ax.view_init(elev=24, azim=azim); ax.set_box_aspect((1, 1, 1))
    ax.legend(handles=[Patch(color=C.LANE_COLORS[0], alpha=0.5, label=rf"$\rho={levels['rho']:.3g}$"),
                       Patch(color="#E69F00", alpha=0.5, label=rf"$T={levels['Tfront']:.3g}$"),
                       Patch(color="#D55E00", label=rf"$T={levels['Tcore']:.3g}$")],
              loc="upper left", bbox_to_anchor=(1.0, 0.95), borderaxespad=0.0)
    C.header(fig, run.params, t=t, sup=True, fontsize=7.5); C.footer(fig, y=0.01)
    fig.savefig(out_path, dpi=130, bbox_inches="tight", pad_inches=0.05); plt.close(fig)


def assemble(frames_dir, pattern, out_mp4, fps=6):
    """frames -> H.264 MP4 (even dimensions enforced); frames stay on disk for Blender"""
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(frames_dir, pattern),
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4]
    try:
        subprocess.run(cmd, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"[frames] ffmpeg failed or missing ({e}); frames are in {frames_dir}")
