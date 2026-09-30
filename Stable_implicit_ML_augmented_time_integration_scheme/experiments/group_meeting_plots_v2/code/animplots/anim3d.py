"""3D animation: one PNG per output with three octant cut-aways side by side (T on a log scale, M, rho), then an mp4.

    python -m animplots.anim3d <run_dir> --out <dir> [--geometry cutaway|slices] [--fields T M rho] [--fps 2] [--every 1]

Each panel is one field with its own colormap and colourbar (limits fixed over the whole run, computed in a first pass
and written to json/limits_animation3d.json).  The render is made off-screen with PyVista/VTK and composed in
matplotlib (imshow, interpolation "gaussian"), so the colourbar labels are formulas.  Camera: fixed for every field and
frame (azimuth ~45 deg, elevation ~30 deg, perspective, aimed at the box centre); the octant nearest the camera
{x > x_c, y > y_c, z > z_c} is removed so the three cut faces through the centre are visible.
"""
import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm

from . import plotstyle as ps
from . import loaders, fields

CAM_DIR = np.array([1.85, 1.65, 1.45])       # camera offset from the box centre, in units of the box size
OWN = [r"$M=|\mathbf{v}|/c$"]
DROP = {"M"}


def _pv():
    import pyvista as pv
    pv.OFF_SCREEN = True
    return pv


def to_grid(F, arrays):
    pv = _pv()
    N = F["rho"].shape
    g = pv.ImageData(dimensions=N, spacing=(F["dx"],) * 3, origin=(F["x"][0], F["y"][0], F["z"][0]))
    for k, v in arrays.items():
        g.point_data[k] = np.ascontiguousarray(v).ravel(order="F")
    return g


def autocrop(img, pad=6):
    m = (img[..., :3] < 250).any(axis=2)
    rows = np.where(m.any(axis=1))[0]; cols = np.where(m.any(axis=0))[0]
    if len(rows) == 0:
        return img
    return img[max(rows[0] - pad, 0):min(rows[-1] + pad, img.shape[0]), max(cols[0] - pad, 0):min(cols[-1] + pad, img.shape[1])]


def render(grid, mesh, field, cmap, norm, window=(760, 700)):
    pv = _pv()
    b = grid.bounds
    centre = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
    L = max(b[1] - b[0], b[3] - b[2], b[5] - b[4])
    pl = pv.Plotter(off_screen=True, window_size=window)
    pl.set_background("white")
    pl.add_mesh(mesh, scalars=field, cmap=cmap.name, clim=(norm.vmin, norm.vmax), log_scale=isinstance(norm, LogNorm),
                smooth_shading=True, show_scalar_bar=False)
    pl.add_mesh(grid.outline(), color="#737373", line_width=1.2)
    pl.camera_position = [tuple(centre + CAM_DIR * L), tuple(centre), (0, 0, 1)]
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def geometry_mesh(grid, geometry):
    b = grid.bounds
    xc, yc, zc = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2
    if geometry == "cutaway":
        return grid.clip_box(bounds=(xc, b[1], yc, b[3], zc, b[5]), invert=True)
    return grid.slice_orthogonal(x=xc, y=yc, z=zc)


def field_arrays(F, run, names):
    out = {}
    for n in names:
        if n in ("T", "rho", "p"):
            out[n] = F[n]
        elif n == "M":
            out[n] = fields.mach(F, run)
        else:
            raise ValueError(n)
    return out


def run_limits(run, outputs, names):
    lim = {n: [np.inf, -np.inf] for n in names}
    for t, path in outputs:
        F = loaders.load_output(path, run)
        for n, a in field_arrays(F, run, names).items():
            lim[n][0] = min(lim[n][0], float(a.min())); lim[n][1] = max(lim[n][1], float(a.max()))
    for n in names:
        if ps.FIELD_CMAP[n][1] == "log":
            lim[n][0] = max(lim[n][0], 1e-12)
        if n == "M":
            lim[n][0] = 0.0
    return lim


BODY = 5.0      # inch: height of the render row


def compose(run, t, imgs, names, lim, footer):
    """one figure: n renders with their colourbars; the header on top, the footer below (inch-based placement)."""
    n = len(names)
    nf = len(footer) if footer else 4
    W = 5.0 * n
    Hh, Hf = ps.head_h(), ps.foot_h(nf)
    H = BODY + Hh + Hf
    fig = plt.figure(figsize=(W, H))
    y0 = Hf / H; hh = BODY / H
    for k, name in enumerate(names):
        cmap, norm = ps.norm_for(name, *lim[name])
        w = 1.0 / n
        ax = fig.add_axes([k * w + 0.005, y0 + 0.02 * hh, w * 0.80, 0.96 * hh])
        if imgs is not None:
            ax.imshow(autocrop(imgs[k]), interpolation=ps.INTERP)
        ax.axis("off")
        cax = fig.add_axes([k * w + w * 0.83, y0 + 0.2 * hh, 0.012, 0.6 * hh])
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax); cb.set_label(ps.FIELD_LABEL[name])
    ps.add_header(fig, run, t=t)
    if footer:
        ps.add_footer(fig, footer)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--geometry", choices=["cutaway", "slices"], default="cutaway")
    ap.add_argument("--fields", nargs="+", default=["T", "M", "rho"])
    ap.add_argument("--fps", type=float, default=ps.FPS)
    ap.add_argument("--every", type=int, default=1, help="use every k-th output")
    a = ap.parse_args()
    run = loaders.load_run(a.run_dir)
    outputs = loaders.list_outputs(run)[::a.every]
    frames = os.path.join(a.out, "frames3d")
    os.makedirs(frames, exist_ok=True)
    lim = run_limits(run, outputs, a.fields)
    fig = compose(run, outputs[0][0], None, a.fields, lim, None)
    footer, rec = ps.definitions(fig, run, OWN, DROP)
    plt.close(fig)
    json.dump(dict(limits=lim, geometry=a.geometry, fields=a.fields, camera_offset_over_L=CAM_DIR.tolist(),
                   times=[t for t, _ in outputs], files=[os.path.relpath(p, run["dir"]) for _, p in outputs], **rec),
              open(os.path.join(ps.json_dir(a.out), "limits_animation3d.json"), "w"), indent=1)
    for i, (t, path) in enumerate(outputs):
        F = loaders.load_output(path, run)
        grid = to_grid(F, field_arrays(F, run, a.fields))
        mesh = geometry_mesh(grid, a.geometry)
        imgs = [render(grid, mesh, name, *ps.norm_for(name, *lim[name])) for name in a.fields]
        fig = compose(run, t, imgs, a.fields, lim, footer)
        ps.save(fig, os.path.join(frames, "frame3d_%04d.png" % i))
        print("frame %d/%d  t=%.4f" % (i + 1, len(outputs), t), flush=True)
    mp4 = ps.assemble_mp4(frames, "frame3d_%04d.png", os.path.join(a.out, "animation3d.mp4"), fps=a.fps)
    print("frames in", frames, "| mp4:", mp4)


if __name__ == "__main__":
    main()
