"""3D animation of ONE structure surface in ONE large panel, coloured by ONE field, then an mp4.

    python -m animplots.anim3d_surface <run_dir> --out <dir> --surface T|p|rho|Q|omega
                                        --level <value>|halfmax|auto [--color vr] [--tag <name>] [--fps 3] [--every 1]

Pilot conventions (Sanaa 2026-09-30, A): one surface per animation, one large panel; the 3-panel / sphericity (r - r_bar)
layout of v1.0 is dropped.  The title on the plot states the surface, its level value at that frame and the colouring
field; a frame whose surface is empty says so in the title.
Levels
    <value>   fixed over the run (e.g. the shock front p = 2 p0: --surface p --level 2p0, or a number)
    halfmax   moving level recomputed every frame: heat front T_1/2(t) = T0 + (max_x T(x,t) - T0)/2 (--surface T);
              vortex surface |omega| = max_x |omega|(x,t)/2 (--surface omega; all-folder conventions 2026-09-30)
    2p0       p = 2 p0, p0 = R rho0 T0 of run.json unless --p0 / --p0-def give the ambient value and its definition
    auto      Q: 0.1 max Q at the first output; omega: 0.25 max |omega| at the first output (fixed)
Colouring: v_r = v . (x - x_c)/|x - x_c| (default), or T, rho, p, M; symmetric (v_r) or registry limits fixed over the run,
computed in a first pass over the surface values of every frame.
Output: <out>/frames3d_surface_<tag>/frame3ds_<iiii>.png, <out>/animation3d_surface_<tag>.mp4,
<out>/json/limits_animation3d_surface_<tag>.json.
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
from .anim3d import to_grid, autocrop, CAM_DIR

SURF_OWN = {
    "Q": [r"$Q=\frac{1}{2}(\|\boldsymbol{\Omega}\|^2-\|\mathbf{S}\|^2)$",
          r"$\mathbf{S}=\frac{1}{2}(\nabla\mathbf{v}+\nabla\mathbf{v}^{\top}),\ \boldsymbol{\Omega}=\frac{1}{2}(\nabla\mathbf{v}-\nabla\mathbf{v}^{\top})$",
          r"$\partial_xf|_j\approx(-f_{j+2}+8f_{j+1}-8f_{j-1}+f_{j-2})/(12\Delta x)$"],
    "omega": [r"$\boldsymbol{\omega}=\nabla\times\mathbf{v}$",
              r"$\partial_xf|_j\approx(-f_{j+2}+8f_{j+1}-8f_{j-1}+f_{j-2})/(12\Delta x)$"],
    "rho": [], "T": [], "p": [],
}
SURF_SYM = {"Q": "Q", "omega": r"|\boldsymbol{\omega}|", "rho": r"\rho", "T": "T", "p": "p"}
BODY = 7.6          # inch: height of the render panel
WIDTH = 9.6         # inch


def structure_field(F, run, name):
    if name == "Q":
        return fields.q_criterion(F)
    if name == "omega":
        return fields.vorticity_mag(F)
    return {"rho": F["rho"], "T": F["T"], "p": F["p"]}[name]


def colour_field(F, run, name):
    if name == "vr":
        r, XYZ, c = fields.radius(F)
        return fields.radial_velocity(F, XYZ, c, r)
    if name == "M":
        return fields.mach(F, run)
    return F[name]


def render_one(grid, surf, field, cmap, norm, window=(1150, 1060)):
    import pyvista as pv
    pv.OFF_SCREEN = True
    b = grid.bounds
    centre = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
    L = max(b[1] - b[0], b[3] - b[2], b[5] - b[4])
    pl = pv.Plotter(off_screen=True, window_size=window)
    pl.set_background("white")
    if surf is not None and surf.n_points:
        pl.add_mesh(surf, scalars=field, cmap=cmap.name, clim=(norm.vmin, norm.vmax), log_scale=isinstance(norm, LogNorm),
                    smooth_shading=True, show_scalar_bar=False)
    pl.add_mesh(grid.outline(), color="#737373", line_width=1.4)
    pl.camera_position = [tuple(centre + CAM_DIR * L), tuple(centre), (0, 0, 1)]
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def compose(run, t, img, field, lim, title, footer):
    nf = len(footer) if footer else 4
    Hh, Hf = ps.head_h(), ps.foot_h(nf)
    H = BODY + Hh + Hf
    fig = plt.figure(figsize=(WIDTH, H))
    y0 = Hf / H; hh = BODY / H
    cmap, norm = ps.norm_for(field, *lim)
    ax = fig.add_axes([0.02, y0 + 0.01 * hh, 0.82, 0.90 * hh])
    if img is not None:
        ax.imshow(autocrop(img), interpolation=ps.INTERP)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=11, pad=8)
    cax = fig.add_axes([0.87, y0 + 0.2 * hh, 0.018, 0.55 * hh])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label(ps.FIELD_LABEL[field], fontsize=12)
    ps.add_header(fig, run, t=t)
    if footer:
        ps.add_footer(fig, footer)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--surface", choices=["Q", "omega", "rho", "T", "p"], required=True)
    ap.add_argument("--level", default="auto", help="<value> | 2p0 | halfmax | auto")
    ap.add_argument("--color", default="vr", choices=["vr", "T", "rho", "p", "M"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--p0", type=float, default=None, help="--level 2p0: p0 (default R rho0 T0 from run.json)")
    ap.add_argument("--p0-def", default=None, help="--level 2p0: footer definition of p_0 (LaTeX item)")
    ap.add_argument("--fps", type=float, default=ps.FPS)
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    run = loaders.load_run(a.run_dir)
    outputs = loaders.list_outputs(run)[::a.every]
    tag = "surface_%s" % (a.tag or a.surface)
    frames = os.path.join(a.out, "frames3d_" + tag)
    os.makedirs(frames, exist_ok=True)
    S = SURF_SYM[a.surface]
    own = list(SURF_OWN[a.surface])
    drop = set()
    if a.color == "vr":
        own += [r"$v_r=\mathbf{v}\cdot(\mathbf{x}-\mathbf{x}_c)/|\mathbf{x}-\mathbf{x}_c|$"]
        drop |= {"v_r"}
    if a.color == "M":
        own += [r"$M=|\mathbf{v}|/c$"]; drop |= {"M"}
    # ---- level of every frame
    moving = a.level == "halfmax"
    if moving and a.surface not in ("T", "omega"):
        raise SystemExit("--level halfmax is defined for --surface T and omega only")
    T0 = float(run["T0"])
    if moving and a.surface == "T":
        eq = r"T=T_0+\frac{1}{2}(T_{\max}(t)-T_0)"
        own += [r"$T_{\max}(t)=\max_{\mathbf{x}}T(\mathbf{x},t)$"]
        drop |= {"T_max"}
        levels = None                                     # per frame, below
    elif moving:                                          # all-folder conventions 2026-09-30: |omega| = max|omega|(t)/2
        eq = r"|\boldsymbol{\omega}|=\frac{1}{2}\omega_{\max}(t)"
        own += [r"$\omega_{\max}(t)=\max_{\mathbf{x}}|\boldsymbol{\omega}|(\mathbf{x},t)$"]
        drop |= {"\\omega", "\\omega_max"}
        levels = None
    elif a.level == "auto":
        if a.surface not in ("Q", "omega"):
            raise SystemExit("--level auto is defined for Q / omega only")
        F1 = loaders.load_output(outputs[0][1], run)
        lv = float((0.1 if a.surface == "Q" else 0.25) * structure_field(F1, run, a.surface).max())
        if a.surface == "Q":
            eq = r"Q=Q_0"
            own += [r"$Q_0=0.1\max_{\mathbf{x}}Q(\mathbf{x},t_1)$", r"$t_1=%s$" % ps._fmt(outputs[0][0])]
        else:
            eq = r"|\boldsymbol{\omega}|=\omega_0"
            own += [r"$\omega_0=0.25\max_{\mathbf{x}}|\boldsymbol{\omega}|(\mathbf{x},t_1)$", r"$t_1=%s$" % ps._fmt(outputs[0][0])]
        drop |= {"Q", "\\Omega", "S", "Q_0", "t_1", "\\omega", "\\omega_0"}
        levels = [lv] * len(outputs)
    elif a.level == "2p0":
        if a.surface != "p":
            raise SystemExit("--level 2p0 is defined for --surface p only")
        p0 = float(run["p0"]) if a.p0 is None else a.p0   # R rho0 T0 of the ambient gas (loaders.load_run), or --p0
        eq = r"p=2p_0"
        own += [a.p0_def if a.p0_def else r"$p_0=R\,\rho(\mathbf{x},0)\,T_0=%s$" % ps._fmt(p0)]
        drop |= {"p_0"}
        levels = [2.0 * p0] * len(outputs)
    else:
        lv = float(a.level)
        eq = S                                            # title: "surface S=<value>" (value appended once)
        levels = [lv] * len(outputs)
    # ---- first pass: levels (moving), surface colour limits
    vals_lo, vals_hi, lev_rec = np.inf, -np.inf, []
    for i, (t, path) in enumerate(outputs):
        F = loaders.load_output(path, run)
        sf = structure_field(F, run, a.surface)
        if moving:
            lv = T0 + 0.5 * (float(sf.max()) - T0) if a.surface == "T" else 0.5 * float(sf.max())
        else:
            lv = levels[i]
        lev_rec.append(lv)
        g = to_grid(F, {"_surf": sf, a.color: colour_field(F, run, a.color)})
        s = g.contour(isosurfaces=[lv], scalars="_surf")
        if s.n_points:
            v = np.asarray(s.point_data[a.color])
            vals_lo, vals_hi = min(vals_lo, float(v.min())), max(vals_hi, float(v.max()))
    if not np.isfinite(vals_lo):
        raise SystemExit("surface empty at every output")
    if ps.FIELD_CMAP[a.color][1] == "sym":
        m = max(abs(vals_lo), abs(vals_hi)); lim = [-m, m]
    else:
        lim = [vals_lo, vals_hi]
    colour_txt = ps.FIELD_LABEL[a.color]

    def title_of(lv, empty):
        s = "surface $%s=%s$, coloured by %s" % (eq, ps._fmt(lv), colour_txt)
        return s + ("  (surface empty at this level)" if empty else "")

    fig = compose(run, outputs[0][0], None, a.color, lim, title_of(lev_rec[0], False), None)
    footer, rec = ps.definitions(fig, run, own, drop)
    plt.close(fig)
    npts, empty = [], []
    for i, (t, path) in enumerate(outputs):
        F = loaders.load_output(path, run)
        grid = to_grid(F, {"_surf": structure_field(F, run, a.surface), a.color: colour_field(F, run, a.color)})
        surf = grid.contour(isosurfaces=[lev_rec[i]], scalars="_surf")
        npts.append(int(surf.n_points))
        if surf.n_points == 0:
            empty.append(i)
            print("output %d (t=%.4f): empty surface at level %.4g" % (i, t, lev_rec[i]), flush=True)
        img = render_one(grid, surf, a.color, *ps.norm_for(a.color, *lim))
        fig = compose(run, t, img, a.color, lim, title_of(lev_rec[i], surf.n_points == 0), footer)
        ps.save(fig, os.path.join(frames, "frame3ds_%04d.png" % i))
        print("frame %d/%d  t=%.4f  level %.6g  surface points %d" % (i + 1, len(outputs), t, lev_rec[i], surf.n_points), flush=True)
    json.dump(dict(limits={a.color: lim}, surface=a.surface, level_mode=a.level, levels=lev_rec, color=a.color,
                   times=[t for t, _ in outputs], files=[os.path.relpath(p, run["dir"]) for _, p in outputs],
                   surface_points=npts, empty_outputs=empty, fps=a.fps, **rec),
              open(os.path.join(ps.json_dir(a.out), "limits_animation3d_%s.json" % tag), "w"), indent=1)
    mp4 = ps.assemble_mp4(frames, "frame3ds_%04d.png", os.path.join(a.out, "animation3d_%s.mp4" % tag), fps=a.fps)
    print("frames in", frames, "| mp4:", mp4, "| empty outputs:", empty)


if __name__ == "__main__":
    main()
