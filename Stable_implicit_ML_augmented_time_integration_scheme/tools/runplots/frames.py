"""Animation frames, one per saved output, and their assembly.

    plots/animation/frames2d/frame2d_<iii>.png   T slice(s) | rho slice(s) | histories with a moving marker (layout approved
                                                 2026-09-24): one slice per plane of run.json slice_planes_z (P2: z = 0.5;
                                                 P1: the three hot-spot centre planes, user order 2026-09-25, A); traces
                                                 lambda_diff/lambda_ac, max|v|/c and, for blast runs, M_s (order C)
    plots/animation/json/frame2d_<iii>.json      colour limits, imshow interpolation, slice planes, M_s note, symbol record
    plots/animation/frames3d/frame3d_<iii>.png   cutaway iso-surfaces: rho at the shock, T at the thermal front, T at the core
    plots/animation/json/frame3d_<iii>.json      iso-levels, azimuth, symbol record (definitions block, order B)
    plots/animation/video/animation2d.mp4, animation3d.mp4   (ffmpeg, C.VIDEO_FPS = 2 fps; frames are kept for Blender)
Folder names come from runplots/paths.py (layout v2).
The 3D frame uses PyVista (off-screen) when importable; otherwise a matplotlib placeholder (flagged in the file name).
P3 runs (run.json "geometry"): the 2D frame adds a geometry trace (shear_y theta, periodic_3d E_kin/E_kin0; planar_x M_s
when x_s exists) and the 3D frame draws the case's iso-surfaces (geo_surfaces: TGV |omega| and T = Tbar(1 +- dT/4), SLAB T front / core and
p = 2 p_bg, KH T = (T_h + T_c)/2, BLOBS hot T = (T_1 + T_b)/2 = 3 / cold clouds T = 0.6, both with the shock
rho = (rho_1 + rho_2)/2), levels fixed from run.json ic.
"""
import json, os, subprocess
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from . import conventions as C
from .loaders import HIST_LABELS
from .figures import _isolated, _planes


def _extent(x, y):
    dx, dy = x[1] - x[0], y[1] - y[0]
    return [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]

def _ticks(ax, x, y):
    e = _extent(x, y)
    ax.set_xticks([e[0], 0.5 * (e[0] + e[1]), e[1]]); ax.set_yticks([e[2], 0.5 * (e[2] + e[3]), e[3]])


def frame2d(run, i, P, limits, hist_keys=("ratio", "maxmach")):
    """P = paths.PlotPaths of the run; writes frames2d/frame2d_<iii>.png and json/frame2d_<iii>.json under P.anim.
    Blast runs (history has shock_mach) get a third trace, M_s; P1 runs have none (no blast): the trace is not drawn and
    the sidecar says so."""
    x, y, _ = run.grid(); t = float(run.times[i])
    H = run.history; color = C.lane_color(run.lane)
    has_ms = H is not None and "shock_mach" in H
    keys = list(hist_keys) + (["shock_mach"] if has_ms else [])
    if run.params.get("geometry"):                               # P3: one geometry trace (absent column: not drawn)
        keys += [k for k in GEO_FRAME_TRACES[C.check_geometry(run.params)] if H is not None and k in H]
    nk = len(keys)
    per = {name: _planes(run, i, name) for name in ("T", "rho")}
    planes = per["T"][1]; nz = len(planes)
    if nz == 1:
        fig = plt.figure(figsize=(9.6, 3.9 if nk == 2 else 4.8))
        gs = fig.add_gridspec(nk, 3, width_ratios=[1, 1, 1.15], hspace=0.5 if nk == 2 else 0.35, wspace=0.55 if nk == 2 else 0.8)
        fax = {"T": [fig.add_subplot(gs[:, 0])], "rho": [fig.add_subplot(gs[:, 1])]}
        axh = [fig.add_subplot(gs[j, 2]) for j in range(nk)]
    else:
        fig = plt.figure(figsize=(3.0 * nz + 4.4, 6.4))
        outer = fig.add_gridspec(1, 2, width_ratios=[3.0 * nz, 3.4], wspace=0.28)
        left = outer[0].subgridspec(2, nz, hspace=0.32, wspace=0.2)
        right = outer[1].subgridspec(nk, 1, hspace=0.35)
        fax = {name: [fig.add_subplot(left[r_, c]) for c in range(nz)] for r_, name in enumerate(("T", "rho"))}
        axh = [fig.add_subplot(right[j, 0]) for j in range(nk)]
    used = {}; interp = {}                                       # interp kept out of `limits` (check_plots compares limits as tuples)
    for name in ("T", "rho"):
        arrs = per[name][0]; ii = []
        for c, (ax, A) in enumerate(zip(fax[name], arrs)):
            im = ax.imshow(A.T, origin="lower", extent=_extent(x, y),
                           cmap=C.FIELDS[name]["cmap"], norm=C.norm_for(name, *limits[name]), interpolation=C.FIELD_INTERPOLATION)
            ii.append(im.get_interpolation())                    # read back from the drawn image (L008)
            _ticks(ax, x, y)
            if nz > 1:
                ax.set_title(C.plane_label(planes[c]["z"]), fontsize=8)
                if name == "T": ax.set_xticklabels([])
                else: ax.set_xlabel(r"$x$")
                if c == 0: ax.set_ylabel(r"$y$")
                else: ax.set_yticklabels([])
            else:
                ax.set_xlabel(r"$x$")
        cb = fig.colorbar(im, ax=fax[name] if nz > 1 else fax[name][0], fraction=0.046 if nz == 1 else 0.02, pad=0.03 if nz == 1 else 0.015)
        cb.set_label(C.FIELDS[name]["label"])
        used[name] = dict(vmin=float(im.norm.vmin), vmax=float(im.norm.vmax))
        interp[name] = ii[0] if nz == 1 else ii
    if nz == 1:
        fax["T"][0].set_ylabel(r"$y$"); fax["rho"][0].set_yticklabels([])
    for ax, key in zip(axh, keys):
        if H is not None and key in H:
            tt, v = np.asarray(H["t"], dtype=float), np.asarray(H[key], dtype=float)
            m = tt <= t + 1e-9                                   # NaN entries (undefined values) stay gaps
            ax.plot(tt, v, color="0.85"); ax.plot(tt[m], v[m], color=color)
            iso = _isolated(v)                                   # a finite point between gaps is invisible as a line
            if iso.any():
                ax.plot(tt[iso], v[iso], ls="none", marker="o", ms=2.0, color="0.85")
                ax.plot(tt[iso & m], v[iso & m], ls="none", marker="o", ms=2.0, color=color)
            yv = np.interp(t, tt, v)                             # NaN if a neighbouring entry is NaN: no marker
            if np.isfinite(yv): ax.plot([t], [yv], "o", color=color, mfc="white")
            if key in ("ratio", "lam_diff", "lam_ac", "dt") and np.any(v > 0): ax.set_yscale("log")   # all-zero stays linear
            ax.set_xlim(0, tt[-1])
        ax.axvline(t, color="0.6", lw=0.6, ls=":"); ax.set_ylabel(HIST_LABELS.get(key, key))
    for ax in axh[:-1]: ax.set_xticklabels([])
    axh[-1].set_xlabel(r"$t$")
    C.header(fig, run.params, t=t, sup=True, fontsize=8.5)
    rec = C.finalize(fig, [run], fontsize=7.0)
    os.makedirs(P.frames2d, exist_ok=True); os.makedirs(P.anim_json, exist_ok=True)
    fig.savefig(os.path.join(P.frames2d, f"frame2d_{i:03d}.png"), dpi=150, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
    if has_ms:
        ms = dict(drawn=True, source=run.shock_mach_info["source"], c0=run.shock_mach_info["c0"],
                  method=run.shock_mach_info["method"])
    elif run.params.get("geometry"):
        ms = dict(drawn=False, reason=f"geometry {run.params['geometry']}: no planar shock front column x_s in "
                                      "diagnostics.csv (M_s = (dx_s/dt)/c_0 is defined for planar_x runs with x_s only); "
                                      "the M_s trace is absent, not drawn")
    else:
        ms = dict(drawn=False, reason="no blast in this run: diagnostics.csv has no pressure-jump radius column "
                                      "(loaders.HIST_COLUMNS['r_pjump']), so R_s and M_s = (dR_s/dt)/c_0 are undefined; "
                                      "the M_s trace is absent, not drawn")
    with open(os.path.join(P.anim_json, f"frame2d_{i:03d}.json"), "w") as fh:                 # colour limits actually used by this frame
        json.dump(C._jsonable(dict(t=t, limits=used, interpolation=interp, planes=planes, traces=keys, shock_mach=ms, **rec)), fh)


GEO_FRAME_TRACES = {"planar_x": [], "shear_y": ["theta"], "periodic_3d": ["ekin_ratio"]}   # + M_s via has_ms


# ---- 3D ---------------------------------------------------------------------------------------------------------
def _levels(run, indices):
    """iso-levels fixed over the run: shock = 1.8 rho_0 (or 0.6 max rho if lower), front = 0.05 T_s, core = 0.3 T_s"""
    Ts = max(np.nanmax(run.fields(indices[0])["T"]), 1e-300)
    rho0 = float(np.median(run.fields(indices[0])["rho"]))
    rmax = max(np.nanmax(run.fields(i)["rho"]) for i in indices)
    return dict(rho=min(1.8 * rho0, 0.6 * rmax), Tfront=0.05 * Ts, Tcore=0.3 * Ts)


def frame3d(run, i, P, levels, azim):
    """writes frames3d/frame3d_<iii>.png (pyvista) or frames3d/frame3d_mplplaceholder_<iii>.png under P.anim, and
    json/frame3d_<iii>.json (iso-levels, azimuth, symbol record of the definitions block)"""
    os.makedirs(P.frames3d, exist_ok=True); os.makedirs(P.anim_json, exist_ok=True)
    out_path = os.path.join(P.frames3d, f"frame3d_{i:03d}.png")
    if run.params.get("geometry"):                               # P3: case iso-surfaces (levels = the geo_surfaces list)
        return _frame3d_geo(run, i, P, levels, azim, out_path)
    try:
        import pyvista as pv
        rec = _frame3d_pyvista(run, i, out_path, levels, azim, pv); kind = "pyvista"
    except ImportError:
        rec = _frame3d_mpl(run, i, os.path.join(P.frames3d, f"frame3d_mplplaceholder_{i:03d}.png"), levels, azim); kind = "mplplaceholder"
    with open(os.path.join(P.anim_json, f"frame3d_{i:03d}.json"), "w") as fh:
        json.dump(C._jsonable(dict(t=float(run.times[i]), levels=levels, azim=float(azim), renderer=kind, **rec)), fh)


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
    C.header(fig, run.params, t=t, sup=True, fontsize=7.5); rec = C.finalize(fig, [run], fontsize=7.0)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
    return rec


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
    C.header(fig, run.params, t=t, sup=True, fontsize=7.5); rec = C.finalize(fig, [run], fontsize=7.0)
    fig.savefig(out_path, dpi=130, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
    return rec


def assemble(frames_dir, pattern, out_mp4, fps=C.VIDEO_FPS):
    """frames -> H.264 MP4 (even dimensions enforced); frames stay on disk for Blender"""
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(frames_dir, pattern),
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4]
    try:
        subprocess.run(cmd, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"[frames] ffmpeg failed or missing ({e}); frames are in {frames_dir}")


# ---- 3D, P3 geometries ------------------------------------------------------------------------------------------
_COL = dict(shock=C.LANE_COLORS[0], front="#E69F00", core="#D55E00", cold="#56B4E9", vort="#009E73")


def geo_surfaces(run, indices):
    """iso-surfaces of a P3 run, levels fixed over the run from run.json ic (vorticity: from the first output):
    list of dict(field, level, color, opacity, label).  field in T, rho, p, vort (= |curl v|)"""
    ic = run.params["ic"]; k = ic["kind"]; out = []
    def add(field, level, col, op, sym):
        out.append(dict(field=field, level=float(level), color=_COL[col], opacity=op, label=rf"${sym}={float(level):.3g}$"))
    if k == "tgv":
        wmax = float(np.nanmax(run.vorticity_magnitude(indices[0])))
        add("vort", 0.5 * wmax, "vort", 0.35, r"|\boldsymbol{\omega}|")
        add("T", float(ic["Tbar"]) * (1 + 0.25 * float(ic["dT"])), "core", 0.9, "T")     # half the initial amplitude:
        add("T", float(ic["Tbar"]) * (1 - 0.25 * float(ic["dT"])), "cold", 0.6, "T")     # stays visible while T diffuses
    elif k == "slab":
        add("p", 2.0 * C.slab_p_bg(run.params), "shock", 0.35, "p")
        add("T", 100.0 * float(ic["T0"]), "front", 0.45, "T")
        add("T", 0.3 * float(ic["Ts"]), "core", 0.95, "T")
    elif k == "kh":
        add("T", 0.5 * (float(ic["Th"]) + float(ic["Tc"])), "core", 0.8, "T")
    elif k == "shock_blobs":
        T1 = C.blobs_ambient_T(run.params)
        add("rho", 0.5 * (float(ic["rho1"]) + float(ic["rho2"])), "shock", 0.35, r"\rho")
        if C.blobs_cold(run.params): add("T", 0.6, "cold", 0.9, "T")          # cloud surface = the V_cold/M_cold threshold
        else: add("T", 0.5 * (T1 + float(ic["Tb"])), "core", 0.9, "T")
    else:
        raise ValueError(f"no iso-surfaces for ic kind {k!r}")
    return out


def _geo_volume(run, i, field):
    return run.vorticity_magnitude(i) if field == "vort" else run.fields(i)[field]


def _frame3d_geo(run, i, P, surfaces, azim, out_path):
    """P3 3D frame: pyvista when importable, else the flagged matplotlib placeholder; sidecar levels = {label: level}"""
    try:
        import pyvista as pv
        kind = "pyvista"
    except ImportError:
        pv = None; kind = "mplplaceholder"; out_path = os.path.join(P.frames3d, f"frame3d_mplplaceholder_{i:03d}.png")
    F = {s_["field"]: _geo_volume(run, i, s_["field"]) for s_ in surfaces}
    x, y, z = run.grid(); t = float(run.times[i])
    drawn = []
    if pv is not None:
        pv.OFF_SCREEN = True
        n = np.array(next(iter(F.values())).shape); dx = np.array([x[1] - x[0], y[1] - y[0], z[1] - z[0]])
        grid = pv.ImageData(dimensions=n + 1, spacing=dx, origin=(x[0] - dx[0] / 2, y[0] - dx[1] / 2, z[0] - dx[2] / 2))
        for f, a in F.items(): grid.cell_data[f] = np.asarray(a).ravel(order="F")
        grid = grid.cell_data_to_point_data()
        xc, yc, zc = 0.5 * (x[0] + x[-1]), 0.5 * (y[0] + y[-1]), 0.5 * (z[0] + z[-1])
        cut = pv.Box(bounds=(xc, x[-1] + 1, y[0] - 1, yc, zc, z[-1] + 1))      # octant x>xc, y<yc, z>zc removed
        pl = pv.Plotter(off_screen=True, window_size=(1400, 1100)); pl.set_background("white")
        for s_ in surfaces:
            surf = grid.contour([s_["level"]], scalars=s_["field"])
            if surf.n_points == 0: continue
            surf = surf.clip_box(cut, invert=True)
            if surf.n_points == 0: continue
            pl.add_mesh(surf, color=s_["color"], opacity=s_["opacity"], smooth_shading=True); drawn.append(s_["label"])
        pl.add_mesh(grid.outline(), color="black", line_width=1)
        pl.camera_position = "iso"; pl.camera.azimuth = azim; pl.camera.elevation = 12
        img = pl.screenshot(return_img=True); pl.close()
        # an already-rendered RGB screenshot, not a field heat-map (default interpolation, as the P1/P2 3D frames)
        fig = plt.figure(figsize=(7.0, 6.2)); ax = fig.add_axes([0.02, 0.06, 0.78, 0.80]); ax.imshow(img); ax.axis("off")
    else:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        from skimage import measure
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        xc, yc, zc = 0.5 * (x[0] + x[-1]), 0.5 * (y[0] + y[-1]), 0.5 * (z[0] + z[-1])
        cutm = (X > xc) & (Y < yc) & (Z > zc)
        fig = plt.figure(figsize=(6.4, 5.6)); ax = fig.add_subplot(111, projection="3d")
        for s_ in surfaces:
            f = np.array(F[s_["field"]], dtype=float); f[cutm] = np.nan
            f = np.where(np.isfinite(f), f, np.nanmin(f) if s_["level"] > np.nanmin(f) else np.nanmax(f))
            try:
                verts, faces, _, _ = measure.marching_cubes(f, level=s_["level"], spacing=(x[1] - x[0], y[1] - y[0], z[1] - z[0]))
            except (ValueError, RuntimeError):
                continue
            mesh = Poly3DCollection(verts[faces] + np.array([x[0], y[0], z[0]]), alpha=s_["opacity"], linewidth=0)
            mesh.set_facecolor(s_["color"]); mesh.set_edgecolor("none"); ax.add_collection3d(mesh); drawn.append(s_["label"])
        ax.set_xlim(x[0], x[-1]); ax.set_ylim(y[0], y[-1]); ax.set_zlim(z[0], z[-1])
        ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$y$"); ax.set_zlabel(r"$z$"); ax.view_init(elev=24, azim=azim); ax.set_box_aspect((1, 1, 1))
    ax.legend(handles=[Patch(color=s_["color"], alpha=max(s_["opacity"], 0.5), label=s_["label"]) for s_ in surfaces],
              loc="upper left", bbox_to_anchor=(1.0, 0.95), borderaxespad=0.0)
    C.header(fig, run.params, t=t, sup=True, fontsize=7.5); rec = C.finalize(fig, [run], fontsize=7.0)
    fig.savefig(out_path, dpi=150 if pv is not None else 130, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
    with open(os.path.join(P.anim_json, f"frame3d_{i:03d}.json"), "w") as fh:
        json.dump(C._jsonable(dict(t=t, levels={f"{s_['field']}:{s_['label']}": s_["level"] for s_ in surfaces},
                                   surfaces=surfaces, drawn=drawn, azim=float(azim), renderer=kind, **rec)), fh)
