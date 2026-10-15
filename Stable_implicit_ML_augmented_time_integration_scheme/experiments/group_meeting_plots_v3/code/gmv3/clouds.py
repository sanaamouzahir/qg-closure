"""Shock-cloud interaction (three cold dense clouds hit by a Mach-2 shock moving in +x), v3 videos (review sec. 1 and 4).

  shock_cloud_interaction_main.mp4       portrait. Three parallel XY slices, one through each cloud centre (z/L = 0.348,
                                         0.496, 0.652; synchronized), temperature (main) and numerical schlieren
                                         (supporting), zoomed on the cloud region; shock-direction arrow on the
                                         opening frames; orientation cube (slice planes + cloud positions + shock).
  shock_cloud_interaction_density3d.mp4  portrait. Nested constant-density surfaces rho = 2.5, 3.5, 4.5 (density
                                         structures, not material boundaries; no tracer exists), zoomed camera, the
                                         empty levels named in the legend; dense-gas mass history (rho > 2.5).
Stills: shock_cloud_interaction_diagnostics.png (cold-gas mass and coldest temperature from diagnostics.csv; dense-gas
mass for the three levels and cold-gas centroid displacement per cloud, new from the snapshots),
shock_cloud_interaction_technical.png, shock_cloud_interaction_orientation.png.
Zoom window: the union over all outputs of the cells with T < 0.6 (cold gas, the diagnostics.py threshold), plus a
margin, as one fixed square window (periodic in x: the window may straddle x = 1; tick labels show x mod 1).
Schlieren: S = exp(-15 |grad rho| / G) with G = max over ALL outputs of |grad rho| (run-fixed, so S is comparable in time;
v2 normalised per frame).  |grad rho| from animplots.fields.grad_rho_mag (unchanged).
"""
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch

from . import style as st, render3d as r3, cube, technical
from .data import Case, fields, plane_slice, rel_change

CASE = "Shock–cloud interaction"
T_COLD = 0.6                  # cold-gas threshold of diagnostics.py (shock_clouds: V_cold, M_cold)
LEVELS = [2.5, 3.5, 4.5]      # density levels of the 3D view (2.5 > post-shock ambient rho_2 = 2.29; initial cloud core 5)
CAM3D = np.array([0.55, -1.75, 0.95])   # side view: the shock (+x) travels left -> right, clouds separated in depth/height
BETA = 15.0                   # schlieren contrast (v2 value)
MARGIN = 0.06


def circ_window(occ):
    """smallest circular index window covering every True of occ (periodic): (start, width)"""
    N = len(occ)
    if not occ.any():
        return 0, N
    idx = np.where(occ)[0]
    gaps = np.diff(np.concatenate([idx, [idx[0] + N]]))
    k = int(np.argmax(gaps))
    start = int(idx[(k + 1) % len(idx)])
    width = N - int(gaps[k]) + 1
    return start, width


def window(C, occx, occy):
    N, dx = C.N, C.dx
    sx, wx = circ_window(occx)
    iy = np.where(occy)[0]
    sy, wy = (int(iy[0]), int(iy[-1] - iy[0] + 1)) if iy.size else (0, N)
    m = int(round(MARGIN / dx))
    side = min(N, max(wx, wy) + 2 * m)
    cx = sx + wx / 2.0
    cy = sy + wy / 2.0
    x0 = int(round(cx - side / 2.0)) % N
    y0 = int(min(max(round(cy - side / 2.0), 0), N - side))
    return x0, y0, side


def crop(a, x0, y0, side, N):
    """a: (rows = y, cols = x) slice -> zoom window, x periodic"""
    cols = (x0 + np.arange(side)) % N
    return a[y0:y0 + side][:, cols]


def compose_main(C, t, Tsl, Ssl, lim, planes, win, cube_args, shock_x):
    W, H = st.PORTRAIT
    fig = plt.figure(figsize=(W, H))
    st.header(fig, CASE, t)
    axc = fig.add_axes([5.35 / W, 1 - 1.72 / H, 1.75 / W, 1.72 / H], projection="3d")
    cube.draw(axc, *cube_args[0], **cube_args[1])
    x0, y0, side = win
    xa = C.x[x0] - C.dx / 2; ya = C.y[y0] - C.dx / 2
    ext = (xa, xa + side * C.dx, ya, ya + side * C.dx)
    PS = 2.65; XL = (0.80, 3.95); TOP0 = 2.42; GAP = 0.47
    nT = st.norm_of("T", *lim["T"]); nS = st.norm_of("S", 0.0, 1.0)
    fig.text((XL[0]) / W, 1 - 1.62 / H, "Temperature", fontsize=20, fontweight="bold", ha="left", va="top")
    fig.text((XL[1]) / W, 1 - 1.62 / H, "Numerical schlieren", fontsize=18.5, fontweight="bold", ha="left", va="top")
    fmt = mticker.FuncFormatter(lambda v, p: "%g" % round(v % 1.0, 3))
    for r, (k, label) in enumerate(planes):                     # rows top -> bottom = z high -> low
        top = TOP0 + r * (PS + GAP)
        fig.text(XL[0] / W, 1 - (top - 0.06) / H, label, fontsize=13.5, fontweight="bold", color=cube.PLANE_COLORS[k],
                 ha="left", va="bottom")
        for c, (img, cmap, norm) in enumerate(((Tsl[k], st.CMAP["T"], nT), (Ssl[k], st.CMAP["S"], nS))):
            ax = fig.add_axes([XL[c] / W, 1 - (top + PS) / H, PS / W, PS / H])
            st.field_panel(ax, crop(img, x0, y0, side, C.N), ext, cmap, norm, xlabel="x/L" if r == 2 else None,
                           ylabel="y/L" if c == 0 else None)
            ax.xaxis.set_major_formatter(fmt)
            if r < 2:
                ax.set_xticklabels([])
            if c == 1:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=11)
            for s in ax.spines.values():
                s.set_edgecolor(cube.PLANE_COLORS[k]); s.set_linewidth(2.0)
            if shock_x is not None:
                xs = xa + 0.03 * (ext[1] - ext[0])
                yb = ext[3] - 0.10 * (ext[3] - ext[2])
                ax.annotate("shock", xy=(xs + 0.30 * (ext[1] - ext[0]), yb), xytext=(xs, yb), fontsize=13,
                            fontweight="bold", color="k" if c else "w", va="center",
                            arrowprops=dict(arrowstyle="-|>", lw=2.4, color="k" if c else "w", mutation_scale=22))
    ycb = TOP0 + 2 * (PS + GAP) + PS + 0.62
    for c, (cmap, norm, lab) in enumerate(((st.CMAP["T"], nT, r"temperature $T$ (nondimensional)"),
                                           (st.CMAP["S"], nS, st.CBLABEL["S"]))):
        cax = fig.add_axes([XL[c] / W, 1 - (ycb + 0.2) / H, PS / W, 0.2 / H])
        cb = st.colorbar(fig, ScalarMappable(norm=norm, cmap=cmap), cax, lab, nticks=3)
        cb.ax.tick_params(labelsize=11); cb.ax.xaxis.label.set_size(11.5)
    return fig


def compose_3d(t, img, levels_txt, curve, shock):
    W, H = st.PORTRAIT
    fig = plt.figure(figsize=(W, H))
    st.header(fig, CASE, t)
    fig.text(0.04, 1 - 1.18 / H, "Density structures", fontsize=20, fontweight="bold", ha="left", va="top")
    fig.text(0.04, 1 - 1.62 / H, "surfaces of constant density (zoomed on the clouds)", fontsize=14, ha="left", va="top",
             color="0.2")
    ax = fig.add_axes([0.02, 1 - 8.25 / H, 0.96, 6.3 / H])
    if img is not None:
        ax.imshow(st.autocrop(img), interpolation=st.INTERP)
    ax.axis("off")
    handles = [Patch(facecolor=col, edgecolor="0.3", alpha=max(a, 0.5), label=txt) for txt, col, a in levels_txt]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 1 - 8.35 / H), ncol=1, fontsize=13,
               frameon=False, title=r"density $\rho$ (nondimensional)", title_fontsize=13, alignment="left")
    if shock:
        fig.text(0.96, 1 - 8.45 / H, "black arrow: incident shock, moving in +x", fontsize=12, ha="right", va="top")
    tt, yy, lab, ttl = curve
    axh = fig.add_axes([1.15 / W, 0.62 / H, 5.6 / W, 1.85 / H])
    st.curve(axh, tt, yy, t, lab, title=ttl)
    return fig


def render_density(C, rho_r, origin, bounds, focus, diag, levels, colors, opac, shock_x=None, ztop=None):
    pl = r3.plotter((1000, 1000))
    try:
        pl.enable_depth_peeling()
    except Exception:
        pass
    g = r3.grid({"rho": rho_r}, C.dx, origin)
    empty = []
    for L, col, a in zip(levels, colors, opac):
        s = g.contour(isosurfaces=[L], scalars="rho")
        if s.n_points:
            pl.add_mesh(s, color=col, opacity=a, smooth_shading=True, show_scalar_bar=False)
        else:
            empty.append(L)
    r3.outline(pl, bounds, color="#AAAAAA", width=1.2)
    if shock_x is not None:
        p = r3.pv()
        pl.add_mesh(p.Arrow(start=(shock_x - 0.2, focus[1], (ztop if ztop is not None else focus[2]) + 0.05),
                            direction=(1, 0, 0), scale=0.2, tip_length=0.3, tip_radius=0.12, shaft_radius=0.04),
                    color="black")
    d = CAM3D / np.linalg.norm(CAM3D)
    f = np.asarray(focus, dtype=float)
    pl.camera_position = [tuple(f + d * 1.9 * diag), tuple(f), (0, 0, 1)]
    return r3.shot(pl), empty


def main(run_dir, out_dir, every=1, only=None):
    C = Case(run_dir, out_dir)
    ic = C.run["raw"]["ic"]
    centres = [tuple(float(v) for v in c) for c in ic["centres"]]
    rb = float(ic["rb"])
    outs = list(range(0, len(C.outputs), every))
    if outs[-1] != len(C.outputs) - 1:
        outs.append(len(C.outputs) - 1)
    T = C.times[outs]
    order = sorted(range(len(centres)), key=lambda k: -centres[k][2])          # rows: z high -> low
    pl = [C.index_of(2, centres[k][2]) for k in range(len(centres))]           # (index, coord) per cloud
    # ---------------- pass 1
    Tsl, Gsl, act = [], [], []
    occx = np.zeros(C.N, bool); occy = np.zeros(C.N, bool); occz = np.zeros(C.N, bool)
    Gmax = 0.0
    dense = {L: [] for L in LEVELS}
    cent = {k: [] for k in range(len(centres))}
    dx3 = C.dx ** 3
    Y, Z = np.meshgrid(C.y, C.z, indexing="ij")
    owner = np.argmin(np.stack([(Y - c[1]) ** 2 + (Z - c[2]) ** 2 for c in centres]), axis=0)   # (ny, nz) -> cloud
    for n, i in enumerate(outs):
        F = C.F0 if i == 0 else C.load(i)
        g = fields.grad_rho_mag(F)
        Gmax = max(Gmax, float(g.max()))
        Tsl.append(np.stack([plane_slice(F["T"], "XY", j) for j, _ in pl]).astype(np.float32))
        Gsl.append(np.stack([plane_slice(g, "XY", j) for j, _ in pl]).astype(np.float32))
        cold = F["T"] < T_COLD
        m = cold
        occx |= m.any(axis=(1, 2)); occy |= m.any(axis=(0, 2)); occz |= m.any(axis=(0, 1))
        for L in LEVELS:
            sel = F["rho"] > L
            dense[L].append(float(F["rho"][sel].sum() * dx3))
        for k in range(len(centres)):
            sel = cold & (owner[None, :, :] == k)
            w = F["rho"] * sel
            ws = float(w.sum())
            if ws <= 0:
                cent[k].append([np.nan, np.nan, np.nan]); continue
            ang = 2 * np.pi * C.x[:, None, None]
            zc = (w * np.exp(1j * ang)).sum() / ws
            xm = (np.angle(zc) / (2 * np.pi)) % 1.0
            ym = float((w * C.y[None, :, None]).sum() / ws); zm = float((w * C.z[None, None, :]).sum() / ws)
            cent[k].append([float(xm), ym, zm])
        act.append(rel_change(Tsl[-1], Tsl[-2]) if n else 0.0)
        print("clouds pass1 %d/%d t=%.3f" % (n + 1, len(outs), T[n]), flush=True)
    Tsl = np.stack(Tsl); Gsl = np.stack(Gsl)
    Ssl = np.exp(-BETA * Gsl / Gmax).astype(np.float32)
    lim = {"T": [float(Tsl.min()), float(Tsl.max())]}
    win = window(C, occx, occy)
    durs = st.durations(act)
    disp = {}
    for k in range(len(centres)):
        a = np.array(cent[k], dtype=float)
        xs = a[:, 0].copy()
        okk = np.isfinite(xs)
        if okk.any():
            xs[okk] = np.unwrap(2 * np.pi * xs[okk]) / (2 * np.pi)
            xs[okk] += np.round(centres[k][0] - xs[okk][0])
        disp[k] = (xs - centres[k][0]).tolist()
    np.savez_compressed(os.path.join(C.datadir, "clouds_slices.npz"), T=Tsl, G=Gsl, S=Ssl, times=T,
                        z=np.array([c for _, c in pl]))
    C.dump("clouds_record.json", dict(limits=lim, G_ref=Gmax, beta=BETA, T_cold=T_COLD, levels=LEVELS,
                                      window=dict(x0_index=win[0], y0_index=win[1], side_cells=win[2],
                                                  x0=float(C.x[win[0]] - C.dx / 2), y0=float(C.y[win[1]] - C.dx / 2),
                                                  side=win[2] * C.dx),
                                      dense_mass=dict((str(L), v) for L, v in dense.items()),
                                      cold_centroid=dict((str(k + 1), v) for k, v in cent.items()),
                                      cold_centroid_dx=dict((str(k + 1), v) for k, v in disp.items()),
                                      centres=centres, slice_z=[c for _, c in pl], durations_s=durs, activity=act,
                                      times=T.tolist(), tracer="none in this run (single ideal gas, levelset_model false)",
                                      outputs=[C.outputs[i][1] for i in outs]))
    # ---------------- stills
    labels = {k: "XY slice · z/L = %.3f  (through cloud %d)" % (pl[k][1], k + 1) for k in range(len(centres))}
    planes_rows = [(k, labels[k]) for k in order]
    cube_planes = [("XY", pl[k][1]) for k in order]
    cube_args = ((cube_planes,), dict(colors=[cube.PLANE_COLORS[k] for k in order],
                                       spheres=[(c, rb) for c in centres],
                                       arrow=((0.02, 0.5, 1.0), (0.3, 0.0, 0.0), "shock")))
    errs = {}

    def _cube():
        oc = plt.figure(figsize=(4.5, 4.5))
        cube.draw(oc.add_subplot(projection="3d"), *cube_args[0], **cube_args[1])
        st.save(oc, os.path.join(C.stills, "shock_cloud_interaction_orientation.png"))
    st.guard("cube", errs, _cube)
    st.guard("diagnostics", errs, technical.clouds_diagnostics, C, T, dense, disp, os.path.join(C.stills, "shock_cloud_interaction_diagnostics.png"))
    st.guard("technical", errs, technical.slide, C, "clouds", CASE, os.path.join(C.stills, "shock_cloud_interaction_technical.png"),
                    extra=["Slices: XY planes through the three cloud centres, z/L = " + ", ".join("%.4f" % c for _, c in pl),
                           r"Numerical schlieren: $S=\exp(-15\,|\nabla\rho|/G)$, $G=%.4g$ = max of $|\nabla\rho|$ over all outputs (fixed)" % Gmax,
                           "3D view: constant-density surfaces rho = 2.5, 3.5, 4.5 (density structures, not material "
                           "boundaries: the run has no tracer); dense-gas mass = sum of rho dx^3 over cells with rho > 2.5",
                           "Cold gas: T < 0.6 (diagnostics.py threshold); centroid per cloud = rho-weighted mean of cold "
                           "cells nearest that cloud's initial (y, z)"])
    vids = {}
    xs_hist = C.hist("x_s")

    def _main():
        d = os.path.join(out_dir, "frames_shock_cloud_interaction_main"); fr = []
        for n in range(len(outs)):
            shock = 1.0 if T[n] <= 0.05 + 1e-9 else None
            fig = compose_main(C, T[n], Tsl[n], Ssl[n], lim, planes_rows, win, cube_args, shock)
            fr.append(st.save(fig, os.path.join(d, "frame_%04d.png" % n)))
        return st.assemble(fr, durs, os.path.join(out_dir, "shock_cloud_interaction_main.mp4"),
                           os.path.join(C.datadir, "shock_cloud_interaction_main_concat.txt"))

    def _d3():
        x0, y0, side = win
        xa = float(C.x[x0] - C.dx / 2)
        L = C.box[1] - C.box[0]
        bounds = (xa, xa + L, C.box[2], C.box[3], C.box[4], C.box[5])
        iz = np.where(occz)[0]
        zlo, zhi = (float(C.z[iz[0]]), float(C.z[iz[-1]])) if iz.size else (C.box[4], C.box[5])
        sx0, wx = circ_window(occx)
        xlo = xa + ((float(C.x[sx0]) - xa) % L); xhi = xlo + wx * C.dx
        iy = np.where(occy)[0]
        ylo, yhi = (float(C.y[iy[0]]), float(C.y[iy[-1]])) if iy.size else (C.box[2], C.box[3])
        focus = (0.5 * (xlo + xhi), 0.5 * (ylo + yhi), 0.5 * (zlo + zhi))
        diag = float(np.sqrt((xhi - xlo) ** 2 + (yhi - ylo) ** 2 + (zhi - zlo) ** 2))
        ztop = zhi
        cmap = plt.get_cmap(st.CMAP["rho"])
        nl = st.norm_of("rho", 2.0, 6.0, log=True)
        colors = [cmap(nl(Lv)) for Lv in LEVELS]
        opac = [0.25, 0.45, 1.0]
        m0 = dense[LEVELS[0]][0]
        curve = (T, np.array(dense[LEVELS[0]]) / m0, r"$M(\rho>2.5)/M_{t=0}$", "Dense-gas mass remaining")
        d = os.path.join(out_dir, "frames_shock_cloud_interaction_density3d"); fr = []; empties = []
        for n, i in enumerate(outs):
            F = C.F0 if i == 0 else C.load(i)
            rho_r = np.roll(F["rho"], -x0, axis=0)
            origin = (xa + C.dx / 2, C.y[0], C.z[0])
            shock = None
            if T[n] <= 0.05 + 1e-9 and xs_hist is not None:
                xsv = np.interp(T[n], xs_hist[0], xs_hist[1])
                shock = float(xsv if np.isfinite(xsv) else 0.3)
                shock = xa + ((shock - xa) % L)
            img, empty = render_density(C, rho_r, origin, bounds, focus, diag, LEVELS, colors, opac, shock_x=shock,
                                        ztop=ztop)
            empties.append(empty)
            ltxt = [(("ρ = %g" % Lv) + ("   (none left)" if Lv in empty else ""), col, a)
                    for Lv, col, a in zip(LEVELS, colors, opac)]
            fig = compose_3d(T[n], img, ltxt, curve, shock is not None)
            fr.append(st.save(fig, os.path.join(d, "frame_%04d.png" % n)))
            print("clouds pass2 %d/%d t=%.3f empty levels %s" % (n + 1, len(outs), T[n], empty), flush=True)
        C.dump("clouds_density3d_empty_levels.json", dict(times=T.tolist(), empty=empties))
        return st.assemble(fr, durs, os.path.join(out_dir, "shock_cloud_interaction_density3d.mp4"),
                                        os.path.join(C.datadir, "shock_cloud_interaction_density3d_concat.txt"))
    if only is None or "main" in only:
        vids["main"] = st.guard("main", errs, _main)
    if only is None or "density3d" in only:
        vids["density3d"] = st.guard("density3d", errs, _d3)
    C.dump("clouds_errors.json", errs)
    return vids
