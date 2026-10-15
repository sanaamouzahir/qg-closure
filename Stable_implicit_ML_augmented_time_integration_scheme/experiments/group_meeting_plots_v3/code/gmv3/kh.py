"""Kelvin-Helmholtz shear layers, v3 videos (review sec. 3: emphasize the shear layers).

  kelvin_helmholtz_main.mp4     portrait. Signed vorticity omega_z (main) and temperature (supporting) on the XY slice
                                z/L = 0.496, velocity arrows on the opening frame, shear-layer (momentum) thickness
                                history from diagnostics.csv with a moving dot; orientation cube with the slice plane.
  kelvin_helmholtz_slices.mp4   landscape. omega_z on three orthogonal flat slices (XY z/L=0.496, XZ through the lower
                                shear layer y/L=0.246, YZ x/L=0.496) + orientation view.
Stills: kelvin_helmholtz_diagnostics.png (theta, theta_T, cross-stream kinetic energy, enstrophy from diagnostics.csv;
<T>_xz(y) profiles from the pipeline's profiles_t*.csv), kelvin_helmholtz_technical.png.
No passive tracer exists in this run (single ideal gas; h5 primitives = density, pressure, temperature, velocity), so the
supporting field is temperature.
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable

from . import style as st, cube, technical, panels
from .data import Case, plane_slice, plane_extent, plane_axes, rel_change, omega_z

CASE = "Kelvin–Helmholtz shear layers"
PLANES = [("XY", 2, 0.5, ""), ("XZ", 1, 0.25, "through the lower shear layer"), ("YZ", 0, 0.5, "")]


def compose_main(C, t, wz, T, U, V, lim, theta, plane, arrows):
    W, H = st.PORTRAIT
    fig = plt.figure(figsize=(W, H))
    st.header(fig, CASE, t)
    axc = fig.add_axes([5.65 / W, 1 - 1.98 / H, 1.45 / W, 1.30 / H], projection="3d")
    cube.draw(axc, [(plane[0], plane[1])])
    ext = plane_extent(C, plane[0]); xl, yl = plane_axes(plane[0])
    sub = st.slice_label(plane[0], plane[1])
    PS, X0 = 3.75, 0.95
    # vorticity
    ax = fig.add_axes([X0 / W, 1 - (1.85 + PS) / H, PS / W, PS / H])
    nw = st.norm_of("wz", *lim["wz"])
    im = st.field_panel(ax, wz, ext, st.CMAP["wz"], nw, title="Vorticity", subtitle=sub, xlabel=None, ylabel=yl)
    for s in ax.spines.values():
        s.set_edgecolor(cube.PLANE_COLORS[0]); s.set_linewidth(2.0)
    if arrows:
        step = max(C.N // 12, 1)
        xs, ys = C.x[step // 2::step], C.y[step // 2::step]
        Xg, Yg = np.meshgrid(xs, ys)
        q = ax.quiver(Xg, Yg, U[step // 2::step, step // 2::step], V[step // 2::step, step // 2::step], angles="xy",
                      scale_units="xy", scale=0.5 / 0.07, width=0.006, color="k")
        ax.quiverkey(q, 0.97, 1.13, 0.5, "arrows: flow velocity", labelpos="W", coordinates="axes",
                     fontproperties={"size": 12})
    cax = fig.add_axes([(X0 + PS + 0.15) / W, 1 - (1.85 + PS) / H, 0.17 / W, PS / H])
    cb = st.colorbar(fig, im, cax, r"$\omega_z$  (nondimensional)", orientation="vertical")
    cb.ax.text(0.5, 1.02, "counter-\nclockwise", transform=cb.ax.transAxes, ha="center", va="bottom", fontsize=10)
    cb.ax.text(0.5, -0.02, "clockwise", transform=cb.ax.transAxes, ha="center", va="top", fontsize=10)
    # temperature
    y2 = 1.85 + PS + 0.95
    ax2 = fig.add_axes([X0 / W, 1 - (y2 + PS) / H, PS / W, PS / H])
    nT = st.norm_of("T", *lim["T"])
    im2 = st.field_panel(ax2, T, ext, st.CMAP["T"], nT, title="Temperature", subtitle=sub, xlabel=xl, ylabel=yl)
    for s in ax2.spines.values():
        s.set_edgecolor(cube.PLANE_COLORS[0]); s.set_linewidth(2.0)
    cax2 = fig.add_axes([(X0 + PS + 0.15) / W, 1 - (y2 + PS) / H, 0.17 / W, PS / H])
    st.colorbar(fig, im2, cax2, r"$T$  (nondimensional)", orientation="vertical")
    # curve
    if theta is not None:
        y3 = y2 + PS + 0.95
        axh = fig.add_axes([1.15 / W, 0.62 / H, 5.6 / W, (H - y3 - 0.62) / H])
        st.curve(axh, theta[0], theta[1], t, r"$\theta/L$", title="Shear-layer thickness")
    return fig


def main(run_dir, out_dir, every=1, only=None):
    C = Case(run_dir, out_dir)
    outs = list(range(0, len(C.outputs), every))
    if outs[-1] != len(C.outputs) - 1:
        outs.append(len(C.outputs) - 1)
    T = C.times[outs]
    planes = []
    for pl, ax_i, c, note in PLANES:
        j, cc = C.index_of(ax_i, c)
        planes.append((pl, cc, note, j))
    jm = planes[0][3]
    # ---------------- pass 1 (the only pass: everything here is 2D)
    WZ, TT, act = [], [], []
    U0 = V0 = None
    for n, i in enumerate(outs):
        F = C.F0 if i == 0 else C.load(i)
        wz = omega_z(F)
        WZ.append(np.stack([plane_slice(wz, p, j) for p, c, nt, j in planes]).astype(np.float32))
        TT.append(plane_slice(F["T"], "XY", jm).astype(np.float32))
        if n == 0:
            U0, V0 = plane_slice(F["u"], "XY", jm), plane_slice(F["v"], "XY", jm)
        act.append(rel_change(WZ[-1][0], WZ[-2][0]) if n else 0.0)
        print("kh pass1 %d/%d t=%.3f" % (n + 1, len(outs), T[n]), flush=True)
    WZ, TT = np.stack(WZ), np.stack(TT)
    a = float(max(np.percentile(np.abs(WZ[k]), 99.9) for k in range(len(WZ))))
    lim = {"wz": [-a, a], "T": [float(TT.min()), float(TT.max())]}
    durs = st.durations(act)
    np.savez_compressed(os.path.join(C.datadir, "kh_slices.npz"), wz=WZ, T=TT, u0=U0, v0=V0, times=T,
                        planes=np.array([p for p, *_ in planes]), coords=np.array([c for _, c, _, _ in planes]))
    C.dump("kh_record.json", dict(limits=lim, wz_limit_rule="+-max over outputs of the 99.9th percentile of |omega_z| "
                                  "on the three slices (fixed for the run, centred at zero)", durations_s=durs,
                                  activity=act, times=T.tolist(),
                                  planes=[dict(plane=p, coord=c, index=j, note=nt) for p, c, nt, j in planes],
                                  tracer="none in this run (h5 primitives: density, pressure, temperature, velocity)",
                                  outputs=[C.outputs[i][1] for i in outs]))
    th = C.hist("theta")
    # ---------------- stills
    errs = {}
    st.guard("diagnostics", errs, technical.kh_diagnostics, C, os.path.join(C.stills, "kelvin_helmholtz_diagnostics.png"))
    st.guard("technical", errs, technical.slide, C, "kh", CASE, os.path.join(C.stills, "kelvin_helmholtz_technical.png"),
             extra=[r"Vorticity: $\omega_z=\partial_xv-\partial_yu$ (4th-order central differences, periodic)",
                    r"Shear-layer thickness: momentum thickness $\theta=\frac{1}{2}\int(\frac{1}{4}-(\langle u\rangle_{xz}/\Delta U)^2)\,dy$ (diagnostics.csv)",
                    "Slices: " + ", ".join("%s at %s/L = %.4f" % (p, {"XY": "z", "XZ": "y", "YZ": "x"}[p], c) for p, c, nt, j in planes),
                    "No passive tracer in this run: temperature is the supporting field (it also changes by conduction and compression)"])

    def _cube():
        oc = plt.figure(figsize=(4, 4))
        cube.draw(oc.add_subplot(projection="3d"), [(p, c) for p, c, nt, j in planes])
        st.save(oc, os.path.join(C.stills, "kelvin_helmholtz_slice_planes.png"))
    st.guard("cube", errs, _cube)
    vids = {}

    def _main():
        d = os.path.join(out_dir, "frames_kelvin_helmholtz_main"); fr = []
        for n in range(len(outs)):
            fig = compose_main(C, T[n], WZ[n][0], TT[n], U0, V0, lim, th, (planes[0][0], planes[0][1]), arrows=(n == 0))
            fr.append(st.save(fig, os.path.join(d, "frame_%04d.png" % n)))
        return st.assemble(fr, durs, os.path.join(out_dir, "kelvin_helmholtz_main.mp4"),
                           os.path.join(C.datadir, "kelvin_helmholtz_main_concat.txt"))

    def _slices():
        d = os.path.join(out_dir, "frames_kelvin_helmholtz_slices"); fr = []
        for n in range(len(outs)):
            fig = panels.compose(C, CASE, "wz", T[n], WZ[n], lim["wz"], [(p, c, nt) for p, c, nt, j in planes])
            fr.append(st.save(fig, os.path.join(d, "frame_%04d.png" % n)))
        return st.assemble(fr, durs, os.path.join(out_dir, "kelvin_helmholtz_slices.mp4"),
                           os.path.join(C.datadir, "kelvin_helmholtz_slices_concat.txt"))
    if only is None or "main" in only:
        vids["main"] = st.guard("main", errs, _main)
    if only is None or "slices" in only:
        vids["slices"] = st.guard("slices", errs, _slices)
    C.dump("kh_errors.json", errs)
    return vids
