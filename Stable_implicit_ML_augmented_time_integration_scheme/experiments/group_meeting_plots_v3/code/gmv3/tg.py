"""Taylor-Green vortex, v3 videos (review sec. 5: lead with the Q surfaces).

  taylor_green_main.mp4            portrait. Q = Q0 surface coloured by Mach number + enstrophy history (moving dot)
  taylor_green_Q_vorticity.mp4     Q = Q0 surface coloured by vorticity magnitude
  taylor_green_Q_high.mp4          higher fixed threshold Q = Q_hi = 5 Q0 (intense vortex cores), Mach colour
  taylor_green_Q_clipped.mp4       Q = Q0 surface clipped to the half box x/L <= 1/2 (interior visible), Mach colour
  taylor_green_slices.mp4          landscape. |omega| on XY z/L=0.496 (symmetry plane), XY z/L=0.371 (off the symmetry
                                   plane), XZ y/L=0.371, YZ x/L=0.371 as flat panels + orientation view (transparent
                                   outline, the four planes in place)
Stills: taylor_green_diagnostics.png (E_kin/E_kin0 and enstrophy from diagnostics.csv; energy spectra at six times),
taylor_green_technical.png (technical slide).
Q0 = 0.1 max_x Q(x, t=0) (the v2 convention, kept), Q_hi = 0.5 max_x Q(x, t=0); both fixed for the whole run.
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable

from . import style as st, render3d as r3, cube, technical, panels
from .data import Case, fields, plane_slice, plane_extent, plane_axes, rel_change, ke_spectrum

CASE = "Taylor–Green vortex"
PLANES = [("XY", 2, 0.5, "near the symmetry plane"), ("XY", 2, 0.375, "away from the symmetry planes"), ("XZ", 1, 0.375, ""),
          ("YZ", 0, 0.375, "")]
WIN = (1000, 1000)


def surfaces(C, F, Q0, Qhi, need=("s0", "hi", "clip")):
    Q = fields.q_criterion(F)
    M = fields.mach(F, C.run)
    W = fields.vorticity_mag(F)
    g = r3.grid({"Q": Q, "M": M, "W": W}, C.dx, (C.x[0], C.y[0], C.z[0]))
    out = {"W3": W}
    if "s0" in need:
        out["s0"] = g.contour(isosurfaces=[Q0], scalars="Q")
    if "hi" in need:
        out["hi"] = g.contour(isosurfaces=[Qhi], scalars="Q")
    if "clip" in need:
        h = C.N // 2
        gc = r3.grid({"Q": Q[:h], "M": M[:h]}, C.dx, (C.x[0], C.y[0], C.z[0]))
        out["clip"] = gc.contour(isosurfaces=[Q0], scalars="Q")
    out["Qmax"] = float(Q.max())
    return out


def render_surface(C, surf, scal, cmap, clim, window=WIN):
    pl = r3.plotter(window)
    if surf is not None and surf.n_points:
        pl.add_mesh(surf, scalars=scal, cmap=cmap, clim=clim, smooth_shading=True, show_scalar_bar=False)
    b = C.box
    r3.outline(pl, b)
    r3.camera(pl, ((b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2), b[1] - b[0], zoom=0.86)
    return r3.shot(pl)


def compose_surface(t, img, cmap, norm, lines, cblabel, curve=None, portrait=True, title=None):
    W, H = st.PORTRAIT if portrait else st.SQUARE
    fig = plt.figure(figsize=(W, H))
    st.header(fig, CASE, t)
    y = 1.18
    if title:
        fig.text(0.04, 1 - y / H, title, fontsize=19, fontweight="bold", ha="left", va="top"); y += 0.45
    for ln in lines:
        fig.text(0.04, 1 - y / H, ln, fontsize=14, ha="left", va="top", color="0.15"); y += 0.36
    img_h = 6.6 if portrait else min(5.6, H - y - 1.2)
    ax = fig.add_axes([0.02, 1 - (y + 0.1 + img_h) / H, 0.96, img_h / H])
    if img is not None:
        ax.imshow(st.autocrop(img), interpolation=st.INTERP)
    ax.axis("off")
    yc = y + 0.1 + img_h + 0.15
    cax = fig.add_axes([0.12, 1 - (yc + 0.22) / H, 0.76, 0.22 / H])
    st.colorbar(fig, ScalarMappable(norm=norm, cmap=cmap), cax, cblabel)
    if curve is not None:
        tt, yy, lab, ttl = curve
        top = yc + 1.25
        axc = fig.add_axes([0.17, 0.045, 0.78, (H - top - 0.6) / H])
        st.curve(axc, tt, yy, t, lab, title=ttl)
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
        planes.append((pl, ax_i, cc, note, j))
    # ---------------- pass 1: limits, slices, activity, spectra
    F = C.F0
    Q0 = Qhi = None
    sl_all, act, lim = [], [], dict(M=[np.inf, -np.inf], W=[np.inf, -np.inf], wslice=[0.0, -np.inf])
    npts = dict(s0=[], hi=[], clip=[])
    spec_idx = sorted(set(int(v) for v in np.round(np.linspace(0, len(outs) - 1, 6))))
    spectra, parseval = {}, {}
    for n, i in enumerate(outs):
        F = C.F0 if i == 0 else C.load(i)
        if Q0 is None:
            Qm0 = float(fields.q_criterion(F).max())
            Q0, Qhi = 0.1 * Qm0, 0.5 * Qm0
        S = surfaces(C, F, Q0, Qhi)
        for key in ("s0", "hi", "clip"):
            npts[key].append(int(S[key].n_points))
        for key in ("s0", "hi"):
            s = S[key]
            if s.n_points:
                m = np.asarray(s.point_data["M"]); lim["M"] = [min(lim["M"][0], float(m.min())), max(lim["M"][1], float(m.max()))]
        if S["s0"].n_points:
            w = np.asarray(S["s0"].point_data["W"]); lim["W"] = [min(lim["W"][0], float(w.min())), max(lim["W"][1], float(w.max()))]
        sl = np.stack([plane_slice(S["W3"], p, j) for p, ax_i, c, note, j in planes]).astype(np.float32)
        lim["wslice"][1] = max(lim["wslice"][1], float(sl.max()))
        act.append(rel_change(sl[1], sl_all[-1][1]) if sl_all else 0.0)
        sl_all.append(sl)
        if n in spec_idx:
            k, E, ps = ke_spectrum(F)
            spectra[float(T[n])] = (k, E); parseval[float(T[n])] = dict(sum_E=float(E.sum()), half_rho_v2=ps,
                                                                         rel_diff=abs(float(E.sum()) - ps) / max(ps, 1e-300))
        print("tg pass1 %d/%d t=%.3f  pts s0 %d hi %d clip %d" % (n + 1, len(outs), T[n], *(npts[k][-1] for k in ("s0", "hi", "clip"))), flush=True)
    lim["M"][0] = 0.0
    durs = st.durations(act)
    sl_all = np.stack(sl_all)
    np.savez_compressed(os.path.join(C.datadir, "tg_slices.npz"), slices=sl_all, times=T,
                        planes=np.array([p for p, *_ in planes]), coords=np.array([c for _, _, c, _, _ in planes]))
    np.savez_compressed(os.path.join(C.datadir, "tg_spectra.npz"),
                        **{"t%.4f" % tt: np.vstack([kE[0], kE[1]]) for tt, kE in spectra.items()})
    C.dump("tg_record.json", dict(Q0=Q0, Qhi=Qhi, Q_rule="Q0 = 0.1 max Q(x, t=0); Q_hi = 0.5 max Q(x, t=0)",
                                  limits=lim, durations_s=durs, activity=act, times=T.tolist(), surface_points=npts,
                                  planes=[dict(plane=p, coord=c, index=j, note=nt) for p, a, c, nt, j in planes],
                                  spectra_parseval=parseval, outputs=[C.outputs[i][1] for i in outs]))
    # ---------------- stills
    hist = C.hist("enstrophy")
    ens = None
    if hist is not None and np.isfinite(hist[1]).any():
        tt, yy = hist
        y0 = yy[np.isfinite(yy)][0]
        ens = (tt, yy / y0, r"$\Omega(t)/\Omega(0)$", "Enstrophy (normalized)")
    errs = {}
    st.guard("diagnostics", errs, technical.tg_diagnostics, C, spectra, os.path.join(C.stills, "taylor_green_diagnostics.png"))
    st.guard("technical", errs, technical.slide, C, "tg", CASE, os.path.join(C.stills, "taylor_green_technical.png"),
             extra=[r"Q-criterion: $Q=\frac{1}{2}(\|\Omega\|^2-\|S\|^2)$ (rotation minus strain rate); surface $Q=Q_0=%.4g$"
                    r" ($0.1\,\max_x Q$ at $t=0$), high threshold $Q_{hi}=%.4g$ ($0.5\,\max_x Q$ at $t=0$); both fixed in time" % (Q0, Qhi),
                    "Slices: " + ", ".join("%s at %s/L = %.4f%s" % (p, {"XY": "z", "XZ": "y", "YZ": "x"}[p], c, (" (" + nt + ")") if nt else "")
                                           for p, a, c, nt, j in planes),
                    "Energy spectrum: E(k) = shell sum of |FFT(sqrt(rho) v)|^2/2 over integer shells |k| (2 pi/L units)"])

    def _cube():
        ocube = plt.figure(figsize=(4, 4))
        cube.draw(ocube.add_subplot(projection="3d"), [(p, c) for p, a, c, nt, j in planes])
        st.save(ocube, os.path.join(C.stills, "taylor_green_slice_planes.png"))
    st.guard("cube", errs, _cube)
    # ---------------- slices video (from the stored slices)
    vids = {}

    def _slices():
        fr = []
        d = os.path.join(out_dir, "frames_taylor_green_slices")
        for n in range(len(outs)):
            fig = panels.compose(C, CASE, "wmag", T[n], sl_all[n], lim["wslice"], [(p, c, nt) for p, a, c, nt, j in planes])
            fr.append(st.save(fig, os.path.join(d, "frame_%04d.png" % n)))
        return st.assemble(fr, durs, os.path.join(out_dir, "taylor_green_slices.mp4"),
                           os.path.join(C.datadir, "taylor_green_slices_concat.txt"))
    if only is None or "slices" in only:
        vids["slices"] = st.guard("slices", errs, _slices)
    # ---------------- pass 2: surfaces
    cmM, nM = st.CMAP["M"], st.norm_of("M", *lim["M"])
    cmW, nW = st.CMAP["wmag"], st.norm_of("wmag", *lim["W"])
    enc_Q0 = ["Surface shape: Q = Q₀ = %.3g" % Q0, "   (Q₀ fixed in time: 10% of the initial maximum of Q)"]
    enc_hi = ["Surface shape: Q = Q_hi = %.3g" % Qhi, "   (Q_hi fixed in time: 50% of the initial maximum of Q)"]
    names = ["main", "Q_vorticity", "Q_high", "Q_clipped"]
    if only is not None:
        names = [v for v in names if v in only]
    frames = {v: [] for v in names}

    def _frame(v, n, S, d):
        if v == "main":
            img = render_surface(C, S["s0"], "M", cmM, (nM.vmin, nM.vmax))
            fig = compose_surface(T[n], img, cmM, nM, enc_Q0 + ["Surface colour: Mach number"], st.CBLABEL["M"],
                                  curve=ens, portrait=True, title="Vortex structures (Q-criterion surface)")
        elif v == "Q_vorticity":
            img = render_surface(C, S["s0"], "W", cmW, (nW.vmin, nW.vmax))
            fig = compose_surface(T[n], img, cmW, nW, enc_Q0 + ["Surface colour: vorticity magnitude"],
                                  st.CBLABEL["wmag"], portrait=False, title="Vortex structures, coloured by vorticity")
        elif v == "Q_high":
            img = render_surface(C, S["hi"], "M", cmM, (nM.vmin, nM.vmax))
            fig = compose_surface(T[n], img, cmM, nM, enc_hi + ["Surface colour: Mach number"], st.CBLABEL["M"],
                                  portrait=False, title="Intense vortex cores (higher threshold)")
        else:
            img = render_surface(C, S["clip"], "M", cmM, (nM.vmin, nM.vmax))
            fig = compose_surface(T[n], img, cmM, nM, enc_Q0 + ["Surface colour: Mach number",
                                                         "Clipped view: only the half x/L ≤ 0.5 is drawn"],
                                  st.CBLABEL["M"], portrait=False, title="Vortex structures, clipped view")
        frames[v].append(st.save(fig, os.path.join(d, "frame_%04d.png" % n)))

    for n, i in enumerate(outs):
        F = C.F0 if i == 0 else C.load(i)
        S = surfaces(C, F, Q0, Qhi)
        for v in names:
            if v in errs:
                continue
            d = os.path.join(out_dir, "frames_taylor_green_" + v)
            st.guard(v, errs, _frame, v, n, S, d)
        print("tg pass2 %d/%d t=%.3f" % (n + 1, len(outs), T[n]), flush=True)
    for v in names:
        if v not in errs:
            vids[v] = st.guard(v, errs, st.assemble, frames[v], durs, os.path.join(out_dir, "taylor_green_%s.mp4" % v),
                               os.path.join(C.datadir, "taylor_green_%s_concat.txt" % v))
    C.dump("tg_errors.json", errs)
    return vids
