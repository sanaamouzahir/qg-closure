"""Shared landscape layout: up to four flat slice panels (each framed in its plane colour, labelled 'XY slice . z/L = ...')
plus an orientation view (the same slices placed in 3D inside a transparent domain outline) and one colourbar."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable

from . import style as st, render3d as r3, cube
from .data import plane_extent, plane_axes

POS = [(0.66, 3.50), (3.62, 3.50), (0.66, 0.50), (3.62, 0.50)]     # inch, lower-left corner of each panel
PW = 2.1


def orientation(C, sl, planes, cmap, norm, window=(900, 860)):
    pl = r3.plotter(window)
    for k, (p, c, note) in enumerate(planes):
        m = r3.plane_mesh(sl[k], p, c, plane_extent(C, p))
        pl.add_mesh(m, scalars="f", cmap=cmap, clim=(norm.vmin, norm.vmax), show_scalar_bar=False, lighting=False)
        pl.add_mesh(m.outline(), color=cube.PLANE_COLORS[k], line_width=4)
    b = C.box
    r3.outline(pl, b)
    r3.camera(pl, ((b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2), b[1] - b[0], zoom=0.86)
    return r3.shot(pl)


def compose(C, case_title, kind, t, sl, lim, planes, cblabel=None, extra=None):
    """planes: [(plane, coord, note)]; sl: stack of 2D slices in the same order"""
    W, H = st.LANDSCAPE
    fig = plt.figure(figsize=(W, H))
    st.header(fig, case_title, t, x=0.025)
    fig.text(6.75 / W, 1 - 0.18 / H, st.TITLE[kind], fontsize=22, fontweight="bold", ha="left", va="top")
    cmap = st.CMAP[kind]; norm = st.norm_of(kind, *lim)
    for k, ((pl, c, note), (x0, y0)) in enumerate(zip(planes, POS)):
        ax = fig.add_axes([x0 / W, y0 / H, PW / W, PW / H])
        xl, yl = plane_axes(pl)
        st.field_panel(ax, sl[k], plane_extent(C, pl), cmap, norm, xlabel=xl, ylabel=yl)
        lab = st.slice_label(pl, c) + (("\n(" + note + ")") if note else "")
        ax.set_title(lab, fontsize=12, color=cube.PLANE_COLORS[k], loc="left", fontweight="bold")
        for s in ax.spines.values():
            s.set_edgecolor(cube.PLANE_COLORS[k]); s.set_linewidth(2.2)
        ax.tick_params(labelsize=11)
        ax.xaxis.label.set_size(12); ax.yaxis.label.set_size(12)
        if extra is not None:
            extra(ax, k)
    img = orientation(C, sl, planes, cmap, norm)
    axo = fig.add_axes([6.75 / W, 1.15 / H, 5.9 / W, 5.1 / H])
    axo.imshow(st.autocrop(img), interpolation=st.INTERP); axo.axis("off")
    axo.set_title("Orientation: the slice planes inside the domain outline", fontsize=13, loc="left")
    cax = fig.add_axes([7.2 / W, 0.62 / H, 5.0 / W, 0.2 / H])
    st.colorbar(fig, ScalarMappable(norm=norm, cmap=cmap), cax, cblabel or st.CBLABEL[kind])
    return fig
