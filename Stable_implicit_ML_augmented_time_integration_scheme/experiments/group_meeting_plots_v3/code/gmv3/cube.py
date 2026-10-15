"""Small wireframe orientation cube (matplotlib 3D): the domain outline, the slice planes shown in the flat panels
(each in the colour of its panel frame), optional spheres (cloud positions) and an optional arrow (shock direction).
"""
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

PLANE_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]


def plane_quad(plane, c, box=(0, 1, 0, 1, 0, 1)):
    x0, x1, y0, y1, z0, z1 = box
    if plane == "XY":
        return [(x0, y0, c), (x1, y0, c), (x1, y1, c), (x0, y1, c)]
    if plane == "XZ":
        return [(x0, c, z0), (x1, c, z0), (x1, c, z1), (x0, c, z1)]
    return [(c, y0, z0), (c, y1, z0), (c, y1, z1), (c, y0, z1)]          # YZ


def draw(ax, planes, colors=None, spheres=(), arrow=None, box=(0, 1, 0, 1, 0, 1), elev=24, azim=-60, label_axes=True,
         sphere_color="0.25"):
    """planes: [(plane, coord)], spheres: [((x, y, z), r)], arrow: ((x, y, z), (dx, dy, dz), text)"""
    colors = colors or PLANE_COLORS
    x0, x1, y0, y1, z0, z1 = box
    corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(np.abs(corners[i] - corners[j]) > 0) == 1:
                ax.plot(*zip(corners[i], corners[j]), color="0.35", lw=1.0)
    for k, (pl, c) in enumerate(planes):
        col = colors[k % len(colors)]
        q = Poly3DCollection([plane_quad(pl, c, box)], facecolor=col, edgecolor=col, alpha=0.30, linewidths=1.6)
        ax.add_collection3d(q)
    u, v = np.mgrid[0:2 * np.pi:16j, 0:np.pi:9j]
    for (cx, cy, cz), r in spheres:
        ax.plot_surface(cx + r * np.cos(u) * np.sin(v), cy + r * np.sin(u) * np.sin(v), cz + r * np.cos(v),
                        color=sphere_color, alpha=0.85, linewidth=0, shade=True)
    if arrow is not None:
        (ax_, ay_, az_), (dx, dy, dz), txt = arrow
        ax.quiver(ax_, ay_, az_, dx, dy, dz, color="k", lw=2.2, arrow_length_ratio=0.35)
        if txt:
            ax.text(ax_ + dx * 0.5, ay_ + dy * 0.5, az_ + dz * 0.5 + 0.12, txt, fontsize=11, ha="center")
    if label_axes:
        ax.text(x1 + 0.12, y0, z0, "x", fontsize=12)
        ax.text(x0, y1 + 0.12, z0, "y", fontsize=12)
        ax.text(x0 - 0.05, y0, z1 + 0.08, "z", fontsize=12)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(z0, z1)
    try:
        ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0))
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    return ax
