"""PyVista off-screen helpers: grids from (nx, ny, nz) arrays, a fixed camera, a transparent domain outline, slice planes
built from stored 2D slices (orientation views), screenshots composed later in matplotlib."""
import numpy as np

CAM_DIR = np.array([1.85, 1.65, 1.45])       # same viewing direction as the v2 3D renders (box-size units)


def pv():
    import pyvista
    pyvista.OFF_SCREEN = True
    return pyvista


def grid(arrays, dx, origin):
    p = pv()
    shape = next(iter(arrays.values())).shape
    g = p.ImageData(dimensions=shape, spacing=(dx, dx, dx), origin=tuple(float(o) for o in origin))
    for k, v in arrays.items():
        g.point_data[k] = np.ascontiguousarray(v, dtype=np.float32).ravel(order="F")
    return g


def plotter(window):
    p = pv()
    pl = p.Plotter(off_screen=True, window_size=list(window))
    pl.set_background("white")
    return pl


def outline(pl, bounds, color="#555555", width=1.6):
    p = pv()
    pl.add_mesh(p.Box(bounds=tuple(float(b) for b in bounds)), color=color, line_width=width, style="wireframe")


def camera(pl, focus, size, direction=CAM_DIR, zoom=1.0):
    f = np.asarray(focus, dtype=float)
    pl.camera_position = [tuple(f + np.asarray(direction) * size / zoom), tuple(f), (0, 0, 1)]


def shot(pl):
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def plane_mesh(img2d, plane, coord, extent):
    """a flat ImageData carrying a stored slice (rows = second in-plane axis, cols = first) at its 3D position"""
    p = pv()
    nr, nc = img2d.shape
    a0, a1, b0, b1 = extent
    da, db = (a1 - a0) / nc, (b1 - b0) / nr
    if plane == "XY":
        g = p.ImageData(dimensions=(nc, nr, 1), spacing=(da, db, 1.0), origin=(a0 + da / 2, b0 + db / 2, coord))
    elif plane == "XZ":
        g = p.ImageData(dimensions=(nc, 1, nr), spacing=(da, 1.0, db), origin=(a0 + da / 2, coord, b0 + db / 2))
    else:
        g = p.ImageData(dimensions=(1, nc, nr), spacing=(1.0, da, db), origin=(coord, a0 + da / 2, b0 + db / 2))
    g.point_data["f"] = np.ascontiguousarray(img2d, dtype=np.float32).ravel(order="C")
    return g
