"""lrf_plots2.py -- flow plots and video frames of the long RK3 runs (spec: experiments/S5_3d/spec/FLOW_PLOTS_VIDEOS_spec.md,
version 1).  numpy + matplotlib (+ skimage.measure.marching_cubes for the 3-D isosurface); no jax.  lrf_plots.py is kept
as is; this module adds the spec's fixes.

    python -B lrf_plots2.py --frames FR --run RUN --out OUT [--mode samples|full] [--cases KHr_64 TGVL_64]
FR/<case>/u_<step:07d>.npy   saved states (lrf.py: float64 (5, N, N, N), conserved (rho, rho u, rho v, rho w, E))
RUN/<case>/{meta.json, scalars.jsonl}   the run's records (lrf.py)
OUT/<plain case name>/   PNG + a caption .txt next to every PNG; frame sequences under OUT/<plain>/frames_<seq>/
  numbered <plain>_<seq>_<frame index:04d>.png, frame index = step / frame_every (ffmpeg -start_number <first>).

mode samples: uses the frames present in FR (stage 1: early / middle / late + consecutive ones).  The slice figures show
  the distinct times; the frame sequences cover the longest run of consecutive frame indices present.
mode full: every saved state of the run; the slice figures show N_PANELS times.  (stage 2, ORCD job)
Fixed colour scale per sequence: from all frames used in samples mode, from every PROBE_EVERY-th frame in full mode
(stated in each caption; values beyond the scale are clipped by the colour map).

Delta t is expressed as the LIMITING (heat) number (spec v2, Sanaa), computed from the saved state with the run's own
transport law (meta.json gas.source: the conductivity lambda(T) = kappa0 T^3 of the case, e6_core.ScalarAny) and Fields
(ml3d.fields3d: gamma, R, temperature):
  heat number     r    = dt max(lambda(T)/(rho c_p)) (1/dx^2 + 1/dy^2 + 1/dz^2)        (title and caption)
  viscous number  r_nu = dt max(mu/rho) (1/dx^2 + 1/dy^2 + 1/dz^2), mu = P3 p3_cases.MU   (caption)
r is cross-checked against the run's record (meta.json frame_extras diffusion_number D = dt max(lambda/(rho c_v))
sum_d 4/dx_d^2, so r = D c_v/(4 c_p) exactly).  The acoustic CFL is not shown (spec v2).
Plot rules: imshow interpolation 'gaussian', equal aspect, origin lower, extent = the unit box; cmap seismic; PNG only;
no text on the canvases beyond titles, axis labels, colour-bar labels and legends; matplotlib mathtext only."""
import argparse
import json
import os
import re
import sys
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
for _d in (CODE, SI):
    if _d not in sys.path:
        sys.path.insert(0, _d)
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

import lrf_ops as O  # noqa: E402
from ml3d.fields3d import Fields  # noqa: E402
_P3 = os.path.join(SI, "experiments", "P3_physics_variety", "shared_code")
if _P3 not in sys.path:
    sys.path.append(_P3)
import p3_cases as P3  # noqa: E402  (numpy only: MU = the constant dynamic viscosity of the P3 cases)

CMAP = "seismic"
DPI = 130
DPI_FRAME = 110
N_PANELS = 8
PROBE_EVERY = 20
ISO_FRAC = 0.4            # 3-D isosurface level = ISO_FRAC x the sequence's fixed |omega| scale
ERR = []

EQ = (r"$\partial_t\rho+\nabla\cdot(\rho\mathbf{u})=0$,  "
      r"$\partial_t(\rho\mathbf{u})+\nabla\cdot(\rho\mathbf{u}\otimes\mathbf{u}+p\mathbf{I}-\tau)=0$,  "
      r"$\partial_t E+\nabla\cdot[(E+p)\mathbf{u}-\tau\cdot\mathbf{u}-\lambda\nabla T]=0$,  "
      r"$p=\rho RT$,  $\lambda=\lambda_0T^3$")
CASES = {
    "KHr_64": dict(
        title="Kelvin-Helmholtz", plain="kelvin_helmholtz",
        consts=r"$\gamma=5/3$, $R=0.6$, $\mu=10^{-6}$, $\lambda_0=3\times10^{-3}$",
        ic=(r"initial state: $u=s-\frac{1}{2}$, $w=0$, $T=1+3s$, $p=0.6$, $\rho=p/RT$, "
            r"$s=\frac{1}{2}[\tanh\frac{y-1/4}{0.03}-\tanh\frac{y-3/4}{0.03}]$ (hot middle stream),",
            r"$v=0.01\,\sin 4\pi x\,(1+\frac{1}{4}\cos 2\pi z)\,[e^{-(y-1/4)^2/2\sigma^2}+e^{-(y-3/4)^2/2\sigma^2}]$, "
            r"$\sigma=0.05$"),
        ic_words=("s(y) = [tanh((y - 1/4)/0.03) - tanh((y - 3/4)/0.03)]/2 (1 in the middle stream, 0 outside); "
                  "u = s - 1/2 (shear dU = 1), w = 0; T = 1 + 3 s (hot middle stream T = 4, cold outer T = 1); p = 0.6 "
                  "uniform; rho = p/(R T); perturbation v = 0.01 sin(4 pi x) (1 + cos(2 pi z)/4) [exp(-(y - 1/4)^2/"
                  "(2 sigma^2)) + exp(-(y - 3/4)^2/(2 sigma^2))], sigma = 0.05.  gamma = 5/3, R = 0.6, mu = 1e-6, "
                  "conductivity lambda = 3e-3 T^3.  The run starts from the state at t0 = 1.600 (heat conduction has already "
                  "cooled and compressed the hot middle stream, so the shear layers sit near y = 0.37 and 0.63).")),
    "TGVL_64": dict(
        title="Taylor-Green", plain="taylor_green",
        consts=r"$\gamma=5/3$, $R=0.6$, $\mu=10^{-6}$, $\lambda_0=0.05$",
        ic=(r"initial state: $u=V_0\sin 2\pi x\,\cos 2\pi y\,\cos 2\pi z$, $v=-V_0\cos 2\pi x\,\sin 2\pi y\,\cos 2\pi z$, "
            r"$w=0$, $V_0=0.35$,",
            r"$p=0.6+\frac{V_0^2}{16}(\cos 4\pi x+\cos 4\pi y)(\cos 4\pi z+2)$, "
            r"$T=1+\frac{1}{2}\cos 2\pi x\,\cos 2\pi y\,\cos 2\pi z$, $\rho=p/RT$"),
        ic_words=("u = V0 sin(2 pi x) cos(2 pi y) cos(2 pi z), v = -V0 cos(2 pi x) sin(2 pi y) cos(2 pi z), w = 0, "
                  "V0 = 0.35; p = 0.6 + (V0^2/16)(cos 4 pi x + cos 4 pi y)(cos 4 pi z + 2); T = 1 + cos(2 pi x) "
                  "cos(2 pi y) cos(2 pi z)/2; rho = p/(R T).  gamma = 5/3, R = 0.6, mu = 1e-6, conductivity lambda = 0.05 T^3.  "
                  "The run starts from the state at t0 = 1.200.  Taylor-Green time unit t* = t k V0 = 2.199 t.")),
}
PLANES = {  # key: (array axis, horizontal label, vertical label, mathtext plane)
    "x_mid": (0, "y", "z", r"x=1/2"),
    "y_mid": (1, "x", "z", r"y=1/2"),
    "z_mid": (2, "x", "y", r"z=1/2"),
}
QTEX = {"wz": (r"$\omega_z=\partial_x v-\partial_y u$", r"$\omega_z$", "vorticity component omega_z = dv/dx - du/dy"),
        "wmag": (r"$|\omega|$, $\omega=\nabla\times\mathbf{u}$", r"$|\omega|$",
                 "vorticity magnitude |omega|, omega = curl u")}


# ------------------------------------------------------------------------------------------------ data
def load_case(frames, run, case):
    cdir = os.path.join(run, case)
    with open(os.path.join(cdir, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    rows = []
    with open(os.path.join(cdir, "scalars.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    rows = [r for r in rows if all(isinstance(r.get(n), (int, float)) and np.isfinite(r[n]) for n in O.SCALAR_NAMES)]
    fd = os.path.join(frames, case)
    ks = sorted(int(f[2:9]) for f in os.listdir(fd) if f.startswith("u_") and f.endswith(".npy") and len(f) == 13)
    g = meta["gas"]
    m = re.search(r"lambda T:\s*([0-9.eE+-]+)\s*\*\s*T\s*\*\*\s*3", g["source"])
    if not m:
        raise RuntimeError("kappa law not kappa0 T^3: %r" % g["source"])
    k0 = float(m.group(1))
    F = Fields.from_constants(g["gamma"], g["R"], lambda T: k0 * T ** 3, meta["dx"])
    fx = {e["step"]: e for e in meta.get("frame_extras", [])}
    cp = F.g * F.cv                                       # c_p = gamma c_v = 1.5
    sinv = sum(1.0 / float(d) ** 2 for d in meta["dx"])   # 1/dx^2 + 1/dy^2 + 1/dz^2
    return dict(case=case, fdir=fd, cp=cp, sinv=sinv, meta=meta, rows=rows, ks=ks, F=F, kappa0=k0, fx=fx, cache={}, **CASES[case])


def t_of(C, k):
    return C["meta"]["t0"] + k * C["meta"]["dt"]


def fidx(C, k):
    return k // C["meta"]["frame_every"]


def state(C, k):
    return np.load(os.path.join(C["fdir"], "u_%07d.npy" % k))


def quantities(C, k):
    """omega (4th-order central differences of u = momentum / rho, lrf_ops) and the two Delta-t numbers of state k"""
    if k in C["cache"]:
        return C["cache"][k]
    u = state(C, k)
    if u.dtype != np.float64 or u.shape != tuple(C["meta"]["shape"]) or not np.all(np.isfinite(u)):
        raise RuntimeError("frame %d: dtype %s shape %s or non-finite" % (k, u.dtype, u.shape))
    wx, wy, wz = O.vorticity(u, C["meta"]["dx"], np)
    dt = C["meta"]["dt"]
    q = dict(wz=wz, wmag=np.sqrt(wx * wx + wy * wy + wz * wz),
             r=float(dt * np.max(C["F"].kappa(u) * C["F"].cv / C["cp"]) * C["sinv"]),   # Fields.kappa = lambda/(rho c_v)
             rnu=float(dt * np.max(P3.MU / u[0]) * C["sinv"]))
    D = C["fx"].get(k, {}).get("diffusion_number")
    q["r_rec"] = None if D is None else D * C["F"].cv / (4.0 * C["cp"])
    if len(C["cache"]) > 6:
        C["cache"].pop(next(iter(C["cache"])))
    C["cache"][k] = q
    return q


def plane(a, key):
    """mid-plane (cell index N/2) of a (N, N, N) array, as [horizontal, vertical]"""
    ax = PLANES[key][0]
    return np.take(a, a.shape[ax] // 2, axis=ax)


def plane_words(C, key):
    N = C["meta"]["N"]
    i = N // 2
    return "%s = %.4f (cell index %d of %d, cell centre)" % (key[0], (i + 0.5) / N, i, N)


# ------------------------------------------------------------------------------------------------ Delta t text
def dt_numbers_window(C):
    """ranges over the whole run: r from every saved state (the run's record D, converted exactly: r = D c_v/(4 c_p)),
    r_nu from every scalar row (max(mu/rho) = mu/rho_min)"""
    r, n = series_r(C), series_rnu(C)
    return (float(np.min(r[1])), float(np.max(r[1]))), (float(np.min(n[1])), float(np.max(n[1])))


def series_r(C):
    f = C["F"].cv / (4.0 * C["cp"])
    fx = [e for e in C["meta"].get("frame_extras", []) if "diffusion_number" in e]
    return np.array([e["t"] for e in fx]), np.array([e["diffusion_number"] * f for e in fx])


def series_rnu(C):
    return (np.array([x["t"] for x in C["rows"]]),
            np.array([C["meta"]["dt"] * P3.MU / x["rho_min"] * C["sinv"] for x in C["rows"]]))


def fmt_rng(lo, hi, nd):
    """inside mathtext: '=a', or 'in [a, b]' for a range"""
    return ("=%.*f" % (nd, lo)) if abs(hi - lo) < 0.5 * 10 ** -nd else (r"\in[%.*f,\,%.*f]" % (nd, lo, nd, hi))


def dt_line(C, k=None):
    if k is None:
        (r0, r1), _ = dt_numbers_window(C)
        rs = fmt_rng(r0, r1, 3)
    else:
        rs = "=%.4f" % quantities(C, k)["r"]
    return (r"$64^3$ cells, finite volumes (linear upwind-5), SSP-RK3;  $\Delta t$ as the heat number "
            r"$r=\Delta t\,\kappa_{\max}\,(\frac{1}{\Delta x^2}+\frac{1}{\Delta y^2}+\frac{1}{\Delta z^2})%s$ (limiting),  "
            r"$\kappa=\frac{\lambda(T)}{\rho c_p}$" % rs)


def header(C, what, k=None):
    """title block: what is shown; the equations; the case (initial state, domain); grid and Delta t as CFL numbers"""
    return "\n".join([r"%s, periodic unit cube: %s" % (C["title"], what),
                      EQ + r",  " + C["consts"]] + list(C["ic"]) + [dt_line(C, k)])


def dt_caption(C, k=None):
    m = C["meta"]
    s = ("Time step: SSP-RK3, float64, dt = %.6g, expressed as the limiting (heat) number r = dt kappa_max (1/dx^2 + "
         "1/dy^2 + 1/dz^2), kappa = lambda(T)/(rho c_p) the thermal diffusivity at its maximum over the field, "
         "lambda(T) = %g T^3 the case's conductivity law, c_p = gamma R/(gamma - 1) = %.4g, dx = dy = dz = 1/64.  "
         "Beside it, the viscous number r_nu = dt nu_max (1/dx^2 + 1/dy^2 + 1/dz^2), nu = mu/rho, mu = %g."
         % (m["dt"], C["kappa0"], C["cp"], P3.MU))
    if k is None:
        (r0, r1), (n0, n1) = dt_numbers_window(C)
        s += (" Over the whole run r runs from %.4f to %.4f (every saved state) and r_nu from %.3g to %.3g (every "
              "scalar row)." % (r0, r1, n0, n1))
    else:
        q = quantities(C, k)
        s += " At this state r = %.4f and r_nu = %.3g." % (q["r"], q["rnu"])
    return s


# ------------------------------------------------------------------------------------------------ figures
def save(fig, path, caption, dpi=DPI):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    with open(path[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write(caption.strip() + "\n")


def scale(C, q, ks, keys=("x_mid", "y_mid", "z_mid")):
    """one fixed colour range for a sequence: over the given frames and planes (wz symmetric, wmag from 0)"""
    hi = 0.0
    for k in ks:
        a = quantities(C, k)[q]
        for key in keys:
            hi = max(hi, float(np.max(np.abs(plane(a, key)))))
    return (-hi, hi) if q == "wz" else (0.0, hi)


def draw_slice(ax, s, key, lim):
    _, hl, vl, _ = PLANES[key]
    im = ax.imshow(s.T, origin="lower", extent=(0, 1, 0, 1), interpolation="gaussian", cmap=CMAP,
                   vmin=lim[0], vmax=lim[1], aspect="equal")
    ax.set_xlabel(r"$%s$" % hl)
    ax.set_ylabel(r"$%s$" % vl)
    return im


def fig_slices(C, ks, q, key, lim, scale_words, odir):
    n = len(ks)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(max(3.6 * ncol + 1.2, 13.0), 3.4 * nrow + 2.3), squeeze=False,
                            constrained_layout=True)
    im = None
    for i, ax in enumerate(axs.ravel()):
        if i >= n:
            ax.axis("off")
            continue
        im = draw_slice(ax, plane(quantities(C, ks[i])[q], key), key, lim)
        ax.set_title(r"$t=%.3f$" % t_of(C, ks[i]))
    cb = fig.colorbar(im, ax=axs, shrink=0.85)
    cb.set_label(QTEX[q][1], fontsize=13)
    fig.suptitle(header(C, r"vorticity %s on the mid-plane $%s$" % (QTEX[q][0], PLANES[key][3])), fontsize=9.5)
    cap = ("%s, periodic unit cube, 64^3: %s on the mid-plane %s at %d saved states between t = %.3f and t = %.3f "
           "(panel titles; each panel is one saved state, no averaging).  One fixed colour scale for all panels "
           "(seismic, symmetric about 0, +-%.4g, %s).  Raw units.  Initial state: %s  %s"
           % (C["title"], QTEX[q][2], plane_words(C, key), n, t_of(C, ks[0]), t_of(C, ks[-1]), lim[1], scale_words,
              C["ic_words"], dt_caption(C)))
    save(fig, os.path.join(odir, "%s_%s_%s_slices.png" % (C["plain"], q, key)), cap)


def fig_frame(C, k, q, key, lim, scale_words, d, nframes):
    fig, ax = plt.subplots(figsize=(10.5, 7.6), constrained_layout=True)
    im = draw_slice(ax, plane(quantities(C, k)[q], key), key, lim)
    ax.set_title(r"$t=%.3f$" % t_of(C, k), fontsize=12)
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    cb.set_label(QTEX[q][1], fontsize=13)
    fig.suptitle(header(C, r"vorticity %s on the mid-plane $%s$" % (QTEX[q][0], PLANES[key][3]), k), fontsize=8)
    p = os.path.join(d, "%s_%s_%s_%04d.png" % (C["plain"], q, key, fidx(C, k)))
    fig.savefig(p, dpi=DPI_FRAME)
    plt.close(fig)
    return p


def frame_sequence(C, ks, q, key, lim, scale_words, odir):
    d = os.path.join(odir, "frames_%s_%s" % (q, key))
    os.makedirs(d, exist_ok=True)
    for k in ks:
        fig_frame(C, k, q, key, lim, scale_words, d, len(ks))
    m = C["meta"]
    with open(os.path.join(d, "frames_CAPTION.txt"), "w", encoding="utf-8") as fh:
        fh.write(("%s, periodic unit cube, 64^3: video frames of %s on the mid-plane %s, one PNG per saved state, "
                  "numbered by the saved-state index i = step / %d (t = %.6g + i x %.6g); %d frames here (i = %d..%d).  "
                  "FIXED colour scale over the whole sequence: seismic, symmetric about 0, +-%.4g (%s; values "
                  "beyond are clipped).  Each frame's title gives the heat number r of that "
                  "state.  ffmpeg: ffmpeg -framerate 24 -start_number %d -i %s_%s_%s_%%04d.png -pix_fmt yuv420p "
                  "out.mp4.  %s\n")
                 % (C["title"], QTEX[q][2], plane_words(C, key), m["frame_every"], m["t0"], m["frame_dt"], len(ks),
                    fidx(C, ks[0]), fidx(C, ks[-1]), lim[1], scale_words, fidx(C, ks[0]), C["plain"], q, key,
                    dt_caption(C)))


def iso_mesh(vol, level):
    """marching cubes on the periodic field (one wrap layer added so surfaces close across the faces), unit-box coords"""
    from skimage.measure import marching_cubes
    N = vol.shape[0]
    v = np.pad(vol, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    verts, faces, normals, _ = marching_cubes(v, level=level, spacing=(1.0 / N,) * 3)
    return verts + 0.5 / N, faces, normals                     # cell centres at (i + 1/2)/N


def fig_combined(C, k, lim_wmag, scale_words, odir, name=None):
    q = quantities(C, k)
    lev = ISO_FRAC * lim_wmag[1]
    fig = plt.figure(figsize=(17.0, 7.4), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 2.05])
    ax3 = fig.add_subplot(gs[0], projection="3d")
    verts, faces, normals = iso_mesh(q["wmag"], lev)
    tri = verts[faces]
    nrm = normals[faces].mean(axis=1)                      # vertex normals (field gradient), per face
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    light = np.array([0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)
    shade = 0.25 + 0.75 * np.clip(nrm @ light, 0.0, 1.0)  # skimage 'descent' normals: outward of high |omega|
    base = np.array(plt.get_cmap(CMAP)(0.85)[:3])
    cols = np.clip(shade[:, None] * base[None, :], 0, 1)
    pc = Poly3DCollection(tri, facecolors=cols, edgecolors="none", linewidths=0)
    ax3.add_collection3d(pc)
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.set_zlim(0, 1)
    ax3.set_box_aspect((1, 1, 1))
    ax3.set_xlabel(r"$x$")
    ax3.set_ylabel(r"$y$")
    ax3.set_zlabel(r"$z$")
    ax3.view_init(elev=24, azim=-58)
    ax3.set_title(r"isosurface $|\omega|=%.3g$" % lev, fontsize=12)
    sub = gs[1].subgridspec(1, 3)
    im = None
    axs = []
    for j, key in enumerate(("x_mid", "y_mid", "z_mid")):
        ax = fig.add_subplot(sub[j])
        im = draw_slice(ax, plane(q["wmag"], key), key, lim_wmag)
        ax.set_title(r"$%s$" % PLANES[key][3], fontsize=12)
        axs.append(ax)
    cb = fig.colorbar(im, ax=axs, shrink=0.62)
    cb.set_label(r"$|\omega|$", fontsize=13)
    fig.suptitle(header(C, r"vorticity magnitude %s at $t=%.3f$: 3-D field and the three mid-planes"
                        % (QTEX["wmag"][0], t_of(C, k)), k), fontsize=9.5)
    cap = ("%s, periodic unit cube, 64^3, saved state at t = %.4f.  Left: the isosurface |omega| = %.4g (= %.2f x the "
           "sequence's colour-scale maximum), marching cubes (skimage) on the cell-centre field with one periodic wrap "
           "layer, %d triangles, flat shading from one fixed light direction (the colour carries no value).  Right: "
           "|omega| (omega = curl u, 4th-order central differences of u = momentum/rho) on the three mid-planes "
           "x, y, z = %.4f (cell index %d of %d), one fixed colour scale 0..%.4g (seismic; %s).  Raw units.  "
           "Initial state: %s  %s"
           % (C["title"], t_of(C, k), lev, ISO_FRAC, len(faces), (C["meta"]["N"] // 2 + 0.5) / C["meta"]["N"],
              C["meta"]["N"] // 2, C["meta"]["N"], lim_wmag[1], scale_words, C["ic_words"], dt_caption(C, k)))
    p = os.path.join(odir, name or "%s_combined_3d_slices_%04d.png" % (C["plain"], fidx(C, k)))
    save(fig, p, cap)
    return p


def fig_scalars(C, odir):
    rows = C["rows"]
    t = np.array([r["t"] for r in rows])
    g = lambda n: np.array([r[n] for r in rows])  # noqa: E731
    ke = g("kinetic_energy")
    fig, axs = plt.subplots(2, 4, figsize=(18, 9.4), constrained_layout=True)
    a = axs.ravel()
    a[0].plot(t, ke)
    a[0].set_title(r"kinetic energy $E_k=\int\rho|\mathbf{u}|^2/2\,dV$")
    a[1].plot(t, -np.gradient(ke, t))
    a[1].set_title(r"$-dE_k/dt$")
    a[2].plot(t, g("enstrophy"))
    a[2].set_title(r"enstrophy $\int|\omega|^2/2\,dV$")
    a[3].plot(t, g("max_speed"))
    a[3].set_title(r"$\max|\mathbf{u}|$")
    a[4].plot(t, g("T_min"), label=r"$\min T$")
    a[4].plot(t, g("T_max"), label=r"$\max T$")
    a[4].legend()
    a[4].set_title(r"temperature range")
    a[5].plot(*series_r(C))
    a[5].set_title(r"heat number $r=\Delta t\,\kappa_{\max}\sum_i\frac{1}{\Delta x_i^2}$, $\kappa=\frac{\lambda}{\rho c_p}$")
    tn, rn = series_rnu(C)
    a[6].plot(tn, rn * 1e6)
    a[6].set_title(r"viscous number $10^6\,\Delta t\,\nu_{\max}\sum_i\frac{1}{\Delta x_i^2}$, $\nu=\frac{\mu}{\rho}$")
    m0, e0 = rows[0]["mass"], rows[0]["total_energy"]
    a[7].semilogy(t, np.maximum(np.abs(g("mass") / m0 - 1.0), 1e-17), label=r"mass $|M/M_0-1|$")
    a[7].semilogy(t, np.maximum(np.abs(g("total_energy") / e0 - 1.0), 1e-17),
                  label=r"total energy $|\mathcal{E}/\mathcal{E}_0-1|$")
    a[7].legend()
    a[7].set_title(r"conservation drift")
    for ax in a:
        ax.set_xlabel(r"$t$")
    fig.suptitle(header(C, r"scalar time series"), fontsize=10)
    m = C["meta"]
    cap = ("%s, periodic unit cube, 64^3, t from %.4f to %.4f, one row every %d steps (%d rows).  Panels: kinetic "
           "energy (domain volume 1); its decay rate -dE_k/dt (numpy.gradient of the series); enstrophy from the "
           "velocity curl (4th-order central differences); maximum speed; minimum and maximum cell temperature; the "
           "heat number r (every saved state; the limiting Delta-t number); the viscous number r_nu (every scalar "
           "row); the relative drift of total mass and total energy (conserved by the periodic finite-volume scheme "
           "up to roundoff; floored at 1e-17 for the log axis).  Initial state: %s  %s"
           % (C["title"], t[0], t[-1], m["scalar_every"], len(rows), C["ic_words"], dt_caption(C)))
    save(fig, os.path.join(odir, "%s_scalars.png" % C["plain"]), cap)


def fig_spectra(C, ks, odir, checks):
    rowk = {r["step"]: r for r in C["rows"]}
    fig, ax = plt.subplots(figsize=(13.0, 8.4), constrained_layout=True)
    cols = plt.get_cmap("viridis")(np.linspace(0, 1, len(ks)))
    par = []
    for col, k in zip(cols, ks):
        kk, E = O.ke_spectrum(state(C, k))
        ax.loglog(kk[1:], np.maximum(E[1:], 1e-30), color=col, label=r"$t=%.3f$" % t_of(C, k))
        r = rowk.get(k)
        if r is not None:
            par.append(dict(step=k, sum_E=float(np.sum(E)), kinetic_energy=r["kinetic_energy"],
                            rel_diff=float(abs(np.sum(E) / r["kinetic_energy"] - 1.0))))
    ax.set_xlabel(r"shell wavenumber $k$ (box units; physical $2\pi k$)")
    ax.set_ylabel(r"$E(k)$")
    ax.legend(fontsize=9)
    fig.suptitle(header(C, r"kinetic-energy spectrum of $\sqrt{\rho}\,\mathbf{u}$"), fontsize=9.5)
    checks["parseval"] = par
    cap = ("%s, periodic unit cube, 64^3: shell-summed spectrum E(k) = sum over |k| in [k - 1/2, k + 1/2) of "
           "|q_hat|^2/2, q = sqrt(rho) u, q_hat = FFT(q)/N^3, at %d saved states (legend).  sum_k E(k) equals the "
           "kinetic-energy scalar at the same step (checks.json 'parseval').  k = 0 (mean flow) omitted from the log "
           "axes; the grid's Nyquist shell is k = 32, shells above 32 are the cube's corners.  Initial state: %s  %s"
           % (C["title"], len(ks), C["ic_words"], dt_caption(C)))
    save(fig, os.path.join(odir, "%s_spectra.png" % C["plain"]), cap)


# ------------------------------------------------------------------------------------------------ driver
def longest_consecutive(C, ks):
    best, cur = [ks[0]], [ks[0]]
    for a, b in zip(ks, ks[1:]):
        cur = cur + [b] if fidx(C, b) == fidx(C, a) + 1 else [b]
        if len(cur) > len(best):
            best = cur
    return best


def guarded(what, fn, *a):
    try:
        r = fn(*a)
        print("== plot ok: %s" % what, flush=True)
        return r
    except Exception:                                            # noqa: BLE001
        ERR.append("%s\n%s" % (what, traceback.format_exc()))
        print("== plot FAILED: %s\n%s" % (what, traceback.format_exc()), flush=True)
        return None


def run_case(C, out, mode, n_seq):
    odir = os.path.join(out, C["plain"])
    os.makedirs(odir, exist_ok=True)
    ks = C["ks"]
    if mode == "samples":
        seq = longest_consecutive(C, ks)
        panel = sorted(set([ks[0], seq[0], ks[-1]]))
        probe = ks
        sw = "taken from the %d saved states used here; the full sequence takes it from every %d-th saved state" % (
            len(probe), PROBE_EVERY)
        mid = seq[0]
    else:
        seq = ks[:n_seq] if n_seq else ks
        panel = sorted(set(ks[int(round(i))] for i in np.linspace(0, len(ks) - 1, N_PANELS)))
        probe = sorted(set(ks[::PROBE_EVERY] + [ks[-1]]))
        sw = "taken from %d probe states, every %d-th saved state" % (len(probe), PROBE_EVERY)
        mid = ks[len(ks) // 2]
    checks = dict(case=C["case"], mode=mode, frames_used=len(ks), panel_steps=panel, seq_first=seq[0], seq_n=len(seq))
    lim_wz = scale(C, "wz", probe)
    lim_wm = scale(C, "wmag", probe)
    checks["scale"] = dict(wz=lim_wz, wmag=lim_wm, words=sw)
    dtc = []                                                    # computed vs recorded Delta-t numbers
    for k in sorted(set(panel + seq)):
        q = quantities(C, k)
        dtc.append(dict(step=k, r=q["r"], r_rec=q["r_rec"], rnu=q["rnu"],
                        r_rel=None if q["r_rec"] is None else abs(q["r"] / q["r_rec"] - 1.0)))
    checks["dt_numbers"] = dtc
    bad = [e for e in dtc if e["r_rel"] is None or e["r_rel"] > 1e-9]
    if bad:
        raise RuntimeError("Delta-t numbers from the frames differ from the run's records: %s" % bad)
    guarded("%s scalars" % C["case"], fig_scalars, C, odir)
    guarded("%s spectra" % C["case"], fig_spectra, C, panel, odir, checks)
    for key in ("z_mid", "x_mid", "y_mid"):
        guarded("%s wz %s slices" % (C["case"], key), fig_slices, C, panel, "wz", key, lim_wz, sw, odir)
    if mode == "samples":
        guarded("%s frames wz z_mid" % C["case"], frame_sequence, C, seq, "wz", "z_mid", lim_wz, sw, odir)
        guarded("%s combined" % C["case"], fig_combined, C, mid, lim_wm, sw, odir)
    else:
        for key in ("z_mid", "x_mid", "y_mid"):
            guarded("%s frames wz %s" % (C["case"], key), frame_sequence, C, seq, "wz", key, lim_wz, sw, odir)
        d = os.path.join(odir, "frames_combined")
        for k in seq:
            guarded("%s combined %d" % (C["case"], k), fig_combined, C, k, lim_wm, sw, d,
                    "%s_combined_%04d.png" % (C["plain"], fidx(C, k)))
    with open(os.path.join(odir, "%s_checks.json" % C["plain"]), "w", encoding="utf-8") as fh:
        json.dump(checks, fh, indent=1, default=str)
    return checks


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--frames", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=("samples", "full"), default="samples")
    p.add_argument("--cases", nargs="+", default=list(CASES))
    p.add_argument("--n-seq", type=int, default=0, help="full mode: only the first n frames of each sequence (test)")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for case in a.cases:
        try:
            C = load_case(a.frames, a.run, case)
        except Exception:                                        # noqa: BLE001
            ERR.append("%s load\n%s" % (case, traceback.format_exc()))
            print("== %s: load FAILED\n%s" % (case, traceback.format_exc()), flush=True)
            continue
        guarded("%s case" % case, run_case, C, a.out, a.mode, a.n_seq)
    with open(os.path.join(a.out, "errors.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(ERR) if ERR else "no plot errors\n")
    return 1 if ERR else 0


if __name__ == "__main__":
    sys.exit(main())
