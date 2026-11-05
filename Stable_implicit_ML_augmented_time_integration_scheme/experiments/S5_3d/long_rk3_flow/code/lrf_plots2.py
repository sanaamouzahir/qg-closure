"""lrf_plots2.py -- flow plots and video frames of the long RK3 runs (spec: experiments/S5_3d/spec/FLOW_PLOTS_VIDEOS_spec.md,
version 3).  numpy + matplotlib (+ skimage.measure.marching_cubes for the 3-D isosurface); no jax.  lrf_plots.py is kept
as is.

    python -B lrf_plots2.py --run RUN --out OUT [--frames FR] [--mode samples|full] [--cases ...] [--workers W] [--wait]
RUN/<case>/{meta.json, scalars.jsonl, frames/u_<step:07d>.npy}   the run (lrf.py; states float64 (5, N, N, N),
                                                                   conserved (rho, rho u, rho v, rho w, E))
FR/<case>/u_<step:07d>.npy   (samples mode) the saved states to use, if not RUN/<case>/frames
OUT/<plain case name>/
  <q>_<plane>/<plain>_<q>_<plane>_<i:04d>.png     one video sequence per (field, mid-plane); i = step / frame_every,
                                                   sequential from 0 (Blender / ffmpeg image sequence); CAPTION.txt
  combined_<q>/<plain>_combined_<q>_<i:04d>.png    3-D isosurface + the three mid-planes; CAPTION.txt
  figures/   slice panels at N_PANELS times, scalars, spectra (a caption .txt beside every PNG), checks.json, scales.json
mode samples: the frames present in FR; one PNG of each type (stage-1 style check renders).
mode full: every saved state; frames rendered in parallel (--workers), an existing PNG is never redrawn (resume).
  --wait: a case whose run is not finished (no DONE.json) is waited for (polled); FAILED.json -> the case is skipped.
Fixed colour scale per sequence: from every PROBE_EVERY-th saved state (+ the last) in full mode, written once to
figures/scales.json and reused on a resume; in samples mode from the frames present.

Layout (spec v3): title = the case name; a gap; the equations; a gap; the initial conditions u(0,x) = ...; the panels;
UNDER the panels the numerics in symbols only (periodic cube, N = 64^3, scheme, Delta t as the heat number r).  All
explanation goes to the caption .txt.
Delta t (spec v2): heat number r = dt max(lambda(T)/(rho c_p)) (1/dx^2 + 1/dy^2 + 1/dz^2), lambda(T) the case's own
conductivity law (meta.json gas.source, the e6_core.ScalarAny law); cross-checked against the run's record (frame_extras
diffusion_number D = dt max(lambda/(rho c_v)) sum_d 4/dx_d^2, so r = D c_v/(4 c_p) exactly).  Viscous number
r_nu = dt max(mu/rho) (1/dx^2 + 1/dy^2 + 1/dz^2) in the captions.
Plot rules: imshow interpolation 'gaussian', equal aspect, origin lower, extent = the unit box; cmap seismic; PNG only;
no text on the canvases beyond title, equations, initial conditions, numerics line, axis / colour-bar labels, legends."""
import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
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

CMAP = "seismic"
DPI = 120
DPI_FRAME = 100
N_PANELS = 8
PROBE_EVERY = 20
ISO_FRAC = {"wmag": 0.65, "T": 0.5}    # isosurface level: lo + ISO_FRAC (hi - lo) of the state's own range
ISO_ALPHA = 0.6
ERR = []

EQ_NS = (r"$\partial_t\rho+\nabla\cdot(\rho\mathbf{u})=0,\quad "
         r"\partial_t(\rho\mathbf{u})+\nabla\cdot(\rho\mathbf{u}\otimes\mathbf{u}+p\mathbf{I}-\tau)=0,\quad "
         r"\partial_t E+\nabla\cdot[(E+p)\mathbf{u}-\tau\cdot\mathbf{u}-\lambda(T)\nabla T]=%s,\quad "
         r"p=\rho RT$")
EQ_KH_TGV = EQ_NS % "0"
CASES = {
    "KHr_64": dict(
        title="Kelvin-Helmholtz", plain="kelvin_helmholtz", seq_q=("wz",), comb_q="wmag", mu=1.0e-6,
        eq=(EQ_KH_TGV,
            r"$\lambda(T)=3\times10^{-3}\,T^3,\quad \gamma=5/3,\quad R=0.6,\quad \mu=10^{-6}$"),
        ic=(r"$u(0,\mathbf{x})=s(y)-\frac{1}{2},\quad "
            r"v(0,\mathbf{x})=10^{-2}\,\sin 4\pi x\,(1+\frac{1}{4}\cos 2\pi z)\,"
            r"[e^{-(y-1/4)^2/2\sigma^2}+e^{-(y-3/4)^2/2\sigma^2}],\quad w(0,\mathbf{x})=0$",
            r"$T(0,\mathbf{x})=1+3\,s(y),\quad p(0,\mathbf{x})=0.6,\quad "
            r"s(y)=\frac{1}{2}[\tanh\frac{y-1/4}{0.03}-\tanh\frac{y-3/4}{0.03}],\quad \sigma=0.05$"),
        ic_words=("s(y) = [tanh((y - 1/4)/0.03) - tanh((y - 3/4)/0.03)]/2 (1 in the middle stream, 0 outside); "
                  "u = s - 1/2 (shear dU = 1), w = 0; T = 1 + 3 s (hot middle stream T = 4, cold outer T = 1); p = 0.6 "
                  "uniform; rho = p/(R T); perturbation v = 0.01 sin(4 pi x) (1 + cos(2 pi z)/4) [exp(-(y - 1/4)^2/"
                  "(2 sigma^2)) + exp(-(y - 3/4)^2/(2 sigma^2))], sigma = 0.05.  gamma = 5/3, R = 0.6, mu = 1e-6, "
                  "conductivity lambda = 3e-3 T^3 (P3 KH_k2).  The run starts from the state at t0 = 1.600 (heat "
                  "conduction has already cooled and compressed the hot middle stream, so the shear layers sit near "
                  "y = 0.37 and 0.63).")),
    "TGVL_64": dict(
        title="Taylor-Green", plain="taylor_green", seq_q=("wz",), comb_q="wmag", mu=1.0e-6,
        eq=(EQ_KH_TGV,
            r"$\lambda(T)=0.05\,T^3,\quad \gamma=5/3,\quad R=0.6,\quad \mu=10^{-6}$"),
        ic=(r"$u(0,\mathbf{x})=V_0\sin 2\pi x\,\cos 2\pi y\,\cos 2\pi z,\quad "
            r"v(0,\mathbf{x})=-V_0\cos 2\pi x\,\sin 2\pi y\,\cos 2\pi z,\quad w(0,\mathbf{x})=0,\quad V_0=0.35$",
            r"$T(0,\mathbf{x})=1+\frac{1}{2}\cos 2\pi x\,\cos 2\pi y\,\cos 2\pi z,\quad "
            r"p(0,\mathbf{x})=0.6+\frac{V_0^2}{16}(\cos 4\pi x+\cos 4\pi y)(\cos 4\pi z+2)$"),
        ic_words=("u = V0 sin(2 pi x) cos(2 pi y) cos(2 pi z), v = -V0 cos(2 pi x) sin(2 pi y) cos(2 pi z), w = 0, "
                  "V0 = 0.35; p = 0.6 + (V0^2/16)(cos 4 pi x + cos 4 pi y)(cos 4 pi z + 2); T = 1 + cos(2 pi x) "
                  "cos(2 pi y) cos(2 pi z)/2; rho = p/(R T).  gamma = 5/3, R = 0.6, mu = 1e-6, conductivity "
                  "lambda = 0.05 T^3 (P3 TGV_k2).  The run starts from the state at t0 = 1.200.  Taylor-Green time unit "
                  "t* = t k V0 = 2.199 t.")),
}
_HEAT_EQ2 = r"$\lambda(T)=0.216\,T^3,\quad \gamma=5/3,\quad R=0.6,\quad \mu=10^{-6}%s$"
_HEATER_IC = (r"$u(0,\mathbf{x})=v(0,\mathbf{x})=w(0,\mathbf{x})=0,\quad \rho(0,\mathbf{x})=1,\quad "
              r"T(0,\mathbf{x})=\frac{p(0,\mathbf{x})}{\rho R}$",
              r"$p(0,\mathbf{x})=0.6\,[10^{-3}+0.999\cdot\frac{1}{2}(1-\tanh(128\,(|\mathbf{x}-\mathbf{x}_c|-0.08)))],"
              r"\quad \mathbf{x}_c=(\frac{1}{2},\frac{1}{2},\frac{1}{2})$")
_HEATER_WORDS = ("Gas at rest, rho = 1, p = 0.6 [1e-3 + 0.999 (1 - tanh(128 (|x - x_c| - 0.08)))/2], x_c = the box "
                 "centre (T = p/(rho R): 1e-3 outside, 1 inside a sphere of radius 0.08 with a tanh edge of width "
                 "1/128).  Heater: a time-independent total-energy source Q(x) = %s exp(-|x - x_c|^2/0.005) (discrete "
                 "power %s), added to dE/dt.  gamma = 5/3, R = 0.6, mu = 1e-6, conductivity lambda = 0.216 T^3 (P2 "
                 "case %s).  The run starts from the state at t0 = %s.")
CASES.update({
    "H1_64": dict(
        title="Strong heater", plain="strong_heater", seq_q=("wz", "T"), comb_q="T", mu=1.0e-6,
        eq=(EQ_NS % r"Q(\mathbf{x})",
            _HEAT_EQ2 % r",\quad Q(\mathbf{x})=8.36\,e^{-|\mathbf{x}-\mathbf{x}_c|^2/0.005}"),
        ic=_HEATER_IC, ic_words=_HEATER_WORDS % ("8.36", "1.646e-2", "Q10_64", "1.1000")),
    "Q1a_64": dict(
        title="Weak heater", plain="weak_heater", seq_q=("wz", "T"), comb_q="T", mu=1.0e-6,
        eq=(EQ_NS % r"Q(\mathbf{x})",
            _HEAT_EQ2 % r",\quad Q(\mathbf{x})=0.836\,e^{-|\mathbf{x}-\mathbf{x}_c|^2/0.005}"),
        ic=_HEATER_IC, ic_words=_HEATER_WORDS % ("0.836", "1.646e-3", "Q1_64", "0.6000")),
    "HOT_64": dict(
        title="Hot conduction bump", plain="hot_bump", seq_q=("wz", "T"), comb_q="T", mu=1.0e-6,
        eq=(EQ_NS % "0", _HEAT_EQ2 % ""),
        ic=(r"$u(0,\mathbf{x})=v(0,\mathbf{x})=w(0,\mathbf{x})=0,\quad p(0,\mathbf{x})=6\times10^{-4},\quad "
            r"\rho(0,\mathbf{x})=\frac{p(0,\mathbf{x})}{R\,T(0,\mathbf{x})}$",
            r"$T(0,\mathbf{x})=T_b\,(1+3\,e^{-|\mathbf{x}-\mathbf{x}_c|^2/2\sigma^2}),\quad T_b=0.392556,\quad "
            r"\sigma=\frac{6}{64},\quad \mathbf{x}_c=(\frac{1}{2},\frac{1}{2},\frac{1}{2})$"),
        ic_words=("Gas at rest, uniform pressure p = 6e-4, Gaussian temperature bump T = T_b (1 + 3 exp(-|x - x_c|^2/"
                  "(2 sigma^2))), peak 4 T_b, T_b = 0.392556 (the weak-heater state's core maximum), sigma = 6 cells "
                  "= 0.09375, x_c = the box centre; rho = p/(R T); no heater.  gamma = 5/3, R = 0.6, mu = 1e-6, "
                  "conductivity lambda = 0.216 T^3.  Built state at t0 = 0 (E8b bump builder).  The flow is driven "
                  "only by the conduction-induced expansion and is nearly irrotational, so omega_z is tiny.")),
})
PLANES = {  # key: (array axis, horizontal label, vertical label, mathtext plane)
    "x_mid": (0, "y", "z", r"x=1/2"),
    "y_mid": (1, "x", "z", r"y=1/2"),
    "z_mid": (2, "x", "y", r"z=1/2"),
}
PKEYS = ("z_mid", "x_mid", "y_mid")
QTEX = {"wz": (r"$\omega_z$", "vorticity component omega_z = dv/dx - du/dy (4th-order central differences of "
                              "u = momentum/rho)"),
        "wmag": (r"$|\omega|$", "vorticity magnitude |omega|, omega = curl u (4th-order central differences of "
                                "u = momentum/rho)"),
        "T": (r"$T$", "temperature T = (gamma - 1)(E - rho |u|^2/2)/(rho R) (ml3d.fields3d.Fields.temperature)")}


# ------------------------------------------------------------------------------------------------ data
def case_dirs(run, frames, case):
    fd = os.path.join(frames, case) if frames else os.path.join(run, case, "frames")
    return os.path.join(run, case), fd


def list_frames(fd):
    if not os.path.isdir(fd):
        return []
    return sorted(int(f[2:9]) for f in os.listdir(fd) if f.startswith("u_") and f.endswith(".npy") and len(f) == 13)


def load_case(run, frames, case):
    cdir, fd = case_dirs(run, frames, case)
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
    ks = list_frames(fd)
    g = meta["gas"]
    m = re.search(r"lambda T:\s*([0-9.eE+-]+)\s*\*\s*T\s*\*\*\s*([0-9.]+)\s*$", g["source"].rstrip(")").strip())
    kfn = None
    if m:
        k0, ex = float(m.group(1)), float(m.group(2))
        kfn = lambda T: k0 * T ** ex  # noqa: E731
    F = Fields.from_constants(g["gamma"], g["R"], kfn, meta["dx"])
    fx = {e["step"]: e for e in meta.get("frame_extras", [])}
    cp = F.g * F.cv                                       # c_p = gamma c_v
    sinv = sum(1.0 / float(d) ** 2 for d in meta["dx"])   # 1/dx^2 + 1/dy^2 + 1/dz^2
    return dict(case=case, fdir=fd, cdir=cdir, cp=cp, sinv=sinv, meta=meta, rows=rows, ks=ks, F=F, kfn=kfn,
                kappa_src=g["source"], fx=fx, cache={}, **CASES[case])


def t_of(C, k):
    return C["meta"]["t0"] + k * C["meta"]["dt"]


def fidx(C, k):
    return k // C["meta"]["frame_every"]


def state(C, k):
    return np.load(os.path.join(C["fdir"], "u_%07d.npy" % k))


def quantities(C, k):
    """omega (4th-order central differences of u = momentum / rho, lrf_ops), T, and the heat / viscous numbers"""
    if k in C["cache"]:
        return C["cache"][k]
    u = state(C, k)
    if u.dtype != np.float64 or u.shape != tuple(C["meta"]["shape"]) or not np.all(np.isfinite(u)):
        raise RuntimeError("frame %d: dtype %s shape %s or non-finite" % (k, u.dtype, u.shape))
    wx, wy, wz = O.vorticity(u, C["meta"]["dx"], np)
    dt = C["meta"]["dt"]
    D = C["fx"].get(k, {}).get("diffusion_number")
    r_rec = None if D is None else D * C["F"].cv / (4.0 * C["cp"])
    if C["kfn"] is not None:                              # Fields.kappa = lambda(T)/(rho c_v)
        r = float(dt * np.max(C["F"].kappa(u) * C["F"].cv / C["cp"]) * C["sinv"])
    else:
        r = r_rec
    q = dict(wz=wz, wmag=np.sqrt(wx * wx + wy * wy + wz * wz), T=np.asarray(C["F"].temperature(u)), r=r, r_rec=r_rec,
             rnu=float(dt * np.max(C["mu"] / u[0]) * C["sinv"]))
    if len(C["cache"]) > 3:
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


# ------------------------------------------------------------------------------------------------ Delta t numbers
def series_r(C):
    f = C["F"].cv / (4.0 * C["cp"])
    fx = [e for e in C["meta"].get("frame_extras", []) if "diffusion_number" in e]
    return np.array([e["t"] for e in fx]), np.array([e["diffusion_number"] * f for e in fx])


def series_rnu(C):
    return (np.array([x["t"] for x in C["rows"]]),
            np.array([C["meta"]["dt"] * C["mu"] / x["rho_min"] * C["sinv"] for x in C["rows"]]))


def window_numbers(C):
    r, n = series_r(C)[1], series_rnu(C)[1]
    return (float(np.min(r)), float(np.max(r))), (float(np.min(n)), float(np.max(n)))


def footer(C, k=None):
    """the numerics line under the panels, symbols only"""
    if k is None:
        (r0, r1), _ = window_numbers(C)
        rs = (r"\in[%.3f,\,%.3f]" % (r0, r1)) if abs(r1 - r0) >= 5e-4 else "=%.3f" % r0
    else:
        rs = "=%.4f" % quantities(C, k)["r"]
    mant, ex = ("%.3e" % C["meta"]["dt"]).split("e")
    return (r"periodic cube $[0,1]^3$,   $N=64^3$,   upwind-5,   SSP-RK3,   "
            r"$\Delta t=%s\times10^{%d}$:   $r=\Delta t\,\kappa_{\max}\,\sum_i\frac{1}{\Delta x_i^2}%s$,   "
            r"$\kappa=\frac{\lambda(T)}{\rho\,c_p}$" % (mant, int(ex), rs))


def dt_caption(C, k=None):
    m = C["meta"]
    s = ("Numerics line under the panels: periodic unit cube, 64^3 cells, linear upwind-5 finite volumes, SSP-RK3 "
         "(float64) at dt = %.6g, given as the limiting (heat) number r = dt kappa_max (1/dx^2 + 1/dy^2 + 1/dz^2), "
         "kappa = lambda(T)/(rho c_p) the thermal diffusivity at its maximum over the field, lambda(T) the case's "
         "conductivity law (%s), c_p = gamma R/(gamma - 1) = %.4g, dx = dy = dz = 1/64.  Beside it, the viscous "
         "number r_nu = dt nu_max (1/dx^2 + 1/dy^2 + 1/dz^2), nu = mu/rho, mu = %g."
         % (m["dt"], C["kappa_src"], C["cp"], C["mu"]))
    if k is None:
        (r0, r1), (n0, n1) = window_numbers(C)
        s += (" Over the whole run r runs from %.4f to %.4f (every saved state) and r_nu from %.3g to %.3g (every "
              "scalar row)." % (r0, r1, n0, n1))
    else:
        q = quantities(C, k)
        s += " At this state r = %.4f and r_nu = %.3g." % (q["r"], q["rnu"])
    return s


# ------------------------------------------------------------------------------------------------ layout
H_TITLE, H_GAP, H_LINE, H_FOOT = 0.62, 0.22, 0.42, 0.62


def figure(C, body_w, body_h):
    """figure with the spec-v3 header (case name; gap; equations; gap; initial conditions) and footer (numerics);
    returns (fig, body subfigure, footer subfigure)"""
    neq, nic = len(C["eq"]), len(C["ic"])
    hh = H_TITLE + H_GAP + neq * H_LINE + H_GAP + nic * H_LINE + 0.12
    fig = plt.figure(figsize=(body_w, hh + body_h + H_FOOT), layout="constrained")
    top, body, foot = fig.subfigures(3, 1, height_ratios=[hh, body_h, H_FOOT])
    y = 1.0 - 0.08 / hh

    def put(s, h, fs, **kw):
        nonlocal y
        top.text(0.5, y, s, ha="center", va="top", fontsize=fs, transform=top.transSubfigure, **kw)
        y -= h / hh
    put(C["title"], H_TITLE, 17)
    y -= H_GAP / hh
    for s in C["eq"]:
        put(s, H_LINE, 11.5)
    y -= H_GAP / hh
    for s in C["ic"]:
        put(s, H_LINE, 11.5)
    return fig, body, foot


def put_footer(foot, s):
    foot.text(0.5, 0.45, s, ha="center", va="center", fontsize=11, transform=foot.transSubfigure)


def save_atomic(fig, path, dpi):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp%d.png" % os.getpid()
    fig.savefig(tmp, dpi=dpi)
    plt.close(fig)
    os.replace(tmp, path)


def save(fig, path, caption, dpi=DPI):
    save_atomic(fig, path, dpi)
    with open(path[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write(caption.strip() + "\n")


def draw_slice(ax, s, key, lim):
    _, hl, vl, _ = PLANES[key]
    im = ax.imshow(s.T, origin="lower", extent=(0, 1, 0, 1), interpolation="gaussian", cmap=CMAP,
                   vmin=lim[0], vmax=lim[1], aspect="equal")
    ax.set_xlabel(r"$%s$" % hl, fontsize=12)
    ax.set_ylabel(r"$%s$" % vl, fontsize=12)
    return im


def scale_of(C, q, ks):
    """one fixed colour range for a sequence over the given frames and all three mid-planes (wz symmetric, wmag from
    0, T from its min to its max)"""
    lo, hi = np.inf, -np.inf
    for k in ks:
        a = quantities(C, k)[q]
        for key in PKEYS:
            s = plane(a, key)
            lo, hi = min(lo, float(np.min(s))), max(hi, float(np.max(s)))
    if q == "wz":
        m = max(abs(lo), abs(hi))
        return [-m, m]
    if q == "wmag":
        return [0.0, hi]
    return [lo, hi]


def scale_words(q, lim, words):
    if q == "wz":
        return "seismic, symmetric about 0, +-%.4g (%s)" % (lim[1], words)
    return "seismic, from %.4g to %.4g (%s)" % (lim[0], lim[1], words)


# ------------------------------------------------------------------------------------------------ figures
def fig_slices(C, ks, q, key, lim, sw, odir):
    n = len(ks)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, body, foot = figure(C, max(3.9 * ncol + 1.4, 14.0), 3.7 * nrow + 0.3)
    axs = body.subplots(nrow, ncol, squeeze=False)
    im = None
    for i, ax in enumerate(axs.ravel()):
        if i >= n:
            ax.axis("off")
            continue
        im = draw_slice(ax, plane(quantities(C, ks[i])[q], key), key, lim)
        ax.set_title(r"$%s,\ t=%.3f$" % (PLANES[key][3], t_of(C, ks[i])), fontsize=12)
    cb = body.colorbar(im, ax=axs, shrink=0.85)
    cb.set_label(QTEX[q][0], fontsize=14)
    put_footer(foot, footer(C))
    cap = ("%s, periodic unit cube, 64^3: %s on the mid-plane %s at %d saved states between t = %.3f and t = %.3f "
           "(panel titles; each panel is one saved state, no averaging).  One fixed colour scale for all panels: %s.  "
           "Raw units.  Initial conditions (title block): %s  %s"
           % (C["title"], QTEX[q][1], plane_words(C, key), n, t_of(C, ks[0]), t_of(C, ks[-1]),
              scale_words(q, lim, sw), C["ic_words"], dt_caption(C)))
    save(fig, os.path.join(odir, "%s_%s_%s_slices.png" % (C["plain"], q, key)), cap)


def seq_dir(out, C, q, key):
    return os.path.join(out, C["plain"], "%s_%s" % (q, key))


def frame_path(out, C, q, key, k):
    return os.path.join(seq_dir(out, C, q, key), "%s_%s_%s_%04d.png" % (C["plain"], q, key, fidx(C, k)))


def comb_path(out, C, k):
    q = C["comb_q"]
    return os.path.join(out, C["plain"], "combined_%s" % q, "%s_combined_%s_%04d.png" % (C["plain"], q, fidx(C, k)))


def fig_frame(C, k, q, key, lim, path):
    fig, body, foot = figure(C, 11.5, 8.0)
    ax = body.subplots()
    im = draw_slice(ax, plane(quantities(C, k)[q], key), key, lim)
    ax.set_title(r"$%s,\ t=%.3f$" % (PLANES[key][3], t_of(C, k)), fontsize=13)
    cb = body.colorbar(im, ax=ax, shrink=0.92)
    cb.set_label(QTEX[q][0], fontsize=15)
    put_footer(foot, footer(C, k))
    save_atomic(fig, path, DPI_FRAME)


def iso_mesh(vol, level):
    """marching cubes on the periodic field (one wrap layer added so surfaces close across the faces), unit-box coords"""
    from skimage.measure import marching_cubes
    N = vol.shape[0]
    v = np.pad(vol, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    if not (np.min(v) < level < np.max(v)):
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int), np.zeros((0, 3))
    verts, faces, normals, _ = marching_cubes(v, level=level, spacing=(1.0 / N,) * 3)
    return verts + 0.5 / N, faces, normals                     # cell centres at (i + 1/2)/N


def iso_level(q, a):
    """per-state level: lo + ISO_FRAC (hi - lo) of this state's own field range (|omega|: lo = 0), so the surface never
    empties as the flow decays; the colour scale of the slices stays fixed over the sequence"""
    lo = 0.0 if q == "wmag" else float(np.min(a))
    return lo + ISO_FRAC[q] * (float(np.max(a)) - lo)


def fig_combined(C, k, lim, path, dpi=DPI_FRAME):
    q = C["comb_q"]
    a = quantities(C, k)[q]
    lev = iso_level(q, a)
    fig, body, foot = figure(C, 19.0, 6.0)
    gs = body.add_gridspec(1, 2, width_ratios=[1.0, 2.15])
    ax3 = body.add_subplot(gs[0], projection="3d")
    verts, faces, normals = iso_mesh(a, lev)
    if len(faces):
        tri = verts[faces]
        nrm = normals[faces].mean(axis=1)                  # vertex normals (field gradient), per face
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
        light = np.array([0.4, -0.5, 0.75])
        light /= np.linalg.norm(light)
        shade = 0.3 + 0.7 * np.clip(nrm @ light, 0.0, 1.0)  # skimage 'descent' normals: outward of high values
        base = np.array(plt.get_cmap(CMAP)(0.85)[:3])
        cols = np.concatenate([np.clip(shade[:, None] * base[None, :], 0, 1),
                               np.full((len(shade), 1), ISO_ALPHA)], axis=1)
        ax3.add_collection3d(Poly3DCollection(tri, facecolors=cols, edgecolors="none", linewidths=0))
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.set_zlim(0, 1)
    ax3.set_box_aspect((1, 1, 1))
    ax3.set_xlabel(r"$x$", fontsize=12)
    ax3.set_ylabel(r"$y$", fontsize=12)
    ax3.set_zlabel(r"$z$", fontsize=12)
    ax3.view_init(elev=24, azim=-58)
    ax3.set_title(r"$%s=%.3g,\ \ t=%.3f$" % (QTEX[q][0].strip("$"), lev, t_of(C, k)), fontsize=13)
    sub = gs[1].subgridspec(1, 3)
    im = None
    axs = []
    for j, key in enumerate(("x_mid", "y_mid", "z_mid")):
        ax = body.add_subplot(sub[j])
        im = draw_slice(ax, plane(a, key), key, lim)
        ax.set_title(r"$%s$" % PLANES[key][3], fontsize=13)
        axs.append(ax)
    cb = body.colorbar(im, ax=axs, shrink=0.62)
    cb.set_label(QTEX[q][0], fontsize=15)
    put_footer(foot, footer(C, k))
    save_atomic(fig, path, dpi)
    return len(faces), lev


def fig_scalars(C, odir):
    rows = C["rows"]
    t = np.array([r["t"] for r in rows])
    g = lambda n: np.array([r[n] for r in rows])  # noqa: E731
    ke = g("kinetic_energy")
    fig, body, foot = figure(C, 19.0, 9.6)
    axs = body.subplots(2, 4)
    a = axs.ravel()
    a[0].plot(t, ke)
    a[0].set_title(r"$E_k=\int\rho|\mathbf{u}|^2/2\,dV$")
    a[1].plot(t, -np.gradient(ke, t))
    a[1].set_title(r"$-dE_k/dt$")
    a[2].plot(t, g("enstrophy"))
    a[2].set_title(r"$\int|\omega|^2/2\,dV$")
    a[3].plot(t, g("max_speed"))
    a[3].set_title(r"$\max|\mathbf{u}|$")
    a[4].plot(t, g("T_min"), label=r"$\min T$")
    a[4].plot(t, g("T_max"), label=r"$\max T$")
    a[4].legend()
    a[4].set_title(r"$\min T,\ \max T$")
    a[5].plot(*series_r(C))
    a[5].set_title(r"$r=\Delta t\,\kappa_{\max}\sum_i\frac{1}{\Delta x_i^2}$")
    tn, rn = series_rnu(C)
    a[6].plot(tn, rn * 1e6)
    a[6].set_title(r"$10^6\,\Delta t\,\nu_{\max}\sum_i\frac{1}{\Delta x_i^2},\ \ \nu=\frac{\mu}{\rho}$")
    m0, e0 = rows[0]["mass"], rows[0]["total_energy"]
    a[7].semilogy(t, np.maximum(np.abs(g("mass") / m0 - 1.0), 1e-17), label=r"$|M/M_0-1|$")
    a[7].semilogy(t, np.maximum(np.abs(g("total_energy") / e0 - 1.0), 1e-17), label=r"$|\mathcal{E}/\mathcal{E}_0-1|$")
    a[7].legend()
    a[7].set_title(r"$|M/M_0-1|,\ |\mathcal{E}/\mathcal{E}_0-1|$")
    for ax in a:
        ax.set_xlabel(r"$t$")
    put_footer(foot, footer(C))
    m = C["meta"]
    cap = ("%s, periodic unit cube, 64^3, t from %.4f to %.4f, one row every %d steps (%d rows).  Panels: kinetic "
           "energy E_k (domain volume 1); its decay rate -dE_k/dt (numpy.gradient of the series); enstrophy from the "
           "velocity curl (4th-order central differences); maximum speed; minimum and maximum cell temperature; the "
           "heat number r (every saved state; the limiting Delta-t number); 10^6 x the viscous number r_nu (every "
           "scalar row, nu_max = mu/rho_min); the relative drift of total mass M and total energy E (conserved by the "
           "periodic finite-volume scheme up to roundoff; floored at 1e-17 for the log axis).  Initial conditions "
           "(title block): %s  %s" % (C["title"], t[0], t[-1], m["scalar_every"], len(rows), C["ic_words"],
                                      dt_caption(C)))
    save(fig, os.path.join(odir, "%s_scalars.png" % C["plain"]), cap)


def fig_spectra(C, ks, odir, checks):
    rowk = {r["step"]: r for r in C["rows"]}
    fig, body, foot = figure(C, 14.0, 8.0)
    ax = body.subplots()
    cols = plt.get_cmap("viridis")(np.linspace(0, 1, len(ks)))
    par = []
    for col, k in zip(cols, ks):
        kk, E = O.ke_spectrum(state(C, k))
        ax.loglog(kk[1:], np.maximum(E[1:], 1e-30), color=col, label=r"$t=%.3f$" % t_of(C, k))
        r = rowk.get(k)
        if r is not None:
            par.append(dict(step=k, sum_E=float(np.sum(E)), kinetic_energy=r["kinetic_energy"],
                            rel_diff=float(abs(np.sum(E) / r["kinetic_energy"] - 1.0))))
    ax.set_xlabel(r"$k$", fontsize=13)
    ax.set_ylabel(r"$E(k)$  of  $\sqrt{\rho}\,\mathbf{u}$", fontsize=13)
    ax.legend(fontsize=10)
    put_footer(foot, footer(C))
    checks["parseval"] = par
    cap = ("%s, periodic unit cube, 64^3: shell-summed kinetic-energy spectrum E(k) = sum over |k| in [k - 1/2, "
           "k + 1/2) of |q_hat|^2/2, q = sqrt(rho) u, q_hat = FFT(q)/N^3, at %d saved states (legend).  k is the "
           "shell wavenumber in box units (physical wavenumber 2 pi k).  sum_k E(k) equals the kinetic-energy scalar "
           "at the same step (checks.json 'parseval').  k = 0 (mean flow) omitted from the log axes; the grid's "
           "Nyquist shell is k = 32, shells above 32 are the cube's corners.  Initial conditions (title block): %s  %s"
           % (C["title"], len(ks), C["ic_words"], dt_caption(C)))
    save(fig, os.path.join(odir, "%s_spectra.png" % C["plain"]), cap)


# ------------------------------------------------------------------------------------------------ sequences
def seq_caption(C, q, key, lim, sw, ks):
    m = C["meta"]
    return ("%s, periodic unit cube, 64^3: video frames of %s on the mid-plane %s, one PNG per saved state, numbered "
            "by the saved-state index i = step / %d (t = %.6g + i x %.6g), i = %d..%d (%d frames).  FIXED colour "
            "scale over the whole sequence: %s; values beyond are clipped.  The numerics line under each frame gives "
            "the heat number r of that state.  Initial conditions (title block): %s  %s\n"
            % (C["title"], QTEX[q][1], plane_words(C, key), m["frame_every"], m["t0"], m["frame_dt"], fidx(C, ks[0]),
               fidx(C, ks[-1]), len(ks), scale_words(q, lim, sw), C["ic_words"], dt_caption(C)))


def comb_caption(C, lim, sw, ks):
    q = C["comb_q"]
    m = C["meta"]
    return ("%s, periodic unit cube, 64^3: video frames, one PNG per saved state, numbered by the saved-state index "
            "i = step / %d (t = %.6g + i x %.6g), i = %d..%d (%d frames).  Left: the isosurface of %s at the level in the "
            "panel title, lo + %.2f (hi - lo) of THAT state's own range (lo = 0 for |omega|; per state, so the surface "
            "does not vanish as the flow decays), marching cubes (skimage) on the cell-centre field "
            "with one periodic wrap layer, translucent (alpha %.2f), flat shading from one fixed light direction (the "
            "colour carries no value).  Right: %s on the three mid-planes x, y, z = %.4f (cell index %d of %d).  FIXED "
            "colour scale over the whole sequence: %s.  Raw units.  Initial conditions (title block): %s  %s\n"
            % (C["title"], m["frame_every"], m["t0"], m["frame_dt"], fidx(C, ks[0]), fidx(C, ks[-1]), len(ks),
               QTEX[q][1].split(" (")[0], ISO_FRAC[q], ISO_ALPHA, QTEX[q][1],
               (m["N"] // 2 + 0.5) / m["N"], m["N"] // 2, m["N"], scale_words(q, lim, sw), C["ic_words"],
               dt_caption(C)))


_W = {}


def _winit(run, frames, case, out, scales):
    _W.update(C=load_case(run, frames, case), out=out, scales=scales)


def _wframe(k):
    """render every missing PNG of saved state k (all sequences + combined); returns (k, n drawn, error or None)"""
    C, out, sc = _W["C"], _W["out"], _W["scales"]
    n = 0
    try:
        for q in C["seq_q"]:
            for key in PKEYS:
                p = frame_path(out, C, q, key, k)
                if not os.path.exists(p):
                    fig_frame(C, k, q, key, sc[q], p)
                    n += 1
        p = comb_path(out, C, k)
        if not os.path.exists(p):
            fig_combined(C, k, sc[C["comb_q"]], p)
            n += 1
        C["cache"].pop(k, None)
        return k, n, None
    except Exception:                                            # noqa: BLE001
        return k, n, traceback.format_exc()


def guarded(what, fn, *a):
    try:
        r = fn(*a)
        print("== plot ok: %s" % what, flush=True)
        return r
    except Exception:                                            # noqa: BLE001
        ERR.append("%s\n%s" % (what, traceback.format_exc()))
        print("== plot FAILED: %s\n%s" % (what, traceback.format_exc()), flush=True)
        return None


def dt_checks(C, ks):
    out = []
    for k in ks:
        q = quantities(C, k)
        out.append(dict(step=k, r=q["r"], r_rec=q["r_rec"], rnu=q["rnu"],
                        r_rel=None if (q["r_rec"] is None or q["r"] is None) else abs(q["r"] / q["r_rec"] - 1.0)))
    bad = [e for e in out if e["r_rel"] is None or e["r_rel"] > 1e-9]
    if bad and C["kfn"] is not None:
        raise RuntimeError("heat number from the frames differs from the run's record: %s" % bad)
    return out


def run_full(a, case):
    cdir, fd = case_dirs(a.run, a.frames, case)
    if a.wait:
        while not os.path.exists(os.path.join(cdir, "DONE.json")):
            if os.path.exists(os.path.join(cdir, "FAILED.json")):
                print("== %s: FAILED.json, skipped" % case, flush=True)
                return
            if a.stop_file and os.path.exists(a.stop_file) and not os.path.exists(os.path.join(cdir, "DONE.json")):
                print("== %s: runs finished without DONE.json, skipped" % case, flush=True)
                ERR.append("%s: no DONE.json after the runs finished" % case)
                return
            print("== %s: waiting for DONE.json  %s" % (case, time.strftime("%H:%M:%S")), flush=True)
            time.sleep(120)
    elif not os.path.exists(os.path.join(cdir, "DONE.json")):
        print("== %s: no DONE.json, skipped" % case, flush=True)
        return
    C = load_case(a.run, a.frames, case)
    ks = C["ks"]
    odir = os.path.join(a.out, C["plain"], "figures")
    os.makedirs(odir, exist_ok=True)
    sp = os.path.join(odir, "scales.json")
    probe = sorted(set(ks[::PROBE_EVERY] + [ks[-1]]))
    sw = "taken from %d probe states, every %d-th saved state and the last" % (len(probe), PROBE_EVERY)
    if os.path.exists(sp):
        with open(sp, encoding="utf-8") as fh:
            scales = json.load(fh)["scales"]
    else:
        qs = sorted(set(C["seq_q"]) | {C["comb_q"]})
        scales = {q: scale_of(C, q, probe) for q in qs}
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(dict(scales=scales, probe_steps=probe, words=sw), fh, indent=1)
    panel = sorted(set(ks[int(round(i))] for i in np.linspace(0, len(ks) - 1, N_PANELS)))
    checks = dict(case=case, frames=len(ks), panel_steps=panel, scales=scales, dt_numbers=dt_checks(C, panel))
    guarded("%s scalars" % case, fig_scalars, C, odir)
    guarded("%s spectra" % case, fig_spectra, C, panel, odir, checks)
    for q in C["seq_q"]:
        for key in PKEYS:
            guarded("%s %s %s slices" % (case, q, key), fig_slices, C, panel, q, key, scales[q], sw, odir)
            d = seq_dir(a.out, C, q, key)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "CAPTION.txt"), "w", encoding="utf-8") as fh:
                fh.write(seq_caption(C, q, key, scales[q], sw, ks))
    d = os.path.dirname(comb_path(a.out, C, ks[0]))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "CAPTION.txt"), "w", encoding="utf-8") as fh:
        fh.write(comb_caption(C, scales[C["comb_q"]], sw, ks))
    with open(os.path.join(odir, "checks.json"), "w", encoding="utf-8") as fh:
        json.dump(checks, fh, indent=1, default=str)
    t0 = time.time()
    todo = [k for k in ks]
    nd, ne = 0, 0
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    with ctx.Pool(a.workers, initializer=_winit, initargs=(a.run, a.frames, case, a.out, scales)) as pool:
        for i, (k, n, err) in enumerate(pool.imap_unordered(_wframe, todo, chunksize=1)):
            nd += n
            if err:
                ne += 1
                ERR.append("%s frame %d\n%s" % (case, k, err))
                print("== %s frame %d FAILED\n%s" % (case, k, err), flush=True)
            if (i + 1) % 50 == 0 or i + 1 == len(todo):
                print("== %s: %d / %d states, %d PNG drawn, %d errors, %.0f s" % (
                    case, i + 1, len(todo), nd, ne, time.time() - t0), flush=True)
    with open(os.path.join(a.out, C["plain"], "RENDER_DONE.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(case=case, states=len(ks), drawn=nd, errors=ne, wall_s=time.time() - t0,
                       utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), fh)


def run_samples(a, case):
    """one PNG of each type (v3 check renders) from the frames present"""
    C = load_case(a.run, a.frames, case)
    ks = C["ks"]
    odir = os.path.join(a.out, C["plain"])
    os.makedirs(odir, exist_ok=True)
    sw = "taken from the %d saved states used here; the full sequence takes it from every %d-th saved state" % (
        len(ks), PROBE_EVERY)
    qs = sorted(set(C["seq_q"]) | {C["comb_q"]})
    scales = {q: scale_of(C, q, ks) for q in qs}
    mid = ks[len(ks) // 2]
    panel = sorted(set([ks[0], mid, ks[-1]]))
    checks = dict(case=case, scales=scales, dt_numbers=dt_checks(C, ks))
    timing = {}
    t = time.time()
    guarded("%s scalars" % case, fig_scalars, C, odir)
    timing["scalars"] = time.time() - t
    t = time.time()
    guarded("%s spectra" % case, fig_spectra, C, panel, odir, checks)
    timing["spectra"] = time.time() - t
    for q in C["seq_q"]:
        t = time.time()
        guarded("%s slices" % case, fig_slices, C, panel, q, "z_mid", scales[q], sw, odir)
        timing["slices_%s" % q] = time.time() - t
        t = time.time()
        p = os.path.join(odir, "%s_%s_z_mid_%04d.png" % (C["plain"], q, fidx(C, mid)))
        guarded("%s frame" % case, fig_frame, C, mid, q, "z_mid", scales[q], p)
        timing["frame_%s" % q] = time.time() - t
        with open(p[:-4] + ".txt", "w", encoding="utf-8") as fh:
            fh.write(seq_caption(C, q, "z_mid", scales[q], sw, ks))
    for k in (mid, ks[-1]):
        t = time.time()
        p = os.path.join(odir, "%s_combined_%s_%04d.png" % (C["plain"], C["comb_q"], fidx(C, k)))
        r = guarded("%s combined" % case, fig_combined, C, k, scales[C["comb_q"]], p)
        timing["combined_%d" % k] = (time.time() - t, r)
        with open(p[:-4] + ".txt", "w", encoding="utf-8") as fh:
            fh.write(comb_caption(C, scales[C["comb_q"]], sw, ks))
    checks["timing_s"] = timing
    with open(os.path.join(odir, "%s_checks.json" % C["plain"]), "w", encoding="utf-8") as fh:
        json.dump(checks, fh, indent=1, default=str)
    print("== %s timing %s" % (case, timing), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--frames", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=("samples", "full"), default="full")
    p.add_argument("--cases", nargs="+", default=list(CASES))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--wait", action="store_true")
    p.add_argument("--stop-file", default=None, help="--wait ends when this file exists (the job's runs are over)")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for case in a.cases:
        if case not in CASES:
            ERR.append("unknown case %s" % case)
            continue
        guarded("%s %s" % (case, a.mode), run_samples if a.mode == "samples" else run_full, a, case)
    with open(os.path.join(a.out, "errors.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(ERR) if ERR else "no plot errors\n")
    return 1 if ERR else 0


if __name__ == "__main__":
    sys.exit(main())
