"""Figure style shared by every script: fonts, equation header, definitions footer, colour registry, mp4 assembly.

Conventions (agreed 2026-09-29, animplots v1.0): labels, legends and annotations are symbols and formulas only; one
colormap per field with limits fixed over the run; the header carries the governing equations and the run parameters;
the footer carries the definition of every symbol on the figure.

group_meeting_plots_v2 adaptation (2026-09-29, recorded in the report):
  * footer = the figure's own derived-symbol definitions + the runplots definitions block of the run
    (runplots.conventions.definition_items: grid, gas, conductivity law, initial condition, heat source, fronts), every
    value read from the run's own run.json (written from its case JSON).  After drawing, the symbols on the figure are
    read back (runplots.symbols) and a symbol without a definition is an ERROR (fail loud), not a warning.
  * the footer height is measured (wrapped to the figure width) and added to the figure height, so no footer line
    overlaps an axis; the figure size is fixed per animation (every frame the same pixel size).
  * heat-source runs: '+Q' in the energy equation and Q_0 in the parameter line (run.json heater.Q0).
  * mp4 at 2 fps (Sanaa 2026-09-29), frames kept.  Pilot conventions 2026-09-30: 3 fps (E); v_r colour entry (A);
    N_label override of the parameter line and several runs in the definitions (grid figures, C).
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LogNorm, Normalize

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 12,
    "axes.titlesize": 10,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.4,
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "image.interpolation": "gaussian",
})

INTERP = "gaussian"          # imshow interpolation for every 2D field and for the composed 3D renders
FPS = 4.5                    # Sanaa 2026-09-30: 3 fps still too slow -> 4.5 fps (1.5x of 3; was 2 before the pilot)
HEAD_DY = 0.19               # inch per header line
FOOT_DY = 0.20               # inch per footer line (fractions / sums included)
FOOT_FS = 7.0

# ------------------------------------------------------------------ colour registry (one colormap per field)
FIELD_CMAP = {
    "T": ("inferno", "log"),
    "rho": ("viridis", "lin"),
    "p": ("cividis", "log"),
    "M": ("plasma", "lin"),
    "theta": ("RdBu_r", "sym"),
    "S": ("gray", "lin"),
    "dr": ("RdBu_r", "sym"),        # deviation of a surface's radius from its mean (sphericity colouring)
    "vr": ("RdBu_r", "sym"),        # radial velocity (surface colouring, pilot conventions A, 2026-09-30)
}
FIELD_LABEL = {
    "T": r"$T$",
    "rho": r"$\rho$",
    "p": r"$p$",
    "M": r"$M=|\mathbf{v}|/c$",
    "theta": r"$\theta=\nabla\!\cdot\mathbf{v}$",
    "S": r"$S$",
    "dr": r"$r-\bar r$",
    "vr": r"$v_r$",
}
PAST = "#3b3f8c"             # trace colour up to the current time
FUTURE = "0.8"               # trace colour after the current time
CAT = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#999999"]   # fixed categorical order


def norm_for(field, vmin, vmax):
    """colormap and norm for a field from the registry and the run-wide limits."""
    cmap, scale = FIELD_CMAP[field]
    cmap = plt.get_cmap(cmap)
    if scale == "log":
        vmin = max(vmin, 1e-300)
        if vmax / vmin < 10.0:              # less than one decade: a log scale adds nothing, use linear
            return cmap, Normalize(vmin, vmax)
        return cmap, LogNorm(vmin, vmax)
    if scale == "sym":
        a = max(abs(vmin), abs(vmax), 1e-300)
        return cmap, Normalize(-a, a)
    return cmap, Normalize(vmin, vmax)


# ------------------------------------------------------------------ header
def eq_lines(forced=False):
    return [
        r"$\partial_t\rho+\nabla\!\cdot(\rho\mathbf{v})=0,\qquad \partial_t(\rho\mathbf{v})+\nabla\!\cdot(\rho\mathbf{v}\otimes\mathbf{v}+p\mathbf{I})=\nabla\!\cdot\boldsymbol{\tau}$",
        r"$\partial_tE+\nabla\!\cdot((E+p)\mathbf{v})=\nabla\!\cdot(\boldsymbol{\tau}\mathbf{v})+\nabla\!\cdot(\kappa(T)\nabla T)"
        + (r"+Q" if forced else "") +
        r",\quad p=(\gamma-1)(E-\frac{1}{2}\rho|\mathbf{v}|^2),\quad T=p/(\rho R)$",
    ]


def _fmt(x):
    """number -> compact LaTeX (10^{-3} style for small/large values)."""
    if x == 0:
        return "0"
    ax = abs(x)
    if 1e-3 <= ax < 1e4:
        return "%.4g" % x
    e = int(np.floor(np.log10(ax)))
    m = x / 10 ** e
    if abs(abs(m) - 1) < 1e-9:
        return (r"-" if m < 0 else "") + r"10^{%d}" % e
    return r"%.3g\cdot10^{%d}" % (m, e)


def params_line(run, t=None):
    """third header line from run.json: gamma, kappa law, mu, T0, (Q0), N, t."""
    g = run.get("gamma", 5 / 3)
    gtxt = r"5/3" if abs(g - 5 / 3) < 1e-6 else _fmt(g)
    k0 = run.get("kappa0", 0.0)
    b = run.get("kappa_exponent", 3)
    if k0 == 0:
        ktxt = r"\kappa=0"
    elif b == 0:
        ktxt = r"\kappa=%s" % _fmt(k0)
    elif b == 1:
        ktxt = r"\kappa=%s\,T" % _fmt(k0)
    else:
        ktxt = r"\kappa=%s\,T^{%s}" % (_fmt(k0), _fmt(b))
    parts = [r"\gamma=%s" % gtxt, ktxt, r"\mu=%s" % _fmt(run.get("mu", 0.0))]
    if run.get("T0", 1.0) != 1.0:
        parts.append(r"T_0=%s" % _fmt(run["T0"]))
    if run.get("Q0") is not None:
        parts.append(r"Q_0=%s" % _fmt(run["Q0"]))
    if run.get("N_label"):                                   # figures that show several grids (pilot 2026-09-30)
        parts.append(run["N_label"])
    else:
        parts.append(r"N=%d^{3}" % int(run.get("N", 0)))
    if t is not None:
        parts.append(r"t=%.3f" % t)
    return "$" + r",\ ".join(parts) + "$"


N_HEAD = 3


def head_h():
    return N_HEAD * HEAD_DY + 0.12


def foot_h(n_lines):
    return n_lines * FOOT_DY + 0.12


def add_header(fig, run, t=None, fs=8.5):
    lines = eq_lines(run.get("forced", False)) + [params_line(run, t)]
    H = fig.get_size_inches()[1]
    for i, ln in enumerate(lines):
        fig.text(0.5, 1 - 0.06 / H - i * HEAD_DY / H, ln, ha="center", va="top", fontsize=fs)
    return len(lines)


def add_footer(fig, lines, fs=FOOT_FS):
    H = fig.get_size_inches()[1]
    n = len(lines)
    for i, ln in enumerate(lines):
        fig.text(0.5, (0.06 + (n - 1 - i) * FOOT_DY) / H, ln, ha="center", va="bottom", fontsize=fs, gid="definitions")


def layout(fig, n_foot):
    """constrained layout inside the area left free by the header and footer (inch-based)."""
    H = fig.get_size_inches()[1]
    top = 1 - head_h() / H
    bot = foot_h(n_foot) / H
    fig.set_layout_engine("constrained")
    fig.get_layout_engine().set(rect=(0, bot, 1, top - bot), w_pad=0.04, h_pad=0.04)


# ------------------------------------------------------------------ definitions footer
def _rp():
    """the runplots package (PYTHONPATH=tools on ORCD)."""
    from runplots import conventions as C
    from runplots.symbols import symbols, symbols_of
    return C, symbols, symbols_of


def figure_texts(fig):
    out = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_gid() == "definitions" or not t.get_visible():
            continue
        s = t.get_text()
        if s and s.strip():
            out.append(s)
    return out


def _wrap(items, width_px, fs, fig_w_in, sep=r",\quad "):
    """join $..$ items into lines no wider than width_px (measured with a scratch figure)."""
    f = plt.figure(figsize=(fig_w_in, 2))
    r = f.canvas.get_renderer()

    def w(s):
        t = f.text(0, 0, s, fontsize=fs)
        x = t.get_window_extent(r).width
        t.remove()
        return x
    lines, cur = [], ""
    for s in items:
        pure = lambda x: x.startswith("$") and x.endswith("$") and x.count("$") == 2
        if not cur:
            cand = s
        elif pure(cur) and pure(s):
            cand = cur[:-1] + sep + s[1:]                     # merge "$a$" + "$b$" -> "$a,\quad b$"
        else:                                                 # items with words (pilot 2026-09-30): plain separator
            cand = cur + ",    " + s
        if cur and w(cand) > width_px:
            lines.append(cur); cur = s
        else:
            cur = cand
    if cur:
        lines.append(cur)
    plt.close(f)
    return lines


def definitions(fig, run, own, drop=(), fs=FOOT_FS, rps=None):
    """wrapped footer lines for a fully drawn figure without footer: `own` = the figure's own definition items
    ($...$ strings, first), then the runplots definitions of every other symbol on the figure (values from run.json).
    `drop` = symbols the figure owns (their runplots meaning differs: M mass, theta KH thickness, Omega enstrophy, ...).
    Raises if a symbol on the figure stays undefined."""
    C, symbols, symbols_of = _rp()
    fig.canvas.draw()
    texts = figure_texts(fig)
    syms = symbols_of(texts)
    rp_syms = set(syms) - set(drop)
    new, old = C.definition_items(rps if rps is not None else [run["rp"]], rp_syms, texts=texts)
    items = []
    for s in list(own) + list(new) + list(old):
        if s not in items:
            items.append(s)
    W = fig.get_size_inches()[0]
    lines = _wrap(items, 0.96 * W * fig.dpi, fs, W)
    undefined = sorted(syms - symbols("\n".join(lines)))
    if undefined:
        raise RuntimeError(f"symbols without a definition on the figure: {undefined}")
    return lines, dict(symbols=sorted(syms), definitions=lines, texts=texts)


# ------------------------------------------------------------------ traces with a moving marker
def trace(ax, t, y, tcur, ylabel, log=False):
    """whole history light, past dark, open marker at the current time, dotted vertical line."""
    t = np.asarray(t, dtype=float); y = np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    if log:
        ok &= y > 0
    ax.plot(t[ok], y[ok], color=FUTURE, lw=1.6)
    m = ok & (t <= tcur + 1e-12)
    ax.plot(t[m], y[m], color=PAST, lw=1.6)
    if ok.sum() > 1 and t[ok].min() <= tcur <= t[ok].max():
        yc = np.interp(tcur, t[ok], y[ok])
        ax.plot([tcur], [yc], "o", mfc="white", mec=PAST, ms=6, zorder=5)
    ax.axvline(tcur, color="0.6", ls=":", lw=0.8)
    if log:
        ax.set_yscale("log")
        yy = y[ok]
        if yy.size and yy.max() / yy.min() >= 100.0:         # two or more decades: label the decades only
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        else:                                                # under two decades: labels on the minor ticks too
            ax.yaxis.set_minor_formatter(matplotlib.ticker.LogFormatterSciNotation(labelOnlyBase=False, minor_thresholds=(2, 1.5)))
    ax.set_ylabel(ylabel)


# ------------------------------------------------------------------ files
def save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def ffmpeg_bin():
    b = shutil.which("ffmpeg")
    if b is None:
        cand = os.path.join(os.path.dirname(sys.executable), "ffmpeg")
        b = cand if os.path.exists(cand) else None
    return b


def assemble_mp4(frame_dir, pattern, out_path, fps=FPS):
    """frames -> H.264 mp4 with ffmpeg (even dimensions enforced); the PNG frames are kept.  Fails loud."""
    b = ffmpeg_bin()
    if b is None:
        raise RuntimeError("ffmpeg not found")
    cmd = [b, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(frame_dir, pattern),
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path]
    subprocess.run(cmd, check=True)
    return out_path


def json_dir(out):
    d = os.path.join(out, "json")
    os.makedirs(d, exist_ok=True)
    return d
