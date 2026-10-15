"""Figure style for the v3 videos: phone-readable text, one big title per panel, fixed colour limits, a moving dot on
the one curve, variable frame durations (slow where the field changes fast), mp4 through ffmpeg's concat demuxer.

Conventions (Sanaa standing rules + the 2026-10 review):
  * imshow interpolation 'gaussian', equal spatial aspect, raw (nondimensional) units, limits fixed over the run,
    diverging maps centred at zero for signed fields;
  * on the canvas: case name, field title, slice label, time, colourbar label; equations and parameters go to the
    technical slide; no provenance text.
"""
import os
import shutil
import subprocess
import traceback

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 15,
    "axes.titlesize": 20,
    "axes.titleweight": "bold",
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "axes.linewidth": 1.0,
    "lines.linewidth": 2.4,
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "image.interpolation": "gaussian",
    "figure.facecolor": "white",
})

INTERP = "gaussian"
DPI = 150
PORTRAIT = (7.2, 12.8)        # 1080 x 1920 px at 150 dpi (phone, 9:16)
LANDSCAPE = (12.8, 7.2)       # 1920 x 1080 px (slides, 16:9)
SQUARE = (7.2, 8.4)           # 1080 x 1260 px
PAST = "#1f3b73"
FUTURE = "0.78"

CMAP = {"T": "inferno", "rho": "viridis", "M": "plasma", "S": "gray", "wz": "RdBu_r", "wmag": "magma",
        "theta": "RdBu_r"}
TITLE = {"T": "Temperature", "rho": "Density", "M": "Mach number", "S": "Numerical schlieren",
         "wz": "Vorticity (spin about z)", "wmag": "Vorticity magnitude", "theta": "Divergence"}
CBLABEL = {"T": "temperature  $T$  (nondimensional)",
           "rho": r"density  $\rho$  (nondimensional)",
           "M": r"Mach number  $|\mathbf{v}|/c$",
           "S": "density-gradient visualization\n(dark = steep density change)",
           "wz": r"$\omega_z$  (nondimensional; spin about the z axis: red > 0, blue < 0)",
           "wmag": r"$|\boldsymbol{\omega}|$  (nondimensional)",
           "theta": r"$\nabla\cdot\mathbf{v}$  (nondimensional)"}


def norm_of(kind, lo, hi, log=False):
    if kind == "wz" or kind == "theta":
        a = max(abs(lo), abs(hi), 1e-300)
        return TwoSlopeNorm(vcenter=0.0, vmin=-a, vmax=a)
    if log:
        return LogNorm(max(lo, 1e-300), hi)
    return Normalize(lo, hi)


def nice_log_ticks(lo, hi):
    """a few clean ticks on a log axis: 1-2-5 values inside [lo, hi], at most 5"""
    out = []
    for e in range(int(np.floor(np.log10(lo))) - 1, int(np.ceil(np.log10(hi))) + 1):
        for m in (1, 2, 5):
            v = m * 10.0 ** e
            if lo <= v <= hi:
                out.append(v)
    while len(out) > 5:
        out = out[::2]
    return out


def fmt_tick(v):
    return ("%g" % v)


def colorbar(fig, mappable, cax, label, orientation="horizontal", log=False, nticks=4):
    cb = fig.colorbar(mappable, cax=cax, orientation=orientation)
    if log:
        n = mappable.norm
        ticks = nice_log_ticks(n.vmin, n.vmax)
        cb.set_ticks(ticks)
        cb.set_ticklabels([fmt_tick(v) for v in ticks])
        cb.ax.minorticks_off()
        label = label + "   (log scale)"
    else:
        loc = mticker.MaxNLocator(nbins=nticks)
        cb.locator = loc
        cb.update_ticks()
    cb.set_label(label, fontsize=13)
    cb.ax.tick_params(labelsize=12)
    return cb


def field_panel(ax, img, extent, cmap, norm, title=None, subtitle=None, xlabel=None, ylabel=None, title_size=19,
                show_ticks=True):
    im = ax.imshow(img, origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation=INTERP, aspect="equal")
    if title:
        ax.set_title(title + ("\n" if subtitle else ""), fontsize=title_size, fontweight="bold", pad=4, loc="left")
    if subtitle:
        ax.text(0.0, 1.012, subtitle, transform=ax.transAxes, fontsize=14, ha="left", va="bottom", color="0.25")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if show_ticks:
        ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(3))
    else:
        ax.set_xticks([]); ax.set_yticks([])
    return im


def slice_label(plane, coord):
    """'XY slice · z/L = 0.496'"""
    normal = {"XY": "z", "XZ": "y", "YZ": "x"}[plane]
    return "%s slice · %s/L = %.3f" % (plane, normal, coord)


def header(fig, case, t, y_in=0.30, x=0.04, size=24, tsize=18):
    H = fig.get_size_inches()[1]
    fig.text(x, 1 - 0.18 / H, case, fontsize=size, fontweight="bold", ha="left", va="top")
    fig.text(x, 1 - (0.18 + 0.48) / H, r"time  $t\,c_0/L$ = %.3f" % t, fontsize=tsize, ha="left", va="top", color="0.2")


def curve(ax, t, y, tcur, ylabel, log=False, title=None, ylim=None):
    t = np.asarray(t, dtype=float); y = np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    if log:
        ok &= y > 0
    ax.plot(t[ok], y[ok], color=FUTURE, lw=2.4)
    m = ok & (t <= tcur + 1e-12)
    ax.plot(t[m], y[m], color=PAST, lw=2.6)
    if ok.sum() > 1 and t[ok].min() <= tcur <= t[ok].max():
        yc = np.interp(tcur, t[ok], y[ok])
        ax.plot([tcur], [yc], "o", mfc="white", mec=PAST, mew=2.4, ms=11, zorder=5)
    if log:
        ax.set_yscale("log")
        yy = y[ok]
        if yy.size:
            ticks = nice_log_ticks(yy.min(), yy.max())
            if len(ticks) >= 2:
                ax.set_yticks(ticks); ax.set_yticklabels([fmt_tick(v) for v in ticks])
            ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ylabel = ylabel + "  (log scale)"
    else:
        ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.set_xlabel(r"time  $t\,c_0/L$")
    ax.set_ylabel(ylabel, fontsize=14)
    if title:
        ax.set_title(title, fontsize=17, loc="left", fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ------------------------------------------------------------------ timing
def durations(activity, d_min=0.10, d_max=0.55, hold_first=2.5, hold_last=1.5, gamma=0.8):
    """seconds per output frame: frames whose field changes fast (key events) are shown longer, quiet stretches are
    shortened.  activity[i] = relative change of the case's reference field between outputs i-1 and i (activity[0]
    is ignored); the first frame is held hold_first s (opening orientation: arrows), the last hold_last s."""
    a = np.asarray(activity, dtype=float).copy()
    n = len(a)
    if n == 0:
        return []
    a[~np.isfinite(a)] = 0.0
    a[0] = 0.0
    top = a[1:].max() if n > 1 else 0.0
    r = (a / top) ** gamma if top > 0 else np.zeros(n)
    d = d_min + (d_max - d_min) * r
    d[0] = hold_first
    if n > 1:
        d[-1] = max(d[-1], hold_last)
    return [float(v) for v in d]


def ffmpeg_bin():
    b = shutil.which("ffmpeg")
    if b:
        return b
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def assemble(frame_paths, durs, out_path, list_path, fps=30):
    """PNG frames with per-frame durations (s) -> H.264 mp4 (yuv420p, even size, constant 30 fps by duplication).
    list_path: where the concat list is written (kept as the timing record; not next to the mp4s)"""
    b = ffmpeg_bin()
    if b is None:
        raise RuntimeError("ffmpeg not found")
    os.makedirs(os.path.dirname(list_path) or ".", exist_ok=True)
    lst = list_path
    with open(lst, "w") as fh:
        for p, d in zip(frame_paths, durs):
            fh.write("file '%s'\nduration %.4f\n" % (os.path.abspath(p).replace("\\", "/"), d))
        fh.write("file '%s'\n" % os.path.abspath(frame_paths[-1]).replace("\\", "/"))     # concat demuxer: last entry
    cmd = [b, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
           "-vf", "fps=%d,scale=trunc(iw/2)*2:trunc(ih/2)*2" % fps, "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "20", "-movflags", "+faststart", out_path]
    subprocess.run(cmd, check=True)
    return out_path


def save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def autocrop(img, pad=8, white=250):
    m = (img[..., :3] < white).any(axis=2)
    rows = np.where(m.any(axis=1))[0]; cols = np.where(m.any(axis=0))[0]
    if len(rows) == 0:
        return img
    return img[max(rows[0] - pad, 0):min(rows[-1] + pad, img.shape[0]), max(cols[0] - pad, 0):min(cols[-1] + pad, img.shape[1])]


def guard(name, errors, fn, *a, **k):
    """run fn; on an exception record the traceback under errors[name] and return None (one failed product never
    stops the others)"""
    try:
        return fn(*a, **k)
    except Exception:
        errors[name] = traceback.format_exc()
        print("FAILED %s: %s" % (name, errors[name]), flush=True)
        return None
