"""Convergence plots (Sanaa request 2026-09-28): shared helpers.

Everything here READS the archived runs / E3 results (read-only inputs) and WRITES only below
experiments/convergence_plots/ (guarded by out_dir()).  Figures reuse the runplots conventions: header = governing
equations + common parameters, definitions block at the bottom right (conventions.finalize / definition_items, values
from each run's own run.json), math-only labels, fixed colours, sidecar JSON with exactly the arrays plotted.
An undefined symbol on a figure is an ERROR (not a warning).
"""
import csv
import json
import math
import os
import sys
import warnings

sys.dont_write_bytecode = True                       # never drop __pycache__ into read-only run code dirs
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.environ.get("CONV_BASE", os.path.expanduser("~/Stable_implicit_ML_augmented_time_integration_scheme"))
sys.path.insert(0, os.path.join(BASE, "tools"))
from runplots import conventions as C               # noqa: E402
from runplots import figures as FIG                 # noqa: E402
from runplots.loaders import Run                    # noqa: E402
from runplots.symbols import symbols, symbols_of    # noqa: E402

warnings.filterwarnings("error", message="symbols without a definition")

EXP = os.path.join(BASE, "experiments")
OUT = os.path.join(EXP, "convergence_plots")
P1F, P2F, P3F = "P1_hotspots_thermal_wave", "P2_point_explosion", "P3_physics_variety"

# fixed colours (Okabe-Ito order), one per plotted quantity slot / field / population
QCOL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
FIELD_COL = {"rho": "#0072B2", "mom": "#009E73", "E": "#D55E00"}
POP_COL = {"core": "#c0392b", "shell": "#7f8c8d", "ambient": "#2e86c1", "full": "#222222", "hot": "#882255",
           "rest": "#44AA99", "front": "#e67e22", "shock": "#332288", "between": "#27ae60"}
BAND_KW = dict(color="0.85", zorder=0, lw=0)


def run_dir(fam, case, run):
    return os.path.join(EXP, fam, "cases", case, "runs", run)


def out_dir(*parts):
    p = os.path.abspath(os.path.join(OUT, *parts))
    if not p.startswith(os.path.abspath(OUT) + os.sep):
        raise RuntimeError(f"refusing to write outside {OUT}: {p}")
    return p


def plot_paths(*parts):
    root = out_dir(*parts)
    P = C.plot_paths(root)
    for d in (P.png, P.pdf, P.json):
        os.makedirs(d, exist_ok=True)
    return P


def read_csv_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fnum(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x


def col(rows, key):
    return np.array([fnum(r[key]) for r in rows], dtype=float)


def pair_nearest(ta, tb, tol):
    """indices (i, j) pairing every ta[i] with the nearest tb[j] when |tb[j] - ta[i]| <= tol (compare_centre.py
    diag_merge rule, tol 2e-3; compare_grid.py uses 0.1 save_dt)"""
    out = []
    tb = np.asarray(tb, dtype=float)
    for i, t in enumerate(ta):
        j = int(np.argmin(np.abs(tb - t)))
        if abs(tb[j] - t) <= tol:
            out.append((i, j))
    return out


def reldiff(qf, qc):
    """eps_q = |q_f - q_c| / |q_f| (NaN where q_f = 0 or either is undefined)"""
    qf = np.asarray(qf, dtype=float); qc = np.asarray(qc, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.abs(qf - qc) / np.abs(qf)
    e[~np.isfinite(e)] = np.nan
    return e


def header_text(runs, forced=None):
    forced = any(C.is_forced(r.params) for r in runs) if forced is None else forced
    return C.eq_lines(forced) + "\n" + FIG._grid_par_line(runs)


def save(fig, P, stem, data, runs, extra_defs=()):
    """runplots save (definitions block from the runs' run.json + extra_defs); FAILS on an undefined symbol"""
    C.save(fig, P, stem, data=data, runs=runs, extra_defs=tuple(extra_defs))
    js = json.load(open(os.path.join(P.json, stem + ".json")))
    if js.get("undefined"):
        raise RuntimeError(f"{stem}: undefined symbols {js['undefined']}")
    return os.path.join(P.png, stem + ".png")


def save_custom(fig, P, stem, data, items, fontsize=6.0, pad_pt=5.0):
    """the runplots finalize layout with a caller-built definitions list (runs without run.json: E3 T1 = the E1 HIT
    case); every symbol on the figure must occur in the block"""
    fig.canvas.draw()
    texts = C.figure_texts(fig)
    syms = symbols_of(texts)
    r = fig.canvas.get_renderer()
    boxes = [b for b in (a.get_tightbbox(r) for a in fig.axes if a.get_visible()) if b is not None]
    x0 = min(b.x0 for b in boxes); x1 = max(b.x1 for b in boxes); y0 = min(b.y0 for b in boxes)
    width = max(x1 - x0, 0.6 * fig.bbox.width)
    lines = C._wrap(fig, r, list(items), width, fontsize) + C._wrap(fig, r, list(C.DEFS_ITEMS), width, fontsize)
    text = "\n".join(lines)
    wmax = max(C._textw(fig, r, ln, fontsize) for ln in lines)
    inv = fig.transFigure.inverted(); y = y0 - pad_pt * fig.dpi / 72.0; gap = 0.35 * fontsize * fig.dpi / 72.0
    for ln in lines:
        xf, yf = inv.transform((x1 - wmax, y))
        tt = fig.text(xf, yf, ln, ha="left", va="top", fontsize=fontsize, gid=C.DEFS_GID)
        y -= tt.get_window_extent(r).height + gap
    undefined = sorted(syms - symbols(text))
    if undefined:
        raise RuntimeError(f"{stem}: undefined symbols {undefined}")
    fig.savefig(os.path.join(P.png, stem + ".png"), bbox_inches="tight", pad_inches=0.03, dpi=300)
    fig.savefig(os.path.join(P.pdf, stem + ".pdf"), bbox_inches="tight", pad_inches=0.03)
    d = dict(data); d.update(symbols=sorted(syms), texts=texts, definitions=text, undefined=undefined)
    with open(os.path.join(P.json, stem + ".json"), "w") as fh:
        json.dump(C._jsonable(d), fh, allow_nan=False)
    plt.close(fig)
    return os.path.join(P.png, stem + ".png")


def check_equal(tag, plotted, source, rtol=1e-12, log=None):
    """L003: every plotted value equals its source value (NaN where the source is NaN)"""
    a = np.asarray(plotted, dtype=float); b = np.asarray(source, dtype=float)
    if a.shape != b.shape:
        raise AssertionError(f"{tag}: shape {a.shape} vs {b.shape}")
    fa, fb = np.isfinite(a), np.isfinite(b)
    if not np.array_equal(fa, fb):
        raise AssertionError(f"{tag}: finite masks differ")
    if fa.any():
        err = np.max(np.abs(a[fa] - b[fa]) / np.maximum(np.abs(b[fa]), 1e-300))
        if err > rtol:
            raise AssertionError(f"{tag}: max rel diff {err:.3e} > {rtol}")
    else:
        err = 0.0
    rec = dict(check=tag, n=int(a.size), n_finite=int(fa.sum()), max_rel_diff=float(err), rtol=rtol, status="PASS")
    if log is not None:
        log.append(rec)
    return rec
