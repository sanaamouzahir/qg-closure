"""Plotting conventions shared by every figure and animation frame (approved 2026-09-24).

Rules: math-only labels and legends, no verdict words, no ours/theirs; every figure carries the governing equations and the
run parameters in the header; figures that use c, v, lambda_ac, lambda_diff carry their definitions in a footer; fixed
categorical colours per lane; grids by line style; one colormap per field; fixed colour limits over a whole run.
"""
import json, os, re, warnings
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from .paths import plot_paths, run_plots, family_plots, figure_file          # the one layout definition (layout v2)

# ---- style ------------------------------------------------------------------------------------------------------
RC = {
    "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 8, "legend.fontsize": 7.0,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 4,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "legend.frameon": False, "legend.handlelength": 2.6, "axes.grid": False,
    "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "axes.unicode_minus": False,
}
def apply_style():
    plt.rcParams.update(RC)

# ---- colours ------------------------------------------------------------------------------------------------------
# Slots 0-5 are the original six (Okabe-Ito without black/yellow) and keep their lanes (S, C03, C3, G125, K1, K0), so
# figures made before the extension stay comparable.  Slots 6-23 were chosen by greedy max-min CIELAB distance from the
# Okabe-Ito / Tol / tab20(b,c) pool (L* in [25, 82], chroma >= 20, so no near-white, near-black or grey: black and grey
# are the exact/reference line colours), objective min(dE_normal, 2 dE_deutan/protan) with Machado-2009 CVD simulation.
# Recomputed by tools/check_palette.py (reads LANE_COLORS/LANE_SLOT from this file; simulated colours quantized to 8 bits):
# min pairwise dE76 over all 24 slots 18.1 (normal) / 7.7 (deutan/protan); over the 17 P2 colours in use 23.2 / 11.9.
LANE_COLORS = [
    "#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9",      # 0-5  original six
    "#B5CF6B", "#843C39", "#1A85FF", "#8C6D31", "#EE6677", "#393B79",      # 6-11
    "#C5B0D5", "#882255", "#BD9E39", "#D62728", "#FFAABB", "#D41159",      # 12-17
    "#5D3A9B", "#EE8866", "#7B4173", "#6B6ECF", "#CE6DBD", "#994F00",      # 18-23 (18-23 spare for new lanes)
]
# fixed lane -> slot table: every known lane has an explicit entry, so a colour never depends on which runs are passed.
# P1 lanes k0 / 10k0 keep the colours they had before the extension (slots 4 / 5); P1 and P2 are never co-plotted,
# and family() asserts that no two base lanes of one family share a colour.
LANE_SLOT = {
    "S": 0, "C03": 1, "C3": 2, "G125": 3, "K1": 4, "K0": 5,
    "C30": 6, "K1_30": 7, "C3_T0": 8, "C3_g125_b3": 9, "C03_mu1em6": 10, "C3_mu1em6": 11,
    "C3_long": 12, "C3_g125": 13, "C3_g140": 14, "Q1": 15, "Q10": 16,
    "k0": 4, "10k0": 5,
}
LANE_ORDER = list(LANE_SLOT)                                          # kept for callers that list the known lanes
N_FIXED_SLOTS = 17                                                    # unknown lanes take slots 17, 18, ... in order met
_GRID_SUFFIX = re.compile(r"_(32|64|128|256)$")                      # the GRID_LS resolutions; K1_30 / C30 are not grids

def base_lane(lane):
    """colour lane of a run: a grid-resolution variant `<X>_<N>` (N in GRID_LS) is the same physics as <X> and shares its
    colour (the line style tells the grids apart).  Grid variants were run at the mu = 1e-6 default, so when <X> also
    exists as the renamed `<X>_mu1em6` lane (C3 -> C3_mu1em6; C3 itself is the original-mu run), the variant maps there."""
    m = _GRID_SUFFIX.search(lane)
    if not m: return lane
    b = lane[:m.start()]
    return b + "_mu1em6" if (b + "_mu1em6") in LANE_SLOT else b

def lane_color(lane, registry=None):
    """fixed assignment via LANE_SLOT on the base lane; unknown lanes are appended once to `registry` (default: a module
    registry) and take the spare slots; past slot 23 colours repeat, with a warning."""
    b = base_lane(lane)
    if b in LANE_SLOT: return LANE_COLORS[LANE_SLOT[b]]
    reg = registry if registry is not None else _EXTRA
    if b not in reg: reg.append(b)
    slot = N_FIXED_SLOTS + reg.index(b)
    if slot >= len(LANE_COLORS):
        warnings.warn(f"lane {b!r}: palette exhausted, colour repeats -- add a slot to LANE_COLORS/LANE_SLOT")
    return LANE_COLORS[slot % len(LANE_COLORS)]
_EXTRA = []

def grid_ls(N):
    return GRID_LS.get(int(N), "-")
GRID_LS = {32: ":", 64: "-", 128: "--", 256: "-."}
EXACT_KW = dict(color="black", ls="--", lw=0.9)
REF_KW = dict(color="0.5", ls=":", lw=0.6)

# ---- fields: symbol, colormap, scale ---------------------------------------------------------------------------------
FIELDS = {
    "T":    dict(label=r"$T$",                 cmap="magma",   log=True),
    "rho":  dict(label=r"$\rho$",              cmap="viridis", log=False),
    "p":    dict(label=r"$p$",                 cmap="cividis", log=True),
    "mach": dict(label=r"$|\mathbf{v}|/c$",    cmap="inferno", log=False),
    "vr":   dict(label=r"$v_r$",               cmap="RdBu_r",  log=False, diverging=True),
}
# interpolation of every field heat-map (imshow of a slice: slice figures, sequence figures, the 2D animation frames).
# Standing rule, user order 2026-09-25: interpolation='gaussian' for all field canvases.  The ONE definition (L009);
# figures.py and frames.py pass it, and the sidecars record the value read back from the drawn AxesImage (L008).
# tools/check_plots.py FAILs any slice/sequence/frame2d sidecar that does not record 'gaussian'.
# Display only: the sidecar arrays, the colour norm and its limits are unchanged by it.
FIELD_INTERPOLATION = "gaussian"

def norm_for(name, vmin, vmax):
    f = FIELDS[name]
    if f.get("diverging"):
        m = max(abs(vmin), abs(vmax)); return Normalize(-m, m)
    if f["log"]:
        vmin = max(vmin, vmax * 1e-6, 1e-300); return LogNorm(vmin, vmax)
    return Normalize(vmin, vmax)

# ---- header and footer ---------------------------------------------------------------------------------------------
EQ_LINES = (r"$\partial_t\rho+\nabla\!\cdot(\rho\mathbf{v})=0,\quad "
            r"\partial_t(\rho\mathbf{v})+\nabla\!\cdot(\rho\mathbf{v}\otimes\mathbf{v}+p\mathbf{I})=\nabla\!\cdot\boldsymbol{\tau}$" "\n"
            r"$\partial_tE+\nabla\!\cdot((E+p)\mathbf{v})=\nabla\!\cdot(\boldsymbol{\tau}\mathbf{v})+\nabla\!\cdot(\kappa(T)\nabla T),\quad "
            r"p=(\gamma-1)(E-\frac{1}{2}\rho|\mathbf{v}|^{2}),\ T=p/(\rho R)$")
DEFS = (r"$c=\sqrt{\gamma p/\rho},\quad \mathbf{v}=(\rho\mathbf{v})/\rho,\quad "
        r"\lambda_{\mathrm{ac}}=3\max(|\mathbf{v}|+c)/\Delta x,\quad \lambda_{\mathrm{diff}}=12\max[\kappa(T)/(\rho c_v)]/\Delta x^{2}$")

def _fmt(v):
    if isinstance(v, str): return v
    for num, den in ((5, 3), (4, 3), (7, 5)):
        if abs(float(v) - num / den) < 1e-9: return f"{num}/{den}"
    if isinstance(v, (int, np.integer)): return str(int(v))
    v = float(v)
    if v == 0: return "0"
    if 1e-2 <= abs(v) < 1e3:
        s = f"{v:.4g}"; return s
    m, e = f"{v:.2e}".split("e"); m = m.rstrip("0").rstrip("."); e = int(e)
    return (rf"{m}\cdot10^{{{e}}}" if m not in ("1", "1.0") else rf"10^{{{e}}}")

def kappa_line(params):
    """the conductivity law of the run, in symbols"""
    b = params.get("kappa_exponent", 3)
    k0 = params.get("kappa0", 0.0)
    if k0 == 0: return r"\kappa=0"
    if b == 0: return rf"\kappa={_fmt(k0)}"
    if b == 1: return rf"\kappa={_fmt(k0)}\,T"
    return rf"\kappa={_fmt(k0)}\,T^{{{_fmt(b)}}}"

def q_power_term(params):
    """discrete heat-source power sum(Q dV) from run.json (0 when the key is absent)"""
    return rf"$\sum Q\,\Delta V={_fmt(float(params.get('Q_power') or 0.0))}$"

def par_line(params, t=None, extra=None):
    parts = [rf"$\gamma={_fmt(params['gamma'])}$", rf"${kappa_line(params)}$", rf"$\mu={_fmt(params['mu'])}$"]
    if "T0" in params and params["T0"] not in (None, 1.0): parts.append(rf"$T_0={_fmt(params['T0'])}$")
    if params.get("Q_power"): parts.append(q_power_term(params))          # heat-source lanes only (absent/0 = unforced)
    parts.append(rf"$N={int(params['N'])}^{{3}}$")
    if extra: parts += list(extra)
    if t is not None: parts.append(rf"$t={t:.2f}$")
    return ",  ".join(parts)

def header(fig_or_ax, params, t=None, extra=None, fontsize=7, sup=False):
    text = EQ_LINES + "\n" + par_line(params, t, extra)
    if sup: fig_or_ax.suptitle(text, fontsize=fontsize)
    else:   fig_or_ax.set_title(text, fontsize=fontsize, pad=6)

def footer(fig, y=-0.02, fontsize=6.5):
    fig.text(0.5, y, DEFS, ha="center", va="top", fontsize=fontsize)

# ---- saving ---------------------------------------------------------------------------------------------------------
def save(fig, P, stem, data=None, pdf=True, dpi=300, pad=0.03):
    """P = a paths.PlotPaths; writes png/<stem>.png (+ pdf/<stem>.pdf) and json/<stem>.json with exactly the arrays plotted."""
    for d in (P.png, P.pdf, P.json): os.makedirs(d, exist_ok=True)
    fig.savefig(figure_file(P, stem, "png"), bbox_inches="tight", pad_inches=pad, dpi=dpi)
    if pdf: fig.savefig(figure_file(P, stem, "pdf"), bbox_inches="tight", pad_inches=pad)
    if data is not None:
        with open(figure_file(P, stem, "json"), "w") as fh:
            json.dump(_jsonable(data), fh, allow_nan=False)      # NaN/inf are written as null (L016), never as numbers
    plt.close(fig)

def _jsonable(d):
    if isinstance(d, dict): return {k: _jsonable(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)): return [_jsonable(v) for v in d]
    if isinstance(d, np.ndarray): return _jsonable(d.tolist()) if d.dtype.kind == "f" or d.dtype == object else d.tolist()
    if isinstance(d, (np.generic,)): return _jsonable(d.item())
    if isinstance(d, float) and not np.isfinite(d): return None
    return d
