"""Plotting conventions shared by every figure and animation frame (approved 2026-09-24).

Rules: math-only labels and legends, no verdict words, no ours/theirs; every figure carries the governing equations and the
run parameters in the header; every figure and frame carries a definitions block at the bottom right defining every
symbol that appears on it (user order 2026-09-25, B; the approved c, v, lambda_ac, lambda_diff definitions are its last
line); fixed categorical colours per lane; grids by line style; one colormap per field; fixed colour limits over a run.
"""
import json, os, re, warnings
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from .paths import plot_paths, run_plots, family_plots, figure_file          # the one layout definition (layout v2)
from .symbols import symbols, symbols_of                                     # mathtext symbol extraction (no matplotlib)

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
    # P3 (experiments/P3_physics_variety, P3_DESIGN sec. 5/7): lane <CASE>_k<i>, i = kappa0 try.  P3 is never co-plotted
    # with P1/P2, so its slots are reused; the first 15 slots are a greedy max-min subset (dE76 over the normal and 2x the
    # deutan/protan distance) of the 24, dealt round-robin (tier 1 = the k1 lanes); the cold-cloud lanes BLOBc_k<i>
    # (sec. 7) took the next three greedy slots 4, 10, 18: min dE76 over the 18 P3 colours 22.9 normal / 11.3 CVD
    # (tools/check_palette.py reports it).  Slots 17/18/20/23 are also spares of unknown lanes: family() refuses a clash.
    "TGV_k1": 0, "SLABi_k1": 3, "SLABp_k1": 17, "KH_k1": 16, "BLOB_k1": 6,
    "TGV_k2": 20, "SLABi_k2": 23, "SLABp_k2": 8, "KH_k2": 12, "BLOB_k2": 7,
    "TGV_k3": 2, "SLABi_k3": 5, "SLABp_k3": 11, "KH_k3": 14, "BLOB_k3": 1,
    "BLOBc_k1": 4, "BLOBc_k2": 10, "BLOBc_k3": 18,
}
P3_LANE_PREFIXES = ("TGV_", "SLABi_", "SLABp_", "KH_", "BLOB_", "BLOBc_")        # check_palette.py keeps them out of the P2 set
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
# fixed colour per grid for the P1/P2 grid-comparison figures (make_plots --grids: one case, grids overlaid; there the
# lane colour is the same for every curve, so the grid takes the colour and keeps its GRID_LS line style too).
# Okabe-Ito slots; never black or grey (exact / reference lines).  tools/check_plots.py --grids checks one colour per N.
GRID_COLORS = {32: "#009E73", 64: "#0072B2", 128: "#D55E00", 256: "#CC79A7"}
def grid_color(N):
    N = int(N)
    if N not in GRID_COLORS: raise KeyError(f"no fixed grid colour for N={N}: add it to conventions.GRID_COLORS")
    return GRID_COLORS[N]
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

# video frame rate of animation2d.mp4 / animation3d.mp4 (user order 2026-09-26: 6 -> 2 fps, slower playback);
# the single source for frames.assemble and make_plots --fps; duration = n_frames / VIDEO_FPS
VIDEO_FPS = 2

def norm_for(name, vmin, vmax):
    f = FIELDS[name]
    if f.get("diverging"):
        m = max(abs(vmin), abs(vmax)); return Normalize(-m, m)
    if f["log"]:
        vmin = max(vmin, vmax * 1e-6, 1e-300); return LogNorm(vmin, vmax)
    return Normalize(vmin, vmax)

# ---- header -------------------------------------------------------------------------------------------------------
def eq_lines(forced=False):
    """the governing equations; heat-source (forced) runs carry +Q in the energy equation"""
    return (r"$\partial_t\rho+\nabla\!\cdot(\rho\mathbf{v})=0,\quad "
            r"\partial_t(\rho\mathbf{v})+\nabla\!\cdot(\rho\mathbf{v}\otimes\mathbf{v}+p\mathbf{I})=\nabla\!\cdot\boldsymbol{\tau}$" "\n"
            r"$\partial_tE+\nabla\!\cdot((E+p)\mathbf{v})=\nabla\!\cdot(\boldsymbol{\tau}\mathbf{v})+\nabla\!\cdot(\kappa(T)\nabla T)"
            + ("+Q" if forced else "") +
            r",\quad p=(\gamma-1)(E-\frac{1}{2}\rho|\mathbf{v}|^{2}),\ T=p/(\rho R)$")
EQ_LINES = eq_lines(False)
# the definitions of c, v, lambda_ac, lambda_diff (approved 2026-09-24); since 2026-09-25 the LAST line(s) of every
# figure's definitions block (the new definitions go above them)
DEFS_ITEMS = [r"$c=\sqrt{\gamma p/\rho}$", r"$\mathbf{v}=(\rho\mathbf{v})/\rho$",
              r"$\lambda_{\mathrm{ac}}=3\max(|\mathbf{v}|+c)/\Delta x$",
              r"$\lambda_{\mathrm{diff}}=12\max[\kappa(T)/(\rho c_v)]/\Delta x^{2}$"]
DEFS = r"$c=\sqrt{\gamma p/\rho},\quad \mathbf{v}=(\rho\mathbf{v})/\rho,\quad " \
       r"\lambda_{\mathrm{ac}}=3\max(|\mathbf{v}|+c)/\Delta x,\quad \lambda_{\mathrm{diff}}=12\max[\kappa(T)/(\rho c_v)]/\Delta x^{2}$"


def is_forced(params):
    return bool(params.get("Q_power")) or bool(params.get("heater"))


def _fmt(v):
    if isinstance(v, str): return v
    for num, den in ((5, 3), (4, 3), (7, 5)):
        if abs(float(v) - num / den) < 1e-9: return f"{num}/{den}"
    if isinstance(v, (int, np.integer)): return str(int(v))
    v = float(v)
    if v == 0: return "0"
    if v == int(v) and abs(v) < 1e6: return str(int(v))
    if 1e-2 <= abs(v) < 1e3:
        s = f"{v:.4g}"; return s
    m, e = f"{v:.2e}".split("e"); m = m.rstrip("0").rstrip("."); e = int(e)
    return (rf"{m}\cdot10^{{{e}}}" if m not in ("1", "1.0") else rf"10^{{{e}}}")


def _fmt_recip(v):
    """1/k when 1/v is an integer >= 2 (the tanh width 1/128), else _fmt"""
    k = 1.0 / float(v)
    return f"1/{int(round(k))}" if (k >= 2 and abs(k - round(k)) < 1e-9 * k) else _fmt(v)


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
    text = eq_lines(is_forced(params)) + "\n" + par_line(params, t, extra)
    if sup: fig_or_ax.suptitle(text, fontsize=fontsize)
    else:   fig_or_ax.set_title(text, fontsize=fontsize, pad=6)


# ---- slice planes (user order 2026-09-25, A) ----------------------------------------------------------------------
def slice_planes(params):
    """z of the horizontal slice planes of a run: run.json 'slice_planes_z', written by tools/make_runjson.py
    --add-setup-keys from the run's own case JSON (P1: the z of each hot-spot centre, parsed from the rho lambda; P2: the
    z of the blast centre).  Missing = hard fail (no default plane, L010)."""
    z = params.get("slice_planes_z")
    if not z: raise KeyError("run.json lacks 'slice_planes_z': run tools/runplots/tools/make_runjson.py --add-setup-keys <run>")
    return [float(v) for v in z]


def zslice(F3, zc, zval):
    """F3[:, :, .] linearly interpolated in z to z = zval between the two bracketing cell-centre planes zc[k0] <= zval <=
    zc[k1] (weights w0, w1; w = (1, 0) when zval is a cell centre).  Returns (2-D array, {'z', 'k', 'w'})."""
    zc = np.asarray(zc, dtype=float)
    if not (zc[0] <= zval <= zc[-1]): raise ValueError(f"slice plane z={zval} outside the cell centres [{zc[0]}, {zc[-1]}]")
    k1 = int(np.searchsorted(zc, zval))
    if k1 == 0 or zc[k1] == zval: return F3[:, :, k1], dict(z=float(zval), k=[k1], w=[1.0])
    k0 = k1 - 1; w1 = float((zval - zc[k0]) / (zc[k1] - zc[k0])); w0 = 1.0 - w1
    return w0 * F3[:, :, k0] + w1 * F3[:, :, k1], dict(z=float(zval), k=[k0, k1], w=[w0, w1])


def plane_label(z):
    return rf"$z={z:.2f}$"


# ---- definitions block (user order 2026-09-25, B) -----------------------------------------------------------------
# Every symbol that appears anywhere on a figure (header, axis and colourbar labels, legends, trace labels, panel labels)
# is defined in the block at the bottom right.  The block is math-only; every value is read from run.json (itself derived
# from the run's own case JSON by tools/make_runjson.py).  The symbols on the figure are extracted from the texts READ
# BACK from the drawn figure (runplots/symbols.py), recorded with the block in the sidecar (symbols, texts, definitions,
# undefined); tools/check_plots.py FAILs any figure with a symbol missing from its block.
DEFS_GID = "definitions"
SETUP_KEYS = ("ic", "domain", "slice_planes_z")          # run.json keys written by make_runjson.py --add-setup-keys


def _uniq(plist, get, fmt=None):
    fmt = fmt or _fmt; out = []
    for p in plist:
        v = get(p)
        if v is None: continue
        s = fmt(v)
        if s not in out: out.append(s)
    return out


def _is(vals):
    """'=v' for one value, '\\in\\{v1,v2\\}' for several"""
    if not vals: raise ValueError("no value to print")
    return "=" + vals[0] if len(vals) == 1 else r"\in\{" + r",\,".join(vals) + r"\}"


def _vec(c):
    return "(" + ",".join(f"{float(a):.2f}" for a in c) + ")"


def _add(items, s):
    if s not in items: items.append(s)


def _grid_gas_items(it, runs, P, d, L):
    """coordinates, time, grid, gamma, R (the first items of every definitions block); returns Rinv (R = 1/gamma)"""
    # coordinates, time, grid
    if all(a == d[0] for a in d): _add(it, rf"$\mathbf{{x}}=(x,y,z)\in[{_fmt(d[0][0])},{_fmt(d[0][1])}]^{{3}}$")
    else: _add(it, r"$\mathbf{x}=(x,y,z)\in" + r"\times".join(f"[{_fmt(a)},{_fmt(b)}]" for a, b in d) + "$")
    tend = max(float(np.asarray(r.times)[-1]) for r in runs)
    _add(it, rf"$t\in[0,{_fmt(tend)}]$")
    _add(it, r"$\Delta x=1/N$" if L == 1 else rf"$\Delta x={_fmt(L)}/N$")
    _add(it, rf"$N{_is(_uniq(P, lambda p: int(p['N'])))}$")
    # gas
    _add(it, rf"$\gamma{_is(_uniq(P, lambda p: p['gamma']))}$")
    Rinv = all(abs(float(p["R"]) * float(p["gamma"]) - 1.0) < 1e-9 for p in P)
    _add(it, (r"$R=1/\gamma" if Rinv else r"$R") + _is(_uniq(P, lambda p: p["R"])) + "$")
    return Rinv


def _gas_law_items(it, P):
    """c_v, E, tau, I, the conductivity law and mu (after the initial-condition-specific c_s items)"""
    _add(it, r"$c_v=R/(\gamma-1)$")
    _add(it, r"$E=\frac{p}{\gamma-1}+\frac{1}{2}\rho|\mathbf{v}|^{2}$")
    mub = _uniq(P, lambda p: p.get("bulk_viscosity"))
    if mub == ["0"]:
        _add(it, r"$\boldsymbol{\tau}=\mu(\nabla\mathbf{v}+\nabla\mathbf{v}^{\top}-\frac{2}{3}(\nabla\!\cdot\mathbf{v})\mathbf{I})$")
    else:
        _add(it, r"$\boldsymbol{\tau}=\mu(\nabla\mathbf{v}+\nabla\mathbf{v}^{\top})+(\mu_b-\frac{2}{3}\mu)(\nabla\!\cdot\mathbf{v})\mathbf{I}$")
        _add(it, rf"$\mu_b{_is(mub)}$")
    _add(it, r"$\mathbf{I}=(\delta_{ij})$")
    _add(it, r"$\kappa(T)=\kappa_0T^{b}$")
    _add(it, rf"$\kappa_0{_is(_uniq(P, lambda p: p['kappa0']))}$")
    _add(it, rf"$b{_is(_uniq(P, lambda p: p['kappa_exponent']))}$")
    _add(it, rf"$\mu{_is(_uniq(P, lambda p: p['mu']))}$")


def _hist_items(it, P, syms):
    """definitions of the generic history symbols (mass, limiter count, time step and its limits), when on the figure"""
    if "M" in syms: _add(it, r"$M(t)=\int\rho\,\mathrm{d}V$")
    if "n_lim" in syms:
        dto = _uniq(P, lambda p: p.get("_dt_out"))
        _add(it, r"$n_{\mathrm{lim}}(t)=\sum_{t_n\in(t-\Delta t_{\mathrm{out}},t]}\sum_i\mathbf{1}_{\mathrm{lim}}(i,t_n)$")
        if dto: _add(it, rf"$\Delta t_{{\mathrm{{out}}}}{_is(dto)}$")
    if "\\Delta t" in syms: _add(it, r"$\Delta t=t_{n+1}-t_n$")
    if "\\alpha_max" in syms: _add(it, r"$\alpha_{\max}=\max\kappa(T)/(\rho c_p)$"); _add(it, r"$c_p=\gamma c_v$")
    if "\\nu_max" in syms: _add(it, r"$\nu_{\max}=\max\mu/\rho$")


def definition_items(runs, syms, extra_defs=(), texts=None):
    """(new items, existing items): math-only strings, each one $...$, for the runs drawn on a figure.  `syms` = the
    symbols found on the figure (enables the figure-specific definitions); `extra_defs` = additional items from the caller;
    `texts` = the figure texts (P3 runs only: the averaging brackets <f>, <f>_yz, <f>_xz on a label get their definition)."""
    from .loaders import COLUMN_DEFS                              # the math definition of each diagnostics.csv radius column
    P = [r.params for r in runs]
    miss = sorted({k for p in P for k in SETUP_KEYS if k not in p})
    if miss: raise KeyError(f"run.json lacks {miss}: run tools/runplots/tools/make_runjson.py --add-setup-keys <run>")
    if any(p.get("geometry") for p in P):                          # P3 runs: geometry-keyed definitions (P3_DESIGN sec. 1, 4, 5)
        return geo_definition_items(runs, syms, extra_defs, texts or [])
    kinds = {p["ic"]["kind"] for p in P}
    if len(kinds) != 1: raise ValueError(f"runs with different initial conditions on one figure: {kinds}")
    kind = kinds.pop()
    if kind in P3_KINDS: raise KeyError(f"ic kind {kind!r} without run.json 'geometry': run make_runjson.py --add-setup-keys")
    if len({json.dumps(p["domain"]) for p in P}) != 1: raise ValueError("runs with different domains on one figure")
    d = P[0]["domain"]; L = float(d[0][1]) - float(d[0][0])
    it = []
    Rinv = _grid_gas_items(it, runs, P, d, L)                     # coordinates, time, grid; gamma, R (shared with P3)
    if kind == "ball" and Rinv and all(abs(float(p["ic"]["Ts"]) - 1.0) < 1e-12 for p in P):
        _add(it, r"$c_s=\sqrt{\gamma RT_s}=1$")                     # sound speed 1 in the spot
    if kind == "blobs" and Rinv and all(abs(float(p["T0"]) - 1.0) < 1e-12 for p in P):
        _add(it, r"$c_s=\sqrt{\gamma RT_0}=1$"); _add(it, r"$T_0=1$")   # sound speed 1 in the background
    _gas_law_items(it, P)                                         # c_v, E, tau, I, kappa law, mu (shared with P3)
    # initial condition
    xc_dom = [0.5 * (float(a) + float(b)) for a, b in d]
    if kind == "ball":
        for p in P:
            if abs(float(p["ic"]["T0"]) - float(p["T0"])) > 1e-12 * max(1.0, float(p["T0"])):
                raise ValueError(f"ic T0 {p['ic']['T0']} vs run.json T0 {p['T0']}")
        _add(it, r"$T(r,0)=T_0+(T_s-T_0)(1-\tanh((r-r_0)/\delta))/2$")
        _add(it, rf"$\rho(\mathbf{{x}},0){_is(_uniq(P, lambda p: p['ic']['rho']))}$")
        _add(it, r"$p=R\rho T$"); _add(it, r"$\mathbf{v}(\mathbf{x},0)=0$")
        _add(it, rf"$T_s{_is(_uniq(P, lambda p: p['ic']['Ts']))}$")
        _add(it, rf"$T_0{_is(_uniq(P, lambda p: p['ic']['T0']))}$")
        _add(it, rf"$r_0{_is(_uniq(P, lambda p: p['ic']['r0']))}$")
        _add(it, rf"$\delta{_is(_uniq(P, lambda p: p['ic']['delta'], _fmt_recip))}$")
        centres = _uniq(P, lambda p: p["ic"]["centre"], _vec)
        _add(it, r"$r=|\mathbf{x}-\mathbf{x}_c|$"); _add(it, rf"$\mathbf{{x}}_c{_is(centres)}$")
    else:                                                          # three Gaussian hot spots (P1)
        cs = {json.dumps(p["ic"]["centres"]) for p in P}
        if len(cs) != 1: raise ValueError("P1 runs with different spot centres on one figure")
        C_ = P[0]["ic"]["centres"]; K = len(C_)
        _add(it, rf"$T(\mathbf{{x}},0)=1+(A-1)\sum_{{k=1}}^{{{K}}}\exp(-|\mathbf{{x}}-\mathbf{{x}}_k|^{{2}}/(2\sigma^{{2}}))$")
        _add(it, r"$\rho(\mathbf{x},0)=1/T(\mathbf{x},0)$")
        _add(it, rf"$p(\mathbf{{x}},0){_is(_uniq(P, lambda p: p['ic']['p']))}$")
        _add(it, r"$\mathbf{v}(\mathbf{x},0)=0$")
        _add(it, rf"$A{_is(_uniq(P, lambda p: p['ic']['A']))}$")
        _add(it, rf"$\sigma{_is(_uniq(P, lambda p: p['ic']['sigma']))}$")
        for k, c in enumerate(C_, 1): _add(it, rf"$\mathbf{{x}}_{k}={_vec(c)}$")
        if syms & {"r", "v_r"}:
            _add(it, r"$r=|\mathbf{x}-\mathbf{x}_c|$"); _add(it, rf"$\mathbf{{x}}_c={_vec(xc_dom)}$")
    # heat source (forced runs)
    if any(is_forced(p) for p in P):
        hc = {json.dumps(p["heater"]["centre"]) for p in P if p.get("heater")}
        own = kind == "ball" and all(p["heater"]["centre"] == p["ic"]["centre"] for p in P if p.get("heater"))
        if own:
            _add(it, r"$Q(r)=Q_0\exp(-r^{2}/(2s^{2}))$")
        else:
            _add(it, r"$Q(\mathbf{x})=Q_0\exp(-|\mathbf{x}-\mathbf{x}_Q|^{2}/(2s^{2}))$")
            _add(it, rf"$\mathbf{{x}}_Q{_is(sorted(_vec(json.loads(h)) for h in hc))}$")
        _add(it, rf"$Q_0{_is(_uniq(P, lambda p: p['heater']['Q0'] if p.get('heater') else 0.0))}$")
        _add(it, rf"$s{_is(_uniq(P, lambda p: p['heater']['s'] if p.get('heater') else None))}$")
        _add(it, rf"$P=\sum Q\,\Delta V{_is(_uniq(P, lambda p: float(p.get('Q_power') or 0.0)))}$")
        _add(it, r"$\Delta V=\Delta x^{3}$")
    # figure-specific definitions: only when the symbol is on the figure
    def coldefs(key):
        cols = [getattr(r, "history_source", {}).get(key) for r in runs]
        cols = [c for c in cols if c is not None]
        return [COLUMN_DEFS[c] for c in dict.fromkeys(cols) if c in COLUMN_DEFS]
    need_p0 = False
    if syms & {"M_s", "R_s", "c_0"}:
        _add(it, r"$M_s=(\mathrm{d}R_s/\mathrm{d}t)/c_0$")
        _add(it, rf"$c_0=\sqrt{{\gamma RT_0}}{_is(_uniq(P, lambda p: float(np.sqrt(p['gamma'] * p['R'] * p['T0']))))}$")
        dfs = coldefs("r_pjump")
        if dfs: _add(it, rf"$R_s{_is(list(dict.fromkeys(dfs)))}$"); need_p0 |= any("p_0" in s for s in dfs)
    if "r_s" in syms:
        dfs = coldefs("r_shock")
        if dfs: _add(it, rf"$r_s{_is(list(dict.fromkeys(dfs)))}$"); need_p0 |= any("p_0" in s for s in dfs)
    if "r_T" in syms:
        dfs = coldefs("r_front")
        if dfs: _add(it, rf"$r_T{_is(list(dict.fromkeys(dfs)))}$")
    if "\\xi_0" in syms:
        _add(it, rf"$\xi_0{_is(_uniq(P, lambda p: p.get('xi0')))}$")
        _add(it, rf"$\rho_0{_is(_uniq(P, lambda p: p.get('rho0')))}$")
    if "E_kin" in syms:
        _add(it, r"$E_{\mathrm{kin}}=\int\frac{1}{2}\rho|\mathbf{v}|^{2}\,\mathrm{d}V$")
    if "E_0" in syms:
        _add(it, rf"$E_0=\int(E-\frac{{p_0}}{{\gamma-1}})\,\mathrm{{d}}V|_{{t=0}}{_is(_uniq(P, lambda p: p.get('E0')))}$")
        need_p0 = True
    if need_p0:
        _add(it, r"$p_0=R\rho_0T_0$"); _add(it, rf"$\rho_0{_is(_uniq(P, lambda p: p.get('rho0')))}$")
    _hist_items(it, P, syms)                                      # M, n_lim, Delta t, alpha_max, nu_max (shared with P3)
    if "v_r" in syms: _add(it, r"$v_r=\mathbf{v}\cdot(\mathbf{x}-\mathbf{x}_c)/r$")
    for s in extra_defs: _add(it, s)
    return it, list(DEFS_ITEMS)


# ---- P3 geometries (experiments/P3_physics_variety; P3_DESIGN sec. 1 ICs, sec. 4 diagnostics, sec. 5 run.json) ------
# run.json "geometry" selects the geometry-aware figures; absent = the radial P1/P2 behaviour, unchanged.
#   periodic_3d (TGV)  profiles along the cell-centre x-line nearest (y, z) = (0.5, 0.5); histories E_kin/E_kin0, Omega, T_rms
#   planar_x (SLAB, BLOBS)  plane averages over (y, z) vs x; fronts x_T, x_s; M_s = (dx_s/dt)/c_0
#   shear_y (KH)       averages over (x, z) vs y; histories theta, theta_T, <v^2>^(1/2)
GEOMETRIES = ("periodic_3d", "planar_x", "shear_y")
P3_KINDS = {"tgv": "periodic_3d", "slab": "planar_x", "kh": "shear_y", "shock_blobs": "planar_x"}   # ic kind -> geometry


def check_geometry(params):
    """the run's geometry, after checking it is known and belongs to its ic kind (hard fail otherwise)"""
    g = params.get("geometry"); k = (params.get("ic") or {}).get("kind")
    if g not in GEOMETRIES: raise ValueError(f"run.json geometry {g!r} not in {GEOMETRIES}")
    if P3_KINDS.get(k) != g: raise ValueError(f"run.json ic kind {k!r} does not belong to geometry {g!r}")
    return g


def group_tag(params):
    """family group of a P3 run (one IC formula set per group): TGV, SLABi, SLABp, KH, BLOB"""
    ic = params["ic"]
    if ic["kind"] == "slab": return "SLABi" if ic["variant"] == "isobaric" else "SLABp"
    if ic["kind"] == "shock_blobs" and blobs_cold(params): return "BLOBc"
    return {"tgv": "TGV", "kh": "KH", "shock_blobs": "BLOB"}[ic["kind"]]


def blobs_ambient_T(params):
    """ambient temperature T_1 = p_1/(R rho_1) of a shock_blobs run"""
    ic = params["ic"]; return float(ic["p1"]) / (float(params["R"]) * float(ic["rho1"]))


def blobs_cold(params):
    """True for the cold dense clouds (P3_DESIGN sec. 7, T_b < T_1, lanes BLOBc_k<i>); False for the hot blobs (sec. 1.4)"""
    return float(params["ic"]["Tb"]) < blobs_ambient_T(params)


def shock_c0(params):
    """c_0 of the shock Mach number M_s = (dx_s/dt)/c_0 of a planar_x run: SLAB sqrt(gamma R T0) (T0 = ic T0, checked
    equal to run.json T0), BLOBS the ambient sound speed c_1 = sqrt(gamma p_1/rho_1)"""
    ic = params["ic"]; g = float(params["gamma"])
    if ic["kind"] == "shock_blobs": return float(np.sqrt(g * float(ic["p1"]) / float(ic["rho1"])))
    if ic["kind"] == "slab": return float(np.sqrt(g * float(params["R"]) * float(params["T0"])))
    raise ValueError(f"no shock Mach number for ic kind {ic['kind']!r}")


def slab_p_bg(params):
    """background pressure of a SLAB run at t = 0 (S(x) = 0 far from the slab): isobaric p_0, pressurized R rho_0 T_0"""
    ic = params["ic"]
    return float(ic["p0"]) if ic["variant"] == "isobaric" else float(params["R"]) * float(ic["rho"]) * float(ic["T0"])


def _vec4(c):
    return "(" + ",".join(f"{float(a):.4g}" for a in c) + ")"


def _icv(Q, key, fmt=None):
    return _is(_uniq(Q, lambda p: p["ic"][key], fmt))


def _same_T0(Q, key):
    for p in Q:
        if abs(float(p["ic"][key]) - float(p["T0"])) > 1e-12 * max(1.0, abs(float(p["T0"]))):
            raise ValueError(f"ic {key} {p['ic'][key]} vs run.json T0 {p['T0']}")


def _ic_tgv(it, Q):
    _same_T0(Q, "Tbar")                                            # run.json T0 = Tbar (P3_DESIGN sec. 5)
    _add(it, r"$u(\mathbf{x},0)=V_0\sin(2\pi x)\cos(2\pi y)\cos(2\pi z)$")
    _add(it, r"$v(\mathbf{x},0)=-V_0\cos(2\pi x)\sin(2\pi y)\cos(2\pi z)$")
    _add(it, r"$w(\mathbf{x},0)=0$")
    _add(it, r"$p(\mathbf{x},0)=p_0+\frac{\rho_0V_0^{2}}{16}(\cos4\pi x+\cos4\pi y)(\cos4\pi z+2)$")
    _add(it, r"$T(\mathbf{x},0)=T_0(1+\epsilon_T\cos2\pi x\cos2\pi y\cos2\pi z)$")
    _add(it, r"$\rho(\mathbf{x},0)=p/(RT)$")
    _add(it, rf"$V_0{_icv(Q, 'V0')}$"); _add(it, rf"$p_0{_icv(Q, 'p0')}$"); _add(it, rf"$\rho_0{_icv(Q, 'rho0')}$")
    _add(it, rf"$T_0{_icv(Q, 'Tbar')}$"); _add(it, rf"$\epsilon_T{_icv(Q, 'dT')}$")
    _add(it, rf"$c_s=\sqrt{{\gamma RT_0}}{_is(_uniq(Q, lambda p: float(np.sqrt(p['gamma'] * p['R'] * p['ic']['Tbar']))))}$")


def _c0_slab(Q):
    return rf"$c_0=\sqrt{{\gamma RT_0}}{_is(_uniq(Q, shock_c0))}$"


def _ic_slab(it, Q):
    _same_T0(Q, "T0")
    _add(it, r"$S(x)=\frac{1}{2}[\tanh((x-x_c+w)/\delta)-\tanh((x-x_c-w)/\delta)]$")
    _add(it, r"$T(\mathbf{x},0)=T_0+(T_s-T_0)S(x)$")
    variants = list(dict.fromkeys(p["ic"]["variant"] for p in Q))
    for var in variants:
        V = [p for p in Q if p["ic"]["variant"] == var]
        if var == "isobaric":
            _add(it, r"$p(\mathbf{x},0)=p_0$"); _add(it, r"$\rho(\mathbf{x},0)=p_0/(RT)$"); _add(it, rf"$p_0{_icv(V, 'p0')}$")
        elif var == "pressurized":
            _add(it, r"$\rho(\mathbf{x},0)=\rho_0$"); _add(it, r"$p(\mathbf{x},0)=R\rho_0T$"); _add(it, rf"$\rho_0{_icv(V, 'rho')}$")
        else:
            raise ValueError(f"slab variant {var!r}")
    _add(it, r"$\mathbf{v}(\mathbf{x},0)=0$")
    _add(it, rf"$T_s{_icv(Q, 'Ts')}$"); _add(it, rf"$T_0{_icv(Q, 'T0')}$"); _add(it, rf"$x_c{_icv(Q, 'xc')}$")
    _add(it, rf"$w{_icv(Q, 'w')}$"); _add(it, rf"$\delta{_icv(Q, 'delta', _fmt_recip)}$")
    _add(it, _c0_slab(Q))


def _ic_kh(it, Q):
    _same_T0(Q, "Tc")                                              # run.json T0 = Tc
    _add(it, r"$s(y)=\frac{1}{2}[\tanh((y-y_1)/a)-\tanh((y-y_2)/a)]$")
    _add(it, r"$u(\mathbf{x},0)=\Delta U(s-\frac{1}{2})$")
    _add(it, r"$T(\mathbf{x},0)=T_c+(T_h-T_c)s$")
    _add(it, r"$p(\mathbf{x},0)=p_0$"); _add(it, r"$\rho(\mathbf{x},0)=p_0/(RT)$")
    _add(it, r"$v(\mathbf{x},0)=A\sin(2\pi k_xx)(1+\epsilon_z\cos2\pi z)\sum_{j=1}^{2}\exp(-(y-y_j)^{2}/(2\sigma^{2}))$")
    _add(it, r"$w(\mathbf{x},0)=0$")
    _add(it, rf"$\Delta U{_icv(Q, 'dU')}$"); _add(it, rf"$T_c{_icv(Q, 'Tc')}$"); _add(it, rf"$T_h{_icv(Q, 'Th')}$")
    _add(it, rf"$a{_icv(Q, 'a')}$"); _add(it, rf"$y_1{_icv(Q, 'y1')}$"); _add(it, rf"$y_2{_icv(Q, 'y2')}$")
    _add(it, rf"$p_0{_icv(Q, 'p0')}$"); _add(it, rf"$A{_icv(Q, 'A')}$"); _add(it, rf"$\sigma{_icv(Q, 'sigma')}$")
    _add(it, rf"$k_x{_icv(Q, 'kx')}$"); _add(it, rf"$\epsilon_z{_icv(Q, 'kz_amp')}$")


def _c0_blobs(Q):
    return rf"$c_0=c_1{_is(_uniq(Q, shock_c0))}$"


def _ic_blobs(it, Q):
    for p in Q:                                                    # run.json T0 = ambient T_1 = p_1/(R rho_1)
        T1 = float(p["ic"]["p1"]) / (float(p["R"]) * float(p["ic"]["rho1"]))
        if abs(T1 - float(p["T0"])) > 1e-9 * max(1.0, T1): raise ValueError(f"ambient T_1 {T1} vs run.json T0 {p['T0']}")
    cs = {json.dumps(p["ic"]["centres"]) for p in Q}
    if len(cs) != 1: raise ValueError("BLOBS runs with different blob centres on one figure")
    C_ = Q[0]["ic"]["centres"]; K = len(C_)
    _add(it, r"$\rho(\mathbf{x},0)=H\rho_2+(1-H)\rho_{\mathrm{amb}}$")
    _add(it, r"$p(\mathbf{x},0)=Hp_2+(1-H)p_1$")
    _add(it, r"$u(\mathbf{x},0)=Hu_2$"); _add(it, r"$v(\mathbf{x},0)=w(\mathbf{x},0)=0$")
    _add(it, r"$H(x)=\frac{1}{2}[\tanh((x-x_L)/\delta_s)-\tanh((x-x_R)/\delta_s)]$")
    _add(it, r"$\rho_{\mathrm{amb}}=p_1/(RT_{\mathrm{amb}})$")
    _add(it, rf"$T_{{\mathrm{{amb}}}}(\mathbf{{x}})=T_1+(T_b-T_1)\sum_{{k=1}}^{{{K}}}b_k(\mathbf{{x}})$")
    _add(it, r"$b_k(\mathbf{x})=\frac{1}{2}[1-\tanh((|\mathbf{x}-\mathbf{x}_k|-r_b)/\delta_b)]$")
    _add(it, rf"$T_1=p_1/(R\rho_1){_is(_uniq(Q, lambda p: float(p['ic']['p1']) / (float(p['R']) * float(p['ic']['rho1']))))}$")
    _add(it, rf"$M_1{_icv(Q, 'Ms')}$"); _add(it, rf"$\rho_1{_icv(Q, 'rho1')}$"); _add(it, rf"$p_1{_icv(Q, 'p1')}$")
    _add(it, rf"$c_1=\sqrt{{\gamma p_1/\rho_1}}{_is(_uniq(Q, shock_c0))}$")
    _add(it, rf"$p_2=p_1\frac{{2\gamma M_1^{{2}}-(\gamma-1)}}{{\gamma+1}}{_icv(Q, 'p2')}$")
    _add(it, rf"$\rho_2=\rho_1\frac{{(\gamma+1)M_1^{{2}}}}{{(\gamma-1)M_1^{{2}}+2}}{_icv(Q, 'rho2')}$")
    _add(it, rf"$u_2=M_1c_1(1-\rho_1/\rho_2){_icv(Q, 'u2')}$")
    _add(it, rf"$x_L{_is(_uniq(Q, lambda p: p['ic']['x_slab'][0]))}$"); _add(it, rf"$x_R{_is(_uniq(Q, lambda p: p['ic']['x_slab'][1]))}$")
    _add(it, rf"$\delta_s{_icv(Q, 'ds', _fmt_recip)}$")
    _add(it, rf"$T_b{_icv(Q, 'Tb')}$")
    if all("rhob" in p["ic"] for p in Q): _add(it, rf"$\rho_b=p_1/(RT_b){_icv(Q, 'rhob')}$")   # blob/cloud density (sec. 7)
    _add(it, rf"$r_b{_icv(Q, 'rb')}$"); _add(it, rf"$\delta_b{_icv(Q, 'db', _fmt_recip)}$")
    for k, c in enumerate(C_, 1): _add(it, rf"$\mathbf{{x}}_{k}={_vec(c)}$")


_GEO_IC = {"tgv": _ic_tgv, "slab": _ic_slab, "kh": _ic_kh, "shock_blobs": _ic_blobs}
AVG_YZ = r"$\langle f\rangle_{yz}(x)=N^{-2}\sum_{j,k}f(x,y_j,z_k)$"
AVG_XZ = r"$\langle f\rangle_{xz}(y)=N^{-2}\sum_{i,k}f(x_i,y,z_k)$"
AVG_ALL = r"$\langle f\rangle=N^{-3}\sum_{i,j,k}f(x_i,y_j,z_k)$"


def geo_definition_items(runs, syms, extra_defs, texts):
    """definitions block of a figure of P3 runs (run.json 'geometry'): grid, gas and conductivity law as for P1/P2, the
    IC formulas of each drawn case (P3_DESIGN sec. 1, values from run.json 'ic'), then every figure-specific symbol"""
    P = [r.params for r in runs]
    for p in P: check_geometry(p)
    if len({json.dumps(p["domain"]) for p in P}) != 1: raise ValueError("runs with different domains on one figure")
    d = P[0]["domain"]; L = float(d[0][1]) - float(d[0][0])
    it = []
    _grid_gas_items(it, runs, P, d, L)
    _gas_law_items(it, P)
    _add(it, r"$\mathbf{v}=(u,v,w)$")
    kinds = list(dict.fromkeys(p["ic"]["kind"] for p in P))
    for kind in kinds:
        _GEO_IC[kind](it, [p for p in P if p["ic"]["kind"] == kind])
    joined = "\n".join(texts)
    by = lambda kind: [p for p in P if p["ic"]["kind"] == kind]
    if syms & {"M_s", "c_0"}:
        _add(it, r"$M_s=(\mathrm{d}x_s/\mathrm{d}t)/c_0$")
        if by("slab"): _add(it, _c0_slab(by("slab")))
        if by("shock_blobs"): _add(it, _c0_blobs(by("shock_blobs")))
    if syms & {"x_s", "M_s"}:
        if by("slab"):
            _add(it, r"$x_s=\frac{1}{2}\sum_{\pm}\max\{|x-x_c|:\,\pm(x-x_c)>0,\,\langle p\rangle_{yz}\geq2p_{\mathrm{bg}}\}$")
            _add(it, rf"$p_{{\mathrm{{bg}}}}=p(\mathbf{{x}},0)|_{{|x-x_c|=1/2}}{_is(_uniq(by('slab'), slab_p_bg))}$")
        if by("shock_blobs"): _add(it, r"$x_s=\arg\max_x|\partial_x\langle p\rangle_{yz}|$")
        _add(it, AVG_YZ)
    if "x_T" in syms:
        _add(it, r"$x_T=\frac{1}{2}\sum_{\pm}\max\{|x-x_c|:\,\pm(x-x_c)>0,\,\langle T\rangle_{yz}\geq100T_0\}$"); _add(it, AVG_YZ)
    if "\\theta" in syms:
        _add(it, r"$\theta=\frac{1}{2}\int_0^1(\frac{1}{4}-(\langle u\rangle_{xz}/\Delta U)^{2})\,\mathrm{d}y$"); _add(it, AVG_XZ)
    if "\\theta_T" in syms:
        _add(it, r"$\theta_T=\frac{1}{2}\int_0^1\frac{(\langle T\rangle_{xz}-T_c)(T_h-\langle T\rangle_{xz})}{(T_h-T_c)^{2}}\,\mathrm{d}y$")
        _add(it, AVG_XZ)
    if "\\Omega" in syms:
        _add(it, r"$\Omega=\sum_{i,j,k}|\nabla\times\mathbf{v}|^{2}\Delta x^{3}$")
        _add(it, r"$\partial_xf|_i=(f_{i+1}-f_{i-1})/(2\Delta x)$")
    if "E_kin" in syms or "E_kin,0" in syms:
        _add(it, r"$E_{\mathrm{kin}}=\int\frac{1}{2}\rho|\mathbf{v}|^{2}\,\mathrm{d}V$")
    if "E_kin,0" in syms: _add(it, r"$E_{\mathrm{kin},0}=E_{\mathrm{kin}}(t=0)$")
    if "V_hot" in syms: _add(it, r"$V_{\mathrm{hot}}=\sum_{T_{ijk}>3}\Delta x^{3}$")
    if "V_cold" in syms: _add(it, r"$V_{\mathrm{cold}}=\sum_{T_{ijk}<0.6}\Delta x^{3}$")
    if "M_cold" in syms: _add(it, r"$M_{\mathrm{cold}}=\sum_{T_{ijk}<0.6}\rho_{ijk}\Delta x^{3}$")
    if "\\sigma_yz" in syms:
        _add(it, r"$\sigma_{yz}(f)=\langle(f-\langle f\rangle_{yz})^{2}\rangle_{yz}^{1/2}$"); _add(it, AVG_YZ)
    if "\\omega" in syms: _add(it, r"$\boldsymbol{\omega}=\nabla\times\mathbf{v}$")
    if syms & {"y_c", "z_c"}:
        _add(it, rf"$(y_c,z_c){_is(_uniq(runs, lambda r: r.line_location(), _vec4))}$")
    if re.search(r"\\rangle(?!_)", joined): _add(it, AVG_ALL)
    if "\\rangle_{yz}" in joined: _add(it, AVG_YZ)
    if "\\rangle_{xz}" in joined: _add(it, AVG_XZ)
    _hist_items(it, P, syms)
    for s in extra_defs: _add(it, s)
    return it, list(DEFS_ITEMS)


def figure_texts(fig):
    """every non-empty visible text of the drawn figure except the definitions block, read back from the artists"""
    out = []
    for t in fig.findobj(mpl.text.Text):
        if t.get_gid() == DEFS_GID or not t.get_visible(): continue
        s = t.get_text()
        if s and s.strip(): out.append(s)
    return out


def _textw(fig, r, s, fs):
    t = fig.text(0, 0, s, fontsize=fs); w = t.get_window_extent(r).width; t.remove(); return w


def _wrap(fig, r, items, width, fs, sep=",   "):
    lines, cur = [], ""
    for s in items:
        cand = s if not cur else cur + sep + s
        if cur and _textw(fig, r, cand, fs) > width: lines.append(cur); cur = s
        else: cur = cand
    if cur: lines.append(cur)
    return lines


def finalize(fig, runs, fontsize=6.0, extra_defs=(), pad_pt=5.0):
    """add the definitions block at the bottom right of a fully drawn figure: every symbol on the figure, the run's
    parameters, initial condition and heat source, then the approved c / v / lambda definitions as the last line(s).
    Wrapped to the width spanned by the axes (incl. legends and colourbars).  Returns the sidecar record."""
    fig.canvas.draw()
    texts = figure_texts(fig)
    syms = symbols_of(texts)
    new, old = definition_items(runs, syms, extra_defs, texts=texts)
    r = fig.canvas.get_renderer()
    boxes = [b for b in (a.get_tightbbox(r) for a in fig.axes if a.get_visible()) if b is not None]
    x0 = min(b.x0 for b in boxes); x1 = max(b.x1 for b in boxes); y0 = min(b.y0 for b in boxes)
    width = max(x1 - x0, 0.6 * fig.bbox.width)
    lines = _wrap(fig, r, new, width, fontsize) + _wrap(fig, r, old, width, fontsize)
    text = "\n".join(lines)
    # one Text per line, stacked by measured height (a \sum with limits makes a line taller than the font's line
    # spacing, so one multi-line Text overlaps); lines left-aligned, block right edge = right edge of the axes
    wmax = max(_textw(fig, r, ln, fontsize) for ln in lines)
    inv = fig.transFigure.inverted(); y = y0 - pad_pt * fig.dpi / 72.0; gap = 0.35 * fontsize * fig.dpi / 72.0
    for ln in lines:
        xf, yf = inv.transform((x1 - wmax, y))
        tt = fig.text(xf, yf, ln, ha="left", va="top", fontsize=fontsize, gid=DEFS_GID)
        y -= tt.get_window_extent(r).height + gap
    undefined = sorted(syms - symbols(text))
    if undefined: warnings.warn(f"symbols without a definition on the figure: {undefined}")
    return dict(symbols=sorted(syms), texts=texts, definitions=text, undefined=undefined)


# ---- saving ---------------------------------------------------------------------------------------------------------
def save(fig, P, stem, data=None, runs=None, pdf=True, dpi=300, pad=0.03, fontsize=6.0, extra_defs=()):
    """P = a paths.PlotPaths; adds the definitions block (finalize, for `runs` = the Run objects drawn), then writes
    png/<stem>.png (+ pdf/<stem>.pdf) and json/<stem>.json with exactly the arrays plotted + the symbol record."""
    if runs is None: raise ValueError(f"{stem}: save() needs the runs drawn (definitions block)")
    rec = finalize(fig, runs, fontsize=fontsize, extra_defs=extra_defs)
    for d in (P.png, P.pdf, P.json): os.makedirs(d, exist_ok=True)
    fig.savefig(figure_file(P, stem, "png"), bbox_inches="tight", pad_inches=pad, dpi=dpi)
    if pdf: fig.savefig(figure_file(P, stem, "pdf"), bbox_inches="tight", pad_inches=pad)
    data = dict(data or {}); data.update(rec)
    with open(figure_file(P, stem, "json"), "w") as fh:
        json.dump(_jsonable(data), fh, allow_nan=False)          # NaN/inf are written as null (L016), never as numbers
    plt.close(fig)


def _jsonable(d):
    if isinstance(d, dict): return {k: _jsonable(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)): return [_jsonable(v) for v in d]
    if isinstance(d, np.ndarray): return _jsonable(d.tolist()) if d.dtype.kind == "f" or d.dtype == object else d.tolist()
    if isinstance(d, (np.generic,)): return _jsonable(d.item())
    if isinstance(d, float) and not np.isfinite(d): return None
    return d
