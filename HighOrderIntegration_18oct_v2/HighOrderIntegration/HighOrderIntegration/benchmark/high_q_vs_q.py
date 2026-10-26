"""benchmark/high_q_vs_q.py -- the two cross-cell "against the base q" canvases of the high-q curves job WITH FITTED CURVES
(Sanaa, 26 Oct 2026: the clouds stay, one fitted curve per cloud; aim: show the arm gets much cheaper than base as q grows).

Fit (one per cloud): least squares of log y on log(1/(1-q)), i.e.  y = exp(a) * (1-q)^(-b)  -- a power law in 1/(1-q). Physical
motivation: plain Picard needs ~ log(tol)/log(q) ~ 1/(1-q) passes as q -> 1 (b ~ 1); an arm whose passes do not grow with q has
b ~ 0. Monotone by construction; drawn over the data range only (never extrapolated); r2 is computed in log space.

Canvases (population: the selected high-q cells, v['selected']):
  passes_vs_q_canvas            y = passes per step (base cloud: base_passes_per_step, arm cloud: passes_per_step)
  cost_equal_error_vs_q_canvas  y = cost at the arm's error / base C_meas of the SAME cell (same Nt):
                                  base: base_cost_at_arm_error / base_Cmeas,  arm: Cmeas / base_Cmeas
                                dimensionless; arm y / base y = C_arm / C_base(e_arm), the equal-error cost ratio, exactly. Cells without a value
                                (equal_error_status != 'ok', non-finite / non-positive values) are returned as left out.
The driver installs the legend (high_q_plots.install_legend) and passes the cell dicts; this module only draws."""
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from . import arm_tree as AT
from . import arm_plots as AP
from . import high_q_plots as H

ARM = H.ARM
FORM = 'log y = a + b log(1/(1-q)), least squares (y = exp(a) (1-q)^(-b))'
PASSES = 'passes_per_step_vs_q'
COST = 'cost_at_equal_error_vs_q'
YLAB = {PASSES: H.YLAB[PASSES],
        COST: r'$C/C_{\mathrm{base}}(N_t)$ at the arm error $\|e(T)\|$'}
WHAT = {PASSES: H.WHAT[PASSES] + ' with fitted curves',
        COST: r'Cost at the arm error over the base cost (same $N_t$) against the base $q$'}
BASE_COST_SUFFIX = ' (cost at the arm error)'


def _fin_pos(y): return isinstance(y, (int, float)) and math.isfinite(y) and y > 0


def fit_curve(qs, ys):
    """dict(form, a, b, n, r2, q_min, q_max) of log y = a + b log(1/(1-q)); None when n < 3, < 2 distinct q, any y <= 0 (or not
    finite), or any q outside [0, 1)"""
    qs, ys = [float(q) for q in qs], [float(y) for y in ys]
    n = len(qs)
    if n != len(ys) or n < 3 or len(set(qs)) < 2: return None
    if any(not (math.isfinite(y) and y > 0) for y in ys) or any(not (math.isfinite(q) and 0 <= q < 1) for q in qs): return None
    x = np.log(1.0 / (1.0 - np.asarray(qs))); ly = np.log(np.asarray(ys))
    b, a = np.polyfit(x, ly, 1)
    res = ly - (a + b * x); tot = ly - ly.mean()
    sst = float(np.dot(tot, tot))
    r2 = 1.0 - float(np.dot(res, res)) / sst if sst > 0 else 1.0
    return dict(form=FORM, a=float(a), b=float(b), n=n, r2=r2, q_min=min(qs), q_max=max(qs))


def fit_xy(fit, n=200):
    """(qs, ys) of the fitted curve over [q_min, q_max] (data range only)"""
    q = np.linspace(fit['q_min'], fit['q_max'], n)
    return q, np.exp(fit['a']) * (1.0 - q) ** (-fit['b'])


def _fit_label(fit): return r'fit $\propto(1-q)^{-b}$, $b=%.2f$' % fit['b']


def _canvas(clouds, kind, path, one=False, pop=None, xlim=(0.38, 1.0), qlab=None, marked=None):
    """clouds = [(arm key, legend text, qs, ys)]; (path or None, fit records). pop / xlim / qlab: the population line, x range and
    x label (defaults: the high-q selection of high_q_plots); marked = [(arm key, q, y)] drawn as crosses, NOT fitted (e.g. rungs
    in the rejected regime), one legend entry"""
    AP._ARM[0] = ARM
    clouds = [c for c in clouds if c[2]]
    if not clouds: return None, []
    fig, ax = AP._single(); ally, hs, fits = [], [], []
    for n, text, xs, ys in clouds:
        mk = H._mk(n)
        ax.plot(xs, ys, label=n, color=AP.color_of(n), **mk); ally += list(ys)
        hs.append(Line2D([0], [0], color=AP.color_of(n), label=text, **{k: x for k, x in mk.items() if k != 'zorder'}))
        fit = fit_curve(xs, ys)
        rec = dict(kind=kind, arm=n, **(fit or dict(form=FORM, a=math.nan, b=math.nan, n=len(xs), r2=math.nan,
                                                    q_min=min(xs), q_max=max(xs), note='no fit: fewer than 3 points, fewer than 2 distinct q, or q outside [0, 1)')))
        fits.append(rec)
        if fit:
            fq, fy = fit_xy(fit)
            ax.plot(fq, fy, color=AP.color_of(n), ls='-', lw=1.6, marker='none', zorder=2, label=n + ' | fit')
            ally += [float(fy.min()), float(fy.max())]
            hs.append(Line2D([0], [0], color=AP.color_of(n), ls='-', lw=1.6, label=_fit_label(fit)))
    mk = [m for m in (marked or []) if _fin_pos(m[2]) and math.isfinite(m[1])]
    for n in dict.fromkeys(m[0] for m in mk):
        ax.plot([m[1] for m in mk if m[0] == n], [m[2] for m in mk if m[0] == n], ls='none', marker='x', ms=6, mew=1.4,
                color=AP.color_of(n), zorder=5, label=n + ' | rejected'); ally += [m[2] for m in mk if m[0] == n]
    if mk: hs.append(Line2D([0], [0], ls='none', marker='x', ms=6, mew=1.4, color='0.3', label='rejected regime (not fitted)'))
    ax.set_xlim(*xlim); ax.set_xticks([t for t in np.round(np.arange(0.0, 1.01, 0.1), 1) if xlim[0] <= t <= xlim[1]])
    ax.set_xlabel(qlab or H.QLAB)
    ax.set_yscale('log'); H.nice_log_ticks(ax, ally + ([1.0] if one else []))
    if one: ax.axhline(1.0, color='0.35', lw=0.7, ls=':', zorder=1, label='_one')
    ax.set_box_aspect(1); ax.grid(True, which='major', lw=0.3, alpha=0.5); ax.set_ylabel(YLAB[kind])
    p = AP._save(fig, path, f'{WHAT[kind]},\n{pop or H.POP}', hs, ncol=1, bottom=(0.45 + 0.2 * len(hs)) / 5.8)
    return p, fits


def passes_vs_q_canvas(vals, path, **kw):
    """passes per step against the base q, base + arm clouds and their fits; (path or None, [fit records])"""
    clouds = []
    for n, col in ((AT.BASE, 'base_passes_per_step'), (ARM, 'passes_per_step')):
        pts = [(v['base_q'], v[col]) for v in vals if v.get('selected') and _fin_pos(v.get(col)) and math.isfinite(v['base_q'])]
        clouds.append((n, AP.shown(n), [p[0] for p in pts], [p[1] for p in pts]))
    return _canvas(clouds, PASSES, path, **kw)


def cost_points(vals):
    """([(q, base y, arm y, cell)], [left-out cell + reason]) of the cost canvas (both y divided by the cell's base C_meas)"""
    pts, om = [], []
    for v in vals:
        if not v.get('selected'): continue
        if v.get('equal_error_status') != 'ok':
            om.append(dict(H.cell_id(v), reason=f'no cost at equal error: {v.get("equal_error_status")}')); continue
        bc, bce, c = v.get('base_Cmeas'), v.get('base_cost_at_arm_error'), v.get('Cmeas')
        if not (_fin_pos(bc) and _fin_pos(bce) and _fin_pos(c) and math.isfinite(v['base_q'])):
            om.append(dict(H.cell_id(v), reason='base C_meas, base cost at the arm error or arm C_meas not finite and positive')); continue
        pts.append((v['base_q'], bce / bc, c / bc, v))
    return pts, om


def cost_equal_error_vs_q_canvas(vals, path, **kw):
    """cost at the arm's error over the base C_meas of the same cell, base + arm clouds and fits;
    (path or None, [fit records], [left-out cells with reason])"""
    pts, om = cost_points(vals)
    qs = [p[0] for p in pts]
    clouds = [(AT.BASE, AP.shown(AT.BASE) + BASE_COST_SUFFIX, qs, [p[1] for p in pts]),
              (ARM, AP.shown(ARM), qs, [p[2] for p in pts])]
    p, fits = _canvas(clouds, COST, path, one=True, **kw)
    return p, fits, om
