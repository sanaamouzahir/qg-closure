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
from . import gm_style as GM
# the cost canvas (verified against the code, 5 Nov 2026): BOTH clouds are divided by the HERM work at the SAME N_t (same cell), NOT
# a common-error ratio: HERM cloud C_HERM(eps_T of HERMES) / C_HERM(N_t), HERMES cloud C_HERMES(N_t) / C_HERM(N_t); their quotient
# (HERMES over HERM at one q) is the common-error ratio C_HERMES(eps_T) / C_HERM(eps_T). The label says exactly that.
YLAB = {PASSES: H.YLAB[PASSES],
        COST: r'work $/\,C_{\mathrm{HERM}}(N_t)$, same $N_t$'}
WHAT = {PASSES: H.WHAT[PASSES],
        COST: 'Work normalised by HERM at the same time step'}
BASE_COST_SUFFIX = r': $C_{\mathrm{HERM}}(\varepsilon_T^{\mathrm{HERMES}})\,/\,C_{\mathrm{HERM}}(N_t)$'
ARM_COST_SUFFIX = r': $C_{\mathrm{HERMES}}(N_t)\,/\,C_{\mathrm{HERM}}(N_t)$'
COST_CAP = ('y, both clouds divided by the HERM work C_HERM(N_t) of the SAME run (same case, M and N_t): blue = C_HERM(eps_T of the HERMES '
            'run) / C_HERM(N_t), the HERM work interpolated log-log on HERM\'s own ladder (same case and M, stable non-rejected rungs, '
            'never extrapolated) to the error HERMES reached; green = C_HERMES(N_t) / C_HERM(N_t), the same-N_t work ratio. At one q '
            'the green / blue quotient is the common-error ratio C_HERMES(eps_T) / C_HERM(eps_T); green below blue = HERMES cheaper '
            'at equal error. Runs whose HERMES error lies outside the HERM ladder have no blue value and are left out (gap; count '
            'below). Dashed line: unity. ')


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


def _fit_label(fit, who=''):
    return (who + ' fit ' if who else 'fit ') + r'$\propto(1-q)^{-b}$, $b=%.2f$, over $q\in[%.2f,%.2f]$, $n=%d$' % (fit['b'], fit['q_min'], fit['q_max'], fit['n'])


def _canvas(clouds, kind, path, one=False, pop=None, xlim=(0.38, 1.0), qlab=None, marked=None, pop_words=None, extra_cap=''):
    """clouds = [(arm key, legend text, qs, ys, cells)]; (path or None, fit records). Colour = method, marker = case (equation key,
    high_q_plots.case_markers); one fitted curve per cloud over its data range; marked = [(arm key, q, y, cell)] crosses (rejected
    regime), NOT fitted. pop / xlim / qlab: the population line, x range and x label"""
    AP._ARM[0] = ARM
    clouds = [c for c in clouds if c[2]]
    if not clouds: return None, []
    allcells = [v for c in clouds for v in c[4]] + [m[3] for m in (marked or []) if len(m) > 3]
    cmk, cps = H.case_markers(allcells)
    fig, ax = AP._single(5.8, 8.4); ally, hs, fits = [], [], []
    for n, text, xs, ys, cells in clouds:
        H.pooled_points(ax, n, list(zip(xs, ys, cells)), cmk); ally += list(ys)
        hs.append(Line2D([0], [0], ls='none', marker='s', ms=6.5, mfc=AP.color_of(n), mec=AP.color_of(n), label=text))
        fit = fit_curve(xs, ys)
        rec = dict(kind=kind, arm=n, **(fit or dict(form=FORM, a=math.nan, b=math.nan, n=len(xs), r2=math.nan,
                                                    q_min=min(xs), q_max=max(xs), note='no fit: fewer than 3 points, fewer than 2 distinct q, or q outside [0, 1)')))
        fits.append(rec)
        if fit:
            fq, fy = fit_xy(fit)
            ax.plot(fq, fy, color=AP.color_of(n), ls='-', lw=1.6, marker='none', zorder=2, label=n + ' | fit')
            ally += [float(fy.min()), float(fy.max())]
            hs.append(Line2D([0], [0], color=AP.color_of(n), ls='-', lw=1.6, label=_fit_label(fit, AP.shown(n))))
    mk = [m for m in (marked or []) if _fin_pos(m[2]) and math.isfinite(m[1])]
    for n in dict.fromkeys(m[0] for m in mk):
        ax.plot([m[1] for m in mk if m[0] == n], [m[2] for m in mk if m[0] == n], zorder=5, label=n + ' | rejected',
                **GM.status_marker(AP.shown(n), GM.STATUS_REJECTED)); ally += [m[2] for m in mk if m[0] == n]
    if mk: hs += GM.status_proxies({GM.STATUS_REJECTED})
    ax.set_xlim(*xlim); ax.set_xticks([t for t in np.round(np.arange(0.0, 1.01, 0.1), 1) if xlim[0] <= t <= xlim[1]])
    ax.set_xlabel(qlab or H.QLAB)
    ax.set_yscale('log'); H.nice_log_ticks(ax, ally + ([1.0] if one else []))
    if one: GM.unity(ax)
    ax.set_box_aspect(1); ax.grid(True, which='major', lw=0.3, alpha=0.5); ax.set_ylabel(YLAB[kind])
    hs += H.case_key_handles(cmk, cps)
    fit_words = '; '.join(f"{AP.shown(r['arm'])}: " + (f"b = {r['b']:.3f}, a = {r['a']:.3f}, r2 = {r['r2']:.3f}, n = {r['n']}, q in [{r['q_min']:.3f}, {r['q_max']:.3f}]"
                                                         if math.isfinite(r['b']) else r.get('note', 'no fit')) for r in fits)
    cap = (H.Q_CAP + (COST_CAP if kind == COST else H.Y_CAP.get(kind, '')) + extra_cap + ' Fits: ' + FORM + ', drawn over the data '
           f'range only (never extrapolated): {fit_words}. Population: ' + (pop_words or H.POP_WORDS) +
           (f' Crossed (rejected regime, not fitted): {len(mk)}.' if mk else '') + ' ' + AP.arm_caption(ARM))
    p = AP._save(fig, path, f'{WHAT[kind]}\n{pop or H.POP}', hs, ncol=1, cap=cap)
    return p, fits


def passes_vs_q_canvas(vals, path, **kw):
    """iterations per time step against q_HERM, HERM + HERMES clouds and their fits; (path or None, [fit records])"""
    clouds = []
    for n, col in ((AT.BASE, 'base_passes_per_step'), (ARM, 'passes_per_step')):
        pts = [(v['base_q'], v[col], v) for v in vals if v.get('selected') and _fin_pos(v.get(col)) and math.isfinite(v['base_q'])]
        clouds.append((n, AP.shown(n), [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]))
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
    """both works over the HERM work of the same run (same N_t), HERM + HERMES clouds and fits;
    (path or None, [fit records], [left-out cells with reason])"""
    pts, om = cost_points(vals)
    qs = [p[0] for p in pts]; cells = [p[3] for p in pts]
    clouds = [(AT.BASE, AP.shown(AT.BASE) + BASE_COST_SUFFIX, qs, [p[1] for p in pts], cells),
              (ARM, AP.shown(ARM) + ARM_COST_SUFFIX, qs, [p[2] for p in pts], cells)]
    p, fits = _canvas(clouds, COST, path, one=True, extra_cap=f' Left out (no common-error value): {len(om)}.', **kw)
    return p, fits, om
