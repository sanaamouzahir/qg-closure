"""benchmark/high_q_cost_error.py -- cost against error, arm against base, for the high-q curves job (Sanaa, 26 Oct 2026, item 6).
PLOTS ONLY: every plotted number is a stored column (err, C_meas of the rows tables / high_q_plots.cell_values); nothing re-priced.

  pairs_canvas(vals, path)            ONE canvas over every selected high-q cell: the (error, C_meas) point of base and of the arm,
                                      the two points of a cell joined by a thin grey line; filled = main campaign, open = unseen
                                      equations. Returns (path or None, [left-out cells with reason]).
  rows_cost_vs_error_vs_base(...)     the per-case cost_vs_error_vs_base canvas (this arm + base, curve over ALL Nt rungs) drawn
                                      from the ROWS table, for groups with no compare cells table (unseen-equation M 256 groups):
                                      the same canvas as arm_plots.ladder_kinds' cost_vs_error_vs_base branch, from its helpers.
Population: selected high-q cells (high_q_plots.POP) on the pairs canvas; stable, non-rejected rungs (arm_plots._ok) on the curves."""
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, NullLocator
from . import arm_tree as AT
from . import arm_plots as AP
from . import main_plots_v3 as MP
from . import high_q_plots as H
from .figures import equation_title

KIND = 'cost_vs_error_vs_base'
WHAT = 'Cost and error of each selected high-$q$ cell, base and arm'
FILL_MAIN = 'filled: main campaign (test groups 1 and 5)'
FILL_GEN = 'open: unseen equations'


def _campaign(v): return 'gen' if v.get('source') == H.GEN_SUB else 'main'


def _pos(x): return isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def _x_log_ticks(ax, vals):
    """round labelled ticks on the log x axis (arm_plots.round_log_ticks, the one tick rule)"""
    AP.round_log_ticks(ax, [x for x in vals if _pos(x)], 'x')


def _mk_fill(n, camp):
    st = H._mk(n)
    if camp == 'gen': st.update(mfc='none', mec=AP.color_of(n), mew=1.0)
    return st


def pairs_canvas(vals, path, what=None, pop=None):
    """x = error (log, inverted: finer to the right, as every cost-vs-error canvas), y = C_meas (log); per selected cell the base
    point (base_err, base_Cmeas) and the arm point (err, Cmeas) joined by a thin grey line. A cell with a non-finite or
    non-positive value is left out (whole cell) with the reason. Returns (path or None, left out)"""
    AP._ARM[0] = H.ARM
    pts = {(n, c): ([], []) for n in (AT.BASE, H.ARM) for c in ('main', 'gen')}
    pairs, om = [], []
    for v in vals:
        if not v.get('selected'): continue
        b, a = (v.get('base_err'), v.get('base_Cmeas')), (v.get('err'), v.get('Cmeas'))
        bad = [nm for nm, x in (('base error', b[0]), ('base C_meas', b[1]), ('arm error', a[0]), ('arm C_meas', a[1])) if not _pos(x)]
        if bad:
            om.append(dict(H.cell_id(v), reason='not finite or not positive: ' + ', '.join(bad))); continue
        c = _campaign(v)
        for n, p in ((AT.BASE, b), (H.ARM, a)):
            pts[(n, c)][0].append(p[0]); pts[(n, c)][1].append(p[1])
        pairs.append((b, a))
    if not pairs: return None, om
    fig, ax = AP._single()
    for b, a in pairs: ax.plot([b[0], a[0]], [b[1], a[1]], lw=0.6, color='0.6', zorder=1, label='_pair')
    for (n, c), (xs, ys) in pts.items():
        if xs: ax.plot(xs, ys, label=f'{n} | {c}', color=AP.color_of(n), **_mk_fill(n, c))
    MP.square_log(ax)
    xs_all = [x for p in pairs for x in (p[0][0], p[1][0])]; ys_all = [y for p in pairs for y in (p[0][1], p[1][1])]
    _x_log_ticks(ax, xs_all)
    AP.round_log_ticks(ax, ys_all, 'y')
    ax.set_xlabel(AP.XERR); ax.set_ylabel(AP.YCOST); ax.invert_xaxis()
    strip = lambda n, **k: {x: y for x, y in dict(H._mk(n), **k).items() if x != 'zorder'}
    hs = [Line2D([0], [0], color=AP.color_of(n), label=AP.shown(n), **strip(n)) for n in (AT.BASE, H.ARM)]
    camps = {c for (n, c), (xs, _) in pts.items() if xs}
    if camps == {'main', 'gen'}:
        hs += [Line2D([0], [0], ls='none', marker='o', ms=5.0, mfc='0.45', mec='white', mew=0.6, label=FILL_MAIN),
               Line2D([0], [0], ls='none', marker='o', ms=5.0, mfc='none', mec='0.45', mew=1.0, label=FILL_GEN)]
    return AP._save(fig, path, f'{what or WHAT},\n{pop or H.POP}', hs, ncol=1, bottom=(0.45 + 0.2 * len(hs)) / 5.8), om


def rows_cost_vs_error_vs_base(key, g, M, rows, root, campaign, run):
    """cost_vs_error_vs_base from the rows table of one (group, M): per (family, setting) where this arm has a plottable rung,
    this arm + base over every stable, non-rejected Nt rung (AP._pts on err / AP.cost_of), the canvas of arm_plots.ladder_kinds"""
    AP._ARM[0] = key
    by = AP._by_setting(rows, 'arm'); out = []; gw = AT.group_words(g, M)
    xy = lambda rs: AP._pts(rs, 'err', AP.cost_of)
    for (fam, st), arms in sorted(by.items()):
        if not xy(arms.get(key, []))[0]: continue
        stem, params = AP.setting_info(fam, st)
        fig, ax = AP._single(); drawn = []; ys_all = []
        for n in AP._who(key):
            xs, ys = xy(arms.get(n, []))
            if xs: AP._line(ax, xs, ys, n); drawn.append(n); ys_all += ys
        MP.square_log(ax); ax.set_xlabel(AP.XERR); ax.set_ylabel(AP.YCOST); ax.invert_xaxis()
        AP.round_log_ticks(ax, [x for l in ax.get_lines() for x in l.get_xdata()], 'x')   # as arm_plots.ladder_kinds
        AP.round_log_ticks(ax, ys_all, 'y')
        out.append(AP._save(fig, AP._png(root, campaign, key, KIND, run, gw, stem), equation_title(fam, params, M),
                            [AP._proxy(n) for n in drawn]))
    return out
