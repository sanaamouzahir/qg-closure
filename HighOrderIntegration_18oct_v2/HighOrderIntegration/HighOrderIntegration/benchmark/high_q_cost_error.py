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
from . import gm_style as GM

KIND = 'cost_vs_error_vs_base'
WHAT = 'Work' + GM.DASH + 'precision of each selected run, HERM and HERMES'
PAIRS_CAP = ('One point per run and method: x = ' + GM.ERR_T_WORDS + '; y = work (' + GM.WORK_WORDS + ') Error decreasing to the right. '
             'The HERM and HERMES points of the same run (same case, M, N_t) are joined by a thin grey line. Colour = method, marker = '
             'the case (equation key below the axes). ')


def _pos(x): return isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def pairs_canvas(vals, path, what=None, pop=None, pop_words=None):
    """x = eps_T (log, inverted: finer to the right, as every work-precision canvas), y = work (log); per selected run the HERM
    point and the HERMES point joined by a thin grey line; marker = case. A run with a non-finite or non-positive value is left out
    (whole run) with the reason. Returns (path or None, left out)"""
    AP._ARM[0] = H.ARM
    pairs, om, cells = [], [], []
    for v in vals:
        if not v.get('selected'): continue
        b, a = (v.get('base_err'), v.get('base_Cmeas')), (v.get('err'), v.get('Cmeas'))
        bad = [nm for nm, x in (('HERM error', b[0]), ('HERM work', b[1]), ('HERMES error', a[0]), ('HERMES work', a[1])) if not _pos(x)]
        if bad:
            om.append(dict(H.cell_id(v), reason='not finite or not positive: ' + ', '.join(bad))); continue
        pairs.append((b, a, v)); cells.append(v)
    if not pairs: return None, om
    cmk, cps = H.case_markers(cells)
    fig, ax = AP._single(5.8, 8.4)
    for b, a, v in pairs: ax.plot([b[0], a[0]], [b[1], a[1]], lw=0.6, color='0.6', zorder=1, label='_pair')
    for n, k in ((AT.BASE, 0), (H.ARM, 1)):
        H.pooled_points(ax, n, [(p[k][0], p[k][1], p[2]) for p in pairs], cmk)
    MP.square_log(ax)
    xs_all = [x for p in pairs for x in (p[0][0], p[1][0])]; ys_all = [y for p in pairs for y in (p[0][1], p[1][1])]
    ax.set_xlabel(GM.ERR_T); ax.set_ylabel(GM.WORK_SHORT); ax.invert_xaxis()
    AP.round_log_ticks(ax, xs_all, 'x'); AP.round_log_ticks(ax, ys_all, 'y')
    hs = H.method_handles((AT.BASE, H.ARM)) + H.case_key_handles(cmk, cps)
    cap = PAIRS_CAP + 'Population: ' + (pop_words or H.POP_WORDS) + f' Left out (a non-finite value): {len(om)}. ' + AP.arm_caption(H.ARM)
    return AP._save(fig, path, f'{what or WHAT}\n{pop or H.POP}', hs, ncol=1, cap=cap), om


def rows_cost_vs_error_vs_base(key, g, M, rows, root, campaign, run):
    """cost_vs_error_vs_base from the rows table of one (group, M): per (family, setting) where this arm has a plottable rung,
    HERMES + HERM over every stable Nt rung (arm_plots.ladder_canvas: run-status markers), the canvas of arm_plots.ladder_kinds"""
    AP._ARM[0] = key
    by = AP._by_setting(rows, 'arm'); out = []; gw = AT.group_words(g, M); fbi = AP.fallback_index(rows)
    xy = lambda rs: AP._pts(rs, 'err', AP.cost_of)
    for (fam, st), arms in sorted(by.items()):
        if not xy(arms.get(key, []))[0]: continue
        stem, params = AP.setting_info(fam, st)
        fig, ax = AP._single(); drawn, sts = AP.ladder_canvas(ax, arms, AP._who(key), 'cost', fbi)
        AP.round_log_ticks(ax, [x for l in ax.get_lines() for x in l.get_xdata()], 'x')
        AP.round_log_ticks(ax, [x for l in ax.get_lines() for x in l.get_ydata()], 'y')
        out.append(AP._save(fig, AP._png(root, campaign, key, KIND, run, gw, stem), GM.header(AP.TITLE[KIND], fam, params, M),
                            [AP._proxy(n) for n in drawn] + GM.status_proxies(sts), cap=AP._caps(KIND)))
    return out
