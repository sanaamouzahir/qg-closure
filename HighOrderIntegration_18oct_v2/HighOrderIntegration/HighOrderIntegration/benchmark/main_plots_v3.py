"""benchmark/main_plots_v3.py -- the MAIN plots of the 1-D v3 full-T results (Sanaa, 22 Oct): clearer, less crowded views of
tables that already exist. NOTHING is recomputed here: every plotted number is read from a table the fullT job wrote.

  cost_vs_error/  error at T vs C_meas, one PNG per (test group, M, setting)          <- cost_v1/<stem>/csv/cost_v1_cells.csv
  cost_vs_M/      equal-error cost ratio (ML arm / comparator) vs M, one PNG per setting <- csv/<stem>_equal_error.csv (every M)
  order/          error at T vs dt, legend p, one PNG per (test group, M, setting)     <- cost_v1_cells.csv + cost_v1_order.csv
  max_dt/         largest stable dt per scheme, one PNG per (test group, M, setting)   <- comparators: json/limits/<group>/ (bisection)
                                                                                         ML arms: cost_v1_stability.csv dt_max_stable
Every PNG: 2 x 2 panels, one per comparator PAIR (PAIRS below); each panel = the SANAA ML variants (ML_ARMS) + the two comparators of
the pair. No SANAA exact arm and no SANAA exact / quintic-predictor comparator (Sanaa, 22 Oct). Only the test groups (stems
compare_<group>_M<M>): the validation sets have no comparator.

  python -m HighOrderIntegration.benchmark.main_plots_v3 --root $R [--dry-run]
  python -m HighOrderIntegration.benchmark.main_plots_v3 --cost-root D --table-dir D --limits-root D --out D [--md-dir D]
Exit 2: no test stem found under the cost root; exit 3: stems found but 0 PNG written (never a silent success).

Defaults from --root R: cost-root = R/data/comparators/testing/png/<PKG> (<stem>/csv/cost_v1_*.csv), table-dir = the first of
.../<PKG>/csv, .../csv/<PKG>, .../png/<PKG>/csv holding *_equal_error.csv, limits-root =
R/data/comparators/testing/json/limits, out = R/data/comparators/testing/png/<PKG>_main_plots (PNG only), captions md =
R/data/comparators/testing/md/<PKG>_main_plots/captions.md (outside the png tree)."""
import os, re, sys, csv, json, math, argparse, collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .figures import equation_title
from ..io.naming import physics_label
from ..ml.training import splits
from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.fullT_plots import ARM_LABELS, TRACE_KEYS, TRACE_HUE

# the traced re-run's stop-rule arms (22 Oct): legend names and colours from fullT_plots (one source); line widths / markers here
TRACE_LABELS = {k: ARM_LABELS[k] for k in TRACE_KEYS}
TRACE_STYLE = {'N2drop': (1.4, 'X', 3.6), 'N2loopdrop': (1.1, 'x', 3.6), 'N2loop-Drate': (1.1, '<', 3.6), 'N2-Drate-pre': (1.3, '>', 3.0), 'N2loop-Drate-pre': (1.0, '<', 3.0), 'N2gate05': (1.3, '1', 4.0), 'N2gate10': (1.2, '2', 4.0), 'N2gate20': (1.1, '3', 4.0), 'N2loopgate10': (1.0, '4', 4.0), 'N2-q0': (1.3, 'd', 3.6), 'N2loop-q0': (1.0, 'd', 3.0), 'NEdrop': (1.4, 'X', 3.6), 'NEloopdrop': (1.1, 'x', 3.6), 'NE-Drate': (1.4, '>', 3.6), 'NEloop-Drate': (1.1, '<', 3.6),
               'N2-Drate': (1.2, 'h', 3.4), 'NE-Drate-pre': (1.3, '>', 3.0), 'NEloop-Drate-pre': (1.0, '<', 3.0), 'NEgate05': (1.3, '1', 4.0), 'NEgate10': (1.2, '2', 4.0), 'NEgate20': (1.1, '3', 4.0),
               'NEloopgate10': (1.0, '4', 4.0), 'NE-q0': (1.3, 'd', 3.6), 'NEloop-q0': (1.0, 'd', 3.0)}
TRACE_STYLE.update({k.replace('-', '_'): v for k, v in list(TRACE_STYLE.items()) if '-' in k})   # stage-1 '_' aliases of the '-' trace keys (same style)

PKG = 'Step1_NoML_Step2_NNcorrection_Step3_NNest'
# ---------------------------------------------------------------- the constants Sanaa may change
PAIRS = [('ARK3', 'ARK3-NI'), ('SDIRK3', 'SSPRK3'), ('ETDRK4', 'EXPRB43'), ('ROS3P', 'BDF4')]
ML_ARMS = [ARM_LABELS['est'], ARM_LABELS['NE'], ARM_LABELS['NEloop'], ARM_LABELS['N2'], ARM_LABELS['N2loop']] + [ARM_LABELS[k] for k in TRACE_LABELS]   # legend names (fullT_plots, binding)
ML_HUE = {ARM_LABELS['est']: '#d7191c', ARM_LABELS['NE']: '#1f4fd8', ARM_LABELS['NEloop']: '#1a9641',   # red / blue / green
          ARM_LABELS['N2']: '#9400d3', ARM_LABELS['N2loop']: '#ff9e00',
          **{ARM_LABELS[k]: c for k, c in TRACE_HUE.items()}}                                # + NN2 only: violet / amber
COMP_HUE = {'ARK3': '#000000', 'ARK3-NI': '#8c8c8c', 'SDIRK3': '#8c564b', 'SSPRK3': '#bcbd22',          # never red / blue / green
            'ETDRK4': '#9467bd', 'EXPRB43': '#ff7f0e', 'ROS3P': '#e377c2', 'BDF4': '#17becf'}
ERROR_LEVELS = (1e-3, 1e-6, 1e-8)   # cost_vs_M rows, used ONLY if the equal-error table carries a level column (LEVEL_COLS)
LEVEL_COLS = ('err_level', 'target')
HUE = dict(ML_HUE, **COMP_HUE)
EXCLUDED = ('SANAA exact', 'SANAA exact, comparator run', 'SANAA + quintic predictor', 'rHEM3', 'SANAA5-num', 'base')

STYLE = {'mathtext.fontset': 'cm', 'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 8, 'axes.linewidth': 0.8}
XERR = r'$\|u_N(T)-u(T)\|_2\,/\,\|u(T)\|_2$'
YCOST = r'$C_{\mathrm{meas}}=\sum_k n_k\pi_k/\pi_f$'
STEM = re.compile(r'^compare_(?P<group>[A-Za-z0-9]+)_M(?P<M>\d+)$')

# ---------------------------------------------------------------- readers (tables only)
def read_csv(p):
    if not os.path.isfile(p): return []
    with open(p, newline='', encoding='utf-8') as fh: return list(csv.DictReader(fh))

def f(v):
    try: x = float(v)
    except (TypeError, ValueError): return math.nan
    return x if math.isfinite(x) else math.nan

def tb(v): return str(v).strip().lower() in ('true', '1', 'yes')

def physics_of(setting):
    """cells / order / stability 'setting' (run label without Nt) -> physics label; kwargs json -> physics label via the equation"""
    s = str(setting)
    if s.startswith('{'): return None
    return s.split('__')[0]

_EQ = {}
def equations(group):
    """{physics label: (family, equation params)} of a test group's settings (splits.settings: the one definition)"""
    if group not in _EQ:
        d = {}
        try: S = splits.settings(group)
        except KeyError: S = []
        for fam, kw, _ in S:
            eq = splits.make_equation(fam, kw); d.setdefault(physics_label(eq), (fam, eq.params))
        _EQ[group] = d
    return _EQ[group]

def title(group, phys, M=None):
    fp = equations(group).get(phys)
    return equation_title(fp[0], fp[1], M) if fp else None

def limit(limits_root, group, phys, M, scheme):
    """the comparator's bisection file -> (dt_max, capped) or (nan, False) if missing / unreadable (never a fallback)"""
    p = os.path.join(limits_root, group, f'{phys}__N{M}__{scheme}.json')
    try:
        with open(p, encoding='utf-8') as fh: j = json.load(fh)
    except (OSError, ValueError) as e:
        print(f'main_plots_v3: limits {os.path.basename(p)}: {type(e).__name__}: left missing', flush=True); return math.nan, False
    if str(j.get('label', '')).split('__')[0] != phys or j.get('scheme') != scheme:
        print(f'main_plots_v3: limits {os.path.basename(p)}: label/scheme mismatch: left missing', flush=True); return math.nan, False
    return f(j.get('dt_max')), bool(j.get('capped'))

# NN2-only job (scripts/submit_nn2only_trace.sh): its own run folder <T>/<PKG>_NN2only (cost_v1/<stem>/csv, csv/); with --root
# its tables are merged in automatically when the folder exists (extra roots: only methods / arms the main tables lack)
NN2_RUN = PKG + '_NN2only'

def cost_table(stem, cost_root, name, extra=()):
    """cost_v1_<name>.csv rows of a stem from cost_root, plus the rows of each extra root whose method the tables read so far
    lack (the NN2-only arms; its base and comparator rows are the main tables' own and are not duplicated)"""
    rows = read_csv(os.path.join(cost_root, stem, 'csv', f'cost_v1_{name}.csv')); have = {r.get('method') for r in rows}
    for root in extra:
        add = [r for r in read_csv(os.path.join(root, stem, 'csv', f'cost_v1_{name}.csv')) if r.get('method') not in have]
        rows += add; have |= {r.get('method') for r in add}
    return rows

def equal_error_table(stem, table_dir, extra=()):
    """<stem>_equal_error.csv rows, plus the extra dirs' rows of arms the tables read so far lack"""
    rows = read_csv(os.path.join(table_dir, f'{stem}_equal_error.csv')); have = {r.get('arm') for r in rows}
    for d in extra:
        add = [r for r in read_csv(os.path.join(d, f'{stem}_equal_error.csv')) if r.get('arm') not in have]
        rows += add; have |= {r.get('arm') for r in add}
    return rows

def nn2_defaults(T):
    """(extra cost roots, extra table dirs, extra rows dirs) of the NN2-only run under the testing dir T: the first of
    <T>/png/<NN2_RUN>, <T>/<NN2_RUN>/cost_v1 holding a compare_* stem; tables / rows <T>/<NN2_RUN>/csv. Empty when absent."""
    if not T: return [], [], []
    c = next((d for d in (os.path.join(T, 'png', NN2_RUN), os.path.join(T, NN2_RUN, 'cost_v1')) if stems(d)), None)
    t = os.path.join(T, NN2_RUN, 'csv'); tt = [t] if os.path.isdir(t) else []
    return ([c] if c else []), tt, list(tt)

def stems(cost_root):
    out = []
    for d in sorted(os.listdir(cost_root)) if os.path.isdir(cost_root) else []:
        m = STEM.match(d)
        if m: out.append((d, m['group'], int(m['M'])))
    return out

# ---------------------------------------------------------------- figure frame
def frame():
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 9.0))
    return fig, list(axes.ravel())

def finish(fig, ttl, handles, out):
    if ttl: fig.suptitle(ttl, fontsize=8.5)
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.13, 1, 0.96 if ttl else 1), h_pad=2.0)
    os.makedirs(os.path.dirname(out), exist_ok=True); fig.savefig(out, dpi=150); plt.close(fig)
    return out

ML_STYLE = {ARM_LABELS['est']: (2.6, 'o', 5.0), ARM_LABELS['NE']: (1.9, '^', 4.2), ARM_LABELS['NEloop']: (1.2, 'D', 3.0),  # lw, marker, ms:
            ARM_LABELS['N2']: (1.5, 'v', 3.8), ARM_LABELS['N2loop']: (1.0, 'P', 3.4),
            **{ARM_LABELS[k]: st for k, st in TRACE_STYLE.items()}}
# decreasing widths / sizes so that coinciding ML curves stay visible (drawn in this order)

def proxies(names, labels=None):
    lab = labels or {}
    return [Line2D([0], [0], color=HUE[n], lw=ML_STYLE[n][0] if n in ML_HUE else 1.2, ls='-' if n in ML_HUE else '--',
                   marker=ML_STYLE[n][1] if n in ML_HUE else 's', ms=4, label=lab.get(n, n)) for n in names]

def draw_line(ax, xs, ys, n):
    if n in ML_HUE:
        lw, mk, ms = ML_STYLE[n]; ax.plot(xs, ys, color=HUE[n], lw=lw, ls='-', marker=mk, ms=ms, zorder=3)
    else: ax.plot(xs, ys, color=HUE[n], lw=1.2, ls='--', marker='s', ms=3, zorder=2)

def square_log(ax):
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_box_aspect(1); ax.grid(True, which='major', lw=0.3, alpha=0.5)

# ---------------------------------------------------------------- 1. cost vs error, 3. order
def stable_pts(rows, xkey, ykey):
    st = [r for r in rows if tb(r['stable']) and not tb(r['rejected_regime']) and f(r[xkey]) > 0 and f(r[ykey]) > 0]
    st.sort(key=lambda r: f(r['Nt']))
    return [f(r[xkey]) for r in st], [f(r[ykey]) for r in st]

def ladder_figs(stem, group, M, cost_root, out, kind, extra=()):
    cells = cost_table(stem, cost_root, 'cells', extra)
    order = {(physics_of(r['setting']), r['method']): f(r['order']) for r in cost_table(stem, cost_root, 'order', extra)}
    by = collections.defaultdict(list)
    for r in cells: by[physics_of(r['setting'])].append(r)
    files = []
    for phys, rs in sorted(by.items()):
        fig, axes = frame(); drawn = []
        for ax, pair in zip(axes, PAIRS):
            for n in ML_ARMS + list(pair):
                mine = [r for r in rs if r['method'] == n]
                xs, ys = stable_pts(mine, 'err', 'Cmeas') if kind == 'cost_vs_error' else stable_pts(mine, 'dt', 'err')
                if not xs: continue
                draw_line(ax, xs, ys, n)
                if n not in drawn: drawn.append(n)
            square_log(ax)
            if kind == 'cost_vs_error': ax.set_xlabel(XERR); ax.set_ylabel(YCOST); ax.invert_xaxis()
            else: ax.set_xlabel(r'$\Delta t$'); ax.set_ylabel(XERR)
        if not any(n in ML_HUE for n in drawn): plt.close(fig); print(f'main_plots_v3: {kind} {stem} {phys}: no ML arm point: not written', flush=True); continue
        names = [n for n in ML_ARMS if n in drawn] + [c for p in PAIRS for c in p if c in drawn]
        lab = {}
        if kind == 'order':
            for n in names:
                p = order.get((phys, n), math.nan); lab[n] = f'{n} ($p={p:.2f}$)' if math.isfinite(p) else n
        files.append(finish(fig, title(group, phys, M), proxies(names, lab), os.path.join(out, kind, f'{group}_M{M}', f'{phys}.png')))
    return files

# ---------------------------------------------------------------- 4. largest stable step
def maxdt_figs(stem, group, M, cost_root, limits_root, out, extra=()):
    """one dot per scheme (log axis, so no bars); open dot = a lower bound: comparator bisection file marked capped (the
    coarsest ladder rung was already stable), ML arm with no unstable rung in cost_v1_stability.csv (dt_max_stable = coarsest rung)"""
    stab = cost_table(stem, cost_root, 'stability', extra)
    arm = {(physics_of(r['setting']), r['method']): (f(r['dt_max_stable']), f(r.get('unstable')) == 0) for r in stab}
    files = []
    for phys in sorted({p for p, _ in arm}):
        fig, axes = frame(); drawn = []; lower = False
        for ax, pair in zip(axes, PAIRS):
            names = ML_ARMS + list(pair); got = []
            for k, n in enumerate(names):
                v, capped = arm.get((phys, n), (math.nan, False)) if n in ML_HUE else limit(limits_root, group, phys, M, n)
                if not v > 0: continue
                ax.plot([k], [v], ls='none', marker='o', ms=9, mew=2.0, color=HUE[n], mfc='white' if capped else HUE[n], zorder=3)
                got.append(v); drawn.append(n); lower = lower or capped
            ax.set_yscale('log'); ax.set_xticks([]); ax.set_xlim(-0.6, len(names) - 0.4); ax.set_box_aspect(1)
            if got: ax.set_ylim(min(got) / 3, max(got) * 3)
            ax.set_ylabel(r'$\Delta t_{\max}$'); ax.grid(True, axis='y', which='major', lw=0.3, alpha=0.5)
        if not any(n in ML_HUE for n in drawn): plt.close(fig); continue
        names = [n for n in ML_ARMS if n in drawn] + [c for p in PAIRS for c in p if c in drawn]
        hs = [Line2D([0], [0], ls='none', marker='o', ms=7, color=HUE[n], label=n) for n in names]
        if lower: hs.append(Line2D([0], [0], ls='none', marker='o', ms=7, mew=1.5, color='0.3', mfc='white', label=r'open: lower bound of $\Delta t_{\max}$'))
        files.append(finish(fig, title(group, phys, M), hs, os.path.join(out, 'max_dt', f'{group}_M{M}', f'{phys}.png')))
    return files

# ---------------------------------------------------------------- 2. cost vs M (equal-error table, every M of a case)
def case_group(group): return group[:-3] if group.endswith('hiM') else group     # T1 + T1hiM = the same physics

def costM_figs(all_stems, table_dir, out, extra=()):
    """equal_error rows of every stem -> per case (physics) {(level, arm, comparator): {M: ratio}}"""
    data = collections.defaultdict(lambda: collections.defaultdict(dict)); fam_of = {}; levcol = None
    for stem, group, M in all_stems:
        for r in equal_error_table(stem, table_dir, extra):
            a = ARM_LABELS.get(r.get('arm'), r.get('arm')); c = r.get('comparator')
            if a not in ML_HUE or c not in COMP_HUE: continue
            try: kw = json.loads(r['setting'])
            except (ValueError, TypeError): continue
            eq = splits.make_equation(r['family'], kw); phys = physics_label(eq)
            lc = next((k for k in LEVEL_COLS if k in r), None); levcol = levcol or lc
            lev = f(r[lc]) if lc else None
            v = f(r.get('Cmeas_ratio_arm_over_comp'))
            if math.isfinite(v) and v > 0: data[(case_group(group), phys)][(lev, a, c)][int(r.get('M') or M)] = v
            fam_of[(case_group(group), phys)] = (r['family'], eq.params)
    files = []
    for (cg, phys), d in sorted(data.items()):
        levels = [l for l in ERROR_LEVELS if any(k[0] is not None and math.isclose(k[0], l) for k in d)] if levcol else [None]
        if not levels: continue
        plt.rcParams.update(STYLE)
        fig, axes = plt.subplots(len(levels), len(PAIRS), figsize=(3.0 * len(PAIRS), 3.0 * len(levels) + 1.3), squeeze=False)
        Ms = sorted({M for v in d.values() for M in v})
        for i, lev in enumerate(levels):
            for j, pair in enumerate(PAIRS):
                ax = axes[i, j]
                for a in ML_ARMS:
                    for c, ls in zip(pair, ('-', '--')):
                        pts = d.get((lev, a, c)) if lev is None else next((v for k, v in d.items() if k[1] == a and k[2] == c and math.isclose(k[0], lev)), None)
                        if not pts: continue
                        xs = sorted(pts); ax.plot(xs, [pts[m] for m in xs], color=ML_HUE[a], ls=ls, lw=1.6, marker='o', ms=3.5)
                ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(Ms); ax.set_xticklabels([str(m) for m in Ms]); ax.minorticks_off(); ax.set_xlim(min(Ms) / 1.3, max(Ms) * 1.3)
                ax.set_box_aspect(1); ax.grid(True, lw=0.3, alpha=0.5); ax.set_xlabel(r'$M$')
                t = f'solid: {pair[0]}, dashed: {pair[1]}'
                if lev is not None: t = rf'$\|e(T)\|=10^{{{int(round(math.log10(lev)))}}}$: ' + t
                ax.set_title(t, fontsize=8)
                if j == 0: ax.set_ylabel(r'$C_{\mathrm{meas}}^{\mathrm{SANAA+NN}}\,/\,C_{\mathrm{meas}}^{\mathrm{comparator}}$ at equal $\|e(T)\|$', fontsize=8)
        fam, params = fam_of[(cg, phys)]
        hs = [Line2D([0], [0], color=ML_HUE[a], lw=1.8, label=a) for a in ML_ARMS if a in {k[1] for k in d}] + \
             [Line2D([0], [0], color='0.3', ls='-', label='first comparator of the panel'), Line2D([0], [0], color='0.3', ls='--', label='second comparator of the panel')]
        fig.suptitle(equation_title(fam, params), fontsize=8.5)
        fig.legend(handles=hs, loc='lower center', ncol=3, frameon=False, fontsize=7.5)
        fig.tight_layout(rect=(0, 1.0 / (3.0 * len(levels) + 1.3), 1, 0.95))
        p = os.path.join(out, 'cost_vs_M', cg, f'{phys}.png'); os.makedirs(os.path.dirname(p), exist_ok=True); fig.savefig(p, dpi=150); plt.close(fig)
        files.append(p)
    return files, levcol

# ---------------------------------------------------------------- driver
CAPTIONS = """# Main plots, 1-D full-T results ({pkg})

Every number is read from the fullT tables; nothing is recomputed. Panels: one per comparator pair {pairs}; each panel = the
SANAA ML variants (fixed colours: SANAA + NN3 red, SANAA + NN2 + NN3 out-of-loop blue, in-loop green; SANAA + NN2 only
(exact step 3) out-of-loop violet, in-loop amber, from the NN2-only run{nn2}) + the two comparators of the pair
(dashed, own colours). Only stable, non-rejected rungs are drawn.

- cost_vs_error/<group>_M<M>/<setting>.png: error at T vs C_meas (cost_v1_cells.csv). {n1} PNG.
- cost_vs_M/<group>/<setting>.png: the equal-error cost ratio ML arm / comparator vs M, from <stem>_equal_error.csv (median
  over the comparator's rungs of the arm's cost at the comparator's error; no level column in the table{lev}: one row). Solid =
  ratio to the first comparator of the panel, dashed = to the second; missing table entries are left missing. {n2} PNG.
- order/<group>_M<M>/<setting>.png: error at T vs dt; p in the legend from cost_v1_order.csv. {n3} PNG.
- max_dt/<group>_M<M>/<setting>.png: largest stable dt. Comparators: their bisection file (json/limits/<group>/; a file marked
  capped means the coarsest ladder rung was already stable: a lower bound). ML arms: no bisection was run: dt_max_stable of
  cost_v1_stability.csv = the largest stable rung of the ladder (a lower bound of the true limit, at most the ladder's coarsest
  step). Missing / unreadable bisection files are left missing. {n4} PNG.
"""

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root'); ap.add_argument('--cost-root'); ap.add_argument('--table-dir'); ap.add_argument('--limits-root')
    ap.add_argument('--out'); ap.add_argument('--md-dir'); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--extra-cost-root', action='append', help='another cost root (<stem>/csv/cost_v1_*.csv) whose arms the main one lacks (default with --root: the NN2-only run, if present)')
    ap.add_argument('--extra-table-dir', action='append', help='another dir of <stem>_equal_error.csv (default with --root: <T>/<PKG>_NN2only/csv, if present)')
    a = ap.parse_args(argv)
    T = os.path.join(a.root, 'data', 'comparators', 'testing') if a.root else None
    cost_root = a.cost_root or (T and os.path.join(T, 'png', PKG))     # where the fullT job's cost_v1 tables live (<stem>/csv/cost_v1_*.csv)
    table_dir = a.table_dir or (T and next((d for d in (os.path.join(T, PKG, 'csv'), os.path.join(T, 'csv', PKG), os.path.join(T, 'png', PKG, 'csv'))
                                             if os.path.isdir(d) and any(x.endswith('_equal_error.csv') for x in os.listdir(d))), os.path.join(T, PKG, 'csv')))
    limits_root = a.limits_root or (T and os.path.join(T, 'json', 'limits')); out = a.out or (T and os.path.join(T, 'png', f'{PKG}_main_plots'))
    md_dir = a.md_dir or (T and os.path.join(T, 'md', f'{PKG}_main_plots'))
    if not (cost_root and table_dir and limits_root and out): ap.error('--root, or all of --cost-root --table-dir --limits-root --out')
    dc, dt, _ = nn2_defaults(T)
    xc = a.extra_cost_root if a.extra_cost_root is not None else dc; xt = a.extra_table_dir if a.extra_table_dir is not None else dt
    S = stems(cost_root)
    print(f'main_plots_v3: {len(S)} test stems under {cost_root}: ' + ', '.join(s for s, _, _ in S), flush=True)
    print(f'main_plots_v3: equal-error tables from {table_dir}; limits from {limits_root}', flush=True)
    print(f'main_plots_v3: extra arms (NN2 only) from cost roots {xc or "none"}, tables {xt or "none"}', flush=True)
    if not S:
        print(f'main_plots_v3: ERROR: no compare_<group>_M<M> folder under {cost_root} (expected <stem>/csv/cost_v1_cells.csv): '
              'nothing to plot; pass --cost-root', file=sys.stderr, flush=True); return 2
    for s, g, M in S:
        ok = [os.path.isfile(os.path.join(cost_root, s, 'csv', f'cost_v1_{t}.csv')) for t in ('cells', 'order', 'stability')]
        print(f'  {s}: cells/order/stability {ok}  equal_error {os.path.isfile(os.path.join(table_dir, s + "_equal_error.csv"))}  '
              f'limits dir {os.path.isdir(os.path.join(limits_root, g))}', flush=True)
    if a.dry_run: print(f'(dry run) output -> {out}; captions -> {md_dir}'); return 0
    n = collections.Counter()
    for s, g, M in S:
        n['cost_vs_error'] += len(ladder_figs(s, g, M, cost_root, out, 'cost_vs_error', xc))
        n['order'] += len(ladder_figs(s, g, M, cost_root, out, 'order', xc))
        n['max_dt'] += len(maxdt_figs(s, g, M, cost_root, limits_root, out, xc))
    fm, levcol = costM_figs(S, table_dir, out, xt); n['cost_vs_M'] = len(fm)
    if md_dir:
        os.makedirs(md_dir, exist_ok=True)
        with open(os.path.join(md_dir, 'captions.md'), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(CAPTIONS.format(pkg=PKG, pairs=', '.join(f'({x}, {y})' for x, y in PAIRS), n1=n['cost_vs_error'], n2=n['cost_vs_M'],
                                     n3=n['order'], n4=n['max_dt'], nn2=(' (' + ', '.join(xc) + ')') if xc else ': not found', lev=f" (level column '{levcol}' found: rows = {ERROR_LEVELS})" if levcol else ''))
    bad = [os.path.join(dp, x) for dp, _, fs in os.walk(out) for x in fs if not x.endswith('.png')] if os.path.isdir(out) else []
    if bad: print(f'main_plots_v3: WARNING: non-PNG files in the png tree: {bad[:5]}', flush=True)
    print('main_plots_v3: PNG written: ' + ', '.join(f'{k} {n[k]}' for k in ('cost_vs_error', 'cost_vs_M', 'order', 'max_dt')) + f' -> {out}', flush=True)
    if sum(n.values()) == 0:
        print(f'main_plots_v3: ERROR: {len(S)} stem(s) found but 0 PNG written (no ML-arm point in any table): check the inputs',
              file=sys.stderr, flush=True); return 3
    return 0

if __name__ == '__main__':
    sys.exit(main())
