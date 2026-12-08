"""herm_plots_v2.py -- paper-quality plots of the 1-D HERM rerun (HERM = the plain fixed-point iteration u_{k+1} = Phi(u_k) of the
linearly implicit exponential scheme, no network). Version 2, 5 Nov 2026, per experiments/spec/HERM_1D_PLOTS_V2_spec.md. Replaces the
canvases of hermes_plots.py (kept unchanged beside it); same inputs, same CLI, same cost convention, nothing re-simulated or re-priced.

  python herm_plots_v2.py --json DIR_OR_FILE [...] --out NEW_FOLDER [--norm l2|linf] [--eps 1e-3,1e-6,1e-8]
         [--baselines ARK3,BDF4,ETDRK4,SSPRK3] [--regimes STEM_DIFFUSION,STEM_TRANSPORT] [--composite-M 256,2048]
         [--detail-M 1024] [--composite-eps 1e-8] [--only STEM_SUBSTRING[:M][,...]] [--flat | --by-case] [--combined-M 1024]
         [--exact | --exact-only]

--exact (8 Nov 2026): every equal-error figure uses the EXACT integer pairs stored in the per-case files (equal_error_exact of each
HERM run: N* = the smallest whole comparator step count whose stable error <= that HERM run's error, N*-1 measured and missing or
unstable), never the interpolation. An exact pair exists only at each HERM run's own error, so the fixed-eps work-vs-M figures are
replaced by: work of HERM and of each comparator at N* against the HERM dt (per case and M), the work ratio against M (per equation)
and against the measured q (all cases). Runs without a pair are drawn as a marked gap. --exact-only renders only those figures.
v3 (9 Nov 2026): titles name the matched error eps* by its norm; no marker-style legend entries (captions explain the markers);
every work-ratio axis linear; the ratio against M is drawn as one curve per comparator, one PNG per decade error level
(file names ..._eps1e-06), from the one HERM run per M within half a decade of the level; numbers and pairs unchanged.
9 Nov 2026 (all cases): --json may be the CAMPAIGN folder; every run folder of the g7 halves rules in it is merged (job 1904765 plus
the missing-resolution runs of ml/hermes_1d_missing_M, which land beside it), a (case, M) in two run folders is refused. Every run
writes coverage_herm_plots_v2.csv: one row per (case, M) with its q class (low q = every recorded q < 0.4), the figures that drew it
and the reason for every expected kind it is absent from; a case silently skipped by a core kind exits 3. No q filter anywhere.
10 Nov 2026 (Sanaa's rulings after the cost audit herm_1d_cost_audit_20261110, revised the same day, binding):
  * the cost is NOT scaled: work = cost_feq, the priced work after the start, exactly as before. The start of every run (its steps,
    time, share) is recorded in cost_rows.csv, never fed to a plot.
  * runs whose start covers >= 25 % of the steps: hollow marker with a centre dot, listed in captions.txt, never dropped.
  * stability-limited exact pairs (N*-1 unstable and err(N*) < eps*/10): a star in the method colour (captions.txt explains it).
  * fallback-dominated HERM runs are left out of the ratio-vs-dt panels (as the vs-M and vs-q figures already did).
  * every ratio axis is logarithmic; the work label is "work (RHS-evaluation equivalents)".
  * every multi-panel figure whose panels show one quantity carries ONE x label and ONE y label for the whole figure.
  * --by-case: one sub-folder per equation with all its PNGs, cross_case/ for the regime composites and the ratio-vs-q figure,
    and in the output folder itself the combined figures, one panel per case: A the ratio at equal error vs M (one PNG per
    decade level, M linear), B error vs dt and C work vs error (one PNG per M each).

Output (PNG only, never PDF): NEW_FOLDER/<kind>/herm/<file>.png, one captions.txt per folder (or, with --flat, every PNG and one
captions.txt in NEW_FOLDER itself), NEW_FOLDER/composites/ (2x2 / 1x2 composites built
from the data, not pasted), NEW_FOLDER/manifest_herm_plots_v2.csv (kind, png, source data files). The output folder must not
exist. Exit 0 ok; 2 input error; 3 a kind with plottable data wrote nothing, a cost breakdown failed its sum check, or a forbidden
name reached a canvas or a caption.

Derived numbers (the only ones): mean iterations per step = (passes_total - passes_start) / steps_main; fallback fraction =
substep_fallbacks / steps_main; fitted order = least-squares slope over a stated window; largest completed step; work at a target
error by log-log interpolation between the two tested runs that bracket it (as hermes_plots.cost_at, never extrapolated)."""
import os, re, sys, csv, json, math, argparse, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.text
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter, LogLocator, FixedLocator, FixedFormatter, MaxNLocator, LogFormatterSciNotation

SCHEMA = 'hermes_1d_rerun_v1'
JSON_HERM = 'HERMES'               # the scheme name inside the JSON records (never shown)
HERM = 'HERM'                      # the name on every canvas and caption
COMPARATORS = ['ARK3', 'ARK3-NI', 'SDIRK3', 'SSPRK3', 'ETDRK4', 'EXPRB43', 'ROS3P', 'BDF4']
PAIRS = [('ARK3', 'ARK3-NI'), ('SDIRK3', 'SSPRK3'), ('ETDRK4', 'EXPRB43'), ('ROS3P', 'BDF4')]     # the supplement's 2x2 grouping
METHODS = [HERM] + COMPARATORS
# ONE colour / marker / line style per method on every figure (HERM keeps the blue it had on every earlier canvas)
MSTYLE = {
    HERM:      dict(color='#002db3', marker='o', ls='-',  lw=1.5, ms=4.2),
    'ARK3':    dict(color='#000000', marker='s', ls='--', lw=0.9, ms=2.8),
    'ARK3-NI': dict(color='#8c8c8c', marker='D', ls='--', lw=0.9, ms=2.6),
    'SDIRK3':  dict(color='#8c564b', marker='v', ls='-.', lw=0.9, ms=3.0),
    'SSPRK3':  dict(color='#bcbd22', marker='^', ls=':',  lw=1.1, ms=3.0),
    'ETDRK4':  dict(color='#9467bd', marker='P', ls='--', lw=0.9, ms=3.2),
    'EXPRB43': dict(color='#ff7f0e', marker='X', ls='-.', lw=0.9, ms=3.2),
    'ROS3P':   dict(color='#e377c2', marker='<', ls=':',  lw=1.1, ms=3.0),
    'BDF4':    dict(color='#17becf', marker='>', ls='--', lw=0.9, ms=3.0),
}
METHOD_WORDS = {
    HERM: 'HERM (fixed-point iteration of the linearly implicit exponential scheme)',
    'ARK3': 'ARK3 (third-order additive implicit-explicit Runge-Kutta)',
    'ARK3-NI': 'ARK3-NI (ARK3 without iteration of its implicit stages)',
    'SDIRK3': 'SDIRK3 (third-order singly diagonally implicit Runge-Kutta)',
    'SSPRK3': 'SSPRK3 (third-order explicit strong-stability-preserving Runge-Kutta)',
    'ETDRK4': 'ETDRK4 (fourth-order exponential time-differencing Runge-Kutta)',
    'EXPRB43': 'EXPRB43 (fourth-order exponential Rosenbrock)',
    'ROS3P': 'ROS3P (third-order Rosenbrock)',
    'BDF4': 'BDF4 (fourth-order backward differentiation formula)'}
HUE = MSTYLE[HERM]['color']
BASELINES_DEFAULT = ['ARK3', 'BDF4', 'ETDRK4', 'SSPRK3']
REGIMES_DEFAULT = ['test_group_1__heater__S_55__tau_0p055__width_0p45__kappa0_1p1__n_exp_3',
                   'test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3']
REGIME_WORDS = ('diffusion-dominated', 'front / transport')
FS = 8.0
STYLE = {'mathtext.fontset': 'cm', 'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': 7.0,
         'xtick.labelsize': 7.0, 'ytick.labelsize': 7.0, 'axes.linewidth': 0.7, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
         'pdf.fonttype': 42, 'ps.fonttype': 42}
DPI = 300
W1, W2 = 3.5, 7.0                  # printed widths (inches): one column, full text width
ERRLAB_BY = {'l2': r'$\|u_{\Delta t}(T)-u(T)\|_2\,/\,\|u(T)\|_2$',
             'linf': r'$\|u_{\Delta t}(T)-u(T)\|_\infty\,/\,\|u(T)\|_\infty$'}
ERRLAB = ERRLAB_BY['l2']           # set from --norm in run()
# v3 (9 Nov 2026): the matched error eps* named by its norm in every equal-error title (hermes_core: err_T_rel_l2 =
# |u - u_ref|_2 / |u_ref|_2, err_T_rel_linf = max|u - u_ref| / max|u_ref|, u_ref = the Radau IIA reference at T)
EPSLAB_BY = {'l2': r'$\epsilon^* = \|u(T)-u_{\mathrm{ref}}(T)\|_2\,/\,\|u_{\mathrm{ref}}(T)\|_2$',
             'linf': r'$\epsilon^* = \|u(T)-u_{\mathrm{ref}}(T)\|_\infty\,/\,\|u_{\mathrm{ref}}(T)\|_\infty$'}
EPSLAB = EPSLAB_BY['l2']           # set from --norm in run()
WORKLAB = 'work (RHS-evaluation equivalents)'
START_EXTRAP = 0.25                # start covering >= 25 % of the steps: per-time work extrapolated from few steps (marked, listed)
STAB_GAP = 10.0                    # stability-limited pair: N*-1 unstable and err(N*) < eps*/STAB_GAP
ERRDEF = {'l2': 'relative error at T = ||u_dt(T) - u(T)||_2 / ||u(T)||_2 over all M grid points',
          'linf': 'relative error at T = ||u_dt(T) - u(T)||_inf / ||u(T)||_inf over all M grid points'}
ERRCOL = {'l2': 'err_T_rel_l2', 'linf': 'err_T_rel_linf'}
REFDEF = ('u(T) is a Radau IIA (order 5) reference solution of the same semi-discrete system (relative tolerance 1e-12); '
          'u_dt(T) is the method after N time steps of size dt = T/N.')
COSTDEF = ('Work = sum_k n_k p_k / p_f in right-hand-side evaluation equivalents (priced work in units of one RHS evaluation, not a '
           'count of RHS evaluations): n_k is the exact count of operation k over the run after the start phase (every attempt, '
           'rejected ones included, every fallback piece, and the error estimates), p_k its unit price measured on the same node for '
           'this equation and grid, p_f the price of one right-hand-side evaluation. Feature builds and bookkeeping (norms, secants, '
           'stop tests) are not counted. The start phase is excluded for every method alike (HERM: the one-step start that builds the '
           'history of the multistep formula over its first 3 steps; one-step methods: the ramp of their first step; BDF4: its first 3 '
           'steps taken from the reference); its cost is recorded separately in the data. Runs whose start covers at least 25 % of '
           'the steps (e.g. HERM N <= 12) are drawn hollow with a centre dot: their work counts only the few steps after the start. '
           'Start steps of every run: cost_rows.csv.')
FALLBACKDEF = ('Fallback: a HERM step whose fixed-point iteration fails is redone as two steps of dt/2; a failed half is halved again, '
               'down to dt/16.')
STATUS = ('direct', 'retries', 'fallback_all', 'failed')
STATUS_WORDS = {'direct': r'HERM: no fallback to $\Delta t/2$',
                'retries': r'HERM: fallback to $\Delta t/2$ on some steps',
                'fallback_all': r'HERM: mostly fallback to $\Delta t/2$ (rejected)',
                'failed': 'HERM: did not reach $T$'}
STATUS_PLAIN = {'direct': 'completed with no fallback', 'retries': 'completed, some steps redone by the fallback',
                'fallback_all': 'fallback-dominated (flagged rejected)', 'failed': 'did not reach T'}
COMPONENT_WORDS = collections.OrderedDict([
    ('pass', 'fixed-point iterations'), ('einv', r'$E^{-1}$ setups and solves'), ('main', 'other step work'),
    ('newton', 'iteration vector algebra'), ('est', 'error estimate'), ('pred', 'predictor'), ('start', 'start-up'),
    ('gmres', 'Krylov iterations'), ('jacbuild', 'Jacobian builds'), ('precond_build', 'preconditioner builds'),
    ('phi', r'$\varphi$-function evaluations')])
COMP_COLORS = {'pass': '#4c78a8', 'einv': '#f58518', 'main': '#54a24b', 'newton': '#e45756', 'est': '#72b7b2', 'pred': '#b279a2',
               'start': '#ff9da6', 'gmres': '#9d755d', 'jacbuild': '#bab0ac', 'precond_build': '#eeca3b', 'phi': '#2f4b7c'}
FORBIDDEN = re.compile(r'hermes|picard|piccard|\bplain\b|sanaa|\bbase\b|rhem|\bhoi\b|nn\d|\bg\d\b|g7_|g8|test_group|_halves|\bF\d+\b', re.I)
SUB = 'herm'
KIND_FILE = {  # descriptive file-name prefix of each kind in the flat layout
    'order_of_accuracy_base_only': 'temporal_convergence_HERM',
    'order_of_accuracy_vs_comparators': 'temporal_convergence_by_method',
    'order_of_accuracy_vs_comparators_full': 'temporal_convergence_all_baselines',
    'passes_per_step_base_only': 'iterations_per_step_HERM',
    'fallbacks_base_only': 'steps_needing_fallback_HERM',
    'largest_stable_step_base_only': 'largest_completed_step_vs_resolution_HERM',
    'largest_stable_step_vs_comparators': 'largest_completed_step_by_method',
    'cost_vs_error_base_only': 'work_precision_HERM',
    'cost_vs_error_ladder_with_fallback_rungs': 'work_precision_HERM_fallback_and_retries',
    'cost_vs_error_vs_comparators': 'work_precision_by_method',
    'cost_vs_error_vs_comparators_full': 'work_precision_all_baselines',
    'cost_breakdown': 'work_breakdown_HERM',
    'cost_vs_M_at_equal_error_vs_comparators': 'work_at_matched_error_vs_resolution',
    'cost_vs_M_at_equal_error_vs_comparators_full': 'work_at_matched_error_vs_resolution_all_baselines',
    'exact_work_at_equal_error_vs_dt': 'work_at_exact_matched_error_vs_dt',
    'exact_ratio_at_equal_error_vs_dt_full': 'work_ratio_at_exact_matched_error_vs_dt_all_baselines',
    'exact_ratio_at_equal_error_vs_M': 'work_ratio_at_exact_matched_error_vs_resolution',
    'exact_ratio_at_equal_error_vs_q': 'work_ratio_at_exact_matched_error_vs_q',
    'combined_order_vs_dt': 'temporal_convergence_by_method',
    'combined_work_vs_error': 'work_precision_by_method',
    'combined_ratio_at_equal_error_vs_M': 'work_ratio_at_exact_matched_error_vs_resolution'}
KINDS = ('order_of_accuracy_base_only', 'order_of_accuracy_vs_comparators', 'order_of_accuracy_vs_comparators_full',
         'passes_per_step_base_only', 'fallbacks_base_only', 'largest_stable_step_base_only', 'largest_stable_step_vs_comparators',
         'cost_vs_error_base_only', 'cost_vs_error_ladder_with_fallback_rungs', 'cost_vs_error_vs_comparators',
         'cost_vs_error_vs_comparators_full', 'cost_breakdown', 'cost_vs_M_at_equal_error_vs_comparators',
         'cost_vs_M_at_equal_error_vs_comparators_full', 'exact_work_at_equal_error_vs_dt', 'exact_ratio_at_equal_error_vs_dt_full',
         'exact_ratio_at_equal_error_vs_M', 'exact_ratio_at_equal_error_vs_q', 'composites', 'combined_order_vs_dt', 'combined_work_vs_error',
         'combined_ratio_at_equal_error_vs_M')
MAIN_KINDS = ('combined_ratio_at_equal_error_vs_M', 'combined_order_vs_dt', 'combined_work_vs_error')   # --by-case: in the output folder itself
CROSS = 'cross_case'               # --by-case: the regime composites and the ratio-vs-q figure
STATUSES_JSON = ('ok', 'rejected_regime', 'unstable', 'failed', 'not_run')
CASE_REQ = ('case_stem', 'M_grid', 'test_group', 'family', 'setting', 'title_tex', 'title_tex_all_M', 'T', 'cost_convention')
ROW_REQ = ('scheme', 'Nt', 'dt', 'err_T_rel_l2', 'err_T_rel_linf', 'cost_feq', 'cost_components_feq', 'bookkeeping_excluded_feq',
           'counts', 'status', 'stable', 'rejected_regime')
COUNT_REQ = ('steps_main', 'passes_total', 'passes_start', 'substep_fallbacks', 'pass_cap_rejects')
ROW_KEEP = ROW_REQ + ('start_fraction', 'ref_floor', 'run_kind', 'C_start_feq', 'start_span_steps', 'q_map', 'dt_over_h_rk3',
                      'equal_error_exact', 'T', 'cost_feq_with_start', 'C_est_start_feq')
COUNT_KEEP = COUNT_REQ + ('rate_gt1_rejects', 'slow_cap_rejects', 'other_rejects', 'max_halving_depth')

# plain-English case names (short = panel title, long = caption) and the equations whose stored title carries an internal family code
NAMES = [  # (substring of case_stem, short, long)
    ('heater', 'heated rod', 'heated rod (nonlinear conduction with a switched-on source)'),
    ('hotspot', 'hot spot', 'hot spot spreading by nonlinear conduction'),
    ('burgers__case_sindecay', 'viscous Burgers, sine decay', 'viscous Burgers, decaying sine wave'),
    ('burgers_steep_shock', 'viscous Burgers, steep shock', 'viscous Burgers, steep shock'),
    ('bistable_burgers_two_front_start_more_diffusive', 'bistable Burgers, more diffusive',
     'Burgers with bistable reaction, two fronts, more diffusive'),
    ('bistable_burgers', 'bistable Burgers', 'Burgers with bistable reaction, two fronts'),
    ('lowmach', 'low-Mach heating', 'low-Mach heated gas (temperature equation)'),
    ('advection', 'advection–diffusion', 'transport by a varying velocity with nonlinear diffusion'),
    ('fisher', 'Fisher–KPP front', 'Fisher-KPP reaction-diffusion front'),
    ('buckley_leverett_longer', 'Buckley–Leverett, $T=0.5$', 'Buckley-Leverett two-phase flow, longer window T = 0.5'),
    ('buckley_leverett_low_diffusion', 'Buckley–Leverett, sharp fronts', 'Buckley-Leverett, low diffusion, sharp fronts'),
    ('buckley_leverett', 'Buckley–Leverett', 'Buckley-Leverett two-phase flow'),
    ('zeldovich_stiff', 'Zeldovich front, stiff', 'Zeldovich combustion front, stiff reaction r = 40'),
    ('zeldovich', 'Zeldovich front', 'Zeldovich combustion front'),
    ('cubic_flux', 'cubic-flux transport', 'cubic-flux transport'),
]
EQ_BY_FAMILY = {  # from equations/reaction_transport.py docstrings
    'F7': r'u_t=(\kappa_0u^{n}u_x)_x+r\,u(1-u)',
    'F8': r'u_t+f(u)_x=(\kappa_0u^{n}u_x)_x,\ f(u)=\frac{u^2}{u^2+a(1-u)^2}',
    'F9': r'u_t=(\kappa_0u^{n}u_x)_x+r\,u^2(1-u)',
    'F11': r'u_t+(\frac{1}{3}u^3)_x=(\kappa_0u^{n}u_x)_x',
    'F10': r'u_t+(v(x)\,u(1-u))_x=(\kappa_0u^{n}u_x)_x'}
N_EXP_STEMS = ('heater', 'hotspot', 'lowmach', 'advection')       # families run at several n: n goes into the short name


class InputError(ValueError):
    pass


def f(v):
    try: x = float(v)
    except (TypeError, ValueError): return math.nan
    return x if math.isfinite(x) else math.nan


def lp(path):
    """Windows extended-length prefix for file operations on long absolute paths (hermes_plots.lp); plain path elsewhere"""
    a = os.path.abspath(path)
    if os.name == 'nt' and len(a) >= 240 and not a.startswith('\\\\?\\'): return '\\\\?\\' + a
    return path


# ------------------------------------------------------------------------------------------------ inputs
# 9 Nov 2026: the run folders of ONE campaign are merged. A --json folder that holds no .json file itself but holds run folders
# (the campaign folder .../json/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators) is read as ALL its run folders of the g7
# halves rules: job 1904765's run_2026-11-03_2217_rules_g7_20261024_halves and the missing-resolution runs
# run_<date>_<HHMM>_rules_g7_20261024_halves_missingM_lowq / _missingM_highq (ml/hermes_1d_missing_M). A (case, M) present in two
# run folders is refused (never silently picked).
RUN_DIR_RE = re.compile(r'^run_.*_rules_g7_20261024_halves')


def run_dirs(folder):
    """the run folders inside a campaign folder (sorted), [] if it is not one"""
    try: names = sorted(os.listdir(lp(folder)))
    except OSError: return []
    return [os.path.join(folder, n) for n in names if RUN_DIR_RE.match(n) and os.path.isdir(lp(os.path.join(folder, n)))]


def json_files(paths):
    out = []
    for p in paths:
        if os.path.isdir(lp(p)):
            here = [os.path.join(p, n) for n in sorted(os.listdir(lp(p))) if n.endswith('.json')]
            if here: out += here; continue
            for d in run_dirs(p): out += [os.path.join(d, n) for n in sorted(os.listdir(lp(d))) if n.endswith('.json')]
        elif os.path.isfile(lp(p)): out.append(p)
        else: raise InputError(f'--json {p}: no such file or folder')
    if not out: raise InputError(f'--json {paths}: no .json file')
    return out


def slim(r):
    """keep only the fields the plots read (the per-case files carry ledgers and searches that would fill a small laptop's memory)"""
    s = {k: r.get(k) for k in ROW_KEEP}
    s['counts'] = {k: (r.get('counts') or {}).get(k) for k in COUNT_KEEP}
    s['cost_components_feq'] = dict(r.get('cost_components_feq') or {})
    s['method'] = HERM if r['scheme'] == JSON_HERM else r['scheme']
    return s


def load(paths, only=None):
    """[case dict with slim 'rows'] from the per-case JSON files; refuses anything outside the schema. only = (substring, M or None)"""
    cases, seen, conv = [], {}, set()
    for p in json_files(paths):
        with open(lp(p), encoding='utf-8') as fh: d = json.load(fh)
        if d.get('schema') != SCHEMA: raise InputError(f'{p}: schema {d.get("schema")!r}, expected {SCHEMA!r}')
        c = d.get('case') or {}
        miss = [k for k in CASE_REQ if k not in c]
        if miss: raise InputError(f'{p}: case block lacks {miss}')
        key = (c['case_stem'], int(c['M_grid']))
        if key in seen: raise InputError(f'{p}: case {key} appears twice (also in {seen[key]}): remove one run folder from --json')
        seen[key] = p; conv.add(c['cost_convention'])
        rows = d.get('rows')
        if not isinstance(rows, list) or not rows: raise InputError(f'{p}: no rows')
        for i, r in enumerate(rows):
            miss = [k for k in ROW_REQ if k not in r]
            if miss: raise InputError(f'{p}: row {i} lacks {miss}')
            if r['scheme'] != JSON_HERM and r['scheme'] not in MSTYLE:
                raise InputError(f'{p}: row {i}: scheme {r["scheme"]!r} is neither HERM nor a known comparator {COMPARATORS}')
            if r['status'] not in STATUSES_JSON: raise InputError(f'{p}: row {i}: status {r["status"]!r} not in {STATUSES_JSON}')
            if r['scheme'] == JSON_HERM:
                miss = [k for k in COUNT_REQ if k not in (r['counts'] or {})]
                if miss: raise InputError(f'{p}: HERM row {i} counts lack {miss}')
            if r.get('stable'):        # the start span of every completed run (short-run marker, cost_rows.csv)
                sp = r.get('start_span_steps')
                if not (isinstance(sp, int) and 0 <= sp < int(r['Nt'])):
                    raise InputError(f'{p}: row {i} ({r["scheme"]} Nt {r["Nt"]}): start_span_steps {sp!r} is not a step count in '
                                     f'[0, Nt): the start-free work cannot be formed')
            bad = [k for k in (r['cost_components_feq'] or {}) if k not in COMPONENT_WORDS]
            if bad: raise InputError(f'{p}: row {i}: cost component(s) {bad} have no plain-English name')
        case = {k: c[k] for k in CASE_REQ}
        case.update(rows=[slim(r) for r in rows], path=os.path.abspath(p), M=int(c['M_grid']), T=f(c['T']))
        del d, rows
        cases.append(case)
    if len(conv) > 1: raise InputError(f'mixed cost conventions {sorted(conv)}: never on one canvas')
    return sorted(cases, key=lambda c: (c['test_group'], c['case_stem'], c['M']))


def only_list(only):
    """--only as a list of (substring, M or None); a single (substring, M) pair is accepted too"""
    if not only: return []
    return [only] if isinstance(only, tuple) and len(only) == 2 and isinstance(only[0], str) else list(only)


def wanted(case, only):
    if not only: return True
    return any(sub in case['case_stem'] and (M is None or case['M'] == M) for sub, M in only_list(only))


def wanted_stem(stem, only):
    return not only or any(sub in stem for sub, _ in only_list(only))


# ------------------------------------------------------------------------------------------------ row helpers
def of(case, m): return [r for r in case['rows'] if r['method'] == m]


def err(r, norm): return f(r.get(ERRCOL[norm]))


def dt_(r): return f(r.get('dt'))


def start_info(r):
    """the start of one run, RECORD ONLY (never scales a cost): span = s, the steps of [0, T] covered by the start
    (hermes_core.run_one: Nt - nsteps; HERM 3, one-step methods 1, BDF4 3); t_start = s dt (the main loop starts at hist[-1][0],
    constant steps); share = s / N; extrapolated = share >= 0.25 (few steps after the start: hollow marker with a centre dot)"""
    N = f(r.get('Nt')); dt = dt_(r); sp = r.get('start_span_steps')
    if sp is None or not (N > 0 and dt > 0): return dict(span=None, t_start=math.nan, share=math.nan, extrapolated=False)
    s = int(sp)
    return dict(span=s, t_start=s * dt, share=s / N, extrapolated=s / N >= START_EXTRAP)


def cost(r): return f(r.get('cost_feq'))       # the plotted work: the priced work after the start, never scaled


def raw_cost(r): return f(r.get('cost_feq'))


def extrapolated(r): return start_info(r)['extrapolated']


def fallbacks(r): return f((r.get('counts') or {}).get('substep_fallbacks'))


def steps_main(r): return f((r.get('counts') or {}).get('steps_main'))


def completed(r, norm): return bool(r.get('stable')) and err(r, norm) > 0


def status(r, norm):
    if not completed(r, norm): return 'failed'
    if r.get('rejected_regime'): return 'fallback_all'
    if r['method'] == HERM and fallbacks(r) > 0: return 'retries'
    return 'direct'


def pps(r):
    """mean fixed-point iterations per main step = (passes_total - passes_start) / steps_main: the numerator counts every pass after
    the start, those of rejected attempts and of fallback sub-steps included (run_metrics m_passes_total_start_excl)"""
    c = r.get('counts') or {}; n = f(c.get('steps_main'))
    return (f(c.get('passes_total')) - f(c.get('passes_start'))) / n if n > 0 else math.nan


def fb_pct(r):
    n = steps_main(r)
    return 100.0 * fallbacks(r) / n if n > 0 else math.nan


def done(rs, norm, key=dt_):
    return sorted([r for r in rs if completed(r, norm) and key(r) > 0 and cost(r) > 0], key=key)


FIT_ERR_MAX = 1e-3
FIT_FLOOR_X = 10.0
FIT_START_MAX = 0.25


def fit_window(rs, norm):
    """the runs the order fit uses: completed with no fallback, the start covering < 25 % of the steps (HERM; the others' start is
    part of one step), error between 10x the reference-solution floor and 1e-3"""
    out = []
    for r in done(rs, norm):
        if status(r, norm) != 'direct': continue
        sf = f(r.get('start_fraction'))
        if math.isfinite(sf) and sf >= FIT_START_MAX: continue
        e, fl = err(r, norm), f(r.get('ref_floor'))
        if e > FIT_ERR_MAX or (math.isfinite(fl) and e < FIT_FLOOR_X * fl): continue
        out.append(r)
    while len(out) >= 2 and err(out[1], norm) / err(out[0], norm) < dt_(out[1]) / dt_(out[0]):
        out = out[1:]          # error floor: halving dt bought less than first order
    return out


def fit_order(rs, norm):
    w = fit_window(rs, norm)
    if len(w) < 2: return math.nan, w
    x = np.log([dt_(r) for r in w]); y = np.log([err(r, norm) for r in w])
    if x.max() - x.min() < math.log(2.0): return math.nan, w     # needs at least a factor 2 in dt
    return float(np.polyfit(x, y, 1)[0]), w


def why_not_fitted(r, norm):
    s = status(r, norm)
    if s != 'direct': return STATUS_PLAIN[s]
    sf = f(r.get('start_fraction'))
    if math.isfinite(sf) and sf >= FIT_START_MAX: return f'start covers {100 * sf:.0f} % of the steps'
    e, fl = err(r, norm), f(r.get('ref_floor'))
    if e > FIT_ERR_MAX: return 'error above 1e-3'
    if math.isfinite(fl) and e < FIT_FLOOR_X * fl: return 'error within 10x the reference floor'
    return 'error floor: halving dt reduced the error by less than a factor 2'


def largest(rs, norm, pred):
    """(largest dt among runs satisfying pred, it equals the largest dt tested)"""
    tested = [dt_(r) for r in rs if dt_(r) > 0]
    ok = [dt_(r) for r in rs if dt_(r) > 0 and pred(r)]
    if not ok: return math.nan, False
    v = max(ok)
    return v, bool(tested) and v >= max(tested) * (1 - 1e-12)


def cost_at(rs, e_target, norm):
    """work at error e_target: log-log linear interpolation between the completed runs (fallback-all runs excluded, as
    hermes_plots.cost_at) sorted by error; nan outside their error range (never extrapolated). Returns (value, exact-run flag)"""
    s = sorted([(err(r, norm), cost(r)) for r in rs if completed(r, norm) and not r.get('rejected_regime') and cost(r) > 0])
    if len(s) < 2 or not e_target > 0: return math.nan, False
    for e, c in s:
        if abs(e - e_target) <= 1e-12 * e_target: return c, True
    e = np.log([x[0] for x in s]); c = np.log([x[1] for x in s])
    if not (e.min() <= math.log(e_target) <= e.max()): return math.nan, False
    return float(np.exp(np.interp(math.log(e_target), e, c))), False


def err_range(rs, norm):
    e = [err(r, norm) for r in rs if completed(r, norm) and not r.get('rejected_regime')]
    return (min(e), max(e)) if e else (math.nan, math.nan)


# ------------------------------------------------------------------------------------------------ words
def nval(case):
    try: return json.loads(case['setting']).get('n_exp')
    except (ValueError, TypeError, AttributeError): return None


def short_name(case, with_M=False):
    s = case['case_stem']
    base = next((sh for k, sh, _ in NAMES if k in s), None)
    if base is None: base = 'case ' + str(case.get('family', '?')).lower().replace('f', 'family ')
    n = nval(case)
    if n is not None and any(k in s for k in N_EXP_STEMS): base += f', $n={n:g}$'
    if with_M: base += f', $M={case["M"]}$'
    return base


def long_name(case):
    s = case['case_stem']
    base = next((lg for k, _, lg in NAMES if k in s), 'case of equation family ' + str(case.get('family', '?')))
    n = nval(case)
    if n is not None and any(k in s for k in N_EXP_STEMS): base += f', n = {n:g}'
    return base


def eq_parts(case):
    """(equation, coefficients) as mathtext; a stored title that carries an internal family code gets its equation from EQ_BY_FAMILY"""
    t = case['title_tex_all_M'].strip().strip('$')
    head, _, rest = t.partition(r',\ ')
    if re.fullmatch(r'F\d+', head.strip()):
        head = EQ_BY_FAMILY.get(case['family'], head)
    if re.search(r'\bF\d+\b', head): head = ''
    return ('$' + head + '$' if head else ''), ('$' + rest + '$' if rest else '')


def numerics(case):
    _, co = eq_parts(case)
    return (co + ';  ' if co else '') + f'$M={Mtext(case)}$, $T={case["T"]:g}$'


def Mtext(case):
    M = case['M']
    return ', '.join(str(m) for m in M) if isinstance(M, (list, tuple)) else str(M)


def case_words(case):
    eq, co = eq_parts(case)
    plain = tex_plain
    return (f'Equation: {long_name(case)}, {plain(eq)}{(", " + plain(co)) if co else ""}; M = {Mtext(case)} grid points, final time '
            f'T = {case["T"]:g}.')


GREEK = {'theta': 'θ', 'kappa': 'κ', 'nu': 'ν', 'tau': 'τ', 'varepsilon': 'ε', 'gamma': 'γ',
         'varphi': 'φ', 'alpha': 'α', 'beta': 'β', 'Delta': 'Δ'}


def tex_plain(t):
    """mathtext -> plain Unicode for the caption files"""
    t = t.replace('$', '')
    t = re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}', r'(\1)/(\2)', t)
    t = re.sub(r'\\([A-Za-z]+)', lambda m: GREEK.get(m.group(1), m.group(1)), t)
    t = t.replace('\\,', ' ').replace('\\ ', ' ').replace('\\', '')
    t = re.sub(r'\^\{([^{}]*)\}', r'^\1', t)
    t = re.sub(r'_\{([^{}]*)\}', r'_\1', t)
    t = t.replace('dot p', 'dp/dt ')
    return re.sub(r'\s+', ' ', t).strip()


def tex_pow(x):
    m, e = f'{x:.0e}'.split('e')
    e = int(e)
    return (r'10^{%d}' % e) if m == '1' else (r'%s\times10^{%d}' % (m, e))


# ------------------------------------------------------------------------------------------------ canvas helpers
def setup():
    plt.rcParams.update(STYLE)


def mstyle(m, **kw):
    st = dict(MSTYLE[m]); st.update(kw); return st


def handle(m, text=None, **kw):
    st = mstyle(m, **kw)
    return Line2D([0], [0], color=st['color'], marker=st['marker'], ls=st['ls'], lw=st['lw'], ms=st['ms'] + 0.8,
                  mfc=st.get('mfc', st['color']), mec=st.get('mec', st['color']), label=text or m)


def status_marker_kw(s, color=HUE):
    if s == 'direct': return dict(marker='o', mfc=color, mec=color)
    if s == 'retries': return dict(marker='o', mfc='white', mec=color, fillstyle='left', markerfacecoloralt='white')
    if s == 'fallback_all': return dict(marker='o', mfc='white', mec=color)
    return dict(marker='x', mfc=color, mec=color)


def status_handle(s, color=HUE):
    kw = status_marker_kw(s, color)
    if s == 'retries': kw.update(mfc=color)
    return Line2D([0], [0], ls='none', ms=5, mew=1.0, color=color, label=STATUS_WORDS[s], **kw)


def extrap_point(ax, x, y, color, marker='o', ms=4.6, zorder=6, mew=1.0, label='_extrap'):
    """a run whose start covers >= 25 % of its steps (its work counts only the few steps after the start): hollow marker of the
    method's own shape with a centre dot in the method colour"""
    ax.plot([x], [y], ls='none', marker=marker, ms=ms, mew=mew, mfc='none', mec=color, color=color, zorder=zorder, label=label)
    ax.plot([x], [y], ls='none', marker='o', ms=max(1.2, 0.34 * ms), mew=0, mfc=color, mec=color, color=color, zorder=zorder + 0.1,
            label='_extrap_dot')


def herm_status_points(ax, rs, norm, X, Y, ms=4.6, zorder=6, mark_extrap=False):
    """HERM run-status markers; mark_extrap (figures whose y is work): a start-extrapolated run is drawn hollow with a centre dot"""
    for r in rs:
        s = status(r, norm)
        if s == 'failed': continue
        if mark_extrap and extrapolated(r):
            extrap_point(ax, X(r), Y(r), HUE, 'o', ms, zorder); continue
        kw = status_marker_kw(s)
        if s == 'retries': kw = dict(marker='o', mfc=HUE, mec=HUE, fillstyle='left', markerfacecoloralt='white')
        ax.plot([X(r)], [Y(r)], ls='none', ms=ms, mew=1.0, color=HUE, zorder=zorder, label='_s', **kw)


def log_axis(ax, axis, vals):
    """decade ticks when the range holds >= 2 powers of ten; otherwise >= 3 round ticks (1, 2, 5 x 10^k); light grid"""
    v = [x for x in vals if x > 0 and math.isfinite(x)]
    A = ax.xaxis if axis == 'x' else ax.yaxis
    if not v: return
    lo, hi = min(v), max(v)
    pad = (hi / lo) ** 0.06 if hi > lo else 1.6
    pad = min(max(pad, 1.15), 2.0)
    lo, hi = lo / pad, hi * pad
    inv = ax.xaxis_inverted() if axis == 'x' else ax.yaxis_inverted()
    (ax.set_xlim if axis == 'x' else ax.set_ylim)(*((hi, lo) if inv else (lo, hi)))
    k0, k1 = math.ceil(math.log10(lo) - 1e-12), math.floor(math.log10(hi) + 1e-12)
    if k1 - k0 + 1 >= 2:
        dec = [10.0 ** k for k in range(k0, k1 + 1)]
        step = max(1, math.ceil(len(dec) / 6))
        dec = dec[::step] if step > 1 else dec
        A.set_major_locator(FixedLocator(dec)); A.set_major_formatter(LogFormatterSciNotation())
        A.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 1.0, numticks=100) if step == 1 else
                            FixedLocator([10.0 ** k for k in range(k0 - 1, k1 + 2)]))
        A.set_minor_formatter(NullFormatter())
        return
    for mant in ((1, 2, 5), (1, 2, 3, 5), (1, 1.5, 2, 3, 5, 7), (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9)):
        t = sorted({m * 10.0 ** k for k in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1) for m in mant})
        t = [x for x in t if lo <= x <= hi]
        if len(t) >= 3: break
    A.set_major_locator(FixedLocator(t)); A.set_major_formatter(FixedFormatter([f'{x:g}' for x in t]))
    A.set_minor_locator(FixedLocator([])); A.set_minor_formatter(NullFormatter())


def M_axis(ax, Ms):
    """Sanaa 10 Nov: every axis of M is LINEAR (the y axis stays log); ticks at the resolutions run"""
    Ms = sorted(set(Ms)); span = (max(Ms) - min(Ms)) or max(Ms)
    ax.set_xscale('linear'); ax.set_xticks(Ms); ax.set_xticklabels([str(M) for M in Ms])
    ax.xaxis.set_minor_locator(FixedLocator([])); ax.set_xlim(min(Ms) - 0.08 * span, max(Ms) + 0.08 * span)


def ratio_axis(ax, vals):
    """10 Nov 2026 (Sanaa): every work-ratio axis is LOGARITHMIC (the linear v3 axis hid four decades of HERM wins
    on zero); ratio 1 always in range; headroom at the top for the no-pair marks along the top edge"""
    v = [x for x in vals if math.isfinite(x) and x > 0] + [1.0]
    ax.set_yscale('log'); log_axis(ax, 'y', v)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * (hi / lo) ** 0.14)


def grid(ax):
    ax.grid(True, which='major', lw=0.35, color='0.85'); ax.set_axisbelow(True)


def canvas_texts(fig):
    out = [t.get_text() for t in fig.findobj(matplotlib.text.Text)]
    for ax in fig.axes: out += [l.get_label() for l in ax.get_lines() if not l.get_label().startswith('_')]
    return out


NO_FIG = 'no figure (no case qualifies): '


class Out:
    """the output: PNG only (standing rule: no PDF). Tree <kind>/herm/<stem>.png with captions.txt per folder, or flat: every PNG
    as <what>__<case>.png and one captions.txt in the output folder; a manifest of every figure"""
    def __init__(self, root, flat=False, by_case=False):
        self.root, self.n, self.cap, self.bad, self.files = root, collections.Counter(), collections.defaultdict(list), [], []
        self.flat, self.by_case = flat, by_case
        self.skip = {}            # (json path, kind) -> why a figure of that kind was not drawn for that case (coverage file)

    def skipped(self, cases, kind, why):
        for c in cases: self.skip.setdefault((c['path'], kind), why)

    def folder(self, kind, group=None):
        """--by-case (10 Nov 2026): the combined figures in the output folder itself, every per-case and per-equation PNG in the
        equation's own sub-folder, the regime composites and the ratio-vs-q figure in cross_case/"""
        if self.by_case:
            if kind in MAIN_KINDS: return os.path.join(self.root, group) if group else self.root    # group 'wins_only' (10 Nov)
            if kind in ('composites', 'exact_ratio_at_equal_error_vs_q') or not group: return os.path.join(self.root, CROSS)
            return os.path.join(self.root, group)
        if self.flat: return self.root
        return os.path.join(self.root, kind) if kind == 'composites' else os.path.join(self.root, kind, SUB)

    def save(self, fig, kind, stem, caption, sources, group=None):
        if self.by_case and group is None and kind not in MAIN_KINDS + ('composites', 'exact_ratio_at_equal_error_vs_q'):
            group = re.sub(r'_M(\d+|all)(_.*|__.*)?$', '', stem)       # the equation part of a per-case / per-equation stem
        folder = self.folder(kind, group)
        if self.flat or self.by_case:
            stem = f'{KIND_FILE.get(kind, kind)}__{stem}' if kind != 'composites' else f'composite__{stem}'
        p = os.path.join(folder, stem + '.png')
        hits = [t for t in canvas_texts(fig) + [caption] if FORBIDDEN.search(t or '')]
        if hits: self.bad.append((p, hits[:4])); plt.close(fig); return None
        os.makedirs(lp(folder), exist_ok=True)
        fig.savefig(lp(p), dpi=DPI); plt.close(fig)
        self.n[kind] += 1; self.cap[folder].append((stem, caption))
        self.files.append((kind, p, ';'.join(sorted({os.path.basename(s) for s in sources}))))
        return p

    def no_figure(self, kind, group, stem, text):
        """a slice that draws no PNG (e.g. a wins-only slice where no case wins): its caption entry is still written"""
        name = f'{KIND_FILE.get(kind, kind)}__{stem}' if (self.flat or self.by_case) else stem
        self.cap[self.folder(kind, group)].append((NO_FIG + name, text))

    def finish(self):
        for folder, entries in self.cap.items():
            os.makedirs(lp(folder), exist_ok=True)
            with open(lp(os.path.join(folder, 'captions.txt')), 'w', encoding='utf-8', newline='\n') as fh:
                for name, text in sorted(entries):
                    fh.write((f'{name}\n' if name.startswith(NO_FIG) else f'{name}.png\n') + f'{text}\n\n')
        with open(lp(os.path.join(self.root, 'manifest_herm_plots_v2.csv')), 'w', encoding='utf-8', newline='') as fh:
            w = csv.writer(fh); w.writerow(['kind', 'png', 'data_files'])
            for k, p, s in self.files: w.writerow([k, os.path.abspath(p), s])


def single_fig(title, case, w=W1, h=3.95, legend_rows=1, extra_bottom=0.0, extra_line=None):
    """one panel at column width: title, then (Sanaa) the equation name, the equation and the numerics under it"""
    setup()
    fig = plt.figure(figsize=(w, h))
    eq, _ = eq_parts(case)
    lines = [(title, 8.5, 'bold'), (short_name(case), 7.5, 'normal')]
    if eq: lines.append((eq, 7.5, 'normal'))
    lines.append((numerics(case), 6.8, 'normal'))
    if extra_line: lines.append((extra_line, 7.5, 'normal'))
    y = 1 - 0.07 / h
    for text, size, weight in lines:
        fig.text(0.5, y, text, ha='center', va='top', fontsize=size, fontweight=weight)
        y -= (size / 72 * 1.45) / h
    top = y - 0.06 / h
    bottom = (0.50 + extra_bottom + 0.15 * legend_rows) / h
    left, right = 0.62 / w, 1 - 0.12 / w
    ax = fig.add_axes([left, bottom, right - left, top - bottom])
    return fig, ax, bottom


def single_legend(fig, handles, ncol, h):
    if handles:
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.012), ncol=ncol, frameon=False,
                   fontsize=6.6, handlelength=2.0, columnspacing=1.0, handletextpad=0.5, borderaxespad=0.2)


LEG_ROW = 0.165     # inches per legend row


def composite_fig(nrows, ncols, title, w=W2, panel_h=2.55, legend_rows=1, sharex=False, sharey=False, top_pad=0.62, wspace=0.34,
                  extra_bottom=0.0, hspace=0.55):
    setup()
    bottom_in = 0.60 + extra_bottom + LEG_ROW * legend_rows + 0.10
    h = top_pad + nrows * panel_h + bottom_in
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), squeeze=False, sharex=sharex, sharey=sharey)
    fig.text(0.5, 1 - 0.08 / h, title, ha='center', va='top', fontsize=9, fontweight='bold')
    fig.subplots_adjust(left=0.085, right=0.965, top=1 - top_pad / h, bottom=bottom_in / h, wspace=wspace, hspace=hspace)
    return fig, axes, h


def share_labels(fig, axes, xlabel, ylabel):
    """Sanaa 10 Nov 2026: a multi-panel figure whose panels show ONE quantity carries ONE x label and ONE y label for the whole
    figure (none per panel), centred on the block of panels; the y label is kept on every axis as _shared_ylabel (ylabel_of)"""
    axes = list(np.ravel(axes))
    for a in axes: a.set_xlabel(''); a.set_ylabel(''); a._shared_ylabel = ylabel; a._shared_xlabel = xlabel
    W, H = fig.get_size_inches()
    bb = [a.get_position() for a in axes]
    x0, x1 = min(b.x0 for b in bb), max(b.x1 for b in bb); y0, y1 = min(b.y0 for b in bb), max(b.y1 for b in bb)
    fig.supxlabel(xlabel, x=(x0 + x1) / 2, y=y0 - 0.25 / H, ha='center', va='top', fontsize=FS)
    fig.supylabel(ylabel, x=x0 - 0.45 / W, y=(y0 + y1) / 2, ha='right', va='center', fontsize=FS)


def ylabel_of(ax):
    return ax.get_ylabel() or getattr(ax, '_shared_ylabel', '')


def xlabel_of(ax):
    return ax.get_xlabel() or getattr(ax, '_shared_xlabel', '')


def panel_title(ax, label, text, case=None):
    """(a) short name, and under it the PDE of the case (from the json title / the defining code), on every panel"""
    eq = eq_parts(case)[0] if case is not None else ''
    ax.set_title(f'({label}) {text}' + ('\n' + eq if eq else ''), fontsize=7.4, loc='left', pad=4, linespacing=1.5)


def composite_legend(fig, groups, h):
    """groups = [(handles, ncol)], stacked from the top group down to the bottom edge; one shared legend per composite"""
    y = 0.05
    for handles, ncol in reversed([g for g in groups if g[0]]):
        rows = math.ceil(len(handles) / ncol)
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, y / h), ncol=ncol, frameon=False, fontsize=7.0,
                   handlelength=2.2, columnspacing=1.4, handletextpad=0.5, borderaxespad=0.0, borderpad=0.0)
        y += rows * LEG_ROW


def legend_rows(groups):
    return sum(math.ceil(len(hs) / n) for hs, n in groups if hs)


LETTERS = 'abcdefghijklmnop'


# ------------------------------------------------------------------------------------------------ drawing primitives (shared by
# the single panels and the composites, so a composite is built from the plot data, never from pictures)
def draw_convergence_base(ax, case, norm):
    """HERM error vs dt: fitted runs filled, other runs hollow, fit line over the fitted interval (shaded), a dt^5 segment"""
    rs = done(of(case, HERM), norm)
    if not rs: return None
    p, w = fit_order(rs, norm)
    wid = {id(r) for r in w}
    xs = [dt_(r) for r in rs]; ys = [err(r, norm) for r in rs]
    ax.plot(xs, ys, color=HUE, lw=0.8, ls='-', alpha=0.45, zorder=2, label='_sweep')
    fx = [dt_(r) for r in rs if id(r) in wid]; fy = [err(r, norm) for r in rs if id(r) in wid]
    ox = [dt_(r) for r in rs if id(r) not in wid]; oy = [err(r, norm) for r in rs if id(r) not in wid]
    ax.plot(fx, fy, ls='none', marker='o', ms=4.6, color=HUE, mec=HUE, zorder=5, label='_fit_pts')
    ax.plot(ox, oy, ls='none', marker='o', ms=4.6, mfc='white', mec=HUE, mew=1.0, zorder=5, label='_other_pts')
    ax.set_xscale('log'); ax.set_yscale('log')
    allx, ally = list(xs), list(ys)
    if math.isfinite(p) and len(w) >= 2:
        lx = np.log(fx); ly = np.log(fy); b, a = np.polyfit(lx, ly, 1)
        gx = np.array([min(fx), max(fx)])
        ax.plot(gx, np.exp(a) * gx ** b, color='0.25', lw=0.9, ls='--', zorder=4, label='_fitline')
        ax.axvspan(min(fx) / 1.08, max(fx) * 1.08, color=HUE, alpha=0.07, lw=0, zorder=0)
        xm = math.exp(np.mean(np.log(gx))); ym = math.exp(a) * xm ** b
        ax.annotate(r'$p=%.2f$' % p, xy=(xm, ym), xytext=(-6, 6), textcoords='offset points', ha='right', va='bottom',
                    fontsize=7.6, color='0.15', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='0.75', lw=0.5), zorder=7)
    # dt^5 reference: a short segment (a factor 3 in dt) below the smallest-dt part of the sweep
    x1 = max(xs) / 1.4; x0 = x1 / 3.0
    y1 = min(e for x, e in zip(xs, ys) if x >= x0 / 1.01) / 8.0
    sx = np.array([x0, x1]); sy = y1 * (sx / x1) ** 5
    ax.plot(sx, sy, color='0.15', lw=1.0, ls='-', zorder=3, label='_ref5')
    ax.text(x0 * 1.6, sy[0], r'$\Delta t^{5}$ ($p=5$)', fontsize=7, va='top', ha='left')
    allx += [x0, x1]; ally += list(sy)
    log_axis(ax, 'x', allx); log_axis(ax, 'y', ally); grid(ax)
    ax.set_xlabel(r'time step $\Delta t$'); ax.set_ylabel(ERRLAB)
    return dict(p=p, window=w, rows=rs)


def conv_caption_herm(case, norm, info):
    rs, w, p = info['rows'], info['window'], info['p']
    wid = {id(r) for r in w}
    excl = '; '.join(f'dt = {dt_(r):.3g} ({why_not_fitted(r, norm)})' for r in rs if id(r) not in wid) or 'none'
    fitted = ', '.join(f'{dt_(r):.3g}' for r in w)
    ptxt = f'{p:.2f}' if math.isfinite(p) else 'not fitted (fewer than 2 runs in the window)'
    return (f'Fitted order p-hat = {ptxt}: least-squares slope of log error against log dt over the filled markers (dt = {fitted}; the '
            f'shaded interval, dashed line = the fit). Fit window: runs completed with no fallback, the start covering less than 25 % of '
            f'the steps, error between 10x the reference-solution floor and 1e-3, and smallest-dt runs dropped while the error falls by '
            f'less than the step ratio (an error floor). Hollow markers = tested time steps outside the window: '
            f'{excl}. The thin line joins the runs in order of dt. The solid segment is a dt^5 reference slope.')


def method_rows(case, m, norm, key):
    return done(of(case, m), norm, key=key)


def draw_conv_methods(ax, case, norm, methods):
    """error vs dt, one line per method; HERM markers by run status"""
    drawn, allx, ally = [], [], []
    placed = []
    for m in methods:
        rs = done(of(case, m), norm)
        if not rs: continue
        xs = [dt_(r) for r in rs]; ys = [err(r, norm) for r in rs]
        st = mstyle(m)
        if m == HERM:
            ax.plot(xs, ys, color=st['color'], ls=st['ls'], lw=st['lw'], zorder=5, label='_herm_line')
            herm_status_points(ax, rs, norm, dt_, lambda r: err(r, norm))
        else:
            ax.plot(xs, ys, color=st['color'], ls=st['ls'], lw=st['lw'], marker=st['marker'], ms=st['ms'], mec=st['color'],
                    zorder=3, label='_' + m)
        drawn.append(m); allx += xs; ally += ys
        p, w = fit_order(rs, norm)
        if math.isfinite(p):                              # the fitted order next to the lower (small-dt) end of the method's fit
            x_lo = min(dt_(r) for r in w); y_lo = min(err(r, norm) for r in w if dt_(r) == x_lo)
            lx, ly = x_lo * 1.12, y_lo / 1.5
            while any(abs(math.log10(lx / a)) < 0.55 and abs(math.log10(ly / b)) < 0.5 for a, b in placed): ly /= 3.2
            placed.append((lx, ly))
            ax.text(lx, ly, r'$p=%.1f$' % p, ha='left', va='top', fontsize=6.4, zorder=8,
                    color=st['color'] if m != 'SSPRK3' else '#8a8b10',
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85))
            ally.append(ly / 3)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'time step $\Delta t$'); ax.set_ylabel(ERRLAB)
    return drawn, allx, ally


def draw_wp_methods(ax, case, norm, methods):
    """work vs error (error decreasing to the right on every work-precision figure); lines follow each method's dt sweep"""
    drawn, allx, ally = [], [], []
    for m in methods:
        rs = done(of(case, m), norm)
        if not rs: continue
        xs = [err(r, norm) for r in rs]; ys = [cost(r) for r in rs]
        st = mstyle(m)
        if m == HERM:
            ax.plot(xs, ys, color=st['color'], ls=st['ls'], lw=st['lw'], zorder=5, label='_herm_line')
            herm_status_points(ax, rs, norm, lambda r: err(r, norm), cost, mark_extrap=True)
        else:
            ax.plot(xs, ys, color=st['color'], ls=st['ls'], lw=st['lw'], marker=st['marker'], ms=st['ms'], mec=st['color'],
                    zorder=3, label='_' + m)
            for r in rs:
                if extrapolated(r): extrap_point(ax, err(r, norm), cost(r), st['color'], st['marker'], st['ms'] + 0.8, 3.5)
        drawn.append(m); allx += xs; ally += ys
    ax.set_xscale('log'); ax.set_yscale('log'); ax.invert_xaxis()
    ax.set_xlabel(ERRLAB); ax.set_ylabel(WORKLAB)
    return drawn, allx, ally


def herm_status_handles(case, norm, rows=None):
    rs = rows if rows is not None else of(case, HERM)
    present = [s for s in STATUS if any(status(r, norm) == s for r in rs)]
    return [], present          # v3: no run-status (filled / half-filled / hollow) legend entries; the captions explain the markers


def method_handles(methods, herm_line=True):
    hs = []
    for m in methods:
        if m == HERM: hs.append(handle(HERM, 'HERM'))
        else: hs.append(handle(m))
    return hs


def missing_words(case, norm, methods):
    miss = [m for m in methods if not done(of(case, m), norm)]
    if not miss: return ''
    return (' No completed run (finite error at T) for ' + ', '.join(miss) + ' on this case: ' +
            ('it is absent from the panel.' if len(miss) == 1 else 'they are absent from the panel.'))


def start_words(case, methods=(HERM,), norm='l2'):
    """the short runs (start >= 25 % of the steps) drawn on a work figure, per method, listed"""
    parts = []
    for m in methods:
        rs = [r for r in done(of(case, m), norm) if extrapolated(r)]
        if rs: parts.append(f'{m}: ' + ', '.join(f'dt = {dt_(r):.3g} (N = {int(r["Nt"])}, start {100 * start_info(r)["share"]:.0f} % '
                                                 f'of the steps)' for r in rs))
    if not parts: return ' Short runs (start >= 25 % of the steps): none.'
    return (' Short runs (start >= 25 % of the steps; their work counts only the few steps after the start; drawn hollow with a '
            'centre dot, never dropped): ' + '; '.join(parts) + '.')


def status_counts_words(case, norm):
    c = collections.Counter(status(r, norm) for r in of(case, HERM))
    return ('HERM tested time steps by status: ' + '; '.join(f'{STATUS_PLAIN[s]}: {c.get(s, 0)}' for s in STATUS) + '.')


def draw_iterations(ax, case, norm):
    rs = done(of(case, HERM), norm)
    rs = [r for r in rs if math.isfinite(pps(r)) and pps(r) > 0]
    if not rs: return None
    xs = [dt_(r) for r in rs]; ys = [pps(r) for r in rs]
    ax.plot(xs, ys, color=HUE, lw=1.2, zorder=4, label='_it')
    herm_status_points(ax, rs, norm, dt_, pps)
    ax.set_xscale('log'); ax.set_yscale('log')
    log_axis(ax, 'y', ys + [1.0]); grid(ax)
    ax.set_xlabel(r'time step $\Delta t$'); ax.set_ylabel('mean # of iterations per step')
    return rs


def draw_fallback(ax, case, norm):
    rs = [r for r in done(of(case, HERM), norm) if math.isfinite(fb_pct(r))]
    if not rs: return None
    xs = [dt_(r) for r in rs]; ys = [fb_pct(r) for r in rs]
    ax.plot(xs, ys, color=HUE, lw=1.2, zorder=4, label='_fb')
    herm_status_points(ax, rs, norm, dt_, fb_pct)
    ax.set_xscale('log'); ax.set_ylim(-5, 105); ax.set_yticks([0, 25, 50, 75, 100]); grid(ax)
    ax.set_xlabel(r'time step $\Delta t$'); ax.set_ylabel(r'steps needing fallback to $\Delta t/2$ (%)')
    return rs


def iterations_caption(case, norm, rs):
    vals = '; '.join(f'dt = {dt_(r):.3g}: {pps(r):.2f}' for r in rs)
    return ('Mean fixed-point iterations per time step = (all iterations after the start) / (main steps). The numerator includes the '
            'iterations of rejected attempts and of the fallback sub-steps; the denominator counts the main steps only (the N - 3 steps '
            'after the start), so a step redone by the fallback counts once. Start-up excluded (its iterations are in neither count). '
            f'Values: {vals}.')


def fallback_caption(case, norm, rs):
    vals = '; '.join(f'dt = {dt_(r):.3g}: {int(fallbacks(r))} of {int(steps_main(r))}' for r in rs)
    return (f'Share of the attempted main steps that needed the fallback = 100 x (steps redone by the fallback) / (main steps after the '
            f'start). {FALLBACKDEF} Every completed tested time step is drawn, fallback-heavy ones included. Absolute counts (steps '
            f'redone / main steps): {vals}.')


def draw_breakdown(ax, case, norm, absolute=False, rtol=1e-9):
    """mutually exclusive cost components per tested time step, dt increasing to the right (as every other dt axis)"""
    sel = [r for r in done(of(case, HERM), norm) if cost(r) > 0]
    if not sel: return None, None
    broken = [r['Nt'] for r in sel if abs(sum(f(v) for v in r['cost_components_feq'].values()) - cost(r)) > rtol * cost(r)]
    if broken: return None, f'cost components do not sum to the work at Nt {broken[:5]}'
    comps = [c for c in COMPONENT_WORDS if any(f(r['cost_components_feq'].get(c)) > 0 for r in sel)]
    x = np.arange(len(sel)); bottom = np.zeros(len(sel))
    for c in comps:
        v = np.array([f(r['cost_components_feq'].get(c)) for r in sel]); v = np.where(np.isfinite(v), v, 0.0)
        if not absolute: v = 100.0 * v / np.array([cost(r) for r in sel])
        hatch = ['////' if status(r, norm) == 'fallback_all' else ('..' if status(r, norm) == 'retries' else '') for r in sel]
        bars = ax.bar(x, v, width=0.72, bottom=bottom, color=COMP_COLORS[c], edgecolor='white', linewidth=0.4, label='_' + c)
        for b, hh in zip(bars, hatch):
            if hh: b.set_hatch(hh); b.set_edgecolor('0.25')
        bottom += v
    ax.set_xticks(x); ax.set_xticklabels([f'{dt_(r):.2g}' for r in sel], rotation=45, ha='right', fontsize=6.4)
    ax.set_xlim(-0.6, len(sel) - 0.4)
    if absolute:
        ax.set_ylim(0, bottom.max() * 1.06); ax.set_ylabel(WORKLAB)
        ax.yaxis.set_major_locator(MaxNLocator(5)); ax.ticklabel_format(axis='y', style='plain')
    else:
        ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel('share of counted work (%)')
    ax.set_xlabel(r'time step $\Delta t$'); ax.grid(True, axis='y', lw=0.35, color='0.85'); ax.set_axisbelow(True)
    return dict(rows=sel, comps=comps), None


def breakdown_handles(info):
    hs = [Patch(facecolor=COMP_COLORS[c], label=COMPONENT_WORDS[c]) for c in info['comps']]
    sts = {status(r, 'l2') for r in info['rows']}
    if 'retries' in sts: hs.append(Patch(facecolor='white', edgecolor='0.25', hatch='..', label=r'fallback to $\Delta t/2$ on some steps'))
    if 'fallback_all' in sts: hs.append(Patch(facecolor='white', edgecolor='0.25', hatch='////', label=r'mostly fallback to $\Delta t/2$ (rejected)'))
    return hs


def breakdown_caption(case, info, absolute):
    rows = info['rows']
    bk = '; '.join(f'dt = {dt_(r):.3g}: {100 * f(r["bookkeeping_excluded_feq"]) / cost(r):.1f} %' for r in rows)
    st = '; '.join(f'dt = {dt_(r):.3g}: {f(r.get("C_start_feq")):.0f}' for r in rows if math.isfinite(f(r.get('C_start_feq'))))
    head = ('Absolute HERM work per tested time step, stacked by component (RHS-evaluation equivalents); the stack height is the '
            'counted work.'
            if absolute else
            'Share of the counted HERM work per tested time step, stacked by mutually exclusive component (each bar sums to 100 %).')
    return (f'{head} Components: fixed-point iterations = the right-hand-side and Jacobian-vector work of the iteration passes; '
            f'E^-1 setups and solves = forming and applying the inverse of the scheme matrix (shifted banded solves); iteration vector '
            f'algebra = the vector updates of the passes; error estimate = the counted local error estimate; predictor = the initial '
            f'guess; other step work = the remaining per-step operator work. Hatched bars: tested time steps where the fallback redid '
            f'some steps (dots) or that were fallback-dominated (stripes). Checked: the components sum to the counted work to relative 1e-9 on every bar. '
            f'Separate note, not in the bars: the excluded bookkeeping (norms, secants, stop tests), as a share of the counted work: '
            f'{bk}. Start-up cost (excluded, RHS-evaluation equivalents): {st}. {COSTDEF}')


def draw_largest_vs_M(ax, cases, norm, methods):
    """largest completed dt against M; HERM twice: with fallback rescue allowed (diamond) and without fallback (circle);
    hollow + arrow = completed at the largest dt tested (the true limit may be larger)"""
    Ms = sorted({c['M'] for c in cases}); ally = []; drawn = []
    allser = [(m, w) for m in methods for w in ((['any', 'nofb'] if m == HERM else ['any']))]
    K = len(allser)
    for m in methods:
        series = [('any', 'D')] if m != HERM else [('any', 'D'), ('nofb', 'o')]
        for which, mk in series:
            dodge = 2.0 ** (0.07 * (allser.index((m, which)) - (K - 1) / 2))   # side-by-side, so coincident points stay visible
            pts = []
            for c in sorted(cases, key=lambda c: c['M']):
                rs = of(c, m)
                if not rs: continue
                if m == HERM and which == 'nofb':
                    v, top = largest(rs, norm, lambda r: status(r, norm) == 'direct')
                else:
                    v, top = largest(rs, norm, lambda r: completed(r, norm))
                if v > 0: pts.append((c['M'] * dodge, v, top))
            if not pts: continue
            st = mstyle(m)
            marker = mk if m == HERM else st['marker']
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=st['color'], ls=st['ls'], lw=st['lw'] * 0.9, zorder=3,
                    label='_l')
            for M, v, top in pts:
                ax.plot([M], [v], ls='none', marker=marker, ms=5.0 if m == HERM else 4.2, mew=1.0, color=st['color'],
                        mfc='white' if top else st['color'], mec=st['color'], zorder=5, label='_p')
                if top:
                    ax.annotate('', xy=(M, v * 1.9), xytext=(M, v * 1.05),
                                arrowprops=dict(arrowstyle='->', color=st['color'], lw=0.8, shrinkA=0, shrinkB=0), zorder=4)
                    ally.append(v * 2.0)
                ally.append(v)
            if m not in drawn: drawn.append(m)
    ax.set_yscale('log'); M_axis(ax, Ms)
    log_axis(ax, 'y', ally); grid(ax)
    ax.set_xlabel('grid points $M$'); ax.set_ylabel(r'largest completed $\Delta t$')
    return drawn


def largest_handles(methods, herm=True):
    hs = []
    if herm:
        hs.append(Line2D([0], [0], ls='-', lw=1.2, color=HUE, marker='D', ms=4.5, label=r'HERM, fallback to $\Delta t/2$ allowed'))
        hs.append(Line2D([0], [0], ls='-', lw=1.2, color=HUE, marker='o', ms=4.5, label=r'HERM, no fallback to $\Delta t/2$'))
    for m in methods:
        if m != HERM: hs.append(handle(m))
    return hs


LARGEST_DEF = ('Completed = the run reached T with a finite error at T, including HERM runs rescued by the fallback (diamonds). '
               'Circles for HERM = the largest tested step completed with no fallback step at all. Hollow marker with an arrow = this '
               'was the largest step tested, so the true limit is at least this. Filled = a larger tested step did not complete '
               '(or, for the no-fallback HERM curve, needed the fallback). Methods are drawn slightly side by side around each M so '
               'that equal values stay visible; a method absent at some M completed no tested step there.')


def draw_cost_vs_M(ax, cases, norm, eps, methods):
    Ms = sorted({c['M'] for c in cases}); ally, drawn, missing = [], [], []
    for m in methods:
        pts = []
        for c in sorted(cases, key=lambda c: c['M']):
            v, exact = cost_at(of(c, m), eps, norm)
            if v > 0: pts.append((c['M'], v, exact))
            else:
                lo, hi = err_range(of(c, m), norm)
                missing.append(f'{m} at M = {c["M"]} (' + ('no completed run' if not math.isfinite(lo) else
                               f'tested errors {lo:.1e} to {hi:.1e} do not bracket the target') + ')')
        if not pts: continue
        st = mstyle(m)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=st['color'], ls=st['ls'], lw=st['lw'], zorder=3, label='_l')
        for M, v, exact in pts:
            mk = 'o' if m == HERM else st['marker']
            ax.plot([M], [v], ls='none', marker=mk, ms=4.6 if m == HERM else 3.8, mew=1.0, color=st['color'],
                    mfc=st['color'] if exact else 'white', mec=st['color'], zorder=5, label='_p')
            ally.append(v)
        drawn.append(m)
    ax.set_yscale('log'); M_axis(ax, Ms)
    log_axis(ax, 'y', ally); grid(ax)
    ax.set_xlabel('spatial degrees of freedom $M$'); ax.set_ylabel(WORKLAB + r' at error $\varepsilon$')
    return drawn, missing


def cost_vs_M_caption(norm, eps, missing, regimes_note=''):
    return (f'Work needed to reach the target error eps = {eps:g} ({ERRDEF[norm]}), against the number of grid points M. Every point is '
            f'INTERPOLATED (hollow markers): log-log linear interpolation of work against error between the two tested runs of that '
            f'method that bracket eps at that M (fallback-dominated runs, flagged rejected, are not used); never extrapolated. A filled '
            f'marker would be a run that hit eps exactly (none here unless drawn filled). Missing points: '
            f'{"; ".join(missing) if missing else "none"}. {regimes_note}{COSTDEF}')


# ------------------------------------------------------------------------------------------------ per-case kinds
def k_order_base(o, case, norm):
    fig, ax, _ = single_fig('Temporal convergence of HERM', case, legend_rows=0)
    info = draw_convergence_base(ax, case, norm)
    if not info: plt.close(fig); return
    cap = (f'Temporal convergence of HERM. {case_words(case)} y = {ERRDEF[norm]}. {REFDEF} ' + conv_caption_herm(case, norm, info))
    o.save(fig, 'order_of_accuracy_base_only', stem(case), cap, [case['path']])


def k_order_vs(o, case, norm, baselines):
    methods = [HERM] + baselines
    if not any(done(of(case, m), norm) for m in baselines): return
    hs_st, _ = herm_status_handles(case, norm)
    nleg = len(methods) + len(hs_st)
    fig, ax, _ = single_fig('Temporal convergence by method', case, h=4.25, legend_rows=math.ceil(nleg / 2))
    drawn, ax_, ay_ = draw_conv_methods(ax, case, norm, methods)
    log_axis(ax, 'x', ax_); log_axis(ax, 'y', ay_); grid(ax)
    hs = method_handles(drawn) + hs_st
    single_legend(fig, hs, 2, fig.get_figheight())
    o.save(fig, 'order_of_accuracy_vs_comparators', stem(case), conv_vs_caption(case, norm, methods, drawn), [case['path']])


def conv_vs_caption(case, norm, methods, drawn):
    ps = []
    for m in drawn:
        p, w = fit_order(of(case, m), norm)
        ps.append(f'{m} {p:.2f} ({len(w)} runs)' if math.isfinite(p) else f'{m} not fitted')
    return (f'Temporal convergence by method. {case_words(case)} y = {ERRDEF[norm]}. {REFDEF} Each line joins one method\'s completed '
            f'runs in order of dt (for the baselines this includes the extra step counts tried by the exact equal-error search). HERM '
            f'markers by run status: filled = completed with no fallback, half-filled = some steps redone by the fallback, hollow = '
            f'fallback-dominated (the run was flagged rejected: the fallback redid all or nearly all of its main steps, so it does not measure HERM at that dt). {FALLBACKDEF} Fitted orders (same window rule as the HERM convergence figure: no '
            f'fallback, start below 25 % of the steps, error between 10x the reference floor and 1e-3): {"; ".join(ps)}. Baselines: '
            f'{"; ".join(METHOD_WORDS[m] for m in methods if m != HERM)}.{missing_words(case, norm, methods)}')


def full_grid(o, case, norm, what):
    """the supplement's 2x2 comparator grid (pairs as before), common limits on all four panels, one shared legend"""
    kind = 'order_of_accuracy_vs_comparators_full' if what == 'order' else 'cost_vs_error_vs_comparators_full'
    if not any(done(of(case, m), norm) for m in COMPARATORS): return
    title = ('Temporal convergence by method' if what == 'order' else 'Work–precision comparison') + ', all baselines'
    hs_st, _ = herm_status_handles(case, norm)
    fig, axes, h = composite_fig(2, 2, title, panel_h=2.65, legend_rows=2 + (1 if hs_st else 0), top_pad=0.84)
    fig.text(0.5, 1 - 0.30 / h, sub_line(case), ha='center', va='top', fontsize=7.6)
    drawn_all, AX, AY = [], [], []
    for i, (ax, pair) in enumerate(zip(axes.ravel(), PAIRS)):
        ms = [HERM] + list(pair)
        if what == 'order': d, xs, ys = draw_conv_methods(ax, case, norm, ms)
        else: d, xs, ys = draw_wp_methods(ax, case, norm, ms)
        AX += xs; AY += ys; drawn_all += [m for m in d if m not in drawn_all]
        panel_title(ax, LETTERS[i], ' and '.join(pair) + ' with HERM', case)
    for ax in axes.ravel():
        log_axis(ax, 'x', AX); log_axis(ax, 'y', AY); grid(ax)
    share_labels(fig, axes, r'time step $\Delta t$' if what == 'order' else ERRLAB, ERRLAB if what == 'order' else WORKLAB)
    names = [m for m in METHODS if m in drawn_all]
    composite_legend(fig, [(method_handles(names), 5), (hs_st, 3)], h)
    nodata = [m for m in COMPARATORS if m not in drawn_all]
    body = (f'y = {ERRDEF[norm]}. {REFDEF}' if what == 'order' else
            f'x = {ERRDEF[norm]} (error decreases to the right); y = work.{start_words(case, METHODS, norm)} {COSTDEF}')
    cap = (f'{title} (supplement). {case_words(case)} One panel per baseline pair, HERM on every panel; all four panels share the same '
           f'axis limits. {body} Lines join each method\'s completed runs in order of dt. HERM markers: filled = completed with no '
           f'fallback, half-filled = some steps redone by the fallback, hollow = fallback-dominated (the run was flagged rejected: the fallback redid all or nearly all of its main steps, so it does not measure HERM at that dt). '
           f'{"No completed run for " + ", ".join(nodata) + "." if nodata else ""}')
    o.save(fig, kind, stem(case), cap, [case['path']])


def k_wp_base(o, case, norm, ladder=False):
    rs = done(of(case, HERM), norm)
    if not rs: return
    hs_st, present = herm_status_handles(case, norm)
    title = r'Work–precision with fallback to $\Delta t/2$ and retries' if ladder else 'HERM work–precision'
    fig, ax, _ = single_fig(title, case, legend_rows=len(hs_st))
    xs = [err(r, norm) for r in rs]; ys = [cost(r) for r in rs]
    ax.plot(xs, ys, color=HUE, lw=1.0 if ladder else 1.4, zorder=3, label='_sweep')
    herm_status_points(ax, rs, norm, lambda r: err(r, norm), cost, ms=5.2, mark_extrap=True)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.invert_xaxis()
    log_axis(ax, 'x', xs); log_axis(ax, 'y', ys); grid(ax)
    ax.set_xlabel(ERRLAB); ax.set_ylabel(WORKLAB)
    single_legend(fig, hs_st, 1, fig.get_figheight())
    failed = [r for r in of(case, HERM) if status(r, norm) == 'failed']
    ftxt = ('Tested time steps that did not reach T (no error at T, so not on the axes): ' +
            ', '.join(f'dt = {dt_(r):.3g}' for r in failed) + '.' if failed else 'No tested time step failed to reach T.')
    if ladder:
        cap = (f'Work-precision of HERM over every tested time step, marker shape = run status. {case_words(case)} x = {ERRDEF[norm]} '
               f'(error decreases to the right, as on every work-precision figure); y = work. Filled circle = completed with no fallback; '
               f'half-filled = completed with retries (some steps redone by the fallback); hollow = fallback-dominated (the run was flagged rejected: the fallback redid all or nearly all of its main steps, so it does not measure HERM at that dt). {FALLBACKDEF} {ftxt} {status_counts_words(case, norm)} The line follows the dt sweep. '
               f'{REFDEF}{start_words(case)} {COSTDEF}')
        o.save(fig, 'cost_vs_error_ladder_with_fallback_rungs', stem(case), cap, [case['path']])
    else:
        cap = (f'HERM work-precision. {case_words(case)} x = {ERRDEF[norm]} (error decreases to the right, as on every work-precision '
               f'figure); y = work. Markers at the tested time steps (dt = ' + ', '.join(f'{dt_(r):.3g}' for r in rs) + '); the line '
               f'connects them in order of the dt sweep, not in order of error. Marker fill = run status (filled: no fallback; '
               f'half-filled: some steps redone by the fallback; hollow: fallback-dominated (the run was flagged rejected: the fallback redid all or nearly all of its main steps, so it does not measure HERM at that dt)). {ftxt} {REFDEF}'
               f'{start_words(case)} {COSTDEF}')
        o.save(fig, 'cost_vs_error_base_only', stem(case), cap, [case['path']])


def k_wp_vs(o, case, norm, baselines):
    methods = [HERM] + baselines
    if not any(done(of(case, m), norm) for m in baselines): return
    hs_st, _ = herm_status_handles(case, norm)
    fig, ax, _ = single_fig('Work–precision comparison', case, h=4.25, legend_rows=math.ceil((len(methods) + len(hs_st)) / 2))
    drawn, xs, ys = draw_wp_methods(ax, case, norm, methods)
    log_axis(ax, 'x', xs); log_axis(ax, 'y', ys); grid(ax)
    single_legend(fig, method_handles(drawn) + hs_st, 2, fig.get_figheight())
    o.save(fig, 'cost_vs_error_vs_comparators', stem(case), wp_vs_caption(case, norm, methods), [case['path']])


def wp_vs_caption(case, norm, methods):
    return (f'Work-precision comparison (primary figure). {case_words(case)} x = {ERRDEF[norm]} (error decreases to the right on every '
            f'work-precision figure); y = work, one cost convention for every method. {REFDEF} Each line joins one method\'s completed '
            f'runs in order of dt. HERM runs where the fallback acted are drawn with the same cost convention: half-filled = some steps '
            f'redone by the fallback, hollow = fallback-dominated (the run was flagged rejected: the fallback redid all or nearly all of its main steps, so it does not measure HERM at that dt). {FALLBACKDEF} Baselines: '
            f'{"; ".join(METHOD_WORDS[m] for m in methods if m != HERM)}.{missing_words(case, norm, methods)}{start_words(case, methods, norm)} '
            f'{COSTDEF}')


def k_iter_fb(o, case, norm):
    hs_st, _ = herm_status_handles(case, norm)
    fig, ax, _ = single_fig('Fixed-point iterations per time step', case, legend_rows=len(hs_st))
    rs = draw_iterations(ax, case, norm)
    if rs:
        single_legend(fig, hs_st, 1, fig.get_figheight())
        o.save(fig, 'passes_per_step_base_only', stem(case),
               f'Fixed-point iterations per time step of HERM. {case_words(case)} {iterations_caption(case, norm, rs)} Paired with the '
               f'fallback figure of the same case (same dt axis). Markers: filled = no fallback, half-filled = some steps redone by the '
               f'fallback, hollow = fallback-dominated (the run was flagged rejected: the fallback redid all or nearly all of its main steps, so it does not measure HERM at that dt).', [case['path']])
    else: plt.close(fig)
    fig, ax, _ = single_fig(r'Time steps requiring fallback to $\Delta t/2$', case, legend_rows=len(hs_st))
    rs = draw_fallback(ax, case, norm)
    if rs:
        single_legend(fig, hs_st, 1, fig.get_figheight())
        o.save(fig, 'fallbacks_base_only', stem(case), f'Time steps of HERM requiring the fallback. {case_words(case)} '
               f'{fallback_caption(case, norm, rs)} Paired with the iterations-per-step figure of the same case.', [case['path']])
    else: plt.close(fig)


def k_breakdown(o, case, norm):
    for absolute in (False, True):
        setup()
        sel = done(of(case, HERM), norm)
        if not sel: return
        fig, ax, _ = single_fig('Breakdown of HERM computational work', case, h=4.9, legend_rows=4, extra_bottom=0.22)
        info, bad = draw_breakdown(ax, case, norm, absolute=absolute)
        if bad: o.bad.append((stem(case), bad)); plt.close(fig); return
        if not info: plt.close(fig); return
        single_legend(fig, breakdown_handles(info), 2, fig.get_figheight())
        o.save(fig, 'cost_breakdown', stem(case) + ('__absolute' if absolute else ''),
               f'Breakdown of HERM computational work. {case_words(case)} ' + breakdown_caption(case, info, absolute), [case['path']])


def k_largest_vs(o, case, norm):
    """horizontal dot plot: one row per method, one shared log axis of the largest completed dt"""
    rows = []
    for m in METHODS:
        rs = of(case, m)
        if not rs: continue
        if m == HERM:
            rows.append((m, 'HERM', largest(rs, norm, lambda r: completed(r, norm)), largest(rs, norm, lambda r: status(r, norm) == 'direct')))
        else:
            rows.append((m, m, largest(rs, norm, lambda r: completed(r, norm)), None))
    rows = [r for r in rows if r[2][0] > 0]
    if len(rows) < 2: return
    setup()
    h = 4.3
    fig, ax, _ = single_fig('Largest tested time step completed by method', case, h=h, legend_rows=3)
    ally = []
    for i, (m, lab, (v, top), nofb) in enumerate(rows):
        yv = len(rows) - 1 - i; st = mstyle(m)
        ax.axhline(yv, color='0.92', lw=0.6, zorder=0)
        ax.plot([v], [yv], ls='none', marker='D' if m == HERM else 'o', ms=5.5, mew=1.1, color=st['color'],
                mfc='white' if top else st['color'], mec=st['color'], zorder=5)
        if top:
            ax.annotate('', xy=(v * 2.2, yv), xytext=(v * 1.12, yv),
                        arrowprops=dict(arrowstyle='->', color=st['color'], lw=0.9, shrinkA=0, shrinkB=0), zorder=4)
            ally.append(v * 2.4)
        ally.append(v)
        if nofb and nofb[0] > 0:
            ax.plot([nofb[0]], [yv], ls='none', marker='o', ms=5.5, mew=1.1, color=st['color'],
                    mfc='white' if nofb[1] else st['color'], mec=st['color'], zorder=5)
            ally.append(nofb[0])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows][::-1], fontsize=7)
    for t, r in zip(ax.get_yticklabels(), rows[::-1]): t.set_color(MSTYLE[r[0]]['color'] if r[0] != 'SSPRK3' else '#8a8b10')
    ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_xscale('log'); log_axis(ax, 'x', ally)
    ax.grid(True, axis='x', which='major', lw=0.35, color='0.85'); ax.set_axisbelow(True)
    ax.set_xlabel(r'largest completed time step $\Delta t$')
    hs = [Line2D([0], [0], ls='none', marker='o', ms=5, color='0.3', label=r'completed, no fallback to $\Delta t/2$'),
          Line2D([0], [0], ls='none', marker='D', ms=5, color=HUE, label=r'HERM completed, fallback to $\Delta t/2$ allowed')]
    single_legend(fig, hs, 1, h)
    tested = '; '.join(f'{m}: {max(dt_(r) for r in of(case, m) if dt_(r) > 0):.3g}' for m, *_ in rows)
    o.save(fig, 'largest_stable_step_vs_comparators', stem(case),
           f'Largest tested time step completed, by method. {case_words(case)} One row per method on one shared logarithmic dt axis. '
           f'{LARGEST_DEF} Only HERM has a fallback, so the baselines have one marker each (completed without fallback). Largest dt '
           f'tested per method: {tested}. A method absent from the rows completed no tested step.', [case['path']])


# ------------------------------------------------------------------------------------------------ per-equation (all M) kinds
def k_largest_base(o, cs, norm):
    if len(cs) < 1 or not any(of(c, HERM) for c in cs): return
    c0 = cs[0]
    fig, ax, _ = single_fig('Largest tested time step completed', dict(c0, M=[c['M'] for c in cs]), legend_rows=3)
    draw_largest_vs_M(ax, cs, norm, [HERM])
    single_legend(fig, largest_handles([]), 1, fig.get_figheight())
    Ms = [c['M'] for c in cs]
    o.save(fig, 'largest_stable_step_base_only', f'{slug(c0, False)}_Mall',
           f'Largest tested time step completed by HERM against the spatial resolution M = {Ms}. {case_words(dict(c0, M=Ms))} '
           f'{LARGEST_DEF} {FALLBACKDEF}', [c['path'] for c in cs])


def k_cost_vs_M(o, cs, norm, eps, baselines):
    methods = [HERM] + baselines
    c0 = cs[0]
    setup()
    fig, ax, _ = single_fig('Computational work at matched error', dict(c0, M=[c['M'] for c in cs]), h=4.45,
                            legend_rows=math.ceil((len(methods) + 1) / 2),
                            extra_line=r'target error $\varepsilon=%s$' % tex_pow(eps))
    drawn, missing = draw_cost_vs_M(ax, cs, norm, eps, methods)
    if HERM not in drawn or len(drawn) < 2: plt.close(fig); return
    hs = method_handles(drawn)
    single_legend(fig, hs, 2, fig.get_figheight())
    e_tag = f'{eps:.0e}'.replace('e-0', 'e-').replace('e+0', 'e+')
    o.save(fig, 'cost_vs_M_at_equal_error_vs_comparators', f'{slug(c0, False)}_Mall_eps{e_tag}',
           f'Computational work at matched error. {case_words(dict(c0, M=[c["M"] for c in cs]))} ' +
           cost_vs_M_caption(norm, eps, missing), [c['path'] for c in cs])
    # supplement: the 2x2 pair grid, common limits
    fig, axes, h = composite_fig(2, 2, 'Computational work at matched error, all baselines', panel_h=2.55, legend_rows=2, top_pad=0.84)
    fig.text(0.5, 1 - 0.30 / h, f'{short_name(c0)};  ' + r'target error $\varepsilon=%s$' % tex_pow(eps), ha='center', va='top',
             fontsize=7.6)
    allmiss, drawn_all = [], []
    for i, (ax, pair) in enumerate(zip(axes.ravel(), PAIRS)):
        d, miss = draw_cost_vs_M(ax, cs, norm, eps, [HERM] + list(pair)); allmiss += [x for x in miss if x not in allmiss]
        drawn_all += [m for m in d if m not in drawn_all]
        panel_title(ax, LETTERS[i], ' and '.join(pair) + ' with HERM', c0)
    ys = [l.get_ydata()[0] for ax in axes.ravel() for l in ax.get_lines() if l.get_label() == '_p']
    for ax in axes.ravel(): log_axis(ax, 'y', ys)
    share_labels(fig, axes, 'spatial degrees of freedom $M$', WORKLAB + r' at error $\varepsilon$')
    hs = method_handles([m for m in METHODS if m in drawn_all])
    composite_legend(fig, [(hs, 5)], h)
    o.save(fig, 'cost_vs_M_at_equal_error_vs_comparators_full', f'{slug(c0, False)}_Mall_eps{e_tag}',
           f'Computational work at matched error, all baselines (supplement); the four panels share the same axis limits. '
           f'{case_words(dict(c0, M=[c["M"] for c in cs]))} ' + cost_vs_M_caption(norm, eps, allmiss), [c['path'] for c in cs])


def sub_line(case):
    """the subtitle of a one-case multi-panel figure (as before 10 Nov): name, M, T; the equation is on every panel title"""
    return f'{short_name(case, with_M=True)}, $T={case["T"]:g}$'


def slug(case, with_M=True):
    t = short_name(case)
    t = re.sub(r'\$|\\|\{|\}', '', t).replace('=', '').replace('\u2013', '-')
    t = re.sub(r'[^A-Za-z0-9.+-]+', '_', t).strip('_').replace('.', 'p')
    return t + (f'_M{case["M"]}' if with_M else '')


def stem(case): return slug(case)


def gslug(case): return slug(case, False)        # --by-case: the equation's sub-folder


# ------------------------------------------------------------------------------------------------ composites
def regimes_note(cases_by_regime):
    names = [f'{w}: {long_name(cs[0])}, {tex_plain(eq_parts(cs[0])[0])}' for w, cs in zip(REGIME_WORDS, cases_by_regime)]
    return ('Only 1-D data exists in this rerun: where a 1-D and a 2-D row were asked for, the two rows are two representative 1-D '
            'regimes instead (' + '; '.join(names) + '). ')


def eq_line(case):
    eq, co = eq_parts(case)
    return eq


def composites(o, cases, norm, baselines, regimes, comp_M, detail_M, comp_eps, exact=False, exact_only=False):
    by = collections.defaultdict(list)
    for c in cases: by[c['case_stem']].append(c)
    R = [sorted(by.get(s, []), key=lambda c: c['M']) for s in regimes]
    if any(not r for r in R):
        return [f'composites skipped: regime stem(s) not loaded: {[s for s, r in zip(regimes, R) if not r]}']
    note = regimes_note(R)
    if exact or exact_only: exact_composite(o, R, norm, baselines, note, EXACT_LEVELS)
    if exact_only: return []
    pick = lambda cs, M: next((c for c in cs if c['M'] == M), None)
    methods = [HERM] + baselines
    msgs = []
    srcs = lambda cl: [c['path'] for c in cl if c]

    # 1. temporal convergence 2x2 and 2. work-precision 2x2: rows = regimes, columns = the two resolutions
    for what in ('order', 'wp'):
        cells = [[pick(R[i], M) for M in comp_M] for i in range(2)]
        if any(c is None for row in cells for c in row):
            msgs.append(f'composite {what}: a requested M {comp_M} is missing for a regime'); continue
        title = 'Temporal convergence by method' if what == 'order' else 'Work–precision comparison'
        fig, axes, h = composite_fig(2, 2, title, panel_h=2.6, legend_rows=2)
        drawn_all, k = [], 0
        for i in range(2):
            for j in range(2):
                ax, c = axes[i][j], cells[i][j]
                d, xs, ys = (draw_conv_methods if what == 'order' else draw_wp_methods)(ax, c, norm, methods)
                log_axis(ax, 'x', xs); log_axis(ax, 'y', ys); grid(ax)
                drawn_all += [m for m in d if m not in drawn_all]
                panel_title(ax, LETTERS[k], short_name(c, with_M=True), c); k += 1
        share_labels(fig, axes, r'time step $\Delta t$' if what == 'order' else ERRLAB, ERRLAB if what == 'order' else WORKLAB)
        hs_st = []                # v3: no run-status legend entries
        composite_legend(fig, [(method_handles([m for m in methods if m in drawn_all]), 5), (hs_st, 3)], h)
        eqs = ' '.join(f'Row {i + 1} ({REGIME_WORDS[i]}): {long_name(R[i][0])}, {eq_line(R[i][0]).replace("$", "")}, T = {R[i][0]["T"]:g}.'
                       for i in range(2))
        miss = ''.join(missing_words(c, norm, methods) for row in cells for c in row)
        if what == 'order':
            ps = '; '.join(f'({LETTERS[2 * i + j]}) ' + ', '.join(
                (f'{m} {fit_order(of(cells[i][j], m), norm)[0]:.2f}' if math.isfinite(fit_order(of(cells[i][j], m), norm)[0]) else f'{m} -')
                for m in methods if done(of(cells[i][j], m), norm)) for i in range(2) for j in range(2))
            cap = (f'Temporal convergence by method, HERM and selected baselines. {note}{eqs} Columns: M = {comp_M[0]} and M = '
                   f'{comp_M[1]} grid points. y = {ERRDEF[norm]}. {REFDEF} Lines join each method\'s completed runs in order of dt. '
                   f'HERM markers by run status (filled: no fallback; half-filled: some steps redone by the fallback; hollow: fallback-dominated (the run was flagged rejected: the fallback redid all or nearly all of its main steps, so it does not measure HERM at that dt)'
                   f'). Fitted orders (window as in the HERM convergence figure): {ps}. Baselines: '
                   f'{"; ".join(METHOD_WORDS[m] for m in baselines)}.{miss}')
            name = 'temporal_convergence_2x2'
        else:
            cap = (f'Work-precision comparison, HERM and selected baselines; same cases and panel order as the convergence composite. '
                   f'{note}{eqs} Columns: M = {comp_M[0]} and M = {comp_M[1]} grid points. x = {ERRDEF[norm]} (error decreases to the '
                   f'right on every work-precision figure); y = work, one cost convention for every method. {REFDEF} HERM runs where '
                   f'the fallback acted are drawn with distinct markers and the same cost convention. {FALLBACKDEF}{miss}'
                   + ''.join(f' ({LETTERS[2 * i + j]}){start_words(cells[i][j], methods, norm)}' for i in range(2) for j in range(2))
                   + f' {COSTDEF}')
            name = 'work_precision_2x2'
        o.save(fig, 'composites', name, cap, srcs([c for row in cells for c in row]))

    # 3. matched-error cost vs resolution 1x2 (interpolated; with --exact the exact composite above replaces it)
    if not exact:
        fig, axes, h = composite_fig(1, 2, 'Computational work at matched error', panel_h=2.75, legend_rows=1)
        allmiss, drawn_all = [], []
        for i in range(2):
            ax = axes[0][i]
            d, miss = draw_cost_vs_M(ax, R[i], norm, comp_eps, methods)
            allmiss += [f'({LETTERS[i]}) ' + x for x in miss]; drawn_all += [m for m in d if m not in drawn_all]
            panel_title(ax, LETTERS[i], short_name(R[i][0]) + r';  $\varepsilon=%s$' % tex_pow(comp_eps), R[i][0])
        share_labels(fig, axes, 'spatial degrees of freedom $M$', WORKLAB + r' at error $\varepsilon$')
        hs = method_handles([m for m in methods if m in drawn_all])
        composite_legend(fig, [(hs, 6)], h)
        o.save(fig, 'composites', 'matched_error_cost_vs_resolution_1x2',
               'Computational work at matched error against resolution, HERM and selected baselines. ' +
               cost_vs_M_caption(norm, comp_eps, allmiss, note), srcs([c for cs in R for c in cs]))

    # 4. iterations + fallback 2x2 (rows = regimes at detail M, dt shared within a row) and 5. HERM cost diagnostics 2x2
    det = [pick(R[i], detail_M) for i in range(2)]
    if any(c is None for c in det):
        msgs.append(f'composites at M = {detail_M}: missing for a regime')
    else:
        fig, axes, h = composite_fig(2, 2, r'Iterations and fallback to $\Delta t/2$', panel_h=2.45, legend_rows=1, wspace=0.30)
        caps = []
        for i in range(2):
            a1, a2 = axes[i]
            r1 = draw_iterations(a1, det[i], norm); r2 = draw_fallback(a2, det[i], norm)
            a2.sharex(a1)
            xs = [dt_(r) for r in (r1 or []) + (r2 or [])]
            log_axis(a1, 'x', xs); log_axis(a2, 'x', xs)
            panel_title(a1, LETTERS[2 * i], short_name(det[i], with_M=True), det[i])
            panel_title(a2, LETTERS[2 * i + 1], short_name(det[i], with_M=True), det[i])
            caps.append(f'Row {i + 1} ({REGIME_WORDS[i]}): {long_name(det[i])}, M = {det[i]["M"]}, T = {det[i]["T"]:g}. '
                        f'Iterations per step: ' + '; '.join(f'dt = {dt_(r):.3g}: {pps(r):.2f}' for r in r1 or []) +
                        '. Fallback counts (steps redone / main steps): ' +
                        '; '.join(f'dt = {dt_(r):.3g}: {int(fallbacks(r))} of {int(steps_main(r))}' for r in r2 or []) + '.')
        hs_st = []                # v3: no run-status legend entries
        composite_legend(fig, [(hs_st, 3)], h)
        o.save(fig, 'composites', 'iterations_and_fallback_2x2',
               f'Iterations and fallback of HERM. {note}Left column: mean fixed-point iterations per time step = (all iterations after '
               f'the start, those of rejected attempts and of fallback sub-steps included) / (main steps after the start); start-up '
               f'excluded. Right column: share of the attempted main steps that needed the fallback. The dt axis is shared within each '
               f'row. {FALLBACKDEF} ' + ' '.join(caps), srcs(det))

        fig, axes, h = composite_fig(2, 2, 'HERM cost diagnostics', panel_h=2.5, legend_rows=3, wspace=0.36, extra_bottom=0.12,
                                     hspace=0.80)
        caps, hb_all = [], []
        for i in range(2):
            a1, a2 = axes[i]; c = det[i]
            rs = done(of(c, HERM), norm)
            xs = [err(r, norm) for r in rs]; ys = [cost(r) for r in rs]
            a1.plot(xs, ys, color=HUE, lw=1.0, zorder=3, label='_sweep')
            herm_status_points(a1, rs, norm, lambda r: err(r, norm), cost, ms=5.0, mark_extrap=True)
            a1.set_xscale('log'); a1.set_yscale('log'); a1.invert_xaxis(); log_axis(a1, 'x', xs); log_axis(a1, 'y', ys); grid(a1)
            a1.set_xlabel(ERRLAB); a1.set_ylabel(WORKLAB)
            info, bad = draw_breakdown(a2, c, norm)
            if bad: o.bad.append(('composite cost diagnostics', bad))
            panel_title(a1, LETTERS[2 * i], short_name(c, with_M=True), c); panel_title(a2, LETTERS[2 * i + 1], short_name(c, with_M=True), c)
            if info:
                hb_all += [hh for hh in breakdown_handles(info) if hh.get_label() not in [x.get_label() for x in hb_all]]
                caps.append(f'Row {i + 1} ({REGIME_WORDS[i]}): {long_name(c)}, M = {c["M"]}, T = {c["T"]:g}. ' + status_counts_words(c, norm) +
                            start_words(c, (HERM,), norm) +
                            ' Excluded bookkeeping as a share of the counted work: ' +
                            '; '.join(f'dt = {dt_(r):.3g}: {100 * f(r["bookkeeping_excluded_feq"]) / cost(r):.1f} %' for r in info['rows']) + '.')
        hs_st = []                # v3: no run-status legend entries
        composite_legend(fig, [(hs_st, 3), (hb_all, 4)], h)
        o.save(fig, 'composites', 'herm_cost_diagnostics_2x2',
               f'HERM cost diagnostics. {note}Left column: work-precision of HERM with run-status markers (x = {ERRDEF[norm]}, error '
               f'decreasing to the right; line = the dt sweep). Right column: share of the counted work per tested time step, stacked by '
               f'mutually exclusive component, dt increasing to the right (hatched = fallback acted). {FALLBACKDEF} ' + ' '.join(caps) +
               f' {COSTDEF}', srcs(det))

    # 6. largest completed step 1x2
    fig, axes, h = composite_fig(1, 2, 'Largest tested time step completed', panel_h=2.75, legend_rows=2)
    for i in range(2):
        draw_largest_vs_M(axes[0][i], R[i], norm, methods)
        panel_title(axes[0][i], LETTERS[i], short_name(R[i][0]), R[i][0])
    share_labels(fig, axes, 'grid points $M$', r'largest completed $\Delta t$')
    composite_legend(fig, [(largest_handles(methods), 4)], h)
    o.save(fig, 'composites', 'largest_completed_step_1x2',
           f'Largest tested time step completed against resolution, HERM and selected baselines. {note}{LARGEST_DEF} {FALLBACKDEF} '
           f'Baselines have no fallback: their marker is their method symbol.', srcs([c for cs in R for c in cs]))
    return msgs


# ------------------------------------------------------------------------------------------------ exact equal-error pairs (--exact)
EXACT_LEVELS = None                 # v3: matched-error levels of the ratio-vs-M figures (None = every decade that has a curve)
Q_HIGH = 0.4                        # the project's rule: a HERM run with measured q >= 0.4 is a high-q run
EXACT_WHY = {
    'floor': 'the smallest comparator step count tried (N = 4, the ladder floor) already meets the error, so N* <= 4 and N*-1 was not run',
    'not_reached': 'the comparator ladder stopped at its cap before meeting the error',
    'not_run': 'the comparator was not run on this case',
    'no_search': 'no exact search is stored for this run',
    'no_row': 'the comparator run at N* is not in the file',
    'herm_cost': 'the HERM run has no positive work',
    'inconsistent': 'the stored pair fails the check (N* meets, N*-1 misses or is unstable, same HERM error)'}
EXACT_SHORT = {'floor': 'floor', 'not_reached': 'not reached', 'not_run': 'not run', 'no_search': 'no search',
               'no_row': 'no N* row', 'herm_cost': 'no HERM work', 'inconsistent': 'inconsistent'}
EXACT_CAPTION = ('Every point is an exact equal-error pair (N* meets, N*-1 misses): N* = the smallest whole number of comparator steps '
                 'whose error at T is at most the error of that HERM run, both N* and N*-1 were run and measured (N*-1 missed the error '
                 'or did not complete). Nothing is interpolated. The comparator work is its measured work at N*, and the ratio is HERM '
                 'work / comparator work at N* (below 1: HERM cheaper).')


def exact_pair(case, r, m, norm):
    """the stored exact equal-error pair of HERM run r against comparator m in the error norm: dict(kind, N, cost, ratio, nonmono,
    nm1_unstable, flags). kind 'exact' = a usable pair; any other kind is a gap (EXACT_WHY). Checked before use: the stored HERM error
    equals this run's error, err(N*) <= it, err(N*-1) > it or N*-1 unstable, and the comparator row at N* in the file carries err(N*)."""
    out = dict(kind=None, N=None, Nm1=None, cost=math.nan, ratio=math.nan, err_N=math.nan, err_Nm1=math.nan, nonmono=False,
               nm1_unstable=False, flags=[], herm_extrap=extrapolated(r), comp_extrap=False,
               stab_limited=False, comp_row=None)
    comp = of(case, m)
    e = ((r.get('equal_error_exact') or {}).get(m) or {}).get(norm)
    if e is None:
        out['kind'] = 'not_run' if not comp else 'no_search'; return out
    out['flags'] = [str(x) for x in (e.get('flags') or [])]
    st = e.get('status')
    if st == 'meets_at_ladder_floor': out.update(kind='floor', N=e.get('N_star')); return out
    if st == 'not_reached': out['kind'] = 'not_reached'; return out
    if st != 'exact' or e.get('N_star') is None: out['kind'] = 'no_search'; return out
    N = int(e['N_star']); eh, eN, eM = f(e.get('e_hermes')), f(e.get('err_N_star')), f(e.get('err_N_star_minus_1'))
    out.update(N=N, Nm1=e.get('N_star_minus_1'), err_N=eN, err_Nm1=eM, nm1_unstable=not math.isfinite(eM),
               nonmono=any('nonmonotone' in x for x in out['flags']))
    e_r = err(r, norm)
    if not (eh > 0 and abs(eh - e_r) <= 1e-9 * eh and eN <= eh and (not math.isfinite(eM) or eM > eh)
            and e.get('N_star_minus_1') is not None and int(e['N_star_minus_1']) == N - 1):
        out['kind'] = 'inconsistent'; return out
    rows = [x for x in comp if int(x['Nt']) == N and x.get('stable') and cost(x) > 0 and abs(err(x, norm) - eN) <= 1e-9 * eN]
    if not rows: out['kind'] = 'no_row'; return out
    if not cost(r) > 0: out['kind'] = 'herm_cost'; return out
    cr = rows[0]; c = cost(cr)
    out.update(kind='exact', cost=c, ratio=cost(r) / c, comp_extrap=extrapolated(cr), comp_row=cr,
               stab_limited=stability_limited(out, eh))
    return out


def stability_limited(p, eps):
    """the comparator's cheapest stable run: N*-1 did not complete and err(N*) is far below the target (< eps*/10), so N* is set by
    stability, not by accuracy"""
    return bool(p.get('nm1_unstable')) and math.isfinite(p.get('err_N', math.nan)) and p['err_N'] < eps / STAB_GAP


def point_classes(p, side='ratio'):
    """the marker classes of one exact-pair point: 'stability_limited', 'start_extrapolated' (side 'ratio': either run of the pair;
    side 'comp': the comparator run at N*), 'non_monotone'"""
    out = []
    if p.get('stab_limited'): out.append('stability_limited')
    if p.get('comp_extrap') or (side == 'ratio' and p.get('herm_extrap')): out.append('start_extrapolated')
    if p.get('nonmono'): out.append('non_monotone')
    return out


def herm_runs(case, norm):
    """every HERM run that reached T, in order of dt (fallback-dominated runs included; they keep their status marker)"""
    return done(of(case, HERM), norm)


def exact_marker_kw(m, p, ms=None, side='ratio'):
    """filled = exact pair; left-half-filled = exact pair whose search flagged a non-monotone error (a smaller or a larger N also
    crosses the error); the method colour as on every other figure. Shape = the method symbol, or a star for a
    stability-limited pair. (A start-extrapolated point is drawn by plot_exact_point: hollow with a centre dot.)"""
    st = mstyle(m)
    star = 'stability_limited' in point_classes(p, side)
    size = ms or (st['ms'] + 1.0)
    kw = dict(ls='none', marker='*' if star else ('o' if m == HERM else st['marker']), ms=size * (1.6 if star else 1.0), mew=0.9,
              color=st['color'], mec=st['color'], mfc=st['color'])
    if p.get('nonmono'): kw.update(fillstyle='left', markerfacecoloralt='white')
    return kw


def plot_exact_point(ax, x, y, m, p, side='ratio', ms=None, zorder=4, alpha=None):
    """one exact-pair point with its marker class (point_classes)"""
    kw = exact_marker_kw(m, p, ms, side)
    if 'start_extrapolated' in point_classes(p, side):
        extrap_point(ax, x, y, kw['color'], kw['marker'], kw['ms'], zorder, mew=0.9, label='_p'); return
    if alpha is not None: kw['alpha'] = alpha
    ax.plot([x], [y], zorder=zorder, label='_p', **kw)


def gap_mark(ax, x, k, color, top=False):
    """a run with no exact pair: an x in the method colour at the bottom of the panel (top=True: along the top edge, used on the
    ratio axes), at that run's abscissa (stacked by method)"""
    from matplotlib.transforms import blended_transform_factory
    ax.plot([x], [(0.97 - 0.03 * k) if top else (0.03 + 0.03 * k)], transform=blended_transform_factory(ax.transData, ax.transAxes), ls='none', marker='x',
            ms=4.0, mew=1.0, color=color, zorder=6, clip_on=False, label='_gap')


def exact_handles(methods, herm_status=None, nonmono=False, gaps=False, extra=()):
    """v3: plain method names only (no filled / half-filled / gap legend entries; the captions explain the markers)"""
    return method_handles(methods) + list(extra)


def gap_words(gaps):
    """gaps = [(method, label of the run, kind)] -> one sentence per reason"""
    if not gaps: return 'Runs with no exact pair: none.'
    by = collections.defaultdict(list)
    for m, lab, kind in gaps: by[kind].append(f'{m} at {lab}')
    return 'Runs with no exact pair (drawn as a gap, never interpolated): ' + ' '.join(
        f'{EXACT_WHY.get(k, k)}: {", ".join(v)}.' for k, v in by.items())


def draw_exact_vs_dt(ax_w, ax_r, case, norm, methods, ls=None, runs=None):
    """(ax_w) work of HERM and of each comparator at N*, at the HERM dt; (ax_r) the ratio HERM / comparator. Lines join the exact
    points of one method in order of dt and break at a gap. Either axis may be None. 10 Nov 2026: fallback-dominated HERM runs
    (flagged rejected) are left out of the ratio axis (as the vs-M and vs-q figures); every point carries its marker class."""
    rs = herm_runs(case, norm) if runs is None else runs
    drawn, gaps, AX, AYw, AYr, nonmono = [], [], [], [], [], False
    if not rs: return drawn, gaps, AX, AYw, AYr, nonmono
    AX = [dt_(r) for r in rs]
    if ax_w is not None and HERM in methods:
        ax_w.plot(AX, [cost(r) for r in rs], color=HUE, ls='-', lw=MSTYLE[HERM]['lw'], zorder=5, label='_herm_line')
        herm_status_points(ax_w, rs, norm, dt_, cost, mark_extrap=True)
        AYw += [cost(r) for r in rs]; drawn.append(HERM)
    for k, m in enumerate([x for x in methods if x != HERM]):
        P = [(r, exact_pair(case, r, m, norm)) for r in rs]
        if all(p['kind'] == 'not_run' for _, p in P): continue
        st = mstyle(m)
        for ax, key, acc, side in ((ax_w, 'cost', AYw, 'comp'), (ax_r, 'ratio', AYr, 'ratio')):
            if ax is None: continue
            keep = [not (side == 'ratio' and r.get('rejected_regime')) for r, _ in P]
            xs = [dt_(r) if p['kind'] == 'exact' and kp else math.nan for (r, p), kp in zip(P, keep)]
            ys = [p[key] if p['kind'] == 'exact' and kp else math.nan for (_, p), kp in zip(P, keep)]
            lx = [x for x, kp in zip(xs, keep) if kp]; ly = [y for y, kp in zip(ys, keep) if kp]   # excluded: off the curve
            ax.plot(lx, ly, color=st['color'], ls=ls or st['ls'], lw=st['lw'], zorder=3, label='_l')
            for (r, p), y, kp in zip(P, ys, keep):
                if not kp: continue
                if p['kind'] == 'exact':
                    plot_exact_point(ax, dt_(r), y, m, p, side); acc.append(y)
                else:
                    gap_mark(ax, dt_(r), k, st['color'], top=ax is ax_r)
        for r, p in P:
            if p['kind'] != 'exact': gaps.append((m, f'dt = {dt_(r):.3g}', p['kind']))
            nonmono |= p['kind'] == 'exact' and p['nonmono']
        drawn.append(m)
    for ax in (ax_w, ax_r):
        if ax is None: continue
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'HERM time step $\Delta t$')
    if ax_w is not None: ax_w.set_ylabel(WORKLAB + ' at equal error')
    if ax_r is not None:
        ax_r.axhline(1.0, color='0.35', lw=0.7, ls=':', zorder=1, label='_one'); AYr.append(1.0)
        ax_r.set_ylabel(r'work ratio HERM / comparator')
    return drawn, gaps, AX, AYw, AYr, nonmono


MARKER_CAPTION = ('Marker classes: a star in the method colour = stability-limited pair: comparator\'s cheapest stable run; its error is '
                  'below the target (N*-1 did not complete and err(N*) < eps*/10). A hollow marker with a centre dot = short run: '
                  'the start covers at least 25 % of the steps (on a ratio: of the HERM run or of the comparator run at N*; on a work '
                  'axis: of that run), so its work counts only the few steps after the start; drawn, never dropped.')


def pair_cell(m, p):
    """one comparator cell of a caption: N*, scaled work (raw), ratio (raw) and the marker classes"""
    if p['kind'] == 'exact':
        cl = point_classes(p, 'ratio')
        return (f'{m} N* {p["N"]}, {p["cost"]:.4g}, ratio {p["ratio"]:.3g}' +
                (f' [{", ".join(x.replace("_", " ") for x in cl)}]' if cl else ''))
    return f'{m} no pair ({EXACT_SHORT.get(p["kind"], p["kind"])})'


def herm_cell(r, norm):
    return (f'dt = {dt_(r):.3g} (N = {int(r["Nt"])}, error {err(r, norm):.3g}, HERM work {cost(r):.4g}' +
            (', short run' if extrapolated(r) else '') + (', fallback-dominated' if r.get('rejected_regime') else '') + ')')


def exact_pair_words(case, norm, methods, runs=None):
    """every drawn number, for the caption: per HERM run, its error and work, then N*, work and ratio per comparator with the
    marker classes"""
    out = []
    for r in (herm_runs(case, norm) if runs is None else runs):
        cells = [pair_cell(m, exact_pair(case, r, m, norm)) for m in methods if m != HERM]
        cells = [c for c in cells if not c.endswith('(not run)')]
        out.append(herm_cell(r, norm) + ': ' + '; '.join(cells))
    return ' | '.join(out)


def class_words(case, norm, methods, ratio=True, runs=None):
    """the caption lists of the marker classes on one per-case figure: start-extrapolated HERM runs and comparator runs at N*,
    stability-limited pairs, and (ratio panels) the fallback-dominated HERM runs left out"""
    rs_all = herm_runs(case, norm) if runs is None else runs
    hx = [r for r in rs_all if extrapolated(r)]
    cx, stab, rej = [], [], [r for r in rs_all if r.get('rejected_regime')]
    for r in rs_all:
        if ratio and r.get('rejected_regime'): continue
        for m in methods:
            if m == HERM: continue
            p = exact_pair(case, r, m, norm)
            if p['kind'] != 'exact': continue
            if p['comp_extrap']: cx.append(f'{m} N* = {p["N"]} (matched to HERM dt = {dt_(r):.3g})')
            if p['stab_limited']: stab.append(f'{m} N* = {p["N"]} at HERM dt = {dt_(r):.3g} (err(N*) = {p["err_N"]:.2g}, '
                                              f'eps* = {err(r, norm):.2g})')
    s = ('Short HERM runs (start >= 25 % of the steps): ' +
         (', '.join(f'dt = {dt_(r):.3g} (N = {int(r["Nt"])}, start {start_info(r)["span"]} steps)' for r in hx) or 'none') + '. '
         'Short comparator runs at N* (start >= 25 % of the steps): ' + ('; '.join(cx) or 'none') + '. '
         'Stability-limited pairs: ' + ('; '.join(stab) or 'none') + '.')
    if ratio:
        s += (' Fallback-dominated HERM runs (flagged rejected) left out of the ratio panels: ' +
              (', '.join(f'dt = {dt_(r):.3g} (N = {int(r["Nt"])})' for r in rej) or 'none') + '.')
    return s


def k_exact_vs_dt(o, case, norm, baselines):
    methods = [HERM] + baselines
    rs = herm_runs(case, norm)
    if not rs:
        o.skipped([case], 'exact_work_at_equal_error_vs_dt', 'no HERM run reached T')
        o.skipped([case], 'exact_ratio_at_equal_error_vs_dt_full', 'no HERM run reached T'); return
    hs_st, _ = herm_status_handles(case, norm)
    nleg = len(methods)
    fig, axes, h = composite_fig(1, 2, 'Work at ' + EPSLAB, panel_h=2.75, legend_rows=math.ceil(nleg / 5), top_pad=0.84,
                                 wspace=0.38)
    fig.text(0.5, 1 - 0.30 / h, f'{short_name(case, with_M=True)}, $T={case["T"]:g}$', ha='center', va='top', fontsize=7.6)
    a, b = axes[0]
    drawn, gaps, AX, AYw, AYr, nonmono = draw_exact_vs_dt(a, b, case, norm, methods)
    if len(drawn) < 2:
        for k in ('exact_work_at_equal_error_vs_dt', 'exact_ratio_at_equal_error_vs_dt_full'):
            o.skipped([case], k, 'no baseline comparator was run on this case')
        plt.close(fig); return
    for ax in (a, b): log_axis(ax, 'x', AX); grid(ax)
    log_axis(a, 'y', AYw); ratio_axis(b, AYr)
    panel_title(a, 'a', 'work at the HERM run\'s own error', case)
    panel_title(b, 'b', 'work ratio at equal error', case)
    composite_legend(fig, [(exact_handles(drawn, hs_st, nonmono, bool(gaps)), 5)], h)
    cap = (f'Work at exact matched error against the HERM time step. {case_words(case)} Error = {ERRDEF[norm]}. (a) work of each HERM '
           f'run (line, run-status markers: filled = no fallback, half-filled = some steps redone by the fallback, hollow = '
           f'fallback-dominated, flagged rejected) and the work of each comparator at N*, drawn at the dt of the HERM run it is matched '
           f'to, so the points above one dt share one error. (b) the ratio HERM work / comparator work at N* (logarithmic axis); '
           f'dotted line = 1; fallback-dominated HERM runs are left out of (b). '
           f'{EXACT_CAPTION} Half-filled comparator markers: the exact search flagged a non-monotone error curve (a smaller N*-2 also '
           f'meets, or a larger N misses). {MARKER_CAPTION} {class_words(case, norm, methods)} {gap_words(gaps)} Values: '
           f'{exact_pair_words(case, norm, methods)}. Baselines: {"; ".join(METHOD_WORDS[m] for m in baselines)}. {COSTDEF}')
    o.save(fig, 'exact_work_at_equal_error_vs_dt', stem(case), cap, [case['path']], group=gslug(case))
    # supplement: the ratio for every comparator, 2x2 pair grid, common limits
    fig, axes, h = composite_fig(2, 2, 'Work ratio at ' + EPSLAB + ', all baselines', panel_h=2.55, legend_rows=2, top_pad=0.84)
    fig.text(0.5, 1 - 0.30 / h, sub_line(case), ha='center', va='top', fontsize=7.6)
    drawn_all, gaps_all, AXa, AYa, nm_all = [], [], [], [], False
    for i, (ax, pair) in enumerate(zip(axes.ravel(), PAIRS)):
        d, g, xs, _, ys, nm = draw_exact_vs_dt(None, ax, case, norm, list(pair))
        drawn_all += [m for m in d if m not in drawn_all]; gaps_all += g; AXa += xs; AYa += ys; nm_all |= nm
        panel_title(ax, LETTERS[i], ' and '.join(pair), case)
    for ax in axes.ravel(): log_axis(ax, 'x', AXa); ratio_axis(ax, AYa); grid(ax)
    share_labels(fig, axes, r'HERM time step $\Delta t$', 'work ratio HERM / comparator')
    composite_legend(fig, [(exact_handles([m for m in METHODS if m in drawn_all], None, nm_all, bool(gaps_all)), 5)], h)
    o.save(fig, 'exact_ratio_at_equal_error_vs_dt_full', stem(case),
           f'Work ratio HERM / comparator at exact matched error, every comparator (supplement); one panel per comparator pair, '
           f'common axis limits, logarithmic ratio axis, dotted line = 1. {case_words(case)} Error = {ERRDEF[norm]}. x = the dt of '
           f'the HERM run. Fallback-dominated HERM runs are left out. {EXACT_CAPTION} {MARKER_CAPTION} '
           f'{class_words(case, norm, METHODS)} {gap_words(gaps_all)} Values: {exact_pair_words(case, norm, METHODS)}. {COSTDEF}',
           [case['path']], group=gslug(case))


def level_tag(eps):
    """the error level in a file name: 1e-06 style (v3)"""
    return f'{eps:.0e}'


def level_run(case, norm, eps):
    """v3: the ONE HERM run of this case at the matched-error level eps: among the completed, non-fallback-dominated HERM runs whose
    own error lies within half a decade of eps (eps/sqrt(10) <= error < eps*sqrt(10), so every run belongs to exactly one decade
    level), the run whose error is closest to eps in log; None if there is none. Its exact pairs are used unchanged: eps* is that
    run's own error, never a moved or interpolated one."""
    lo, hi = eps / math.sqrt(10.0), eps * math.sqrt(10.0)
    rs = [r for r in herm_runs(case, norm) if not r.get('rejected_regime') and lo <= err(r, norm) < hi]
    if not rs: return None
    return min(rs, key=lambda r: (abs(math.log10(err(r, norm) / eps)), dt_(r)))


def auto_levels(cases, norm, need=2):
    """every decade 10^k at which at least `need` resolutions of this equation have a level run (a curve needs two points)"""
    ks = collections.Counter()
    for c in cases:
        seen = set()
        for r in herm_runs(c, norm):
            e = err(r, norm)
            if r.get('rejected_regime') or not e > 0: continue
            seen.add(int(math.floor(math.log10(e) + 0.5)))
        ks.update(seen)
    return [10.0 ** k for k in sorted(ks, reverse=True) if ks[k] >= need]


def draw_exact_ratio_vs_M(ax, cases, norm, methods, eps, ls=None, ms=3.8):
    """v3: at the error level eps, one HERM run per M (level_run) and, per comparator, ONE CURVE through its exact-pair ratios
    against M (a gap breaks the curve and is marked along the top edge of the panel). Logarithmic ratio axis."""
    cs = sorted(cases, key=lambda c: c['M']); Ms = [c['M'] for c in cs]
    sel = [(c, level_run(c, norm, eps)) for c in cs]
    ys, gaps, drawn, nonmono = [], [], [], False
    for k, m in enumerate([x for x in methods if x != HERM]):
        P = [(c, r, exact_pair(c, r, m, norm) if r is not None else None) for c, r in sel]
        if all(p is None or p['kind'] == 'not_run' for _, _, p in P): continue
        st = mstyle(m)
        yv = [p['ratio'] if p is not None and p['kind'] == 'exact' else math.nan for _, _, p in P]
        ax.plot(Ms, yv, color=st['color'], ls=ls or st['ls'], lw=st['lw'] + 0.3, zorder=3, label='_l')
        for (c, r, p), y in zip(P, yv):
            if p is None: continue
            if p['kind'] == 'exact':
                plot_exact_point(ax, c['M'], y, m, p, 'ratio', ms=ms); ys.append(y); nonmono |= p['nonmono']
            elif p['kind'] != 'not_run':
                gap_mark(ax, c['M'], k, st['color'], top=True); gaps.append((m, f'M = {c["M"]}, dt = {dt_(r):.3g}', p['kind']))
        drawn.append(m)
    ax.axhline(1.0, color='0.35', lw=0.7, ls=':', zorder=1, label='_one')
    M_axis(ax, Ms)
    ratio_axis(ax, ys); grid(ax)
    ax.set_xlabel('grid points $M$'); ax.set_ylabel('work ratio HERM / comparator')
    return drawn, gaps, nonmono, sel


def level_words(sel, norm):
    """the HERM run used at each M at this level, with its own error eps* (for the caption)"""
    return '; '.join((f'M = {c["M"]}: HERM ' + herm_cell(r, norm) + f', eps* = {err(r, norm):.3g}'
                      if r is not None else f'M = {c["M"]}: no HERM run within half a decade of the level') for c, r in sel)


def level_values(sel, norm, methods):
    out = []
    for c, r in sel:
        if r is None: continue
        cells = [pair_cell(m, exact_pair(c, r, m, norm)) for m in methods if m != HERM]
        out.append(f'M = {c["M"]}: ' + '; '.join(x for x in cells if not x.endswith('(not run)')))
    return ' | '.join(out)


def level_class_words(sel, norm, methods):
    """the marker-class lists of one level figure (start-extrapolated points, stability-limited pairs)"""
    ex, st = [], []
    for c, r in sel:
        if r is None: continue
        for m in methods:
            if m == HERM: continue
            p = exact_pair(c, r, m, norm)
            if p['kind'] != 'exact': continue
            if 'start_extrapolated' in point_classes(p): ex.append(f'{m} at M = {c["M"]} (HERM N = {int(r["Nt"])}, {m} N* = {p["N"]})')
            if p['stab_limited']: st.append(f'{m} at M = {c["M"]} (N* = {p["N"]}, err(N*) = {p["err_N"]:.2g}, eps* = {err(r, norm):.2g})')
    return ('Points at a short run (start >= 25 % of the steps): ' + ('; '.join(ex) or 'none') + '. Stability-limited pairs: ' + ('; '.join(st) or 'none') + '.')


LEVEL_CAPTION = ('Error level: one figure per decade level eps_L = 10^k. At each M the HERM run used is the completed, '
                 'non-fallback-dominated run whose own error lies within half a decade of eps_L (eps_L/sqrt(10) <= error < '
                 'eps_L*sqrt(10)) and is closest to it; eps* = that run\'s own error, so eps* can differ slightly between the M values '
                 '(listed below). Each comparator curve joins its exact-pair ratios at those runs, in order of M; a comparator with no '
                 'pair at some M is marked with an x along the top edge of the panel and its curve is broken there. A left-half-filled marker '
                 '= the exact search flagged a non-monotone error curve near N*. Logarithmic ratio axis; dotted line = 1 (below: HERM cheaper).')


def k_exact_ratio_vs_M(o, cs, norm, baselines, levels=None):
    """v3: one PNG per matched-error level (file name ..._eps1e-06), comparator curves against M, per equation (never pooled)"""
    c0 = cs[0]
    K = 'exact_ratio_at_equal_error_vs_M'
    if len(cs) < 2: o.skipped(cs, K, f'only one resolution (M = {c0["M"]}) was run: a curve against M needs two'); return
    if not any(herm_runs(c, norm) for c in cs): o.skipped(cs, K, 'no HERM run reached T'); return
    lv = levels if levels else auto_levels(cs, norm); n0 = o.n[K]
    for eps in lv:
        sel = [level_run(c, norm, eps) for c in cs]
        if sum(r is not None for r in sel) < 2: continue
        fig, ax, _ = single_fig('Work ratio at ' + EPSLAB, dict(c0, M=[c['M'] for c in cs]), h=4.4, legend_rows=2,
                                extra_line=r'error level $\epsilon^* \approx %s$' % tex_pow(eps))
        drawn, gaps, nm, sel = draw_exact_ratio_vs_M(ax, cs, norm, [HERM] + baselines, eps)
        if not drawn: plt.close(fig); continue
        single_legend(fig, exact_handles(drawn), 4, fig.get_figheight())
        o.save(fig, 'exact_ratio_at_equal_error_vs_M', f'{slug(c0, False)}_Mall_eps{level_tag(eps)}',
               f'Work ratio HERM / comparator at the matched error eps* near {eps:.0e}, against the number of grid points M. '
               f'{case_words(dict(c0, M=[c["M"] for c in cs]))} eps* = {ERRDEF[norm]}. {LEVEL_CAPTION} {EXACT_CAPTION} {MARKER_CAPTION} '
               f'{level_class_words(sel, norm, baselines)} '
               f'HERM runs used: {level_words(sel, norm)}. {gap_words(gaps)} Values: {level_values(sel, norm, [HERM] + baselines)}. '
               f'Baselines: {"; ".join(METHOD_WORDS[m] for m in baselines)}. {COSTDEF}', [c['path'] for c in cs])
    if o.n[K] == n0:
        o.skipped(cs, K, 'no ' + ('requested' if levels else 'decade') + ' error level at which two resolutions both have a HERM run '
                  'within half a decade of it')


def k_exact_ratio_vs_q(o, cases, norm):
    """the exact version of the ratio-vs-q cloud (hermes_plots.kind_vs_q): every completed, non-rejected HERM run with a measured q,
    every comparator (2x2 pair grid); no fit, nothing interpolated"""
    fig, axes, h = composite_fig(2, 2, 'Work ratio at ' + EPSLAB + ' against the measured $q$', panel_h=2.6, legend_rows=2)
    drawn_all, nm_all, allq, ally, nq_none, counts = [], False, [], [], 0, collections.Counter()
    stab, hx = [], collections.defaultdict(set)
    for c in cases:
        nq_none += sum(1 for r in herm_runs(c, norm) if not r.get('rejected_regime') and not math.isfinite(f(r.get('q_map'))))
    for i, (ax, pair) in enumerate(zip(axes.ravel(), PAIRS)):
        for m in pair:
            for c in cases:
                for r in herm_runs(c, norm):
                    q = f(r.get('q_map'))
                    if r.get('rejected_regime') or not math.isfinite(q): continue
                    p = exact_pair(c, r, m, norm)
                    if p['kind'] != 'exact': counts[(m, p['kind'])] += 1; continue
                    plot_exact_point(ax, q, p['ratio'], m, p, 'ratio', ms=3.2, alpha=0.85)
                    allq.append(q); ally.append(p['ratio']); nm_all |= p['nonmono']; counts[(m, 'exact')] += 1
                    if p['stab_limited']:
                        stab.append(f'{m}, {re.sub(r"[$]", "", short_name(c, with_M=True))}, HERM N = {int(r["Nt"])} (N* = {p["N"]})')
                    if 'start_extrapolated' in point_classes(p):
                        counts[(m, 'extrap')] += 1
                        if extrapolated(r): hx[re.sub(r'[$]', '', short_name(c, with_M=True))].add(int(r['Nt']))
                    if m not in drawn_all: drawn_all.append(m)
        ax.axhline(1.0, color='0.35', lw=0.7, ls=':', zorder=1, label='_one')
        ax.axvline(Q_HIGH, color='0.5', lw=0.7, ls='--', zorder=1, label='_qhigh')
        ax.set_title(f'({LETTERS[i]}) ' + ' and '.join(pair), fontsize=7.4, loc='left', pad=4)
    if not ally: plt.close(fig); return
    for ax in axes.ravel():                         # Sanaa 10 Nov: log-log (q on a log axis too)
        ratio_axis(ax, ally); ax.set_xscale('log'); log_axis(ax, 'x', allq + [Q_HIGH]); grid(ax)
    share_labels(fig, axes, 'measured contraction rate $q$ of the HERM run', 'work ratio HERM / comparator')
    extra = [Line2D([0], [0], color='0.5', lw=0.9, ls='--', label='$q=0.4$')]
    composite_legend(fig, [(exact_handles([m for m in METHODS if m in drawn_all], None, nm_all, False, extra), 5)], h)
    cnt = '; '.join(f'{m}: {counts[(m, "exact")]} exact' + ''.join(f', {counts[(m, k)]} {EXACT_SHORT[k]}' for k in EXACT_SHORT
                                                                    if counts[(m, k)]) for m in COMPARATORS)
    o.save(fig, 'exact_ratio_at_equal_error_vs_q', 'all_cases_all_runs',
           f'Work ratio HERM / comparator at exact matched error against the measured contraction rate q of the HERM run (q_map of the '
           f'run), every equation, every M and every tested dt that reached T without being fallback-dominated; one panel per '
           f'comparator pair. Dotted line = ratio 1 (below: HERM cheaper); dashed line = q = 0.4, runs at and above it are high-q runs. '
           f'Logarithmic ratio axis. Error = {ERRDEF[norm]}. {EXACT_CAPTION} No fit is drawn. Left out: fallback-dominated runs '
           f'(flagged rejected) and {nq_none} runs with no recorded q. Points per comparator (and runs with no exact pair, not drawn): '
           f'{cnt}. {MARKER_CAPTION} Points at a short run per comparator: '
           + '; '.join(f'{m}: {counts[(m, "extrap")]}' for m in COMPARATORS) + '. HERM runs whose start covers >= 25 % of the steps '
           '(every pair at such a run is drawn hollow with a centre dot): ' + ('; '.join(f'{k}: N = {", ".join(str(n) for n in sorted(v))}'
                                                                     for k, v in sorted(hx.items())) or 'none') +
           '. Stability-limited pairs: ' + ('; '.join(stab) or 'none') + f'. {COSTDEF}',
           [c['path'] for c in cases])


def exact_composite(o, R, norm, baselines, note, levels=None):
    """v3: the exact replacement of the matched-error 1x2 composite, one PNG per error level: ratio curves against M for the two
    regimes"""
    lv = levels if levels else sorted(set(auto_levels(R[0], norm)) | set(auto_levels(R[1], norm)), reverse=True)
    for eps in lv:
        if not all(sum(level_run(c, norm, eps) is not None for c in R[i]) >= 2 for i in range(2)): continue   # both panels carry a curve
        fig, axes, h = composite_fig(1, 2, 'Work ratio at ' + EPSLAB, panel_h=2.75, legend_rows=1, top_pad=0.84)
        fig.text(0.5, 1 - 0.36 / h, r'error level $\epsilon^* \approx %s$' % tex_pow(eps), ha='center', va='top', fontsize=7.6)
        drawn_all, gaps_all, sels = [], [], []
        for i in range(2):
            d, g, nm, sel = draw_exact_ratio_vs_M(axes[0][i], R[i], norm, [HERM] + baselines, eps)
            drawn_all += [m for m in d if m not in drawn_all]; gaps_all += [(m, f'({LETTERS[i]}) ' + lab, k) for m, lab, k in g]
            sels.append(sel)
            panel_title(axes[0][i], LETTERS[i], short_name(R[i][0]), R[i][0])
        share_labels(fig, axes, 'grid points $M$', 'work ratio HERM / comparator')
        composite_legend(fig, [(exact_handles(drawn_all), 4)], h)
        o.save(fig, 'composites', f'exact_matched_error_ratio_vs_resolution_1x2_eps{level_tag(eps)}',
               f'Work ratio HERM / comparator at the matched error eps* near {eps:.0e} against resolution, HERM and selected '
               f'baselines. {note}eps* = {ERRDEF[norm]}. {LEVEL_CAPTION} {EXACT_CAPTION} {MARKER_CAPTION} ' +
               ' '.join(f'({LETTERS[i]}) {level_class_words(sels[i], norm, baselines)}' for i in range(2)) + ' HERM runs used: ' +
               ' '.join(f'({LETTERS[i]}) {level_words(sels[i], norm)}.' for i in range(2)) + f' {gap_words(gaps_all)} Values: ' +
               ' '.join(f'({LETTERS[i]}) {level_values(sels[i], norm, [HERM] + baselines)}.' for i in range(2)) + f' {COSTDEF}',
               [c['path'] for cs in R for c in cs])


# ------------------------------------------------------------------------------------------------ combined figures (10 Nov 2026)
def letter(i):
    """panel letters past z: aa, ab, ..."""
    a = 'abcdefghijklmnopqrstuvwxyz'
    return a[i] if i < 26 else a[i // 26 - 1] + a[i % 26]


PANEL_W, PANEL_H = 2.35, 1.95      # inches per panel of the combined figures: every panel the same size, never stretched


def grid_fig(n, title, sub=None, ncols=4, legend_rows=1, pw=PANEL_W, ph=PANEL_H):
    """n equal panels of pw x ph inches, ncols per row; the figure size follows from the panels (aspect preserved, no stretch)"""
    setup()
    ncols = max(1, min(ncols, n)); nrows = math.ceil(n / ncols)
    left, right, wsp, hsp = 0.62, 0.18, 0.66, 0.86
    top = 0.40 + (0.20 if sub else 0.0) + 0.42
    bottom = 0.45 + LEG_ROW * legend_rows + 0.12
    W = left + ncols * pw + (ncols - 1) * wsp + right
    H = top + nrows * ph + (nrows - 1) * hsp + bottom
    fig = plt.figure(figsize=(W, H))
    fig.text(0.5, 1 - 0.10 / H, title, ha='center', va='top', fontsize=9, fontweight='bold')
    if sub: fig.text(0.5, 1 - 0.36 / H, sub, ha='center', va='top', fontsize=7.8)
    axes = []
    for i in range(n):
        r, c = divmod(i, ncols)
        x0 = left + c * (pw + wsp); y0 = H - top - (r + 1) * ph - r * hsp
        axes.append(fig.add_axes([x0 / W, y0 / H, pw / W, ph / H]))
    return fig, axes, H


WIN_NORM = 'l2'                    # the wins rule is on the exact l2 pairs (Sanaa 10 Nov)
WIN_SHARE = 0.5
WINS_DIR = 'wins_only'
WINS_RULE = ('Wins only: the same figure restricted to the cases where HERM wins in this slice (this M, or this error level). A '
             'case enters if, for EVERY comparator drawn in the figure, HERM is cheaper (work ratio HERM / comparator < 1) in more '
             'than half (share > 0.5) of that comparator\'s exact equal-error pairs in the l2 norm, over the HERM runs of the slice '
             'that are not fallback-dominated (per M: every such HERM run of the case at that M; per level: the one HERM run per M '
             'used by the ratio figure). A comparator with NO exact pair in the slice because it never reaches the HERM error (its '
             'search stopped before meeting it: stability-limited / can\'t reach HERM error level) counts as a HERM win for that '
             'comparator and is marked with a cross in the method colour in that panel. A comparator with no exact '
             'pair for any other reason (not run, meets the error already at its smallest step count, no stored search) leaves '
             'the case out.')
NOPAIR = "stability-limited / can't reach HERM error level"
NOPAIR_WIN_KINDS = ('not_reached',)   # exact_pair kinds of a comparator that never reached the HERM error


def win_record(items, comparators, norm=WIN_NORM):
    """THE wins rule, part 1: items = [(case, HERM run)] of one slice; per comparator (pairs with ratio < 1, exact pairs, the
    sorted kinds of its non-exact runs), over the non-fallback-dominated HERM runs only, from exact_pair (the same pairs the ratio
    figures draw)"""
    rec = {}
    for m in comparators:
        w = n = 0; kinds = set()
        for c, r in items:
            if r is None or r.get('rejected_regime'): continue
            pr = exact_pair(c, r, m, norm)
            if pr['kind'] != 'exact': kinds.add(pr['kind']); continue
            n += 1; w += pr['ratio'] < 1
        rec[m] = (w, n, tuple(sorted(kinds)))
    return rec


def herm_wins(rec):
    """THE wins rule, part 2: (enters, comparators that keep it out, comparators won by 'no pair'). Per comparator: with exact
    pairs, HERM wins it iff w / n > 0.5; with NO exact pair, HERM wins it iff every HERM run of the slice found the comparator
    unable to reach its error (kind 'not_reached': stability-limited / can't reach HERM error level); otherwise it keeps the case out"""
    out, nop = [], []
    for m, (w, n, kinds) in rec.items():
        if n > 0:
            if not w / n > WIN_SHARE: out.append(m)
        elif kinds and all(k in NOPAIR_WIN_KINDS for k in kinds): nop.append(m)
        else: out.append(m)
    return not out, out, nop


def wins_cell(m, rec, nop):
    w, n, kinds = rec[m]
    if n: return f'{m} {w}/{n}'
    return f'{m} ({NOPAIR})' if m in nop else f'{m} (no exact pair: {", ".join(EXACT_SHORT.get(k, k) for k in kinds) or "no HERM run"})'


def wins_words(name, rec, out, nop, included):
    if included: return f'{name} (' + ', '.join(wins_cell(m, rec, nop) for m in rec) + ')'
    return f'{name}: ' + ', '.join((f'{m} (HERM cheaper in {rec[m][0]} of {rec[m][1]} pairs)' if rec[m][1] else wins_cell(m, rec, nop))
                                    for m in out)


def wins_caption(entered, left):
    """entered / left = [(name, rec, out, nop)]"""
    nopl = [f'{nm}: {", ".join(n)}' for nm, _, _, n in entered + left if n]
    return (f'{WINS_RULE} Cases included (HERM cheaper in w of n pairs, per comparator): ' +
            ('; '.join(wins_words(nm, r, o, n, True) for nm, r, o, n in entered) or 'none') +
            '. Cases excluded, with the comparator(s) that beat HERM (HERM cheaper in w of n pairs): ' +
            ('; '.join(wins_words(nm, r, o, n, False) for nm, r, o, n in left) or 'none') +
            f'. Comparators counted as a HERM win with no exact pair ({NOPAIR}; cross marker in the panel): ' +
            ('; '.join(nopl) or 'none') + '.')


def nopair_marks(ax, comps):
    """a cross in each 'no pair' comparator's colour, top-left inside the panel (wins-only figures); no text"""
    for k, m in enumerate(comps):
        ax.plot([0.05 + 0.065 * k], [0.93], transform=ax.transAxes, ls='none', marker='x', ms=6.0, mew=1.6,
                color=MSTYLE[m]['color'], zorder=9, clip_on=False, label='_nopair')


def k_combined_per_M(o, cases, norm, baselines, what, Ms=None, wins_only=False):
    """Sanaa 10 Nov (final combined set): B = error against dt (temporal convergence), C = work against error (work-precision),
    one subplot per case, ONE PNG PER M (each subplot holds one resolution, like the other combined figures); log-log; the same
    drawing as the per-case 'by method' figures (HERM run-status and short-run markers on the curves)."""
    K = 'combined_order_vs_dt' if what == 'order' else 'combined_work_vs_error'
    methods = [HERM] + baselines
    for M in sorted({c['M'] for c in cases}):
        if Ms and M not in Ms: continue
        cs = [c for c in cases if c['M'] == M and done(of(c, HERM), norm)]
        wcap = ''
        if wins_only:
            ent, left, nopby = [], [], {}
            for c in cs:
                rec = win_record([(c, r) for r in herm_runs(c, WIN_NORM)], baselines); ok, out, nop = herm_wins(rec)
                (ent if ok else left).append((c, rec, out, nop)); nopby[id(c)] = nop
            cs = [c for c, _, _, _ in ent]
            wcap = wins_caption([(long_name(c), r, x, n) for c, r, x, n in ent], [(long_name(c), r, x, n) for c, r, x, n in left]) + ' '
            if not cs and left: o.no_figure(K, WINS_DIR, f'all_cases_M{M}__wins_only', wcap)
        if not cs: continue
        title = 'Temporal convergence by method' if what == 'order' else 'Work–precision comparison'
        fig, axes, H = grid_fig(len(cs), title, f'$M={M}$', legend_rows=math.ceil(len(methods) / 5))
        drawn_all, caps = [], []
        for i, (ax, c) in enumerate(zip(axes, cs)):
            d, xs, ys = (draw_conv_methods if what == 'order' else draw_wp_methods)(ax, c, norm, methods)
            log_axis(ax, 'x', xs); log_axis(ax, 'y', ys); grid(ax)
            if wins_only: nopair_marks(ax, nopby.get(id(c), []))
            sn = short_name(c)
            panel_title(ax, letter(i), sn + ('' if '$T=' in sn else f', $T={c["T"]:g}$'), c)
            drawn_all += [m for m in d if m not in drawn_all]
            if what == 'order':
                ps = '; '.join((f'{m} {fit_order(of(c, m), norm)[0]:.2f}' if math.isfinite(fit_order(of(c, m), norm)[0]) else
                                f'{m} not fitted') for m in d)
                caps.append(f'({letter(i)}) {case_words(c)} Fitted orders: {ps}.{missing_words(c, norm, methods)}')
            else:
                caps.append(f'({letter(i)}) {case_words(c)}{missing_words(c, norm, methods)}{start_words(c, methods, norm)}')
        if what == 'order': share_labels(fig, axes, r'time step $\Delta t$', ERRLAB)
        else: share_labels(fig, axes, ERRLAB, WORKLAB)
        composite_legend(fig, [(method_handles([m for m in METHODS if m in drawn_all]), 5)], H)
        head = (f'Temporal convergence by method, every case at M = {M}, one panel per case (each panel its own axes). y = '
                f'{ERRDEF[norm]}. {REFDEF} Each line joins one method\'s completed runs in order of dt. Fitted orders: same window '
                f'rule as the per-case convergence figure (no fallback, start below 25 % of the steps, error between 10x the reference '
                f'floor and 1e-3).' if what == 'order' else
                f'Work-precision comparison, every case at M = {M}, one panel per case (each panel its own axes). x = {ERRDEF[norm]} '
                f'(error decreases to the right); y = work, one cost convention for every method. {REFDEF} Each line joins one '
                f'method\'s completed runs in order of dt. Hollow markers with a centre dot = short runs (start >= 25 % of the '
                f'steps), on their curves.')
        o.save(fig, K, f'all_cases_M{M}' + ('__wins_only' if wins_only else ''),
               wcap + head + ' HERM markers: filled = completed with no fallback, half-filled = some steps redone by the fallback, hollow = '
               f'fallback-dominated (flagged rejected). {FALLBACKDEF} ' + ' '.join(caps) +
               f' Baselines: {"; ".join(METHOD_WORDS[m] for m in baselines)}.' + ('' if what == 'order' else f' {COSTDEF}'),
               [c['path'] for c in cs], group=WINS_DIR if wins_only else None)


def k_combined_vs_M(o, cases, norm, baselines, levels=None, wins_only=False):
    """combined (b): the work ratio at exact matched error against M, one panel per equation with at least two resolutions at the
    level, one PNG per decade level (..._eps1e-06). (The all-levels PNG was dropped, Sanaa 10 Nov: not as readable.)"""
    K = 'combined_ratio_at_equal_error_vs_M'
    methods = [HERM] + baselines
    by = collections.defaultdict(list)
    for c in cases: by[c['case_stem']].append(c)
    groups = [sorted(cs, key=lambda c: c['M']) for _, cs in sorted(by.items(), key=lambda kv: (kv[1][0]['test_group'], kv[0]))]
    groups = [cs for cs in groups if len(cs) >= 2 and any(herm_runs(c, norm) for c in cs)]
    if levels: lv = list(levels)
    else: lv = sorted({e for cs in groups for e in auto_levels(cs, norm)}, reverse=True)
    has = lambda cs, eps: sum(level_run(c, norm, eps) is not None for c in cs) >= 2
    for eps in lv:
        eqs = [cs for cs in groups if has(cs, eps)]
        wcap = ''
        if wins_only:
            ent, left, nopby = [], [], {}
            for cs in eqs:
                rec = win_record([(c, level_run(c, WIN_NORM, eps)) for c in cs], baselines); ok, out, nop = herm_wins(rec)
                (ent if ok else left).append((cs, rec, out, nop)); nopby[id(cs[0])] = nop
            eqs = [cs for cs, _, _, _ in ent]
            wcap = wins_caption([(long_name(cs[0]), r, x, n) for cs, r, x, n in ent],
                                [(long_name(cs[0]), r, x, n) for cs, r, x, n in left]) + ' '
            if not eqs and left: o.no_figure(K, WINS_DIR, f'all_cases_eps{level_tag(eps)}__wins_only', wcap)
        if not eqs: continue
        fig, axes, H = grid_fig(len(eqs), 'Work ratio at ' + EPSLAB, r'error level $\epsilon^* \approx %s$' % tex_pow(eps),
                                legend_rows=1)
        drawn_all, caps = [], []
        for i, (ax, cs) in enumerate(zip(axes, eqs)):
            d, g, nm, sel = draw_exact_ratio_vs_M(ax, cs, norm, methods, eps)
            if wins_only: nopair_marks(ax, nopby.get(id(cs[0]), []))
            panel_title(ax, letter(i), short_name(cs[0]), cs[0])
            drawn_all += [m for m in d if m not in drawn_all]
            caps.append(f'({letter(i)}) {case_words(dict(cs[0], M=[c["M"] for c in cs]))} {level_class_words(sel, norm, baselines)} HERM runs '
                        f'used: {level_words(sel, norm)}. {gap_words(g)} Values: {level_values(sel, norm, methods)}.')
        share_labels(fig, axes, 'grid points $M$', 'work ratio HERM / comparator')
        composite_legend(fig, [(exact_handles([m for m in METHODS if m in drawn_all]), 5)], H)
        o.save(fig, K, f'all_cases_eps{level_tag(eps)}' + ('__wins_only' if wins_only else ''),
               wcap + f'Work ratio HERM / comparator at the matched error eps* near {eps:.0e} against the number of grid points M, one panel '
               f'per equation that has a HERM run at this level at two or more resolutions (each panel its own axes). eps* = '
               f'{ERRDEF[norm]}. {LEVEL_CAPTION} {EXACT_CAPTION} {MARKER_CAPTION} ' + ' '.join(caps) +
               f' Baselines: {"; ".join(METHOD_WORDS[m] for m in baselines)}. {COSTDEF}', [c['path'] for cs in eqs for c in cs],
               group=WINS_DIR if wins_only else None)


# ------------------------------------------------------------------------------------------------ the run record (10 Nov)
def write_cost_rows(root, cases):
    """cost_rows.csv: every run of every loaded case, its plotted work (cost_feq, never scaled) and its start (record only)"""
    cols = ['case', 'case_stem', 'M', 'json_file', 'method', 'Nt', 'dt', 'T', 'status', 'stable', 'rejected_regime', 'run_kind',
            'err_T_rel_l2', 'err_T_rel_linf', 'cost_feq_plotted', 'start_steps', 't_start', 'start_share', 'short_run_start_ge_25pct',
            'C_start_feq', 'C_est_start_feq', 'cost_feq_with_start']
    p = os.path.join(root, 'cost_rows.csv')
    with open(lp(p), 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh); w.writerow(cols)
        for c in cases:
            for r in c['rows']:
                si = start_info(r)
                w.writerow([long_name(c), c['case_stem'], c['M'], os.path.basename(c['path']), r['method'], r['Nt'], dt_(r),
                            f(r.get('T')), r.get('status'), r.get('stable'), r.get('rejected_regime'), r.get('run_kind'),
                            f(r.get('err_T_rel_l2')), f(r.get('err_T_rel_linf')), cost(r), '' if si['span'] is None else si['span'],
                            si['t_start'], si['share'], si['extrapolated'], f(r.get('C_start_feq')), f(r.get('C_est_start_feq')),
                            f(r.get('cost_feq_with_start'))])
    return p


# ------------------------------------------------------------------------------------------------ driver
def run(json_paths, out, norm='l2', eps_levels=(1e-3, 1e-6, 1e-8), baselines=None, regimes=None, comp_M=(256, 2048),
        detail_M=1024, comp_eps=1e-8, only=None, flat=False, echo=print, exact=False, exact_only=False, exact_levels=None,
        by_case=False, combined_M=None, cross_case=True):
    global ERRLAB, EPSLAB, EXACT_LEVELS
    ERRLAB = ERRLAB_BY[norm]; EPSLAB = EPSLAB_BY[norm]
    EXACT_LEVELS = list(exact_levels) if exact_levels else None
    if os.path.exists(lp(out)): raise InputError(f'--out {out} exists already: never overwritten (choose a new folder)')
    baselines = list(baselines or BASELINES_DEFAULT); regimes = list(regimes or REGIMES_DEFAULT)
    bad = [b for b in baselines if b not in COMPARATORS]
    if bad: raise InputError(f'--baselines {bad}: not comparators {COMPARATORS}')
    exact = exact or exact_only
    cases = load(json_paths)
    mode = 'exact-only' if exact_only else ('exact' if exact else 'interpolated')
    echo(f'herm_plots_v2: {len(cases)} cases; norm {norm}; equal-error mode {mode}; '
         f'eps {list(eps_levels) if not exact else (EXACT_LEVELS or "every decade with a curve")}; '
         f'baselines {baselines}; only {only}')
    echo(f'layout {"by case" if by_case else ("flat" if flat else "tree")}; work = cost after the start, not scaled')
    o = Out(out, flat=flat, by_case=by_case)
    for c in cases:
        if not wanted(c, only): continue
        if not of(c, HERM): o.skipped([c], '*', 'the file holds no HERM run'); continue
        if not exact_only:
            k_order_base(o, c, norm); k_order_vs(o, c, norm, baselines); full_grid(o, c, norm, 'order')
            k_iter_fb(o, c, norm)
            k_wp_base(o, c, norm); k_wp_base(o, c, norm, ladder=True); k_wp_vs(o, c, norm, baselines); full_grid(o, c, norm, 'wp')
            k_breakdown(o, c, norm); k_largest_vs(o, c, norm)
        if exact: k_exact_vs_dt(o, c, norm, baselines)
    by = collections.defaultdict(list)
    for c in cases: by[c['case_stem']].append(c)
    for s, cs in sorted(by.items()):
        cs = sorted(cs, key=lambda c: c['M'])
        if not wanted_stem(s, only): continue
        if not exact_only: k_largest_base(o, cs, norm)
        if exact: k_exact_ratio_vs_M(o, cs, norm, baselines, EXACT_LEVELS)
        else:
            for eps in eps_levels: k_cost_vs_M(o, cs, norm, eps, baselines)
    # 10 Nov 2026, Sanaa's final combined set (every case; in the output folder itself with --by-case): A = ratio at equal error
    # vs M per level (exact modes), B = error vs dt per M, C = work vs error per M
    for w in (False, True):         # 10 Nov: every combined figure also as a wins-only version (wins_only/, __wins_only)
        if exact: k_combined_vs_M(o, cases, norm, baselines, EXACT_LEVELS, wins_only=w)
        k_combined_per_M(o, cases, norm, baselines, 'order', combined_M, wins_only=w)
        k_combined_per_M(o, cases, norm, baselines, 'wp', combined_M, wins_only=w)
    if cross_case:
        if exact: k_exact_ratio_vs_q(o, cases, norm)
        for m in composites(o, cases, norm, baselines, regimes, list(comp_M), detail_M, comp_eps, exact, exact_only):
            echo('  note: ' + m)
    rc = 0
    if o.files:
        o.finish()
        write_cost_rows(out, cases)
    if o.files: rc = max(rc, coverage(o, [c for c in cases if wanted(c, only)], norm, exact, exact_only, echo))
    for p, why in o.bad: echo(f'herm_plots_v2: ERROR: {p}: {why}'); rc = 3
    if not o.files: echo('herm_plots_v2: ERROR: nothing written'); rc = 3
    echo('OUTPUTS (PNG figures per kind):')
    for k in KINDS: echo(f'  {k:46s} {o.n[k]:4d}   ' + (os.path.abspath(o.folder(k)) if not by_case or k in MAIN_KINDS + ('composites',)
                                                       else os.path.join(os.path.abspath(out), '<equation>')))
    echo(f'  TOTAL: {sum(o.n.values())}; manifest {os.path.abspath(os.path.join(out, "manifest_herm_plots_v2.csv"))}')
    echo('ALL HERM PLOTS OK' if rc == 0 else f'FAILED (exit {rc})')
    return rc, o


# 9 Nov 2026: the coverage file. Every loaded (case, M) gets one row: its q class, which kinds drew it (from the manifest) and, for an
# expected kind it is absent from, the recorded reason. A case with a HERM run that reached T but no figure of a CORE kind and no
# recorded reason is a silent skip: exit 3.
PER_CASE_KINDS = ('order_of_accuracy_base_only', 'order_of_accuracy_vs_comparators', 'order_of_accuracy_vs_comparators_full',
                  'passes_per_step_base_only', 'fallbacks_base_only', 'largest_stable_step_base_only',
                  'largest_stable_step_vs_comparators', 'cost_vs_error_base_only', 'cost_vs_error_ladder_with_fallback_rungs',
                  'cost_vs_error_vs_comparators', 'cost_vs_error_vs_comparators_full', 'cost_breakdown')
EXACT_KINDS = ('exact_work_at_equal_error_vs_dt', 'exact_ratio_at_equal_error_vs_dt_full', 'exact_ratio_at_equal_error_vs_M',
               'exact_ratio_at_equal_error_vs_q')
CORE_KINDS = {'exact': ('exact_work_at_equal_error_vs_dt', 'exact_ratio_at_equal_error_vs_dt_full', 'exact_ratio_at_equal_error_vs_M'),
              'plain': ('order_of_accuracy_base_only', 'cost_vs_error_base_only')}


def q_class(case, norm):
    """(class, n low, n high, n not recorded) over the HERM runs that reached T: class 'low q' (every recorded q < 0.4), 'high q'
    (every recorded q >= 0.4), 'mixed', or 'no q recorded'"""
    lo = hi = nq = 0
    for r in herm_runs(case, norm):
        q = f(r.get('q_map'))
        if not math.isfinite(q): nq += 1
        elif q < Q_HIGH: lo += 1
        else: hi += 1
    cls = 'no q recorded' if not (lo or hi) else ('low q' if not hi else ('high q' if not lo else 'mixed'))
    return cls, lo, hi, nq


def coverage(o, cases, norm, exact, exact_only, echo=print):
    """write coverage_herm_plots_v2.csv; return 3 if a case was silently skipped by a core kind, else 0"""
    want = (() if exact_only else PER_CASE_KINDS) + (EXACT_KINDS if exact else ())
    core = (CORE_KINDS['exact'] if exact else ()) + (() if exact_only else CORE_KINDS['plain'])
    drew = collections.defaultdict(collections.Counter)
    for k, _p, srcs in o.files:
        for b in srcs.split(';'): drew[b][k] += 1
    rows, silent = [], []
    for c in cases:
        b = os.path.basename(c['path']); cls, lo, hi, nq = q_class(c, norm)
        got = drew.get(b, collections.Counter()); absent = []
        for k in want:
            if got[k]: continue
            why = o.skip.get((c['path'], k)) or o.skip.get((c['path'], '*'))
            if k == 'exact_ratio_at_equal_error_vs_q' and not why and not (lo or hi): why = 'no HERM run with a recorded q'
            if not why and k in core and herm_runs(c, norm): silent.append((b, k))
            absent.append(f'{k}: {why or "no plottable data of this kind"}')
        rows.append([c['case_stem'], re.sub(r'\$|\\', '', short_name(c)), c['M'], os.path.basename(os.path.dirname(c['path'])), b,
                     len(herm_runs(c, norm)), lo, hi, nq, cls, sum(got.values()), ';'.join(f'{k}={n}' for k, n in sorted(got.items())),
                     ' | '.join(absent)])
    with open(lp(os.path.join(o.root, 'coverage_herm_plots_v2.csv')), 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['case_stem', 'case', 'M', 'run_folder', 'json_file', 'herm_runs_reaching_T', 'low_q_runs', 'high_q_runs',
                    'no_q_runs', 'q_class', 'figures', 'figures_by_kind', 'kinds_not_drawn_and_why'])
        w.writerows(rows)
    by = collections.Counter(r[9] for r in rows)
    echo(f'coverage: {len(rows)} (case, M) files from {len(set(r[3] for r in rows))} run folder(s); q classes {dict(by)}; '
         f'{sum(1 for r in rows if r[10])} with figures; file {os.path.join(o.root, "coverage_herm_plots_v2.csv")}')
    for b, k in silent: echo(f'herm_plots_v2: ERROR: {b}: silently skipped by {k} (a HERM run reached T, no figure, no reason)')
    return 3 if silent else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--json', nargs='+', required=True, help='per-case JSON files, folders holding them, or the campaign '
                    'folder (every run folder of the g7 halves rules inside it is read and merged: job 1904765 plus the missing-resolution runs)')
    ap.add_argument('--out', required=True, help='a NEW output folder')
    ap.add_argument('--norm', choices=('l2', 'linf'), default='l2', help='error norm on every canvas (default l2)')
    ap.add_argument('--eps', default=None, help='target errors of the matched-error figures (interpolated mode default '
                    '1e-3,1e-6,1e-8; with --exact / --exact-only: the error levels of the ratio-vs-M figures, one PNG each, default every '
                    'decade at which the equation has a curve)')
    ap.add_argument('--baselines', default=','.join(BASELINES_DEFAULT), help='the representative baselines of the paper figures')
    ap.add_argument('--regimes', default=','.join(REGIMES_DEFAULT),
                    help='two case stems for the composites: diffusion-dominated, then front/transport')
    ap.add_argument('--composite-M', default='256,2048', help='the two resolutions (columns) of the 2x2 convergence / work-precision composites')
    ap.add_argument('--detail-M', type=int, default=1024, help='the resolution of the iteration / cost-diagnostic composites')
    ap.add_argument('--composite-eps', type=float, default=1e-8, help='target error of the matched-error composite')
    ap.add_argument('--flat', action='store_true', help='every PNG and one captions.txt directly in --out (no sub-folders)')
    ap.add_argument('--by-case', action='store_true', help='(10 Nov 2026) one sub-folder per equation holding all its PNGs, '
                    'cross_case/ for the regime composites and the ratio-vs-q figure, the combined figures in --out itself')
    ap.add_argument('--combined-M', default=None, help='resolutions of the combined error-vs-dt and work-vs-error figures (one PNG '
                    'per M; default every M)')
    ap.add_argument('--only', default=None, help='restrict the per-case figures to case stems containing this text, optionally :M '
                    '(several: comma-separated)')
    ap.add_argument('--exact', action='store_true',
                    help='equal-error figures from the stored EXACT integer pairs (N* meets, N*-1 misses), never interpolated; replaces '
                         'the fixed-eps work-vs-M figures by work/ratio at each HERM run\'s own error (vs dt, vs M, vs q)')
    ap.add_argument('--exact-only', action='store_true', help='as --exact, but render only the exact equal-error figures')
    a = ap.parse_args(argv)
    try:
        eps = [float(x) for x in (a.eps or '1e-3,1e-6,1e-8').split(',') if x.strip()]
        only = None
        if a.only:
            only = []
            for item in a.only.split(','):
                s, _, m = item.strip().partition(':'); only.append((s, int(m) if m else None))
        rc, _ = run(a.json, a.out, a.norm, eps, [x.strip() for x in a.baselines.split(',') if x.strip()],
                    [x.strip() for x in a.regimes.split(',') if x.strip()], [int(x) for x in a.composite_M.split(',')],
                    a.detail_M, a.composite_eps, only, a.flat, exact=a.exact, exact_only=a.exact_only,
                    exact_levels=eps if a.eps else None, by_case=a.by_case,
                    combined_M=[int(x) for x in a.combined_M.split(',')] if a.combined_M else None)
    except (InputError, ValueError, KeyError) as e:
        print(f'herm_plots_v2: ERROR: {e}', file=sys.stderr, flush=True); return 2
    return rc


if __name__ == '__main__':
    sys.exit(main())
