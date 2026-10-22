"""benchmark/perf_plots.py -- the performance plots of the v2 ML arm against every comparator (Sanaa, 21 Oct; results name
Step1_NNpredictor_noMLinStep2_Step3_NNestimator). New module: benchmark/figures.py is left unchanged.
Every scheme with rows is drawn, rHEM3, SANAA5-num and SANAA5-ML-v2 included.

  python3 -m HighOrderIntegration.benchmark.perf_plots <group> [--arms SANAA5-ML-v2,...]

INPUT  rows    testing/csv/rows/<group>/*.csv                       (comparator + arm rows, load_rows = io.records.read_rows
                                                                     with the text columns STRING_COLS kept verbatim)
       profile testing/csv/step_profile/<group>/<physics>__N<M>__<scheme>.csv   (benchmark/step_profile.py, one line per rung)
       limits  testing/json/limits/<group>/                          (read only through cost.dt_max, the one reader)
OUTPUT testing/{png,pdf,csv,md}/Step1_NNpredictor_noMLinStep2_Step3_NNestimator/<group>/<stem>.<ext>  (one folder per file type)

THE TABLE (one function, perf_table: the single source of every plotted cost; csv stem 'perf_rows')
  one line per comparator / arm row (= one rung, or one tolerance on T7), with four currencies:
  meas    the MEASURED cost of the run in f-units = Cmeas_step x n + C_start_meas
          Cmeas_step = the profile line's Cmeas of that rung (sum_k n_k tau_k / tau_f over the counted primitives of one
                       step, mean per-call times; step_profile.measured_cost), n = the row's nsteps (constant steps after
                       the start; Integrator.advance). T7: see below.
          C_start_meas = step_profile.measured_cost(the row's start counters nf_start .. nfeat_start, per-call times) with
                       tau_k / tau_f from the same profile line, and, for a primitive the profiled step never calls, the
                       row's own measured weight (w_J, w_L, r_heat, w_phi, w_NN, w_fft, w_feat, w_ft_meas: the same
                       ratio, measured in the timed run itself). Column start_src says which (profile | profile+row).
                       The start counters snapshot no nlin / nSJ (Counters.START_COUNTERS): start_note flags rows whose
                       steps use them.
          T7 (adaptive): meas = meas_rowcounts (below): the profiled step at the median accepted h does not represent the
                       start / restarts of the multistep members (advance_adaptive keeps no start counters).
          meas_rowcounts = step_profile.measured_cost of the row's OWN full-run counters (nf nft nJ nL nS nSJ nlin nphi nNN
                       nfeat nfft nrfft) at the same ratios: the identity check of meas (rule 3); |meas/meas_rowcounts - 1|
                       > 5 % is written into meas_note. Columns node / profile_node / same_node record where each was timed.
          A row without a profile line with status 'ok...' has meas = nan (no fallback).
  wall    the row's wall [s] (advance() wall of the reported run: the minimum of the timing repeats).
  cost    C_5 and cost1d C_1: the row's counted currencies (cost.reprice at run time).
PROVENANCE (L020) every table line carries row_commit (the row's git_hash, verbatim) and profiler_sha / profile_commit
  (the profile line's); every companion CSV has row_commit and profiler_sha columns (the '|'-joined set behind that line);
  every PNG / PDF carries them in its metadata (PNG Source / Description, PDF Subject / Keywords) together with the sha256
  of perf_plots.py and step_profile.py; captions.md lists the sets per group.
PLOTS (no annotations on the canvas: the title = the setting's equation, as figures.py; captions in md/.../captions.md)
  F-E_<physics>__N<M>_<cur>    error at T vs cost, one line per scheme over its stable rungs (tolerances on T7)
  F-M_<physics>_<cur>          cost at errors 1e-3, 1e-6, 1e-8 vs M (cost.cost_at per currency; solid = set by accuracy,
                               dashed = set by stability, as figures.py), physics with >= 2 M only
  order_<physics>__N<M>        error vs dt per scheme (constant-step groups); the observed order p = least-squares slope of
                               log err vs log dt over the stable rungs with 10 ref_floor <= err <= 1e-2 (>= 3 rungs, else nan),
                               in csv order_<group>.csv (+ local orders between successive rungs)
  F-D_<family>                 dt_max (bisected limits, cost.dt_max) and dt at the three targets vs sigma, per scheme
"""
import os, sys, csv, json, math, hashlib, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from .. import paths
from ..io.records import read_rows
from ..io.naming import parse_label
from . import cost as COST
from .step_profile import measured_cost, KEYS, COUNTER
from .figures import equation_title, STYLE, EQ, C_RK3, CAP_FAMILIES, _dt_at

RUN_NAME = 'Step1_NNpredictor_noMLinStep2_Step3_NNestimator'
TARGETS = (1e-3, 1e-6, 1e-8)
ARMS = ('SANAA5-ML-v2', 'rHEM3-samenode', 'SANAA5-mlEst-v2', 'SANAA5-mlPred')     # rHEM3-samenode = rHEM3 rerun beside the v2 arm
SCHEMES = ARMS + ('SANAA5-num', 'rHEM3', 'ARK3', 'ARK3-NI', 'ETDRK4', 'EXPRB43', 'ROS3P', 'SDIRK3', 'BDF4', 'SSPRK3')
HUE = {'SANAA5-ML-v2': '#1f77b4', 'SANAA5-mlEst-v2': '#08306b', 'SANAA5-mlPred': '#6baed6', 'SANAA5-num': '#000000', 'rHEM3': '#7f7f7f', 'rHEM3-samenode': '#e6550d',
       'ARK3': '#ff7f0e', 'ARK3-NI': '#9467bd', 'ETDRK4': '#2ca02c', 'EXPRB43': '#e377c2', 'ROS3P': '#8c564b', 'SDIRK3': '#17becf',
       'BDF4': '#d62728', 'SSPRK3': '#bcbd22'}
LW = collections.defaultdict(lambda: 1.4); LW['SANAA5-ML-v2'] = 2.6
CUR = ('meas', 'wall', 'cost', 'cost1d')
CUR_LABEL = {'meas': r'$C_{\mathrm{meas}}$', 'wall': r'$t_{\mathrm{wall}}\ [\mathrm{s}]$', 'cost': r'$C_5$', 'cost1d': r'$C_1$'}
START_KEYS = ('nf', 'nft', 'nJ', 'nL', 'nS', 'nphi', 'nNN', 'nfeat', 'nfft', 'nrfft')        # row *_start counters (Counters.START_COUNTERS minus nMAC)
ROW_WEIGHT = dict(f=None, ft='w_ft_meas', J='w_J', L='w_L', S='r_heat', phi='w_phi', NN='w_NN', fft='w_fft', feat='w_feat')   # tau_k / tau_f of the row's run
EXTRA_COUNT = dict(SJ=('nSJ',), lin=('nlin',), feat=('nfeat',), fft=('nfft', 'nrfft'))

def _f(v):
    try: x = float(v)
    except (TypeError, ValueError): return math.nan
    return x
def _fin(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
def out(group, stem, ext): return paths.results_file('testing', f'{stem}.{ext}', RUN_NAME, group)
def _write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows([['' if (isinstance(x, float) and not math.isfinite(x)) else x for x in r] for r in rows])
    os.replace(tmp, path)
def _file_sha(path):
    try:
        with open(path, 'rb') as fh: return hashlib.sha256(fh.read()).hexdigest()[:12]
    except OSError: return 'MISSING'
CODE_SHA = {'perf_plots': _file_sha(os.path.abspath(__file__)),
            'step_profile': _file_sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'step_profile.py'))}
def prov(rs):
    """(row_commit, profiler_sha): the '|'-joined sets over the table lines rs ('' members dropped)"""
    j = lambda k: '|'.join(sorted({str(r.get(k) or '') for r in rs} - {''}))
    return j('row_commit'), j('profiler_sha')
# VIEW (v3 fullT, Sanaa 22 Oct): fig_order / fig_D take an optional `view` dict so the v3 fullT plots are drawn by THESE
# functions (same figures, layout, stems) with the v3 arms added; every key is optional and view=None is the v2 output exactly:
#   out(stem, ext) -> path    where the png / pdf / csv go (default out(group, stem, ext), the v2 results tree)
#   run                       the provenance name in the figure metadata (default RUN_NAME)
#   hue {name: colour}, lw {name: width}   drawn before HUE / LW
#   label(physics, M, name)   the legend text of a series (default the name); M is None in F-D (one figure per family)
#   ylabel                    fig_order's error-axis label (default $\|e(T)\|$)
#   dt_max(group, rows, name) -> (dt_max, capped, note)   fig_D's largest stable step (default cost.dt_max, the bisection file)
def _vout(view, group):
    return (view or {}).get('out') or (lambda stem, ext: out(group, stem, ext))
def _save(fig, group, stem, rs=(), view=None):
    rc, ps = prov(rs); code = ' '.join(f'{k}.py sha256:{v}' for k, v in CODE_SHA.items()); o = _vout(view, group)
    desc = f'{(view or {}).get("run", RUN_NAME)}/{group}/{stem}; rows commit {rc or "?"}; step_profile lines profiler_sha {ps or "none"}; {code}'
    for ext in ('png', 'pdf'): os.makedirs(os.path.dirname(o(stem, ext)), exist_ok=True)
    fig.savefig(o(stem, 'png'), metadata={'Source': f'rows commit {rc or "?"}', 'Description': desc})
    fig.savefig(o(stem, 'pdf'), metadata={'Subject': desc, 'Keywords': f'{rc} {ps}'})
    plt.close(fig); return o(stem, 'png')

# ------------------------------------------------------------------ rows -------------------------------------------------
STRING_COLS = ('label', 'family', 'equation', 'scheme', 'spec', 'params', 'backend', 'reason', 'fail', 'git_hash', 'node', 'cpu_model',
               'slurm_job', 'slurm_task', 'net_map', 'net_manifest', 'ref_kind', 'ref_path', 'ref_solver', 'ref_hash', 'ref_scipy',
               'state_path', 'snapshot_path', 'wall_reps')
def load_rows(group, root=None):
    """io.records.read_rows (its numeric / bool conversion) with the text columns STRING_COLS restored verbatim from the file:
    read_rows casts any value holding '.' or 'e' to float when it can, which would turn a hex hash such as '1234e567' into
    a number"""
    d = paths.rows_dir(group, root=root); rows = read_rows(d)
    if not rows: return rows
    raw = {}
    for fn in sorted(os.listdir(d)):
        if not fn.endswith('.csv'): continue
        with open(os.path.join(d, fn), newline='') as fh:
            for r in csv.DictReader(fh): raw[(r.get('label'), r.get('scheme'))] = r
    for r in rows:
        src = raw.get((str(r.get('label')), str(r.get('scheme'))))
        if src:
            for k in STRING_COLS:
                if k in src: r[k] = src[k]
    return rows

# ------------------------------------------------------------------ profile lines ------------------------------------------
def load_profiles(group, root=None):
    """{(physics, M, scheme, ('Nt', Nt) | ('tol', tol)): profile line (strings)} of csv/step_profile/<group>/"""
    d = paths.results_dir('testing', 'csv', 'step_profile', group, root=root); P = {}
    for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not fn.endswith('.csv'): continue
        with open(os.path.join(d, fn), newline='') as fh:
            for l in csv.DictReader(fh):
                try: M = int(float(l['M']))
                except (KeyError, ValueError): continue
                if l.get('tol') not in (None, ''): key = ('tol', float(l['tol']))
                elif l.get('Nt') not in (None, ''): key = ('Nt', int(float(l['Nt'])))
                else: continue
                P[(l['physics'], M, l['scheme'], key)] = l
    return P

def profile_ratios(line):
    """{key: tau_k / tau_f} from one profile line (mean per-call times, the ones Cmeas uses); nan where the step made no call"""
    tf = _f(line.get('us_per_f')); r = {}
    for k in ('f', 'ft', 'J', 'L', 'S', 'phi', 'NN'): r[k] = _f(line.get(f'us_per_{k}')) / tf if tf > 0 else math.nan
    try: ex = json.loads(line.get('t_extra_ms') or '{}')
    except ValueError: ex = {}
    for k, cs in EXTRA_COUNT.items():
        n = sum(_f(line.get(c)) or 0.0 for c in cs); t = _f(ex.get(k))
        r[k] = (1e3 * t / n) / tf if (n > 0 and _fin(t) and tf > 0) else math.nan     # ms per step / calls per step -> us per call
    return r

def _key_count(counts, k):
    return (counts.get('nfft', 0) + counts.get('nrfft', 0)) if k == 'fft' else counts.get(COUNTER[k], 0)

def _int(v):
    x = _f(v); return int(x) if _fin(x) else 0

def ratios_for(row, line, counts):
    """({key: tau_k / tau_f}, src) for pricing `counts`: from the profile line, else (a primitive the profiled step never
    calls but `counts` does) the row's own measured weight of the same ratio; nan when neither exists"""
    pr = profile_ratios(line); ratio = {}; src = 'profile'
    for k in KEYS:
        v = pr.get(k, math.nan)
        if not _fin(v) and _key_count(counts, k):
            w = ROW_WEIGHT.get(k); v = 1.0 if k == 'f' else (_f(row.get(w)) if w else math.nan); src = 'profile+row'
        ratio[k] = v
    ratio['f'] = 1.0                                     # tau_f = 1: the ratios are already in f-units
    return ratio, src

def start_cost(row, line):
    """(C_start_meas, start_src, start_note): step_profile.measured_cost of the row's start counters with ratios_for"""
    sc = {k: _f(row.get(k + '_start')) for k in START_KEYS}
    if not all(_fin(v) for v in sc.values()): return math.nan, 'start counters missing', ''
    ratio, src = ratios_for(row, line, sc)
    c = measured_cost(sc, ratio)
    uses = [k for k in ('nlin', 'nSJ') if _f(line.get(k)) > 0]
    return c, src, ('start has no ' + '/'.join(uses) + ' counters (not snapshotted); the steps use them' if uses else '')

ROW_TOTAL_KEYS = ('nf', 'nft', 'nJ', 'nL', 'nS', 'nSJ', 'nlin', 'nphi', 'nNN', 'nfeat', 'nfft', 'nrfft')
def rowcount_cost(row, line):
    """the identity check (rule 3): step_profile.measured_cost of the row's OWN full-run counters (start, every step,
    rejections) with the same ratios -> f-units; nan when a counter is missing"""
    tc = {k: _f(row.get(k)) for k in ROW_TOTAL_KEYS}
    if not all(_fin(v) for v in tc.values()): return math.nan
    ratio, _ = ratios_for(row, line, tc)
    return measured_cost(tc, ratio)

MEAS_TOL = 0.05     # |meas / meas_rowcounts - 1| above this is flagged in meas_note
def measured_total(row, line):
    """(meas, Cmeas_step, n_steps_priced, C_start_meas, start_src, note, meas_rowcounts) of one row and its profile line.
    Constant step: meas = Cmeas_step x nsteps + C_start_meas (the profile's step, Sanaa's definition). Adaptive (T7): the
    profiled step (at the median accepted h) does not represent the start or the restarts of the multistep members, so
    meas = meas_rowcounts (the run's own counters, start and rejections included, at the profile's per-call ratios)."""
    if line is None: return math.nan, math.nan, 0, math.nan, '', 'no profile line', math.nan
    st = str(line.get('status', ''))
    if not st.startswith('ok'): return math.nan, math.nan, 0, math.nan, '', f'profile {st[:60]}', math.nan
    cs = _f(line.get('Cmeas')); tot = rowcount_cost(row, line)
    if not _fin(cs): return math.nan, cs, 0, math.nan, '', 'profile Cmeas nan', tot
    if _adaptive(row):
        n = _int(row.get('nsteps')) + _int(row.get('nrej'))
        return tot, cs, n, math.nan, '', 'adaptive: meas = the run counters x the profile ratios (start and rejections included)', tot
    n = _int(row.get('nsteps')); c0, src, note = start_cost(row, line); meas = cs * n + c0
    if _fin(meas) and _fin(tot) and tot > 0 and abs(meas / tot - 1) > MEAS_TOL:
        note = (note + '; ' if note else '') + f'step x n + start differs from the run counters by {100 * (meas / tot - 1):+.1f} %'
    return meas, cs, n, c0, src, note, tot

def _adaptive(r): return r.get('tol') not in (None, '') and not (_int(r.get('Nt')) > 0)

# ------------------------------------------------------------------ the table -----------------------------------------------
TABLE_COLS = ('physics', 'family', 'M', 'scheme', 'Nt', 'tol', 'dt', 'T', 'err', 'stable', 'rejected_regime', 'reason', 'meas', 'meas_rowcounts',
              'meas_over_rowcounts', 'Cmeas_step', 'n_priced', 'C_start_meas', 'start_src', 'meas_note', 'wall', 'cost', 'cost1d', 'ref_floor', 'sigma',
              'profile_status', 'source_row', 'row_commit', 'profiler_sha', 'profile_commit', 'node', 'cpu_model', 'profile_node',
              'profile_cpu_model', 'same_node', 'this_run', 'net_map', 'net_manifest')
def perf_table(rows, profiles):
    """the rows with the four currencies (THE single source of every plotted cost); returns new dicts"""
    out_rows = []
    for r in rows:
        p = parse_label(r['label'])['physics']; M = int(r['M']); a = _adaptive(r)
        key = ('tol', float(r['tol'])) if a else ('Nt', int(r['Nt']))
        line = profiles.get((p, M, r['scheme'], key))
        meas, cs, n, c0, src, note, tot = measured_total(r, line)
        L = line or {}
        x = dict(r); x.update(physics=p, M=M, meas=meas, meas_rowcounts=tot, meas_over_rowcounts=(meas / tot if _fin(meas) and _fin(tot) and tot > 0 else math.nan),
                              Cmeas_step=cs, n_priced=n, C_start_meas=c0, start_src=src, meas_note=note,
                              wall=_f(r.get('wall')), cost=_f(r.get('cost')), cost1d=_f(r.get('cost1d')),
                              profile_status=L.get('status', 'no profile line'), adaptive=a,
                              source_row=f"{r['label']}__{r['scheme']}.csv", row_commit=str(r.get('git_hash') or ''),
                              profiler_sha=L.get('profiler_sha', ''), profile_commit=L.get('commit', ''),
                              profile_node=L.get('node', ''), profile_cpu_model=L.get('cpu_model', ''),
                              same_node=(str(r.get('node', '')) == L.get('node')) if line else '',
                              this_run=f'+{RUN_NAME}:' in str(r.get('git_hash') or ''))     # row written by nnpred_nnest_runs stage 1
        x['err'] = _f(r.get('err')); x['dt'] = float(r['tol']) if a else _f(r.get('dt'))    # adaptive: tol orders the runs (cost_at sorts by dt)
        out_rows.append(x)
    return out_rows

def _stable(rs): return [r for r in rs if r['stable'] and not r.get('rejected_regime') and _fin(r['err']) and r['err'] > 0]
def _by_setting(T):
    g = collections.defaultdict(list)
    for r in T: g[(r['physics'], r['M'])].append(r)
    return g
def _present(names): return [s for s in SCHEMES if s in names] + sorted(n for n in names if n not in SCHEMES)
def _hue(name, view=None): return ((view or {}).get('hue') or {}).get(name) or HUE.get(name, '0.3')
def _lw(name, view=None): return ((view or {}).get('lw') or {}).get(name) or LW[name]
def _legend(ax, names, view=None, key=(None, None), **kw):
    ns = _present(names); lab = (view or {}).get('label')
    ax.legend([Line2D([0], [0], color=_hue(n, view), lw=_lw(n, view)) for n in ns], [lab(key[0], key[1], n) if lab else n for n in ns], frameon=False, **kw)
def _params(r): return json.loads(r['params']) if isinstance(r.get('params'), str) else (r.get('params') or {})

# ------------------------------------------------------------------ F-E ----------------------------------------------------
def fig_E(group, T, currencies=CUR):
    plt.rcParams.update(STYLE); outs = []; caps = []
    for (phys, M), rs in sorted(_by_setting(T).items()):
        r0 = rs[0]
        for cur in currencies:
            fig, ax = plt.subplots(figsize=(6.2, 4.4), constrained_layout=True); names = set(); tab = []; used = []
            for nm in _present({r['scheme'] for r in rs}):
                st = sorted([r for r in _stable([r for r in rs if r['scheme'] == nm]) if _fin(r[cur]) and r[cur] > 0], key=lambda r: r['dt'], reverse=True)
                if not st: continue
                names.add(nm)
                if len(st) == 1: ax.plot([st[0]['err'] / 1.12, st[0]['err'] * 1.12], [st[0][cur]] * 2, color=HUE.get(nm, '0.3'), lw=LW[nm])
                else: ax.plot([r['err'] for r in st], [r[cur] for r in st], color=HUE.get(nm, '0.3'), lw=LW[nm])
                tab += [(phys, M, nm, r.get('Nt', ''), r.get('tol', ''), r['dt'], r['err'], r[cur], cur, r['source_row'], r['row_commit'], r['profiler_sha']) for r in st]
                used += st
            if not names: plt.close(fig); continue
            ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$\|e(T)\|$'); ax.set_ylabel(CUR_LABEL[cur])
            ax.set_title(equation_title(r0['family'], _params(r0), M)); _legend(ax, names, loc='upper right')
            stem = f'F-E_{phys}__N{M}_{cur}'; outs.append(_save(fig, group, stem, used))
            _write_csv(out(group, stem, 'csv'), ['physics', 'M', 'scheme', 'Nt', 'tol', 'dt_or_tol', 'err', 'C', 'currency', 'source_row', 'row_commit', 'profiler_sha'], tab)
            caps.append((stem, f'error at T vs {cur} cost, {phys}, M={M}; one line per scheme over its stable rungs'))
    return outs, caps

# ------------------------------------------------------------------ F-M ----------------------------------------------------
def how_at(rs, target, cur):
    """cost.cost_at plus the line class of figures.py: 'cap' when stability-limited at the ladder's coarsest rung"""
    v, how = COST.cost_at(rs, target, key=cur)
    if how == 'stability-limited' and not rs[0].get('adaptive'):
        st = _stable(rs); Nmin = min(int(r['Nt']) for r in rs)
        if st and int(min(st, key=lambda r: int(r['Nt']))['Nt']) <= Nmin: how = 'cap'
    return v, how

def _plot_series(ax, xs, ys, how, name, view=None):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    for k in range(len(xs)):
        if np.isnan(ys[k]): continue
        ls = '--' if how[k] == 'stability-limited' else '-'
        nxt = k + 1 < len(xs) and not np.isnan(ys[k + 1]); prv = k > 0 and not np.isnan(ys[k - 1])
        if nxt: ax.plot(xs[k:k + 2], ys[k:k + 2], color=_hue(name, view), lw=_lw(name, view), ls=ls, solid_capstyle='round')
        elif not prv: ax.plot([xs[k] / 1.12, xs[k] * 1.12], [ys[k], ys[k]], color=_hue(name, view), lw=_lw(name, view), ls=ls)

def fig_M(group, T, currencies=CUR, targets=TARGETS):
    plt.rcParams.update(STYLE); outs = []; caps = []
    by_phys = collections.defaultdict(dict)
    for (phys, M), rs in _by_setting(T).items(): by_phys[phys][M] = rs
    for phys, byM in sorted(by_phys.items()):
        if len(byM) < 2: continue
        Ms = sorted(byM); r0 = byM[Ms[0]][0]
        for cur in currencies:
            fig, axes = plt.subplots(1, len(targets), figsize=(3.5 * len(targets), 3.4), sharey=True, constrained_layout=True); names = set(); tab = []; used = []
            for ax, tgt in zip(axes, targets):
                for nm in _present({r['scheme'] for M in Ms for r in byM[M]}):
                    xs, ys, hw = [], [], []
                    for M in Ms:
                        rs = [r for r in byM[M] if r['scheme'] == nm]
                        if not rs: continue
                        v, h = how_at(rs, tgt, cur); xs.append(M); ys.append(v if _fin(v) else np.nan); hw.append(h); used += rs
                        tab.append((phys, M, nm, tgt, cur, v if _fin(v) else '', h, f'{phys}__N{M}_*__{nm}.csv', *prov(rs)))
                    if xs and np.isfinite(ys).any(): names.add(nm); _plot_series(ax, xs, ys, hw, nm)
                ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(Ms); ax.set_xticklabels([str(m) for m in Ms]); ax.minorticks_off()
                ax.set_xlabel(r'$M$'); ax.set_title(rf'$\|e\|=10^{{{int(round(math.log10(tgt)))}}}$')
            if not names: plt.close(fig); continue
            axes[0].set_ylabel(CUR_LABEL[cur]); _legend(axes[-1], names, loc='upper left', bbox_to_anchor=(1.02, 1.0))
            fig.suptitle(equation_title(r0['family'], _params(r0)), fontsize=10)
            stem = f'F-M_{phys}_{cur}'; outs.append(_save(fig, group, stem, used))
            _write_csv(out(group, stem, 'csv'), ['physics', 'M', 'scheme', 'target', 'currency', 'C', 'how', 'source_rows', 'row_commit', 'profiler_sha'], tab)
            caps.append((stem, f'{cur} cost to reach |e| = 1e-3, 1e-6, 1e-8 vs M, {phys}; solid = set by accuracy (or the ladder cap), dashed = set by stability'))
    return outs, caps

# ------------------------------------------------------------------ order --------------------------------------------------
ORDER_ERR_MAX = 1e-2; ORDER_FLOOR_FAC = 10.0; ORDER_MIN_PTS = 3
def observed_order(rs):
    """(p, n_fit, dt_lo, dt_hi, local orders) over the stable rungs with ORDER_FLOOR_FAC * ref_floor <= err <= ORDER_ERR_MAX"""
    st = sorted(_stable(rs), key=lambda r: r['dt'], reverse=True)
    loc = [math.log(a['err'] / b['err']) / math.log(a['dt'] / b['dt']) for a, b in zip(st[:-1], st[1:]) if a['dt'] != b['dt']]
    fl = max([_f(r.get('ref_floor')) for r in st if _fin(_f(r.get('ref_floor')))] or [0.0])
    w = [r for r in st if ORDER_FLOOR_FAC * fl <= r['err'] <= ORDER_ERR_MAX]
    if len(w) < ORDER_MIN_PTS: return math.nan, len(w), math.nan, math.nan, loc
    p = float(np.polyfit(np.log([r['dt'] for r in w]), np.log([r['err'] for r in w]), 1)[0])
    return p, len(w), min(r['dt'] for r in w), max(r['dt'] for r in w), loc

def fig_order(group, T, view=None):
    plt.rcParams.update(STYLE); outs = []; caps = []; summary = []; o = _vout(view, group)
    for (phys, M), rs in sorted(_by_setting(T).items()):
        rs = [r for r in rs if not r.get('adaptive')]
        if not rs: continue
        r0 = rs[0]; fig, ax = plt.subplots(figsize=(6.2, 4.4), constrained_layout=True); names = set(); tab = []; used = []
        for nm in _present({r['scheme'] for r in rs}):
            mine = [r for r in rs if r['scheme'] == nm]; st = sorted(_stable(mine), key=lambda r: r['dt'], reverse=True)
            if not st: continue
            names.add(nm); ax.plot([r['dt'] for r in st], [r['err'] for r in st], color=_hue(nm, view), lw=_lw(nm, view))
            p, nfit, lo, hi, loc = observed_order(mine)
            summary.append((phys, M, nm, p, nfit, lo, hi, len(st), json.dumps([round(x, 3) for x in loc]), prov(st)[0]))
            tab += [(phys, M, nm, r['Nt'], r['dt'], r['err'], r['source_row'], r['row_commit']) for r in st]; used += st
        if not names: plt.close(fig); continue
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$\Delta t$'); ax.set_ylabel((view or {}).get('ylabel') or r'$\|e(T)\|$')
        ax.set_title(equation_title(r0['family'], _params(r0), M)); _legend(ax, names, view, (phys, M), loc='lower right')
        stem = f'order_{phys}__N{M}'; outs.append(_save(fig, group, stem, used, view))
        _write_csv(o(stem, 'csv'), ['physics', 'M', 'scheme', 'Nt', 'dt', 'err', 'source_row', 'row_commit'], tab)
        caps.append((stem, f'error at T vs dt, {phys}, M={M}; observed orders in order_{group}.csv'))
    if summary:
        _write_csv(o(f'order_{group}', 'csv'), ['physics', 'M', 'scheme', 'p_fit', 'n_fit', 'dt_fit_min', 'dt_fit_max', 'n_stable', 'local_orders', 'row_commit'], summary)
    return outs, caps, summary

# ------------------------------------------------------------------ F-D ----------------------------------------------------
def fig_D(group, T, targets=TARGETS, view=None):
    plt.rcParams.update(STYLE); outs = []; caps = []; G = _by_setting([r for r in T if not r.get('adaptive')]); o = _vout(view, group)
    dmx = (view or {}).get('dt_max') or (lambda g, rows, nm: COST.dt_max(g, rows, nm, missing='none') + ('',))
    for fam in ('F1', 'F2', 'F3', 'F4', 'F5', 'F6'):
        keys = sorted(k for k, rs in G.items() if rs[0]['family'] == fam)
        if not keys: continue
        fig, axes = plt.subplots(1, 1 + len(targets), figsize=(3.3 * (1 + len(targets)), 3.5), sharex=True, sharey=True, constrained_layout=True)
        names = set(); tab = []; sig_all = []; capl = {}; used = []
        for nm in _present({r['scheme'] for k in keys for r in G[k]}):
            pts = []
            for (phys, M) in keys:
                rs = G[(phys, M)]; mine = [r for r in rs if r['scheme'] == nm]
                sig = next((_f(r.get('sigma')) for r in rs if _fin(_f(r.get('sigma'))) and _f(r.get('sigma')) > 0), None)
                cap = next((_f(r.get('dt_cap')) for r in rs if _fin(_f(r.get('dt_cap'))) and _f(r.get('dt_cap')) > 0), None)
                if fam in CAP_FAMILIES and sig is not None and cap is not None: capl[(phys, M)] = (sig, cap)
                if not mine or sig is None: continue
                note = ''
                try: dtm, capped, note = dmx(group, mine, nm)
                except ValueError as e: dtm, capped, note = None, False, f'stale limit: {str(e)[:80]}'
                dts = [_dt_at(mine, t) for t in targets]
                tab.append((phys, M, sig, nm, dtm if dtm else '', capped, *[d if d else '' for d in dts], capl.get((phys, M), (None, ''))[1], note or ('' if dtm else 'no limit'), f'{phys}__N{M}__{nm}.json', prov(mine)[0]))
                used += mine
                if dtm is None: continue
                pts.append((sig, dtm, dts)); sig_all.append(sig)
            if not pts: continue
            names.add(nm); pts.sort(key=lambda p: p[0]); s = [p[0] for p in pts]
            _plot_series(axes[0], s, [p[1] for p in pts], ['interp'] * len(pts), nm, view)
            for k, ax in enumerate(axes[1:]): _plot_series(ax, s, [p[2][k] if p[2][k] else np.nan for p in pts], ['interp'] * len(pts), nm, view)
        if not names: plt.close(fig); continue
        for phys in sorted({p for p, _ in capl}):
            cp = sorted(v for (p, _), v in capl.items() if p == phys)
            for ax in axes: ax.plot([c[0] for c in cp], [c[1] for c in cp], ls='--', color='k', lw=0.9)
        lo, hi = min(sig_all) / 2, max(sig_all) * 2; sg = np.logspace(math.log10(lo), math.log10(hi), 50); axes[0].plot(sg, C_RK3 / sg, color='0.6', lw=0.8)
        axes[0].set_title(r'$\Delta t_{\max}$'); axes[0].set_ylabel(r'$\Delta t$')
        for ax, tgt in zip(axes[1:], targets): ax.set_title(rf'$\Delta t\,(\|e\|=10^{{{int(round(math.log10(tgt)))}}})$')
        for ax in axes:
            ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$\sigma=\max_t 4\kappa_{\max}/\Delta x^2$'); ax.set_xlim(lo, hi)
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        _legend(axes[0], names, view, (None, None), loc='lower left', fontsize=7); fig.suptitle('$' + EQ[fam] + '$', fontsize=10)
        stem = f'F-D_{fam}'; outs.append(_save(fig, group, stem, used, view))
        _write_csv(o(stem, 'csv'), ['physics', 'M', 'sigma', 'scheme', 'dt_max', 'capped'] + [f'dt_at_{t:.0e}' for t in targets] + ['dt_cap', 'note', 'limit_file', 'row_commit'], tab)
        caps.append((stem, f'{fam}: bisected dt_max (left) and the dt reaching each target vs sigma; grey = C_RK3/sigma, black dashed = the convective cap dt_C'))
    return outs, caps

# ------------------------------------------------------------------ one group ----------------------------------------------
def make_group(group, root=None):
    rows = load_rows(group, root=root); profiles = load_profiles(group, root=root); T = perf_table(rows, profiles)
    _write_csv(out(group, 'perf_rows', 'csv'), TABLE_COLS, [[r.get(k, '') for k in TABLE_COLS] for r in T])
    outs, caps = [], [('perf_rows', 'every row with its four currencies (meas, wall, cost, cost1d); the source of every plotted cost')]
    for fn in (fig_E, fig_M):
        o, c = fn(group, T); outs += o; caps += c
    o, c, _ = fig_order(group, T); outs += o; caps += c
    o, c = fig_D(group, T); outs += o; caps += c
    nm = sum(1 for r in T if _fin(r['meas'])); nmiss = len(T) - nm
    with open(out(group, 'captions', 'md'), 'w', encoding='utf-8') as fh:
        fh.write(f'# {RUN_NAME} / {group}\n\n{len(T)} rows; measured cost on {nm}, missing on {nmiss} (no profile line, or a profile '
                 f'line that is not ok: column meas_note of perf_rows.csv).\n\n| file stem | caption |\n|---|---|\n')
        for s, c in caps: fh.write(f'| {s} | {c} |\n')
        rc, ps = prov(T)
        flag = sum(1 for r in T if 'differs from the run counters' in str(r.get('meas_note', '')))
        diff_node = sum(1 for r in T if r.get('same_node') is False)
        fh.write(f'\nChecks: {flag} rows where step x n + start differs from the run counters by more than {100 * MEAS_TOL:g} % '
                 f'(meas_note); {diff_node} rows timed on another node than their profile line (same_node). F-M cells with how = '
                 f"'invalid' (a stable rung without that currency, e.g. no profile line) are blank: column how of each F-M_*.csv.\n")
        fh.write(f'\nWall time is plotted (currency wall) on Sanaa\'s order of 21 Oct, whatever cost.WALL_REPORTED says '
                 f'(value when these plots were made: {COST.WALL_REPORTED}). The comparator rows were timed in their own campaign jobs.\n')
        arm_rows = [r for r in T if r['scheme'] in ARMS]
        other = sorted({(r['physics'], r['M'], r['scheme']) for r in arm_rows if not r['this_run']})
        if arm_rows and not other:
            fh.write('Every arm row (' + ', '.join(sorted({r['scheme'] for r in arm_rows})) + ') was written by stage 1 of this run '
                     '(git_hash carries +' + RUN_NAME + ':); same job, side by side (columns node, cpu_model, this_run).\n')
        elif other:
            fh.write(f'{len(other)} (setting, arm) pairs hold arm rows NOT written by this run (column this_run False; timed elsewhere): '
                     + '; '.join(f'{p}__N{m} {sc}' for p, m, sc in other[:40]) + (' ...' if len(other) > 40 else '') + '\n')
        ddir = paths.results_dir('testing', 'json', 'done', group)
        partial = sorted({(r['physics'], r['M'], r['scheme']) for r in arm_rows
                          if not os.path.exists(os.path.join(ddir, f"{r['physics']}__N{r['M']}__{r['scheme']}.json"))})
        if partial:
            fh.write(f'{len(partial)} (setting, arm) pairs have rows but no done marker (ladder not finished; plotted as far as it got): '
                     + '; '.join(f'{p}__N{m} {sc}' for p, m, sc in partial[:40]) + (' ...' if len(partial) > 40 else '') + '\n')
        fh.write('\nLayout: the step-profile CSVs stay in testing/csv/step_profile/ (shared with the comparators, written by '
                 'benchmark/step_profile.py); everything else of this run is under testing/<ext>/' + RUN_NAME + '/<group>/.\n')
        fh.write(f'\nProvenance: rows commit(s) {rc or "?"}; step-profile profiler_sha {ps or "none"}; '
                 + '; '.join(f'{k}.py sha256 {v}' for k, v in CODE_SHA.items()) + '. Per line: columns row_commit / profiler_sha of every CSV; '
                 'per figure: PNG Source/Description, PDF Subject/Keywords metadata.\n')
    print(f'{group}: {len(T)} rows ({nm} with a measured cost), {len(outs)} figures -> {os.path.dirname(out(group, "x", "png"))}', flush=True)
    return outs

# ================================================================== cost lane v1 (Sanaa 21 Oct): Cmeas + wall ONLY
# plot_cost_v1 is THE plot / table path of the new-cost (ledger) outputs: error vs Cmeas and error vs wall, observed order and
# stability per (family, setting, M, method). No C_5 / C_1 / costm / declared currency anywhere (default, not a flag); never
# pooled; no annotations on the canvas (axis labels + legend only; the setting is in the file stem and the tables).
# The older v2 path above (make_group: meas / wall / C_5 / C_1 panels) is left as it was: the running v2 job
# (nnpred_nnest_runs stage 3) and tests/test_nnpred_nnest_runs.py read it.
COST_V1_COLS = ('family', 'setting', 'M', 'Nt', 'dt', 'method', 'kind', 'label', 'err', 'stable', 'rejected_regime', 'Cmeas', 'Cmeas_def',
                'Cmeas_source', 'Cmeas_olddef', 'wall', 'wall_rule', 'T_model', 'coverage', 'price_table', 'price_table_sha256', 'ledger_json', 'node')
COST_V1_DECLARED = ('C_5', 'C_1', 'costm', 'cost', 'cost1d', 'cost3d', 'cost_meas_noNN')

def _cost_v1_rows(rows_csv):
    """rows from a CSV path, a directory of per-row CSVs (benchmark/group.py rows dir), or a list of either"""
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    srcs = rows_csv if isinstance(rows_csv, (list, tuple)) else [rows_csv]; out = []
    for src in srcs:
        if isinstance(src, dict): out.append(dict(src)); continue     # an in-memory row (ml/.../fullT_plots: the v3 arms + comparators)
        if os.path.isdir(src):
            for fn in sorted(os.listdir(src)):
                if fn.endswith('.csv'): out += E.read_rows(os.path.join(src, fn))
        else: out += E.read_rows(src)
    return [E.cost_def_normalize(r) for r in out]

def _setting_of(r):
    """the setting key of a row: its 'setting' (kwargs json) when present, else its run label without _Nt<k> / _tol<k>"""
    st = r.get('setting')
    if isinstance(st, str) and st: return st
    lab = str(r.get('label', '')); i = lab.rfind('_Nt'); j = lab.rfind('_t')
    return lab[:i] + lab[j:] if i >= 0 and j > i else lab

def plot_cost_v1(rows_csv, out_root, hue=None, title=None, xlabel=None, skip_empty=False, legend_per_panel=False, ylabels=None):
    """rows (CSV path / rows dir / row dict, or a list of these) -> <out_root>/csv/cost_v1_cells.csv (one line per (family,
    setting, M, Nt, method)), cost_v1_order.csv, cost_v1_stability.csv, and per (family, setting, M) the figure err vs Cmeas | err
    vs wall in <out_root>/png/ and <out_root>/pdf/ (stem cost_v1_<family>__<setting>__N<M>). Cmeas = the new (ledger_v1) definition
    only: old-definition rows have Cmeas empty (Cmeas_olddef kept in the table, never plotted). Returns dict(tables=..., files=[...],
    skipped=[...]).
    Optional (the v3 fullT plots, ml/.../fullT_plots.py; every default leaves the output exactly as before):
      hue               {method: colour} drawn before HUE (extra series in their own colours)
      title             callable (family, setting, M) -> mathtext title or None: the figure suptitle
      xlabel            the error-axis label (default the error vs the reference at T)
      ylabels           {'Cmeas' | 'wall': label} overriding the cost-axis labels
      skip_empty        a figure with no finite point in any panel is not written (logged, listed in 'skipped')
      legend_per_panel  the right panel gets its own legend when its set of drawn methods differs from the left panel's
                        (a method with no finite point in a panel is never in that panel's legend)"""
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    R = _cost_v1_rows(rows_csv); cells = []
    for r in R:
        if not (E._x(r, 'Nt', 0.0) > 0): continue                       # constant-step rungs (tolerance rows are not on an Nt axis)
        cells.append(dict(family=r.get('family'), setting=_setting_of(r), M=int(E._x(r, 'M', -1)), Nt=r.get('Nt'), dt=r.get('dt'),
                          method=r.get('arm') or r.get('scheme'), kind='arm' if r.get('arm') else 'scheme', label=r.get('label'),
                          err=E._x(r, 'err', np.inf), stable=bool(r.get('stable')), rejected_regime=bool(r.get('rejected_regime')),
                          Cmeas=E._x(r, 'Cmeas'), Cmeas_def=r.get('Cmeas_def'), Cmeas_source=r.get('Cmeas_source') if r.get('Cmeas_def') == 'ledger_v1' else 'old definition',
                          Cmeas_olddef=E._x(r, 'Cmeas_olddef'), wall=E._x(r, 'wall'), wall_rule=r.get('wall_rule', ''), T_model=E._x(r, 'T_model'), coverage=E._x(r, 'coverage'),
                          price_table=r.get('price_table', ''), price_table_sha256=r.get('price_table_sha256', ''), ledger_json=r.get('ledger_json', ''),
                          node=r.get('node', '')))
    cells.sort(key=lambda c: (str(c['family']), str(c['setting']), c['M'], str(c['method']), E._x(c, 'Nt', 0.0)))
    key3 = lambda c: (c['family'], c['setting'], c['M'])
    as_arm = [dict(c, arm=c['method'], setting=json.dumps([c['setting'], c['M']])) for c in cells]
    order = E.order_table(as_arm); stab = E.stability_limits(as_arm)
    for t in (order, stab):
        for r in t:
            r['method'] = r.pop('arm'); st, M = json.loads(r['setting']); r['setting'] = st; r['M'] = M
    tables = dict(cells=cells, order=order, stability=stab)
    for name, t in tables.items():
        bad = sorted({k for r in t for k in r if k in COST_V1_DECLARED})
        if bad: raise ValueError(f'plot_cost_v1: declared-currency column(s) {bad} in table {name}')
    os.makedirs(os.path.join(out_root, 'csv'), exist_ok=True); files = []
    for name, t in tables.items():
        pth = os.path.join(out_root, 'csv', f'cost_v1_{name}.csv'); E._write_table(pth, t); files.append(pth)
    groups = {}
    for c in cells: groups.setdefault(key3(c), []).append(c)
    labels = {'Cmeas': r'$C_{\mathrm{meas}}$', 'wall': r'$t_{\mathrm{wall}}\ [\mathrm{s}]$'}
    hue = dict(hue or {}); skipped = []; labels.update(ylabels or {})
    for (fam, st, M), g in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 6.8) if legend_per_panel else (7.4, 3.6), squeeze=False)
        methods = sorted({c['method'] for c in g}, key=str); cm = plt.cm.tab10 if len(methods) <= 10 else plt.cm.tab20
        for k, col in enumerate(('Cmeas', 'wall')):
            ax = axes[0, k]
            for i, m in enumerate(methods):
                h = sorted([c for c in g if c['method'] == m and c['stable'] and not c['rejected_regime'] and _fin(c['err']) and c['err'] > 0
                            and _fin(c[col]) and c[col] > 0], key=lambda c: E._x(c, 'Nt', 0.0))
                if h: ax.loglog([c['err'] for c in h], [c[col] for c in h], marker='o', ms=3.5, lw=1.0, color=hue.get(m) or HUE.get(m, cm(i)), label=str(m))
            ax.set_xlabel(xlabel or r'$\|u_{N}-u(T)\|_2/\|u(T)\|_2$'); ax.set_ylabel(labels[col]); ax.grid(True, which='both', lw=0.3, alpha=0.5); ax.invert_xaxis()
        if skip_empty and not any(ax.get_legend_handles_labels()[0] for ax in axes[0]):
            print(f'plot_cost_v1: {fam} {st} M={M}: no finite (err, cost) point of any method in either panel: figure not written', flush=True)
            skipped.append((fam, st, M)); plt.close(fig); continue
        lab0, lab1 = (set(ax.get_legend_handles_labels()[1]) for ax in axes[0])
        if not legend_per_panel:
            if any(ax.get_legend_handles_labels()[0] for ax in axes[0]): axes[0, 0].legend(fontsize=6.5, loc='best')
        else:                                  # long plain-words labels: each panel's own legend BELOW it (never over the data), wrapped
            import textwrap
            for ax, lab in ((axes[0, 0], lab0), (axes[0, 1], lab1 if lab1 != lab0 else set())):
                if lab:
                    hs, ls = ax.get_legend_handles_labels()
                    ax.legend(hs, [textwrap.fill(x, 44) for x in ls], fontsize=6, loc='upper left', bbox_to_anchor=(0.0, -0.2), frameon=False)
        t = title(fam, st, M) if title else None
        if t: fig.suptitle(t, fontsize=7.5)
        fig.tight_layout()
        if t or legend_per_panel:              # fixed margins: the same on every matplotlib (suptitle / outside legends)
            fig.subplots_adjust(top=(0.94 if legend_per_panel else 0.9) if t else 0.97, bottom=0.47 if legend_per_panel else fig.subplotpars.bottom)
        safe = ''.join(ch if (ch.isalnum() or ch in '._-') else '_' for ch in f'{fam}__{st}__N{M}')[:180]
        for ext in ('png', 'pdf'):
            d = os.path.join(out_root, ext); os.makedirs(d, exist_ok=True); fp = os.path.join(d, f'cost_v1_{safe}.{ext}')
            fig.savefig(fp, dpi=150); files.append(fp)
        plt.close(fig)
    return dict(tables=tables, files=files, skipped=skipped)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:]]
    if '--arms' in a: j = a.index('--arms'); del a[j:j + 2]          # accepted for symmetry with the driver; every scheme with rows is drawn
    if not a: raise SystemExit(__doc__)
    for g in a: make_group(g)
