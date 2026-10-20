"""benchmark/figures.py — the four figure types of the test campaign, exactly as specs/PLOT_CONVENTIONS_TEST.md fixes them,
from the row files of a results group (results/testing/csv/rows/<group>/) and the coefficients (F-S). Every figure writes its
PNG, its PDF and its companion CSV (every plotted number with the row file it came from) in the R7 layout:
results/testing/{png,pdf,csv,md}/<group>/<stem>.<ext> (paths.results_dir).

  python -m HighOrderIntegration.benchmark.figures S  <group>                 # stability regions (coefficients only)
  python -m HighOrderIntegration.benchmark.figures M  <group> [cost|cost1d]   # cost at fixed error vs M
  python -m HighOrderIntegration.benchmark.figures E  <group> [cost|cost1d]   # cost vs error, one figure per (setting, M)
  (currency 'wall' only when cost.WALL_REPORTED is True: Sanaa R6, 19 Oct — no wall figure until the v5 banded solver)
  python -m HighOrderIntegration.benchmark.figures D  <group>                 # step size vs stiffness
  python -m HighOrderIntegration.benchmark.figures all <group>               # everything, both currencies

Rules enforced here (not optional): one fixed hue per scheme; SANAA thick blue; solid = set by accuracy, dashed = set by
stability, a ladder-cap point solid; no markers; legend = schemes present in the panel; math-only labels and titles
(the setting's equation); both currencies; log axes; isolated points as short ticks; EXPRB43 absent on F5 beyond
M = 512 because those rows do not exist there (v5)."""
import os, sys, json, csv, math, collections, numpy as np
import matplotlib, matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from ..io.records import read_rows
from ..io.naming import parse_label
from ..integrators.registry import FIGURE_SET
from .. import paths
from .cost import cost_at, CURRENCIES, WALL_REPORTED, dt_max as _limit
from . import stability_regions as SR

TARGETS = (1e-3, 1e-6, 1e-8)
HUE = {'SANAA5-ML': '#1f77b4', 'ARK3': '#ff7f0e', 'ARK3-NI': '#9467bd', 'ETDRK4': '#2ca02c', 'EXPRB43': '#e377c2', 'ROS3P': '#8c564b',
       'SDIRK3': '#17becf', 'BDF4': '#d62728', 'SSPRK3': '#bcbd22', 'rHEM3': '#1f77b4', 'SANAA-ML': '#7f7f7f', 'SBDF2': '#bc8f00', 'CNAB2': '#555555', 'BDF2': '#999999'}
LW = collections.defaultdict(lambda: 1.4); LW['SANAA5-ML'] = 2.6
STYLE = {'mathtext.fontset': 'cm', 'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 8, 'axes.linewidth': 0.8, 'savefig.dpi': 300}
C_RK3 = 2.51     # radius of SSPRK3's stability region on the negative real axis (the explicit limit reference line of F-D)

# ---------------- equations as titles ----------------
EQ = {'F1': r'u_t=(\kappa_0u^{n}u_x)_x+S\,g(x)\,(1-e^{-t/\tau})', 'F2': r'u_t=(\kappa_0u^{n}u_x)_x,\ u_0=1+A\,g(x)',
      'F3': r'u_t+(\frac{1}{2}u^2)_x=(\kappa_0u^{n}u_x)_x', 'F4': r'u_t+(\frac{1}{2}u^2)_x=(\kappa_0u^{n}u_x)_x+r(u-1)(u-a)(2-u)',
      'F5': r'T_t+u\,T_x=\frac{T}{p_0c_p}[(\kappa_0T^{n}T_x)_x+Q+\dot p_0]', 'F6': r'\theta_t+(a(x,t)\theta)_x=(\kappa_0\theta^{n}\theta_x)_x'}
SHOW = {'F1': (('S', 'S'), ('tau', r'\tau'), ('w', 'w')), 'F2': (('A', 'A'), ('w', 'w')), 'F3': (('case', None), ('m', 'm'), ('a', 'a'), ('s', 's')),
        'F4': (('r', 'r'), ('a', 'a'), ('eps', r'\varepsilon')), 'F5': (('S', 'S'), ('g', r'\gamma')), 'F6': (('A', 'A'), ('nu', r'\nu'), ('b', 'b'))}
def _num(v):
    v = float(v); return str(int(v)) if v == int(v) and abs(v) < 1e4 else f'{v:.3g}'
def equation_title(family, params, M=None):
    """the setting's equation with its parameters, math only; non-default stencil variants appended as \\mathrm{...}"""
    parts = [EQ.get(family, family)]; ps = []
    for key, sym in SHOW.get(family, ()):
        if key in params and sym is not None: ps.append(f'{sym}={_num(params[key])}')
    if 'kappa' in params: k0, n = params['kappa']; ps.append(rf'\kappa_0={_num(k0)}'); ps.append(f'n={_num(n)}')
    if M is not None: ps.append(f'M={int(M)}')
    var = [v for v in (params.get('diff'), params.get('conv'), params.get('kmode')) if v not in (None, 'diff2', 'upw5', 'arith')]
    if params.get('L', 'exact') != 'exact': var.append(f"L_{{\\mathrm{{{params['L']}}}}}")
    tail = ',\\ '.join(ps + [rf'\mathrm{{{v}}}' for v in var])
    return '$' + parts[0] + (',\\ ' + tail if tail else '') + '$'

# ---------------- helpers ----------------
def _legend(ax, present, **kw):
    names = [n for n in FIGURE_SET if n in present] + [n for n in present if n not in FIGURE_SET]
    ax.legend([Line2D([0], [0], color=HUE.get(n, '0.3'), lw=LW[n]) for n in names], names, frameon=False, **kw)
def _groups(rows):
    """{(physics label, M): rows}; a group holding runs at two final times T is refused (they would merge silently)"""
    g = collections.defaultdict(list)
    for r in rows: g[(parse_label(r['label'])['physics'], int(r['M']))].append(r)
    for k, rs in g.items():
        Ts = sorted({float(r['T']) for r in rs})
        if len(Ts) > 1: raise ValueError(f'figures: setting {k} has runs at several T {Ts}; use one results group per T')
    return g
def _fin(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
def _nan(v): return float(v) if _fin(v) else np.nan          # plotted value: missing / non-finite -> a gap
def _blank(v): return v if _fin(v) else ''                    # CSV value: missing / non-finite -> empty cell
def _params(r): return json.loads(r['params']) if isinstance(r.get('params'), str) else (r.get('params') or {})
def _stable(rs): return [r for r in rs if r['stable'] and not r.get('rejected_regime') and r['err'] > 0]
def _write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
def _fig(group, stem, ext): return paths.results_file('testing', f'{stem}.{ext}', group)     # R7: one folder per file type
def _save(fig, out):
    """out = (group, stem): PNG and PDF, each in its own type folder; returns the PNG path"""
    png = _fig(*out, 'png'); fig.savefig(png); fig.savefig(_fig(*out, 'pdf')); plt.close(fig); return png
def _ylabel(currency): return '$' + CURRENCIES[currency] + '$'
def _how(rs, target, currency, Nmin):
    """cost at target plus the line-style class: 'interp' | 'stability-limited' | 'cap' (coarsest rung = the ladder cap)"""
    v, how = cost_at(rs, target, key=currency)
    if how == 'stability-limited':
        st = _stable(rs); coarsest = min(st, key=lambda r: r['N'])
        if int(coarsest['N']) <= Nmin: how = 'cap'
    return v, how
def _plot_series(ax, xs, ys, how, name):
    """solid where set by accuracy or by the cap, dashed where set by stability; isolated points as short ticks"""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    for k in range(len(xs)):
        if np.isnan(ys[k]): continue
        ls = '--' if how[k] == 'stability-limited' else '-'
        nxt = k + 1 < len(xs) and not np.isnan(ys[k + 1]); prv = k > 0 and not np.isnan(ys[k - 1])
        if nxt: ax.plot(xs[k:k + 2], ys[k:k + 2], color=HUE.get(name, '0.3'), lw=LW[name], ls=ls, solid_capstyle='round')
        elif not prv: ax.plot([xs[k] / 1.12, xs[k] * 1.12], [ys[k], ys[k]], color=HUE.get(name, '0.3'), lw=LW[name], ls=ls)

# ============================================================ F-S ============================================================
def fig_S(group, zLs=(-1.0, -10.0, -100.0, -1000.0), n_re=401, n_im=802, schemes=None):
    plt.rcParams.update(STYLE)
    names = [n for n in (schemes or FIGURE_SET) if n in SR.REGION]           # ARK3-NI (alias of ARK3 here) is not a row
    fig, axes = plt.subplots(len(names), len(zLs), figsize=(2.6 * len(zLs), 2.3 * len(names)), constrained_layout=True)
    axes = np.atleast_2d(axes); table = []
    for j, zL in enumerate(zLs):
        re, im, zN = SR.window(zL, n_re, n_im); R, I = zN.real, zN.imag; a = abs(zL)
        rho_s = SR.rho('SANAA5-ML', zL, zN)
        for i, nm in enumerate(names):
            ax = axes[i, j]; r = rho_s if nm == 'SANAA5-ML' else SR.rho(nm, zL, zN)
            ax.contourf(R, I, (r <= 1.0 + 1e-9).astype(float), levels=[0.5, 1.5], colors=[HUE[nm]], alpha=0.35)
            ax.contour(R, I, r, levels=[1.0], colors=[HUE[nm]], linewidths=0.9)
            ax.axvline(-np.real(zL), color='k', ls='--', lw=0.7)                       # Re(z_L + z_N) = 0
            if nm != 'SANAA5-ML': ax.contour(R, I, rho_s, levels=[1.0], colors=[HUE['SANAA5-ML']], linestyles='--', linewidths=0.9)
            ax.set_xlim(re[0], re[-1]); ax.set_ylim(im[0], im[-1]); ax.tick_params(labelsize=7)
            if i == 0: ax.set_title(rf'$z_L={zL:g}$')
            if j == 0: ax.set_ylabel(r'$\mathrm{Im}\,z_N$'); ax.text(-0.45, 0.5, nm, transform=ax.transAxes, rotation=90, va='center', ha='center', fontsize=8.5, color=HUE[nm])
            if i == len(names) - 1: ax.set_xlabel(r'$\mathrm{Re}\,z_N$')
            neg, imag = SR.axis_extents(nm, zL); table.append((nm, zL, neg, imag))
    out = (group, 'F-S'); png = _save(fig, out)
    _write_csv(_fig(*out, 'csv'), ['scheme', 'z_L', 'max_stable_|z_N|_neg_real_axis', 'max_stable_|z_N|_imag_axis', 'window_Re', 'window_Im', 'grid'],
               [(nm, zL, neg, imag, f'[-2|zL|,2|zL|]', f'[-4|zL|,4|zL|]', f'{n_re}x{n_im}') for nm, zL, neg, imag in table])
    def _ext(v, zL): return f'>= {8 * abs(zL):g} (scan end)' if v == float('inf') else f'{v:.4g}'
    with open(_fig(group, 'F-S_table', 'md'), 'w', encoding='utf-8') as fh:
        fh.write('| scheme | $z_L$ | largest stable $|z_N|$, negative real axis | largest stable $|z_N|$, imaginary axis |\n|---|---|---|---|\n')
        for nm, zL, neg, imag in table: fh.write(f'| {nm} | {zL:g} | {_ext(neg, zL)} | {_ext(imag, zL)} |\n')
        fh.write('\nlargest stable $|z_N|$ = the largest $t$ such that every scanned point of $[0, t]$ on the axis is stable '
                 '($z_N = 0$ included; 0 = already unstable at $z_N = 0$; scan to $8|z_L|$).\n')
        fh.write('\nARK3-NI coincides with ARK3 on this test equation (the split is exact); EXPRB43 is exact on it (half-plane).\n')
    return png

# ============================================================ F-M ============================================================
def _no_wall(currency):
    if currency == 'wall' and not WALL_REPORTED: raise ValueError('wall is not plotted until the v5 banded solver (Sanaa R6, 19 Oct; cost.WALL_REPORTED)')

def fig_M(group, currency='cost', targets=TARGETS):
    _no_wall(currency)
    plt.rcParams.update(STYLE); rows = read_rows(paths.rows_dir(group)); G = _groups(rows); outs = []
    by_phys = collections.defaultdict(dict)
    for (phys, M), rs in G.items(): by_phys[phys][M] = rs
    for phys, byM in sorted(by_phys.items()):
        if len(byM) < 2: continue
        Ms = sorted(byM); r0 = next(iter(byM[Ms[0]])); fam = r0['family']; params = _params(r0)
        fig, axes = plt.subplots(1, len(targets), figsize=(3.5 * len(targets), 3.4), sharey=True, constrained_layout=True); present = set(); csv_rows = []
        for ax, tgt in zip(axes, targets):
            for nm in FIGURE_SET:
                xs, ys, how = [], [], []
                for M in Ms:
                    rs = [r for r in byM[M] if r['scheme'] == nm]
                    if not rs: continue
                    Nmin = min(int(r['N']) for r in byM[M]); v, h = _how(rs, tgt, currency, Nmin)
                    xs.append(M); ys.append(_nan(v)); how.append(h)
                    csv_rows.append((phys, M, nm, tgt, currency, _blank(v), h, f"{phys}__N{M}_*__{nm}.csv"))
                if xs and np.isfinite(ys).any(): present.add(nm); _plot_series(ax, xs, ys, how, nm)
            ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(Ms); ax.set_xticklabels([str(m) for m in Ms]); ax.minorticks_off()
            ax.set_xlabel(r'$M$'); ax.set_title(rf'$\|e\|=10^{{{int(round(math.log10(tgt)))}}}$')
        axes[0].set_ylabel(_ylabel(currency)); _legend(axes[-1], present, loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.suptitle(equation_title(fam, params), fontsize=10)
        out = (group, f'F-M_{phys}_{currency}'); png = _save(fig, out)
        _write_csv(_fig(*out, 'csv'), ['physics', 'M', 'scheme', 'target', 'currency', 'C', 'how', 'source_rows'], csv_rows); outs.append(png)
    return outs

# ============================================================ F-E ============================================================
def fig_E(group, currency='cost', schemes=None):
    _no_wall(currency)
    plt.rcParams.update(STYLE); rows = read_rows(paths.rows_dir(group)); G = _groups(rows); outs = []
    for (phys, M), rs in sorted(G.items()):
        r0 = rs[0]; fam = r0['family']; params = _params(r0)
        fig, ax = plt.subplots(figsize=(6.2, 4.4), constrained_layout=True); present = set(); csv_rows = []
        for nm in (schemes or FIGURE_SET):
            st = sorted(_stable([r for r in rs if r['scheme'] == nm]), key=lambda r: r['dt'], reverse=True)
            if not st: continue
            present.add(nm)
            if len(st) == 1: ax.plot([st[0]['err'] / 1.12, st[0]['err'] * 1.12], [st[0][currency]] * 2, color=HUE.get(nm, '0.3'), lw=LW[nm])   # one rung: a short tick
            else: ax.plot([r['err'] for r in st], [r[currency] for r in st], color=HUE.get(nm, '0.3'), lw=LW[nm])
            csv_rows += [(phys, M, nm, r['N'], r['dt'], r['err'], r[currency], currency, f"{r['label']}__{nm}.csv") for r in st]
        if not present: plt.close(fig); continue
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$\|e\|$'); ax.set_ylabel(_ylabel(currency))
        ax.set_title(equation_title(fam, params, M)); _legend(ax, present, loc='upper right')
        out = (group, f'F-E_{phys}__N{M}_{currency}'); png = _save(fig, out)
        _write_csv(_fig(*out, 'csv'), ['physics', 'M', 'scheme', 'Nt', 'dt', 'err', 'C', 'currency', 'source_row'], csv_rows); outs.append(png)
    return outs

# ============================================================ F-D ============================================================
def _dt_at(rs, target):
    """the step a scheme needs for the target error: log-log interpolation of its own ladder (None if never reached)"""
    st = sorted(_stable(rs), key=lambda r: r['dt'], reverse=True)
    if not st or st[-1]['err'] > target: return None
    if st[0]['err'] <= target: return st[0]['dt']
    for a, b in zip(st[:-1], st[1:]):
        if a['err'] > target >= b['err']:
            la, lb, lt = math.log(a['err']), math.log(b['err']), math.log(target); w = (la - lt) / (la - lb)
            return math.exp((1 - w) * math.log(a['dt']) + w * math.log(b['dt']))
def _dt_max(group, rs, nm):
    """largest stable step: the bisection result stored by the ladder (protocols.save_limit -> results/testing/json/limits/<group>/,
    written by benchmark/group.py and run.py ladder); capped = the ladder's coarsest rung was already stable. A missing
    limits file is an error: the coarsest stable rung is not the stability limit, so there is no fallback to it."""
    return _limit(group, rs, nm, missing='raise')        # cost.dt_max: the one reader, shared with compare.py (M1)
CAP_FAMILIES = ('F3', 'F4', 'F6')      # R13: dashed cap line dt_C (q_loc = 1, benchmark/envelope.py) on the convective families
def fig_D(group, families=('F1', 'F2', 'F3', 'F4', 'F5', 'F6'), targets=TARGETS):
    plt.rcParams.update(STYLE); rows = read_rows(paths.rows_dir(group)); G = _groups(rows); outs = []
    for fam in families:
        keys = sorted(k for k, rs in G.items() if rs[0]['family'] == fam)
        if not keys: continue
        fig, axes = plt.subplots(1, 1 + len(targets), figsize=(3.3 * (1 + len(targets)), 3.5), sharex=True, sharey=True, constrained_layout=True)
        present = set(); csv_rows = []; sig_all = []; caps = {}
        by_phys = collections.defaultdict(list)
        for (phys, M) in keys: by_phys[phys].append(M)
        for nm in FIGURE_SET:
            for phys, Ms in by_phys.items():
                pts = []
                for M in sorted(Ms):
                    rs = G[(phys, M)]; mine = [r for r in rs if r['scheme'] == nm]
                    sig = next((float(r['sigma']) for r in rs if _fin(r.get('sigma')) and r['sigma'] > 0), None)
                    cap = next((float(r['dt_cap']) for r in rs if _fin(r.get('dt_cap')) and r['dt_cap'] > 0), None)
                    if fam in CAP_FAMILIES and sig is not None and cap is not None: caps[(phys, M)] = (float(sig), cap)
                    if not mine or sig is None: continue
                    dtm, capped = _dt_max(group, mine, nm); dts = [_dt_at(mine, t) for t in targets]
                    if dtm is None: continue
                    pts.append((float(sig), dtm, capped, dts)); sig_all.append(float(sig))
                    csv_rows.append((phys, M, float(sig), nm, dtm, capped, *[_blank(d) for d in dts], _blank(caps.get((phys, M), (None, None))[1]), f"{phys}__N{M}_*__{nm}.csv"))
                if not pts: continue
                present.add(nm); pts.sort(key=lambda p: p[0]); s = [p[0] for p in pts]
                _plot_series(axes[0], s, [p[1] for p in pts], ['interp'] * len(pts), nm)
                for k, ax in enumerate(axes[1:]): _plot_series(ax, s, [_nan(p[3][k]) for p in pts], ['interp'] * len(pts), nm)
        if not present: plt.close(fig); continue
        for phys in sorted({p for p, _ in caps}):                  # the cap dt_C(sigma) of each physics, dashed, on every panel
            cp = sorted(v for (p, _), v in caps.items() if p == phys)
            for ax in axes: ax.plot([c[0] for c in cp], [c[1] for c in cp], ls='--', color='k', lw=0.9)
        lo, hi = min(sig_all) / 2, max(sig_all) * 2; sg = np.logspace(math.log10(lo), math.log10(hi), 50); axes[0].plot(sg, C_RK3 / sg, color='0.6', lw=0.8)
        axes[0].set_title(r'$\Delta t_{\max}$'); axes[0].set_ylabel(r'$\Delta t$')
        for ax, tgt in zip(axes[1:], targets): ax.set_title(rf'$\Delta t\,(\|e\|=10^{{{int(round(math.log10(tgt)))}}})$')
        for ax in axes: ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$\sigma=\max_t 4\kappa_{\max}/\Delta x^2$'); ax.set_xlim(lo, hi); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        _legend(axes[0], present, loc='lower left', fontsize=7); fig.suptitle('$' + EQ[fam] + '$', fontsize=10)
        out = (group, f'F-D_{fam}'); png = _save(fig, out)
        _write_csv(_fig(*out, 'csv'), ['physics', 'M', 'sigma', 'scheme', 'dt_max', 'capped'] + [f'dt_at_{t:.0e}' for t in targets] + ['dt_cap', 'source_rows'], csv_rows); outs.append(png)
    return outs

def make_all(group):
    outs = [fig_S(group)]
    for cur in ('cost', 'cost1d') + (('wall',) if WALL_REPORTED else ()): outs += fig_M(group, cur) + fig_E(group, cur)
    return outs + fig_D(group)

if __name__ == '__main__':
    what, group = sys.argv[1], sys.argv[2]; cur = sys.argv[3] if len(sys.argv) > 3 else 'cost'
    out = {'S': lambda: fig_S(group), 'M': lambda: fig_M(group, cur), 'E': lambda: fig_E(group, cur), 'D': lambda: fig_D(group), 'all': lambda: make_all(group)}[what]()
    print(out)
