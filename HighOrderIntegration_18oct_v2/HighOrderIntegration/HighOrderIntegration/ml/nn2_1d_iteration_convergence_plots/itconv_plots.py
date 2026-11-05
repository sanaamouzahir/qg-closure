"""itconv_plots.py -- the figures of itconv_job (PNG only; one captions.txt per kind folder). Style = the samples Sanaa approved
(28 Oct 2026). Plot rules: 'Step 2: ...' titles, LaTeX, no text on the canvas beyond titles / axis labels / legend / tick labels,
raw units, q >= 1 always visible (axes past 1, a dashed line at 1, its own marker), no rung or step dropped (a value with no
place on an axis goes on a labelled strip, and its count is in the caption).
Every figure is CHECKED before it is saved (class CheckFailed): a failed figure is not written, the job exits 1.
Kinds (folders under the run folder):
  convergence_order_one_step        C0  e_{k+1} vs e_k (log-log) and e_k vs k; plain Picard, plain Picard map iterated, net arm, Newton
  iteration_convergence_one_step    C1  e_k, |D_k|, rho_k, cumulative net calls against pass k; plain Picard vs net arm
  iteration_work_per_step           C2  passes per step vs the plain-Picard step's largest pass rate (70 cells pooled), fraction of
                                        steps converged on the first attempt (per cell), cumulative passes over the run (stall cell)
  cost_vs_error_ladder_with_fallback_rungs   S2  one per unit of the pinned g7 ladders (job 1904010)
  coarse_step_truncation            S3  (switch --s3) final errors of base, net arm and the exactly solved coarse steps (job 1904116)"""
import os, json, math, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
def _gm():
    """the shared group-meeting style (benchmark/gm_style.py, loaded by its path: this folder runs on a pinned package tree)"""
    import importlib.util, sys
    if 'gm_style' in sys.modules: return sys.modules['gm_style']
    for p in (os.path.join(HERE, 'gm_style.py'), os.path.join(HERE, '..', '..', 'benchmark', 'gm_style.py')):
        if os.path.isfile(p):
            sp = importlib.util.spec_from_file_location('gm_style', p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
            sys.modules['gm_style'] = m; return m
    raise ImportError('gm_style.py not found (benchmark/gm_style.py two folders up)')
GM = _gm()
CB, CN, CW = GM.color(GM.HERM), GM.color(GM.HERMES), GM.color(GM.NK)
MB, MN, MW = GM.style(GM.HERM)['marker'], GM.style(GM.HERMES)['marker'], GM.style(GM.NK)['marker']
LB, LN, LW = GM.HERM, GM.HERMES, GM.NK
LC = GM.HERM_FORCED
CAP_ITER = 60                                      # the iteration cap of one attempt (rules g7)
TITLES = {'C0': 'Convergence order of one implicit step', 'C1': 'Iteration convergence of one implicit step',
          'C2': 'Iteration work over the run', 'S2': 'Work' + chr(0x2013) + 'precision comparison including fallback runs',
          'S3': 'Final-time error of the coarse steps'}
DASH = chr(0x2013)
NAME = {'F3': 'Burgers', 'F5': 'low-Mach', 'F6': 'advection', 'F7': 'Fisher' + DASH + 'KPP', 'F8': 'Buckley' + DASH + 'Leverett', 'F9': 'Zeldovich',
        'F10': 'traffic flow', 'F11': 'cubic flux'}
EQ = {'F3': r'u_t+(\frac{1}{2}u^2)_x=(\kappa_0u^{n}u_x)_x',
      'F5': r'T_t+u\,T_x=\frac{T}{p_0c_p}[(\kappa_0T^{n}T_x)_x+Q+\dot p_0]',
      'F6': r'\theta_t+(a(x,t)\theta)_x=(\kappa_0\theta^{n}\theta_x)_x',
      'F7': r'u_t=(\kappa_0u^{n}u_x)_x+r\,u(1-u)',
      'F8': r'u_t+f(u)_x=(\kappa_0u^{n}u_x)_x,\ f(u)=\frac{u^2}{u^2+a(1-u)^2}',
      'F9': r'u_t=(\kappa_0u^{n}u_x)_x+r\,u^2(1-u)',
      'F10': r'u_t+(v(x)\,u(1-u))_x=(\kappa_0u^{n}u_x)_x',
      'F11': r'u_t+(\frac{1}{3}u^3)_x=(\kappa_0u^{n}u_x)_x'}
KINDS = {'C0': 'convergence_order_one_step', 'C1': 'iteration_convergence_one_step', 'C2': 'iteration_work_per_step',
         'S2': 'cost_vs_error_ladder_with_fallback_rungs', 'S3': 'coarse_step_truncation'}

class CheckFailed(Exception): pass

def need(cond, what):
    if not cond: raise CheckFailed(what)

def eqline(fam, M=None, Nt=None, extra=''):
    s = f'{NAME.get(fam, "equation")} ${EQ.get(fam, "")}$'
    if M is not None: s += f', $M={int(M)}$'
    if Nt is not None: s += f', $N_t={int(Nt)}$'
    return s + extra

def params_of(fam, kw=None, group=None):
    """the equation parameters (+ T) of a run, from its setting (the run configuration): splits.make_equation, the one definition"""
    if not kw and not group: return {}                 # never the family defaults: no setting, no parameters shown
    try:
        from HighOrderIntegration.ml.training import splits
        if not kw and group: kw = dict(splits.settings(group)[0][1])
        eq = splits.make_equation(fam, dict(kw or {})); return dict(eq.params, T=getattr(eq, 'T', None))
    except Exception:
        return {}

def head(kind, fam, params, M=None, items=()):
    """gm_style header: short title / case: equation / D_n, parameters, resolution and the step identifiers (items, LaTeX)"""
    return GM.header(TITLES[kind], fam, params, M, extra=list(items))

def _shared_legend(fig, axes, ncol=4, extra=()):
    """the handles of ONE legend for the composite (union of the panels' labelled artists, first occurrence)"""
    seen, hs = set(), []
    for a in axes:
        for h, l in zip(*a.get_legend_handles_labels()):
            if l and not l.startswith('_') and l not in seen: seen.add(l); hs.append(h)
    return (hs + list(extra), ncol)

def _finish(fig, path, ttl, leg):
    """gm_style.finalize: header above, one shared legend below the panels; old-name check; PNG"""
    GM.finalize(fig, ttl, leg[0], leg[1], fontsize=7.4)
    GM.check_canvas(fig, path); fig.savefig(path, dpi=150, **GM.SAVE_KW); plt.close(fig)

def _clip_divergent(ax, ks, vals, col, top, mk):
    """values above `top` (a divergent trace spanning many decades) are not drawn; the first one is marked by an up-triangle at
    the axis edge (out-of-range endpoint) so the convergent traces stay readable; returns the number clipped"""
    out = [(k, v) for k, v in zip(ks, vals) if np.isfinite(v) and v > top]
    if out: ax.plot([out[0][0]], [top], marker='^', ms=9, color=col, ls='none', clip_on=False, zorder=7, label='_out')
    return len(out)

def _fin(x):
    try: return math.isfinite(float(x))
    except Exception: return False

# ------------------------------------------------------------------------------------------------------------- C0
def draw_c0(rep, path):
    s = rep['series']; ush = rep['ustar_sha256']
    need(all(v['ustar_sha256'] == ush for v in s.values()), 'C0: every series measured against the same u*')
    for k in ('recorder_ok_both_arms', 'root_unique', 'same_start_u0_both_arms', 'same_step_history_both_arms', 'map_check_both_arms', 'newton_start_is_u0',
              'newton_reference_converged', 'rules_g7_both_arms', 'twin_recorded_equals_untraced', 'continued_picard_equals_production'):
        need(rep['checks'].get(k), f'C0 {rep["cell"]}: check {k} failed')
    need(all(v for k, v in rep['checks'].items() if k.startswith('cell_role_')), f'C0 {rep["cell"]}: the cell does not play its role')
    GM.apply_rc(); fig, ax = plt.subplots(1, 2, figsize=(11.5, 6.4)); allv = []; ndiv = 0; drawn = {}
    for key, col, lab, ls, mk in (('base', CB, LB, '-', MB), ('base_cont', CB, LC, '--', None), ('net', CN, LN, '-', MN), ('newton', CW, LW, '-', MW)):
        e = [x for x in s[key]['e']]
        need(all(_fin(x) and x >= 0 for x in e), f'C0 {rep["cell"]} {key}: a non-finite e_k')
        k = np.arange(len(e)); pos = [x if x > 0 else np.nan for x in e]
        ax[1].semilogy(k, pos, ls=ls, marker=mk, ms=4, color=col, label=lab)
        xs, ys = pos[:-1], pos[1:]
        ax[0].loglog(xs, ys, ls=ls, marker=mk, ms=4, color=col, label=lab)
        fl_ = rep['e_floor']; dv = [(a, b) for a, b in zip(xs, ys) if np.isfinite(a) and np.isfinite(b) and b >= a and a > fl_ and b > fl_]
        if dv: ax[0].plot(*zip(*dv), 'o', color=col, ms=9, mfc='none', label='_div'); ndiv += len(dv)
        allv += [v for v in pos if np.isfinite(v)]; drawn[key] = len(e)
    need(drawn['base'] == len(s['base']['e']) and drawn['net'] == len(s['net']['e']), 'C0: every pass drawn')
    ax[1].axvline(CAP_ITER, color='0.3', ls='-.', lw=0.9, label=f'iteration cap ({CAP_ITER})')
    lo, hi = min(allv) / 3, max(allv) * 3; g = math.sqrt(lo * hi)
    ax[0].plot([lo, hi], [lo, hi], 'k--', lw=0.8, label=r'$e_{k+1}=e_k$ ($q=1$)')
    ax[0].plot([lo, hi], [0.3 * lo, 0.3 * hi], ':', color='0.5', lw=1, label=r'slope 1 (linear), $q=0.3$')
    ax[0].plot([lo, hi], [lo * lo / g, hi * hi / g], '-.', color='0.5', lw=1, label='slope 2 (quadratic)')
    ax[0].plot([], [], 'o', color='0.3', mfc='none', ms=8, label=r'ring: $e_{k+1}\geq e_k$ above the root floor')
    fl_ = rep['e_floor']
    if lo < fl_ < hi:
        ax[0].axvline(fl_, color='0.6', ls=':', lw=1); ax[0].axhline(fl_, color='0.6', ls=':', lw=1, label='root accuracy floor')
    ax[1].axhline(fl_, color='0.6', ls=':', lw=1, label='root accuracy floor')
    ax[0].set_xlim(lo, hi); ax[0].set_ylim(lo, hi); ax[0].set_aspect('equal')
    if rep.get('net_accepted') and s['net']['e'] and s['net']['e'][-1] > 0:
        k_ = len(s['net']['e']) - 1; ax[1].plot([k_], [s['net']['e'][k_]], marker='*', ms=12, color=CN, ls='none', zorder=8, label='first tolerance crossing (HERMES accepted iterate)')
    ax[0].set_xlabel(GM.E_K); ax[0].set_ylabel(GM.E_K1)
    ax[1].set_xlabel(r'iteration $k$'); ax[1].set_ylabel(GM.E_K)
    leg = _shared_legend(fig, ax, ncol=3)
    _finish(fig, path, head('C0', rep['family'], params_of(rep['family'], rep.get('kw')), rep['M'],
                            [f"N_t={int(rep['Nt'])}", rf"\Delta t={rep['h']:.4g}", rf"\mathrm{{time\ step}}\ n={int(rep.get('step', 0))}"]), leg)
    f = rep['fits']
    def fs(n): x = f[n]; return f"p = {x['p']:.2f}, q = {x['q']:.3f} from {x['n']} pass pairs ({x['window']})" if _fin(x['p']) else f"p, q not estimable ({x['n']} pass pairs)"
    cap = [f"{os.path.basename(path)}",
           f"Convergence order of one implicit step (HERM vs HERMES vs Newton-Krylov): {rep['words']}. Cell: {NAME[rep['family']]}, M {rep['M']}, N_t {rep['Nt']}, the first step after the start "
           f"(t = {rep['t']:.6g}, h = {rep['h']:.6g}); rules {rep['rules']}.",
           'Left: e_{k+1} against e_k (log-log) with the diagonal e_{k+1} = e_k (q = 1, dashed), a slope-1 line (linear, q = 0.3) and a slope-2 '
           'line (quadratic); a ring marks every iteration with e_{k+1} >= e_k above the root accuracy floor (dotted; below it e_k is the error of u* itself). Right: e_k against iteration k (semilog); the dash-dot vertical line is the 60-iteration cap; the star is the accepted iterate of HERMES (its stop test met).',
           f"e_k = |u_k - u*|_2 in raw units. u* = one root of this step's map shared by all four series (full-Jacobian Newton-Krylov to 1e-12 "
           f"from {sum(1 for r in rep['roots'] if r['ok'])} of {len(rep['roots'])} starts, spread {rep['root_spread']:.2g} relative).",
           f"Series: HERM = production's iterates of the first attempt (outcome: {rep['base_reject'] or 'accepted'}); HERM forced to 60 iterations = "
           f"u_{{k+1}} = G(u_k) from u_0 to 60 passes, beyond production's last pass where production stopped earlier (stop: {rep['series']['base_cont'].get('stop', '')}; production ran {rep.get('production_base_passes', '?')} iterations); HERMES = production's iterates and its accepted "
           f"state; Newton-Krylov = the full-Jacobian Newton-Krylov reference from the same start u_0. " + GM.E_K_WORDS + '.',
           f"Fitted order p and rate q (rule in itconv_job: pairs above the root floor {rep['e_floor']:.2g}; asymptotic pairs e_k <= 1e-2 e_0 if at least 3, else the late passes, else every pass above the floor):",
           f"  HERM: {fs('base')}", f"  HERM forced to 60 iterations: {fs('base_cont')}", f"  HERMES: {fs('net')}", f"  Newton-Krylov: {fs('newton')}",
           f"Data: this job's recorded runs (work/records/{rep['cell']}) and replay (work/replay/{rep['cell']}.json).", '']
    return '\n'.join(cap)

# ------------------------------------------------------------------------------------------------------------- C1
def draw_c1(rep, path):
    s = rep['series']
    need(s['base']['ustar_sha256'] == s['net']['ustar_sha256'] == rep['ustar_sha256'], 'C1: same u* for both arms')
    need(rep['checks'].get('root_unique') and rep['checks'].get('same_start_u0_both_arms'), f'C1 {rep["cell"]}: root / start check failed')
    GM.apply_rc(); fig, ax = plt.subplots(2, 2, figsize=(10.5, 9.6)); ax = list(ax.ravel()); nd = 0
    efin = [x for key in ('net',) for x in s[key]['e'] if _fin(x) and x > 0]
    top = (max(efin) * 1e3) if efin else None; nclip = 0
    for key, col, lab, mk in (('base', CB, LB, MB), ('net', CN, LN, MN)):
        e = [x if x > 0 else np.nan for x in s[key]['e']]
        ee = [x if (top is None or not np.isfinite(x) or x <= top) else np.nan for x in e]
        ax[0].semilogy(range(len(e)), ee, '-', marker=mk, ms=4, color=col, label=lab)
        if top is not None: nclip += _clip_divergent(ax[0], range(len(e)), e, col, top, mk)
        D = s[key]['D']; ax[1].semilogy(range(len(D)), [x if x > 0 else np.nan for x in D], '-', marker=mk, ms=4, color=col, label=lab)
        r = s[key]['rho']; ax[2].plot(range(len(r)), r, '-', marker=mk, ms=4, color=col, label=lab)
        hi = [(k, v) for k, v in enumerate(r) if _fin(v) and v >= 1]
        if hi: ax[2].plot(*zip(*hi), 'o', color=col, ms=10, mfc='none', label='_hi'); nd += len(hi)
    need(nd == sum(1 for key in ('base', 'net') for v in s[key]['rho'] if _fin(v) and v >= 1), 'C1: every rho >= 1 marked')
    if _fin(rep['thr_net']) and rep['thr_net'] > 0:
        ax[1].axhline(rep['thr_net'], color=CN, ls=':', lw=1, label=r'HERMES stop tolerance $\theta\,e_{\mathrm{prev}}$')
        k_ = next((k for k, v in enumerate(s['net']['D']) if _fin(v) and 0 < v <= rep['thr_net']), None)
        if k_ is not None: ax[1].plot([k_], [s['net']['D'][k_]], marker='*', ms=12, color=CN, ls='none', zorder=8, label='first tolerance crossing')
    ax[2].axhline(1, color='k', ls='--', lw=0.8, label=r'$\rho=1$'); ax[2].plot([], [], 'o', color='0.3', ms=9, mfc='none', label=r'ring: $\rho_k\geq 1$')
    for a in ax: a.axvline(CAP_ITER, color='0.3', ls='-.', lw=0.9, label=f'iteration cap ({CAP_ITER})')
    if rep.get('e_floor') and _fin(rep['e_floor']): ax[0].axhline(rep['e_floor'], color='0.6', ls=':', lw=1, label='root accuracy floor')
    fin = [v for key in ('base', 'net') for v in s[key]['rho'] if _fin(v)]
    ax[2].set_ylim(0, max([1.3] + [1.05 * v for v in fin]))
    calls = s['net']['net_calls']; ax[3].step(range(len(calls)), calls, where='post', color=CN, label='_calls')
    ax[3].step(range(len(s['base']['e'])), [0] * len(s['base']['e']), where='post', color=CB, label='_calls0')
    ax[0].set_ylabel(GM.E_K); ax[1].set_ylabel(r'increment $\|D_k\|_2$ (HERM: $\|d_k\|_2$)')
    ax[2].set_ylabel(r'$\rho_k=\|D_k\|_2/\|D_{k-1}\|_2$'); ax[3].set_ylabel('cumulative network evaluations')
    for a in ax: a.set_xlabel(r'iteration $k$')
    leg = _shared_legend(fig, ax, ncol=3)
    _finish(fig, path, head('C1', rep['family'], params_of(rep['family'], rep.get('kw')), rep['M'],
                            [f"N_t={int(rep['Nt'])}", rf"\Delta t={rep['h']:.4g}" if _fin(rep.get('h')) else '', rf"\mathrm{{time\ step}}\ n={int(rep.get('step', 0))}"]), leg)
    return '\n'.join([os.path.basename(path),
                      f"Iteration convergence of one implicit step, HERM vs HERMES: {rep['words']}. Cell: {NAME[rep['family']]}, M {rep['M']}, N_t {rep['Nt']}, first step after the start; rules {rep['rules']}.",
                      'Panels against iteration k: (1) e_k = |u^(k) - u*|_2 (u* shared with the convergence-order figure; values more than 1e3 above '
                      'HERMES\'s largest e_k are not drawn, an up-triangle at the axis edge marks where a divergent trace leaves the axis); (2) the '
                      'applied increment |D_k|_2 (HERM: d_k), with HERMES\'s stop tolerance theta e_prev and a star at its first crossing; '
                      '(3) rho_k = |D_k| / |D_{k-1}|, dashed line at 1, rings on rho_k >= 1; (4) cumulative network evaluations (zero for HERM). '
                      'Dash-dot vertical line: the 60-iteration cap; dotted: the root accuracy floor. ' + GM.E_K_WORDS + '.',
                      f"HERM's first attempt ended: {rep['base_reject'] or 'accepted'}; HERMES's: {'accepted' if rep['net_accepted'] else 'rejected'}. "
                      'After a reject production retries and then redoes the step in sub-steps; those passes are counted in the iteration-work figure.',
                      f"Data: this job's recorded runs and replay ({rep['cell']}).", ''])

# ------------------------------------------------------------------------------------------------------------- C2
def c2_data(L, cells, load_meta):
    import g7rec_data as GD
    from HighOrderIntegration.integrators.sanaa import rhem3 as R3
    P = dict(xb=[], yb=[], yn=[], fb=[], strip_fb=[], n_fb_steps=0, cap=[], rgt=[], strip_b=[], strip_n=[], conv=[], cells=[], steps_total=0)
    for c in cells:
        mb, mn = load_meta(L, c['cell'], 'base'), load_meta(L, c['cell'], 'net')
        need(mb is not None and mn is not None, f'C2: cell {c["cell"]} has no recorded run (a run failed)')
        for m in (mb, mn):
            need(m['rules_v'] == R3.RULES_G7, f'C2: {c["cell"]} {m["arm"]} rules {m["rules_v"]} (want g7)')
            need(m['recorder'].get('recorder_error') is None, f'C2: {c["cell"]} {m["arm"]} recorder error {m["recorder"].get("recorder_error")}')
            need(m['finished'] and abs(m['t_end'] - m['T']) <= 1e-12 * m['T'], f'C2: {c["cell"]} {m["arm"]} did not reach T')
            need(len(m['steps']) == m['n_main_steps'] == m['recorder']['n_steps'], f'C2: {c["cell"]} {m["arm"]} step counts differ')
            need(sum(st['passes'] for st in m['steps']) == m['nnewton_end'] - m['nnewton_start'], f'C2: {c["cell"]} {m["arm"]} per-step passes do not sum to the counter')
            need(sum(st['fb'] for st in m['steps']) == m['nsubfb'], f'C2: {c["cell"]} {m["arm"]} per-step fallbacks do not sum to the counter')
            for k in ('n_reject_pass_cap', 'n_reject_rate_gt1', 'n_attempts_rejected'):
                need(sum(st[k] for st in m['steps']) == m[k], f'C2: {c["cell"]} {m["arm"]} {k} per step != counter')
        need(len(mb['steps']) == len(mn['steps']), f'C2: {c["cell"]}: arms have different numbers of main steps')
        z = GD.load_run(L.run_dir(c['cell'], 'base'))
        need(len(z['step_t']) == len(mb['steps']) and all(float(a) == st['t'] for a, st in zip(z['step_t'], mb['steps'])), f'C2: {c["cell"]} recorder / listener steps differ')
        sel = (z['substep'] == 0) & (z['k'] >= 1)
        rate = np.where(np.isfinite(z['rate']), z['rate'], z['rho_d'])
        for si, (sb, sn) in enumerate(zip(mb['steps'], mn['steps'])):
            r = rate[sel & (z['step'] == si)]; r = r[np.isfinite(r)]
            x = float(r.max()) if r.size else float('nan')
            P['steps_total'] += 1
            if np.isfinite(x):
                P['xb'].append(x); P['yb'].append(sb['passes']); P['yn'].append(sn['passes'])
                if sb['fb']: P['fb'].append((x, sb['passes']))
                if sb['n_reject_pass_cap']: P['cap'].append((x, sb['passes']))
                if sb['n_reject_rate_gt1']: P['rgt'].append((x, sb['passes']))
            else:
                P['strip_b'].append(sb['passes']); P['strip_n'].append(sn['passes'])
                if sb['fb']: P['strip_fb'].append(sb['passes'])                 # rejected before any rate existed: on the strip, crossed
        P['n_fb_steps'] += sum(1 for st in mb['steps'] if st['fb'])
        fr = lambda m: sum(1 for st in m['steps'] if st['n_attempts_rejected'] == 0 and st['fb'] == 0) / len(m['steps'])
        P['conv'].append((fr(mb), fr(mn), c['family'])); P['cells'].append(c['cell'])
        P[c['cell']] = (mb, mn)
    return P

def draw_c2(P, stall_cell, n_cells_expected, path):
    need(len(P['cells']) == n_cells_expected, f'C2: {len(P["cells"])} cells drawn (want {n_cells_expected})')
    need(len(P['xb']) + len(P['strip_b']) == P['steps_total'], 'C2: every step drawn (axis + strip)')
    GM.apply_rc(); fig, ax = plt.subplots(1, 3, figsize=(15.5, 6.8))
    xmax = max(1.05, 1.05 * max(P['xb'])) if P['xb'] else 1.05; xs = xmax + 0.08
    ax[0].scatter(P['xb'], P['yb'], s=10, color=CB, marker=MB, alpha=0.5, label=LB)
    ax[0].scatter(P['xb'], P['yn'], s=10, color=CN, marker=MN, alpha=0.5, label=LN)
    ax[0].scatter([xs] * len(P['strip_b']), P['strip_b'], s=10, color=CB, marker=MB, alpha=0.5)
    ax[0].scatter([xs + 0.03] * len(P['strip_n']), P['strip_n'], s=10, color=CN, marker=MN, alpha=0.5)
    fbk = GM.status_marker(LB, GM.STATUS_FALLBACK, ms=8.0); fbk.update(mfcalt='none')
    if P['fb'] or P['strip_fb']:
        ax[0].plot([a for a, _ in P['fb']] + [xs] * len(P['strip_fb']), [b for _, b in P['fb']] + P['strip_fb'], label='HERM step completed by the fallback', **fbk)
    need(len(P['fb']) + len(P['strip_fb']) == P['n_fb_steps'], 'C2: fallback markers != fallback steps of the counters')
    rj = P['cap'] + P['rgt']
    if rj: ax[0].plot(*zip(*rj), label='HERM attempt rejected (60-iteration cap or rate above 1)', **GM.status_marker(LB, GM.STATUS_REJECTED, ms=6.0))
    ax[0].axvline(1, color='k', ls='--', lw=0.8, label=r'rate $=1$')
    ax[0].set_xlim(0, xs + 0.08); ax[0].set_yscale('log')
    tk = [t for t in np.round(np.arange(0, xmax + 1e-9, 0.2), 1)] + [xs + 0.015]
    ax[0].set_xticks(tk); ax[0].set_xticklabels([f'{t:g}' for t in tk[:-1]] + ['undef.'])
    ax[0].set_xlabel(r'largest HERM rate of the step, $\max_k \|d_k\|_2/\|d_{k-1}\|_2$')
    ax[0].set_ylabel('iterations spent on the time step'); ax[0].set_title('every time step, all cells', fontsize=8)
    cb = [a for a, _, _ in P['conv']]; cn = [b for _, b, _ in P['conv']]
    ax[1].plot(cb, cn, ls='none', marker=MN, ms=4.5, color=CN, label='_cells'); ax[1].plot([0, 1], [0, 1], 'k--', lw=0.8, label='equal fraction')
    ax[1].set_xlim(-0.03, 1.03); ax[1].set_ylim(-0.03, 1.03); ax[1].set_aspect('equal')
    ax[1].set_xlabel('HERM: fraction of time steps converged on the first attempt')
    ax[1].set_ylabel('HERMES: fraction of time steps converged on the first attempt'); ax[1].set_title('one point per cell', fontsize=8)
    mb, mn = P[stall_cell]; fin = {}
    for m, col, lab, mk in ((mb, CB, LB, MB), (mn, CN, LN, MN)):
        t = [st['t'] + st['h'] for st in m['steps']]; cum = np.cumsum([st['passes'] for st in m['steps']]).tolist()
        ax[2].plot(t, cum, '-', marker=mk, ms=4, color=col, label='_' + lab); fin[m['arm']] = cum[-1]
        cp = [(a, b) for a, b, st in zip(t, cum, m['steps']) if st['n_reject_pass_cap'] or st.get('n_reject_rate_gt1')]
        if cp: ax[2].plot(*zip(*cp), label='_rej', **GM.status_marker(lab, GM.STATUS_REJECTED, ms=7.0))
        fx = [(a, b) for a, b, st in zip(t, cum, m['steps']) if st['fb']]
        if fx:
            k = GM.status_marker(lab, GM.STATUS_FALLBACK, ms=9.0); k.update(mfcalt='none'); ax[2].plot(*zip(*fx), label='_fb', **k)
        need(cum[-1] == m['nnewton_end'] - m['nnewton_start'], 'C2: cumulative passes != the run counter')
    ax[2].set_xlabel(r'$t$ (end of the time step)'); ax[2].set_ylabel('cumulative iterations')
    fam = mb['family']
    ax[2].set_title(f"{NAME.get(fam, '')}, $M={mb['M']}$, $N_t={mb['Nt']}$", fontsize=8)
    leg = _shared_legend(fig, ax, ncol=3)
    _finish(fig, path, TITLES['C2'] + '\n' + r'left, middle: every time step of the five unseen equations, $M=256$ and $1024$, $N_t=4\ldots128$;'
            + '\nright: ' + GM.case_line(fam, None) + ';  ' + GM.param_line(fam, params_of(fam, None, mb.get('group')), mb['M'], [f"N_t={mb['Nt']}"]), leg)
    nfb = len(P['fb']) + len(P['strip_fb']); ncap = len(P['cap']); nrg = len(P['rgt'])
    return '\n'.join([os.path.basename(path),
                      'Iteration work over the run, HERM vs HERMES, rules g7 (this job\'s recorded runs).',
                      f"Left: every main time step of the {len(P['cells'])} generalisation cells (Buckley-Leverett, cubic flux, Fisher-KPP, traffic flow, "
                      "Zeldovich; M 256 and 1024; N_t 4 to 128). x = the largest HERM rate of the step (all its attempts), axis past 1 with a "
                      "dashed line at 1; y = iterations spent on the time step (the scheme's iteration counter, rejected attempts and fallback sub-steps "
                      "included); both methods at the same step index.",
                      f"{len(P['xb'])} steps per method on the axis; {len(P['strip_b'])} single-iteration steps per method (no rate defined) on the strip "
                      f"'undef.'; {nfb} HERM fallback steps (half-filled rings), {ncap} steps with a 60-iteration-cap reject and {nrg} with a "
                      "rate-above-1 reject (crosses).",
                      'Middle: per cell, the fraction of time steps converged on the first attempt (no rejected attempt, no fallback), HERM (x) vs HERMES (y).',
                      f"Right: cumulative iterations against t on {NAME[fam]} M {mb['M']} N_t {mb['Nt']}; final totals HERM {fin['base']}, HERMES {fin['net']}.",
                      ''])

# ------------------------------------------------------------------------------------------------------------- S2 (equal error)
def cost_at(p, e):
    """cheapest cost on a ladder to reach error <= e (COST_AT_EQUAL_ERROR method): min over every rung run with err <= e and the
    log-log interpolation on every consecutive-rung segment whose error interval contains e; None outside the ladder's range"""
    errs = [d['err'] for d in p]
    if not (min(errs) * (1 - 1e-9) <= e <= max(errs) * (1 + 1e-9)): return None
    vals = [d['Cmeas'] for d in p if d['err'] <= e * (1 + 1e-9)]
    for a, b in zip(p[:-1], p[1:]):
        lo, hi = min(a['err'], b['err']), max(a['err'], b['err'])
        if not (lo <= e * (1 + 1e-9) and e <= hi * (1 + 1e-9)): continue
        if a['err'] == b['err']: vals.append(min(a['Cmeas'], b['Cmeas'])); continue
        w = (math.log(e) - math.log(a['err'])) / (math.log(b['err']) - math.log(a['err'])); w = min(max(w, 0.0), 1.0)
        vals.append(math.exp(math.log(a['Cmeas']) + w * (math.log(b['Cmeas']) - math.log(a['Cmeas']))))
    return min(vals)

def overlap(A, B):
    if not A or not B: return None
    lo = max(min(d['err'] for d in A), min(d['err'] for d in B)); hi = min(max(d['err'] for d in A), max(d['err'] for d in B))
    return (lo, hi) if lo <= hi else None

def s2_ratios(Pb, Pn, levels, ov2):
    Pb2, Pn2 = [d for d in Pb if not d['rejected_regime']], [d for d in Pn if not d['rejected_regime']]
    out = []
    for e in levels:
        cb, cn = cost_at(Pb, e), cost_at(Pn, e)
        r = (cn / cb) if (cb and cn) else None; r2 = None
        if ov2 and ov2[0] * (1 - 1e-9) <= e <= ov2[1] * (1 + 1e-9):
            cb2, cn2 = cost_at(Pb2, e), cost_at(Pn2, e); r2 = (cn2 / cb2) if (cb2 and cn2) else None
        out.append((e, r, r2))
    return out

def _g3(x): return None if x is None else f'{x:.3g}'

def draw_s2(u, path):
    from HighOrderIntegration.integrators.sanaa import rhem3 as R3
    Pb, Pn = sorted(u['base'], key=lambda d: d['Nt']), sorted(u['net'], key=lambda d: d['Nt'])
    need(u['rules'] == [R3.RULES_G7] and all(d['rules'] == R3.RULES_G7 for d in Pb + Pn), f'S2 {u["name"]} M {u["M"]}: not all g7')
    need(all(d['stable'] and d['err'] > 0 and d['Cmeas'] > 0 and _fin(d['err']) and _fin(d['Cmeas']) for d in Pb + Pn), f'S2 {u["name"]}: a non-finite / unstable rung')
    ov = overlap(Pb, Pn); ov2 = overlap([d for d in Pb if not d['rejected_regime']], [d for d in Pn if not d['rejected_regime']])
    need(ov is not None and _g3(ov[0]) == _g3(u['overlap_all'][0]) and _g3(ov[1]) == _g3(u['overlap_all'][1]), f'S2 {u["name"]} M {u["M"]}: overlap differs from COST_AT')
    lev = [x['err'] for x in u['expected']]; R = s2_ratios(Pb, Pn, lev, ov2)
    for (e, r, r2), x in zip(R, u['expected']):
        need(_g3(r) == _g3(x['ratio_all']) and _g3(r2) == _g3(x['ratio_rr_dropped']),
             f'S2 {u["name"]} M {u["M"]} at {e:.3g}: ratios {_g3(r)}/{_g3(r2)} != COST_AT {_g3(x["ratio_all"])}/{_g3(x["ratio_rr_dropped"])}')
    GM.apply_rc(); fig, ax = plt.subplots(1, 2, figsize=(11.5, 6.6)); counts = collections.Counter()
    ax[0].axvspan(ov[0], ov[1], color='0.92', zorder=0, label='errors reached by both methods')
    if ov2 and (ov2[0] != ov[0] or ov2[1] != ov[1]): ax[0].axvspan(ov2[0], ov2[1], color='0.82', zorder=0, label='... rejected-regime runs dropped')
    for P, col, lab, mk in ((Pb, CB, LB, MB), (Pn, CN, LN, MN)):
        ax[0].plot([d['err'] for d in P], [d['Cmeas'] for d in P], '-', color=col, lw=1.2, label='_' + lab)
        for d in P:
            st = GM.STATUS_REJECTED if d['rejected_regime'] else (GM.STATUS_FALLBACK if d['nsubfb'] else GM.STATUS_PRIMARY)
            ax[0].plot([d['err']], [d['Cmeas']], zorder=5, label='_pt', **GM.status_marker(lab, st, ms=6.0)); counts['pt'] += 1
            if d['nsubfb']: counts['x'] += 1
            if d['rejected_regime']: counts['sq'] += 1
            if d.get('reject_pass_cap'):
                ax[0].plot([d['err']], [d['Cmeas']], marker='o', ms=14, mfc='none', mec=col, mew=0.9, ls='none', zorder=4, label='_cap'); counts['tri'] += 1
    need(counts['pt'] == len(Pb) + len(Pn), 'S2: every rung drawn')
    need(counts['x'] == sum(1 for d in Pb + Pn if d['nsubfb']) and counts['sq'] == sum(1 for d in Pb + Pn if d['rejected_regime'])
         and counts['tri'] == sum(1 for d in Pb + Pn if d.get('reject_pass_cap')), 'S2: marker counts != the row counters')
    sts = {GM.STATUS_PRIMARY} | ({GM.STATUS_FALLBACK} if counts['x'] else set()) | ({GM.STATUS_REJECTED} if counts['sq'] else set())
    h = [Line2D([], [], color=CB, marker=MB, label=LB), Line2D([], [], color=CN, marker=MN, label=LN)] + GM.status_proxies(sts)
    if counts['tri']: h.append(Line2D([], [], color='0.35', marker='o', ls='', mfc='none', ms=12, label='large ring: attempts rejected at the 60-iteration cap'))
    cs = [d['Cmeas'] for d in Pb + Pn]
    ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_ylim(min(cs) / 1.6, max(cs) * 1.6); ax[0].invert_xaxis()
    ax[0].set_xlabel(GM.ERR_T); ax[0].set_ylabel(GM.WORK_SHORT); ax[0].set_box_aspect(1); ax[0].grid(True, which='major', lw=0.3, alpha=0.5)
    e1 = [e for e, r, _ in R if r is not None]; r1 = [r for _, r, _ in R if r is not None]
    e2 = [e for e, _, r in R if r is not None]; r2 = [r for _, _, r in R if r is not None]
    ax[1].semilogx(e1, r1, '-', marker=MN, color=CN, ms=4, label='ratio over all runs')
    if r2: ax[1].semilogx(e2, r2, '--', marker=MN, color=CN, ms=4, alpha=0.6, label='ratio, rejected-regime runs dropped')
    fbe = [d['err'] for d in Pb if d['Nt'] in u['fallback_rungs']]
    fx = [(e, r) for e, r, _ in R if r is not None and any(abs(e - x) <= 1e-6 * x for x in fbe)]
    if fx:
        k = GM.status_marker(LB, GM.STATUS_FALLBACK, ms=8.0); ax[1].plot(*zip(*fx), label='at the error of a HERM fallback run', **k)
    GM.unity(ax[1], label='unity (equal work)')
    ax[1].set_ylim(0, max([1.1] + [1.05 * v for v in r1 + r2])); ax[1].set_xlabel(r'common final-time error $\varepsilon_T$'); ax[1].invert_xaxis()
    ax[1].set_ylabel(GM.ratio_label(GM.HERMES, GM.HERM)); ax[1].set_box_aspect(1); ax[1].grid(True, which='major', lw=0.3, alpha=0.5)
    kwp = {k: v for k, v in u['setting'].items()}
    grp = (Pb[0].get('group') if Pb else None)
    leg = _shared_legend(fig, ax, ncol=3, extra=h)
    _finish(fig, path, head('S2', u['family'], params_of(u['family'], kwp, grp), u['M'], [r'N_t={}\ldots{}'.format(Pb[0]['Nt'], Pb[-1]['Nt'])]), leg)
    band = [r for e, r, _ in R if r is not None]
    clean = [d for d in Pb if not d['nsubfb']]; dom = []
    for d in Pb:
        if not d['nsubfb']: continue
        c = cost_at(clean, d['err']) if clean else None
        dom.append(f"N_t {d['Nt']} (work {d['Cmeas']:.4g}): " + (f"dominated, {c:.4g} without fallback" if (c is not None and c < d['Cmeas']) else 'not dominated'))
    return '\n'.join([os.path.basename(path),
                      f"Work-precision comparison, HERM vs HERMES, over the N_t ladder {[d['Nt'] for d in Pb]}: {u['name']}, M {u['M']}" + (f", setting {json.dumps(kwp)}" if kwp else '') + ', rules g7 (job 1904010).',
                      'Left: x = ' + GM.ERR_T_WORDS + ' (error decreasing to the right); y = work in RHS evaluation equivalents (' + GM.WORK_WORDS + ') '
                      'Every run of both methods is drawn. ' + ' '.join(GM.STATUS_WORDS[s_] for s_ in (GM.STATUS_PRIMARY, GM.STATUS_FALLBACK, GM.STATUS_REJECTED)) +
                      '; a large ring = some attempts rejected at the 60-iteration cap. Shading = errors reached by both methods; nothing is extrapolated.',
                      f"Right: C_HERMES(eps_T) / C_HERM(eps_T), each work interpolated log-log between the two runs of its own ladder that bracket the "
                      f"common error (never extrapolated; outside the shared range no value: a gap); range {min(band):.2f} to {max(band):.2f} (all runs). "
                      'Dashed: unity. The numbers equal COST_AT_EQUAL_ERROR_fallback_cells.md to 3 significant figures (checked).',
                      'HERM fallback runs against its own clean runs (a fallback run is dominated when HERM reaches the same error with less work without fallback): '
                      + '; '.join(dom) + '.',
                      'HERMES = HERM with the NN2 increment correction (in-loop network, stop on |D_k|, network evaluated only when q_Phi > 0.2).',
                      'Data: s2_ladders_g7_job1904010.json (the job 1904010 rows, both methods; pinned in this folder).', ''])

# ------------------------------------------------------------------------------------------------------------- S3
def draw_s3(csv_path, md_path, path):
    import csv
    md = open(md_path, encoding='utf-8').read()
    need('Rules g7' in md, 'S3: the coarse-step check is not rules g7')
    fin = collections.defaultdict(dict)
    for r in csv.DictReader(open(csv_path, encoding='utf-8')):
        if r['kind'] == 'final': fin[r['cell']][r['traj']] = float(r['err_rel'])
    cells = sorted(fin, key=lambda c: (c.endswith('Nt12'), c))
    need(len(cells) >= 1 and all(set(fin[c]) >= {'base', 'arm', 'exact'} and all(_fin(v) and v > 0 for v in fin[c].values()) for c in cells), 'S3: a cell lacks a finite final error')
    fig, ax = plt.subplots(figsize=(9, 4.8)); x = np.arange(len(cells))
    ax.semilogy(x - 0.12, [fin[c]['base'] for c in cells], MB, color=CB, ms=7, ls='', label=LB)
    ax.semilogy(x, [fin[c]['arm'] for c in cells], MN, color=CN, ms=7, ls='', label=LN)
    ax.semilogy(x + 0.12, [fin[c]['exact'] for c in cells], MW, color=CW, ms=7, ls='', label='every coarse step solved exactly (Newton' + DASH + 'Krylov)')
    ax.set_xticks(x); ax.set_xticklabels([c.replace('_', ' ').replace('BL', 'Buckley' + DASH + 'Leverett').replace('CUBIC', 'cubic flux').replace('Nt', 'N_t ') for c in cells], fontsize=7, rotation=15)
    ax.set_ylabel(GM.ERR_T); ax.legend(fontsize=7)
    st_ = fig.suptitle(TITLES['S3'] + ': is the larger coarse-run error the coarse step itself?', fontsize=9)
    fig.tight_layout(); GM.check_canvas(fig, path); fig.savefig(path, dpi=150); plt.close(fig)
    rat = [f"{c}: exact/net {fin[c]['exact'] / fin[c]['arm']:.2f}, exact/base {fin[c]['exact'] / fin[c]['base']:.3g}" for c in cells]
    return '\n'.join([os.path.basename(path), 'Final relative L2 errors at T (eps_T) of HERM, HERMES and the chain of exactly solved coarse steps (job 1904116, rules g7).',
                      'Ratios: ' + '; '.join(rat), f'Data: {csv_path}.', ''])

# ------------------------------------------------------------------------------------------------------------- all
def make_all(L, cells, reps, s3=False, tiny=False, echo=print):
    import itconv_job as J
    from HighOrderIntegration.integrators.sanaa import rhem3 as R3
    import datetime
    now = datetime.datetime.now(datetime.timezone.utc)
    run = L.AT.run_folder(now.strftime('%Y-%m-%d'), R3.RULES_G7, now.strftime('%H%M'))
    base = L.png_run(run)
    if os.path.exists(base): raise RuntimeError(f'{base} exists (never overwrite a run folder)')
    written, nfail, caps = [], 0, collections.defaultdict(list)
    def out(kind, name):
        d = os.path.join(base, KINDS[kind]); os.makedirs(d, exist_ok=True); return os.path.join(d, name)
    def attempt(kind, name, fn, *a):
        nonlocal nfail
        p = out(kind, name)
        try: caps[kind].append(fn(*a, p)); written.append(p); echo(f'  {kind} PASS {p}')
        except Exception as e:                    # a failed check OR any error: no PNG survives without its checks and caption
            nfail += 1; plt.close('all'); echo(f'  {kind} {"CHECK FAILED" if isinstance(e, CheckFailed) else "ERROR " + type(e).__name__} ({name}): {e} -- not written')
            if os.path.exists(p): os.remove(p)
    c0 = J.c0_cells(cells)
    for c in c0:
        if c['cell'] not in reps: nfail += 1; echo(f"  C0/C1 {c['cell']}: no replay (failed) -- not drawn"); continue
        attempt('C0', f"{c['role']}__{c['cell']}.png", draw_c0, reps[c['cell']])
        attempt('C1', f"{c['role']}__{c['cell']}.png", draw_c1, reps[c['cell']])
    try:
        P = c2_data(L, cells, J.load_meta)
        stall = next((c['cell'] for c in c0 if c['role'] == 'stall'), cells[0]['cell'])
        attempt('C2', 'iteration_work_all_generalisation_cells.png', draw_c2, P, stall, len(cells))
    except Exception as e: nfail += 1; plt.close('all'); echo(f'  C2 FAILED ({type(e).__name__}): {e} -- not written')
    with open(os.path.join(HERE, J.S2_INPUT)) as f: s2 = json.load(f)
    names = []
    for u in s2['units']:
        nx = u['setting'].get('n_exp') if u['family'] == 'F5' else None          # the two low-Mach settings differ only in n
        name = f"{u['name'].split(' (')[0].replace(' ', '_').replace('-', '_')}_M{u['M']}{f'_n{nx:g}' if nx is not None else ''}.png"
        need(name not in names, f'S2: two units map to {name}'); names.append(name)
        attempt('S2', name, draw_s2, u)
    if s3:
        attempt('S3', 'coarse_step_truncation_job1904116.png', draw_s3, os.path.join(L.D, *J.S3_REL), os.path.join(L.D, *J.S3_MD_REL))
    for kind, cs in caps.items():
        with open(os.path.join(base, KINDS[kind], 'captions.txt'), 'w', encoding='utf-8') as f: f.write('\n'.join(cs))
    return nfail, written
