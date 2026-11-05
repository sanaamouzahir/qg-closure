"""breakeven_plots.py -- figures and tables of breakeven_job (PNG only in the kind folders; CAPTIONS.md + BREAKEVEN.md in the run
folder). Style = the approved iteration-convergence samples (itconv_plots: colours, 'Step 2: ...' titles, LaTeX equation lines).
No text on the canvas beyond titles, subplot variable names, axis labels, legend and ticks; every number goes in the captions.
Per (case, dt) ONE figure per kind, one row per replayed main step, two columns: f-equivalents | measured wall (s).
  cost_at_equal_error        cumulative cost C_k against the true error e_k = |u_k - u*|_2 (log-log)
  cost_vs_iteration_number   cumulative cost C(k) against k (log y)
  cost_per_pass              c_P, c_PN (net forward stacked, feature build EXCLUDED stacked hatched), c_N (mean over iterations), c_N0
A step whose checks failed is not drawn (its row in BREAKEVEN.md says which check); the figure check counts it as a failure."""
import os, csv, json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KINDS = ('cost_at_equal_error', 'cost_vs_iteration_number', 'cost_per_pass')
METHODS = ('picard', 'picard_nn2', 'newton')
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
# 'picard' = u_{k+1} = G(u_k) for 60 iterations with NO stop rule: the deliberately extended HERM trace (HERM forced to 60 iterations)
LAB = {'picard': GM.HERM_FORCED, 'picard_nn2': GM.HERMES, 'newton': GM.NK}
WORD = {'picard': 'HERM (forced to 60 iterations)', 'picard_nn2': 'HERMES', 'newton': 'Newton-Krylov'}
STY = {'picard': dict(color=GM.color(GM.HERM), ls='--', marker=GM.style(GM.HERM)['marker']),
       'picard_nn2': dict(color=GM.color(GM.HERMES), ls='-', marker=GM.style(GM.HERMES)['marker']),
       'newton': dict(color=GM.color(GM.NK), ls='-', marker=GM.style(GM.NK)['marker'])}
UNIT = {'f': 'RHS evaluation equivalents', 'wall': 'measured wall time (s)'}
YWORK = {'f': 'cumulative work (RHS evaluation equivalents)', 'wall': 'cumulative measured wall time (s)'}
CAP_ITER = 60
KTITLE = {'cost_at_equal_error': 'Cumulative work against the iterate error of one implicit step',
          'cost_vs_iteration_number': 'Cumulative work against the iteration number of one implicit step',
          'cost_per_pass': 'Work per iteration of one implicit step'}
REQUIRED = ('map_check', 'root_unique', 'newton_instrumented_equals_series', 'newton_counts_repeatable',
            'net_correction_equals_recorded', 'net_pass_counts_identical', 'picard_first_pass_equals_production', 'picard_pass_counts_iterate_independent')

ROOT_LABEL = 'root_unique: root not verified unique (excluded from the break-even verdict; numbers in "Steps excluded from the verdict")'

def IP():
    import itconv_plots; return itconv_plots

def _fin(x):
    try: return math.isfinite(float(x))
    except Exception: return False

def g(x, n=3): return f'{x:.{n}g}' if _fin(x) else 'n/a'

def failed_checks(r):
    it = r['item']
    if 'skip' in it: return [it['skip']]
    bad = [ROOT_LABEL if k == 'root_unique' else k for k in REQUIRED if not it['checks'].get(k, False)]
    an = r.get('analysis')
    if an is not None:
        for u in ('f', 'wall'):
            for m in METHODS:
                if not an['units'][u][m]['identity_ok']: bad.append(f'cumulative-cost identity {m} ({u})')
    return bad

def title(it, kind='cost_at_equal_error'):
    ip = IP(); fam = it['family']
    params = ip.params_of(fam, it.get('kw'), it.get('group'))
    return GM.header(KTITLE[kind], fam, params, int(it['M']), extra=[rf"\Delta t={it['dt']:.4g}", f"N_t={int(it['Nt'])}"])

def _legend_finish(fig, ax, path, ttl, extra=()):
    """ONE shared legend for the composite (union of the panels' labelled artists) + header + measured layout + old-name check"""
    seen, hs = set(), []
    for a in np.ravel(ax):
        for h, l in zip(*a.get_legend_handles_labels()):
            if l and not l.startswith('_') and l not in seen: seen.add(l); hs.append(h)
    hs += list(extra)
    GM.finalize(fig, ttl, hs, 3, fontsize=7.4, h_pad=2.0)
    GM.check_canvas(fig, path); fig.savefig(path, dpi=150, **GM.SAVE_KW); plt.close(fig)

def _marks(a, it, an, u, xs_of, ys_of, x_is_e):
    """first tolerance crossing (k_conv of each method: star), the root accuracy floor (dotted) and the 60-iteration cap (dash-dot)"""
    for m in METHODS:
        k = an['units'][u][m].get('k_conv')
        if k is None: continue
        x, y = xs_of(m, k), ys_of(m, k)
        if _fin(x) and _fin(y) and x > 0 and y > 0:
            a.plot([x], [y], marker='*', ms=11, color=STY[m]['color'], ls='none', zorder=8, label='star: first tolerance crossing ($e_k\\leq e_{\\mathrm{target}}$)')
    if x_is_e:
        if _fin(an.get('e_floor')) and an['e_floor'] > 0: a.axvline(an['e_floor'], color='0.55', ls=':', lw=1.0, label='reference-root accuracy floor')
        if _fin(an.get('e_target')) and an['e_target'] > 0: a.axvline(an['e_target'], color=GM.color(GM.HERMES), ls=(0, (1, 3)), lw=0.9, label='$e_{\\mathrm{target}}$ (error of the HERMES accepted state)')
    else:
        a.axvline(CAP_ITER, color='0.3', ls='-.', lw=0.9, label=f'iteration cap ({CAP_ITER})')

def _rows(group):
    return [r for r in group if not failed_checks(r)]

def fig_equal_error(group, path):
    rows = _rows(group); n = len(rows)
    GM.apply_rc(); fig, ax = plt.subplots(n, 2, figsize=(11, 3.9 * n + 1.6), squeeze=False); nclip = 0
    for i, r in enumerate(rows):
        it, an = r['item'], r['analysis']
        good = [x for m in ('picard_nn2', 'newton') for x in it['series'][m]['e'] if _fin(x) and x > 0]
        emax = max(good) * 1e3 if good else None           # a divergent trace beyond 1e3 x the convergent range leaves the axis
        for j, u in enumerate(('f', 'wall')):
            a = ax[i][j]
            for m in METHODS:
                e = it['series'][m]['e']; C = an['units'][u][m]['C']
                pts = [(x, c) for x, c in zip(e[1:], C[1:]) if _fin(x) and x > 0 and _fin(c) and c > 0]
                inr = [p for p in pts if emax is None or p[0] <= emax]; out = [p for p in pts if emax is not None and p[0] > emax]
                if inr: a.loglog(*zip(*inr), ms=4, label=LAB[m], **STY[m])
                if out:
                    a.plot([emax], [out[0][1]], marker='>', ms=9, color=STY[m]['color'], ls='none', clip_on=False, zorder=7,
                           label='triangle: divergent trace leaves the axis (values in the captions)'); nclip += len(out)
            _marks(a, it, an, u, lambda m, k: it['series'][m]['e'][k], lambda m, k: an['units'][u][m]['C'][k], True)
            a.invert_xaxis(); a.set_xlabel(GM.E_K); a.set_ylabel(YWORK[u])
            a.set_title(f'{"RHS-equivalent work" if u == "f" else "measured wall time"}; time step $n={it["step"]}$, $t_n={it["t"]:.4g}$', fontsize=8.5)
    _legend_finish(fig, ax, path, title(rows[0]['item'], 'cost_at_equal_error'))

def fig_vs_iteration(group, path):
    rows = _rows(group); n = len(rows)
    GM.apply_rc(); fig, ax = plt.subplots(n, 2, figsize=(11, 3.9 * n + 1.6), squeeze=False)
    for i, r in enumerate(rows):
        it, an = r['item'], r['analysis']
        for j, u in enumerate(('f', 'wall')):
            a = ax[i][j]
            for m in METHODS:
                C = an['units'][u][m]['C']; ks = [(k, c) for k, c in enumerate(C) if k >= 1 and _fin(c) and c > 0]
                if ks: a.semilogy(*zip(*ks), ms=4, label=LAB[m], **STY[m])
            _marks(a, it, an, u, lambda m, k: k, lambda m, k: an['units'][u][m]['C'][k], False)
            a.set_xlabel(r'iteration $k$'); a.set_ylabel(YWORK[u])
            a.set_title(f'{"RHS-equivalent work" if u == "f" else "measured wall time"}; time step $n={it["step"]}$, $t_n={it["t"]:.4g}$', fontsize=8.5)
    _legend_finish(fig, ax, path, title(rows[0]['item'], 'cost_vs_iteration_number'))

def per_pass(r, u):
    """(c_P, net forward, feature build excluded, c_N mean, c_N min, c_N max, c_N0) in unit u"""
    pc = r['priced']; cP = pc['P'][u]
    if pc['net'] is not None:
        fwd = pc['net'][u] if u == 'f' else pc['net']['wall']
        feat = pc['net']['feat_excluded'] if u == 'f' else pc['feat_wall']
    else: fwd, feat = float('nan'), float('nan')
    import breakeven_core as BC
    mean, lo, hi = BC.mean_min_max([x[u] for x in pc['NJ']])      # ONE population; mean held in [min, max] (1-ulp rounding, job 1904679)
    return cP, fwd, feat, mean, lo, hi, pc['N0'][u]

def fig_per_pass(group, path):
    rows = _rows(group); n = len(rows)
    GM.apply_rc(); fig, ax = plt.subplots(n, 2, figsize=(11, 3.7 * n + 1.6), squeeze=False)
    for i, r in enumerate(rows):
        it = r['item']
        for j, u in enumerate(('f', 'wall')):
            a = ax[i][j]; cP, fwd, feat, cn, lo, hi, c0 = per_pass(r, u); z = lambda x: x if _fin(x) else 0.0
            a.bar(0, cP, color=STY['picard']['color'], label=r'HERM iteration $c_P$')
            a.bar(1, cP, color=STY['picard']['color'])
            a.bar(1, z(fwd), bottom=cP, color=STY['picard_nn2']['color'], label=r'network forward pass (HERMES iteration $c_{PN}=c_P+$ forward)')
            a.bar(1, z(feat), bottom=cP + z(fwd), color='white', edgecolor=STY['picard_nn2']['color'], hatch='//', label='feature build (excluded from every work)')
            eb = [[cn - lo], [hi - cn]] if (_fin(cn) and _fin(lo) and _fin(hi)) else None      # >= 0 by mean_min_max
            a.bar(2, z(cn), color=STY['newton']['color'], yerr=eb, capsize=4, label=r'Newton' + chr(0x2013) + r'Krylov iteration $c_N$ (mean, min' + chr(0x2013) + 'max)')
            a.bar(3, z(c0), color='0.75', edgecolor=STY['newton']['color'], label=r'Newton' + chr(0x2013) + r'Krylov set-up $c_{N0}$')
            a.set_xticks([0, 1, 2, 3]); a.set_xticklabels([r'$c_P$', r'$c_{PN}$', r'$c_N$', r'$c_{N0}$'])
            a.set_ylabel(('work per iteration (RHS evaluation equivalents)' if u == 'f' else 'wall time per iteration (s)'))
            a.set_title(f'{"RHS-equivalent work" if u == "f" else "measured wall time"}; time step $n={it["step"]}$, $t_n={it["t"]:.4g}$', fontsize=8.5)
    _legend_finish(fig, ax, path, title(rows[0]['item'], 'cost_per_pass'))

# ------------------------------------------------------------------------------------------------------------- text
def kc(x): return '-' if x is None else str(x)

def be_txt(b):
    if b['exists'] is None: return f"undefined ({b['reason']})"
    if not b['exists']: return 'no'
    if b['n_star'] == float('inf'): return f"yes ({b['reason']})"
    return f"yes, n* = {b['n_star']:.2f}" + (' (tie)' if b['tie'] else '') + (' (beyond the measured Newton iterations: extended by the mean pass cost)' if b['extrapolated'] else '')

def step_caption(r):
    it, an = r['item'], r['analysis']; L = []
    L.append(f"  step n = {it['step']} (t_n = {it['t']:.6g}, dt = {it['dt']:.6g}); e_target = {g(an['e_target'])} (the true error of Picard + NN2's accepted state); "
             f"root accuracy floor {g(an['e_floor'])}; Picard + NN2 attempt 0 {'accepted' if it['net_attempt0_accepted'] else 'REJECTED (' + it['net_reject'] + ')'}; "
             f"net called on {it['n_net_called']} of {len(it['series']['picard_nn2']['net_called'])} passes.")
    for u in ('f', 'wall'):
        x = an['units'][u]
        L.append(f"    {UNIT[u]}: k_conv Picard {kc(x['picard']['k_conv'])}, Picard + NN2 {kc(x['picard_nn2']['k_conv'])}, Newton {kc(x['newton']['k_conv'])}; "
                 f"cost to converge (= C(k_conv) = cost at equal error e_target) Picard {g(x['picard']['cost'])}, Picard + NN2 {g(x['picard_nn2']['cost'])}, Newton {g(x['newton']['cost'])}; "
                 f"Newton / (Picard + NN2) = {g(x['ratio_newton_over_pn'])}; break-even {be_txt(x['breakeven'])}; Picard + NN2 passes costing as much as Newton's solve k*_PN = {g(x['k_pn_star'])}; "
                 f"lowest error reached: Picard {g(x['picard']['lowest_e'])}, Picard + NN2 {g(x['picard_nn2']['lowest_e'])}, Newton {g(x['newton']['lowest_e'])}.")
    L.append(f"    f and wall rank the methods the same way: {'yes' if an['same_ranking'] else 'NO (f: ' + ' < '.join(an['ranking_f']) + '; wall: ' + ' < '.join(an['ranking_wall']) + ')'}.")
    return '\n'.join(L)

def per_pass_line(r):
    out = {}
    for u in ('f', 'wall'):
        cP, fwd, feat, cn, lo, hi, c0 = per_pass(r, u); out[u] = (cP, fwd, feat, cn, lo, hi, c0)
    return out

def excluded_lines(r):
    """the full account of one step excluded from the verdict (spec: never silently dropped): which checks, and for a root that is not
    verified unique the numbers behind it (starts, which converged, residuals, distinct start vectors, spread), the Picard + NN2 attempt-0
    status and what the three methods did on the step"""
    it = r['item']; out = [f"- {it.get('label', it['cell'])} ({it['cell']}), M {it['M']}, dt {g(it['dt'], 4)}, step {it['step']}: failed {', '.join(failed_checks(r))}."]
    rd = it.get('root_detail')
    if rd: out.append('  ' + rd['text'])
    if 'net_attempt0_accepted' in it:
        out.append('  Picard + NN2 attempt 0: ' + ('accepted.' if it['net_attempt0_accepted'] else
                   f"REJECTED ({it['net_reject']}): no accepted state, so e_target, k_conv and the break-even are undefined on this step whatever the root check says."))
    s = it.get('series')
    if s:
        nw = s['newton']; pc = s['picard']
        out.append(f"  Newton from u_0: {'converged' if nw['converged'] else 'NOT converged'} in {nw['iterations']} iterations, e_k = " + ', '.join(g(x) for x in nw['e'])
                   + f". Plain Picard: e_0 {g(pc['e'][0])}, e_1 {g(pc['e'][1]) if len(pc['e']) > 1 else 'n/a'}, after {len(pc['e']) - 1} passes {g(pc['e'][-1])} (lowest {g(min(pc['e']))}); stop: {pc.get('stop', '')}."
                   + f" Picard + NN2 attempt 0: {len(s['picard_nn2']['e']) - 1} pass(es), e = " + ', '.join(g(x) for x in s['picard_nn2']['e']) + '.')
    return out

def write_all(L, run, priced, sel, fails, appended, echo=print, source=None, extra_md=None):
    """every output; returns (number of failed checks, [paths written]). source: a line saying where the measured numbers come from
    (the report-only render); extra_md: lines appended to BREAKEVEN.md (the report-only consistency checks)"""
    png = L.out('png', run); csvd = L.out('csv', run); jsd = L.out('json', run)
    for k in KINDS: os.makedirs(os.path.join(png, k), exist_ok=True)
    os.makedirs(csvd, exist_ok=True); os.makedirs(jsd, exist_ok=True)
    written = []; nbad = 0; caps = ['# Captions', '', f'Run folder {png}. Every figure: one row per replayed main step of the case, left f-equivalents (Cmeas, cost convention nofeat_nobk_arith_v1: feature builds and bookkeeping excluded, the net forward at its arithmetic price), right measured wall in seconds. '
                                    'e_k = |u_k - u*|_2 in raw units against ONE root u* of the step map shared by the three methods; all three start from the same u_0 (the step\'s predictor). '
                                    'HERM (forced to 60 iterations) = u_{k+1} = G(u_k) for 60 iterations with no stop rule (the deliberately extended HERM trace); HERMES = production\'s iterates of attempt 0 then its accepted state; '
                                    'Newton' + chr(0x2013) + 'Krylov = the full-Jacobian Newton' + chr(0x2013) + 'Krylov of the convergence plots (forward-difference Jacobian-vector products of G, GMRES, backtracking). '
                                    'Points with C = 0 (k = 0) have no place on a log axis and are not drawn. k_conv = first k with e_k <= e_target (star). Error axes decrease to the right; '
                                    'dotted vertical = the reference-root accuracy floor, dash-dot vertical = the 60-iteration cap; a divergent trace whose e_k exceeds 1e3 x the largest convergent e_k leaves the axis at a triangle. ' + GM.E_K_WORDS + '.', '']
    groups = {}
    for r in priced: groups.setdefault((r['item']['cell']), []).append(r)
    tab = []; summ = []; perpass = []
    for cell in sorted(groups, key=lambda c: (groups[c][0]['item']['family'], groups[c][0]['item']['M'], groups[c][0]['item']['Nt'])):
        grp = sorted(groups[cell], key=lambda r: r['item']['step']); it0 = grp[0]['item']
        ip = IP(); name = ip.NAME.get(it0['family'], it0['family'])
        stem = f"{name.replace(' ', '_').replace(chr(0x2013), '-')}__M{it0['M']}__dt{it0['dt']:.4g}".replace('.', 'p')
        bad = {r['item']['step']: failed_checks(r) for r in grp}
        for si, b in bad.items():
            if b: nbad += 1; echo(f'  CHECK FAILED {cell} step {si}: {b}')
        good = [r for r in grp if not bad[r['item']['step']]]
        for r in grp:
            it = r['item']; b = bad[it['step']]
            row = dict(case=name, family=it['family'], M=it['M'], dt=it['dt'], Nt=it['Nt'], step=it['step'], t=it.get('t'), checks='PASS' if not b else 'FAILED: ' + '; '.join(b))
            if not b:
                an = r['analysis']; row['e_target'] = an['e_target']
                for u in ('f', 'wall'):
                    x = an['units'][u]
                    for m in METHODS: row[f'k_conv_{m}'] = x[m]['k_conv']; row[f'cost_{m}_{u}'] = x[m]['cost']
                    row[f'ratio_newton_over_pn_{u}'] = x['ratio_newton_over_pn']; row[f'breakeven_{u}'] = be_txt(x['breakeven']); row[f'k_pn_star_{u}'] = x['k_pn_star']
                    row[f'newton_cheaper_{u}'] = x['newton_cheaper']
                row['same_ranking'] = an['same_ranking']
                pp = per_pass_line(r)
                perpass.append(dict(case=name, M=it['M'], dt=it['dt'], step=it['step'], n_f_c_P=r['priced']['P']['n_f'],
                                    **{f'{k}_{u}': v for u in ('f', 'wall') for k, v in zip(('c_P', 'net_forward', 'feat_build_excluded', 'c_N_mean', 'c_N_min', 'c_N_max', 'c_N0'), pp[u])},
                                    c_PN_f=pp['f'][0] + (pp['f'][1] if _fin(pp['f'][1]) else 0.0), c_PN_wall=pp['wall'][0] + (pp['wall'][1] if _fin(pp['wall'][1]) else 0.0),
                                    newton_iterations=len(r['priced']['NJ']), newton_trailing_report_excluded_f=(r['priced']['trail']['f'] if r['priced']['trail'] else 0.0),
                                    coverage_c_P=r['priced']['P']['coverage']))
            tab.append(row)
        if not good:
            caps += [f"## {name}, M {it0['M']}, dt = {it0['dt']:.6g} (N_t {it0['Nt']}): no figure", '',
                     f"Every replayed step failed a check ({'; '.join(f'step {k}: ' + ', '.join(v) for k, v in bad.items() if v)}); the numbers are in BREAKEVEN.md, section \"Steps excluded from the verdict\".", '']
        if good:
            s = dict(case=name, M=it0['M'], dt=it0['dt'], Nt=it0['Nt'], steps=len(good), steps_failed=len(grp) - len(good))
            for u in ('f', 'wall'):
                for m in METHODS:
                    v = [r['analysis']['units'][u][m]['cost'] for r in good]
                    s[f'sum_{m}_{u}'] = float(sum(v)) if all(_fin(x) for x in v) else float('nan'); s[f'n_unconverged_{m}'] = sum(1 for x in v if not _fin(x))
                rr = [r['analysis']['units'][u]['ratio_newton_over_pn'] for r in good if _fin(r['analysis']['units'][u]['ratio_newton_over_pn'])]
                s[f'ratio_min_{u}'] = min(rr) if rr else float('nan'); s[f'ratio_max_{u}'] = max(rr) if rr else float('nan')
                s[f'n_breakeven_{u}'] = sum(1 for r in good if r['analysis']['units'][u]['breakeven']['exists'])
                s[f'n_newton_cheaper_{u}'] = sum(1 for r in good if r['analysis']['units'][u]['newton_cheaper'])
            summ.append(s)
            for kind, fn in (('cost_at_equal_error', fig_equal_error), ('cost_vs_iteration_number', fig_vs_iteration), ('cost_per_pass', fig_per_pass)):
                p = os.path.join(png, kind, stem + '.png'); fn(grp, p); written.append(p)
                caps.append(f'## {kind}/{os.path.basename(p)}'); caps.append('')
                caps.append(f"{name}, M {it0['M']}, dt = T / N_t = {it0['dt']:.6g} (N_t {it0['Nt']}), rules {it0['rules']}; {len(good)} main steps drawn"
                            + (f", {len(grp) - len(good)} not drawn (failed checks: {'; '.join(f'step {k}: ' + ', '.join(v) for k, v in bad.items() if v)})" if len(good) < len(grp) else '') + '.')
                if kind == 'cost_per_pass':
                    caps.append('  Bars: c_P one HERM iteration; c_PN = c_P + the network forward pass (green) with the feature build stacked hatched on top: the feature build is EXCLUDED from every cost '
                                '(shown only here); c_N the mean Newton-Krylov iteration (error bar: min to max over the iterations); c_N0 the Newton-Krylov set-up (the residual at u_0).')
                    for r in good:
                        pp = per_pass_line(r)
                        caps.append(f"  step {r['item']['step']}: " + '; '.join(f"{UNIT[u]}: c_P {g(pp[u][0])}, net forward {g(pp[u][1])}, feature build (excluded) {g(pp[u][2])}, c_N mean {g(pp[u][3])} (min {g(pp[u][4])}, max {g(pp[u][5])}), c_N0 {g(pp[u][6])}" for u in ('f', 'wall'))
                                    + f"; f calls per Picard pass {r['priced']['P']['n_f']}; Newton iterations {len(r['priced']['NJ'])}.")
                else:
                    for r in good: caps.append(step_caption(r))
                caps.append('')
    # ---- BREAKEVEN.md
    md = ['# Cost break-even: plain Picard vs Picard + NN2 vs Newton (1-D, per case, dt, step)', '',
          'Cost convention nofeat_nobk_arith_v1 (Cmeas, f-equivalents; feature builds and bookkeeping excluded, the net forward at arithmetic price) and plain measured wall (s). '
          'k_conv = first iteration with true error e_k <= e_target (the error of Picard + NN2\'s accepted state of attempt 0). Cost to converge = C(k_conv). '
          'Break-even: the Newton iteration count n* where Newton\'s cumulative cost reaches Picard + NN2\'s cost to converge; "no" = one Newton iteration plus its set-up already costs more. '
          'k*_PN = the Picard + NN2 pass count costing as much as Newton\'s converged solve.', '']
    if source: md += [source, '']
    md += ['## Per (case, dt, step)', '',
          '| case | M | dt | step | checks | e_target | k_conv P / PN / N | cost to converge f: P / PN / N | Newton/(P+NN2) f | break-even f | k*_PN f | cost to converge wall s: P / PN / N | Newton/(P+NN2) wall | break-even wall | f and wall rank alike |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in tab:
        if r['checks'] != 'PASS':
            md.append(f"| {r['case']} | {r['M']} | {g(r['dt'], 4)} | {r['step']} | {r['checks']} | | | | | | | | | | |"); continue
        md.append(f"| {r['case']} | {r['M']} | {g(r['dt'], 4)} | {r['step']} | PASS | {g(r['e_target'])} | {kc(r['k_conv_picard'])} / {kc(r['k_conv_picard_nn2'])} / {kc(r['k_conv_newton'])} | "
                  f"{g(r['cost_picard_f'])} / {g(r['cost_picard_nn2_f'])} / {g(r['cost_newton_f'])} | {g(r['ratio_newton_over_pn_f'])} | {r['breakeven_f']} | {g(r['k_pn_star_f'])} | "
                  f"{g(r['cost_picard_wall'])} / {g(r['cost_picard_nn2_wall'])} / {g(r['cost_newton_wall'])} | {g(r['ratio_newton_over_pn_wall'])} | {r['breakeven_wall']} | {'yes' if r['same_ranking'] else 'NO'} |")
    md += ['', '## Per (case, dt) summary (sums over the replayed steps; written after the full table)', '',
           '| case | M | dt | steps (failed) | sum f: P / PN / N | Newton/(P+NN2) f min-max | break-even f (steps) | Newton cheaper f (steps) | sum wall s: P / PN / N | Newton/(P+NN2) wall min-max | break-even wall (steps) | unconverged P / PN / N |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for s in summ:
        md.append(f"| {s['case']} | {s['M']} | {g(s['dt'], 4)} | {s['steps']} ({s['steps_failed']}) | {g(s['sum_picard_f'])} / {g(s['sum_picard_nn2_f'])} / {g(s['sum_newton_f'])} | "
                  f"{g(s['ratio_min_f'])} - {g(s['ratio_max_f'])} | {s['n_breakeven_f']} of {s['steps']} | {s['n_newton_cheaper_f']} of {s['steps']} | "
                  f"{g(s['sum_picard_wall'])} / {g(s['sum_picard_nn2_wall'])} / {g(s['sum_newton_wall'])} | {g(s['ratio_min_wall'])} - {g(s['ratio_max_wall'])} | {s['n_breakeven_wall']} of {s['steps']} | "
                  f"{s['n_unconverged_picard']} / {s['n_unconverged_picard_nn2']} / {s['n_unconverged_newton']} |")
    excl = [r for r in priced if failed_checks(r)]
    md += ['', '## Steps excluded from the verdict', '']
    md += [l for r in sorted(excl, key=lambda r: (r['item']['cell'], r['item']['step'])) for l in excluded_lines(r)] if excl else ['None.']
    ok_rows = [r for r in tab if r['checks'] == 'PASS']
    if ok_rows:
        md += ['', 'Footnote (after the full table): break-even exists on '
               + ', '.join(f"{sum(1 for r in ok_rows if str(r[f'breakeven_{u}']).startswith('yes'))} of {len(ok_rows)} checked steps in {UNIT[u]}" for u in ('f', 'wall'))
               + '; Newton cheaper than Picard + NN2 to converge on '
               + ', '.join(f"{sum(1 for r in ok_rows if r[f'newton_cheaper_{u}'])} ({UNIT[u]})" for u in ('f', 'wall'))
               + f"; break-even undefined (no e_target: Picard + NN2 attempt 0 rejected, or a method unconverged) on "
               + ', '.join(f"{sum(1 for r in ok_rows if str(r[f'breakeven_{u}']).startswith('undefined'))} ({UNIT[u]})" for u in ('f', 'wall')) + '.']
    if extra_md: md += [''] + list(extra_md)
    md += ['', '## Per-pass costs (f-equivalents | wall s)', '',
           '| case | M | dt | step | c_P | c_PN | net forward | feature build (excluded) | c_N mean (min-max) | c_N0 | Newton iterations | f calls per Picard pass |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for p in perpass:
        md.append(f"| {p['case']} | {p['M']} | {g(p['dt'], 4)} | {p['step']} | {g(p['c_P_f'])} \\| {g(p['c_P_wall'])} | {g(p['c_PN_f'])} \\| {g(p['c_PN_wall'])} | {g(p['net_forward_f'])} \\| {g(p['net_forward_wall'])} | "
                  f"{g(p['feat_build_excluded_f'])} \\| {g(p['feat_build_excluded_wall'])} | {g(p['c_N_mean_f'])} ({g(p['c_N_min_f'])}-{g(p['c_N_max_f'])}) \\| {g(p['c_N_mean_wall'])} | {g(p['c_N0_f'])} \\| {g(p['c_N0_wall'])} | {p['newton_iterations']} | {p['n_f_c_P']} |")
    if appended: md += ['', f'Price keys appended to this job\'s copy of the shared tables: {json.dumps({k: v.get("added") for k, v in appended.items()})}.']
    if fails and any(fails.values()): md += ['', f'Run failures (select / record / measure): {json.dumps({k: list(v) for k, v in fails.items()})}.']
    # ---- SELECTION.md
    sm = ['# Case selection: the 70 generalisation cells, plain Picard (rules g7)', '',
          'Selected when plain Picard had an attempt rejected by a pass rate > 1, or at the 60-pass cap, or q_map >= 0.9 (q_map = median over main-step attempts of the median over passes k >= 1 of |d_k| / |d_{k-1}|); the 3 convergence-plot cells always.', '',
          '| cell | run | dt | selected | why | q_map | largest pass ratio | rejected: rate > 1 / 60-pass cap / slow / other |', '|---|---|---|---|---|---|---|---|']
    for r in sel:
        m = r.get('meta') or {}
        sm.append(f"| {r['cell']} | {m.get('label', '')} | {g(m.get('dt'), 4)} | {'yes' if r['selected'] else 'no'} | {'; '.join(r['why'])} | {g(r['qmap'])} | {g(r['rho_max'])} | "
                  f"{m.get('n_reject_rate_gt1', '')} / {m.get('n_reject_pass_cap', '')} / {m.get('n_reject_slow_cap', '')} / {m.get('n_reject_other', '')} |")
    for p, txt in ((os.path.join(png, 'CAPTIONS.md'), '\n'.join(caps) + '\n'), (os.path.join(png, 'BREAKEVEN.md'), '\n'.join(md) + '\n'),
                   (os.path.join(csvd, 'BREAKEVEN.md'), '\n'.join(md) + '\n'), (os.path.join(csvd, 'SELECTION.md'), '\n'.join(sm) + '\n')):
        with open(p, 'w', encoding='utf-8', newline='\n') as f: f.write(txt)
        written.append(p)
    for name, rows in (('breakeven_per_step.csv', tab), ('per_pass_costs.csv', perpass), ('breakeven_per_case_dt.csv', summ)):
        p = os.path.join(csvd, name); keys = sorted({k for r in rows for k in r})
        with open(p, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]
        written.append(p)
    p = os.path.join(jsd, 'breakeven.json')
    with open(p, 'w') as f: json.dump(dict(per_step=tab, per_case_dt=summ, per_pass=perpass, selection=sel, appended=appended, failures=fails), f, indent=1, default=float)
    written.append(p)
    return nbad, written
