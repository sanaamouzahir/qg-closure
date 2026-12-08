"""benchmark/high_q_plots.py -- PLOTS ONLY (Sanaa, 25 Oct 2026, scope v2): the gated arm (in-loop net n2_v3_loop1, stop on |D_k|,
net called only when q_Phi > 0.2; arm key N2loop_Drate_gate20) of the g6 runs, on the HIGH-q cells where it is CHEAPER than base.
Nothing is simulated, re-priced or re-fitted.

Selection (computed from the saved rows, never hard-coded): a full-T cell (family, setting, M, Nt) of either g6 campaign with
  (1) base (plain Picard) q_map >= 0.4,  (2) the gated arm's row NOT rejected regime,
  (3) cost ratio < 1, the ratio = cost at equal error when it has a value, else cost at the same Nt (C_arm / C_base, same cell).
Cost at equal error = arm C_meas / base C_meas interpolated (log-log, evaluate._cost_at: the production interpolation, no
extrapolation) to the arm's error on the base arm's OWN ladder (same family / setting / M: every stable, non-rejected base rung).
Every high-q cell left out is listed with its reason (log + json).
Sources (read only): main campaign full_T_test_groups_1_and_5 (job 1903873) full_T_runs_raw/csv; unseen equations
NN2_generalisation_high_q_test_cases (job 1903872) raw work <run>/<equation>/csv.
Output: ONE new run folder inside the arm's existing folder (old run folders and README.txt never touched; R = testing dir):
  A = <MODEL>/full_T_test_groups_1_and_5/inloop_net_Dk_stop_gate_q0p2
  <run> = run_<UTC date>_<HHMM>_rules_g6_20261023_high_q_cells_cheaper_than_base
  R/png/A/<run>/<plot kind>/<group>/<setting>.png     the arm_plots kinds of this arm folder, tables restricted to the selection;
                                                       groups = test_group_* and one per unseen equation (<equation>_M256, ...)
  R/png/A/<run>/{passes_per_step_vs_q, cost_at_equal_error_vs_q, fallbacks_vs_q}/selected_high_q_cells_both_campaigns.png
  R/csv/A/<run>/ (arm_plots tables + selected_cells.csv), R/json/A/<run>/ (run_identity, outputs_<job>, cells_left_out,
  skipped_comparators), R/log/A/<run>/ (high_q_plots.log ending with the path list + PNG counts, restricted input tables).
Restriction of the input tables: rows and the arms' cells = the selected cells, base + this arm only; comparator cells, order,
stability and equal-error rows = every row of a (family, setting) holding a selected cell (ladder quantities: the saved
full-ladder values, not refitted).
  python -m HighOrderIntegration.benchmark.high_q_plots --main-tables D --gen-work W --root R --job-id J --run-date D --run-time HHMM [--dry-run]
Exit 0 ok; 2 inputs (missing table, selection count differs from the expected 16 / 14, existing run folder); 3 a kind with data wrote
0 PNG, or a README of the arm folder changed."""
import os, sys, csv, json, math, argparse, collections, datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from . import arm_tree as AT
from . import arm_plots as AP
from . import gm_style as GM

ARM = 'N2loop_Drate_gate20'
# legend name of the arm on THIS job's canvases (Sanaa, 25 Oct): the stop rule in the notation of its title (|D_k|). The shared
# arm_tree.ARMS label says 'stop on \hat\Phi rate' (the same rule: D_k = \hat\Phi(u_k) - u_k, the rate of the corrected map), the
# wording of every corrected-rate arm; it is overridden in this process only (install_legend), the shared table is not edited.
LEGEND = GM.HERMES                  # the canvas name (gm_style); the stop rule and the gate are in the captions
RULES = 'g6_20261023'
RUN_SUFFIX = 'high_q_cells_cheaper_than_base'
Q_MIN = 0.4
MAIN_SUB = AT.MAIN_CAMPAIGN                       # full_T_test_groups_1_and_5 (the arm folder lives here)
GEN_SUB = AT.GENERALISATION_CAMPAIGN              # NN2_generalisation_high_q_test_cases (source only)
EXPECTED = {'main': 16, 'gen': 14}               # coordinator's count from highq_passes_fallbacks_cost.csv: any other = refuse
Q_KINDS = ('passes_per_step_vs_q', 'cost_at_equal_error_vs_q', 'fallbacks_vs_q')
Q_FILE = 'selected_high_q_cells_both_campaigns'
f = AP.f
QLAB = GM.Q_HERM
YLAB = {'passes_per_step_vs_q': GM.ITERS,
        'cost_at_equal_error_vs_q': GM.ratio_label(GM.HERMES, GM.HERM),
        'fallbacks_vs_q': GM.FALLBACK_FRAC}
WHAT = {'passes_per_step_vs_q': 'Iteration work against the HERM contraction rate',
        'cost_at_equal_error_vs_q': 'Cost ratio against the HERM contraction rate',
        'fallbacks_vs_q': 'Fallback fraction against the HERM contraction rate'}
POP = r'filtered view: selected runs with $q_{\mathrm{HERM}}\geq 0.4$ where HERMES is cheaper'
POP_WORDS = ('FILTERED VIEW (selected cells): every run (case, M, dt) of the two campaigns with q_HERM >= 0.4, the HERMES run not in the '
             'rejected regime, and HERMES cheaper than HERM (cost ratio < 1 at a common error when it has a value, else at the same '
             'N_t). It is a selection on the outcome; the all-tested-steps view of the high-q-throughout cases is the main comparison.')


class InputError(ValueError):
    pass


def install_legend():
    """this arm's legend name = LEGEND in this process (arm_plots.label reads arm_tree.ARMS[key]['label']; the colour is unchanged)"""
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import fullT_plots as FP
    if ARM in FP.ARM_LABELS: raise InputError(f'{ARM} now has a fullT_plots legend name: decide which one wins before overriding')
    hue = AP.hue(ARM); AT.ARMS[ARM]['label'] = LEGEND
    if AP.hue(ARM) != hue: raise InputError(f'{ARM}: colour changed by the legend override')


def ipart(x):
    v = f(x)
    return int(round(v)) if math.isfinite(v) else None


def cell_key(r): return (r.get('family'), r.get('setting'), ipart(r.get('M')), ipart(r.get('Nt')))


def campaign(): return AT.campaign_path(MAIN_SUB)
def run_name(run_date, run_time): return AT.run_folder(run_date, RULES, run_time) + '_' + RUN_SUFFIX
def out_dir(root, typ, run):
    if typ == 'log': return os.path.join(os.path.abspath(root), 'log', campaign(), AT.folder(ARM), run)
    return AT.arm_dir(root, typ, campaign(), ARM, run)


# ------------------------------------------------------------------------------------------------ inputs
TABLE_KEYS = ('rows', 'cells', 'order', 'stability', 'equal_error')


def read_source(tables):
    """{(group, M): {table: (path, fieldnames, rows) or None}} of one tables folder (arm_plots.discover). rows must exist; the
    compare tables may be absent as a SET (the unseen-equation job wrote none at M 256: rows-based kinds only there), never singly"""
    out = {}
    for gm, d in sorted(AP.discover(tables).items()):
        e = {}
        if not d.get('rows') or not os.path.isfile(AP.lp(d['rows'])): raise InputError(f'{tables}: rows table of {gm} missing')
        have = [k for k in TABLE_KEYS[1:] if d.get(k) and os.path.isfile(AP.lp(d[k]))]
        if have and len(have) != len(TABLE_KEYS) - 1: raise InputError(f'{tables}: {gm} has compare tables {have} only (all four or none)')
        for k in TABLE_KEYS:
            p = d.get(k)
            if not p or not os.path.isfile(AP.lp(p)): e[k] = None; continue
            with open(AP.lp(p), newline='', encoding='utf-8') as fh:
                rd = csv.DictReader(fh); e[k] = (p, list(rd.fieldnames or []), list(rd))
        out[gm] = e
    return out


def base_cost_at_error(base_ladder, e):
    """(C_base at error e, status): evaluate._cost_at (the production interpolation, no extrapolation) on the stable non-rejected
    base rungs with finite err, C > 0 -- the ONE place the base cost at equal error is computed (L009)"""
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    lad = [dict(err=f(r.get('err')), Cmeas=f(r.get('Cmeas'))) for r in base_ladder]
    lad = [r for r in lad if math.isfinite(r['err']) and r['err'] > 0 and math.isfinite(r['Cmeas']) and r['Cmeas'] > 0]
    if len(lad) < 2: return math.nan, 'base ladder has fewer than 2 usable rungs'
    bc = E._cost_at(lad, e, 'Cmeas')
    if not (math.isfinite(bc) and bc > 0): return math.nan, 'outside base ladder'
    return bc, 'ok'


def equal_error_ratio(base_ladder, arm_row):
    """(C_arm / C_base at the arm's error, status): base_cost_at_error on the stable non-rejected base rungs"""
    r, status = equal_error_parts(base_ladder, arm_row)
    return r[0], status


def equal_error_parts(base_ladder, arm_row):
    """((C_arm / C_base(e_arm), C_base(e_arm)), status)"""
    e, c = f(arm_row.get('err')), f(arm_row.get('Cmeas'))
    if not (math.isfinite(e) and e > 0 and math.isfinite(c) and c > 0): return (math.nan, math.nan), 'arm error or cost not finite'
    bc, status = base_cost_at_error(base_ladder, e)
    if status != 'ok': return (math.nan, math.nan), status
    return (c / bc, bc), 'ok'


def cell_values(src, source, equation=None):
    """one dict per high-q cell (base q_map >= Q_MIN) of this source: base + arm values, the cost ratios, selected + reason"""
    out = []
    for gm, e in sorted(src.items()):
        rows = e['rows'][2]; by = collections.defaultdict(dict)
        for r in rows: by[cell_key(r)][r.get('arm')] = r
        for key in sorted(by, key=lambda k: (k[0], k[1], k[2], k[3])):
            b = by[key].get(AT.BASE)
            if b is None or not (math.isfinite(f(b.get('q_map'))) and f(b.get('q_map')) >= Q_MIN): continue
            fam, st, M, Nt = key; a = by[key].get(ARM)
            v = dict(source=source, equation=equation or '', group=gm[0], family=fam, setting=st, M=M, Nt=Nt, base_q=f(b.get('q_map')),
                     base_rejected_regime=AP.tb(b.get('rejected_regime')), base_passes_per_step=f(b.get('passes_per_step')),
                     base_fallbacks=f(b.get('nsubfb')), base_nsteps=f(b.get('nsteps')), base_err=f(b.get('err')), base_Cmeas=f(b.get('Cmeas')))
            if a is None:
                out.append(dict(v, selected=False, reason='no row of the arm')); continue
            ladder = [r for r in rows if r.get('arm') == AT.BASE and (r.get('family'), r.get('setting'), ipart(r.get('M'))) == (fam, st, M) and AP._ok(r)]
            (eq, bce), status = equal_error_parts(ladder, a)
            same = f(a.get('Cmeas')) / f(b.get('Cmeas')) if f(b.get('Cmeas')) > 0 else math.nan
            used, which = (eq, 'equal error') if status == 'ok' else (same, 'same Nt')
            arej = AP.tb(a.get('rejected_regime'))
            if arej: why = 'arm row rejected regime (every step redone by the fallback)'
            elif not math.isfinite(used): why = 'no finite cost ratio'
            elif used >= 1: why = f'not cheaper than base: cost ratio {used:.3f} ({which})'
            else: why = ''
            out.append(dict(v, arm_rejected_regime=arej, passes_per_step=f(a.get('passes_per_step')), fallbacks=f(a.get('nsubfb')), nsteps=f(a.get('nsteps')),
                            err=f(a.get('err')), Cmeas=f(a.get('Cmeas')), cost_ratio_same_Nt=same, cost_ratio_equal_error=eq, base_cost_at_arm_error=bce,
                            equal_error_status=status, cost_ratio_used=used, cost_ratio_used_is=which, selected=not why, reason=why))
    return out


def restrict(src, keep, dst):
    """write the tables restricted to the selected cells (module docstring) into dst, same file names; {(g, M): {table: n}}"""
    os.makedirs(AP.lp(dst), exist_ok=True); kept = {}
    for gm, e in src.items():
        cells = keep.get(gm)
        if not cells: continue
        sets = {(k[0], k[1]) for k in cells}; kept[gm] = {}
        for k in TABLE_KEYS:
            if e[k] is None: continue
            p, fields, rows = e[k]
            if k == 'rows': sel = [r for r in rows if cell_key(r) in cells and r.get('arm') in (AT.BASE, ARM)]
            elif k == 'cells': sel = [r for r in rows if ((cell_key(r) in cells and r.get('method') in (AT.BASE, ARM)) if r.get('kind') == 'v3_arm'
                                                            else (r.get('family'), r.get('setting')) in sets)]
            elif k == 'equal_error': sel = [r for r in rows if (r.get('family'), r.get('setting')) in sets and r.get('arm') in (AT.BASE, ARM)]
            else: sel = [r for r in rows if (r.get('family'), r.get('setting')) in sets and r.get('method') in (AT.BASE, ARM) + tuple(AP.COMPARATORS)]
            with open(AP.lp(os.path.join(dst, os.path.basename(p))), 'w', newline='', encoding='utf-8') as fh:
                w = csv.DictWriter(fh, fieldnames=fields, restval=''); w.writeheader(); w.writerows(sel)
            kept[gm][k] = len(sel)
    return kept


# ------------------------------------------------------------------------------------------------ vs-q canvases
def nice_log_ticks(ax, vals):
    """a log y axis with round labelled ticks (m x 10^k inside the data range, m from the coarsest mantissa set giving >= 3)"""
    from matplotlib.ticker import NullFormatter, NullLocator
    v = [x for x in vals if math.isfinite(x) and x > 0]
    if not v: return
    lo, hi = min(v) / 1.15, max(v) * 1.15
    for mant in ((1, 2, 5), (1, 2, 3, 5), (1, 1.5, 2, 3, 5, 7), (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 7.5, 8, 9)):
        t = sorted({m * 10.0 ** k for k in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1) for m in mant})
        t = [x for x in t if lo <= x <= hi]
        if len(t) >= 3: break
    ax.set_ylim(lo, hi); ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(t); ax.set_yticklabels([f'{x:g}' for x in t])


def series(vals, kind, n):
    """(qs, ys, left out [(cell, reason)]) of arm n on one kind, over the selected cells"""
    xs, ys, om = [], [], []
    for v in vals:
        if not v['selected']: continue
        if kind == 'passes_per_step_vs_q': y = v['base_passes_per_step'] if n == AT.BASE else v['passes_per_step']
        elif kind == 'fallbacks_vs_q':
            nf, ns = (v.get('base_fallbacks'), v.get('base_nsteps')) if n == AT.BASE else (v.get('fallbacks'), v.get('nsteps'))
            y = nf / ns if (isinstance(ns, float) and ns > 0 and isinstance(nf, float)) else math.nan
        else:
            y = v['cost_ratio_equal_error']
            if v['equal_error_status'] != 'ok':
                om.append(dict(cell_id(v), reason=f'no cost at equal error: {v["equal_error_status"]}')); continue
        if not math.isfinite(y) or (kind != 'fallbacks_vs_q' and not y > 0):
            om.append(dict(cell_id(v), reason='value not finite')); continue
        xs.append(v['base_q']); ys.append(y)
    return xs, ys, om


def cell_id(v): return {k: v[k] for k in ('source', 'equation', 'group', 'family', 'setting', 'M', 'Nt')}


def _mk(n):
    st = GM.style(AP.shown(n))
    return dict(ls='none', marker=st['marker'], ms=5.2 if n == AT.BASE else 4.8, mew=0.6, mfc=AP.color_of(n), mec='white',
                zorder=3 if n == AT.BASE else 4)


def case_of(v):
    """the pooled-figure case of a cell: (family, setting words without M) and its parameters"""
    stem, params = AP.setting_info(v['family'], v['setting'])
    return (v['family'], stem), params


def case_markers(vals):
    """{case: marker} over the cells drawn (gm_style.POOL_MARKERS, sorted by family then setting) + {case: params}"""
    cs, ps = [], {}
    for v in vals:
        c, p = case_of(v)
        if c not in ps: cs.append(c); ps[c] = p
    cs.sort()
    return {c: GM.POOL_MARKERS[i % len(GM.POOL_MARKERS)] for i, c in enumerate(cs)}, ps


def pooled_points(ax, n, pts, cmk, **kw):
    """pts = [(q, y, cell)]: colour = the method (HERM blue / HERMES green), marker = the case (equation key in the legend)"""
    for c in sorted({case_of(v)[0] for _, _, v in pts}):
        P = [(q, y) for q, y, v in pts if case_of(v)[0] == c]
        st = dict(_mk(n), marker=cmk[c]); st.update(kw)
        ax.plot([p[0] for p in P], [p[1] for p in P], label=f'{n} | {c[1]}', color=AP.color_of(n), **st)


def case_key_handles(cmk, cps, short=True):
    """the compact equation key: one grey marker per case, 'case name: equation; parameters'"""
    hs = []
    for c, m in cmk.items():
        fam = c[0]; p = cps[c]
        txt = GM.case_line(fam, p, short=short) + ';  ' + GM.param_line(fam, p, dn=False)
        hs.append(Line2D([0], [0], ls='none', marker=m, ms=5.0, mfc='0.55', mec='0.25', mew=0.6, label=txt))
    return hs


def method_handles(names, text=None):
    """one colour patch per method (the case markers carry the shape)"""
    return [Line2D([0], [0], ls='none', marker='s', ms=6.5, mfc=AP.color_of(n), mec=AP.color_of(n),
                   label=(text or {}).get(n, AP.shown(n))) for n in names]


Q_CAP = ('x = ' + GM.Q_HERM_WORDS + '. Colour = method (HERM blue, HERMES green); marker = the case (equation key below the axes; '
         'f(u) = u^2 / (u^2 + a (1 - u)^2) for Buckley-Leverett, D_n[v] = d_x(kappa0 v^n v_x)). ')
Y_CAP = {'passes_per_step_vs_q': 'y = mean fixed-point iterations per time step of the run (start phase excluded; iterations of rejected '
                                 'attempts and of fallback sub-steps included; denominator N_t main steps).',
         'fallbacks_vs_q': 'y = fraction of the N_t main time steps that needed the fallback (the step redone as five sub-steps); '
                           'denominator N_t main steps of the run, start phase excluded, a redone step counted once.',
         'cost_at_equal_error_vs_q': ''}


def q_canvas(vals, kind, path, pop=None, xlim=(0.38, 1.0), qlab=None, pop_words=None):
    """x = q_HERM (linear), y = the kind's value; colour = method, marker = case (equation key); passes / fallbacks: HERMES +
    HERM, cost: HERMES only (HERM = 1 by definition: the unity line)"""
    AP._ARM[0] = ARM
    who = (ARM,) if kind == 'cost_at_equal_error_vs_q' else (AT.BASE, ARM)
    sel = [v for v in vals if v.get('selected')]
    cmk, cps = case_markers(sel)
    fig, ax = AP._single(5.8, 8.2); allys, drawn = [], []; om = 0
    for n in who:
        om += len(series(vals, kind, n)[2]); pts = []
        for v in sel:
            xq, yv, _ = series([v], kind, n)
            if xq: pts.append((xq[0], yv[0], v))
        if pts: pooled_points(ax, n, pts, cmk); allys += [p[1] for p in pts]; drawn.append(n)
    if not drawn: plt.close(fig); return None
    ax.set_xlim(*xlim); ax.set_xticks([t / 10 for t in range(11) if xlim[0] <= t / 10 <= xlim[1]]); ax.set_xlabel(qlab or QLAB)
    if kind == 'fallbacks_vs_q':
        top = max(allys + [0.0]); ax.set_ylim(-0.02, max(0.1, min(1.02, top * 1.15 + 0.02)))
    else:
        ax.set_yscale('log'); nice_log_ticks(ax, allys + ([1.0] if kind == 'cost_at_equal_error_vs_q' else []))
        if kind == 'cost_at_equal_error_vs_q': GM.unity(ax)
    ax.set_box_aspect(1); ax.grid(True, which='major', lw=0.3, alpha=0.5); ax.set_ylabel(YLAB[kind])
    hs = method_handles(drawn) + case_key_handles(cmk, cps)
    cap = (Q_CAP + Y_CAP.get(kind, '') + ' Population: ' + (pop_words or POP_WORDS) + f' Points absent from this canvas (no finite '
           f'value): {om}, listed in the run json. ' + AP.arm_caption(ARM))
    return AP._save(fig, path, f'{WHAT[kind]}\n{pop or POP}', hs, ncol=1, cap=cap)


def q_plots(vals, root, run):
    install_legend(); png, om = {}, []
    for kind in Q_KINDS:
        p = q_canvas(vals, kind, os.path.join(out_dir(root, 'png', run), kind, Q_FILE + '.png'))
        png[kind] = [p] if p else []
        for n in ((ARM,) if kind == 'cost_at_equal_error_vs_q' else (AT.BASE, ARM)):
            om += [dict(o, kind=kind, arm=n) for o in series(vals, kind, n)[2]]
    return png, om


# ------------------------------------------------------------------------------------------------ driver
def gen_dirs(work):
    from . import generalisation as G
    return {c['folder']: os.path.join(work, c['folder'], 'csv') for c in G.CASES.values()}


def run(main_tables, gen_work, root, job_id, run_date, run_time, dry_run=False, echo=print, expected=EXPECTED):
    log = []
    def say(s): log.append(s); echo(s)
    from . import generalisation as G
    G.install(); G.arm_specs()                       # the unseen-equation groups get folder words / titles (this process only)
    AT.check_table(); install_legend()
    rn = run_name(run_date, run_time)
    sources = [('main', MAIN_SUB, None, main_tables)] + ([('gen', GEN_SUB, e, d) for e, d in gen_dirs(gen_work).items()] if gen_work else [])
    if set(expected) != {s[0] for s in sources}: raise InputError(f'expected counts {expected} do not match the sources {sorted({s[0] for s in sources})}')
    S, vals, n = [], [], collections.Counter()
    for lab, sub, eq, d in sources:
        src = read_source(d)
        bare = [f'{g}_M{M}' for (g, M), e in src.items() if e['cells'] is None and (lab == 'main' or M != 256)]
        if bare: raise InputError(f'{d}: no compare tables for {bare} (rows-only is accepted for the unseen-equation M 256 groups only)')
        rules = {r.get('scheme_rules') for e in src.values() for r in e['rows'][2] if r.get('scheme_rules')}
        if rules != {RULES}: raise InputError(f'{d}: scheme rules {sorted(rules)} (expected {{{RULES}}})')
        if not any(r.get('arm') == ARM for e in src.values() for r in e['rows'][2]): raise InputError(f'{d}: no row of the arm {ARM}')
        v = cell_values(src, sub, eq); vals += v; n[lab] += sum(1 for x in v if x['selected']); S.append((lab, sub, eq, d, src, v))
    say(f'high_q_plots: arm {ARM} ({AT.folder(ARM)}); job {job_id}; new run folder {rn}')
    say(f'selection: base q >= {Q_MIN}, arm row not rejected regime, cost ratio < 1 (equal error when it has a value, else same Nt)')
    for lab, sub, eq, d, src, v in S:
        say(f'[{sub}{"/" + eq if eq else ""}] inputs (read only) {os.path.abspath(d)}:')
        for gm, e in sorted(src.items()):
            for k in TABLE_KEYS:
                if e[k] is None: say(f'    {gm[0]}_M{gm[1]} {k}: no table (rows-based kinds only for this group)'); continue
                say(f'    {os.path.basename(e[k][0])}  ({len(e[k][2])} rows)')
        for x in v:
            tag = 'SELECTED ' if x['selected'] else 'left out '
            r = f'cost ratio {x["cost_ratio_used"]:.3f} ({x["cost_ratio_used_is"]})' if x['selected'] else x['reason']
            say(f'    {tag} {x["group"]:9s} {x["family"]:4s} M{x["M"]:<5d} Nt{x["Nt"]:<4d} q {x["base_q"]:.3f}  {r}  {x["setting"]}')
    for lab, want in expected.items():
        if n[lab] != want: raise InputError(f'{lab} campaign: {n[lab]} selected cells, expected {want}: refused (consistency check)')
    say(f'selected cells: main {n["main"]}, unseen equations {n["gen"]}; left out {sum(1 for x in vals if not x["selected"])}')
    plan = [out_dir(root, t, rn) for t in ('png', 'csv', 'json', 'log')]
    say('outputs (new folders):'); [say(f'    {p}') for p in plan]
    taken = [p for p in plan if os.path.exists(AP.lp(p))]
    if taken: raise InputError(f'run folder exists already: {taken[0]} (never overwritten: resubmit a minute later)')
    if dry_run: say('high_q_plots: DRY RUN: nothing written'); return 0
    ld = out_dir(root, 'log', rn); rd = os.path.join(ld, 'input_tables_restricted_to_selected_cells')
    for lab, sub, eq, d, src, v in S:
        keep = collections.defaultdict(set)
        for x in v:
            if x['selected']:
                gm = next(g for g in src if g[0] == x['group'] and x['M'] == g[1]); keep[gm].add((x['family'], x['setting'], x['M'], x['Nt']))
        kept = restrict(src, keep, rd)
        say(f'restricted tables {sub}{"/" + eq if eq else ""}: ' + '; '.join(f'{g}_M{M} ' + ','.join(f'{k} {c}' for k, c in t.items()) for (g, M), t in kept.items()))
    D = AP.load(AP.lp(rd))
    conv = next(iter(D['conv']), 'unknown')
    if len(D['conv']) > 1 or D['rules'] != {RULES}: raise InputError(f'restricted tables: cost conventions {sorted(D["conv"])}, rules {sorted(D["rules"])}')
    readme = os.path.join(AT.arm_dir(root, 'png', campaign(), ARM), 'README.txt')
    old = open(AP.lp(readme), 'rb').read() if os.path.isfile(AP.lp(readme)) else None
    st = os.stat(AP.lp(readme)) if old is not None else None
    kinds = AT.kinds_for(ARM)
    exp = AP.expected_kinds(ARM, D, kinds)
    r = AP.do_arm(ARM, D, root, campaign(), rn, job_id, RULES, conv, kinds)
    rc = 0
    if old is not None:               # do_arm rewrites the arm README: the arm folder's existing file is restored byte for byte
        with open(AP.lp(readme), 'wb') as fh: fh.write(old)
        os.utime(AP.lp(readme), ns=(st.st_atime_ns, st.st_mtime_ns))
    elif os.path.isfile(AP.lp(readme)): say(f'note: {readme} did not exist before; written by arm_plots')
    if old is not None and open(AP.lp(readme), 'rb').read() != old: say(f'high_q_plots: ERROR: {readme} changed'); rc = 3
    for k in exp:
        if r['png'].get(k, 0) == 0: say(f'high_q_plots: ERROR: {k} has plottable data but 0 PNG'); rc = 3
    for k in kinds:                   # this job's scope is fixed: every kind of the arm folder must be drawn (mock run 25 Oct:
        if r['png'].get(k, 0) == 0:   # an older arm_plots found no compare tables and the job still said OK)
            say(f'high_q_plots: ERROR: kind {k} of the arm folder got 0 PNG'); rc = 3
    png, om = q_plots(vals, root, rn)
    for k in Q_KINDS:
        if not png[k]: say(f'high_q_plots: ERROR: {k}: 0 PNG'); rc = 3
    cd, jd = out_dir(root, 'csv', rn), out_dir(root, 'json', rn)
    csvp = AP._write_csv(os.path.join(cd, 'high_q_cells_selection.csv'), vals)
    left = [dict(cell_id(x), reason=x['reason']) for x in vals if not x['selected']]
    AP._write_text(os.path.join(jd, 'cells_left_out.json'), json.dumps(dict(
        note='high-q cells (base q >= 0.4) NOT in this run folder, with the reason; then the selected cells absent from a vs-q canvas',
        left_out_of_selection=left, not_on_vs_q_canvas=om), indent=1))
    AP._write_text(os.path.join(jd, 'selection.json'), json.dumps(dict(
        arm=ARM, rule='base q_map >= 0.4 AND arm row not rejected regime AND cost ratio < 1 (cost at equal error when it has a value, '
                      'else cost at the same Nt); equal error = evaluate._cost_at on the base ladder (stable non-rejected rungs of the '
                      'same family/setting/M), no extrapolation', counts=dict(n),
        sources={f'{s}/{e or ""}': os.path.abspath(d) for _, s, e, d, _, _ in S}), indent=1))
    qp = [p for ps in png.values() for p in ps]
    mp = AT.manifest_path(root, campaign(), ARM, job_id, rn)
    doc = json.load(open(AP.lp(mp), encoding='utf-8'))
    pk = dict(doc.get('png_by_kind', {})); pk.update({k: len(v) for k, v in png.items()})
    doc.update(png_by_kind=pk, png_total=sum(pk.values()), files=sorted(set(doc.get('files', [])) | {os.path.abspath(p) for p in qp + [csvp]}),
               selection=dict(n))
    AP._write_text(mp, json.dumps(doc, indent=1))
    out = ['OUTPUTS:']
    for t in ('png', 'csv', 'json', 'log'): out.append(f'  {out_dir(root, t, rn)}')
    for k, c in sorted(pk.items()): out.append(f'    {k:42s} {c:4d} PNG')
    out.append(f'  TOTAL PNG: {sum(pk.values())}')
    out.append(f'  left out: {len(left)} high-q cells; {len(om)} (cell, kind) entries absent from a vs-q canvas -> {os.path.join(jd, "cells_left_out.json")}')
    out.append('ALL HIGH-Q PLOTS OK' if rc == 0 else f'FAILED (exit {rc})')
    for s in out: say(s)
    AP._write_text(os.path.join(ld, 'high_q_plots.log'), '\n'.join(log) + '\n')
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--main-tables', required=True, help='the main job full_T_runs_raw/csv folder')
    ap.add_argument('--gen-work', required=True, help='the generalisation raw work run folder (holds <equation>/csv)')
    ap.add_argument('--root', required=True); ap.add_argument('--job-id', required=True)
    now = datetime.datetime.now(datetime.timezone.utc)
    ap.add_argument('--run-date', default=now.strftime('%Y-%m-%d')); ap.add_argument('--run-time', default=now.strftime('%H%M'))
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    try:
        return run(a.main_tables, a.gen_work, a.root, a.job_id, a.run_date, a.run_time, a.dry_run)
    except (InputError, AP.InputError, AT.TreeError) as e:
        print(f'high_q_plots: ERROR: {e}', file=sys.stderr, flush=True); return 2


if __name__ == '__main__':
    sys.exit(main())
