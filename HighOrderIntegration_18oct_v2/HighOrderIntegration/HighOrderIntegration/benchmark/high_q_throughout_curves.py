"""benchmark/high_q_throughout_curves.py -- PLOTS ONLY (Sanaa, 26 Oct 2026): the high-q-throughout campaign (job 1904083, 7 cases,
arms base_picard_no_net + inloop_net_Dk_stop_gate_q0p2, rules g6_20261023) drawn as the high-q CURVES set. Nothing is simulated or
re-priced; the saved tables are read only. This ONE job supersedes the plots-only rerun bundle (it also draws every old kind).

Population: EVERY rung of every case (the whole ladder is the case; no high-q selection). Points are coloured by the MEASURED base q
(plain-Picard q_map of the rung at that Nt). Rungs in the rejected regime (either arm) are marked with a cross, kept off the curves
and the fits, and listed (json). No comparator exists for these cases: the comparator kinds are skipped and listed.
Per case, per arm (R/{png,csv,json}/<MODEL>/high_q_throughout_test_cases/<case>/<arm folder>/<run>/<kind>/<group>/<setting>.png):
  in-loop arm: cost_vs_error_vs_base, passes_per_step_vs_base (curves over all rungs, points coloured by measured q) +
               net_calls_per_step, fallbacks_vs_base, cost_breakdown (arm_plots) + order_of_accuracy_vs_base,
               largest_stable_step_vs_base (generalisation.extra_kinds)
  base arm   : order_of_accuracy_base_only, largest_stable_step_base_only, cost_vs_error_base_only, passes_per_step_base_only
Across the cases (R/{png,csv,json,log}/<MODEL>/high_q_throughout_test_cases/all_cases_vs_q/<run>/<kind>/all_rungs_all_cases.png):
  passes_per_step_vs_q, cost_at_equal_error_vs_q (fits: high_q_vs_q), fallbacks_vs_q, cost_vs_error_vs_base (per-rung pairs)
<run> = run_<UTC date>_<HHMM>_rules_g6_20261023_all_rungs_curves (new; never overwritten). The side-by-side csv folder of the run
gets the ownership stamp written_by_job.txt (high_q_throughout.STAMP, commit 0573782a's convention).
  python -m HighOrderIntegration.benchmark.high_q_throughout_curves --raw WR --root R --job-id J --run-date D --run-time HHMM [--dry-run]
  (WR = csv/<MODEL>/high_q_throughout_test_cases/all_cases_stop_trace_and_raw_runs/<run of job 1904083>, holding <case>/csv/)
Exit 0 ok; 2 inputs; 3 a kind wrote 0 PNG."""
import os, sys, csv, json, math, argparse, collections, datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from . import arm_tree as AT
from . import arm_plots as AP
from . import high_q_plots as H
from . import high_q_vs_q as VQ
from . import high_q_cost_error as CE
from . import high_q_throughout as HQT
from . import main_plots_v3 as MP
from . import gm_style as GM

ARM, RULES = H.ARM, HQT.RULES
RUN_SUFFIX = 'all_rungs_curves'
CROSS = 'all_cases_vs_q'
CROSS_FILE = 'all_rungs_all_cases'
Q_CASE_KINDS = ('cost_vs_error_vs_base', 'passes_per_step_vs_base')            # drawn here (points coloured by measured q)
COMPARATOR_KINDS = ('cost_vs_error_vs_comparators', 'order_of_accuracy_vs_comparators', 'cost_vs_M_at_equal_error_vs_comparators',
                    'largest_stable_step_vs_comparators')
POP = r'all tested time steps of the 7 high-$q$-throughout cases'
POP_WORDS = ('ALL TESTED TIME STEPS (the main comparison): every run (case, M, dt = T / N_t) of the 7 high-q-throughout cases, '
             'both HERM and HERMES stable and outside the rejected regime; rejected-regime runs are crossed and kept off the fits.')
QLAB = GM.Q_HERM
QBAR = r'$q_{\mathrm{HERM}}$ at this $\Delta t$'
CMAP = 'viridis'
f = AP.f


class InputError(ValueError):
    pass


def run_name(run_date, run_time): return AT.run_folder(run_date, RULES, run_time) + '_' + RUN_SUFFIX
def cross_campaign(): return HQT.campaign_path(CROSS)
def cross_dir(root, typ, run): return os.path.join(os.path.abspath(root), typ, *cross_campaign().split('/'), run)


def _rej(r): return AP.tb(r.get('rejected_regime'))


# ------------------------------------------------------------------------------------------------ inputs
def read_case(raw, case):
    d = os.path.join(raw, case, 'csv')
    if not os.path.isdir(AP.lp(d)): raise InputError(f'{d}: no tables folder for case {case}')
    D = AP.load(AP.lp(d))
    if D['rules'] != {RULES}: raise InputError(f'{d}: scheme rules {sorted(D["rules"])} (expected {{{RULES}}})')
    if len(D['conv']) != 1: raise InputError(f'{d}: cost conventions {sorted(D["conv"])}')
    if set(D['arms']) != {AT.BASE, ARM}: raise InputError(f'{d}: arms {sorted(D["arms"])} (expected base + {ARM})')
    comp = [r for e in D['stems'].values() for r in e['cells'] if r.get('kind') == 'comparator']
    if comp: raise InputError(f'{d}: {len(comp)} comparator rows: this job assumes none (comparator kinds are skipped)')
    return d, D


def rung_values(case, D):
    """one dict per (group, M, setting, Nt) with a base row: base + arm values in high_q_plots.cell_values' keys (selected = both
    rows stable and not rejected), the base cost at the arm's error (high_q_plots.equal_error_parts on base's own ladder)"""
    out = []
    for (g, M), e in sorted(D['stems'].items()):
        by = collections.defaultdict(dict)
        for r in e['rows']: by[(r.get('family'), r.get('setting'), H.ipart(r.get('Nt')))][r.get('arm')] = r
        for (fam, st, Nt), arms in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
            b, a = arms.get(AT.BASE), arms.get(ARM)
            if b is None: continue
            v = dict(source=HQT.CAMPAIGN, equation=case, group=g, family=fam, setting=st, M=M, Nt=Nt, base_q=f(b.get('q_map')),
                     base_rejected_regime=_rej(b), base_passes_per_step=f(b.get('passes_per_step')), base_fallbacks=f(b.get('nsubfb')),
                     base_nsteps=f(b.get('nsteps')), base_err=f(b.get('err')), base_Cmeas=f(b.get('Cmeas')))
            if a is None: out.append(dict(v, selected=False, reason='no row of the arm')); continue
            lad = [r for r in e['rows'] if r.get('arm') == AT.BASE and (r.get('family'), r.get('setting')) == (fam, st) and AP._ok(r)]
            (eq, bce), status = H.equal_error_parts(lad, a)
            why = ('arm rung in the rejected regime' if _rej(a) else 'base rung in the rejected regime' if _rej(b) else
                   'arm rung unstable' if not AP.tb(a.get('stable')) else 'base rung unstable' if not AP.tb(b.get('stable')) else
                   'base q not finite' if not math.isfinite(v['base_q']) else '')
            out.append(dict(v, arm_rejected_regime=_rej(a), passes_per_step=f(a.get('passes_per_step')), fallbacks=f(a.get('nsubfb')), nsteps=f(a.get('nsteps')),
                            err=f(a.get('err')), Cmeas=f(a.get('Cmeas')), arm_q=f(a.get('q_map')),
                            cost_ratio_same_Nt=(f(a.get('Cmeas')) / v['base_Cmeas'] if v['base_Cmeas'] > 0 else math.nan),
                            cost_ratio_equal_error=eq, base_cost_at_arm_error=bce, equal_error_status=status,
                            selected=not why, reason=why))
    return out


# ------------------------------------------------------------------------------------------------ per-case curves coloured by q
def q_case_kinds(D, root, campaign, run):
    """cost_vs_error_vs_base / passes_per_step_vs_base of the in-loop arm: arm + base curves over every stable non-rejected rung
    (arm_plots._pts), markers filled by the measured base q at that Nt (colour bar), rejected-regime rungs crossed off the curve.
    {kind: [png]}"""
    AP._ARM[0] = ARM; out = collections.defaultdict(list)
    norm = matplotlib.colors.Normalize(0.0, 1.0); cmap = plt.get_cmap(CMAP)
    spec = {'cost_vs_error_vs_base': ('err', AP.cost_of), 'passes_per_step_vs_base': ('dt', lambda r: f(r.get('passes_per_step')))}
    for (g, M), e in sorted(D['stems'].items()):
        gw = AT.group_words(g, M)
        for (fam, st), arms in sorted(AP._by_setting(e['rows'], 'arm').items()):
            qb = {H.ipart(r.get('Nt')): f(r.get('q_map')) for r in arms.get(AT.BASE, [])}
            stem, params = AP.setting_info(fam, st)
            for kind, (xk, yfn) in spec.items():
                if not AP._pts(arms.get(ARM, []), xk, yfn)[0]: continue
                fig, ax = AP._single(6.4, 6.6); hs = []; rej = False; xs_all = []; ys_all = []; fbs = False
                for n in (ARM, AT.BASE):
                    rs = arms.get(n, [])
                    xs, ys = AP._pts(rs, xk, yfn)
                    if xs:
                        AP._line(ax, xs, ys, n, marker='none'); hs.append(AP._proxy(n)); xs_all += xs; ys_all += ys
                        okr = sorted([r for r in rs if AP._ok(r) and f(r.get(xk)) > 0 and yfn(r) > 0], key=lambda r: f(r.get(xk)))
                        ax.scatter([f(r.get(xk)) for r in okr], [yfn(r) for r in okr], c=[qb.get(H.ipart(r.get('Nt')), math.nan) for r in okr],
                                   cmap=cmap, norm=norm, s=42 if n == ARM else 34, marker=GM.style(AP.shown(n))['marker'], edgecolors=AP.color_of(n),
                                   linewidths=1.2, zorder=6, label=n + ' | q')
                        fbr = [r for r in okr if f(r.get('nsubfb')) > 0]
                        if fbr:
                            kw = GM.status_marker(AP.shown(n), GM.STATUS_FALLBACK, ms=9.0); kw.update(mfcalt='none')
                            ax.plot([f(r.get(xk)) for r in fbr], [yfn(r) for r in fbr], zorder=7, label=n + ' | fallback', **kw); fbs = True
                    bad = [r for r in rs if AP.tb(r.get('stable')) and _rej(r) and f(r.get(xk)) > 0 and yfn(r) > 0]
                    if bad:
                        ax.plot([f(r.get(xk)) for r in bad], [yfn(r) for r in bad], zorder=7, label=n + ' | rejected',
                                **GM.status_marker(AP.shown(n), GM.STATUS_REJECTED)); rej = True
                        xs_all += [f(r.get(xk)) for r in bad]; ys_all += [yfn(r) for r in bad]
                if kind == 'cost_vs_error_vs_base':
                    MP.square_log(ax); ax.set_xlabel(GM.ERR_T); ax.set_ylabel(GM.WORK_SHORT); ax.invert_xaxis()
                    AP.round_log_ticks(ax, xs_all, 'x'); AP.round_log_ticks(ax, ys_all, 'y')
                else:
                    ax.set_xscale('log'); AP.round_log_ticks(ax, xs_all, 'x'); ax.set_box_aspect(1)
                    ax.grid(True, which='major', lw=0.3, alpha=0.5); ax.set_xlabel(GM.DT); ax.set_ylabel(AP.ROW_KINDS[kind][1])
                sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap); cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
                cb.set_label(QBAR, fontsize=8); cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
                hs += GM.status_proxies(({GM.STATUS_REJECTED} if rej else set()) | ({GM.STATUS_FALLBACK} if fbs else set()))
                cap = ((AP._caps(kind) if kind == 'cost_vs_error_vs_base' else (AP.CAP_ROWS[kind] + ' ' + AP.CAP_STATUS + ' ' + AP.arm_caption(ARM)))
                       + ' Marker fill = ' + GM.Q_HERM_WORDS + ' (colour bar); marker edge and shape = the method.')
                out[kind].append(AP._save(fig, AP._png(root, campaign, ARM, kind, run, gw, stem), GM.header(AP.TITLE[kind], fam, params, M), hs, cap=cap))
    return out


def rejected_rungs(case, D):
    return [dict(case=case, group=g, M=M, family=r.get('family'), setting=r.get('setting'), Nt=H.ipart(r.get('Nt')), arm=r.get('arm'),
                 stable=AP.tb(r.get('stable')), reason=r.get('reason', ''))
            for (g, M), e in sorted(D['stems'].items()) for r in e['rows'] if _rej(r)]


# ------------------------------------------------------------------------------------------------ driver
def run(raw, root, job_id, run_date, run_time, dry_run=False, echo=print, cases=None):
    log = []
    def say(s): log.append(s); echo(s)
    HQT.install(); AT.check_table(); H.install_legend()
    rn = run_name(run_date, run_time); cases = list(cases or HQT.case_folders())
    say(f'high_q_throughout_curves: arms base + {ARM}; job {job_id}; new run folder {rn}; raw tables (read only) {os.path.abspath(raw)}')
    data, vals, rejs = {}, [], []
    for c in cases:
        d, D = read_case(raw, c); data[c] = D; v = rung_values(c, D); vals += v; rejs += rejected_rungs(c, D)
        say(f'  case {c}: (group, M) {sorted(D["stems"])}; {sum(len(e["rows"]) for e in D["stems"].values())} rows; '
            f'{sum(1 for x in v if x["selected"])} of {len(v)} rungs on the vs-q canvases; tables {d}')
        for x in v:
            if not x['selected']: say(f'      not on the vs-q canvases: {x["group"]} M{x["M"]} Nt{x["Nt"]}: {x["reason"]}')
    for r in rejs: say(f'  rejected regime: {r["case"]} {r["group"]} M{r["M"]} Nt{r["Nt"]} arm {r["arm"]} (crossed, not fitted)')
    plan = [AT.arm_dir(root, t, HQT.campaign_path(c), k, rn) for c in cases for k in (AT.BASE, ARM) for t in ('png', 'csv', 'json')]
    plan += [AT.arm_dir(root, 'csv', HQT.campaign_path(c), AT.ALL_ARMS, rn) for c in cases]
    plan += [cross_dir(root, t, rn) for t in ('png', 'csv', 'json', 'log')]
    say(f'outputs (new folders, {len(plan)}): per case per arm png/csv/json + side-by-side csv, and the cross-case folders:')
    for p in plan[-4:]: say(f'    {p}')
    taken = [p for p in plan if os.path.exists(AP.lp(p))]
    if taken: raise InputError(f'run folder exists already: {taken[0]} (never overwritten: resubmit a minute later)')
    say('comparator kinds skipped (no comparator rows in this campaign): ' + ', '.join(COMPARATOR_KINDS))
    if dry_run: say('high_q_throughout_curves: DRY RUN: nothing written'); return 0
    from . import generalisation as G
    pk = collections.defaultdict(collections.Counter); rc = 0; skipped = []
    for c in cases:
        D = data[c]; campaign = HQT.campaign_path(c); conv = next(iter(D['conv']))
        kinds = [k for k in G.VS_BASE_KINDS if k not in Q_CASE_KINDS]
        r = AP.do_arm(ARM, D, root, campaign, rn, job_id, RULES, conv, kinds)
        pk[(c, ARM)].update({k: v for k, v in r['png'].items() if v})
        for k, ps in q_case_kinds(D, root, campaign, rn).items(): pk[(c, ARM)][k] += len(ps)
        AP.do_arm(AT.BASE, D, root, campaign, rn, job_id, RULES, conv, kinds=['none'])
        for k in (ARM, AT.BASE):
            for kd, ps in G.extra_kinds(k, D, root, campaign, rn).items(): pk[(c, k)][kd] += len(ps)
            rd = os.path.join(AT.arm_dir(root, 'png', campaign, k), 'README.txt')
            with open(AP.lp(rd), 'a', encoding='utf-8', newline='\n') as fh: fh.write(HQT.NOTE + '\n')
            mp = AT.manifest_path(root, campaign, k, job_id, rn)
            doc = json.load(open(AP.lp(mp), encoding='utf-8'))
            doc.update(png_by_kind=dict(pk[(c, k)]), png_total=sum(pk[(c, k)].values()), note=HQT.NOTE, run_suffix=RUN_SUFFIX)
            AP._write_text(mp, json.dumps(doc, indent=1))
        AP.all_arms_tables(D, root, campaign, rn)
        sb = AT.arm_dir(root, 'csv', campaign, AT.ALL_ARMS, rn)
        AP._write_text(os.path.join(sb, HQT.STAMP), f'{job_id} high_q_throughout_curves {rn}\n')
        skipped += [dict(case=c, kind=k, reason='no comparator rows in this campaign') for k in COMPARATOR_KINDS]
        for k, need in ((ARM, ('cost_vs_error_vs_base', 'passes_per_step_vs_base', 'net_calls_per_step', 'fallbacks_vs_base', 'cost_breakdown',
                               'order_of_accuracy_vs_base', 'largest_stable_step_vs_base')),
                        (AT.BASE, ('order_of_accuracy_base_only', 'largest_stable_step_base_only', 'cost_vs_error_base_only', 'passes_per_step_base_only'))):
            for kd in need:
                if pk[(c, k)].get(kd, 0) == 0: say(f'high_q_throughout_curves: ERROR: case {c} arm {AT.folder(k)} kind {kd}: 0 PNG'); rc = 3
    pd = cross_dir(root, 'png', rn); fits = {}; om = []
    lo = min([x['base_q'] for x in vals if x['selected']] + [0.4])
    kw = dict(pop=POP, xlim=(max(0.0, math.floor(lo * 10) / 10 - 0.02), 1.0), qlab=QLAB, pop_words=POP_WORDS)
    marked = [(ARM, x['base_q'], x.get('passes_per_step'), x) for x in vals if x.get('arm_rejected_regime')]
    marked += [(AT.BASE, x['base_q'], x['base_passes_per_step'], x) for x in vals if x.get('base_rejected_regime')]
    cx = collections.Counter()
    p, ft = VQ.passes_vs_q_canvas(vals, os.path.join(pd, 'passes_per_step_vs_q', CROSS_FILE + '.png'), marked=marked, **kw)
    fits['passes_per_step_vs_q'] = ft; cx['passes_per_step_vs_q'] = int(bool(p))
    p, ft, lo_ = VQ.cost_equal_error_vs_q_canvas(vals, os.path.join(pd, 'cost_at_equal_error_vs_q', CROSS_FILE + '.png'), **kw)
    fits['cost_at_equal_error_vs_q'] = ft; cx['cost_at_equal_error_vs_q'] = int(bool(p)); om += [dict(o, kind='cost_at_equal_error_vs_q') for o in lo_]
    p = H.q_canvas(vals, 'fallbacks_vs_q', os.path.join(pd, 'fallbacks_vs_q', CROSS_FILE + '.png'), **kw); cx['fallbacks_vs_q'] = int(bool(p))
    p, lo_ = CE.pairs_canvas(vals, os.path.join(pd, 'cost_vs_error_vs_base', CROSS_FILE + '.png'),
                             what='Work' + GM.DASH + 'precision of every tested run, HERM and HERMES', pop=POP, pop_words=POP_WORDS)
    cx['cost_vs_error_vs_base'] = int(bool(p)); om += [dict(o, kind='cost_vs_error_vs_base') for o in lo_]
    for k, n in cx.items():
        if not n: say(f'high_q_throughout_curves: ERROR: cross-case kind {k}: 0 PNG'); rc = 3
    cd, jd = cross_dir(root, 'csv', rn), cross_dir(root, 'json', rn)
    AP._write_csv(os.path.join(cd, 'rungs_all_cases.csv'), vals)
    AP._write_text(os.path.join(jd, 'fits_vs_q.json'), json.dumps(dict(
        note='least squares of log(y) on log(1/(1-q)) over every stable, non-rejected rung of the 7 cases (x = measured base q_map), '
             'drawn over the data range only; cost canvas: both costs divided by base C_meas at the same Nt (arm / base = '
             'C_arm / C_base(e_arm), the equal-error cost ratio); rejected-regime rungs crossed, not fitted', fits=fits), indent=1, default=str))
    AP._write_text(os.path.join(jd, 'rejected_regime_rungs.json'), json.dumps(dict(note='crossed on the canvases, kept off curves and fits', rungs=rejs), indent=1))
    AP._write_text(os.path.join(jd, 'skipped_comparators.json'), json.dumps(dict(note='no comparator rows exist for these cases: every '
                                                                                   'comparator kind is skipped', n=len(skipped), skipped=skipped), indent=1))
    AP._write_text(os.path.join(jd, 'rungs_not_on_vs_q_canvases.json'), json.dumps(dict(
        not_selected=[dict(H.cell_id(x), reason=x['reason']) for x in vals if not x['selected']], absent_from_a_canvas=om), indent=1, default=str))
    tot = sum(sum(c.values()) for c in pk.values()) + sum(cx.values())
    AP._write_text(os.path.join(jd, f'outputs_{job_id}.json'), json.dumps(dict(run=rn, job_id=str(job_id), png_total=tot,
        cross_case=dict(cx), per_case={f'{c}/{AT.folder(k)}': dict(v) for (c, k), v in pk.items()}), indent=1))
    out = ['OUTPUTS:', f'  cross-case: {pd}']
    for k, n in sorted(cx.items()): out.append(f'    {k:42s} {n:4d} PNG')
    for (c, k), v in sorted(pk.items()):
        out.append(f'  {c}/{AT.folder(k)}: {sum(v.values())} PNG  ' + ' '.join(f'{kd} {n}' for kd, n in sorted(v.items())))
        out.append(f'    {AT.arm_dir(root, "png", HQT.campaign_path(c), k, rn)}')
    out.append(f'  TOTAL PNG: {tot}')
    out.append(f'  rejected-regime rungs (crossed, not fitted): {len(rejs)}; comparator kinds skipped: {len(skipped)} -> {jd}')
    out.append('ALL HIGH-Q THROUGHOUT CURVES OK' if rc == 0 else f'FAILED (exit {rc})')
    for s in out: say(s)
    AP._write_text(os.path.join(cross_dir(root, 'log', rn), 'high_q_throughout_curves.log'), '\n'.join(log) + '\n')
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--raw', required=True, help='the raw run folder of job 1904083 (holds <case>/csv)')
    ap.add_argument('--root', required=True); ap.add_argument('--job-id', required=True)
    now = datetime.datetime.now(datetime.timezone.utc)
    ap.add_argument('--run-date', default=now.strftime('%Y-%m-%d')); ap.add_argument('--run-time', default=now.strftime('%H%M'))
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    try:
        return run(a.raw, a.root, a.job_id, a.run_date, a.run_time, a.dry_run)
    except (InputError, H.InputError, AP.InputError, AT.TreeError) as e:
        print(f'high_q_throughout_curves: ERROR: {e}', file=sys.stderr, flush=True); return 2


if __name__ == '__main__':
    sys.exit(main())
