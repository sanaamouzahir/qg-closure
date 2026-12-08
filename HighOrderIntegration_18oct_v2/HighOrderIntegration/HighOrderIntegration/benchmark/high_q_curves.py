"""benchmark/high_q_curves.py -- PLOTS ONLY (Sanaa, 26 Oct 2026): the gated arm (in-loop net n2_v3_loop1, stop on |D_k|, net called
only when q_Phi > 0.2; arm key N2loop_Drate_gate20) of the g6 runs on the high-q CASES, drawn as CURVES over ALL Nt rungs.
Replaces the points-only canvases of high_q_plots.py ("they only show points, not curves": a high-q cell is often 1-2 rungs).
Nothing is simulated, re-priced or re-fitted except the drawn trend curves of the two vs-q canvases (high_q_vs_q.fit_curve).

Selection: IDENTICAL to high_q_plots (cell_values; base q >= 0.4, arm row not rejected regime, arm cheaper than base; main 16,
unseen equations 14). A CASE = one (family, setting, M) ladder holding >= 1 selected cell; every per-case canvas uses ALL its rungs
(stable, non-rejected). Kinds:
  passes_per_step_vs_q        cross-cell: base + arm clouds of the selected cells + fitted power law in 1/(1-q) (high_q_vs_q)
  cost_at_equal_error_vs_q    cross-cell: C_base(e_arm)/C_base(Nt) and C_arm/C_base(Nt) + fits (high_q_vs_q; their quotient is the
                              equal-error ratio; C_base(e) = evaluate._cost_at via high_q_plots.base_cost_at_error)
  fallbacks_vs_q              cross-cell, unchanged (high_q_plots.q_canvas)
  cost_vs_error_vs_base       per case (all rungs, arm + base; rows-only groups from the rows table, high_q_cost_error) AND the
                              cross-cell canvas of every selected cell's (error, cost) pair (high_q_cost_error.pairs_canvas)
  order_of_accuracy_vs_comparators, cost_vs_error_vs_comparators   per case, the arm + comparators (NO base)
  cost_vs_M_at_equal_error_vs_comparators   per (test group, family, setting) over EVERY M in the main tables, arm only
  passes_per_step_vs_base, fallbacks_vs_base, net_calls_per_step, cost_breakdown, largest_stable_step_vs_comparators: per case,
                              all rungs (arm_plots, unchanged)
Unseen equations have no comparator rows: their vs-comparators kinds are SKIPPED (listed in skipped_comparators.json).
Output: ONE new run folder inside the arm's existing folder (old run folders and the arm README.txt never touched; R = testing dir):
  R/{png,csv,json,log}/<MODEL>/full_T_test_groups_1_and_5/inloop_net_Dk_stop_gate_q0p2/
      run_<UTC date>_<HHMM>_rules_g6_20261023_high_q_cases_all_rungs_curves/<kind>/<group>/<setting>.png
      cross-cell canvases: <kind>/selected_high_q_cells_both_campaigns.png
  python -m HighOrderIntegration.benchmark.high_q_curves --main-tables D --gen-work W --root R --job-id J --run-date D --run-time HHMM [--dry-run]
Exit 0 ok; 2 inputs (missing table, selection count differs from 16 / 14, existing run folder); 3 a kind wrote 0 PNG, or the arm
README changed."""
import os, sys, csv, json, math, argparse, collections, datetime
import matplotlib
matplotlib.use('Agg')
from . import arm_tree as AT
from . import arm_plots as AP
from . import high_q_plots as H
from . import high_q_vs_q as VQ
from . import high_q_cost_error as CE

ARM, RULES, Q_MIN, EXPECTED = H.ARM, H.RULES, H.Q_MIN, H.EXPECTED
RUN_SUFFIX = 'high_q_cases_all_rungs_curves'
X_FILE = H.Q_FILE                                 # selected_high_q_cells_both_campaigns
X_KINDS = ('passes_per_step_vs_q', 'cost_at_equal_error_vs_q', 'fallbacks_vs_q')
NO_BASE = ('cost_vs_error_vs_comparators', 'order_of_accuracy_vs_comparators', 'cost_vs_M_at_equal_error_vs_comparators')
f, ipart, cell_key, InputError = H.f, H.ipart, H.cell_key, H.InputError


def campaign(): return H.campaign()
def run_name(run_date, run_time): return AT.run_folder(run_date, RULES, run_time) + '_' + RUN_SUFFIX
def out_dir(root, typ, run): return H.out_dir(root, typ, run)


def write_table(dst, p, fields, rows):
    q = os.path.join(dst, os.path.basename(p))
    if os.path.exists(AP.lp(q)): raise InputError(f'{q}: written twice (two sources share a table name): refused')
    with open(AP.lp(os.path.join(dst, os.path.basename(p))), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval=''); w.writeheader(); w.writerows(rows)
    return len(rows)


def restrict_cases(src, cases, dst):
    """the tables restricted to the CASES of this source: every rung of each (family, setting, M) holding a selected cell; rows =
    base + arm, cells = base + arm + every non-arm (comparator) row, order / stability = base + arm + comparators, equal_error =
    base + arm. {(g, M): {table: n}}"""
    os.makedirs(AP.lp(dst), exist_ok=True); kept = {}
    for gm, e in src.items():
        sets = cases.get(gm)
        if not sets: continue
        kept[gm] = {}
        for k in H.TABLE_KEYS:
            if e[k] is None: continue
            p, fields, rows = e[k]; inset = lambda r: (r.get('family'), r.get('setting')) in sets
            if k == 'rows': sel = [r for r in rows if inset(r) and r.get('arm') in (AT.BASE, ARM)]
            elif k == 'cells': sel = [r for r in rows if inset(r) and (r.get('method') in (AT.BASE, ARM) if r.get('kind') == 'v3_arm' else True)]
            elif k == 'equal_error': sel = [r for r in rows if inset(r) and r.get('arm') in (AT.BASE, ARM)]
            else: sel = [r for r in rows if inset(r) and r.get('method') in (AT.BASE, ARM) + tuple(AP.COMPARATORS)]
            kept[gm][k] = write_table(dst, p, fields, sel)
    return kept


def wide_key(g, fam, st): return (AT.group_words(g), fam, AP.setting_info(fam, st)[0])


def restrict_all_M(src, keys, dst):
    """cost vs M: the compare tables of the main campaign restricted to the (test group over every M, family, setting) of the cases,
    at EVERY M (equal_error: the arm's rows; cells: the arm + comparators, for arm_plots.ee_cases' stored-cost fallback). rows are
    not written (cost_vs_M reads the compare tables only). {(g, M): {table: n}}"""
    os.makedirs(AP.lp(dst), exist_ok=True); kept = {}
    for (g, M), e in src.items():
        if e['cells'] is None: continue
        ink = lambda r: wide_key(g, r.get('family'), r.get('setting')) in keys
        sel = {'cells': [r for r in e['cells'][2] if ink(r) and (r.get('method') == ARM if r.get('kind') == 'v3_arm' else True)],
               'equal_error': [r for r in e['equal_error'][2] if ink(r) and r.get('arm') == ARM],
               'order': [r for r in e['order'][2] if ink(r) and r.get('method') in (ARM,) + tuple(AP.COMPARATORS)],
               'stability': [r for r in e['stability'][2] if ink(r) and r.get('method') in (ARM,) + tuple(AP.COMPARATORS)]}
        if not sel['equal_error']: continue
        kept[(g, M)] = {k: write_table(dst, e[k][0], e[k][1], v) for k, v in sel.items()}
    return kept


def gen_cases_by_group(S):
    """{(source, equation, g, M): {(family, setting)}} of the selected cells"""
    out = collections.defaultdict(set)
    for lab, sub, eq, d, src, v in S:
        for x in v:
            if x['selected']:
                gm = next(g for g in src if g[0] == x['group'] and g[1] == x['M']); out[(lab, eq, gm)].add((x['family'], x['setting']))
    return out


def run(main_tables, gen_work, root, job_id, run_date, run_time, dry_run=False, echo=print, expected=EXPECTED):
    log = []
    def say(s): log.append(s); echo(s)
    from . import generalisation as G
    G.install(); G.arm_specs()
    AT.check_table(); H.install_legend()
    rn = run_name(run_date, run_time)
    sources = [('main', H.MAIN_SUB, None, main_tables)] + ([('gen', H.GEN_SUB, e, d) for e, d in H.gen_dirs(gen_work).items()] if gen_work else [])
    if set(expected) != {s[0] for s in sources}: raise InputError(f'expected counts {expected} do not match the sources {sorted({s[0] for s in sources})}')
    S, vals, n = [], [], collections.Counter()
    for lab, sub, eq, d in sources:
        src = H.read_source(d)
        bare = [f'{g}_M{M}' for (g, M), e in src.items() if e['cells'] is None and (lab == 'main' or M != 256)]
        if bare: raise InputError(f'{d}: no compare tables for {bare} (rows-only is accepted for the unseen-equation M 256 groups only)')
        rules = {r.get('scheme_rules') for e in src.values() for r in e['rows'][2] if r.get('scheme_rules')}
        if rules != {RULES}: raise InputError(f'{d}: scheme rules {sorted(rules)} (expected {{{RULES}}})')
        if not any(r.get('arm') == ARM for e in src.values() for r in e['rows'][2]): raise InputError(f'{d}: no row of the arm {ARM}')
        v = H.cell_values(src, sub, eq); vals += v; n[lab] += sum(1 for x in v if x['selected']); S.append((lab, sub, eq, d, src, v))
    cases = gen_cases_by_group(S)
    say(f'high_q_curves: arm {ARM} ({AT.folder(ARM)}); job {job_id}; new run folder {rn}')
    say(f'selection (as high_q_plots): base q >= {Q_MIN}, arm row not rejected regime, cost ratio < 1 (equal error when it has a value, else same Nt)')
    say('a CASE = one (family, setting, M) ladder holding >= 1 selected cell; every per-case curve uses ALL its stable, non-rejected rungs')
    for lab, sub, eq, d, src, v in S:
        say(f'[{sub}{"/" + eq if eq else ""}] inputs (read only) {os.path.abspath(d)}:')
        for gm, e in sorted(src.items()):
            for k in H.TABLE_KEYS:
                if e[k] is None: say(f'    {gm[0]}_M{gm[1]} {k}: no table (rows-based kinds only for this group)'); continue
                say(f'    {os.path.basename(e[k][0])}  ({len(e[k][2])} rows)')
        for x in v:
            tag = 'SELECTED ' if x['selected'] else 'left out '
            r = f'cost ratio {x["cost_ratio_used"]:.3f} ({x["cost_ratio_used_is"]})' if x['selected'] else x['reason']
            say(f'    {tag} {x["group"]:9s} {x["family"]:4s} M{x["M"]:<5d} Nt{x["Nt"]:<4d} q {x["base_q"]:.3f}  {r}  {x["setting"]}')
    for lab, want in expected.items():
        if n[lab] != want: raise InputError(f'{lab} campaign: {n[lab]} selected cells, expected {want}: refused (consistency check)')
    say(f'selected cells: main {n["main"]}, unseen equations {n["gen"]}; left out {sum(1 for x in vals if not x["selected"])}')
    say(f'cases (all rungs drawn): {sum(len(s) for s in cases.values())}')
    for (lab, eq, gm), sets in sorted(cases.items(), key=lambda t: (t[0][0], t[0][1] or '', t[0][2])):
        src = next(s[4] for s in S if s[0] == lab and s[2] == eq)
        for fam, st in sorted(sets):
            nr = sum(1 for r in src[gm]['rows'][2] if (r.get('family'), r.get('setting')) == (fam, st) and r.get('arm') == ARM and AP._ok(r))
            say(f'    case {gm[0]}_M{gm[1]} {fam} {AP.setting_info(fam, st)[0]}: {nr} stable non-rejected rungs of the arm')
    plan = [out_dir(root, t, rn) for t in ('png', 'csv', 'json', 'log')]
    say('outputs (new folders):'); [say(f'    {p}') for p in plan]
    taken = [p for p in plan if os.path.exists(AP.lp(p))]
    if taken: raise InputError(f'run folder exists already: {taken[0]} (never overwritten: resubmit a minute later)')
    if dry_run: say('high_q_curves: DRY RUN: nothing written'); return 0
    ld = out_dir(root, 'log', rn); rd = os.path.join(ld, 'input_tables_restricted_to_cases_all_rungs'); wd = os.path.join(ld, 'input_tables_cost_vs_M_all_resolutions')
    wide, rows_only = set(), []
    for lab, sub, eq, d, src, v in S:
        mine = {gm: sets for (l, e, gm), sets in cases.items() if l == lab and e == eq}
        kept = restrict_cases(src, mine, rd)
        say(f'case tables {sub}{"/" + eq if eq else ""}: ' + '; '.join(f'{g}_M{M} ' + ','.join(f'{k} {c}' for k, c in t.items()) for (g, M), t in kept.items()))
        for gm, sets in mine.items():
            if src[gm]['cells'] is None: rows_only.append((gm, sets))
            elif lab == 'main': wide |= {wide_key(gm[0], fam, st) for fam, st in sets}
        if lab == 'main':
            kw = restrict_all_M(src, wide, wd)
            say('cost vs M tables (every M of the cases): ' + '; '.join(f'{g}_M{M} ' + ','.join(f'{k} {c}' for k, c in t.items()) for (g, M), t in kw.items()))
    if not os.listdir(AP.lp(wd)): raise InputError('cost vs M: no equal-error row of the arm for any case (nothing to draw)')
    D = AP.load(AP.lp(rd)); DW = AP.load(AP.lp(wd))
    conv = next(iter(D['conv']), 'unknown')
    if len(D['conv']) > 1 or D['rules'] != {RULES}: raise InputError(f'case tables: cost conventions {sorted(D["conv"])}, rules {sorted(D["rules"])}')
    readme = os.path.join(AT.arm_dir(root, 'png', campaign(), ARM), 'README.txt')
    old = open(AP.lp(readme), 'rb').read() if os.path.isfile(AP.lp(readme)) else None
    st = os.stat(AP.lp(readme)) if old is not None else None
    kinds = AT.kinds_for(ARM)
    try:
        r = AP.do_arm(ARM, D, root, campaign(), rn, job_id, RULES, conv, kinds, comparator_base=False, ee_D=DW)
    finally:
        if old is not None:           # do_arm rewrites the arm README: the existing file is restored byte for byte
            with open(AP.lp(readme), 'wb') as fh: fh.write(old)
            os.utime(AP.lp(readme), ns=(st.st_atime_ns, st.st_mtime_ns))
    rc = 0
    if old is None and os.path.isfile(AP.lp(readme)): say(f'note: {readme} did not exist before; written by arm_plots')
    if old is not None and open(AP.lp(readme), 'rb').read() != old: say(f'high_q_curves: ERROR: {readme} changed'); rc = 3
    pk = collections.Counter(r['png']); extra = []
    AP._ARM[0] = ARM
    for (g, M), sets in rows_only:    # unseen-equation M 256: no cells table -> the per-case cost vs error from the rows table
        rows = [x for x in D['stems'][(g, M)]['rows'] if (x.get('family'), x.get('setting')) in sets]
        ps = CE.rows_cost_vs_error_vs_base(ARM, g, M, rows, root, campaign(), rn); pk['cost_vs_error_vs_base'] += len(ps); extra += ps
    pdir = out_dir(root, 'png', rn); fits, om = {}, []
    p, ft = VQ.passes_vs_q_canvas(vals, os.path.join(pdir, 'passes_per_step_vs_q', X_FILE + '.png')); fits['passes_per_step_vs_q'] = ft
    pk['passes_per_step_vs_q'] = int(bool(p)); extra += [p] if p else []
    p, ft, lo = VQ.cost_equal_error_vs_q_canvas(vals, os.path.join(pdir, 'cost_at_equal_error_vs_q', X_FILE + '.png')); fits['cost_at_equal_error_vs_q'] = ft
    pk['cost_at_equal_error_vs_q'] = int(bool(p)); extra += [p] if p else []; om += [dict(o, kind='cost_at_equal_error_vs_q') for o in lo]
    p = H.q_canvas(vals, 'fallbacks_vs_q', os.path.join(pdir, 'fallbacks_vs_q', X_FILE + '.png'))
    pk['fallbacks_vs_q'] = int(bool(p)); extra += [p] if p else []
    for nn in (AT.BASE, ARM): om += [dict(o, kind='fallbacks_vs_q', arm=nn) for o in H.series(vals, 'fallbacks_vs_q', nn)[2]]
    p, lo = CE.pairs_canvas(vals, os.path.join(pdir, 'cost_vs_error_vs_base', X_FILE + '.png'))
    pk['cost_vs_error_vs_base'] += int(bool(p)); pk['cost_vs_error_vs_base_selected_cells'] = int(bool(p)); extra += [p] if p else []
    om += [dict(o, kind='cost_vs_error_vs_base (cross-cell pairs)') for o in lo]
    for k in list(kinds) + list(X_KINDS) + ['cost_vs_error_vs_base_selected_cells']:
        if pk.get(k, 0) == 0: say(f'high_q_curves: ERROR: kind {k} got 0 PNG'); rc = 3
    cd, jd = out_dir(root, 'csv', rn), out_dir(root, 'json', rn)
    csvp = AP._write_csv(os.path.join(cd, 'high_q_cells_selection.csv'), vals)
    casep = AP._write_csv(os.path.join(cd, 'high_q_cases.csv'), [dict(source=l, equation=e or '', group=gm[0], M=gm[1], family=fam,
                          setting=st, setting_words=AP.setting_info(fam, st)[0]) for (l, e, gm), sets in sorted(cases.items(), key=lambda t: (t[0][0], t[0][1] or '', t[0][2])) for fam, st in sorted(sets)])
    fitp = AP._write_text(os.path.join(jd, 'fits_vs_q.json'), json.dumps(dict(
        note='trend curves drawn on the vs-q canvases: least squares of log(y) on log(1/(1-q)) over the selected cells, drawn over '
             'the data range only; cost canvas normalised by base C_meas at the same Nt (arm / base = C_arm / C_base(e_arm), the cost ratio at equal error)',
        fits=fits), indent=1, default=str))
    left = [dict(H.cell_id(x), reason=x['reason']) for x in vals if not x['selected']]
    AP._write_text(os.path.join(jd, 'cells_left_out.json'), json.dumps(dict(
        note='high-q cells (base q >= 0.4) NOT selected, with the reason; then the selected cells absent from a cross-cell canvas',
        left_out_of_selection=left, not_on_cross_cell_canvas=om), indent=1, default=str))
    AP._write_text(os.path.join(jd, 'selection.json'), json.dumps(dict(
        arm=ARM, rule='as high_q_plots: base q_map >= 0.4 AND arm row not rejected regime AND cost ratio < 1; cases = (family, '
                      'setting, M) ladders holding a selected cell, all rungs drawn', counts=dict(n),
        n_cases=sum(len(s) for s in cases.values()), sources={f'{s}/{e or ""}': os.path.abspath(d) for _, s, e, d, _, _ in S}), indent=1))
    mp = AT.manifest_path(root, campaign(), ARM, job_id, rn)
    doc = json.load(open(AP.lp(mp), encoding='utf-8'))
    doc.update(png_by_kind=dict(pk), png_total=sum(v for k, v in pk.items() if k != 'cost_vs_error_vs_base_selected_cells'),
               files=sorted(set(doc.get('files', [])) | {os.path.abspath(x) for x in extra + [csvp, casep, fitp]}), selection=dict(n),
               comparator_base_on_vs_comparator_canvases=False)
    AP._write_text(mp, json.dumps(doc, indent=1))
    out = ['OUTPUTS:']
    for t in ('png', 'csv', 'json', 'log'): out.append(f'  {out_dir(root, t, rn)}')
    for k, c in sorted(pk.items()):
        if k != 'cost_vs_error_vs_base_selected_cells': out.append(f'    {k:42s} {c:4d} PNG')
    tot = doc['png_total']; out.append(f'  TOTAL PNG: {tot}')
    out.append(f'  skipped comparator canvases (unseen equations have no comparators; listed): {len(r["skips"])} -> {os.path.join(jd, "skipped_comparators.json")}')
    out.append(f'  left out: {len(left)} high-q cells; {len(om)} (cell, kind) entries absent from a cross-cell canvas -> {os.path.join(jd, "cells_left_out.json")}')
    out.append('ALL HIGH-Q CURVES OK' if rc == 0 else f'FAILED (exit {rc})')
    for s in out: say(s)
    AP._write_text(os.path.join(ld, 'high_q_curves.log'), '\n'.join(log) + '\n')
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
        print(f'high_q_curves: ERROR: {e}', file=sys.stderr, flush=True); return 2


if __name__ == '__main__':
    sys.exit(main())
