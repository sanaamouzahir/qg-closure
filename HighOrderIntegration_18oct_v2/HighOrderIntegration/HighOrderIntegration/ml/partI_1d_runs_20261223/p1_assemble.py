"""p1_assemble.py -- the tables of the Part I job, from its files only (no run). Called by p1_job.py after the pool and on its own
(stage assemble); safe to call any time (partial results give partial tables, written over the previous tables of THIS output folder).

  tables/all_runs.csv     the 40 columns of the 23 Dec delivery, in the same order and with the same meaning, then appended:
                          T_f, rung, C_start_recost, C_recost_with_start, table_sha_recost, and for the heated rod the error at
                          t = 0.3 / 0.6 / 0.9 / 1.2 / 1.5 with its maximum over those times (blank where no step ends at that time)
  tables/equal_error.csv  the 23 Dec columns; targets 1e-4 .. 1e-10, both norms; bases recost, recost_with_start, stored,
                          stored_with_start; HERM = the locked series of the case (ptol1e-7_B19 or ptol3e-10_B19, column series)
  tables/gate.csv         the evolution check per (case, grid); tables/b2.csv; tables/identity.csv; tables/b1_runs.csv (B1 on)
  tables/order_check.csv, tables/cost_scaling_check.csv, tables/summary.json (problems found while assembling)
Column conventions (from the 23 Dec build.py): HERM f_after = f counts of the ledger outside 'start|'; passes_after = accepted
full-step + rejected-attempt + piece passes; comparator status 'unstable' when the run is not stable; run_kind 'ladder' for
the doubling ladder (HERM: the stored / fill-in rungs) and 'search probe' / 'search timed' for the equal-error search runs;
HERM extra rungs run_kind 'extra'. near_floor = err_l2 < 100 x the reference floor."""
import os, sys, csv, json, math, glob, collections

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
COMPS = ['ARK3', 'ARK3-NI', 'SDIRK3', 'SSPRK3', 'ROS3P', 'ETDRK4', 'EXPRB43', 'BDF4']
DESIGN = {'HERM': 5, 'ARK3': 3, 'ARK3-NI': 3, 'SDIRK3': 3, 'SSPRK3': 3, 'ROS3P': 3, 'ETDRK4': 4, 'EXPRB43': 4, 'BDF4': 4}
TARGETS = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
FLOOR_FACTOR = 100.0
COLS = ['cell', 'case_words', 'scheme', 'series', 'run_kind', 'N', 'dt', 'exit_rule', 'status', 'finished',
        'err_l2', 'err_linf', 'order_l2', 'order_linf', 'ref_floor', 'near_floor',
        'f_after', 'f_all', 'C_recost', 'C_stored', 'C_start', 'C_stored_with_start',
        'wall', 'wall_kind', 'counted_steps', 'passes_after', 'passes_per_step', 'fell_back',
        'exit_tests', 'exit_rejects', 'rej_exit', 'rej_rate', 'rej_nonfinite', 'deepest', 'max_pass', 'short',
        'node', 'ref_sha', 'table_sha', 'notes']
TIMES = ('0.3', '0.6', '0.9', '1.2', '1.5')
ADDED = ['T_f', 'rung', 'C_start_recost', 'C_recost_with_start', 'table_sha_recost'] + \
        [f'err_{n}_t{t}' for t in TIMES for n in ('l2', 'linf')] + ['err_l2_max_over_t', 'err_linf_max_over_t']
EQC = ['cell', 'case_words', 'norm', 'target', 'basis', 'scheme', 'status', 'N', 'dt', 'err', 'cost', 'ratio_to_HERM', 'run_kind', 'near_floor']
BASES = [('recost', 'C_recost'), ('recost_with_start', 'C_recost_with_start'), ('stored', 'C_stored'), ('stored_with_start', 'C_stored_with_start')]


def fnum(x):
    try:
        v = float(x); return v if math.isfinite(v) else None
    except (TypeError, ValueError): return None


def rj(p):
    try:
        with open(p) as fh: return json.load(fh)
    except (OSError, ValueError): return None


def cell_name(case):
    return f"{case['key']}__M{int(case['M'])}"


def case_words(case):
    import p1_plan as P
    _HC, D = P._mods(); return D.case_words(case)


def snap_cols(se):
    out = {}
    if not se: return out
    l2s, lis = [], []
    for t in TIMES:
        v = se.get(t)
        out[f'err_l2_t{t}'] = v[0] if v else None; out[f'err_linf_t{t}'] = v[1] if v else None
        if v: l2s.append(v[0]); lis.append(v[1])
    full = len(l2s) == len(TIMES)
    out['err_l2_max_over_t'] = max(l2s) if full else None; out['err_linf_max_over_t'] = max(lis) if full else None
    return out


def herm_row(t, e, problems):
    r = e.get('run_row') or {}
    lc = json.loads(r['ledger_counts']) if isinstance(r.get('ledger_counts'), str) else {}
    f_after = sum(v for k, v in lc.items() if k.split('|')[1] == 'f' and not k.startswith('start|'))
    f_all = sum(v for k, v in lc.items() if k.split('|')[1] == 'f')
    try: flags = json.loads(r.get('flags') or '{}')
    except ValueError: flags = {}
    if r and not flags.get('exit_rule'): problems.append(f"exit rule not ON in {t['id']}")
    pa = sum(int(r.get(k) or 0) for k in ('passes_accepted_full', 'passes_rejected_attempts', 'passes_pieces'))
    cs = int(r.get('counted_steps') or 0)
    Cs, Cr = fnum(e.get('C_stored')), fnum(e.get('C_recost'))
    Ss, Sr = fnum(e.get('C_start_stored')), fnum(e.get('C_start_recost'))
    notes = []
    if e.get('unpriced'): notes.append('unpriced: ' + json.dumps(e['unpriced']))
    if e.get('checks_failed'): notes.append('record checks failed: ' + '; '.join(e['checks_failed'])[:200])
    if r.get('status_reason'): notes.append(str(r['status_reason'])[:120])
    if t.get('rung', '').startswith('extra'): notes.append(f"extra rung, target dt {t.get('dt_target'):.6g}, run dt = T_f / N")
    row = dict(scheme='HERM', series=t['series'], run_kind=('extra' if t.get('rung', '').startswith('extra') else 'ladder'),
               N=int(t['N']), dt=fnum(r.get('dt')), exit_rule=('ON' if flags.get('exit_rule') else 'OFF'), status=r.get('status'),
               err_l2=fnum(r.get('err_rel_l2')), err_linf=fnum(r.get('err_rel_linf')), ref_floor=fnum(r.get('reference_floor')),
               f_after=f_after, f_all=f_all, C_recost=Cr, C_stored=Cs, C_start=Ss,
               C_stored_with_start=(Cs + Ss) if (Cs is not None and Ss is not None) else None,
               C_start_recost=Sr, C_recost_with_start=(Cr + Sr) if (Cr is not None and Sr is not None) else None,
               wall=fnum(e.get('wall_s')), wall_kind='single run (run_one wall incl. records), worker pool on the node',
               counted_steps=cs, passes_after=pa, passes_per_step=(pa / cs if cs else None), fell_back=r.get('steps_fell_back'),
               exit_tests=r.get('exit_tests'), exit_rejects=r.get('exit_rejects'), rej_exit=r.get('full_rejected_exit_rule'),
               rej_rate=r.get('full_rejected_rate'), rej_nonfinite=r.get('full_rejected_nonfinite'), deepest=r.get('deepest_level'),
               max_pass=r.get('max_passes_full_attempt'), short=r.get('short'), node=r.get('node') or e.get('node'),
               ref_sha=r.get('reference_sha256'), table_sha=e.get('table_sha_stored'), table_sha_recost=e.get('table_sha_recost'),
               rung=t.get('rung'), notes=' | '.join(notes))
    row.update(snap_cols(e.get('snapshot_errors')))
    return row


def cmp_rows(out, t, prices, problems):
    import hermes_core as CO
    case = t['case']; sch = t['scheme']
    srch = rj(os.path.join(out, 'cmp', 'search', case['case_id'], f'{sch}.json')) or {}
    ladder = set(srch.get('ladder') or [])
    rows = []
    for p in sorted(glob.glob(os.path.join(out, 'cmp', 'runs', case['case_id'], sch.replace('/', '_'), 'Nt*.json'))):
        r = rj(p)
        if not r: continue
        pr = {}
        for base in ('stored', 'recost'):
            try: pr[base] = CO.price_record(r, prices[base])
            except Exception as ex: pr[base] = None; problems.append(f"{case['case_id']} {sch} Nt {r['Nt']}: {base} pricing failed: {ex}")
        st = r.get('status')
        if st == 'ok' and r.get('stable') is False: st = 'unstable'
        ok = r.get('status') == 'ok' and r.get('stable', True) is not False
        g = lambda b, k: (pr[b] or {}).get(k) if pr.get(b) else None
        row = dict(scheme=sch, series='', run_kind=('ladder' if int(r['Nt']) in ladder else 'search ' + str(r.get('kind'))),
                   N=int(r['Nt']), dt=fnum(r.get('dt')), exit_rule='n/a', status=st, ok=ok,
                   err_l2=fnum(r.get('err_T_rel_l2')), err_linf=fnum(r.get('err_T_rel_linf')), ref_floor=fnum(r.get('ref_floor')),
                   f_after=g('stored', 'n_f_after_start'), f_all=g('stored', 'n_f_total'),
                   C_recost=fnum(g('recost', 'cost_feq')), C_stored=fnum(g('stored', 'cost_feq')), C_start=fnum(g('stored', 'C_start_feq')),
                   C_stored_with_start=fnum(g('stored', 'cost_feq_with_start')),
                   C_start_recost=fnum(g('recost', 'C_start_feq')), C_recost_with_start=fnum(g('recost', 'cost_feq_with_start')),
                   wall=fnum(r.get('wall_s')) if r.get('wall_s') is not None else fnum(r.get('wall_single')),
                   wall_kind=('median of 3 after 1 warm-up' if r.get('wall_s') is not None else 'single probe run'),
                   node=r.get('node'), ref_sha=r.get('ref_hash'), table_sha=prices['sha_stored'], table_sha_recost=prices['sha_recost'],
                   rung=('ladder' if int(r['Nt']) in ladder else 'search'), notes=(r.get('fail') or '')[:80])
        row.update(snap_cols(r.get('snapshot_errors')))
        rows.append(row)
    return rows, srch


def assemble(out):
    import p1_plan as P
    P._mods()
    from HighOrderIntegration.benchmark import group as BG
    plan = rj(os.path.join(out, 'plan.json'))
    if not plan: print('assemble: no plan.json', flush=True); return
    T = [rj(os.path.join(out, 'tasks', tid, 'task.json')) for tid in plan['tasks']]
    T = [t for t in T if t]
    end = lambda t: rj(os.path.join(t['dir'], 'end.json')) or {}
    tdir = os.path.join(out, 'tables'); os.makedirs(tdir, exist_ok=True)
    problems = []; rows = []; words = {}; Tf = {}
    pcache = {}
    def prices(fam, M):
        if (fam, M) not in pcache:
            pd = P_dirs(); d = {}
            for base in ('stored', 'recost'):
                pr, _p, sha = BG.load_price_table(pd[base], fam, M); d[base] = pr; d[f'sha_{base}'] = sha
            pcache[(fam, M)] = d
        return pcache[(fam, M)]
    gates = {}
    for t in T:
        if t['kind'] == 'gate': gates[t['cell']] = end(t)
    for t in T:
        if t.get('b1') or t['kind'] not in ('herm', 'cmp'): continue
        case = t['case']; cn = cell_name(case); words.setdefault(cn, case_words(case)); Tf[cn] = case['kw']['T']
        e = end(t)
        if t['kind'] == 'herm':
            if not e.get('final') or e.get('status') == 'skipped_by_gate': continue
            x = herm_row(t, e, problems)
            if e.get('ok') is False and not e.get('run_row'): continue
            rows.append(dict(x, cell=cn))
        else:
            if e.get('status') == 'skipped_by_gate': continue
            try: pr = prices(case['family'], case['M'])
            except Exception as ex: problems.append(f'{cn}: price tables: {ex}'); continue
            rs, _s = cmp_rows(out, t, pr, problems)
            rows.extend(dict(x, cell=cn) for x in rs)
    for x in rows:
        x['case_words'] = words.get(x['cell'], x['cell']); x['T_f'] = Tf.get(x['cell'])
        x['finished'] = ((x['status'] == 'completed') if x['scheme'] == 'HERM' else (x.get('ok') and x['status'] == 'ok')) \
            and x['err_l2'] is not None and x['err_linf'] is not None
        f = x['ref_floor']; x['near_floor'] = bool(f and x['err_l2'] is not None and x['err_l2'] < FLOOR_FACTOR * f)
    # same reference and price table on both sides of every cell
    for cn in sorted({x['cell'] for x in rows}):
        rs = [x for x in rows if x['cell'] == cn]
        refs = {x['ref_sha'] for x in rs if x['ref_sha']}; tabs = {x['table_sha'] for x in rs if x['table_sha']}
        if len(refs) > 1: problems.append(f'{cn}: more than one reference sha: {sorted(refs)}')
        if len(tabs) > 1: problems.append(f'{cn}: more than one stored price table sha: {sorted(tabs)}')
    # observed orders between neighbouring ladder rungs (HERM: stored + fill-in + extra rungs together, sorted by N)
    groups = collections.defaultdict(list)
    for x in rows:
        x['order_l2'] = x['order_linf'] = None
        if x['finished'] and (x['run_kind'] in ('ladder', 'extra')): groups[(x['cell'], x['scheme'])].append(x)
    for g in groups.values():
        g.sort(key=lambda x: x['N']); prev = None
        for x in g:
            if prev is not None and x['err_l2'] > 0 and prev['err_l2'] > 0 and x['err_linf'] > 0 and prev['err_linf'] > 0:
                lr = math.log(x['N'] / prev['N'])
                x['order_l2'] = math.log(prev['err_l2'] / x['err_l2']) / lr; x['order_linf'] = math.log(prev['err_linf'] / x['err_linf']) / lr
            prev = x
    rows.sort(key=lambda x: (x['cell'].split('__M')[0], int(x['cell'].split('__M')[1]), x['scheme'] != 'HERM', x['scheme'], x['N']))
    _write(os.path.join(tdir, 'all_runs.csv'), COLS + ADDED, rows, none='not recorded')
    # equal-error table
    eq = []
    for cn in sorted({x['cell'] for x in rows}):
        rs = [x for x in rows if x['cell'] == cn and x['finished']]
        for norm in ('l2', 'linf'):
            for tgt in TARGETS:
                for bname, bcol in BASES:
                    best = {}
                    for key in ['HERM'] + COMPS:
                        cand = [x for x in rs if x['scheme'] == key and x['err_' + norm] <= tgt and x.get(bcol) is not None]
                        best[key] = min(cand, key=lambda x: x[bcol]) if cand else None
                    if not any(best.values()): continue
                    h = best['HERM']
                    for key, b in best.items():
                        eq.append(dict(cell=cn, case_words=words.get(cn, cn), norm=norm, target=tgt, basis=bname, scheme=key,
                                       N=b['N'] if b else None, dt=b['dt'] if b else None, err=b['err_' + norm] if b else None,
                                       cost=b[bcol] if b else None, run_kind=b['run_kind'] if b else None,
                                       near_floor=b['near_floor'] if b else None, ratio_to_HERM=(b[bcol] / h[bcol]) if (b and h) else None,
                                       status=('reached' if b else 'not reached in these runs')))
    _write(os.path.join(tdir, 'equal_error.csv'), EQC, eq, none='')
    # order + cost checks (as the 23 Dec build)
    oc, cc = [], []
    for cn in sorted({x['cell'] for x in rows}):
        for sch in ['HERM'] + COMPS:
            g = sorted([x for x in rows if x['cell'] == cn and x['scheme'] == sch and x['run_kind'] in ('ladder', 'extra') and x['finished']],
                       key=lambda x: x['N'])
            asym = pair = None
            for x, y in zip(g, g[1:]):
                lo = max(1000 * (x['ref_floor'] or 0), 1e-8)
                nofb = not (x.get('fell_back') or 0) and not (y.get('fell_back') or 0)
                if nofb and lo <= y['err_l2'] <= 1e-2 and lo <= x['err_l2'] <= 1e-2 and y.get('order_l2') is not None:
                    asym, pair = y['order_l2'], (x['N'], y['N'], y['err_l2'])
            des = DESIGN[sch]
            v = ('no neighbouring pair with both errors in [max(1e-8, 1000 x floor), 1e-2]' if asym is None else
                 'matches design (or higher)' if asym >= des - 0.5 else 'mild reduction' if asym >= des - 1.2 else 'REDUCED (flag)')
            oc.append(dict(cell=cn, scheme=sch, design_order=des, observed_order_finest_clean_pair_l2=asym,
                           pair_N1=pair[0] if pair else None, pair_N2=pair[1] if pair else None, err_l2_at_N2=pair[2] if pair else None,
                           verdict=v, ladder_rungs=len(g)))
            for x, y in zip(g, g[1:]):
                if x['C_recost'] and y['C_recost'] and y['C_recost'] < 0.98 * x['C_recost']:
                    why = (f"fallbacks {x['fell_back']} -> {y['fell_back']}, passes/step {x['passes_per_step']} -> {y['passes_per_step']}"
                           if sch == 'HERM' else '')
                    cc.append(dict(cell=cn, scheme=sch, N1=x['N'], N2=y['N'], C1=x['C_recost'], C2=y['C_recost'], why=why))
    _write(os.path.join(tdir, 'order_check.csv'), list(oc[0].keys()) if oc else ['cell'], oc, none='')
    _write(os.path.join(tdir, 'cost_scaling_check.csv'), ['cell', 'scheme', 'N1', 'N2', 'C1', 'C2', 'why'], cc, none='')
    # gate, B2, identity, B1
    g_rows = []
    for t in T:
        if t['kind'] != 'gate': continue
        e = end(t); g_rows.append(dict(cell=cell_name(t['case']), T_stored=e.get('T_stored'), T_f=e.get('T_f'), decision=e.get('decision'),
                                       ratio_f_Tf_over_f_Tstored=e.get('ratio_Tf_over_Tstored'), norm_f_t0=e.get('norm_f_T0'),
                                       norm_f_Tstored=e.get('norm_f_Tstored'), norm_f_Tf=e.get('norm_f_Tf'), burnt_at_Tf=e.get('burnt_at_Tf'),
                                       relaxed_at_Tf=e.get('relaxed_at_Tf'), first_degenerate_time=e.get('first_degenerate_time'),
                                       u_min_Tf=e.get('u_min_Tf'), u_max_Tf=e.get('u_max_Tf'), why='; '.join(e.get('why') or []),
                                       status=e.get('status') or 'not run yet'))
    _write(os.path.join(tdir, 'gate.csv'), ['cell', 'T_stored', 'T_f', 'decision', 'ratio_f_Tf_over_f_Tstored', 'norm_f_t0', 'norm_f_Tstored',
                                            'norm_f_Tf', 'burnt_at_Tf', 'relaxed_at_Tf', 'first_degenerate_time', 'u_min_Tf', 'u_max_Tf', 'why',
                                            'status'], g_rows, none='')
    b2 = []
    for t in T:
        if t['kind'] != 'b2': continue
        for r in end(t).get('rows') or []: b2.append(dict(r, cell=cell_name(t['case'])))
    b2c = ['cell', 'time', 't', 'max_advective_speed', 'speed_definition', 'diffusivity_min', 'diffusivity_max', 'spectral_radius_L',
           'spectral_radius_remainder', 'min_real_eig_L', 'max_real_eig_remainder', 'n', 'eig_wall_s']
    _write(os.path.join(tdir, 'b2.csv'), b2c, b2, none='')
    idr = []
    for t in T:
        if t['kind'] not in ('ident_herm', 'ident_cmp'): continue
        e = end(t)
        per = {'HERM': e} if t['kind'] == 'ident_herm' else (e.get('per_scheme') or {})
        for sch, v in per.items():
            for k, c in (v.get('compare') or {}).items():
                idr.append(dict(cell=t['cell'], scheme=sch, quantity=k, got=c.get('got'), stored=c.get('stored'), rel_diff=c.get('rel_diff'),
                                ok=c.get('ok'), verdict=v.get('identity')))
        if not e: idr.append(dict(cell=t['cell'], scheme=t['kind'], verdict='not run yet'))
        elif e.get('error'): idr.append(dict(cell=t['cell'], scheme=t['kind'], verdict='error: ' + str(e.get('error'))[:200]))
    _write(os.path.join(tdir, 'identity.csv'), ['cell', 'scheme', 'quantity', 'got', 'stored', 'rel_diff', 'ok', 'verdict'], idr, none='')
    b1 = []
    for t in T:
        if not (t.get('b1') and t['kind'] == 'herm'): continue
        e = end(t)
        if not e.get('final'): continue
        x = herm_row(t, e, problems); c = t['case']['kw']
        b1.append(dict(A=c['A'], kappa0=c['kappa0'], M=t['M'], N=x['N'], dt=x['dt'], status=x['status'], steps=x['counted_steps'],
                       fallbacks=x['fell_back'], passes_after=x['passes_after'], passes_per_step=x['passes_per_step'],
                       exit_rejects=x['exit_rejects'], rate_rejects=x['rej_rate'], deepest_halving=x['deepest'],
                       C_recost=x['C_recost'], C_recost_with_start=x['C_recost_with_start'], C_stored=x['C_stored'],
                       err_l2=x['err_l2'], err_linf=x['err_linf'], wall=x['wall']))
    if b1:
        b1.sort(key=lambda r: (r['A'], r['kappa0'], r['M'], r['N']))
        _write(os.path.join(tdir, 'b1_runs.csv'), list(b1[0].keys()), b1, none='')
    st = collections.Counter()
    for t in T:
        e = end(t); st[(t['kind'], 'final' if e.get('final') else ('not run' if not e else 'not final'))] += 1
    json.dump(dict(problems=problems, n_rows=len(rows), n_equal_error=len(eq), task_states={f'{k}|{s}': n for (k, s), n in sorted(st.items())},
                   order_flags=sum(1 for o in oc if str(o['verdict']).startswith('REDUCED')), cost_drops=len(cc)),
              open(os.path.join(tdir, 'summary.json'), 'w'), indent=1)
    print(f'assemble: {len(rows)} run rows, {len(eq)} equal-error rows, {len(problems)} problem(s) -> {tdir}', flush=True)


def P_dirs():
    return dict(recost=os.path.join(HERE, 'prices', 'recost'), stored=os.path.join(HERE, 'prices', 'stored'))


def _write(p, cols, rows, none=''):
    tmp = p + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, cols, extrasaction='ignore'); w.writeheader()
        for x in rows: w.writerow({k: (none if x.get(k) is None else x.get(k)) for k in cols})
    os.replace(tmp, p)


if __name__ == '__main__':
    assemble(os.path.abspath(sys.argv[1]))
