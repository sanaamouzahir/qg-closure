"""st1_post.py -- the tables of Stage 1 (spec Section 4.6-4.8), from the job's files only (no run); safe at any time (partial
results give partial tables). Writes into <out>/tables/ and <out>/ANSWERS.md:

  all_runs_section8.csv          one row per run (spec 4.6): scheme, case, M, N, dt, status, err_l2, err_linf, reference floor, n_k of
                                 every operation type after the start (json), C (recost), start-up work, wall; plus the HERM records
                                 (fallbacks, exit tests, piece exit tests / rejections) and the reused ETDRK4 rows (source column)
  comparator_ladders.csv         the final job's schema (cell, fam, M, scheme, N, dt, status, err_l2_n, err_linf_n, order_l2_n,
                                 C_recost, C_recost_with_start, notes) + source, C_start_recost, ref_floor, wall; new schemes + ETDRK4
  herm_ladders.csv               the final job's schema for the new HERM(3,1) + exit tests, piece exit tests / rejections
  equal_error_recost_wide.csv    the final job's schema: per (cell, norm, target 1e-4 .. 1e-10) the cheapest C_recost of each scheme
                                 among its ok runs with error <= target (the final job's rule, its check 3), N, ratio to HERM(3,1),
                                 best comparator, winner. Comparators: the new ones + ETDRK4 (final job rows, ladder and search)
  slopes.csv                     spec 4.7 / Section 8.3: least squares of log err against log dt over runs with 1e-11 < err < 1e-2,
                                 at least three runs; HERM(3,1) runs with a recomputed step (steps_fell_back > 0) left out; both norms
  checks.json                    task counts, isfinite on the key columns, C recomputed from n_k c_k / c_f, the gate verdict
  ANSWERS.md                     spec 4.8, numbers only (Table 8 ratios at eps_T 1e-8, M 1024; the largest error below which HERM(3,1)
                                 needs the least work in every case, per grid; the range of the ratios over the four grids)"""
import os, sys, csv, json, math, glob

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
TARGETS = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
CASE_WORDS = {'F1_n1': 'heated rod', 'F6_n0p7': 'advection-diffusion', 'F3_sindecay_n0': 'viscous Burgers', 'F9_zeldovich': 'Zeldovich front'}
ORDER_KEYS = ('F1_n1', 'F6_n0p7', 'F3_sindecay_n0', 'F9_zeldovich')
SLOPE_BAND = (1e-11, 1e-2)


def fnum(x):
    try:
        v = float(x); return v if math.isfinite(v) else None
    except (TypeError, ValueError): return None


def rj(p):
    try:
        with open(p) as fh: return json.load(fh)
    except (OSError, ValueError): return None


def short(cell): return cell.replace('_T1p5__', '__').replace('_T5__', '__').replace('_T3__', '__')
def keyof(cell): return short(cell).split('__M')[0]
def Mof(cell): return int(short(cell).split('__M')[1])


def _cnt(lst): return {(c, k): int(n) for c, k, n in (lst or [])}


def recompute_C(raw, prices):
    """C = sum over the priced (non-bookkeeping, non-feature) keys after the start of n_k c_k / c_f, plus the counted estimate
    bookkeeping (kind 'est', not norms) after the start; independent of hermes_core.price_record (same rule)"""
    from HighOrderIntegration.benchmark import ledger as LG
    pf = float(prices['f']); tot = _cnt(raw.get('ledger')); s0 = _cnt(raw.get('ledger_start'))
    kept = LG.split_cost(tot)[0]; kept0 = LG.split_cost(s0)[0]
    nk = {}
    for ck, n in kept.items():
        d = n - kept0.get(ck, 0)
        if d: nk[ck[1]] = nk.get(ck[1], 0) + d
    C = sum(n * float(prices[k]) for k, n in nk.items()) / pf
    bk = _cnt(raw.get('bk_kinds')); bk0 = _cnt(raw.get('bk_kinds_start'))
    C += sum((n - bk0.get((kd, k), 0)) * float(prices[k]) for (kd, k), n in bk.items() if kd == 'est' and not str(k).startswith('norm[')) / pf
    nk0 = {}
    for (c, k), n in kept0.items(): nk0[k] = nk0.get(k, 0) + n
    return C, nk, nk0


class Prices:
    def __init__(self, here):
        self.dir = os.path.join(here, 'prices', 'recost'); self.c = {}
    def get(self, fam, M):
        if (fam, M) not in self.c:
            from HighOrderIntegration.benchmark import group as BG
            self.c[(fam, M)] = BG.load_price_table(self.dir, fam, int(M))
        return self.c[(fam, M)]


def herm_rows(out, T, prices, problems):
    rows = []
    for t in T:
        if t['kind'] != 'herm': continue
        e = rj(os.path.join(t['dir'], 'end.json'))
        if not e or not e.get('final'): continue
        r = e.get('run_row') or {}
        pr = prices.get(t['family'], t['M']); C2, nk, nk0 = (None, {}, {})
        try: C2, nk, nk0 = recompute_C(e.get('raw_ledger') or {}, pr[0])
        except Exception as ex: problems.append(f"{t['id']}: C recompute failed: {ex}")
        C = fnum(e.get('C_recost')); S = fnum(e.get('C_start_recost'))
        pa = sum(int(r.get(k) or 0) for k in ('passes_accepted_full_steps', 'passes_rejected_attempts', 'passes_pieces'))
        cs = int(r.get('counted_steps') or 0)
        rows.append(dict(source='section8 stage 1', cell=short(t['cell']), case=CASE_WORDS[keyof(t['cell'])], fam=keyof(t['cell']), M=int(t['M']),
                         scheme='HERM31new', series=t.get('series'), rung=t.get('rung'), N=int(t['N']), dt=fnum(r.get('dt')),
                         status=r.get('status'), err_l2=fnum(r.get('err_T_rel_l2', r.get('err_rel_l2'))),
                         err_linf=fnum(r.get('err_T_rel_linf', r.get('err_rel_linf'))), ref_floor=fnum(r.get('reference_floor')),
                         C_recost=C, C_start_recost=S, C_recost_with_start=(C + S) if (C is not None and S is not None) else None,
                         C_recomputed=C2, n_k=json.dumps(nk, sort_keys=True), n_k_start=json.dumps(nk0, sort_keys=True),
                         wall=fnum(e.get('wall_s')), wall_kind='single run (run_one wall incl. records), worker pool on the node',
                         counted_steps=cs, passes_after=pa, passes_per_step=(pa / cs if cs else None),
                         fell_back=r.get('steps_fell_back'), exit_tests=r.get('exit_tests'), exit_rejects=r.get('exit_rejects'),
                         piece_exit_tests=e.get('piece_exit_tests'), piece_exit_rejects=e.get('piece_exit_rejects'),
                         end_cause=e.get('end_cause'), ended_dt32_by_piece_exit=e.get('ended_dt32_by_piece_exit'),
                         deepest=r.get('deepest_level'), node=e.get('node'), ref_sha=r.get('reference_sha256'),
                         table_sha=e.get('table_sha_recost'), notes='; '.join(e.get('checks_failed') or [])[:200]))
    return rows


def cmp_rows(out, T, prices, problems):
    import hermes_core as CO
    rows = []
    for t in T:
        if t['kind'] != 'cmp': continue
        case = t['case']; sch = t['scheme']; pr = prices.get(t['family'], t['M'])
        unit = rj(os.path.join(out, 'cmp', 'units', case['case_id'], f'{sch}.json')) or {}
        for p in sorted(glob.glob(os.path.join(out, 'cmp', 'runs', case['case_id'], sch, 'Nt*.json'))):
            r = rj(p)
            if not r: continue
            try: q = CO.price_record(r, pr[0])
            except Exception as ex: q = None; problems.append(f"{case['case_id']} {sch} Nt {r['Nt']}: pricing failed: {ex}")
            C2, nk, nk0 = (None, {}, {})
            try: C2, nk, nk0 = recompute_C(r, pr[0])
            except Exception as ex: problems.append(f"{case['case_id']} {sch} Nt {r['Nt']}: C recompute failed: {ex}")
            st = r.get('status')
            if st == 'ok' and r.get('stable') is False: st = 'unstable'
            g = lambda k: fnum((q or {}).get(k))
            N = int(r['Nt'])
            rows.append(dict(source='section8 stage 1', cell=short(t['cell']), case=CASE_WORDS[keyof(t['cell'])], fam=keyof(t['cell']), M=int(t['M']),
                             scheme=sch, series='', rung=('herm_N' if N in set(t['herm_N']) else 'doubling'), N=N, dt=fnum(r.get('dt')),
                             status=st, err_l2=fnum(r.get('err_T_rel_l2')), err_linf=fnum(r.get('err_T_rel_linf')), ref_floor=fnum(r.get('ref_floor')),
                             C_recost=g('cost_feq'), C_start_recost=g('C_start_feq'), C_recost_with_start=g('cost_feq_with_start'),
                             C_recomputed=C2, n_k=json.dumps(nk, sort_keys=True), n_k_start=json.dumps(nk0, sort_keys=True),
                             wall=fnum(r.get('wall_single')), wall_kind='single probe run', counted_steps=(r.get('counters') or {}).get('nsteps'),
                             node=r.get('node'), ref_sha=r.get('ref_hash'), table_sha=pr[2], ladder_stop=unit.get('ladder_stop'),
                             notes=(r.get('fail') or '')[:120]))
    return rows


def reused_rows(here):
    """ETDRK4 rows of the final job (all run kinds), from reused/final_job_rows.csv (byte copy of its all_runs rows)"""
    p = os.path.join(here, 'reused', 'final_job_rows.csv'); out = []
    if not os.path.isfile(p): return out
    for r in csv.DictReader(open(p, newline='')):
        if r['scheme'] != 'ETDRK4': continue
        c = r['cell']
        out.append(dict(source='final 1-D job (reused)', cell=c, case=CASE_WORDS.get(keyof(c), ''), fam=keyof(c), M=Mof(c), scheme='ETDRK4',
                        series='', rung=r.get('rung') or r.get('run_kind'), run_kind=r.get('run_kind'), N=int(float(r['N'])), dt=fnum(r['dt']),
                        status=r['status'], err_l2=fnum(r['err_l2']), err_linf=fnum(r['err_linf']), ref_floor=fnum(r['ref_floor']),
                        C_recost=fnum(r['C_recost']), C_start_recost=fnum(r.get('C_start_recost')), C_recost_with_start=fnum(r.get('C_recost_with_start')),
                        wall=fnum(r['wall']), wall_kind=r.get('wall_kind'), node=r.get('node'), ref_sha=r.get('ref_sha'),
                        table_sha=r.get('table_sha_recost'), notes=r.get('notes')))
    return out


def ok_row(r):
    return r['status'] in ('ok', 'completed') and r.get('err_l2') is not None


def slope(rows, norm='l2'):
    k = 'err_' + norm
    pts = sorted((math.log(r['dt']), math.log(r[k])) for r in rows if ok_row(r) and r.get(k) and SLOPE_BAND[0] < r[k] < SLOPE_BAND[1])
    if len(pts) < 3: return None, len(pts)
    n = len(pts); mx = sum(x for x, _ in pts) / n; my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    return (sum((x - mx) * (y - my) for x, y in pts) / sxx if sxx > 0 else None), n


def _write(p, cols, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore'); w.writeheader()
        for r in rows: w.writerow({c: ('' if r.get(c) is None else r.get(c)) for c in cols})


def post(out, here=HERE):
    import st1_plan as P
    P.P1._mods()
    plan = json.load(open(os.path.join(out, 'plan.json')))
    T = [json.load(open(os.path.join(out, 'tasks', tid, 'task.json'))) for tid in plan['tasks']]
    problems = []; prices = Prices(here)
    H = herm_rows(out, T, prices, problems); Cm = cmp_rows(out, T, prices, problems)
    cells_in = {short(c['cell']) for c in plan['cells']}
    E = [r for r in reused_rows(here) if r['cell'] in cells_in]
    ALL = H + Cm + E
    cols_all = ['source', 'cell', 'case', 'fam', 'M', 'scheme', 'series', 'rung', 'run_kind', 'N', 'dt', 'status', 'err_l2', 'err_linf',
                'ref_floor', 'C_recost', 'C_start_recost', 'C_recost_with_start', 'C_recomputed', 'n_k', 'n_k_start', 'wall', 'wall_kind',
                'counted_steps', 'passes_after', 'passes_per_step', 'fell_back', 'exit_tests', 'exit_rejects', 'piece_exit_tests',
                'piece_exit_rejects', 'end_cause', 'ended_dt32_by_piece_exit', 'deepest', 'ladder_stop', 'node', 'ref_sha', 'table_sha', 'notes']
    td = os.path.join(out, 'tables')
    _write(os.path.join(td, 'all_runs_section8.csv'), cols_all, ALL)
    schemes_cmp = list(plan['comparators']) + ['ETDRK4']
    # ladders
    L = []
    for (cell, sch) in sorted({(r['cell'], r['scheme']) for r in Cm + E}):
        g = sorted([r for r in Cm + E if r['cell'] == cell and r['scheme'] == sch and (r['source'] != 'final 1-D job (reused)' or r.get('run_kind') == 'ladder')],
                   key=lambda r: r['N'])
        prev = None
        for r in g:
            o = None
            if prev and ok_row(prev) and ok_row(r) and prev['err_l2'] > 0 and r['err_l2'] > 0:
                o = math.log(prev['err_l2'] / r['err_l2']) / math.log(r['N'] / prev['N'])
            L.append(dict(r, err_l2_n=r['err_l2'], err_linf_n=r['err_linf'], order_l2_n=o)); prev = r
    _write(os.path.join(td, 'comparator_ladders.csv'), ['cell', 'fam', 'M', 'scheme', 'N', 'dt', 'status', 'err_l2_n', 'err_linf_n', 'order_l2_n',
                                                         'C_recost', 'C_recost_with_start', 'notes', 'source', 'rung', 'C_start_recost', 'ref_floor',
                                                         'wall', 'ladder_stop'], L)
    HL = []
    for cell in sorted({r['cell'] for r in H}):
        prev = None
        for r in sorted([r for r in H if r['cell'] == cell], key=lambda r: r['N']):
            o = None
            if prev and ok_row(prev) and ok_row(r) and prev['err_l2'] > 0 and r['err_l2'] > 0:
                o = math.log(prev['err_l2'] / r['err_l2']) / math.log(r['N'] / prev['N'])
            HL.append(dict(r, err_l2_n=r['err_l2'], err_linf_n=r['err_linf'], order_l2_n=o, passes_per_step_n=r.get('passes_per_step'),
                           fell_back_n=r.get('fell_back'), exit_rejects_n=r.get('exit_rejects'),
                           near_floor=(r['err_l2'] is not None and r['ref_floor'] is not None and r['err_l2'] < 100 * r['ref_floor'])))
            prev = r
    _write(os.path.join(td, 'herm_ladders.csv'), ['cell', 'fam', 'M', 'N', 'dt', 'rung', 'series', 'err_l2_n', 'err_linf_n', 'order_l2_n', 'C_recost',
                                                  'C_start_recost', 'C_recost_with_start', 'passes_per_step_n', 'fell_back_n', 'exit_rejects_n',
                                                  'piece_exit_tests', 'piece_exit_rejects', 'end_cause', 'exit_tests', 'deepest', 'near_floor', 'status', 'wall', 'notes'], HL)
    # equal error (recost), the final job's rule
    def cheapest(rows, norm, tgt):
        m = [r for r in rows if ok_row(r) and r.get('err_' + norm) is not None and r['err_' + norm] <= tgt and r.get('C_recost') is not None]
        return min(m, key=lambda r: r['C_recost']) if m else None
    W = []
    for cell in sorted(cells_in, key=lambda c: (ORDER_KEYS.index(keyof(c)), Mof(c))):
        hr = [r for r in H if r['cell'] == cell]
        for norm in ('l2', 'linf'):
            for tgt in TARGETS:
                h = cheapest(hr, norm, tgt)
                row = dict(cell=cell, case=CASE_WORDS[keyof(cell)], M=Mof(cell), norm=norm, target=tgt,
                           HERM_status='reached' if h else 'not_reached', HERM_N=h['N'] if h else None, HERM_cost=h['C_recost'] if h else None)
                best = None
                for s in schemes_cmp:
                    sr = [r for r in Cm + E if r['cell'] == cell and r['scheme'] == s]
                    if not sr: row.update({f'{s}_status': 'not run', f'{s}_cost': None, f'{s}_N': None, f'{s}_ratio': None}); continue
                    b = cheapest(sr, norm, tgt)
                    row[f'{s}_status'] = 'reached' if b else 'not_reached'
                    row[f'{s}_cost'] = b['C_recost'] if b else None; row[f'{s}_N'] = b['N'] if b else None
                    row[f'{s}_ratio'] = (b['C_recost'] / h['C_recost']) if (b and h) else None
                    if b and (best is None or b['C_recost'] < best[1]): best = (s, b['C_recost'], b['N'])
                row.update(best_cmp=best[0] if best else None, best_cmp_cost=best[1] if best else None, best_cmp_N=best[2] if best else None)
                if h and best: row.update(best_cmp_over_HERM=best[1] / h['C_recost'], winner='HERM' if h['C_recost'] < best[1] else best[0])
                elif h: row.update(best_cmp_over_HERM=None, winner='HERM (no comparator reached)')
                elif best: row.update(best_cmp_over_HERM=None, winner=best[0] + ' (HERM not reached)')
                else: row.update(best_cmp_over_HERM=None, winner='none reached')
                W.append(row)
    wcols = ['cell', 'case', 'M', 'norm', 'target', 'HERM_status', 'HERM_N', 'HERM_cost']
    for s in schemes_cmp: wcols += [f'{s}_status', f'{s}_cost', f'{s}_N', f'{s}_ratio']
    wcols += ['best_cmp', 'best_cmp_cost', 'best_cmp_N', 'best_cmp_over_HERM', 'winner']
    _write(os.path.join(td, 'equal_error_recost_wide.csv'), wcols, W)
    # slopes
    S = []
    for cell in sorted(cells_in, key=lambda c: (ORDER_KEYS.index(keyof(c)), Mof(c))):
        for s in ['HERM31new'] + schemes_cmp:
            if s == 'HERM31new': g = [r for r in H if r['cell'] == cell and not int(r.get('fell_back') or 0)]
            else: g = [r for r in Cm + E if r['cell'] == cell and r['scheme'] == s]
            if not g: continue
            for norm in ('l2', 'linf'):
                sl, n = slope(g, norm)
                S.append(dict(cell=cell, case=CASE_WORDS[keyof(cell)], M=Mof(cell), scheme=s, norm=norm, order=P.ORDERS.get(s), slope=sl, runs_in_band=n,
                              runs_total=len(g), rule='LS log err vs log dt, 1e-11 < err < 1e-2, >= 3 runs' +
                              ('; HERM runs with a recomputed step (steps_fell_back > 0) left out' if s == 'HERM31new' else '')))
    _write(os.path.join(td, 'slopes.csv'), ['cell', 'case', 'M', 'scheme', 'norm', 'order', 'slope', 'runs_in_band', 'runs_total', 'rule'], S)
    checks = consistency(out, plan, T, H, Cm, E, problems)
    with open(os.path.join(td, 'checks.json'), 'w') as fh: json.dump(checks, fh, indent=1, default=str)
    answers(out, W, schemes_cmp, checks)
    return checks


def consistency(out, plan, T, H, Cm, E, problems):
    c = dict(problems=problems)
    kinds = {}
    for t in T:
        e = rj(os.path.join(t['dir'], 'end.json')) or {}
        k = kinds.setdefault(t['kind'], dict(planned=0, end_json=0, final=0, ok=0))
        k['planned'] += 1; k['end_json'] += bool(e); k['final'] += bool(e.get('final')); k['ok'] += bool(e.get('ok'))
    c['task_counts'] = kinds
    g = rj(os.path.join(out, 'tasks', 'gate', 'end.json')) or {}
    c['gate'] = dict(verdict=g.get('verdict'), why=g.get('why'))
    short_runs = []
    for t in T:
        if t['kind'] != 'cmp': continue
        n = sum(1 for r in Cm if r['cell'] == short(t['cell']) and r['scheme'] == t['scheme'])
        if n < len(t['herm_N']): short_runs.append(f"{short(t['cell'])} {t['scheme']}: {n} runs < {len(t['herm_N'])} HERM N")
    c['cmp_units_with_fewer_runs_than_herm_N'] = short_runs
    nh = sum(1 for t in T if t['kind'] == 'herm'); c['herm_rows'] = dict(planned=nh, rows=len(H))
    bad = []
    for r in H + Cm:
        if not ok_row(r): continue
        for k in ('err_l2', 'err_linf', 'C_recost', 'C_start_recost', 'wall', 'ref_floor'):
            if r.get(k) is None or not math.isfinite(float(r[k])): bad.append(f"{r['cell']} {r['scheme']} N {r['N']}: {k} not finite")
    c['nonfinite_key_columns_on_ok_rows'] = bad[:200]; c['nonfinite_count'] = len(bad)
    mism = []; mx = 0.0
    for r in H + Cm:
        a, b = r.get('C_recost'), r.get('C_recomputed')
        if a is None or b is None: continue
        d = abs(a - b) / max(abs(a), 1e-300); mx = max(mx, d)
        if d > 1e-9: mism.append(f"{r['cell']} {r['scheme']} N {r['N']}: C {a} vs recomputed {b}")
    c['C_recomputed_max_rel_diff'] = mx; c['C_recomputed_mismatches'] = mism[:200]
    c['rows'] = dict(herm=len(H), new_comparators=len(Cm), etdrk4_reused=len(E))
    # Sanaa 28 Dec: runs that end at dt/32 because of piece exit rejections alone (vs the other piece failure tests)
    ec = {}
    for r in H: ec[str(r.get('end_cause'))] = ec.get(str(r.get('end_cause')), 0) + 1
    c['herm_end_cause_counts'] = ec
    c['herm_runs_ended_dt32_by_piece_exit'] = sum(1 for r in H if r.get('end_cause') == 'dt32_piece_exit')
    c['herm_runs_ended_dt32_by_piece_exit_per_cell'] = {cl: sum(1 for r in H if r['cell'] == cl and r.get('end_cause') == 'dt32_piece_exit')
                                                        for cl in sorted({r['cell'] for r in H})}
    c['herm_runs_ended_dt32_by_piece_exit_list'] = [f"{r['cell']} N {r['N']}" for r in H if r.get('end_cause') == 'dt32_piece_exit']
    if any(r.get('end_cause') is None for r in H): problems.append('HERM run without end_cause')
    c['status_counts'] = {}
    for r in H + Cm: c['status_counts'][f"{r['scheme']}:{r['status']}"] = c['status_counts'].get(f"{r['scheme']}:{r['status']}", 0) + 1
    c['ok'] = not (problems or bad or mism or short_runs) and c['gate']['verdict'] == 'PASS'
    return c


def answers(out, W, schemes, checks):
    L = ['# ANSWERS (Stage 1, one dimension): numbers only, from tables/equal_error_recost_wide.csv (recost basis, start-up excluded)', '',
         f"Gate: {checks['gate']['verdict']}. Consistency checks ok: {checks['ok']} (tables/checks.json).", '',
         'Tolerances (Sanaa 28 Dec): piece tolerance tol_p = 1e-7 in every HERM(3,1) run; full-step tolerance 3e-10. The final 1-D job ran '
         'the Burgers sine-decay case with tol_p 3e-10 (the other three cases with 1e-7): its HERM rows for that case are not the same setting.', '',
         '## New HERM(3,1): runs that end at dt/32 because of piece exit rejections alone', '',
         f"- {checks['herm_runs_ended_dt32_by_piece_exit']} of {checks['rows']['herm']} HERM runs "
         f"(end causes: {json.dumps(checks['herm_end_cause_counts'], sort_keys=True)}; "
         "dt32_other_piece_test = the dt/32 piece failed one of the existing piece failure tests).",
         '- per cell: ' + (', '.join(f'{k} {v}' for k, v in checks['herm_runs_ended_dt32_by_piece_exit_per_cell'].items() if v) or 'none'),
         '']
    L += ['## Table 8: work of each comparator relative to HERM(3,1) at eps_T = 1e-8 (relative l2), M = 1024', '',
          '| case | HERM(3,1) C | ' + ' | '.join(schemes) + ' |', '|---|---|' + '---|' * len(schemes)]
    for k in ORDER_KEYS:
        r = next((x for x in W if x['cell'] == f'{k}__M1024' and x['norm'] == 'l2' and x['target'] == 1e-8), None)
        if not r: continue
        f = lambda v: '' if v is None else f'{v:.3g}'
        L.append(f"| {CASE_WORDS[k]} | {f(r['HERM_cost'])} | " + ' | '.join(
            (f(r.get(f'{s}_ratio')) if r.get(f'{s}_ratio') is not None else r.get(f'{s}_status', '')) for s in schemes) + ' |')
    L += ['', '## Largest error below which HERM(3,1) needs the least work in every case (relative l2; decade targets 1e-4 .. 1e-10)', '']
    for M in (256, 512, 1024, 2048):
        per = []
        for k in ORDER_KEYS:
            g = sorted([x for x in W if x['cell'] == f'{k}__M{M}' and x['norm'] == 'l2'], key=lambda x: -x['target'])
            if not g: continue
            best = None
            for i, x in enumerate(g):
                if all(y['winner'] == 'HERM' for y in g[i:]): best = x['target']; break
            per.append((k, best))
        if not per: continue
        allc = [b for _, b in per]
        overall = None if any(b is None for b in allc) else min(allc)
        L.append(f"- M {M}: every case: {('%.0e' % overall) if overall else 'none (some case has no such error)'}; per case: " +
                 ', '.join(f"{CASE_WORDS[k]} {('%.0e' % b) if b else 'none'}" for k, b in per))
    L += ['', '## Range over the four grids of the ratio comparator / HERM(3,1) at eps_T = 1e-8 (relative l2)', '']
    for k in ORDER_KEYS:
        for s in schemes:
            v = [x.get(f'{s}_ratio') for x in W if keyof(x['cell']) == k and x['norm'] == 'l2' and x['target'] == 1e-8 and x.get(f'{s}_ratio') is not None]
            if v: L.append(f"- {CASE_WORDS[k]}, {s}: {min(v):.3g} .. {max(v):.3g} ({len(v)} grids)")
    L += ['', '## Cells in which a comparator needs less work than HERM(3,1) (spec rule 0.5)', '']
    for x in W:
        if x['winner'] not in ('HERM', 'HERM (no comparator reached)', 'none reached'):
            L.append(f"- {x['cell']} {x['norm']} {x['target']:.0e}: {x['winner']} (best / HERM = {x['best_cmp_over_HERM']})")
    open(os.path.join(out, 'ANSWERS.md'), 'w').write('\n'.join(L) + '\n')


# ------------------------------------------------------------------------------------------------ wall / disk estimate (preflight)
def estimate(T):
    """CPU time model (preflight; numbers for the README). Comparator per-step wall on mseas = the final job's ARK3 median per-step
    wall of the cell x the laptop ratio (scheme / ARK3, same case, M 256; a scheme whose laptop calibration run failed takes its
    median ratio over the other cases). Runs = HERM N + doublings. 'likely': doublings predicted from the laptop error at the largest
    HERM N (M 256) with the design order (a calibration run that failed -> 3 doublings: stability reached, then accurate, as measured
    for Adams-Pade on the periodic cases); 'upper': every unit doubles to N = 2^20 (each run capped at the 3600 s wall guard).
    HERM = the final job's mean HERM wall per run of the cell. Disk: 6 kB per comparator run, 0.1 MB + 2 kB per step per HERM run."""
    import statistics
    import st1_plan as P
    cal = json.load(open(os.path.join(HERE, 'reused', 'estimate_calibration.json')))
    ok_ratio = {}
    for k, d in cal['ratio_to_ark3'].items():
        for s_, v in d.items():
            if cal['err_at_largest_herm_N'][k].get(s_) is not None: ok_ratio.setdefault(s_, []).append(v)
    out = {}
    for mode in ('likely', 'upper'):
        cpu = 0.0; runs = hr = cr = 0; disk = 0.0; longest = (0.0, '')
        for t in T:
            cs = short(t['cell']) if t['kind'] != 'gate' else ''
            if t['kind'] == 'herm':
                cpu += cal['herm_wall_s_per_run'].get(cs, 30.0); runs += 1; hr += 1; disk += 0.1e6 + 2e3 * int(t['N'])
            elif t['kind'] == 'cmp':
                k = keyof(cs); s_ = t['scheme']; e = cal['err_at_largest_herm_N'][k].get(s_)
                ratio = cal['ratio_to_ark3'][k][s_] if e is not None else statistics.median(ok_ratio[s_])
                rate = cal['ark3_step_s_mseas'][cs] * ratio
                Ns = list(t['herm_N']); dmax = int(math.log2(P.NMAX / max(Ns)))
                if t.get('no_doubling'): d = 0
                elif mode == 'upper': d = dmax
                elif e is None: d = min(3, dmax)
                else:
                    thr = P.threshold(cal['ref_floor'].get(cs, 0.0))
                    d = 0 if e < thr else min(int(math.ceil(math.log2(e / thr) / P.ORDERS[s_])), dmax)
                Nall = Ns + [max(Ns) * 2 ** i for i in range(1, d + 1)]
                w = sum(min(n * rate, P.RUN_WALL_CAP_S) for n in Nall); cpu += w; runs += len(Nall); cr += len(Nall); disk += 6e3 * len(Nall)
                if w > longest[0]: longest = (w, f'{cs} {s_}')
            else: cpu += 600.0
        out[mode] = dict(cpu_h=cpu / 3600.0, runs=runs, herm_runs=hr, cmp_runs=cr, disk_gb=disk / 1e9, longest_unit_h=longest[0] / 3600.0,
                         longest_unit=longest[1])
    r = dict(out['likely']); r['upper'] = out['upper']
    return r
