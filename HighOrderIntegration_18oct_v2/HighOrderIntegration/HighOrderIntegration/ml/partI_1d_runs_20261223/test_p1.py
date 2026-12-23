"""test_p1.py -- light checks of the Part I job, ONE at a time, on the deployed folder (real modules, real writers):
  python -s test_p1.py rungs                 extra-rung generation (5 log-spaced dt strictly inside each spec bracket) + integer N
  python -s test_p1.py gate                  evolution-gate rule
  python -s test_p1.py columns DELIVERY_CSV  all_runs.csv column parity with the 23 Dec delivery
  python -s test_p1.py plan                  the full plan builds (task counts, dependencies resolvable); writes nothing
  python -s test_p1.py pool WORKDIR          tiny pool: 3 real tasks (reference F6 M 256 T 1; identity HERM N 16; identity ARK3 / BDF4
                                             N 16): reproduces the stored errors and the stored + recost costs; then assemble
  python -s test_p1.py resume WORKDIR        the same pool again: every task skipped (final end.json), nothing run
  python -s test_p1.py mini WORKDIR          the real block-A path on the heated rod at M 256 (T_f 1.5): reference, gate, B2, HERM
                                             N 20 and 40 (errors at t = 0.3 .. 1.5), ARK3 unit cut by a 1-minute unit budget; assemble
PYTHONPATH must hold the pinned package (pinned/7131a955_wt20261030); HOI_BACKEND=banded."""
import os, sys, json, math, csv, time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
os.environ.setdefault('HOI_BACKEND', 'banded'); os.environ.setdefault('HOI_EXPECT_BACKEND', 'banded')
import p1_plan as P


def ok(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    return bool(cond)


def t_rungs():
    good = True
    for c in P.cells():
        lad = c['ladder']
        good &= ok(all(r['integral'] for r in lad), f"{c['cell']}: every stored / fill-in rung gives integer N = N_stored x T_f / T ({[r['N'] for r in lad]})")
        good &= ok(all(abs(r['dt'] - c['T_stored'] / r['N_stored']) < 1e-12 for r in lad), f"{c['cell']}: ladder dt = stored dt")
        if not c['bracket']: good &= ok(not c['extra'], f"{c['cell']}: no bracket -> no extra rung (heated rod)"); continue
        ex = c['extra']; nf, nb = c['bracket']; dlo, dhi = c['T_stored'] / nf, c['T_stored'] / nb
        sb = P.SPEC_BRACKET_DT[c['key']].get(c['M'], P.SPEC_BRACKET_DT[c['key']][None])
        good &= ok(abs(dlo - sb[0]) < 6e-5 and abs(dhi - sb[1]) < 6e-5, f"{c['cell']}: bracket ({dlo:.5f}, {dhi:.5f}) = spec {sb}")
        good &= ok(len(ex) == 5 and all(dlo < e['dt'] < dhi for e in ex), f"{c['cell']}: 5 extra dt strictly inside: {[round(e['dt'], 5) for e in ex]}")
        r = [ex[i + 1]['dt_target'] / ex[i]['dt_target'] for i in range(4)]
        good &= ok(max(r) - min(r) < 1e-12 and abs(ex[0]['dt_target'] / dlo - r[0]) < 1e-12, f"{c['cell']}: targets equally spaced in log dt (ratio {r[0]:.5f})")
        good &= ok(all(abs(e['dt'] * e['N'] - c['T_f']) < 1e-12 for e in ex), f"{c['cell']}: extra N = round(T_f / dt) {[e['N'] for e in ex]}, run dt = T_f / N")
        good &= ok(max(abs(e['dt'] / e['dt_target'] - 1) for e in ex) < 0.01, f"{c['cell']}: rounding moves dt by < 1 % (max {max(abs(e['dt'] / e['dt_target'] - 1) for e in ex):.2%})")
    z = [c for c in P.cells() if c['key'] == 'F9_zeldovich'][0]
    good &= ok(z['T_f'] == 3.0 and all(r['integral'] for r in z['ladder']), f"Zeldovich T_f = {z['T_f']} (built in), ladder N {[r['N'] for r in z['ladder']]}, extra N {[r['N'] for r in z['extra']]}")
    good &= ok({k: P.series_of(k) for k in P.ORDER} == {'F1_n1': 'ptol1e-7_B19', 'F6_n0p7': 'ptol1e-7_B19', 'F3_sindecay_n0': 'ptol3e-10_B19',
               'F9_zeldovich': 'ptol1e-7_B19', 'F5_S10_k0p02_n1': 'ptol1e-7_B19'}, f"series per case {[(k, P.series_of(k)) for k in P.ORDER]}")
    n, integ = P.scale_N(3, 1.0, 1.5)
    good &= ok(not integ, f'a non-integer N_stored x T_f / T (3 x 1.5 / 1 = 4.5) is flagged non-integral (rounded {n}); none occurs in the plan')
    try: P.extra_rungs(1.0, 5.0, 101, 100, []); good &= ok(False, 'a bracket too narrow for 5 distinct N must raise')
    except ValueError as e: good &= ok(True, f'a bracket too narrow for 5 distinct N raises: {e}')
    return good


def t_gate():
    g = True
    g &= ok(P.gate_decision(0.5, False, False)[0] == 'run', 'evolving case runs')
    g &= ok(P.gate_decision(5e-4, False, False)[0] == 'stop', 'ratio < 1e-3 stops (steady)')
    g &= ok(P.gate_decision(0.5, True, False, 4.2)[0] == 'stop', 'burnt front stops (trivial)')
    g &= ok(P.gate_decision(0.5, False, True)[0] == 'stop', 'relaxed state stops (trivial)')
    g &= ok(P.gate_decision(float('nan'), False, False)[0] == 'stop', 'non-finite ratio stops')
    return g


def t_columns(delivery):
    import p1_assemble as AS
    head = next(csv.reader(open(delivery, encoding='utf-8')))
    g = ok(AS.COLS == head, f'all_runs.csv: the 40 delivery columns, same order ({len(head)})')
    g &= ok(not (set(AS.ADDED) & set(head)), f'appended columns are new: {AS.ADDED}')
    import p1_assemble as AS2
    eqh = ['cell', 'case_words', 'norm', 'target', 'basis', 'scheme', 'status', 'N', 'dt', 'err', 'cost', 'ratio_to_HERM', 'run_kind', 'near_floor']
    g &= ok(AS2.EQC == eqh, 'equal_error.csv: the delivery columns')
    return g


def t_plan():
    import p1_job as J
    plan, T = J.build_plan(os.path.join(HERE, '_never_written'), b1=False, expected=os.path.join(HERE, 'expected', 'expected_identity.json'),
                           stored_ref_dir='/stored/refs')
    ids = {t['id'] for t in T}
    g = ok(all(d in ids for t in T for d in t['deps']), f"plan: {len(T)} tasks, every dependency in the plan; {json.dumps(plan['counts'], sort_keys=True)}")
    g &= ok(not os.path.exists(os.path.join(HERE, '_never_written')), 'plan building writes nothing')
    _p, T1 = J.build_plan(os.path.join(HERE, '_never_written'), b1=True, expected=None)
    b1 = [t for t in T1 if t.get('b1')]
    g &= ok(len([t for t in b1 if t['kind'] == 'ref']) == 18, f'B1: 18 settings x grids, {len(b1)} tasks; dt N list {P.b1_dts()}')
    bad = J.check_prices(os.path.join(HERE, 'prices'), {(t['family'], t['M']) for t in T})
    g &= ok(not bad, f'price tables of every (family, M) present in both bases and sha-checked {bad[:3]}')
    return g


def tiny_tasks(work):
    import p1_job as J
    e = json.load(open(os.path.join(HERE, 'expected', 'expected_identity.json')))['F6_n0p7']
    sc = P.make_case('F6_n0p7', 256, 1.0, case_id='F6_n0p7__M256')
    pd = J.price_dirs(os.path.join(HERE, 'prices')); refs = os.path.join(work, 'references')
    T = [dict(id='ref__F6_n0p7__M256', kind='ref', cell=sc['case_id'], family='F6', M=256, case=sc, deps=[]),
         dict(id=f"ident_herm__F6_n0p7__M256__N{e['herm']['N']:05d}", kind='ident_herm', cell=sc['case_id'], family='F6', M=256, case=sc,
              N=e['herm']['N'], piece_tol=P.PIECE_TOL['F6_n0p7'], series=P.series_of('F6_n0p7'), expected=e['herm'], ref_dir=refs, price_dirs=pd, deps=['ref__F6_n0p7__M256']),
         dict(id='ident_cmp__F6_n0p7__M256', kind='ident_cmp', cell=sc['case_id'], family='F6', M=256, case=sc, expected=e['cmp'],
              ref_dir=refs, price_dirs=pd, deps=['ref__F6_n0p7__M256'])]
    for t in T: t['dir'] = os.path.join(work, 'tasks', t['id']); t['mem_mb'] = P.mem_guess_mb(t['kind'], 'F6', 256)
    plan = dict(tasks=[t['id'] for t in T], n_tasks=3, counts=J.counts(T), b1=False)
    J.write_plan(work, plan, T)
    return J, T


def t_pool(work):
    J, T = tiny_tasks(work); t0 = time.time()
    left = J.run_pool(work, T, workers=2, slots=2, deadline=None)
    g = ok(not left, f'tiny pool: 3 tasks final in {time.time() - t0:.0f} s (2 workers, 1 thread each)')
    for t in T:
        e = json.load(open(os.path.join(t['dir'], 'end.json')))
        g &= ok(e.get('final') and e.get('thread_pins', {}).get('OMP_NUM_THREADS') == '1', f"{t['id']}: final, thread pins asserted ({e.get('status')})")
        if t['kind'] == 'ident_herm':
            g &= ok(e.get('series') == 'ptol1e-7_B19' and e.get('piece_tol_flag') is False, f"HERM identity run series {e.get('series')}")
            for k, v in e['compare'].items(): ok(v['ok'], f"  HERM {e.get('series')} N {t['N']} {k}: got {v['got']} stored {v['stored']} rel {v['rel_diff']}")
        if t['kind'] == 'ident_cmp':
            for s, r in e['per_scheme'].items():
                if r.get('error'): ok(False, f"  {s} N 16: {r['error']}")
                for k, v in (r.get('compare') or {}).items(): ok(v['ok'], f"  {s} N 16 {k}: got {v['got']} stored {v['stored']} rel {v['rel_diff']}")
    return g


def t_resume(work):
    J, T = tiny_tasks(work)
    before = {t['id']: os.path.getmtime(os.path.join(t['dir'], 'end.json')) for t in T}
    left = J.run_pool(work, T, workers=2, slots=2, deadline=None)
    after = {t['id']: os.path.getmtime(os.path.join(t['dir'], 'end.json')) for t in T}
    return ok(not left and before == after, 'resume: every task skipped (end.json untouched), nothing run')


def t_mini(work):
    import p1_job as J, p1_assemble as AS
    _plan, T = J.build_plan(work, only={'F1_n1__M256'}, expected=None)
    keep = {'ref', 'gate', 'b2'}
    herm = [t for t in T if t['kind'] == 'herm' and t['N'] in (20, 40)]
    cmp_ = [t for t in T if t['kind'] == 'cmp' and t['scheme'] == 'ARK3'][0]
    cmp_ = dict(cmp_, unit_budget_h=1.0 / 60, deps=[d for d in cmp_['deps'] if not d.startswith('herm') ] + [h['id'] for h in herm],
                herm_end_files=[os.path.join(h['dir'], 'end.json') for h in herm])
    T = [t for t in T if t['kind'] in keep] + herm + [cmp_]
    plan = dict(tasks=[t['id'] for t in T], n_tasks=len(T), counts=J.counts(T), b1=False)
    J.write_plan(work, plan, T); t0 = time.time()
    left = J.run_pool(work, T, workers=2, slots=2, deadline=None)
    g = ok(not left, f'mini: {len(T)} tasks final in {time.time() - t0:.0f} s')
    e = {t['kind'] + str(t.get('N', '')): json.load(open(os.path.join(t['dir'], 'end.json'))) for t in T}
    g &= ok(e['gate']['decision'] == 'run', f"gate: {e['gate']['decision']} ratio {e['gate']['ratio_Tf_over_Tstored']:.3g}")
    g &= ok(len(e['b2']['rows']) == 3, f"B2 rows: {[(r['time'], round(r['spectral_radius_L'], 1), round(r['spectral_radius_remainder'], 3)) for r in e['b2']['rows']]}")
    for N in (20, 40):
        h = e[f'herm{N}']; se = h.get('snapshot_errors') or {}
        g &= ok(h['final'] and h['run_row']['status'] == 'completed', f"HERM N {N}: completed, err {h['run_row']['err_rel_l2']}, C_recost {h.get('C_recost')}, C_start_recost {h.get('C_start_recost')}")
        g &= ok(len(se) == 5 and all(se.values()), f"HERM N {N}: errors at t = 0.3..1.5 {[(k, '%.2e' % v[0]) for k, v in se.items() if v]}")
        g &= ok(abs(se['1.5'][0] / float(h['run_row']['err_rel_l2']) - 1) < 1e-9, f"HERM N {N}: error at t = 1.5 = the final-time error (consistency)")
        g &= ok(not h.get('plot_modules_imported'), 'no plotting module imported')
    c = e['cmp']
    g &= ok(c['final'], f"ARK3 unit: {c.get('status')} stop '{c.get('stop')}' runs {c.get('n')}")
    AS.assemble(work)
    rows = list(csv.DictReader(open(os.path.join(work, 'tables', 'all_runs.csv'), encoding='utf-8')))
    g &= ok(rows and list(rows[0].keys()) == AS.COLS + AS.ADDED, f'all_runs.csv: {len(rows)} rows, columns = delivery 40 + {len(AS.ADDED)} appended')
    ark = [r for r in rows if r['scheme'] == 'ARK3']
    g &= ok(ark and all(r['err_l2_t1.5'] not in ('', 'not recorded') for r in ark if r['run_kind'] == 'ladder' and r['finished'] == 'True'),
            f"ARK3 finished ladder rows carry the t = 1.5 error: {[(r['N'], r['run_kind'], r['status'], r['err_l2'][:9], r['err_l2_max_over_t'][:9]) for r in ark]}")
    hr = [r for r in rows if r['scheme'] == 'HERM']
    g &= ok(all(abs(float(r['C_recost_with_start']) - float(r['C_recost']) - float(r['C_start_recost'])) < 1e-9 for r in hr + ark),
            'with-start cost = cost + start cost, both tables')
    eqr = list(csv.DictReader(open(os.path.join(work, 'tables', 'equal_error.csv'), encoding='utf-8')))
    g &= ok(len(eqr) > 0, f"equal_error.csv: {len(eqr)} rows; bases {sorted({r['basis'] for r in eqr})}")
    return g


if __name__ == '__main__':
    w = sys.argv[1]
    r = dict(rungs=t_rungs, gate=t_gate, plan=t_plan)[w]() if w in ('rungs', 'gate', 'plan') else \
        dict(columns=t_columns, pool=t_pool, resume=t_resume, mini=t_mini)[w](sys.argv[2])
    print('ALL PASS' if r else 'SOME FAILED', flush=True); sys.exit(0 if r else 1)
