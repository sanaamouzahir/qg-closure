"""test_hl_records_driver.py -- the records (hl_records.py), the driver (hl_driver.py) and the piece_tol switch of hermLOCKED 1-D,
on the toys of test_hermlocked_1d.py (M = 64, seconds each; no campaign run, no reference, no stored price table).
    HL_MAIN=<root holding the production package> python -B test_hl_records_driver.py
(R) records on / off: states, counters, ledger, bookkeeping kinds, e_log, run metrics, rules tag and the hermLOCKED counters are
    identical bit for bit, on every toy, flags off and flags on, with and without forced rejections.
(C) the Section 10 record checks pass on every recorded toy (lock checks on the flags-on runs); exit values on every exit test.
(P) pricing algebra with a synthetic price table (every key 1 f): C = hermes_core.price_record, the components sum to C.
(W) the CSV headers are exactly the Section 9 lists; the README defines every column; the provenance hashes hermlocked.py.
(D) driver: the 60 cells (52 + 8), the plan rungs (stored + fill-in, short flag), the plan is written before a run, REFUSED_OPTS.
(S) the piece_tol switch: off = today bit for bit (default); alone it changes only the piece tolerance (the ramp and the full
    steps are untouched; every accepted piece stops at 3e-10 and not before); it is not in FLAGS_LOCKED."""
import os, sys, math, json, csv, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_hermlocked_1d as T0

OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print('%s %s' % ('OK  ' if cond else 'FAIL', name), flush=True)


def hl_counters(s):
    return (s.n_exit_tests, s.n_reject_exit, s.n_threshold_only_steps, s.n_retry_removed, s.n_slow_ignored,
            json.dumps(s.exit_log, sort_keys=True, default=str))


def run_rec(H, flags, case, Nt, inject=(), record=True):
    import hl_records as R
    box = {}
    def hook(s):
        if record: box['rec'] = R.HLRecorder(f'{case}_{Nt}').attach(s)
    out = T0.run(T0.hl(H, flags), case, Nt, inject=inject, hooks=hook)
    if record: box['rec'].finish()
    return out, box.get('rec')


def test_identity(H):
    sets = [(case, Nt, ()) for case, Nt in T0.TOYS] + [('F1', 16, (3, 7)), ('F3', 24, (5,))]
    for fname, flags in (('off', H.FLAGS_TODAY), ('on', H.FLAGS_LOCKED)):
        for case, Nt, inj in sets:
            a, _ = run_rec(H, flags, case, Nt, inj, record=False)
            b, rec = run_rec(H, flags, case, Nt, inj, record=True)
            d = T0.diff(a, b) or ('hermLOCKED counters' if hl_counters(a[0]) != hl_counters(b[0]) else '')
            check('(R) records on == off, flags %s, %s Nt %d%s: %s (pass rows %d, exit tests %d)' % (
                fname, case, Nt, ' injected %s' % (inj,) if inj else '', d or 'bit-identical', len(rec.passes), len(rec.exit_tests)), not d)


def test_checks(H):
    import hl_records as R
    for fname, flags in (('off', H.FLAGS_TODAY), ('on', H.FLAGS_LOCKED)):
        for case, Nt in T0.TOYS:
            (s, u, f), rec = run_rec(H, flags, case, Nt)
            eq = T0._eq(case)
            meta = dict(status=('ok' if u is not None else 'failed'), M_or_grid=64, N=Nt)
            row = R.run_row(s, rec, meta)
            ch = R.check_run(s, rec, row, float(eq.T), Nt, dict(s.hl_flags))
            bad = [(n, d) for n, ok, d in ch if not ok]
            check('(C) Section 10 record checks, flags %s, %s Nt %d (%s, %d checks, fallbacks %d, exit rejects %d): %s' % (
                fname, case, Nt, meta['status'], len(ch), s.c.nsubfb, row['exit_rejects'], bad[:2] or 'all pass'), not bad)
            if fname == 'on':
                ok = (len(rec.exit_tests) == s.n_exit_tests and sum(e['reject'] for e in rec.exit_tests) == s.n_reject_exit
                      and [(e['k'], e['T']) for e in rec.exit_tests if e['reject']] == [(x['k'], x['T']) for x in s.exit_log]
                      and all(e['kpj'] == (math.inf if e['j'] == math.inf else e['k'] + e['j']) for e in rec.exit_tests))
                nrow = sum(1 for r in rec.passes if r['kind'] == 'full' and isinstance(r['exit_T'], float) and math.isfinite(r['exit_T']))
                check('(C) exit values on every exit test, %s Nt %d: tests %d (pass rows with T %d), rejects %d = the scheme\'s' % (
                    case, Nt, len(rec.exit_tests), nrow, s.n_reject_exit), ok and nrow == len(rec.exit_tests))


def test_pricing(H):
    import hl_records as R
    for case, Nt, flags in (('F3', 8, H.FLAGS_LOCKED), ('F3', 24, H.FLAGS_TODAY), ('F3b', 6, H.FLAGS_LOCKED)):
        (s, u, f), rec = run_rec(H, flags, case, Nt)
        keys = {k for (_c, k) in s.c.led.counts} | {k for (_c, k) in s.c.led.bk_kinds}
        prices = {k: 1.0 for k in keys}; prices.setdefault('f', 1.0); prices.setdefault('axpy[n=64]', 1.0)
        row = R.run_row(s, rec, dict(status='ok' if u is not None else 'failed', M_or_grid=64, N=Nt), prices)
        ch = R.check_run(s, rec, row, float(T0._eq(case).T), Nt, dict(s.hl_flags), prices)
        bad = [(n, d) for n, ok, d in ch if not ok]
        parts = (row['C_predictor'] + row['C_passes'] + row['C_L_formation'] + row['C_estimate'] + row['C_rejected_attempts']
                 + row['C_pieces'] + row['C_other'])
        check('(P) pricing (synthetic table), %s Nt %d: C %.0f = sum of components %.0f, pieces %.0f, rejected attempts %.0f, '
              'estimate E^-1 actions %.0f; checks %s' % (case, Nt, row['C'], parts, row['C_pieces'], row['C_rejected_attempts'],
                                                         row['C_estimate_Einv_action'], bad[:2] or 'pass'),
              not bad and abs(parts - row['C']) < 1e-9 * row['C'] and abs(row['C_other']) <= 1e-9 * row['C'] and (s.c.nsubfb == 0) == (row['C_pieces'] == 0)
              and (s.c.nsubfb == 0 or row['C_rejected_attempts'] > 0))


def test_write(H):
    import hl_records as R, hl_driver as D
    (s, u, f), rec = run_rec(H, H.FLAGS_LOCKED, 'F3', 8)
    with tempfile.TemporaryDirectory() as td:
        meta = D.provenance(s, dict(s.hl_flags)); meta.update(status='ok', M_or_grid=64, N=8)
        row = R.run_row(s, rec, meta); R.write_run(td, rec, row); R.write_csv(os.path.join(td, 'runs.csv'), R.RUNS_CSV, [row])
        heads = {}
        for name in ('runs', 'steps', 'passes', 'pieces', 'start', 'steps_ledger'):
            with open(os.path.join(td, f'{name}.csv')) as fh: heads[name] = tuple(next(csv.reader(fh)))
        import section9 as S9
        same3d = all(heads[k][:len(cols)] == tuple(c for c, _ in cols) for k, cols in
                     (('runs', S9.RUNS), ('steps', S9.STEPS), ('passes', S9.PASSES), ('pieces', S9.PIECES), ('start', S9.START)))
        with open(os.path.join(td, 'run_row.json')) as fh: rj = json.load(fh)
        check('(W) CSV headers begin with exactly the shared Section 9 lists of the 3-D code (section9.py), then the 1-D ADDED columns (%s); '
              'run_row.json keys = runs.csv columns' % ', '.join(f'{k} {len(v)}' for k, v in heads.items()),
              all(heads[k] == R.SEC9[k] for k in heads) and same3d and heads['runs'][len(S9.RUNS):] == ('scheme', 'retries_removed', 'slow_passes_ignored', 'net', 'net_calls', 'net_fire_share', 'C_net', 'C_net_stored_timed')
              and set(rj) == set(R.RUNS_CSV))
        with open(os.path.join(td, 'passes.csv')) as fh: npr = sum(1 for _ in fh) - 1
        check('(W) passes.csv has one row per pass (%d = nnewton %d)' % (npr, s.c.nnewton), npr == s.c.nnewton)
    md = R.readme_columns_md()
    miss = [c for cols in list(R.SEC9.values()) + [R.PLAN_CSV] for c in cols if f'| {c} |' not in md]
    check('(W) every column has a README entry (missing %s)' % miss, not miss)
    hs = json.loads(meta['sha256_scheme_files'])
    check('(W) provenance: sha256 of hermlocked.py recorded (%s...) and = the loaded file; the scheme files include it; flags + switch recorded' % meta['sha256_hermlocked'][:12],
          meta['sha256_hermlocked'] == R.sha_lf(T0.HL_FILE) == hs['integrators/sanaa/hermlocked.py'] and 'piece_tol' in json.loads(meta['flag_states'])
          and meta['backend'] == s.lin.name)
    st = [x for x in rec.steps]
    check('(W) lock counters written for scheme hermLOCKED: exit tests %d, exit rejects %d, no-e_ref steps %d, retries removed %d, slow ignored %d' % (
        row['exit_tests'], row['exit_rejects'], row['steps_no_eref'], row['retries_removed'], row['slow_passes_ignored']),
          row['scheme'] == 'hermLOCKED' and row['exit_tests'] == s.n_exit_tests and row['steps_no_eref'] == s.n_threshold_only_steps and len(st) > 0)


def test_driver(H):
    import hl_driver as D
    cs = D.all_cases()
    n65, n66 = sum(c['job'] == D.JOB_RERUN for c in cs), sum(c['job'] == D.JOB_MISSING for c in cs)
    check('(D) the 60 cells: job 1904765 %d + job 1906611 %d' % (n65, n66), len(cs) == 60 and n65 == 52 and n66 == 8)
    st, fill = D.rungs_for((4, 6, 8, 12, 16, 32, 128))
    check('(D) fill-in rungs strictly between min and max stored: (4..128 general ladder) -> %s' % fill, fill == [24, 48, 64, 96])
    st, fill = D.rungs_for((24, 32, 48, 64))
    check('(D) fill-in on (24, 32, 48, 64) -> %s (none)' % fill, fill == [])
    with tempfile.TemporaryDirectory() as td:
        rc = D.main(['plan', '--out', td])
        with open(os.path.join(td, 'plan.csv')) as fh: rows = list(csv.DictReader(fh))
        heads = list(rows[0].keys())
        short = [r for r in rows if r['short'] == '1']
        check('(D) plan only: rc %d, %d rows, columns %s, short rows all N_t < 13 (%d), mseas-only cells flagged (%d rows), arm locked' % (
            rc, len(rows), heads[:6], len(short), sum('mseas' in r['stored_rungs_verification'] for r in rows)),
              rc == 0 and tuple(heads) == D.PLAN_COLUMNS and tuple(heads[:6]) == ('case', 'rung', 'arm', 'output_folder', 'condition', 'source')
              and all(int(r['rung']) < 13 for r in short) and all(r['arm'] == 'locked' for r in rows)
              and all(int(r['rung']) - 3 >= 10 for r in rows if r['short'] == '0') and not os.path.exists(os.path.join(td, 'runs')))
    eq = T0._eq('F1')
    bad = []
    for k in H.REFUSED_OPTS:
        try: D.build_scheme(eq, 'on', **{k: 1}); bad.append(k)
        except ValueError: pass
    try: D.build_scheme(eq, 'on', foo=1); bad.append('foo')
    except ValueError: pass
    check('(D) the driver refuses every REFUSED_OPTS option (%d) and any other option %s' % (len(H.REFUSED_OPTS), bad), not bad)
    # one toy through run_one (no reference, no prices): records written, checks pass
    case = dict(case_id='toy_F3__M64', key='toy_F3', family='F3', M=64, kw=dict(T0.CASES['F3'][1], M=64), ladder=(8,), job='toy')
    with tempfile.TemporaryDirectory() as td:
        row, ch, s, rec = D.run_one(case, 8, 'on', td, eq=T0._eq('F3'), refp={})
        files = sorted(os.listdir(D.run_dir(td, case['case_id'], 8, 'on')))
        bad = [n for n, ok, _ in ch if not ok]
        check('(D) run_one on a toy writes %s and runs.csv; checks %s' % (files, bad or 'all pass'),
              not bad and {'steps.csv', 'passes.csv', 'pieces.csv', 'start.csv', 'checks.json'} <= set(files)
              and os.path.isfile(os.path.join(td, 'runs.csv')))


def test_piece_tol(H):
    import hl_records as R
    check('(S) piece_tol is a switch outside the lock: not in FLAGS / FLAGS_LOCKED, default off, value 3e-10',
          'piece_tol' not in H.FLAGS and 'piece_tol' not in H.FLAGS_LOCKED and H.SWITCHES_DEFAULT['piece_tol'] is False and H.SWITCHES_DEFAULT['budget'] == 19
          and H.PIECE_TOL_SWITCH == 3e-10 and H.make_hermlocked(T0._eq('F1')).hl_flags['piece_tol'] is False)
    for case, Nt, inj in (('F3', 5, ()), ('F3', 8, ()), ('F1', 16, (3, 7))):
        a = T0.run(T0.prod, case, Nt, inject=inj); b = T0.run(T0.hl(H, dict(H.FLAGS_TODAY, piece_tol=False)), case, Nt, inject=inj)
        check('(S) all flags off, piece_tol off explicit == today, %s Nt %d: %s' % (case, Nt, T0.diff(a, b) or 'bit-identical'), not T0.diff(a, b))
    for case, Nt in (('F3', 5), ('F3', 8), ('F1', 16)):
        sa, sb = T0._tol_spy(), T0._tol_spy()
        a = T0.run(T0.hl(H, H.FLAGS_TODAY), case, Nt, hooks=sa.install)
        b = T0.run(T0.hl(H, dict(H.FLAGS_TODAY, piece_tol=True)), case, Nt, hooks=sb.install)
        ramp_same = [c['nd'] for c in sa.ramp] == [c['nd'] for c in sb.ramp]
        nfb = a[0].c.nsubfb
        first_fb = next((i for i, c in enumerate(sa.fb)), None)
        if nfb == 0:
            check('(S) piece_tol alone, %s Nt %d: no fallback -> identical (%s)' % (case, Nt, T0.diff(a, b) or 'bit-identical'), not T0.diff(a, b))
        else:
            # up to the first piece the runs agree; the first piece solve stops later (3e-10, not before), every piece accepted at 3e-10
            pre = sa.fb[0]['nd'] == sb.fb[0]['nd'][:len(sa.fb[0]['nd'])]
            check('(S) piece_tol alone, %s Nt %d: start ramp identical (%s), first piece agrees up to its 1e-7 stop (%s) and goes on '
                  '(passes %d -> %d), every accepted piece stops at 3e-10 nu (%s); pieces today stop at 1e-7 (%s)' % (
                      case, Nt, ramp_same, pre, len(sa.fb[0]['nd']), len(sb.fb[0]['nd']), sb.ok(sb.fb, 3e-10), sa.ok(sa.fb, 1e-7, first=True)),
                  ramp_same and pre and len(sb.fb[0]['nd']) > len(sa.fb[0]['nd']) and sb.ok(sb.fb, 3e-10) and sa.ok(sa.fb, 1e-7, first=True))
    # with the lock on: the record check reads the piece tolerance from the switch
    (s, u, f), rec = run_rec(H, dict(H.FLAGS_LOCKED, piece_tol=True), 'F3', 8)
    row = R.run_row(s, rec, dict(status='ok' if u is not None else 'failed', M_or_grid=64, N=8))
    ch = R.check_run(s, rec, row, float(T0._eq('F3').T), 8, dict(s.hl_flags))
    bad = [n for n, ok, _ in ch if not ok]
    check('(S) lock + piece_tol, F3 Nt 8: record checks pass with the 3e-10 piece tolerance (%s); hl_tags piece_tol %g, lock flags unchanged' % (
        bad or 'all', s.hl_tags['piece_tol']), not bad and s.hl_tags['piece_tol'] == 3e-10 and s.hl_tags['flags'] == H.FLAGS_LOCKED)



# ------------------------------------------------------------------------------------------------ late-evening rulings (18 Nov)
def _core_counter(box):
    def hook(s):
        f0 = s._step_core
        def sc(t, h):
            box['n'] = box.get('n', 0) + 1; return f0(t, h)
        s._step_core = sc
    return hook


def test_budget(H):
    """(B) budget switch: default 19 = the present build bit for bit; 13: an exit test rejects exactly when k + j > 13"""
    for case, Nt in (('F3', 24), ('F3', 10), ('F3b', 10), ('F1', 16)):
        a = T0.run(T0.hl(H, H.FLAGS_LOCKED), case, Nt); b = T0.run(T0.hl(H, dict(H.FLAGS_LOCKED, budget=19)), case, Nt)
        d = T0.diff(a, b) or ('hermLOCKED counters' if hl_counters(a[0]) != hl_counters(b[0]) else '')
        check('(B) budget 19 explicit == the default build, %s Nt %d: %s' % (case, Nt, d or 'bit-identical'), not d)
    import hl_records as R
    nrej = 0
    for case, Nt in (('F3', 24), ('F3', 10), ('F3', 12), ('F3b', 10), ('F3', 5)):
        (s, u, f), rec = run_rec(H, dict(H.FLAGS_LOCKED, budget=13), case, Nt)
        tests = rec.exit_tests; nrej += sum(e['reject'] for e in tests)
        bad = [e for e in tests if (e['kpj'] > 13) != e['reject'] or (e['reject'] and e['k'] < 2)]
        row = R.run_row(s, rec, dict(status='ok' if u is not None else 'failed', M_or_grid=64, N=Nt))
        ch = R.check_run(s, rec, row, float(T0._eq(case).T), Nt, dict(s.hl_flags))
        fails = [n for n, ok, _ in ch if not ok]
        check('(B) budget 13, %s Nt %d: %d exit tests, %d rejects, each reject iff k + j > 13 (%s); max attempt passes %d <= 14; checks %s' % (
            case, Nt, len(tests), sum(e['reject'] for e in tests), 'yes' if not bad else bad[:1], row['largest_pass_count_full_step_attempt'],
            fails or 'pass'), not bad and not fails and s.hl_tags['budget'] == 13)
    check('(B) budget 13 made at least one exit reject on the toys (%d)' % nrej, nrej > 0)
    bad = []
    for v in (15, 0, True, 19.5):
        try: H.make_hermlocked(T0._eq('F1'), flags=dict(H.FLAGS_LOCKED, budget=v)); bad.append(v)
        except ValueError: pass
    check('(B) budget other than 13 / 19 refused (%s)' % (bad or 'all refused'), not bad)


def test_no_quintic(H):
    """(Q) no_quintic: states bit-identical on / off; ledger differs by exactly 5 axpy + 1 scale per full-step attempt; off = today"""
    off = dict(H.FLAGS_LOCKED, no_quintic=False)
    for case, Nt, inj in (('F1', 16, ()), ('F3', 8, ()), ('F3', 24, ()), ('F3b', 10, ()), ('F1', 16, (3, 7)), ('F3', 24, (5,))):
        ba, bb = {}, {}
        a = T0.run(T0.hl(H, off), case, Nt, inject=inj, hooks=_core_counter(ba))
        b = T0.run(T0.hl(H, H.FLAGS_LOCKED), case, Nt, inject=inj, hooks=_core_counter(bb))
        (sa, ua, fa), (sb, ub, fb) = a, b
        same_state = fa == fb and ((ua is None and ub is None) or (ua is not None and ub is not None and np.array_equal(ua, ub)))
        ca = {k: v for k, v in sa.c.as_dict().items() if not T0.TIMING(k)}; cb = {k: v for k, v in sb.c.as_dict().items() if not T0.TIMING(k)}
        la, lb = dict(sa.c.led.counts), dict(sb.c.led.counts)
        dl = {k: la.get(k, 0) - lb.get(k, 0) for k in set(la) | set(lb) if la.get(k, 0) != lb.get(k, 0)}
        n = ba.get('n', 0)
        want = {('pred', 'axpy[n=64]'): 5 * n, ('pred', 'scale[n=64]'): n} if n else {}
        from HighOrderIntegration.benchmark import run_metrics as RM
        rm_same = RM.fields(sa) == RM.fields(sb) or {k for k in RM.fields(sa) if RM.fields(sa)[k] != RM.fields(sb)[k]} <= {'m_L_builds', 'arm_opts_json'}
        check('(Q) no_quintic on vs off (lock), %s Nt %d%s: states %s, counters %s, e_log %s, bookkeeping %s; ledger off - on = %s for %d full-step attempts' % (
            case, Nt, ' injected %s' % (inj,) if inj else '', 'identical' if same_state else 'DIFFER', 'identical' if ca == cb else 'DIFFER',
            'identical' if sa.e_log == sb.e_log else 'DIFFER', 'identical' if dict(sa.c.led.bk_kinds) == dict(sb.c.led.bk_kinds) else 'DIFFER',
            {f'{k[0]}|{k[1]}': v for k, v in dl.items()}, n),
              same_state and ca == cb and sa.e_log == sb.e_log and dict(sa.c.led.bk_kinds) == dict(sb.c.led.bk_kinds) and dl == want
              and n == bb.get('n', 0) and rm_same)
    for case, Nt in (('F3', 8), ('F1', 16)):
        a = T0.run(T0.prod, case, Nt); b = T0.run(T0.hl(H, H.FLAGS_TODAY), case, Nt)
        check('(Q) all flags off (no_quintic off) == today, %s Nt %d: %s' % (case, Nt, T0.diff(a, b) or 'bit-identical'), not T0.diff(a, b))
    try: H.make_hermlocked(T0._eq('F1'), flags=dict(H.FLAGS_TODAY, no_quintic=True)); ok = False
    except ValueError: ok = True
    check('(Q) no_quintic without no_retry refused (u_Q is read only by the retry)', ok and 'no_quintic' in H.FLAGS and H.FLAGS_LOCKED['no_quintic'])


def test_one_dt():
    """(T) 'one dt per run' (job 1906827 STOP): the last step min(dt, T - t) with t accumulated in floats is the same dt"""
    import hl_records as R
    def steps(T, N):          # integrators/base.py:258-262; the start's last level at (t0 + 2 dt) + dt, then h = min(dt, T - t), t = t + h
        dt = T / N; t = (0.0 + 2 * dt) + dt; hs = []          # rhem2._ramp_history: the last level at (t0 + 2 dt) + dt
        for _ in range(N - 3):
            h = min(dt, T - t); hs.append(h); t = t + h
        return hs, dt
    hs, dt = steps(2.0, 48)
    old = {round(h, 15) for h in hs}
    ok, dev = R.one_dt(hs, dt)
    check('(T) T 2, N 48 (the bistable Burgers rung of job 1906827): last step %r vs dt %r; the old 15-decimal check sees %d step '
          'sizes (fails), the new one passes (max relative deviation %.1e)' % (hs[-1], dt, len(old), dev), len(old) == 2 and ok)
    bad, _ = R.one_dt(hs[:-1] + [dt / 2], dt)
    check('(T) a real second step size (dt/2) still fails the new check', not bad)
    Ts = (0.1, 0.25, 0.3, 0.35, 0.5, 1.0, 2.0)          # every T of the 60 settings (and the toys)
    n_old = sum(1 for T in Ts for N in range(4, 513) if len({round(h, 15) for h in steps(T, N)[0]}) > 1)
    n_new = sum(1 for T in Ts for N in range(4, 513) if not R.one_dt(*steps(T, N))[0])
    check('(T) over every T of the settings and N = 4..512: the old check fails %d rungs, the new %d' % (n_old, n_new), n_old > 0 and n_new == 0)
    bad2, _ = R.one_dt([dt] * 10 + [dt * (1 + 1e-6)] + [dt], dt)
    check('(T) a step off dt before the last still fails', not bad2)


def test_dry_run_no_install():
    """(Y) the dry run never calls refcache.install (it computes u0 on the login node; job 1906828 incident); the job does"""
    import types, hl_job as J
    from HighOrderIntegration.benchmark import refcache as RC
    import hermes_cases as HC
    c = [x for x in J.D.all_cases() if x['case_id'] == 'F9_zeldovich__M1024'][0]
    calls = []
    with tempfile.TemporaryDirectory() as td:
        exp = os.path.join(td, 'expected'); os.makedirs(exp)
        with open(os.path.join(exp, 'refs.csv'), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['case_id', 'job_id', 'ref_id_hash', 'ref_floor', 'ref_path']); w.writerow([c['case_id'], 'x', 'h', '0', 'nowhere'])
        with open(os.path.join(exp, 'prices.csv'), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['family', 'M', 'price_table', 'price_table_sha256'])
        work = os.path.join(td, 'work'); old = os.environ.get('HOI_REF_DIR'); os.environ['HOI_REF_DIR'] = os.path.join(work, 'references')
        os.makedirs(os.environ['HOI_REF_DIR']); open(RC.cache_path(HC.make_eq(c)), 'wb').close()      # a cache already in the work folder
        inst = RC.install
        RC.install = lambda eq: calls.append(1) or (_ for _ in ()).throw(RuntimeError('install called'))
        try:
            a = types.SimpleNamespace(expected=exp, work=work, dry_run=True)
            try: bad, _ = J.stage0(a, [c]); ok_dry = not any('reference' in b for b in bad); err = ''
            except RuntimeError as e: ok_dry = False; err = str(e)
            n_dry = len(calls)
            a.dry_run = False
            try: J.stage0(a, [c])
            except RuntimeError: pass
            n_job = len(calls) - n_dry
        finally:
            RC.install = inst
            if old is None: os.environ.pop('HOI_REF_DIR', None)
            else: os.environ['HOI_REF_DIR'] = old
    check('(Y) dry run with a cache in the work folder: install() called %d times (%s); the job itself calls it %d time(s)' % (
        n_dry, err or 'no error', n_job), ok_dry and n_dry == 0 and n_job == 1)


# ------------------------------------------------------------------------------------------------ HERMES on the lock (ruling 8, item 9)
def _hl_net(H, flags):
    return lambda eq, backend: H.make_hermlocked(eq, flags=dict(flags), net=True, backend=backend)


def _closed_gate(s):
    s._gate = math.inf          # the gate never opens: the net never fires (test hook only)


def _full_ledger_same(a, b):
    return dict(a[0].c.led.counts) == dict(b[0].c.led.counts) and dict(a[0].c.led.bk_kinds) == dict(b[0].c.led.bk_kinds)


def test_hermes_lock(H):
    import hl_records as R
    # gate (i): the net never firing = the HERM lock bit for bit, each of the 4 series
    for case, Nt in (('F3', 10), ('F3', 24), ('F3b', 10)):
        for pt, B in ((False, 19), (True, 19), (False, 13), (True, 13)):
            fl = dict(H.FLAGS_LOCKED, piece_tol=pt, budget=B)
            a = T0.run(T0.hl(H, fl), case, Nt); b = T0.run(_hl_net(H, fl), case, Nt, hooks=_closed_gate)
            d = T0.diff(a, b)
            from HighOrderIntegration.benchmark import run_metrics as RM
            fa, fb = RM.fields(a[0]), RM.fields(b[0])
            dm = sorted(k for k in fa if fa[k] != fb[k] and not (isinstance(fa[k], float) and math.isnan(fa[k]) and math.isnan(fb[k])))
            if d == 'run metrics': d = ''      # the run metrics are compared below: only the arm's own record fields may differ
            check('(N) gate (i) HERMES, net never firing == HERM lock, %s Nt %d, piece tol %s, B %d: %s; run-metric fields that differ: %s '
                  '(the arm options and its gated-off pass count, records only); net calls %d' % (
                case, Nt, '3e-10' if pt else '1e-7', B, d or 'states, counters, ledger + bookkeeping, e_log bit-identical', dm, b[0].c.nNN),
                  not d and set(dm) <= {'arm_opts_json', 'm_net_skip_gate'} and b[0].c.nNN == 0)
    # item 9.3: under HERM the exit test's (norm, rate) = the stop rule's (nd_t, srate) are |d_k|, q_k bit for bit
    seen = []
    def spy(s):
        f0 = s._stop_rule.fn
        def fn(x):
            e = f0(x); seen.append((x.nd_D, e.nd_t, x.q_phi, e.srate)); return e
        s._stop_rule = s._stop_rule._replace(fn=fn)
    for case, Nt in (('F3', 24), ('F3b', 10), ('F3', 10)):
        T0.run(T0.hl(H, H.FLAGS_LOCKED), case, Nt, hooks=spy)
    same = all(a == b and c == d for a, b, c, d in seen)
    check('(N) item 9.3: HERM: the stop rule\'s norm and rate equal |d_k| and q_k bit for bit on every pass (%d passes), so the exit '
          'test is unchanged for HERM' % len(seen), same and len(seen) > 50)
    box = {}
    def rh(s_):
        box['rec'] = R.HLRecorder('n').attach(s_)
    sb, ub, fb = T0.run(_hl_net(H, H.FLAGS_LOCKED), 'F3b', 10, hooks=rh); rec = box['rec'].finish()
    rows = {(r['step'], r['k']): r for r in rec.passes if r['kind'] == 'full'}
    ok = all(abs(e['q'] - rows[(e['step'], e['k'])]['q_stop_rule']) == 0 and e['nd'] == rows[(e['step'], e['k'])]['applied_update_norm']
             for e in rec.exit_tests)
    check('(N) item 9.3: HERMES: every exit test reads q_D and |D_k| (the stop rule\'s), %d tests' % len(rec.exit_tests), ok and rec.exit_tests)
    # no_slow_net: HERM lock with the flag off == on (the post-net branch is reached only with a net)
    for case, Nt in (('F3', 10), ('F3b', 10)):
        a = T0.run(T0.hl(H, H.FLAGS_LOCKED), case, Nt); b = T0.run(T0.hl(H, dict(H.FLAGS_LOCKED, no_slow_net=False)), case, Nt)
        check('(N) no_slow_net off == on under HERM, %s Nt %d: %s' % (case, Nt, T0.diff(a, b) or 'bit-identical'), not T0.diff(a, b))
    # all flags off + net == today's production 1-D HERMES (rhem3 with the arm's options) on toys without a fallback
    from HighOrderIntegration.integrators.sanaa import rhem3 as R3
    prod_hermes = lambda eq, backend: R3.RHEM3(eq, backend=backend, **{**H.HERM_DEFAULTS, **H.HERMES_OPTS})
    for case, Nt in (('F3', 24), ('F3b', 10), ('F1', 16)):
        a = T0.run(prod_hermes, case, Nt); b = T0.run(_hl_net(H, H.FLAGS_TODAY), case, Nt)
        d = T0.diff(a, b)
        check('(N) all flags off + net == today\'s 1-D HERMES (rHEM3-base, pass_net n2_v3_loop1, corrected_rate, gate 0.2), %s Nt %d, '
              'fallbacks %d, net calls %d: %s' % (case, Nt, a[0].c.nsubfb, a[0].c.nNN, d or 'bit-identical'), a[0].c.nsubfb == 0 and not d)
    # e_ref guard: lock + net completes; steps with no e_ref stop on the threshold only; the pre-test never ran without an e_ref
    for case, Nt in (('F3', 10), ('F3b', 10), ('F1', 16)):
        box = {}
        def rh2(s_):
            box['rec'] = R.HLRecorder('g').attach(s_)
        s2, u2, f2 = T0.run(_hl_net(H, H.FLAGS_LOCKED), case, Nt, hooks=rh2); rec2 = box['rec'].finish()
        row = R.run_row(s2, rec2, dict(status='ok' if u2 is not None else 'failed', M_or_grid=64, N=Nt))
        ch = R.check_run(s2, rec2, row, float(T0._eq(case).T), Nt, dict(s2.hl_flags))
        bad = [n for n, okk, _ in ch if not okk]
        noe = [x for x in rec2.steps if x['outcome'] == 'full' and x['eref_existed'] == 0]
        check('(N) e_ref guard: HERMES lock %s Nt %d ran (%s), %d steps with no e_ref, all ended on the threshold; net calls %d; '
              'Section 10 checks %s' % (case, Nt, f2 or 'completed', s2.n_threshold_only_steps, row['net_calls'], bad or 'all pass'),
              not f2 and all(x['stop_kind'] == 'threshold' for x in noe) and not bad)
    # records on == off with the net (lock and today)
    for fl in (H.FLAGS_LOCKED, H.FLAGS_TODAY):
        for case, Nt in (('F3', 10), ('F3b', 10)):
            a = T0.run(_hl_net(H, fl), case, Nt)
            box = {}
            def rh3(s_):
                box['rec'] = R.HLRecorder('r').attach(s_)
            b = T0.run(_hl_net(H, fl), case, Nt, hooks=rh3); box['rec'].finish()
            d = T0.diff(a, b) or ('hermLOCKED counters' if hl_counters(a[0]) != hl_counters(b[0]) else '')
            check('(N) HERMES records on == off, flags %s, %s Nt %d: %s' % ('on' if fl is H.FLAGS_LOCKED else 'off', case, Nt, d or 'bit-identical'), not d)
    # refusals
    bad = []
    for kw in (dict(pass_net='n2_v3'), dict(pass_gate=0.4), dict(pass_stop='drop_corr')):
        try: H.make_hermlocked(T0._eq('F1'), net=True, **kw); bad.append(kw)
        except ValueError: pass
    try: H.make_hermlocked(T0._eq('F1'), pass_net='n2_v3_loop1'); bad.append('pass_net without net=True')
    except ValueError: pass
    check('(N) HERMES options other than today\'s refused, and a net without net=True refused (%s)' % (bad or 'all refused'), not bad)

def main():
    H = T0.load_hl(T0.MAIN)
    import hermes_cases  # noqa: F401  (the production one, before hl_driver touches sys.path)
    print('hermlocked: %s\nproduction package: %s' % (T0.HL_FILE, T0.MAIN), flush=True)
    test_identity(H)
    test_checks(H)
    test_pricing(H)
    test_write(H)
    test_driver(H)
    test_piece_tol(H)
    test_budget(H)
    test_no_quintic(H)
    test_one_dt()
    test_dry_run_no_install()
    test_hermes_lock(H)
    nf = sum(1 for _n, ok in OK if not ok)
    print('test_hl_records_driver: %d/%d %s' % (len(OK) - nf, len(OK), 'OK' if nf == 0 else 'FAILED'))
    return 0 if nf == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
