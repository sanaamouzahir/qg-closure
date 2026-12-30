"""st3_task.py -- ONE task of package v3, in its own fresh process: python -s st3_task.py <task.json>
Same contract as package v2's st1_task.py (end.json atomic, 'final' False = run again on resubmit); st1_task.py is shipped unchanged
and its helpers are imported (k_cmp, the v2 gate, run_one recording, pricing).

kinds
  gate   (a) the v2 gate unchanged (st1_task.k_gate: stored reference hashes; the new-HERM(3,1) identity, switch on and off; the
         identity through hl_driver.run_one; price coverage of ARK4 / ARK5 / SBDF4 / SBDF5 / AdamsPade5 on every cell);
         (b) ETDRK4 price coverage on every cell (the lab registry scheme, one short run at the smallest HERM N);
         (c) generic path identity: HERM(3,1) through s8_hermrp (member HERM31, rules RL) against the new HERM(3,1)
             (s8_herm31new, piece exit on): bit-identical states, Counters, ledger and step log, F1_n1 N 80 and F3_sindecay_n0 N 160,
             M 256 (no fallback / fallbacks); and the switch OFF (member None) bit-identical too;
         (d) price coverage of every new variant (4 members x 3 rule sets + HERM31 R1 / R2): one short run per family at M 256 and the
             smallest HERM N, its ledger keys priced by the recost table of every M of the family;
         (e) the shipped s8rp_core.py = the generator's output from the imported pinned hermlocked.py;
         (f) every variant once through the production path (hl_driver.run_one + recorder + check_run, as a herm task): F1_n1 M 256
             N 80, status completed and no failed record check.
  herm  one HERM run of one variant: HERM31/RL = st1_task.k_herm unchanged (the v2 run); any other variant = the same code with
         hl_driver.build_scheme replaced by s8_hermrp.build_scheme(member, rules) for this process; records + the start record of the
         member (s8_start: the dt/8 march of the new HERM(3,1); outside C) + run kind (all full steps / mixed).
  cmp    st1_task.k_cmp unchanged (CO.Store -> hermes_core._one -> REGISTRY[scheme]; ETDRK4 is the lab's registry entry)."""
import os, sys, json, time, math, traceback, socket

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import st3_plan as P3      # noqa: E402  (sets the laptop path for the v2 files)
import st1_task as T1      # noqa: E402

clean, write_json, _led, _gate_ok, assert_threads, rss_mb = T1.clean, T1.write_json, T1._led, T1._gate_ok, T1.assert_threads, T1.rss_mb


def _mods():
    P, CO, D, R, M, S = T1._mods()
    import s8_hermrp as RP
    return P, CO, D, R, M, S, RP


# ------------------------------------------------------------------------------------------------ gate
def _run_cap(builder, eq, N):
    import s8_identity as I
    from HighOrderIntegration.benchmark import protocols as PR
    s, _fl = builder(eq); log = []; I._wrap(s, log); fail = ''
    try: u = s.advance(eq.u0(), eq.T / N, eq.T, start=PR.START)
    except Exception as e: u = None; fail = f'{type(e).__name__}: {e}'
    return dict(s=s, u=u, log=log, fail=fail)


def generic_identity(key, N, M=P3.GATE_M):
    import s8_identity as I
    import s8_herm31new as S
    import s8_hermrp as RP
    I.M = int(M); eq = I.make_eq(key, P3.P1.CASES[key][3])
    ref = _run_cap(lambda e: S.build_scheme(e, piece_tol=False, budget=19, piece_exit=True), eq, N)
    gen = _run_cap(lambda e: RP.build_scheme(e, member='HERM31', rules='RL'), eq, N)
    off = _run_cap(lambda e: RP.build_scheme(e, member=None), eq, N)
    sg, fg = I.compare(ref, gen); so, fo = I.compare(ref, off)
    return dict(case=key, N=N, M=M, fallbacks=int(ref['s'].c.nsubfb), piece_exit_rejects=int(ref['s'].n_piece_exit_rejects),
                generic_bit_identical=bool(sg), generic_first_diff=fg, off_bit_identical=bool(so), off_first_diff=fo,
                fails=[ref['fail'], gen['fail'], off['fail']], ok=bool(sg and so))


def k_gate3(t):
    t1 = dict(t, comparators=[c for c in t['comparators'] if c != 'ETDRK4'])
    res = T1.k_gate(t1)
    P, CO, D, R, M, S, RP = _mods()
    from HighOrderIntegration.benchmark import group as BG, protocols as PR
    from HighOrderIntegration.integrators.registry import REGISTRY
    why = list(res.get('why') or [])
    # (e) the shipped s8rp_core.py = the generator's output from the IMPORTED pinned hermlocked.py (no drift between the two)
    try:
        import make_s8rp_core as G, tempfile, hashlib
        with tempfile.TemporaryDirectory() as d:
            h = G.build(G.default_src(), os.path.join(d, 's8rp_core.py'))
        cur = hashlib.sha256(open(os.path.join(HERE, 's8rp_core.py'), 'rb').read()).hexdigest()
        res['generator'] = dict(ok=h == cur, regenerated=h, shipped=cur)
        if h != cur: why.append(f's8rp_core.py differs from the generator output ({cur[:12]} vs {h[:12]})')
    except BaseException as e:
        res['generator'] = dict(ok=False, error=f'{type(e).__name__}: {e}'); why.append(f'generator check: {e}')
    res['prices_etdrk4'] = []
    for c in t['cells']:
        prices = BG.load_price_table(t['price_dir'], c['family'], c['M'])[0]; eq, _ = CO.case_eq(c['case']); N = int(c['herm_N'][0])
        try:
            s = REGISTRY['ETDRK4'](eq, backend=PR.BACKEND)
            try: s.advance(eq.u0(), eq.T / N, eq.T, start=PR.START)
            except Exception: pass
            rec = dict(scheme='ETDRK4', ledger=_led(s.c.led.counts), ledger_start=_led(s.c.led_start or {}), bk_kinds=_led(s.c.led.bk_kinds))
            pr = CO.price_record(rec, prices); res['prices_etdrk4'].append(dict(cell=c['cell_short'], N=N, ok=True, keys=sorted(pr['unit_prices_used'])))
        except Exception as e:
            res['prices_etdrk4'].append(dict(cell=c['cell_short'], N=N, ok=False, error=f'{type(e).__name__}: {e}')); why.append(f"pricing {c['cell_short']} ETDRK4: {e}")
    res['identity_generic'] = []
    for key, N in P3.GATE_GENERIC:
        row = generic_identity(key, int(N)); res['identity_generic'].append(row)
        if not row['ok']: why.append(f"generic HERM31/RL identity {key} N {N}: generic {row['generic_bit_identical']} ({row['generic_first_diff']}), "
                                      f"switch off {row['off_bit_identical']} ({row['off_first_diff']})")
    if not any(r['fallbacks'] > 0 for r in res['identity_generic']): why.append('generic identity gate: no run with fallbacks')
    # (f) every variant through the PRODUCTION path (hl_driver.run_one with its recorder + hl_records.check_run), as a herm task
    #     runs it: F1_n1 M 256 N 80 (added 29 Dec: the member checks above use plain advance and missed a recorder failure)
    res['run_one_variants'] = []
    import tempfile
    c1 = P3.P1.make_case('F1_n1', P3.GATE_M, P3.P1.CASES['F1_n1'][3])
    pdir1 = t['price_dir']
    for (m, r) in P3.variants():
        if (m, r) == ('HERM31', 'RL'): continue                   # = the v2 run_one identity above
        with tempfile.TemporaryDirectory() as d:
            try:
                e = k_herm3(dict(member=m, rules=r, scheme=P3.label(m, r), case=c1, N=80, dir=d, piece_tol=P3.PROD_PIECE_TOL,
                                 price_dir=pdir1, rung='gate'))
                okv = e.get('status') == 'completed' and not e.get('checks_failed')
                res['run_one_variants'].append(dict(variant=P3.variant(m, r), status=e.get('status'), checks_failed=e.get('checks_failed'),
                                                    err_l2=(e.get('run_row') or {}).get('err_T_rel_l2'), C=e.get('C_recost'), ok=okv))
            except Exception as ex:
                okv = False; res['run_one_variants'].append(dict(variant=P3.variant(m, r), ok=False, error=f'{type(ex).__name__}: {ex}'))
        if not okv: why.append(f'run_one {P3.variant(m, r)} F1_n1 M 256 N 80: {res["run_one_variants"][-1]}')
    res['prices_members'] = []
    fams = {}
    for c in t['cells']: fams.setdefault(c['family'], []).append(c)
    for fam, cs in sorted(fams.items()):
        c0 = min(cs, key=lambda c: c['M'])
        eq, _ = CO.case_eq(c0['case']); N = int(c0['herm_N'][0])
        for (m, r) in P3.variants():
            if (m, r) == ('HERM31', 'RL'): continue
            try:
                s, _fl = RP.build_scheme(eq, member=m, rules=r, piece_tol=P3.PROD_PIECE_TOL, budget=P3.BUDGET)
                try: s.advance(eq.u0(), eq.T / N, eq.T, start=PR.START)
                except Exception: pass
                rec = dict(scheme=P3.variant(m, r), ledger=_led(s.c.led.counts), ledger_start=_led(s.c.led_start or {}),
                           bk_kinds=_led(s.c.led.bk_kinds))
                for c in cs:
                    pr = CO.price_record(rec, BG.load_price_table(t['price_dir'], c['family'], c['M'])[0])
                    res['prices_members'].append(dict(cell=c['cell_short'], variant=P3.variant(m, r), N=N, run_M=c0['M'], ok=True,
                                                      keys=sorted(pr['unit_prices_used'])))
            except Exception as e:
                res['prices_members'].append(dict(family=fam, variant=P3.variant(m, r), N=N, ok=False, error=f'{type(e).__name__}: {e}'))
                why.append(f'pricing {fam} {P3.variant(m, r)}: {e}')
    verdict = 'PASS' if not why else 'FAIL'
    res.update(final=True, ok=verdict == 'PASS', status=verdict, verdict=verdict, why=why)
    return clean(res)


# ------------------------------------------------------------------------------------------------ herm
def k_herm3(t):
    if (t['member'], t['rules']) == ('HERM31', 'RL'):
        e = T1.k_herm(t)
        if isinstance(e, dict) and e.get('final') and e.get('run_row'): e.update(_kind_of(e['run_row']))
        return e
    ok, res = _gate_ok(t)
    if not ok: return res
    P, CO, D, R, M, S, RP = _mods()
    from HighOrderIntegration.benchmark import group as BG
    case = t['case']; N = int(t['N']); holder = {}
    orig = D.build_scheme
    def bs(eq, arm, piece_tol=False, budget=19, **opts):
        if arm != 'on' or opts: raise ValueError('st3: only arm on, no options')
        s, flags = RP.build_scheme(eq, member=t['member'], rules=t['rules'], piece_tol=piece_tol, budget=budget, piece_exit=True)
        holder['s'] = s
        return s, flags
    D.build_scheme = bs
    t0 = time.time()
    try:
        row, _c0, s, rec = D.run_one(case, N, 'on', t['dir'], price_dir=None, write=False, piece_tol=bool(t['piece_tol']),
                                     budget=P3.BUDGET, stamp=('section8-1d-members-20261229', t.get('code_commit', '')))
    finally: D.build_scheme = orig
    wall = time.time() - t0
    if getattr(s, 's8m', {}).get('member') != t['member'] or s.s8m.get('rules') != t['rules'] or not getattr(s, 's8_piece_exit', False):
        raise RuntimeError(f'scheme {getattr(s, "s8m", {}).get("member")}/{getattr(s, "s8m", {}).get("rules")} differs from the task')
    if bool(dict(s.hl_flags).get('piece_tol')) != bool(t['piece_tol']): raise RuntimeError('piece_tol flag differs from the task')
    prices, ppath, psha = BG.load_price_table(t['price_dir'], case['family'], int(case['M']))
    pf = R.price_fields(s, rec, prices, int(case['M']))
    row.update({k: v for k, v in pf.items() if not k.startswith('_')}); row['price_table_id'], row['price_table_sha256'] = ppath, psha
    checks = R.check_run(s, rec, row, float(case['kw']['T']), N, dict(s.hl_flags), prices)
    # the one record check tied to HERM(3,1)'s start: 'step rows = counted steps (N - 3)' (the lock ramp covers 3 levels). A member
    # with m levels starts at level m - 1, so it has N - (m - 1) counted steps; that check is re-evaluated with the member's own start
    # length (the original row is kept in checks.json, marked replaced). HERM(3,1) R1 / R2 keep the lock ramp: unchanged.
    if t['member'] != 'HERM31':
        nst = N - (s.s8m['levels'] - 1); new = []
        for n, o, d in checks:
            if n == 'step rows = counted steps (N - 3)':
                new.append((n + ' [replaced for this member]', True, f'original: {o} {d}'))   # hl_records adds it only on a completed run
                new.append((f'step rows = counted steps (N - {s.s8m["levels"] - 1}, member start)', len(rec.steps) == nst,
                            f'{len(rec.steps)} vs {nst}'))
            else: new.append((n, o, d))
        checks = new
    sr = R.write_run(t['dir'], rec, row)
    write_json(os.path.join(t['dir'], 'checks.json'), [dict(check=n, ok=o, detail=d) for n, o, d in checks])
    fails = [n for n, o, _ in checks if not o]
    raw = dict(ledger=_led(s.c.led.counts), ledger_start=_led(s.c.led_start or {}), bk_kinds=_led(s.c.led.bk_kinds),
               bk_kinds_start=_led(s.bk_kinds_start or {}))
    ff = list(getattr(s, 's8_fallback_failures', []))
    end_cause = T1.end_cause_of(sr['status'], str(sr.get('status_reason') or row.get('reason') or ''), ff)
    st = dict(s.s8_start or {})
    if st.get('sub_ledger'):
        try: st['C_start_dt8_recost'] = CO.price_record(dict(scheme='start', ledger=st['sub_ledger'], ledger_start=[], bk_kinds=[]), prices).get('cost_feq')
        except Exception as e: st['C_start_dt8_recost'] = None; st['price_error'] = str(e)
    out = dict(final=True, ok=True, status=sr['status'], run_row=sr, checks_failed=fails, N=N, dt=float(case['kw']['T']) / N,
               member=t['member'], rules=t['rules'], scheme=t['scheme'], end_cause=end_cause,
               ended_dt32_by_piece_exit=(end_cause == 'dt32_piece_exit'), fallback_failures=ff[:20], rung=t.get('rung'), wall_s=wall,
               C_recost=pf['C'], C_start_recost=pf['C_start'], table_sha_recost=psha, piece_exit_tests=int(s.n_piece_exit_tests),
               piece_exit_rejects=int(s.n_piece_exit_rejects), piece_exit_log=s.piece_exit_log[:50],
               flags=dict(s.hl_flags, piece_exit=True, member=t['member'], rules=t['rules']), raw_ledger=raw, s8_start=st,
               counters={k: getattr(s.c, k) for k in type(s.c).FIELDS})
    out.update(_kind_of(sr))
    return clean(out)


def _kind_of(sr):
    """SPEC_8 3: 'full' = every step a full step; 'mixed' = some step recomputed by pieces (excluded from slope fits)"""
    fb = int(sr.get('steps_fell_back') or 0); cs = int(sr.get('counted_steps') or 0)
    return dict(run_kind_steps='full' if fb == 0 else ('pieces' if cs and fb >= cs else 'mixed'))


KINDS = dict(gate=k_gate3, herm=k_herm3, cmp=T1.k_cmp)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    t = json.load(open(argv[0])); end = os.path.join(t['dir'], 'end.json'); t0 = time.time()
    try:
        pins = assert_threads(t)
        os.environ['HOI_REF_DIR'] = t['ref_dir']                      # the final job's stored references, read only
        res = KINDS[t['kind']](t)
    except Exception as e:
        res = dict(final=False, ok=False, status='error', error=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-4000:])
        pins = None
    res.update(task=t['id'], kind=t['kind'], node=socket.gethostname(), task_wall_s=time.time() - t0, rss_peak_mb=rss_mb(),
               thread_pins=pins, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    write_json(end, clean(res))
    return 0 if res.get('ok') else 1


if __name__ == '__main__':
    sys.exit(main())
