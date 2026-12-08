"""test_hl_hermes_job.py -- the HERMES-on-the-lock job layer (hl_job_hermes, hl_hermes_cases, hl_post_hermes, hl_prices_recost) on the
laptop: plan and task counts, the net pin (positive and negative), the identity comparison against the stored ledger structure, the
post script on synthetic records, the price stage's dry path. Nothing is simulated beyond what is stated.
    HL_MAIN=<production package root> [HL_RECOST_PKG=<a 33dbfb4c checkout's package root>] python -B test_hl_hermes_job.py"""
import os, sys, json, csv, math, tempfile, types, hashlib, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import test_hermlocked_1d as T0

OK = []


def check(name, cond):
    OK.append((name, bool(cond))); print('%s %s' % ('OK  ' if cond else 'FAIL', name), flush=True)


def main():
    H = T0.load_hl(T0.MAIN)
    import hermes_cases  # noqa: F401
    import hl_hermes_cases as C, hl_job_hermes as JH, hl_post_hermes as PH, hl_driver as D
    ex, nw = C.cells()
    plan = C.plan('x')
    nh = sum(1 for r in plan if r['arm_kind'] == 'hermes'); nm = sum(1 for r in plan if r['arm_kind'] == 'herm')
    check('(H) plan: 18 existing + 8 new cells; per series %d HERMES + %d HERM runs; x 4 series = %d + %d = %d' % (nh, nm, 4 * nh, 4 * nm, 4 * (nh + nm)),
          len(ex) == 18 and len(nw) == 8 and nh == 296 and nm == 64)
    lad = {c['case_id']: D.rungs_for(c['ladder']) for c in nw}
    check('(H) new cells: bistable r 5 rungs %s, sine decay n 1 rungs %s (stored job-1904010 ladders + fill-in)' % (
        sorted(sum(lad['F4_bistable_r5__M256'], [])), sorted(sum(lad['F3_sindecay_n1__M256'], []))),
          sorted(sum(lad['F4_bistable_r5__M256'], [])) == [128, 192, 256, 384, 512, 1024, 2048]
          and sorted(sum(lad['F3_sindecay_n1__M256'], [])) == [16, 24, 32, 48, 64, 96, 128, 192, 256])
    import hermes_cases as HC
    from HighOrderIntegration.io.naming import physics_label
    labs = {physics_label(HC.make_eq(c)) for c in nw}
    check('(H) new cells rebuild job 1904010\'s run labels %s' % sorted(labs),
          labs == {'F4_bistable_r5_a1.35_eps0.04_kappa0.04T1_diff2_arith_Lexact_upw5', 'F3_burgers_sindecay_m2.2_a1.1_kappa0.15T1_diff2_arith_Lexact_upw5'}
          and {HC.make_eq(c).T for c in nw} == {5.0, 1.0})
    # the net pin
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, 'n2_v3_loop1'))
        for f in ('weights.pt', 'manifest.json'): open(os.path.join(td, 'n2_v3_loop1', f), 'wb').write(b'not the production net')
        old = os.environ.get('HOI_MODELS'); os.environ['HOI_MODELS'] = td
        ok_bad, bad = JH.net_pin_ok()
        os.environ['HOI_MODELS'] = os.path.join(T0.MAIN, 'models'); ok_lap, bad2 = JH.net_pin_ok()
        if old is None: os.environ.pop('HOI_MODELS', None)
        else: os.environ['HOI_MODELS'] = old
    check('(H) net pin: wrong bytes refused (%d), the laptop copy refused too (it is not job 1904010\'s net), pins %s' % (
        len(bad), {k: v[:12] for k, v in H.NET_PIN.items()}),
          not ok_bad and not ok_lap and H.NET_PIN['n2_v3_loop1/weights.pt'].startswith('4d4b8858') and H.NET_PIN['n2_v3_loop1/manifest.json'].startswith('a01b5008'))
    # task building (stage-1 and stage-2 task lists) with a fake expected folder
    with tempfile.TemporaryDirectory() as td:
        exp = os.path.join(td, 'expected'); os.makedirs(exp)
        json.dump(dict(case_id='F3_sindecay_n1__M256', Nt=16), open(os.path.join(exp, 'identity_hermes.json'), 'w'))
        a = types.SimpleNamespace(out=os.path.join(td, 'out'), work=os.path.join(td, 'work'), expected=exp, stamp_branch='b', stamp_commit='c')
        allc, toys, keys, ident, runs = JH.build(a, os.path.join(td, 'p'))
        nh2 = sum(1 for t in runs if t['net']); ser = {t['series'] for t in runs}
        folders = {os.path.relpath(t['dir'], a.out).split(os.sep)[0:2][1] for t in runs}
        check('(H) tasks: %d HERMES + %d HERM runs, series %s, arm folders %s; stage 1: %d toys, %d price-key runs, %d identity; dirs unique' % (
            nh2, len(runs) - nh2, sorted(ser), sorted(folders), len(toys), len(keys), len(ident)),
              nh2 == 1184 and len(runs) - nh2 == 256 and len(ser) == 4 and folders == {'hermes', 'herm'} and len({t['dir'] for t in runs}) == len(runs)
              and len(ident) == 1 and ident[0]['arm'] == 'off' and ident[0]['net'])
    # identity comparison (the stored-ledger format of job 1904010): a HERMES toy run against an expected record made from itself
    # passes; one changed ledger count, one changed pass count and a changed error are each caught
    from HighOrderIntegration.benchmark import run_metrics as RM
    s, u, f = T0.run(lambda eq, backend: H.make_hermlocked(eq, flags=dict(H.FLAGS_TODAY), net=True, backend=backend), 'F3', 10)
    cbc, cbk = {}, {}
    for (c, k), n in s.c.led.counts.items(): cbc.setdefault(c, {})[k] = n
    for (c, k), n in s.c.led.bk_kinds.items(): cbk.setdefault(c, {})[k] = n
    rm = RM.fields(s)
    exp = dict(case_id='toy', Nt=10, counts_by_component=cbc, counts_bk_by_kind=cbk, err_rel_l2=1.25e-6,
               run_metrics={k: rm[k] for k in ('m_passes_main', 'm_nsubfb', 'm_net_calls_total', 'm_attempts')})
    row = dict(err_T_rel_l2=1.25e-6)
    same = JH.identity_hermes_compare(s, row, exp)['mismatch']
    e1 = json.loads(json.dumps(exp)); e1['counts_by_component']['pass']['f'] += 1
    e2 = json.loads(json.dumps(exp)); e2['run_metrics']['m_net_calls_total'] += 1
    m1 = JH.identity_hermes_compare(s, row, e1)['mismatch']; m2 = JH.identity_hermes_compare(s, row, e2)['mismatch']
    m3 = JH.identity_hermes_compare(s, dict(err_T_rel_l2=math.nextafter(1.25e-6, 1.0)), exp)['mismatch']
    check('(H) identity (ii) comparison: self = %s; a ledger count +1 -> %s; net calls +1 -> %s; error 1 ulp -> %s (net calls %d)' % (
        same or 'identical', m1[:1], m2[:1], m3[:1], s.c.nNN), not same and m1 and m2 and m3 and s.c.nNN > 0)
    # the post script on synthetic records: same-dt ratio, equal error on HERM's envelope, the bound outside it, fixed targets
    with tempfile.TemporaryDirectory() as td:
        cols = ['run', 'case_code', 'N', 'status', 'steps_fell_back', 'C', 'err_rel_l2', 'err_rel_linf', 'net_calls', 'C_net', 'C_net_stored_timed']
        for ser in PH.SERIES:
            for arm, rows in (('hermes', [('X__M64', 8, 50.0, 1e-5), ('X__M64', 16, 80.0, 1e-7), ('X__M64', 4, 30.0, 1e-3)]),
                              ('herm', [('Y__M64', 8, 60.0, 1e-5)])):
                d = os.path.join(td, ser, arm); os.makedirs(d)
                with open(os.path.join(d, 'runs.csv'), 'w', newline='') as fh:
                    w = csv.DictWriter(fh, cols); w.writeheader()
                    for cc, N, Cc, e in rows: w.writerow(dict(run=f'{cc}_{N}', case_code=cc, N=N, status='completed', steps_fell_back=0, C=Cc,
                                                             err_rel_l2=e, err_rel_linf=2 * e, net_calls=5, C_net=1.0, C_net_stored_timed=2.0))
        v3 = os.path.join(td, 'v3.csv')
        with open(v3, 'w', newline='') as fh:
            w = csv.DictWriter(fh, ['series', 'case_code', 'N', 'status', 'C_recost', 'err_rel_l2', 'err_rel_linf', 'steps_fell_back']); w.writeheader()
            for ser in PH.SERIES:
                for N, Cc, e in ((8, 100.0, 1e-4), (16, 200.0, 1e-6), (32, 400.0, 1e-8)):
                    w.writerow(dict(series=ser, case_code='X__M64', N=N, status='completed', C_recost=Cc, err_rel_l2=e, err_rel_linf=2 * e, steps_fell_back=0))
        PH.main(['--out', td, '--herm-v3', v3])
        same = list(csv.DictReader(open(os.path.join(td, 'ptol1e-7_B19', 'same_dt.csv'))))
        eq = {int(r['N']): r for r in csv.DictReader(open(os.path.join(td, 'ptol1e-7_B19', 'equal_error.csv')))}
        r8 = [r for r in same if r['case_code'] == 'X__M64' and r['N'] == '8'][0]
        # HERM envelope log-log: cost at 1e-5 between (1e-6, 200) and (1e-4, 100) = 200 * (100/200)^(1/2) = 141.42
        check('(H) post: same dt N 8 ratio %s (= 0.5); equal error N 8 HERM cost %s (= 141.42, log-log on the envelope), ratio %s; '
              'N 4 (error 1e-3 outside the envelope): %s / bound %s' % (r8['ratio_C'], eq[8]['herm_C_at_equal_error'], eq[8]['ratio'],
                                                                       eq[4]['kind'], eq[4]['ratio_bound']),
              abs(float(r8['ratio_C']) - 0.5) < 1e-12 and abs(float(eq[8]['herm_C_at_equal_error']) - 200 * 0.5 ** 0.5) < 1e-9
              and eq[4]['kind'] == 'no overlap' and eq[4]['ratio_bound'].startswith('>= 0.3'))
    # job 1907256: the 22-Oct F4 reference whose spec lacks ',ic=perturbation,fw=0.25' (62fea34c defaults)
    import pickle
    from HighOrderIntegration.benchmark import refcache as RC
    case = dict(case_id='F4_bistable_r5__M64', family='F4', M=64, kw=dict(r=5.0, a=1.35, eps=0.04, kappa0=0.04, n_exp=1.0, M=64))
    with tempfile.TemporaryDirectory() as td:
        old = os.environ.get('HOI_REF_DIR'); os.environ['HOI_REF_DIR'] = td
        try:
            def write(meta_edit, kind='radau'):
                eq = HC.make_eq(case); meta = dict(RC._meta(eq)); meta['spec'] = meta['spec'].replace(',ic=perturbation,fw=0.25', '')
                meta.update(kind=kind, hash='h', floor=1e-13); meta_edit(meta)
                with open(RC.cache_path(eq), 'wb') as fh: pickle.dump(dict(meta=meta, sol='SOL'), fh)
                return HC.make_eq(case)
            eq = write(lambda m: None)
            try: RC.install(eq); old_raises = False
            except RuntimeError as ex: old_raises = "['spec']" in str(ex)
            m, note = JH.install_tolerant(eq)
            acc = m is not None and 'label drift accepted' in note and eq._cache[RC.KEY(eq)] == 'SOL'
            refused = []
            for name, edit, kind in (('kappa0 changed', lambda mm: mm.update(spec=mm['spec'].replace('kappa0=0.04', 'kappa0=0.05')), 'radau'),
                                     ('u0 changed', lambda mm: mm.update(u0_sha256='0' * 64), 'radau'),
                                     ('not radau', lambda mm: None, 'old'),
                                     ('another drift', lambda mm: mm.update(spec=mm['spec'].replace(',conv=upw5', ',conv=upw5,x=1')), 'radau')):
                e2 = write(edit, kind); m2, n2 = JH.install_tolerant(e2)
                if m2 is None: refused.append(name)
            # stage 0 no longer escapes: a refused reference becomes a listed problem (the STOP path)
            write(lambda mm: mm.update(u0_sha256='0' * 64))
            exp = os.path.join(td, 'exp'); os.makedirs(exp)
            with open(os.path.join(exp, 'refs.csv'), 'w', newline='') as fh:
                w = csv.writer(fh); w.writerow(['case_id', 'job_id', 'ref_id_hash', 'ref_floor', 'ref_path']); w.writerow([case['case_id'], '1904010', '', '', 'x'])
            a = types.SimpleNamespace(expected=exp, work=os.path.join(td, 'w'), dry_run=False)
            os.makedirs(os.path.join(a.work, 'references'))
            import shutil; shutil.copyfile(RC.cache_path(HC.make_eq(case)), os.path.join(a.work, 'references', os.path.basename(RC.cache_path(HC.make_eq(case)))))
            try: bad = JH.refs_stage(a, [case]); listed = bool(bad) and 'refused' in bad[0]
            except Exception as ex: listed = False; bad = [repr(ex)]
        finally:
            if old is None: os.environ.pop('HOI_REF_DIR', None)
            else: os.environ['HOI_REF_DIR'] = old
    check('(H) job 1907256: refcache.install refuses the 22-Oct F4 reference on spec (%s); the documented label drift is accepted (%s); '
          'refused still: %s; stage 0 lists a refused reference instead of crashing (%s)' % (old_raises, acc, refused, bad[:1]),
          old_raises and acc and refused == ['kappa0 changed', 'u0 changed', 'not radau', 'another drift'] and listed)
    # job 1907257: a HERMES step stopped by the plain pre-test before the net (rs.stop('phi_first')) crashed write_run (KeyError).
    # The real failing record: toy HERMES F3 N 24 with the production net (HL_PRODNET = a folder holding n2_v3_loop1 with the pinned
    # bytes, read from mseas); without it, the mapping alone is checked.
    import hl_records as R
    mapped = R.STOP_KIND.get('phi_first') == 'theta' and R.STOP_KIND.get('accept_phi') == 'theta' and R.STOP_KIND['bound'] == 'theta'
    real = 'not run (HL_PRODNET unset)'
    if os.environ.get('HL_PRODNET'):
        oldm = os.environ.get('HOI_MODELS'); os.environ['HOI_MODELS'] = os.environ['HL_PRODNET']
        try:
            pin = all(hashlib.sha256(open(os.path.join(os.environ['HL_PRODNET'], f), 'rb').read()).hexdigest() == h
                      for f, h in H.NET_PIN.items())
            with tempfile.TemporaryDirectory() as td:
                # a fresh process, as the job runs every task (this process has already loaded other nets)
                t = dict(kind='toy', name='toy HERMES F3 N 24', toy='F3', N=24, net=True, out=td, dir=os.path.join(td, 'x'), work=td)
                code = ('import sys, json; sys.path.insert(0, %r); import test_hermlocked_1d as T0; T0.load_hl(T0.MAIN); import hermes_cases; '
                        'import hl_job as J; print("RESULT " + json.dumps(J.task(json.loads(sys.argv[1]))))' % HERE)
                pr = subprocess.run([sys.executable, '-B', '-c', code, json.dumps(t)], capture_output=True, text=True, cwd=HERE, env=dict(os.environ))
                rl = [x for x in pr.stdout.splitlines() if x.startswith('RESULT ')]
                r = json.loads(rl[-1][7:]) if rl else dict(ok=False, fails=[pr.stderr[-300:]])
                with open(os.path.join(td, 'x', 'passes.csv'), newline='') as fh: dec = [x['kind'] + ' ' + x['decision'] for x in csv.DictReader(fh)] if r.get('ok') else []
            real = dict(pin=pin, ok=r.get('ok'), fails=r.get('fails'), stops=sorted({d for d in dec if ' stop' in d}))
            mapped = mapped and pin and r.get('ok') and 'full stop:theta' in real['stops'] and set(real['stops']) <= {'full stop:theta', 'full stop:floor', 'start stop', 'piece stop'}
        finally:
            if oldm is None: os.environ.pop('HOI_MODELS', None)
            else: os.environ['HOI_MODELS'] = oldm
    check('(H) job 1907257: the pre-test stop phi_first is recorded as a theta stop; the real failing toy (HERMES F3 N 24, production net): %s' % (real,),
          mapped)
    print('test_hl_hermes_job: %d/%d %s' % (sum(o for _, o in OK), len(OK), 'OK' if all(o for _, o in OK) else 'FAILED'))
    return 0 if all(o for _, o in OK) else 1


if __name__ == '__main__':
    sys.exit(main())
