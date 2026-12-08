"""test_ht1d.py -- (ruling 7 Dec late: every case to T = 5; the rungs below are named by their NATIVE N, run at N = 5 / dt)
the tests of the 1-D HERMES-vs-HERM runner on the REAL modules (the pinned package on PYTHONPATH, HT_S5_ROOT,
the two checkpoints); run under `env -i` with single-threaded BLAS.  Writes only under --out.

    python -B test_ht1d.py --out DIR [--only 1 2 ...]

 1  HERM through ht1d_run.run_one == hl_driver.run_one (the campaign driver) bit for bit: steps / passes / pieces / start /
    steps_ledger csv bytes, final state, counters, ledger (cases with fallbacks and without)
 2  the gate rule on a REAL run's ht_passes.csv (F10 M 256 N 4, N2C and N2W: fires, ALT closures): every fire at k >= 2 with
    0.4 < min(1, q_gate), q_gate <= 2.5; no fire right after a fire in the same attempt; none in pieces (passes.csv); HERM: none
 3  fire parity on REAL recorded passes (F5 M 256 N 4, d1_p0slot; F10 M 256 N 4, d1): the c the scheme applied (|c| in the pass
    row, c captured in the fire) == ht_n2.fire_np on the recorded (d_k, d_(k-1)) (exact) == the offline path of stage 1c
    (b1_rec.xy -> b1_n2c forward -> s y -> b1_n2.p0; ht_n2.offline_c itself when jax is importable) to <= 1e-6 relative;
    the applied update D_k = d_k + c_k: |D_k| in the pass row == |d_k + c|
 4  d_k = 0 -> c = 0 (both arms, both layouts, through the scheme's net object)
 5  F10 builds, is Lexact (hermes_cases.check_cases), its reference (Radau IIA rtol 1e-12) builds at M 256
 7  HERMES fires IN PIECES (ruling 7 Dec evening) on a real fallback run (F8 M 256 N 16, 13 fallbacks), the gate rule on piece rows
 8  zero corrector (c = 0 through the same piece-fire path, the gate evaluated) == HERM bit for bit on runs with fallbacks
 9  piece stop rule of 8 Dec (fired passes tested on D): Fisher-KPP M 256 N 40 coupled, old vs new rule, vs the exact-exit 8.88e-8
 6  one short real run per family per arm (M 256 (F8: 256), N 16) finishes with every record and every Section-10 check"""
import argparse
import filecmp
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ht1d_cases as HC  # noqa: E402
import ht1d_run as RN  # noqa: E402
import ht1d_scheme as S  # noqa: E402

RES = []


def rep(name, ok, detail):
    RES.append((name, bool(ok), detail))
    print('%s %s: %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


def case(cid, ladder=None):
    c = {x['case_id']: x for x in HC.all_cases()}[cid]
    return dict(c, ladder=tuple(ladder)) if ladder else c


def ensure_ref(c):
    from HighOrderIntegration.benchmark import refcache as RC
    _D, H, _R = HC.hl_modules()
    t0 = time.time()
    p, how = RC.build(H.make_eq(c))
    return p, how, time.time() - t0


def t1(out):
    D, _H, _R = HC.hl_modules()
    for cid, N in (('F7_fisher_kpp_T5__M256', 4), ('F8_buckley_leverett_T5__M256', 16), ('F10_traffic_lwr_T5__M256', 24)):
        c = case(cid)
        ensure_ref(c)
        N = HC.n_at(c, N)
        a = os.path.join(out, 't1', 'ht1d', cid, str(N))
        hl, row, _ck, s1, _rec, _pl, _f = RN.run_one(c, N, 'HERM', a)
        b = os.path.join(out, 't1', 'hl_driver')
        row2, _ck2, s2, _rec2 = D.run_one(dict(c), N, 'on', b, write=True)
        bd = D.run_dir(b, cid, N, 'on')
        same = [f for f in ('steps.csv', 'passes.csv', 'pieces.csv', 'start.csv', 'steps_ledger.csv')
                if filecmp.cmp(os.path.join(a, f), os.path.join(bd, f), shallow=False)]
        st = np.array_equal(s1.hist[-1][1], s2.hist[-1][1])
        led = dict(s1.c.led.counts) == dict(s2.c.led.counts) and dict(s1.c.led.bk_kinds) == dict(s2.c.led.bk_kinds)
        cnt = all(getattr(s1.c, k) == getattr(s2.c, k) for k in ('nnewton', 'nsteps', 'nsubfb', 'nf', 'nJ') if hasattr(s1.c, k))
        rr = [k for k in row if not k.startswith(('date', 'node')) and k in row2 and not (row[k] == row2[k] or (isinstance(row[k], float)
              and isinstance(row2[k], float) and math.isnan(row[k]) and math.isnan(row2[k])))]
        rep('1 HERM == hl_driver.run_one %s N %d' % (cid, N), len(same) == 5 and st and led and cnt and set(rr) <= {'case_in_words'},
            'identical csv %d/5, final state %s, ledger %s, counters %s, passes %d, fallbacks %d, err_T %.3e; run_row fields that differ (allowed: case_in_words, the runner words incl. F10): %s'
            % (len(same), st, led, cnt, s1.c.nnewton, s1.c.nsubfb, hl['err_T_rel_l2'], rr))


def t2(out):
    c = case('F10_traffic_lwr_T5__M256')
    ensure_ref(c)
    for arm in ('N2C', 'N2W', 'HERM'):
        d = os.path.join(out, 't2', arm)
        hl, *_ = RN.run_one(c, HC.n_at(c, 4), arm, d)
        rows = RN.rcsv(os.path.join(d, 'ht_passes.csv'))
        g = RN.gate_check(rows, herm=(arm == 'HERM'))
        npc = sum(1 for r in RN.rcsv(os.path.join(d, 'passes.csv')) if r['kind'] != 'full')
        cnt = (hl.get('hermes') or {}).get('counters', {})
        pf = sum(1 for r in rows if r.get('level') == 'piece' and r['fired'] == '1')
        alt = sum(1 for r in rows if r.get('gate_open') == '0' and r['q_gate'] not in ('', None) and int(r['k']) >= 2
                  and 0.4 < min(1.0, float(r['q_gate'])) and float(r['q_gate']) <= 2.5)
        ok = not g['violations'] and (arm == 'HERM' or (g['fires'] > 0 and g['fires'] == cnt.get('fires_total') and pf == cnt.get('fires_piece')))
        rep('2 gate rule on a real run (%s F10 M256 T5 N80 = native N4 dt)' % arm, ok,
            'pass rows %d (full + piece), fires %d (counter %s), gate closed by ALT on q-eligible passes %d (counters full %s + piece %s), '
            'piece / start rows in passes.csv %d, piece fires %d, violations %d %s' % (g['rows'], g['fires'], cnt.get('fires_total'), alt,
                                             cnt.get('gate_closed_alt'), cnt.get('piece_closed_alt'), npc, pf,
                                             len(g['violations']), g['violations'][:3]))


def offline_np(P, dk_view, dp_view):
    """the stage-1c OFFLINE path (ht_n2.offline_c) with b1_n2c.forward_np in place of forward_jax: X from b1_rec.xy, y = N2(X),
    c = s y, then the deployed P_0 (b1_n2.p0)"""
    S.ht_n2()
    import b1_rec as BR
    import b1_n2 as N
    import b1_n2c as C
    rec = dict(dk=dk_view, dprev=dp_view, w=np.ones(dk_view.shape[0]), uk=np.zeros_like(dk_view), ustar=dk_view + 1.0,
               m=dict(rid='parity'), nu=float('nan'))
    q = BR.xy(rec)
    y = np.asarray(C.forward_np(P, q['X'][None]), np.float64)[0]
    return N.p0(y * q['s'].reshape((-1,) + (1,) * (dk_view.ndim - 1)))


def t3(out):
    try:
        import jax  # noqa: F401
        have_jax = True
    except ImportError:
        have_jax = False
    for cid in ('F5_S10_k0p02_n0p7_T5__M256', 'F10_traffic_lwr_T5__M256'):
        c = case(cid)
        ensure_ref(c)
        for arm in ('N2C', 'N2W'):
            d = os.path.join(out, 't3', arm, cid)
            hl, _row, _ck, s, _rec, plog, fire = RN.run_one(c, HC.n_at(c, 4), arm, d, capture=100000)
            P = S.load_params(arm)[0]
            fired = [r for r in plog.rows if r['fired'] == 1]
            if not fire.captured or len(fire.captured) != len(fired):
                rep('3 fire parity %s %s' % (arm, cid), False, 'captured %d fires, %d fired rows' % (len(fire.captured), len(fired)))
                continue
            e_np = e_off = e_jax = e_D = e_nc = 0.0
            p0slot = 0.0
            for f, r in zip(fire.captured, fired):
                c1 = S.ht_n2().fire_np(P, f['d'], f['dp'], c['layout'])
                e_np = max(e_np, float(np.max(np.abs(c1 - f['c']))))
                v = S.ht_n2().view(np, f['d'], c['layout']); vp = S.ht_n2().view(np, f['dp'], c['layout'])
                co = S.ht_n2().embed(np, offline_np(P, v, vp), f['d'], c['layout'])
                e_off = max(e_off, float(np.linalg.norm(co - f['c']) / max(np.linalg.norm(f['c']), 1e-300)))
                if have_jax:
                    cj = S.ht_n2().embed(np, np.asarray(S.ht_n2().offline_c(P, v, vp)), f['d'], c['layout'])
                    e_jax = max(e_jax, float(np.linalg.norm(cj - f['c']) / max(np.linalg.norm(f['c']), 1e-300)))
                e_D = max(e_D, abs(float(np.linalg.norm(f['d'] + f['c'])) - r['nD']) / r['nD'])
                e_nc = max(e_nc, abs(float(np.linalg.norm(f['c'])) - r['nc']) / max(r['nc'], 1e-300))
                if c['layout'] == 'd1_p0slot':
                    p0slot = max(p0slot, abs(float(f['c'][-1])))
            ok = e_np == 0.0 and e_off <= 1e-6 and e_jax <= 1e-6 and e_D <= 1e-12 and e_nc <= 1e-12 and p0slot == 0.0
            rep('3 fire parity %s %s (%s)' % (arm, cid, c['layout']), ok,
                '%d recorded fires: |c_solver - fire_np| max %.1e; offline (b1_rec.xy + forward_np + p0) rel %.2e; offline_c (jax) %s; '
                '| |d+c| - |D_k| row | rel %.1e; | |c| - nc row | rel %.1e; p0-slot |c| %.1e'
                % (len(fired), e_np, e_off, ('rel %.2e' % e_jax) if have_jax else 'not run (no jax on this python)', e_D, e_nc, p0slot))


def t4(out):
    rng = np.random.default_rng(1)
    res = []
    for arm in ('N2C', 'N2W'):
        P = S.load_params(arm)[0]
        for lay, n in (('d1', 256), ('d1_p0slot', 257)):
            dp = rng.normal(size=n)
            c = S.ht_n2().fire_np(P, np.zeros(n), dp, lay)
            f = S.N2Fire(arm, P, lay, '', '')
            c2 = f.forward(np.stack([np.zeros(n), dp])[None])[0, 0]
            res.append((arm, lay, float(np.max(np.abs(c))), float(np.max(np.abs(c2)))))
    rep('4 d_k = 0 -> c = 0', all(a == 0.0 and b == 0.0 for _, _, a, b in res), str(res))


def t5(out):
    from HighOrderIntegration.io.naming import physics_label
    _D, H, _R = HC.hl_modules()
    cs = [x for x in HC.all_cases() if x['family'] == 'F10']
    bad = H.check_cases(cs)
    c = case('F10_traffic_lwr_T5__M256')
    eq = H.make_eq(c)
    p, how, w = ensure_ref(c)
    from HighOrderIntegration.benchmark import refcache as RC
    m = RC.install(H.make_eq(c))
    rep('5 F10 builds, Lexact, reference at M 256', not bad and 'Lexact' in physics_label(eq) and m is not None and m['kind'] == 'radau',
        'cases %s; label %s; check_cases problems %s; reference %s (%s; %.1f s; floor %.2e; Radau %d steps)'
        % ([x['case_id'] for x in cs], physics_label(eq), bad, os.path.basename(p), how[:60], w, m['floor'], m['nsteps']))


def t6(out):
    for c in RN.cases(smoke=True):
        ensure_ref(c)
        for arm in S.ARMS:
            d = os.path.join(out, 't6', arm, c['case_id'])
            hl, row, checks, *_ = RN.run_one(c, c['ladder'][0], arm, d)
            files = ('steps.csv', 'passes.csv', 'pieces.csv', 'start.csv', 'steps_ledger.csv', 'run_row.json', 'checks.json', 'ht_passes.csv',
                     'ht_meta.json')
            miss = [f for f in files if not os.path.isfile(os.path.join(d, f))]
            nf = len(os.listdir(os.path.join(d, 'fields')))
            ok = hl['status'] == 'ok' and not miss and not hl['checks_failed'] and nf == 6 and all(s_['saved'] for s_ in hl['saves'])
            rep('6 real run %s %s N %d' % (arm, c['case_id'], c['ladder'][0]), ok,
                'status %s, err_T %.3e, passes %d, fallbacks %d, fires %s, wall %.2f s, %d fields, missing %s, failed checks %s'
                % (hl['status'], hl['err_T_rel_l2'], hl['passes_total'], hl['steps_fell_back'],
                   (hl.get('hermes') or {}).get('counters', {}).get('fires_total', '-'), hl['wall_s'], nf, miss, hl['checks_failed']))


def t7(out):
    """fires IN PIECES on a real fallback run, gate rule on the piece rows"""
    for cid, N, need in (('F7_fisher_kpp_T5__M256', 4, True), ('F8_buckley_leverett_T5__M256', 16, False)):
      c = case(cid)
      ensure_ref(c)
      N5 = HC.n_at(c, N)
      for arm in ('N2C', 'N2W'):
        d = os.path.join(out, 't7', arm, cid)
        hl, *_ = RN.run_one(c, N5, arm, d)
        rows = RN.rcsv(os.path.join(d, 'ht_passes.csv'))
        prow = [r for r in rows if r['level'] == 'piece']
        pf = [r for r in prow if r['fired'] == '1']
        g = RN.gate_check(prow)
        cnt = hl['hermes']['counters']
        bad = [r for r in pf if not (int(r['k']) >= 2 and 0.4 < min(1.0, float(r['q_gate'])) and float(r['q_gate']) <= 2.5)]
        ok = hl['status'] == 'ok' and hl['steps_fell_back'] > 0 and (len(pf) > 0 or not need) and len(pf) == cnt['fires_piece'] and not g['violations'] and not bad
        rep('7 fires in pieces (%s %s N %d%s)' % (arm, cid, N5, '' if need else ', fires not required: record of the gate on pieces'), ok,
            'fallbacks %d, piece pass rows %d, piece fires %d (counter %d, by depth %s), full-step fires %d, piece gate closed: k<2 %d, '
            'q %d, ALT %d; violations on piece rows %d; err_T %.3e' % (hl['steps_fell_back'], len(prow), len(pf), cnt['fires_piece'],
                                                                     cnt['fires_piece_by_depth'], cnt['fires_full'], cnt['piece_closed_k_lt_2'],
                                                                     cnt['piece_closed_q'], cnt['piece_closed_alt'], len(g['violations']), hl['err_T_rel_l2']))


def t8(out):
    """zero corrector (c = 0, the piece gate evaluated, the fire called and charged) == HERM bit for bit on runs WITH fallbacks"""
    for cid, N, need in (('F7_fisher_kpp_T5__M256', 4, True), ('F8_buckley_leverett_T5__M256', 16, False)):
        c = case(cid)
        ensure_ref(c)
        N = HC.n_at(c, N)
        a = os.path.join(out, 't8', 'zero', cid)
        b = os.path.join(out, 't8', 'herm', cid)
        hz, _rz, _cz, sz, *_ = RN.run_one(c, N, 'HERM', a, zero=True)
        hh, _rh, _ch, sh, *_ = RN.run_one(c, N, 'HERM', b)
        same = [f for f in ('steps.csv', 'passes.csv', 'pieces.csv', 'start.csv') if filecmp.cmp(os.path.join(a, f), os.path.join(b, f), shallow=False)]
        st = np.array_equal(sz.hist[-1][1], sh.hist[-1][1])
        fz = all(np.array_equal(np.load(os.path.join(a, 'fields', f)), np.load(os.path.join(b, 'fields', f))) for f in os.listdir(os.path.join(b, 'fields')))
        nfire = sz.ht_pcnt['fires_piece']
        lz, lh = dict(sz.c.led.counts), dict(sh.c.led.counts)
        diff = {k: lz.get(k, 0) - lh.get(k, 0) for k in set(lz) | set(lh) if lz.get(k, 0) != lh.get(k, 0)}
        ok_led = all(n == nfire and (k[1] == 'nn[n2]' or str(k[1]).startswith('axpy[')) for k, n in diff.items())
        cnt = all(getattr(sz.c, k) == getattr(sh.c, k) for k in ('nnewton', 'nsteps', 'nsubfb', 'nf', 'nJ', 'nstarthalve') if hasattr(sz.c, k))
        ok = len(same) == 4 and st and fz and ok_led and cnt and hz['steps_fell_back'] > 0 and (nfire > 0 or not need)
        rep('8 zero corrector == HERM %s N %d' % (cid, N), ok,
            'identical csv %d/4 (steps, passes, pieces, start), final state %s, the 6 saved fields %s, counters %s, fallbacks %d, zero fires in pieces %d '
            '(gate evaluated %d times); ledger difference = exactly the fire charges %s: %s'
            % (len(same), st, fz, cnt, hz['steps_fell_back'], nfire, sz.ht_pcnt['piece_gate_evals'], ok_led, sorted(diff.items())))


def t9(out):
    """the piece stop rule of 8 Dec (a fired pass's test reads D = d + c) on Fisher-KPP M 256, native N 4 (T = 5: N 40), coupled:
    the iteration error left at fired piece exits, and the error at t = 1 against the exact-exit value 8.88e-8 (PLAN section 16)"""
    import ht1d_diag as DG
    c = case('F7_fisher_kpp_T5__M256')
    ensure_ref(c)
    N = HC.n_at(c, 4)
    res = {}
    for ps in ('d', 'D', 'V'):
        d = DG.diag_run(c, N, 'N2C', replace=False, piece_stop=ps)
        sm = DG.summarise(d)
        t1 = [r for r in d['traj'] if abs(r['t'] - 1.0) < 1e-9][0]
        res[ps] = dict(err_t1=t1['err'] / t1['refn'], exit_fired=sm['exit_fired'], iter_fired=sm['iter_mean_exit_fired'],
                       iter_plain=sm['iter_mean_exit_plain'], fires=sm['fires_piece'], passes=sm['passes'])
    ex = 8.878e-08
    o, n = res['d'], res['D']
    v = res['V']
    ok = n['iter_fired'] < o['iter_fired'] and abs(n['err_t1'] - ex) < abs(o['err_t1'] - ex)      # the approved rule moves toward the exact value

    rep('9 piece stop reads D on fired passes (Fisher-KPP M256 N%d, coupled)' % N, ok,
        "old rule 'd': err(t=1) %.3e, %d fired exits with iteration error %.2e (plain exits %.2e), %d piece fires, %d passes; "
        "new rule 'D': err(t=1) %.3e, %d fired exits with iteration error %s (plain exits %.2e), %d piece fires, %d passes; exact-exit value %.3e"
        "; variant 'V' (fired passes never stop, not approved): err(t=1) %.3e, %d fired exits, plain-exit iteration error %.2e, %d piece fires, %d passes"
        % (o['err_t1'], o['exit_fired'], o['iter_fired'], o['iter_plain'], o['fires'], o['passes'], n['err_t1'], n['exit_fired'],
           ('%.2e' % n['iter_fired']) if n['exit_fired'] else 'n/a', n['iter_plain'], n['fires'], n['passes'], ex,
           v['err_t1'], v['exit_fired'], v['iter_plain'], v['fires'], v['passes']))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*', type=int, default=None)
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    os.environ['HOI_REF_DIR'] = os.path.join(out, 'references')
    os.makedirs(os.environ['HOI_REF_DIR'], exist_ok=True)
    print('S5 pins:', S.check_s5(), flush=True)
    for i, fn in ((1, t1), (2, t2), (3, t3), (4, t4), (5, t5), (6, t6), (7, t7), (8, t8), (9, t9)):
        if a.only and i not in a.only:
            continue
        t0 = time.time()
        try:
            fn(out)
        except Exception as e:
            import traceback
            traceback.print_exc()
            rep('%d (exception)' % i, False, '%s: %s' % (type(e).__name__, e))
        print('   test %d: %.1f s' % (i, time.time() - t0), flush=True)
    nbad = sum(1 for _n, ok, _d in RES if not ok)
    with open(os.path.join(out, 'test_results.json'), 'w') as fh:
        json.dump([dict(test=n, ok=o, detail=d) for n, o, d in RES], fh, indent=1)
    print('%d tests, %d failed' % (len(RES), nbad), flush=True)
    return 1 if nbad else 0


if __name__ == '__main__':
    sys.exit(main())
