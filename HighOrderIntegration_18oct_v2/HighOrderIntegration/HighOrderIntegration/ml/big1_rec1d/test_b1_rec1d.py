"""test_b1_rec1d.py -- tests of the 1-D record path (big-training stage 1, d = 1), every one through the REAL code path
(the campaign's scheme, the real recorder hooks, the real S5 selection code, the real writer; no hand-made record).

    PYTHONPATH=<package root> HOI_BACKEND=banded python -B -s test_b1_rec1d.py --s5-tree <S5_3d> --out <empty dir> [--quick]

(I)  records on == off, bit for bit (final state, counters, ledger, bookkeeping kinds, e_log, run metrics, rules tag, hermLOCKED
     counters): HLRecorder + Capture of EVERY step and EVERY fallback piece vs no recorder; toys with rejections / fallbacks and one
     real configuration; plus an injected recorder error (the run is still identical, the recorder reports itself broken)
(M)  the maps: on every captured pass, the private full-step map gives production's d_k (relative difference <= 1e-13) and the
     piece map with the pass's own L state gives the piece's d_k; the rebuilt rejecting pass's |d_k| equals the scheme's
(E)  end to end on ONE real short run (F3_sindecay_n0__M512, rungs 16 and 24): census -> class_v2 -> bn_select -> capture ->
     labels -> raw records; identity census == capture; full and piece records written; index sha256 == files; MANIFEST
(L)  label residuals: every record's |Psi(u*) - u*| / nu <= 1e-11 and its method / rule recorded; label_res_over_e reported
(R)  the reader: y = (u* - u_k - d_k) / max|d_k| from the files, |e| == the index's ne to 1e-12 (relative); d_prev zeros at k = 0
(S)  selection determinism: bn_select on the written census rows reproduces the written selection
(J)  the job refuses an existing RUN without --resume; --resume with the same identity skips the DONE configurations
(P)  the package manifest (when run from an assembled package: B1_PKG_DIR) verifies"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

OK = []


def check(name, cond, detail=''):
    OK.append((name, bool(cond)))
    print('%s %s%s' % ('OK  ' if cond else 'FAIL', name, (': ' + str(detail)) if detail else ''), flush=True)


TIMING = lambda k: k == 'wall' or k.startswith('t_') or k.startswith('w_')      # noqa: E731


def _diff(a, b):
    """test_hermlocked_1d.diff (the campaign's identity test), + the hermLOCKED counters"""
    from HighOrderIntegration.benchmark import run_metrics as RM
    (sa, ua, fa), (sb, ub, fb) = a, b
    if fa != fb:
        return 'failure %r vs %r' % (fa, fb)
    if (ua is None) != (ub is None) or (ua is not None and not np.array_equal(ua, ub)):
        return 'final state'
    ca = {k: v for k, v in sa.c.as_dict().items() if not TIMING(k)}
    cb = {k: v for k, v in sb.c.as_dict().items() if not TIMING(k)}
    if ca != cb:
        return 'counters'
    if dict(sa.c.led.counts) != dict(sb.c.led.counts):
        return 'ledger'
    if dict(sa.c.led.bk_kinds) != dict(sb.c.led.bk_kinds):
        return 'ledger bookkeeping kinds'
    if sa.e_log != sb.e_log:
        return 'e_log'
    if RM.fields(sa) != RM.fields(sb):
        return 'run metrics'
    if sa.rules_tag != sb.rules_tag:
        return 'rules_tag'
    hc = lambda s: (s.n_exit_tests, s.n_reject_exit, s.n_threshold_only_steps, json.dumps(s.exit_log, sort_keys=True, default=str))  # noqa: E731
    if hc(sa) != hc(sb):
        return 'hermLOCKED counters'
    if sorted(sa.opts) != sorted(sb.opts):
        return 'options %s vs %s' % (sorted(sa.opts), sorted(sb.opts))
    return ''


def _plain(cfg, N, recorders, inject_error=False):
    import b1_cases as C
    import b1_rec as R
    import hl_records as HR
    from HighOrderIntegration.benchmark import protocols as PR
    eq = C.make_eq(cfg['family'], cfg['kw'])
    s, _fl = R.build_scheme(eq)
    hl = cap = None
    if recorders:
        hl = HR.HLRecorder('t').attach(s)
        cap = R.Capture(s, hl, all_steps=True).attach()
        if inject_error:
            cap.on_pass = lambda *a, **k: R._guard(lambda self, *x, **y: 1 / 0)(cap, *a, **k)
    with np.errstate(all='ignore'):
        try:
            u = s.advance(eq.u0(), eq.T / N, eq.T, start=PR.START); f = ''
        except Exception as e:                       # noqa: BLE001
            u, f = None, '%s: %s' % (type(e).__name__, str(e)[:120])
    if hl is not None:
        hl.finish(); cap.finish()
    return (s, u, f), hl, cap


TOY_KW = {'F3': ('F3', dict(case='steep', mean=1.1, amp=0.9, steep=3.0, kappa0=0.1, n_exp=0.0)),
          'F3b': ('F3', dict(case='steep', mean=1.1, amp=0.9, steep=3.0, kappa0=0.3, n_exp=0.0)),
          'F1': ('F1', dict(S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=1.0))}
TOYS = (('F3', 5), ('F3', 8), ('F3', 24), ('F3b', 6), ('F1', 16))      # test_hermlocked_1d.TOYS: fallbacks, long attempts, smooth


def toy_cfg(key):
    fam, kw = TOY_KW[key]
    return dict(case='toy_%s__M64' % key, family=fam, kw=dict(kw, M=64), M=64)


def test_identity(quick):
    import b1_cases as C
    sets = [(toy_cfg(k), n) for k, n in (TOYS[:3] if quick else TOYS)]
    sets.append((C.configs(only={'F3_sindecay_n0__M512'})[0], 16))
    for cfg, N in sets:
        a, _h, _c = _plain(cfg, N, False)
        b, hl, cap = _plain(cfg, N, True)
        d = _diff(a, b)
        npc = sum(len(c['pieces']) for c in cap.caps.values())
        nps = sum(len(c['passes']) for c in cap.caps.values())
        check('(I) records on == off, %s N %d: %s (captured steps %d, passes %d, pieces %d, recorder %s)' % (
            cfg['case'], N, d or 'bit-identical', len(cap.caps), nps, npc, cap.broken or 'ok'), not d and not cap.broken and nps > 0)
    cfg, N = sets[-1]
    a, _h, _c = _plain(cfg, N, False)
    b, hl, cap = _plain(cfg, N, True, inject_error=True)
    d = _diff(a, b)
    check('(I) an error inside the recorder never reaches the scheme, %s N %d: %s; recorder reports %r' % (
        cfg['case'], N, d or 'bit-identical', (cap.broken or '')[:60]), not d and bool(cap.broken))
    return sets


def test_maps():
    import b1_cases as C
    import b1_label as LB
    cfg = C.configs(only={'F3_sindecay_n0__M512'})[0]
    worst, nfull, worst_p, npc, rb = 0.0, 0, 0.0, 0, []
    caps = []
    for N in (8, 16):                    # N 8: rate rejects (q > 1) at the top of a pass -> the rebuilt rejecting pass
        _r, hl, cap = _plain(cfg, N, True)
        caps += [(_r[0], c) for _n, c in sorted(cap.caps.items())]
    for s, c in caps:
        mp = LB.FullMap(s, c)
        for p in c['passes']:
            d = mp.d(p['u'])
            worst = max(worst, float(np.linalg.norm(d - p['d']) / max(np.linalg.norm(p['d']), 1e-300))); nfull += 1
        al = c['att_last']
        if c['att'] and c['att']['outcome'] != 'accepted' and len(c['passes']) < c['att']['passes'] and al['u'] is not None:
            dr = mp.d(al['u'])
            rb.append(abs(float(np.linalg.norm(dr)) - al['nd']) / al['nd'])
        for pc in c['pieces']:
            for x in pc['passes']:
                pm = LB.PieceMap(s, pc, iL=x['iL'])
                d = pm.d(x['u'])
                worst_p = max(worst_p, float(np.linalg.norm(d - x['d']) / max(np.linalg.norm(x['d']), 1e-300))); npc += 1
    check('(M) full-step map == production d_k on %d passes (largest relative difference %.1e)' % (nfull, worst), nfull > 0 and worst <= 1e-13)
    check('(M) piece map (its own L state) == production d_k on %d piece passes (largest relative difference %.1e)' % (npc, worst_p),
          npc > 0 and worst_p <= 1e-13)
    check('(M) rebuilt rejecting passes: |d_k| == the scheme\'s to %.1e (%d rebuilt)' % (max(rb) if rb else 0.0, len(rb)), bool(rb) and all(x <= 1e-12 for x in rb))


def test_end_to_end(s5_tree, out):
    import b1_job as J
    import b1_write as WR
    import b1_select as SL
    run = os.path.join(out, 'run_e2e')
    t0 = time.time()
    rc = J.main(['all', '--run', run, '--s5-tree', s5_tree, '--cases', 'F3_sindecay_n0__M512', '--rungs', '16', '24'])
    wall = time.time() - t0
    res = json.load(open(os.path.join(run, 'results', 'F3_sindecay_n0__M512.json')))
    check('(E) b1_job all on F3_sindecay_n0__M512 rungs 16, 24: rc %d, %.1f s, census rows %d, selected steps %d, records %d' % (
        rc, wall, res['census_rows'], res['selected_steps'], res['records']), rc == 0 and res['records'] > 0)
    check('(E) identity census == capture on every selected step (%d bad)' % len(res['identity_bad']), not res['identity_bad'])
    rows = WR.read_csv(os.path.join(run, 'data', 'record_index.csv'))
    lv = {}
    for r in rows:
        lv[r['level']] = lv.get(r['level'], 0) + 1
    check('(E) full-step and piece records written: %s' % lv, lv.get('full', 0) > 0 and lv.get('piece', 0) > 0)
    BN, BC, BS, VS, NK, NM = SL.s5(s5_tree)
    cols = list(open(os.path.join(run, 'data', 'record_index.csv')).readline().strip().split(','))
    check('(E) index columns = v2_stageb.INDEX_COLS + the brief\'s extras (d, attempt, pick, part, n_f, label_res_over_e, ne) + 1-D extras',
          cols[:len(VS.INDEX_COLS)] == list(VS.INDEX_COLS) and all(c in cols for c in ('d', 'attempt', 'level', 'pick', 'part', 'n_f', 'label_res_over_e', 'ne')))
    bad = [r['rid'] for r in rows if WR.sha_file(os.path.join(run, 'data', r['rec_file'])) != r['sha256']]
    check('(E) index sha256 == rec files (%d rows)' % len(rows), not bad, bad[:3])
    man = WR.read_csv(os.path.join(run, 'data', 'MANIFEST.csv'))
    mb = [m['path'] for m in man if WR.sha_file(os.path.join(run, 'data', m['path'])) != m['sha256']
          or os.path.getsize(os.path.join(run, 'data', m['path'])) != int(m['bytes'])]
    listed = {m['path'] for m in man}
    need = {r['rec_file'] for r in rows} | {r['step_file'] for r in rows} | {'record_index.csv'}
    check('(E) MANIFEST.csv: %d files, every sha256 / size matches, every record / step file and the index listed' % len(man),
          not mb and need <= listed, (mb[:3], sorted(need - listed)[:3]))
    return run, rows, res


def test_labels(rows, res):
    v = [float(r['ustar_residual_over_nu']) for r in rows]
    meth = {}
    for r in rows:
        meth[(r['level'], r['ustar_method'], r['label_rule'], r['label_jvp'])] = meth.get((r['level'], r['ustar_method'], r['label_rule'], r['label_jvp']), 0) + 1
    check('(L) every label |Psi(u*) - u*| / nu <= 1e-11 (largest %.2e); methods %s' % (max(v), meth), max(v) <= 1e-11)
    lr = np.array([float(r['label_res_over_e']) for r in rows])
    check('(L) label_res_over_e recorded on every record: median %.2e, max %.2e (not filtered)' % (float(np.median(lr)), float(lr.max())),
          np.all(np.isfinite(lr)) and len(lr) == len(rows))
    rej = [r for r in rows if r['level'] == 'full' and r['attempt'] == 'rejected']
    check('(L) rejected first attempts (L / E) are labelled Newton first: %d of %d' % (sum(r['ustar_method'] == 'newton' for r in rej), len(rej)),
          rej and all(r['ustar_method'] == 'newton' for r in rej))
    w = res['stats']['label_walls']
    check('(L) label walls: %d labels, median %.3f s, max %.3f s' % (len(w), float(np.median(w)), float(np.max(w))), len(w) > 0)


def test_reader(run, rows):
    import b1_write as WR
    data = os.path.join(run, 'data')
    worst, n, k0 = 0.0, 0, 0
    for r in rows:
        x = WR.read_record(data, r)
        ne = float(r['ne'])
        worst = max(worst, abs(x['e_norm'] - ne) / ne)
        n += 1
        if int(r['k']) == 0:
            k0 += 1
        rc = np.load(os.path.join(data, r['rec_file']))
        if int(r['k']) == 0 and np.any(rc['d_prev']):
            worst = float('inf')
        if x['x'].shape != (2, int(r['M'])) or not np.all(np.isfinite(x['y'])):
            worst = float('inf')
    check('(R) reader: y = (u* - u_k - d_k) / max|d_k| on %d records; |e| vs the index ne: largest relative difference %.1e' % (n, worst),
          n > 0 and worst <= 1e-12)
    pr = [r for r in rows if r['level'] == 'piece'][:1]
    if pr:
        x = WR.read_record(data, pr[0])
        st = np.load(os.path.join(data, pr[0]['step_file']))
        check('(R) a piece record reads back: %s (h %.3e, depth %d, nu %.4f)' % (pr[0]['rid'], float(st['h']), int(st['depth']), float(st['nu'])),
              np.all(np.isfinite(x['y'])) and float(st['h']) > 0)


def test_selection(run, s5_tree):
    import b1_select as SL
    import b1_write as WR
    BN, BC, BS, VS, NK, NM = SL.s5(s5_tree)
    sd = os.path.join(run, 'sel', 'F3_sindecay_n0__M512')
    dc = json.load(open(os.path.join(sd, 'cfg_b1_1d.json')))
    rows = WR.read_csv(os.path.join(run, 'census', 'F3_sindecay_n0__M512_steps.csv'))
    sel, flags = BS.select_steps(dc, rows, 'class_v2')
    ps = BS.netoff_passes(dc, sel, rows)
    w_sel = WR.read_csv(os.path.join(sd, 'selected_steps.csv'))
    w_ps = WR.read_csv(os.path.join(sd, 'selected_passes_netoff.csv'))
    same = [(s['rung'], s['n'], s['class']) for s in w_sel] == [(str(s['rung']), str(s['n']), s['class']) for s in sel] and \
        [(p['n'], p['k'], p['pick']) for p in w_ps] == [(str(p['n']), str(p['k']), p['pick']) for p in ps]
    cls = {}
    for r in rows:
        cls[r['class_v2']] = cls.get(r['class_v2'], 0) + 1
    check('(S) bn_select on the written census reproduces the written selection (%d steps, %d passes); census classes %s' % (
        len(sel), len(ps), cls), same)
    q = dc['quotas']
    check('(S) 1-D quotas in the config: FIT %s, tail per class %d, select case per class %d' % (
        q['fit_per_case_per_round'], BS.cell_quota(dc, 'SELECT', False, 'M'), BS.cell_quota(dc, 'SELECT', True, 'M')),
        q['fit_per_case_per_round'] == dict(M=150, S=200, L=150, E=150) and BS.cell_quota(dc, 'SELECT', False, 'M') == 17
        and BS.cell_quota(dc, 'SELECT', True, 'M') == 100)


def test_job_guard(run, s5_tree):
    import b1_job as J
    rc1 = J.main(['all', '--run', run, '--s5-tree', s5_tree, '--cases', 'F3_sindecay_n0__M512', '--rungs', '16', '24'])
    t0 = time.time()
    rc2 = J.main(['all', '--run', run, '--s5-tree', s5_tree, '--cases', 'F3_sindecay_n0__M512', '--rungs', '16', '24', '--resume'])
    rc3 = J.main(['all', '--run', run, '--s5-tree', s5_tree, '--cases', 'F3_sindecay_n0__M512', '--rungs', '16', '--resume'])
    check('(J) existing RUN refused without --resume (rc %d); --resume, same identity: DONE skipped (rc %d, %.1f s); --resume, other '
          'identity refused (rc %d)' % (rc1, rc2, time.time() - t0, rc3), rc1 == 2 and rc2 == 0 and rc3 == 2)


def test_pin():
    d = os.environ.get('B1_PKG_DIR')
    if not d:
        print('SKIP (P) B1_PKG_DIR not set (not run from an assembled package)', flush=True)
        return
    import b1_pin1d as P
    bad, msha = P.verify(d)
    want = os.environ.get('B1_PKG_MANIFEST_SHA', '')
    check('(P) package manifest verifies (%s mismatches), sha256 %s%s' % (len(bad), msha[:16], (' == expected' if msha == want else ' (expected %s)' % want[:16]) if want else ''),
          not bad and (not want or msha == want))
    import HighOrderIntegration as HOI
    import hashlib
    from b1_pin1d import WC_SHA
    pk = os.path.dirname(os.path.abspath(HOI.__file__))
    got = {k: hashlib.sha256(open(os.path.join(pk, *k.split('/')), 'rb').read()).hexdigest() for k in WC_SHA}
    check('(P) the imported rhem2.py / rhem3.py are the stored runs\' working-tree files', got == WC_SHA)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--s5-tree', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--quick', action='store_true', help='the job\'s unit-test line: fewer toys')
    a = ap.parse_args(argv)
    if os.path.exists(a.out) and os.listdir(a.out):
        print('REFUSED: --out %s is not empty' % a.out); return 2
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    import b1_cases as C
    C.hl_modules()
    import HighOrderIntegration as HOI
    print('package %s; python %s; numpy %s' % (os.path.dirname(HOI.__file__), sys.version.split()[0], np.__version__), flush=True)
    tw = time.time(); test_pin(); print('  (P) %.1f s' % (time.time() - tw), flush=True)
    tw = time.time(); test_identity(a.quick); print('  (I) %.1f s' % (time.time() - tw), flush=True)
    tw = time.time(); test_maps(); print('  (M) %.1f s' % (time.time() - tw), flush=True)
    tw = time.time(); run, rows, res = test_end_to_end(a.s5_tree, a.out); print('  (E) %.1f s' % (time.time() - tw), flush=True)
    test_labels(rows, res)
    test_reader(run, rows)
    test_selection(run, a.s5_tree)
    tw = time.time(); test_job_guard(run, a.s5_tree); print('  (J) %.1f s' % (time.time() - tw), flush=True)
    nf = sum(1 for _n, ok in OK if not ok)
    print('%s %d/%d (%.1f s)' % ('ALL OK' if nf == 0 else 'FAILED', len(OK) - nf, len(OK), time.time() - t0), flush=True)
    return 0 if nf == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
