"""test_sp1d.py -- tests of the 1-D HERM step probe, on the REAL modules (the pinned package on PYTHONPATH, the lead's
sp_stats / sp_search by path) and through the real writer (b1_rec.write_census_run via sp1d_job.task_run).  Writes only under --out.

    python -B -s test_sp1d.py --out DIR --sp-dir SP [--census CENSUS_RUNS] [--only 1 2 ...]

 1  reaction-diffusion subclass: transport on -> f == BistableBurgers1D.f bit for bit, remainder tangent == remainder.py's F4
    branch bit for bit, ndot_mode 'stencil' as F4's; transport off -> f == cond + reaction bit for bit, and f_on - f_off ==
    -flux_div (round-off); r 8, a 1.5 = the two-front case's values (b1_cases.ROWS)
 2  a short full HERM run (M 128, T 0.2, N 20) with the subclass, transport on == F4 bit for bit (steps.csv / solves.csv bytes,
    end state, row.json counters / ledger / flags)
 3  census identity (part A): F4_two_front M512 N80 and F3_sindecay_n0 M512 N48 through the job (sp1d_job run --part A) ==
    the census bit for bit (steps.csv, solves.csv; row.json except wall_s); the census files' sha256 are printed
 4  D: rho(L(u0)) by dense eigvals == scipy ARPACK eigs (largest magnitude) to 1e-8 relative, per family, M 256
 5  a drive on a tiny grid (M 64, real cases RD / F3 k0.075 / F6 k0.05 at short start ladders): drive_new_case + ladder_3c +
    reference + 8x leg + errors; sp_stats checks_ok on every run; meta.json fields; u_end sha256; err of the ref vs itself = 0
 6  resume: the same drive on a copy of the finished runs (no drive marker) reruns nothing (DONE mtimes unchanged) and gives the
    same rows (wall / rss columns excluded)
 7  SIGTERM: sp1d_job run --part A in a subprocess, TERM after 1.5 s -> exit 75, no DONE without records; rerun -> identity ok"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import sp1d_cases as SC  # noqa: E402
import sp1d_job as J  # noqa: E402

OK = []


def check(name, cond, detail=''):
    OK.append((name, bool(cond)))
    print('%s %s%s' % ('OK  ' if cond else 'FAIL', name, (': ' + str(detail)) if detail else ''), flush=True)


def t1():
    from HighOrderIntegration.equations.burgers import BistableBurgers1D
    from HighOrderIntegration.integrators.sanaa import remainder as RM
    from sp1d_eq import BistableTransportSwitch1D
    kw = dict(SC.rows_by_key()['F4_two_front'][4])
    check('1 two-front r, a', kw['r'] == 8.0 and kw['a'] == 1.5, 'r %s a %s' % (kw['r'], kw['a']))
    rng = np.random.default_rng(0)
    for M in (64, 512):
        k = dict(kw, M=M)
        e0, e1, e2 = BistableBurgers1D(**k), BistableTransportSwitch1D(transport=True, **k), BistableTransportSwitch1D(transport=False, **k)
        u0 = e0.u0()
        for i in range(3):
            u = u0 * (1.0 + 1e-2 * rng.standard_normal(M))
            v = rng.standard_normal(M)
            check('1 M%d s%d transport on: f bit-equal' % (M, i), np.array_equal(e0.f(u, 0.0), e1.f(u, 0.0)))
            check('1 M%d s%d transport on: remainder tangent bit-equal' % (M, i),
                  np.array_equal(RM._remainder_tangent(e0, u, v, 0.0), RM._remainder_tangent(e1, u, v, 0.0)))
            check('1 M%d s%d transport off: f == cond + reaction bit-equal' % (M, i),
                  np.array_equal(e2.f(u, 0.0), e2.cond(u) + e2.reaction(u)))
            d = e1.f(u, 0.0) - e2.f(u, 0.0) + e1.flux_div(u)
            check('1 M%d s%d f_on - f_off == -flux_div' % (M, i), np.max(np.abs(d)) <= 1e-12 * np.max(np.abs(e1.flux_div(u))),
                  '%.1e' % np.max(np.abs(d)))
            jv = e2.jvp(u, v, 0.0) - e2.L(u) @ v
            check('1 M%d s%d transport off: remainder tangent == jvp - L v' % (M, i),
                  np.max(np.abs(RM._remainder_tangent(e2, u, v, 0.0) - jv)) <= 1e-9 * (1 + np.max(np.abs(jv))))
        check('1 M%d ndot_mode' % M, RM.ndot_mode(e0) == RM.ndot_mode(e1) == RM.ndot_mode(e2) == 'stencil',
              (RM.ndot_mode(e0), RM.ndot_mode(e1), RM.ndot_mode(e2)))
        check('1 M%d u0 equal' % M, np.array_equal(e0.u0(), e2.u0()))


def t2(out):
    SC.install_make_eq()
    import b1_rec as R
    kw = dict(SC.rows_by_key()['F4_two_front'][4], M=128, T=0.2)
    dirs = []
    for fam, k in (('F4', kw), ('F4RD', dict(kw, transport=True))):
        cfg = dict(case='t2', family=fam, kw=k)
        r = R.run(cfg, 20)
        d = os.path.join(out, 't2', fam)
        row = R.write_census_run(d, cfg, 20, r)
        dirs.append((d, r, row))
    (da, ra, xa), (db, rb, xb) = dirs
    for f in ('steps.csv', 'solves.csv'):
        check('2 %s bytes equal' % f, open(os.path.join(da, f), 'rb').read() == open(os.path.join(db, f), 'rb').read())
    check('2 end state equal', ra['u'] is not None and np.array_equal(ra['u'], rb['u']))
    ja, jb = json.load(open(os.path.join(da, 'row.json'))), json.load(open(os.path.join(db, 'row.json')))
    check('2 row.json equal (wall excluded)', all(ja[k] == jb[k] for k in ja if k != 'wall_s'),
          [k for k in ja if k != 'wall_s' and ja[k] != jb[k]])
    check('2 run has steps', xa['n_steps'] > 0, xa['n_steps'])


def t3(out, sp, census):
    if not census:
        check('3 census identity (no --census given: skipped)', True)
        return
    for case, N in SC.IDENTITY_RUNGS:
        for f in ('steps.csv', 'solves.csv', 'row.json'):
            print('    census %s N%d %s sha256 %s' % (case, N, f, J.sha_file(os.path.join(census, case, 'N%04d' % N, f))))
    rc = J.main(['run', '--part', 'A', '--out', os.path.join(out, 't3'), '--sp-dir', sp, '--workers', '2', '--census', census])
    idr = json.load(open(os.path.join(out, 't3', 'identity.json')))
    for x in idr['rungs']:
        check('3 identity %s N%d' % (x['case'], x['N']), x.get('identical'),
              {k: x.get(k) for k in ('steps.csv_equal', 'solves.csv_equal', 'row_json_diff_keys')})
    check('3 exit 0', rc == 0, rc)


def t4(out):
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import eigs
    for key in ('F3_sindecay_n0_k0p075', 'F6_n3_k0p05', 'RD_two_front_n1'):
        cfg = next(c for c in SC.configs('B', [key], (512,)))
        cfg = dict(cfg, case=cfg['case'].replace('M512', 'M256'), kw=dict(cfg['kw'], M=256), M=256)
        r = J.task_rho(dict(out=os.path.join(out, 't4'), cfg=cfg))
        eq = SC.make_eq(cfg)
        A = eq.L(eq.u0()).toarray()
        lam = eigs(csr_matrix(A), k=1, which='LM', return_eigenvectors=False, tol=1e-12, maxiter=100000)
        rho2 = float(np.abs(lam[0]))
        check('4 rho %s eigvals vs ARPACK' % key, abs(r['rho'] - rho2) <= 1e-8 * rho2, '%.10g vs %.10g' % (r['rho'], rho2))
        check('4 rho %s <= Gershgorin' % key, r['rho'] <= r['gershgorin_bound'] * (1 + 1e-12))


def tiny_cfgs():
    out = []
    for key, start in (('RD_two_front_n1', (48, 64)), ('F3_sindecay_n0_k0p075', (24, 32)), ('F6_n3_k0p05', (24, 32))):
        c = next(c for c in SC.configs('B', [key], (512,)))
        c = dict(c, case='%s__M64' % key, kw=dict(c['kw'], M=64), M=64, start_N=start, second_leg=(key == 'RD_two_front_n1'))
        out.append(c)
    return out


def t5(out, sp):
    ST, SS = J.load_sp(sp)
    pool = J.Pool(3)
    o = os.path.join(out, 't5')
    res = {}
    for c in tiny_cfgs():
        rho = J.task_rho(dict(out=o, cfg=c))
        d = J.drive_case(c, o, pool, ST, SS, rho)
        res[c['case']] = d
        s = d['search']
        legs = [x['leg'] for x in s['runs']]
        check('5 %s drive ok' % c['case'], d['ok'], s['flags'])
        check('5 %s legs' % c['case'], legs[:len(c['start_N'])] == ['start'] * len(c['start_N']) and 'ref' in legs, legs)
        check('5 %s ladder_3c' % c['case'], isinstance(s['ladder_3c'].get('N'), list), s['ladder_3c'])
        for N in sorted({x['N'] for x in s['runs']}):
            rd = J.run_dir(o, c['case'], N)
            st = ST.stats_c1d(rd)
            meta = json.load(open(os.path.join(rd, 'meta.json')))
            okm = all(k in meta for k in ('case', 'dim', 'law', 'coefficient', 'grid', 'N', 'dt', 'span', 't0', 'CFL', 'CFL_def', 'D',
                                          'D_method', 'exit_rule', 'budget', 'tree_commit', 'peak_rss_mb', 'wall_s', 'status'))
            shaok = (not meta['u_end_sha256']) or J.sha_file(os.path.join(rd, 'u_end.npy')) == meta['u_end_sha256']
            check('5 %s N%d sp_stats checks / meta / sha' % (c['case'], N), st['checks_ok'] and okm and shaok and meta['exit_rule'] == 'ON',
                  st['checks'])
            if meta['status'] == 'ok':
                u = np.load(os.path.join(rd, 'u_end.npy'))
                check('5 %s N%d float64 end state, D = dt rho' % (c['case'], N), u.dtype == np.float64 and u.shape == (64,) and
                      abs(meta['D'] - meta['dt'] * rho['rho']) <= 1e-15 * meta['D'])
        rr = [r for r in d['rows'] if r['leg'] == 'ref'][0]
        check('5 %s ref vs itself error 0' % c['case'], rr['err_abs_l2'] == 0.0, rr['err_abs_l2'])
        if c['second_leg']:
            check('5 %s 8x leg + ref check' % c['case'], 'ref8' in legs and s.get('ref_vs_ref8_rel_l2') is not None,
                  s.get('ref_vs_ref8_rel_l2'))
        ers = [r['err_rel_l2'] for r in d['rows'] if r['leg'] in ('start', 'up', 'down') and r.get('err_rel_l2') is not None]
        check('5 %s errors present' % c['case'], len(ers) > 0, ers[:4])
    pool.pool.close()
    pool.pool.join()
    n = J.merge(o, tiny_cfgs())
    check('5 probe_rows.csv rows', n == sum(len(d['rows']) for d in res.values()), n)
    return res


def t6(out, sp, first):
    ST, SS = J.load_sp(sp)
    src, dst = os.path.join(out, 't5'), os.path.join(out, 't6')
    shutil.copytree(os.path.join(src, 'runs'), os.path.join(dst, 'runs'))
    shutil.copytree(os.path.join(src, 'rho'), os.path.join(dst, 'rho'))
    mt = {}
    for root, _d, files in os.walk(os.path.join(dst, 'runs')):
        if 'DONE' in files:
            mt[root] = os.path.getmtime(os.path.join(root, 'meta.json'))
    pool = J.Pool(3)
    drop = ('wall_s', 'peak_rss_mb')
    for c in tiny_cfgs():
        rho = J.task_rho(dict(out=dst, cfg=c))
        d = J.drive_case(c, dst, pool, ST, SS, rho)
        a = [{k: v for k, v in r.items() if k not in drop} for r in first[c['case']]['rows']]
        b = [{k: v for k, v in r.items() if k not in drop} for r in d['rows']]
        check('6 %s resumed rows equal' % c['case'], json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str))
    pool.pool.close()
    pool.pool.join()
    same = all(os.path.getmtime(os.path.join(k, 'meta.json')) == v for k, v in mt.items())
    new = [r for r, _d, f in os.walk(os.path.join(dst, 'runs')) if 'DONE' in f and r not in mt]
    check('6 nothing rerun', same and not new, new)


def t7(out, sp, census):
    o = os.path.join(out, 't7')
    cmd = [sys.executable, '-B', '-s', os.path.join(HERE, 'sp1d_job.py'), 'run', '--part', 'A', '--out', o, '--sp-dir', sp,
           '--workers', '2'] + (['--census', census] if census else [])
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    time.sleep(1.5)
    p.send_signal(signal.SIGTERM)
    rc = p.wait(60)
    check('7 TERM -> exit 75', rc == 75, rc)
    bad = []
    for root, _d, files in os.walk(o):
        if 'DONE' in files and not all(f in files for f in ('steps.csv', 'solves.csv', 'row.json', 'meta.json')):
            bad.append(root)
    check('7 no DONE without records', not bad, bad)
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    idr = json.load(open(os.path.join(o, 'identity.json')))
    check('7 rerun exit 0, identity ok', r2.returncode == 0 and idr['ok'], (r2.returncode, r2.stdout[-500:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--sp-dir', required=True)
    ap.add_argument('--census', default=None)
    ap.add_argument('--only', nargs='*', type=int, default=None)
    a = ap.parse_args()
    if os.path.exists(a.out) and os.listdir(a.out):
        print('REFUSED: --out must be new or empty'); return 2
    os.makedirs(a.out, exist_ok=True)
    want = lambda i: a.only is None or i in a.only      # noqa: E731
    t0 = time.time()
    if want(1):
        t1()
    if want(2):
        t2(a.out)
    if want(3):
        t3(a.out, a.sp_dir, a.census)
    if want(4):
        t4(a.out)
    first = None
    if want(5) or want(6):
        first = t5(a.out, a.sp_dir)
    if want(6):
        t6(a.out, a.sp_dir, first)
    if want(7):
        t7(a.out, a.sp_dir, a.census)
    nf = sum(1 for _n, ok in OK if not ok)
    print('test_sp1d: %d checks, %d failed, %.0f s' % (len(OK), nf, time.time() - t0))
    return 1 if nf else 0


if __name__ == '__main__':
    sys.exit(main())
