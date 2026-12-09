"""sp1d_job.py -- the 1-D HERM step probe (TRAINING_DATA_SPEC 8 Dec 2026, 2b / 3c / 3d; replaces PROBE_SPEC where they
differ), CPU numpy.

    python -B -s sp1d_job.py run  --out RUN --sp-dir SP [--part A|B|AB] [--workers K] [--cases KEY ...] [--grids M ...]
                                  [--census DIR]
      part A = the census identity only (the present 1-D ladders are LOCKED; no search): the rungs sp1d_cases.IDENTITY_RUNGS
               rerun and compared bit for bit with DIR/<case>/N%04d (steps.csv, solves.csv; row.json counters / ledger / flags)
               when --census is given -> RUN/identity.json
      part B = the three 1-D additions (sp_search.drive_new_case + ladder_3c).  `--part A` is the switch that skips them.
    python -B -s sp1d_job.py one  --out DIR --case CASE_ID --N N [--sp-dir SP]      (one run, the identity test's entry)
    python -B -s sp1d_job.py plan [--part AB]                                          (the case table; writes nothing)
    python -B -s sp1d_job.py merge --out RUN --sp-dir SP [--part ...]                  (probe_rows.csv from the finished drives)

SP = the folder holding the lead's sp_stats.py and sp_search.py (experiments/S5_3d/herm_step_probe_20261208), imported by path.

THE SCHEME: b1_rec.run (ml/big1_rec1d, imported) = hl_driver.build_scheme(eq, 'on', piece_tol=False, budget=19, net=False): the
1-D lock the training records used, exit rule ON (B = 19), no network, ramp start (benchmark/protocols.START), constant
dt = T / N.  Records by the census's own writer b1_rec.write_census_run: RUN/runs/<case>/N%05d/{steps.csv, solves.csv, row.json}
(the schema sp_stats.stats_c1d reads), + u_end.npy (float64, the state at t = T) + meta.json + DONE.

PER (case, grid) of part B: the D eigenvalue task (rho(L) at u0, dense eigvals of the scheme's own L = eq.L(u0)), the start
ladder (the matched present case's) in parallel, then sp_search.drive_new_case (up x1.1 until every step falls back, down x1.1
until mean <= 6; sequential legs), ladder_3c, then the reference at dt_min / 4 = 4 x N_max (+ the 8 x N_max leg for
RD_two_front_n1 M 1024), errors, RUN/drives/<case>.json and RUN/search/<case>.json.  All (case, grid) drives run concurrently
(one thread each); every RUN goes to ONE process pool (one fresh process per run: maxtasksperchild = 1), K workers.
RESUMABLE: a finished run has RUN/runs/<case>/N%05d/DONE and is never rerun (its records are reread); a drive replays its
decisions from them.  SIGTERM / SIGUSR1: the pool is terminated, exit 75 (requeue); unfinished runs leave only *.tmp_* folders.
Exit: 0 every drive done; 1 a drive failed (RUN/FAILED.txt); 2 refused; 75 stopped by a signal."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import signal
import socket
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import sp1d_cases as SC  # noqa: E402

D_METHOD = ('numpy.linalg.eigvals of the dense form of eq.L(u0): the banded L the scheme forms (Integrator._L calls '
            'problem.L; Lvar exact = the complex-step banded Jacobian of the conduction term at u0); rho = max |eigenvalue|')
ERR_NORM = ('rel L2 = |u - u_ref|_2 / |u_ref|_2 over the whole field at t = T; err_over_tau = |u - u_ref|_2 / (floor (1 + |u|_2)), '
            'the scheme\'s stop norm (unscaled Euclidean 2-norm of the update) and tau = floor nu, nu = 1 + |u|_2 at the run\'s own '
            'end state, floor = s.hl_tags tau = 3e-10')


def echo(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_sp(sp_dir):
    """the lead's sp_stats / sp_search, imported by path (never copied)"""
    mods = {}
    for name in ('sp_stats', 'sp_search'):
        p = os.path.join(sp_dir, name + '.py')
        if not os.path.isfile(p):
            raise SystemExit('sp1d_job: no %s' % p)
        spec = importlib.util.spec_from_file_location(name, p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        mods[name] = m
    return mods['sp_stats'], mods['sp_search']


def _jf(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def run_dir(out, case, N):
    return os.path.join(out, 'runs', case, 'N%05d' % int(N))


# ------------------------------------------------------------------------------------------------ worker tasks (fresh process)
def task_run(t):
    """one HERM run (census path), written atomically: records into DIR.tmp_<pid>, renamed to DIR, then DONE.  Never raises."""
    d = run_dir(t['out'], t['cfg']['case'], t['N'])
    if os.path.isfile(os.path.join(d, 'DONE')):
        return dict(dir=d, skipped=True, ok=True)
    tmp = '%s.tmp_%d' % (d, os.getpid())
    res = dict(dir=d, skipped=False, ok=False)
    try:
        SC.install_make_eq()
        import b1_rec as R
        cfg = t['cfg']
        r = R.run(dict(case=cfg['case'], family=cfg['family'], kw=cfg['kw']), int(t['N']))
        os.makedirs(os.path.dirname(d), exist_ok=True)
        row = R.write_census_run(tmp, dict(case=cfg['case'], family=cfg['family'], kw=cfg['kw']), int(t['N']), r)
        eq, s = r['eq'], r['s']
        T = float(r['T'])
        dt = T / int(t['N'])
        c, cdef = SC.cfl(eq, dt)
        u_sha = ''
        if r['u'] is not None:
            u = np.asarray(r['u'], dtype=np.float64)
            np.save(os.path.join(tmp, 'u_end.npy'), u)
            u_sha = sha_file(os.path.join(tmp, 'u_end.npy'))
            unorm = float(np.linalg.norm(u))
        else:
            unorm = None
        try:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except Exception:                            # noqa: BLE001
            rss = None
        meta = dict(case=cfg['case'], key=cfg['key'], part=cfg['part'], dim=1, family=cfg['family'], words=cfg['words'],
                    law=cfg['law'], coefficient=dict(kappa0=cfg['kappa0'], n_exp=cfg['n_exp']), setting=cfg['kw'],
                    grid=dict(M=cfg['M'], dx=float(eq.dx)), N=int(t['N']), dt=dt, span=T, t0=0.0, leg=t['leg'],
                    CFL=c, CFL_def=cdef, rho_L=t.get('rho'), D=(dt * t['rho'] if t.get('rho') is not None else None),
                    D_method=D_METHOD, exit_rule='ON', budget=19, flags=r['flags'], scheme=('b1_rec.run = hl_driver.build_scheme'
                    "(eq, 'on', piece_tol=False, budget=19, net=False), ramp start, constant dt"), network='none',
                    floor=float(s.hl_tags['tau']), u_end_norm2=unorm, u_end_sha256=u_sha, u_end_file=('u_end.npy' if u_sha else ''),
                    tree_commit=os.environ.get('SP1D_PKG_COMMIT', ''), pkg_manifest_sha256=os.environ.get('SP1D_MANIFEST_SHA', ''),
                    peak_rss_mb=rss, wall_s=r['wall'], status=row['status'], fail=row['fail'], host=socket.gethostname(),
                    job=os.environ.get('SLURM_JOB_ID', ''), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        with open(os.path.join(tmp, 'meta.json'), 'w') as fh:
            json.dump(meta, fh, indent=1, default=str)
        if os.path.isdir(d):                         # a finished-but-unmarked folder cannot exist (rename is the last write
            raise RuntimeError('%s exists without DONE' % d)   # before DONE); refuse rather than overwrite
        os.rename(tmp, d)
        with open(os.path.join(d, 'DONE'), 'w') as fh:
            fh.write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
        res['ok'] = True
    except Exception as e:                           # noqa: BLE001
        res['fail'] = '%s: %s' % (type(e).__name__, str(e)[:300])
        res['tb'] = traceback.format_exc()[-3000:]
    return res


def task_rho(t):
    """rho(L(u0)) of one (case, grid): exact eigenvalues of the scheme's own L; cached in RUN/rho/<case>.json"""
    p = os.path.join(t['out'], 'rho', t['cfg']['case'] + '.json')
    if os.path.isfile(p):
        return json.load(open(p))
    SC.install_make_eq()
    eq = SC.make_eq(t['cfg'])
    u0 = np.asarray(eq.u0(), float)
    t0 = time.time()
    L = eq.L(u0)
    A = L.toarray() if hasattr(L, 'toarray') else np.asarray(L)
    ev = np.linalg.eigvals(A)
    i = int(np.argmax(np.abs(ev)))
    gersh = float(np.max(np.sum(np.abs(A), axis=1)))
    out = dict(case=t['cfg']['case'], rho=float(np.abs(ev[i])), lam_maxabs_re=float(ev[i].real), lam_maxabs_im=float(ev[i].imag),
               max_re=float(np.max(ev.real)), gershgorin_bound=gersh, n=int(A.shape[0]), method=D_METHOD, wall_s=time.time() - t0,
               L_type=type(L).__name__)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = '%s.tmp_%d' % (p, os.getpid())
    with open(tmp, 'w') as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, p)
    return out


# ------------------------------------------------------------------------------------------------ the main process
class Pool:
    def __init__(self, workers):
        import multiprocessing as mp
        ctx = mp.get_context('fork' if os.name != 'nt' else 'spawn')
        self.pool = ctx.Pool(max(1, int(workers)), maxtasksperchild=1)

    def call(self, fn, arg):
        return self.pool.apply_async(fn, (arg,)).get()

    def submit(self, fn, arg):
        return self.pool.apply_async(fn, (arg,))


def stats_row(ST, d):
    st = ST.stats_c1d(d)
    meta = json.load(open(os.path.join(d, 'meta.json')))
    st['status'] = meta['status']
    return st, meta


def drive_case(cfg, out, pool, ST, SS, rho):
    """the search of one (case, grid) + its references + errors -> RUN/drives/<case>.json (rows), RUN/search/<case>.json"""
    case = cfg['case']
    fin = os.path.join(out, 'drives', case + '.json')
    if os.path.isfile(fin):
        return json.load(open(fin))
    order = []                                   # run order (leg, N)
    cache = {}
    logs = []

    def task(N, leg):
        return dict(out=out, cfg=cfg, N=int(N), leg=leg, rho=rho['rho'])

    def collect(N, leg, res):
        if not res.get('ok'):
            row = dict(status='error', fail=res.get('fail', ''), share_fallback=None, fullpass_mean=None)
            meta = None
            logs.append('run error %s N=%d: %s' % (case, N, res.get('tb', res.get('fail'))))
        else:
            row, meta = stats_row(ST, res['dir'])
        order.append((leg, int(N)))
        cache[int(N)] = (row, meta)
        return row

    # start ladder in parallel
    asy = {N: pool.submit(task_run, task(N, 'start')) for N in cfg['start_N']}
    start_rows = {N: collect(N, 'start', a.get()) for N, a in sorted(asy.items())}

    def run(N, leg):
        if leg == 'start' and int(N) in start_rows:
            return dict(start_rows[int(N)])
        return dict(collect(N, leg, pool.call(task_run, task(N, leg))))

    span = float(SC.make_eq(cfg).T)
    res = SS.drive_new_case(run, list(cfg['start_N']), span, log=lambda s: logs.append(s))
    lad = SS.ladder_3c(res, span)
    Nmax = max(res)
    Nref = SC.REF_FACTOR * Nmax
    rr = pool.call(task_run, task(Nref, 'ref'))
    ref_row = collect(Nref, 'ref', rr)
    refs = {'ref': (Nref, rr)}
    if cfg['second_leg']:
        N8 = SC.SECOND_FACTOR * Nmax
        r8 = pool.call(task_run, task(N8, 'ref8'))
        collect(N8, 'ref8', r8)
        refs['ref8'] = (N8, r8)

    def u_of(N):
        p = os.path.join(run_dir(out, case, N), 'u_end.npy')
        return np.load(p) if os.path.isfile(p) else None

    uref = u_of(Nref)
    u8 = u_of(refs['ref8'][0]) if 'ref8' in refs else None
    floor = None
    rows = []
    prev_dt = None
    T = None
    legs_by_N = {}
    for leg, N in order:
        legs_by_N.setdefault(N, leg)
    seen = []
    for leg, N in order:
        if N in seen:
            continue
        seen.append(N)
        row, meta = cache[N]
        r = dict(case=case, key=cfg['key'], part=cfg['part'], dim=1, family=cfg['family'], words=cfg['words'], law=cfg['law'],
                 kappa0=cfg['kappa0'], n_exp=cfg['n_exp'], M=cfg['M'], N=N, leg=leg)
        if meta is not None:
            T = meta['span']
            floor = meta['floor']
            r.update(dt=meta['dt'], span=meta['span'], t0=meta['t0'], CFL=meta['CFL'], CFL_def=meta['CFL_def'],
                     rho_L=meta['rho_L'], D=meta['D'], D_method='dense eigvals of eq.L(u0)', exit_rule='ON', budget=19,
                     status=meta['status'], fail=meta['fail'], peak_rss_mb=meta['peak_rss_mb'], wall_s=meta['wall_s'],
                     u_end_sha256=meta['u_end_sha256'], tree_commit=meta['tree_commit'])
        else:
            r.update(status='error', fail=row.get('fail', ''), exit_rule='ON', budget=19)
        dt = r.get('dt')
        r['dt_ratio_prev'] = (dt / prev_dt) if (dt and prev_dt) else None
        if dt:
            prev_dt = dt
        for k, v in row.items():
            if k not in r and not k.startswith('_'):
                r['st_' + k if k in ('status',) else k] = v
        u = u_of(N)
        r['ref_N'] = Nref
        if u is not None and uref is not None:
            e = float(np.linalg.norm(u - uref))
            r['err_abs_l2'] = e
            r['err_rel_l2'] = e / float(np.linalg.norm(uref))
            r['tau_end'] = r_floor = (floor or 3e-10) * (1.0 + float(np.linalg.norm(u)))
            r['err_over_tau'] = e / r_floor
        else:
            r.update(err_abs_l2=None, err_rel_l2=None, tau_end=None, err_over_tau=None)
        if u8 is not None and u is not None:
            r['ref8_N'] = refs['ref8'][0]
            r['err_rel_l2_vs_ref8'] = float(np.linalg.norm(u - u8) / np.linalg.norm(u8))
        r['err_norm'] = ERR_NORM
        rows.append(r)
    flags = []
    if lad.get('flag'):
        flags.append(lad['flag'])
    if [N for N, x in res.items() if x.get('_leg') == 'up'] and len([N for N, x in res.items() if x.get('_leg') == 'up']) >= SS.UP3C_MAX:
        flags.append('up leg stopped at its cap (%d runs)' % SS.UP3C_MAX)
    if len([N for N, x in res.items() if x.get('_leg') == 'down']) >= SS.DOWN3C_MAX:
        flags.append('down leg stopped at its cap (%d runs)' % SS.DOWN3C_MAX)
    nostat = [N for N, x in res.items() if x.get('n_steps') == 0]
    if nostat:
        flags.append('runs with no counted step after the 10-step skip (statistics empty; sp_search reads them as not falling '
                     'back): N = %s' % sorted(nostat))
    bad = [N for N, x in res.items() if x.get('status') not in ('ok', None)]
    if bad:
        flags.append('HERM failed / error at N = %s' % sorted(bad))
    if ref_row.get('status') != 'ok':
        flags.append('reference failed')
    srch = dict(case=case, key=cfg['key'], part=cfg['part'], M=cfg['M'], span=T, start_N=list(cfg['start_N']),
                runs=[dict(N=N, leg=leg, dt=(T / N if T else None), share_fallback=cache[N][0].get('share_fallback'),
                           fullpass_mean=cache[N][0].get('fullpass_mean'), status=cache[N][0].get('status'))
                      for leg, N in order],
                ladder_3c=lad, ladder_dt=[T / N for N in lad.get('N', [])] if T else [], flags=flags, ref_N=Nref,
                ref8_N=(refs['ref8'][0] if 'ref8' in refs else None), rho=rho, log=logs)
    if u8 is not None and uref is not None:
        srch['ref_vs_ref8_rel_l2'] = float(np.linalg.norm(uref - u8) / np.linalg.norm(u8))
        srch['ref_vs_ref8_over_tau'] = float(np.linalg.norm(uref - u8) / ((floor or 3e-10) * (1.0 + float(np.linalg.norm(uref)))))
    os.makedirs(os.path.join(out, 'search'), exist_ok=True)
    os.makedirs(os.path.join(out, 'drives'), exist_ok=True)
    with open(os.path.join(out, 'search', case + '.json'), 'w') as fh:
        json.dump(srch, fh, indent=1, default=_jf)
    for r in rows:
        r['in_ladder_3c'] = r['N'] in lad.get('N', [])
    outd = dict(case=case, rows=rows, search=srch, ok=ref_row.get('status') == 'ok')
    if not any('run error' in s for s in logs):      # an infrastructure error is retried on resume (no drive marker)
        tmp = fin + '.tmp_%d' % os.getpid()
        with open(tmp, 'w') as fh:
            json.dump(outd, fh, indent=1, default=_jf)
        os.replace(tmp, fin)
    else:
        outd['ok'] = False
    return outd


def merge(out, cfgs):
    rows = []
    for c in cfgs:
        p = os.path.join(out, 'drives', c['case'] + '.json')
        if os.path.isfile(p):
            rows += json.load(open(p))['rows']
    if not rows:
        return 0
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    tmp = os.path.join(out, 'probe_rows.csv.tmp')
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: ('' if r.get(k) is None else (repr(r[k]) if isinstance(r.get(k), float) else r.get(k))) for k in cols})
    os.replace(tmp, os.path.join(out, 'probe_rows.csv'))
    return len(rows)


_POOL = None


def _on_signal(sig, frame):
    echo('signal %d: pool terminated, exit 75 (requeue; finished runs keep DONE)' % sig)
    try:
        if _POOL is not None:
            _POOL.pool.terminate()
    finally:
        os._exit(75)


IDENT_EXCL = ('wall_s',)


def identity_check(out, census, pool):
    """part A: the census rungs rerun through task_run (the job's own path) and compared with the census files"""
    allc = {c['case']: c for c in SC.configs('A')}
    res = []
    asy = [(case, N, pool.submit(task_run, dict(out=os.path.join(out, 'identity'), cfg=allc[case], N=N, leg='identity', rho=None)))
           for case, N in SC.IDENTITY_RUNGS]
    for case, N, a in asy:
        r = a.get()
        x = dict(case=case, N=N, run_ok=r.get('ok'), fail=r.get('fail', ''))
        if r.get('ok') and census:
            x.update(compare_census(r['dir'], os.path.join(census, case, 'N%04d' % N)))
        res.append(x)
    ok = all(x['run_ok'] for x in res) and (not census or all(x.get('identical') for x in res))
    out_d = dict(ok=ok, census=census or '', rungs=res, compared=bool(census))
    with open(os.path.join(out, 'identity.json'), 'w') as fh:
        json.dump(out_d, fh, indent=1)
    return out_d


def compare_census(mine, ref):
    """steps.csv / solves.csv byte-equal; row.json equal except wall_s"""
    d = dict(census_dir=ref)
    for f in ('steps.csv', 'solves.csv'):
        a, b = os.path.join(mine, f), os.path.join(ref, f)
        d[f + '_equal'] = os.path.isfile(b) and open(a, 'rb').read() == open(b, 'rb').read()
        d[f + '_sha256_census'] = sha_file(b) if os.path.isfile(b) else ''
        d[f + '_sha256_rerun'] = sha_file(a)
    ra, rb = json.load(open(os.path.join(mine, 'row.json'))), json.load(open(os.path.join(ref, 'row.json')))
    diff = sorted(k for k in set(ra) | set(rb) if k not in IDENT_EXCL and ra.get(k) != rb.get(k))
    d['row_json_diff_keys'] = diff
    d['bitwise'] = d['steps.csv_equal'] and d['solves.csv_equal'] and not diff
    # Gate rule (approved 8 Dec, main session, after job 32305067): steps.csv and the row.json counters bit for bit;
    # solves.csv: every non-float field equal and every float within SOLVES_RTOL relative (round-off of another
    # node / BLAS near the stop floor, where D ~ 1e-10); the max relative difference is recorded.
    sc = solves_close(os.path.join(mine, 'solves.csv'), os.path.join(ref, 'solves.csv'))
    d.update(sc)
    d['identical'] = d['steps.csv_equal'] and not diff and (d['solves.csv_equal'] or sc['solves_close'])
    return d


SOLVES_RTOL = 1e-2


def solves_close(a, b):
    import csv as _csv
    if not os.path.isfile(b):
        return dict(solves_close=False, solves_max_rel=None, solves_mismatch='census file missing')
    A, B = list(_csv.DictReader(open(a))), list(_csv.DictReader(open(b)))
    if len(A) != len(B) or (A and list(A[0]) != list(B[0])):
        return dict(solves_close=False, solves_max_rel=None, solves_mismatch='rows or columns differ')
    mx, bad = 0.0, None

    def vals(s):
        try:
            v = json.loads(s)
        except Exception:
            return None
        return v if isinstance(v, list) else [v]
    for i, (x, y) in enumerate(zip(A, B)):
        for k in x:
            if x[k] == y[k]:
                continue
            u, v = vals(x[k]), vals(y[k])
            if u is None or v is None or len(u) != len(v):
                bad = bad or (i, k, 'non-numeric or length')
                continue
            for p, q in zip(u, v):
                if p is None or q is None or isinstance(p, (str, bool)) or isinstance(q, (str, bool)):
                    if p != q:
                        bad = bad or (i, k, 'non-numeric')
                    continue
                r = abs(float(p) - float(q)) / max(abs(float(p)), abs(float(q)), 1e-300)
                mx = max(mx, r)
    return dict(solves_close=(bad is None and mx <= SOLVES_RTOL), solves_max_rel=mx,
                solves_mismatch=str(bad) if bad else '', solves_rtol=SOLVES_RTOL)


def cmd_run(a):
    global _POOL
    ST, SS = load_sp(a.sp_dir)
    cfgs = SC.configs('B', a.cases, tuple(a.grids) if a.grids else SC.GRIDS) if 'B' in a.part else []
    os.makedirs(a.out, exist_ok=True)
    ident = dict(part=a.part, cases=a.cases or 'all', grids=a.grids or list(SC.GRIDS),
                 pkg_commit=os.environ.get('SP1D_PKG_COMMIT', ''), pkg_manifest_sha256=os.environ.get('SP1D_MANIFEST_SHA', ''),
                 sp_stats_sha256=sha_file(os.path.join(a.sp_dir, 'sp_stats.py')),
                 sp_search_sha256=sha_file(os.path.join(a.sp_dir, 'sp_search.py')))
    idp = os.path.join(a.out, 'run_identity_%s.json' % a.part)
    if os.path.isfile(idp):
        old = json.load(open(idp))
        if old != ident:
            echo('REFUSED: %s holds another identity: %s vs %s' % (idp, old, ident)); return 2
    else:
        json.dump(ident, open(idp, 'w'), indent=1)
    _POOL = Pool(a.workers)
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGUSR1, _on_signal) if hasattr(signal, 'SIGUSR1') else None
    echo('sp1d_job run on %s: %d (case, grid), workers %d, out %s' % (socket.gethostname(), len(cfgs), a.workers, a.out))
    rc_id = 0
    if 'A' in a.part:
        idr = identity_check(a.out, a.census, _POOL)
        echo('identity (part A): ok %s compared %s: %s' % (idr['ok'], idr['compared'],
             [(x['case'], x['N'], x.get('identical')) for x in idr['rungs']]))
        rc_id = 0 if idr['ok'] else 1
    if not cfgs:
        _POOL.pool.close(); _POOL.pool.join()
        echo('part B skipped (switch: --part A)' if 'B' not in a.part else 'no part-B case selected')
        return rc_id
    rhos = {c['case']: _POOL.submit(task_rho, dict(out=a.out, cfg=c)) for c in cfgs}
    rhos = {k: v.get() for k, v in rhos.items()}
    results, errs = {}, {}

    def th(c):
        try:
            results[c['case']] = drive_case(c, a.out, _POOL, ST, SS, rhos[c['case']])
            r = results[c['case']]
            echo('drive %s %s: ladder_3c N %s fill-in %s flags %s' % ('OK  ' if r['ok'] else 'FAIL', c['case'],
                                                                     r['search']['ladder_3c'].get('N'),
                                                                     r['search']['ladder_3c'].get('fill_in_N'), r['search']['flags']))
        except Exception as e:                       # noqa: BLE001
            errs[c['case']] = '%s: %s\n%s' % (type(e).__name__, e, traceback.format_exc()[-2000:])
            echo('drive ERROR %s: %s' % (c['case'], errs[c['case']]))
    # longest drives first (references at 4 x N_max on the finest grid dominate)
    order = sorted(cfgs, key=lambda c: -c['M'] * max(c['start_N']) * (5.0 if c['family'].startswith('F4') else 1.0))
    threads = [threading.Thread(target=th, args=(c,), daemon=True) for c in order]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    _POOL.pool.close()
    _POOL.pool.join()
    n = merge(a.out, cfgs)
    fails = sorted(set(errs) | {k for k, r in results.items() if not r['ok']})
    if fails:
        with open(os.path.join(a.out, 'FAILED.txt'), 'a') as fh:
            for k in fails:
                fh.write('%s %s %s\n' % (time.strftime('%F %T'), k, errs.get(k, 'see search/%s.json flags' % k)))
    echo('sp1d_job done: %d rows -> %s; %d drive(s) failed' % (n, os.path.join(a.out, 'probe_rows.csv'), len(fails)))
    return 1 if (fails or rc_id) else 0


def cmd_one(a):
    cfg = next((c for c in SC.configs('AB') if c['case'] == a.case), None)
    if cfg is None:
        echo('no case %s' % a.case); return 2
    rho = None
    if a.rho:
        rho = task_rho(dict(out=a.out, cfg=cfg))['rho']
    r = task_run(dict(out=a.out, cfg=cfg, N=a.N, leg='one', rho=rho))
    echo(json.dumps({k: v for k, v in r.items() if k != 'tb'}))
    if r.get('tb'):
        echo(r['tb'])
    return 0 if r['ok'] else 1


def cmd_plan(a):
    for c in SC.configs(a.part):
        eq = SC.make_eq(c)
        print('%-32s part %s family %-5s T %.3g start N %s kw %s' % (c['case'], c['part'], c['family'], eq.T, list(c['start_N']),
                                                                      json.dumps(c['kw'], sort_keys=True)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('run', 'one', 'plan', 'merge'))
    ap.add_argument('--out')
    ap.add_argument('--sp-dir')
    ap.add_argument('--part', default='AB', choices=('A', 'B', 'AB'))
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--cases', nargs='*', default=None, help='case keys (e.g. F4_two_front); default all of the part')
    ap.add_argument('--grids', nargs='*', type=int, default=None)
    ap.add_argument('--case', help='one: the case id (e.g. F4_two_front__M512)')
    ap.add_argument('--N', type=int)
    ap.add_argument('--rho', action='store_true', help='one: also the D eigenvalue task')
    ap.add_argument('--census', default=None, help='run part A: the census_runs folder to compare the identity rungs with')
    a = ap.parse_args(argv)
    if a.stage == 'plan':
        return cmd_plan(a)
    if not a.out:
        ap.error('--out')
    if a.stage == 'one':
        return cmd_one(a)
    if not a.sp_dir:
        ap.error('--sp-dir')
    if a.stage == 'merge':
        n = merge(a.out, SC.configs('B', a.cases, tuple(a.grids) if a.grids else SC.GRIDS))
        echo('merge: %d rows' % n); return 0
    return cmd_run(a)


if __name__ == '__main__':
    sys.exit(main())
