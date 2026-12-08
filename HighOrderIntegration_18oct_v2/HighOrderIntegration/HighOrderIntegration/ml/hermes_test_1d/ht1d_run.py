"""ht1d_run.py -- the ONE entry of the 1-D part of the HERMES-vs-HERM test on unseen equations (Sanaa, 7 Dec 2026; PLAN.md FINAL
PLAN, JOB 1, 1-D rows).  Writes ONLY under --run RUN.  Resumable: a run with a DONE marker is skipped; references / price tables /
fire timings present are reused.

    python ht1d_run.py plan    --run RUN [--smoke]
    python ht1d_run.py refs    --run RUN --workers N [--ref-src DIR] [--smoke]     Radau IIA rtol 1e-12 (benchmark/refcache.build)
    python ht1d_run.py prices  --run RUN [--price-src DIR[,DIR]] [--smoke]         (family, M) tables, AFTER the runs (charged keys only)
    python ht1d_run.py degen   --run RUN [--smoke]                                  t = 5 degeneracy from the references -> degeneracy.csv
    python ht1d_run.py ftime   --run RUN [--smoke]                                  fire vs f timing per (family, M) (5 warm-ups, median of 30)
    python ht1d_run.py run     --run RUN --workers N [--smoke] [--arms ...] [--families ...] [--capture K]
    python ht1d_run.py report  --run RUN [--smoke]
    python ht1d_run.py all     --run RUN --workers N [--smoke] [--ref-src DIR] [--price-src DIR]   (plan refs ftime run prices report)
--smoke: one rung per family (M 256, the native rung N 4 -> T = 5: N 40 / 80; F7 has a fallback and piece fires), 3 arms: 15 runs.

ARMS (ht1d_scheme): HERM = ptol1e-7_B19, exit rule ON; N2C / N2W = the same locked scheme in its HERMES mode, ALT gate 0.4, fire =
ht_n2.fire_np (stage-1c checkpoints LPC_s0 / LPW_s2, sha256 pinned), DECLARED stop / rate difference and P_0 flag in every meta.
EACH RUN (fresh process from the pool, single-threaded): constant dt = T / N, ramp start (benchmark/protocols.START), back-end
protocols.BACKEND; the 1-D campaign recorder (hl_records.HLRecorder: steps / passes / pieces / start / steps_ledger / run_row.json /
checks.json), ht_passes.csv (q per pass, q_gate, fired, |c|), fields at t = 0, 1, 2, 3, 4, 5 (T = 5; nearest step, actual time
recorded) as .npy, ht_meta.json (arm, exit rule ON, series, checkpoint sha, gate rule, declared difference, P0 flag, fire / gate
counters, wall, errors at T and at every save vs the Radau reference, the exact ledger for pricing), DONE.
COST (report): hermes_core.price_record (the 1-D campaign's pricing path, convention hermes_1d_v1: counts x prices after the start,
no features, no bookkeeping, estimates counted) on the run's (family, M) table, the fire priced nn[n2] = (t_fire / t_f) x table f,
t_fire and t_f measured alone in this job (ftime)."""
import argparse
import csv
import json
import math
import os
import socket
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ht1d_cases as HCASE  # noqa: E402

SMOKE_NATIVE = 4     # smoke: the native rung N 4 of each family (T = 5: N = 40 or 80); F7 M 256: a rung WITH a fallback and piece fires
FTIME_WARM, FTIME_REPS = 5, 30


def echo(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def jsafe(x):
    import numpy as np
    if isinstance(x, dict):
        return {str(k): jsafe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsafe(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsafe(x.tolist())
    return x


def wjson(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = '%s.tmp%d' % (p, os.getpid())
    with open(tmp, 'w') as fh:
        json.dump(jsafe(d), fh, indent=1, sort_keys=True, allow_nan=False)
    os.replace(tmp, p)


def wcsv(p, cols, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = '%s.tmp%d' % (p, os.getpid())
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k, '')) for k in cols})
    os.replace(tmp, p)


def _fmt(v):
    if isinstance(v, float):
        return repr(v) if math.isfinite(v) else ('nan' if v != v else ('inf' if v > 0 else '-inf'))
    return v


def rcsv(p):
    with open(p, newline='') as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------------------------------------ plan
def cases(smoke=False):
    cs = HCASE.all_cases()
    if not smoke:
        return cs
    out, seen = [], set()
    for c in cs:
        if c['family'] in seen:
            continue
        if c['M'] == 256 or (c['family'] == 'F8' and c['M'] == 1024):
            seen.add(c['family'])
            out.append(dict(c, ladder=(HCASE.n_at(c, SMOKE_NATIVE),)))
    return out


def run_dir(run, arm, case_id, N):
    return os.path.join(run, 'runs', arm, case_id, 'Nt%05d' % int(N))


def plan_rows(run, smoke=False, arms=None):
    from ht1d_scheme import ARMS
    rows = []
    for c in cases(smoke):
        for N in c['ladder']:
            for arm in (arms or ARMS):
                rows.append(dict(arm=arm, case_id=c['case_id'], family=c['family'], M=c['M'], T=c['T'], N=int(N), dt=c['T'] / int(N),
                                 layout=c['layout'], rung_source=('stored' if int(N) in c['stored_rungs'] else 'fill_in'),
                                 campaign_cell=c['campaign_cell'], case_words=HCASE.case_words(c),
                                 out=os.path.relpath(run_dir(run, arm, c['case_id'], N), run).replace(os.sep, '/')))
    return rows


PLAN_COLS = ('arm', 'case_id', 'family', 'M', 'T', 'N', 'dt', 'layout', 'rung_source', 'campaign_cell', 'case_words', 'out')


def do_plan(a):
    rows = plan_rows(a.run, a.smoke, a.arms)
    wcsv(os.path.join(a.run, 'plan.csv'), PLAN_COLS, rows)
    wjson(os.path.join(a.run, 'cases.json'), cases(a.smoke))
    from ht1d_scheme import ARMS
    echo('plan: %d runs (%d per arm), %d cases -> %s' % (len(rows), len(rows) // len(ARMS), len(cases(a.smoke)),
                                                        os.path.join(a.run, 'plan.csv')))
    return 0


# ------------------------------------------------------------------------------------------------ environment of a phase
def set_env(run):
    os.environ['HOI_REF_DIR'] = os.path.join(run, 'references')
    os.environ.pop('HOI_REF_INLINE', None)


# ------------------------------------------------------------------------------------------------ references
def ref_task(t):
    """build (or copy) one reference in this fresh process -> dict"""
    import shutil
    t0 = time.time()
    try:
        set_env(t['run'])
        from HighOrderIntegration.benchmark import refcache as RC
        _D, HC, _R = HCASE.hl_modules()
        eq = HC.make_eq(t['case'])
        p = RC.cache_path(eq)
        how = 'present'
        if not os.path.isfile(p) and t.get('ref_src'):
            sp = os.path.join(t['ref_src'], os.path.basename(p))
            if os.path.isfile(sp):
                s_src = _sha(sp)                 # the source is only read; the copy must be byte-identical
                shutil.copyfile(sp, p + '.tmp%d' % os.getpid())
                s_dst = _sha(p + '.tmp%d' % os.getpid())
                if s_dst != s_src:
                    raise RuntimeError('reference copy differs from its source: %s %s vs %s' % (sp, s_src, s_dst))
                os.replace(p + '.tmp%d' % os.getpid(), p)
                how = 'copied from %s (file sha256 %s, verified)' % (sp, s_src)
        if not os.path.isfile(p):
            _p, how = RC.build(eq)
        m = RC.install(eq)          # the meta check (spec, n, T, rtol, atol, u0 sha256)
        if m is None:
            raise RuntimeError('no reference after build: %s' % p)
        return dict(case_id=t['case']['case_id'], ok=1, how=how, path=p, hash=m.get('hash'), floor=m.get('floor'),
                    wall_s=m.get('wall_s'), wall_floor_s=m.get('wall_floor_s'), nsteps=m.get('nsteps'), solver=m.get('solver_ref'),
                    host=m.get('host'), task_s=time.time() - t0, node=socket.gethostname())
    except Exception as e:
        return dict(case_id=t['case']['case_id'], ok=0, how='FAILED: %s: %s' % (type(e).__name__, str(e)[:300]), task_s=time.time() - t0)


REF_COLS = ('case_id', 'ok', 'how', 'path', 'hash', 'floor', 'wall_s', 'wall_floor_s', 'nsteps', 'solver', 'host', 'task_s', 'node')


def pool_map(fn, tasks, workers):
    import multiprocessing as mp
    if workers <= 1:
        for t in tasks:
            yield fn(t)
        return
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=int(workers), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(fn, tasks):
            yield r


def do_refs(a):
    set_env(a.run)
    os.makedirs(os.environ['HOI_REF_DIR'], exist_ok=True)
    cs = cases(a.smoke)
    tasks = [dict(run=a.run, case=c, ref_src=a.ref_src) for c in sorted(cs, key=lambda c: -(c['M'] * (16 if c['family'] == 'F5' else 1)))]
    out = []
    for r in pool_map(ref_task, tasks, a.workers):
        out.append(r)
        echo('ref %-40s %s  Radau %s s + floor %s s  task %.1f s' % (r['case_id'], r['how'][:90], _s(r.get('wall_s')),
                                                                      _s(r.get('wall_floor_s')), r['task_s']))
    wcsv(os.path.join(a.run, 'refs.csv'), REF_COLS, sorted(out, key=lambda r: r['case_id']))
    bad = [r for r in out if not r['ok']]
    return 2 if bad else 0


def _s(v):
    try:
        return '%.1f' % float(v)
    except (TypeError, ValueError):
        return '-'


# ------------------------------------------------------------------------------------------------ degeneracy at T = 5
DEGEN_TOL = 1e-6
DEGEN_DT = 0.01


def degen_case(c):
    """from the case's Radau reference (dense output, t = 0, 0.01, ..., T): the first time the state is degenerate
    F7 / F9 (fronts): fully burnt, max |u - 1| < 1e-6;  F8 / F10 (conservation laws): relaxed to the mean, max |u - mean| < 1e-6;
    F5 (heated gas, state [T, p0]): non-finite or inadmissible (the equation's admissible()), and the growth of max T and p0 reported.
    Also for every case: the time from which the state no longer changes, max |du/dt| (from f) < 1e-6 max(1, |u|).
    Reported times: the first sample (step 0.01) from which the criterion holds through T (empty: it does not hold at T)."""
    import numpy as np
    from HighOrderIntegration.benchmark import refcache as RC
    _D, HC_, _R = HCASE.hl_modules()
    eq = HC_.make_eq(c)
    if RC.install(eq) is None:
        return dict(case_id=c['case_id'], family=c['family'], criterion='no reference', t_degenerate='')
    sol = eq._cache[RC.KEY(eq)]
    ts = np.round(np.arange(0.0, float(eq.T) + 1e-12, DEGEN_DT), 10)
    fam = c['family']
    fl_deg, fl_stat = [], []
    crit = {'F7': 'burnt: max|u - 1| < 1e-6', 'F9': 'burnt: max|u - 1| < 1e-6', 'F8': 'relaxed: max|u - mean| < 1e-6',
            'F10': 'relaxed: max|u - mean| < 1e-6', 'F5': 'non-finite or inadmissible'}[fam]
    for t in ts:
        u = np.asarray(sol.sol(t), float)
        if fam in ('F7', 'F9'):
            bad = float(np.max(np.abs(u - 1.0))) < DEGEN_TOL
        elif fam in ('F8', 'F10'):
            bad = float(np.max(np.abs(u - np.mean(u)))) < DEGEN_TOL
        else:
            try:
                adm = bool(eq.admissible(u))
            except Exception:
                adm = True
            bad = (not np.all(np.isfinite(u))) or not adm
        fl_deg.append(bool(bad))
        rate = float(np.max(np.abs(eq.f(u, float(t)))))
        fl_stat.append(rate < DEGEN_TOL * max(1.0, float(np.max(np.abs(u)))))
    def _from(fl):        # the first sample time from which the flag holds through T (None: not at T)
        if not fl[-1]:
            return None
        i = len(fl) - 1
        while i > 0 and fl[i - 1]:
            i -= 1
        return float(ts[i])
    t_deg, t_stat = _from(fl_deg), _from(fl_stat)
    uT = np.asarray(sol.sol(float(eq.T)), float)
    v = uT[:-1] if fam == 'F5' else uT
    u0 = np.asarray(eq.u0(), float)
    return dict(case_id=c['case_id'], family=fam, M=c['M'], criterion=crit, t_degenerate=('' if t_deg is None else t_deg),
                t_stationary=('' if t_stat is None else t_stat), at_T_min=float(np.min(v)), at_T_max=float(np.max(v)),
                at_T_mean=float(np.mean(v)), at_T_max_dev_from_1=float(np.max(np.abs(v - 1.0))),
                at_T_max_dev_from_mean=float(np.max(np.abs(v - np.mean(v)))), p0_at_T=(float(uT[-1]) if fam == 'F5' else ''),
                u0_min=float(np.min(u0[:-1] if fam == 'F5' else u0)), u0_max=float(np.max(u0[:-1] if fam == 'F5' else u0)),
                at_T_rate_max=float(np.max(np.abs(eq.f(uT, float(eq.T))))))


DEGEN_COLS = ('case_id', 'family', 'M', 'criterion', 't_degenerate', 't_stationary', 'at_T_min', 'at_T_max', 'at_T_mean',
              'at_T_max_dev_from_1', 'at_T_max_dev_from_mean', 'p0_at_T', 'u0_min', 'u0_max', 'at_T_rate_max')


def do_degen(a):
    set_env(a.run)
    rows = []
    for c in cases(a.smoke):
        r = degen_case(c)
        rows.append(r)
        echo('degen %-36s %-34s t_degenerate %-6s t_stationary %-6s at T: [%.4g, %.4g] mean %.4g %s' % (
            r['case_id'], r['criterion'], r.get('t_degenerate'), r.get('t_stationary'), r.get('at_T_min', math.nan),
            r.get('at_T_max', math.nan), r.get('at_T_mean', math.nan), ('p0 %.4g' % r['p0_at_T']) if r.get('p0_at_T') not in ('', None) else ''))
    wcsv(os.path.join(a.run, 'degeneracy.csv'), DEGEN_COLS, rows)
    return 0


# ------------------------------------------------------------------------------------------------ price tables
def price_dir(run):
    return os.path.join(run, 'prices')


def charged_keys(a):
    """{(family, M): set of ledger keys the DONE runs charged (kept + bookkeeping; feature builds and nn[...] excluded)}"""
    from HighOrderIntegration.benchmark import ledger as LG
    out = {}
    for t in tasks_of(argparse.Namespace(arms=a.arms, families=None, smoke=a.smoke, run=a.run, capture=0)):
        mp = os.path.join(t['dir'], 'ht_meta.json')
        if not os.path.isfile(mp):
            continue
        m = json.load(open(mp))
        ks = out.setdefault((t['case']['family'], t['case']['M']), {'f'})
        for c, k, _n in m['ledger']:
            if not LG.is_feat_charge(c, k) and not str(k).startswith('nn['):
                ks.add(k)
    return out


def do_prices(a):
    """the (family, M) price tables, AFTER the runs (only the keys the runs charged are measured): a table copied from --price-src
    (the stored campaign tables) or present is completed by benchmark/prices.append_missing; an absent one is measured fresh by the
    prices CLI with the campaign protocol (group.PRICE_CLI_PROTOCOL) restricted to --keys <charged keys>. Each measurement runs
    alone in this phase (the node may be shared with the job's GPU work: recorded)."""
    import shutil
    import subprocess
    from HighOrderIntegration.benchmark import group as BG
    from HighOrderIntegration.benchmark import prices as PZ
    from HighOrderIntegration.benchmark import ledger as LG
    pd = price_dir(a.run)
    for sub in ('csv', 'json'):
        os.makedirs(os.path.join(pd, sub), exist_ok=True)
    keys = charged_keys(a)
    needs = sorted({(c['family'], c['M']) for c in cases(a.smoke)})
    log = []
    for fam, M in needs:
        p = BG.price_table_path(pd, fam, M)
        want = sorted(keys.get((fam, M), set()))
        if not want:
            echo('prices %s M %d: no finished run yet: skipped' % (fam, M))
            continue
        how = 'present'
        if not os.path.isfile(p):
            for s in [x for x in (a.price_src or '').split(',') if x.strip()]:
                sp = BG.price_table_path(s, fam, M)
                if os.path.isfile(sp):
                    shutil.copyfile(sp, p)
                    sj = os.path.join(s, 'json', os.path.basename(sp)[:-4] + '.json')
                    if os.path.isfile(sj):
                        shutil.copyfile(sj, os.path.join(pd, 'json', os.path.basename(sj)))
                    how = 'copied from %s' % s
                    break
        t0 = time.time()
        if not os.path.isfile(p):
            env = dict(os.environ)
            env.update(BG.PRICE_THREAD_ENV)
            argv = [sys.executable, '-m', 'HighOrderIntegration.benchmark.prices', '--family', BG.price_table_name(fam), '--M', str(int(M)),
                    '--out', pd, '--quiet'] + list(BG.PRICE_CLI_PROTOCOL) + ['--keys'] + want
            r = subprocess.run(argv, env=env)
            if r.returncode != 0 or not os.path.isfile(p):
                echo('prices %s M %d: MEASUREMENT FAILED rc %s' % (fam, M, r.returncode))
                log.append(dict(family=fam, M=M, how='FAILED rc %s' % r.returncode, path=p))
                continue
            how = 'measured (%d charged keys) on %s in %.0f s' % (len(want), socket.gethostname(), time.time() - t0)
        have = LG.load_prices(BG.price_table_name(fam), M, pd)
        miss = [k for k in want if k not in have]
        if miss:
            r = PZ.append_missing(BG.price_table_name(fam), M, pd, keys=tuple(miss), reason='ht1d: keys charged by the HERMES-test runs')
            how += '; appended %d key(s) in %.0f s' % (len(r['added']), time.time() - t0)
        have = LG.load_prices(BG.price_table_name(fam), M, pd)
        left = [k for k in want if k not in have]
        log.append(dict(family=fam, M=M, how=how, path=p, sha256=_sha(p), unpriced=' '.join(left), node=socket.gethostname()))
        echo('prices %s M %d: %s%s' % (fam, M, how, ('; STILL UNPRICED %s' % left) if left else ''))
    wcsv(os.path.join(a.run, 'prices.csv'), ('family', 'M', 'how', 'path', 'sha256', 'unpriced', 'node'), log)
    return 0


def _sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ fire timing
def ftime_path(run, fam, M):
    return os.path.join(run, 'ftime', 'ftime_%s_M%d.json' % (fam, int(M)))


def time_call(fn, warm=FTIME_WARM, reps=FTIME_REPS):
    import numpy as np
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), ts


def do_ftime(a):
    import numpy as np
    import ht1d_scheme as S
    _D, HC, _R = HCASE.hl_modules()
    first = {}
    for c in cases(a.smoke):
        first.setdefault((c['family'], c['M']), c)
    for (fam, M), c in sorted(first.items()):
        p = ftime_path(a.run, fam, M)
        if os.path.isfile(p):
            echo('ftime %s M %d: present' % (fam, M))
            continue
        eq = HC.make_eq(c)
        u0 = np.asarray(eq.u0(), float)
        tf, tfs = time_call(lambda: eq.f(u0, 0.0))
        rng = np.random.default_rng(0)
        d, dp = rng.normal(size=u0.shape), rng.normal(size=u0.shape)
        doc = dict(family=fam, M=M, case_id=c['case_id'], n=int(u0.size), layout=c['layout'], t_f_s=tf, t_f_reps=tfs,
                   rule='each timed ALONE: %d warm-ups, median of %d calls (time.perf_counter); f = eq.f(u0, 0); fire = ht_n2.fire_np on '
                        'random normal (d_k, d_(k-1)) of the state size' % (FTIME_WARM, FTIME_REPS),
                   node=socket.gethostname(), threads='OMP/MKL/OPENBLAS = %s' % os.environ.get('OMP_NUM_THREADS', '(unset)'))
        for arm in ('N2C', 'N2W'):
            P, path, sha = S.load_params(arm)
            tfi, tfis = time_call(lambda: S.ht_n2().fire_np(P, d, dp, c['layout']))
            doc[arm] = dict(t_fire_s=tfi, t_fire_reps=tfis, price_f=tfi / tf, ckpt=path, ckpt_sha256=sha)
        wjson(p, doc)
        echo('ftime %s M %d: f %.3e s; fire N2C %.3e s (%.3f f), N2W %.3e s (%.3f f)' % (
            fam, M, tf, doc['N2C']['t_fire_s'], doc['N2C']['price_f'], doc['N2W']['t_fire_s'], doc['N2W']['price_f']))
    return 0


# ------------------------------------------------------------------------------------------------ one run
def _led_list(d):
    return sorted([[str(c), str(k), int(n)] for (c, k), n in d.items()])


def run_one(case, N, arm, out_dir, capture=0, write=True, stamp=None, zero=False, piece_stop='D'):
    """one run of an arm with every record -> (meta, row, checks, s, rec, plog, fire). The reference comes from HOI_REF_DIR
    (hermes_core.case_eq: runs never build)."""
    import numpy as np
    import ht1d_scheme as S
    from HighOrderIntegration.benchmark import protocols as PR
    from HighOrderIntegration.benchmark import refcache as RC
    D, _HC, R = HCASE.hl_modules()
    import hermes_core as CO
    eq, refp = CO.case_eq(case)
    s, flags, fire = S.build_scheme(eq, arm, layout=case['layout'], capture=capture, zero=zero, piece_stop=piece_stop)
    rid = ('%s_N%d_locked' % (case['case_id'], int(N))) if arm == 'HERM' else ('%s_N%d_%s' % (case['case_id'], int(N), arm))
    rec = R.HLRecorder(rid).attach(s)                  # hl_driver.run_one's recorder, attached first (as there)
    plog = S.PassLog(rid, arm).attach(s, rec)
    T = float(eq.T)
    dt = T / int(N)
    u0 = eq.u0()
    fs = S.FieldSaver(N, dt).attach(s, u0)
    fail = ''
    t0 = time.perf_counter()
    try:
        u = s.advance(u0, dt, T, start=PR.START)
        if u is None:
            fail = 'advance returned None (non-finite or blow-up guard)'
    except Exception as e:
        u = None
        fail = '%s: %s' % (type(e).__name__, str(e)[:200])
    wall = time.perf_counter() - t0
    rec.finish()
    try:
        e2, ei = CO.errors(eq, u) if (refp.get('ref_path') or refp.get('ref_hash')) else (math.nan, math.nan)
    except Exception:
        e2, ei = math.nan, math.nan
    status = 'failed' if fail else ('ok' if (u is not None and np.all(np.isfinite(u))) else 'unstable')
    if status == 'ok' and refp.get('ref_hash') and not math.isfinite(e2):
        status = 'unstable'
    meta = D.provenance(s, flags, '', '', refp, stamp)
    meta.update(net_price_stored=None, T=T, arm=('hermLOCKED_all_flags_on' if arm == 'HERM' else 'hermesLOCKED_ALT_%s' % arm),
                case_code=case['case_id'], case_in_words=HCASE.case_words(case), M_or_grid=int(case['M']), N=int(N), dt=dt,
                time_window='0..%r' % T, status=status, reason=fail, time_reached=float(s.hist[-1][0]) if getattr(s, 'hist', None) else 0.0,
                short=int(int(N) - D.START_LEVELS < 10), err_T_rel_l2=e2, err_T_rel_linf=ei, reference_floor=refp.get('ref_floor', math.nan))
    row = R.run_row(s, rec, meta, None)
    checks = R.check_run(s, rec, row, T, int(N), flags, None)
    # the saves and their errors against the reference's dense output
    sol = getattr(eq, '_cache', {}).get(RC.KEY(eq))
    saves = []
    for n in HCASE.save_steps(N, T):
        g = fs.got.get(n)
        r = dict(n=n, t_target=n * dt, saved=int(g is not None))
        if g is not None:
            r['t'] = g[0]
            if sol is not None:
                ref = np.asarray(sol.sol(g[0]), float)
                r['err_rel_l2'] = float(np.linalg.norm(g[1] - ref) / max(np.linalg.norm(ref), 1e-300))
                r['err_rel_linf'] = float(np.max(np.abs(g[1] - ref)) / max(np.max(np.abs(ref)), 1e-300))
        saves.append(r)
    c = s.c
    sc = getattr(S, 'S5_PINS', {})
    hl = dict(arm=arm, arm_words=S.ARM_WORDS[arm], exit_rule='ON', series=S.SERIES, flags=flags, case=case, N=int(N), dt=dt, T=T,
              run_id=rid, status=status, reason=fail, wall_s=wall, wall_rule='advance alone, one single-threaded process among the pool',
              err_T_rel_l2=e2, err_T_rel_linf=ei, saves=saves, ref=refp, layout=case['layout'],
              checks_failed=[n for n, ok, _d in checks if not ok],
              ledger=_led_list(c.led.counts), ledger_start=_led_list(c.led_start or {}), bk_kinds=_led_list(c.led.bk_kinds),
              bk_kinds_start=_led_list(getattr(s, 'bk_kinds_start', None) or {}), scheme='hermLOCKED',
              counters={k: getattr(c, k) for k in ('nnewton', 'nsteps', 'nsubfb', 'nNN', 'nMAC', 'nfeat', 't_NN') if hasattr(c, k)},
              passes_total=int(c.nnewton), steps_fell_back=int(row.get('steps_fell_back', 0)),
              net_calls=int(row.get('net_calls', 0)), node=socket.gethostname(), pid=os.getpid(),
              threads=os.environ.get('OMP_NUM_THREADS', '(unset)'), backend=s.lin.name,
              pkg_commit=os.environ.get('HT1D_PKG_COMMIT', ''), pkg_manifest_sha256=os.environ.get('HT1D_MANIFEST_SHA', ''))
    if arm != 'HERM' and not zero:
        hl.update(hermes=dict(arm=arm, net=fire.tag, ckpt=fire.ckpt, ckpt_sha256=fire.ckpt_sha, params=S.ht_n2().ARMS[arm]['params'],
                              mode=S.MODE, gate=S.GATE, g_upper=S.G_UPPER, gate_rule=S.GATE_RULE, declared_difference=S.DECLARED_DIFF,
                              p0_flag=S.P0_FLAG, layout=fire.layout, ledger_key='nn[%s]' % S.NET_NAME,
                              counters=dict(s.ht_cnt, fires_full=s.ht_cnt['fires'], fires_total=s.ht_cnt['fires'] + s.ht_pcnt['fires_piece'], **s.ht_pcnt),
                              pieces_fire=('yes: the ALT gate on every fallback piece pass (the piece own pass index and rate |d_k| / |d_(k-1)|), '
                                           'd_(k-1) per piece solve; the piece stop / rate rules are the solver own rules (declared)'),
                              piece_stop_reads=S.PIECE_STOPS[piece_stop], piece_stop_rule=piece_stop,
                              s5_pins=sc, s5_root=S.s5_root()))
    if write:
        os.makedirs(out_dir, exist_ok=True)
        R.write_run(out_dir, rec, row)
        with open(os.path.join(out_dir, 'checks.json'), 'w') as fh:
            json.dump([dict(check=n, ok=o, detail=d_) for n, o, d_ in checks], fh, indent=1)
        wcsv(os.path.join(out_dir, 'ht_passes.csv'), S.PASS_COLS, plog.rows)
        fd = os.path.join(out_dir, 'fields')
        os.makedirs(fd, exist_ok=True)
        for n, (t_, u_) in sorted(fs.got.items()):
            np.save(os.path.join(fd, 'u_n%05d.npy' % n), u_)
        if fire is not None and fire.captured:
            np.savez(os.path.join(out_dir, 'fires_captured.npz'), **{'%s_%d' % (k, i): v for i, f in enumerate(fire.captured) for k, v in f.items()})
        wjson(os.path.join(out_dir, 'ht_meta.json'), hl)
    return hl, row, checks, s, rec, plog, fire


def run_task(t):
    """one run in this (fresh, single-threaded) process; never raises -> summary dict"""
    t0 = time.time()
    d = t['dir']
    try:
        set_env(t['run'])
        os.environ['HOI_REF_NOBUILD'] = '1'
        hl, _row, checks, *_ = run_one(t['case'], t['N'], t['arm'], d, capture=t.get('capture', 0), piece_stop=t.get('piece_stop', 'D'))
        bad = hl['checks_failed']
        with open(os.path.join(d, 'DONE'), 'w') as fh:
            fh.write('%s %s wall %.3f s status %s checks_failed %d\n' % (time.strftime('%Y-%m-%dT%H:%M:%S'), socket.gethostname(),
                                                                         hl['wall_s'], hl['status'], len(bad)))
        return dict(name=t['name'], ok=1, status=hl['status'], wall_s=hl['wall_s'], checks_failed=bad, task_s=time.time() - t0,
                    passes=hl['passes_total'], fires=(hl.get('hermes', {}).get('counters', {}).get('fires_total')))
    except Exception as e:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'FAILED.txt'), 'w') as fh:
            fh.write(traceback.format_exc())
        return dict(name=t['name'], ok=0, status='exception', error='%s: %s' % (type(e).__name__, str(e)[:300]), task_s=time.time() - t0)


def tasks_of(a):
    from ht1d_scheme import ARMS
    arms = a.arms or ARMS
    out = []
    for c in cases(a.smoke):
        if a.families and c['family'] not in a.families:
            continue
        for N in c['ladder']:
            for arm in arms:
                d = run_dir(a.run, arm, c['case_id'], N)
                out.append(dict(name='%s %s N %d' % (arm, c['case_id'], N), run=a.run, case=c, N=int(N), arm=arm, dir=d,
                                capture=a.capture, piece_stop=getattr(a, 'piece_stop', 'D'), w=c['M'] * int(N) * (4 if c['family'] == 'F5' else 1)))
    out.sort(key=lambda t: -t['w'])          # longest first
    return out


def do_run(a):
    set_env(a.run)
    if not os.path.isfile(os.path.join(a.run, 'refs.csv')):
        echo('run: no refs.csv: run the refs phase first')
        return 2
    import ht1d_scheme as S
    S.check_s5()
    for arm in ('N2C', 'N2W'):
        S.load_params(arm)                   # sha256 of the checkpoints before any run
    tasks = tasks_of(a)
    todo = [t for t in tasks if not os.path.isfile(os.path.join(t['dir'], 'DONE'))]
    echo('run: %d tasks, %d DONE, %d to run on %d workers' % (len(tasks), len(tasks) - len(todo), len(todo), a.workers))
    log = os.path.join(a.run, 'run_log.csv')
    rows, nbad = [], 0
    for r in pool_map(run_task, todo, a.workers):
        rows.append(r)
        nbad += (not r['ok']) or bool(r.get('checks_failed'))
        echo('%-60s %-9s wall %8.2f s passes %s fires %s %s' % (r['name'], r['status'], r.get('wall_s') or math.nan, r.get('passes'),
                                                               r.get('fires'), ('CHECKS FAILED ' + str(r['checks_failed'])) if r.get('checks_failed') else r.get('error', '')))
    if rows:
        old = rcsv(log) if os.path.isfile(log) else []
        wcsv(log, ('name', 'ok', 'status', 'wall_s', 'passes', 'fires', 'checks_failed', 'error', 'task_s'), old + rows)
    echo('run: done, %d task(s) with an exception or a failed record check' % nbad)
    return 1 if nbad else 0


# ------------------------------------------------------------------------------------------------ gate check (on a REAL run's csv)
def gate_check(rows, herm=False):
    """the S5 ht_gate_check rules on ht_passes.csv rows: every fire at k >= 2 with finite q_gate, 0.4 < min(1, q_gate), q_gate <= 2.5;
    no fire on the pass right after a fire in the same attempt (a fallback piece solve is its own attempt, 'p<n>'); a fire changed
    the update (nD != nd); a gate-open pass that did not fire only where the plain-Phi pre-test stopped (skip phi_first); HERM: no
    fire, no gate. Full-step AND piece rows (ruling 7 Dec evening: HERMES fires in pieces too)."""
    from ht1d_scheme import GATE, G_UPPER
    bad, fires, prev = [], 0, {}
    num = lambda v: float(v) if v not in (None, '') else None      # noqa: E731
    for r in rows:
        k, att, fired = int(r['k']), r['att'], str(r['fired']) == '1'
        if herm and (fired or r.get('q_gate') not in (None, '')):
            bad.append('HERM fired / gated at att %s k %d' % (att, k))
        if fired:
            fires += 1
            qg = num(r.get('q_gate'))
            if k < 2 or qg is None or not math.isfinite(qg) or not (min(1.0, qg) > GATE and qg <= G_UPPER):
                bad.append('fire outside the gate: att %s k %d q_gate %s' % (att, k, qg))
            if str(r.get('gate_open')) != '1':
                bad.append('fire on a closed gate: att %s k %d' % (att, k))
            if prev.get(att) == k - 1:
                bad.append('ALT violated: att %s fires at k %d and %d' % (att, k - 1, k))
            if num(r['nD']) == num(r['nd']):
                bad.append('fired but |D| == |d| at att %s k %d' % (att, k))
            prev[att] = k
        elif str(r.get('gate_open')) == '1' and r.get('skip') != 'phi_first':
            bad.append('gate open, no fire, no phi_first stop: att %s k %d skip %r' % (att, k, r.get('skip')))
    return dict(rows=len(rows), fires=fires, violations=bad)


def piece_fires(passes_csv):
    """fires recorded on piece / start rows of the campaign recorder's passes.csv (must be none)"""
    return sum(1 for r in rcsv(passes_csv) if r.get('kind', r.get('level', 'full')) != 'full' and str(r.get('net_fired', '')) == '1')


# ------------------------------------------------------------------------------------------------ report
REPORT_COLS = ('arm', 'case_id', 'family', 'M', 'N', 'dt', 'T', 'status', 'err_T_rel_l2', 'err_T_rel_linf', 'err_t1_rel_l2', 'err_t2_rel_l2',
               'err_t3_rel_l2', 'err_t4_rel_l2', 'ref_floor', 'passes_total', 'steps_fell_back', 'net_calls', 'fires', 'fires_full', 'fires_piece', 'gate_open',
               'gate_evals', 'gate_violations', 'cost_feq', 'cost_feq_with_start', 'C_fire_feq', 'price_fire_f', 'n_f_after_start',
               'priced', 'unpriced', 'wall_s', 'checks_failed', 'exit_rule', 'series', 'ckpt_sha256', 'dir')


def do_report(a):
    from HighOrderIntegration.benchmark import group as BG
    _D, _HC, _R = HCASE.hl_modules()
    import hermes_core as CO
    rows, ngv = [], 0
    tables = {}
    for t in tasks_of(argparse.Namespace(arms=a.arms, families=None, smoke=a.smoke, run=a.run, capture=0)):
        d = t['dir']
        mp = os.path.join(d, 'ht_meta.json')
        c = t['case']
        r = dict(arm=t['arm'], case_id=c['case_id'], family=c['family'], M=c['M'], N=t['N'], dt=c['T'] / t['N'], T=c['T'],
                 dir=os.path.relpath(d, a.run).replace(os.sep, '/'))
        if not os.path.isfile(mp):
            r['status'] = 'FAILED' if os.path.isfile(os.path.join(d, 'FAILED.txt')) else 'missing'
            rows.append(r)
            continue
        m = json.load(open(mp))
        sv = {s_['n']: s_ for s_ in m['saves']}
        ns = HCASE.save_steps(t['N'], c['T'])
        r.update({'err_t%d_rel_l2' % j: sv.get(ns[j], {}).get('err_rel_l2') for j in range(1, len(ns) - 1)})
        r.update(status=m['status'], err_T_rel_l2=m['err_T_rel_l2'], err_T_rel_linf=m['err_T_rel_linf'],
                 ref_floor=(m.get('ref') or {}).get('ref_floor'), passes_total=m['passes_total'], steps_fell_back=m['steps_fell_back'],
                 net_calls=m['net_calls'], wall_s=m['wall_s'], checks_failed=';'.join(m['checks_failed']), exit_rule=m['exit_rule'],
                 series=m['series'])
        hm = m.get('hermes')
        prow = rcsv(os.path.join(d, 'ht_passes.csv')) if os.path.isfile(os.path.join(d, 'ht_passes.csv')) else []
        gc = gate_check(prow, herm=(t['arm'] == 'HERM'))
        pr_f = sum(1 for x in prow if x.get('level') == 'piece' and str(x['fired']) == '1')
        pc_ok = (not hm) or pr_f == hm['counters'].get('fires_piece', 0)
        r['gate_violations'] = len(gc['violations']) + (0 if pc_ok else 1)
        ngv += r['gate_violations']
        if hm:
            r.update(fires=hm['counters']['fires_total'], fires_full=hm['counters']['fires_full'], fires_piece=hm['counters']['fires_piece'],
                     gate_open=hm['counters']['gate_open'], gate_evals=hm['counters']['gate_evals'],
                     ckpt_sha256=hm['ckpt_sha256'])
        # cost: the campaign's pricing path, the fire at its measured price
        key = (c['family'], c['M'])
        if key not in tables:
            try:
                pr, pp, ps = BG.load_price_table(price_dir(a.run), c['family'], c['M'])
            except Exception as e:
                pr = None; pp = 'missing: %s' % e
            ft = json.load(open(ftime_path(a.run, *key))) if os.path.isfile(ftime_path(a.run, *key)) else None
            tables[key] = (pr, ft)
        pr, ft = tables[key]
        if pr is None:
            r.update(priced=0, unpriced='no price table')
        else:
            prices = dict(pr)
            if hm:
                if ft is None:
                    r.update(priced=0, unpriced='no ftime')
                    rows.append(r)
                    continue
                pfire = float(ft[t['arm']]['price_f'])
                prices[hm['ledger_key']] = pfire * float(prices['f'])
                r['price_fire_f'] = pfire
            try:
                cr = CO.price_record(dict(ledger=m['ledger'], ledger_start=m['ledger_start'], bk_kinds=m['bk_kinds'],
                                          bk_kinds_start=m['bk_kinds_start'], scheme=m['scheme']), prices)
                nfire = sum(n for cc, k, n in m['ledger'] if k == 'nn[n2]') - sum(n for cc, k, n in m['ledger_start'] if k == 'nn[n2]')
                r.update(priced=1, cost_feq=cr['cost_feq'], cost_feq_with_start=cr['cost_feq_with_start'], n_f_after_start=cr['n_f_after_start'],
                         C_fire_feq=(nfire * r['price_fire_f'] if hm else 0.0))
            except KeyError as e:
                r.update(priced=0, unpriced=str(e)[:200])
        rows.append(r)
    out = os.path.join(a.run, 'report', 'runs_all.csv')
    wcsv(out, REPORT_COLS, rows)
    st = {}
    for r in rows:
        st[(r['arm'], r.get('status'))] = st.get((r['arm'], r.get('status')), 0) + 1
    echo('report: %d rows -> %s; status counts %s; gate violations %d; unpriced %d' % (
        len(rows), out, dict(sorted(st.items())), ngv, sum(1 for r in rows if r.get('status') == 'ok' and not r.get('priced'))))
    return 1 if ngv else 0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('phase', choices=('plan', 'refs', 'degen', 'prices', 'ftime', 'run', 'report', 'all'))
    ap.add_argument('--run', required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--ref-src', default=None)
    ap.add_argument('--price-src', default=None)
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--families', nargs='*', default=None)
    ap.add_argument('--piece-stop', choices=('D', 'd', 'V'), default='D',
                    help="HERMES fallback pieces: 'D' = a fired pass's stop test reads D = d + c (ruling 8 Dec, default); 'd' = the 7 Dec rule")
    ap.add_argument('--capture', type=int, default=0, help='HERMES runs: keep the first K fires (d_k, d_(k-1), c) in fires_captured.npz')
    a = ap.parse_args(argv)
    a.run = os.path.abspath(a.run)
    os.makedirs(a.run, exist_ok=True)
    phases = ('plan', 'refs', 'degen', 'ftime', 'run', 'prices', 'report') if a.phase == 'all' else (a.phase,)
    rc = 0
    for ph in phases:
        t0 = time.time()
        echo('=== phase %s (%s)' % (ph, 'smoke' if a.smoke else 'full'))
        r = dict(plan=do_plan, refs=do_refs, degen=do_degen, prices=do_prices, ftime=do_ftime, run=do_run, report=do_report)[ph](a)
        echo('=== phase %s: rc %d in %.1f s' % (ph, r, time.time() - t0))
        if r == 2:
            return 2
        rc = max(rc, r)
    return rc


if __name__ == '__main__':
    sys.exit(main())
