"""hl_job.py -- the ONE mseas SGE job of the hermLOCKED 1-D campaign (spec v2 Sections 5 and 6.1) or of the piece_tol check
(HERM_LOCKED_1D_piece_tol_switch_20261118.md). One node, one job; a worker pool inside it. Nothing here runs on a laptop.

  python hl_job.py all --mode campaign|piece_tol_check --work W --log L --job-id ID --workers N --expected DIR [--deadline-h H]
  python hl_job.py preflight ... --dry-run          (login node: imports, plan, expected files, sources present; writes nothing)

STAGE 0  inputs (no compute): the stored Radau references (copied read-only from the stored campaign folders listed in
         expected/refs.csv; hash of u_ref(T) must equal the stored one) and the stored (family, M) price tables (expected/prices.csv;
         sha256 must equal the stored one). Missing or different -> STOP (exit 2). References are never rebuilt (spec 6.2: reused).
STAGE 1  gates (each task in a fresh process; any failure -> STOP.txt, exit 2, stage 2 never starts):
         a) toy smoke: the toys of test_hermlocked_1d.py through hl_driver.run_one, arm on; every Section 10 check passes;
         b) price-key dry run per (family, M): the smallest plan rung of one case of that (family, M), arm on, priced; every ledger
            key has a price and every Section 10 check passes;
         c) identity run (campaign mode): arm off (today's HERM) on the stored run of expected/identity.json; counters, ledger,
            bookkeeping kinds, errors at T (l2, max) and the pass / piece counts equal the stored run bit for bit;
         d) memory: the peak resident memory of every stage-1 task (ru_maxrss of its own process) -> the stage-2 worker count
            = min(slots, floor(0.7 x MemAvailable / (1.5 x the largest peak at the largest M))).
STAGE 2  the tasks (campaign: plan.csv x the four series of the late-evening ruling -- all six lock flags on, piece tolerance
         {1e-7, 3e-10} x B {19, 13}, one output folder per series (<out>/ptol1e-7_B19, ...); piece_tol_check: expected/piece_tol_cases.csv x {today, lock} x {piece_tol off, on}),
         longest first, each in a fresh process, each writing its own folder + DONE marker (a resubmit skips DONE tasks). A failed
         Section 10 check is a STOP: no new task starts, the running ones finish, exit 1.
STAGE 3  assemble: runs.csv per series from every run_row.json (+ piece_tol_summary.csv in piece_tol_check mode); README_columns.md;
         campaign: hl_post.py (exact P* per series, B rule floor(median P*) - 1, before / after table of the 42 runs).
Exit: 0 all done; 1 a stage-2 check failed (STOP; listed); 2 a gate refused (STOP before stage 2); 3 deadline (resubmit resumes)."""
import os, sys, json, csv, time, math, shutil, hashlib, argparse, traceback, socket
try: import resource
except ImportError: resource = None          # not on Windows (laptop tests only)


def _rss_kb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else 0

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hl_driver as D            # noqa: E402  (sets the package / rerun paths)

TOY_CASES = {'F1': ('F1', dict(S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=1.0)),
             'F3': ('F3', dict(case='steep', mean=1.1, amp=0.9, steep=3.0, kappa0=0.1, n_exp=0.0)),
             'F3b': ('F3', dict(case='steep', mean=1.1, amp=0.9, steep=3.0, kappa0=0.3, n_exp=0.0))}
TOYS = (('F1', 5), ('F1', 16), ('F3', 5), ('F3', 8), ('F3', 10), ('F3', 12), ('F3', 24), ('F3b', 5), ('F3b', 6), ('F3b', 10))


def echo(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def rcsv(p): return list(csv.DictReader(open(p)))


def stop(a, msg):
    os.makedirs(a.work, exist_ok=True)
    with open(os.path.join(a.work, 'STOP.txt'), 'a') as fh: fh.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')
    echo('STOP:', msg)


# ------------------------------------------------------------------------------------------------ tasks (run in a fresh process)
def _env(a):
    os.environ['HOI_REF_DIR'] = os.path.join(a['work'], 'references'); os.environ['HOI_REF_NOBUILD'] = '1'
    os.environ.pop('HOI_REF_INLINE', None)


def task(t):
    """one run in this (fresh) process -> result dict; never raises"""
    t0 = time.time()
    try:
        _env(t)
        import hl_records as R
        if t['kind'] == 'toy':
            import hermes_cases as HC
            fam, kw = TOY_CASES[t['toy']]
            case = dict(case_id=f"toy_{t['toy']}__M64", key='toy', family=fam, M=64, kw=dict(kw, M=64), ladder=(t['N'],), job='toy')
            row, checks, s, rec = D.run_one(case, t['N'], 'on', t['out'], eq=HC.make_eq(case), refp={}, write=False, net=t.get('net', False))
        else:
            case = t['case']; eq0 = refp0 = None
            if t.get('tolerant_ref'):      # HERMES-on-lock job: the reference via hl_job_hermes.case_eq_tolerant (job 1907256)
                import hl_job_hermes as JH
                eq0, refp0 = JH.case_eq_tolerant(case)
            row, checks, s, rec = D.run_one(case, t['N'], t['arm'], t['out'], price_dir=t['price_dir'], write=False, eq=eq0, refp=refp0,
                                            piece_tol=t.get('piece_tol', False), budget=t.get('budget', 19), stamp=t.get('stamp'),
                                            net=t.get('net', False), net_price_stored=t.get('net_price_stored'))
        d = t['dir']; os.makedirs(d, exist_ok=True)
        R.write_run(d, rec, row)
        with open(os.path.join(d, 'checks.json'), 'w') as fh: json.dump([dict(check=n, ok=o, detail=x) for n, o, x in checks], fh, indent=1)
        fails = [n for n, ok, _ in checks if not ok]
        extra = {}
        if t['kind'] == 'identity': extra = identity_compare(s, row, t['expected'])
        if t['kind'] == 'identity_hermes':
            import hl_job_hermes as JH
            extra = JH.identity_hermes_compare(s, row, t['expected'])
        if t['kind'] == 'keys':
            from HighOrderIntegration.benchmark import group as BG
            prices, _p, _s = BG.load_price_table(t['price_dir'], case['family'], case['M'])
            miss = sorted({k for (_c, k) in s.c.led.counts} - set(prices)) + sorted({k for (_c, k) in s.c.led.bk_kinds} - set(prices))
            extra = dict(missing_keys=miss)
            if miss: fails.append(f'unpriced keys {miss[:8]}')
        rss = _rss_kb()          # kB on Linux: the peak of this (fresh) task process
        res = dict(ok=not fails and not extra.get('mismatch'), kind=t['kind'], name=t['name'], fails=fails, status=row['status'],
                   C=row['C'], err=row['err_T_rel_l2'], rss_kb=rss, M=t.get('M', 64), wall_s=time.time() - t0, **extra)
        with open(os.path.join(d, 'result.json'), 'w') as fh: json.dump(res, fh, indent=1, default=str)
        if res['ok'] and t['kind'] == 'run':      # (identity / keys / toys never get a DONE marker: a resubmit redoes them)
            with open(os.path.join(d, 'DONE'), 'w') as fh: fh.write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
        return res
    except Exception as e:
        return dict(ok=False, kind=t['kind'], name=t['name'], fails=[f'{type(e).__name__}: {e}'], tb=traceback.format_exc()[-2500:],
                    rss_kb=_rss_kb(), M=t.get('M', 64), wall_s=time.time() - t0)


def identity_compare(s, row, exp):
    """the identity run against the stored run (expected/identity.json, from the stored per-case JSON row)"""
    from HighOrderIntegration.benchmark import run_metrics as RM
    led = sorted([[c, k, int(n)] for (c, k), n in s.c.led.counts.items()])
    bkk = sorted([[c, k, int(n)] for (c, k), n in s.c.led.bk_kinds.items()])
    ctr = {k: getattr(s.c, k) for k in exp['counters']}
    rm = RM.fields(s)
    diffs = []
    if led != sorted(exp['ledger_counts']): diffs.append('ledger')
    if bkk != sorted(exp['bookkeeping_counts_by_kind']): diffs.append('bookkeeping kinds')
    bad = {k: (ctr[k], v) for k, v in exp['counters'].items() if ctr[k] != v}
    if bad: diffs.append(f'counters {bad}')
    for k in ('m_passes_main', 'm_passes_subfb', 'm_nsubfb', 'm_passes_rejected_attempts', 'm_attempts', 'm_reject_rate_gt1', 'm_retry_uH', 'm_retry_uQ'):
        if rm[k] != exp['run_metrics'][k]: diffs.append(f'{k} {rm[k]} vs {exp["run_metrics"][k]}')
    for k in ('err_T_rel_l2', 'err_T_rel_linf'):
        if row[k] != exp[k]: diffs.append(f'{k} {row[k]!r} vs {exp[k]!r} (largest difference {abs(row[k] - exp[k]):.3e})')
    return dict(mismatch=diffs, identity_case=exp['case_id'], identity_Nt=exp['Nt'])


# ------------------------------------------------------------------------------------------------ pool
def pool_run(a, tasks, label, workers, stop_on_fail=True):
    """fresh process per task (maxtasksperchild=1); at most `workers` in flight; on a failure (stop_on_fail) no new task starts"""
    import multiprocessing as mp
    ctx = mp.get_context('fork')
    results = []; failed = False; deadline = a.deadline_h * 3600 + a.t_start if a.deadline_h else None
    if not tasks: return results, False, False
    echo(f'{label}: {len(tasks)} task(s), {workers} worker(s)')
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        pending = list(tasks); running = []; dl = False
        while pending or running:
            while pending and len(running) < workers and not (failed and stop_on_fail):
                if deadline and time.time() > deadline: dl = True; break
                t = pending.pop(0); running.append((t, pool.apply_async(task, (t,))))
            if dl and not running: break
            if (failed and stop_on_fail or dl) and not running: break
            time.sleep(0.5)
            still = []
            for t, r in running:
                if r.ready():
                    res = r.get(); results.append(res)
                    echo(f"{label} [{len(results)}/{len(tasks)}] {'OK  ' if res['ok'] else 'FAIL'} {res['name']} {res.get('status', '')} "
                         f"rss {res.get('rss_kb', 0) / 1024:.0f} MB {res.get('wall_s', 0):.0f} s {'' if res['ok'] else res.get('fails') or res.get('mismatch')}")
                    if not res['ok']: failed = True
                else: still.append((t, r))
            running = still
            if dl and not running: break
    return results, failed, dl


# ------------------------------------------------------------------------------------------------ stages
def stage0(a, cases):
    """the stored references and price tables into the job's own folders, verified"""
    from HighOrderIntegration.benchmark import refcache as RC
    import hermes_cases as HC
    refs = {r['case_id']: r for r in rcsv(os.path.join(a.expected, 'refs.csv'))}
    prices = {(r['family'], int(r['M'])): r for r in rcsv(os.path.join(a.expected, 'prices.csv'))}
    os.environ['HOI_REF_DIR'] = os.path.join(a.work, 'references'); os.environ['HOI_REF_NOBUILD'] = '1'
    rd = os.environ['HOI_REF_DIR']; pd = os.path.join(a.work, 'prices')
    if not a.dry_run:
        for sub in ('', 'csv', 'json'): os.makedirs(os.path.join(pd, sub), exist_ok=True)
        os.makedirs(rd, exist_ok=True)
    bad = []
    for c in cases:
        e = refs.get(c['case_id'])
        if e is None: bad.append(f"{c['case_id']}: no expected reference"); continue
        eq = HC.make_eq(c); p = RC.cache_path(eq)
        if not os.path.isfile(p):
            if a.dry_run: echo(f"  ref source {'present' if os.path.isfile(e['ref_path']) else 'MISSING'}: {e['ref_path']}"); continue
            if not os.path.isfile(e['ref_path']): bad.append(f"{c['case_id']}: stored reference missing {e['ref_path']}"); continue
            shutil.copyfile(e['ref_path'], p + '.tmp'); os.replace(p + '.tmp', p)
        if a.dry_run:      # the login node: install() rebuilds u0 and its sha256 is host-dependent (job 1906828 incident); the job checks it
            echo(f"  ref present in the work folder (checked by the job on the compute node): {os.path.basename(p)}"); continue
        m = RC.install(eq)
        if m is None or m.get('hash') != e['ref_id_hash']: bad.append(f"{c['case_id']}: reference hash {None if m is None else m.get('hash')} != stored {e['ref_id_hash']}")
    for fam, M in sorted({(c['family'], c['M']) for c in cases}):
        e = prices.get((fam, M)); dst = os.path.join(pd, 'csv', f'prices_{fam}_M{M}.csv')
        if e is None: bad.append(f'{fam} M {M}: no expected price table'); continue
        if not os.path.isfile(dst):
            if a.dry_run: echo(f"  price source {'present' if os.path.isfile(e['price_table']) else 'MISSING'}: {e['price_table']}"); continue
            if not os.path.isfile(e['price_table']): bad.append(f"{fam} M {M}: stored price table missing {e['price_table']}"); continue
            shutil.copyfile(e['price_table'], dst)
            js = os.path.join(os.path.dirname(os.path.dirname(e['price_table'])), 'json', os.path.basename(e['price_table'])[:-4] + '.json')
            if os.path.isfile(js): shutil.copyfile(js, os.path.join(pd, 'json', os.path.basename(js)))
        if sha(dst) != e['price_table_sha256']: bad.append(f"{fam} M {M}: price table sha {sha(dst)[:12]} != stored {e['price_table_sha256'][:12]}")
    return bad, pd


def build_tasks(a, cases, plan, pd):
    byid = {c['case_id']: c for c in cases}
    st = (a.stamp_branch, a.stamp_commit)
    g = os.path.join(a.work, 'stage1')
    toys = [dict(kind='toy', name=f'toy {k} N {n}', toy=k, N=n, out=g, dir=os.path.join(g, 'toys', f'{k}_N{n}'), work=a.work) for k, n in TOYS]
    keys = []
    for fam, M in sorted({(r['family'], int(r['M'])) for r in plan}):
        r = min((r for r in plan if r['family'] == fam and int(r['M']) == M), key=lambda r: int(r['N_t']))
        keys.append(dict(kind='keys', name=f"keys {fam} M {M} ({r['case_code']} N {r['N_t']})", case=byid[r['case_code']], N=int(r['N_t']),
                         arm='on', M=M, price_dir=pd, out=g, dir=os.path.join(g, 'keys', f"{fam}_M{M}"), work=a.work, stamp=st))
    ident = []
    if a.mode == 'campaign':
        e = json.load(open(os.path.join(a.expected, 'identity.json')))
        ident.append(dict(kind='identity', name=f"identity {e['case_id']} N {e['Nt']} (all flags off)", case=byid[e['case_id']], N=int(e['Nt']),
                          arm='off', M=byid[e['case_id']]['M'], price_dir=pd, out=g, dir=os.path.join(g, 'identity'), work=a.work, expected=e, stamp=st))
    runs = []
    for r in plan:
        for arm, pt, bud in r['_configs']:
            ser = D.series_name(pt, bud)
            if a.mode == 'campaign':      # one output folder per series (ruling 3)
                d = D.run_dir(os.path.join(a.out, ser), r['case_code'], r['N_t'], arm)
            else:
                d = os.path.join(a.out, 'runs', r['case_code'], f"Nt{int(r['N_t']):05d}__{D.ARMS[arm]}__{ser}")
            runs.append(dict(kind='run', name=f"{r['case_code']} N {r['N_t']} {D.ARMS[arm]} {ser}", case=byid[r['case_code']], N=int(r['N_t']),
                             arm=arm, piece_tol=pt, budget=bud, series=ser, M=int(r['M']), price_dir=pd, out=a.out, work=a.work, stamp=st, dir=d))
    runs.sort(key=lambda t: -(t['M'] * t['N'] * (4 if t['case']['family'] in ('F5',) else 1)))    # longest first (F5: dense Jacobian)
    return toys, keys, ident, runs


def plan_for(a, cases):
    if a.mode == 'campaign':
        rows = D.plan_rows(a.out, 'on', cases)
        for r in rows: r['_configs'] = [('on', pt, b) for pt, b in D.SERIES]       # four series, all six lock flags on
        return rows
    sel = rcsv(os.path.join(a.expected, 'piece_tol_cases.csv'))
    byid = {c['case_id']: c for c in cases}; rows = []
    for s in sel:
        c = byid[s['case_id']]
        rows.append(dict(case_code=c['case_id'], family=c['family'], M=c['M'], N_t=int(s['Nt']), why=s['why'],
                         _configs=[('off', False, 19), ('off', True, 19), ('on', False, 19), ('on', True, 19)]))
    return rows


def mem_workers(a, results, slots):
    peak = {}
    for r in results: peak[r['M']] = max(peak.get(r['M'], 0), r.get('rss_kb', 0))
    avail = None
    try:
        for ln in open('/proc/meminfo'):
            if ln.startswith('MemAvailable:'): avail = int(ln.split()[1])
    except Exception: pass
    pmax = max(peak.values()) if peak else 0
    w = slots if (not avail or not pmax) else max(1, min(slots, int(0.7 * avail / (1.5 * pmax))))
    doc = dict(peak_rss_kb_by_M=peak, mem_available_kb=avail, slots=slots, workers=w, rule='min(slots, floor(0.7 MemAvailable / (1.5 max peak)))')
    json.dump(doc, open(os.path.join(a.work, 'stage1', 'memory.json'), 'w'), indent=1)
    echo(f'memory: peak RSS by M {dict((k, round(v / 1024)) for k, v in peak.items())} MB, MemAvailable {avail and round(avail / 1024)} MB -> {w} worker(s)')
    return w


def assemble(a, tasks):
    import hl_records as R
    groups = {}
    for t in tasks:
        root = os.path.join(a.out, t['series']) if a.mode == 'campaign' else a.out
        groups.setdefault(root, []).append(t)
    rows = []
    for root, ts in groups.items():
        rr = []
        for t in ts:
            p = os.path.join(t['dir'], 'run_row.json')
            if os.path.isfile(p): rr.append(json.load(open(p)))
        os.makedirs(root, exist_ok=True)
        R.write_csv(os.path.join(root, 'runs.csv'), R.RUNS_CSV, rr)
        with open(os.path.join(root, 'README_columns.md'), 'w') as fh: fh.write(R.readme_columns_md())
        rows += rr
    if a.mode == 'campaign':
        import hl_post
        rc = hl_post.main(['--out', a.out, '--before', os.path.join(a.expected, 'before_42.csv')])
        if rc: echo('post: the pieces.csv cost sum differs from C_pieces in some series (see POST_SUMMARY.md)')
    if a.mode == 'piece_tol_check':
        out = []
        for t in tasks:
            pr = os.path.join(t['dir'], 'run_row.json')
            if not os.path.isfile(pr): continue
            rr = json.load(open(pr)); pcs = rcsv(os.path.join(t['dir'], 'pieces.csv'))
            reasons = {}
            for p in pcs:
                if p['outcome'] == 'rejected':
                    from hl_records import _piece_reason
                    k = _piece_reason(p['reason']); reasons[k] = reasons.get(k, 0) + 1
            n = len(pcs)
            out.append(dict(run=rr['run'], case_code=rr['case_code'], N=rr['N'], scheme_arm=('today' if '_control' in rr['run'] else 'lock'),
                            piece_tol=('on' if 'ptol3e-10' in rr['run'] else 'off'), status=rr['status'], status_reason=rr['status_reason'],
                            time_reached=rr['time_reached'], fallbacks=rr['steps_fell_back'], pieces=n,
                            passes_per_piece=(int(rr['passes_pieces']) / n if n else ''), piece_rejects=sum(reasons.values()),
                            piece_rejects_by_reason=json.dumps(reasons, sort_keys=True), deepest_level=rr['deepest_level'],
                            C=rr['C'], C_pieces=rr['C_pieces'], err_rel_l2=rr['err_rel_l2'], err_rel_linf=rr['err_rel_linf']))
        if out:
            with open(os.path.join(a.out, 'piece_tol_summary.csv'), 'w', newline='') as fh:
                w = csv.DictWriter(fh, list(out[0])); w.writeheader(); w.writerows(out)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('preflight', 'all'))
    ap.add_argument('--mode', choices=('campaign', 'piece_tol_check'), required=True)
    ap.add_argument('--work', required=True); ap.add_argument('--out', required=True); ap.add_argument('--log', default='')
    ap.add_argument('--job-id', default='?'); ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--expected', default=os.path.join(HERE, 'expected'))
    ap.add_argument('--deadline-h', type=float, default=0.0)
    ap.add_argument('--stamp-branch', default=''); ap.add_argument('--stamp-commit', default='')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv); a.t_start = time.time()
    echo(f'hl_job {a.mode} job {a.job_id} on {socket.gethostname()}; work {a.work}; out {a.out}; workers (slots) {a.workers}')
    if os.path.isfile(os.path.join(a.work, 'STOP.txt')):
        echo('STOP.txt exists from an earlier attempt: read it, fix, move it aside to resume'); return 2
    cases = D.all_cases()
    plan = plan_for(a, cases)
    if not a.dry_run:
        os.makedirs(a.out, exist_ok=True)
        if a.mode == 'campaign':
            for pt, b in D.SERIES:
                so = os.path.join(a.out, D.series_name(pt, b)); os.makedirs(so, exist_ok=True)
                D.write_plan(so, D.plan_rows(so, 'on', [c for c in cases if c['case_id'] in {r['case_code'] for r in plan}]))
        else:
            import hl_records as R
            R.write_csv(os.path.join(a.out, 'plan.csv'), ('case_code', 'family', 'M', 'N_t', 'why'), plan)
    need = {r['case_code'] for r in plan}
    if a.mode == 'campaign': need |= {json.load(open(os.path.join(a.expected, 'identity.json')))['case_id']}
    cs = [c for c in cases if c['case_id'] in need]
    echo(f'plan: {len(plan)} rows ({sum(len(r["_configs"]) for r in plan)} runs); {len(cs)} cells')
    bad, pd = stage0(a, cs)
    if bad:
        for b in bad: echo('  ', b)
        if not a.dry_run: stop(a, f'stage 0: {len(bad)} input problem(s): ' + '; '.join(bad[:5]))
        return 2
    toys, keys, ident, runs = build_tasks(a, cs, plan, pd)
    echo(f'stage 1: {len(toys)} toy smoke + {len(keys)} price-key dry runs + {len(ident)} identity; stage 2: {len(runs)} runs')
    if a.dry_run: echo('DRY RUN: READY'); return 0
    os.makedirs(os.path.join(a.work, 'stage1'), exist_ok=True)
    r1, f1, _ = pool_run(a, toys + keys + ident, 'stage1', a.workers, stop_on_fail=False)
    json.dump(r1, open(os.path.join(a.work, 'stage1', 'results.json'), 'w'), indent=1, default=str)
    if f1 or len(r1) != len(toys) + len(keys) + len(ident):
        stop(a, 'stage 1 failed: ' + '; '.join(f"{r['name']}: {r.get('fails') or r.get('mismatch')}" for r in r1 if not r['ok'])[:3000])
        return 2
    echo('stage 1: every gate passed (toy smoke, price keys, identity)')
    w = mem_workers(a, r1, a.workers)
    todo = [t for t in runs if not os.path.isfile(os.path.join(t['dir'], 'DONE'))]
    echo(f'stage 2: {len(runs) - len(todo)} done earlier, {len(todo)} to run')
    r2, f2, dl = pool_run(a, todo, 'stage2', w, stop_on_fail=True)
    n = assemble(a, runs)
    echo(f'assemble: {n} run rows -> {os.path.join(a.out, "runs.csv")}')
    if f2:
        stop(a, 'stage 2: a Section 10 check failed: ' + '; '.join(f"{r['name']}: {r.get('fails')}" for r in r2 if not r['ok'])[:3000]); return 1
    if dl: echo('deadline reached: resubmit the same qsub line to resume'); return 3
    echo('all done'); return 0


if __name__ == '__main__':
    sys.exit(main())
