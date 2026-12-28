"""ts_job.py -- the Part I theory-check sweep, Part A (spec HERM_partI_theory_checks_spec_20261228): plan -> task pool -> post.

  python -s ts_job.py preflight --out O [--workers W]     package / price / plan checks + counts + the wall estimate; writes nothing
  python -s ts_job.py plan      --out O                   O/plan.json + O/plan.csv + one task.json per task; runs nothing
  python -s ts_job.py run       --out O [--workers W] [--deadline-h H]   the task pool (resumable: a final end.json is skipped)
  python -s ts_job.py post      --out O [--paper-csv P]   ts_post: sweep_runs.csv, threshold.csv, rate_vs_number.csv, checks, ANSWERS.md
  python -s ts_job.py all       --out O ...               plan (only if O/plan.json is missing) + run + post

The pool is the Part I job's (p1_job.run_pool), restated here for this job's task script: every task is ONE fresh process
(python -s ts_task.py task.json); at most W at once (default NSLOTS); thread pins OMP / MKL / OPENBLAS = max(1, NSLOTS // W),
asserted by every task; memory-aware admission (sum of running estimates + own <= mem_frac x MemAvailable at start, and the live
MemAvailable covers it; estimates replaced by 1.5 x the measured peak of the same (kind, M)). Order: references -> b2 -> HERM
(longest estimated wall first). A failed task is retried once per job run. Deadline (--deadline-h): no task starts after it;
exit 3 = resubmit to continue. Exit 0 = every task final and post-processed; 1 = some task not final (STATUS.txt)."""
import os, sys, json, time, csv, argparse, subprocess, hashlib, socket

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import ts_plan as P

KIND_RANK = dict(ref=0, b2=1, herm=2)


def echo(*a):
    print(*a, flush=True)


def write_json(p, doc):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = f'{p}.tmp{os.getpid()}'
    with open(tmp, 'w') as fh: json.dump(doc, fh, indent=1, sort_keys=True)
    os.replace(tmp, p)


def sha256(p):
    h = hashlib.sha256()
    if os.name == 'nt' and not p.startswith('\\\\?\\'): p = '\\\\?\\' + os.path.abspath(p)     # laptop tests only: long paths
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def price_dir():
    return os.path.join(HERE, 'prices', 'recost')


def check_prices():
    """the recost (F3, M) tables present and equal to prices/PRICES_SHA256.txt (= the Part I job's sha list, F3 rows)"""
    root = os.path.join(HERE, 'prices'); want = {}
    for line in open(os.path.join(root, 'PRICES_SHA256.txt')):
        if line.strip(): h, p = line.split(None, 1); want[p.strip()] = h
    bad = []
    for M in P.MS:
        for ext in ('csv', 'json'):
            rel = f'recost/{ext}/prices_{P.FAMILY}_M{M}.{ext}'; p = os.path.join(root, rel)
            if not os.path.isfile(p): bad.append(f'missing {rel}')
            elif want.get(rel) != sha256(p): bad.append(f'sha256 differs {rel}')
    return bad


# ------------------------------------------------------------------------------------------------ plan
def build_plan(out):
    cs = P.cells(); T = []
    td = lambda tid: os.path.join(out, 'tasks', tid)
    for c in cs:
        cid = c['cell']; M = c['M']
        rid = P.task_id('ref', cid)
        meta = dict(u0=c['u0'], kappa0=c['kappa0'], amp_factor=c['amp_factor'], amp=c['amp'], u_max=c['u_max'], M=M)
        T.append(dict(id=rid, kind='ref', cell=cid, case=c['case'], deps=[], est_wall_s=P.REF_WALL_S[M], **meta))
        T.append(dict(id=P.task_id('b2', cid), kind='b2', cell=cid, case=c['case'], deps=[rid], est_wall_s=10.0, **meta))
        for r in c['runs']:
            T.append(dict(id=P.herm_tid(cid, r), kind='herm', cell=cid, case=c['case'], deps=([rid] if r['run'] else []),
                          N=r['N'], dt=r['dt'], dt_target=r['dt_target'], number=r['number'], number_index=r['i'],
                          number_actual=r['number_actual'], exit=r['exit'], run=r['run'], duplicate_of_number=r['duplicate_of_number'],
                          series=P.SERIES, price_dir=price_dir(),
                          est_wall_s=(P.wall_guess_s(M, r['N'], r['number'], r['exit']) if r['run'] else 0.1), **meta))
    for t in T:
        t['dir'] = td(t['id']); t['mem_mb'] = P.mem_guess_mb(t['kind'], t['M'])
    cnt = {}
    for t in T: cnt[t['kind']] = cnt.get(t['kind'], 0) + 1
    herm = [t for t in T if t['kind'] == 'herm']
    per = {}
    for t in herm:
        k = (t['u0'], t['kappa0'], t['amp_factor'], t['M'], t['exit']); per[k] = per.get(k, 0) + 1
    plan = dict(spec='HERM_partI_theory_checks_spec_20261228/SPEC_AS_PASTED.md, Part A (binding, unedited)', key=P.KEY,
                series=P.SERIES, T_f=P.T_F, numbers=list(P.NUMBERS), u0=list(P.U0), kappa0=list(P.KAPPA0), amp_factors=list(P.AMP_FACTORS),
                M=list(P.MS), exits=list(P.EXITS), nmin=P.NMIN, n_tasks=len(T), counts=cnt,
                herm_runs_planned=len(herm), herm_runs_to_run=sum(1 for t in herm if t['run']),
                herm_not_run_N_below_4=sum(1 for t in herm if not t['run']),
                herm_duplicates=sum(1 for t in herm if t['run'] and t['duplicate_of_number'] is not None),
                counts_per_cell_exit=sorted(set(per.values())), tasks=[t['id'] for t in T])
    return plan, T


def plan_problems(plan, T):
    """the A4 count rule on the plan + unique reference files"""
    bad = []
    if plan['herm_runs_planned'] != 1792: bad.append(f"HERM runs planned {plan['herm_runs_planned']} != 1792")
    if plan['counts'].get('ref') != 64: bad.append(f"references {plan['counts'].get('ref')} != 64")
    if plan['counts_per_cell_exit'] != [14]: bad.append(f"runs per (u0, kappa0, amp, M, exit) {plan['counts_per_cell_exit']} != [14]")
    try:
        import hermes_cases as HC
        from HighOrderIntegration.benchmark import refcache as RC
        paths = [RC.cache_path(HC.make_eq(t['case'])) for t in T if t['kind'] == 'ref']
        if len(set(paths)) != len(paths): bad.append('two cells share a reference file name')
        for t in T:
            if t['kind'] != 'ref': continue
            eq = HC.make_eq(t['case'])
            if (eq.mean, eq.amp, eq.k0, int(eq.M), float(eq.T)) != (t['u0'], t['amp'], t['kappa0'], t['M'], P.T_F) or eq.case != 'sindecay' \
                    or eq.n_exp != 0.0 or eq.conv != 'upw5':
                bad.append(f"{t['cell']}: equation parameters differ from the plan"); break
    except Exception as e: bad.append(f'reference / equation check: {type(e).__name__}: {e}')
    return bad


def write_plan(out, plan, T):
    for t in T:
        p = os.path.join(t['dir'], 'task.json')
        if os.path.isfile(p):
            old = json.load(open(p)); skip = ('threads', 'deadline_epoch')
            norm = lambda d: json.loads(json.dumps({k: v for k, v in d.items() if k not in skip}, sort_keys=True))
            if norm(old) != norm(t): raise SystemExit(f'task {t["id"]}: the existing task.json differs from the new plan: refused')
        else: write_json(p, t)
    write_json(os.path.join(out, 'plan.json'), plan)
    with open(os.path.join(out, 'plan.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['task', 'kind', 'u0', 'kappa0', 'amp_factor', 'amp', 'u_max', 'M', 'number', 'N', 'dt', 'number_actual', 'exit',
                    'run', 'duplicate_of_number', 'est_wall_s', 'deps', 'folder'])
        for t in T:
            w.writerow([t['id'], t['kind'], t['u0'], t['kappa0'], t['amp_factor'], t['amp'], t['u_max'], t['M'], t.get('number', ''),
                        t.get('N', ''), t.get('dt', ''), t.get('number_actual', ''), t.get('exit', ''), t.get('run', ''),
                        t.get('duplicate_of_number', '') if t.get('duplicate_of_number') is not None else '',
                        round(t['est_wall_s'], 1), ' '.join(t['deps']), os.path.relpath(t['dir'], out)])


def load_tasks(out):
    plan = json.load(open(os.path.join(out, 'plan.json')))
    return plan, [json.load(open(os.path.join(out, 'tasks', tid, 'task.json'))) for tid in plan['tasks']]


def estimate(T, workers):
    cpu = sum(t['est_wall_s'] for t in T)
    longest = max(t['est_wall_s'] for t in T)
    by = {}
    for t in T: by[t['kind']] = by.get(t['kind'], 0.0) + t['est_wall_s']
    return dict(cpu_h=cpu / 3600.0, wall_h_lower=max(cpu / workers, longest) / 3600.0, longest_task_s=longest,
                cpu_h_by_kind={k: v / 3600.0 for k, v in by.items()})


# ------------------------------------------------------------------------------------------------ the pool (= p1_job.run_pool)
def mem_available_mb():
    try:
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable:'): return int(line.split()[1]) / 1024.0
    except OSError: pass
    return None


def end_of(t):
    p = os.path.join(t['dir'], 'end.json')
    if not os.path.isfile(p): return None
    try: return json.load(open(p))
    except ValueError: return None


def final(t):
    e = end_of(t); return bool(e and e.get('final'))


def prio(t):
    return (KIND_RANK.get(t['kind'], 9), -float(t['est_wall_s']), -int(t['M']))


def run_pool(out, T, workers, slots, deadline, mem_frac=0.7, python=None, max_attempts=2, poll_s=1.0):
    py = python or sys.executable
    threads = max(1, slots // max(workers, 1))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               HOI_REF_DIR=os.path.join(out, 'references'), PYTHONDONTWRITEBYTECODE='1')
    os.makedirs(os.path.join(out, 'references'), exist_ok=True)
    avail0 = mem_available_mb(); budget = mem_frac * avail0 if avail0 else None
    echo(f'pool: {len(T)} tasks, {workers} workers, {threads} thread(s) each, memory budget '
         f'{"%.0f MB (%.2f x MemAvailable %.0f MB)" % (budget, mem_frac, avail0) if budget else "unknown (no /proc/meminfo)"}')
    byid = {t['id']: t for t in T}; measured = {}; attempts = {}
    for t in T:
        e = end_of(t)
        if e and e.get('rss_peak_mb'): _measure(measured, t, e)
    todo = [t for t in T if not final(t)]
    echo(f'pool: {len(T) - len(todo)} task(s) already final (skipped), {len(todo)} to run')
    running = {}; log = open(os.path.join(out, 'pool_log.csv'), 'a'); lw = csv.writer(log); dead_note = False
    while todo or running:
        for tid, (pr, t0, need, fh) in list(running.items()):
            if pr.poll() is None: continue
            fh.close(); del running[tid]; t = byid[tid]; e = end_of(t) or {}
            if e.get('rss_peak_mb'): _measure(measured, t, e)
            lw.writerow([time.strftime('%Y-%m-%dT%H:%M:%S'), tid, 'end', pr.returncode, e.get('status'), e.get('final'),
                         round(time.time() - t0, 1), e.get('rss_peak_mb'), need]); log.flush()
            echo(f'  end   {tid}  rc {pr.returncode}  {e.get("status")}  final={e.get("final")}  {time.time() - t0:.0f} s  rss {e.get("rss_peak_mb")} MB')
            if not e.get('final'): attempts[tid] = attempts.get(tid, 0) + 1
            if e.get('final') or attempts.get(tid, 0) >= max_attempts: todo = [x for x in todo if x['id'] != tid]
        if deadline is not None and time.time() > deadline:
            if not dead_note: echo('pool: deadline reached, no new task starts'); dead_note = True
            if not running: break
            time.sleep(poll_s); continue
        ready = [t for t in todo if t['id'] not in running and all(final(byid[d]) for d in t['deps'] if d in byid)]
        blocked = [t for t in todo if t['id'] not in running and any(d in byid and not final(byid[d]) and attempts.get(d, 0) >= max_attempts
                                                                     for d in t['deps'])]
        for t in blocked: todo = [x for x in todo if x['id'] != t['id']]
        ready.sort(key=prio)
        used = sum(n for (_p, _t, n, _f) in running.values())
        for t in ready:
            if len(running) >= workers: break
            need = _need(measured, t); live = mem_available_mb()
            fits = (budget is None or used + need <= budget) and (live is None or need <= mem_frac * live)
            if not fits and running: continue
            if not fits: echo(f'  note  {t["id"]}: estimate {need:.0f} MB exceeds the budget; started ALONE')
            write_json(os.path.join(t['dir'], 'task.json'), dict(t, threads=threads, deadline_epoch=deadline))
            fh = open(os.path.join(t['dir'], 'log.txt'), 'a')
            pr = subprocess.Popen([py, '-s', os.path.join(HERE, 'ts_task.py'), os.path.join(t['dir'], 'task.json')], env=env,
                                  stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
            running[t['id']] = (pr, time.time(), need, fh); used += need
            lw.writerow([time.strftime('%Y-%m-%dT%H:%M:%S'), t['id'], 'start', '', '', '', '', '', round(need)]); log.flush()
            echo(f'  start {t["id"]}  (est {need:.0f} MB, {t["est_wall_s"]:.0f} s, {len(running)} running)')
            if not fits: break
        if not ready and not running and todo: break
        time.sleep(poll_s)
    log.close()
    return [t['id'] for t in T if not final(t)]


def _cls(t): return (t['kind'], int(t['M']))
def _measure(measured, t, e):
    k = _cls(t); measured[k] = max(measured.get(k, 0.0), float(e['rss_peak_mb']))
def _need(measured, t):
    k = _cls(t); return 1.5 * measured[k] if k in measured else float(t['mem_mb'])


def provenance(out):
    pdir = os.path.join(out, 'provenance'); os.makedirs(pdir, exist_ok=True)
    rows = []
    for root, _d, files in os.walk(HERE):
        if '__pycache__' in root: continue
        for f in sorted(files):
            p = os.path.join(root, f); rows.append((sha256(p), os.path.relpath(p, HERE).replace(os.sep, '/')))
    rows.sort(key=lambda r: r[1])
    with open(os.path.join(pdir, f'deployed_files_sha256_{time.strftime("%Y%m%d_%H%M%S")}.txt'), 'w') as fh:
        for h, p in rows: fh.write(f'{h}  {p}\n')
    import HighOrderIntegration as HOI
    pk = os.path.dirname(os.path.dirname(os.path.abspath(HOI.__file__)))
    stamp = dict(node=socket.gethostname(), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), package=pk,
                 commit=open(os.path.join(pk, 'COMMIT')).read().strip() if os.path.isfile(os.path.join(pk, 'COMMIT')) else '',
                 python=sys.version, n_files=len(rows), env={k: os.environ.get(k) for k in ('HOI_BACKEND', 'HOI_EXPECT_BACKEND', 'PYTHONPATH', 'NSLOTS', 'JOB_ID')})
    try:
        import numpy, scipy; stamp.update(numpy=numpy.__version__, scipy=scipy.__version__)
    except ImportError: pass
    write_json(os.path.join(pdir, 'stamp_latest.json'), stamp)


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('preflight', 'plan', 'run', 'post', 'all'))
    ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--deadline-h', type=float, default=None); ap.add_argument('--mem-frac', type=float, default=0.7)
    ap.add_argument('--only', default='', help='comma list of task ids (tests); the plan files keep every task')
    ap.add_argument('--paper-csv', default=os.environ.get('TS_PAPER_CSV', ''))
    a = ap.parse_args(argv)
    t_start = time.time(); out = os.path.abspath(a.out)
    slots = int(os.environ.get('NSLOTS', '0') or 0) or (os.cpu_count() or 1)
    workers = a.workers or slots
    if os.environ.get('HOI_BACKEND') != 'banded': raise SystemExit('HOI_BACKEND must be banded (the submit script sets it)')
    P._mods()
    if a.stage in ('preflight', 'plan', 'all'):
        plan, T = build_plan(out)
        bad = check_prices() + plan_problems(plan, T)
        est = estimate([t for t in T], workers)
        echo(f"plan: {plan['n_tasks']} tasks {json.dumps(plan['counts'], sort_keys=True)}; HERM planned {plan['herm_runs_planned']}, "
             f"to run {plan['herm_runs_to_run']}, not run (N < {P.NMIN}) {plan['herm_not_run_N_below_4']}, duplicate N {plan['herm_duplicates']}; "
             f"runs per (u0, kappa0, amp, M, exit) {plan['counts_per_cell_exit']}")
        echo(f"estimate: {est['cpu_h']:.1f} CPU-h ({json.dumps({k: round(v, 2) for k, v in est['cpu_h_by_kind'].items()})}), "
             f"wall >= {est['wall_h_lower']:.2f} h on {workers} workers, longest task {est['longest_task_s']:.0f} s")
        try:
            import scipy; echo(f'scipy {scipy.__version__} (the Part I job ran on 1.13.1; Burgers runs use banded direct solves, no GMRES)')
        except Exception as e: echo(f'scipy: {e}')
        if bad: echo('PREFLIGHT FAILED: ' + ' | '.join(bad)); return 2
        if a.stage == 'preflight': echo('PREFLIGHT OK (nothing written)'); return 0
        if not os.path.isfile(os.path.join(out, 'plan.json')) or a.stage == 'plan':
            os.makedirs(out, exist_ok=True); write_plan(out, plan, T)
        if a.stage == 'plan': return 0
    if a.stage in ('run', 'all'):
        provenance(out)
        plan, T = load_tasks(out)
        if a.only: T = [t for t in T if t['id'] in set(a.only.split(','))]
        deadline = t_start + 3600.0 * a.deadline_h if a.deadline_h else None
        left = run_pool(out, T, workers, slots, deadline, mem_frac=a.mem_frac)
        import ts_post
        ts_post.post(out, paper_csv=a.paper_csv or None)
        if left:
            dead = deadline is not None and time.time() > deadline
            msg = f'{len(left)} task(s) not final: ' + ' '.join(left[:40])
            open(os.path.join(out, 'STATUS.txt'), 'w').write(('DEADLINE: resubmit to continue\n' if dead else 'NOT FINAL / FAILED\n') + msg + '\n')
            echo(msg); return 3 if dead else 1
        open(os.path.join(out, 'STATUS.txt'), 'w').write('COMPLETE: every task final; tables written\n')
        return 0
    if a.stage == 'post':
        import ts_post
        ts_post.post(out, paper_csv=a.paper_csv or None); return 0


if __name__ == '__main__':
    sys.exit(main())
