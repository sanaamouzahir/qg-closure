"""st1_job.py -- Stage 1 (one dimension, mseas) of SPEC "experiments of Section 8, HERM Part I" (28 Dec 2026): plan -> gate ->
task pool -> post-processing.

  python -s st1_job.py preflight --out O [--ref-dir R] [--only CELLS]   checks + plan counts + wall estimate; writes nothing
  python -s st1_job.py plan      --out O ...                            O/plan.json, O/plan.csv, one task.json per task; runs nothing
  python -s st1_job.py run       --out O [--workers W] [--deadline-h H] the pool (resumable; a task with a final end.json is skipped)
  python -s st1_job.py post      --out O                                the tables + ANSWERS.md, from the files only
  python -s st1_job.py all       --out O ...                            plan (if O/plan.json is missing) + run + post

Order: the gate task first (references, new-HERM identity, price coverage); every herm / cmp task depends on it. If the gate
FAILS the job writes O/STOP.txt and exits 2 before any production run (the submit script refuses to start while STOP.txt exists).
Pool = p1_job.run_pool of the final job (one fresh process per task, at most W at once, thread pins cores / workers, memory-aware
admission, retry once, deadline), copied here with the task script name changed. Exit codes: 0 complete; 1 some task not final
(STATUS.txt); 2 a check refused to start or the gate failed; 3 deadline reached (resubmit)."""
import os, sys, json, time, csv, argparse, subprocess, hashlib, socket

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import st1_plan as P

KIND_RANK = dict(gate=0, herm=1, cmp=2)
SCHEME_RANK = {s: i for i, s in enumerate(('ARK5', 'ARK4', 'AdamsPade5', 'SBDF5', 'SBDF4'))}
FAM_RANK = dict(F3=0, F6=1, F9=2, F1=3)


def echo(*a): print(*a, flush=True)


def write_json(p, doc):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = f'{p}.tmp{os.getpid()}'
    with open(tmp, 'w') as fh: json.dump(doc, fh, indent=1, sort_keys=True)
    os.replace(tmp, p)


def sha256(p):
    h = hashlib.sha256()
    if os.name == 'nt' and not os.path.abspath(p).startswith('\\\\?\\'): p = '\\\\?\\' + os.path.abspath(p)    # laptop long paths only
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def check_prices(prices_root, needs):
    man = os.path.join(prices_root, 'PRICES_SHA256.txt'); want = {}
    for line in open(man):
        if line.strip(): h, p = line.split(None, 1); want[p.strip()] = h
    bad = []
    for fam, M in sorted(needs):
        for e in ('csv', 'json'):
            rel = f'recost/{e}/prices_{fam}_M{int(M)}.{e}'; p = os.path.join(prices_root, rel)
            if not os.path.isfile(p): bad.append(f'missing {rel}')
            elif want.get(rel) != sha256(p): bad.append(f'sha256 differs {rel}')
    return bad


def check_refs(ref_dir, cells):
    """every reference file of the plan exists in the stored folder (read only: os.path.isfile)"""
    from HighOrderIntegration.benchmark import refcache as RC
    import hermes_cases as HC
    old = os.environ.get('HOI_REF_DIR'); os.environ['HOI_REF_DIR'] = ref_dir; miss = []
    try:
        for c in cells:
            p = RC.cache_path(HC.make_eq(c['case']))
            if not os.path.isfile(p): miss.append(p)
    finally:
        if old is None: os.environ.pop('HOI_REF_DIR', None)
        else: os.environ['HOI_REF_DIR'] = old
    return miss


# ------------------------------------------------------------------------------------------------ plan
def build_plan(out, ref_dir, only=None, smoke=None):
    """smoke = (N1, N2): LAPTOP SMOKE TEST ONLY: every ladder cut to these two N, no doubling (the submit script never sets it)"""
    cells = P.cells()
    if only: cells = [c for c in cells if c['cell'] in only or c['key'] in only or f"{c['key']}__M{c['M']}" in only]
    pdir = os.path.join(HERE, 'prices', 'recost'); cmps = list(P.comparators())
    td = lambda tid: os.path.join(out, 'tasks', tid)
    T = []; add = lambda **t: T.append(t)
    gid = 'gate'
    gcells = [dict(cell=c['cell'], cell_short=f"{c['key']}__M{c['M']}", family=c['family'], M=c['M'], case=c['case'],
                   herm_N=P.herm_N(c)) for c in cells]
    add(id=gid, kind='gate', cell='all', family='all', M=P.GATE_M, cells=gcells, comparators=cmps, price_dir=pdir,
        expected_refs=os.environ.get('S8_EXPECTED_REFS') or os.path.join(HERE, 'reused', 'expected_refs.json'), deps=[])   # override: laptop smoke only
    gfile = os.path.join(td(gid), 'end.json')
    for c in cells:
        cid = c['cell']; fam, M = c['family'], c['M']; case = c['case']; Ns = P.herm_N(c)
        if smoke: Ns = [n for n in Ns if n in smoke]
        for r in P.P1.herm_rungs(c):
            if smoke and r['N'] not in smoke: continue
            add(id=P.task_id('herm', cid, f"N{r['N']:05d}"), kind='herm', cell=cid, family=fam, M=M, case=case, N=r['N'], rung=r['rung'],
                dt_target=r.get('dt_target'), piece_tol=P.P1.PIECE_TOL[c['key']], series=P.P1.series_of(c['key']), price_dir=pdir,
                gate_file=gfile, deps=[gid])
        for sch in cmps:
            add(id=P.task_id('cmp', cid, sch), kind='cmp', cell=cid, family=fam, M=M, case=case, scheme=sch, herm_N=Ns,
                cmp_root=os.path.join(out, 'cmp'), run_wall_cap_s=P.RUN_WALL_CAP_S, unit_budget_h=P.UNIT_BUDGET_H, price_dir=pdir,
                gate_file=gfile, deps=[gid], no_doubling=bool(smoke))
    for t in T:
        t['dir'] = td(t['id']); t['mem_mb'] = P.mem_guess_mb(t['kind'], t['M']); t['ref_dir'] = ref_dir
    plan = dict(spec='SPEC experiments of Section 8, HERM Part I (28 Dec 2026), Section 4; new HERM(3,1) + start-up (Sanaa 28 Dec)',
                cells=[dict(cell=c['cell'], key=c['key'], M=c['M'], T_f=c['T_f'], herm_N=P.herm_N(c),
                            series=P.P1.series_of(c['key'])) for c in cells],
                comparators=cmps, reused=list(P.REUSED), herm=P.HERM, ref_dir=ref_dir, only=sorted(only or []),
                with_ark5=os.environ.get('S8_WITH_ARK5', '') == '1', smoke=list(smoke) if smoke else None, n_tasks=len(T), counts=counts(T), tasks=[t['id'] for t in T])
    return plan, T


def counts(T):
    out = {}
    for t in T: out[t['kind']] = out.get(t['kind'], 0) + 1
    return out


def write_plan(out, plan, T):
    for t in T:
        p = os.path.join(t['dir'], 'task.json')
        if os.path.isfile(p):
            old = json.load(open(p)); skip = ('threads', 'deadline_epoch')
            norm = lambda d: json.loads(json.dumps({k: v for k, v in d.items() if k not in skip}, sort_keys=True))
            if norm(old) != norm(t): raise SystemExit(f'task {t["id"]}: the existing task.json differs from the new plan: refused')
        else: write_json(p, t)
    pp = os.path.join(out, 'plan.json')
    if os.path.isfile(pp):
        prev = json.load(open(pp))
        if prev['tasks'] != plan['tasks']: raise SystemExit('plan.json of this folder has other tasks (another package / switch): refused')
    write_json(pp, plan)
    with open(os.path.join(out, 'plan.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['task', 'kind', 'cell', 'family', 'M', 'N', 'rung', 'scheme', 'herm_N', 'deps', 'folder'])
        for t in T: w.writerow([t['id'], t['kind'], t['cell'], t['family'], t['M'], t.get('N', ''), t.get('rung', ''), t.get('scheme', ''),
                                ' '.join(str(n) for n in t.get('herm_N', [])) if t['kind'] == 'cmp' else '', ' '.join(t['deps']),
                                os.path.relpath(t['dir'], out)])


def load_tasks(out):
    plan = json.load(open(os.path.join(out, 'plan.json')))
    return plan, [json.load(open(os.path.join(out, 'tasks', tid, 'task.json'))) for tid in plan['tasks']]


# ------------------------------------------------------------------------------------------------ the pool (p1_job.run_pool)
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
    return (KIND_RANK.get(t['kind'], 9), -int(t['M']), FAM_RANK.get(t['family'], 9), SCHEME_RANK.get(t.get('scheme', ''), 9), t.get('N', 0))


def run_pool(out, T, workers, slots, deadline, mem_frac=0.7, python=None, max_attempts=2, poll_s=2.0, stop_check=None):
    py = python or sys.executable
    threads = max(1, slots // max(workers, 1))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               PYTHONDONTWRITEBYTECODE='1')
    avail0 = mem_available_mb(); budget = mem_frac * avail0 if avail0 else None
    echo(f'pool: {len(T)} tasks, {workers} workers, {threads} thread(s) each, memory budget '
         f'{"%.0f MB" % budget if budget else "unknown (no /proc/meminfo)"}')
    byid = {t['id']: t for t in T}; measured = {}; attempts = {}
    for t in T:
        e = end_of(t)
        if e and e.get('rss_peak_mb'): _measure(measured, t, e)
    todo = [t for t in T if not final(t)]
    echo(f'pool: {len(T) - len(todo)} task(s) already final (skipped), {len(todo)} to run')
    running = {}; log = open(os.path.join(out, 'pool_log.csv'), 'a'); lw = csv.writer(log); dead_note = False; stopped = None
    while todo or running:
        for tid, (pr, t0, need, fh) in list(running.items()):
            if pr.poll() is None: continue
            fh.close(); del running[tid]; t = byid[tid]; e = end_of(t) or {}
            if e.get('rss_peak_mb'): _measure(measured, t, e)
            lw.writerow([time.strftime('%Y-%m-%dT%H:%M:%S'), tid, 'end', pr.returncode, e.get('status'), e.get('final'), round(time.time() - t0, 1),
                         e.get('rss_peak_mb'), need]); log.flush()
            echo(f'  end   {tid}  rc {pr.returncode}  {e.get("status")}  final={e.get("final")}  {time.time() - t0:.0f} s  rss {e.get("rss_peak_mb")} MB')
            if not e.get('final'): attempts[tid] = attempts.get(tid, 0) + 1
            if e.get('final') or attempts.get(tid, 0) >= max_attempts: todo = [x for x in todo if x['id'] != tid]
        if stop_check is not None and stopped is None:
            stopped = stop_check()
            if stopped: echo(f'pool: STOP ({stopped}); no new task starts'); todo = []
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
            t2 = dict(t, threads=threads, deadline_epoch=deadline)
            write_json(os.path.join(t['dir'], 'task.json'), t2)
            fh = open(os.path.join(t['dir'], 'log.txt'), 'a')
            pr = subprocess.Popen([py, '-s', os.path.join(HERE, 'st1_task.py'), os.path.join(t['dir'], 'task.json')], env=env,
                                  stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
            running[t['id']] = (pr, time.time(), need, fh); used += need
            lw.writerow([time.strftime('%Y-%m-%dT%H:%M:%S'), t['id'], 'start', '', '', '', '', '', round(need)]); log.flush()
            echo(f'  start {t["id"]}  (est {need:.0f} MB, {len(running)} running)')
            if not fits: break
        if not ready and not running and todo: break
        time.sleep(poll_s)
    log.close()
    return [t['id'] for t in T if not final(t)], stopped


def _cls(t): return (t['kind'], t['family'], int(t['M']))
def _measure(measured, t, e):
    k = _cls(t); measured[k] = max(measured.get(k, 0.0), float(e['rss_peak_mb']))
def _need(measured, t):
    k = _cls(t); return 1.5 * measured[k] if k in measured else float(t['mem_mb'])


def provenance(out, folder):
    pdir = os.path.join(out, 'provenance'); os.makedirs(pdir, exist_ok=True); rows = []
    for root, _d, files in os.walk(folder):
        if '__pycache__' in root: continue
        for f in sorted(files):
            p = os.path.join(root, f); rows.append((sha256(p), os.path.relpath(p, folder).replace(os.sep, '/')))
    rows.sort(key=lambda r: r[1])
    with open(os.path.join(pdir, f'deployed_files_sha256_{time.strftime("%Y%m%d_%H%M%S")}.txt'), 'w') as fh:
        for h, p in rows: fh.write(f'{h}  {p}\n')
    stamp = dict(node=socket.gethostname(), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), python=sys.version, n_files=len(rows),
                 env={k: os.environ.get(k) for k in ('HOI_BACKEND', 'PYTHONPATH', 'NSLOTS', 'JOB_ID', 'S8_WITH_ARK5')})
    try:
        import numpy, scipy; stamp.update(numpy=numpy.__version__, scipy=scipy.__version__)
    except ImportError: pass
    write_json(os.path.join(pdir, 'stamp_latest.json'), stamp)


def gate_stop(out):
    def chk():
        e = end_of(dict(dir=os.path.join(out, 'tasks', 'gate')))
        if e and e.get('final') and e.get('verdict') != 'PASS':
            msg = 'GATE FAILED (no production run started):\n' + '\n'.join(e.get('why') or []) + '\n'
            open(os.path.join(out, 'STOP.txt'), 'w').write(msg); return 'gate failed'
        return None
    return chk


# ------------------------------------------------------------------------------------------------ wall estimate
def wall_estimate(T):
    import st1_post as SP
    return SP.estimate(T)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('preflight', 'plan', 'run', 'post', 'all'))
    ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--deadline-h', type=float, default=None); ap.add_argument('--only', default='')
    ap.add_argument('--ref-dir', default=os.environ.get('S8_REF_DIR', '')); ap.add_argument('--mem-frac', type=float, default=0.7)
    ap.add_argument('--kinds', default=''); ap.add_argument('--smoke', default='', help='N1,N2: laptop smoke test only')
    a = ap.parse_args(argv)
    t_start = time.time(); out = os.path.abspath(a.out); only = {x for x in a.only.split(',') if x}
    slots = int(os.environ.get('NSLOTS', '0') or 0) or (os.cpu_count() or 1); workers = a.workers or slots
    if os.environ.get('HOI_BACKEND') != 'banded': raise SystemExit('HOI_BACKEND must be banded (the submit script sets it)')
    P.P1._mods()
    if a.stage in ('preflight', 'plan', 'all'):
        if not a.ref_dir: raise SystemExit('--ref-dir (the final job references folder) is required')
        smoke = tuple(int(x) for x in a.smoke.split(',')) if a.smoke else None
        plan, T = build_plan(out, os.path.abspath(a.ref_dir), only=only, smoke=smoke)
        bad = check_prices(os.path.join(HERE, 'prices'), {(t['family'], t['M']) for t in T if t['kind'] != 'gate'})
        miss = check_refs(a.ref_dir, [c for c in P.cells() if not only or c['cell'] in only or c['key'] in only or f"{c['key']}__M{c['M']}" in only])
        echo(f'plan: {plan["n_tasks"]} tasks {json.dumps(plan["counts"], sort_keys=True)}; comparators {plan["comparators"]}'
             f'{" (ARK5 ON)" if plan["with_ark5"] else " (ARK5 off: failed the Stage 0 heat slope; S8_WITH_ARK5=1 adds it)"}')
        echo(f'price tables: {"OK" if not bad else bad}; stored references in {a.ref_dir}: {"OK (all present)" if not miss else "MISSING " + str(miss)}')
        for c in plan['cells']: echo(f"  {c['cell']:30s} T_f {c['T_f']:g}  {c['series']}  HERM N {c['herm_N']}")
        try:
            est = wall_estimate(T)
            echo(f"wall estimate: {est['cpu_h']:.1f} CPU-h ({est['runs']} runs: HERM {est['herm_runs']}, comparators {est['cmp_runs']}); "
                 f"on {workers} workers >= {est['cpu_h'] / workers:.1f} h; longest unit {est['longest_unit_h']:.1f} h ({est['longest_unit']}); "
                 f"disk ~{est['disk_gb']:.1f} GB")
            u = est['upper']
            echo(f"  upper bound (every unit doubles to 2^20, 3600 s run guard): {u['cpu_h']:.1f} CPU-h, {u['runs']} runs, "
                 f">= {u['cpu_h'] / workers:.1f} h on {workers} workers, longest unit {u['longest_unit_h']:.1f} h ({u['longest_unit']})")
        except Exception as e: echo(f'wall estimate: {type(e).__name__}: {e}')
        if bad or miss: echo('PREFLIGHT FAILED'); return 2
        if a.stage == 'preflight': echo('PREFLIGHT OK (nothing written)'); return 0
        os.makedirs(out, exist_ok=True); write_plan(out, plan, T)
        if a.stage == 'plan': return 0
    if a.stage in ('run', 'all'):
        if os.path.isfile(os.path.join(out, 'STOP.txt')): echo('STOP.txt exists: refused'); return 2
        provenance(out, HERE)
        plan, T = load_tasks(out)
        if a.kinds: T = [t for t in T if t['kind'] in a.kinds.split(',')]
        deadline = t_start + 3600.0 * a.deadline_h if a.deadline_h else None
        left, stopped = run_pool(out, T, workers, slots, deadline, mem_frac=a.mem_frac, stop_check=gate_stop(out))
        if stopped:
            echo(open(os.path.join(out, 'STOP.txt')).read()); return 2
        import st1_post as SP
        SP.post(out, HERE)
        if left:
            dead = deadline is not None and time.time() > deadline
            msg = f'{len(left)} task(s) not final: ' + ' '.join(left[:40])
            open(os.path.join(out, 'STATUS.txt'), 'w').write(('DEADLINE: resubmit to continue\n' if dead else 'BLOCKED / FAILED\n') + msg + '\n')
            echo(msg); return 3 if dead else 1
        open(os.path.join(out, 'STATUS.txt'), 'w').write('COMPLETE: every task final; tables written\n')
        return 0
    if a.stage == 'post':
        import st1_post as SP
        SP.post(out, HERE); return 0


if __name__ == '__main__':
    sys.exit(main())
