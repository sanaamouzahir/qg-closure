"""p1_job.py -- the 1-D Part I job (spec docs/SPEC_1D_PARTI_RUNS_20261223.md): plan -> task pool -> assemble.

  python -s p1_job.py plan     --out O [--b1] [--only CELLS]       write O/plan.json + O/plan.csv + one task.json per task; runs nothing
  python -s p1_job.py run      --out O [--workers W] [--deadline-h H]   the task pool (resumable: a task with a final end.json is skipped)
  python -s p1_job.py assemble --out O                             all_runs.csv, equal_error.csv and the side tables, from the files
  python -s p1_job.py all      --out O ...                         plan (only if O/plan.json is missing) + run + assemble
  python -s p1_job.py preflight --out O ...                        package / prices / env checks + the plan counts; writes nothing

Task pool: every task is ONE fresh process (python -s p1_task.py task.json); at most W at once (default NSLOTS); thread pins
OMP / MKL / OPENBLAS = max(1, NSLOTS // W) set here and asserted by every task. Admission is memory-aware: a task starts only when
(a) the sum of the running tasks' memory estimates plus its own stays under mem_frac x MemAvailable at job start, and (b) the live
MemAvailable still covers its estimate; estimates are first guesses (p1_plan.mem_guess_mb) replaced by 1.5 x the largest measured
peak of the same (kind, family, M) as soon as one has finished. A task that does not fit even alone is started alone (logged).
Order: references -> evolution gate -> B2 -> identity -> HERM -> comparators (longest first) -> B1. A task runs only when its
dependencies have a final end.json. A failed task (non-final end.json) is retried once per job run, then left for the resubmit.
Deadline (--deadline-h, measured from the job start): no task starts after it; comparator units stop at their next run; exit 3
= resubmit to continue. Exit 0 = every task final and assembled. Exit 1 = some task blocked (its dependency failed): see STATUS.txt."""
import os, sys, json, time, csv, argparse, subprocess, hashlib, socket, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import p1_plan as P

KIND_RANK = dict(ref=0, gate=1, b2=2, ident_herm=3, ident_cmp=3, herm=4, cmp=5, b1ref=6, b1=7)
SCHEME_RANK = {s: i for i, s in enumerate(('SDIRK3', 'ROS3P', 'ARK3-NI', 'EXPRB43', 'SSPRK3', 'ETDRK4', 'ARK3', 'BDF4'))}
FAM_RANK = dict(F5=0, F3=1, F6=2, F1=3, F9=4)
STORED_REF_DIR_DEFAULT = ('/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/data/comparators/testing/'
                          'csv/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators/raw_runs_and_work/run_2026-11-03_2217_rules_g7_20261024_halves/references')


def echo(*a):
    print(*a, flush=True)


def write_json(p, doc):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = f'{p}.tmp{os.getpid()}'
    with open(tmp, 'w') as fh: json.dump(doc, fh, indent=1, sort_keys=True)
    os.replace(tmp, p)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ prices
def price_dirs(prices_root):
    return dict(recost=os.path.join(prices_root, 'recost'), stored=os.path.join(prices_root, 'stored'))


def check_prices(prices_root, needs):
    """every (family, M) table of needs present in both bases and equal to its sha256 in prices/PRICES_SHA256.txt"""
    man = os.path.join(prices_root, 'PRICES_SHA256.txt'); want = {}
    for line in open(man):
        if line.strip(): h, p = line.split(None, 1); want[p.strip()] = h
    bad = []
    for base in ('recost', 'stored'):
        for fam, M in sorted(needs):
            rel = f'{base}/csv/prices_{fam}_M{int(M)}.csv'; p = os.path.join(prices_root, rel)
            if not os.path.isfile(p): bad.append(f'missing {rel}')
            elif want.get(rel) != sha256(p): bad.append(f'sha256 differs {rel}')
    return bad


# ------------------------------------------------------------------------------------------------ plan
def build_plan(out, b1=False, only=None, expected=None, stored_ref_dir=None, run_wall_cap_s=3600.0, unit_budget_h=24.0):
    cells = P.cells()
    if only: cells = [c for c in cells if c['cell'] in only or c['key'] in only or f"{c['key']}__M{c['M']}" in only]
    pd = price_dirs(os.path.join(HERE, 'prices'))
    T = []; add = lambda **t: T.append(t)
    td = lambda tid: os.path.join(out, 'tasks', tid)
    for c in cells:
        cid = c['cell']; fam, M = c['family'], c['M']; case = c['case']
        rid = P.task_id('ref', cid); gid = P.task_id('gate', cid)
        add(id=rid, kind='ref', cell=cid, family=fam, M=M, case=case, deps=[])
        add(id=gid, kind='gate', cell=cid, family=fam, M=M, case=case, T_stored=c['T_stored'], deps=[rid])
        add(id=P.task_id('b2', cid), kind='b2', cell=cid, family=fam, M=M, case=case, T_stored=c['T_stored'], deps=[rid])
        snaps = list(P.HEATED_ROD_TIMES) if c['key'] == 'F1_n1' else []
        hids = []
        for r in P.herm_rungs(c):
            hid = P.task_id('herm', cid, f"N{r['N']:05d}"); hids.append(hid)
            add(id=hid, kind='herm', cell=cid, family=fam, M=M, case=case, N=r['N'], rung=r['rung'], dt_target=r.get('dt_target'),
                N_stored=r.get('N_stored'), piece_tol=P.PIECE_TOL[c['key']], series=P.series_of(c['key']), snap_times=snaps, gate_file=os.path.join(td(gid), 'end.json'), price_dirs=pd, deps=[rid, gid])
        for sch in P.comparators(c):
            add(id=P.task_id('cmp', cid, sch), kind='cmp', cell=cid, family=fam, M=M, case=case, scheme=sch, N0=c['cmp_N0'],
                scale=c['cmp_scale'], snap_times=snaps, gate_file=os.path.join(td(gid), 'end.json'), cmp_root=os.path.join(out, 'cmp'),
                herm_end_files=[os.path.join(td(h), 'end.json') for h in hids], run_wall_cap_s=run_wall_cap_s,
                unit_budget_h=unit_budget_h, deps=[rid, gid] + hids)
    # identity (record only): one stored rung per case at M 256, stored T, the stored references (read only)
    exp = json.load(open(expected)) if expected and os.path.isfile(expected) else {}
    for key, e in sorted(exp.items()):
        if only and key not in only and not any(o.startswith(key) for o in only): continue
        sc = P.make_case(key, 256, P.CASES[key][2], case_id=f'{key}__M256')
        fam = P.CASES[key][1]
        add(id=P.task_id('ident_herm', sc['case_id'], f"N{e['herm']['N']:05d}"), kind='ident_herm', cell=sc['case_id'], family=fam, M=256,
            case=sc, N=e['herm']['N'], piece_tol=P.PIECE_TOL[key], series=P.series_of(key), expected=e['herm'], ref_dir=stored_ref_dir, price_dirs=pd, deps=[])
        add(id=P.task_id('ident_cmp', sc['case_id']), kind='ident_cmp', cell=sc['case_id'], family=fam, M=256, case=sc,
            expected=e['cmp'], ref_dir=stored_ref_dir, price_dirs=pd, deps=[])
    if b1:
        for c in P.b1_cells():
            cid = c['cell']; rid = P.task_id('ref', cid)
            add(id=rid, kind='ref', cell=cid, family='F6', M=c['M'], case=c['case'], deps=[], b1=True)
            for r in c['ladder']:
                add(id=P.task_id('herm', cid, f"N{r['N']:05d}"), kind='herm', cell=cid, family='F6', M=c['M'], case=c['case'], N=r['N'],
                    rung='b1', piece_tol=P.PIECE_TOL[P.B1_KEY], series=P.series_of(P.B1_KEY), snap_times=[], gate_file=None, price_dirs=pd, deps=[rid], b1=True)
    for t in T:
        t['dir'] = td(t['id']); t['mem_mb'] = P.mem_guess_mb(t['kind'], t['family'], t['M'])
    plan = dict(spec='docs/SPEC_1D_PARTI_RUNS_20261223.md (v2, binding)', series={k: P.series_of(k) for k in P.ORDER}, b1=bool(b1), only=sorted(only or []),
                tf_overrides=P.tf_overrides(), cells=[{k: v for k, v in c.items() if k not in ('case', 'stored_case')} for c in cells],
                run_wall_cap_s=run_wall_cap_s, unit_budget_h=unit_budget_h, stored_ref_dir=stored_ref_dir, n_tasks=len(T),
                counts=counts(T), tasks=[t['id'] for t in T])
    return plan, T


def counts(T):
    out = {}
    for t in T:
        blk = 'B1' if t.get('b1') else ('A' if t['kind'] in ('ref', 'gate', 'herm', 'cmp') else 'B2' if t['kind'] == 'b2' else 'identity')
        k = f"{blk}:{t['kind']}"; out[k] = out.get(k, 0) + 1
    return out


def write_plan(out, plan, T):
    for t in T:
        p = os.path.join(t['dir'], 'task.json')
        if os.path.isfile(p):
            old = json.load(open(p))
            skip = ('threads', 'deadline_epoch')
            norm = lambda d: json.loads(json.dumps({k: v for k, v in d.items() if k not in skip}, sort_keys=True))   # tuples -> lists
            if norm(old) != norm(t):
                raise SystemExit(f'task {t["id"]}: the existing task.json differs from the new plan (a different package?): refused')
        else: write_json(p, t)
    pp = os.path.join(out, 'plan.json')
    if os.path.isfile(pp):                     # a resubmit: keep every task planned before (e.g. B1 planned by an earlier submit)
        prev = json.load(open(pp)); have = set(plan['tasks'])
        extra = [x for x in prev['tasks'] if x not in have]
        if extra:
            plan['tasks'] = prev['tasks'] + [x for x in plan['tasks'] if x not in set(prev['tasks'])]
            plan['kept_from_earlier_plan'] = len(extra)
        plan['b1'] = bool(plan['b1'] or prev.get('b1'))
        T = [json.load(open(os.path.join(out, 'tasks', x, 'task.json'))) if x in extra else next(t for t in T if t['id'] == x)
             for x in plan['tasks']]
        plan['n_tasks'] = len(T); plan['counts'] = counts(T)
    write_json(pp, plan)
    with open(os.path.join(out, 'plan.csv'), 'w', newline='') as fh:   # T: the union
        w = csv.writer(fh); w.writerow(['task', 'kind', 'cell', 'family', 'M', 'N', 'rung', 'scheme', 'deps', 'folder'])
        for t in T: w.writerow([t['id'], t['kind'], t['cell'], t['family'], t['M'], t.get('N', ''), t.get('rung', ''), t.get('scheme', ''),
                                ' '.join(t['deps']), os.path.relpath(t['dir'], out)])


def load_tasks(out):
    plan = json.load(open(os.path.join(out, 'plan.json')))
    return plan, [json.load(open(os.path.join(out, 'tasks', tid, 'task.json'))) for tid in plan['tasks']]


# ------------------------------------------------------------------------------------------------ the pool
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
    k = KIND_RANK.get('b1' if t.get('b1') and t['kind'] == 'herm' else 'b1ref' if t.get('b1') else t['kind'], 9)
    return (k, -int(t['M']), FAM_RANK.get(t['family'], 9), SCHEME_RANK.get(t.get('scheme', ''), 9), t.get('N', 0))


def run_pool(out, T, workers, slots, deadline, mem_frac=0.7, python=None, max_attempts=2, poll_s=2.0):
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
    running = {}; log = open(os.path.join(out, 'pool_log.csv'), 'a'); lw = csv.writer(log)
    t_dead_note = False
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
        if deadline is not None and time.time() > deadline:
            if not t_dead_note: echo('pool: deadline reached, no new task starts'); t_dead_note = True
            if not running: break
            time.sleep(poll_s); continue
        ready = [t for t in todo if t['id'] not in running and all(final(byid[d]) for d in t['deps'] if d in byid)]
        blocked_forever = [t for t in todo if t['id'] not in running and any(d in byid and not final(byid[d]) and
                                                                              attempts.get(d, 0) >= max_attempts for d in t['deps'])]
        for t in blocked_forever: todo = [x for x in todo if x['id'] != t['id']]
        ready.sort(key=prio)
        used = sum(n for (_p, _t, n, _f) in running.values())
        for t in ready:
            if len(running) >= workers: break
            need = _need(measured, t)
            live = mem_available_mb()
            fits = (budget is None or used + need <= budget) and (live is None or need <= mem_frac * live)
            if not fits and running: continue
            if not fits: echo(f'  note  {t["id"]}: estimate {need:.0f} MB exceeds the budget; started ALONE')
            t2 = dict(t, threads=threads, deadline_epoch=deadline)
            write_json(os.path.join(t['dir'], 'task.json'), t2)
            fh = open(os.path.join(t['dir'], 'log.txt'), 'a')
            pr = subprocess.Popen([py, '-s', os.path.join(HERE, 'p1_task.py'), os.path.join(t['dir'], 'task.json')], env=env,
                                  stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
            running[t['id']] = (pr, time.time(), need, fh); used += need
            lw.writerow([time.strftime('%Y-%m-%dT%H:%M:%S'), t['id'], 'start', '', '', '', '', '', round(need)]); log.flush()
            echo(f'  start {t["id"]}  (est {need:.0f} MB, {len(running)} running)')
            if not fits: break
        if not ready and not running and todo:
            break
        time.sleep(poll_s)
    log.close()
    left = [t['id'] for t in T if not final(t)]
    return left


def _cls(t): return (t['kind'], t['family'], int(t['M']))
def _measure(measured, t, e):
    k = _cls(t); measured[k] = max(measured.get(k, 0.0), float(e['rss_peak_mb']))
def _need(measured, t):
    k = _cls(t); return 1.5 * measured[k] if k in measured else float(t['mem_mb'])


# ------------------------------------------------------------------------------------------------ provenance
def provenance(out, folder):
    """commit + sha256 of every deployed file (the package folder) -> out/provenance/"""
    pdir = os.path.join(out, 'provenance'); os.makedirs(pdir, exist_ok=True)
    rows = []
    for root, _d, files in os.walk(folder):
        if '__pycache__' in root: continue
        for f in sorted(files):
            p = os.path.join(root, f); rows.append((sha256(p), os.path.relpath(p, folder).replace(os.sep, '/')))
    rows.sort(key=lambda r: r[1])
    with open(os.path.join(pdir, f'deployed_files_sha256_{time.strftime("%Y%m%d_%H%M%S")}.txt'), 'w') as fh:
        for h, p in rows: fh.write(f'{h}  {p}\n')
    import HighOrderIntegration as HOI
    pk = os.path.dirname(os.path.dirname(os.path.abspath(HOI.__file__)))
    stamp = dict(node=socket.gethostname(), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), package=pk,
                 commit=open(os.path.join(pk, 'COMMIT')).read().strip() if os.path.isfile(os.path.join(pk, 'COMMIT')) else '',
                 python=sys.version, n_files=len(rows), env={k: os.environ.get(k) for k in ('HOI_BACKEND', 'HOI_EXPECT_BACKEND', 'PYTHONPATH',
                                                                                         'NSLOTS', 'JOB_ID', 'PARTI_TF', 'PARTI_B1')})
    try:
        import numpy, scipy; stamp.update(numpy=numpy.__version__, scipy=scipy.__version__)
    except ImportError: pass
    write_json(os.path.join(pdir, 'stamp_latest.json'), stamp)
    return stamp


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('preflight', 'plan', 'run', 'assemble', 'all'))
    ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--deadline-h', type=float, default=None); ap.add_argument('--b1', action='store_true')
    ap.add_argument('--only', default=''); ap.add_argument('--mem-frac', type=float, default=0.7)
    ap.add_argument('--stored-ref-dir', default=os.environ.get('PARTI_STORED_REF_DIR', STORED_REF_DIR_DEFAULT))
    ap.add_argument('--expected', default=os.path.join(HERE, 'expected', 'expected_identity.json'))
    ap.add_argument('--no-identity', action='store_true'); ap.add_argument('--kinds', default='')
    a = ap.parse_args(argv)
    t_start = time.time(); out = os.path.abspath(a.out)
    b1 = a.b1 or os.environ.get('PARTI_B1', '') == '1'
    only = {x for x in a.only.split(',') if x}
    slots = int(os.environ.get('NSLOTS', '0') or 0) or (os.cpu_count() or 1)
    workers = a.workers or slots
    if os.environ.get('HOI_BACKEND') != 'banded': raise SystemExit('HOI_BACKEND must be banded (the submit script sets it)')
    if a.stage in ('preflight', 'plan', 'all'):
        plan, T = build_plan(out, b1=b1, only=only, expected=(None if a.no_identity else a.expected), stored_ref_dir=a.stored_ref_dir)
        needs = {(t['family'], t['M']) for t in T}
        bad = check_prices(os.path.join(HERE, 'prices'), needs)
        echo(f'plan: {plan["n_tasks"]} tasks {json.dumps(plan["counts"], sort_keys=True)}; price tables: {"OK" if not bad else bad}')
        for c in plan['cells']:
            echo(f"  {c['cell']:32s} T {c['T_stored']:g} -> {c['T_f']:g}  ladder N {[r['N'] for r in c['ladder']]}  "
                 f"extra N {[r['N'] for r in c['extra']]}")
        try:
            import scipy
            from HighOrderIntegration.integrators.linear import solvers as SV
            gm = getattr(SV, 'GMRES_COUNTS_SCIPY', None)
            echo(f'scipy {scipy.__version__}; GMRES counts derived for scipy {gm}' +
                 ('' if str(gm) == scipy.__version__ else '  WARNING: MISMATCH: GMRES-using runs charge an unpriced key (costs blank)'))
        except Exception as e: echo(f'scipy / GMRES check: {type(e).__name__}: {e}')
        if bad: echo('PREFLIGHT FAILED: price tables'); return 2
        if a.stage == 'preflight': echo('PREFLIGHT OK (nothing written)'); return 0
        os.makedirs(out, exist_ok=True); write_plan(out, plan, T)     # union with an earlier plan of this folder (B1 added later)
        if a.stage == 'plan': return 0
    if a.stage in ('run', 'all'):
        provenance(out, HERE)
        plan, T = load_tasks(out)
        if a.kinds: T = [t for t in T if t['kind'] in a.kinds.split(',')]
        deadline = t_start + 3600.0 * a.deadline_h if a.deadline_h else None
        left = run_pool(out, T, workers, slots, deadline, mem_frac=a.mem_frac)
        import p1_assemble as AS
        AS.assemble(out)
        if left:
            dead = deadline is not None and time.time() > deadline
            msg = f'{len(left)} task(s) not final: ' + ' '.join(left[:40])
            open(os.path.join(out, 'STATUS.txt'), 'w').write(('DEADLINE: resubmit to continue\n' if dead else 'BLOCKED / FAILED\n') + msg + '\n')
            echo(msg); return 3 if dead else 1
        open(os.path.join(out, 'STATUS.txt'), 'w').write('COMPLETE: every task final; tables assembled\n')
        return 0
    if a.stage == 'assemble':
        import p1_assemble as AS
        AS.assemble(out); return 0


if __name__ == '__main__':
    sys.exit(main())
