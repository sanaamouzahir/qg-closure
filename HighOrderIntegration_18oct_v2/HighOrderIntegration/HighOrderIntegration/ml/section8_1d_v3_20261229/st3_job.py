"""st3_job.py -- package v3 (SPEC_8 section 2 item 3): plan -> gate -> task pool -> post-processing. Same stages, options and exit codes
as package v2's st1_job.py (shipped unchanged; its helpers are imported):

  python -s st3_job.py preflight --out O --ref-dir R [--only CELLS]   checks + plan counts + wall estimate; writes nothing
  python -s st3_job.py plan      --out O ...                          O/plan.json, O/plan.csv, one task.json per task
  python -s st3_job.py run       --out O [--workers W] [--deadline-h H]
  python -s st3_job.py post      --out O
  python -s st3_job.py all       --out O ...

The pool is st1_job.run_pool with ONE change: the task script st1_task.py -> st3_task.py (the function source is taken from st1_job.py
at import, the single replacement is asserted, and it is executed in st1_job's namespace: no retyped copy).
Exit codes: 0 complete; 1 some task not final (STATUS.txt); 2 refused / gate failed (STOP.txt); 3 deadline reached (resubmit)."""
import os, sys, json, time, argparse, inspect

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import st3_plan as P3   # noqa: E402
import st1_job as J1    # noqa: E402

echo = J1.echo
KIND_RANK = dict(gate=0, herm=1, cmp=2)
SCHEME_RANK = {s: i for i, s in enumerate(('ARK5', 'ARK4', 'ETDRK4', 'AdamsPade5', 'SBDF5', 'SBDF4'))}
FAM_RANK = J1.FAM_RANK


def _pool_v3():
    src = inspect.getsource(J1.run_pool)
    if src.count("'st1_task.py'") != 1: raise SystemExit('st1_job.run_pool: the task script name is not found exactly once')
    ns = dict(vars(J1)); exec(compile(src.replace("'st1_task.py'", "'st3_task.py'"), J1.__file__ + ' [run_pool -> st3_task.py]', 'exec'), ns)
    return ns['run_pool'], ns


run_pool, _POOL_NS = _pool_v3()


def prio(t):
    return (KIND_RANK.get(t['kind'], 9), -int(t['M']), FAM_RANK.get(t['family'], 9),
            SCHEME_RANK.get(t.get('scheme', ''), 9) if t['kind'] == 'cmp' else P3.MEMBERS.index(t.get('member', 'HERM31')), t.get('N', 0))


_POOL_NS['prio'] = prio        # the pool sorts the ready tasks with this key (st1_job.prio + the HERM variant)


def build_plan(out, ref_dir, only=None, smoke=None, variants=None, comparators=None):
    """smoke = (N1, N2): LAPTOP SMOKE TEST ONLY (every ladder cut to these N, no doubling); variants / comparators: laptop only"""
    cells = P3.cells()
    if only: cells = [c for c in cells if c['cell'] in only or c['key'] in only or f"{c['key']}__M{c['M']}" in only]
    pdir = os.path.join(HERE, 'prices', 'recost'); cmps = list(comparators or P3.COMPARATORS)
    vs = list(variants or P3.variants())
    td = lambda tid: os.path.join(out, 'tasks', tid)          # noqa: E731
    T = []; add = lambda **t: T.append(t)                    # noqa: E731
    gcells = [dict(cell=c['cell'], cell_short=f"{c['key']}__M{c['M']}", family=c['family'], M=c['M'], case=c['case'],
                   herm_N=P3.herm_N(c)) for c in cells]
    add(id='gate', kind='gate', cell='all', family='all', M=P3.GATE_M, cells=gcells, comparators=cmps, price_dir=pdir,
        expected_refs=os.environ.get('S8_EXPECTED_REFS') or os.path.join(HERE, 'reused', 'expected_refs.json'), deps=[])
    gfile = os.path.join(td('gate'), 'end.json')
    for c in cells:
        cid = c['cell']; fam, M = c['family'], c['M']; case = c['case']; Ns = P3.herm_N(c)
        if smoke: Ns = [n for n in Ns if n in smoke]
        for (m, r) in vs:
            for rg in P3.P1.herm_rungs(c):
                if smoke and rg['N'] not in smoke: continue
                add(id=P3.task_id('herm', cid, f"{P3.variant(m, r)}__N{rg['N']:05d}"), kind='herm', cell=cid, family=fam, M=M, case=case,
                    N=rg['N'], rung=rg['rung'], dt_target=rg.get('dt_target'), member=m, rules=r, scheme=P3.label(m, r),
                    piece_tol=P3.PROD_PIECE_TOL, series=P3.PROD_SERIES, price_dir=pdir, gate_file=gfile, deps=['gate'])
        for sch in cmps:
            add(id=P3.task_id('cmp', cid, sch), kind='cmp', cell=cid, family=fam, M=M, case=case, scheme=sch, herm_N=Ns,
                cmp_root=os.path.join(out, 'cmp'), run_wall_cap_s=P3.RUN_WALL_CAP_S, unit_budget_h=P3.UNIT_BUDGET_H, price_dir=pdir,
                gate_file=gfile, deps=['gate'], no_doubling=bool(smoke))
    for t in T:
        t['dir'] = td(t['id']); t['mem_mb'] = P3.mem_guess_mb(t['kind'], t['M']); t['ref_dir'] = ref_dir
    plan = dict(spec='SPEC_8 section 2 item 3 (29 Dec 2026): package v3, five members x RL/R1/R2 + six comparators; SPEC_9 2 (no low-Mach)',
                cells=[dict(cell=c['cell'], key=c['key'], M=c['M'], T_f=c['T_f'], herm_N=P3.herm_N(c), series=P3.PROD_SERIES) for c in cells],
                comparators=cmps, variants=[P3.variant(m, r) for m, r in vs], labels={P3.variant(m, r): P3.label(m, r) for m, r in vs},
                ref_dir=ref_dir, only=sorted(only or []), smoke=list(smoke) if smoke else None, n_tasks=len(T), counts=J1.counts(T),
                tasks=[t['id'] for t in T])
    return plan, T


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('preflight', 'plan', 'run', 'post', 'all'))
    ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--deadline-h', type=float, default=None); ap.add_argument('--only', default='')
    ap.add_argument('--ref-dir', default=os.environ.get('S8_REF_DIR', '')); ap.add_argument('--mem-frac', type=float, default=0.7)
    ap.add_argument('--kinds', default=''); ap.add_argument('--smoke', default='', help='N1,N2: laptop smoke test only')
    ap.add_argument('--variants', default='', help='laptop only: e.g. HERM33_R1,HERM31_RL'); ap.add_argument('--comparators', default='')
    a = ap.parse_args(argv)
    t_start = time.time(); out = os.path.abspath(a.out); only = {x for x in a.only.split(',') if x}
    slots = int(os.environ.get('NSLOTS', '0') or 0) or (os.cpu_count() or 1); workers = a.workers or slots
    if os.environ.get('HOI_BACKEND') != 'banded': raise SystemExit('HOI_BACKEND must be banded (the submit script sets it)')
    P3.P1._mods()
    vs = [tuple(v.rsplit('_', 1)) for v in a.variants.split(',') if v] or None
    cm = [c for c in a.comparators.split(',') if c] or None
    if a.stage in ('preflight', 'plan', 'all'):
        if not a.ref_dir: raise SystemExit('--ref-dir (the final job references folder) is required')
        smoke = tuple(int(x) for x in a.smoke.split(',')) if a.smoke else None
        plan, T = build_plan(out, os.path.abspath(a.ref_dir), only=only, smoke=smoke, variants=vs, comparators=cm)
        bad = J1.check_prices(os.path.join(HERE, 'prices'), {(t['family'], t['M']) for t in T if t['kind'] != 'gate'})
        miss = J1.check_refs(a.ref_dir, [c for c in P3.cells() if not only or c['cell'] in only or c['key'] in only or f"{c['key']}__M{c['M']}" in only])
        echo(f'plan: {plan["n_tasks"]} tasks {json.dumps(plan["counts"], sort_keys=True)}; comparators {plan["comparators"]}; '
             f'{len(plan["variants"])} HERM variants')
        echo(f'price tables: {"OK" if not bad else bad}; stored references in {a.ref_dir}: {"OK (all present)" if not miss else "MISSING " + str(miss)}')
        for c in plan['cells']: echo(f"  {c['cell']:30s} T_f {c['T_f']:g}  {c['series']}  HERM N {c['herm_N']}")
        try:
            import st3_post as SP
            est = SP.estimate(T)
            echo(f"wall estimate (likely): {est['cpu_h']:.1f} CPU-h ({est['runs']} runs: HERM {est['herm_runs']}, comparators {est['cmp_runs']}); "
                 f"on {workers} workers >= {est['cpu_h'] / workers:.1f} h; longest unit {est['longest_unit_h']:.1f} h ({est['longest_unit']}); "
                 f"disk ~{est['disk_gb']:.1f} GB")
            u = est['upper']
            echo(f"  upper bound (every unit doubles to 2^20, 3600 s run guard): {u['cpu_h']:.1f} CPU-h, {u['runs']} runs, "
                 f">= {u['cpu_h'] / workers:.1f} h on {workers} workers, longest unit {u['longest_unit_h']:.1f} h ({u['longest_unit']})")
        except Exception as e: echo(f'wall estimate: {type(e).__name__}: {e}')
        if bad or miss: echo('PREFLIGHT FAILED'); return 2
        if a.stage == 'preflight': echo('PREFLIGHT OK (nothing written)'); return 0
        os.makedirs(out, exist_ok=True); J1.write_plan(out, plan, T)
        if a.stage == 'plan': return 0
    if a.stage in ('run', 'all'):
        if os.path.isfile(os.path.join(out, 'STOP.txt')): echo('STOP.txt exists: refused'); return 2
        J1.provenance(out, HERE)
        plan, T = J1.load_tasks(out)
        if a.kinds: T = [t for t in T if t['kind'] in a.kinds.split(',')]
        deadline = t_start + 3600.0 * a.deadline_h if a.deadline_h else None
        left, stopped = run_pool(out, T, workers, slots, deadline, mem_frac=a.mem_frac, stop_check=J1.gate_stop(out))
        if stopped:
            echo(open(os.path.join(out, 'STOP.txt')).read()); return 2
        import st3_post as SP
        SP.post(out, HERE)
        if left:
            dead = deadline is not None and time.time() > deadline
            msg = f'{len(left)} task(s) not final: ' + ' '.join(left[:40])
            open(os.path.join(out, 'STATUS.txt'), 'w').write(('DEADLINE: resubmit to continue\n' if dead else 'BLOCKED / FAILED\n') + msg + '\n')
            echo(msg); return 3 if dead else 1
        open(os.path.join(out, 'STATUS.txt'), 'w').write('COMPLETE: every task final; tables written\n')
        return 0
    if a.stage == 'post':
        import st3_post as SP
        SP.post(out, HERE); return 0


if __name__ == '__main__':
    sys.exit(main())
