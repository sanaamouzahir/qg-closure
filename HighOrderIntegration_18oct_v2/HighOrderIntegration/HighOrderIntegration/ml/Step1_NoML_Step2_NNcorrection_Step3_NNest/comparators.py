"""ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/comparators.py -- the comparator runs of the v3 high-M test groups
(T1hiM, T5hiM: the T1 / T5 physics at M = 512, 1024, 2048) inside ONE SGE job (scripts/submit_..._comparators.sh, -pe smp N).

  python3 -m HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.comparators plan --groups T1hiM,T5hiM [--schemes "A B"] [--M 512,1024,2048]
  python3 -m ... comparators run  --groups ... --schemes ... --M ... --pool N --out <results dir> [--dry-run]
  python3 -m ... comparators exec-ref  <group> <setting index>             (one reference; used by the pool)
  python3 -m ... comparators exec-pair <group> <scheme> <setting index>    (one (setting, scheme) pair; used by the pool)

Pairs = benchmark.group.pairs(group, schemes) (settings outer, schemes inner; its EXPRB43 x F5 M > 512 exclusion and its
DUPLICATE_OF rule are kept; excluded pairs are listed in the plan, never run), restricted to the requested M. Any setting of a
requested group with M < 512 is refused (M_MIN; the guard is not loosened). Stage 1: the Radau reference of every setting
(benchmark.refcache.build: a cache file present is kept), in parallel over the pool. Stage 2: every pair whose done marker
(benchmark.group.done_path) is absent, heaviest first. A pair task is benchmark.group.run_setting(group, setting, [scheme]):
the comparators' own code path (campaign ladder, rung rows kept on resume, bisection, failure row, done marker), so the rows
land in paths.rows_dir(group) (HOI_RESULTS = data/comparators via scripts/env.sh) beside the T1 / T5 rows.
Timing (Sanaa wall rule, 21 Oct): HOI_TIMING_REPEATS=3, HOI_TIMING_WARMUP=1 = 1 discarded warm-up + MEDIAN of 3 timed runs per
rung (row wall_rule warmup1_median3; the env of every pair task, it overrides any parent value -- nnpred_nnest_runs._run_one
merges os.environ, THREAD_ENV, then task.env). Before the missing-prices job (21 Oct) this was 1 / 0 (warmup0_median1).
Each task is its own single-threaded process (OMP/MKL/OPENBLAS = 1) launched by benchmark.nnpred_nnest_runs.run_pool; a
failing task is recorded and the others go on. HOI_GIT_HASH of a task = <bundle commit>+v3comparators:<sha12 of this file>.
Outputs (--out = data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest): csv/comparators_plan.csv,
csv/comparators_summary.csv (done / skipped / failed / excluded per group x M x scheme), csv/comparators_failures.csv,
log/comparators/{ref,pair}/<task>.log. Exit code 1 when any task failed.

Cost lane (Ledger API v1, 21 Oct). Stage 0 (--stage prices, or the first part of --stage all): the price table of every
(family, M) the pending pairs need (table name = family, or --price-family-key 'F6=F1,...'), measured by benchmark/prices.py's
CLI ALONE (one process at a time, OMP/MKL/OPENBLAS = 1, torch 1 thread), BEFORE the pool starts, into --price-dir (default
<out>/prices)/csv/prices_<table>_M<M>.csv; a table present is reused. --stage pool skips stage 0 (tables must exist: every row
is priced, a missing table fails the pair). Pair tasks get HOI_PRICE_DIR / HOI_PRICE_FAMILY_KEY: benchmark/group.measured_row
writes the new-definition Cmeas, T_model, coverage, T_/C_<comp>, price_table(+sha256) and the ledger sidecar json.
--rerun-256-comparators (default off): also reruns the T1 / T5 comparator pairs at M = 256 with the new counters
(HOI_RERUN_MMIN=256 overwrites their rows; references computed in the task as at M < 512). Off: the old M = 256 rows are read
in place by evaluate compare and labelled 'old definition' (Cmeas empty, Cmeas_olddef kept, never mixed in a ratio)."""
import os, sys, csv, re, time, json, hashlib, argparse

PKG = 'HighOrderIntegration'
MOD = f'{PKG}.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.comparators'
M_MIN = 512
GROUPS = ('T1hiM', 'T5hiM')
GROUPS_256 = ('T1', 'T5'); M_256 = 256          # --rerun-256-comparators: the resolution-check rows, rerun with the new counters
STAGES = ('all', 'prices', 'pool')
COMP = ('ARK3', 'ARK3-NI', 'ETDRK4', 'EXPRB43', 'ROS3P', 'SDIRK3', 'BDF4', 'SSPRK3', 'rHEM3', 'SANAA5-num')
MS = (512, 1024, 2048)
TIMING_ENV = {'HOI_TIMING_REPEATS': '3', 'HOI_TIMING_WARMUP': '1'}          # Sanaa wall rule: 1 discarded warm-up + median of 3
SCHEME_WEIGHT = {'ETDRK4': 4.0, 'EXPRB43': 4.0, 'BDF4': 1.5, 'SDIRK3': 1.5, 'ROS3P': 1.5}   # ordering hint only (heaviest first)

def _list(spec, cast=str):
    return [cast(x) for x in re.split(r'[,\s]+', str(spec or '')) if x.strip()]

def check_M(Ms, mmin=M_MIN):
    bad = [m for m in Ms if int(m) < mmin]
    if bad: raise SystemExit(f'M {bad} refused: every comparator M must be >= {mmin} (v3 round 2)')
    return [int(m) for m in Ms]

def _M(kw): return int(kw.get('M', 128))

def size_hint(fam, M, T, scheme):
    """relative cost for the pool order (heaviest first): ~ M T, dense F5 ~ M^3, exponential schemes heavier"""
    s = float(M) * float(T)
    if fam == 'F5': s *= (M / 128.0) ** 2
    return s * SCHEME_WEIGHT.get(scheme, 1.0)

def plan(groups, schemes, Ms, mmin=M_MIN, allow_low=False):
    """(items, excluded): items = [dict(group, index, family, kw, M, scheme, label, done, done_path, size)] of
    benchmark.group.pairs restricted to Ms; excluded = the same dicts for the (setting, scheme) combinations pairs() drops.
    Refuses any setting of a requested group with M < mmin, and any requested M < mmin."""
    from ...ml.training import splits
    from ...benchmark import group as G
    from ...io.naming import physics_label
    Ms = check_M(Ms, mmin)
    items, excluded = [], []
    for g in groups:
        try: S = splits.settings(g)
        except KeyError: raise SystemExit(f'group {g!r} is not in splits.test_settings() (T1hiM / T5hiM are added by lane A)')
        low = sorted({_M(kw) for _, kw, _ in S if _M(kw) < mmin})
        if low and not allow_low: raise SystemExit(f'group {g}: settings with M {low} < {mmin} refused (comparators run M >= {mmin} only)')
        kept = {(i, s) for i, _, s in G.pairs(g, schemes)}
        for i, (fam, kw, lad) in enumerate(S):
            if _M(kw) not in Ms: continue
            eq = splits.make_equation(fam, kw)
            for s in schemes:
                dp = G.done_path(g, eq, s)
                d = dict(group=g, index=i, family=fam, kw=kw, M=_M(kw), scheme=s, label=physics_label(eq), T=float(eq.T),
                         done=os.path.exists(dp), done_path=dp, size=size_hint(fam, _M(kw), eq.T, s))
                (items if (i, s) in kept else excluded).append(d)
    return items, excluded

def counts(items, excluded, ran=None):
    """{(group, M, scheme): dict(planned, skipped, done, failed, excluded)}; ran = {(group, index, scheme): rc}"""
    out = {}
    def row(d): return out.setdefault((d['group'], d['M'], d['scheme']), dict(planned=0, skipped=0, done=0, failed=0, excluded=0, not_run=0))
    for d in items:
        r = row(d); r['planned'] += 1
        if d['done']: r['skipped'] += 1; continue
        if ran is None: continue
        rc = ran.get((d['group'], d['index'], d['scheme']))
        if rc is None: r['not_run'] += 1
        elif rc == 0: r['done'] += 1
        else: r['failed'] += 1
    for d in excluded: row(d)['excluded'] += 1
    return out

def print_counts(c, file=None):
    file = file or sys.stdout
    print(f"{'group':8s} {'M':>5s} {'scheme':12s} {'planned':>7s} {'skipped':>7s} {'done':>5s} {'failed':>6s} {'not_run':>7s} {'excluded':>8s}", file=file)
    for (g, M, s), r in sorted(c.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        print(f"{g:8s} {M:5d} {s:12s} {r['planned']:7d} {r['skipped']:7d} {r['done']:5d} {r['failed']:6d} {r['not_run']:7d} {r['excluded']:8d}", file=file)
    tot = {k: sum(r[k] for r in c.values()) for k in ('planned', 'skipped', 'done', 'failed', 'not_run', 'excluded')}
    print('total    ' + '  '.join(f'{k} {v}' for k, v in tot.items()), file=file, flush=True)

def _write_csv(path, rows, cols):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, '') for k in cols})
    os.replace(tmp, path)

def write_counts_csv(path, c):
    rows = [dict(group=g, M=M, scheme=s, **r) for (g, M, s), r in sorted(c.items())]
    _write_csv(path, rows, ['group', 'M', 'scheme', 'planned', 'skipped', 'done', 'failed', 'not_run', 'excluded'])

def sha12():
    with open(os.path.abspath(__file__), 'rb') as fh: return hashlib.sha256(fh.read()).hexdigest()[:12]

def task_hash():
    base = os.environ.get('HOI_GIT_HASH', '').strip()
    if not base: raise SystemExit('HOI_GIT_HASH is empty: source scripts/env.sh (it reads DEPLOYED_COMMIT.txt) first')
    return f'{base}+v3comparators:{sha12()}'

def _py(): return os.environ.get('PYTHON') or sys.executable

def ref_tasks(items):
    """one reference task per cache file not yet on disk (refcache.cache_path), size ~ the heaviest pair of the setting"""
    from ...benchmark import refcache
    from ...ml.training import splits
    from ...benchmark.nnpred_nnest_runs import Task
    seen = {}; present = 0
    for d in items:
        if d['done'] or d['M'] < M_MIN: continue      # M = 256 (--rerun-256-comparators): reference computed inside the pair task
        p = refcache.cache_path(splits.make_equation(d['family'], d['kw']))
        if p in seen: continue
        if os.path.exists(p): seen[p] = None; present += 1; continue
        seen[p] = Task(f"ref__{d['group']}__{d['index']}__{d['label']}__N{d['M']}", [_py(), '-m', MOD, 'exec-ref', d['group'], str(d['index'])],
                       size=size_hint(d['family'], d['M'], d['T'], '') * 2.0)
    return [t for t in seen.values() if t is not None], present

def pair_tasks(items, hsh, cost_env=None):
    from ...benchmark.nnpred_nnest_runs import Task
    out = []
    for d in items:
        if d['done']: continue
        env = dict(TIMING_ENV); env['HOI_GIT_HASH'] = hsh; env.update(cost_env or {})
        if d['M'] < M_MIN: env.update(HOI_RERUN_MMIN=str(M_256), HOI_RERUN_256='1')     # --rerun-256-comparators: overwrite the old rows
        t = Task(f"pair__{d['group']}__{d['index']}__{d['label']}__N{d['M']}__{d['scheme']}", [_py(), '-m', MOD, 'exec-pair', d['group'], d['scheme'], str(d['index'])],
                 env=env, size=d['size'])
        t.key = (d['group'], d['index'], d['scheme']); out.append(t)
    return out

def plan_256(schemes):
    """--rerun-256-comparators: the T1 / T5 pairs at M = 256, all marked not done (their rows are rerun and overwritten)"""
    items, excluded = plan(list(GROUPS_256), schemes, [M_256], mmin=M_256, allow_low=True)
    for d in items: d['done'] = False
    return items, excluded

def stage0_prices(items, price_dir, family_key='', dry_run=False, runner=None):
    """stage 0: the (family, M) price tables of the pending items, measured ALONE (sequential) before the pool"""
    from ...benchmark import group as G
    need = sorted({(d['family'], int(d['M'])) for d in items if not d['done']})
    print(f"\n== stage 0 (prices): {len(need)} (family, M) cells -> {price_dir}  {time.strftime('%H:%M:%S')}", flush=True)
    out = G.measure_prices_stage0(need, price_dir, G.parse_family_key(family_key), dry_run=dry_run, runner=runner)
    # ML arms among the pairs: their nn[...] / feat[...] keys appended to the same (family, M) table (benchmark.group.price_arm_nets)
    from ...ml.training import splits
    mp = G.parse_family_key(family_key); seen = set()
    for d in items:
        if d['done'] or not G.is_ml_scheme(d['scheme']): continue
        k = (G.price_table_name(d['family'], mp), int(d['M']), d['scheme'])
        if k in seen: continue
        seen.add(k); tp = G.price_table_path(price_dir, d['family'], d['M'], mp)
        if dry_run: print(f'  prices {k[0]} M={k[1]}: + nets/features of {d["scheme"]} (price_arm_nets)', flush=True); continue
        added = G.price_arm_nets(d['scheme'], splits.make_equation(d['family'], d['kw']), tp)
        print(f'  prices {k[0]} M={k[1]}: {d["scheme"]} nets/features appended: {added or "none new"}', flush=True)
    return out

def run(groups, schemes, Ms, pool, out, dry_run=False, mmin=M_MIN, runner=None, price_dir=None, family_key='', stage='all',
        rerun256=False, price_runner=None):
    """the job: plan -> stage 0 prices (alone) -> references (pool) -> pairs (pool, heaviest first) -> summary CSVs.
    runner(tasks, pool, logdir) -> [(task, rc, seconds, log)] (default nnpred_nnest_runs.run_pool from the bundle root).
    stage: all (prices then pool) / prices (stage 0 only) / pool (no stage 0). Returns the exit code."""
    from ...benchmark import nnpred_nnest_runs as D
    if stage not in STAGES: raise SystemExit(f'--stage {stage!r}: one of {STAGES}')
    runner = runner or (lambda tasks, pool, logdir: D.run_pool(tasks, pool, logdir, cwd=D._bundle_root()))
    price_dir = os.path.abspath(price_dir or os.path.join(out, 'prices'))
    t0 = time.time(); items, excluded = plan(groups, schemes, Ms, mmin)
    if rerun256:
        i2, e2 = plan_256(schemes); items += i2; excluded += e2
    print('=' * 100)
    print(f"v3 comparators  {time.strftime('%Y-%m-%dT%H:%M:%S')}  pool {pool}  groups {groups}  M {Ms}")
    print(f"schemes  {' '.join(schemes)}")
    print(f"commit   HOI_GIT_HASH={os.environ.get('HOI_GIT_HASH', '?')}  driver sha12 {sha12()}  (SGE job {os.environ.get('JOB_ID', '-')})")
    from ... import paths
    print(f"rows     {', '.join(paths.rows_dir(g) for g in groups)}")
    print(f"refs     {os.environ.get('HOI_REF_DIR', '(default results/testing/pkl/ref_cache)')}")
    print(f"prices   {price_dir}  family key {family_key or '(identity)'}  stage {stage}  rerun-256-comparators {'ON' if rerun256 else 'off'}")
    print('=' * 100, flush=True)
    _write_csv(os.path.join(out, 'csv', 'comparators_plan.csv'),
               [dict(d, kw=json.dumps(d['kw'], sort_keys=True), status='excluded' if d in excluded else ('skipped' if d['done'] else 'todo')) for d in items + excluded],
               ['group', 'index', 'family', 'M', 'scheme', 'label', 'T', 'kw', 'status', 'size', 'done_path'])
    print_counts(counts(items, excluded))
    print(f'excluded pairs (benchmark.group.pairs; status excluded in csv/comparators_plan.csv): {len(excluded)}')
    if stage in ('all', 'prices'): stage0_prices(items, price_dir, family_key, dry_run=dry_run, runner=price_runner)
    else: print('stage 0 (prices): skipped (--stage pool): every table must already exist', flush=True)
    if dry_run: print('(dry run: nothing run)'); return 0
    if stage == 'prices': print('== stage prices done (--stage prices: the pool is not started)', flush=True); return 0
    hsh = task_hash()
    rts, present = ref_tasks(items)
    print(f"\n== references: {len(rts)} to build, {present} present  {time.strftime('%H:%M:%S')}", flush=True)
    rres = runner(rts, pool, os.path.join(out, 'log', 'comparators', 'ref'))
    rfail = [(t, rc, lp) for t, rc, _, lp in rres if rc != 0]
    print(f"== references finished: {len(rres) - len(rfail)} ok, {len(rfail)} failed (their pairs fail with 'no reference cache')", flush=True)
    pts = pair_tasks(items, hsh, cost_env=dict(HOI_PRICE_DIR=price_dir, HOI_PRICE_FAMILY_KEY=family_key or ''))
    print(f"\n== pairs: {len(pts)} to run  {time.strftime('%H:%M:%S')}", flush=True)
    pres = runner(pts, pool, os.path.join(out, 'log', 'comparators', 'pair'))
    ran = {t.key: rc for t, rc, _, _ in pres}
    c = counts(items, excluded, ran)
    write_counts_csv(os.path.join(out, 'csv', 'comparators_summary.csv'), c)
    fails = [dict(stage='ref', task=t.name, rc=rc, log=lp) for t, rc, lp in rfail] + \
            [dict(stage='pair', task=t.name, rc=rc, log=lp) for t, rc, _, lp in pres if rc != 0]
    _write_csv(os.path.join(out, 'csv', 'comparators_failures.csv'), fails, ['stage', 'task', 'rc', 'log'])
    print(f"\n== summary ({time.time() - t0:.0f} s): csv/comparators_summary.csv, csv/comparators_failures.csv", flush=True)
    print_counts(c)
    for f in fails: print(f"  FAILED {f['stage']} rc={f['rc']} {f['task']}  log {f['log']}")
    return 1 if fails else 0

def exec_ref(group, index):
    from ...ml.training import splits
    from ...benchmark import refcache
    fam, kw, _ = splits.settings(group)[int(index)]
    if _M(kw) < M_MIN: raise SystemExit(f'M {_M(kw)} < {M_MIN} refused')
    eq = splits.make_equation(fam, kw); print(f'{group} setting {index} {fam} {kw} n={eq.n}', flush=True)
    p, how = refcache.build(eq); print(p, how, flush=True)

def exec_pair(group, scheme, index):
    from ...ml.training import splits
    from ...benchmark import group as G
    from ...integrators import registry
    G.torch_threads1()                                   # lazy (torch imported by a v3 net load is set to 1 thread there too)
    if scheme not in registry.REGISTRY: raise SystemExit(f'unknown scheme {scheme!r}')
    st = splits.settings(group)[int(index)]
    ok256 = os.environ.get('HOI_RERUN_256') == '1' and group in GROUPS_256 and _M(st[1]) == M_256
    if _M(st[1]) < M_MIN and not ok256: raise SystemExit(f'M {_M(st[1])} < {M_MIN} refused')
    if (int(index), scheme) not in {(i, s) for i, _, s in G.pairs(group, [scheme])}: raise SystemExit(f'{group} {index} {scheme} is not a pair of benchmark.group.pairs')
    print(f'{group} setting {index} {st[0]} {st[1]} scheme {scheme}', flush=True)
    failed = G.run_setting(group, st, [scheme], index=int(index))
    if failed: print(f'FAILED: {failed}', file=sys.stderr, flush=True); raise SystemExit(1)

def main(argv):
    if argv and argv[0] == 'exec-ref': return exec_ref(*argv[1:3])
    if argv and argv[0] == 'exec-pair': return exec_pair(*argv[1:4])
    ap = argparse.ArgumentParser(prog='comparators'); ap.add_argument('cmd', choices=('plan', 'run'))
    ap.add_argument('--groups', default=','.join(GROUPS)); ap.add_argument('--schemes', default=' '.join(COMP))
    ap.add_argument('--M', default=','.join(map(str, MS))); ap.add_argument('--pool', type=int, default=int(os.environ.get('NSLOTS', 1)))
    ap.add_argument('--out', default=None); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--price-dir', default=None, help='price tables (default <out>/prices)')
    ap.add_argument('--price-family-key', default='', help="family -> price table name, e.g. 'F6=F1' (default identity)")
    ap.add_argument('--stage', default='all', choices=STAGES, help='all = stage 0 prices then the pool; prices = stage 0 only; pool = no stage 0')
    ap.add_argument('--rerun-256-comparators', action='store_true', help='also rerun the T1/T5 M=256 comparator pairs with the new counters (default off)')
    a = ap.parse_args(argv)
    groups, schemes, Ms = _list(a.groups), _list(a.schemes), check_M(_list(a.M, int))
    from ...integrators import registry
    bad = [s for s in schemes if s not in registry.REGISTRY]
    if bad: raise SystemExit(f'unknown scheme(s) {bad} (not in integrators/registry.py)')
    from ...benchmark import group as G
    G.parse_family_key(a.price_family_key)               # refuse a malformed mapping before any work
    if a.cmd == 'plan':
        items, excluded = plan(groups, schemes, Ms)
        if a.rerun_256_comparators:
            i2, e2 = plan_256(schemes); items += i2; excluded += e2
        print_counts(counts(items, excluded))
        print(f'excluded pairs (benchmark.group.pairs, listed in csv/comparators_plan.csv by run): {len(excluded)}')
        if a.price_dir and a.stage in ('all', 'prices'): stage0_prices(items, os.path.abspath(a.price_dir), a.price_family_key, dry_run=True)
        return 0
    if not a.out: raise SystemExit('run needs --out <results dir>')
    raise SystemExit(run(groups, schemes, Ms, max(1, a.pool), a.out, dry_run=a.dry_run, price_dir=a.price_dir, family_key=a.price_family_key,
                         stage=a.stage, rerun256=a.rerun_256_comparators))

if __name__ == '__main__': main(sys.argv[1:])
