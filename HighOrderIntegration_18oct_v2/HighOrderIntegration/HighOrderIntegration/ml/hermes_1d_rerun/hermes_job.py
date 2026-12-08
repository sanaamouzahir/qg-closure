"""hermes_job.py -- the ONE mseas job of the 1-D HERMES rerun (HERMES = plain Picard, no ML; rules g7_20261024 (+ the g7 NaN guard of
the pinned rhem3, bit-identical when every rate is finite); fallback = halves, no ramp). Stages, each resumable (a run file that
exists is read, never rerun; a finished stage is skipped by its marker):

  preflight   imports, cases, reference / price sources, the plot script, output folders; writes nothing (--dry-run) or the plan
  refs        every case's Radau reference into the job's own reference folder: copied from the shared cache (read only) when
              there, else built here (benchmark/refcache.build: Radau rtol 1e-12 + the floor solve), in a pool
  hermes      every HERMES rung of every case, timed (1 warm-up + median of 3), in a pool
  comparators every (case, comparator): its doubling ladder + the exact integer equal-error search against every HERMES rung in both
              norms (hermes_core.comparator_unit), in a pool
  prices      the (family, M) price tables, ALONE (no pool): measured on this node (default) or copied (--price-mode copy); then every
              key the stored runs charged and a table lacks is appended (benchmark/prices.append_missing)
  assemble    every run priced from its stored counts (hermes_core.price_record) -> one JSON per case, schema hermes_1d_rerun_v1
  plots       the plotting agent's script (benchmark/hermes_1d_rerun_plots/hermes_plots.py) on the JSON folder
  all         the stages in this order

  python hermes_job.py <stage> --root D --work W --json-out J --png-out P --log L --job-id ID [--workers N] [--only k1,k2]
         [--ref-src DIR] [--price-src DIR[,DIR]] [--price-mode measure|copy] [--plots-script PATH] [--deadline-h H]
         [--run-wall-cap-s S] [--unit-budget-h H] [--dry-run]
Exit: 0 every stage ok; 1 a unit / stage failed (the rest written; listed); 2 a guard refused; 3 the deadline stopped the job
(resubmit the same qsub line to resume)."""
import os, sys, json, time, argparse, traceback, shutil, glob, hashlib, math
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import hermes_cases as HC
import hermes_core as CO

STAGES = ('refs', 'hermes', 'comparators', 'prices', 'assemble', 'plots')
RULES = 'g7_20261024'


def echo(*a, **k):
    print(*a, flush=True)


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def marker(a, stage): return os.path.join(a.work, 'stage_markers', f'{stage}.done')


def set_env(a):
    os.environ['HOI_REF_DIR'] = os.path.join(a.work, 'references')
    os.environ['HOI_REF_NOBUILD'] = '1'
    os.environ.pop('HOI_REF_INLINE', None); os.environ.pop('HOI_PRICE_DIR', None)


# ------------------------------------------------------------------------------------------------ pool
def _init_worker(env):
    os.environ.update(env)
    try:
        import torch; torch.set_num_threads(1)
    except Exception: pass


def _unit(args):
    kind, root, case, scheme, cap, deadline = args[:6]; budget = args[6] if len(args) > 6 else None
    t0 = time.time()
    try:
        if kind == 'ref': out = ref_unit(case)
        elif kind == 'hermes': out = CO.hermes_unit(root, case, cap, deadline)
        else: out = CO.comparator_unit(root, case, scheme, cap, deadline, unit_budget_h=budget)
        return dict(ok=True, kind=kind, case=case['case_id'], scheme=scheme, s=time.time() - t0, out=out)
    except CO.DeadlineReached as e:
        return dict(ok=False, deadline=True, kind=kind, case=case['case_id'], scheme=scheme, err=str(e))
    except Exception as e:
        return dict(ok=False, kind=kind, case=case['case_id'], scheme=scheme, err=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-3000:])


def run_pool(a, tasks, label):
    """tasks [(kind, root, case, scheme, cap, deadline)] -> (n_failed, deadline_hit); failures written to W/failures/"""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    if not tasks: echo(f'{label}: nothing to do'); return 0, False
    echo(f'{label}: {len(tasks)} unit(s) on {a.workers} worker(s)')
    env = {k: os.environ[k] for k in ('HOI_REF_DIR', 'HOI_REF_NOBUILD', 'PYTHONPATH', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS') if k in os.environ}
    nf = 0; dl = False; done = 0
    pool = None
    if a.workers <= 1: it = map(_unit, tasks)
    else:
        ctx = mp.get_context('fork' if os.name == 'posix' else 'spawn')
        pool = ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init_worker, initargs=(env,))
        futs = {pool.submit(_unit, t): t for t in tasks}
        def _it():
            for f in as_completed(futs):
                t = futs[f]
                try: yield f.result()
                except BrokenProcessPool as e:      # a worker died (killed / out of memory): every unfinished unit -> failure, resubmit redoes them
                    yield dict(ok=False, kind=t[0], case=t[2]['case_id'], scheme=t[3], err=f'worker process died (BrokenProcessPool): {e}')
                except Exception as e:
                    yield dict(ok=False, kind=t[0], case=t[2]['case_id'], scheme=t[3], err=f'{type(e).__name__}: {e}')
        it = _it()
    try:
        for r in it:
            done += 1
            if r['ok']: echo(f"{label} [{done}/{len(tasks)}] OK   {r['case']} {r['scheme'] or ''} {r['s']:.0f} s")
            else:
                if r.get('deadline'): dl = True; echo(f"{label} [{done}/{len(tasks)}] DEADLINE {r['case']} {r['scheme'] or ''}"); continue
                nf += 1; echo(f"{label} [{done}/{len(tasks)}] FAIL {r['case']} {r['scheme'] or ''}: {r['err']}")
                p = os.path.join(a.work, 'failures', f"{label}__{r['case']}__{r['scheme'] or 'x'}.json"); CO.write_json(p, r)
    finally:
        if pool is not None: pool.shutdown(wait=True, cancel_futures=True)
    return nf, dl


def order_key(case, scheme=None):
    """long units first (grid size, then implicit comparators)"""
    w = case['M'] * len(case['ladder'])
    if scheme in ('SDIRK3', 'ARK3-NI', 'ROS3P', 'EXPRB43', 'ETDRK4', 'BDF4'): w *= 4
    return -w


# ------------------------------------------------------------------------------------------------ refs
def ref_unit(case):
    from HighOrderIntegration.benchmark import refcache as RC
    eq = HC.make_eq(case); p = RC.cache_path(eq)
    src = os.environ.get('HERMES_REF_SRC', '')
    how = 'present'
    if not os.path.exists(p):
        sp = os.path.join(src, os.path.basename(p)) if src else ''
        if sp and os.path.isfile(sp):
            tmp = p + f'.tmp{os.getpid()}'; shutil.copyfile(sp, tmp); os.replace(tmp, p); how = f'copied from {sp}'
        else:
            _, how = RC.build(eq)
    m = RC.install(eq)
    if m is None: raise RuntimeError(f'no reference after {how}: {p}')
    return dict(path=p, how=how, floor=m.get('floor'))


def stage_refs(a, cases):
    os.makedirs(os.environ['HOI_REF_DIR'], exist_ok=True)
    os.environ['HERMES_REF_SRC'] = a.ref_src or ''
    tasks = [('ref', a.work, c, None, 0, None) for c in sorted(cases, key=order_key)]
    return run_pool(a, tasks, 'refs')


# ------------------------------------------------------------------------------------------------ prices
def price_dir(a): return os.path.join(a.work, 'prices')


def needed_tables(cases): return sorted({(c['family'], c['M']) for c in cases})


def stage_prices(a, cases):
    from HighOrderIntegration.benchmark import group as BG, prices as PZ
    pd = price_dir(a); os.makedirs(os.path.join(pd, 'csv'), exist_ok=True); os.makedirs(os.path.join(pd, 'json'), exist_ok=True)
    srcs = [s for s in (a.price_src or '').split(',') if s.strip()]
    log = []
    for fam, M in needed_tables(cases):
        p = BG.price_table_path(pd, fam, M)
        if os.path.isfile(p): log.append((fam, M, 'present', p)); continue
        if a.price_mode == 'copy':
            for s in srcs:
                sp = BG.price_table_path(s, fam, M); sj = os.path.join(s, 'json', os.path.basename(sp)[:-4] + '.json')
                if os.path.isfile(sp) and os.path.isfile(sj):
                    shutil.copyfile(sp, p); shutil.copyfile(sj, os.path.join(pd, 'json', os.path.basename(sj))); log.append((fam, M, f'copied {sp}', p)); break
            if os.path.isfile(p): continue
        try:
            BG.measure_prices_stage0([(fam, M)], pd, echo=echo)
            log.append((fam, M, 'measured on ' + (os.uname().nodename if hasattr(os, 'uname') else '?'), p))
        except (Exception, SystemExit) as e:
            echo(f'prices {fam} M={M}: MEASUREMENT FAILED: {type(e).__name__}: {e}'); log.append((fam, M, f'FAILED: {e}', p)); continue
    # every key the stored runs charged that a table lacks -> appended (measured on the table's own protocol)
    want = {}
    for c in cases:
        for f in glob.glob(os.path.join(a.work, 'runs', c['case_id'], '*', 'Nt*.json')):
            r = CO.read_json(f)
            for lst in (r.get('ledger') or [], r.get('bk_kinds') or []):
                for _, k, _n in lst: want.setdefault((c['family'], c['M']), set()).add(k)
    still = []
    for (fam, M), keys in sorted(want.items()):
        from HighOrderIntegration.benchmark import ledger as LG
        if not os.path.isfile(BG.price_table_path(pd, fam, M)): still.append((fam, M, ['(no table)'])); continue
        have = LG.load_prices(fam, M, pd); miss = sorted(k for k in keys if k not in have)
        if not miss: continue
        echo(f'prices {fam} M={M}: {len(miss)} key(s) charged by the runs and absent from the table: {miss[:12]} ... appending')
        try: PZ.append_missing(fam, M, pd, keys=tuple(miss), reason='hermes_1d_rerun: keys charged by the stored runs', verbose=True)
        except Exception as e: echo(f'prices {fam} M={M}: append FAILED: {type(e).__name__}: {e}')
        have = LG.load_prices(fam, M, pd); left = sorted(k for k in keys if k not in have)
        if left: still.append((fam, M, left))
    doc = dict(tables=[dict(family=f, M=M, how=h, path=p, sha256=(_sha(p) if os.path.isfile(p) else None)) for f, M, h, p in log],
               unpriced_after_append=[dict(family=f, M=M, keys=k) for f, M, k in still])
    CO.write_json(os.path.join(pd, 'price_stage_log.json'), doc)
    for f, M, k in still: echo(f'prices {f} M={M}: STILL UNPRICED {k}: those rows get cost_feq null (raw counts kept)')
    return (1 if still else 0), False


# ------------------------------------------------------------------------------------------------ assemble
def stage_assemble(a, cases):
    from HighOrderIntegration.benchmark import group as BG, figures as FG
    import hermes_scheme as HS
    pd = price_dir(a); os.makedirs(a.json_out, exist_ok=True); nbad = 0; summary = []
    for c in cases:
        eq = HC.make_eq(c); prices, ppath, psha = BG.load_price_table(pd, c['family'], c['M'])
        hrk = None; hdoc = None
        sp = os.path.join(a.work, 'search', c['case_id'], 'SSPRK3.json')
        if os.path.isfile(sp): hdoc = CO.read_json(sp).get('h_rk3'); hrk = (hdoc or {}).get('h_rk3')
        searches = {}
        for s in HC.comparators_for(c):
            p = os.path.join(a.work, 'search', c['case_id'], f'{s}.json')
            searches[s] = CO.read_json(p) if os.path.isfile(p) else None
        rows = []; units = {}
        for scheme in (HS.SCHEME_NAME,) + HC.comparators_for(c):
            for f in sorted(glob.glob(os.path.join(a.work, 'runs', c['case_id'], scheme, 'Nt*.json'))):
                r = CO.read_json(f); row = dict(r)
                row.pop('ledger', None); row.pop('ledger_start', None); row.pop('bk_kinds', None); row.pop('bk_kinds_start', None)
                row['raw_run_file'] = os.path.relpath(f, a.work)
                row['ledger_counts'] = r.get('ledger'); row['ledger_counts_at_end_of_start'] = r.get('ledger_start')
                row['bookkeeping_counts_by_kind'] = r.get('bk_kinds')
                row['dt_over_h_rk3'] = (r['dt'] / hrk) if hrk else None
                try:
                    pr = CO.price_record(r, prices); row.update(pr); units.update(pr['unit_prices_used']); row['priced'] = True
                except (KeyError, ValueError) as e:
                    row.update(cost_feq=None, cost_components_feq={}, bookkeeping_excluded_feq=0.0, priced=False, unpriced_reason=str(e)); nbad += 1
                cnt = dict(r.get('counters') or {})
                if scheme == HS.SCHEME_NAME:
                    try: cnt.update(CO.hermes_counts(r))
                    except ValueError as e: echo(f"assemble {c['case_id']}: {e}"); nbad += 1
                    row['equal_error_exact'] = {s: {norm: ((sd or {}).get('search', {}).get(norm, {}).get(str(r['Nt']))) for norm in ('l2', 'linf')}
                                                for s, sd in searches.items()}
                    row['start_dominated'] = bool((r.get('start_fraction') or 0.0) >= 0.25)     # F3 caveat: >= 25 % of [0, T] in the excluded start
                    row.setdefault('q_map', None)
                row['counts'] = {k: int(v) for k, v in cnt.items()
                                 if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v).is_integer()}
                if r.get('kind') != 'timed': row['wall_s'] = None           # probes: single run, no wall (wall_single kept)
                row['run_kind'] = r.get('kind')
                rows.append(row)
        doc = dict(schema=CO.SCHEMA, case=dict(
            case_stem=HC.case_stem(c), M_grid=c['M'], test_group=c['group_words'], family=c['family'], setting=c['setting'],
            title_tex=FG.equation_title(c['family'], eq.params, c['M']), title_tex_all_M=FG.equation_title(c['family'], eq.params),
            T=float(eq.T), h_rk3=hrk, scheme_rules=RULES, cost_convention=CO.COST_CONVENTION, job_id=str(a.job_id), unit_prices=units,
            price_table=ppath, price_table_sha256=psha, h_rk3_detail=hdoc, case_id=c['case_id'], part=c['part'],
            comparator_ladders={s: (sd or {}).get('ladder') for s, sd in searches.items()},
            comparator_ladder_stops={s: (sd or {}).get('ladder_stop') for s, sd in searches.items()},
            notes=('HERMES = plain Picard (rHEM3-base, no net), rules g7_20261024 (+ nan_guard_20261028, bit-identical while every rate is '
                   'finite; g8 = g7 without a net, inventory section 1); fallback = halves (dt/2 + dt/2, a failed piece halved again, depth <= 4, '
                   'no ramp). Reference: semi-discrete Radau IIA rtol 1e-12 (benchmark/refcache), errors at T relative, l2 and max norm. '
                   'h_rk3 = T / N_min, N_min = the smallest whole SSPRK3 step count with a stable run (h_rk3_detail; null when SSPRK3 is unstable '
                   'up to its cap). cost_feq = counts x the (family, M) price table / price of f over the run AFTER the start (start ramp '
                   'excluded, its cost in C_start_feq; cost_feq_with_start beside it), feature builds and bookkeeping excluded, the error '
                   'estimates counted (component est; their norms excluded). The SAME start exclusion is applied to the comparators (their '
                   'ramp start dt/16 ... dt/2 of the first step). Wall: wall_s = median of 3 timed runs after 1 discarded warm-up, raw walls in '
                   'wall_reps; run_kind probe = a bisection probe of the exact equal-error search (one run, wall_s null, wall_single kept). '
                   'equal_error_exact (HERMES rows): per comparator and norm, N* = the smallest whole comparator step count with a stable error '
                   '<= this HERMES error, N* and N* - 1 both measured; never interpolated.')),
            rows=rows)
        p = os.path.join(a.json_out, f"{HC.case_stem(c)}__M{c['M']}.json"); CO.write_json(p, doc)
        summary.append((c['case_id'], len(rows), p))
        echo(f"assemble {c['case_id']}: {len(rows)} rows -> {p}")
    CO.write_json(os.path.join(a.work, 'ASSEMBLE_SUMMARY.json'), dict(cases=summary, unpriced_rows=nbad, convention=CO.COST_CONVENTION))
    return (1 if nbad else 0), False


# ------------------------------------------------------------------------------------------------ plots
def stage_plots(a, cases):
    import subprocess
    if not os.path.isfile(a.plots_script): echo(f'plots: the plot script {a.plots_script} is missing'); return 1, False
    if os.path.exists(a.png_out): echo(f'plots: {a.png_out} exists (the plot script never overwrites): move it aside to redo the plots'); return 1, False
    rc = subprocess.call([sys.executable, '-s', a.plots_script, '--json', a.json_out, '--out', a.png_out])
    echo(f'plots: exit {rc}')
    return (0 if rc == 0 else 1), False


# ------------------------------------------------------------------------------------------------ preflight
def preflight(a, cases):
    bad = HC.check_cases(cases)
    from HighOrderIntegration.integrators.sanaa import rhem3 as R3
    from HighOrderIntegration.benchmark import refcache as RC
    import hermes_scheme as HS
    if not hasattr(R3, 'G7_NAN_GUARD'): bad.append('pinned rhem3 lacks the g7 NaN guard (wrong package on PYTHONPATH)')
    import HighOrderIntegration as _H
    pin = os.path.join(HERE, 'pinned'); pkg = os.path.dirname(os.path.abspath(_H.__file__))
    if os.path.isdir(pin):
        if not pkg.startswith(os.path.abspath(pin) + os.sep): bad.append(f'HighOrderIntegration imported from {pkg}, not from the pinned package under {pin}')
        for pt in glob.glob(os.path.join(pin, '*', 'PATCHED.txt')):
            for line in open(pt):
                if line.startswith('#') or 'shipped_sha256' not in line: continue
                rel = line.split()[0]; want = line.split('shipped_sha256')[1].split()[0]
                f = os.path.join(os.path.dirname(pt), *rel.split('/'))
                if not os.path.isfile(f) or _sha(f) != want: bad.append(f'{f}: sha256 differs from PATCHED.txt')
    elif a.stage != 'preflight' and not a.dry_run and os.environ.get('HERMES_ALLOW_UNPINNED') != '1':
        bad.append(f'no pinned package folder {pin} (laptop tests set HERMES_ALLOW_UNPINNED=1)')
    HS.register()
    nrefs = 0; nsrc = 0
    for c in cases:
        p = RC.cache_path(HC.make_eq(c)); nrefs += os.path.exists(p)
        nsrc += bool(a.ref_src) and os.path.isfile(os.path.join(a.ref_src, os.path.basename(p)))
    ncmp = sum(len(HC.comparators_for(c)) for c in cases); nh = sum(len(c['ladder']) for c in cases)
    echo(f'cases {len(cases)} (part 1: {sum(c["part"] == 1 for c in cases)}, part 2: {sum(c["part"] == 2 for c in cases)}); HERMES rungs {nh}; '
         f'(case, comparator) units {ncmp}')
    echo(f'references: {nrefs} already in the job folder, {nsrc} in the shared cache {a.ref_src or "(none)"}, {len(cases) - nrefs - nsrc} to build')
    echo(f'prices: mode {a.price_mode}; tables needed {needed_tables(cases)}; sources {a.price_src or "(none)"}')
    if not os.path.isfile(a.plots_script): bad.append(f'plot script {a.plots_script} missing')
    if os.path.exists(a.png_out): echo(f'note: png output {a.png_out} exists (plots stage will refuse)')
    for d in (a.work, a.json_out, os.path.dirname(a.png_out), a.log):
        par = d
        while par and not os.path.exists(par): par = os.path.dirname(par)
        if par and not os.access(par, os.W_OK): bad.append(f'{d}: parent {par} not writable')
    for b in bad: echo('PREFLIGHT: ' + b)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('preflight', 'all') + STAGES)
    ap.add_argument('--root', required=True); ap.add_argument('--work', required=True); ap.add_argument('--json-out', required=True)
    ap.add_argument('--png-out', required=True); ap.add_argument('--log', required=True); ap.add_argument('--job-id', default='nojob')
    ap.add_argument('--workers', type=int, default=1); ap.add_argument('--only', default='')
    ap.add_argument('--ref-src', default=''); ap.add_argument('--price-src', default=''); ap.add_argument('--price-mode', choices=('measure', 'copy'), default='measure')
    ap.add_argument('--plots-script', default=''); ap.add_argument('--deadline-h', type=float, default=150.0)
    ap.add_argument('--run-wall-cap-s', type=float, default=3600.0); ap.add_argument('--unit-budget-h', type=float, default=CO.UNIT_BUDGET_H)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if not a.plots_script: a.plots_script = os.path.join(a.root, 'HighOrderIntegration', 'benchmark', 'hermes_1d_rerun_plots', 'hermes_plots.py')
    set_env(a)
    only = set(x for x in a.only.split(',') if x)
    cases = HC.all_cases(only or None)
    if only and not cases: echo(f'--only {a.only}: no case'); return 2
    bad = preflight(a, cases)
    if bad: return 2
    if a.stage == 'preflight' or a.dry_run: echo('PREFLIGHT OK (nothing ran)'); return 0
    for d in (a.work, a.json_out, a.log): os.makedirs(d, exist_ok=True)
    deadline = time.time() + 3600.0 * a.deadline_h
    stages = STAGES if a.stage == 'all' else (a.stage,)
    rc = 0
    for st in stages:
        mk = marker(a, st)
        if os.path.isfile(mk) and st != 'assemble' and not only: echo(f'== {st}: done (marker {mk})'); continue
        echo(f'== {st} ({time.strftime("%Y-%m-%d %H:%M:%S")})'); t0 = time.time()
        if st == 'refs': nf, dl = stage_refs(a, cases)
        elif st == 'hermes':
            nf, dl = run_pool(a, [('hermes', a.work, c, None, a.run_wall_cap_s, deadline) for c in sorted(cases, key=order_key)], 'hermes')
        elif st == 'comparators':
            t = [('cmp', a.work, c, s, a.run_wall_cap_s, deadline, a.unit_budget_h) for c in cases for s in HC.comparators_for(c)]
            nf, dl = run_pool(a, sorted(t, key=lambda x: order_key(x[2], x[3])), 'comparators')
        elif st == 'prices': nf, dl = stage_prices(a, cases)
        elif st == 'assemble': nf, dl = stage_assemble(a, cases)
        else: nf, dl = stage_plots(a, cases)
        echo(f'== {st}: {"OK" if not nf and not dl else ("DEADLINE" if dl else f"{nf} failure(s)")} in {time.time() - t0:.0f} s')
        if dl: return 3
        if nf:
            rc = 1
            if st in ('refs', 'hermes'): echo(f'stop: {st} must be complete before the next stage (failures in {a.work}/failures)'); return 1
        elif not only:
            os.makedirs(os.path.dirname(mk), exist_ok=True); open(mk, 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    return rc


if __name__ == '__main__':
    sys.exit(main())
