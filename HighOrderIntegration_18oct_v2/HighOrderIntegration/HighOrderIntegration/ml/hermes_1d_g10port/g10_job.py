"""g10_job.py -- the ONE mseas job of the 1-D g10 port rerun (spec experiments/spec/HERM_1D_G10PORT_RERUN_spec.md v1; run list and
switch decisions: LOG.md). Stages, each resumable (a run file that exists is read, never rerun; a finished stage is skipped by
its marker):

  preflight   imports, pinned package + rerun code sha256, the NN2 weights sha256, cells, arms, sources; writes nothing
  seed        copies (read only, never overwriting) from the rerun job 1904765's work folder: every stored comparator run of the
              cells (runs/<case>/<comparator>/), its HERMES runs as arm plain_g7_stored, the references, the price tables
  refs        every reference still missing (the 8 new full-T cells) built here (benchmark/refcache.build), in a pool
  rows        the 8 cells the rerun did not run: their stored comparator rows of the full-T comparator campaign (job 1904010 era,
              D/data/comparators/testing/csv/rows/T1{,hiM}/) imported as L2-only search probes (no ledger, no max-norm error,
              another node): accepted only with the same reference (hash), T and setting label; a probe is rerun here when the max
              norm or a timed run is needed, and every result (N*, N* - 1) is a fresh timed run on this node
  identity    plain Picard with every switch at its default, smallest rung of every cell: bit-identical to the stored rerun run
              and to a fresh rerun-scheme run, else the job STOPS (exit 2)
  arms        every arm rung of every cell (plain Picard g10-1d; Picard + NN2 g10-1d with the net in the pieces, high-q cells),
              timed (1 warm-up + median of 3), in a pool
  comparators every (cell, comparator): the stored ladder reused, the exact integer equal-error search against every searched
              arm's rung errors, both norms; new comparator runs only where the search needs them (N*, N* - 1 timed), in a pool
  prices      the price tables: copied (seed) or measured (F4 at M 512, 2048, alone, no pool); every non-alias key the runs charged and a
              table lacks is appended (benchmark/prices.append_missing)
  assemble    one JSON per (arm, cell) in schema hermes_1d_rerun_v1 (+ rule_set, arm, switches), priced from the stored counts
  report      REPORT.md + report_rows.csv: per (case, M), never pooled: old g7 vs new rules at the same dt for each arm, every
              arm rung against its strongest competitor at exact equal error keyed by its error level, both norms; the 7
              losing cells first
  plots       the rerun's plotting script on each arm's JSON folder (a failure is reported, not fatal)
  all         the stages in this order

  python g10_job.py <stage> --root D --old-work W0 --work W --json-out J --png-out P --report-out R --log L --job-id ID
         [--workers N] [--only k1,k2] [--ref-src DIR] [--plots-script PATH] [--deadline-h H] [--run-wall-cap-s S]
         [--unit-budget-h H] [--dry-run]
Exit: 0 every stage ok; 1 a unit / stage failed (the rest written; listed); 2 a guard refused (preflight, identity);
3 the deadline stopped the job (resubmit the same qsub line to resume)."""
import os, sys, json, time, argparse, traceback, shutil, glob, hashlib, math
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
RERUN = os.path.join(os.path.dirname(HERE), 'hermes_1d_rerun')
for _p in (HERE, RERUN):
    if _p not in sys.path: sys.path.insert(0, _p)
import hermes_core as CO
import g10_cases as GC
import g10_core as GK
import g10_refshim as RS

STAGES = ('seed', 'refs', 'rows', 'identity', 'arms', 'comparators', 'prices', 'assemble', 'report', 'plots')
PIN = os.path.join(RERUN, 'pinned', '721cff9d_wt20261103')
# the code this job imports read only from the rerun folder and the pinned package: sha256 at build time (5 Nov 2026)
EXPECT_SHA = {
    os.path.join(RERUN, 'hermes_core.py'): '015890a451bde4dd6f7eabc08a61536bd8384c15d0f892b34310bc8617e9fe7f',
    os.path.join(RERUN, 'hermes_cases.py'): '0caeb4b1d4f35479d004944d6dde28f1172cf8d1bd958dfdcbf0541949b17373',
    os.path.join(RERUN, 'hermes_scheme.py'): '7a0ceadeebaae6084d3ff9a22dfcb08ae671a1ae87bf9caece4e53e6fd0cd1a7',
    os.path.join(PIN, 'HighOrderIntegration', 'integrators', 'sanaa', 'rhem2.py'): '45a5994e86ebbaada34a840536a28e1538162efeb1071a1d154c65e0b394d11f',
    os.path.join(PIN, 'HighOrderIntegration', 'integrators', 'sanaa', 'rhem3.py'): '8ff1e020c185e2a10cddefeb13726b25f1bb675833bf6893c84cfec885bc81b3',
}


def echo(*a, **k): print(*a, flush=True)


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


def models_dir(): return os.environ.get('HOI_MODELS') or ''


# ------------------------------------------------------------------------------------------------ pool
def _init_worker(env):
    os.environ.update(env)
    RS.RefSpecShim.install()                          # a forked worker inherits the parent's shim (no-op); a spawned one installs it
    try:
        import torch; torch.set_num_threads(1)
    except Exception: pass


def _unit(args):
    kind, root, case, scheme, cap, deadline, budget = args
    t0 = time.time()
    try:
        if kind == 'ref': out = ref_unit(case)
        elif kind == 'identity': out = GK.identity_unit(root, case)
        elif kind == 'arm': out = GK.arm_unit(root, case, scheme, cap, deadline)
        else: out = GK.comparator_unit(root, case, scheme, cap, deadline, unit_budget_h=budget)
        return dict(ok=True, kind=kind, case=case['case_id'], scheme=scheme, s=time.time() - t0, out=out)
    except CO.DeadlineReached as e:
        return dict(ok=False, deadline=True, kind=kind, case=case['case_id'], scheme=scheme, err=str(e))
    except Exception as e:
        return dict(ok=False, kind=kind, case=case['case_id'], scheme=scheme, err=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-3000:])


def run_pool(a, tasks, label):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    if not tasks: echo(f'{label}: nothing to do'); return 0, False
    echo(f'{label}: {len(tasks)} unit(s) on {a.workers} worker(s)')
    keys = ('HOI_REF_DIR', 'HOI_REF_NOBUILD', 'PYTHONPATH', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'HOI_MODELS',
            'HOI_BACKEND', 'G10_REF_SRC', RS.LOG_ENV)
    env = {k: os.environ[k] for k in keys if k in os.environ}
    nf = 0; dl = False; done = 0; pool = None
    if a.workers <= 1: it = map(_unit, tasks)
    else:
        ctx = mp.get_context('fork' if os.name == 'posix' else 'spawn')
        pool = ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init_worker, initargs=(env,))
        futs = {pool.submit(_unit, t): t for t in tasks}
        def _it():
            for f in as_completed(futs):
                t = futs[f]
                try: yield f.result()
                except BrokenProcessPool as e: yield dict(ok=False, kind=t[0], case=t[2]['case_id'], scheme=t[3], err=f'worker process died (BrokenProcessPool): {e}')
                except Exception as e: yield dict(ok=False, kind=t[0], case=t[2]['case_id'], scheme=t[3], err=f'{type(e).__name__}: {e}')
        it = _it()
    try:
        for r in it:
            done += 1
            if r['ok']: echo(f"{label} [{done}/{len(tasks)}] OK   {r['case']} {r['scheme'] or ''} {r['s']:.0f} s")
            else:
                if r.get('deadline'): dl = True; echo(f"{label} [{done}/{len(tasks)}] DEADLINE {r['case']} {r['scheme'] or ''}"); continue
                nf += 1; echo(f"{label} [{done}/{len(tasks)}] FAIL {r['case']} {r['scheme'] or ''}: {r['err']}")
                CO.write_json(os.path.join(a.work, 'failures', f"{label}__{r['case']}__{r['scheme'] or 'x'}.json"), r)
    finally:
        if pool is not None: pool.shutdown(wait=True, cancel_futures=True)
    return nf, dl


def order_key(case, scheme=None):
    w = case['M'] * len(case['ladder'])
    if scheme in ('SDIRK3', 'ARK3-NI', 'ROS3P', 'EXPRB43', 'ETDRK4', 'BDF4'): w *= 4
    if scheme == 'nn2_g10': w *= 3
    if not case['in_rerun'] and scheme in GC.COMPARATORS: w *= 8          # new settings: full new comparator ladders
    return -w


# ------------------------------------------------------------------------------------------------ seed
def _copy_new(src, dst):
    if os.path.exists(dst): return False
    os.makedirs(os.path.dirname(dst), exist_ok=True); tmp = dst + f'.tmp{os.getpid()}'
    shutil.copyfile(src, tmp); os.replace(tmp, dst); return True


def stage_seed(a, cells):
    from HighOrderIntegration.benchmark import refcache as RC, group as BG
    import hermes_cases as HC
    W0 = a.old_work; log = dict(old_work=W0, runs={}, references={}, prices=[])
    if not os.path.isdir(W0): echo(f'seed: the rerun work folder {W0} does not exist'); return 1, False
    for c in cells:
        cid = c['case_id']; n = {}
        for s in GC.COMPARATORS + ('HERMES',):
            d0 = os.path.join(W0, 'runs', cid, s)
            if not os.path.isdir(d0): continue
            dd = os.path.join(a.work, 'runs', cid, s if s != 'HERMES' else GC.arm_dir(GC.STORED_ARM))
            k = 0
            for f in sorted(glob.glob(os.path.join(d0, 'Nt*.json'))): k += _copy_new(f, os.path.join(dd, os.path.basename(f)))
            n[s] = dict(copied=k, present=len(glob.glob(os.path.join(dd, 'Nt*.json'))))
        log['runs'][cid] = n
        p = RC.cache_path(HC.make_eq(c)); sp = os.path.join(W0, 'references', os.path.basename(p))
        log['references'][cid] = ('copied' if _copy_new(sp, p) else 'present') if os.path.isfile(sp) else ('present' if os.path.isfile(p) else 'absent (refs stage builds it)')
    fams = sorted({c['family'] for c in cells}); pd = os.path.join(a.work, 'prices')
    for f in fams:
        for sp in sorted(glob.glob(os.path.join(W0, 'prices', 'csv', f'prices_{BG.price_table_name(f)}_M*.csv'))):
            sj = os.path.join(W0, 'prices', 'json', os.path.basename(sp)[:-4] + '.json')
            if not os.path.isfile(sj): continue
            dp = os.path.join(pd, 'csv', os.path.basename(sp)); dj = os.path.join(pd, 'json', os.path.basename(sj))
            if os.path.exists(dp) != os.path.exists(dj): echo(f'seed: half a price table at {dp} / {dj}: refused'); return 1, False
            if not os.path.exists(dp): _copy_new(sp, dp); _copy_new(sj, dj)
            log['prices'].append(dict(table=os.path.basename(sp), src=sp, sha256=_sha(dp)))
    pl = os.path.join(W0, 'prices', 'price_stage_log.json')
    if os.path.isfile(pl): _copy_new(pl, os.path.join(pd, 'price_stage_log_job1904765.json'))
    CO.write_json(os.path.join(a.work, 'SEED_LOG.json'), log)
    for cid, n in log['runs'].items(): echo(f"seed {cid}: " + ', '.join(f"{s} {v['present']}" for s, v in n.items()) + f"; reference {log['references'][cid]}")
    echo(f"seed: {len(log['prices'])} price tables")
    return 0, False


# ------------------------------------------------------------------------------------------------ refs
def ref_unit(case):
    from HighOrderIntegration.benchmark import refcache as RC
    import hermes_cases as HC
    eq = HC.make_eq(case); p = RC.cache_path(eq); how = 'present'
    if not os.path.exists(p):
        for src in [s for s in os.environ.get('G10_REF_SRC', '').split(os.pathsep) if s]:
            sp = os.path.join(src, os.path.basename(p))
            if os.path.isfile(sp): _copy_new(sp, p); how = f'copied from {sp}'; break
        else: _, how = RC.build(eq)
    m = RC.install(eq)
    if m is None: raise RuntimeError(f'no reference after {how}: {p}')
    return dict(path=p, how=how, floor=m.get('floor'))


ROW_FIELDS_SKIP = ('w_ft', 'cost_start')


def _num(x):
    try: return float(x)
    except (TypeError, ValueError): return float('nan')


def stage_rows(a, cells):
    import csv as _csv
    from HighOrderIntegration.benchmark import refcache as RC
    from HighOrderIntegration.integrators.base import Counters
    from HighOrderIntegration.io.naming import physics_label
    import hermes_cases as HC
    log = {}
    if not a.rows_dir or not os.path.isdir(a.rows_dir):
        echo(f'rows: no rows folder {a.rows_dir!r}: the new cells search fresh'); return 0, False
    for c in cells:
        if c['in_rerun']: continue
        eq = HC.make_eq(c); m = RC.install(eq)
        if m is None: echo(f"rows {c['case_id']}: no reference installed (refs stage first)"); return 1, False
        h = m.get('hash'); lab = physics_label(eq); n = {}
        for s in HC.comparators_for(c):
            k = dict(imported=0, present=0, ref_hash_mismatch=0, other_mismatch=0)
            for f in sorted(glob.glob(os.path.join(a.rows_dir, '*', f"{lab}__N{c['M']}_Nt*__{s}.csv"))):
                with open(f, newline='') as fh: rr = list(_csv.DictReader(fh))
                if len(rr) != 1: k['other_mismatch'] += 1; continue
                r = rr[0]; Nt = int(float(r['Nt']))
                dst = CO.run_path(a.work, c['case_id'], s, Nt)
                if os.path.exists(dst): k['present'] += 1; continue
                if r.get('ref_hash') != h: k['ref_hash_mismatch'] += 1; continue
                if r.get('scheme') != s or abs(_num(r.get('T')) - float(eq.T)) > 1e-12 or not r.get('label', '').startswith(lab) or int(float(r.get('M', -1))) != c['M']:
                    k['other_mismatch'] += 1; continue
                e2 = _num(r.get('err')); st_ = str(r.get('stable')) == 'True' and math.isfinite(e2)
                rej = str(r.get('rejected_regime')) == 'True'
                cnt = {kk: int(_num(r[kk])) for kk in Counters.FIELDS if kk not in ROW_FIELDS_SKIP and kk in r and math.isfinite(_num(r[kk]))}
                rec = dict(scheme=s, Nt=Nt, dt=float(eq.T) / Nt, T=float(eq.T), err_T_rel_l2=(e2 if st_ else None), err_T_rel_linf=None,
                           stable=st_, rejected_regime=rej, status=('rejected_regime' if rej else 'ok') if st_ else ('failed' if r.get('fail') else 'unstable'),
                           fail=r.get('fail') or '', counters=cnt, ledger=[], ledger_start=[], bk_kinds=[], kind='probe', wall_s=None,
                           wall_single=_num(r.get('wall')), wall_rule='stored row of another job (not a wall of this job)', wall_reps=[],
                           row_probe=True, source_file=f, source_node=r.get('node'), source_git=r.get('git_hash'), ref_hash=r.get('ref_hash'),
                           ref_path=r.get('ref_path'), note='L2-only search probe: never priced, never a result; rerun when the max norm or a timed run is needed')
                CO.write_json(dst, rec); k['imported'] += 1
            n[s] = k
        log[c['case_id']] = dict(label=lab, ref_hash=h, comparators=n)
        echo(f"rows {c['case_id']}: " + ', '.join(f"{s} {v['imported']} (+{v['present']} present, ref mismatch {v['ref_hash_mismatch']}, other {v['other_mismatch']})" for s, v in n.items()))
    CO.write_json(os.path.join(a.work, 'ROWS_IMPORT_LOG.json'), dict(rows_dir=a.rows_dir, cells=log))
    return 0, False


def stage_refs(a, cells):
    os.makedirs(os.environ['HOI_REF_DIR'], exist_ok=True)
    os.environ['G10_REF_SRC'] = os.pathsep.join(s for s in (os.path.join(a.old_work, 'references'), a.ref_src) if s)
    return run_pool(a, [('ref', a.work, c, None, 0, None, None) for c in sorted(cells, key=order_key)], 'refs')


# ------------------------------------------------------------------------------------------------ prices
def price_dir(a): return os.path.join(a.work, 'prices')


def stage_prices(a, cells):
    from HighOrderIntegration.benchmark import group as BG, prices as PZ, ledger as LG
    pd = price_dir(a); os.makedirs(os.path.join(pd, 'csv'), exist_ok=True); os.makedirs(os.path.join(pd, 'json'), exist_ok=True)
    log = []
    for fam, M in sorted({(c['family'], c['M']) for c in cells}):
        p = BG.price_table_path(pd, fam, M)
        if os.path.isfile(p): log.append((fam, M, 'present (seeded from job 1904765 or measured earlier)', p)); continue
        try:
            BG.measure_prices_stage0([(fam, M)], pd, echo=echo)
            log.append((fam, M, 'measured on ' + (os.uname().nodename if hasattr(os, 'uname') else '?'), p))
        except (Exception, SystemExit) as e:
            echo(f'prices {fam} M={M}: MEASUREMENT FAILED: {type(e).__name__}: {e}'); log.append((fam, M, f'FAILED: {e}', p))
    want = {}
    for c in cells:
        for f in glob.glob(os.path.join(a.work, 'runs', c['case_id'], '*', 'Nt*.json')):
            r = CO.read_json(f)
            for lst in (r.get('ledger') or [], r.get('bk_kinds') or []):
                for comp, k, _n in lst:
                    if GK.is_alias_key(k) or str(k).startswith('nn[') or comp == 'feat' or str(k).startswith('feat['): continue
                    want.setdefault((c['family'], c['M']), set()).add(k)
    still = []
    for (fam, M), keys in sorted(want.items()):
        if not os.path.isfile(BG.price_table_path(pd, fam, M)): still.append((fam, M, ['(no table)'])); continue
        have = LG.load_prices(fam, M, pd); miss = sorted(k for k in keys if k not in have)
        if not miss: continue
        echo(f'prices {fam} M={M}: {len(miss)} key(s) charged by the runs and absent from the table: {miss[:12]} ... appending')
        try: PZ.append_missing(fam, M, pd, keys=tuple(miss), reason='hermes_1d_g10port: keys charged by the stored runs', verbose=True)
        except Exception as e: echo(f'prices {fam} M={M}: append FAILED: {type(e).__name__}: {e}')
        have = LG.load_prices(fam, M, pd); left = sorted(k for k in keys if k not in have)
        if left: still.append((fam, M, left))
    doc = dict(tables=[dict(family=f, M=M, how=h, path=p, sha256=(_sha(p) if os.path.isfile(p) else None)) for f, M, h, p in log],
               unpriced_after_append=[dict(family=f, M=M, keys=k) for f, M, k in still],
               aliases='f_fd, f_fd_base -> f; fdnorm[n=..] -> norm[n=..]; nn[...] -> arithmetic price (group.nn_arith_overrides)')
    CO.write_json(os.path.join(pd, 'price_stage_log_g10port.json'), doc)
    for f, M, k in still: echo(f'prices {f} M={M}: STILL UNPRICED {k}: those rows get cost_feq null (raw counts kept)')
    return (1 if still else 0), False


# ------------------------------------------------------------------------------------------------ assemble
def _searches(a, c):
    out = {}
    import hermes_cases as HC
    for s in HC.comparators_for(c):
        p = os.path.join(a.work, 'search', c['case_id'], f'{s}.json')
        out[s] = CO.read_json(p) if os.path.isfile(p) else None
    return out


def _row(a, c, r, f, prices, scheme_name):
    row = dict(r)
    for k in ('ledger', 'ledger_start', 'bk_kinds', 'bk_kinds_start'): row.pop(k, None)
    row['raw_run_file'] = os.path.relpath(f, a.work)
    row['ledger_counts'] = r.get('ledger'); row['ledger_counts_at_end_of_start'] = r.get('ledger_start'); row['bookkeeping_counts_by_kind'] = r.get('bk_kinds')
    try:
        pr = GK.price_arm_record(r, prices, c['family'], c['M'], price_dir(a), models_dir() or None); row.update(pr); row['priced'] = True
    except Exception as e:
        row.update(cost_feq=None, cost_components_feq={}, bookkeeping_excluded_feq=0.0, priced=False, unpriced_reason=f'{type(e).__name__}: {e}')
    cnt = dict(r.get('counters') or {})
    if scheme_name == 'HERMES':
        try: cnt.update(CO.hermes_counts(r))
        except ValueError as e: row['counts_error'] = str(e)
        g = r.get('g10_counts') or {}
        cnt.update({k: int(v) for k, v in g.items()})
        row['start_dominated'] = bool((r.get('start_fraction') or 0.0) >= 0.25)
        row.setdefault('q_map', None)
    row['counts'] = {k: int(v) for k, v in cnt.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v).is_integer()}
    if r.get('kind') != 'timed': row['wall_s'] = None
    row['run_kind'] = r.get('kind')
    return row


def stage_assemble(a, cells):
    from HighOrderIntegration.benchmark import group as BG, figures as FG
    import hermes_cases as HC
    nbad = 0; summary = []
    for c in cells:
        eq = HC.make_eq(c); prices, ppath, psha = BG.load_price_table(price_dir(a), c['family'], c['M'])
        searches = _searches(a, c); hd = (searches.get('SSPRK3') or {}).get('h_rk3'); hrk = (hd or {}).get('h_rk3')
        cmp_rows = []
        for s in HC.comparators_for(c):
            for f in sorted(glob.glob(os.path.join(a.work, 'runs', c['case_id'], s, 'Nt*.json'))):
                rj = CO.read_json(f)
                if rj.get('row_probe'): continue          # an unreplaced stored row: a search probe only (search files keep it)
                row = _row(a, c, rj, f, prices, s); row['dt_over_h_rk3'] = (row['dt'] / hrk) if hrk else None
                nbad += not row['priced']; cmp_rows.append(row)
        for arm, ad in GC.ARMS.items():
            files = sorted(glob.glob(os.path.join(a.work, 'runs', c['case_id'], GC.arm_dir(arm), 'Nt*.json')))
            if not files: continue
            rows = []
            for f in files:
                r = CO.read_json(f); row = _row(a, c, r, f, prices, 'HERMES'); row['scheme'] = 'HERMES'; row['arm'] = arm
                row['rule_set'] = r.get('rule_set') or ('g7' if arm == GC.STORED_ARM else None)
                row['dt_over_h_rk3'] = (row['dt'] / hrk) if hrk else None
                row['equal_error_exact'] = {s: {n: ((sd or {}).get('search', {}).get(arm, {}).get(n, {}).get(str(r['Nt']))) for n in ('l2', 'linf')}
                                            for s, sd in searches.items()}
                nbad += not row['priced']; rows.append(row)
            rs = rows[0].get('rule_set') or 'g7'
            doc = dict(schema=CO.SCHEMA, case=dict(
                case_stem=HC.case_stem(c), M_grid=c['M'], test_group=c['group_words'], family=c['family'], setting=c['setting'],
                title_tex=FG.equation_title(c['family'], eq.params, c['M']), title_tex_all_M=FG.equation_title(c['family'], eq.params),
                T=float(eq.T), h_rk3=hrk, scheme_rules=('g10-1d_20261105' if rs == 'g10-1d' else 'g7_20261024'), rule_set=rs, arm=arm,
                arm_words=ad['words'], switches=dict(rows[0].get('switches') or {}), not_ported=dict(GK.G.NOT_PORTED),
                cost_convention=CO.COST_CONVENTION, job_id=str(a.job_id), unit_prices={}, price_table=ppath, price_table_sha256=psha,
                h_rk3_detail=hd, case_id=c['case_id'], words=c['words'], losing_cell=c['losing'], low_q_flag=c['low_q_flag'],
                nn2_net=(GC.NN2_NET if GC.ARMS[arm]['opts'].get('pass_net') else None),
                nn2_net_sha256=(GC.NN2_NET_SHA256 if GC.ARMS[arm]['opts'].get('pass_net') else None),
                comparator_ladders={s: (sd or {}).get('ladder') for s, sd in searches.items()},
                comparator_ladder_stops={s: (sd or {}).get('ladder_stop') for s, sd in searches.items()},
                notes=('Arm: ' + ad['words'] + '. Rule set ' + rs + ' (switches in the case and every row; inexact solves and warm start '
                       'do not apply in 1-D: direct banded solves). Fallback: halves (dt/2 + dt/2, re-halved to depth <= 4, no ramp). '
                       'Costing hermes_1d_v1 as job 1904765 (start excluded, its own column; features and bookkeeping excluded; '
                       'estimates counted; FD J.f: f_fd priced as f, fdnorm as norm; the net at its arithmetic price). Equal error: '
                       'exact integer search, N* and N* - 1 measured, never interpolated. Comparator runs reused from job 1904765 '
                       'where stored.')),
                rows=rows + cmp_rows)
            for r in doc['rows']:
                for k, v in (r.get('unit_prices_used') or {}).items(): doc['case']['unit_prices'][k] = v
            p = os.path.join(a.json_out, arm, f"{HC.case_stem(c)}__M{c['M']}.json"); CO.write_json(p, doc)
            summary.append((c['case_id'], arm, len(rows), len(cmp_rows), p))
            echo(f"assemble {c['case_id']} {arm}: {len(rows)} arm rows + {len(cmp_rows)} comparator rows -> {p}")
    CO.write_json(os.path.join(a.work, 'ASSEMBLE_SUMMARY.json'), dict(files=summary, unpriced_rows=nbad, convention=CO.COST_CONVENTION))
    return (1 if nbad else 0), False


# ------------------------------------------------------------------------------------------------ report / plots
def stage_report(a, cells):
    import g10_report as RP
    return RP.write_report(a, cells), False


def stage_plots(a, cells):
    import subprocess
    if not os.path.isfile(a.plots_script): echo(f'plots: the plot script {a.plots_script} is missing (not fatal)'); return 0, False
    rc_all = 0
    for arm in GC.ARMS:
        jd = os.path.join(a.json_out, arm); pd = os.path.join(a.png_out, arm)
        if not os.path.isdir(jd): continue
        if os.path.exists(pd): echo(f'plots {arm}: {pd} exists (never overwritten)'); continue
        rc = subprocess.call([sys.executable, '-s', a.plots_script, '--json', jd, '--out', pd])
        echo(f'plots {arm}: exit {rc}'); rc_all |= (rc != 0)
    if rc_all: echo('plots: at least one arm failed (not fatal: the JSON and the report are the results)')
    return 0, False


# ------------------------------------------------------------------------------------------------ preflight
def preflight(a, cells):
    bad = GC.check_cells(cells)
    import HighOrderIntegration as _H
    pkg = os.path.dirname(os.path.abspath(_H.__file__))
    laptop = os.environ.get('G10_LAPTOP_TEST') == '1'
    if not laptop:
        if not pkg.startswith(os.path.abspath(PIN) + os.sep): bad.append(f'HighOrderIntegration imported from {pkg}, not from the pinned package {PIN}')
        for f, want in EXPECT_SHA.items():
            if not os.path.isfile(f): bad.append(f'missing {f}')
            elif _sha(f) != want: bad.append(f'{f}: sha256 {_sha(f)} != the build-time {want}')
        w = os.path.join(models_dir(), GC.NN2_NET, 'weights.pt')
        if not os.path.isfile(w): bad.append(f'NN2 weights missing: {w} (HOI_MODELS={models_dir()})')
        elif _sha(w) != GC.NN2_NET_SHA256: bad.append(f'NN2 weights {w}: sha256 {_sha(w)} != {GC.NN2_NET_SHA256} (the deployed n2_v3_loop1)')
        if not os.path.isdir(a.old_work): bad.append(f'the rerun work folder {a.old_work} is missing')
        bad += RS.pinned_problems(pkg)                # the files the reference-spec shim depends on (30 Oct pins)
    try: echo(f'reference-spec shim {RS.REF_SHIM_RULE}: BistableBurgers1D defaults ic/fw = {RS.bistable_defaults()}')
    except Exception as e: bad.append(f'reference-spec shim: {type(e).__name__}: {e}')
    from HighOrderIntegration.integrators.sanaa import rhem3 as R3
    if not hasattr(R3, 'G7_NAN_GUARD'): bad.append('pinned rhem3 lacks the g7 NaN guard')
    import g10_scheme as G                            # the patches are applied at import (anchors asserted)
    nrun = sum(len(c['ladder']) * len(c['arms']) for c in cells)
    echo(f'cells {len(cells)} (losing {sum(c["losing"] for c in cells)}, new settings (no stored comparators) {sum(not c["in_rerun"] for c in cells)}); arms run {GC.RUN_ARMS}; '
         f'arm rungs {nrun}; searched arms {GC.SEARCH_ARMS}; (cell, comparator) units {len(cells) * len(GC.COMPARATORS)}')
    if os.path.isdir(a.old_work):
        ns = sum(len(glob.glob(os.path.join(a.old_work, 'runs', c['case_id'], s, 'Nt*.json'))) for c in cells for s in GC.COMPARATORS)
        nh = sum(len(glob.glob(os.path.join(a.old_work, 'runs', c['case_id'], 'HERMES', 'Nt*.json'))) for c in cells)
        echo(f'stored rerun runs available: {ns} comparator, {nh} HERMES (old work {a.old_work})')
    for d in (a.work, a.json_out, a.png_out, a.report_out, a.log):
        par = d
        while par and not os.path.exists(par): par = os.path.dirname(par)
        if par and not os.access(par, os.W_OK): bad.append(f'{d}: parent {par} not writable')
    for b in bad: echo('PREFLIGHT: ' + b)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('preflight', 'all') + STAGES)
    for k in ('--root', '--old-work', '--work', '--json-out', '--png-out', '--report-out', '--log'): ap.add_argument(k, required=True)
    ap.add_argument('--job-id', default='nojob'); ap.add_argument('--workers', type=int, default=1); ap.add_argument('--only', default='')
    ap.add_argument('--rows-dir', default='');
    ap.add_argument('--ref-src', default=''); ap.add_argument('--plots-script', default='')
    ap.add_argument('--deadline-h', type=float, default=150.0); ap.add_argument('--run-wall-cap-s', type=float, default=3600.0)
    ap.add_argument('--unit-budget-h', type=float, default=CO.UNIT_BUDGET_H); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if not a.plots_script: a.plots_script = os.path.join(RERUN, 'plots', 'hermes_plots.py')
    set_env(a)
    only = set(x for x in a.only.split(',') if x)
    cells = GC.all_cells(only or None)
    if only and not cells: echo(f'--only {a.only}: no cell'); return 2
    bad = preflight(a, cells)
    if bad: return 2
    if a.stage == 'preflight' or a.dry_run: echo('PREFLIGHT OK (nothing ran)'); return 0
    for d in (a.work, a.json_out, a.report_out, a.log): os.makedirs(d, exist_ok=True)
    os.environ[RS.LOG_ENV] = os.path.join(a.work, 'ref_spec_shim', 'uses.jsonl')
    RS.RefSpecShim.install()                          # option A (Sanaa 30 Oct), extended to this job: before any refcache.install / pool
    deadline = time.time() + 3600.0 * a.deadline_h
    stages = STAGES if a.stage == 'all' else (a.stage,)
    rc = 0
    for st in stages:
        mk = marker(a, st)
        if os.path.isfile(mk) and st not in ('assemble', 'report', 'plots') and not only: echo(f'== {st}: done (marker {mk})'); continue
        echo(f'== {st} ({time.strftime("%Y-%m-%d %H:%M:%S")})'); t0 = time.time()
        if st == 'seed': nf, dl = stage_seed(a, cells)
        elif st == 'refs': nf, dl = stage_refs(a, cells)
        elif st == 'rows': nf, dl = stage_rows(a, cells)
        elif st == 'identity':
            nf, dl = run_pool(a, [('identity', a.work, c, None, 0, None, None) for c in sorted(cells, key=order_key)], 'identity')
            if nf: echo('STOP: the identity check failed (the tree does not reproduce the rerun at the defaults): see failures/ and identity/'); return 2
        elif st == 'arms':
            t = [('arm', a.work, c, arm, a.run_wall_cap_s, deadline, None) for c in cells for arm in c['arms']]
            nf, dl = run_pool(a, sorted(t, key=lambda x: order_key(x[2], x[3])), 'arms')
        elif st == 'comparators':
            import hermes_cases as HC
            t = [('cmp', a.work, c, s, a.run_wall_cap_s, deadline, a.unit_budget_h) for c in cells for s in HC.comparators_for(c)]
            nf, dl = run_pool(a, sorted(t, key=lambda x: order_key(x[2], x[3])), 'comparators')
        elif st == 'prices': nf, dl = stage_prices(a, cells)
        elif st == 'assemble': nf, dl = stage_assemble(a, cells)
        elif st == 'report': nf, dl = stage_report(a, cells)
        else: nf, dl = stage_plots(a, cells)
        echo(f'== {st}: {"OK" if not nf and not dl else ("DEADLINE" if dl else f"{nf} failure(s)")} in {time.time() - t0:.0f} s')
        if dl: return 3
        if nf:
            rc = 1
            if st in ('seed', 'refs', 'arms'): echo(f'stop: {st} must be complete before the next stage (failures in {a.work}/failures)'); return 1
        elif not only:
            os.makedirs(os.path.dirname(mk), exist_ok=True); open(mk, 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    return rc


if __name__ == '__main__':
    sys.exit(main())
