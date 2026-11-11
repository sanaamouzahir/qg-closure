"""lform_recost_job.py -- RE-COSTING ONLY (no scheme is run): re-measure the 1-D price tables with the 10 Nov L-form code
(equations/operators.py LFORM_MODE; cost items 1 + 2 of herm_1d_g7_cost_optimizations_20261110.md) and re-price the STORED
ledgers of job 1904765 (HERMES rerun, rules g7_20261024, halves: HERMES + the 8 comparators ARK3, ARK3-NI, SDIRK3, SSPRK3,
ETDRK4, EXPRB43, ROS3P, BDF4, every stored run file).

STAGES (resumable: a finished stage / table is kept and skipped)
  preflight  the 1904765 run folders (raw runs, per-case JSONs, its price tables), the package switch, the plan; writes nothing
             with --dry-run
  prices     for MODE in legacy, vec, analytic: every (family, M) table of job 1904765, measured ALONE and single-threaded by the
             SAME CLI and protocol as 1904765 (benchmark.group.measure_prices_stage0: benchmark/prices.py --state u0
             --gmres-m-max 1000), with HOI_LFORM=MODE in the child's environment -> <out>/prices_<MODE>/csv|json; then every key
             the stored runs charged and a table lacks is appended (benchmark/prices.append_missing, in-process, same MODE).
               legacy   = the pre-10-Nov code path (loop scatter + probes): the A/B baseline measured on THIS node
               vec      = item 1 only (vectorised scatter; bit-identical operators)
               analytic = items 1 + 2 (vectorised scatter + closed-form conduction Jacobian) = the new default
  recost     every stored run file runs/<case>/<scheme>/Nt*.json of the 1904765 work folder priced by hermes_core.price_record
             (the SAME function the 1904765 assemble stage used) under: its ORIGINAL table (consistency check: must reproduce the
             stored per-case cost_feq to 1e-12 relative, else the row is flagged and the job exits 1) and the three new tables.
             Equal-error pairs: the stored N* of every (HERMES run, comparator, norm) (per-case JSON equal_error_exact; never
             re-searched), ratio = HERMES cost / comparator cost at N*, under every table.
OUTPUT (<out> = R/csv/HERMES_1d_rerun/lform_speed_recost_job1904765/<RUN>, JSON in R/json/..., log in R/log/...)
  <out>/prices_{legacy,vec,analytic}/csv|json/prices_<F>_M<M>.csv|json   the three re-measured tables
  <out>/unit_prices.csv     per (family, M): f seconds and the f-unit prices of L_form[*], jac_assemble[*], jv, jv_stiff, cond,
                            kappa under stored / legacy / vec / analytic
  <out>/recost_runs.csv     one row per stored run: case, scheme, Nt, status, errors, cost_feq stored / old-table check / legacy /
                            vec / analytic, the L_form and jac_assemble f-eq inside each, factors vec/legacy and analytic/legacy
  <out>/recost_pairs.csv    one row per (HERMES run, comparator, norm) with a stored N*: ratio stored / legacy / vec / analytic
  <out>/recost_by_scheme.csv  per (case, M, scheme): every run's factor (no pooling across cases; min / max over the runs of the cell)
  <json>/<case_stem>__M<M>.json   per case: the rows above (schema lform_recost_v1)
  <out>/SUMMARY.json        tables, counts, reproduction check, flags
Exit: 0 ok; 1 a table / row failed or the reproduction check failed (listed; everything else written); 2 a guard refused.
  python lform_recost_job.py <stage|all|preflight> --src-work W --src-json J --out O --json-out JO [--only case_id,...] [--dry-run]"""
import os, sys, json, csv, glob, time, math, argparse, hashlib
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

MODES = ('legacy', 'vec', 'analytic')
REPRO_TOL = 1e-12
SCHEMA = 'lform_recost_v1'
PRICE_KEYS_REPORTED = ('f', 'jv', 'jv_stiff', 'cond', 'kappa', 'L_apply')     # + every L_form[*] / jac_assemble[*] key present


def echo(*a, **k):
    """print + flush; accepts print's keywords (benchmark/group.py measure_prices_stage0 calls echo(..., flush=True):
    the 1-arg signature failed every table of job 1906625 with TypeError)"""
    k['flush'] = True; print(*a, **k)


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def read_json(p):
    with open(p) as fh: return json.load(fh)


def write_json(p, doc):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = p + '.tmp'
    with open(tmp, 'w', newline='\n') as fh: json.dump(doc, fh, indent=1, default=str)
    os.replace(tmp, p)


def write_csv(p, rows, cols=None):
    os.makedirs(os.path.dirname(p), exist_ok=True); cols = cols or (list(rows[0]) if rows else ['empty'])
    tmp = p + '.tmp'
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator='\n'); w.writeheader()
        for r in rows: w.writerow({k: r.get(k) for k in cols})
    os.replace(tmp, p)


def _co():
    """hermes_core of the pinned package (price_record: the 1904765 assemble function)"""
    import importlib
    import HighOrderIntegration
    d = os.path.join(os.path.dirname(HighOrderIntegration.__file__), 'ml', 'hermes_1d_rerun')
    if d not in sys.path: sys.path.insert(0, d)
    return importlib.import_module('hermes_core')


# ------------------------------------------------------------------------------------------------ inputs of job 1904765
def case_files(a):
    fs = sorted(glob.glob(os.path.join(a.src_json, '*__M*.json')))
    if a.only: fs = [f for f in fs if any(k in os.path.basename(f) or k == read_json(f)['case']['case_id'] for k in a.only)]
    return fs


def needed_tables(a):
    out = set()
    for f in case_files(a):
        c = read_json(f)['case']; out.add((c['family'], int(c['M_grid'])))
    return sorted(out)


def charged_keys(a):
    """{(family, M): keys} charged by the stored runs (ledger + bookkeeping kinds), from the raw run files"""
    want = {}
    for f in case_files(a):
        d = read_json(f); c = d['case']; fm = (c['family'], int(c['M_grid']))
        for r in d['rows']:
            for lst in (r.get('ledger_counts') or [], r.get('bookkeeping_counts_by_kind') or []):
                for _, k, _n in lst: want.setdefault(fm, set()).add(k)
    return want


# ------------------------------------------------------------------------------------------------ prices
def price_dir(a, mode): return os.path.join(a.out, f'prices_{mode}')


def stage_prices(a):
    from HighOrderIntegration.benchmark import group as BG, prices as PZ, ledger as LG
    from HighOrderIntegration.equations import operators as op
    needs = needed_tables(a); want = charged_keys(a); bad = []
    for mode in MODES:
        pd = price_dir(a, mode)
        for sub in ('csv', 'json'): os.makedirs(os.path.join(pd, sub), exist_ok=True)
        os.environ['HOI_LFORM'] = mode                        # inherited by the measuring child (measure_prices_stage0 copies os.environ)
        echo(f'prices MODE={mode}: {len(needs)} tables -> {pd}')
        for fam, M in needs:
            try: BG.measure_prices_stage0([(fam, M)], pd, echo=echo)
            except (Exception, SystemExit) as e: echo(f'prices MODE={mode} {fam} M={M}: FAILED {type(e).__name__}: {e}'); bad.append((mode, fam, M, str(e))); continue
        old = op.set_lform_mode(mode)                          # in-process appends measure under the same mode
        try:
            for (fam, M), keys in sorted(want.items()):
                if not os.path.isfile(BG.price_table_path(pd, fam, M)): continue
                miss = sorted(k for k in keys if k not in LG.load_prices(fam, M, pd))
                if not miss: continue
                echo(f'prices MODE={mode} {fam} M={M}: appending {len(miss)} key(s) charged by the stored runs: {miss[:10]}')
                try: PZ.append_missing(fam, M, pd, keys=tuple(miss), reason=f'lform recost (HOI_LFORM={mode}): keys charged by the 1904765 runs', verbose=True)
                except Exception as e: bad.append((mode, fam, M, f'append: {e}'))
                left = sorted(k for k in keys if k not in LG.load_prices(fam, M, pd))
                if left: bad.append((mode, fam, M, f'still unpriced {left}'))
        finally:
            op.set_lform_mode(old)
        # the table records its mode (the CLI writes no env provenance): a sidecar per mode folder
        write_json(os.path.join(pd, 'LFORM_MODE.json'), dict(HOI_LFORM=mode, node=os.uname().nodename if hasattr(os, 'uname') else '?',
                                                            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    os.environ.pop('HOI_LFORM', None)
    write_json(os.path.join(a.out, 'prices_stage_log.json'), dict(modes=MODES, tables=needs, failures=bad))
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------ recost
def _post_start(rec):
    """{(comp, key): n} of the kept (non-feature, non-bookkeeping) charges after the start (price_record's 'post')"""
    from HighOrderIntegration.benchmark import ledger as LG
    cnt = lambda lst: {(c, k): int(n) for c, k, n in (lst or [])}
    kept, _, _ = LG.split_cost(cnt(rec.get('ledger'))); kept0, _, _ = LG.split_cost(cnt(rec.get('ledger_start')))
    return {ck: n - kept0.get(ck, 0) for ck, n in kept.items() if n - kept0.get(ck, 0)}


def _key_feq(post, prices, prefix):
    pf = float(prices['f'])
    return sum(n * float(prices[k]) / pf for (_, k), n in post.items() if str(k).startswith(prefix))


def rec_of(a, row):
    """the raw run record (exact input of the 1904765 assemble); fallback: rebuilt from the per-case row (flagged: no
    bk_kinds_start, so a HERMES row's start estimates can be booked differently)"""
    p = os.path.join(a.src_work, row.get('raw_run_file') or '')
    if row.get('raw_run_file') and os.path.isfile(p): return read_json(p), 'raw'
    r = dict(row); r['ledger'] = row.get('ledger_counts'); r['ledger_start'] = row.get('ledger_counts_at_end_of_start')
    r['bk_kinds'] = row.get('bookkeeping_counts_by_kind'); return r, 'row_fallback'


def recost_case(a, f, tables, CO):
    """(run rows, pair rows, case doc, flags) of one per-case JSON; tables = {'stored': prices, mode: prices}"""
    d = read_json(f); c = d['case']; fam, M = c['family'], int(c['M_grid']); flags = []
    runs = []; byk = {}
    for row in d['rows']:
        rec, src = rec_of(a, row)
        out = dict(case_id=c['case_id'], family=fam, M=M, scheme=row['scheme'], Nt=row['Nt'], status=row.get('status'), run_kind=row.get('run_kind'),
                   err_T_rel_l2=row.get('err_T_rel_l2'), err_T_rel_linf=row.get('err_T_rel_linf'), record_source=src,
                   cost_feq_stored=row.get('cost_feq'))
        post = _post_start(rec)
        for name, P in tables.items():
            if P is None: out[f'cost_feq_{name}'] = None; continue
            try:
                pr = CO.price_record(rec, P); out[f'cost_feq_{name}'] = pr['cost_feq']
                out[f'Lform_feq_{name}'] = _key_feq(post, P, 'L_form['); out[f'jacasm_feq_{name}'] = _key_feq(post, P, 'jac_assemble[')
            except (KeyError, ValueError) as e:
                out[f'cost_feq_{name}'] = None; flags.append(f"{c['case_id']} {row['scheme']} Nt={row['Nt']} table {name}: {e}")
        cs, co = out.get('cost_feq_stored'), out.get('cost_feq_stored_table')
        if cs is not None and co is not None:
            rel = abs(co - cs) / max(abs(cs), 1e-300); out['repro_relerr'] = rel
            if rel > REPRO_TOL: flags.append(f"REPRO {c['case_id']} {row['scheme']} Nt={row['Nt']}: stored {cs!r} vs old-table {co!r} (rel {rel:.2e})")
        elif (cs is None) != (co is None): flags.append(f"REPRO {c['case_id']} {row['scheme']} Nt={row['Nt']}: priced-ness differs (stored {cs}, old table {co})")
        base = out.get('cost_feq_legacy')
        for m in ('vec', 'analytic'):
            v = out.get(f'cost_feq_{m}'); out[f'factor_{m}_over_legacy'] = (v / base) if (v is not None and base) else None
        runs.append(out); byk[(row['scheme'], int(row['Nt']), row.get('run_kind'))] = (out, row)
    # equal-error pairs (stored N*, never re-searched); the comparator row at N* = the timed row of that Nt (as the 1904765 tables)
    pairs = []
    def comp_row(s, n):
        for kind in ('timed', 'probe'):
            if (s, int(n), kind) in byk: return byk[(s, int(n), kind)][0]
        return None
    for (s, Nt, kind), (out, row) in byk.items():
        if s != 'HERMES': continue
        for comp, by_norm in (row.get('equal_error_exact') or {}).items():
            for norm, sd in (by_norm or {}).items():
                if not isinstance(sd, dict) or sd.get('N_star') is None: continue
                cr = comp_row(comp, sd['N_star'])
                p = dict(case_id=c['case_id'], family=fam, M=M, hermes_Nt=Nt, hermes_err=sd.get('e_hermes'), comparator=comp, norm=norm, N_star=sd['N_star'],
                         comparator_row_found=cr is not None)
                for name in tables:
                    h = out.get(f'cost_feq_{name}'); q = cr.get(f'cost_feq_{name}') if cr else None
                    p[f'ratio_{name}'] = (h / q) if (h is not None and q) else None
                pairs.append(p)
    doc = dict(schema=SCHEMA, case=dict(case_id=c['case_id'], case_stem=c.get('case_stem'), family=fam, M=M, src_case_json=os.path.basename(f),
                                        src_price_table_sha256=c.get('price_table_sha256')), runs=runs, pairs=pairs)
    return runs, pairs, doc, flags


def stage_recost(a):
    from HighOrderIntegration.benchmark import group as BG
    CO = _co(); allruns, allpairs, flags, units = [], [], [], []
    stored_pd = os.path.join(a.src_work, 'prices')
    cache = {}
    def table(pd, fam, M):
        k = (pd, fam, M)
        if k not in cache:
            try: cache[k] = BG.load_price_table(pd, fam, M)[0]
            except Exception as e: flags.append(f'table {pd} {fam} M={M}: {e}'); cache[k] = None
        return cache[k]
    for f in case_files(a):
        c = read_json(f)['case']; fam, M = c['family'], int(c['M_grid'])
        T = {'stored_table': table(stored_pd, fam, M)}
        for m in MODES: T[m] = table(price_dir(a, m), fam, M)
        runs, pairs, doc, fl = recost_case(a, f, T, CO)
        allruns += runs; allpairs += pairs; flags += fl
        write_json(os.path.join(a.json_out, os.path.basename(f)), doc)
        echo(f"recost {c['case_id']}: {len(runs)} runs, {len(pairs)} pairs, {len(fl)} flag(s)")
    for fam, M in needed_tables(a):
        rowT = {n: (table(stored_pd, fam, M) if n == 'stored_table' else table(price_dir(a, n), fam, M)) for n in ('stored_table',) + MODES}
        keys = set(PRICE_KEYS_REPORTED)
        for P in rowT.values():
            if P: keys |= {k for k in P if k.startswith(('L_form[', 'jac_assemble['))}
        for k in sorted(keys):
            u = dict(family=fam, M=M, key=k)
            for n, P in rowT.items():
                u[f'{n}_f_units'] = (P[k] / P['f']) if (P and k in P) else None
                if k == 'f': u[f'{n}_seconds'] = P['f'] if P else None
            units.append(u)
    write_csv(os.path.join(a.out, 'unit_prices.csv'), units, ['family', 'M', 'key'] + [f'{n}_f_units' for n in ('stored_table',) + MODES]
              + [f'{n}_seconds' for n in ('stored_table',) + MODES])
    rcols = ['case_id', 'family', 'M', 'scheme', 'Nt', 'status', 'run_kind', 'err_T_rel_l2', 'err_T_rel_linf', 'record_source', 'cost_feq_stored',
             'cost_feq_stored_table', 'repro_relerr'] + [f'cost_feq_{m}' for m in MODES] + [f'{p}_{n}' for p in ('Lform_feq', 'jacasm_feq') for n in ('stored_table',) + MODES] \
            + ['factor_vec_over_legacy', 'factor_analytic_over_legacy']
    write_csv(os.path.join(a.out, 'recost_runs.csv'), allruns, rcols)
    write_csv(os.path.join(a.out, 'recost_pairs.csv'), allpairs, ['case_id', 'family', 'M', 'hermes_Nt', 'hermes_err', 'comparator', 'norm', 'N_star', 'comparator_row_found']
              + [f'ratio_{n}' for n in ('stored_table',) + MODES])
    # per (case, scheme): the factor range over that cell's runs (one row per cell; no pooling across cells)
    cell = {}
    for r in allruns:
        for m in ('vec', 'analytic'):
            v = r.get(f'factor_{m}_over_legacy')
            if v is not None: cell.setdefault((r['case_id'], r['scheme'], m), []).append(v)
    bys = []
    for (cid, s, m), v in sorted(cell.items()):
        v = sorted(v); bys.append(dict(case_id=cid, scheme=s, mode=m, n_runs=len(v), factor_min=v[0], factor_median=v[len(v) // 2], factor_max=v[-1]))
    write_csv(os.path.join(a.out, 'recost_by_scheme.csv'), bys, ['case_id', 'scheme', 'mode', 'n_runs', 'factor_min', 'factor_median', 'factor_max'])
    repro = [r['repro_relerr'] for r in allruns if r.get('repro_relerr') is not None]
    summ = dict(schema=SCHEMA, n_runs=len(allruns), n_pairs=len(allpairs), repro_checked=len(repro), repro_max_relerr=max(repro) if repro else None,
                repro_tol=REPRO_TOL, record_sources={s: sum(1 for r in allruns if r['record_source'] == s) for s in ('raw', 'row_fallback')},
                flags=flags, modes=MODES, src_work=a.src_work, src_json=a.src_json)
    write_json(os.path.join(a.out, 'SUMMARY.json'), summ)
    echo(f"recost: {len(allruns)} runs, {len(allpairs)} pairs; reproduction max rel err {summ['repro_max_relerr']}; {len(flags)} flag(s)")
    for fl in flags[:40]: echo('  FLAG ' + fl)
    return 1 if flags else 0


# ------------------------------------------------------------------------------------------------ preflight / main
def preflight(a):
    from HighOrderIntegration.equations import operators as op
    ok = True
    for p, what in ((a.src_work, '1904765 work folder'), (a.src_json, '1904765 per-case JSON folder'), (os.path.join(a.src_work, 'prices', 'csv'), '1904765 price tables')):
        e = os.path.isdir(p); ok &= e; echo(f"  {'ok ' if e else 'MISSING'} {what}: {p}")
    if not hasattr(op, 'set_lform_mode'): echo('  package has no LFORM switch (stale package)'); ok = False
    fs = case_files(a); nraw = len(glob.glob(os.path.join(a.src_work, 'runs', '*', '*', 'Nt*.json')))
    echo(f'  per-case JSONs {len(fs)}; raw run files {nraw}; tables {len(needed_tables(a)) if fs else 0} x modes {MODES}')
    if not fs: ok = False
    echo(f'  default LFORM_MODE in this process: {op.lform_mode()}')
    import subprocess                                          # the measuring children must see HOI_LFORM (env inheritance check)
    for m in MODES:
        env = dict(os.environ, HOI_LFORM=m)
        r = subprocess.run([sys.executable, '-c', 'from HighOrderIntegration.equations import operators as op; print(op.lform_mode())'],
                           env=env, capture_output=True, text=True)
        got = r.stdout.strip(); echo(f"  child with HOI_LFORM={m}: mode {got!r}{'' if got == m else '  <- MISMATCH'}"); ok &= got == m
    # exercise the REAL stage-0 call path (job 1906625 died there, the old dry run never reached it): measure_prices_stage0 in
    # dry_run mode against a folder that does not exist -> every table takes the 'to measure' branch (echo(..., flush=True)),
    # nothing is measured or written
    from HighOrderIntegration.benchmark import group as BG
    nd = needed_tables(a) if fs else []; ghost = os.path.join(a.out, 'prices_DRYRUN_never_created')
    try:
        res = [r for fm in nd for r in BG.measure_prices_stage0([fm], ghost, dry_run=True, echo=echo)]
        echo(f'  stage-0 call path (dry): {len(res)} table(s) would be measured per mode'); ok &= len(res) == len(nd) and not os.path.exists(ghost)
    except (Exception, SystemExit) as e:
        echo(f'  stage-0 call path FAILED: {type(e).__name__}: {e}'); ok = False
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('preflight', 'all', 'prices', 'recost'))
    ap.add_argument('--src-work', required=True); ap.add_argument('--src-json', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--json-out', required=True)
    ap.add_argument('--only', default=''); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv); a.only = [s for s in a.only.split(',') if s]
    echo(f'lform_recost_job {a.stage}: src work {a.src_work}; src json {a.src_json}; out {a.out}')
    if not preflight(a): echo('PREFLIGHT FAILED'); return 2
    if a.stage == 'preflight' or a.dry_run: echo('PREFLIGHT OK (nothing ran)'); return 0
    os.makedirs(os.path.join(a.out, 'stage_markers'), exist_ok=True); rc = 0
    for st in (('prices', 'recost') if a.stage == 'all' else (a.stage,)):
        mk = os.path.join(a.out, 'stage_markers', f'{st}.done')
        if os.path.isfile(mk) and a.stage == 'all': echo(f'stage {st}: done earlier ({mk})'); continue
        t0 = time.time(); r = stage_prices(a) if st == 'prices' else stage_recost(a)
        echo(f'stage {st}: rc {r} in {time.time() - t0:.0f} s'); rc = max(rc, r)
        if r == 0: open(mk, 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '\n')
        elif st == 'prices': echo('stop: prices failed (tables listed in prices_stage_log.json)'); return 1
    return rc


if __name__ == '__main__':
    sys.exit(main())
