"""hl_job_hermes.py -- the ONE mseas SGE job of HERMES on the lock, 1-D (ruling 8 + item 9 of HERM_LOCKED_rulings_20261118_evening.md).
One node, one job, a worker pool inside it (hl_job.pool_run: every task in a fresh process; DONE markers; a failed check is a STOP).

  python hl_job_hermes.py {preflight|all} --work W --out O --expected DIR --recost-pkg <ml>/lform_speed_recost [--workers N]
         [--deadline-h H] [--stamp-branch B --stamp-commit C] [--dry-run]

STAGE N  the net: $HOI_MODELS/n2_v3_loop1/{weights.pt, manifest.json} must have job 1904010's pinned sha256 (hermlocked.NET_PIN), else STOP.
STAGE 0  the 26 cells' stored Radau references (expected/refs.csv) into the job's own folder; the 18 HERM-campaign cells by their stored
         hash; the 8 new cells (shared cache job 1904010 read) by the refcache equation check, their hash recorded. Missing: STOP.
STAGE A  prices, ALONE, in a child process on job 1906652's recost package (hl_prices_recost.py; package manifest 63076b7f... checked,
         child L-form mode 'analytic'):
           A1 measure the 2 tables the recost lacks (bistable Burgers F4, M 512 and 2048) with job 1906652's call and protocol;
           A2 copy the recost tables of the other (family, M) (expected/recost_tables.csv: mseas path + sha256, checked);
           A3 time the 1-D net (and its feature build) with group.price_arm_nets on every (family, M) of the HERMES cells, appended to
              the job's table copies. Any failure: STOP.
STAGE 1  gates, every task in a fresh process; any failure: STOP (exit 2) before stage 2:
           toy smoke (HERM lock and HERMES on the lock through the driver, every Section 10 check);
           price-key dry runs (the smallest rung of each (family, M) and arm, priced on the job's recost + net tables: every key priced);
           identity (ii): HERMES with all flags off = the stored job-1904010 HERMES run "viscous Burgers sine decay n 1, M 256, N_t 16"
           (no fallback, 63 net calls) bit for bit: ledger by component, bookkeeping kinds, pass / net / attempt counts, error at T.
STAGE 2  the runs, longest first: HERMES on the lock (all lock flags on + the net) on the 26 cells x every rung x 4 series
         (piece tol 1e-7 / 3e-10 x B 19 / 13); the HERM lock on the 8 new cells x every rung x 4 series. Folders <out>/<series>/<arm>/.
STAGE 3  runs.csv per series and arm; README_columns.md; hl_post_hermes.py (HERMES vs HERM at the same dt, at equal error, fixed targets).
Exit: 0 done; 1 stage-2 STOP; 2 a gate / input refused (STOP); 3 deadline (resubmit resumes)."""
import os, sys, json, csv, time, shutil, hashlib, argparse, subprocess, socket

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hl_driver as D            # noqa: E402
import hl_job as J               # noqa: E402
import hl_hermes_cases as C      # noqa: E402

MEASURE = (('F4', 512), ('F4', 2048))
IDENTITY = ('F3_sindecay_n1__M256', 16)
TOYS_NET = (('F3', 10), ('F3', 24), ('F3b', 10), ('F1', 16))
echo, sha, rcsv, stop = J.echo, J.sha, J.rcsv, J.stop


def net_pin_ok():
    from HighOrderIntegration.integrators.sanaa import hermlocked as H
    root = os.environ.get('HOI_MODELS', '')
    bad = []
    for rel, want in H.NET_PIN.items():
        p = os.path.join(root, rel)
        got = sha(p) if os.path.isfile(p) else 'missing'
        if got != want: bad.append(f'{p}: {got[:16]} != pin {want[:16]}')
    return (not bad), bad


def identity_hermes_compare(s, row, exp):
    """the HERMES identity run against the stored job-1904010 run (its ledger sidecar, sha256 3740e3cc..., and its error)"""
    from HighOrderIntegration.benchmark import run_metrics as RM
    led = {}
    for (c, k), n in s.c.led.counts.items(): led.setdefault(c, {})[k] = int(n)
    bkk = {}
    for (c, k), n in s.c.led.bk_kinds.items(): bkk.setdefault(c, {})[k] = int(n)
    rm = RM.fields(s); diffs = []
    want = {c: {k: int(n) for k, n in v.items()} for c, v in exp['counts_by_component'].items() if v}
    if {c: v for c, v in led.items() if v} != want: diffs.append('ledger by component')
    wb = {c: {k: int(n) for k, n in v.items()} for c, v in exp['counts_bk_by_kind'].items() if v}
    if {c: v for c, v in bkk.items() if v} != wb: diffs.append('bookkeeping kinds')
    for k, v in exp['run_metrics'].items():
        if float(rm.get(k, float('nan'))) != float(v): diffs.append(f'{k} {rm.get(k)} vs {v}')
    if row['err_T_rel_l2'] != exp['err_rel_l2']: diffs.append(f"err_rel_l2 {row['err_T_rel_l2']!r} vs {exp['err_rel_l2']!r} (largest difference {abs(row['err_T_rel_l2'] - exp['err_rel_l2']):.3e})")
    return dict(mismatch=diffs, identity_case=exp['case_id'], identity_Nt=exp['Nt'])


# ---- reference label drift (job 1907256, 20 Nov): commit 62fea34c (26 Oct) added the F4 constructor arguments ic='perturbation',
# fw=0.25; with these defaults u0 and f are unchanged (the commit's own note: "label, u0 and every existing run unchanged"), but
# protocols.equation_spec now prints them, so a reference built before (the shared cache job 1904010 read, 22 Oct) fails refcache's
# 'spec' comparison. The ONLY drift accepted: the current spec equals the stored one with exactly ',ic=perturbation,fw=0.25'
# inserted after 'conv=...', every OTHER meta field (u0_sha256, n, T, rtol, atol, scipy, numpy) equal, kind 'radau'. Anything else
# is refused as before. refcache.py is not changed.
LABEL_DRIFT = (('F4', ',ic=perturbation,fw=0.25'),)
_EQ_T = {}


def install_tolerant(eq):
    """(meta, note): refcache.install, or the same with the one documented label drift accepted; (None, why) when refused"""
    import pickle
    from HighOrderIntegration.benchmark import refcache as RC
    try:
        m = RC.install(eq)
        return m, ('' if m is not None else 'no reference file')
    except RuntimeError as ex:
        p = RC.cache_path(eq)
        with open(p, 'rb') as fh: d = pickle.load(fh)
        want = RC._meta(eq); got = d['meta']
        bad = [k for k in want if got.get(k) != want[k]]
        fam = getattr(eq, 'family', '')
        ok = (bad == ['spec'] and got.get('kind') == 'radau' and getattr(eq, 'ic', 'perturbation') == 'perturbation'
              and any(fam == f and want['spec'] == got['spec'].replace(',conv=upw5,', ',conv=upw5' + ins + ',', 1) and ins not in got['spec']
                      for f, ins in LABEL_DRIFT))
        if not ok: return None, str(ex)
        if not hasattr(eq, '_cache'): eq._cache = {}
        eq._cache[RC.KEY(eq)] = d['sol']; eq._ref_source = p; d['meta']['path'] = p
        return d['meta'], f'label drift accepted: stored spec lacks {LABEL_DRIFT[0][1]!r} (62fea34c defaults; u0_sha256 and all other meta equal)'


def case_eq_tolerant(case):
    """hermes_core.case_eq with install_tolerant (same _no_build guard: runs never build a reference)"""
    cid = case['case_id']
    if cid not in _EQ_T:
        import hermes_cases as HC
        eq = HC.make_eq(case); m, note = install_tolerant(eq)
        if m is None: raise RuntimeError(f'{cid}: reference refused: {note}')
        def _no_build(T=None, rtol=1e-12, atol=1e-13, _eq=eq):
            key = ('ref', _eq.T if T is None else T, rtol)
            if key in _eq._cache: return _eq._cache[key]
            raise RuntimeError(f'{cid}: reference at T={T} rtol={rtol} not cached (runs never build)')
        eq.reference = _no_build
        _EQ_T[cid] = (eq, dict(ref_path=m.get('path'), ref_floor=m.get('floor'), ref_hash=m.get('hash'), ref_solver=m.get('solver_ref'), ref_note=note))
    return _EQ_T[cid]


def refs_stage(a, cases):
    from HighOrderIntegration.benchmark import refcache as RC
    import hermes_cases as HC
    refs = {r['case_id']: r for r in rcsv(os.path.join(a.expected, 'refs.csv'))}
    os.environ['HOI_REF_DIR'] = os.path.join(a.work, 'references'); os.environ['HOI_REF_NOBUILD'] = '1'
    rd = os.environ['HOI_REF_DIR']; bad = []; rec = []
    if not a.dry_run: os.makedirs(rd, exist_ok=True)
    for c in cases:
        e = refs.get(c['case_id'])
        if e is None: bad.append(f"{c['case_id']}: no expected reference"); continue
        eq = HC.make_eq(c); p = RC.cache_path(eq)
        if not os.path.isfile(p):
            if a.dry_run: echo(f"  ref source {'present' if os.path.isfile(e['ref_path']) else 'MISSING'}: {e['ref_path']}"); continue
            if not os.path.isfile(e['ref_path']): bad.append(f"{c['case_id']}: stored reference missing {e['ref_path']}"); continue
            shutil.copyfile(e['ref_path'], p + '.tmp'); os.replace(p + '.tmp', p)
        if a.dry_run: echo(f'  ref present in the work folder (checked by the job on the compute node): {os.path.basename(p)}'); continue
        try: m, note = install_tolerant(eq)          # a refused reference is a STOP (it used to escape as an exception: job 1907256)
        except Exception as ex: m, note = None, f'{type(ex).__name__}: {ex}'
        if m is None: bad.append(f"{c['case_id']}: reference refused: {note}"); continue
        if e['ref_id_hash'] and m.get('hash') != e['ref_id_hash']: bad.append(f"{c['case_id']}: reference hash {m.get('hash')} != stored {e['ref_id_hash']}")
        rec.append(dict(case_id=c['case_id'], ref_path=p, ref_hash=m.get('hash'), expected=e['ref_id_hash'] or '(none stored: equation check only)',
                        note=note))
    if not a.dry_run:
        with open(os.path.join(a.work, 'references_checked.json'), 'w') as fh: json.dump(rec, fh, indent=1)
    return bad


def child(a, args):
    env = {k: v for k, v in os.environ.items() if not k.startswith('HOI_') or k in ('HOI_MODELS', 'HOI_BACKEND', 'HOI_EXPECT_BACKEND')}
    env.update(PYTHONPATH=os.path.join(a.recost_pkg, 'pinned', 'package'), HOI_LFORM='analytic', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    cmd = [sys.executable, '-s', os.path.join(HERE, 'hl_prices_recost.py')] + args + ['--pkg', a.recost_pkg] + (['--dry-run'] if a.dry_run else [])
    echo('child:', ' '.join(cmd[2:]))
    return subprocess.call(cmd, env=env, cwd=HERE)


def prices_stage(a, cases):
    """stage A: (A1) measure the 2 missing tables, (A2) copy + check the recost tables, (A3) time the net; returns [problems]"""
    pd = os.path.join(a.work, 'prices_recost'); done = os.path.join(pd, 'STAGE_A.done')
    if os.path.isfile(done) and not a.dry_run: echo('stage A: done earlier'); return [], pd
    if child(a, ['check', '--out', pd]) != 0: return ['stage A: the recost package check failed (not job 1906652\'s, or not analytic)'], pd
    need = sorted({(c['family'], c['M']) for c in cases})
    rec = {(r['family'], int(r['M'])): r for r in rcsv(os.path.join(a.expected, 'recost_tables.csv'))}
    bad = [f'{f} M {M}: neither in the recost nor measured here' for f, M in need if (f, M) not in rec and (f, M) not in MEASURE]
    if bad: return bad, pd
    if child(a, ['measure', '--out', pd, '--tables', ','.join(f'{f}:{M}' for f, M in MEASURE)]) != 0: return ['stage A1: measuring failed'], pd
    for f, M in need:
        if (f, M) in MEASURE: continue
        e = rec[(f, M)]; dst = os.path.join(pd, 'csv', f'prices_{f}_M{M}.csv')
        if a.dry_run: echo(f"  recost table {'present' if os.path.isfile(e['path']) else 'MISSING'}: {e['path']}"); continue
        if not os.path.isfile(e['path']): bad.append(f'{f} M {M}: recost table missing {e["path"]}'); continue
        if sha(e['path']) != e['sha256']: bad.append(f'{f} M {M}: recost table sha {sha(e["path"])[:12]} != {e["sha256"][:12]}'); continue
        if not os.path.isfile(dst):
            shutil.copyfile(e['path'], dst)
            js = os.path.join(os.path.dirname(os.path.dirname(e['path'])), 'json', os.path.basename(e['path'])[:-4] + '.json')
            if os.path.isfile(js): shutil.copyfile(js, os.path.join(pd, 'json', os.path.basename(js)))
    if bad: return bad, pd
    cj = os.path.join(a.work, 'net_timing_cases.json')
    reps = {}
    for c in cases: reps.setdefault((c['family'], c['M']), dict(case_id=c['case_id'], family=c['family'], M=c['M'], kw=c['kw']))
    if a.dry_run:          # the dry run writes nothing: the net-timing child is only listed
        for (f, M), r in sorted(reps.items()): echo(f"  net timing would run on {f} M {M} ({r['case_id']})")
        return [], pd
    with open(cj, 'w') as fh: json.dump(list(reps.values()), fh, indent=1)
    if child(a, ['net', '--out', pd, '--cases', cj]) != 0: return ['stage A3: timing the net failed'], pd
    if not a.dry_run:
        with open(done, 'w') as fh:
            json.dump({os.path.basename(p): sha(os.path.join(pd, 'csv', p)) for p in sorted(os.listdir(os.path.join(pd, 'csv')))}, fh, indent=1)
    return [], pd


def net_prices_stored(a):
    out = {}
    p = os.path.join(a.expected, 'net_price_stored.csv')
    for r in (rcsv(p) if os.path.isfile(p) else []): out[(r['family'], int(r['M']))] = float(r['price_feq'])
    return out


def build(a, pd):
    ex, nw = C.cells(); allc = ex + nw; byid = {c['case_id']: c for c in allc}
    st = (a.stamp_branch, a.stamp_commit); g = os.path.join(a.work, 'stage1'); nps = net_prices_stored(a)
    toys = [dict(kind='toy', name=f'toy HERM {k} N {n}', toy=k, N=n, out=g, dir=os.path.join(g, 'toys', f'herm_{k}_N{n}'), work=a.work) for k, n in J.TOYS]
    toys += [dict(kind='toy', name=f'toy HERMES {k} N {n}', toy=k, N=n, net=True, out=g, dir=os.path.join(g, 'toys', f'hermes_{k}_N{n}'), work=a.work)
             for k, n in TOYS_NET]
    plan = C.plan(a.out); keys = []; seen = set()
    for r in sorted(plan, key=lambda r: r['N']):
        c = r['case']; kk = (c['family'], c['M'], r['arm_kind'])
        if kk in seen: continue
        seen.add(kk)
        keys.append(dict(kind='keys', tolerant_ref=True, name=f"keys {r['arm_kind']} {c['family']} M {c['M']} ({c['case_id']} N {r['N']})", case=c, N=r['N'], arm='on',
                         net=(r['arm_kind'] == 'hermes'), M=c['M'], price_dir=pd, out=g, work=a.work, stamp=st,
                         dir=os.path.join(g, 'keys', f"{r['arm_kind']}_{c['family']}_M{c['M']}")))
    e = json.load(open(os.path.join(a.expected, 'identity_hermes.json')))
    ident = [dict(kind='identity_hermes', tolerant_ref=True, name=f"identity HERMES {e['case_id']} N {e['Nt']} (all flags off, stored job 1904010)", case=byid[e['case_id']],
                  N=int(e['Nt']), arm='off', net=True, M=byid[e['case_id']]['M'], price_dir=pd, out=g, dir=os.path.join(g, 'identity_hermes'),
                  work=a.work, expected=e, stamp=st)]
    runs = []
    for r in plan:
        c = r['case']
        for pt, B in D.SERIES:
            ser = D.series_name(pt, B); net = r['arm_kind'] == 'hermes'
            d = D.run_dir(os.path.join(a.out, ser, r['arm_kind']), c['case_id'], r['N'], 'on') + ('__hermes' if net else '')
            runs.append(dict(kind='run', tolerant_ref=True, name=f"{c['case_id']} N {r['N']} {r['arm_kind']} {ser}", case=c, N=r['N'], arm='on', net=net, piece_tol=pt,
                             budget=B, series=ser, arm_kind=r['arm_kind'], source=r['source'], M=c['M'], price_dir=pd, out=a.out, work=a.work,
                             stamp=st, dir=d, net_price_stored=(nps.get((c['family'], c['M'])) if net else None)))
    runs.sort(key=lambda t: -(t['M'] * t['N'] * (5.0 if t['case']['family'] == 'F4' else 1.0)))     # longest first
    return allc, toys, keys, ident, runs


def write_plans(a, runs):
    import hl_records as R
    by = {}
    for t in runs: by.setdefault((t['series'], t['arm_kind']), []).append(t)
    for (ser, ak), ts in by.items():
        root = os.path.join(a.out, ser, ak); os.makedirs(root, exist_ok=True)
        rows = [dict(case=t['case']['case_id'], rung=t['N'], arm=('hermes_locked' if t['net'] else 'locked'),
                     output_folder=os.path.relpath(t['dir'], root).replace(os.sep, '/'), condition='always', source=t['source'],
                     case_words=D.case_words(t['case']), family=t['case']['family'], M=t['M'], T='', dt='', short=int(t['N'] - 3 < 10),
                     stored_job=t['case'].get('job', ''), stored_rungs_verification='') for t in sorted(ts, key=lambda t: (t['case']['case_id'], t['N']))]
        R.write_csv(os.path.join(root, 'plan.csv'), R.PLAN_CSV, rows)


def assemble(a, runs):
    import hl_records as R
    by = {}
    for t in runs: by.setdefault((t['series'], t['arm_kind']), []).append(t)
    n = 0
    for (ser, ak), ts in by.items():
        root = os.path.join(a.out, ser, ak); rows = []
        for t in ts:
            p = os.path.join(t['dir'], 'run_row.json')
            if os.path.isfile(p): rows.append(json.load(open(p)))
        R.write_csv(os.path.join(root, 'runs.csv'), R.RUNS_CSV, rows); n += len(rows)
        with open(os.path.join(root, 'README_columns.md'), 'w') as fh: fh.write(R.readme_columns_md())
    import hl_post_hermes as PH
    PH.main(['--out', a.out, '--herm-v3', os.path.join(a.expected, 'herm_v3_recost.csv')])
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('preflight', 'all'))
    ap.add_argument('--work', required=True); ap.add_argument('--out', required=True); ap.add_argument('--log', default='')
    ap.add_argument('--job-id', default='?'); ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--expected', required=True); ap.add_argument('--recost-pkg', required=True)
    ap.add_argument('--deadline-h', type=float, default=0.0)
    ap.add_argument('--stamp-branch', default=''); ap.add_argument('--stamp-commit', default='')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv); a.t_start = time.time(); a.mode = 'hermes'
    echo(f'hl_job_hermes job {a.job_id} on {socket.gethostname()}; work {a.work}; out {a.out}; slots {a.workers}')
    if os.path.isfile(os.path.join(a.work, 'STOP.txt')): echo('STOP.txt exists from an earlier attempt: read it, fix, move it aside to resume'); return 2
    ok, bad = net_pin_ok()
    echo(f"net pin ({os.environ.get('HOI_MODELS')}): {'OK' if ok else bad}")
    if not ok:
        if not a.dry_run: stop(a, 'stage N: the net files are not job 1904010\'s pinned n2_v3_loop1: ' + '; '.join(bad))
        return 2
    allc, toys, keys, ident, runs = build(a, os.path.join(a.work, 'prices_recost'))
    nh = sum(1 for t in runs if t['net']); echo(f'plan: {len(allc)} cells; stage 2 = {nh} HERMES + {len(runs) - nh} HERM runs (4 series); '
                                                f'stage 1 = {len(toys)} toys + {len(keys)} price-key runs + {len(ident)} identity')
    if not a.dry_run: write_plans(a, runs)
    bad = refs_stage(a, allc)
    if bad:
        for b in bad: echo('  ', b)
        if not a.dry_run: stop(a, f'stage 0: {len(bad)} reference problem(s): ' + '; '.join(bad[:5]))
        return 2
    bad, pd = prices_stage(a, allc)
    if bad:
        for b in bad: echo('  ', b)
        if not a.dry_run: stop(a, 'stage A: ' + '; '.join(bad[:5]))
        return 2
    if a.dry_run: echo('DRY RUN: READY'); return 0
    os.makedirs(os.path.join(a.work, 'stage1'), exist_ok=True)
    r1, f1, _ = J.pool_run(a, toys + keys + ident, 'stage1', a.workers, stop_on_fail=False)
    json.dump(r1, open(os.path.join(a.work, 'stage1', 'results.json'), 'w'), indent=1, default=str)
    if f1 or len(r1) != len(toys) + len(keys) + len(ident):
        stop(a, 'stage 1 failed: ' + '; '.join(f"{r['name']}: {r.get('fails') or r.get('mismatch')}" for r in r1 if not r['ok'])[:3000]); return 2
    echo('stage 1: every gate passed (toy smoke, price keys, identity (ii))')
    w = J.mem_workers(a, r1, a.workers)
    todo = [t for t in runs if not os.path.isfile(os.path.join(t['dir'], 'DONE'))]
    echo(f'stage 2: {len(runs) - len(todo)} done earlier, {len(todo)} to run')
    r2, f2, dl = J.pool_run(a, todo, 'stage2', w, stop_on_fail=True)
    n = assemble(a, runs); echo(f'assemble: {n} run rows; post: SUMMARY_HERMES_vs_HERM.md')
    if f2: stop(a, 'stage 2: a Section 10 check failed: ' + '; '.join(f"{r['name']}: {r.get('fails')}" for r in r2 if not r['ok'])[:3000]); return 1
    if dl: echo('deadline reached: resubmit the same qsub line to resume'); return 3
    echo('all done'); return 0


if __name__ == '__main__':
    sys.exit(main())
