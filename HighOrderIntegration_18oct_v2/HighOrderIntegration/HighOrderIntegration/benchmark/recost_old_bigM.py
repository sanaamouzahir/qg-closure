"""benchmark/recost_old_bigM.py -- recost lane (Sanaa, 21 Oct): the PREVIOUS testing groups at big M (M >= 512, fixed-dt
ladders) rerun with the new cost convention (ledger_v1 Cmeas + wall), comparators + the v2 arms, inside ONE SGE job.
RUN = Step1_NNpredictor_noMLinStep2_Step3_NNestimator_cost_v1_previous_testing.  OUT = $BUNDLE/data/comparators/testing/<RUN>.

  python -m HighOrderIntegration.benchmark.recost_old_bigM plan   --out OUT [--groups T3,T3sweep] [--schemes "A B ..."] [--arms SANAA5-ML-v2,rHEM3-samenode] [--M 512,1024,2048,4096]
  python -m HighOrderIntegration.benchmark.recost_old_bigM prices --out OUT --price-src SHARED_PRICE_DIR [--dry-run]
  python -m HighOrderIntegration.benchmark.recost_old_bigM runs   --out OUT --pool N [--dry-run]
  python -m HighOrderIntegration.benchmark.recost_old_bigM pool   --out OUT --pool N --dry-run      (= runs; prints the task list)
  (internal: netprices <group> <setting index> <scheme> --price-dir OUT/prices)
Every subcommand takes --groups / --schemes / --arms / --M (defaults below) and --ref-dir (default HOI_REF_DIR, else
$BUNDLE/data/benchmark/references).

CELLS  every (group, setting, M, scheme) of benchmark.group.pairs / setting_tasks (DUPLICATE_OF: T3's settings already in
       T3sweep, and the EXPRB43 x F5 M > 512 exclusion are kept; they are plan rows with status 'excluded'). Groups default
       to every previous testing group T0campaign T1 T2 T3 T3sweep T4 T5 T6; T7 (adaptive) is refused. Settings with M < 512
       are not cells (counted 'below_M512' only); a requested --M < 512 is refused. Schemes default to the 10 comparators
       (comparators.COMP) + the arms SANAA5-ML-v2 and rHEM3-samenode (alias of rHEM3, registered by nnpred_nnest_runs `exec`).
       Status: excluded | done (done marker in OUT/results) | no_reference (no refcache.cache_path file: listed in
       OUT/csv/missing_references.csv, never a task, never built) | todo.
PRICES stage 0, alone, sequential, before any pool: per (family, M) of the todo cells, OUT/prices/csv/prices_<F>_M<M>.csv
       present -> kept (never overwritten); else the shared table (--price-src, job 1903655's) -> byte copy (source + sha256 in
       OUT/json/prices_provenance.json); else measured by benchmark.group.measure_prices_stage0 (prices.py CLI, family default
       constructor, --state u0 --gmres-m-max 1000: the recost_v2_fullT protocol). Then the nn[...] / feat[...] keys of every
       ML-named scheme (group.is_ml_scheme: SANAA5-ML-v2) are appended where missing by group.price_arm_nets, one subprocess
       per (table, M, scheme), ONLY to the OUT copies. The shared dir is never written: sha256 of every file in it is taken
       before and after the stage; any change -> loud failure (exit 2).
RUNS   one pool task per todo (group, setting, scheme): `nnpred_nnest_runs exec group run-setting <G> <scheme> <k> all`
       (k = index in group.setting_tasks(G, [scheme], None)), nnpred_nnest_runs.run_pool, single-threaded processes,
       heaviest first (comparators.size_hint). Task env: HOI_RESULTS=OUT/results, HOI_PRICE_DIR=OUT/prices,
       HOI_PRICE_FAMILY_KEY='', HOI_REF_DIR, HOI_REF_NOBUILD=1, HOI_TIMING_REPEATS=3, HOI_TIMING_WARMUP=1 (1 warm-up + 3 timed,
       median), HOI_GIT_HASH=<bundle commit>+<RUN>:<sha12 of this file>[+alias:<a>=<b>], OMP/MKL/OPENBLAS=1; HOI_REF_INLINE,
       HOI_RERUN_MMIN, HOI_RERUN_256 and HOI_NET_MAP are removed from the environment. Resume-safe (done marker -> not a task;
       run-setting keeps rung rows). A failing task never stops the others; exit 1 if any failed. OUT/csv/runs_summary.csv.
GUARDS OUT/results != $BUNDLE/data/comparators (old rows) and OUT not inside job 1903655's output folders; M >= 512; T7 refused.
PROVENANCE OUT/json/provenance_<stage>.json: commit (HOI_GIT_HASH, else DEPLOYED_COMMIT.txt), host, argv, sha256 of the files run."""
import os, sys, csv, json, time, socket, shutil, hashlib, subprocess

RUN = 'Step1_NNpredictor_noMLinStep2_Step3_NNestimator_cost_v1_previous_testing'
PKG = 'HighOrderIntegration'
MOD = f'{PKG}.benchmark.recost_old_bigM'
GROUPS = ('T0campaign', 'T1', 'T2', 'T3', 'T3sweep', 'T4', 'T5', 'T6')      # every previous testing group except T7
REFUSED_GROUPS = {'T7': 'adaptive (constant-tolerance) settings: excluded from this lane (Sanaa: adaptive comes later)'}
M_MIN = 512
M_DEFAULT = (512, 1024, 2048, 4096)
ARMS_DEFAULT = 'SANAA5-ML-v2,rHEM3-samenode'
SHARED_PRICE_REL = os.path.join('data', 'comparators', 'testing', 'Step1_NoML_Step2_NNcorrection_Step3_NNest', 'prices')
OLD_ROWS_REL = os.path.join('data', 'comparators')                          # HOI_RESULTS of the old rows: never written
FORBIDDEN_REL = (os.path.join('data', 'comparators', 'testing', 'Step1_NoML_Step2_NNcorrection_Step3_NNest'),   # job 1903655 outputs
                 os.path.join('data', 'comparators', 'testing', 'cost_v1_comparators_and_v2'))
REF_REL = os.path.join('data', 'benchmark', 'references')
TIMING_ENV = {'HOI_TIMING_REPEATS': '3', 'HOI_TIMING_WARMUP': '1'}          # Sanaa wall rule: 1 discarded warm-up + 3 timed, median
THREAD_ENV = {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
ENV_DROP = ('HOI_REF_INLINE', 'HOI_RERUN_MMIN', 'HOI_RERUN_256', 'HOI_NET_MAP')
PLAN_COLS = ['group', 'index', 'k', 'family', 'M', 'T', 'scheme', 'label', 'kw', 'status', 'reason', 'ref_path', 'done_path', 'size']
SUMMARY_COLS = PLAN_COLS + ['task', 'rc', 'seconds', 'result', 'log']

# ------------------------------------------------------------------ small helpers ----------------------------------------
def _py(): return os.environ.get('PYTHON') or sys.executable
def _list(spec, cast=str):
    import re
    return [cast(x) for x in re.split(r'[,:\s]+', str(spec or '')) if x.strip()]

def sha256(path):
    h = hashlib.sha256()
    try:
        with open(path, 'rb') as fh:
            for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    except OSError: return 'MISSING'
    return h.hexdigest()

def sha12(): return sha256(os.path.abspath(__file__))[:12]

def bundle_root():
    """$BUNDLE: HOI_BUNDLE if set, else the folder holding the package (nnpred_nnest_runs._bundle_root)"""
    from .nnpred_nnest_runs import _bundle_root
    return os.path.abspath(os.environ.get('HOI_BUNDLE') or _bundle_root())

def _real(p): return os.path.normcase(os.path.realpath(os.path.abspath(p)))
def _inside(p, root):
    a, b = _real(p), _real(root)
    return a == b or a.startswith(b.rstrip(os.sep) + os.sep)

def default_out(): return os.path.join(bundle_root(), 'data', 'comparators', 'testing', RUN)
def default_ref_dir(): return os.environ.get('HOI_REF_DIR') or os.path.join(bundle_root(), REF_REL)
def default_price_src(): return os.path.join(bundle_root(), SHARED_PRICE_REL)

def check_M(Ms):
    bad = [m for m in Ms if int(m) < M_MIN]
    if bad: raise SystemExit(f'M {bad} refused: this lane runs M >= {M_MIN} only')
    return sorted({int(m) for m in Ms})

def check_groups(groups):
    bad = [g for g in groups if g in REFUSED_GROUPS]
    if bad: raise SystemExit(f'group(s) {bad} refused: ' + '; '.join(f'{g}: {REFUSED_GROUPS[g]}' for g in bad))
    unk = [g for g in groups if g not in GROUPS]
    if unk: raise SystemExit(f'unknown group(s) {unk}: one of {GROUPS}')
    return list(dict.fromkeys(groups))

def schemes_of(schemes_spec=None, arms_spec=None):
    """the comparators (default comparators.COMP) + the arms (nnpred_nnest_runs._arms; default SANAA5-ML-v2, rHEM3-samenode);
    every name must be a registry key or an alias registered by `exec`"""
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import comparators as CP
    from .nnpred_nnest_runs import _arms, ALIAS
    from ..integrators import registry
    comp = _list(schemes_spec) if schemes_spec is not None else list(CP.COMP)
    arms = _arms(arms_spec or ARMS_DEFAULT) if arms_spec != '' else []
    out = list(dict.fromkeys(comp + arms))
    bad = [s for s in out if s not in registry.REGISTRY and s not in ALIAS]
    if bad: raise SystemExit(f'unknown scheme(s) {bad} (not in integrators/registry.py nor nnpred_nnest_runs.ALIAS)')
    return out

def guard_out(out):
    """refuse an OUT whose results would land on the old rows or inside job 1903655's folders"""
    B = bundle_root(); res = os.path.join(out, 'results')
    if _real(res) == _real(os.path.join(B, OLD_ROWS_REL)) or _real(out) == _real(os.path.join(B, OLD_ROWS_REL)):
        raise SystemExit(f'guard: OUT/results {res} would be the old rows root {os.path.join(B, OLD_ROWS_REL)} (never written)')
    if _inside(os.path.join(B, OLD_ROWS_REL), out):
        raise SystemExit(f'guard: OUT {out} contains the old rows root: refused')
    for f in FORBIDDEN_REL:
        fp = os.path.join(B, f)
        if _inside(out, fp) or _inside(fp, out): raise SystemExit(f'guard: OUT {out} overlaps job 1903655 output folder {fp}: refused')
    return res

def setup(out, ref_dir):
    """point this process at OUT/results (done markers / rows) and the reference folder; returns (results, ref_dir)"""
    res = guard_out(out)
    from .. import paths
    os.environ['HOI_RESULTS'] = res; paths.RESULTS = res          # paths.results_dir reads RESULTS at call time
    os.environ['HOI_REF_DIR'] = ref_dir                           # refcache.cache_path reads HOI_REF_DIR at call time
    return res, ref_dir

def commit():
    h = os.environ.get('HOI_GIT_HASH', '').strip()
    if h: return h
    for d in (bundle_root(), os.path.dirname(bundle_root())):
        p = os.path.join(d, 'DEPLOYED_COMMIT.txt')
        if os.path.isfile(p):
            with open(p) as fh: first = fh.readline().split()
            if first: return first[0]
    return ''

def task_hash(scheme, base=None):
    from .nnpred_nnest_runs import ALIAS
    base = commit() if base is None else base
    if not base: raise SystemExit('HOI_GIT_HASH empty and no DEPLOYED_COMMIT.txt: source scripts/env.sh first')
    h = f'{base}+{RUN}:{sha12()}'
    return h + (f'+alias:{scheme}={ALIAS[scheme]}' if scheme in ALIAS else '')

def _write_csv(path, rows, cols):
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.comparators import _write_csv as w
    w(path, rows, cols)

def _write_json(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w') as fh: json.dump(doc, fh, indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)

PROV_FILES = ('benchmark/recost_old_bigM.py', 'benchmark/nnpred_nnest_runs.py', 'benchmark/group.py', 'benchmark/protocols.py',
              'benchmark/refcache.py', 'benchmark/prices.py', 'benchmark/ledger.py', 'benchmark/instrument.py', 'benchmark/cost.py',
              'benchmark/recost_v2_fullT.py', 'ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/comparators.py', 'ml/training/splits.py',
              'integrators/registry.py', 'integrators/sanaa/rhem3.py', 'ml/models.py', 'ml/features.py', 'paths.py')

def provenance(stage, out, extra=None):
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    doc = dict(run=RUN, stage=stage, time=time.strftime('%Y-%m-%dT%H:%M:%S'), host=socket.gethostname(), pid=os.getpid(),
               commit=commit(), driver_sha12=sha12(), argv=sys.argv, python=sys.executable, python_version=sys.version.split()[0],
               sge_job=os.environ.get('JOB_ID', ''), nslots=os.environ.get('NSLOTS', ''), bundle=bundle_root(), out=out,
               env={k: os.environ.get(k, '') for k in ('HOI_RESULTS', 'HOI_REF_DIR', 'HOI_MODELS', 'HOI_GIT_HASH', 'HOI_PRICE_DIR')},
               files={f'{PKG}/{f}': sha256(os.path.join(pkg, f)) for f in PROV_FILES})
    doc.update(extra or {})
    _write_json(os.path.join(out, 'json', f'provenance_{stage}.json'), doc)
    return doc

# ------------------------------------------------------------------ the cells (importable) --------------------------------
def below_counts(groups):
    """{group: number of settings with M < 512} (not cells; reported only)"""
    from ..ml.training import splits
    return {g: sum(1 for _, kw, _ in splits.settings(g) if int(kw.get('M', 128)) < M_MIN) for g in groups}

def cells(groups=None, schemes=None, Ms=None, ref_dir=None):
    """every (group, setting, M, scheme) row of the plan, as dicts with PLAN_COLS. The caller must have pointed paths.RESULTS
    at OUT/results (setup) for the done status; ref_dir (default HOI_REF_DIR / $BUNDLE/data/benchmark/references) sets
    HOI_REF_DIR for refcache.cache_path. Excluded pairs (group.pairs: DUPLICATE_OF, EXPRB43 x F5 M > 512) have status
    'excluded' and k = ''."""
    from ..ml.training import splits
    from ..io.naming import physics_label
    from . import group as G, refcache
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.comparators import size_hint
    groups = check_groups(list(groups or GROUPS)); Ms = check_M(Ms or M_DEFAULT); schemes = list(schemes or schemes_of())
    os.environ['HOI_REF_DIR'] = ref_dir or default_ref_dir()
    rows = []; eqs = {}
    for g in groups:
        S = splits.settings(g); dup = G._dup_labels(g)
        for s in schemes:
            kidx = {i: k for k, (i, _, _) in enumerate(G.setting_tasks(g, [s], None))}
            for i, (fam, kw, lad) in enumerate(S):
                M = int(kw.get('M', 128))
                if M < M_MIN or M not in Ms: continue
                if lad and lad[0] == 'tol': raise SystemExit(f'{g} setting {i} is adaptive ({lad}): not a fixed-dt cell')
                if (g, i) not in eqs:
                    e = splits.make_equation(fam, kw); eqs[(g, i)] = (e, physics_label(e), refcache.cache_path(e))
                eq, lab, refp = eqs[(g, i)]
                r = dict(group=g, index=i, k=kidx.get(i, ''), family=fam, M=M, T=float(eq.T), scheme=s, label=lab,
                         kw=json.dumps(kw, sort_keys=True), ref_path=refp, done_path=G.done_path(g, eq, s),
                         size=size_hint(fam, M, eq.T, s), reason='')
                if i not in kidx:
                    r['status'] = 'excluded'
                    r['reason'] = (f'DUPLICATE_OF {G.DUPLICATE_OF[g]}' if f'{lab}__N{M}' in dup else
                                   f'DENSE_CAP {s} x {fam} M > {G.DENSE_CAP_MAX_M}' if fam in G.DENSE_CAP.get(s, ()) else 'not in group.pairs')
                elif os.path.exists(r['done_path']): r['status'] = 'done'
                elif not os.path.isfile(r['ref_path']): r['status'] = 'no_reference'; r['reason'] = 'no reference cache file (HOI_REF_NOBUILD: never built)'
                else: r['status'] = 'todo'
                rows.append(r)
    return rows

def missing_references(rows):
    seen = {}
    for r in rows:
        if r['status'] == 'no_reference': seen.setdefault(r['ref_path'], dict(group=r['group'], index=r['index'], family=r['family'],
                                                                              M=r['M'], label=r['label'], ref_path=r['ref_path'], schemes=[]))['schemes'].append(r['scheme'])
    return [dict(v, schemes=' '.join(v['schemes'])) for v in seen.values()]

STATUSES = ('todo', 'done', 'no_reference', 'excluded', 'no_nn_price')
def print_plan(rows, groups, out, ref_dir):
    print(f'{RUN} plan  out {out}  refs {ref_dir}')
    for g, n in below_counts(groups).items():
        if n: print(f'  {g:10s} below_M512: {n} settings (not cells)')
    for g, why in REFUSED_GROUPS.items(): print(f'  {g:10s} refused: {why}')
    print(f"\n{'group':10s} {'family':6s} {'M':>5s} " + ' '.join(f'{s:>12s}' for s in STATUSES))
    agg = {}
    for r in rows: agg.setdefault((r['group'], r['family'], r['M']), dict.fromkeys(STATUSES, 0))[r['status']] += 1
    for (g, f, M), c in sorted(agg.items()): print(f'{g:10s} {f:6s} {M:5d} ' + ' '.join(f'{c[s]:12d}' for s in STATUSES))
    tot = {s: sum(1 for r in rows if r['status'] == s) for s in STATUSES}
    print('total cells (group x setting x scheme): ' + '  '.join(f'{s} {n}' for s, n in tot.items()))
    sets = {}
    for r in rows:
        if r['status'] != 'excluded': sets.setdefault((r['group'], r['index']), r)
    print(f'\nqualifying settings: {len(sets)}  (excluded pair rows: {tot["excluded"]})')
    for (g, i), r in sorted(sets.items()):
        st = [x['status'] for x in rows if x['group'] == g and x['index'] == i]
        print(f"  {g:8s} {i:3d} {r['family']} M={r['M']:<5d} ref {'present' if os.path.isfile(r['ref_path']) else 'MISSING'}  "
              + ' '.join(f'{s} {st.count(s)}' for s in STATUSES if st.count(s)) + f"  {r['label']}")
    excl = {}
    for r in rows:
        if r['status'] == 'excluded': excl.setdefault((r['group'], r['index'], r['family'], r['M'], r['reason']), []).append(r['scheme'])
    if excl:
        print('excluded (group.pairs):')
        for (g, i, f, M, why), ss in sorted(excl.items()):
            print(f"  {g:8s} {i:3d} {f} M={M:<5d} {why}: {'all schemes' if len(ss) == len({r['scheme'] for r in rows}) else ' '.join(ss)}")
    return tot

def stage_plan(out, groups, schemes, Ms, ref_dir, write=True):
    setup(out, ref_dir); rows = cells(groups, schemes, Ms, ref_dir); mark_no_nn_price(rows, out)   # after a stage 0 with nn/feat failures
    tot = print_plan(rows, groups, out, ref_dir); miss = missing_references(rows)
    if write:
        _write_csv(os.path.join(out, 'csv', 'plan.csv'), rows, PLAN_COLS)
        _write_csv(os.path.join(out, 'csv', 'missing_references.csv'), miss, ['group', 'index', 'family', 'M', 'label', 'ref_path', 'schemes'])
        print(f"\nwrote {os.path.join(out, 'csv', 'plan.csv')} ({len(rows)} rows), missing_references.csv ({len(miss)} settings)")
    return rows, tot

# ------------------------------------------------------------------ stage 0: prices ----------------------------------------
def snapshot(d):
    """{relative path: sha256} of every file under d ({} when d is absent)"""
    out = {}
    if not os.path.isdir(d): return out
    for root, _, files in os.walk(d):
        for f in files:
            p = os.path.join(root, f); out[os.path.relpath(p, d).replace(os.sep, '/')] = sha256(p)
    return out

def stage_prices(out, rows, price_src, dry_run=False, runner=None):
    """stage 0 (see module doc). Returns 0; SystemExit on a failed measurement; exit 2 when the shared dir changed."""
    from . import group as G, recost_v2_fullT as RV
    from ..ml.training import splits
    if tuple(G.PRICE_CLI_PROTOCOL) != tuple(RV.PRICE_ARGS): raise SystemExit(f'price protocol drift: group {G.PRICE_CLI_PROTOCOL} != recost_v2_fullT {RV.PRICE_ARGS}')
    pdir = os.path.join(out, 'prices'); src = os.path.abspath(price_src)
    if _inside(pdir, src) or _inside(src, pdir): raise SystemExit(f'guard: OUT/prices {pdir} overlaps the shared price dir {src}')
    for f in FORBIDDEN_REL:
        if _inside(pdir, os.path.join(bundle_root(), f)): raise SystemExit(f'guard: OUT/prices {pdir} inside job 1903655 folder')
    todo = [r for r in rows if r['status'] == 'todo']
    needs = sorted({(r['family'], int(r['M'])) for r in todo}); mp = {}
    print(f"\n== stage 0 (prices, alone, sequential) {time.strftime('%H:%M:%S')}: {len(needs)} (family, M) tables -> {pdir}  shared {src}", flush=True)
    if not os.path.isdir(src): print(f'  WARNING: shared price dir absent: {src} (every missing table is measured)', flush=True)
    before = snapshot(src); log = []
    for fam, M in needs:
        t = G.price_table_name(fam, mp); op = G.price_table_path(pdir, fam, M, mp); sp = G.price_table_path(src, fam, M, mp)
        e = dict(table=t, M=M, out=op)
        if os.path.isfile(op): e.update(action='kept', sha256_out=sha256(op)); print(f'  {t} M={M}: present in OUT, kept', flush=True)
        elif os.path.isfile(sp):
            e.update(action='copy', src=sp, sha256_src=before.get(os.path.relpath(sp, src).replace(os.sep, '/'), sha256(sp)))
            if dry_run: print(f'  {t} M={M}: to copy from {sp}', flush=True)
            else:
                os.makedirs(os.path.dirname(op), exist_ok=True); tmp = f'{op}.tmp{os.getpid()}'
                shutil.copyfile(sp, tmp); os.replace(tmp, op); e['sha256_out'] = sha256(op)
                if e['sha256_out'] != e['sha256_src']: raise SystemExit(f'stage 0: copy of {sp} -> {op} differs (sha256)')
                sj = os.path.join(src, 'json', f'prices_{t}_M{M}.json'); oj = os.path.join(pdir, 'json', f'prices_{t}_M{M}.json')
                if os.path.isfile(sj) and not os.path.isfile(oj):
                    os.makedirs(os.path.dirname(oj), exist_ok=True); shutil.copyfile(sj, oj + '.tmp'); os.replace(oj + '.tmp', oj)
                    e.update(json_src=sj, json_sha256=sha256(oj))
                print(f'  {t} M={M}: copied from shared {sp} sha256 {e["sha256_out"][:12]}', flush=True)
        else:
            e['action'] = 'measure'
            res = G.measure_prices_stage0([(fam, M)], pdir, mp, dry_run=dry_run, runner=runner)
            if not dry_run: e['sha256_out'] = sha256(op)
            e['result'] = res
        log.append(e)
    nets = []
    mlk = {}
    for r in todo:
        if G.is_ml_scheme(r['scheme']): mlk.setdefault((G.price_table_name(r['family'], mp), int(r['M']), r['scheme']), r)   # first setting of the table
    ml = sorted(mlk.items())
    env = dict(os.environ); env.update(THREAD_ENV)
    for (t, M, s), r in ml:
        argv = [_py(), '-m', MOD, 'netprices', r['group'], str(r['index']), s, '--price-dir', pdir, '--out', out]
        if dry_run: print(f'  {t} M={M}: + nn/feat keys of {s} where missing (price_arm_nets): {" ".join(argv[1:])}', flush=True); continue
        rc = (runner or _logged_run(os.path.join(out, 'log', 'prices', f'netprices__{t}_M{M}__{s}.log')))(argv, env)
        nets.append(dict(table=t, M=M, scheme=s, rc=rc, sha256_out=sha256(G.price_table_path(pdir, r['family'], M, mp)),
                         log=os.path.join(out, 'log', 'prices', f'netprices__{t}_M{M}__{s}.log')))
        if rc != 0: print(f'  !! nn/feat prices of {s} on {t} M={M} FAILED (rc {rc}): its {s} cells become no_nn_price; comparators still run', flush=True)
    after = snapshot(src)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    doc = dict(shared_dir=src, out_dir=pdir, dry_run=dry_run, tables=log, nn_feat=nets, shared_sha256_before=before,
               shared_unchanged=not changed, shared_changed=changed, time=time.strftime('%Y-%m-%dT%H:%M:%S'))
    fails = [e for e in nets if e['rc'] != 0]; doc['nn_feat_failures'] = fails
    if not dry_run:
        _write_json(os.path.join(out, 'json', 'prices_provenance.json'), doc)
        _write_csv(os.path.join(out, 'csv', 'prices_failures.csv'), fails, ['table', 'M', 'scheme', 'rc', 'log'])
    if changed:
        print(f'!! SHARED PRICE DIR CHANGED during stage 0 ({len(changed)} files): {changed}', file=sys.stderr, flush=True)
        raise SystemExit(2)
    if not dry_run:
        lack = [(f, M) for f, M in needs if not os.path.isfile(G.price_table_path(pdir, f, M, mp))]
        if lack: raise SystemExit(f'stage 0: tables still missing in OUT/prices: {lack}')
    print(f'== stage 0 done: {len(log)} tables ({", ".join(a + " " + str(sum(1 for e in log if e["action"] == a)) for a in ("kept", "copy", "measure"))}), '
          f'{len(ml)} nn/feat appends ({len(fails)} failed, non-fatal); shared dir unchanged ({len(before)} files checked)', flush=True)
    return 0

def _logged_run(lp):
    def run(argv, env):
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        with open(lp, 'a') as fh:
            try: return subprocess.run(argv, env=env, cwd=bundle_root(), stdout=fh, stderr=subprocess.STDOUT).returncode
            except Exception as e: fh.write(f'driver error: {type(e).__name__}: {e}' + chr(10)); return -999
    return run

def nn_price_failures(out):
    """{(table, M, scheme)} whose nn/feat append failed in stage 0 (OUT/json/prices_provenance.json)"""
    p = os.path.join(out, 'json', 'prices_provenance.json')
    if not os.path.isfile(p): return set()
    with open(p) as fh: doc = json.load(fh)
    return {(e['table'], int(e['M']), e['scheme']) for e in doc.get('nn_feat', []) if e.get('rc') != 0}

def mark_no_nn_price(rows, out):
    """todo cells of an ML-named scheme whose (table, M) nn/feat append failed -> status 'no_nn_price' (not tasks)"""
    from . import group as G
    bad = nn_price_failures(out); n = 0
    for r in rows:
        if r['status'] == 'todo' and (G.price_table_name(r['family'], {}), int(r['M']), r['scheme']) in bad:
            r['status'] = 'no_nn_price'; r['reason'] = 'nn/feat price append failed in stage 0 (csv/prices_failures.csv)'; n += 1
    return n

def netprices(group, index, scheme, price_dir):
    """internal: group.price_arm_nets(scheme, <the setting's equation>, OUT table) -- appends only keys the table lacks"""
    from . import group as G
    from ..ml.training import splits
    from ..integrators import registry
    from .nnpred_nnest_runs import ALIAS
    for a, b in ALIAS.items(): registry.REGISTRY.setdefault(a, registry.REGISTRY[b])
    G.torch_threads1()
    fam, kw, _ = splits.settings(group)[int(index)]; M = int(kw.get('M', 128)); check_M([M])
    src = default_price_src()
    if _inside(price_dir, src): raise SystemExit(f'netprices: {price_dir} is the shared price dir: never written')
    tp = G.price_table_path(price_dir, fam, M, {})
    if not os.path.isfile(tp): raise SystemExit(f'netprices: base table missing {tp}')
    added = G.price_arm_nets(scheme, splits.make_equation(fam, kw), tp)
    print(f'netprices {group} {index} {fam} M={M} {scheme}: appended {added or "none (all keys present)"}', flush=True)
    return 0

# ------------------------------------------------------------------ stage 1: runs ------------------------------------------
def tasks_of(rows, out, ref_dir, base_hash):
    from .nnpred_nnest_runs import Task, _exec_argv, _stem
    res = os.path.join(out, 'results'); pdir = os.path.join(out, 'prices'); ts = []
    for r in rows:
        if r['status'] != 'todo': continue
        env = dict(TIMING_ENV); env.update(THREAD_ENV)
        env.update(HOI_RESULTS=res, HOI_PRICE_DIR=pdir, HOI_PRICE_FAMILY_KEY='', HOI_REF_DIR=ref_dir, HOI_REF_NOBUILD='1',
                   HOI_GIT_HASH=task_hash(r['scheme'], base_hash))
        t = Task(_stem('runs', r['group'], f"k{r['k']}", f"{r['label']}__N{r['M']}", r['scheme']),
                 _exec_argv('group', 'run-setting', r['group'], r['scheme'], r['k'], 'all'), env, size=r['size'])
        t.row = r; ts.append(t)
    return ts

def stage_runs(out, rows, ref_dir, pool, dry_run=False, runner=None):
    from . import group as G
    from .nnpred_nnest_runs import run_pool, _bundle_root
    pdir = os.path.join(out, 'prices')
    dropped = [k for k in ENV_DROP if k in os.environ]
    for k in ENV_DROP: os.environ.pop(k, None)               # the pool's children inherit os.environ: never inline / forced rerun
    nnn = mark_no_nn_price(rows, out)
    if nnn: print(f'  {nnn} ML cells set to no_nn_price (their nn/feat append failed in stage 0): listed, not tasks', flush=True)
    base = commit()
    if not base and not dry_run: raise SystemExit('HOI_GIT_HASH empty and no DEPLOYED_COMMIT.txt: source scripts/env.sh first')
    ts = tasks_of(rows, out, ref_dir, base or '<HOI_GIT_HASH unset>')
    lack = sorted({(r['family'], r['M']) for r in rows if r['status'] == 'todo' and not os.path.isfile(G.price_table_path(pdir, r['family'], r['M'], {}))})
    print(f"\n== runs: {len(ts)} tasks, pool {pool}, env dropped {dropped or 'none'}  {time.strftime('%H:%M:%S')}", flush=True)
    if lack:
        msg = f'price tables missing in {pdir}: {lack} (run the prices stage first)'
        if not dry_run: raise SystemExit(msg)
        print(f'  WARNING (dry run): {msg}', flush=True)
    if dry_run:
        for t in sorted(ts, key=lambda t: -t.size):
            print(f"  {t.name}  size {t.size:.3g}: {' '.join(t.argv[1:])}")
        if ts: print(f'  task env (first): {json.dumps(ts[0].env, sort_keys=True)}')
        print('(dry run: nothing run)'); return 0
    provenance('runs', out, dict(pool=pool, n_tasks=len(ts), env_dropped=dropped, task_env_example=ts[0].env if ts else {}))
    res = (runner or (lambda tasks, p, logdir: run_pool(tasks, p, logdir, cwd=_bundle_root())))(ts, pool, os.path.join(out, 'log', 'runs'))
    by = {t.name: (rc, sec, lp) for t, rc, sec, lp in res}; summ = []; nf = 0
    tasks_by_row = {id(t.row): t for t in ts}
    for r in rows:
        t = tasks_by_row.get(id(r)); d = dict(r)
        if t is None: d.update(task='', rc='', seconds='', result=f"not a task ({r['status']})", log='')
        else:
            rc, sec, lp = by.get(t.name, (None, '', ''))
            d.update(task=t.name, rc='' if rc is None else rc, seconds=sec, log=lp,
                     result='not run' if rc is None else ('ok' if rc == 0 else 'FAILED'))
            nf += rc is None or rc != 0
        summ.append(d)
    _write_csv(os.path.join(out, 'csv', 'runs_summary.csv'), summ, SUMMARY_COLS)
    print(f"== runs finished: {len(res) - nf} ok, {nf} failed / not run  -> {os.path.join(out, 'csv', 'runs_summary.csv')}", flush=True)
    for d in summ:
        if d['result'] in ('FAILED', 'not run'): print(f"  {d['result']} rc={d['rc']} {d['task']}  log {d['log']}")
    return 1 if nf else 0

# ------------------------------------------------------------------ CLI ----------------------------------------------------
def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='recost_old_bigM', description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=('plan', 'prices', 'runs', 'pool', 'netprices'))
    ap.add_argument('args', nargs='*')
    ap.add_argument('--out', default=''); ap.add_argument('--groups', default=','.join(GROUPS))
    ap.add_argument('--schemes', default=None); ap.add_argument('--arms', default=ARMS_DEFAULT)
    ap.add_argument('--M', default=','.join(map(str, M_DEFAULT))); ap.add_argument('--ref-dir', default='')
    ap.add_argument('--price-src', default=''); ap.add_argument('--price-dir', default='')
    ap.add_argument('--pool', type=int, default=int(os.environ.get('NSLOTS') or 1)); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd == 'netprices':
        if len(a.args) != 3 or not a.price_dir: raise SystemExit('netprices <group> <setting index> <scheme> --price-dir DIR')
        if a.out: guard_out(os.path.abspath(a.out))
        return netprices(a.args[0], int(a.args[1]), a.args[2], os.path.abspath(a.price_dir))
    out = os.path.abspath(a.out or default_out()); ref_dir = os.path.abspath(a.ref_dir or default_ref_dir())
    groups = check_groups(_list(a.groups)); Ms = check_M(_list(a.M, int)); schemes = schemes_of(a.schemes, a.arms)
    write = not (a.dry_run and a.cmd != 'plan')
    rows, _ = stage_plan(out, groups, schemes, Ms, ref_dir, write=write)
    if a.cmd == 'plan':
        provenance('plan', out, dict(groups=groups, schemes=schemes, M=Ms, ref_dir=ref_dir)); return 0
    if a.cmd == 'prices':
        src = os.path.abspath(a.price_src or default_price_src())
        if not a.dry_run: provenance('prices', out, dict(price_src=src))
        return stage_prices(out, rows, src, dry_run=a.dry_run)
    return stage_runs(out, rows, ref_dir, max(1, a.pool), dry_run=a.dry_run)

if __name__ == '__main__':
    for _v, _x in THREAD_ENV.items(): os.environ.setdefault(_v, _x)
    sys.exit(main(sys.argv[1:]))
