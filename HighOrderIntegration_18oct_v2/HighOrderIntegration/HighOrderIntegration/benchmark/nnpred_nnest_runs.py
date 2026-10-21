"""benchmark/nnpred_nnest_runs.py -- the "lock in v2 performance" driver (Sanaa, 21 Oct). Results name
RUN_NAME = Step1_NNpredictor_noMLinStep2_Step3_NNestimator. It runs inside ONE single SGE job (one qstat line, no array, no
second job: scripts/submit_Step1_NNpredictor_noMLinStep2_Step3_NNestimator.sh, -pe smp N). The three stages run one after the
other; inside a stage, N tasks run at a time. Each task is its own single-threaded process (`python3 -m ...` from the bundle
root, OMP/MKL/OPENBLAS_NUM_THREADS=1), launched by a pool of N worker threads.

  python3 -m HighOrderIntegration.benchmark.nnpred_nnest_runs run   [--stages 1,2,3] [--pool N] [--arms A,B] [--groups G,H] [--repeats 10] [--warm 8] [--dry-run]
  python3 -m HighOrderIntegration.benchmark.nnpred_nnest_runs plan  <1|2|3> [--arms ...] [--groups ...]      # list the tasks, run nothing
  python3 -m HighOrderIntegration.benchmark.nnpred_nnest_runs exec  <group|step_profile> <args...>          # one task (used by the pool)

`exec` registers the ARM aliases (REGISTRY[alias] = REGISTRY[base], in that process only), then calls benchmark.group.main or
benchmark.step_profile.main with the remaining arguments, so the commands and their parsing are exactly those of the comparators.

STAGES
  1  runs     every test group (T0campaign T1 T2 T3 T3sweep T4 T5 T6 T7) x the arms, default the TWO arms
              SANAA5-ML-v2   = NN predictor + NN estimator (registry key: est 'estimator3_v2', pred 'ml3' / 'v2', theta 0.2)
              rHEM3-samenode = the exact arm rHEM3 (alias of REGISTRY['rHEM3'], identical constructor) rerun in this job, so
                               that both arms are timed on the same node. Its rows, states, limits and done markers are named
                               __rHEM3-samenode: they never overwrite or mix with the comparator campaign's __rHEM3 files.
                               The row's scheme column says rHEM3-samenode and its git_hash records the alias (below).
              Per (group, setting task k, arm): `exec group run-setting <G> <arm> <k> all`, the comparators' command
              (same ladder, protocols, references, row format, limits and done markers). k indexes
              group.setting_tasks(G, [arm], None). Resume-safe: a setting with a done marker is not a task; inside a task
              run-setting keeps every existing rung row. Timing as the comparator plans: M <= 256 at HOI_TIMING_REPEATS=3 /
              HOI_TIMING_WARMUP=1, M >= 512 at 1 / 0. T7 (adaptive) included (both arms are RHEM3, which runs T7).
              Provenance: each task gets HOI_GIT_HASH = <bundle commit>+<RUN_NAME>:<sha12 of this file>[+alias:<alias>=<base>],
              which goes into the git_hash column of every row and done marker (check_row compares only the first 8
              characters with HOI_EXPECT_GIT).
              Optional arms (off): mlEst = SANAA5-mlEst-v2 (registry key); mlPred = SANAA5-mlPred with
              HOI_NET_MAP=predictor3_small_h3=predictor3_v2 in that process only (files named __SANAA5-mlPred).
  2  profile  benchmark.step_profile over EVERY (group, setting, scheme) that has rows: the 8 comparators, rHEM3 and
              SANAA5-num (T7: its 5) plus the arms, at every rung the rows reached. Per task:
              `exec step_profile run <G> <k> <scheme> --mmax all --no-ml --repeats R --warm W`. Resume-safe: a
              (setting, scheme) whose profile CSV has a line per row file and no 'failed' / 'skipped: nets absent' line
              is not a task (the profiler writes its CSV atomically, at the end). A (setting, scheme) with no row file is
              not a task (the profiler would fall back to the full ladder, which nobody ran). Then step_profile.combine per
              group, in this process -> csv/step_profile/<G>_C_M_dt.csv.
  3  plots    `benchmark.perf_plots <G>` per group: F-E, F-M, order and F-D, for every scheme with rows, plus their tables,
              under testing/{png,pdf,csv,md}/<RUN_NAME>/<G>/. These are rewritten on every run.
A failing task never stops the others or the next stage. The log lists the failures at the end, and the exit code is 1 when
any task failed. Per-task logs: data/comparators/testing/log/<RUN_NAME>/<stage>/<task>.log. The log header records the host,
the commit, the sha256 of the files the stages run, the pool size and the per-stage timing."""
import os, re, sys, time, json, socket, hashlib, subprocess, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

RUN_NAME = 'Step1_NNpredictor_noMLinStep2_Step3_NNestimator'     # Sanaa's name of these results (folders, job and log names)
GROUPS = ('T0campaign', 'T1', 'T2', 'T3', 'T3sweep', 'T4', 'T5', 'T6', 'T7')
COMP = ('ARK3', 'ARK3-NI', 'ETDRK4', 'EXPRB43', 'ROS3P', 'SDIRK3', 'BDF4', 'SSPRK3', 'rHEM3', 'SANAA5-num')
COMP_T7 = ('ARK3', 'ARK3-NI', 'ROS3P', 'rHEM3', 'SANAA5-num')
ALIAS = {'rHEM3-samenode': 'rHEM3'}                  # registry aliases registered by `exec` (alias -> base key; same constructor)
ARM_DEFAULT = 'SANAA5-ML-v2,rHEM3-samenode'
ARM_ALIASES = {'v2': 'SANAA5-ML-v2', 'SANAA5-ML-v2': 'SANAA5-ML-v2', 'exact': 'rHEM3-samenode', 'rHEM3-samenode': 'rHEM3-samenode',
               'mlEst': 'SANAA5-mlEst-v2', 'SANAA5-mlEst-v2': 'SANAA5-mlEst-v2', 'mlPred': 'SANAA5-mlPred', 'SANAA5-mlPred': 'SANAA5-mlPred'}
ARM_ENV = {'SANAA5-mlPred': {'HOI_NET_MAP': 'predictor3_small_h3=predictor3_v2'}}
MLARGE = 512                                          # M >= 512: timing 1 + 0, as the m512 comparator plan
THREAD_ENV = {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
PKG = 'HighOrderIntegration'

# ------------------------------------------------------------------ the pool (importable, tested on fake tasks) -----------
class Task:
    """one subprocess: name (unique, a file stem), argv, extra env, a size hint (bigger first)"""
    def __init__(self, name, argv, env=None, size=0):
        self.name, self.argv, self.env, self.size = name, list(argv), dict(env or {}), size
    def __repr__(self): return f'Task({self.name!r})'

def _run_one(task, logdir, cwd, timeout=None):
    env = dict(os.environ); env.update(THREAD_ENV); env.update(task.env)
    os.makedirs(logdir, exist_ok=True); lp = os.path.join(logdir, f'{task.name}.log'); t0 = time.time()
    try:
        with open(lp, 'a') as fh:                                # append: a resumed attempt keeps the failed one's log
            fh.write(f"# {time.strftime('%Y-%m-%dT%H:%M:%S')} host {socket.gethostname()} argv {' '.join(task.argv)} env {json.dumps(task.env)}\n"); fh.flush()
            rc = subprocess.run(task.argv, stdout=fh, stderr=subprocess.STDOUT, cwd=cwd, env=env, timeout=timeout).returncode
    except Exception as e:                                       # a pool worker never raises: the failure is a result
        rc = -999
        try:
            with open(lp, 'a') as fh: fh.write(f'\n# driver error: {type(e).__name__}: {e}\n{traceback.format_exc()}')
        except OSError: pass
    return task, rc, time.time() - t0, lp

def run_pool(tasks, pool, logdir, cwd=None, timeout=None, echo=print):
    """run every task with at most `pool` at a time (largest size first); returns [(task, rc, seconds, log path)] in completion
    order. A failing task (rc != 0) does not stop the others."""
    order = sorted(tasks, key=lambda t: -t.size); out = []; n = len(order)
    if not order: return out
    with ThreadPoolExecutor(max_workers=max(1, int(pool))) as ex:
        futs = [ex.submit(_run_one, t, logdir, cwd, timeout) for t in order]
        for f in as_completed(futs):
            t, rc, sec, lp = f.result(); out.append((t, rc, sec, lp))
            echo(f"  [{len(out):4d}/{n}] {'ok  ' if rc == 0 else 'FAIL'} rc={rc:<4d} {sec:8.1f} s  {t.name}", flush=True)
    return out

# ------------------------------------------------------------------ task lists --------------------------------------------
def _py(): return os.environ.get('PYTHON') or sys.executable

def _arms(spec):
    out = []
    for a in [x.strip() for x in re.split(r'[,: ]+', spec or ARM_DEFAULT) if x.strip()]:
        if a not in ARM_ALIASES: raise SystemExit(f'unknown arm {a!r}: one of {sorted(ARM_ALIASES)}')
        if ARM_ALIASES[a] not in out: out.append(ARM_ALIASES[a])
    return out

def _groups(spec):
    g = [x.strip() for x in re.split(r'[,: ]+', spec or ','.join(GROUPS)) if x.strip()]
    bad = [x for x in g if x not in GROUPS]
    if bad: raise SystemExit(f'unknown group(s) {bad}: one of {GROUPS}')
    return g

def _stem(*parts): return '__'.join(str(p).replace('/', '-').replace(' ', '') for p in parts)

def _settings(group, scheme):
    """[(k, setting index, eq, M, ladder)] of benchmark.group.setting_tasks(group, [scheme], None): k = the run-setting /
    step_profile index; ladder = the setting's ('tol', ...) on adaptive settings, else None (the campaign ladder)"""
    from . import group as G
    from ..ml.training import splits
    out = []
    for k, (i, (fam, kw, lad), ss) in enumerate(G.setting_tasks(group, [scheme], None)):
        eq = splits.make_equation(fam, kw); out.append((k, i, eq, int(getattr(eq, 'M', eq.n)), lad if (lad and lad[0] == 'tol') else None))
    return out

def _self_sha12(): return sha256(os.path.abspath(__file__))[:12]

def stage1_hash(arm):
    """the HOI_GIT_HASH of a stage-1 task: bundle commit + this driver (+ the alias it runs)"""
    base = os.environ.get('HOI_GIT_HASH', '').strip()
    if not base: raise SystemExit('HOI_GIT_HASH is empty: source scripts/env.sh (it reads DEPLOYED_COMMIT.txt) before stage 1')
    h = f'{base}+{RUN_NAME}:{_self_sha12()}'
    return h + (f'+alias:{arm}={ALIAS[arm]}' if arm in ALIAS else '')

def _exec_argv(module, *args): return [_py(), '-m', f'{PKG}.benchmark.nnpred_nnest_runs', 'exec', module, *[str(a) for a in args]]

def ml_tasks(groups, arms):
    """(tasks, notes): the arm settings with no done marker"""
    from .group import done_path
    from ..io.naming import physics_label
    tasks, notes = [], dict(done=0, todo=0, done_elsewhere=0)
    for g in groups:
        for arm in arms:
            for k, i, eq, M, lad in _settings(g, arm):
                dp = done_path(g, eq, arm)
                if os.path.exists(dp):
                    notes['done'] += 1
                    try:
                        with open(dp) as fh: gh = str(json.load(fh).get('git_hash', ''))
                    except (OSError, ValueError): gh = ''
                    if f'+{RUN_NAME}:' not in gh:                    # made by another campaign: kept (run-setting would skip it too), but said
                        notes['done_elsewhere'] += 1; print(f'  WARNING: {dp} was not written by this driver (git_hash {gh!r}); its rows are kept as they are', flush=True)
                    continue
                env = dict(ARM_ENV.get(arm, {})); env['HOI_GIT_HASH'] = stage1_hash(arm)
                if M >= MLARGE: env.update(HOI_TIMING_REPEATS='1', HOI_TIMING_WARMUP='0')
                else: env.update(HOI_TIMING_REPEATS='3', HOI_TIMING_WARMUP='1')
                tasks.append(Task(_stem('runs', g, f'k{k}', f'{physics_label(eq)}__N{M}', arm),
                                  _exec_argv('group', 'run-setting', g, arm, k, 'all'), env, size=M))
                notes['todo'] += 1
    return tasks, notes

def _row_files(group):
    """the set of row file names of rows/<group>/ (one listing per group)"""
    from .. import paths
    d = paths.rows_dir(group)
    return set(fn for fn in os.listdir(d) if fn.endswith('.csv')) if os.path.isdir(d) else set()

def profiled_rows(files, eq, scheme, lad):
    """the number of row files the profiler will give a line: the rungs of the campaign ladder (constant step) or the
    tolerances of the setting (adaptive) whose row file exists, with the setting's own T in the label (step_profile walks
    exactly these; a row at another Nt or T would never get a line)"""
    from ..io.naming import run_label
    from .group import campaign_ladder
    keys = [dict(tol=t) for t in lad[1:]] if lad else [dict(Nt=n) for n in campaign_ladder()]
    return sum(1 for kw in keys if f'{run_label(eq, **kw)}__{scheme}.csv' in files)

PROFILE_RETRY = ('failed', 'skipped: nets absent')
def profile_complete(path, n_rows=0):
    """True when the profile CSV exists, has a line for each of the n_rows comparator rows (rows added since, e.g. by a
    resumed ladder, make it incomplete) and none of its lines asks for a retry (failed, nets absent)"""
    import csv
    if not os.path.exists(path): return False
    try:
        with open(path, newline='') as fh: lines = list(csv.DictReader(fh))
    except (OSError, csv.Error): return False
    return bool(lines) and len(lines) >= int(n_rows) and not any(str(l.get('status', '')).startswith(PROFILE_RETRY) for l in lines)

def profile_tasks(groups, arms, repeats, warm):
    from .step_profile import out_path
    from ..io.naming import physics_label
    tasks, notes = [], dict(done=0, todo=0, no_rows=0)
    for g in groups:
        files = _row_files(g); schemes = list(COMP_T7 if g == 'T7' else COMP) + [a for a in arms if a not in COMP]
        for sch in schemes:
            for k, i, eq, M, lad in _settings(g, sch):
                phys = physics_label(eq); nr = profiled_rows(files, eq, sch, lad)
                if not nr: notes['no_rows'] += 1; continue
                if profile_complete(out_path(g, eq, sch), nr): notes['done'] += 1; continue
                tasks.append(Task(_stem('profile', g, f'k{k}', f'{phys}__N{M}', sch),
                                  _exec_argv('step_profile', 'run', g, k, sch, '--mmax', 'all', '--no-ml', '--repeats', repeats, '--warm', warm),
                                  ARM_ENV.get(sch, {}), size=M * nr))
                notes['todo'] += 1
    return tasks, notes

def plot_tasks(groups, arms):
    a = ','.join(arms)
    return [Task(_stem('plots', g), [_py(), '-m', f'{PKG}.benchmark.perf_plots', g, '--arms', a], size=1) for g in groups], dict(todo=len(groups))

# ------------------------------------------------------------------ provenance --------------------------------------------
FILES = ('benchmark/nnpred_nnest_runs.py', 'benchmark/perf_plots.py', 'benchmark/step_profile.py', 'benchmark/group.py', 'benchmark/protocols.py',
         'benchmark/cost.py', 'benchmark/instrument.py', 'benchmark/figures.py', 'integrators/registry.py', 'integrators/sanaa/rhem3.py',
         'ml/models.py', 'ml/features.py')
def sha256(path):
    try:
        with open(path, 'rb') as fh: return hashlib.sha256(fh.read()).hexdigest()
    except OSError: return 'MISSING'

def header(stage, pool, extra=()):
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    from .. import paths
    print('=' * 100)
    print(f"{RUN_NAME} {stage}  {time.strftime('%Y-%m-%dT%H:%M:%S')}  host {socket.gethostname()}  pid {os.getpid()}")
    print(f"commit   HOI_GIT_HASH={os.environ.get('HOI_GIT_HASH', '?')}  (SGE job {os.environ.get('JOB_ID', '-')}, NSLOTS {os.environ.get('NSLOTS', '-')})")
    print(f"pool     {pool} workers, each task single-threaded (OMP/MKL/OPENBLAS = 1)")
    print(f"python   {_py()}  ({sys.version.split()[0]})")
    print(f"results  {paths.results_dir('testing', 'csv')}   models {paths.MODELS}   refs {os.environ.get('HOI_REF_DIR', '(default)')}")
    for f in FILES: print(f"sha256   {sha256(os.path.join(pkg, f))}  {PKG}/{f}")
    for e in extra: print(e)
    print('=' * 100, flush=True)

# ------------------------------------------------------------------ stages ------------------------------------------------
def _logdir(stage):
    from .. import paths
    return paths.results_dir('testing', 'log', RUN_NAME, stage)     # R7: the .log files in their own type folder

def _bundle_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def run_stage(stage, tasks, notes, pool, dry_run=False):
    t0 = time.time(); print(f"\n== stage {stage}: {len(tasks)} tasks  {json.dumps(notes)}  {time.strftime('%H:%M:%S')}", flush=True)
    if dry_run:
        for t in sorted(tasks, key=lambda t: -t.size): print(f"  {t.name}: {' '.join(t.argv[1:])} {json.dumps(t.env) if t.env else ''}")
        return [], 0.0
    res = run_pool(tasks, pool, _logdir(stage), cwd=_bundle_root())
    fails = [(t, rc, lp) for t, rc, _, lp in res if rc != 0]; dt = time.time() - t0
    print(f"== stage {stage} finished: {len(res) - len(fails)} ok, {len(fails)} failed, {dt:.0f} s", flush=True)
    return fails, dt

def _combine(groups):
    from . import step_profile as SP
    fails = []
    for g in groups:
        try: SP.combine(g)
        except Exception as e: print(f'  combine {g} FAILED: {type(e).__name__}: {e}', flush=True); fails.append(g)
    return fails

def exec_task(argv):
    """one pool task: register the aliases (this process only), then the module's own CLI"""
    from ..integrators import registry
    for alias, base in ALIAS.items(): registry.REGISTRY.setdefault(alias, registry.REGISTRY[base])
    mod, rest = argv[0], list(argv[1:])
    if mod == 'group':
        from . import group; group.main(rest)
    elif mod == 'step_profile':
        from . import step_profile; step_profile.main(rest)
    else: raise SystemExit(f'exec: unknown module {mod!r} (group | step_profile)')
    return 0

STAGE_NAME = {1: 'runs', 2: 'profile', 3: 'plots'}
def stage_tasks(st, groups, arms, reps, warm):
    return {1: lambda: ml_tasks(groups, arms), 2: lambda: profile_tasks(groups, arms, reps, warm), 3: lambda: plot_tasks(groups, arms)}[st]()

def main(argv):
    argv = list(argv)
    if argv and argv[0] == 'exec': return exec_task(argv[1:])
    def opt(name, default):
        if name in argv:
            j = argv.index(name); v = argv[j + 1]; del argv[j:j + 2]; return v
        return default
    dry = '--dry-run' in argv
    if dry: argv.remove('--dry-run')
    pool = int(opt('--pool', os.environ.get('NSLOTS') or 1)); arms = _arms(opt('--arms', None)); groups = _groups(opt('--groups', None))
    reps = int(opt('--repeats', 10)); warm = int(opt('--warm', 8))
    stages = sorted({int(x) for x in re.split(r'[,: ]+', opt('--stages', '1,2,3')) if x.strip()})
    if not set(stages) <= {1, 2, 3}: raise SystemExit(f'--stages takes 1, 2 and / or 3, got {stages}')
    if not argv or argv[0] not in ('run', 'plan'): raise SystemExit(__doc__)
    if argv[0] == 'plan':
        st = int(argv[1]) if len(argv) > 1 else 1
        tasks, notes = stage_tasks(st, groups, arms, reps, warm); run_stage(STAGE_NAME[st], tasks, notes, pool, dry_run=True); return 0
    if not dry and any(os.environ.get(k) != '1' for k in THREAD_ENV): print('note: the parent has threads != 1; every task gets 1', flush=True)
    header('run', pool, [f'stages   {stages}', f'arms     {arms}  (aliases {ALIAS})', f'groups   {groups}', f'profiler repeats {reps} warm {warm}'])
    T = {}; failed = []
    for st in stages:
        name = STAGE_NAME[st]
        tasks, notes = stage_tasks(st, groups, arms, reps, warm)       # planned when the stage starts: sees the previous stage's files
        f, T[name] = run_stage(name, tasks, notes, pool, dry); failed += [(name, *x) for x in f]
        if st == 2 and not dry:
            t0 = time.time(); cf = _combine(groups); T['combine'] = time.time() - t0
            failed += [('combine', Task(f'combine_{g}', []), 1, '') for g in cf]
    print('\n== per-stage wall: ' + ', '.join(f'{k} {v:.0f} s' for k, v in T.items()))
    if failed:
        print(f'== FAILURES ({len(failed)}):')
        for st, t, rc, lp in failed: print(f'  {st:8s} rc={rc}  {t.name}  log {lp}')
    else: print('== no failures')
    print(f"== end {time.strftime('%Y-%m-%dT%H:%M:%S')}", flush=True)
    return 1 if failed else 0

if __name__ == '__main__': sys.exit(main(sys.argv[1:]))
