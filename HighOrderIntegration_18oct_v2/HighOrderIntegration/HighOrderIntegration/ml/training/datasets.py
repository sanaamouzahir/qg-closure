"""ml/training/datasets.py — training records: run the exact production scheme ('rHEM3': exact predictor and exact
estimate) on every setting of a split and keep one record per accepted step (h, the three history levels and their f,
the accepted state, the predictor, the defect alpha, the sharp and bound estimates, the diffusivity field, dx).
Records go to data/<split>/<family>/<run_label>/records.npz + meta.json (io/records.py). No reference solution is
computed for training data (it is not needed and is the expensive part).

  python -m HighOrderIntegration.ml.training.datasets generate <split> [--scheme rHEM3] [--limit K] [--workers W]
  python -m HighOrderIntegration.ml.training.datasets generate_index <split> <i> [--retry-failed] [--ndot]
  python -m HighOrderIntegration.ml.training.datasets count <split>        (reads meta.json only, never the records)
  python -m HighOrderIntegration.ml.training.datasets qc <split>        exit 0 = complete and clean, 3 = R3/R3b STOP,
                                                                         4 = incomplete (failed, missing or pending runs)
  python -m HighOrderIntegration.ml.training.datasets array_plan <split> [--chunk 400]   (Slurm chunks: scripts/orcd_generate.sbatch)
  python -m HighOrderIntegration.ml.training.datasets generate_pack <split> <task> <ntasks> [--retry-failed] [--stop-bound q|exact]
  python -m HighOrderIntegration.ml.training.datasets pack_plan <split> <ntasks>     (PACK=<ntasks> mode of orcd_generate.sbatch)
stop_bound (Sanaa, 20 Oct): --stop-bound or $HOI_STOP_BOUND ('q' default = the production records; 'exact' = the q/(1-q) stop
test, written only under a data root named data_qexact: HOI_DATA=$HOI_ROOT/data_qexact). meta.json carries stop_bound.
Resumable: a run whose folder has meta.json is skipped, except a FAILED run (finished = false) when retry_failed /
--retry-failed is given: it is run again and its earlier fail messages are kept in meta['previous_fails'].
Legacy splits (legacy_*) are written under paths.DATA_LEGACY, not paths.DATA (paths.data_root).
Test groups with records (RECORD_TEST_GROUPS, ruling R2 19 Oct) are written under paths.DATA/test/<group>/ and are for
EVALUATION ONLY. THE GATE: every reader (load, load_many, iter_records, load_for_training) takes role= and defaults to
'train'; any training-side role (train, val, early_stopping, model_selection) that would touch data/test/ raises
TestDataAccess before a byte is read. Only role='eval' (ml/validation/evaluate.py) may read test groups.
ML-3 data lane (round 2; --ndot, OFF by default): the same runs, plus ndot.npz per run folder = one row per residual
evaluation (pass k) of every accepted step: u^(k), f, L f, J f, f_t, kappa, t, h, dx, e_prev, theta, Lfresh, step index
istep (into records.npz) and pass index k. The run itself is unchanged (records.npz and meta counters bit-identical: the
pass record is uncounted). Refused unless the data root (HOI_DATA) is a folder named data_ndot (NDOT_ROOT_NAME), so the
production data root never receives an ndot file and the ndot root never mixes with it."""
import os, sys, json, time, math, numpy as np
from ... import paths
from ...integrators.registry import REGISTRY
from ...integrators.sanaa.rhem3 import DATA_GEN_RULES_V as _DATA_RULES     # data generation keeps the legacy rules (rhem3.py)
from ...integrators.linear.solvers import KrylovRational
from ...integrators.linear.banded import Banded
from ...io.naming import run_label
from ...io.records import write_records, read_records
from . import splits

# ---- the test-data gate (ruling R2, 19 Oct: machine check, not convention) ----
TRAINING_ROLES = ('train', 'val', 'early_stopping', 'model_selection')     # read data/train and data/val ONLY
EVAL_ROLES = ('eval',)                                                       # evaluation (spec D.6): may read data/test
class TestDataAccess(RuntimeError):
    """a training / validation / early-stopping / model-selection path tried to read test data: gate failure"""
def _splits_of(split): return [x.strip() for x in (split.split(',') if isinstance(split, str) else split) if x.strip()]
def assert_role(split, role, folders=()):
    """raise TestDataAccess if a training-side role would read a test group (by name, or by path under data/test)"""
    if role in EVAL_ROLES: return
    if role not in TRAINING_ROLES: raise ValueError(f'unknown data role {role!r}: one of {TRAINING_ROLES + EVAL_ROLES}')
    for sp in _splits_of(split):
        if paths.is_test_split(sp) or paths.under_test_root(paths.data_dir(sp)):
            raise TestDataAccess(f'GATE: role {role!r} may not read test data (split {sp!r} -> {paths.data_dir(sp)}); test groups are evaluation-only (ruling R2)')
    for d in folders:
        if paths.under_test_root(d): raise TestDataAccess(f'GATE: role {role!r} may not read test folder {d}')

# test groups that get records (ruling R2; T6 added by Sanaa 19 Oct: inexact-L records for EVALUATION under data/test/T6;
# inexact L stays excluded from train / val, checked by leak_audit.audit). T0, T4, T7 and the benchmark-ladder groups
# T0campaign / T3sweep are rows, never records.
RECORD_TEST_GROUPS = ('T1', 'T2', 'T3', 'T5', 'T6')
BANDED_FROM_M = 2048          # train / val at M >= 2048: Banded back-end (dense LU is O(M^3)); below it KrylovRational, AS FROZEN (the
                              # 673d8444 data; counts agree with Banded only up to rule R15: one flipped step decision at most)
DATA_BACKEND_ENV = 'HOI_DATA_BACKEND'      # train / val back-end switch: '' / 'frozen' (default) = the frozen choice above;
DATA_BACKENDS = ('', 'frozen', 'banded')   # 'banded' = Banded (v5) at every M (mseas bundle, Sanaa 20 Oct); default unchanged
def data_backend_mode():
    """$HOI_DATA_BACKEND, validated: '' (unset) / 'frozen' = the frozen Krylov-below-2048 choice, 'banded' = Banded at every M"""
    v = os.environ.get(DATA_BACKEND_ENV, '').strip().lower()
    if v not in DATA_BACKENDS: raise ValueError(f'{DATA_BACKEND_ENV}={v!r}: one of {DATA_BACKENDS[1:]} (unset = frozen)')
    return v or 'frozen'
def generator_backend(split, M):
    """the linear back-end of a record run. Test groups (data/test/<group>) ALWAYS use Banded with the banded Jacobian (R9:
    test records are v5 runs). Train / val keep the frozen choice: Krylov below BANDED_FROM_M, Banded at or above it,
    unless $HOI_DATA_BACKEND=banded (then Banded at every M). meta.json records the back-end the run actually used."""
    if data_backend_mode() == 'banded': return Banded
    return Banded if (paths.is_test_split(split) or M >= BANDED_FROM_M) else KrylovRational
def check_record_split(split, allow_parked=False):
    if paths.is_test_split(split) and split not in RECORD_TEST_GROUPS and not allow_parked:
        raise ValueError(f'{split} gets no records (ruling R2: record test groups are {RECORD_TEST_GROUPS}); allow_parked=True to override')

def all_first_step_rejected(counters):
    """R3b: every constant step was rejected in first-step mode (nsubfb == nfirstest == nsteps > 0)"""
    c = counters or {}; n = int(c.get('nsteps', 0))
    return n > 0 and int(c.get('nsubfb', -1)) == n and int(c.get('nfirstest', -1)) == n

def empty_reason(counters):
    """R3(a): the reason a FINISHED run has 0 records, derived from its counters (also for metas written before the fix)"""
    c = counters or {}; n = int(c.get('nsteps', 0)); sub, fe, inadm = (int(c.get(k, 0)) for k in ('nsubfb', 'nfirstest', 'ninadm'))
    if all_first_step_rejected(c): return f'all {n} steps rejected in first-step mode (nsubfb={sub}, nfirstest={fe})'
    return f'0 records from {n} steps: not all rejected in first-step mode (nsubfb={sub}, nfirstest={fe}, ninadm={inadm})'

RECORD_KEYS_673D = ('h', 't', 'un', 'um', 'uq', 'fn', 'fm', 'fq', 'uP', 'u1', 'alpha', 'e_sharp', 'e_bound', 'kappa', 'upp', 'dx', 'ncorr')   # the 673d8444 fields
# R19 stop fields (record-only in the scheme; rhem3 corrections()): rate0 = the rate used at the first correction, npass, nd1 =
# ||du_1||, e_prev_used, theta. APPENDED (every 673d8444 field stays byte-identical); lane 1b's tolerance loss needs them, so
# training data must be regenerated to carry them (only when the 1b lane runs). Records written before have none of them.
STOP_RECORD_KEYS = ('rate0', 'npass', 'nd1', 'e_prev_used', 'theta')
# stop_bound (Sanaa, 20 Oct): the correction stop test of the generator (rhem3 option stop_bound). APPENDED like the R19
# fields: stop_bound = 0 ('q', the default) or 1 ('exact', q/(1-q) with the 0.9 cap), rate_stop = the rate the test used at
# the accepting pass, stop_fac = its multiplier of ||du||. Records written before have none of them.
STOP_BOUND_RECORD_KEYS = ('stop_bound', 'rate_stop', 'stop_fac')
# Stage A (20 Oct): Jf1 = J(u1) f(u1) + f_t(u1, t_{n+1}), the tangent at the accepted state, for the ML-NP target h Ndot(u1)
# (ml/training/train_np.py). APPENDED like the fields above; records written before have none of it.
STAGEA_RECORD_KEYS = ('Jf1',)
RECORD_KEYS = RECORD_KEYS_673D + STOP_RECORD_KEYS + STOP_BOUND_RECORD_KEYS + STAGEA_RECORD_KEYS

NDOT_ROOT_NAME = 'data_ndot'
NDOT_KEYS = ('k', 'u', 'f', 'Lf', 'Jf', 'ft', 'kappa', 't', 'h', 'dx', 'e_prev', 'theta', 'Lfresh')
def check_ndot_root():
    """the ML-3 lane writes only under a data root named data_ndot (HOI_DATA=$HOI_ROOT/data_ndot)"""
    if os.path.basename(os.path.normpath(paths.DATA)) != NDOT_ROOT_NAME:
        raise ValueError(f'--ndot writes only under a data root named {NDOT_ROOT_NAME!r} (HOI_DATA={paths.DATA}); set HOI_DATA=$HOI_ROOT/{NDOT_ROOT_NAME}')
def write_ndot(d, rec):
    """<run folder>/ndot.npz: the passes of every accepted step, stacked, with istep (record index) and k (pass index)"""
    rows = [(i, q) for i, r in enumerate(rec) for q in r.get('ndot_passes', [])]
    if not rows: return 0
    arr = {k: np.stack([np.asarray(q[k]) for _, q in rows]) for k in NDOT_KEYS}; arr['istep'] = np.array([i for i, _ in rows])
    np.savez_compressed(os.path.join(d, 'ndot.npz'), **arr); return len(rows)

# stop_bound='exact' data (Sanaa, 20 Oct): written ONLY under a data root named data_qexact (HOI_DATA=$HOI_ROOT/data_qexact),
# so it never mixes with (or overwrites) the production 'q' records; that root receives 'exact' records only.
QEXACT_ROOT_NAME = 'data_qexact'
STOP_BOUND_ENV = 'HOI_STOP_BOUND'
def resolve_stop_bound(stop_bound=None):
    """the generator's stop bound: the argument, else $HOI_STOP_BOUND, else 'q' (the default)"""
    from ...integrators.sanaa.rhem3 import STOP_BOUNDS
    sb = stop_bound if stop_bound is not None else (os.environ.get(STOP_BOUND_ENV) or 'q')
    if sb not in STOP_BOUNDS: raise ValueError(f'stop_bound={sb!r} (or ${STOP_BOUND_ENV}): one of {STOP_BOUNDS}')
    return sb
def check_stop_bound_root(sb, split=None):
    """'exact' only under a root named data_qexact; that root takes 'exact' only; legacy_* splits (paths.DATA_LEGACY) never 'exact'"""
    if sb == 'exact' and split is not None and paths.data_root(split) == paths.DATA_LEGACY: raise ValueError(f"stop_bound='exact' is refused for legacy split {split!r} (it would write under HOI_DATA_LEGACY={paths.DATA_LEGACY})")
    root_is_qx = os.path.basename(os.path.normpath(paths.DATA)) == QEXACT_ROOT_NAME
    if sb == 'exact' and not root_is_qx: raise ValueError(f"stop_bound='exact' writes only under a data root named {QEXACT_ROOT_NAME!r} (HOI_DATA={paths.DATA}); set HOI_DATA=$HOI_ROOT/{QEXACT_ROOT_NAME}")
    if sb != 'exact' and root_is_qx: raise ValueError(f"the data root {paths.DATA} ({QEXACT_ROOT_NAME}) takes stop_bound='exact' records only (got {sb!r})")

def generate_setting(family, kw, ladder, split, scheme='rHEM3', verbose=True, retry_failed=False, ndot=False, stop_bound=None):
    if ndot: check_ndot_root()
    sb = resolve_stop_bound(stop_bound); check_stop_bound_root(sb, split)
    sbkw = {} if sb == 'q' else dict(stop_bound=sb, picard_rate=0.9)   # the default call is literally unchanged; 'exact' regen: picard_rate 0.9 (Sanaa 2026-10-20)
    eq = splits.make_equation(family, kw); out = []; backend = generator_backend(split, kw.get('M', 128))
    if ladder and ladder[0] == 'tol': return out            # adaptive (T7) settings have no constant-step records
    for Nt in ladder:
        label = run_label(eq, Nt=Nt); d = os.path.join(paths.data_dir(split, family), label); mp = os.path.join(d, 'meta.json'); prev = None
        if os.path.exists(mp):
            try: prev = json.load(open(mp))
            except (OSError, ValueError): prev = {'finished': False, 'fail': 'unreadable meta.json'}
            if prev.get('finished') or not retry_failed: out.append(d); continue
            # failed run, retry asked for: run it again (an infrastructure failure such as MemoryError may pass now;
            # a scheme failure is deterministic and will fail again with the same message)
            if verbose: print(f"  retrying failed run {label} (attempt {prev.get('attempt', 1) + 1}; last fail: {prev.get('fail', '?')})", flush=True)
            rp = os.path.join(d, 'records.npz')
            if os.path.exists(rp): os.remove(rp)
            if os.path.exists(os.path.join(d, 'ndot.npz')): os.remove(os.path.join(d, 'ndot.npz'))
        rec = []; s = REGISTRY[scheme](eq, backend=backend, record=rec, rules_v=_DATA_RULES, **({'record_ndot': True} if ndot else {}), **sbkw); dt = eq.T / Nt; t0 = time.time(); err = ''
        try: u = s.advance(eq.u0(), dt, eq.T, start='ramp')
        except Exception as e: u = None; err = f'{type(e).__name__}: {e}'[:200]
        ok = u is not None and bool(np.all(np.isfinite(u)))
        if not ok and not err: err = 'advance returned None (non-finite state or norm guard)' if u is None else 'non-finite final state'
        recs = [{k: r[k] for k in RECORD_KEYS if k in r} for r in rec] if ok else []
        if ok and not recs: err = 'empty run: ' + empty_reason(s.c.as_dict())      # R3(a): finished, 0 records -> the reason
        meta = dict(label=label, split=split, family=family, equation=eq.name, params=eq.params, kwargs=kw, M=eq.M if hasattr(eq, 'M') else eq.n, n=eq.n, Nt=Nt, dt=dt, T=eq.T,
                    scheme=scheme, backend=(type(s.lin).__name__ if hasattr(s, 'lin') else backend.__name__), theta_gen=(s.opts.get('E1', 0.1) if hasattr(s, 'opts') else None),   # generator's correction stop theta (rhem3.py default 0.1)
                    stop_bound=sb, picard_rate=(s.opts.get('picard_rate', 0.5) if hasattr(s, 'opts') else None), finished=bool(ok), fail=err, nrecords=len(recs), counters=s.c.as_dict(), wall=time.time() - t0, record_fields=dict(kind=family, N=Nt, label=label),
                    attempt=(prev.get('attempt', 1) + 1) if prev else 1, previous_fails=(prev.get('previous_fails', []) + [prev.get('fail', '')]) if prev else [])
        if ndot:      # ndot.npz before meta.json: a folder with meta.json is complete (resumable generation)
            meta['ndot'] = dict(npasses=0, keys=list(NDOT_KEYS) + ['istep'])
            if ok: os.makedirs(d, exist_ok=True); meta['ndot']['npasses'] = write_ndot(d, rec)
        write_records(d, recs, meta); out.append(d)
        if verbose: print(f"  {label}: {len(recs)} records{(' (' + err + ')' if err else '') if ok else ' (FAILED: ' + err + ')'} ({time.time() - t0:.0f}s)", flush=True)
    return out

def generate(split, scheme='rHEM3', limit=None, workers=1, verbose=True, retry_failed=False, allow_parked=False, ndot=False, stop_bound=None):
    check_record_split(split, allow_parked); S = splits.settings(split)
    if ndot: check_ndot_root()
    sb = resolve_stop_bound(stop_bound); check_stop_bound_root(sb, split)
    if limit: S = S[:limit]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool: pool.starmap(generate_setting, [(f, kw, l, split, scheme, verbose, retry_failed, ndot, sb) for f, kw, l in S])
    else:
        for f, kw, l in S: generate_setting(f, kw, l, split, scheme, verbose, retry_failed, ndot, sb)

def load(split, families=None, max_settings=None, role='train'):
    """all records of a split as a list of dicts (fields of RECORD_KEYS + kind, N, label) — the training input.
    role: 'train' (default) / 'val' / 'early_stopping' / 'model_selection' refuse test data; only 'eval' may read it."""
    assert_role(split, role); recs = []; base = paths.data_dir(split)
    if not os.path.isdir(base): return recs
    for fam in sorted(os.listdir(base)):
        if families and fam not in families: continue
        for lab in sorted(os.listdir(os.path.join(base, fam)))[:max_settings]:
            d = os.path.join(base, fam, lab)
            if not os.path.exists(os.path.join(d, 'records.npz')): continue
            r, meta = read_records(d); recs += r
    return recs

def load_many(splits_csv, families=None, role='train'):
    """'a,b,c' -> records of the three splits (role: see load; the gate checks every split before any read)"""
    assert_role(splits_csv, role); out = []
    for sp in splits_csv.split(','): out += load(sp.strip(), families, role=role)
    return out

def clean(recs, umax=50.0, tmax=10.0):
    """drop records of blown-up runs: |u| > umax, or a step that is not a continuation of its history"""
    out = []
    for r in recs:
        s = max(float(np.abs(r['un'] - r['um']).max()), 1e-12)
        if not np.all(np.isfinite(r['u1'])) or np.abs(r['u1']).max() > umax or np.abs(r['u1'] - r['un']).max() > tmax * s: continue
        out.append(r)
    return out

def generate_index(split, i, scheme='rHEM3', retry_failed=False, allow_parked=False, ndot=False, stop_bound=None):
    """one setting (all its ladder steps) by index — the unit of a cluster array job"""
    check_record_split(split, allow_parked); f, kw, l = splits.settings(split)[i]; return generate_setting(f, kw, l, split, scheme, retry_failed=retry_failed, ndot=ndot, stop_bound=stop_bound)

# ---- packed array tasks (20 Oct, stop_bound regeneration): many settings per Slurm task, so a whole split fits under the
#      per-user queue cap. Deterministic: the assignment depends only on (split, ntasks).
PACK_WALL_PER_STEP = {64: 0.088, 128: 0.155, 256: 0.513, 512: 3.10, 1024: 25.2}    # mean s per run at the train ladders (673d8444 train metas)
def _pack_weight(kw, ladder):
    M = int(kw.get('M', 128)); w = PACK_WALL_PER_STEP.get(M, 25.2 * (M / 1024.0) ** 3)
    return w * sum(ladder) / 50.0          # per run ~ proportional to Nt (mean ladder sum per run ~ 50 steps)
def pack_plan(split, ntasks):
    """{task: [setting indices]}: the constant-step settings of the split (adaptive 'tol' settings have no records) assigned
    longest-first to the least-loaded task (estimated wall _pack_weight); ties by setting index, then task index"""
    ntasks = int(ntasks)
    if ntasks < 1: raise ValueError('pack_plan: ntasks >= 1')
    items = [(i, _pack_weight(kw, l)) for i, (f, kw, l) in enumerate(splits.settings(split)) if not (l and l[0] == 'tol')]
    items.sort(key=lambda x: (-x[1], x[0])); load = [0.0] * ntasks; plan = {k: [] for k in range(ntasks)}
    for i, w in items:
        k = min(range(ntasks), key=lambda j: (load[j], j)); plan[k].append(i); load[k] += w
    assert sorted(i for v in plan.values() for i in v) == sorted(i for i, _ in items), 'pack_plan: not a partition'
    return {k: sorted(v) for k, v in plan.items()}
def generate_pack(split, task, ntasks, scheme='rHEM3', retry_failed=False, allow_parked=False, ndot=False, stop_bound=None):
    """pack task `task` of `ntasks`: generate_setting for each of its settings (resumable like generate_index). A setting
    that raises outside the scheme (the scheme's own failures are written to meta.json) is reported and the task goes on;
    returns the number of such settings (the CLI exits 5 when > 0)"""
    check_record_split(split, allow_parked); S = splits.settings(split); bad = 0; ix = pack_plan(split, ntasks)[int(task)]
    print(f'pack task {task}/{ntasks}: {len(ix)} settings {ix}', flush=True)
    for i in ix:
        f, kw, l = S[i]
        try: generate_setting(f, kw, l, split, scheme, retry_failed=retry_failed, ndot=ndot, stop_bound=stop_bound)
        except Exception as e: bad += 1; print(f'  setting {i} FAILED outside the scheme: {type(e).__name__}: {e}', flush=True)
    return bad

def _progressions(ix, max_step=64):
    """cover a sorted index list by arithmetic progressions (start, step, count), greedily longest first"""
    left = sorted(set(ix)); rem = set(left); out = []
    while left:
        a = left[0]; best = (a, 1, 1)
        for st in range(1, max_step + 1):
            n = 1
            while a + n * st in rem: n += 1
            if n > best[2]: best = (a, st, n)
        a, st, n = best; out.append(best)
        for k in range(n): rem.discard(a + k * st)
        left = [x for x in left if x in rem]
    return out

def array_plan(split, chunk=400, big_M=1024, mem_small='4G', mem_big='8G', huge_M=BANDED_FROM_M, time_small='02:00:00', time_huge='12:00:00'):
    """Slurm plan of a split: one row per array chunk of <= chunk tasks (ORCD MaxSubmitJobs = 500 per user, and every
    array task counts). Task k of a chunk runs setting index offset + stride * k, so the indices are those of
    splits.settings(split) whatever the chunking. M >= big_M gets mem_big (spec C.3: 8G at M = 1024).
    Adaptive ('tol') settings have no records and are left out. M >= huge_M (T3: 2048, 4096; Banded back-end) gets
    time_huge (laptop probe 19 Oct: F1 M = 4096 ~15 s per step, ~700 steps per T3 setting), all others time_small."""
    classes = {}
    for i, (f, kw, l) in enumerate(splits.settings(split)):
        if l and l[0] == 'tol': continue
        M = kw.get('M', 128)
        classes.setdefault((mem_big if M >= big_M else mem_small, time_huge if M >= huge_M else time_small), []).append(i)
    rows = []
    for mem, tlim in sorted(classes):
        for a, st, n in _progressions(classes[(mem, tlim)]):
            for c0 in range(0, n, chunk):
                k = min(chunk, n - c0); rows.append(dict(mem=mem, time=tlim, offset=a + c0 * st, stride=st, ntasks=k, first=a + c0 * st, last=a + (c0 + k - 1) * st))
    for c, r in enumerate(rows): r['chunk'] = c
    covered = sorted(r['offset'] + r['stride'] * k for r in rows for k in range(r['ntasks']))
    assert covered == sorted(i for m in classes.values() for i in m), 'array_plan: chunks do not cover the split exactly once'
    return rows

def qc(split):
    """quality control of a split on disk: runs finished / failed / missing per family and M, records per family, and the
    fail message of every failed run. Adaptive ('tol') settings have no records by design: listed, not counted.
    EMPTY = finished with 0 records (every constant step rejected and redone by substeps: rejected steps leave no record);
    counted inside 'done' and listed separately, with the per-family shortfall against Nt - 3 records per finished run.
    Rulings R3 / R3b (19 Oct), empty runs: (a) every empty run has a reason (meta 'fail', or derived from the counters
    for metas written before the fix: empty_reason); (b) the empty fraction is tabled per (family, M, Nt); STOP on any
    empty run in F1 / F2; Nt < 16 (F3, F4, F6): a finer rung (larger Nt, same setting) must hold records (R3 c: no
    setting lost; a chain of empty coarse rungs is allowed when each is allowed and a finer rung has records);
    Nt >= 16: allowed only in F3 / F4, with EVERY step rejected in first-step mode (nsubfb == nfirstest == nsteps) and a
    finer rung of the same setting with records (R3b); anything else is STOP. A rung not on disk yet is 'pending': listed,
    not a STOP (a complete split has none). The full empty-run list is printed and written to
    <data root>/<split>.qc_empty.tsv (never truncated; ALWAYS written, header only when there is no empty run, so no stale
    list survives). The tables are also saved as CSV in qc_dir(split) (write_qc_tables). Spec C.4's "> 2 % dropped records in a family = stop" counts
    records dropped INSIDE COMPLETED runs (clean(), rejected steps), never empty runs; empty runs are judged here only.
    Returns ... stop = [reasons] (the CLI exits 3 when non-empty)."""
    import collections
    S = splits.settings(split); done = collections.Counter(); failed = collections.Counter(); missing = collections.Counter(); nrec = collections.Counter(); fails = []
    expected = 0; no_records = 0; empty = collections.Counter(); empties = []; nexp = collections.Counter(); nsub = collections.Counter()
    runs3 = collections.Counter(); empty3 = collections.Counter(); state = {}; empty_runs = []      # R3: per (family, M, Nt)
    for si, (f, kw, l) in enumerate(S):
        if l and l[0] == 'tol': no_records += 1; continue
        eq = splits.make_equation(f, kw)
        for Nt in l:
            expected += 1
            d = os.path.join(paths.data_dir(split, f), run_label(eq, Nt=Nt)); key = (f, kw.get('M', 128))
            if not os.path.exists(os.path.join(d, 'meta.json')): missing[key] += 1; state[(si, Nt)] = 'pending'; continue
            try: m = json.load(open(os.path.join(d, 'meta.json')))
            except (OSError, ValueError): m = {'label': os.path.basename(d), 'finished': False, 'fail': 'unreadable meta.json'}
            if m.get('finished'):
                done[key] += 1; nrec[f] += m.get('nrecords', 0); nexp[f] += max(Nt - 3, 0); nsub[f] += m.get('counters', {}).get('nsubfb', 0)
                k3 = (f, kw.get('M', 128), Nt); runs3[k3] += 1; state[(si, Nt)] = 'records' if m.get('nrecords', 0) > 0 else 'empty'
                if m.get('nrecords', 0) == 0: empty[key] += 1; empty3[k3] += 1; empties.append(m.get('label', os.path.basename(d))); empty_runs.append((si, f, kw.get('M', 128), Nt, l, m.get('label', os.path.basename(d)), m))
            else:
                state[(si, Nt)] = 'failed'; failed[key] += 1; fails.append((m.get('label', os.path.basename(d)), m.get('fail', '(no fail message: meta written before the S2 fix)')))
    print(f'{split}: {sum(done.values())} finished, {sum(failed.values())} failed, {sum(missing.values())} missing of {expected} runs (data root {paths.data_root(split)})')
    if no_records: print(f'  {no_records} adaptive (tol) settings: no constant-step records by design, not counted')
    for key in sorted(set(done) | set(failed) | set(missing)): print(f'  {key[0]} M={key[1]:5d}: done {done[key]:4d} (empty {empty[key]:3d}) failed {failed[key]:3d} missing {missing[key]:4d}')
    print('records per family:', dict(nrec))
    for fam in sorted(nexp): print(f'  {fam}: {nrec[fam]} records of {nexp[fam]} possible (Nt - 3 per finished run); {nsub[fam]} steps rejected and redone by substeps')
    if fails:
        print(f'failed runs ({len(fails)}; resubmit with --retry-failed to run them again):')
        for lab, msg in fails: print(f'  {lab}: {msg}')
    # ---- ruling R3: empty runs per (family, M, Nt), STOP rules, next-rung coverage ----
    stop = []; next_rung = []; rows = []
    for si, f, M, Nt, lad, lab, m in empty_runs:
        c = m.get('counters', {}); why = m.get('fail') or ('empty run: ' + empty_reason(c) + ' [derived by qc]')
        afs = all_first_step_rejected(c); up = sorted(n for n in lad if n > Nt)
        if not up: st = 'none (top rung)'; nxt = None
        else: nxt = up[0]; st = state.get((si, nxt), 'pending')
        finer = [state.get((si, n), 'pending') for n in up]
        fin = 'records' if 'records' in finer else ('pending' if 'pending' in finer else 'none')
        verdict = 'ok'
        if f in ('F1', 'F2'): verdict = f'STOP: empty run in conduction family {f}'
        elif Nt >= 16:
            if f not in ('F3', 'F4'): verdict = f'STOP: empty run at Nt >= 16 in {f} (allowed only in F3 / F4, R3b)'
            elif not afs: verdict = 'STOP: empty run at Nt >= 16 not all-first-step-rejected (R3b)'
            elif fin == 'none': verdict = 'STOP: empty run at Nt >= 16 with no finer rung holding records (R3b)'
            elif fin == 'pending': verdict = 'pending: no finer rung with records yet (R3b)'
        elif fin == 'none': verdict = f'STOP: no finer rung holds records (next rung Nt={nxt} is {st}; setting would be lost, R3 c)'
        elif fin == 'pending': verdict = 'pending: no finer rung with records yet (R3 c)'
        next_rung.append(dict(label=lab, family=f, M=M, Nt=Nt, next_Nt=nxt, next_state=st, finer_with_records=(fin == 'records'), all_first_step=afs, reason=why, verdict=verdict))
        rows.append((f, M, Nt, lab, verdict, why))
        if verdict.startswith('STOP'): stop.append(f'{lab}: {verdict[6:]}')
    if rows:
        print(f'empty runs ({len(rows)}: finished, 0 records) -- family M Nt label verdict reason:')
        for r in rows: print('  ' + '\t'.join(str(x) for x in r))
    try:      # ALWAYS written (header only when there is no empty run): an older list never survives a clean qc
        tsv = os.path.join(paths.data_root(split), f'{split}.qc_empty.tsv'); os.makedirs(os.path.dirname(tsv), exist_ok=True)
        with open(tsv, 'w') as fh:
            fh.write('family\tM\tNt\tlabel\tverdict\treason\n')
            for r in rows: fh.write('\t'.join(str(x) for x in r) + '\n')
        print(f'  empty-run list ({len(rows)} runs) written to {tsv}')
    except OSError as e: print(f'  (could not write the empty-run list: {e})')
    if empty3:
        print('empty runs per (family, M, Nt) [R3 b]: empty / finished runs')
        for k3 in sorted(empty3): print(f'  {k3[0]} M={k3[1]:5d} Nt={k3[2]:4d}: {empty3[k3]:4d} / {runs3[k3]:4d} ({100.0 * empty3[k3] / runs3[k3]:.0f} %)')
        nst = sum(r['verdict'].startswith('STOP') for r in next_rung); npend = sum(r['verdict'].startswith('pending') for r in next_rung)
        print(f'empty-run verdicts [R3 / R3b]: {len(next_rung) - nst - npend} ok, {npend} pending (rung not on disk yet), {nst} STOP')
    if stop:
        print(f'STOP (rulings R3 / R3b, {len(stop)}):', *stop, sep='\n  ')
    elif empty3: print('R3 / R3b: every empty run is allowed (or pending): OK')
    empty_table = {f'{k[0]}|M{k[1]}|Nt{k[2]}': dict(empty=empty3[k], finished=runs3[k]) for k in sorted(runs3)}
    write_qc_tables(split, done, empty, failed, missing, nrec, nexp, nsub, runs3, empty3, rows)
    return dict(done=dict(done), failed=dict(failed), missing=dict(missing), records=dict(nrec), fails=[lab for lab, _ in fails], fail_messages=dict(fails), expected=expected, empty=dict(empty), empties=empties,
                empty_table=empty_table, next_rung=next_rung, stop=stop)

QC_DIR_ENV = 'HOI_QC_DIR'
def qc_dir(split):
    """where qc saves its tables: $HOI_QC_DIR, else <parent of the data root>/qc (next to HOI_DATA)"""
    return os.environ.get(QC_DIR_ENV) or os.path.join(os.path.dirname(os.path.normpath(paths.data_root(split))), 'qc')

def write_qc_tables(split, done, empty, failed, missing, nrec, nexp, nsub, runs3, empty3, rows):
    """the qc tables as CSV in qc_dir(split), every file rewritten on every qc (no stale table survives):
    <split>_qc_family_M.csv (done / empty / failed / missing per (family, M)), <split>_qc_records.csv (records per family vs
    Nt - 3 per finished run, steps redone by substeps), <split>_qc_empty_family_M_Nt.csv (empty / finished runs per
    (family, M, Nt)), <split>_qc_empty_runs.tsv (the empty-run list, header only when there is none)"""
    import csv
    try:
        d = qc_dir(split); os.makedirs(d, exist_ok=True)
        def w(name, header, body, delim=','):
            with open(os.path.join(d, name), 'w', newline='') as fh:
                cw = csv.writer(fh, delimiter=delim, lineterminator='\n'); cw.writerow(header); cw.writerows(body)
        keys = sorted(set(done) | set(failed) | set(missing))
        w(f'{split}_qc_family_M.csv', ['family', 'M', 'done', 'empty', 'failed', 'missing'],
          [(k[0], k[1], done[k], empty[k], failed[k], missing[k]) for k in keys])
        w(f'{split}_qc_records.csv', ['family', 'records', 'possible', 'substep_redone'],
          [(f, nrec[f], nexp[f], nsub[f]) for f in sorted(set(nexp) | set(nrec))])
        w(f'{split}_qc_empty_family_M_Nt.csv', ['family', 'M', 'Nt', 'empty', 'finished'],
          [(k[0], k[1], k[2], empty3[k], runs3[k]) for k in sorted(runs3)])
        w(f'{split}_qc_empty_runs.tsv', ['family', 'M', 'Nt', 'label', 'verdict', 'reason'], rows, delim='\t')
        print(f'  qc tables written to {d}')
    except OSError as e: print(f'  (could not write the qc tables: {e})')

QC_OK, QC_STOP, QC_INCOMPLETE = 0, 3, 4

def qc_exit_code(q):
    """the CLI exit code of a qc() result (stage-3b review, 19 Oct: qc exited 0 with failed / missing / pending runs):
    3 = STOP (rulings R3 / R3b; takes precedence), 4 = incomplete (any failed run, or any run not on disk yet = missing /
    pending), 0 = every expected run finished and no STOP"""
    if q['stop']: return QC_STOP
    if sum(q['failed'].values()) or sum(q['missing'].values()) or q['fails']: return QC_INCOMPLETE
    return QC_OK

def count_on_disk(split):
    """records on disk from meta.json only (never loads records.npz: the train split is ~14 GB of arrays)"""
    n = 0; base = paths.data_dir(split)
    if not os.path.isdir(base): return 0
    for fam in sorted(os.listdir(base)):
        fd = os.path.join(base, fam)
        if not os.path.isdir(fd): continue
        for lab in os.listdir(fd):
            mp = os.path.join(fd, lab, 'meta.json')
            if not os.path.exists(mp): continue
            try: m = json.load(open(mp))
            except (OSError, ValueError): continue
            if m.get('finished'): n += int(m.get('nrecords', 0))
    return n

if __name__ == '__main__':
    cmd, split = sys.argv[1], sys.argv[2]; args = sys.argv[3:]
    def opt(name, default, cast=str):
        return cast(args[args.index(name) + 1]) if name in args else default
    if cmd == 'generate': generate(split, scheme=opt('--scheme', 'rHEM3'), limit=opt('--limit', None, int), workers=opt('--workers', 1, int), retry_failed='--retry-failed' in args, allow_parked='--allow-parked' in args, ndot='--ndot' in args, stop_bound=opt('--stop-bound', None))
    elif cmd == 'generate_index': generate_index(split, int(args[0]), scheme=opt('--scheme', 'rHEM3'), retry_failed='--retry-failed' in args, allow_parked='--allow-parked' in args, ndot='--ndot' in args, stop_bound=opt('--stop-bound', None))
    elif cmd == 'generate_pack': sys.exit(5 if generate_pack(split, int(args[0]), int(args[1]), scheme=opt('--scheme', 'rHEM3'), retry_failed='--retry-failed' in args, allow_parked='--allow-parked' in args, ndot='--ndot' in args, stop_bound=opt('--stop-bound', None)) else 0)
    elif cmd == 'pack_plan':
        for k, v in pack_plan(split, int(args[0])).items(): print(k, len(v), round(sum(_pack_weight(splits.settings(split)[i][1], splits.settings(split)[i][2]) for i in v)), v)
    elif cmd == 'count': print(split, 'settings', len(splits.settings(split)), 'runs', splits.size(split), 'records on disk', count_on_disk(split))
    elif cmd == 'array_plan':
        for r in array_plan(split, chunk=opt('--chunk', 400, int)): print(r['chunk'], r['mem'], r['time'], r['offset'], r['stride'], r['ntasks'], f"{r['first']}-{r['last']}")
    elif cmd == 'qc': sys.exit(qc_exit_code(qc(split)))

# ==================================================================================================================
# Streaming loader and balanced subsample for the JAX trainers (spec D.1, D.3). Appended by the trainer agent (S2).
# ==================================================================================================================
def _split_list(splits_csv): return [s.strip() for s in (splits_csv.split(',') if isinstance(splits_csv, str) else splits_csv) if s.strip()]

def _regime_eprev(z, idx, source):
    """ML-1c: for the raw records idx of one run (npz z, raw run order): (_k, _eprev, e_prev_in) per index. _k, _eprev =
    predmetric.annotate (the ONE predecessor rule; e_sharp <= 0 is missing); e_prev_in = the regime channel's input: 'exact' =
    _eprev, else the ML-2 estimate (estimator model `source`, rhem3.py arithmetic) of the linked predecessor record."""
    from ..validation import predmetric
    from ..features import load_estimator, ml_estimate
    from ...integrators.sanaa.coefficients import HEM3
    t, h, es = z['t'], z['h'], z['e_sharp']; n = t.shape[0]
    lite = predmetric.annotate([dict(t=t[i], h=h[i], e_sharp=es[i]) for i in range(n)])
    est = None if source == 'exact' else _EST_CACHE.setdefault(source, load_estimator(source))
    A = K = DX = None; out = {}
    for i in idx:
        if est is None: ein = lite[i]['_eprev']
        elif i > 0 and predmetric.linked(lite[i - 1], lite[i]):
            if A is None: A, K, DX = z['alpha'], z['kappa'], z['dx']
            e = ml_estimate(est, A[i - 1], float(h[i - 1]), K[i - 1], float(DX[i - 1]), HEM3['EWom'][0]); ein = e if e > 0 else math.nan
        else: ein = math.nan
        out[i] = (lite[i]['_k'], lite[i]['_eprev'], float(ein))
    return out
_EST_CACHE = {}

def _prev_link(z, idx):
    """F3 variants (yscaled / hinge, 20 Oct): for the raw records idx of ONE run (npz z of one run folder, raw run order =
    the step order the scheme wrote): (_k, _eprev, _ebprev) per index. _k, _eprev = predmetric.annotate (the ONE predecessor
    rule: the previous record of the SAME run is the previous constant step, t_prev + h_prev == t, h_prev == h; e_sharp <= 0
    or non-finite is missing); _ebprev = the e_bound of that same linked predecessor (<= 0 or non-finite: missing). nan =
    no previous record: the first record of the run, or the record after a redone step (its predecessor's record was
    deleted, so the time chain has a gap; the scheme then also runs in first-step mode with the rational predictor).
    One npz = one run, so runs can never mix."""
    from ..validation import predmetric
    t, h, es, eb = z['t'], z['h'], z['e_sharp'], z['e_bound']; n = t.shape[0]
    lite = predmetric.annotate([dict(t=t[i], h=h[i], e_sharp=es[i]) for i in range(n)])
    out = {}
    for i in idx:
        b = float(eb[i - 1]) if (i > 0 and predmetric.linked(lite[i - 1], lite[i])) else math.nan
        out[i] = (lite[i]['_k'], lite[i]['_eprev'], b if (math.isfinite(b) and b > 0) else math.nan)
    return out

def iter_records(split, families=None, per_setting=None, keys=None, clean_records=True, select=None, stats=None, role='train', attach=None, e_prev_source=None,
                 prev_link=False):
    """stream the records of one or more splits ('a,b' or a list), ONE run folder at a time (never the whole split in memory).
    Order: splits as given, families sorted, run folders sorted — the order of load_many, so the same data give the same
    arrays as the numpy trainers. A folder is read only if meta.json says finished and records.npz exists; each npz key is
    read ONCE per folder (read_records re-decompresses per record).
    per_setting: None = all records of a run; an int = at most that many, evenly spaced over the run (deterministic).
    keys: npz fields to read (None = all). clean_records: apply clean() per folder (needs un, um, u1).
    select: {folder path: set of raw record indices} — yield only those (pass 2 of a subsample; clean is not re-applied).
    Every record gets kind, N, label (meta record_fields), M (meta['M'], never un.size: F5 has M + 1 points), split,
    _folder, _idx (raw index in its run). stats (dict, optional) counts folders read / unfinished / empty / dropped.
    attach (ML-1e; default None = unchanged): 'u1_tight' adds the tight target of each record from the mirror root
    paths.DATA_TIGHT (tight_targets.load_field; a folder without it raises) and drops the records whose tight solve failed
    BEFORE per_setting / select / clean (counted as records_dropped_tight).
    e_prev_source (ML-1c, default None = unchanged): 'exact' or an estimator model name -> every record also gets _k, _eprev
    (predmetric.annotate on the raw run order, before any subsample/clean), e_prev_in (the regime channel's input) and
    _kwargs (the setting, to rebuild the equation for the convection speed).
    prev_link (F3 variants yscaled / hinge, default False = unchanged): every record also gets _k, _eprev (e_sharp of the
    linked predecessor in its run) and _ebprev (e_bound of the same predecessor), from _prev_link on the raw run order,
    before any subsample / clean; nan where the record has no previous record."""
    assert_role(split, role, folders=(select or ()))      # test-data gate (datacoder, R2): before any read
    st = stats if stats is not None else {}
    for k in ('folders', 'unfinished', 'no_records', 'records_raw', 'records_dropped_by_clean', 'records_yielded'): st.setdefault(k, 0)
    for sp in _split_list(split):
        base = paths.data_dir(sp)
        if not os.path.isdir(base): raise FileNotFoundError(f'iter_records: no data for split {sp!r} at {base}')
        for fam in sorted(os.listdir(base)):
            if families and fam not in families: continue
            fd = os.path.join(base, fam)
            if not os.path.isdir(fd): continue
            for lab in sorted(os.listdir(fd)):
                d = os.path.join(fd, lab)
                if select is not None and d not in select: continue
                mp, rp = os.path.join(d, 'meta.json'), os.path.join(d, 'records.npz')
                if not os.path.exists(mp): continue
                with open(mp) as fh: meta = json.load(fh)
                if meta.get('finished') is not True: st['unfinished'] += 1; continue
                if not os.path.exists(rp): st['no_records'] += 1; continue
                want_ep = e_prev_source is not None                  # ML-1c derived fields (only when asked for: default unchanged)
                with np.load(rp) as z:
                    names = [k for k in z.files if keys is None or k in keys or (clean_records and k in ('un', 'um', 'u1'))]
                    arr = {k: z[k] for k in names}
                st['folders'] += 1
                n = arr[names[0]].shape[0]; st['records_raw'] += n
                idx = range(n)
                if attach is not None:
                    if attach != 'u1_tight': raise ValueError(f'iter_records: unknown attach {attach!r} (only u1_tight)')
                    from .tight_targets import load_field
                    UT, OK = load_field(d)
                    if UT.shape[0] != n: raise RuntimeError(f'{d}: tight field has {UT.shape[0]} records, records.npz {n} (regenerate: tight_targets regen_folder --force)')
                    arr = dict(arr, u1_tight=UT); names = names + ['u1_tight']; idx = [i for i in range(n) if OK[i]]
                    st['records_dropped_tight'] = st.get('records_dropped_tight', 0) + n - len(idx)
                if per_setting is not None and n > per_setting: idx = sorted(set(np.linspace(0, n - 1, int(per_setting)).round().astype(int).tolist()) & set(idx))
                if select is not None: idx = sorted(i for i in select[d] if i < n and (attach is None or OK[i]))
                if want_ep:
                    with np.load(rp) as z: ep = _regime_eprev(z, list(idx), e_prev_source)
                if prev_link:
                    with np.load(rp) as z: pl = _prev_link(z, list(idx))
                extra = dict(meta.get('record_fields', {})); extra.update(M=int(meta['M']), split=sp, _folder=d)
                if want_ep: extra['_kwargs'] = meta.get('kwargs', {})       # the setting, to rebuild the equation (convection speed)
                recs = []
                for i in idx:
                    r = {k: arr[k][i] for k in names}; r.update(extra); r['_idx'] = int(i)
                    if want_ep: r['_k'], r['_eprev'], r['e_prev_in'] = ep[i]
                    if prev_link: r['_k'], r['_eprev'], r['_ebprev'] = pl[i]
                    recs.append(r)
                if clean_records and select is None:
                    kept = clean(recs); st['records_dropped_by_clean'] += len(recs) - len(kept); recs = kept
                st['records_yielded'] += len(recs)
                for r in recs: yield r

def bucket_of(r): return (str(r['kind']), int(r['M']), int(r['N']))

def _alloc_equal(avail, K, rng):
    """plain equal quotas: q = K // nb per bucket (the K - q nb remainder +1 to seeded buckets); a short bucket gives all it
    has and its unused quota is NOT passed on"""
    keys = sorted(avail); nb = len(keys)
    if nb == 0: return {}
    q, rem = divmod(int(K), nb); plus = set(rng.permutation(nb)[:rem].tolist())
    return {b: min(avail[b], q + (1 if i in plus else 0)) for i, b in enumerate(keys)}

def _alloc_redistribute(avail, K, rng):
    """Sanaa 18 Oct: equal quotas; a short bucket gives all it has, and the unused quota is shared equally (seeded
    remainder) over the buckets that still have records, repeated until K is reached or the data run out"""
    keys = sorted(avail); alloc = {b: 0 for b in keys}; remaining = int(K)
    active = [b for b in keys if avail[b] > 0]
    while remaining > 0 and active:
        share, rem = divmod(remaining, len(active)); plus = set(rng.permutation(len(active))[:rem].tolist())
        for i, b in enumerate(active):
            t = min(avail[b] - alloc[b], share + (1 if i in plus else 0)); alloc[b] += t; remaining -= t
        active = [b for b in active if alloc[b] < avail[b]]
    return alloc

SUBSAMPLE_POLICIES = {'redistribute': _alloc_redistribute, 'equal': _alloc_equal}

def balanced_subsample(records, K, seed=0, policy='redistribute', bucket=bucket_of):
    """seeded subsample of at most K records with an equal quota per (family, M, Nt) bucket.
    policy: 'redistribute' (default, ruling 18 Oct), 'equal' (no redistribution), or a callable (avail, K, rng) -> {bucket: n}.
    Independent of the input order: inside a bucket the candidates are sorted by (split, label, _idx) when present.
    Returns (selected records in their input order, balance) with balance = {'F1|M128|Nt16': {'available': a, 'taken': t}, ...}."""
    recs = list(records); rng = np.random.default_rng(seed)
    groups = {}
    for pos, r in enumerate(recs): groups.setdefault(bucket(r), []).append(pos)
    sk = lambda pos: (str(recs[pos].get('split', '')), str(recs[pos].get('label', '')), int(recs[pos].get('_idx', pos)))
    for b in groups: groups[b].sort(key=sk)
    alloc_fn = SUBSAMPLE_POLICIES[policy] if isinstance(policy, str) else policy
    alloc = alloc_fn({b: len(v) for b, v in groups.items()}, K, rng)
    chosen = []; balance = {}
    for b in sorted(groups):
        v = groups[b]; t = int(alloc.get(b, 0))
        if t > len(v): raise ValueError(f'subsample policy asked {t} records of bucket {b} which has {len(v)}')
        pick = rng.choice(len(v), size=t, replace=False) if t < len(v) else np.arange(len(v))
        chosen += [v[i] for i in pick]; balance[f'{b[0]}|M{b[1]}|Nt{b[2]}'] = dict(available=len(v), taken=t)
    return [recs[p] for p in sorted(chosen)], balance

def load_for_training(split, families=None, max_records=None, seed=0, policy='redistribute', keys=None, role='train', exclude_M=None, target='u1', e_prev_source=None,
                      prev_link=False):
    """records for a trainer as a stream (one folder at a time). max_records None: every clean record. Otherwise two
    passes: (1) index of the clean records (reads un, um, u1 only) -> balanced_subsample; (2) stream only the chosen ones.
    Returns (record iterator, info dict, balance table or None). role: a training-side role only (gate, R2).
    exclude_M: grid sizes M whose records are dropped BEFORE the subsample (spec D.4 ablation 3, 'no M = 1024').
    target (ML-1e): 'u1' (default, the production target; the calls are unchanged) or 'u1_tight': pass 1 is the production
    index, so the K selection equals v2's; pass 2 (iter_records attach='u1_tight') drops the selected records without a
    converged tight target AFTER the selection (info n_dropped_tight). max_records None: attach in the single pass."""
    if role not in TRAINING_ROLES: raise ValueError(f'load_for_training is a training path: role must be one of {TRAINING_ROLES}, got {role!r}')
    assert_role(split, role)
    ep_kw = {} if e_prev_source is None else dict(e_prev_source=e_prev_source)      # ML-1c; default call unchanged
    if prev_link: ep_kw['prev_link'] = True        # F3 variants: _eprev / _ebprev attached; the K selection (pass 1) is v2's
    ex = sorted({int(m) for m in (exclude_M or ())}); keep = lambda r: int(r['M']) not in ex
    if target not in ('u1', 'u1_tight'): raise ValueError(f"load_for_training: target must be 'u1' or 'u1_tight', got {target!r}")
    ak = {} if target == 'u1' else dict(attach=target)          # default: exactly the production calls
    if max_records is None:
        st = {}; it = iter_records(split, families, keys=keys, stats=st, role=role, **ak, **ep_kw)
        return (filter(keep, it) if ex else it), dict(max_records=None, policy=None, seed=None, stats=st, exclude_M=ex), None
    st1 = {}
    index = [{k: r[k] for k in ('kind', 'M', 'N', 'label', 'split', '_folder', '_idx')} for r in iter_records(split, families, keys=('un', 'um', 'u1'), stats=st1, role=role)]
    n_all = len(index); index = [r for r in index if keep(r)]
    sel, bal = balanced_subsample(index, int(max_records), seed=seed, policy=policy)
    select = {}
    for r in sel: select.setdefault(r['_folder'], set()).add(r['_idx'])
    info = dict(max_records=int(max_records), policy=policy if isinstance(policy, str) else getattr(policy, '__name__', 'custom'), seed=int(seed),
                n_available=len(index), n_selected=len(sel), n_buckets=len(bal), stats_pass1=st1, exclude_M=ex, n_excluded_M=n_all - len(index))
    if target == 'u1': return iter_records(split, families, keys=keys, select=select, role=role, **ep_kw), info, bal
    # ML-1e (review A2): pass 1 above is the production index, so the K selection equals v2's; the selected records without a
    # converged tight target are dropped AFTER the selection (pass 2, select + attach), counted in info['n_dropped_tight']
    info['target'] = target; st2 = {}; info['stats_pass2'] = st2
    def _stream():
        for r in iter_records(split, families, keys=keys, select=select, role=role, stats=st2, **ak, **ep_kw): yield r
        info['n_dropped_tight'] = int(info['n_selected']) - int(st2.get('records_yielded', 0))
    return _stream(), info, bal

def by_folder(stream):
    """group a record stream into per-run lists (records of one folder are consecutive)"""
    import itertools
    for _, g in itertools.groupby(stream, key=lambda r: r['_folder']): yield list(g)
