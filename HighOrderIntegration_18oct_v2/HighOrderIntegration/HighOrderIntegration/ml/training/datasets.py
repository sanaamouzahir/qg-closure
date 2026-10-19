"""ml/training/datasets.py — training records: run the exact production scheme ('rHEM3': exact predictor and exact
estimate) on every setting of a split and keep one record per accepted step (h, the three history levels and their f,
the accepted state, the predictor, the defect alpha, the sharp and bound estimates, the diffusivity field, dx).
Records go to data/<split>/<family>/<run_label>/records.npz + meta.json (io/records.py). No reference solution is
computed for training data (it is not needed and is the expensive part).

  python -m HighOrderIntegration.ml.training.datasets generate <split> [--scheme rHEM3] [--limit K] [--workers W]
  python -m HighOrderIntegration.ml.training.datasets generate_index <split> <i> [--retry-failed]
  python -m HighOrderIntegration.ml.training.datasets count <split>        (reads meta.json only, never the records)
  python -m HighOrderIntegration.ml.training.datasets qc <split>
  python -m HighOrderIntegration.ml.training.datasets array_plan <split> [--chunk 400]   (Slurm chunks: scripts/orcd_generate.sbatch)
Resumable: a run whose folder has meta.json is skipped, except a FAILED run (finished = false) when retry_failed /
--retry-failed is given: it is run again and its earlier fail messages are kept in meta['previous_fails'].
Legacy splits (legacy_*) are written under paths.DATA_LEGACY, not paths.DATA (paths.data_root)."""
import os, sys, json, time, numpy as np
from ... import paths
from ...integrators.registry import REGISTRY
from ...integrators.linear.solvers import KrylovRational
from ...io.naming import run_label
from ...io.records import write_records, read_records
from . import splits

RECORD_KEYS = ('h', 't', 'un', 'um', 'uq', 'fn', 'fm', 'fq', 'uP', 'u1', 'alpha', 'e_sharp', 'e_bound', 'kappa', 'upp', 'dx', 'ncorr')

def generate_setting(family, kw, ladder, split, scheme='rHEM3', verbose=True, retry_failed=False):
    eq = splits.make_equation(family, kw); out = []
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
        rec = []; s = REGISTRY[scheme](eq, backend=KrylovRational, record=rec); dt = eq.T / Nt; t0 = time.time(); err = ''
        try: u = s.advance(eq.u0(), dt, eq.T, start='ramp')
        except Exception as e: u = None; err = f'{type(e).__name__}: {e}'[:200]
        ok = u is not None and bool(np.all(np.isfinite(u)))
        if not ok and not err: err = 'advance returned None (non-finite state or norm guard)' if u is None else 'non-finite final state'
        recs = [{k: r[k] for k in RECORD_KEYS if k in r} for r in rec] if ok else []
        meta = dict(label=label, split=split, family=family, equation=eq.name, params=eq.params, kwargs=kw, M=eq.M if hasattr(eq, 'M') else eq.n, n=eq.n, Nt=Nt, dt=dt, T=eq.T,
                    scheme=scheme, theta_gen=(s.opts.get('E1', 0.1) if hasattr(s, 'opts') else None),   # generator's correction stop theta (rhem3.py default 0.1)
                    finished=bool(ok), fail=err, nrecords=len(recs), counters=s.c.as_dict(), wall=time.time() - t0, record_fields=dict(kind=family, N=Nt, label=label),
                    attempt=(prev.get('attempt', 1) + 1) if prev else 1, previous_fails=(prev.get('previous_fails', []) + [prev.get('fail', '')]) if prev else [])
        write_records(d, recs, meta); out.append(d)
        if verbose: print(f"  {label}: {len(recs)} records{'' if ok else ' (FAILED: ' + err + ')'} ({time.time() - t0:.0f}s)", flush=True)
    return out

def generate(split, scheme='rHEM3', limit=None, workers=1, verbose=True, retry_failed=False):
    S = splits.settings(split)
    if limit: S = S[:limit]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool: pool.starmap(generate_setting, [(f, kw, l, split, scheme, verbose, retry_failed) for f, kw, l in S])
    else:
        for f, kw, l in S: generate_setting(f, kw, l, split, scheme, verbose, retry_failed)

def load(split, families=None, max_settings=None):
    """all records of a split as a list of dicts (fields of RECORD_KEYS + kind, N, label) — the training input"""
    recs = []; base = paths.data_dir(split)
    if not os.path.isdir(base): return recs
    for fam in sorted(os.listdir(base)):
        if families and fam not in families: continue
        for lab in sorted(os.listdir(os.path.join(base, fam)))[:max_settings]:
            d = os.path.join(base, fam, lab)
            if not os.path.exists(os.path.join(d, 'records.npz')): continue
            r, meta = read_records(d); recs += r
    return recs

def load_many(splits_csv, families=None):
    """'a,b,c' -> records of the three splits"""
    out = []
    for sp in splits_csv.split(','): out += load(sp.strip(), families)
    return out

def clean(recs, umax=50.0, tmax=10.0):
    """drop records of blown-up runs: |u| > umax, or a step that is not a continuation of its history"""
    out = []
    for r in recs:
        s = max(float(np.abs(r['un'] - r['um']).max()), 1e-12)
        if not np.all(np.isfinite(r['u1'])) or np.abs(r['u1']).max() > umax or np.abs(r['u1'] - r['un']).max() > tmax * s: continue
        out.append(r)
    return out

def generate_index(split, i, scheme='rHEM3', retry_failed=False):
    """one setting (all its ladder steps) by index — the unit of a cluster array job"""
    f, kw, l = splits.settings(split)[i]; return generate_setting(f, kw, l, split, scheme, retry_failed=retry_failed)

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

def array_plan(split, chunk=400, big_M=1024, mem_small='4G', mem_big='8G'):
    """Slurm plan of a split: one row per array chunk of <= chunk tasks (ORCD MaxSubmitJobs = 500 per user, and every
    array task counts). Task k of a chunk runs setting index offset + stride * k, so the indices are those of
    splits.settings(split) whatever the chunking. M >= big_M gets mem_big (spec C.3: 8G at M = 1024).
    Adaptive ('tol') settings have no records and are left out."""
    classes = {}
    for i, (f, kw, l) in enumerate(splits.settings(split)):
        if l and l[0] == 'tol': continue
        classes.setdefault(mem_big if kw.get('M', 128) >= big_M else mem_small, []).append(i)
    rows = []
    for mem in sorted(classes):
        for a, st, n in _progressions(classes[mem]):
            for c0 in range(0, n, chunk):
                k = min(chunk, n - c0); rows.append(dict(mem=mem, offset=a + c0 * st, stride=st, ntasks=k, first=a + c0 * st, last=a + (c0 + k - 1) * st))
    for c, r in enumerate(rows): r['chunk'] = c
    covered = sorted(r['offset'] + r['stride'] * k for r in rows for k in range(r['ntasks']))
    assert covered == sorted(i for m in classes.values() for i in m), 'array_plan: chunks do not cover the split exactly once'
    return rows

def qc(split):
    """quality control of a split on disk: runs finished / failed / missing per family and M, records per family, and the
    fail message of every failed run. Adaptive ('tol') settings have no records by design: listed, not counted.
    EMPTY = finished with 0 records (every constant step rejected and redone by substeps: rejected steps leave no record);
    counted inside 'done' and listed separately, with the per-family shortfall against Nt - 3 records per finished run."""
    import collections
    S = splits.settings(split); done = collections.Counter(); failed = collections.Counter(); missing = collections.Counter(); nrec = collections.Counter(); fails = []
    expected = 0; no_records = 0; empty = collections.Counter(); empties = []; nexp = collections.Counter(); nsub = collections.Counter()
    for f, kw, l in S:
        if l and l[0] == 'tol': no_records += 1; continue
        eq = splits.make_equation(f, kw)
        for Nt in l:
            expected += 1
            d = os.path.join(paths.data_dir(split, f), run_label(eq, Nt=Nt)); key = (f, kw.get('M', 128))
            if not os.path.exists(os.path.join(d, 'meta.json')): missing[key] += 1; continue
            try: m = json.load(open(os.path.join(d, 'meta.json')))
            except (OSError, ValueError): m = {'label': os.path.basename(d), 'finished': False, 'fail': 'unreadable meta.json'}
            if m.get('finished'):
                done[key] += 1; nrec[f] += m.get('nrecords', 0); nexp[f] += max(Nt - 3, 0); nsub[f] += m.get('counters', {}).get('nsubfb', 0)
                if m.get('nrecords', 0) == 0: empty[key] += 1; empties.append(m.get('label', os.path.basename(d)))
            else: failed[key] += 1; fails.append((m.get('label', os.path.basename(d)), m.get('fail', '(no fail message: meta written before the S2 fix)')))
    print(f'{split}: {sum(done.values())} finished, {sum(failed.values())} failed, {sum(missing.values())} missing of {expected} runs (data root {paths.data_root(split)})')
    if no_records: print(f'  {no_records} adaptive (tol) settings: no constant-step records by design, not counted')
    for key in sorted(set(done) | set(failed) | set(missing)): print(f'  {key[0]} M={key[1]:5d}: done {done[key]:4d} (empty {empty[key]:3d}) failed {failed[key]:3d} missing {missing[key]:4d}')
    print('records per family:', dict(nrec))
    for fam in sorted(nexp): print(f'  {fam}: {nrec[fam]} records of {nexp[fam]} possible (Nt - 3 per finished run); {nsub[fam]} steps rejected and redone by substeps')
    if empties: print(f'empty runs ({len(empties)}: finished, 0 records):', *empties[:20], sep='\n  ')
    if fails:
        print(f'failed runs ({len(fails)}; resubmit with --retry-failed to run them again):')
        for lab, msg in fails: print(f'  {lab}: {msg}')
    return dict(done=dict(done), failed=dict(failed), missing=dict(missing), records=dict(nrec), fails=[lab for lab, _ in fails], fail_messages=dict(fails), expected=expected, empty=dict(empty), empties=empties)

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
    if cmd == 'generate': generate(split, scheme=opt('--scheme', 'rHEM3'), limit=opt('--limit', None, int), workers=opt('--workers', 1, int), retry_failed='--retry-failed' in args)
    elif cmd == 'generate_index': generate_index(split, int(args[0]), scheme=opt('--scheme', 'rHEM3'), retry_failed='--retry-failed' in args)
    elif cmd == 'count': print(split, 'settings', len(splits.settings(split)), 'runs', splits.size(split), 'records on disk', count_on_disk(split))
    elif cmd == 'array_plan':
        for r in array_plan(split, chunk=opt('--chunk', 400, int)): print(r['chunk'], r['mem'], r['offset'], r['stride'], r['ntasks'], f"{r['first']}-{r['last']}")
    elif cmd == 'qc': qc(split)

# ==================================================================================================================
# Streaming loader and balanced subsample for the JAX trainers (spec D.1, D.3). Appended by the trainer agent (S2).
# ==================================================================================================================
def _split_list(splits_csv): return [s.strip() for s in (splits_csv.split(',') if isinstance(splits_csv, str) else splits_csv) if s.strip()]

def iter_records(split, families=None, per_setting=None, keys=None, clean_records=True, select=None, stats=None):
    """stream the records of one or more splits ('a,b' or a list), ONE run folder at a time (never the whole split in memory).
    Order: splits as given, families sorted, run folders sorted — the order of load_many, so the same data give the same
    arrays as the numpy trainers. A folder is read only if meta.json says finished and records.npz exists; each npz key is
    read ONCE per folder (read_records re-decompresses per record).
    per_setting: None = all records of a run; an int = at most that many, evenly spaced over the run (deterministic).
    keys: npz fields to read (None = all). clean_records: apply clean() per folder (needs un, um, u1).
    select: {folder path: set of raw record indices} — yield only those (pass 2 of a subsample; clean is not re-applied).
    Every record gets kind, N, label (meta record_fields), M (meta['M'], never un.size: F5 has M + 1 points), split,
    _folder, _idx (raw index in its run). stats (dict, optional) counts folders read / unfinished / empty / dropped."""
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
                with np.load(rp) as z:
                    names = [k for k in z.files if keys is None or k in keys or (clean_records and k in ('un', 'um', 'u1'))]
                    arr = {k: z[k] for k in names}
                st['folders'] += 1
                n = arr[names[0]].shape[0]; st['records_raw'] += n
                idx = range(n)
                if per_setting is not None and n > per_setting: idx = sorted(set(np.linspace(0, n - 1, int(per_setting)).round().astype(int).tolist()))
                if select is not None: idx = sorted(i for i in select[d] if i < n)
                extra = dict(meta.get('record_fields', {})); extra.update(M=int(meta['M']), split=sp, _folder=d)
                recs = []
                for i in idx:
                    r = {k: arr[k][i] for k in names}; r.update(extra); r['_idx'] = int(i); recs.append(r)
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

def load_for_training(split, families=None, max_records=None, seed=0, policy='redistribute', keys=None):
    """records for a trainer as a stream (one folder at a time). max_records None: every clean record. Otherwise two
    passes: (1) index of the clean records (reads un, um, u1 only) -> balanced_subsample; (2) stream only the chosen ones.
    Returns (record iterator, info dict, balance table or None)."""
    if max_records is None:
        st = {}; return iter_records(split, families, keys=keys, stats=st), dict(max_records=None, policy=None, seed=None, stats=st), None
    st1 = {}
    index = [{k: r[k] for k in ('kind', 'M', 'N', 'label', 'split', '_folder', '_idx')} for r in iter_records(split, families, keys=('un', 'um', 'u1'), stats=st1)]
    sel, bal = balanced_subsample(index, int(max_records), seed=seed, policy=policy)
    select = {}
    for r in sel: select.setdefault(r['_folder'], set()).add(r['_idx'])
    info = dict(max_records=int(max_records), policy=policy if isinstance(policy, str) else getattr(policy, '__name__', 'custom'), seed=int(seed),
                n_available=len(index), n_selected=len(sel), n_buckets=len(bal), stats_pass1=st1)
    return iter_records(split, families, keys=keys, select=select), info, bal

def by_folder(stream):
    """group a record stream into per-run lists (records of one folder are consecutive)"""
    import itertools
    for _, g in itertools.groupby(stream, key=lambda r: r['_folder']): yield list(g)
