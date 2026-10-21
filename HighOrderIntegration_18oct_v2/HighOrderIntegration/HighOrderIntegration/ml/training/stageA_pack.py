"""ml/training/stageA_pack.py — the pack stage of the Stage A torch lane (20 Oct, Sanaa's orders): the run files of a split are
turned ONCE into shard files that the streamed trainer (stageA_torch.py) reads by memory map. Nothing here changes the science:
the inputs and targets of every sample are built by the numpy trainers' own code (train_np.build, train_passnet.build), in
float64, and only then cast to the storage dtype.

Per sample a shard stores
  X  (cin_var, n)  the input channels that vary over the cells (ML-NP: the first 6 of np_channels; ML-N: the first 5 of pass_channels)
  Y  (cout, n)     the target, already scaled (ML-NP: (N(u1) - NPc)/sN, (hNd(u1) - hNdPc)/sN; ML-N: (u* - u^(k) - dup)/s)
  C  (ncst,)       the raw constants (log10 h, log10 sigma dt[, log10 C]) in float64: the trainer standardises them with the
                   mean/std of ITS training selection (FEATURES_v3 rule; the numpy trainers' consts) and fills the constant channels
  K  ()            the pass index k (ML-N; -1 for ML-NP)
  R  ()            the run index into the task's run table (family, label, M, Nt) for --families / --max-per-setting selection
grouped by the number of cells n (a batch has one n, as in the numpy trainers' _stack).

Precision check (FEATURES of the order, point 4): per (family, M, Nt) the max element-wise relative error of the stored target
against the float64 target (|Y_store - Y64| / |Y64| over the non-zero entries; non-finite counted separately); any cell above
1e-6 is FLAGGED. The same number for the inputs is reported (not a gate).

  python -m HighOrderIntegration.ml.training.stageA_pack pack <lane> <split> <task> <ntasks> [--dtype float32|float64] [--kmax 8] [--force]
  python -m HighOrderIntegration.ml.training.stageA_pack finalize <lane> <split>[,<split>...] [--ntasks N]
lane: np | passnet | all. Run folders under paths.data_dir(split) are assigned to tasks round-robin in sorted order (folder i ->
task i mod ntasks). Output root: $HOI_STAGEA_PACK (default <HOI_ROOT>/data/stageA/packed)/<lane>/<split>/. A task writes its parts
and then done_t<task>.json; a task with a done marker is skipped (resumable), a task without one first removes its stale parts.
finalize merges the done markers into index.json (parts, counts, run table, train-split constant stats for reference) and
precision.csv; exit 3 if a task is missing, 4 if the precision check flagged a cell."""
import os, sys, json, glob, re, time, numpy as np
from ... import paths
from . import splits

LANES = ('np', 'passnet')
FLAG_REL = 1e-6
PART_BYTES = 256 * 2 ** 20            # a part file is flushed at ~256 MB of X per (task, n)
NVAR = {'np': 6, 'passnet': 5}        # the leading channels that vary over the cells; the rest are the constant channels
NCST = {'np': 2, 'passnet': 3}

def pack_root():
    return os.environ.get('HOI_STAGEA_PACK') or os.path.join(paths.ROOT, 'data', 'stageA', 'packed')
def lane_dir(lane, split): return os.path.join(pack_root(), lane, split)

def run_dirs(split):
    """sorted (family, label, folder) of every run folder of the split"""
    base = paths.data_dir(split); out = []
    if not os.path.isdir(base): return out
    for fam in sorted(os.listdir(base)):
        fd = os.path.join(base, fam)
        if not os.path.isdir(fd): continue
        for lab in sorted(os.listdir(fd)):
            d = os.path.join(fd, lab)
            if os.path.isdir(d): out.append((fam, lab, d))
    return out

def _relerr(a_store, a64):
    """max element-wise relative error over the non-zero finite entries, and the count of non-finite stored entries"""
    b = np.asarray(a_store, dtype=np.float64); nf = int(np.count_nonzero(~np.isfinite(b)))
    m = np.isfinite(a64) & (a64 != 0) & np.isfinite(b)
    return (float(np.max(np.abs(b[m] - a64[m]) / np.abs(a64[m]))) if m.any() else 0.0), nf

def read_records(d):
    """io/records.read_records with each array decompressed ONCE (the io version indexes the NpzFile per row: every z[k] re-reads
    the whole array and each row view keeps its copy alive, O(R^2) memory per run); same records, same record_fields"""
    with np.load(os.path.join(d, 'records.npz')) as z: A = {k: z[k] for k in z.files}
    n = A[next(iter(A))].shape[0]; meta = json.load(open(os.path.join(d, 'meta.json')))
    recs = [{k: A[k][i] for k in A} for i in range(n)]
    for r in recs: r.update({k: v for k, v in meta.get('record_fields', {}).items()})
    return recs, meta

def _samples_np(fam, lab, d):
    """(X64, Y64, C64, K, meta, nskip) of one run folder for ML-NP, built by train_np.build"""
    from .train_np import build
    if not os.path.exists(os.path.join(d, 'records.npz')): return None
    recs, meta = read_records(d); eq = splits.make_equation(meta['family'], meta['kwargs'])
    X, Y, C = build([(eq, recs)], None); nskip = len(recs) - len(X)          # build skips records without Jf1
    return X, Y, C, [-1] * len(X), meta, nskip

def _samples_passnet(fam, lab, d, kmax):
    """the same for ML-N, built by train_passnet.build (kmax filter as in the trainer)"""
    from .train_passnet import build
    from .passdata import load_dir
    mp = os.path.join(d, 'passes_meta.json')
    if not os.path.exists(mp): return None
    meta = _read_json(mp)
    if meta is None: return None                                      # unreadable meta: counted as a folder without files (completeness gate)
    skm = meta.get('store_kmax')
    if skm is not None and (kmax is None or kmax > skm): raise ValueError(f'{d}: passes stored for k <= {skm} only (store_kmax), pack kmax {kmax} needs more')
    recs = load_dir(d, fam, lab)
    if not recs: return [], [], np.zeros((0, 3)), [], meta, 0
    eq = splits.make_equation(meta['family'], meta['kwargs'])
    X, Y, C = build(recs, {lab: eq}, None, kmax)
    kept = [r for r in recs if kmax is None or int(r['k']) <= kmax]; K = [int(r['k']) for r in kept]
    assert len(K) == len(X), 'passnet pack: kmax filter out of step with build'
    meta = dict(meta, _ustar_res=[float(r.get('ustar_res', np.nan)) for r in kept])
    return X, Y, C, K, meta, 0

class _Writer:
    """per-n buffers of one (lane, split, task), flushed to part files"""
    def __init__(self, out, task, dtype):
        self.out, self.task, self.dtype = out, task, dtype; self.buf = {}; self.parts = []; self.np_ = {}
    def add(self, x, y, c, k, r):
        n = x.shape[1]; b = self.buf.setdefault(n, dict(X=[], Y=[], C=[], K=[], R=[], bytes=0))
        b['X'].append(x.astype(self.dtype)); b['Y'].append(y.astype(self.dtype)); b['C'].append(np.asarray(c, dtype=np.float64)); b['K'].append(k); b['R'].append(r)
        b['bytes'] += x.size * np.dtype(self.dtype).itemsize
        if b['bytes'] >= PART_BYTES: self.flush(n)
    def flush(self, n):
        b = self.buf.get(n)
        if not b or not b['X']: return
        p = self.np_.get(n, 0); self.np_[n] = p + 1; stem = f't{self.task:03d}_n{n}_p{p:03d}'
        arrs = dict(X=np.stack(b['X']), Y=np.stack(b['Y']), C=np.stack(b['C']), K=np.asarray(b['K'], dtype=np.int32), R=np.asarray(b['R'], dtype=np.int32))
        for key, a in arrs.items():
            tmp = os.path.join(self.out, f'{stem}_{key}.tmp.npy'); np.save(tmp, a); os.replace(tmp, os.path.join(self.out, f'{stem}_{key}.npy'))
        self.parts.append(dict(stem=stem, n=n, count=int(arrs['X'].shape[0])))
        self.buf[n] = dict(X=[], Y=[], C=[], K=[], R=[], bytes=0)
    def close(self):
        for n in list(self.buf): self.flush(n)

DATA_FILES = {'np': ('records.npz', 'meta.json'), 'passnet': ('passes.npz', 'passes_meta.json')}
def fingerprint(lane, runs):
    """sha1 over (label, size, mtime_ns) of the lane's data files of the task's run folders: a regenerated or newly filled run
    changes it, so a done task is redone (review #2 HIGH-1)"""
    import hashlib
    h = hashlib.sha1()
    for fam, lab, d in runs:
        for f in DATA_FILES[lane]:
            p = os.path.join(d, f)
            st = os.stat(p) if os.path.exists(p) else None
            h.update(f'{fam}/{lab}/{f}:{st.st_size if st else -1}:{st.st_mtime_ns if st else -1};'.encode())
    return h.hexdigest()

def _read_json(p):
    try: return json.load(open(p))
    except (OSError, ValueError): return None

def completeness(lane, split):
    """the expected runs of the split (splits.settings ladders, constant-step settings) against the lane's meta files:
    (n_expected, missing labels, failed-not-yet-retried labels, failed-after-retry labels). A run 'failed after retry' (attempt >= 2,
    finished false) is a deterministic scheme failure and is accepted (listed); missing or never-retried runs block finalize."""
    from ...io.naming import run_label
    mname = DATA_FILES[lane][1]; exp = 0; missing, unretried, final = [], [], []
    for fam, kw, ladder in splits.settings(split):
        if ladder and ladder[0] == 'tol': continue
        eq = splits.make_equation(fam, kw)
        for Nt in ladder:
            exp += 1; lab = run_label(eq, Nt=Nt); m = _read_json(os.path.join(paths.data_dir(split, fam), lab, mname))
            if m is None: missing.append(f'{fam}/{lab}')
            elif not m.get('finished'): (final if int(m.get('attempt', 1)) >= 2 else unretried).append(f'{fam}/{lab}')
    return exp, missing, unretried, final

def pack(lane, split, task, ntasks, dtype='float32', kmax=8, force=False):
    task, ntasks = int(task), int(ntasks); dt = np.dtype(dtype)
    if dt not in (np.dtype('float32'), np.dtype('float64')): raise ValueError(f'--dtype {dtype}: float32 or float64')
    out = lane_dir(lane, split); os.makedirs(out, exist_ok=True); marker = os.path.join(out, f'done_t{task:03d}.json')
    runs = [x for i, x in enumerate(run_dirs(split)) if i % ntasks == task]
    fp = fingerprint(lane, runs); km = kmax if lane == 'passnet' else None
    old = _read_json(marker) if os.path.exists(marker) else None
    if old is not None and not force:
        same = (old.get('fingerprint') == fp and old.get('dtype') == dt.name and old.get('kmax') == km and old.get('ntasks') == ntasks)
        if same: print(f'{lane}/{split} task {task}: done marker up to date (same runs, dtype, kmax), skipped'); return 0
        print(f'{lane}/{split} task {task}: done marker STALE (runs/dtype/kmax/ntasks changed): repacking', flush=True)
    if os.path.exists(marker): os.remove(marker)
    for f in glob.glob(os.path.join(out, f't{task:03d}_n*_p*_*.npy')): os.remove(f)        # parts of an interrupted or stale task
    W = _Writer(out, task, dt); table = []; prec = {}; nskip = 0; nmissing = 0; t0 = time.time()
    for fam, lab, d in runs:
        res = _samples_np(fam, lab, d) if lane == 'np' else _samples_passnet(fam, lab, d, kmax)
        if res is None: nmissing += 1; continue
        X, Y, C, K, meta, sk = res; nskip += sk
        if len(X) == 0: continue
        ri = len(table); table.append(dict(family=fam, label=lab, M=int(meta.get('M', 0)), Nt=int(meta.get('Nt', 0)), n=int(X[0].shape[1]), count=len(X)))
        key = f"{fam}|{meta.get('M')}|{meta.get('Nt')}"; pr = prec.setdefault(key, dict(family=fam, M=meta.get('M'), Nt=meta.get('Nt'), samples=0, y_rel=0.0, x_rel=0.0, y_nonfinite=0, x_nonfinite=0, dropped_nonfinite=0, dropped_overflow=0, ustar_unconverged=0))
        ures = meta.get('_ustar_res') or [np.nan] * len(X)
        for x, y, c, k, ur in zip(X, Y, C, K, ures):
            xv = x[:NVAR[lane]]
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(c))):
                pr['dropped_nonfinite'] += 1; continue          # non-finite already in float64: one such sample turns the MSE NaN (dropped, COUNTED)
            if not (np.all(np.isfinite(xv.astype(dt))) and np.all(np.isfinite(y.astype(dt)))):
                pr['dropped_overflow'] = pr.get('dropped_overflow', 0) + 1; continue     # finite in float64, overflows the storage dtype (dropped, COUNTED)
            if lane == 'passnet' and np.isfinite(ur) and ur > 1e-10: pr['ustar_unconverged'] += 1     # u* not converged to ~pass_tight (59-pass cap): counted, kept
            ey, fy = _relerr(y.astype(dt), y); ex, fx = _relerr(xv.astype(dt), xv)
            pr['samples'] += 1; pr['y_rel'] = max(pr['y_rel'], ey); pr['x_rel'] = max(pr['x_rel'], ex); pr['y_nonfinite'] += fy; pr['x_nonfinite'] += fx
            W.add(xv, y, c, k, ri)
    W.close()
    info = dict(commit=os.environ.get('HOI_GIT_HASH', ''), fingerprint=fp, lane=lane, split=split, task=task, ntasks=ntasks, dtype=dt.name, kmax=km, nvar=NVAR[lane], ncst=NCST[lane],
                runs=table, parts=W.parts, precision=list(prec.values()), skipped_no_Jf1=nskip, runs_without_files=nmissing, wall=time.time() - t0)
    tmp = marker + '.tmp'; json.dump(info, open(tmp, 'w'), indent=1, default=float); os.replace(tmp, marker)
    ns = sum(p['count'] for p in W.parts)
    print(f'{lane}/{split} task {task}/{ntasks}: {len(runs)} run folders, {len(table)} with samples, {ns} samples in {len(W.parts)} parts, '
          f'{nskip} records without Jf1 skipped, {nmissing} folders without {"records.npz" if lane == "np" else "passes_meta.json"} ({time.time() - t0:.0f}s)', flush=True)
    dn = sum(p['dropped_nonfinite'] for p in prec.values()); do = sum(p.get('dropped_overflow', 0) for p in prec.values())
    print(f'  dropped samples: {dn} non-finite in float64, {do} overflowing {dt.name}; kept {ns}', flush=True)
    flagged = [p for p in prec.values() if p['y_rel'] > FLAG_REL or p['y_nonfinite']]
    for p in flagged: print(f"  PRECISION FLAG {p['family']} M={p['M']} Nt={p['Nt']}: target rel err {p['y_rel']:.2e} (non-finite {p['y_nonfinite']})", flush=True)
    for p in prec.values():
        if _drop_frac(p) > DROP_FLAG: print(f"  DROP FLAG {p['family']} M={p['M']} Nt={p['Nt']}: {p['dropped_nonfinite'] + p.get('dropped_overflow', 0)} of {p['samples'] + p['dropped_nonfinite'] + p.get('dropped_overflow', 0)} samples dropped ({100 * _drop_frac(p):.2f} %)", flush=True)
    return 0

DROP_FLAG = 1e-3        # a (family, M, Nt) cell dropping more than 0.1 % of its samples is FLAGGED (coordinator 20 Oct)
def _drop_frac(q):
    d = q.get('dropped_nonfinite', 0) + q.get('dropped_overflow', 0); return d / max(1, q.get('samples', 0) + d)

def finalize(lane, split, ntasks=None, check_complete=True):
    """merge the done markers of (lane, split) into index.json and precision.csv; returns an exit code: 0 ok, 3 pack tasks missing /
    inconsistent or stale, 4 precision flagged, 5 generation incomplete (no index.json is written for 3 and 5; a stale one is removed
    first, so a trainer can never read an outdated index)"""
    out = lane_dir(lane, split); ip = os.path.join(out, 'index.json')
    if os.path.exists(ip): os.remove(ip)
    if check_complete:
        exp, miss, unr, fin = completeness(lane, split)
        print(f'{lane}/{split}: generation {exp} expected runs, {len(miss)} missing, {len(unr)} failed and not yet retried, {len(fin)} failed after retry (accepted, listed)')
        for x in fin[:50]: print('  failed after retry:', x)
        if miss or unr:
            for x in (miss + unr)[:30]: print('  INCOMPLETE:', x)
            print(f'{lane}/{split}: generation INCOMPLETE: no index written (resubmit the generation array; then pack + index)'); return 5
    markers = sorted(glob.glob(os.path.join(out, 'done_t*.json')))
    if not markers: print(f'{lane}/{split}: no done markers under {out}'); return 3
    infos = [json.load(open(m)) for m in markers]; nt = int(ntasks or infos[0]['ntasks'])
    bad = [i['task'] for i in infos if int(i['ntasks']) != nt or int(i['task']) >= nt]
    if bad: print(f'{lane}/{split}: markers of another task count (ntasks != {nt}) for tasks {bad}: remove them or repack'); return 3
    if check_complete:
        runs_by_task = {}
        for i, x in enumerate(run_dirs(split)): runs_by_task.setdefault(i % nt, []).append(x)
        stale = [i['task'] for i in infos if i.get('fingerprint') != fingerprint(lane, runs_by_task.get(int(i['task']), []))]
        if stale: print(f'{lane}/{split}: pack tasks {stale} are STALE (their runs changed since packing): resubmit the pack'); return 3
    have = {i['task'] for i in infos}; missing = sorted(set(range(nt)) - have)
    dts = {i['dtype'] for i in infos}; kms = {i['kmax'] for i in infos}
    if len(dts) > 1 or len(kms) > 1: print(f'{lane}/{split}: tasks disagree on dtype {dts} / kmax {kms}'); return 3
    if missing: print(f'{lane}/{split}: pack tasks missing {missing}: no index written'); return 3
    runs, parts, prec = [], [], {}
    for i in infos:
        off = len(runs); runs += i['runs']
        for p in i['parts']: parts.append(dict(p, run_offset=off))
        for p in i['precision']:
            k = (p['family'], p['M'], p['Nt']); q = prec.setdefault(k, dict(p, samples=0, y_rel=0.0, x_rel=0.0, y_nonfinite=0, x_nonfinite=0, dropped_nonfinite=0, dropped_overflow=0, ustar_unconverged=0))
            q['samples'] += p['samples']; q['y_rel'] = max(q['y_rel'], p['y_rel']); q['x_rel'] = max(q['x_rel'], p['x_rel'])
            q['y_nonfinite'] += p['y_nonfinite']; q['x_nonfinite'] += p['x_nonfinite']
            for f in ('dropped_nonfinite', 'dropped_overflow', 'ustar_unconverged'): q[f] = q.get(f, 0) + p.get(f, 0)
    C = [np.load(os.path.join(out, f"{p['stem']}_C.npy")) for p in parts]; C = np.concatenate(C) if C else np.zeros((0, NCST[lane]))
    flagged = [q for q in prec.values() if q['y_rel'] > FLAG_REL or q['y_nonfinite']]
    dflag = [q for q in prec.values() if _drop_frac(q) > DROP_FLAG]
    ndn = sum(q.get('dropped_nonfinite', 0) for q in prec.values()); ndo = sum(q.get('dropped_overflow', 0) for q in prec.values())
    idx = dict(dropped_nonfinite=ndn, dropped_overflow=ndo, drop_flagged=len(dflag), drop_flag_frac=DROP_FLAG, commit=os.environ.get('HOI_GIT_HASH', ''), pack_commits=sorted({i.get('commit', '') for i in infos}), lane=lane, split=split, ntasks=int(nt), missing_tasks=missing, dtype=dts.pop(), kmax=kms.pop(), nvar=NVAR[lane], ncst=NCST[lane],
               nsamples=int(sum(p['count'] for p in parts)), runs=runs, parts=parts,
               const_stats_all=dict(mu=C.mean(0).tolist() if len(C) else None, sd=(C.std(0) + 1e-12).tolist() if len(C) else None),
               skipped_no_Jf1=sum(i['skipped_no_Jf1'] for i in infos), runs_without_files=sum(i['runs_without_files'] for i in infos),
               precision_flag_rel=FLAG_REL, precision_flagged=len(flagged), date=time.strftime('%Y-%m-%d %H:%M'))
    json.dump(idx, open(os.path.join(out, 'index.json'), 'w'), indent=1, default=float)
    with open(os.path.join(out, 'precision.csv'), 'w') as fh:
        fh.write('family,M,Nt,samples,target_max_rel_err,input_max_rel_err,target_nonfinite,input_nonfinite,dropped_nonfinite,dropped_overflow,drop_frac,ustar_unconverged,flag\n')
        for k in sorted(prec, key=lambda k: (str(k[0]), int(k[1] or 0), int(k[2] or 0))):
            q = prec[k]; fl = ' '.join(x for x in ('FLAG' if (q['y_rel'] > FLAG_REL or q['y_nonfinite']) else '', 'DROP_FLAG' if _drop_frac(q) > DROP_FLAG else '') if x)
            fh.write(f"{q['family']},{q['M']},{q['Nt']},{q['samples']},{q['y_rel']:.3e},{q['x_rel']:.3e},{q['y_nonfinite']},{q['x_nonfinite']},{q.get('dropped_nonfinite', 0)},{q.get('dropped_overflow', 0)},{_drop_frac(q):.2e},{q.get('ustar_unconverged', 0)},{fl}\n")
    print(f"{lane}/{split}: {idx['nsamples']} samples, {len(parts)} parts, {len(runs)} runs, dtype {idx['dtype']}, kmax {idx['kmax']}; "
          f"missing tasks {missing or 'none'}; {idx['skipped_no_Jf1']} records without Jf1; {ndn} samples dropped as non-finite in float64 and {ndo} as overflowing {idx['dtype']} ({len(dflag)} cells above {100 * DROP_FLAG:g} % dropped); "
          f"{sum(q.get('ustar_unconverged', 0) for q in prec.values())} pass samples with u* residual > 1e-10; precision: {len(flagged)} of {len(prec)} (family, M, Nt) cells above {FLAG_REL:g}")
    for q in flagged: print(f"  PRECISION FLAG {q['family']} M={q['M']} Nt={q['Nt']}: target rel err {q['y_rel']:.2e} (non-finite {q['y_nonfinite']})")
    for q in dflag: print(f"  DROP FLAG {q['family']} M={q['M']} Nt={q['Nt']}: {100 * _drop_frac(q):.2f} % of the samples dropped ({q.get('dropped_nonfinite', 0)} non-finite, {q.get('dropped_overflow', 0)} overflow)")
    print('  wrote', os.path.join(out, 'index.json'), 'and precision.csv')
    return 4 if (flagged or dflag) else 0

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    cmd, lane = a[0], a[1]; lanes = LANES if lane == 'all' else (lane,)
    if any(l not in LANES for l in lanes): raise SystemExit(f'lane {lane!r}: np, passnet or all')
    if cmd == 'pack':
        split, task, ntasks = a[2], int(a[3]), int(a[4]); km = opt('--kmax', '8')
        rc = 0
        for l in lanes: rc = max(rc, pack(l, split, task, ntasks, dtype=opt('--dtype', 'float32'), kmax=(None if km in ('none', 'all') else int(km)), force='--force' in a))
        sys.exit(rc)
    elif cmd == 'finalize':
        nt = opt('--ntasks', None); rc = 0
        for sp in a[2].split(','):
            for l in lanes: rc = max(rc, finalize(l, sp.strip(), int(nt) if nt else None, check_complete='--no-complete-check' not in a))
        sys.exit(rc)
    else: raise SystemExit(f'unknown command {cmd!r}: pack | finalize')
