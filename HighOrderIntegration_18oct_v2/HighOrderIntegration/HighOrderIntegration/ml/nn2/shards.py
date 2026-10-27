"""ml/nn2/shards.py — the NN2 training set as compact memory-mapped shards (26 Oct, job 1904085: the in-memory loader needed
~260-330 GB even after the read_records fix, 31 TB before it).

ONE pass over the sampled records (sample.py output, <sampled-root>/<split>/<family>/<label>/records.npz) writes, per split and per
field length n (the nets are translation-equivariant; a batch holds one n):
    <shard-root>/<split>/n<n>/X.npy     (N, C_B, n) float32   the design-B channel stack of features.build (design A = the first
                                                              n_channels('A', global_ch) channels: channels_B = [channels_A, extra])
                         Y.npy     (N, 1, n)   float32   y* = c*/s
                         meta.npz  w (float64, 1/sum y*^2 of the float64 y*), fam (int16 index into plan families), q_loc,
                                   mode, has_history, okA, okB (train.build's skip rule per design: finite channels, sum y*^2 > 0)
Records are written to a RANDOM slot of their n-file (a fixed permutation, seeded), so any contiguous block of rows is a mix of
settings and families: the streaming loader reads random blocks and shuffles inside them.
Precision: every cancellation-prone quantity (u - u_n, d = G(u) - u, c* = u* - G(u)) was formed in float64 by sample.py and is
normalised here in float64 (features.build on the float64 record); only the normalised O(1) channels and targets are stored as
float32 (relative rounding 6e-8, far below the epsilon the net reaches). w is float64. --dtype float64 stores float64 (tests: bit
for bit equal to train.build).
Resumable: plan.json fixes the settings (label, meta.json sha256, records.npz size, nrecords), the slots and the options; its sha256
is the shard identity. A setting is marked in done.txt only after its rows are flushed; a rerun with the same plan sha skips done
settings, and a COMPLETE plan is reused untouched ('skip if shards exist with matching hashes'). A different plan sha (records
changed, other options) is refused unless --rebuild (nothing is overwritten silently). ONE writer process (the main one) writes
the memmaps; workers only read records and compute channels (no concurrent writes to shared pages).

  python -m HighOrderIntegration.ml.nn2.shards build <split> --sampled-root DIR --out DIR [--workers W] [--global-ch] [--seed 0]
                                                   [--dtype float32|float64] [--families F3,F4] [--rebuild]
  python -m HighOrderIntegration.ml.nn2.shards status <split> --out DIR
Pure numpy, CPU."""
import os, sys, json, time, hashlib, numpy as np
from ...io.records import read_records
from . import features as F

SHARD_VERSION = 1
META_KEYS = ('w', 'fam', 'q_loc', 'mode', 'has_history', 'okA', 'okB')

def _sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def settings(sampled_root, split, families=None):
    """[(family, label, dir, nrecords, n)] of every sampled setting holding records (sorted)"""
    base = os.path.join(sampled_root, split); out = []
    if not os.path.isdir(base): return out
    for fam in sorted(os.listdir(base)):
        if families and fam not in families: continue
        fd = os.path.join(base, fam)
        if not os.path.isdir(fd): continue
        for lab in sorted(os.listdir(fd)):
            d = os.path.join(fd, lab); mp, rp = os.path.join(d, 'meta.json'), os.path.join(d, 'records.npz')
            if not (os.path.exists(mp) and os.path.exists(rp)): continue
            m = json.load(open(mp)); nr = int(m.get('nrecords', 0) or 0)
            if nr <= 0: continue
            n = int(m.get('M') or m.get('n') or (m.get('kwargs') or {}).get('M') or 0)
            out.append((fam, lab, d, nr, n))
    return out

def make_plan(sampled_root, split, global_ch=False, seed=0, dtype='float32', families=None):
    S = settings(sampled_root, split, families); fams = sorted({s[0] for s in S})
    rows = []; vcs = set()
    for fam, lab, d, nr, n in S:
        vcs.add(str(json.load(open(os.path.join(d, 'meta.json'))).get('velocity_convention', '<missing>')))
        if n <= 0:          # field length from the records themselves (meta without M)
            with np.load(os.path.join(d, 'records.npz')) as z: n = int(z['u'].shape[1])
        rows.append(dict(family=fam, label=lab, nrecords=nr, n=n, meta_sha=_sha_file(os.path.join(d, 'meta.json')),
                         npz_size=os.path.getsize(os.path.join(d, 'records.npz'))))
    if len(vcs) > 1 or '<missing>' in vcs: raise SystemExit(f'{split}: velocity_convention {sorted(vcs)} (one convention per training set)')
    ident = dict(version=SHARD_VERSION, split=split, global_ch=bool(global_ch), seed=int(seed), dtype=dtype, families=fams,
                 velocity_convention=(vcs.pop() if vcs else None),
                 channels=F.channel_names('B', global_ch), settings=rows)
    sha = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
    rng = np.random.default_rng(seed); totals = {}
    for r in rows: totals[r['n']] = totals.get(r['n'], 0) + r['nrecords']
    perm = {n: rng.permutation(N) for n, N in sorted(totals.items())}; off = {n: 0 for n in totals}
    for r in rows:
        n = r['n']; r['slots'] = perm[n][off[n]: off[n] + r['nrecords']].tolist(); off[n] += r['nrecords']
    return dict(ident, sha=sha, totals={str(k): v for k, v in totals.items()}, settings=rows)

def _setting_arrays(args):
    """worker: (label, X (N, C_B, n), Y (N, 1, n), meta dict) for one setting, computed in float64, cast to the storage dtype"""
    d, global_ch, dtype, fam_index = args
    recs, _ = read_records(d); nA = F.n_channels('A', global_ch)
    X, Y, M = [], [], {k: [] for k in META_KEYS}
    for r in recs:
        ch, s, y = F.build(r, 'B', global_ch); ny2 = float(np.sum(y ** 2))
        finA = bool(np.isfinite(ch[:nA]).all()); finB = bool(np.isfinite(ch).all())
        X.append(ch); Y.append(y[None, :])
        M['w'].append(1.0 / ny2 if ny2 > 0 else 0.0); M['fam'].append(fam_index); M['q_loc'].append(float(r['q_loc']))
        M['mode'].append(int(r.get('mode', -1))); M['has_history'].append(int(r.get('has_history', 0)))
        M['okA'].append(finA and ny2 > 0); M['okB'].append(finB and ny2 > 0)
    dt = np.float32 if dtype == 'float32' else np.float64
    with np.errstate(over='ignore', invalid='ignore'):
        Xa = np.nan_to_num(np.asarray(X), nan=0.0, posinf=0.0, neginf=0.0).astype(dt)   # non-finite rows are excluded by okA / okB
        Ya = np.asarray(Y).astype(dt)
    return os.path.basename(d), Xa, Ya, {k: np.asarray(v) for k, v in M.items()}

def _paths(out, split, n): d = os.path.join(out, split, f'n{n}'); return d, os.path.join(d, 'X.npy'), os.path.join(d, 'Y.npy'), os.path.join(d, 'meta.npz')

def status(out, split):
    p = os.path.join(out, split, 'plan.json')
    if not os.path.exists(p): return dict(exists=False)
    P = json.load(open(p)); dn = os.path.join(out, split, 'done.txt')
    done = set(open(dn).read().split()) if os.path.exists(dn) else set()
    return dict(exists=True, sha=P['sha'], settings=len(P['settings']), done=len(done & {r['label'] for r in P['settings']}),
                complete=os.path.exists(os.path.join(out, split, 'COMPLETE')), totals=P['totals'])

def build(split, sampled_root, out, workers=1, global_ch=False, seed=0, dtype='float32', families=None, rebuild=False, verbose=True):
    t0 = time.time(); P = make_plan(sampled_root, split, global_ch, seed, dtype, families); sd = os.path.join(out, split); os.makedirs(sd, exist_ok=True)
    pp, dn, cp = os.path.join(sd, 'plan.json'), os.path.join(sd, 'done.txt'), os.path.join(sd, 'COMPLETE')
    if os.path.exists(pp):
        old = json.load(open(pp))
        if old['sha'] != P['sha']:
            if not rebuild: raise SystemExit(f'{pp}: shards were planned from other records / options (plan sha {old["sha"][:12]} != {P["sha"][:12]}); '
                                             f'pass --rebuild to rebuild them (nothing is overwritten silently)')
            for f in (dn, cp):
                if os.path.exists(f): os.remove(f)
        elif os.path.exists(cp):
            if verbose: print(f'nn2 shards {split}: COMPLETE with matching plan sha {P["sha"][:12]} ({len(P["settings"])} settings, {P["totals"]}) -> reused', flush=True)
            return P
    tmp = pp + '.tmp'; json.dump(P, open(tmp, 'w')); os.replace(tmp, pp)
    done = set(open(dn).read().split()) if os.path.exists(dn) else set()
    CB = F.n_channels('B', global_ch); dt = np.float32 if dtype == 'float32' else np.float64; mm = {}
    for n_s, N in P['totals'].items():
        n = int(n_s); d, xp, yp, mp = _paths(out, split, n); os.makedirs(d, exist_ok=True)
        if not os.path.exists(xp): np.lib.format.open_memmap(xp, 'w+', dt, (N, CB, n)).flush()
        if not os.path.exists(yp): np.lib.format.open_memmap(yp, 'w+', dt, (N, 1, n)).flush()
        meta = dict(np.load(mp)) if os.path.exists(mp) else dict(w=np.zeros(N), fam=np.full(N, -1, np.int16), q_loc=np.zeros(N), mode=np.full(N, -1, np.int16),
                                                                 has_history=np.zeros(N, np.int8), okA=np.zeros(N, bool), okB=np.zeros(N, bool))
        mm[n] = [np.load(xp, mmap_mode='r+'), np.load(yp, mmap_mode='r+'), meta, mp]
    todo = [r for r in P['settings'] if r['label'] not in done]; fi = {f: i for i, f in enumerate(P['families'])}
    by_label = {r['label']: r for r in todo}
    args = [(os.path.join(sampled_root, split, r['family'], r['label']), global_ch, dtype, fi[r['family']]) for r in todo]
    if verbose: print(f'nn2 shards {split}: plan sha {P["sha"][:12]}, {len(P["settings"])} settings ({len(done)} done earlier, {len(todo)} to write), '
                      f'records per n {P["totals"]}, dtype {dtype}, channels {CB} (design A = first {F.n_channels("A", global_ch)}) -> {sd}', flush=True)
    fh = open(dn, 'a'); k = 0; pending = []
    def write(res):
        nonlocal k
        lab, X, Y, M = res; r = by_label[lab]; n = r['n']; Xm, Ym, meta, mp = mm[n]; sl = np.asarray(r['slots'])
        if X.shape != (len(sl), CB, n): raise RuntimeError(f'{lab}: {X.shape} records, plan says {len(sl)} x {CB} x {n}')
        Xm[sl] = X; Ym[sl] = Y
        for key in META_KEYS: meta[key][sl] = M[key]
        k += 1; pending.append(lab)
        if k % 200 == 0: _flush(mm, fh, pending)     # rows + meta first, then the labels: done.txt never runs ahead of the data
    if workers > 1 and len(args) > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for i in range(0, len(args), 4 * workers):          # waves: at most 4 W setting results in flight (bounded RAM)
                for res in pool.imap_unordered(_setting_arrays, args[i:i + 4 * workers], chunksize=1): write(res)
    else:
        for a in args: write(_setting_arrays(a))
    _flush(mm, fh, pending); fh.close()
    done = set(open(dn).read().split())
    if {r['label'] for r in P['settings']} <= done: open(cp, 'w').write(P['sha'] + '\n')
    if verbose: print(f'nn2 shards {split}: {"COMPLETE" if os.path.exists(cp) else "INCOMPLETE"} in {time.time() - t0:.0f}s', flush=True)
    return P

def _flush(mm, fh, pending):
    for n, (Xm, Ym, meta, mp) in mm.items():
        Xm.flush(); Ym.flush(); tmp = mp + '.tmp.npz'; np.savez(tmp, **meta); os.replace(tmp, mp)
    for lab in pending: fh.write(lab + '\n')
    pending.clear(); fh.flush(); os.fsync(fh.fileno())

def open_split(out, split, require_complete=True):
    """{n: (X memmap, Y memmap, meta dict)} of a built split; refuses an incomplete one"""
    sd = os.path.join(out, split)
    if require_complete and not os.path.exists(os.path.join(sd, 'COMPLETE')): raise SystemExit(f'{sd}: shards not COMPLETE (run shards build)')
    P = json.load(open(os.path.join(sd, 'plan.json'))); res = {}
    for n_s in P['totals']:
        n = int(n_s); d, xp, yp, mp = _paths(out, split, n)
        res[n] = (np.load(xp, mmap_mode='r'), np.load(yp, mmap_mode='r'), dict(np.load(mp)))
    return res, P

if __name__ == '__main__':
    cmd, split = sys.argv[1], sys.argv[2]; a = sys.argv[3:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if cmd == 'build':
        fam = opt('--families'); build(split, opt('--sampled-root'), opt('--out'), int(opt('--workers', 1)), '--global-ch' in a, int(opt('--seed', 0)),
                                       opt('--dtype', 'float32'), fam.split(',') if fam else None, '--rebuild' in a)
    elif cmd == 'status': print(json.dumps(status(opt('--out'), split)))
    else: raise SystemExit(f'unknown command {cmd!r} (build | status)')
