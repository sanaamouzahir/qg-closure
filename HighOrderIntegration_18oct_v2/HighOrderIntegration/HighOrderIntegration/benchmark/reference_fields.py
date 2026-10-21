"""benchmark/reference_fields.py — reference fields u(x, t) at M = 256 (vis lane, Deliverable A, compute half).

The ONE exception to the M >= 512 rule (spec VIS_LANE_SPEC_v1 Deliverable A): M = 256 reference fields only, behind the
explicit flag --allow-M256; nothing trains on them, nothing is written to the shared reference cache.

Pool (ruling 21 Oct): the union over splits.settings(g) for g in GROUPS plus splits.simulation_settings('val') (tagged
'val_sim'; adds the val F4 at its simulation T = 5), every setting with M forced to 256, deduplicated by
(physics_label(eq), T) -- first-seen group = owner, every group containing it recorded. Expected 649.
Subset (RULING 2, Sanaa): what the job RUNS by default -- subset_settings(pool), ~35 settings (see its docstring).

Reference = refcache.compute(eq) EXACTLY (both Radau solves; the frames come from the rtol 1e-12 dense output).
Per setting one npz: <out>/npz/<owner_group>/<family>/<physics_label>_t<T>__N<M>.npz, keys
  x (M,) cell centres; t (F,) linspace(0, T, F) with t[0] = 0, t[-1] = T; u (F, M) float64 state
  [kappa (F, M) transport law kappa(u) = kappa0 u^n, every family with eq.kappa]
  [vel (F, M) prescribed / diagnostic velocity at cell centres: F6 features.velocity_field (0.5 (a_{i+1/2} + a_{i-1/2}), signed);
             F5 the diagnostic low-Mach velocity eq.velocity(w, t) centred the same way]
  [p0 (F,) F5 only: the thermodynamic pressure slot of the state (u holds the temperature T_0..T_{M-1})]
  label, family, owner_group, groups (json list), params (json eq.params), kwargs (json, M excluded), M, T, frames,
  fields (json {name: description} of the field keys present), ref_meta (json), checks (json), provenance (json).
All string/json entries are numpy unicode scalars (np.load(..., allow_pickle=False) works).

  python -m HighOrderIntegration.benchmark.reference_fields plan [--settings-file F] [--all] [--out DIR] [--frames 200]
  python -m HighOrderIntegration.benchmark.reference_fields run --allow-M256 [--dry-run] [--pool N] [--frames 200]
         [--out DIR] [--groups g1,g2] [--limit K] [--settings-file F | --all]
Threads: run the workers single-threaded -- the shell must export OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1
before python starts (BLAS reads them at numpy import; setting them inside a worker is too late)."""
import os, sys, json, math, time, hashlib, argparse

GROUPS = ('train', 'val', 'T0campaign', 'T1', 'T2', 'T3', 'T3sweep', 'T4', 'T5', 'T6', 'T7', 'T1hiM', 'T5hiM')
FAMILY_ORDER = ('F1', 'F2', 'F3', 'F4', 'F5', 'F6')
M_REF = 256
EXPECTED_POOL = 649
MAIN_PARAM = {'F1': 'S', 'F2': 'A', 'F3': 'kappa0', 'F4': 'r', 'F5': 'S', 'F6': 'A'}
VARIANT_KEY = {'F1': 'n_exp', 'F2': 'n_exp', 'F3': 'case', 'F4': 'n_exp', 'F5': 'n_exp', 'F6': 'n_exp'}
REQUIRED_KEYS = ('x', 't', 'u', 'label', 'family', 'owner_group', 'groups', 'params', 'kwargs', 'M', 'T', 'frames',
                 'fields', 'ref_meta', 'checks', 'provenance')
OPTIONAL_FIELDS = ('kappa', 'vel', 'p0')


# ------------------------------------------------------------------ helpers -------------------------------------------------
def _jsonable(o):
    import numpy as np
    if isinstance(o, dict): return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return _jsonable(o.tolist())
    if isinstance(o, np.generic): return _jsonable(o.item())
    if isinstance(o, complex): return {'re': _jsonable(o.real), 'im': _jsonable(o.imag)}
    if isinstance(o, float) and not math.isfinite(o): return repr(o)          # 'nan' / 'inf': strict JSON
    if o is None or isinstance(o, (bool, int, float, str)): return o
    return repr(o)

def _js(o): return json.dumps(_jsonable(o), sort_keys=False, allow_nan=False)

def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def _fmtT(T):
    from ..io.naming import fmt
    return fmt(float(T))

def key_str(label, T): return f'{label}_t{_fmtT(T)}'

def default_out():
    b = os.environ.get('HOI_BUNDLE')
    if b: return os.path.join(b, 'data', 'reference_fields_M256')
    from .. import paths
    return os.path.join(paths.ROOT, 'data', 'reference_fields_M256')

def npz_path(out, row, M=M_REF):
    return os.path.join(out, 'npz', row['owner_group'], row['family'], f"{key_str(row['physics_label'], row['T'])}__N{int(M)}.npz")


# ------------------------------------------------------------------ the pool (649) ----------------------------------------
def settings(M=M_REF):
    """the deduplicated pool: list of dicts {family, kwargs (physics, M excluded), physics_label, T, owner_group, groups, index}"""
    from ..ml.training import splits
    from ..io.naming import physics_label
    src = [(g, st) for g in GROUPS for st in splits.settings(g)] + [('val_sim', st) for st in splits.simulation_settings('val')]
    rows, idx = [], {}
    for g, (fam, kw, _) in src:
        eq = splits.make_equation(fam, dict(kw, M=M))
        k = (physics_label(eq), float(eq.T))
        if k in idx:
            r = rows[idx[k]]
            if g not in r['groups']: r['groups'].append(g)
            continue
        idx[k] = len(rows)
        rows.append(dict(family=fam, kwargs={a: b for a, b in kw.items() if a != 'M'}, physics_label=k[0], T=k[1],
                         owner_group=g, groups=[g], index=len(rows)))
    return rows

def plan(M=M_REF):
    """the pool rows (alias of settings(), the name the CLI uses)"""
    return settings(M)


# ------------------------------------------------------------------ the subset (RULING 2) ---------------------------------
def subset_settings(pool=None, M=M_REF):
    """RULING 2 (Sanaa): the representative subset Job A runs. Per family: source = TRAIN settings (F5: group T5), splits
    order, deduplicated physics (M dropped). Main param p: F1 S, F2 A, F3 kappa0, F4 r, F5 S, F6 A; variant v: F3 case, else
    n_exp; variants sorted by value. >= 3 variants: one pick per variant cycling (min, max, mid) of p; <= 2 variants: min,
    max, mid per variant. Within a variant sort by (p, order index): min = first, max = last, mid = [len // 2]; duplicate
    physics skipped. Then the FIRST val setting and the FIRST T1 setting of the family (if any). Returns dicts {family, variant,
    kwargs, physics_label, T, owner_group, groups, pick}; owner/groups from the pool."""
    from ..ml.training import splits
    from ..io.naming import physics_label
    pool = settings(M) if pool is None else pool
    byk = {(r['physics_label'], float(r['T'])): r for r in pool}
    out = []
    for fam in FAMILY_ORDER:
        src = splits.settings('T5' if fam == 'F5' else 'train'); seen = []
        for i, (f, kw, _) in enumerate(src):
            if f != fam: continue
            k = {a: b for a, b in kw.items() if a != 'M'}
            if k not in [s[1] for s in seen]: seen.append((i, k))
        if not seen: continue
        vk, pk = VARIANT_KEY[fam], MAIN_PARAM[fam]
        vals = sorted({s[1].get(vk) for s in seen}); picks = []
        for j, v in enumerate(vals):
            grp = sorted([s for s in seen if s[1].get(vk) == v], key=lambda s: (s[1].get(pk, 0), s[0]))
            cand = {'min': grp[0], 'max': grp[-1], 'mid': grp[len(grp) // 2]}
            ks = ['min', 'max', 'mid'] if len(vals) <= 2 else [['min', 'max', 'mid'][j % 3]]
            for kk in ks:
                if cand[kk][1] not in [p[1] for p in picks]: picks.append((kk, cand[kk][1]))
        for g in ('val', 'T1'):
            for f, kw, _ in splits.settings(g):
                if f == fam: picks.append((g, {a: b for a, b in kw.items() if a != 'M'})); break
        for pick, kw in picks:
            eq = splits.make_equation(fam, dict(kw, M=M)); k = (physics_label(eq), float(eq.T))
            r = byk.get(k)
            if r is None: raise RuntimeError(f'subset setting {k} not in the pool')
            out.append(dict(family=fam, variant=kw.get(vk), kwargs=dict(kw), physics_label=k[0], T=k[1],
                            owner_group=r['owner_group'], groups=list(r['groups']), pick=pick, index=r['index']))
    return out

def settings_from_file(path, pool=None, M=M_REF):
    """--settings-file: a json list of {family, kwargs} or of physics labels ('<label>' or '<label>_t<T>'); matched to the pool"""
    from ..ml.training import splits
    from ..io.naming import physics_label
    pool = settings(M) if pool is None else pool
    with open(path) as fh: spec = json.load(fh)
    byk = {(r['physics_label'], float(r['T'])): r for r in pool}; out = []
    for s in spec:
        if isinstance(s, dict):
            eq = splits.make_equation(s['family'], dict({a: b for a, b in s['kwargs'].items() if a != 'M'}, M=M))
            hits = [byk.get((physics_label(eq), float(eq.T)))]
        else:
            s = str(s); hits = [r for r in pool if key_str(r['physics_label'], r['T']) == s] or [r for r in pool if r['physics_label'] == s]
        hits = [h for h in hits if h is not None]
        if not hits: raise KeyError(f'--settings-file entry {s!r} matches no pool setting')
        for h in hits:
            if h not in out: out.append(dict(h, pick='file'))
    return out

def subset_physics_keys(settings_file=None):
    """{(physics_label, T)} of the settings Job A runs (the subset, or the --settings-file list) -- for the B modules"""
    rows = settings_from_file(settings_file) if settings_file else subset_settings()
    return {(r['physics_label'], float(r['T'])) for r in rows}


# ------------------------------------------------------------------ verify -------------------------------------------------
def verify(path, frames=None, M=None):
    """(ok, reason): the npz loads without pickle, has every key, finite fields, consistent shapes, t[0] = 0, t[-1] = T,
    frames match (and the requested frames / M when given), the hash check passed"""
    import numpy as np
    if not os.path.exists(path): return False, 'missing'
    try:
        with np.load(path, allow_pickle=False) as z:
            miss = [k for k in REQUIRED_KEYS if k not in z.files]
            if miss: return False, f'missing keys {miss}'
            x, t, u = z['x'], z['t'], z['u']; F, Mz, T = int(z['frames']), int(z['M']), float(z['T'])
            if frames is not None and F != int(frames): return False, f'frames {F} != {frames}'
            if M is not None and Mz != int(M): return False, f'M {Mz} != {M}'
            if u.shape != (F, Mz) or x.shape != (Mz,) or t.shape != (F,): return False, f'shapes u{u.shape} x{x.shape} t{t.shape}'
            if t[0] != 0.0 or t[-1] != T: return False, 't grid does not span [0, T] exactly'
            fields = json.loads(str(z['fields']))
            for k in ('x', 't', 'u') + tuple(f for f in OPTIONAL_FIELDS if f in fields):
                if k not in z.files: return False, f'field {k} listed but absent'
                a = z[k]
                if a.dtype != np.float64: return False, f'{k} dtype {a.dtype}'
                if not np.all(np.isfinite(a)): return False, f'{k} not finite'
                want = (F,) if k in ('t', 'p0') else (Mz,) if k == 'x' else (F, Mz)
                if a.shape != want: return False, f'{k} shape {a.shape} != {want}'
            ch = json.loads(str(z['checks']))
            if not ch.get('hash_ok') or not ch.get('end_ok'): return False, f'checks failed {ch}'
    except Exception as e:
        return False, f'unreadable: {type(e).__name__}: {e}'
    return True, 'ok'


# ------------------------------------------------------------------ one setting -------------------------------------------
def _provenance(eq):
    import inspect, socket, datetime, numpy as np, scipy
    from . import refcache
    from .instrument import git_hash
    return dict(commit=git_hash(), sha256={'reference_fields.py': _sha(os.path.abspath(__file__)),
                                           'refcache.py': _sha(os.path.abspath(refcache.__file__)),
                                           os.path.basename(inspect.getfile(type(eq))): _sha(os.path.abspath(inspect.getfile(type(eq))))},
                solver=dict(rtol=refcache.REF_RTOL, atol=refcache.ATOL, floor_rtol=refcache.FLOOR_RTOL, floor_atol=refcache.FLOOR_ATOL,
                            method='scipy Radau via benchmark.refcache.compute'),
                numpy=np.__version__, scipy=scipy.__version__, python=sys.version.split()[0], host=socket.gethostname(),
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))

def _centre(af, M):
    import numpy as np
    af = np.asarray(af, dtype=np.float64)
    return 0.5 * (af + np.roll(af, 1)) if af.size == M else None

def compute_setting(row, out, frames=200, M=M_REF):
    """solve one setting (refcache.compute, exactly), write its npz atomically; returns a summary dict"""
    import numpy as np
    from ..ml.training import splits
    from . import refcache
    eq = splits.make_equation(row['family'], dict(row['kwargs'], M=M))
    t0 = time.perf_counter()
    sol, meta = refcache.compute(eq)
    T = float(eq.T); t = np.linspace(0.0, T, int(frames)); t[0] = 0.0; t[-1] = T
    Y = np.asarray(sol.sol(t)).T                                   # (F, n)
    if np.iscomplexobj(Y):
        im = float(np.max(np.abs(Y.imag))) if Y.size else 0.0
        if im != 0.0: raise RuntimeError(f'reference state has imaginary part {im:.3e}')
        Y = Y.real
    Y = np.ascontiguousarray(Y, dtype=np.float64)
    if not np.all(np.isfinite(Y)): raise RuntimeError('reference frames not finite')
    u0 = np.asarray(eq.u0()); u0 = u0.real if np.iscomplexobj(u0) else u0
    yend = np.asarray(sol.y[:, -1]); yend = yend.real if np.iscomplexobj(yend) else yend
    if abs(float(sol.t[-1]) - T) > 1e-12 * max(1.0, abs(T)): raise RuntimeError(f'solver end time {sol.t[-1]!r} != T {T!r}')
    u0_diff = float(np.max(np.abs(Y[0] - u0))); end_diff = float(np.max(np.abs(Y[-1] - yend)))
    end_tol = 1e-10 * (1.0 + float(np.max(np.abs(Y))))
    hash_rec = refcache._hash(sol.sol(T)); hash_ok = bool(hash_rec == meta['hash'])
    checks = dict(u0_maxdiff=u0_diff, end_maxdiff=end_diff, end_tol=end_tol, end_ok=bool(end_diff <= end_tol),
                  hash_recomputed=hash_rec, hash_meta=meta['hash'], hash_ok=hash_ok)
    if not checks['end_ok']: raise RuntimeError(f'dense output at T differs from the stepped end state by {end_diff:.3e} > {end_tol:.3e}')
    if not hash_ok: raise RuntimeError('sha256 of sol.sol(T) != refcache meta hash')
    Mg = int(eq.M); x = np.asarray(eq.x, dtype=np.float64)
    if x.shape != (Mg,): raise RuntimeError(f'eq.x shape {x.shape} != ({Mg},)')
    two_field = Y.shape[1] == Mg + 1 and row['family'] == 'F5'
    if Y.shape[1] != Mg and not two_field: raise RuntimeError(f'state size {Y.shape[1]} vs M {Mg}')
    U = np.ascontiguousarray(Y[:, :Mg])
    data = dict(x=x, t=t, u=U)
    fields = dict(u='state u(x, t) at the cell centres' if not two_field else 'temperature T(x, t) (state slots 0..M-1)')
    if two_field:
        data['p0'] = np.ascontiguousarray(Y[:, Mg]); fields['p0'] = 'thermodynamic pressure p0(t) (state slot M)'
    if callable(getattr(eq, 'kappa', None)):
        data['kappa'] = np.stack([np.asarray(eq.kappa(U[i]), dtype=np.float64) for i in range(len(t))])
        fields['kappa'] = 'transport law kappa(u) = kappa0 u^n (eq.kappa)'
    if hasattr(eq, 'a_face'):
        from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.features import velocity_field
        V = [velocity_field(eq, float(ti), Mg) for ti in t]
        if all(v is not None for v in V):
            data['vel'] = np.stack([np.asarray(v, dtype=np.float64) for v in V])
            fields['vel'] = 'prescribed velocity at cell centres, 0.5 (a_{i+1/2} + a_{i-1/2}) (features.velocity_field), signed'
    elif callable(getattr(eq, 'velocity', None)):
        V = [_centre(eq.velocity(Y[i], float(ti)), Mg) for i, ti in enumerate(t)]
        if all(v is not None for v in V):
            data['vel'] = np.stack(V)
            fields['vel'] = 'diagnostic low-Mach velocity eq.velocity(w, t) centred as 0.5 (u_{i+1/2} + u_{i-1/2}), signed'
    for k, a in data.items():
        if not np.all(np.isfinite(a)): raise RuntimeError(f'{k} not finite')
    S = lambda s: np.array(s, dtype=np.str_)
    data.update(label=S(row['physics_label']), family=S(row['family']), owner_group=S(row['owner_group']),
                groups=S(_js(row['groups'])), params=S(_js(dict(eq.params))), kwargs=S(_js(row['kwargs'])),
                M=np.array(Mg, dtype=np.int64), T=np.array(T, dtype=np.float64), frames=np.array(len(t), dtype=np.int64),
                fields=S(_js(fields)), ref_meta=S(_js(meta)), checks=S(_js(checks)), provenance=S(_js(_provenance(eq))))
    p = npz_path(out, row, Mg); os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p[:-4] + f'.tmp{os.getpid()}.npz'
    np.savez_compressed(tmp, **data); os.replace(tmp, p)
    ok, why = verify(p, frames=frames, M=Mg)
    if not ok: raise RuntimeError(f'written npz fails verify: {why}')
    return dict(path=p, wall_s=time.perf_counter() - t0, ref_wall_s=meta.get('wall_s'), nsteps=meta.get('nsteps'),
                u0_maxdiff=u0_diff, end_maxdiff=end_diff, fields=sorted(fields))

def _worker(args):
    row, out, frames, M = args
    try:
        return dict(ok=True, row=row, **compute_setting(row, out, frames, M))
    except Exception as e:
        import traceback
        d = os.path.join(out, 'json', 'failed'); os.makedirs(d, exist_ok=True)
        rec = dict(row=_jsonable(row), error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc())
        with open(os.path.join(d, key_str(row['physics_label'], row['T']) + '.json'), 'w') as fh: json.dump(rec, fh, indent=1)
        return dict(ok=False, row=row, error=rec['error'])


# ------------------------------------------------------------------ plan printing -----------------------------------------
def _table(rows, key):
    from collections import Counter
    return Counter((r[key], r['family']) for r in rows)

def print_plan(pool, sel, frames, out, M=M_REF, check_expected=True):
    import numpy as np
    owners = []; [owners.append(r['owner_group']) for r in pool if r['owner_group'] not in owners]
    ct = _table(pool, 'owner_group')
    print(f'POOL (union of {len(GROUPS)} groups + val_sim, M forced {M}, dedup physics_label + T)')
    print('owner_group'.ljust(12) + ''.join(f.rjust(6) for f in FAMILY_ORDER) + 'total'.rjust(7))
    tot_tab = 0
    for g in owners:
        n = [ct.get((g, f), 0) for f in FAMILY_ORDER]; tot_tab += sum(n)
        print(g.ljust(12) + ''.join(str(v).rjust(6) for v in n) + str(sum(n)).rjust(7))
    fam_tot = {f: sum(1 for r in pool if r['family'] == f) for f in FAMILY_ORDER}
    print('family totals: ' + ', '.join(f'{f} {n}' for f, n in fam_tot.items()))
    assert tot_tab == sum(fam_tot.values()) == len(pool), (tot_tab, fam_tot, len(pool))
    print(f'ASSERT ok: owner x family sum = family sum = {len(pool)}')
    if check_expected and len(pool) != EXPECTED_POOL: print(f'WARNING: pool {len(pool)} != expected {EXPECTED_POOL}')
    print(f'\nSELECTED ({len(sel)} settings)')
    print('family | variant | pick | params | owner | groups')
    for r in sel:
        print(f"{r['family']} | {r.get('variant', '')} | {r.get('pick', '')} | {_js(r['kwargs'])} | {r['owner_group']} | {','.join(r['groups'])}")
    print('selected per family: ' + ', '.join(f"{f} {sum(1 for r in sel if r['family'] == f)}" for f in FAMILY_ORDER))
    # disk: frames x M x 8 B per field (uncompressed upper bound): u + kappa (all families have eq.kappa) + vel (F5, F6)
    nf = lambda fam: 2 + (1 if fam in ('F5', 'F6') else 0)
    per = [frames * M * 8 * nf(r['family']) for r in sel]
    print(f'disk (uncompressed upper bound, {frames} frames x M {M} x 8 B x n_fields): per setting {frames * M * 8 / 1e6:.2f} MB/field, '
          f'total {sum(per) / 1e6:.1f} MB for the selection, {sum(frames * M * 8 * nf(r["family"]) for r in pool) / 1e6:.1f} MB for the pool')
    done = sum(1 for r in sel if verify(npz_path(out, r, M), frames=frames, M=M)[0])
    print(f'already done (verified npz under {out}): {done} / {len(sel)}')
    print('estimated runtime: unknown (no M = 256 Radau wall times recorded in the notes; refcache.compute = two Radau solves per setting)')
    return dict(pool=len(pool), selected=len(sel), done=done)


# ------------------------------------------------------------------ run ----------------------------------------------------
def run(pool_n=1, frames=200, out=None, groups=None, limit=None, settings_file=None, all_pool=False, allow_M256=False,
        dry_run=False, M_override=None):
    """compute the selected settings (default: the RULING 2 subset; settings_file overrides; all_pool = the whole pool).
    M_override: TESTS ONLY (small M). Returns (n_ok, n_failed, n_skipped)."""
    if not allow_M256: raise SystemExit('refusing: M = 256 reference fields are the one exception to the M >= 512 rule; pass --allow-M256')
    M = int(M_override) if M_override is not None else M_REF
    out = out or default_out()
    pool = settings(M)
    sel = pool if all_pool else (settings_from_file(settings_file, pool, M) if settings_file else subset_settings(pool, M))
    if groups:
        gs = set(groups.split(',')) if isinstance(groups, str) else set(groups)
        sel = [r for r in sel if gs & set(r['groups'])]
    if limit is not None: sel = sel[:int(limit)]
    if dry_run:
        print_plan(pool, sel, frames, out, M, check_expected=M_override is None); return 0, 0, 0
    todo, skipped = [], 0
    for r in sel:
        if verify(npz_path(out, r, M), frames=frames, M=M)[0]: skipped += 1
        else: todo.append(r)
    print(f'{len(sel)} selected, {skipped} verified present (skipped), {len(todo)} to compute, pool {pool_n}, out {out}', flush=True)
    args = [(r, out, int(frames), M) for r in todo]; res = []
    if pool_n <= 1:
        for a in args:
            res.append(_worker(a)); _report(res[-1])
    else:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(int(pool_n), maxtasksperchild=4) as P:
            for r in P.imap_unordered(_worker, args): res.append(r); _report(r)
    ok = sum(1 for r in res if r['ok']); bad = [r for r in res if not r['ok']]
    print(f'SUMMARY: {ok} computed, {len(bad)} failed, {skipped} skipped (already verified); out {out}', flush=True)
    for r in bad: print(f"  FAILED {key_str(r['row']['physics_label'], r['row']['T'])}: {r['error']}")
    return ok, len(bad), skipped

def _report(r):
    k = key_str(r['row']['physics_label'], r['row']['T'])
    if r['ok']: print(f"ok {k}: {r['wall_s']:.1f} s, Radau steps {r['nsteps']}, u0 diff {r['u0_maxdiff']:.1e}, end diff {r['end_maxdiff']:.1e}, fields {r['fields']}", flush=True)
    else: print(f"FAILED {k}: {r['error']}", flush=True)

def main(argv=None):
    ap = argparse.ArgumentParser(prog='reference_fields', description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=('plan', 'run'))
    ap.add_argument('--allow-M256', action='store_true'); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--pool', type=int, default=1); ap.add_argument('--frames', type=int, default=200)
    ap.add_argument('--out', default=None); ap.add_argument('--groups', default=None); ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--settings-file', default=None); ap.add_argument('--all', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd == 'plan' or a.dry_run:
        out = a.out or default_out(); pool = settings()
        sel = pool if a.all else (settings_from_file(a.settings_file, pool) if a.settings_file else subset_settings(pool))
        if a.groups: sel = [r for r in sel if set(a.groups.split(',')) & set(r['groups'])]
        if a.limit is not None: sel = sel[:a.limit]
        print_plan(pool, sel, a.frames, out); return 0
    ok, bad, _ = run(a.pool, a.frames, a.out, a.groups, a.limit, a.settings_file, a.all, a.allow_M256)
    return 1 if bad else 0

if __name__ == '__main__': sys.exit(main())
