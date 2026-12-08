"""ml/training/passdata.py — the per-pass data lane of Stage A (ML-N, step 2a): run the exact scheme rHEM3 with
`record_passes` on every setting of a split and keep one record per correction pass: the iterate u^(k), the Picard
increment dup_k, the previous increment, the step's accepted state u* (converged to `pass_tight`, well below the
production stop: the target u* - u^(k) must not carry the production stop's residual), the step context (h, u_n, kappa at
the iterate, dx, t). Records go to data/<split>/<family>/<run_label>/passes.npz + passes_meta.json.

  python -m HighOrderIntegration.ml.training.passdata generate <split> [--limit K] [--workers W] [--tight 1e-12]
  python -m HighOrderIntegration.ml.training.passdata generate_index <split> <i>
  python -m HighOrderIntegration.ml.training.passdata generate_pack <split> <task> <ntasks> [--tight 1e-12] [--retry-failed]   (cluster array task;
      the settings of the task = datasets.pack_plan(split, ntasks)[task], the same longest-first plan as the step records; exit 5 if a
      setting raised outside the scheme)
  python -m HighOrderIntegration.ml.training.passdata count <split>
Resumable: a setting whose folder has passes_meta.json is skipped. The step records of datasets.py are NOT written here
(the tight convergence changes the accepted states slightly; the two lanes stay separate)."""
import os, sys, json, time, numpy as np
from ... import paths
from ...integrators.registry import REGISTRY
from ...integrators.sanaa.rhem3 import DATA_GEN_RULES_V as _DATA_RULES     # data generation keeps the legacy rules (rhem3.py)
from ...integrators.linear.banded import Banded
from ...io.naming import run_label
from . import splits

PASS_KEYS = ('t', 'k', 'u', 'dup', 'dup_prev', 'rate', 'h', 't_step', 'ustar', 'un', 'kappa', 'dx', 'npass', 'ustar_res')   # ustar_res (20 Oct): ||last increment||/(1+||u||) at u*
BASE_OPTS = dict(picard_rate=0.9, stop_bound='exact')        # the Stage A base settings of rHEM3 (DECISIONS 19-20 Oct)
# storage cap (20 Oct, cost decision): $HOI_PASS_STORE_KMAX = K keeps only the pass records k <= K on disk (the trainer uses k <= kmax = 8).
# The run itself is unchanged: every step still converges to pass_tight, so u* (the target) and npass are those of the full iteration.
STORE_KMAX_ENV = 'HOI_PASS_STORE_KMAX'
def store_kmax():
    v = os.environ.get(STORE_KMAX_ENV, '').strip().lower()
    return None if v in ('', 'none', 'all') else int(v)

def _arrays(recs):
    out = {}
    for k in PASS_KEYS:
        vals = [r[k] for r in recs]
        if k == 'dup_prev': vals = [np.zeros_like(r['dup']) if v is None else v for r, v in zip(recs, vals)]
        out[k] = np.stack([np.asarray(v) for v in vals])
    out['has_prev'] = np.array([r['dup_prev'] is not None for r in recs])
    return out

def generate_setting(family, kw, ladder, split, tight=1e-12, verbose=True, retry_failed=False):
    eq = splits.make_equation(family, kw); out = []
    if ladder and ladder[0] == 'tol': return out
    for Nt in ladder:
        label = run_label(eq, Nt=Nt); d = os.path.join(paths.data_dir(split, family), label)
        mp = os.path.join(d, 'passes_meta.json'); prev = None
        if os.path.exists(mp):
            try: prev = json.load(open(mp))
            except (OSError, ValueError): prev = {}            # unreadable meta (job killed mid-write): run again
            if prev and (prev.get('finished') or not retry_failed): out.append(d); continue
            if os.path.exists(os.path.join(d, 'passes.npz')): os.remove(os.path.join(d, 'passes.npz'))     # failed run, retry asked for
            if verbose: print(f"  retrying failed pass run {label} (last fail: {prev.get('fail', '?')})", flush=True)
        prec = []; s = REGISTRY['rHEM3'](eq, backend=Banded, rules_v=_DATA_RULES); s.opts.update(BASE_OPTS, record_passes=prec, pass_tight=tight); dt = eq.T / Nt; t0 = time.time()
        err = ''
        try: u = s.advance(eq.u0(), dt, eq.T, start='ramp')
        except Exception as e: u = None; err = f'{type(e).__name__}: {e}'[:200]
        ok = u is not None and np.all(np.isfinite(u)); skm = store_kmax(); nall = len(prec) if ok else 0
        recs = ([r for r in prec if skm is None or int(r['k']) <= skm]) if ok else []
        os.makedirs(d, exist_ok=True)
        if recs: np.savez_compressed(os.path.join(d, 'passes.npz'), **_arrays(recs))
        meta = dict(label=label, split=split, family=family, equation=eq.name, params=eq.params, kwargs=kw, M=getattr(eq, 'M', eq.n), n=eq.n, Nt=Nt, dt=dt, T=eq.T,
                    scheme='rHEM3', opts=dict(BASE_OPTS, pass_tight=tight), finished=bool(ok), fail=err, nrecords=len(recs), store_kmax=skm, nrecords_all=nall, commit=os.environ.get('HOI_GIT_HASH', ''), attempt=(int(prev.get('attempt', 1)) + 1) if prev else 1, nsteps=int(s.c.nsteps), counters=s.c.as_dict(), wall=time.time() - t0)
        tmp = mp + '.tmp'; json.dump(meta, open(tmp, 'w'), indent=1, default=str); os.replace(tmp, mp); out.append(d)     # atomic: meta.json = run complete
        if verbose: print(f"  {label}: {len(recs)} pass records{'' if ok else ' (FAILED)'} ({time.time() - t0:.0f}s)", flush=True)
    return out

def generate(split, limit=None, workers=1, tight=1e-12, verbose=True):
    S = splits.settings(split)
    if limit: S = S[:limit]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool: pool.starmap(generate_setting, [(f, kw, l, split, tight, verbose) for f, kw, l in S])
    else:
        for f, kw, l in S: generate_setting(f, kw, l, split, tight, verbose)

def generate_index(split, i, tight=1e-12):
    f, kw, l = splits.settings(split)[i]; return generate_setting(f, kw, l, split, tight)

def generate_pack(split, task, ntasks, tight=1e-12, retry_failed=False):
    """pack task `task` of `ntasks` (mseas SGE array, 20 Oct): generate_setting for each setting of datasets.pack_plan(split, ntasks)[task];
    resumable like generate_index; returns the number of settings that raised outside the scheme"""
    from .datasets import pack_plan
    S = splits.settings(split); ix = pack_plan(split, ntasks)[int(task)]; bad = 0
    print(f'passdata pack task {task}/{ntasks}: {len(ix)} settings {ix}', flush=True)
    for i in ix:
        f, kw, l = S[i]
        try: generate_setting(f, kw, l, split, tight, retry_failed=retry_failed)
        except Exception as e: bad += 1; print(f'  setting {i} FAILED outside the scheme: {type(e).__name__}: {e}', flush=True)
    return bad

def load_dir(d, fam, lab):
    """the pass records of ONE run folder (the inner loop of load; [] when the folder has no passes.npz)"""
    p = os.path.join(d, 'passes.npz')
    if not os.path.exists(p): return []
    with np.load(p) as z: A = {k: z[k] for k in z.files}          # each array decompressed ONCE (z[k] inside the loop re-reads it per row)
    m = json.load(open(os.path.join(d, 'passes_meta.json'))); n = A['u'].shape[0]; recs = []
    for i in range(n):
        r = {k: A[k][i] for k in A}; r['dup_prev'] = r['dup_prev'] if r['has_prev'] else None
        r.update(family=fam, label=lab, M=m['M'], t_abs=float(r['t_step'])); recs.append(r)
    return recs

def load(split, families=None, max_settings=None):
    """all pass records of a split: list of dicts with PASS_KEYS (+ has_prev, family, label, M); dup_prev is None on the first pass"""
    recs = []; base = paths.data_dir(split)
    if not os.path.isdir(base): return recs
    for fam in sorted(os.listdir(base)):
        if families and fam not in families: continue
        for lab in sorted(os.listdir(os.path.join(base, fam)))[:max_settings]:
            recs += load_dir(os.path.join(base, fam, lab), fam, lab)
    return recs

def load_many(splits_csv, families=None):
    out = []
    for sp in splits_csv.split(','): out += load(sp.strip(), families)
    return out

if __name__ == '__main__':
    cmd, split = sys.argv[1], sys.argv[2]; args = sys.argv[3:]
    def opt(name, default, cast=str):
        return cast(args[args.index(name) + 1]) if name in args else default
    if cmd == 'generate': generate(split, limit=opt('--limit', None, int), workers=opt('--workers', 1, int), tight=opt('--tight', 1e-12, float))
    elif cmd == 'generate_pack': sys.exit(5 if generate_pack(split, int(args[0]), int(args[1]), tight=opt('--tight', 1e-12, float), retry_failed='--retry-failed' in args) else 0)
    elif cmd == 'generate_index': generate_index(split, int(args[0]), tight=opt('--tight', 1e-12, float))
    elif cmd == 'count': print(split, 'pass records on disk', len(load(split)))
