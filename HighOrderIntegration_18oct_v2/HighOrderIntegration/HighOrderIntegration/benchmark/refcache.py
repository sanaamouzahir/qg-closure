"""benchmark/refcache.py — on-disk cache of the Radau reference solution (AGENT_SPEC E.1: at M >= 2048 compute it once per
setting in a dedicated job, keep it on shared storage). Not a change to the reference: the SAME Equation.reference()
(Radau, rtol 1e-12, atol 1e-13, dense output, identical semi-discretisation) is computed once and its OdeSolution pickled;
install() puts it back into the equation's in-memory cache under the key reference() uses, so ref_at / stiffness_number /
the exact multistep history read the identical object.

  python -m HighOrderIntegration.benchmark.refcache list  <group> [Mmin]           -> index, setting, cache path, present?
  python -m HighOrderIntegration.benchmark.refcache build <group> <index> [Mmin]   -> compute + write one setting (skips if present)

Cache file: <HOI_ROOT>/results/testing/pkl/ref_cache/<physics>__N<M>_t<T>_rtol1e-12.pkl (R7), written atomically (tmp + rename). Each file
carries meta (spec, n, T, rtol, atol, scipy/numpy versions, u0 sha256, Radau nfev/njev/nlu, wall); install() refuses a file
whose meta does not match the equation (no silent reuse)."""
import os, sys, time, pickle, hashlib, numpy as np, scipy
from ..ml.training import splits
from ..io.naming import physics_label
from .protocols import equation_spec, REF_RTOL
from .. import paths

ATOL = 1e-13          # Equation.reference default

def cache_path(eq, rtol=REF_RTOL):
    d = paths.results_dir('testing', 'pkl', 'ref_cache')
    return os.path.join(d, f"{physics_label(eq)}__N{getattr(eq, 'M', eq.n)}_t{float(eq.T):g}_rtol{rtol:g}.pkl")

def _meta(eq, rtol):
    u0 = np.ascontiguousarray(eq.u0(), dtype=float)
    return dict(spec=equation_spec(eq), n=int(eq.n), T=float(eq.T), rtol=float(rtol), atol=ATOL,
                u0_sha256=hashlib.sha256(u0.tobytes()).hexdigest(), scipy=scipy.__version__, numpy=np.__version__)

def build(eq, rtol=REF_RTOL):
    p = cache_path(eq, rtol)
    if os.path.exists(p): return p, 'present'
    if not os.path.isdir(os.path.dirname(p)): os.makedirs(os.path.dirname(p), exist_ok=True)
    t0 = time.perf_counter(); sol = eq.reference(rtol=rtol, atol=ATOL); wall = time.perf_counter() - t0
    m = _meta(eq, rtol); m.update(nfev=int(getattr(sol, 'nfev', -1)), njev=int(getattr(sol, 'njev', -1)), nlu=int(getattr(sol, 'nlu', -1)),
                                  nsteps=int(len(sol.t) - 1), wall_s=wall)
    sol_dense = sol.sol
    if sol_dense is None or not np.all(np.isfinite(sol.y[:, -1])): raise SystemExit(f'reference not finite / no dense output: {p}')
    tmp = p + f'.tmp{os.getpid()}'
    with open(tmp, 'wb') as fh: pickle.dump(dict(meta=m, sol=sol), fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, p); return p, f'built in {wall:.0f} s, {m["nsteps"]} steps, nfev {m["nfev"]}, njev {m["njev"]}, nlu {m["nlu"]}'

def install(eq, rtol=REF_RTOL):
    """load the cached reference into eq's in-memory cache; returns True when installed, False when no file exists"""
    p = cache_path(eq, rtol)
    if not os.path.exists(p): return False
    with open(p, 'rb') as fh: d = pickle.load(fh)
    want = _meta(eq, rtol); got = d['meta']
    bad = [k for k in want if got.get(k) != want[k]]
    if bad: raise RuntimeError(f'reference cache {p} does not match the equation in {bad}')
    if not hasattr(eq, '_cache'): eq._cache = {}
    eq._cache[('ref', eq.T, rtol)] = d['sol']; return True

def settings(group, Mmin=2048):
    return [(i, st) for i, st in enumerate(splits.settings(group)) if int(st[1].get('M', 128)) >= Mmin]

def main(argv):
    cmd, group = argv[0], argv[1]
    if cmd == 'list':
        Mmin = int(argv[2]) if len(argv) > 2 else 2048
        for k, (i, (fam, kw, _)) in enumerate(settings(group, Mmin)):
            p = cache_path(splits.make_equation(fam, kw)); print(k, i, fam, kw, p, os.path.exists(p))
    elif cmd == 'build':
        k = int(argv[2]); Mmin = int(argv[3]) if len(argv) > 3 else 2048; S = settings(group, Mmin)
        if not 0 <= k < len(S): raise SystemExit(f'index {k} out of range: {len(S)} settings of {group} with M >= {Mmin}')
        i, (fam, kw, _) = S[k]; eq = splits.make_equation(fam, kw)
        print(f'setting {i} {fam} {kw} n={eq.n}', flush=True); p, how = build(eq); print(p, how, flush=True)
    else: raise SystemExit(__doc__)

if __name__ == '__main__': main(sys.argv[1:])
