"""benchmark/refcache.py — the reference solution of every benchmark row, its measured floor and its provenance
(comparator-lane spec §1, Sanaa 19 Oct night; cache threshold M >= 512, R13).

Reference = scipy Radau IIA (order 5, L-stable) on the identical semi-discretisation, rtol 1e-12, atol 1e-13 (REF_RTOL),
dense output; the error of a run is therefore the time error only. The Radau Jacobian is the exact banded one (comb
probing of Equation.jvp, operators.banded_jacobian, passed to Radau as a sparse matrix, so Radau factors it with a sparse
LU) on every family with a stencil Jacobian (jac_bw); dense (Equation.jac, n tangents) on F5 (global coupling).
F3 sindecay with n = 0 (exact Cole-Hopf Bessel series, BurgersConduction1D.cole_hopf) is NOT an exception any more (Sanaa
ruling 2026-10-20, option A): its error reference is this same Radau (ref_kind 'radau', time error only). The series is kept
as a recorded extra: the cache meta stores coleHopf_floor (series truncation ||CH_200(T) - CH_400(T)|| / ||CH_400(T)||),
coleHopf_hash and semidisc_dist = ||Radau(T) - CH_200(T)|| / ||CH_200(T)||; the rows carry err_coleHopf and ref_coleHopf_dist
(protocols.cole_hopf_fields). A cache file written before the ruling (meta kind 'cole_hopf') is refused: rebuild it.
Floor: a second Radau at rtol 1e-10 (atol 1e-11); ref_floor := ||y_12(T) - y_10(T)|| / ||y_12(T)|| (measured, not assumed).
Provenance (row fields): ref_kind, ref_path (cache file | 'in-memory'), ref_solver, ref_rtol, ref_atol,
ref_floor, ref_hash (sha256 of u_ref(T), float64), ref_semidisc_dist (Cole-Hopf settings only, nan elsewhere).
Cache: settings with M >= REF_CACHE_MMIN (512): one file per setting, built by the cache job (orcd_refcache.sbatch) and
reused by every scheme; folder = HOI_REF_DIR if set, else RESULTS/testing/pkl/ref_cache. The meta also records host,
git_hash and built_utc (provenance only, never part of the validity check on load). A missing file at M >= 512 is an error unless HOI_REF_INLINE=1. Below 512 the reference is computed
in the task's process (both solves) and kept in memory.

  python -m HighOrderIntegration.benchmark.refcache list  <group[,group...]> [Mmin=512]
  python -m HighOrderIntegration.benchmark.refcache build <group[,group...]> <index> [Mmin=512]"""
import os, sys, time, pickle, hashlib, math, numpy as np, scipy
from ..ml.training import splits
from ..io.naming import physics_label
from .protocols import equation_spec, REF_RTOL, has_cole_hopf
from .. import paths

ATOL = 1e-13                      # Equation.reference default
FLOOR_RTOL, FLOOR_ATOL = 1e-10, 1e-11
REF_CACHE_MMIN = int(os.environ.get('HOI_REF_CACHE_MMIN', 512))
KEY = lambda eq: ('ref', eq.T, REF_RTOL)

def cache_path(eq, rtol=REF_RTOL):
    d = os.environ.get('HOI_REF_DIR') or paths.results_dir('testing', 'pkl', 'ref_cache')   # HOI_REF_DIR: cache folder override (mseas bundle: data/benchmark/references)
    return os.path.join(d, f"{physics_label(eq)}__N{getattr(eq, 'M', eq.n)}_t{float(eq.T):g}_rtol{rtol:g}.pkl")

def kind(eq):
    """the error-reference kind: 'radau' for every setting (Sanaa ruling 2026-10-20, option A; has_cole_hopf marks the extra)"""
    return 'radau'

def _to_sparse(A):
    """BandedOperator (A[i, i + d] = diags[d][i], plus explicit corner entries) -> scipy csc"""
    import scipy.sparse as sp
    n = A.n; R, C, V = [], [], []
    for d, a in A.diags.items():
        i = np.arange(n); j = i + d; m = (j >= 0) & (j < n); R.append(i[m]); C.append(j[m]); V.append(np.asarray(a)[m])
    for (i, j), v in A.corners.items(): R.append(np.array([i])); C.append(np.array([j])); V.append(np.array([v]))
    return sp.csc_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(n, n))

def jac_fun(eq):
    """Radau's Jacobian: exact banded (sparse) when the equation has a stencil Jacobian, dense otherwise (F5)"""
    from ..equations import operators as op
    bw = getattr(eq, 'jac_bw', None)
    if bw is None: return (lambda t, u: eq.jac(u, t)), 'scipy Radau IIA (order 5), dense Jacobian (n tangents, Equation.jac)'
    def J(t, u): return _to_sparse(op.banded_jacobian(lambda v: eq.jvp(u, v, t), eq.n, bw))
    return J, f'scipy Radau IIA (order 5), exact banded Jacobian (comb probing, bw {bw}) as a sparse matrix'

def radau(eq, rtol=REF_RTOL, atol=ATOL):
    from scipy.integrate import solve_ivp
    J, solver = jac_fun(eq); t0 = time.perf_counter()
    sol = solve_ivp(lambda t, u: eq.f(u, t), (0.0, eq.T), eq.u0(), method='Radau', rtol=rtol, atol=atol, jac=J, dense_output=True)
    if not sol.success: raise RuntimeError(f'reference Radau failed ({sol.message}) for {physics_label(eq)} M={eq.n}')
    sol.wall_s = time.perf_counter() - t0; return sol, solver

def _hash(u): return hashlib.sha256(np.ascontiguousarray(np.real(u), dtype=np.float64).tobytes()).hexdigest()
def _rel(a, b): return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))

def _meta(eq):
    u0 = np.ascontiguousarray(eq.u0(), dtype=float)
    return dict(spec=equation_spec(eq), n=int(eq.n), T=float(eq.T), rtol=float(REF_RTOL), atol=ATOL,
                u0_sha256=hashlib.sha256(u0.tobytes()).hexdigest(), scipy=scipy.__version__, numpy=np.__version__)

def _build_provenance():
    """where / from which code / when the reference was built (host, code commit, UTC ISO date). Recorded in the meta
    only: these keys are NOT in _meta, so install() never compares them (a cache built elsewhere stays valid)"""
    import socket, datetime
    from .instrument import git_hash          # same commit source as the rows: HOI_GIT_HASH > DEPLOYED_COMMIT.txt > git
    return dict(host=socket.gethostname(), git_hash=git_hash(),
                built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))

def compute(eq):
    """(the rtol 1e-12 OdeSolution, meta with floor / solver / hash): both Radau solves (the error reference of every
    setting); Cole-Hopf settings also record the series (coleHopf_floor, coleHopf_hash, semidisc_dist) as an extra"""
    m = _meta(eq); m['kind'] = kind(eq); m.update(_build_provenance())
    sol, solver = radau(eq); s10, _ = radau(eq, FLOOR_RTOL, FLOOR_ATOL); yT = sol.sol(eq.T)
    m.update(solver=solver, nfev=int(sol.nfev), njev=int(sol.njev), nlu=int(sol.nlu), nsteps=int(len(sol.t) - 1), wall_s=float(sol.wall_s),
             wall_floor_s=float(s10.wall_s), radau_floor=_rel(yT, s10.sol(eq.T)), radau_hash=_hash(yT))
    m.update(floor=m['radau_floor'], hash=m['radau_hash'], semidisc_dist=math.nan, solver_ref=solver)
    if has_cole_hopf(eq):
        c200, c400 = eq.cole_hopf(eq.T, 200), eq.cole_hopf(eq.T, 400)
        m.update(coleHopf_floor=_rel(c200, c400), coleHopf_hash=_hash(c200), semidisc_dist=_rel(yT, c200),
                 coleHopf_solver='Cole-Hopf Bessel series, 200 terms, Galilean shift (BurgersConduction1D.cole_hopf)')
    if not (np.all(np.isfinite(yT)) and np.isfinite(m['floor'])): raise RuntimeError(f'reference not finite for {physics_label(eq)} M={eq.n}')
    return sol, m

def build(eq):
    p = cache_path(eq)
    if os.path.exists(p): return p, 'present'
    if not os.path.isdir(os.path.dirname(p)): os.makedirs(os.path.dirname(p), exist_ok=True)
    sol, m = compute(eq); tmp = p + f'.tmp{os.getpid()}'
    with open(tmp, 'wb') as fh: pickle.dump(dict(meta=m, sol=sol), fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, p)
    return p, f"built: Radau {m['wall_s']:.0f} s + floor solve {m['wall_floor_s']:.0f} s, {m['nsteps']} steps, floor {m['floor']:.2e}"

def install(eq):
    """load the cached reference into eq's in-memory cache; returns the meta, or None when no file exists"""
    p = cache_path(eq)
    if not os.path.exists(p): return None
    with open(p, 'rb') as fh: d = pickle.load(fh)
    want = _meta(eq); got = d['meta']
    bad = [k for k in want if got.get(k) != want[k]]
    if bad: raise RuntimeError(f'reference cache {p} does not match the equation in {bad}')
    if got.get('kind') != 'radau': raise RuntimeError(f"reference cache {p} has kind {got.get('kind')!r} (written before the 2026-10-20 Radau ruling): delete and rebuild it")
    if not hasattr(eq, '_cache'): eq._cache = {}
    eq._cache[KEY(eq)] = d['sol']; eq._ref_source = p; d['meta']['path'] = p; return d['meta']

def prepare(eq, mmin=None):
    """install the reference of eq (cache at M >= mmin, else computed here) and return its provenance row fields"""
    mmin = REF_CACHE_MMIN if mmin is None else mmin; M = int(getattr(eq, 'M', eq.n))
    m = install(eq)
    if m is None:
        if M >= mmin and os.environ.get('HOI_REF_INLINE', '') != '1':
            raise FileNotFoundError(f'no reference cache {cache_path(eq)} (M = {M} >= {mmin}): run scripts/orcd_refcache.sbatch first, or HOI_REF_INLINE=1')
        sol, m = compute(eq); m['path'] = 'in-memory'
        if not hasattr(eq, '_cache'): eq._cache = {}
        eq._cache[KEY(eq)] = sol; eq._ref_source = 'in-memory (benchmark/refcache.compute)'
    return dict(ref_kind=m['kind'], ref_path=m['path'], ref_solver=m['solver_ref'],
                ref_rtol=m['rtol'], ref_atol=m['atol'], ref_floor=m['floor'], ref_hash=m['hash'],
                ref_radau_floor=m['radau_floor'], ref_semidisc_dist=m['semidisc_dist'], ref_scipy=m['scipy'])

def build_ref_m256(eq, T=None, **kw):
    """v3 fullT M = 256 resolution check (Sanaa 21 Oct): the reference built in-job EXACTLY as the old M = 256 comparator rows
    did (benchmark/group.py run_pair / per-setting -> prepare -> compute at M < REF_CACHE_MMIN: Radau IIA rtol REF_RTOL 1e-12,
    atol 1e-13, exact banded sparse Jacobian (dense on F5), dense output, floor solve rtol 1e-10 / atol 1e-11) - this calls
    compute(eq) via build(eq), never re-implements it - then stores it at cache_path(eq) (atomic tmp + os.replace, the file
    install() / evaluate._ref_guard read with no build) and installs it into eq._cache[KEY(eq)].
    Refuses (ValueError) unless M == 256, or T given and != eq.T (the cache is keyed on eq.T). A file already present is read,
    never recomputed. HOI_REF_NOBUILD / REF_BUILD are evaluate.py-side guards on eq.reference; this path never calls
    eq.reference, so it needs no bypass and leaves the env untouched. Returns (OdeSolution, meta) with meta['path'] the cache file.
    Never deletes a reference file (rule 2026-10-13): a stale / mismatching file raises; move it to quarantine/ by hand.
    Call it ONCE per setting from the single pre-Pool caller (pool workers then read the file with no build).
    The cache folder (HOI_REF_DIR, else results/testing/pkl/ref_cache) must be writable: checked BEFORE the Radau solve
    (PermissionError naming the folder, so the job fails before spending the solve). kw: none accepted (TypeError)."""
    if kw: raise TypeError(f'build_ref_m256: unknown keyword(s) {sorted(kw)}')
    M = int(getattr(eq, 'M', eq.n))
    if M != 256: raise ValueError(f'build_ref_m256 refused: M = {M} != 256 (only the v3 fullT M = 256 resolution check builds in-job)')
    if T is not None and float(T) != float(eq.T): raise ValueError(f'build_ref_m256 refused: T = {T} != eq.T = {eq.T} (cache keyed on eq.T)')
    p = cache_path(eq)
    if not os.path.exists(p):
        d = os.path.dirname(p); os.makedirs(d, exist_ok=True)
        if not os.access(d, os.W_OK): raise PermissionError(f'build_ref_m256: reference folder {d} is not writable (set HOI_REF_DIR to a writable folder)')
    build(eq)                                                       # present -> kept; else compute(eq) + atomic write
    try: m = install(eq)                                            # validates the meta against eq, fills eq._cache[KEY(eq)]
    except RuntimeError as e: raise RuntimeError(f'{e} (build_ref_m256: move the stale file to quarantine/, then rerun)') from e
    if m is None: raise RuntimeError(f'build_ref_m256: cache {p} missing after build')
    return eq._cache[KEY(eq)], m

def settings(groups, Mmin=None):
    """[(group, setting index, setting)] over a comma list of groups, M >= Mmin, one entry per cache file"""
    Mmin = REF_CACHE_MMIN if Mmin is None else Mmin; out = []; seen = set()
    for g in groups.split(','):
        for i, st in enumerate(splits.settings(g)):
            if int(st[1].get('M', 128)) < Mmin: continue
            p = cache_path(splits.make_equation(st[0], st[1]))
            if p in seen: continue
            seen.add(p); out.append((g, i, st))
    return out

def main(argv):
    cmd, groups = argv[0], argv[1]
    if cmd == 'list':
        Mmin = int(argv[2]) if len(argv) > 2 else None
        for k, (g, i, (fam, kw, _)) in enumerate(settings(groups, Mmin)):
            p = cache_path(splits.make_equation(fam, kw)); print(k, g, i, fam, kw, p, os.path.exists(p))
    elif cmd == 'build':
        k = int(argv[2]); Mmin = int(argv[3]) if len(argv) > 3 else None; S = settings(groups, Mmin)
        if not 0 <= k < len(S): raise SystemExit(f'index {k} out of range: {len(S)} settings of {groups} with M >= {Mmin or REF_CACHE_MMIN}')
        g, i, (fam, kw, _) = S[k]; eq = splits.make_equation(fam, kw)
        print(f'{g} setting {i} {fam} {kw} n={eq.n} kind={kind(eq)}', flush=True); p, how = build(eq); print(p, how, flush=True)
    else: raise SystemExit(__doc__)

if __name__ == '__main__': main(sys.argv[1:])
