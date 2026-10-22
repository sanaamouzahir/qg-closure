"""benchmark/prices.py — the shared PRICE TABLE of the cost lane (Ledger API v1 / v1.1, Phase B "Price benchmark"):
seconds per call of every counted primitive key, measured once per (family, M) on the code's OWN functions, read back by
benchmark.ledger.load_prices.

USAGE (from the bundle root; the CLI sets OMP/MKL/OPENBLAS_NUM_THREADS=1 before numpy is imported)
  python -m HighOrderIntegration.benchmark.prices --family F1 --M 512 --out DIR [--keys K1 K2 ...] [--expm-m-max 120]
         [--kmax 1 2 3 4] [--gmres-m-max 120] [--gmres-m-cap auto|N] [--dense auto|on|off] [--state ref|u0] [--h H]
  python -m HighOrderIntegration.benchmark.prices --family F1 --M 512 --out DIR --append [--keys ...] [--reason TEXT]
  --family: a family id (F1..F6, equations.FAMILIES, default constructor arguments) or a full equation spec
            'F1:S=50,kappa0=1' (benchmark.run.parse_spec; M is appended). --keys: exact keys or key prefixes ('expm_phi').
OUTPUT  DIR/csv/prices_<family>_M<M>.csv  (columns key, median_s, min_s, max_s, q25_s, q75_s, K_per_batch, n_trials, n_warm,
        node, warning)   DIR/json/prices_<family>_M<M>.json (provenance + protocol + per-key notes). Temp file + rename.

PROTOCOL (binding)  single thread (OMP/MKL/OPENBLAS = 1, torch.set_num_threads(1) when torch is used); fixed realistic state
  u* = the reference at T/2 (refcache file if present, else one Radau solve, refcache.radau, at M < 512 or HOI_REF_INLINE=1;
  --state u0 = the initial state, recorded); K per batch calibrated by doubling until one batch >= MIN_BATCH_S (10 ms);
  N_WARM (3) warm-up batches, then N_TRIALS (10) trial batches; per-call time of a trial = batch / K; price = median over
  trials; min, max, q25, q75 recorded. Non-finite / non-positive price -> ValueError.

KEYS (every one calls the code's own function; n = problem size, bw = half-bandwidth, s = corner columns, r|c = dtype)
  f, f_stiff, f_nonstiff (if defined), f_t, jv, jv_stiff, jrem (sanaa/remainder.remainder_tangent, 'stencil' families only)
  L_form[bw=B]   Integrator._L (problem.L(u), operator form)      L_apply   Integrator._Lv(L, v)
  kappa          Integrator._diffusivity     a_face (F6)   cond   admissible   vop[n=N]  np.abs(x)
  jac_assemble[bw=B]       operators.banded_jacobian with the tangents replaced by precomputed columns (assembly residual)
  jac_assemble[dense,n=N]  Equation.jac with jvp replaced by precomputed columns (F5: no stencil Jacobian)
  bmatvec[bw=B,r|c]        BandedOperator @ v (h L, I - g h L and the banded Jacobian; c = complex shift / vector)
  op_scale[bw=B], op_add[bw=B]   A * c and I + c A on BandedOperators (A = h L, h J); dense_scale/dense_add/dense_matvec[n=N]
                           the same on dense n x n (with the dense Jacobian); dense_matvec also at n + 1 (augmented)
  aug_build[n=N], aug_build_dense[n=N]   the EXPRB43 augmented Jacobian build, copied from competitors/exponential.py
  lstsq[n=N,m=M]  np.linalg.lstsq of rhem3's Anderson mixing, m = 1..lstsq_m_max (10); jac_analytic when the problem has its
                  own jac and no stencil Jacobian
  vector ops are priced at n, n + 1 (EXPRB43 augmented state) and M
  gbtrf[bw=B,r|c]          the gbtrf call of CyclicBandedFactor on the band storage `ab`, rebuilt exactly as its __init__
                           does (ab is not kept on the object: reconstructed here, same loop)
  gbtrs[bw=B,r|c]          CyclicBandedFactor._banded_solve(b) (the gbtrs + the astype it does)
  wood_setup[bw=B,s=S,r|c] U from the corners + BU = _banded_solve(U) + K + lu_factor(K) (the __init__ lines after gbtrf)
  wood_apply[bw=B,s=S,r|c] y - BU @ lu_solve(K_lu, y[S])   (only when the operator has corners, s > 0)
     factored operators: shifted(1, h A, -g), A = L and the banded Jacobian, g = 0.5 (the phi shift phi_gamma, real) and
     g = 0.3021 + 0.1837i (complex, a representative partial-fraction pole). Shift VALUES do not change the op count.
  dense_lu[n=N,r|c], dense_solve[n=N,r|c]   scipy lu_factor / lu_solve of I - g h J (dense J): when --dense on, or auto
                           and (jac_bw is None or a CyclicBandedFactor took its dense fallback)
  dot/axpy/caxpy/norm/scale[n=N]  float(V @ w); w -= h * v; out + 2 * np.real(b * y); np.linalg.norm(w); w / hn
  fft[n=N]   one complex transform: (np.fft.fft(x) + np.fft.ifft(y)) / 2 per call (the features count fft + ifft as nfft 2)
  rfft[n=N]  np.fft.rfft(x)
  expm_phi[m=M,k=K]  (np.eye(m) - np.linalg.inv(H_m)) / gamma then solvers._augmented_phi(Am, K), exactly phi_apply's small
                     work; H = a shift-and-invert Arnoldi Hessenberg of the realistic h L built with the code's own factor
                     (_si_factor = CyclicBandedFactor(shifted(1, hL, -gamma))) and MGS two passes as _arnoldi_si; at an
                     exact breakdown the basis is continued with a random orthogonalised vector. m = 1..min(expm_m_max, n).
  AUGMENTED (EXPRB43 non-autonomous form, n + 1; cost lane fix 21 Oct, job 1903655 PricingError): the banded factor pieces
     of shifted(1, h Ja, -g), Ja = J.embed(n + 1) + the f_t column (i, n) -> wood_setup/wood_apply[bw=B,s=S_J+1,r|c] (the f_t
     column is one more corner column; a zero f_t, e.g. an autonomous default constructor, is replaced by a STRUCTURAL
     non-zero column so the key the non-autonomous settings emit is priced: the Woodbury cost depends on s, not on values);
     dense: dense_lu/dense_solve[n=N+1,r|c] of I - g h Ja (the dense augmented Jacobian, F5)
  gmres_small[m=J]   the scalar bookkeeping of inner iteration J of scipy gmres (J-1 Givens rotations + lartg + the S
                     update), copied from scipy/sparse/linalg/_isolve/iterative.py (scipy has no callable for it); the
                     cycle-end back-substitution (O(J^2) scalars) is NOT priced (solvers.gmres_charges does not charge it).
                     m = 1..gmres_m_max measured; beyond, up to gmres_m_cap (default 'auto' = n + 1: full GMRES has
                     restart = n, the largest system is the n + 1 augmented one), the rule is: fresh ANCHORS timed every
                     GMRES_ANCHOR_STEP from gmres_m_max // 2 to the cap (anchors > gmres_m_max are written as measured
                     rows), a least-squares fit a + b m on the anchors (the known O(m) scaling: m - 1 Givens rotations), and
                     every other m in (gmres_m_max, cap] priced by the fit with warning 'extrapolated: ...' in its row
                     (K_per_batch = n_trials = n_warm = 0). Never silent: the fit, its residual and the anchor check at
                     m = gmres_m_max are in the json provenance (gmres_fit).
  APPEND MODE (append_missing / CLI --append): measure only keys absent from an existing table and append them; the old
     bytes of the csv are kept verbatim (sha256 of the old prefix verified after the write), the json gets an 'appended'
     entry (keys, old / new sha256, provenance); the table's protocol (state, h, gmres_m_max) is inherited from its json.
  nn[<net>]          nets={name: (forward_fn, x)}: forward_fn(x)
  feat[<set>]        featuresets={name: (build_fn, args, inner_counts)}: median(build_fn(*args)) - sum inner_counts[k] * price[k]
                     (inner keys must already be priced -> ValueError otherwise); a negative residual is clipped to 0 with a
                     'warning' entry, and a zero price is allowed only for such clipped feat keys.
HANG GUARD (job 1903677, 22 Oct: stage 0 sat in uninterruptible FS sleep after gmres_small[m=1000], no output, parent waiting
  forever). Every key and every non-key phase (build_problem, realistic_state, provenance, si_hessenberg, write_table;
  append_write in append mode) prints an always-on heartbeat pair
      prices <family> M=<M>: <key> ...
      prices <family> M=<M>: <key> ... done in <X.XXX>s[  median <m> s  K=<K>]
  and runs under a KeyWatchdog: a thread that, when one key/phase exceeds HOI_PRICE_KEY_TIMEOUT_S (default KEY_TIMEOUT_S =
  900 s; <= 0 disables), writes 'prices <family> M=<M>: TIMEOUT <key> after <X>s (limit <L>s): exit 75' to fd 1 and fd 2 and
  exits the process with EXIT_KEY_TIMEOUT (75). The filesystem-touching provenance (git hash, package versions) is computed
  ONCE at the start (phase provenance) and reused at the end. Fit-priced gmres rows get one summary line."""
import os, sys

THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
if __name__ == '__main__':                                       # CLI path: single thread BEFORE numpy is imported
    for _v in THREAD_VARS: os.environ[_v] = '1'

import csv, json, math, time, socket, platform, datetime, types, threading, contextlib
import numpy as np

N_WARM = 3; N_TRIALS = 10; MIN_BATCH_S = 0.010; K_MAX = 1 << 22
GMRES_ANCHOR_STEP = 64                                            # gmres_small fit anchors beyond gmres_m_max
EXTRAP_TAG = 'extrapolated'
G_REAL = 0.5; G_COMPLEX = 0.3021 + 0.1837j
COLUMNS = ('key', 'median_s', 'min_s', 'max_s', 'q25_s', 'q75_s', 'K_per_batch', 'n_trials', 'n_warm', 'node', 'warning')

# ------------------------------------------------------------------ hang guard (job 1903677) ----------------------------------
KEY_TIMEOUT_ENV = 'HOI_PRICE_KEY_TIMEOUT_S'; KEY_TIMEOUT_S = 900.0; EXIT_KEY_TIMEOUT = 75

def key_timeout_s(env=None):
    """the per-key timeout (s) from HOI_PRICE_KEY_TIMEOUT_S (env: a mapping, default os.environ); unset/empty -> KEY_TIMEOUT_S"""
    v = str((os.environ if env is None else env).get(KEY_TIMEOUT_ENV, '') or '').strip()
    return float(v) if v else KEY_TIMEOUT_S

class KeyWatchdog:
    """per-key timeout of one (family, M) price measurement. `with wd.key(label): ...` arms it; `with wd.step(label) as info:`
    also prints the heartbeat pair (start '<prefix><label> ...', end '<prefix><label> ... done in <X.XXX>s' + info['tail']).
    A daemon thread polls every min(1, timeout / 4) s while a key is armed; on overrun it writes ONE TIMEOUT line to fd 1 and
    fd 2 (os.write in a helper thread joined <= 5 s: the write itself may block on a hung FS) and calls os._exit(75). Thread
    based, so it fires while the main thread is blocked in a syscall or a C loop. timeout <= 0 disables. The env is read at
    construction (timeout_s=None)."""
    def __init__(self, family, M, timeout_s=None, exit_fn=None):
        self.family = str(family); self.M = int(M)
        self.timeout_s = key_timeout_s() if timeout_s is None else float(timeout_s)
        self.prefix = f'prices {self.family} M={self.M}: '
        self.period = min(1.0, self.timeout_s / 4.0) if self.timeout_s > 0 else 1.0
        self._exit = exit_fn or os._exit; self._stack = []; self._lock = threading.Lock(); self._thread = None

    @contextlib.contextmanager
    def key(self, label):
        ent = (str(label), time.monotonic())
        with self._lock:
            self._stack.append(ent)
            if self.timeout_s > 0 and self._thread is None:
                self._thread = threading.Thread(target=self._poll, name=f'KeyWatchdog {self.prefix}', daemon=True); self._thread.start()
        try: yield
        finally:
            with self._lock:
                if ent in self._stack: self._stack.remove(ent)

    @contextlib.contextmanager
    def step(self, label):
        with self.key(label):
            t0 = time.perf_counter(); info = {}
            print(f'{self.prefix}{label} ...', flush=True)
            try: yield info
            except BaseException as e:
                print(f'{self.prefix}{label} FAILED after {time.perf_counter() - t0:.3f}s: {type(e).__name__}', flush=True); raise
            print(f'{self.prefix}{label} ... done in {time.perf_counter() - t0:.3f}s{info.get("tail", "")}', flush=True)

    def _poll(self):
        while True:
            time.sleep(self.period)
            with self._lock:
                if not self._stack: self._thread = None; return       # re-armed by the next key (under the same lock)
                label, t0 = self._stack[-1]                            # the innermost armed key
            el = time.monotonic() - t0
            if el > self.timeout_s: self._fire(label, el); return

    def _fire(self, label, el):
        msg = f'{self.prefix}TIMEOUT {label} after {el:.1f}s (limit {self.timeout_s:g}s): exit {EXIT_KEY_TIMEOUT}\n'.encode('utf-8', 'replace')
        def w():
            for fd in (1, 2):
                try: os.write(fd, msg)
                except OSError: pass
        th = threading.Thread(target=w, daemon=True); th.start(); th.join(5.0)
        self._exit(EXIT_KEY_TIMEOUT)

def _key_tail(r):
    return f"  median {r['median_s']:.3e} s  K={r['K_per_batch']}"

# ------------------------------------------------------------------ timing core ----------------------------------------------
def time_call(fn, n_warm=None, n_trials=None, min_batch_s=None):
    """per-call seconds of fn(): K calibrated by doubling (batch >= min_batch_s), n_warm warm-up batches, n_trials trials"""
    n_warm = N_WARM if n_warm is None else int(n_warm); n_trials = N_TRIALS if n_trials is None else int(n_trials)
    min_batch_s = MIN_BATCH_S if min_batch_s is None else float(min_batch_s)
    pc = time.perf_counter; K = 1
    while True:
        t0 = pc()
        for _ in range(K): fn()
        dt = pc() - t0
        if dt >= min_batch_s or K >= K_MAX: break
        K *= 2
    for _ in range(n_warm):
        for _ in range(K): fn()
    per = []
    for _ in range(n_trials):
        t0 = pc()
        for _ in range(K): fn()
        per.append((pc() - t0) / K)
    a = np.asarray(per, dtype=float)
    if not np.all(np.isfinite(a)): raise ValueError('time_call: non-finite timing')
    return dict(median_s=float(np.median(a)), min_s=float(a.min()), max_s=float(a.max()), q25_s=float(np.quantile(a, 0.25)),
                q75_s=float(np.quantile(a, 0.75)), K_per_batch=int(K), n_trials=n_trials, n_warm=n_warm)

# ------------------------------------------------------------------ problem / state -------------------------------------------
def _parse_spec(spec):
    """verbatim copy of benchmark/run.py parse_spec (commit ecd3d78f, lines 15-24; only the FAMILIES import is moved inside, lazy
    as before): 'Family:key=value,...' -> FAMILIES[Family](**kw), ints then floats then strings. Copied so the price CLI does not
    import benchmark/run.py, which the mseas bundle does not ship (cost lane v1b, 21 Oct). Keep in sync with run.py
    (tests/test_import_gate.py checks the two agree)."""
    from ..equations import FAMILIES
    fam, _, kv = spec.partition(':'); kw = {}
    for item in filter(None, kv.split(',')):
        k, v = item.split('=')
        try: v = int(v)
        except ValueError:
            try: v = float(v)
            except ValueError: pass
        kw[k] = v
    return FAMILIES[fam](**kw)

def build_problem(family, M):
    """the base family constructor (equations.FAMILIES, or benchmark.run.parse_spec for a full spec) at size M"""
    parse_spec = _parse_spec          # v1b: no import of benchmark.run (absent from the mseas bundle)
    spec = family if ':' in family else family + ':'
    spec = spec + (',' if not spec.endswith(':') else '') + f'M={int(M)}'
    return parse_spec(spec)

def realistic_state(eq, state='ref'):
    """(u*, t*, source): the reference at T/2 (refcache file, else one Radau solve when allowed), or u0 when state='u0'"""
    t = 0.5 * float(eq.T)
    if state == 'u0': return np.asarray(eq.u0(), dtype=float), t, 'u0'
    if state != 'ref': raise ValueError(f'state must be ref|u0, got {state!r}')
    from . import refcache
    meta = refcache.install(eq); src = f"refcache {meta['path']}" if meta else None
    if meta is None:
        M = int(getattr(eq, 'M', eq.n))
        if M >= refcache.REF_CACHE_MMIN and os.environ.get('HOI_REF_INLINE', '') != '1':
            raise FileNotFoundError(f'no reference cache {refcache.cache_path(eq)} (M = {M}): build it, or HOI_REF_INLINE=1, or --state u0')
        sol, _ = refcache.radau(eq)
        if not hasattr(eq, '_cache'): eq._cache = {}
        eq._cache[refcache.KEY(eq)] = sol; src = 'refcache.radau (in-memory)'
    u = np.asarray(np.real(eq.ref_at(t)), dtype=float)
    if not np.all(np.isfinite(u)): raise ValueError('realistic_state: non-finite reference state')
    return u, t, src

def _integrator_shim(eq):
    """a minimal object carrying what Integrator._L / _form / _Lv / _diffusivity read (p, lin.operator_form, c), so the
    integrator's own methods run unbound, exactly as on the Banded back-end"""
    from ..integrators.base import Integrator, Counters
    s = types.SimpleNamespace(p=eq, lin=types.SimpleNamespace(operator_form=True), c=Counters(), n=eq.n)
    s._form = lambda A: Integrator._form(s, A)
    return s, Integrator

def _rc(dt): return 'c' if np.issubdtype(np.dtype(dt), np.complexfloating) else 'r'

# ------------------------------------------------------------------ banded pieces ---------------------------------------------
def _ab_storage(A, bw, dtype):
    """the band storage of CyclicBandedFactor.__init__ (same loop; ab is not kept on the object)"""
    n = A.shape[0]; kl = ku = bw
    ab = np.zeros((2 * kl + ku + 1, n), dtype=dtype)
    for d, a in A.diags.items():
        if abs(d) > bw: continue
        if d >= 0: ab[kl + ku - d, d:] = a[:n - d]
        else: ab[kl + ku - d, :n + d] = a[-d:]
    return ab

def _wood_setup(F, A):
    """the Woodbury lines of CyclicBandedFactor.__init__ after gbtrf (operator branch): U, BU, K, lu_factor(K)"""
    import scipy.linalg as sla
    S = F.S; n = F.n
    U = np.zeros((n, S.size), dtype=F.dtype); col_of = {int(j): c for c, j in enumerate(S)}
    for (i, j), v in A.corners.items(): U[i, col_of[j]] += v
    BU = F._banded_solve(U)
    K = np.eye(S.size, dtype=F.dtype) + BU[S, :]
    return sla.lu_factor(K)

def _banded_entries(A, tag, u_rng, add, notes, dense_flag):
    """bmatvec / gbtrf / gbtrs / wood_* of the factored shifted operators of A (a BandedOperator)"""
    import scipy.linalg as sla
    from scipy.linalg import lapack
    from ..integrators.linear.banded import CyclicBandedFactor, shifted
    bw = int(A.bw); n = A.shape[0]
    v_r = u_rng.standard_normal(n); v_c = v_r + 1j * u_rng.standard_normal(n)
    add(f'bmatvec[bw={bw},r]', lambda: A @ v_r, f'{tag} @ v (real)')
    for g in (G_REAL, G_COMPLEX):
        B = shifted(1.0, A, -g); rc = _rc(B.dtype)
        add(f'bmatvec[bw={bw},{rc}]', (lambda B=B, v=(v_c if rc == 'c' else v_r): B @ v), f'(I - g {tag}) @ v, g={g}')
        F = CyclicBandedFactor(B)
        if F.dense is not None:
            dense_flag.append(f'CyclicBandedFactor dense fallback for {tag} (bw={bw}, n={n})'); continue
        ab = _ab_storage(B, F.bw, F.dtype)
        gbtrf = lapack.get_lapack_funcs(('gbtrf',), (ab,))[0]
        add(f'gbtrf[bw={F.bw},{rc}]', lambda gbtrf=gbtrf, ab=ab, F=F: gbtrf(ab, F.kl, F.ku), f'gbtrf of I - g {tag}, g={g}')
        b = v_c if rc == 'c' else v_r
        add(f'gbtrs[bw={F.bw},{rc}]', lambda F=F, b=b: F._banded_solve(b), f'_banded_solve, g={g}')
        if F.BU is not None:
            s = int(F.S.size)
            add(f'wood_setup[bw={F.bw},s={s},{rc}]', lambda F=F, B=B: _wood_setup(F, B), f'Woodbury setup, g={g}')
            y = F._banded_solve(b)
            add(f'wood_apply[bw={F.bw},s={s},{rc}]', lambda F=F, y=y: y - F.BU @ sla.lu_solve(F.K_lu, y[F.S]), f'Woodbury apply, g={g}')
            ref = F.apply(b); chk = y - F.BU @ sla.lu_solve(F.K_lu, y[F.S])
            if not np.allclose(chk, ref, rtol=0, atol=0): raise AssertionError('wood_apply reconstruction differs from CyclicBandedFactor.apply')

# ------------------------------------------------------------------ phi small work ---------------------------------------------
def si_hessenberg(A_dt, m_max, gamma, rng):
    """(m_max+1) x m_max Hessenberg of shift-and-invert Arnoldi on S = (I - gamma A_dt)^{-1}, with the code's own factor
    (Banded._si_factor) and the two-pass MGS of _SIPhi._arnoldi_si; a breakdown continues with a random orthogonal vector"""
    from ..integrators.linear.banded import Banded
    from ..integrators.base import Counters
    F = Banded(Counters())._si_factor(A_dt, gamma); n = A_dt.shape[0]
    V = np.zeros((n, m_max + 1)); H = np.zeros((m_max + 1, m_max)); v = rng.standard_normal(n); V[:, 0] = v / np.linalg.norm(v)
    for j in range(m_max):
        w = F.apply(V[:, j])
        for _ in range(2):
            for i in range(j + 1):
                hij = float(V[:, i] @ w); H[i, j] += hij; w -= hij * V[:, i]
        hn = float(np.linalg.norm(w)); H[j + 1, j] = hn
        if hn < 1e-12:
            w = rng.standard_normal(n)
            for _ in range(2):
                for i in range(j + 1): w -= float(V[:, i] @ w) * V[:, i]
            hn = float(np.linalg.norm(w))
        V[:, j + 1] = w / hn
    if not np.all(np.isfinite(H)): raise ValueError('si_hessenberg: non-finite Hessenberg')
    return H

# ------------------------------------------------------------------ gmres scalar bookkeeping ----------------------------------
def _gmres_small_fn(j, rng):
    """inner iteration col = j - 1 of scipy gmres: apply the j - 1 past Givens rotations to column col, lartg, S update
    (copied from scipy/sparse/linalg/_isolve/iterative.py, scipy 1.13 / 1.18 identical)"""
    from scipy.linalg import get_lapack_funcs
    restart = max(j, 1); col = j - 1
    h = rng.standard_normal((restart, restart + 1)); givens = np.zeros([restart, 2]); S = np.zeros(restart + 1); S[0] = 1.0
    lartg = get_lapack_funcs('lartg', dtype=h.dtype)
    for k in range(restart):
        c, s, _ = lartg(rng.standard_normal(), rng.standard_normal()); givens[k, :] = [c, s]
    def fn():
        for k in range(col):
            c, s = givens[k, 0], givens[k, 1]
            n0, n1 = h[col, [k, k + 1]]
            h[col, [k, k + 1]] = [c * n0 + s * n1, -s.conj() * n0 + c * n1]
        c, s, mag = lartg(h[col, col], h[col, col + 1])
        givens[col, :] = [c, s]
        h[col, [col, col + 1]] = mag, 0
        tmp = -np.conjugate(s) * S[col]
        S[[col, col + 1]] = [c * S[col], tmp]
        return abs(tmp)
    return fn

# ------------------------------------------------------------------ the benchmark ---------------------------------------------
def _want(key, keys):
    if keys is None: return True
    base = key.split('[', 1)[0]
    return any(key == k or base == k or key.startswith(k) for k in keys)

def measure_prices(family, M, out_root, keys=None, nets=None, featuresets=None, expm_m_max=120, kmax_set=(1, 2, 3, 4),
                   bandwidths=None, gmres_m_max=120, lstsq_m_max=10, dense='auto', state='ref', h=None, protocol=None, seed=0, verbose=False,
                   gmres_m_cap='auto', skip_keys=None, write=True):
    """measure the price table of (family, M); writes DIR/csv/prices_<family>_M<M>.csv + DIR/json/prices_<family>_M<M>.json.
    keys: None = all, else exact keys or prefixes. bandwidths: None = those of L and the banded Jacobian, else an iterable
    (only matching ones are measured). protocol: {'n_warm', 'n_trials', 'min_batch_s'} overrides (tests only).
    gmres_m_cap: 'auto' (n + 1), an int, or None / 0 (no gmres rows beyond gmres_m_max). skip_keys: keys never measured
    (append mode: the keys already in the table). write=False: no table written. Returns (rows, provenance)."""
    proto = dict(n_warm=N_WARM, n_trials=N_TRIALS, min_batch_s=MIN_BATCH_S); proto.update(protocol or {})
    wd = KeyWatchdog(family, M); step = wd.step                    # hang guard: heartbeat + per-key timeout (always on)
    with step('provenance'): fsp = fs_provenance()                  # the FS-touching provenance, ONCE, at the start
    with step('build_problem'): eq = build_problem(family, M)
    fam = eq.family if ':' in family else family
    with step('realistic_state'): u, t, src = realistic_state(eq, state)
    n = int(eq.n); Mi = int(getattr(eq, 'M', n)); h = float(eq.T) / 256.0 if h is None else float(h)
    rng = np.random.default_rng(seed); node = socket.gethostname()
    rows = {}; notes = {}; warnings = {}; dense_flag = []; skip = set(skip_keys or ())
    rng_aug = np.random.default_rng(seed + 7919)                  # inputs of the new keys: the RNG stream of the original keys is unchanged
    def add(key, fn, note='', calls=1):
        """time fn (one untimed call first, so errors surface before timing); calls = primitive calls per fn()"""
        if key in rows or key in skip or not _want(key, keys): return
        with step(key) as info:
            fn()
            r = time_call(fn, **proto)
            for q in ('median_s', 'min_s', 'max_s', 'q25_s', 'q75_s'): r[q] = r[q] / calls
            if not (math.isfinite(r['median_s']) and r['median_s'] > 0): raise ValueError(f'price {key}: non-finite / non-positive {r}')
            r['key'] = key; r['node'] = node; r['warning'] = ''; rows[key] = r; notes[key] = note
            info['tail'] = _key_tail(r)
    s, Integ = _integrator_shim(eq)
    v = rng.standard_normal(n)
    # ---- right-hand sides and tangents
    add('f', lambda: eq.f(u, t), 'problem.f')
    add('f_stiff', lambda: eq.f_stiff(u, t), 'problem.f_stiff')
    if hasattr(eq, 'f_nonstiff'): add('f_nonstiff', lambda: eq.f_nonstiff(u, t), 'problem.f_nonstiff')
    add('f_t', lambda: eq.ft(u, t), 'problem.ft (zeros when autonomous)')
    add('jv', lambda: eq.jvp(u, v, t), 'problem.jvp')
    add('jv_stiff', lambda: eq.jvp_stiff(u, v, t), 'problem.jvp_stiff')
    from ..integrators.sanaa.remainder import ndot_mode, remainder_tangent
    if ndot_mode(eq) == 'stencil':
        fu = eq.f(u, t); add('jrem', lambda: remainder_tangent(eq, u, fu, t), 'remainder.remainder_tangent')
    add('kappa', lambda: Integ._diffusivity(s, u), 'Integrator._diffusivity')
    if hasattr(eq, 'a_face'): add('a_face', lambda: eq.a_face(t), 'eq.a_face')
    if hasattr(eq, 'cond'):
        uc = u[:Mi] if n != Mi else u
        add('cond', lambda: eq.cond(uc), 'eq.cond' + (' (T block)' if n != Mi else ''))
    add('admissible', lambda: eq.admissible(u), 'problem.admissible')
    # ---- L: form, apply
    L = Integ._L(s, u)
    from ..equations.banded_operator import BandedOperator
    from ..equations import operators as op
    banded_L = isinstance(L, BandedOperator)
    add(f'L_form[bw={int(L.bw)}]' if banded_L else f'L_form[dense,n={n}]', lambda: Integ._L(s, u), 'Integrator._L')
    add('L_apply', lambda: Integ._Lv(s, L, v), 'Integrator._Lv (operator form)')
    # ---- Jacobian assembly residual and banded factor pieces
    ops = []
    if banded_L: ops.append((L * h, 'h L'))
    jbw = getattr(eq, 'jac_bw', None)
    if jbw is not None:
        p = op.comb_period(n, jbw); cols = []
        for r in range(p):
            e = np.zeros(n); e[r::p] = 1.0; cols.append(eq.jvp(u, e, t))
        def assemble(cols=cols, jbw=jbw):
            it = iter(cols); return op.banded_jacobian(lambda _e: next(it), n, jbw)
        add(f'jac_assemble[bw={int(jbw)}]', assemble, 'operators.banded_jacobian, precomputed columns')
        J = op.banded_jacobian(lambda e: eq.jvp(u, e, t), n, jbw)
        if not (banded_L and int(J.bw) == int(L.bw)): ops.append((J * h, 'h J'))
        Jd = None
    else:
        Jd = eq.jac(u, t); colsd = [Jd[:, j].copy() for j in range(n)]
        jac_cls = type(eq).jac
        def assemble_dense():
            it = iter(colsd); eq.jvp = lambda *a, **k: next(it)
            try: return jac_cls(eq, u, t)
            finally: del eq.jvp
        if 'jvp' in vars(eq): raise RuntimeError('jac_assemble[dense]: problem instance already overrides jvp')
        add(f'jac_assemble[dense,n={n}]', assemble_dense, 'Equation.jac, precomputed columns')
    for A, tag in ops:
        if bandwidths is not None and int(A.bw) not in set(int(b) for b in bandwidths): continue
        _banded_entries(A, tag, rng, add, notes, dense_flag)
    # ---- operator algebra (imex.py convention) and the EXPRB43 augmented Jacobian (exponential.py, copied build)
    ftn = eq.ft(u, t); na = n + 1
    for A, tag in ops:
        bw = int(A.bw); I_op = BandedOperator.eye(n); cA = A * 0.37
        add(f'op_scale[bw={bw}]', lambda A=A: A * 0.37, f'BandedOperator c * ({tag})')
        add(f'op_add[bw={bw}]', lambda I_op=I_op, cA=cA: I_op + cA, f'I + c {tag} (BandedOperator)')
    if jbw is not None:
        Jn = J
        def aug(Jn=Jn): return Jn.embed(n + 1) + BandedOperator(n + 1, {}, {(i, n): ftn[i] for i in range(n)})
        add(f'aug_build[n={n}]', aug, 'exponential.py EXPRB43 operator augmentation')
        Ja = aug(); wa = rng.standard_normal(na)
        add(f'bmatvec[bw={int(Ja.bw)},r]', lambda Ja=Ja, wa=wa: Ja @ wa, 'augmented Jacobian @ w (only if key new)')
        cJa = Ja * 0.37; Ia = BandedOperator.eye(na)
        add(f'op_scale[bw={int(Ja.bw)}]', lambda Ja=Ja: Ja * 0.37, 'augmented Jacobian c * Ja (only if key new)')
        add(f'op_add[bw={int(Ja.bw)}]', lambda: Ia + cJa, 'I + c Ja augmented (only if key new)')
        # the EXPRB43 factor of the AUGMENTED Jacobian, I - g h Ja: wood_*[bw=B, s=S_J+1] (the f_t column is one more corner
        # column). A zero f_t at this state (autonomous default constructor) -> a structural non-zero column: the settings that
        # augment emit that key, and the Woodbury cost depends on s, not on the values.
        ftc = np.asarray(ftn, dtype=float)
        if not np.any(ftc):
            ftc = 1e-3 * (1.0 + rng_aug.random(n)); notes['aug_structural_ft'] = 'f_t column zero at the state: structural non-zero column used'
        Jas = Jn.embed(n + 1) + BandedOperator(n + 1, {}, {(i, n): ftc[i] for i in range(n)})
        aug_flag = []
        _banded_entries(Jas * h, 'h Ja (augmented)', rng_aug, add, notes, aug_flag)
        if aug_flag:                                   # the augmented factor took the dense fallback: its dense keys at n + 1
            import scipy.linalg as sla
            notes['aug_dense_fallback'] = aug_flag; Jasd = Jas.toarray()
            for g in (G_REAL, G_COMPLEX):
                Ad = np.eye(na, dtype=np.result_type(Jasd, g)) - g * h * Jasd; rc = _rc(Ad.dtype); lu = sla.lu_factor(Ad)
                b = rng_aug.standard_normal(na).astype(Ad.dtype)
                add(f'dense_lu[n={na},{rc}]', lambda Ad=Ad: sla.lu_factor(Ad), f'lu_factor(I - g h Ja) augmented (dense fallback), g={g}')
                add(f'dense_solve[n={na},{rc}]', lambda lu=lu, b=b: sla.lu_solve(lu, b), f'lu_solve augmented (dense fallback), g={g}')
    from ..equations.base import Equation
    if type(eq).jac is not Equation.jac and jbw is None:
        add('jac_analytic', lambda: eq.jac(u, t), 'analytic problem.jac (no tangents)')
    # ---- dense fallback
    if dense == 'on' or (dense == 'auto' and (jbw is None or dense_flag)):
        import scipy.linalg as sla
        if Jd is None: Jd = op.banded_jacobian(lambda e: eq.jvp(u, e, t), n, jbw, dense=True)
        Id = np.eye(n); cJ = Jd * 0.37; vd = rng.standard_normal(n); wa = rng.standard_normal(na)
        add(f'dense_scale[n={n}]', lambda: Jd * 0.37, 'dense c * J')
        add(f'dense_add[n={n}]', lambda: Id + cJ, 'dense I + c J')
        add(f'dense_matvec[n={n}]', lambda: Jd @ vd, 'dense J @ v')
        def aug_d():
            Ja = np.zeros((n + 1, n + 1)); Ja[:n, :n] = Jd; Ja[:n, n] = ftn; return Ja
        add(f'aug_build_dense[n={n}]', aug_d, 'exponential.py EXPRB43 dense augmentation')
        Jad = aug_d(); add(f'dense_matvec[n={na}]', lambda: Jad @ wa, 'augmented dense J @ w')
        Iad = np.eye(na); cJad = Jad * 0.37
        add(f'dense_scale[n={na}]', lambda: Jad * 0.37, 'augmented dense c * Ja')
        add(f'dense_add[n={na}]', lambda: Iad + cJad, 'augmented dense I + c Ja')
        for g in (G_REAL, G_COMPLEX):
            Ad = np.eye(n, dtype=np.result_type(Jd, g)) - g * h * Jd; rc = _rc(Ad.dtype); lu = sla.lu_factor(Ad)
            b = v.astype(Ad.dtype)
            add(f'dense_lu[n={n},{rc}]', lambda Ad=Ad: sla.lu_factor(Ad), f'lu_factor(I - g h J), g={g}')
            add(f'dense_solve[n={n},{rc}]', lambda lu=lu, b=b: sla.lu_solve(lu, b), f'lu_solve, g={g}')
        # the EXPRB43 dense AUGMENTED Jacobian (n + 1: f_t column, zero last row): factor + solve of I - g h Ja
        # (job 1903655: dense_lu[n=M+2] on F5, n = M + 1)
        for g in (G_REAL, G_COMPLEX):
            Ada = np.eye(na, dtype=np.result_type(Jad, g)) - g * h * Jad; rc = _rc(Ada.dtype); lua = sla.lu_factor(Ada)
            ba = rng_aug.standard_normal(na).astype(Ada.dtype)
            add(f'dense_lu[n={na},{rc}]', lambda Ada=Ada: sla.lu_factor(Ada), f'lu_factor(I - g h Ja) dense augmented, g={g}')
            add(f'dense_solve[n={na},{rc}]', lambda lua=lua, ba=ba: sla.lu_solve(lua, ba), f'lu_solve dense augmented, g={g}')
    # ---- vector ops, transforms
    for N in sorted({n, n + 1, Mi}):
        V1 = rng.standard_normal(N); w = rng.standard_normal(N); x = rng.standard_normal(N)
        yc = rng.standard_normal(N) + 1j * rng.standard_normal(N); bc = 0.3 + 0.2j; out = np.zeros(N); hs = 1e-9; hn = 1.7
        def _axpy(w=w, V1=V1):
            w -= hs * V1
        add(f'dot[n={N}]', lambda V1=V1, w=w: float(V1 @ w), 'float(V @ w)')
        add(f'axpy[n={N}]', _axpy, 'w -= h * v')
        add(f'caxpy[n={N}]', lambda out=out, yc=yc: out + 2 * np.real(bc * yc), 'out + 2 * np.real(b * y)')
        add(f'norm[n={N}]', lambda w=w: np.linalg.norm(w), 'np.linalg.norm(w)')
        add(f'scale[n={N}]', lambda w=w: w / hn, 'w / hn')
        add(f'vop[n={N}]', lambda x=x: np.abs(x), 'np.abs(x)')
        add(f'fft[n={N}]', lambda x=x, yc=yc: (np.fft.fft(x), np.fft.ifft(yc)), 'np.fft.fft + np.fft.ifft, per transform', calls=2)
        add(f'rfft[n={N}]', lambda x=x: np.fft.rfft(x), 'np.fft.rfft(x)')
    # ---- Anderson mixing least squares (rhem3.py: np.linalg.lstsq(np.array(AR).T, r_k, rcond=None), n x m)
    for m in range(1, int(lstsq_m_max) + 1):
        ARm = rng.standard_normal((m, n)); rk = rng.standard_normal(n)
        add(f'lstsq[n={n},m={m}]', lambda ARm=ARm, rk=rk: np.linalg.lstsq(ARm.T, rk, rcond=None)[0], 'np.linalg.lstsq on n x m')
    # ---- phi small work
    if banded_L and (keys is None or any(str(k).startswith('expm_phi') for k in keys)):
        from ..integrators.linear.solvers import _augmented_phi, _SIPhi
        gamma = _SIPhi.phi_gamma; m_max = int(min(expm_m_max, n))
        with step('si_hessenberg'): H = si_hessenberg(L * h, m_max, gamma, rng)
        for m in range(1, m_max + 1):
            Hm = H[:m, :m].copy()
            for k in kmax_set:
                def phi_small(Hm=Hm, m=m, k=int(k)):
                    Am = (np.eye(m) - np.linalg.inv(Hm)) / gamma; return _augmented_phi(Am, k)
                add(f'expm_phi[m={m},k={int(k)}]', phi_small, 'inv(H_m) + _augmented_phi')
    # ---- gmres bookkeeping
    for j in range(1, int(gmres_m_max) + 1):
        if _want(f'gmres_small[m={j}]', keys): add(f'gmres_small[m={j}]', _gmres_small_fn(j, rng), 'scipy gmres Givens block')
    cap = (max(n, Mi) + 1) if gmres_m_cap == 'auto' else int(gmres_m_cap or 0)
    gmres_fit = _gmres_beyond(int(gmres_m_max), cap, keys, skip, rows, notes, node, proto, seed, verbose, wd=wd) if cap > int(gmres_m_max) else None
    if gmres_fit and gmres_fit.get('warning'): warnings['gmres_fit'] = gmres_fit['warning']
    # ---- networks (torch single thread when torch is in use)
    for name, (fwd, xin) in (nets or {}).items():
        if 'torch' in sys.modules:
            import torch; torch.set_num_threads(1)
        add(f'nn[{name}]', lambda fwd=fwd, xin=xin: fwd(xin), 'net forward')
    # ---- feature residuals
    for name, (build, args, inner) in (featuresets or {}).items():
        key = f'feat[{name}]'
        if not _want(key, keys) or key in rows: continue
        miss = [k for k in inner if k not in rows]
        if miss: raise ValueError(f'{key}: inner keys not priced: {miss}')
        with step(key) as info:
            build(*args); r = time_call(lambda: build(*args), **proto)
            inner_s = sum(float(c) * rows[k]['median_s'] for k, c in inner.items())
            warn = ''
            for q in ('median_s', 'min_s', 'max_s', 'q25_s', 'q75_s'):
                r[q] = r[q] - inner_s
            if r['median_s'] < 0: warn = f'negative residual {r["median_s"]:.3e} s clipped to 0'
            for q in ('median_s', 'min_s', 'max_s', 'q25_s', 'q75_s'): r[q] = max(r[q], 0.0)
            if not all(math.isfinite(r[q]) for q in ('median_s', 'min_s', 'max_s')): raise ValueError(f'{key}: non-finite residual')
            r.update(key=key, node=node, warning=warn); rows[key] = r; notes[key] = f'build - inner {dict(inner)}'
            if warn: warnings[key] = warn
            info['tail'] = _key_tail(r)
    prov = provenance(dict(family=fam, M=Mi, n=n, state=src, t_state=t, h=h, g_real=G_REAL, g_complex=str(G_COMPLEX),
                           protocol=proto, expm_m_max=int(expm_m_max), kmax_set=[int(k) for k in kmax_set],
                           gmres_m_max=int(gmres_m_max), gmres_m_cap=cap, gmres_fit=gmres_fit, dense=dense, dense_fallback=dense_flag,
                           notes=notes, warnings=warnings, spec=family), fs=fsp)            # no filesystem access at the end
    if write:
        with step('write_table'): write_table(rows, prov, fam, Mi, out_root)
    return rows, prov

def _gmres_beyond(m_max, cap, keys, skip, rows, notes, node, proto, seed, verbose=False, wd=None):
    """gmres_small[m] for m in (m_max, cap]: fresh anchors (every GMRES_ANCHOR_STEP from m_max // 2, plus m_max and the cap)
    timed with the shared protocol, a least-squares fit a + b m on them (O(m): m - 1 Givens rotations), anchors > m_max
    written as measured rows, every other m priced by the fit with an 'extrapolated: ...' warning. Returns the fit record."""
    want = [m for m in range(m_max + 1, cap + 1) if f'gmres_small[m={m}]' not in skip and f'gmres_small[m={m}]' not in rows
            and _want(f'gmres_small[m={m}]', keys)]
    if not want: return None
    wd = wd or KeyWatchdog('?', 0, timeout_s=0)
    lo = max(1, m_max // 2)
    anchors = sorted((set(range(lo, cap + 1, GMRES_ANCHOR_STEP)) | {cap, max(m_max, 1)}))
    rng = np.random.default_rng(seed + 104729); meas = {}
    for m in anchors:
        with wd.step(f'gmres_small[m={m}]') as info:                 # each fit anchor: heartbeat + per-key timeout
            fn = _gmres_small_fn(m, rng); fn(); meas[m] = time_call(fn, **proto)
            info['tail'] = _key_tail(meas[m]) + '  (fit anchor)'
    ms = np.array(anchors, dtype=float); ys = np.array([meas[m]['median_s'] for m in anchors])
    (a, b), *_ = np.linalg.lstsq(np.vstack([np.ones_like(ms), ms]).T, ys, rcond=None)
    rel = float(np.max(np.abs(a + b * ms - ys) / ys))
    if not (math.isfinite(a) and math.isfinite(b)) or b <= 0: raise ValueError(f'gmres_small fit: non-positive slope b={b} (a={a}) on anchors {anchors}')
    tk = f'gmres_small[m={m_max}]'
    ratio = float(meas[m_max]['median_s'] / rows[tk]['median_s']) if (m_max in meas and tk in rows) else None
    rec = dict(rule='least-squares a + b m on fresh anchors (the O(m) Givens scaling)', a=float(a), b=float(b), anchors=anchors,
               anchor_step=GMRES_ANCHOR_STEP, max_rel_resid=rel, m_measured_max=m_max, cap=cap,
               anchor_at_m_max_over_table=ratio, n_extrapolated=0, n_anchor_rows=0)
    if rel > 0.5: rec['warning'] = f'gmres_small fit max relative residual {rel:.2f} > 0.5'
    tag = (f'{EXTRAP_TAG}: linear fit a + b m (a={a:.3e} s, b={b:.3e} s) over {len(anchors)} measured anchors m in '
           f'[{anchors[0]}, {anchors[-1]}], max rel resid {rel:.2f}')
    for m in want:
        key = f'gmres_small[m={m}]'
        if m in meas:
            r = dict(meas[m]); r.update(key=key, node=node, warning=''); rows[key] = r; notes[key] = 'scipy gmres Givens block (fit anchor)'
            rec['n_anchor_rows'] += 1
        else:
            v = float(a + b * m)
            if not (math.isfinite(v) and v > 0): raise ValueError(f'{key}: fit price {v} not > 0')
            rows[key] = dict(key=key, median_s=v, min_s=v, max_s=v, q25_s=v, q75_s=v, K_per_batch=0, n_trials=0, n_warm=0, node=node, warning=tag)
            notes[key] = EXTRAP_TAG; rec['n_extrapolated'] += 1
    print(f"{wd.prefix}gmres_small[m={m_max + 1}..{cap}] fit-priced: {rec['n_extrapolated']} extrapolated rows, "
          f"{rec['n_anchor_rows']} anchor rows measured (a={a:.3e} s, b={b:.3e} s per m, max rel resid {rel:.2f})", flush=True)
    return rec

_FS_PROV = None

def fs_provenance():
    """the filesystem-touching provenance fields, computed ONCE per process and cached: git_hash (instrument.git_hash:
    DEPLOYED_COMMIT.txt / git), scipy version, torch version (sys.modules first; importlib.metadata, which scans every
    sys.path entry, only as a fallback). measure_prices calls it at its START under the watchdog (phase provenance)."""
    global _FS_PROV
    if _FS_PROV is None:
        from .instrument import git_hash
        import scipy
        tv = getattr(sys.modules.get('torch'), '__version__', None)
        if tv is None:
            try:
                import importlib.metadata as md; tv = md.version('torch')
            except Exception: tv = ''
        _FS_PROV = dict(git_hash=git_hash(), scipy=scipy.__version__, torch=str(tv))
    return dict(_FS_PROV)

def provenance(extra, fs=None):
    """provenance fields + extra; fs = fs_provenance() computed earlier (then no filesystem access here)"""
    fs = fs_provenance() if fs is None else fs
    d = dict(git_hash=fs['git_hash'], node=socket.gethostname(), python=platform.python_version(), numpy=np.__version__,
             scipy=fs['scipy'], torch=fs['torch'], threads={v: os.environ.get(v, '') for v in THREAD_VARS},
             torch_threads=(sys.modules['torch'].get_num_threads() if 'torch' in sys.modules else None),
             time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    d.update(extra); return d

def _atomic_write(path, write):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w', newline='') as fh: write(fh)
    os.replace(tmp, path)

def write_table(rows, prov, family, M, out_root):
    for r in rows.values():
        for q in ('median_s', 'min_s', 'max_s', 'q25_s', 'q75_s'):
            if not math.isfinite(r[q]) or r[q] < 0: raise ValueError(f'write_table: {r["key"]} {q} = {r[q]}')
        if not (r['min_s'] <= r['median_s'] <= r['max_s']): raise ValueError(f'write_table: {r["key"]} median outside [min, max]')
    csvp = os.path.join(out_root, 'csv', f'prices_{family}_M{int(M)}.csv')
    jsp = os.path.join(out_root, 'json', f'prices_{family}_M{int(M)}.json')
    def wcsv(fh):
        w = csv.DictWriter(fh, fieldnames=list(COLUMNS)); w.writeheader()
        for k in rows: w.writerow({c: (repr(rows[k][c]) if isinstance(rows[k][c], float) else rows[k][c]) for c in COLUMNS})
    _atomic_write(csvp, wcsv)
    _atomic_write(jsp, lambda fh: json.dump(dict(provenance=prov, csv=os.path.basename(csvp), n_keys=len(rows)), fh, indent=1, default=str))
    return csvp, jsp

# ------------------------------------------------------------------ append mode (cost lane fix, 21 Oct) ---------------------
# job 1903655: 38 comparator pairs failed with PricingError (augmented wood_* s = S_J + 1, dense augmented dense_lu[n = n + 1],
# gmres_small m > 1000). The shared tables are read by running jobs (v3 fullT): keys are only ADDED, the old bytes stay.
APPEND_FIX_KEYS = ('wood_setup', 'wood_apply', 'dense_lu', 'dense_solve', 'gmres_small')

def _csv_paths(root, family, M):
    return (os.path.join(root, 'csv', f'prices_{family}_M{int(M)}.csv'), os.path.join(root, 'json', f'prices_{family}_M{int(M)}.json'))

def _sha256_bytes(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()

def _atomic_write_bytes(path, blob):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'wb') as fh: fh.write(blob)
    os.replace(tmp, path)

def table_plan(family, M, root):
    """the protocol an append inherits from the existing table: dict(state, h, gmres_m_max, dense, spec, expm_m_max, kmax_set,
    have=[keys]); FileNotFoundError on a missing table, ValueError on an inconsistent one"""
    csvp, jsp = _csv_paths(root, family, M)
    if not os.path.isfile(csvp): raise FileNotFoundError(f'append_missing: no table {csvp} (append needs an existing table)')
    with open(csvp, newline='') as fh: rd = list(csv.DictReader(fh)); cols = tuple(rd[0].keys()) if rd else ()
    if cols and cols != COLUMNS: raise ValueError(f'append_missing: {csvp} columns {cols} != {COLUMNS}')
    have = [r['key'] for r in rd]
    if len(set(have)) != len(have): raise ValueError(f'append_missing: duplicate keys already in {csvp}')
    if not os.path.isfile(jsp): raise FileNotFoundError(f'append_missing: no json {jsp}: the table protocol (state, h, gmres_m_max) cannot be inherited')
    with open(jsp) as fh: doc = json.load(fh)
    pv = doc.get('provenance') or {}
    if 'h' not in pv or 'state' not in pv: raise ValueError(f'append_missing: {jsp} provenance lacks state / h: protocol cannot be inherited')
    gm = sorted(int(k[len('gmres_small[m='):-1]) for k in have if k.startswith('gmres_small[m='))
    gmax = 0
    while gmax < len(gm) and gm[gmax] == gmax + 1: gmax += 1          # the contiguous measured range 1..gmax
    gmres_m_max = int(pv.get('gmres_m_max', gmax))
    if gmax < gmres_m_max: raise ValueError(f'append_missing: {csvp}: gmres_small rows 1..{gmax} contiguous, json says gmres_m_max {gmres_m_max}')
    dense = pv.get('dense', 'auto'); dense = dense if dense in ('auto', 'on', 'off') else 'auto'
    h = pv.get('h')
    return dict(state='u0' if str(pv.get('state', 'u0')) == 'u0' else 'ref', h=None if h is None else float(h), gmres_m_max=gmres_m_max,
                dense=dense, spec=pv.get('spec', family), expm_m_max=int(pv.get('expm_m_max', 120)),
                kmax_set=tuple(int(k) for k in pv.get('kmax_set', (1, 2, 3, 4))), have=have, csv=csvp, json=jsp, doc=doc)

def append_missing(family, M, root, keys=APPEND_FIX_KEYS, reason='', protocol=None, verbose=False, gmres_m_cap='auto'):
    """measure the keys (exact keys / prefixes) ABSENT from the existing table <root>/csv/prices_<family>_M<M>.csv and APPEND
    them: the old csv bytes are kept verbatim (verified after the write: the new file starts with them, sha256 recorded),
    duplicates refused, the json gets an 'appended' entry. The table's protocol (state, h, gmres_m_max, dense) is inherited
    from its json (table_plan). Returns dict(added, extrapolated, old_sha256, new_sha256, gmres_fit)."""
    pl = table_plan(family, M, root); csvp, jsp, have, doc = pl['csv'], pl['json'], pl['have'], pl['doc']
    with open(csvp, 'rb') as fh: old = fh.read()
    old_sha = _sha256_bytes(old); text = old.decode('utf-8'); eol = '\r\n' if '\r\n' in text else '\n'
    if not old.endswith(eol.encode()): raise ValueError(f'append_missing: {csvp} does not end with a line terminator')
    rows, prov = measure_prices(pl['spec'], M, root, keys=list(keys), state=pl['state'], h=pl['h'], gmres_m_max=pl['gmres_m_max'],
                                dense=pl['dense'], protocol=protocol, expm_m_max=pl['expm_m_max'], kmax_set=pl['kmax_set'],
                                gmres_m_cap=gmres_m_cap, skip_keys=set(have), write=False, verbose=verbose)
    hs = set(have); new = [k for k in rows if k not in hs]
    fit = prov.get('gmres_fit')
    if not new: return dict(added=[], extrapolated=[], old_sha256=old_sha, new_sha256=old_sha, gmres_fit=fit)
    for k in new:
        r = rows[k]
        for q in ('median_s', 'min_s', 'max_s', 'q25_s', 'q75_s'):
            if not math.isfinite(r[q]) or r[q] < 0: raise ValueError(f'append_missing: {k} {q} = {r[q]}')
        if not (r['min_s'] <= r['median_s'] <= r['max_s']): raise ValueError(f'append_missing: {k} median outside [min, max]')
    import io
    buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=list(COLUMNS), lineterminator=eol)
    for k in new: w.writerow({c: (repr(rows[k][c]) if isinstance(rows[k][c], float) else rows[k][c]) for c in COLUMNS})
    blob = old + buf.getvalue().encode('utf-8')
    with KeyWatchdog(family, M).step('append_write'):                # hang guard: the shared-table write (heartbeat + timeout)
        with open(csvp, 'rb') as fh:
            if fh.read() != old: raise RuntimeError(f'append_missing: {csvp} changed during the measurement (another writer): nothing written')
        _atomic_write_bytes(csvp, blob)
        with open(csvp, 'rb') as fh: chk = fh.read()
        if _sha256_bytes(chk[:len(old)]) != old_sha: raise AssertionError(f'append_missing: {csvp}: old rows changed after the write')
        from .ledger import load_prices
        tname = os.path.basename(csvp)[len('prices_'):-len(f'_M{int(M)}.csv')]
        tab = load_prices(tname, int(M), root)                                  # duplicates / non-finite -> error
        for k in have:
            if k not in tab: raise AssertionError(f'append_missing: old key {k} lost')
        tk = f"gmres_small[m={pl['gmres_m_max']}]"
        if fit and tk in tab and fit.get('a') is not None:              # consistency: the fit at the measured edge vs the old table row
            fit['fit_at_m_max_over_table'] = float((fit['a'] + fit['b'] * pl['gmres_m_max']) / tab[tk])
        extrap = [k for k in new if str(rows[k].get('warning', '')).startswith(EXTRAP_TAG)]
        new_sha = _sha256_bytes(chk)
        entry = dict(reason=reason, keys=new, n_added=len(new), extrapolated=extrap, n_extrapolated=len(extrap), old_csv_sha256=old_sha,
                     old_csv_bytes=len(old), new_csv_sha256=new_sha, n_keys_before=len(have), n_keys_after=len(have) + len(new),
                     inherited={k: pl[k] for k in ('state', 'h', 'gmres_m_max', 'dense', 'spec')}, gmres_fit=fit,
                     provenance={k: v for k, v in prov.items() if k != 'notes'}, notes={k: prov['notes'].get(k, '') for k in new})
        doc.setdefault('appended', []).append(entry)
        _atomic_write(jsp, lambda fh: json.dump(doc, fh, indent=1, default=str))
    if verbose: print(f'append {family} M={M}: +{len(new)} keys ({len(extrap)} extrapolated); old sha256 {old_sha[:12]} kept; new {new_sha[:12]}', flush=True)
    return dict(added=new, extrapolated=extrap, old_sha256=old_sha, new_sha256=new_sha, gmres_fit=fit)

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python -m HighOrderIntegration.benchmark.prices', description=__doc__.split('\n')[0])
    ap.add_argument('--family', required=True); ap.add_argument('--M', type=int, required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--keys', nargs='*', default=None); ap.add_argument('--expm-m-max', type=int, default=120)
    ap.add_argument('--kmax', type=int, nargs='*', default=[1, 2, 3, 4]); ap.add_argument('--gmres-m-max', type=int, default=120)
    ap.add_argument('--bandwidths', type=int, nargs='*', default=None)
    ap.add_argument('--dense', choices=('auto', 'on', 'off'), default='auto'); ap.add_argument('--state', choices=('ref', 'u0'), default='ref')
    ap.add_argument('--h', type=float, default=None); ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--gmres-m-cap', default='auto', help="gmres_small beyond --gmres-m-max up to this m by the anchor fit ('auto' = n + 1, 0 = none)")
    ap.add_argument('--append', action='store_true', help='append mode: only keys absent from the existing table (default keys: '
                    + ' '.join(APPEND_FIX_KEYS) + '); old rows kept byte for byte; protocol inherited from the json')
    ap.add_argument('--reason', default='', help='append mode: provenance note')
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    cap = a.gmres_m_cap if a.gmres_m_cap == 'auto' else int(a.gmres_m_cap)
    if a.append:
        r = append_missing(a.family, a.M, a.out, keys=tuple(a.keys) if a.keys else APPEND_FIX_KEYS, reason=a.reason, verbose=not a.quiet, gmres_m_cap=cap)
        print(f"prices --append {a.family} M={a.M}: +{len(r['added'])} keys ({len(r['extrapolated'])} extrapolated), "
              f"{time.perf_counter() - t0:.1f} s, old sha256 {r['old_sha256']} kept, new {r['new_sha256']}", flush=True)
        return
    rows, prov = measure_prices(a.family, a.M, a.out, keys=a.keys, expm_m_max=a.expm_m_max, kmax_set=tuple(a.kmax),
                                bandwidths=a.bandwidths, gmres_m_max=a.gmres_m_max, dense=a.dense, state=a.state, h=a.h, verbose=not a.quiet,
                                gmres_m_cap=cap)
    print(f'prices: {len(rows)} keys, {time.perf_counter() - t0:.1f} s, node {prov["node"]}, git {prov["git_hash"]}', flush=True)

if __name__ == '__main__': main()
