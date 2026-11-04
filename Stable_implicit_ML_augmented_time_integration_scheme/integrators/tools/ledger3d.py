"""integrators.tools.ledger3d -- the cost ledger of the 3-D lane: exact integer counts of every priced primitive per
(component, key), the price side (load_prices, price_run, coverage) and the GPU timing hooks.

The counting side is the 1-D ledger (HighOrderIntegration benchmark/ledger.py, Ledger API v1, 21 Oct) with the same API
and semantics, statement for statement: charge(key, k) adds k to counts[(component, key)], component = the innermost open
component (default 'main'); an ATOMIC call charges its key once and suppresses every nested charge until it exits (its
measured price already contains them); with no active ledger every module-level helper is a no-op.  Counting never
touches the numerics.

3-D keys (the 1-D names where one exists):
  f  jv  hv  L_apply  L_form[3d]  admissible  kappa  speed     one call each (atomic)
  solve_r  solve_c                                            one shifted solve (I - g dt L) w = v (atomic; real /
                                                              complex shift): priced as the PER-SOLVE OVERHEAD only
  gmres_it_r gmres_it_c                                       one GMRES iteration inside a solve (one V-cycle + one
                                                              operator application + its orthogonalisation): PRICED, the
                                                              measured count of the run enters the cost exactly
  solve_setup_r solve_setup_c                                 the set-up of a new (shift, dt) on a new L (the Jacobi
                                                              diagonal of the multigrid): PRICED, charged when it happens
  vcycle_r vcycle_c                                           INFORMATIONAL (= the GMRES iterations, one V-cycle each):
                                                              never priced (no double pricing)
  (gmres_it_* and solve_setup_* are INNER_KEYS: counted with info() even inside the atomic solve call, and priced)
  <kind>[n=<n>]   kind in axpy scale norm dot vop             length-n vector operations (n = number of float64 entries)
  rfft3[N=<N>]                                                one real 3-D FFT of an N^3 field
  feat[<builder>]  nn[<name>]                                 a feature build (residual of its inner charges) / a net forward
Components: main, start, pred, pass, newton, gmres, einv, est, feat.

GPU timing rules (plan section 5.4): every timer stops after jax.block_until_ready on the output (SyncTimer); compile time is
measured apart (compile_seconds) and never enters a wall; retraces are counted (RetraceCounter) and a retrace during a timed
run is a defect.  Pure python at import (jax imported lazily, only when an array is a jax array).
"""
import csv
import math
import os
import time
import zlib
from contextlib import contextmanager

MAIN = 'main'
COMPONENTS = ('main', 'start', 'pred', 'pass', 'newton', 'gmres', 'einv', 'est', 'feat')
GMRES_BOOKKEEPING_PREFIXES = ('dot[', 'axpy[', 'caxpy[', 'norm[', 'scale[', 'gmres_small[')
INFO_KEYS = ('vcycle_r', 'vcycle_c', 'vcycle_pair_r', 'vcycle_pair_c',   # informational, never priced (pair: per system)
             'warm_resid_r', 'warm_resid_c')             # warm start: the guess's residual b - A x0 (one operator
#                                                          application per tried guess); its PRICED charge is one extra
#                                                          gmres_it_<kind> (rhem3.solve: an upper bound, an iteration also
#                                                          holds a V-cycle), this key keeps the exact count
INNER_KEYS = ('gmres_it_r', 'gmres_it_c', 'solve_setup_r', 'solve_setup_c',   # inside a solve, PRICED
              'gmres_it_pair')    # beat_ark3_night: one lockstep iteration of the fused real + complex solve (rhs/
#                                   pair_solve.py), priced at the job's measured pair / complex iteration ratio
VECTOR_KINDS = ('axpy', 'scale', 'norm', 'dot', 'vop', 'caxpy')


class Ledger:
    __slots__ = ('counts', '_comp', '_supp', '_sticky')

    def __init__(self):
        self.counts = {}          # {(comp, key): int}
        self._comp = [MAIN]
        self._supp = 0
        self._sticky = []

    def charge(self, key, k=1):
        if self._supp:
            return
        if type(k) is not int:
            if isinstance(k, bool) or not float(k).is_integer():
                raise ValueError('ledger.charge(%r): non-integer count %r' % (key, k))
            k = int(k)
        if k < 0:
            raise ValueError('ledger.charge(%r): negative count %d' % (key, k))
        ck = (self._comp[-1], key)
        c = self.counts
        c[ck] = c.get(ck, 0) + k

    def info(self, key, k=1):
        """a count recorded even inside an atomic call (it describes the inside of that call): INFO_KEYS (never priced)
        or INNER_KEYS (priced: the solve's iterations and set-ups, the solve key itself is its overhead only)"""
        assert key in INFO_KEYS or key in INNER_KEYS, key
        k = int(k)
        if k < 0:
            raise ValueError('ledger.info(%r): negative count %d' % (key, k))
        ck = (self._comp[-1], key)
        self.counts[ck] = self.counts.get(ck, 0) + k

    @contextmanager
    def component(self, name, sticky=False):
        """charges inside go to `name` (the innermost component wins), EXCEPT inside a sticky component: there every
        nested component() keeps the sticky name, so ALL work of that block (its solves' 'einv', its passes' 'pass', ...)
        is charged to it.  Sticky: 'start' (the start ramp) and 'refresh' (a slow-pass L refresh of a main step), so
        C_start and C_refresh are exact from the ledger (the 1-D main_plots_v3_adjusted had to deduce their nested parts)"""
        if self._sticky:
            name = self._sticky[-1]
        self._comp.append(name)
        if sticky:
            self._sticky.append(name)
        try:
            yield self
        finally:
            self._comp.pop()
            if sticky:
                self._sticky.pop()

    @contextmanager
    def atomic(self, key):
        self.charge(key, 1)
        self._supp += 1
        try:
            yield self
        finally:
            self._supp -= 1

    @contextmanager
    def suppress(self):
        """suppress nested charges WITHOUT charging (for an atomic call whose key is only known after it returns)"""
        self._supp += 1
        try:
            yield self
        finally:
            self._supp -= 1

    def snapshot(self):
        return dict(self.counts)

    def relabel(self, snap, src, dst):
        """move every count charged to component src since snapshot snap to component dst (same keys, same totals)"""
        for (c, k), n in list(self.counts.items()):
            if c != src:
                continue
            d = n - snap.get((c, k), 0)
            if d > 0:
                self.counts[(c, k)] = n - d
                self.counts[(dst, k)] = self.counts.get((dst, k), 0) + d
                if self.counts[(c, k)] == 0:
                    del self.counts[(c, k)]

    def diff(self, snap):
        """counts since snapshot snap ({(comp, key): n}, zero entries dropped)"""
        out = {}
        for ck, n in self.counts.items():
            d = n - snap.get(ck, 0)
            if d:
                out[ck] = d
        return out

    def totals_by_key(self, counts=None):
        out = {}
        for (_, key), n in (self.counts if counts is None else counts).items():
            out[key] = out.get(key, 0) + n
        return out

    def totals_by_comp(self):
        out = {}
        for (comp, key), n in self.counts.items():
            d = out.setdefault(comp, {})
            d[key] = d.get(key, 0) + n
        return out

    def __repr__(self):
        return 'Ledger(%r)' % (self.totals_by_key(),)


def charge_solve_inner(led, kind, rec, fresh_setup):
    """the PRICED inner counts of one shifted solve (kind 'r' | 'c'): its GMRES iterations (one V-cycle each; a fixed-cycle
    solve counts its stationary cycles as iterations), the set-up of a new (shift, dt) when it happened, and the
    informational V-cycle count.  rec: the adapter's per-solve record (prob.solves[-1]) or None (no record: nothing)"""
    if fresh_setup:
        led.info("solve_setup_" + kind, 1)
    if rec is None:
        return
    its = int(rec.get("vcycles") or 0)
    led.info("gmres_it_" + kind, its)
    led.info("vcycle_" + kind, its)


def setup_is_fresh(L, g, dt):
    """True when L (rhs/jaxfluids_heat.L3D) has not yet set up the shift g at dt: its cache L.dS keyed (complex(g),
    float(dt)) (read only; an adapter without that cache never charges a set-up)"""
    dS = getattr(L, "dS", None)
    return isinstance(dS, dict) and (complex(g), float(dt)) not in dS


# ---- module-level active ledger (low-level code with no handle) ----
_ACTIVE = [None]


def active():
    return _ACTIVE[0]


@contextmanager
def activate(ledger):
    prev = _ACTIVE[0]
    _ACTIVE[0] = ledger
    try:
        yield ledger
    finally:
        _ACTIVE[0] = prev


def charge(key, k=1):
    L = _ACTIVE[0]
    if L is not None:
        L.charge(key, k)


@contextmanager
def _null():
    yield None


def component(name, sticky=False):
    L = _ACTIVE[0]
    return _null() if L is None else L.component(name, sticky=sticky)


def atomic(key):
    L = _ACTIVE[0]
    return _null() if L is None else L.atomic(key)


def suppress():
    L = _ACTIVE[0]
    return _null() if L is None else L.suppress()


# ---- canonical keys shared by the counting side and the price benchmark ----
def vkey(kind, n):
    """the key of one length-n vector operation"""
    assert kind in VECTOR_KINDS, kind
    return '%s[n=%d]' % (kind, int(n))


def fft_key(N):
    return 'rfft3[N=%d]' % int(N)


_NET_KEYS = {}


def net_key(net):
    """nn[<name>]: net.meta['name'] (3-D nets), else net.name, else class name + crc32 of the parameter shapes (1-D rule);
    cached per object"""
    i = id(net)
    k = _NET_KEYS.get(i)
    if k is not None and k[0] is net:
        return k[1]
    meta = getattr(net, 'meta', None)
    name = meta.get('name') if isinstance(meta, dict) else None
    if not isinstance(name, str) or not name:
        name = getattr(net, 'name', None)
    if not isinstance(name, str) or not name:
        shapes = None
        try:
            if hasattr(net, 'params') and callable(net.params):
                shapes = [tuple(getattr(p, 'shape', ())) for p in net.params()]
        except Exception:                                # noqa: BLE001
            shapes = None
        name = type(net).__name__ + ('' if not shapes else ':%08x' % zlib.crc32(repr(shapes).encode()))
    key = 'nn[%s]' % name
    _NET_KEYS[i] = (net, key)
    return key


_LAMBDA_KEYS = {}


def feat_key(fn):
    """feat[<set>]: fn.__name__, or for a lambda the name of the first global / closure variable its body loads (the
    builder it calls); cached per code object (the 1-D rule)"""
    name = getattr(fn, '__name__', None) or type(fn).__name__
    if name == '<lambda>':
        co = getattr(fn, '__code__', None)
        if co is not None:
            k = _LAMBDA_KEYS.get(co)
            if k is None:
                import dis
                k = next((ins.argval for ins in dis.get_instructions(co)
                          if ins.opname in ('LOAD_GLOBAL', 'LOAD_DEREF', 'LOAD_NAME')), name)
                k = k if isinstance(k, str) else name
                _LAMBDA_KEYS[co] = k
            name = k
    return 'feat[%s]' % name


# ---- price side ----
def price_table_path(root, case, N, gpu, group=None):
    """<root>/<group or case>/N<N>/csv/prices3d_<case>_N<N>_<gpu>.csv: one table per (case, resolution, GPU model).
    The folder rule <what>/<campaign>/<sub>: root = .../prices/<campaign>, sub = <case>/N<size>/{csv, json}; group puts
    a table under another case's folder (the scaling tables <case>_scaling sit under <case>/N<size>)."""
    g = ''.join(c if c.isalnum() else '_' for c in str(gpu))
    return os.path.join(root, str(group or case), 'N%d' % int(N), 'csv', 'prices3d_%s_N%d_%s.csv' % (case, int(N), g))


def price_json_path(csv_path):
    """the json beside a price table: <...>/N<N>/csv/<name>.csv -> <...>/N<N>/json/<name>.json"""
    d, b = os.path.split(csv_path)
    return os.path.join(os.path.dirname(d), 'json', os.path.splitext(b)[0] + '.json')


def load_prices(path):
    """{key: median_s} from a price table (columns key, median_s, ...; the 1-D format); fails loudly on a missing file /
    non-finite / duplicate price"""
    if not os.path.isfile(path):
        raise FileNotFoundError('price table missing: %s' % path)
    out = {}
    with open(path, newline='') as fh:
        for r in csv.DictReader(fh):
            k = r['key']
            v = float(r['median_s'])
            if not math.isfinite(v) or v < 0:
                raise ValueError('price table %s: non-finite/negative price for key %r: %r' % (path, k, v))
            if k in out:
                raise ValueError('price table %s: duplicate key %r' % (path, k))
            out[k] = v
    return out


def _counts_by_comp(ledger_counts):
    if isinstance(ledger_counts, Ledger):
        ledger_counts = ledger_counts.counts
    out = {}
    for ck, n in ledger_counts.items():
        comp, key = ck if isinstance(ck, tuple) else (MAIN, ck)
        out[(comp, key)] = n
    return out


def price_run(ledger_counts, prices):
    """the 1-D price_run: T_model = sum n_k pi_k (s), Cmeas = T_model / pi_f, T_/C_<comp> per component,
    C_gmres_bookkeeping, n_<key>.  INFO_KEYS are reported as n_<key> and never priced.  ValueError naming the key on an
    unpriced key or a non-finite count / price."""
    if 'f' not in prices:
        raise ValueError("price_run: price table has no key 'f' (the f-equivalent unit)")
    pf = float(prices['f'])
    if not math.isfinite(pf) or pf <= 0:
        raise ValueError("price_run: price of key 'f' must be finite and > 0, got %r" % pf)
    cnt = _counts_by_comp(ledger_counts)
    T = 0.0
    Tc = {}
    Tgb = 0.0
    nk = {}
    for (comp, key), n in sorted(cnt.items()):
        try:
            nf_ = float(n)
        except (TypeError, ValueError):
            raise ValueError('price_run: non-numeric count for key %r (component %r): %r' % (key, comp, n))
        if not math.isfinite(nf_) or nf_ < 0:
            raise ValueError('price_run: non-finite/negative count for key %r (component %r): %r' % (key, comp, n))
        nk[key] = nk.get(key, 0) + n
        if key in INFO_KEYS:
            continue
        if key not in prices:
            raise ValueError('price_run: no price for counted key %r (component %r, count %r)' % (key, comp, n))
        pk = float(prices[key])
        if not math.isfinite(pk) or pk < 0:
            raise ValueError('price_run: non-finite/negative price for key %r: %r' % (key, prices[key]))
        t = nf_ * pk
        T += t
        Tc[comp] = Tc.get(comp, 0.0) + t
        if comp == 'gmres' and key.startswith(GMRES_BOOKKEEPING_PREFIXES):
            Tgb += t
    out = {'Cmeas': T / pf, 'T_model': T}
    for comp in sorted(set(COMPONENTS) | set(Tc)):
        out['T_%s' % comp] = Tc.get(comp, 0.0)
        out['C_%s' % comp] = Tc.get(comp, 0.0) / pf
    out['C_gmres_bookkeeping'] = Tgb / pf
    for key, n in nk.items():
        out['n_%s' % key] = n
    return out


def coverage(T_model, wall):
    """T_model / wall; nan when wall is not > 0"""
    T_model = float(T_model)
    wall = float(wall)
    if not math.isfinite(T_model):
        raise ValueError('coverage: non-finite T_model %r' % T_model)
    return T_model / wall if (math.isfinite(wall) and wall > 0) else float('nan')


# ---- GPU timing hooks ----
def _is_jax_array(x):
    m = type(x).__module__ or ''
    return m.startswith('jax') or m.startswith('jaxlib')


def block(x):
    """jax.block_until_ready(x) when x holds jax arrays (also inside tuples / lists / dicts); identity otherwise"""
    leaves = []

    def walk(o):
        if isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif _is_jax_array(o):
            leaves.append(o)
    walk(x)
    if leaves:
        import jax
        jax.block_until_ready(leaves)
    return x


class SyncTimer:
    """per-key wall accumulator; time(key, fn, *a) runs fn, waits for its outputs (block), adds the seconds to key.
    enabled=False: fn runs untimed and unsynchronised (the uninstrumented wall runs: no host sync per primitive)."""

    def __init__(self, enabled=False):
        self.enabled = bool(enabled)
        self.t = {}
        self.n = {}

    def time(self, key, fn, *a, **k):
        if not self.enabled:
            return fn(*a, **k)
        t0 = time.perf_counter()
        out = block(fn(*a, **k))
        dt = time.perf_counter() - t0
        self.t[key] = self.t.get(key, 0.0) + dt
        self.n[key] = self.n.get(key, 0) + 1
        return out

    def summary(self):
        return {k: {'n': self.n[k], 'total_s': self.t[k], 'mean_s': self.t[k] / self.n[k]} for k in sorted(self.t)}


def compile_seconds(fn, *args, **static):
    """jit-compile fn for these argument shapes / dtypes apart from any timed run: (compiled, seconds) with
    seconds = lower + compile wall.  jax only."""
    import jax
    t0 = time.perf_counter()
    c = jax.jit(fn, **static).lower(*args).compile()
    return c, time.perf_counter() - t0


class RetraceCounter:
    """counts Python-level traces of jitted kernels: wrap(name, fn) returns fn with a trace-time side effect (runs only
    while jax traces it, never in the compiled call).  traces[name] > 1 during a timed run = a retrace (a defect: dt, g
    and shapes must be traced arguments or fixed per run)."""

    def __init__(self):
        self.traces = {}

    def wrap(self, name, fn):
        def traced(*a, **k):
            self.traces[name] = self.traces.get(name, 0) + 1
            return fn(*a, **k)
        traced.__name__ = getattr(fn, '__name__', name)
        return traced

    def retraced(self):
        return {k: v for k, v in self.traces.items() if v > 1}
