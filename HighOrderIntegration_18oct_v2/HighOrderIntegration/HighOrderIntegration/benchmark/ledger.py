"""benchmark/ledger.py — the cost ledger (cost lane, Ledger API v1, Sanaa 21 Oct): exact integer counts of every priced
primitive per (component, key), and the price side (load_prices, price_run, coverage).

Counting: charge(key, k) adds k to counts[(component, key)], component = innermost open component (default 'main').
An ATOMIC call charges its key once and suppresses every nested charge until it exits (its measured price already
contains them). With no active ledger every module-level helper is a no-op. Pure python + numpy; single-threaded.
Counting never touches the numerics (it only adds dict increments around existing calls)."""
import csv, math, os, zlib
from contextlib import contextmanager

MAIN = 'main'
COMPONENTS = ('main', 'gmres', 'phi', 'einv', 'feat', 'jacbuild', 'precond_build', 'start', 'newton')
BK_COMPONENT = 'bk'      # bookkeeping charges (Ledger.bookkeeping): booked here whatever component is open inside
GMRES_BOOKKEEPING_PREFIXES = ('dot[', 'axpy[', 'caxpy[', 'norm[', 'scale[', 'gmres_small[')


class Ledger:
    __slots__ = ('counts', '_comp', '_supp', '_bk', '_bkk', 'bk_kinds')

    def __init__(self):
        self.counts = {}          # {(comp, key): int}
        self._comp = [MAIN]
        self._supp = 0
        self._bk = 0              # > 0 inside bookkeeping(): every charge -> (BK_COMPONENT, key), nested components ignored
        self._bkk = []            # the bookkeeping kind stack (the OUTERMOST kind owns a nested charge)
        self.bk_kinds = {}        # {(kind, key): n}: the same bk charges split by kind (BK_KINDS); sums to the ('bk', key) counts

    def charge(self, key, k=1):
        if self._supp: return
        if type(k) is not int:
            if isinstance(k, bool) or not float(k).is_integer(): raise ValueError(f'ledger.charge({key!r}): non-integer count {k!r}')
            k = int(k)
        if k < 0: raise ValueError(f'ledger.charge({key!r}): negative count {k}')
        ck = (BK_COMPONENT if self._bk else self._comp[-1], key); c = self.counts
        c[ck] = c.get(ck, 0) + k
        if self._bk:
            kk = (self._bkk[0] if self._bkk else 'tests', key); self.bk_kinds[kk] = self.bk_kinds.get(kk, 0) + k

    @contextmanager
    def component(self, name):
        self._comp.append(name)
        try: yield self
        finally: self._comp.pop()

    @contextmanager
    def atomic(self, key):
        self.charge(key, 1); self._supp += 1
        try: yield self
        finally: self._supp -= 1

    @contextmanager
    def bookkeeping(self, kind='tests'):
        """bookkeeping work (stop / rate tests, secants, error estimate, guards; Sanaa rulings 22 Oct): every charge inside,
        nested components included (einv, newton, feat ...), is booked as (BK_COMPONENT, key), and in bk_kinds under `kind`
        (one of BK_KINDS; the outermost open kind wins). Counting only."""
        if kind not in BK_KINDS: raise ValueError(f'bookkeeping kind {kind!r} not in {BK_KINDS}')
        self._bk += 1; self._bkk.append(kind)
        try: yield self
        finally: self._bk -= 1; self._bkk.pop()

    @contextmanager
    def suppress(self):
        """suppress nested charges WITHOUT charging (for an atomic call whose key is only known after it returns:
        `with led.suppress(): out = call()` then `led.charge(key_of(out))`)"""
        self._supp += 1
        try: yield self
        finally: self._supp -= 1

    def snapshot(self): return dict(self.counts)

    def totals_by_key(self):
        out = {}
        for (_, key), n in self.counts.items(): out[key] = out.get(key, 0) + n
        return out

    def totals_by_comp(self):
        out = {}
        for (comp, key), n in self.counts.items():
            d = out.setdefault(comp, {}); d[key] = d.get(key, 0) + n
        return out

    def __repr__(self): return f'Ledger({self.totals_by_key()})'


# ---- module-level active ledger (low-level code with no Counters handle) ----
_ACTIVE = [None]

def active(): return _ACTIVE[0]

@contextmanager
def activate(ledger):
    prev = _ACTIVE[0]; _ACTIVE[0] = ledger
    try: yield ledger
    finally: _ACTIVE[0] = prev

def charge(key, k=1):
    L = _ACTIVE[0]
    if L is not None: L.charge(key, k)

@contextmanager
def _null():
    yield None

def component(name):
    L = _ACTIVE[0]
    return _null() if L is None else L.component(name)

def atomic(key):
    L = _ACTIVE[0]
    return _null() if L is None else L.atomic(key)

# bookkeeping kinds (Sanaa 22 Oct: the effect of each part visible): est = the step-3 / first-step error estimate; secant = the
# Phi-secant (pass rules, gate, after a refresh); guess = the predictor fallback guess (admissible); tests = the norms, rate tests,
# isfinite checks, the guard, |c_k|, the drop_corr swap (everything else). The scheme's tag sites (rhem3._B / rhem3._bk, frozen)
# pass no kind: it is resolved ONCE per call site (code file, line) from the site's source text (_site_kind), cached.
BK_KINDS = ('est', 'secant', 'guess', 'tests')
_SITE_KIND = {}

def _site_kind(frame):
    import linecache
    co = frame.f_code; key = (co.co_filename, frame.f_lineno)
    k = _SITE_KIND.get(key)
    if k is None:
        if not os.path.normpath(co.co_filename).endswith(os.path.join('integrators', 'sanaa', 'rhem3.py')):
            _SITE_KIND[key] = 'tests'; return 'tests'       # only rhem3's kind-less _B / _bk sites are resolved by text; others pass kind
        line = linecache.getline(co.co_filename, frame.f_lineno)
        nxt = linecache.getline(co.co_filename, frame.f_lineno + 1) + linecache.getline(co.co_filename, frame.f_lineno + 2)
        if 'estimate' in line: k = 'est'
        elif "_B('axpy', u.size, 2); _B('norm', u.size, 2)" in line: k = 'secant'
        elif line.strip().startswith('with _bk()') and '_guess(' in nxt: k = 'guess'
        else: k = 'tests'
        _SITE_KIND[key] = k
    return k

def bookkeeping(kind=None):
    """the active ledger's bookkeeping context; kind None = resolved from the call site (through rhem3's _B / _bk helpers)"""
    L = _ACTIVE[0]
    if L is None: return _null()
    if kind is None:
        import sys
        f = sys._getframe(1)
        if f.f_code.co_name in ('_B', '_bk'): f = f.f_back
        kind = _site_kind(f)
    return L.bookkeeping(kind)

def suppress():
    L = _ACTIVE[0]
    return _null() if L is None else L.suppress()


# ---- canonical keys shared by the counting side and the price benchmark ----
_NET_KEYS = {}

def net_key(net):
    """the canonical key nn[<net>] of a network: its `name` attribute when it has one, else class name + a crc32 of its
    parameter shapes (distinguishes predictor / estimator nets of the same class); cached per object"""
    i = id(net); k = _NET_KEYS.get(i)
    if k is not None and k[0] is net: return k[1]
    name = getattr(net, 'name', None)
    if not isinstance(name, str) or not name:
        shapes = None
        try:
            if hasattr(net, 'params') and callable(net.params): shapes = [tuple(getattr(p, 'shape', ())) for p in net.params()]
            elif hasattr(net, 'parameters') and callable(net.parameters): shapes = [tuple(p.shape) for p in net.parameters()]
        except Exception: shapes = None
        name = type(net).__name__ + ('' if not shapes else ':%08x' % zlib.crc32(repr(shapes).encode()))
    key = f'nn[{name}]'; _NET_KEYS[i] = (net, key); return key

_LAMBDA_KEYS = {}

def feat_key(fn):
    """the canonical key feat[<set>] of a feature builder: fn.__name__, or for a lambda the name of the first global /
    closure variable its body loads (the builder it calls: np_channels / pred_inputs3 / pass_channels / _pc_v3 ...);
    cached per code object"""
    name = getattr(fn, '__name__', None) or type(fn).__name__
    if name == '<lambda>':
        co = getattr(fn, '__code__', None)
        if co is not None:
            k = _LAMBDA_KEYS.get(co)
            if k is None:
                import dis
                k = next((ins.argval for ins in dis.get_instructions(co) if ins.opname in ('LOAD_GLOBAL', 'LOAD_DEREF', 'LOAD_NAME')), name)
                k = k if isinstance(k, str) else name; _LAMBDA_KEYS[co] = k
            name = k
    return f'feat[{name}]'


# ---- price side ----
def load_prices(family, M, root):
    """{key: median_s} from <root>/csv/prices_<family>_M<M>.csv (fails loudly on a missing file / non-finite price)"""
    path = os.path.join(root, 'csv', f'prices_{family}_M{int(M)}.csv')
    if not os.path.isfile(path): raise FileNotFoundError(f'price table missing: {path}')
    out = {}
    with open(path, newline='') as fh:
        for r in csv.DictReader(fh):
            k = r['key']; v = float(r['median_s'])
            if not math.isfinite(v) or v < 0: raise ValueError(f'price table {path}: non-finite/negative price for key {k!r}: {v}')
            if k in out: raise ValueError(f'price table {path}: duplicate key {k!r}')
            out[k] = v
    return out

def _counts_by_comp(ledger_counts):
    """accepts a Ledger, its .counts {(comp, key): n}, or a flat {key: n} (component 'main')"""
    if isinstance(ledger_counts, Ledger): ledger_counts = ledger_counts.counts
    out = {}
    for ck, n in ledger_counts.items():
        comp, key = ck if isinstance(ck, tuple) else (MAIN, ck)
        out[(comp, key)] = n
    return out

def price_run(ledger_counts, prices):
    """per-run cost from exact counts and the shared (family, M) price table:
    T_model = sum n_k pi_k (s); Cmeas = T_model / pi_f; T_<comp>, C_<comp> per component; C_gmres_bookkeeping =
    gmres-component vector ops (dot/axpy/caxpy/norm/scale/gmres_small); C_phi_internal = everything in 'phi';
    n_<key> = total count of each key. ValueError naming the key on an unpriced key or a non-finite count / price."""
    if 'f' not in prices: raise ValueError("price_run: price table has no key 'f' (the f-equivalent unit)")
    pf = float(prices['f'])
    if not math.isfinite(pf) or pf <= 0: raise ValueError(f"price_run: price of key 'f' must be finite and > 0, got {pf}")
    cnt = _counts_by_comp(ledger_counts)
    T = 0.0; Tc = {}; Tgb = 0.0; nk = {}
    for (comp, key), n in sorted(cnt.items()):
        try: nf_ = float(n)
        except (TypeError, ValueError): raise ValueError(f'price_run: non-numeric count for key {key!r} (component {comp!r}): {n!r}')
        if not math.isfinite(nf_) or nf_ < 0: raise ValueError(f'price_run: non-finite/negative count for key {key!r} (component {comp!r}): {n!r}')
        if key not in prices: raise ValueError(f'price_run: no price for counted key {key!r} (component {comp!r}, count {n})')
        pk = float(prices[key])
        if not math.isfinite(pk) or pk < 0: raise ValueError(f'price_run: non-finite/negative price for key {key!r}: {prices[key]!r}')
        t = nf_ * pk; T += t; Tc[comp] = Tc.get(comp, 0.0) + t
        if comp == 'gmres' and key.startswith(GMRES_BOOKKEEPING_PREFIXES): Tgb += t
        nk[key] = nk.get(key, 0) + n
    out = dict(Cmeas=T / pf, T_model=T)
    for comp in sorted(set(COMPONENTS) | set(Tc)):
        out[f'T_{comp}'] = Tc.get(comp, 0.0); out[f'C_{comp}'] = Tc.get(comp, 0.0) / pf
    out['C_gmres_bookkeeping'] = Tgb / pf
    out['C_phi_internal'] = Tc.get('phi', 0.0) / pf
    for key, n in nk.items(): out[f'n_{key}'] = n
    return out

# ---- cost convention 'nofeat_v1' (Sanaa ruling, 22 Oct): NO feature-build cost in any cost. A feature build runs under
# Integrator._feat, i.e. inside component 'feat' (the innermost component; no feature builder opens another one), so EVERY
# charge of a build -- its inner fft / rfft / vop / axpy / scale / norm / kappa / a_face ... AND its residual key feat[<set>]
# -- is booked as (comp='feat', key) and nowhere else (a charge is booked under exactly one (comp, key)). Excluding the
# component 'feat' (and, defensively, any feat[...] key in any component) removes the whole build, nothing else.
# nn[...] forwards and the scale / axpy / norm around the net call are charged OUTSIDE _feat: they stay counted.
# Known limit: the DIRECT-form _feat sites (fn, *args) evaluate their arguments before the component opens (e.g. the
# self._diffusivity(un) argument of est_features / pred_channels3 / ndot_inputs in rhem3, pred_channels2 in rhem2): those
# argument ops stay in the outer component. The v3 builders (_pc_v3, _ef_v3) are LAMBDA sites: fully inside 'feat'.
# (the cost convention string lives in ONE place: benchmark.group.COST_CONVENTION)
FEAT_COMPONENT = 'feat'

def is_bk_charge(comp, key):
    return comp == BK_COMPONENT

def split_cost(ledger_counts):
    """(kept, feat, bk) {(comp, key): n} dicts: bk = every charge booked under BK_COMPONENT (bookkeeping); feat = every charge
    of a feature build (is_feat_charge) outside bk; kept = the rest (the solution work Cmeas counts)"""
    kept, fx, bk = {}, {}, {}
    for ck, n in _counts_by_comp(ledger_counts).items():
        (bk if is_bk_charge(*ck) else fx if is_feat_charge(*ck) else kept)[ck] = n
    return kept, fx, bk

def is_feat_charge(comp, key):
    return comp == FEAT_COMPONENT or str(key).startswith('feat[')

def split_feat(ledger_counts):
    """({(comp, key): n} kept, {(comp, key): n} excluded = every charge of a feature build) of a Ledger / its counts"""
    kept, excl = {}, {}
    for ck, n in _counts_by_comp(ledger_counts).items():
        (excl if is_feat_charge(*ck) else kept)[ck] = n
    return kept, excl

def feat_excluded_cost(excl, prices):
    """(C_feat_excluded = sum n_k pi_k / pi_f over the excluded charges, [unpriced keys]); an unpriced excluded key does not
    block (it is not part of any cost) but is reported"""
    pf = float(prices['f']); t = 0.0; miss = []
    for (comp, key), n in sorted(excl.items()):
        if key in prices: t += float(n) * float(prices[key])
        else: miss.append(key)
    return t / pf, sorted(set(miss))

def coverage(T_model, wall):
    """T_model / wall (consistency check: priced model time against the measured wall); nan when wall is not > 0"""
    T_model = float(T_model); wall = float(wall)
    if not math.isfinite(T_model): raise ValueError(f'coverage: non-finite T_model {T_model}')
    return T_model / wall if (math.isfinite(wall) and wall > 0) else float('nan')
