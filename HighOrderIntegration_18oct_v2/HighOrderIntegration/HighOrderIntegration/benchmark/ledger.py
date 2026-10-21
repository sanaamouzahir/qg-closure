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
GMRES_BOOKKEEPING_PREFIXES = ('dot[', 'axpy[', 'caxpy[', 'norm[', 'scale[', 'gmres_small[')


class Ledger:
    __slots__ = ('counts', '_comp', '_supp')

    def __init__(self):
        self.counts = {}          # {(comp, key): int}
        self._comp = [MAIN]
        self._supp = 0

    def charge(self, key, k=1):
        if self._supp: return
        if type(k) is not int:
            if isinstance(k, bool) or not float(k).is_integer(): raise ValueError(f'ledger.charge({key!r}): non-integer count {k!r}')
            k = int(k)
        if k < 0: raise ValueError(f'ledger.charge({key!r}): negative count {k}')
        ck = (self._comp[-1], key); c = self.counts
        c[ck] = c.get(ck, 0) + k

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

def coverage(T_model, wall):
    """T_model / wall (consistency check: priced model time against the measured wall); nan when wall is not > 0"""
    T_model = float(T_model); wall = float(wall)
    if not math.isfinite(T_model): raise ValueError(f'coverage: non-finite T_model {T_model}')
    return T_model / wall if (math.isfinite(wall) and wall > 0) else float('nan')
