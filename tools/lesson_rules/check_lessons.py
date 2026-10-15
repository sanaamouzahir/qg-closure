#!/usr/bin/env python
"""L3a static checks for the lessons registry and for CONVENTIONS.md --
grep-level, portable, zero-dependency (semgrep rules are the aspirational
form; this runs anywhere python does).

    python tools/lesson_rules/check_lessons.py [paths...]
    python tools/lesson_rules/check_lessons.py --list

Default paths: ml_closure, analysis/paper_plots.

WAIVERS.  Every rule accepts an inline waiver on the offending line:

    E = np.abs(np.fft.fft2(om))**2      # convention-ok: unmasked by design,
                                        # this is the filter response, not a
                                        # model-vs-truth diagnostic

The tag is `# convention-ok:` followed by a REASON.  A bare tag with no
reason is itself reported: a waiver without a stated reason is the L014
defect (a justification comment that says nothing is not a justification).

Rules (ids from ~/.claude/lessons.yaml and CONVENTIONS.md sections):

  L001  fft2/rfft2 on an argument that mentions no mask/valid population.
  L002  a predict-like output multiplied by a D/U conversion outside the
        one audited site.
  L019  k built as fftfreq(n)*n and then squared -- the bare mode index
        meeting a physical constant (factor (L/2pi)^2 = 16 at L = 8*pi).
  L021  numpy aliases removed in numpy >= 2 (np.trapz, np.float_, ...).
  L022  every field/column of a loaded table (np.load npz, csv.DictReader
        row, pd.read_*, genfromtxt names) cast to float with no dtype /
        type / try / allowlist guard -- mixed-type tables crash (AST rule;
        tests in test_check_lessons.py).
  L016  builtin min/max/sorted over a float metric collection (dict
        .values(), err/res/rho/norm/best lists) with no isfinite filter --
        a leading NaN becomes the "best"; and `if x:` / `if not x:`
        truthiness on a metric-named float (AST rule; opt-out
        `# lesson-ok: L016`; tests in test_check_lessons.py).
  S1a   the legacy RING-INDEX band scheme 0-10/10-25/25-50/50-85/85-128
        copied into new code (CONVENTIONS section 1 forbids it).
  S1b   band edges parsed out of a band NAME (int() on a key) instead of
        read from the run's own dealias cut.
  S3    the nominal D = L/20 = 1.256637 used where the coarse-chi D
        (FPC 1.2484) is meant (CONVENTIONS section 3).
  S11   a signed quantity (Pi / T_Z / T_E / eps) wrapped in abs() on a
        plotting line, or a log axis set in a function that plots one
        (CONVENTIONS section 11).
  S12   a ratio formed with no denominator floor or guard in sight
        (CONVENTIONS section 12).
  S13a  an rms taken as sqrt(<x^2>) with no <x>^2 subtracted
        (CONVENTIONS section 13).
  S13b  a cross accumulator (s_uv / s_*_uv) used with no <x><y> subtracted.
"""
import argparse
import re
import sys
from pathlib import Path

DEFAULT_PATHS = ('ml_closure', 'analysis/paper_plots')

# files that legitimately define/document the banned forms
EXEMPT_FILES = {
    'check_lessons.py',      # this file quotes every pattern it forbids
    'metrics.py',            # the single source: it DEFINES the right forms
    'labguard.py',
}
AUDITED_L002 = {'closure_forcing.py'}

WAIVER = re.compile(r'#\s*convention-ok\s*:?\s*(.*)$')

FFT = re.compile(r'(np|torch)\.fft\.r?fft2?\(([^)]*)\)')
CONV = re.compile(r'predict\w*\([^)]*\)[^\n]*[*][^\n]*'
                  r'(D \* D|U \* U|D\*\*2|U\*\*2)')
KIDX = re.compile(r'fftfreq\([^)]*\)\s*\*\s*\w+')
KSQ = re.compile(r'\*\*\s*2|\bsquare\(|\*\s*k[mx2]?\b')
NP2 = re.compile(r'\bnp\.(trapz|float_|alltrue|in1d|product|cumproduct|'
                 r'sometrue|round_)\b')
# the version-agnostic alias idiom is the FIX, not the defect
NP2_OK = re.compile(r'getattr\(\s*np\s*,\s*[\'"](?:trapezoid|float64|all|'
                    r'isin|prod|cumprod|any|round)[\'"]')
# the LEGACY ring-index scheme is identified by its own distinctive top
# edges (85 -> 128); a generic (25, 50) is the metrics BAND_SPECS scheme
# and is legitimate index binning.
LEGACY_BANDS = re.compile(r'85\s*[,.)]\s*1?2?8|\b0\s*,\s*10\b[^\n]*'
                          r'\b10\s*,\s*25\b')
# a band edge written as a LITERAL that is really the dealias cut
HARDCODED_DEALIAS = re.compile(r'[,(\[]\s*(2[34]\d|0\.9\d\s*\*)\s*[,)\]]')
NAME_EDGE = re.compile(r'int\(\s*\w*(?:key|col|band|name)\w*\s*\[|'
                       r'(?:key|col|band|name)\w*\.(?:split|lstrip|strip|'
                       r'replace)\([^)]*\)[^\n]*int\(|'
                       r're\.\w+\(\s*r?[\'"][^\'"]*k\(\\d')
D_NOMINAL = re.compile(r'1\.2566\d*|\bL\s*/\s*20(?:\.0)?\b|'
                       r'\bLx\s*/\s*20(?:\.0)?\b')
SIGNED = r'(?:T_Z|T_E|TZ|TE|Pi|pi_|eps(?:Z)?|transfer|backscatter)'
ABS_SIGNED = re.compile(r'(?:np\.)?abs\(\s*[^)]*' + SIGNED)
LOGAX = re.compile(r"set_[xy]scale\(\s*['\"]log['\"]|loglog\(|semilog[xy]\(")
RATIO = re.compile(r'\b\w*(?:ratio|rel_|frac|_over_|amp)\w*\s*=\s*'
                   r'[^=\n]*[^\s/]\s*/\s*[^/\n]')
RATIO_GUARD = re.compile(r'safe_ratio|floor|clamp|clip|maximum|minimum|'
                         r'np\.where|errstate|masked|1e-\d+|guard')
SQRT_UNCENTRED = re.compile(r'(?:np\.|torch\.)?sqrt\(\s*([^()]*)\)')
# only ACCUMULATOR-shaped second-moment names, so a strain-rate
# sqrt(S11**2 + S12**2) is not mistaken for an rms.
SQRT_TOKEN = re.compile(r'\b(?:\w+_)?s_(?:om|u|v|w|Pi|pi|E|Z|q)\w*2\b|'
                        r'\bmean_\w*(?:sq|2)\b|\b\w+_ms\b')
CROSS = re.compile(r'\b(\w*s_uv)\b')
# an accumulator being BUILT (zeroed, incremented, declared) is not a use
CROSS_DECL = re.compile(r'zeros|zeros_like|\+=|empty|full|dtype=|'
                        r'^\s*[\'"]|def |import |savez|\bkeys?\b|'
                        r'for key in|in \(|in \[')


def _waived(line):
    m = WAIVER.search(line)
    if not m:
        return None
    return m.group(1).strip()


def _ctx(lines, i, back=3, fwd=1):
    return ' '.join(lines[max(0, i - 1 - back):min(len(lines), i + fwd)])


# ---------------------------------------------------------------------------
# L022: blind float cast of EVERY field of a loaded mixed-type table (AST).
#
# Production tables carry non-numeric fields next to the numbers: a JSON
# 'meta' string in an npz (2026-08-06, nr_common.py), a boolean / status
# column in a diagnostics.csv (2026-09-26, compare_centre.py).  A loop or
# comprehension that iterates ALL keys/columns of such a table and casts
# each one to float crashes only on the files that carry the extra field,
# which reads as a physics difference between members.
#
# Flagged:  iteration over all fields of a table bound from a loader
#   (np.load, csv.DictReader rows, pd.read_*, np.genfromtxt/recfromcsv with
#   names) -- T, T.items()/keys()/values(), T.files, T.columns,
#   T.dtype.names, reader.fieldnames -- whose body casts a field to float
#   (float(), np.float64(), np.asarray/np.array/torch.tensor(..., float),
#   .astype(float), pd.to_numeric without errors=); and whole-frame casts
#   (df.astype(float), df.to_numpy(float), df.values.astype(float),
#   pd.read_csv(..., dtype=float)).
# Accepted (guard): a dtype/type test on the path to the cast (isinstance,
#   .dtype / .kind, np.issubdtype, is_numeric_dtype, str.isnumeric/isdigit),
#   a POSITIVE allowlist membership (`k in COLS`), an enclosing try/except
#   catching ValueError/TypeError/Exception, or iteration over an explicit
#   column list instead of the table.  A key DENYLIST (`if k == 't':
#   continue`) is NOT a guard -- that was exactly the 2026-08-06 code.
# ---------------------------------------------------------------------------
import ast

_L022_LOADERS = {
    'load': 'npz',                       # np.load / numpy.load
    'DictReader': 'rows',                # csv.DictReader
    'read_csv': 'frame', 'read_table': 'frame', 'read_excel': 'frame',
    'read_parquet': 'frame', 'read_fwf': 'frame', 'read_json': 'frame',
    'genfromtxt': 'struct', 'recfromcsv': 'struct', 'recfromtxt': 'struct',
}
_L022_LOADER_MODS = {'np', 'numpy', 'csv', 'pd', 'pandas'}
_L022_FLOAT_NAMES = {'float', 'float64', 'float32', 'double', 'float_',
                     'f8', 'f4', 'd', 'float16', 'longdouble'}
_L022_ARRAY_CTORS = {'asarray', 'array', 'asanyarray', 'ascontiguousarray',
                     'tensor', 'as_tensor'}
_L022_GUARD_CALLS = {'isinstance', 'issubdtype', 'is_numeric_dtype',
                     'is_float_dtype', 'isnumeric', 'isdigit', 'isdecimal',
                     'can_cast', 'select_dtypes'}
_L022_GUARD_ATTRS = {'dtype', 'kind', 'dtypes'}
_L022_CATCH = {'ValueError', 'TypeError', 'Exception', 'BaseException'}
_L022_MSG = ('every field of a loaded table cast to float with no dtype/type '
             'guard -- mixed-type tables (npz meta string, csv bool/status '
             'column) crash here; branch on dtype.kind / isinstance, '
             'try/except, or iterate an explicit column allowlist')


def _l022_dotted(n):
    parts = []
    while isinstance(n, ast.Attribute):
        parts.append(n.attr)
        n = n.value
    if isinstance(n, ast.Name):
        parts.append(n.id)
        return '.'.join(reversed(parts))
    return None


def _l022_loader_kind(call):
    """table kind if `call` is a loader call, else None."""
    if not isinstance(call, ast.Call):
        return None
    d = _l022_dotted(call.func)
    if not d:
        return None
    mod, _, fn = d.rpartition('.')
    if fn not in _L022_LOADERS:
        return None
    if fn == 'load' and mod not in ('np', 'numpy'):
        return None                      # json.load / torch.load: not tables
    if mod and mod.split('.')[0] not in _L022_LOADER_MODS:
        return None
    kind = _L022_LOADERS[fn]
    if kind == 'struct' and fn == 'genfromtxt' and \
            not any(k.arg == 'names' for k in call.keywords):
        return None                      # plain numeric array, no fields
    return kind


def _l022_is_float_spec(n):
    if n is None:
        return False
    if isinstance(n, ast.Constant) and isinstance(n.value, str):
        return n.value.lower().lstrip('<>=') in _L022_FLOAT_NAMES
    d = _l022_dotted(n)
    return bool(d) and d.rpartition('.')[2] in _L022_FLOAT_NAMES


def _l022_cast_arg(n):
    """the expression being cast to float if `n` is a float cast, else None."""
    if not isinstance(n, ast.Call):
        return None
    d = _l022_dotted(n.func) or ''
    fn = d.rpartition('.')[2]
    kw = {k.arg: k.value for k in n.keywords}
    if d in ('float', 'np.float64', 'numpy.float64', 'np.float32',
             'numpy.float32', 'np.double') and n.args:
        return n.args[0]
    if fn in _L022_ARRAY_CTORS and n.args and '.' in d:
        spec = kw.get('dtype', n.args[1] if len(n.args) > 1 else None)
        if _l022_is_float_spec(spec):
            return n.args[0]
    if fn == 'to_numeric' and 'errors' not in kw and n.args:
        return n.args[0]
    if isinstance(n.func, ast.Attribute) and n.func.attr == 'astype':
        spec = kw.get('dtype', n.args[0] if n.args else None)
        if _l022_is_float_spec(spec):
            return n.func.value
    return None


def _l022_names(n):
    return {x.id for x in ast.walk(n) if isinstance(x, ast.Name)}


def _l022_is_guard_test(test, keyvars):
    for x in ast.walk(test):
        if isinstance(x, ast.Call):
            d = _l022_dotted(x.func) or ''
            if d.rpartition('.')[2] in _L022_GUARD_CALLS:
                return True
        if isinstance(x, ast.Attribute) and x.attr in _L022_GUARD_ATTRS:
            return True
        if isinstance(x, ast.Compare) and isinstance(x.left, ast.Name) \
                and x.left.id in keyvars and len(x.ops) == 1 \
                and isinstance(x.ops[0], ast.In):
            return True                  # positive allowlist `k in COLS`
        if isinstance(x, ast.Call) and _l022_is_pattern(x, keyvars):
            return True                  # selection BY NAME PATTERN
    return False


def _l022_is_pattern(call, keyvars):
    """k.startswith/endswith(...), or re.match/fullmatch/search / fnmatch
    applied to a key var: fields selected by name pattern."""
    f = call.func
    if isinstance(f, ast.Attribute) and f.attr in ('startswith', 'endswith') \
            and isinstance(f.value, ast.Name) and f.value.id in keyvars:
        return True
    d = _l022_dotted(f) or ''
    return d.rpartition('.')[2] in ('match', 'fullmatch', 'search',
                                    'fnmatch') and \
        any(isinstance(a, ast.Name) and a.id in keyvars for a in call.args)


def _l022_is_denylist_if(node, keyvars):
    """`if k.startswith('meta'): continue` (not negated, name pattern only)
    EXCLUDES the matching fields and casts everything else: a denylist,
    never a guard.  `if not k.startswith('E_'): continue` is a selection."""
    if not (isinstance(node, ast.If) and len(node.body) == 1 and
            isinstance(node.body[0], ast.Continue) and not node.orelse):
        return False
    if isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op,
                                                         ast.Not):
        return False
    typed = any(
        (isinstance(x, ast.Call) and
         (_l022_dotted(x.func) or '').rpartition('.')[2] in _L022_GUARD_CALLS)
        or (isinstance(x, ast.Attribute) and x.attr in _L022_GUARD_ATTRS)
        for x in ast.walk(node.test))
    return not typed


def _l022_catches(tr):
    for h in tr.handlers:
        if h.type is None:
            return True
        types = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
        for t in types:
            d = _l022_dotted(t) or ''
            if d.rpartition('.')[2] in _L022_CATCH:
                return True
    return False


class _L022:
    def __init__(self):
        self.taint = {}                  # name -> table kind
        self.hits = []
        self.parent = {}

    # ---- taint: which names hold a loaded table / its rows ----------------
    def kind_of(self, v):
        k = _l022_loader_kind(v)
        if k:
            return k
        if isinstance(v, ast.Name):
            return self.taint.get(v.id)
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) \
                and v.func.id in ('list', 'dict', 'tuple', 'sorted') \
                and v.args:
            return self.kind_of(v.args[0])
        if isinstance(v, ast.Subscript):
            k = self.kind_of(v.value)
            if isinstance(v.slice, ast.Slice):
                return k                 # rows[:n] is still rows
            return 'row' if k == 'rows' else None
        return None

    def _bind(self, target, kind):
        if kind and isinstance(target, ast.Name):
            self.taint[target.id] = kind

    def _bind_iter(self, target, it):
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) \
                and it.func.id == 'enumerate' and it.args:
            it = it.args[0]
            if isinstance(target, ast.Tuple) and len(target.elts) == 2:
                target = target.elts[1]
        if self.kind_of(it) == 'rows':
            self._bind(target, 'row')

    def taint_pass(self, tree):
        for _ in range(3):               # a few passes for chained bindings
            for n in ast.walk(tree):
                if isinstance(n, ast.Assign):
                    k = self.kind_of(n.value)
                    for t in n.targets:
                        self._bind(t, k)
                elif isinstance(n, ast.AnnAssign) and n.value is not None:
                    self._bind(n.target, self.kind_of(n.value))
                elif isinstance(n, ast.withitem) and n.optional_vars:
                    self._bind(n.optional_vars, self.kind_of(n.context_expr))
                elif isinstance(n, (ast.For, ast.comprehension)):
                    self._bind_iter(n.target, n.iter)

    # ---- all-fields iteration -----------------------------------------------
    def all_fields(self, it):
        """mode in {'items','keys','values'} if `it` iterates every field of
        a loaded table, else None."""
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) \
                and it.func.id in ('list', 'sorted', 'tuple', 'iter') \
                and it.args:
            return self.all_fields(it.args[0])
        tab = ('npz', 'row', 'frame', 'struct')
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) \
                and not it.args and self.kind_of(it.func.value) in tab:
            return {'items': 'items', 'iteritems': 'items', 'keys': 'keys',
                    'values': 'values'}.get(it.func.attr)
        if isinstance(it, ast.Attribute):
            if it.attr in ('files', 'columns') and \
                    self.kind_of(it.value) in tab:
                return 'keys'
            if it.attr == 'fieldnames' and self.kind_of(it.value) == 'rows':
                return 'keys'
            if it.attr == 'names' and isinstance(it.value, ast.Attribute) \
                    and it.value.attr == 'dtype' \
                    and self.kind_of(it.value.value) in tab:
                return 'keys'
        if self.kind_of(it) in ('npz', 'row', 'frame'):
            return 'keys'
        return None

    @staticmethod
    def loopvars(target, mode):
        """(keyvars, valuevars) bound by the loop target."""
        elts = target.elts if isinstance(target, ast.Tuple) else [target]
        ids = [x.id for x in elts if isinstance(x, ast.Name)]
        if mode == 'items' and len(ids) == 2:
            return {ids[0]}, {ids[1]}
        if mode == 'values':
            return set(), set(ids)
        return set(ids), set()

    @staticmethod
    def derived(expr, keyvars, valvars):
        """does `expr` read a field: a value var, or X[key var]?"""
        for x in ast.walk(expr):
            if isinstance(x, ast.Name) and x.id in valvars:
                return True
            if isinstance(x, ast.Subscript) and \
                    isinstance(x.slice, ast.Name) and x.slice.id in keyvars:
                return True
        return False

    def _enclosing_try(self, node):
        cur = node
        while cur is not None:
            p = self.parent.get(cur)
            if isinstance(p, ast.Try) and cur in p.body and _l022_catches(p):
                return True
            if isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.Module)):
                return False
            cur = p
        return False

    def guarded(self, node, loop, keyvars):
        """a type/allowlist test or a catching try protects `node`."""
        cur = node
        while cur is not None and cur is not loop:
            p = self.parent.get(cur)
            if isinstance(p, (ast.If, ast.IfExp, ast.While)) and \
                    cur is not p.test and \
                    _l022_is_guard_test(p.test, keyvars):
                return True
            if isinstance(p, ast.Try) and cur in p.body and _l022_catches(p):
                return True
            cur = p
        # an earlier guard in the same loop body (`if v.dtype.kind in 'USO':
        # continue`) also protects the cast
        if isinstance(loop, ast.For):
            for s in ast.walk(loop):
                if isinstance(s, ast.If) and s.lineno <= node.lineno and \
                        _l022_is_guard_test(s.test, keyvars) and \
                        not _l022_is_denylist_if(s, keyvars):
                    return True
        return self._enclosing_try(loop if loop is not None else node)

    def check_body(self, loop, body_nodes, keyvars, valvars):
        vv = set(valvars)                # names assigned from a field
        for _ in range(2):
            for b in body_nodes:
                for n in ast.walk(b):
                    if isinstance(n, ast.Assign) and \
                            self.derived(n.value, keyvars, vv):
                        for t in n.targets:
                            vv |= _l022_names(t) - keyvars
        for b in body_nodes:
            for n in ast.walk(b):
                arg = _l022_cast_arg(n)
                if arg is None or not self.derived(arg, keyvars, vv):
                    continue
                if self.guarded(n, loop, keyvars):
                    continue
                self.hits.append((n.lineno, _L022_MSG))
                return

    def whole_frame(self, n):
        kw = {k.arg: k.value for k in n.keywords}
        if _l022_loader_kind(n) == 'frame' and \
                _l022_is_float_spec(kw.get('dtype')):
            if not self._enclosing_try(n):
                self.hits.append((n.lineno, 'pd.read_* with dtype=float '
                                  'casts EVERY column -- give a per-column '
                                  'dtype dict or select numeric columns'))
            return
        if not isinstance(n.func, ast.Attribute) or \
                n.func.attr not in ('astype', 'to_numpy'):
            return
        recv = n.func.value
        if isinstance(recv, ast.Attribute) and recv.attr == 'values':
            recv = recv.value
        if self.kind_of(recv) not in ('frame', 'struct'):
            return
        spec = kw.get('dtype', n.args[0] if n.args else None)
        if _l022_is_float_spec(spec) and not self.guarded(n, None, set()):
            self.hits.append((n.lineno, 'whole loaded table cast to float -- '
                              'mixed-type columns crash here; select_dtypes '
                              'or an explicit column list first'))

    def run(self, tree):
        for p in ast.walk(tree):
            for c in ast.iter_child_nodes(p):
                self.parent[c] = p
        self.taint_pass(tree)
        if not self.taint:
            return []
        for n in ast.walk(tree):
            if isinstance(n, ast.For):
                mode = self.all_fields(n.iter)
                if mode:
                    kv, vv = self.loopvars(n.target, mode)
                    self.check_body(n, n.body, kv, vv)
            elif isinstance(n, (ast.DictComp, ast.ListComp, ast.SetComp,
                                ast.GeneratorExp)):
                for g in n.generators:
                    mode = self.all_fields(g.iter)
                    if not mode:
                        continue
                    kv, vv = self.loopvars(g.target, mode)
                    if any(_l022_is_guard_test(c, kv) for c in g.ifs):
                        continue
                    elts = ([n.key, n.value] if isinstance(n, ast.DictComp)
                            else [n.elt])
                    self.check_body(n, elts, kv, vv)
            elif isinstance(n, ast.Call):
                self.whole_frame(n)
        return sorted(set(self.hits))


def scan_l022(src):
    """[(lineno, message)] for rule L022 (AST); [] on unparsable source."""
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')   # invalid escapes etc. in the
            tree = ast.parse(src)             # scanned file are not L022
    except (SyntaxError, ValueError):
        return []
    return _L022().run(tree)


# ---------------------------------------------------------------------------
# L016: NaN passing through a check or a reducer (AST).
#
# Builtin min()/max()/sorted() are ORDER-DEPENDENT with NaN: every comparison
# against NaN is False, so min([nan, 1e-8, ...]) returns nan when nan comes
# first and the NaN ships as the "best" (2026-10-15 e36_wres_lap.py,
# `"frozen_best": min(tab.values())`).  Truthiness has the same hole: NaN is
# truthy, so `if err:` passes it (2026-08-04 C3 frac_096 guard).
#
# Flagged:  (a) builtin min/max/sorted over a float metric collection --
#   any dict .values(); a name / attribute / subscript key whose tokens name
#   a metric (err, res, resid, rho, norm, best, loss, eps, G, ...); a list
#   literal or comprehension of such names; key= reductions over .items() or
#   via d.get -- with no finite filter (isfinite / isnan / nanmin / finite)
#   in the expression or the 3 preceding lines.
#   (b) `if x:` / `if not x:` / `while x:` / `a if x else b` / `x and y`
#   truthiness tests on a metric-named scalar (container-bound and plural
#   names are skipped: `if errs:` is an emptiness test).
# Opt-out: `# lesson-ok: L016` (or a reasoned `# convention-ok:`) on the line.
# ---------------------------------------------------------------------------
_L016_TOKENS = {'err', 'errs', 'error', 'errors', 'res', 'resid', 'resids',
                'residual', 'residuals', 'rho', 'rhos', 'norm', 'norms',
                'best', 'loss', 'losses', 'eps', 'misfit', 'l2', 'linf',
                'rel', 'relerr', 'rmse', 'mse'}
_L016_SINGULAR = {'err', 'error', 'res', 'resid', 'residual', 'rho', 'norm',
                  'best', 'loss', 'eps', 'misfit', 'l2', 'linf', 'rel',
                  'relerr', 'rmse', 'mse'}
_L016_G = re.compile(r'^G\d*$')
_L016_FINITE = re.compile(r'isfinite|isnan|nanmin|nanmax|nanargmin|'
                          r'nanargmax|nan_to_num|finite')
_L016_OPTOUT = re.compile(r'#\s*lesson-ok\s*:\s*([^#]*)')
_L016_CONTAINER_CALLS = {'list', 'dict', 'set', 'tuple', 'sorted', 'open',
                         'load', 'loads', 'defaultdict', 'OrderedDict',
                         'zeros', 'empty', 'ones', 'array', 'asarray',
                         'linspace', 'arange', 'range', 'enumerate', 'zip',
                         'items', 'keys', 'values', 'split', 'glob', 'Path',
                         'DataFrame', 'read_csv', 'run', 'Popen', 'search',
                         'match', 'fullmatch', 'get', 'copy', 'deepcopy'}
_L016_NONFLOAT_SUFFIX = re.compile(r'(?:tab|dict|list|map|path|file|dir|json|'
                                   r'df|rows|keys|names|cfg|args|ok|flag|'
                                   r'done|pass|fn|func|dict_|bitwise|bool|'
                                   r'equal|match|same|exists|found)$', re.I)
_L016_NONFLOAT_PREFIX = re.compile(r'(?:keep|use|do|is|has|want|save|print|'
                                   r'show|plot|write|with|no|skip|n|num|'
                                   r'need|allow|enable)_', re.I)
_L016_REDUCE_MSG = ('builtin {f}() over a float metric collection with no '
                    'finite filter -- NaN compares False, so a leading NaN '
                    'is returned as the "best" (2026-10-15 e36_wres_lap.py); '
                    'filter with np.isfinite first and raise when none is '
                    'finite, or use np.nanmin + an explicit isfinite gate')
_L016_TRUTH_MSG = ('truthiness test on float metric "{n}" -- NaN is truthy '
                   'and 0.0 is falsy; test np.isfinite(x) / x is None / '
                   'x > 0 explicitly (L016, 2026-08-04 C3)')


def _l016_ident(n):
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        return n.attr
    if isinstance(n, ast.Subscript):
        s = n.slice
        if isinstance(s, ast.Constant) and isinstance(s.value, str):
            return s.value
        return _l016_ident(n.value)
    return None


def _l016_metricish(name, singular=False):
    if not name:
        return False
    toks = [t for t in re.split(r'[_\W]+', name) if t]
    if any(_L016_G.match(t) for t in toks):
        return True
    pool = _L016_SINGULAR if singular else _L016_TOKENS
    return any(t.lower() in pool for t in toks)


def _l016_mentions_metric(node):
    for n in ast.walk(node):
        if isinstance(n, (ast.Name, ast.Attribute)) and \
                _l016_metricish(_l016_ident(n)):
            return True
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and \
                _l016_metricish(n.value):
            return True
    return False


def _l016_is_metric_collection(arg):
    if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) \
            and arg.func.attr == 'values' and not arg.args:
        return True                      # any dict .values()
    if isinstance(arg, (ast.Name, ast.Attribute, ast.Subscript)):
        return _l016_metricish(_l016_ident(arg))
    if isinstance(arg, (ast.List, ast.Tuple, ast.Set)):
        return any(_l016_mentions_metric(e) for e in arg.elts)
    if isinstance(arg, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
        if _l016_mentions_metric(arg.elt):
            return True
        # identity comprehension over a metric collection:
        # [x for x in d.values()]
        e = arg.elt
        return isinstance(e, ast.Name) and any(
            isinstance(g.target, ast.Name) and g.target.id == e.id and
            _l016_is_metric_collection(g.iter) for g in arg.generators)
    return False


def _l016_keyed(call):
    """min(d, key=d.get) / sorted(d.items(), key=lambda kv: kv[1])."""
    kw = [k.value for k in call.keywords if k.arg == 'key']
    if not kw or not call.args:
        return False
    key, it = kw[0], call.args[0]
    if isinstance(key, ast.Attribute) and key.attr == 'get':
        return True
    if not isinstance(key, ast.Lambda):
        return False
    if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) \
            and it.func.attr == 'items' and any(
                isinstance(n, ast.Subscript) and
                isinstance(n.slice, ast.Constant) and n.slice.value == 1
                for n in ast.walk(key.body)):
        return True                      # sorted(d.items(), key=kv[1])
    return _l016_mentions_metric(key.body)


class _L016(ast.NodeVisitor):
    def __init__(self, lines):
        self.lines = lines
        self.hits = []
        self.shadowed = set()
        self.containers = set()

    def _text(self, a, b):
        return '\n'.join(self.lines[max(0, a - 1):b])

    def prepass(self, tree):
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and \
                    n.name in ('min', 'max', 'sorted'):
                self.shadowed.add(n.name)
            tgts, val = [], None
            if isinstance(n, ast.Assign):
                tgts, val = n.targets, n.value
            elif isinstance(n, ast.AnnAssign) and n.value is not None:
                tgts, val = [n.target], n.value
            for t in tgts:
                if isinstance(t, ast.Name) and t.id in ('min', 'max',
                                                        'sorted'):
                    self.shadowed.add(t.id)
                if isinstance(t, ast.Name) and self._containerish(val):
                    self.containers.add(t.id)

    @staticmethod
    def _containerish(v):
        if isinstance(v, (ast.List, ast.Dict, ast.Set, ast.Tuple,
                          ast.ListComp, ast.DictComp, ast.SetComp,
                          ast.JoinedStr)):
            return True
        if isinstance(v, ast.Constant):
            return isinstance(v.value, (str, bytes, bool)) or v.value is None
        if isinstance(v, ast.Call):
            f = v.func
            nm = f.id if isinstance(f, ast.Name) else \
                f.attr if isinstance(f, ast.Attribute) else ''
            return nm in _L016_CONTAINER_CALLS
        return False

    def visit_Call(self, node):
        f = node.func
        if isinstance(f, ast.Name) and f.id in ('min', 'max', 'sorted') \
                and f.id not in self.shadowed and node.args:
            one_iter = len(node.args) == 1
            if (one_iter and _l016_is_metric_collection(node.args[0])) or \
                    _l016_keyed(node):
                end = getattr(node, 'end_lineno', None) or node.lineno
                ctx = self._text(node.lineno - 3, end)
                if not _L016_FINITE.search(ctx):
                    self.hits.append((node.lineno,
                                      _L016_REDUCE_MSG.format(f=f.id)))
        self.generic_visit(node)

    def _truth(self, test):
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self._truth(test.operand)
        if isinstance(test, ast.BoolOp):
            for v in test.values:
                self._truth(v)
            return
        if isinstance(test, (ast.Name, ast.Attribute, ast.Subscript)):
            if isinstance(test, ast.Subscript) and not (
                    isinstance(test.slice, ast.Constant) and
                    isinstance(test.slice.value, str)):
                return       # G[k] / errs[i]: element of unknown type
            nm = _l016_ident(test)
            base = test.id if isinstance(test, ast.Name) else None
            if _l016_metricish(nm, singular=True) and \
                    base not in self.containers and \
                    not _L016_NONFLOAT_SUFFIX.search(nm) and \
                    not _L016_NONFLOAT_PREFIX.match(nm):
                self.hits.append((test.lineno,
                                  _L016_TRUTH_MSG.format(n=nm)))

    def visit_If(self, node):
        self._truth(node.test)
        self.generic_visit(node)

    visit_While = visit_If
    visit_IfExp = visit_If


def scan_l016(src):
    """[(lineno, message)] for rule L016 (AST); [] on unparsable source.
    Lines carrying `# lesson-ok: L016` are dropped here."""
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return []
    lines = src.splitlines()
    v = _L016(lines)
    v.prepass(tree)
    v.visit(tree)
    out = []
    for i, msg in sorted(set(v.hits)):
        ln = lines[i - 1] if 0 < i <= len(lines) else ''
        m = _L016_OPTOUT.search(ln)
        if m and 'L016' in m.group(1):
            continue
        out.append((i, msg))
    return out


def scan_file(f):
    """[(rule, lineno, message)] for one file."""
    out = []
    try:
        lines = f.read_text(encoding='utf-8', errors='ignore').splitlines()
    except OSError:
        return out
    if f.name in EXEMPT_FILES:
        return out
    src = '\n'.join(lines)
    plots = bool(re.search(r'matplotlib|plt\.', src))

    for i, ln in enumerate(lines, 1):
        code = ln.split('#')[0]
        w = _waived(ln)
        if w is not None and not w:
            out.append(('L014', i, 'bare "# convention-ok" with no reason -- '
                                   'a waiver without a stated reason is not '
                                   'a justification'))
            continue
        if w:
            continue

        # ---- L001: unmasked transform ---------------------------------
        m = FFT.search(code)
        if m and 'population:' not in ln:
            arg = m.group(2)
            if not re.search(r'mask|valid|vm\b|_vm|\bmf\b|\* m\b|_zeroed',
                             arg):
                if not re.search(r'mask|valid|_vm|\bmf\b|_zeroed',
                                 _ctx(lines, i)):
                    out.append(('L001', i, f'unmasked transform argument '
                                           f'({arg[:44]}) -- state the '
                                           f'population or mask it'))

        # ---- L002: units ------------------------------------------------
        if f.name not in AUDITED_L002 and CONV.search(code):
            out.append(('L002', i, 'predict output multiplied by a D/U '
                                   'conversion -- read the fitted-constant '
                                   'units first'))

        # ---- L019: index k meeting a physical constant --------------------
        if KIDX.search(code) and KSQ.search(code) and '2 * np.pi' not in code \
                and '2*np.pi' not in code and '2.0 * np.pi' not in code:
            out.append(('L019', i, 'k built from fftfreq(n)*n and squared -- '
                                   'use k_phys = 2*pi*index/L (factor 16 at '
                                   'L = 8*pi)'))

        # ---- L021: numpy 2 removals ---------------------------------------
        m = NP2.search(code)
        if m and not NP2_OK.search(code):
            out.append(('L021', i, f'np.{m.group(1)} was removed in numpy 2 '
                                   f'-- resolve an alias at import instead'))

        # ---- S1: band edges -----------------------------------------------
        if LEGACY_BANDS.search(code) and re.search(r'band|edge|shell|k_?lo|'
                                                   r'k_?hi', code, re.I):
            out.append(('S1a', i, 'the legacy RING-INDEX band scheme '
                                  '(0-10/10-25/25-50/50-85/85-128) copied '
                                  'into new code -- CONVENTIONS section 1'))
        if NAME_EDGE.search(code) and re.search(r'band|k\d', code):
            out.append(('S1b', i, 'band edges parsed out of a NAME -- read '
                                  'them from the run\'s own dealias cut '
                                  '(metrics.band_edges_index)'))
        if HARDCODED_DEALIAS.search(code) and re.search(r'band|edge', code,
                                                        re.I):
            if 'k_dealias' not in _ctx(lines, i, 8, 4):
                out.append(('S1b', i, 'a band edge near the dealias cut '
                                      'written as a LITERAL -- take it from '
                                      "the run's own k_dealias "
                                      '(metrics.band_edges_index)'))

        # ---- S3: nominal D --------------------------------------------------
        if D_NOMINAL.search(code) and re.search(r'\bD\b|diam|nondim|omega_?s|'
                                                r'\bPi\b', code):
            out.append(('S3', i, 'the nominal L/20 = 1.256637 where the '
                                 'coarse-chi D is meant (FPC 1.2484) -- '
                                 'CONVENTIONS section 3'))

        # ---- S11: signed on a log axis / inside abs() ------------------------
        if plots and ABS_SIGNED.search(code):
            out.append(('S11', i, 'abs() of a signed transfer -- the sign IS '
                                  'the physics (L005); use linear or symlog'))
        if plots and LOGAX.search(code) and re.search(SIGNED, _ctx(lines, i, 6, 3)):
            out.append(('S11', i, 'log axis in a block that plots a signed '
                                  'quantity -- CONVENTIONS section 11 '
                                  '(linear, or symlog with a stated '
                                  'linthresh)'))

        # ---- S12: unguarded ratio -------------------------------------------
        if RATIO.search(code) and not RATIO_GUARD.search(_ctx(lines, i, 2, 2)):
            out.append(('S12', i, 'ratio formed with no denominator floor in '
                                  'sight -- CONVENTIONS section 12 '
                                  '(metrics.safe_ratio)'))

        # ---- S13: uncentred moments ------------------------------------------
        m = SQRT_UNCENTRED.search(code)
        if m and SQRT_TOKEN.search(m.group(1)) and '-' not in m.group(1):
            if not re.search(r'\bvar|central|_c\b|centred|centered',
                             _ctx(lines, i, 2, 1)):
                out.append(('S13a', i, f'sqrt({m.group(1).strip()[:40]}) -- '
                                       f'rms is sqrt(<x^2> - <x>^2), never '
                                       f'sqrt(<x^2>) (CONVENTIONS s13)'))
        m = CROSS.search(code)
        if m and '-' not in code.split(m.group(1))[-1] and '=' in code \
                and not CROSS_DECL.search(code):
            if not re.search(r'-\s*\w*(?:mu|mean|m_u|s_u)\b',
                             _ctx(lines, i, 1, 2)):
                out.append(('S13b', i, f'{m.group(1)} used with no <u><v> '
                                       f'subtracted -- <u\'v\'> = <uv> - '
                                       f'<u><v> (CONVENTIONS s13); this '
                                       f'omission FLIPPED THE SIGN once'))

    # ---- L022: blind float cast of every field of a loaded table (AST) ----
    for i, msg in scan_l022(src):
        w = _waived(lines[i - 1]) if 0 < i <= len(lines) else None
        if w:
            continue                     # (a bare waiver is already L014)
        out.append(('L022', i, msg))

    # ---- L016: NaN through a builtin reducer / truthiness check (AST) ----
    for i, msg in scan_l016(src):
        w = _waived(lines[i - 1]) if 0 < i <= len(lines) else None
        if w:
            continue
        out.append(('L016', i, msg))
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('paths', nargs='*', default=None)
    ap.add_argument('--list', action='store_true',
                    help='print the rule ids and exit')
    ap.add_argument('--rule', action='append', default=None,
                    help='restrict to these rule ids')
    a = ap.parse_args(argv)
    if a.list:
        for ln in __doc__.split('Rules (')[1].splitlines()[1:]:
            if ln.strip():
                print(ln)
        return 0
    files = []
    for p in (a.paths or DEFAULT_PATHS):
        pp = Path(p)
        files += sorted(pp.rglob('*.py')) if pp.is_dir() else [pp]
    n = 0
    by_rule = {}
    for f in files:
        for rule, i, msg in scan_file(f):
            if a.rule and rule not in a.rule:
                continue
            print(f'{rule} {f}:{i}: {msg}')
            by_rule[rule] = by_rule.get(rule, 0) + 1
            n += 1
    if by_rule:
        print('[check_lessons] by rule: '
              + ', '.join(f'{k}={v}' for k, v in sorted(by_rule.items())))
    print(f'[check_lessons] {n} finding(s) over {len(files)} file(s)')
    return 1 if n else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
