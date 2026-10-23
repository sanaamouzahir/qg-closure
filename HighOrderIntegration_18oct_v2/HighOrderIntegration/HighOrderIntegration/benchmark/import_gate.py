"""benchmark/import_gate.py -- stage(-1) import gate of the cost-lane job scripts (cost lane v1b, Sanaa 21 Oct).

The 21 Oct mseas job died in stage 0 on a lazy `from .run import parse_spec` (benchmark/run.py was not in the bundle). This gate
imports EVERY package module the two jobs can reach, before any stage runs, so a module missing from the bundle fails in
seconds with its name instead of hours in:
  scripts/submit_cost_v1_comparators_and_v2.sh                         (prices CLI, recost_v2_fullT, comparators, group, perf_plots, ledger)
  scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_fullT.sh    (evaluate and everything it calls)
  scripts/submit_recost_old_bigM.sh                                    (recost_old_bigM driver + summary)
  scripts/submit_comparators_missing_prices.sh                         (prices --append, missing_prices checks, comparators,
                                                                       recost_v2_fullT summary --comparators-only)

  python -m HighOrderIntegration.benchmark.import_gate                 # static closure of the deployed files (exit 2 if a module
                                                                       # any import names is absent), then import every module
  python -m HighOrderIntegration.benchmark.import_gate --torch-optional  # dry run without torch: a missing torch is a WARNING only
  python -m HighOrderIntegration.benchmark.import_gate --check-static  # MODULES covers the static closure of ENTRIES (no imports)

MODULES is the static import closure of ENTRIES (module-level AND function-level imports, relative and absolute, importlib /
__import__ string literals, parent packages), computed by static_closure() with ast; --check-static (and tests/test_import_gate.py)
fails when the code grows an import that MODULES does not list. stdlib only at module level.

SYNTAX PASS (22 Oct; runs FIRST, before the closure and the imports): commit 8191f4fc fixed a 3.12-only nested same-quote f-string
in benchmark/recost_old_bigM.py that the laptop (python 3.12) accepted and the mseas job python (3.11.5) rejects. Importing MODULES
only compiles the import closure; this pass compiles EVERY .py of the bundle (HighOrderIntegration/**, scripts/**, tests/**, no
__pycache__) with compile(source, path, 'exec', dont_inherit=True) -- no .pyc is written, nothing is imported -- under the gate's
own interpreter (on mseas that grammar IS the target) and fails (exit 2) listing every file:line: message.
  --target 3.11   (or env HOI_PY_TARGET=3.11) additionally rejects syntax newer than the target when the gate's interpreter is
                  newer (the laptop dry run): ast.parse(feature_version=target) for PEP 695 (type statement, type parameter
                  lists) -- feature_version does NOT catch PEP 701 f-strings (verified on the pre-fix recost_old_bigM.py) -- plus,
                  for a target < 3.12, a tokenize scanner for PEP 701: inside a replacement field of an f-string, the enclosing
                  f-string's own quote (nested same-quote string / f-string), a backslash, or a '#' (comment, or '#' inside a
                  nested string). Default: no target = the interpreter running the gate (compile alone, exact).
  --syntax-only   run the syntax pass only (no closure, no imports)."""
import ast
import importlib
import io
import os
import sys
import tokenize
import traceback
import warnings

PKG = 'HighOrderIntegration'

# the modules the two job scripts execute (python -m targets + the inline python of the scripts)
ENTRIES = [
    'HighOrderIntegration.benchmark.recost_v2_fullT',
    'HighOrderIntegration.benchmark.recost_old_bigM',            # scripts/submit_recost_old_bigM.sh (recost lane)
    'HighOrderIntegration.benchmark.recost_old_bigM_summary',
    'HighOrderIntegration.benchmark.prices',
    'HighOrderIntegration.benchmark.missing_prices',             # scripts/submit_comparators_missing_prices.sh (cost lane fix)
    'HighOrderIntegration.benchmark.group',
    'HighOrderIntegration.benchmark.perf_plots',
    'HighOrderIntegration.benchmark.ledger',
    'HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.comparators',
    'HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.evaluate',
    'HighOrderIntegration.ml.training.splits',
    'HighOrderIntegration.paths',
]

# static_closure(ENTRIES), 21 Oct (ecd3d78f + v1b); benchmark.run is NOT in it (prices.py carries parse_spec since v1b)
MODULES = [
    'HighOrderIntegration',
    'HighOrderIntegration.benchmark',
    'HighOrderIntegration.benchmark.cost',
    'HighOrderIntegration.benchmark.envelope',
    'HighOrderIntegration.benchmark.figures',
    'HighOrderIntegration.benchmark.group',
    'HighOrderIntegration.benchmark.instrument',
    'HighOrderIntegration.benchmark.ledger',
    'HighOrderIntegration.benchmark.missing_prices',
    'HighOrderIntegration.benchmark.nnpred_nnest_runs',
    'HighOrderIntegration.benchmark.perf_plots',
    'HighOrderIntegration.benchmark.prices',
    'HighOrderIntegration.benchmark.protocols',
    'HighOrderIntegration.benchmark.recost_old_bigM',
    'HighOrderIntegration.benchmark.recost_old_bigM_summary',
    'HighOrderIntegration.benchmark.run_metrics',
    'HighOrderIntegration.benchmark.recost_v2_fullT',
    'HighOrderIntegration.benchmark.refcache',
    'HighOrderIntegration.benchmark.stability_regions',
    'HighOrderIntegration.benchmark.step_profile',
    'HighOrderIntegration.equations',
    'HighOrderIntegration.equations.advection',
    'HighOrderIntegration.equations.banded_operator',
    'HighOrderIntegration.equations.base',
    'HighOrderIntegration.equations.burgers',
    'HighOrderIntegration.equations.conduction',
    'HighOrderIntegration.equations.lowmach',
    'HighOrderIntegration.equations.operators',
    'HighOrderIntegration.equations.reaction_transport',      # F7-F11, the NN2 generalisation families (23 Oct; equations/__init__ imports it)
    'HighOrderIntegration.equations.scalar',
    'HighOrderIntegration.integrators',
    'HighOrderIntegration.integrators.base',
    'HighOrderIntegration.integrators.competitors',
    'HighOrderIntegration.integrators.competitors.bdf',
    'HighOrderIntegration.integrators.competitors.explicit',
    'HighOrderIntegration.integrators.competitors.exponential',
    'HighOrderIntegration.integrators.competitors.imex',
    'HighOrderIntegration.integrators.competitors.rosenbrock',
    'HighOrderIntegration.integrators.competitors.sdirk',
    'HighOrderIntegration.integrators.linear',
    'HighOrderIntegration.integrators.linear.banded',
    'HighOrderIntegration.integrators.linear.solvers',
    'HighOrderIntegration.integrators.registry',
    'HighOrderIntegration.integrators.sanaa',
    'HighOrderIntegration.integrators.sanaa.coefficients',
    'HighOrderIntegration.integrators.sanaa.remainder',
    'HighOrderIntegration.integrators.sanaa.rhem2',
    'HighOrderIntegration.integrators.sanaa.rhem3',
    'HighOrderIntegration.integrators.sanaa.varstep',
    'HighOrderIntegration.integrators.sanaa.vs_ctrl',
    'HighOrderIntegration.io',
    'HighOrderIntegration.io.naming',
    'HighOrderIntegration.io.records',
    'HighOrderIntegration.ml',
    'HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest',
    'HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.comparators',
    'HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.data',
    'HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.evaluate',
    'HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.features',
    'HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.fullT_plots',
    'HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.models',
    'HighOrderIntegration.ml.features',
    'HighOrderIntegration.ml.models',
    'HighOrderIntegration.ml.training',
    'HighOrderIntegration.ml.training.splits',
    'HighOrderIntegration.ml.validation',
    'HighOrderIntegration.ml.validation.fullT',
    'HighOrderIntegration.paths',
]


# ------------------------------------------------------------------ static closure (ast, no imports) -------------------------
def _isfile(p):   # case-exact: Windows filesystems are case-insensitive, mseas is not
    d, b = os.path.split(p)
    return os.path.isdir(d) and b in os.listdir(d)


def _path_of(root, mod):
    p = os.path.join(root, *mod.split('.'))
    if _isfile(p + '.py'):
        return p + '.py'
    if _isfile(os.path.join(p, '__init__.py')):
        return os.path.join(p, '__init__.py')
    return None


def _defines(path, name):
    t = ast.parse(open(path, encoding='utf-8').read(), path)
    for n in ast.walk(t):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name:
            return True
        if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == name for x in n.targets):
            return True
        if isinstance(n, (ast.Import, ast.ImportFrom)) and any((a.asname or a.name.split('.')[0]) == name for a in n.names):
            return True
    return False


def static_closure(root=None, entries=None):
    """(closure, missing): every package module reachable from `entries` by any import statement anywhere in a module body
    (module level or inside functions), relative or absolute, plus importlib.import_module / __import__ string literals and the
    parent packages of each; `missing` maps an unresolvable package module (or `from pkg import name` that is neither a
    submodule nor defined in pkg/__init__.py) to the module importing it. root = the directory holding HighOrderIntegration/."""
    root = root or _root()
    closure, missing, queue = {}, {}, []

    def add(mod, frm):
        if not mod or not (mod == PKG or mod.startswith(PKG + '.')):
            return
        parts = mod.split('.')
        for i in range(1, len(parts) + 1):
            m = '.'.join(parts[:i])
            if m in closure or m in missing:
                continue
            if _path_of(root, m) is None:
                missing[m] = frm
                continue
            closure[m] = frm
            queue.append(m)

    for e in (entries or ENTRIES):
        add(e, '<entry>')
    while queue:
        mod = queue.pop()
        p = _path_of(root, mod)
        is_pkg = p.endswith('__init__.py')
        pkg = mod if is_pkg else mod.rsplit('.', 1)[0]
        for n in ast.walk(ast.parse(open(p, encoding='utf-8').read(), p)):
            if isinstance(n, ast.Import):
                for a in n.names:
                    add(a.name, mod)
            elif isinstance(n, ast.ImportFrom):
                if n.level:
                    base = pkg.split('.')
                    base = base[:len(base) - (n.level - 1)]
                    tgt = '.'.join(base + ([n.module] if n.module else []))
                else:
                    tgt = n.module
                add(tgt, mod)
                if tgt and tgt.startswith(PKG):
                    tp = _path_of(root, tgt)
                    for a in n.names:
                        sub = tgt + '.' + a.name
                        if _path_of(root, sub):
                            add(sub, mod)
                        elif tp and tp.endswith('__init__.py') and a.name != '*' and not _defines(tp, a.name):
                            missing.setdefault(sub, mod)
            elif isinstance(n, ast.Call):
                f = n.func
                name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else '')
                if name in ('import_module', '__import__') and n.args and isinstance(n.args[0], ast.Constant) \
                        and isinstance(n.args[0].value, str):
                    s = n.args[0].value
                    if s.startswith('.'):
                        lv = len(s) - len(s.lstrip('.'))
                        base = pkg.split('.')
                        base = base[:len(base) - (lv - 1)]
                        s = '.'.join(base + [s.lstrip('.')])
                    add(s, mod)
    return sorted(closure), missing


# ------------------------------------------------------------------ syntax pass (compile every file, no imports) --------------
SYNTAX_DIRS = (PKG, 'scripts', 'tests')   # bundle-root directories whose .py files are compiled (scripts/tests when shipped)


def _root():   # the bundle root: the directory holding HighOrderIntegration/
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def py_files(root=None):
    """every .py under root/{HighOrderIntegration,scripts,tests} (recursive, __pycache__ excluded), sorted."""
    root = root or _root()
    out = []
    for d in SYNTAX_DIRS:
        top = os.path.join(root, d)
        if not os.path.isdir(top):
            continue
        for r, ds, fs in os.walk(top):
            ds[:] = sorted(x for x in ds if x != '__pycache__')
            out += [os.path.join(r, f) for f in sorted(fs) if f.endswith('.py')]
    return out


def parse_target(s):
    """'3.11' -> (3, 11); None / '' -> None."""
    if not s:
        return None
    try:
        a, b = s.strip().split('.')[:2]
        return int(a), int(b)
    except ValueError:
        raise SystemExit(f'import gate: --target must look like 3.11 (got {s!r})')


def _quote(tok):   # the quote delimiter of an FSTRING_START token
    t = tok.lstrip('rRbBfFuU')
    return t[:3] if t[:3] in ('"""', "'''") else t[:1]


def pep701_findings(src):
    """[(line, message)]: f-string syntax that python >= 3.12 accepts (PEP 701) and 3.11 rejects. Needs the 3.12+ tokenizer
    (FSTRING_START tokens); returns [] on an older interpreter, whose compile() is the exact check. Per f-string, the raw source
    of each top-level replacement field (its own format-spec literal text blanked) must not contain the f-string's own quote
    delimiter, a backslash, or a '#' -- the three 3.11 rules ('f-string: expecting }' / unterminated string, 'f-string
    expression part cannot include a backslash', 'f-string expression part cannot include '#'')."""
    if not hasattr(tokenize, 'FSTRING_START'):
        return []
    off = [0]
    for ln in src.splitlines(keepends=True):
        off.append(off[-1] + len(ln))

    def pos(rc):   # tokenize (row, col) -> offset into src (str input: columns are characters)
        return off[rc[0] - 1] + rc[1] if rc[0] - 1 < len(off) else len(src)

    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, SyntaxError):
        return []   # compile() reports it
    bad, stack = [], []
    for t in toks:
        if t.type == tokenize.FSTRING_START:
            stack.append({'q': _quote(t.string), 'depth': 0, 'start': 0, 'line': t.start[0], 'blank': []})
            continue
        if not stack:
            continue
        fr = stack[-1]
        if t.type == tokenize.FSTRING_END:
            stack.pop()
        elif t.type == tokenize.FSTRING_MIDDLE and fr['depth'] > 0:
            fr['blank'].append((pos(t.start), pos(t.end)))   # format-spec literal text of this f-string
        elif t.type == tokenize.OP and t.string == '{':
            if fr['depth'] == 0:
                fr['start'], fr['line'], fr['blank'] = pos(t.start), t.start[0], []
            fr['depth'] += 1
        elif t.type == tokenize.OP and t.string == '}' and fr['depth'] > 0:
            fr['depth'] -= 1
            if fr['depth']:
                continue
            a, b = fr['start'], pos(t.end)
            txt = list(src[a:b])
            for x, y in fr['blank']:
                txt[x - a:y - a] = [' '] * (y - x)
            txt, q = ''.join(txt), fr['q']
            if q in txt:
                bad.append((fr['line'], f'f-string replacement field contains the enclosing quote {q} (nested same-quote '
                                        f'string or f-string): PEP 701, python >= 3.12 only'))
            if '\\' in txt:
                bad.append((fr['line'], 'backslash inside an f-string replacement field: PEP 701, python >= 3.12 only'))
            if '#' in txt:
                bad.append((fr['line'], "'#' inside an f-string replacement field (comment, or '#' in a nested string): "
                                        'PEP 701, python >= 3.12 only'))
    return bad


def syntax_errors(root=None, target=None, files=None):
    """(errors, n_files); errors = [(path, line, message)] for every bundle .py that does not compile under THIS interpreter,
    plus, when `target` is older than this interpreter, the syntax newer than target: ast.parse(feature_version=target)
    (PEP 695 ...) and, for target < 3.12, pep701_findings. No .pyc is written, nothing is imported."""
    files = py_files(root) if files is None else files
    newer = target is not None and tuple(sys.version_info[:2]) > tuple(target)
    errs = []
    for p in files:
        try:
            with open(p, 'rb') as fh:
                raw = fh.read()
        except OSError as e:
            errs.append((p, 0, f'unreadable: {e}'))
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')   # SyntaxWarning (e.g. invalid escapes) is not a gate failure
                compile(raw, p, 'exec', dont_inherit=True)
        except (SyntaxError, ValueError) as e:
            msg = getattr(e, 'msg', None) or str(e)
            errs.append((p, getattr(e, 'lineno', 0) or 0, f'{type(e).__name__}: {msg}'))
            continue
        if not newer:
            continue
        try:
            src = raw.decode('utf-8')
        except UnicodeDecodeError:
            continue   # compile() honoured a coding cookie; the target checks need utf-8 text
        tv = f'{target[0]}.{target[1]}'
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                ast.parse(src, p, feature_version=tuple(target))
        except SyntaxError as e:
            errs.append((p, e.lineno or 0, f'not valid python {tv}: {e.msg}'))
        if tuple(target) < (3, 12):
            errs += [(p, ln, f'not valid python {tv}: {m}') for ln, m in pep701_findings(src)]
    return errs, len(files)


def syntax_gate(root=None, target=None, label='import gate'):
    """the syntax pass of the gates: returns 0 (one-line count on stdout) or 2 (every file:line: message on stderr)."""
    root = root or _root()
    errs, n = syntax_errors(root, target)
    v = sys.version_info
    where = f'python {v[0]}.{v[1]}.{v[2]}' + (f', target python {target[0]}.{target[1]}' if target else '')
    if errs:
        for p, ln, m in errs:
            print(f'{label.upper()} FAILED (syntax): {os.path.relpath(p, root)}:{ln}: {m}', file=sys.stderr)
        nf = len({e[0] for e in errs})
        print(f'{label.upper()} FAILED (syntax): {len(errs)} error(s) in {nf} of {n} files ({where})', file=sys.stderr)
        return 2
    print(f'{label} (syntax): {n} files compiled clean ({where})')
    return 0


def target_arg(argv):
    """--target X.Y, else env HOI_PY_TARGET, else None (= the gate's own interpreter)."""
    if '--target' in argv:
        i = argv.index('--target')
        if i + 1 >= len(argv):
            raise SystemExit('import gate: --target needs a value (e.g. 3.11)')
        return parse_target(argv[i + 1])
    return parse_target(os.environ.get('HOI_PY_TARGET', ''))


# ------------------------------------------------------------------ the gate ---------------------------------------------------
def _is_torch(e):
    n = getattr(e, 'name', None) or ''
    return isinstance(e, ImportError) and (n == 'torch' or n.startswith('torch.'))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--check-static' in argv:
        closure, missing = static_closure()
        extra = [m for m in closure if m not in MODULES]
        if missing or extra:
            for m, frm in sorted(missing.items()):
                print(f'IMPORT GATE (static): {m} is imported by {frm} but is not in the tree', file=sys.stderr)
            for m in extra:
                print(f'IMPORT GATE (static): {m} is in the closure but not in import_gate.MODULES', file=sys.stderr)
            return 2
        print(f'import gate (static): {len(closure)} modules, all in MODULES, none missing')
        return 0
    torch_optional = '--torch-optional' in argv
    # 0. syntax pass (cheap, first): every .py of the bundle compiles under this interpreter (and the --target grammar)
    rc = syntax_gate(target=target_arg(argv))
    if rc or '--syntax-only' in argv:
        return rc
    # 1. static closure of the DEPLOYED files (catches a lazy import of an absent module, which importing alone would not)
    closure, missing = static_closure()
    if missing:
        for m, frm in sorted(missing.items()):
            print(f'IMPORT GATE FAILED: module {m}: imported by {frm} (possibly inside a function) but absent from the bundle',
                  file=sys.stderr)
        return 2
    extra = [m for m in closure if m not in MODULES]
    for m in extra:
        print(f'WARNING: import gate: {m} is in the static closure but not in MODULES (imported anyway)', file=sys.stderr)
    # 2. import every module (module-level failures: syntax, missing third-party packages, import-time errors)
    warned = []
    for m in MODULES + extra:
        try:
            importlib.import_module(m)
        except BaseException as e:   # noqa: BLE001 -- any failure (ImportError, SyntaxError, SystemExit at import) is fatal
            if torch_optional and _is_torch(e):
                warned.append(m)
                print(f'WARNING: import gate: {m} needs torch, which this python lacks ({e}); dry run only, not fatal', file=sys.stderr)
                continue
            print(f'IMPORT GATE FAILED: module {m}: {type(e).__name__}: {e}', file=sys.stderr)
            traceback.print_exc(limit=3)
            return 2
    n = len(MODULES) + len(extra)
    print(f'import gate: static closure {len(closure)} modules, none missing; {n - len(warned)}/{n} modules imported'
          + (f' ({len(warned)} skipped: no torch)' if warned else '') + f' from {os.path.dirname(sys.modules[PKG].__file__)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
