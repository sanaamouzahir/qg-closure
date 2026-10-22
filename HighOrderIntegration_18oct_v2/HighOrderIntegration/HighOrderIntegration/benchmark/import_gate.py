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
fails when the code grows an import that MODULES does not list. stdlib only at module level."""
import ast
import importlib
import os
import sys
import traceback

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
    root = root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
