"""benchmark/vis_import_gate.py -- stage(-1) import gate of the two vis-lane job scripts (Sanaa, 21 Oct).

  scripts/submit_reference_fields_M256.sh   (job A: reference_fields, reference_fields_plots; numpy/scipy/matplotlib, no torch)
  scripts/submit_training_artefacts.sh      (job B: the training_artefacts module of each scheme package; torch on the GPU node)

Same machinery as benchmark/import_gate.py (imported, not modified): the static import closure of the entry modules is computed
AT RUNTIME with import_gate.static_closure (module-level and function-level imports, relative/absolute, importlib string literals,
parent packages), every module of it must exist in the deployed tree (exit 2 naming the module and its importer), then every
module of the closure is imported (exit 2 on the first failure, named).

  python -m HighOrderIntegration.benchmark.vis_import_gate [--job A|B|all] [--torch-optional | --require-torch-cuda]
      --job A               entries of job A only; --job B entries of job B only; default all four
      --torch-optional      a missing torch is a WARNING (job A, and every dry run)
      --require-torch-cuda  torch must import (exit 2 otherwise); the CUDA device check itself is done by the B modules
  python -m HighOrderIntegration.benchmark.vis_import_gate --list [--job ...]   # print the static closure, import nothing
      --target X.Y          (or env HOI_PY_TARGET) also reject syntax newer than X.Y (import_gate syntax pass; laptop dry run)
First of all (also with --list) the import_gate syntax pass compiles every .py of the bundle (exit 2 listing file:line: message).
stdlib only at module level."""
import importlib
import os
import sys
import traceback

from .import_gate import PKG, _is_torch, static_closure, syntax_gate, target_arg

ENTRIES_A = [
    'HighOrderIntegration.benchmark.reference_fields',
    'HighOrderIntegration.benchmark.reference_fields_plots',
]
ENTRIES_B = [
    'HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.training_artefacts',
    'HighOrderIntegration.ml.Step1_NNpred_Step2_NoML_Step3_NNest.training_artefacts',
]
ENTRIES = ENTRIES_A + ENTRIES_B


def entries_for(job):
    return {'A': ENTRIES_A, 'B': ENTRIES_B, 'all': ENTRIES}[job]


def _arg(argv, flag, default):
    if flag in argv:
        i = argv.index(flag)
        if i + 1 >= len(argv):
            raise SystemExit(f'vis import gate: {flag} needs a value')
        return argv[i + 1]
    return default


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    job = _arg(argv, '--job', 'all')
    if job not in ('A', 'B', 'all'):
        print(f'VIS IMPORT GATE: --job must be A, B or all (got {job!r})', file=sys.stderr)
        return 2
    torch_optional = '--torch-optional' in argv
    require_torch = '--require-torch-cuda' in argv
    if torch_optional and require_torch:
        print('VIS IMPORT GATE: --torch-optional and --require-torch-cuda are exclusive', file=sys.stderr)
        return 2
    entries = entries_for(job)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # 0. syntax pass (import_gate.syntax_gate): every .py of the bundle compiles under this interpreter (+ --target X.Y grammar)
    rc = syntax_gate(root=root, target=target_arg(argv), label='vis import gate')
    if rc:
        return rc
    # 1. static closure of the deployed files: every module reachable from the entries must be in the tree
    closure, missing = static_closure(root=root, entries=entries)
    # a directory without __init__.py is a namespace package (the deployed ml/Step1_NNpred_Step2_NoML_Step3_NNest/ is one):
    # python imports it, import_gate.static_closure counts it missing; its submodules are still walked, so accept it with a note
    for m in sorted(missing):
        if os.path.isdir(os.path.join(root, *m.split('.'))) and m.split('.')[-1] in os.listdir(os.path.join(root, *m.split('.')[:-1])):
            print(f'note: vis import gate: {m} is a namespace package (directory, no __init__.py); accepted', file=sys.stderr)
            del missing[m]
            closure.append(m)
    closure = sorted(closure)
    if missing:
        for m, frm in sorted(missing.items()):
            how = 'entry module of the job' if frm == '<entry>' else f'imported by {frm} (possibly inside a function)'
            print(f'VIS IMPORT GATE FAILED: module {m}: {how}, but absent from the bundle {root}', file=sys.stderr)
        return 2
    if '--list' in argv:
        for m in closure:
            print(m)
        print(f'vis import gate (static, job {job}): {len(closure)} modules, none missing')
        return 0
    # 2. torch requirement (job B): fail in seconds, not after the queue wait
    if require_torch:
        try:
            import torch  # noqa: F401
        except BaseException as e:   # noqa: BLE001
            print(f'VIS IMPORT GATE FAILED: torch does not import ({type(e).__name__}: {e}); job B needs torch', file=sys.stderr)
            return 2
        print(f'vis import gate: torch {torch.__version__} (cuda build {torch.version.cuda}); the device check is done by the B modules')
    # 3. import every module of the closure
    warned = []
    for m in closure:
        try:
            importlib.import_module(m)
        except BaseException as e:   # noqa: BLE001 -- any failure (ImportError, SyntaxError, SystemExit at import) is fatal
            if torch_optional and _is_torch(e):
                warned.append(m)
                print(f'WARNING: vis import gate: {m} needs torch, which this python lacks ({e}); not fatal here', file=sys.stderr)
                continue
            print(f'VIS IMPORT GATE FAILED: module {m}: {type(e).__name__}: {e}', file=sys.stderr)
            traceback.print_exc(limit=3)
            return 2
    n = len(closure)
    print(f'vis import gate (job {job}): static closure {n} modules, none missing; {n - len(warned)}/{n} imported'
          + (f' ({len(warned)} skipped: no torch)' if warned else '') + f' from {os.path.dirname(sys.modules[PKG].__file__)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
