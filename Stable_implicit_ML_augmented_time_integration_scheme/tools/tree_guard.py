"""tree_guard.py -- runtime guard for the stale-import shadow (lesson L034; the static side is check_tree_first.py).

The ORCD lab venv's `jax_fvm_parent.pth` puts a stale home copy of the lab tree on sys.path (after PYTHONPATH, after
anything inserted at index 0).  A lab package binds once per process, so the deployed tree must be FIRST on sys.path
before the first `integrators` / `ml3d` import, and the binding must be checked.

Same rules as the two guards already in production (kept, not replaced; this module is their stand-alone form):
  tree_first(root)  = lk_chain.tree_first (f7081a36, lecoanet_kh2d/lk_chain.py:467): every copy of the root removed
                      from sys.path, then the root inserted at index 0 (never `if root not in sys.path` -- an earlier
                      append makes that test skip the insert: job 28233542).
  tree_check(..)    = lk_chain.tree_check: a loaded module is outside the tree when its realpath'd file does not start
                      with realpath(root) + os.sep; a required module that is not loaded is reported as "not loaded".
                      Wider here: every loaded `pkg` and `pkg.*` module is checked, not a fixed list, and a namespace
                      package is checked through its __path__.
  assert_tree_imports(root, pkgs) = pa_ark's guard (c552ad12, paa_comparators_20261218/pa_ark.py:62-70): import the
                      package now and refuse when it resolves outside the tree; raises TreeGuardError (an ImportError).
test_tree_first.py checks that tree_check agrees with lk_chain.tree_check on the same process state.

How to load THIS module without trusting sys.path (the `tools` package itself exists in the stale copy):
    import importlib.util as _u
    _s = _u.spec_from_file_location("tree_guard", os.path.join(TREE_ROOT, "tools", "tree_guard.py"))
    TG = _u.module_from_spec(_s); _s.loader.exec_module(TG)
    TG.tree_first(TREE_ROOT); TG.assert_tree_imports(TREE_ROOT, ("integrators",))
(stdlib only; importing it has no side effect)."""
import importlib
import os
import sys

DEFAULT_PKGS = ("integrators",)


class TreeGuardError(ImportError):
    """a lab package (or one of its submodules) resolved outside the stamped tree"""


def _root(tree_root):
    return os.path.realpath(tree_root)


def tree_first(tree_root):
    """put tree_root FIRST on sys.path, every other copy of it removed (compared by realpath); returns the root"""
    root = _root(tree_root)
    sys.path[:] = [p for p in sys.path if not p or os.path.realpath(p) != root]
    sys.path.insert(0, root)
    return root


def _inside(path, root):
    return bool(path) and os.path.realpath(path).startswith(root + os.sep)


def _files_of(mod):
    f = getattr(mod, "__file__", None)
    if f:
        return [f]
    return list(getattr(mod, "__path__", None) or [])          # namespace package: its portions


def tree_check(tree_root, pkgs=DEFAULT_PKGS, require=()):
    """[(module name, file)] of every loaded module of the packages `pkgs` (the package and all its submodules) whose
    file is not under tree_root, plus (name, "not loaded") for each name in `require` that is not loaded; [] = clean.
    A namespace package is clean when its FIRST portion is in the tree (the import system searches it first)."""
    root = _root(tree_root)
    bad = []
    for name in sorted(sys.modules):
        mod = sys.modules[name]
        if mod is None or not any(name == p or name.startswith(p + ".") for p in pkgs):
            continue
        files = _files_of(mod)
        if getattr(mod, "__file__", None) is None and files:
            if not _inside(files[0], root):
                bad.append((name, files[0]))
        elif not files or not _inside(files[0], root):
            bad.append((name, os.path.realpath(files[0]) if files else "no file"))
    for n in require:
        if n not in sys.modules:
            bad.append((n, "not loaded"))
    return bad


def assert_tree_imports(tree_root, pkgs=DEFAULT_PKGS, import_now=True):
    """import each package in `pkgs` now (it binds from wherever this process would bind it) and raise
    TreeGuardError unless the package and every loaded submodule come from tree_root.  Returns {pkg: file}."""
    if import_now:
        for p in pkgs:
            try:
                importlib.import_module(p)
            except ImportError as ex:
                raise TreeGuardError("tree_guard: STOP %s not importable (%s); tree %s" % (p, ex, _root(tree_root)))
    bad = tree_check(tree_root, pkgs, require=tuple(pkgs))
    if bad:
        raise TreeGuardError("tree_guard: STOP modules outside the tree %s: %s (sys.path[:3] %s)" % (
            _root(tree_root), bad, sys.path[:3]))
    return {p: (_files_of(sys.modules[p]) or ["?"])[0] for p in pkgs}
