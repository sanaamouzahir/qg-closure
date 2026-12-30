"""s8_combo_preflight.py -- import preflight of the combo job (29 Dec lockfix; INCIDENT_LOG 'mpmath on the card', the
second import / environment-difference class, so a machine check, rule 4).  Run by 's8_combo.py lists' (the first step
of every segment that runs code of the deployed tree, in the job's own python) BEFORE anything else; a missing module is
a STOP (the segment ends before any task starts).

WHAT IT CHECKS: every python file of the code list (s8_combo_code_files.txt) is parsed (ast, never imported: no side
effects, no GPU); every absolute 'import X' / 'from X import ...' ANYWHERE in it -- module level AND inside functions
(the mpmath import that killed the gates was inside a function, so an import-everything preflight would have missed it)
-- must resolve: either to a module or package of the deployed tree (any .py / package folder under S5_CODE_ROOT, or
on the job's sys.path / PYTHONPATH), or by importlib.util.find_spec in this python.  An import inside a 'try' whose
handlers catch ImportError / ModuleNotFoundError / Exception (an optional dependency) is reported, not fatal; so is an
import whose line carries the marker '# preflight: laptop-only' (declared: code that never runs in the job, e.g. the
mpmath regenerator of s8_locked_pf) -- each one listed in the record.
Writes ROOT/log/preflight_<job>_<segment>.json; exit 1 on a missing module.

    python -B s8_combo_preflight.py [--root ROOT] [--code CODE] [--list FILE]"""
import argparse
import ast
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OPTIONAL_HANDLERS = ("ImportError", "ModuleNotFoundError", "Exception", "BaseException")
LAPTOP_ONLY = "# preflight: laptop-only"


def code_files(code, lst):
    out = []
    with open(lst) as fh:
        for ln in fh:
            ln = ln.strip()
            if ln and not ln.startswith("#") and ln.endswith(".py"):
                out.append(ln)
    return out


def _optional(node, parents):
    """an import inside a try body whose handlers catch ImportError (or broader)"""
    p = parents.get(id(node))
    while p is not None:
        if isinstance(p, ast.Try):
            for h in p.handlers:
                names = []
                if h.type is None:
                    names = ["BaseException"]
                elif isinstance(h.type, ast.Name):
                    names = [h.type.id]
                elif isinstance(h.type, ast.Tuple):
                    names = [e.id for e in h.type.elts if isinstance(e, ast.Name)]
                if any(n in OPTIONAL_HANDLERS for n in names):
                    return True
        p = parents.get(id(p))
    return False


def imports_of(path):
    """[(top-level module, line, optional)] of every absolute import in the file"""
    src = open(path, encoding="utf-8").read()
    lines = src.splitlines()
    tree = ast.parse(src, filename=path)
    parents = {}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            parents[id(c)] = n
    out = []

    def opt(n):
        return _optional(n, parents) or LAPTOP_ONLY in lines[n.lineno - 1]
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for al in n.names:
                out.append((al.name.split(".")[0], n.lineno, opt(n)))
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.append((n.module.split(".")[0], n.lineno, opt(n)))
    return out


def tree_modules(code):
    """basenames of every .py and every package folder (with __init__.py, or any folder holding .py) of the tree"""
    names = set()
    for d, sub, files in os.walk(code):
        sub[:] = [s for s in sub if not s.startswith(".") and s not in ("__pycache__", "env", "jax_cache")]
        for f in files:
            if f.endswith(".py"):
                names.add(f[:-3])
        if any(f.endswith(".py") for f in files):
            names.add(os.path.basename(d))
    return names


def check(code, lst):
    local = tree_modules(code)
    rows, missing, optional_missing = [], [], []
    cache = {}
    for rel in code_files(code, lst):
        p = os.path.join(code, rel)
        if not os.path.isfile(p):
            missing.append(dict(file=rel, module=None, line=None, why="code-list file absent"))
            continue
        try:
            imps = imports_of(p)
        except SyntaxError as ex:
            missing.append(dict(file=rel, module=None, line=ex.lineno, why="syntax error: %s" % ex))
            continue
        for mod, line, opt in imps:
            if mod in cache:
                how = cache[mod]
            elif mod in local:
                how = "tree"
            else:
                try:
                    how = "python" if importlib.util.find_spec(mod) is not None else None
                except (ImportError, ValueError):
                    how = None
            cache[mod] = how
            if how is None:
                (optional_missing if opt else missing).append(dict(file=rel, module=mod, line=line,
                                                                   why="optional (try/except or laptop-only)" if opt else
                                                                   "not found"))
        rows.append(dict(file=rel, n_imports=len(imps)))
    mods = sorted(k for k, v in cache.items() if v is not None)
    return dict(ok=not missing, missing=missing, optional_missing=optional_missing, n_files=len(rows),
                modules_resolved=mods, python=sys.executable, version=sys.version.split()[0], code=code, list=lst,
                utc=time.strftime("%FT%TZ", time.gmtime()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--code", default=os.environ.get("S5_CODE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
    ap.add_argument("--list", default=os.path.join(HERE, "s8_combo_code_files.txt"))
    a = ap.parse_args(argv)
    res = check(a.code, a.list)
    if a.root:
        d = os.path.join(a.root, "log")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "preflight_%s_%s.json" % (os.environ.get("SLURM_JOB_ID", "x"),
                                                           os.environ.get("SLURM_RESTART_COUNT", "0"))), "w") as fh:
            json.dump(res, fh, indent=1)
    for m in res["missing"]:
        print("PREFLIGHT MISSING: %s line %s: import %s (%s)" % (m["file"], m["line"], m["module"], m["why"]), flush=True)
    for m in res["optional_missing"]:
        print("preflight optional (not fatal): %s line %s: import %s" % (m["file"], m["line"], m["module"]), flush=True)
    print("preflight: %s, %d files, %d modules resolved, python %s" % ("OK" if res["ok"] else "FAILED", res["n_files"],
                                                                      len(res["modules_resolved"]), res["version"]))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
