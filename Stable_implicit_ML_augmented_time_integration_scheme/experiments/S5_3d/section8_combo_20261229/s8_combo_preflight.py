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

DECLARED CHANGE 30 Dec (preflight-fix-20261230; INCIDENT_LOG 'preflight false positive', job 35176223 segment 1 stopped
in 15 s on e6_core / e6_scheme / e17_gpu / e2_wrapper / x3_heatpc): an unresolved, non-optional import is classified --
  FATAL  'module scope': the import sits at module scope of a code-list file (not inside a def / lambda): it always
         executes when the file is imported, whatever the module's kind;
  WARN   'repo-local, not deployed': inside a function, and the name is the basename of a .py file of the git repo
         (s8_combo_repo_modules.txt, written by --write-repo-modules from git ls-files, shipped in the code list) that
         is not in the deployed tree.  Such modules are put on sys.path at run time by the code itself (ctx16._paths,
         lk_mg.X3D, jaxfluids_heat.experiments_dir: the INTEGRATORS_EXPERIMENTS overlay of the job's env); the record
         says, for each, whether its repo path exists under $INTEGRATORS_EXPERIMENTS (one stat per path, no walk);
  FATAL  'third-party / not repo-local': inside a function, not a repo module (the mpmath class of 29 Dec).
Optional (try-guarded / laptop-only) imports stay non-fatal as before.  No manifest file -> every unresolved
non-optional import is FATAL (the 29 Dec behaviour: fail-safe).

    python -B s8_combo_preflight.py [--root ROOT] [--code CODE] [--list FILE]
    python -B s8_combo_preflight.py --write-repo-modules      (laptop: regenerate the manifest from git ls-files)"""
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
REPO_MODULES = "s8_combo_repo_modules.txt"          # repo .py paths (relative to the scheme root), from git ls-files
FUNC_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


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


def _scope(node, parents):
    """'function' if the import sits inside a def / async def / lambda (runs only when called), else 'module'"""
    p = parents.get(id(node))
    while p is not None:
        if isinstance(p, FUNC_SCOPES):
            return "function"
        p = parents.get(id(p))
    return "module"


def imports_of(path):
    """[(top-level module, line, optional, scope)] of every absolute import in the file"""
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
                out.append((al.name.split(".")[0], n.lineno, opt(n), _scope(n, parents)))
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.append((n.module.split(".")[0], n.lineno, opt(n), _scope(n, parents)))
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


def repo_modules(path):
    """{module basename: [repo paths]} from the manifest; None if the manifest is absent (then nothing is WARN)"""
    if not os.path.isfile(path):
        return None
    out = {}
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if ln and not ln.startswith("#") and ln.endswith(".py"):
                out.setdefault(os.path.basename(ln)[:-3], []).append(ln)
    return out


def write_repo_modules(code, path):
    """laptop: the manifest = every .py tracked by git under the scheme root (git ls-files, paths from code)"""
    import subprocess
    fs = subprocess.run(["git", "ls-files", "--", "*.py"], cwd=code, check=True, capture_output=True,
                        text=True).stdout.split()
    with open(path, "w", newline="\n") as fh:
        fh.write("# s8_combo_repo_modules.txt -- every .py of the git repo (git ls-files, paths from the scheme root);"
                 " written by s8_combo_preflight.py --write-repo-modules; read by the preflight to tell a repo-local"
                 " module that is not deployed (WARN) from a missing third-party one (FATAL)\n")
        for f in sorted(fs):
            fh.write(f + "\n")
    return len(fs)


def _overlay(paths):
    """repo paths of a not-deployed module that exist under $INTEGRATORS_EXPERIMENTS (the job's experiments overlay)"""
    ov = os.environ.get("INTEGRATORS_EXPERIMENTS")
    if not ov:
        return None
    hit = []
    for p in paths:
        if p.startswith("experiments/") and os.path.isfile(os.path.join(ov, p[len("experiments/"):])):
            hit.append(os.path.join(ov, p[len("experiments/"):]))
    return hit


def check(code, lst, manifest=None):
    local = tree_modules(code)
    repo = repo_modules(manifest or os.path.join(os.path.dirname(os.path.abspath(lst)), REPO_MODULES))
    rows, missing, optional_missing, warn = [], [], [], []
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
        for mod, line, opt, scope in imps:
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
                rec = dict(file=rel, module=mod, line=line, scope=scope)
                if opt:
                    optional_missing.append(dict(rec, why="optional (try/except or laptop-only)"))
                elif scope == "module":
                    missing.append(dict(rec, why="not found (module scope: always executes)"))
                elif repo is not None and mod in repo:
                    warn.append(dict(rec, why="repo-local, not deployed (WARN)", repo_paths=repo[mod],
                                     overlay=_overlay(repo[mod])))
                else:
                    missing.append(dict(rec, why="not found (third-party / not repo-local)"))
        rows.append(dict(file=rel, n_imports=len(imps)))
    mods = sorted(k for k, v in cache.items() if v is not None)
    return dict(ok=not missing, missing=missing, optional_missing=optional_missing, warn=warn,
                repo_manifest=None if repo is None else len(repo), n_files=len(rows),
                modules_resolved=mods, python=sys.executable, version=sys.version.split()[0], code=code, list=lst,
                utc=time.strftime("%FT%TZ", time.gmtime()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--code", default=os.environ.get("S5_CODE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
    ap.add_argument("--list", default=os.path.join(HERE, "s8_combo_code_files.txt"))
    ap.add_argument("--write-repo-modules", action="store_true")
    a = ap.parse_args(argv)
    if a.write_repo_modules:
        n = write_repo_modules(a.code, os.path.join(os.path.dirname(os.path.abspath(a.list)), REPO_MODULES))
        print("preflight: wrote %s (%d repo .py files)" % (REPO_MODULES, n))
        return 0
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
    for m in res["warn"]:
        ov = m["overlay"]
        print("preflight WARN repo-local, not deployed (not fatal): %s line %s: import %s [%s]"
              % (m["file"], m["line"], m["module"], "no INTEGRATORS_EXPERIMENTS" if ov is None else
                 ("overlay: " + ", ".join(ov)) if ov else "NOT in the INTEGRATORS_EXPERIMENTS overlay"), flush=True)
    print("preflight: %s, %d files, %d modules resolved, %d repo-local WARN, python %s"
          % ("OK" if res["ok"] else "FAILED", res["n_files"], len(res["modules_resolved"]), len(res["warn"]),
             res["version"]))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
