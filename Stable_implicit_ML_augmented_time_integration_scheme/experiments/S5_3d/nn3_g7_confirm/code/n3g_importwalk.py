"""n3g_importwalk.py -- the login-node import walk of the dry run (supervisor ruling 2 Nov): which repository modules the
job could load from OUTSIDE the stamped tree that n3g_mainall.sha256 does not list.  JAX is never initialised: the
job's module-level import chain is imported exactly as `n3g.py plan` does (pure python), then every import statement of
every repository file reached (module level AND inside functions) is resolved STATICALLY (ast + PathFinder.find_spec,
no execution).  Names that do not resolve on the current sys.path (their folder is put on sys.path inside a function at
runtime) are matched by file name against the manifest.
    python -B n3g_importwalk.py            (env as n3g.slurm: S5_EXPERIMENTS, N3G_MAIN_ROOT, N3G_MAINALL)
Prints the lists.  Exit 0 = PASS (nothing outside the tree unlisted or changed, every runtime-only name resolved to a
listed or in-tree file, or to a KNOWN_UNUSED name); 1 = FOUND (the lists above); 2 = the walk itself failed (a stage
module did not resolve, or a jax backend was initialised).  Known gaps (not static imports): importlib.import_module of
'e31_run_x4r2_v3' (ml3d/v3/data.py, the same module the chain imports) and the rhem3 addon loader (addon_*.py inside the
stamped tree)."""
import ast
import hashlib
import importlib.machinery as IM
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import n3g  # noqa: E402  (the module-level chain of every stage: ft3d)
import nnj  # noqa: E402,F401  (the run stage's chain, pure python at import: nnj -> s5_run -> e31ctx -> the E31 runner chain)
from ml3d import models3d  # noqa: E402,F401  (the train / run stages' net code; pure python at import, jax lazily)
from ml3d.g7 import nn13_scheme  # noqa: E402,F401  (the learned arm's NaN guard)
from integrators.tools import cost3d  # noqa: E402,F401  (the report's pricing)

SI = os.path.realpath(n3g.SI)
MROOT = os.path.realpath(os.environ["N3G_MAIN_ROOT"])
REPO = ("/integrators/", "/experiments/", "/ml3d/")


def norm(p):
    return os.path.normcase(os.path.realpath(p))


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


man = {}
for line in open(os.environ["N3G_MAINALL"], encoding="utf-8"):
    if line.strip():
        h, rel = line.split(None, 1)
        man[norm(os.path.join(MROOT, rel.strip()))] = (h, rel.strip())
by_base = {}
for k, (h, rel) in man.items():
    by_base.setdefault(os.path.basename(rel)[:-3], []).append(rel)


def is_repo(p):
    lp = norm(p).replace("\\", "/")
    return any(x in lp for x in REPO) and "site-packages" not in lp


def resolve(name):
    """file of module `name` without executing anything: a loaded module's __file__; else PathFinder on sys.path (top
    level) or on the loaded parent package's __path__ (dotted)"""
    m = sys.modules.get(name)
    if m is not None:
        return getattr(m, "__file__", None) or "builtin"
    parts = name.split(".")
    if parts[0] in getattr(sys, "stdlib_module_names", ()) or parts[0] in sys.builtin_module_names:
        return "stdlib"                                        # (also stdlib modules absent on this OS, e.g. fcntl)
    if len(parts) == 1:
        sp = IM.PathFinder.find_spec(name, sys.path)
    else:
        par = sys.modules.get(".".join(parts[:-1]))
        if par is None or not hasattr(par, "__path__"):
            par_file = resolve(".".join(parts[:-1]))
            if par_file in (None, "builtin"):
                return None
            path = [os.path.dirname(par_file)]
        else:
            path = list(par.__path__)
        sp = IM.PathFinder.find_spec(parts[-1], path)
    if sp is None:
        return None
    return sp.origin or "namespace"


# runtime-only names this job never imports, with the reason (reviewed, 2 Nov)
KNOWN_UNUSED = {"x3r_switch": "E31 runner, only with the 'x3r' scheme option (never set by this job)",
                "x1_gcro_block": "X1 x1_run.py (inside a function), reached only through E31 WINS/wins_arms.py, which the "
                                 "runner imports only with a WINS option token (e31_run_x4r2_v3.py:2733; never set by this "
                                 "job); the file is absent on ORCD (dry run of cc220fc3)"}


def names_of(path):
    try:
        tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    except (SyntaxError, UnicodeDecodeError, OSError):
        return []
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom) and not n.level and n.module:
            out.append(n.module)
            out += ["%s.%s" % (n.module, a.name) for a in n.names if a.name != "*"]
        elif isinstance(n, ast.ImportFrom) and n.level:        # relative: resolved against the importing file's package
            base = os.path.dirname(path)
            for _ in range(n.level - 1):
                base = os.path.dirname(base)
            mods = ([n.module] if n.module else []) + (["%s.%s" % (n.module, a.name) if n.module else a.name
                                                         for a in n.names if a.name != "*"])
            for mm in mods:
                cand = os.path.join(base, *mm.split("."))
                for c in (cand + ".py", os.path.join(cand, "__init__.py")):
                    if os.path.isfile(c):
                        out.append(("FILE", c))
    return out


seen, queue = set(), []
for nm, m in list(sys.modules.items()):
    f = getattr(m, "__file__", None)
    if f and f.endswith(".py") and is_repo(f):
        queue.append(f)
walk_fail = []
for extra in ("nnj", "ft3d", "c3d", "s5_run"):   # the stage modules (imported by the stages)
    f = resolve(extra)
    if f and f.endswith(".py"):
        queue.append(f)
    else:
        walk_fail.append("stage module %s does not resolve" % extra)
tree_base = {}                                                 # every .py of the stamped tree by name (in-tree hits)
for d, _ds, fs in os.walk(os.path.join(n3g.SI, "experiments")):
    for fn in fs:
        if fn.endswith(".py"):
            tree_base.setdefault(fn[:-3], []).append(os.path.join(d, fn))
outside_listed, outside_unlisted, changed, unresolved = set(), set(), set(), {}


def drain():
    while queue:
        f = queue.pop()
        k = norm(f)
        if k in seen:
            continue
        seen.add(k)
        inside = k.startswith(norm(SI) + os.sep) or (os.path.normcase(os.path.abspath(f)).startswith(
            os.path.normcase(os.path.abspath(n3g.SI)) + os.sep) and not k.startswith(norm(MROOT) + os.sep))
        if not inside and is_repo(f):
            if k in man:
                outside_listed.add(f)
                if man[k][0] != sha(f):
                    changed.add(f)
            else:
                outside_unlisted.add(f)
        for nm in names_of(f):
            if isinstance(nm, tuple):                          # a relative import's file
                queue.append(nm[1])
                continue
            r = resolve(nm)
            if r is None:
                top = nm.split(".")[0]
                if resolve(top) is None:
                    unresolved.setdefault(top, set()).add(os.path.basename(f))
                continue
            if r.endswith(".py") and is_repo(r):
                queue.append(r)


# to a fixpoint: a runtime-only name is first matched to the main tree's listed files (the E31 chain puts main-tree
# folders on sys.path at runtime), and every same-name candidate is walked and sha-checked (its own runtime-only names
# then join the set); only a name with no listed file may resolve to a file of the stamped tree (e.g. p3_cases)
done_names = set()
while True:
    drain()
    new_names = [n for n in unresolved if n in by_base and n not in done_names]
    if not new_names:
        break
    for n in new_names:
        done_names.add(n)
        for rel in by_base[n]:
            queue.append(os.path.join(MROOT, rel))
unres_listed = {n: by_base[n] for n in unresolved if n in by_base}
unres_intree = {n: tree_base[n] for n in unresolved if n not in by_base and n in tree_base}
unres_unlisted = {n: sorted(v) for n, v in unresolved.items() if n not in by_base and n not in tree_base and
                  n not in KNOWN_UNUSED}
print("== import walk: %d repository files reached; outside the stamped tree: %d listed, %d UNLISTED, %d CHANGED" % (
    len(seen), len(outside_listed), len(outside_unlisted), len(changed)))
for f in sorted(outside_listed):
    print("LISTED %s" % f)
for f in sorted(outside_unlisted):
    print("UNLISTED %s" % f)
for f in sorted(changed):
    print("CHANGED %s" % f)
print("== names resolved only at runtime (sys.path set inside a function), a same-name file IS listed: %d" % len(
    unres_listed))
for n, v in sorted(unres_listed.items()):
    print("RUNTIME-LISTED %s -> %s%s (walked and sha-checked)" % (n, ", ".join(v),
                                                                  "  [AMBIGUOUS name]" if len(v) > 1 else ""))
for n, v in sorted(unres_intree.items()):
    print("RUNTIME-IN-TREE %s -> %s" % (n, ", ".join(v)))
for n in sorted(set(unresolved) & set(KNOWN_UNUSED)):
    print("RUNTIME-KNOWN-UNUSED %s: %s" % (n, KNOWN_UNUSED[n]))
print("== names resolved only at runtime with NO listed file of that name: %d" % len(unres_unlisted))
for n, v in sorted(unres_unlisted.items()):
    print("RUNTIME-UNLISTED %s (imported in %s)" % (n, ", ".join(v[:4])))
jax_init = bool(getattr(sys.modules.get("jax._src.xla_bridge"), "_backends", {}))
print("== jax imported: %s; jax backends initialised: %s" % ("jax" in sys.modules, jax_init))
if jax_init:
    walk_fail.append("a jax backend was initialised")
for w in walk_fail:
    print("WALK-FAIL %s" % w)
sys.exit(2 if walk_fail else (1 if (outside_unlisted or changed or unres_unlisted) else 0))
