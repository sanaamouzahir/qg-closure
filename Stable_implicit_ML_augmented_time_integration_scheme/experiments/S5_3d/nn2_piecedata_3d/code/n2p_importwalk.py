"""n2p_importwalk.py -- the login-node import walk of the n2p dry run (the full-run job's rule, hfa_importwalk.py of
7d011ec2, adapted): which repository modules the job could load from OUTSIDE the stamped tree that n2p_mainall.sha256
does not list.  JAX is never initialised: the
job's module-level import chains (ml3d.g7.n2p, n2rt_halves, a3c -> c3d -> s5_run) are imported (pure python), then every
import statement of
every repository file reached (module level AND inside functions) is resolved STATICALLY (ast + PathFinder.find_spec,
no execution).  Names that do not resolve on the current sys.path (their folder is put on sys.path inside a function at
runtime) are matched by file name against the manifest.
    python -B n2p_importwalk.py [--list-outside F]   (env as n2p.slurm: S5_EXPERIMENTS, N2P_MAIN_ROOT, N2P_MAINALL;
                                                     F <- the outside-tree files reached, sha256 + path relative to
                                                     N2P_MAIN_ROOT: the source of n2p_mainchain.sha256)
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
S5 = os.path.dirname(os.path.dirname(CODE))
SI_ = os.path.dirname(os.path.dirname(S5))
for _d in (SI_, os.path.join(S5, "nn2_retrain_3d", "code"), os.path.join(S5, "ark3_comparator", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import n2rt_halves  # noqa: E402,F401  (its path setup: S5 code, nn12_job, cost_like_1d, fallback_study, a3c ...)
import a3c  # noqa: E402,F401  (the job's costing chain: a3c -> c3d -> s5_run -> e31ctx)
from ml3d.g7 import n2p, n2rt, data  # noqa: E402,F401

SI = os.path.realpath(SI_)
MROOT = os.path.realpath(os.environ["N2P_MAIN_ROOT"])
REPO = ("/integrators/", "/experiments/", "/ml3d/")


def norm(p):
    return os.path.normcase(os.path.realpath(p))


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


man = {}
for line in open(os.environ["N2P_MAINALL"], encoding="utf-8"):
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
KNOWN_UNUSED = {"x3r_switch": "E31 runner, only with the 'x3r' scheme option (never set by this job)"}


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
for extra in ("nnj", "a3c_metrics", "a3c_hunits", "a3c_report", "c3d_report", "fbs", "ctx16", "ml3d.g7.families", "integrators.scheme.rhem3",
              "integrators.rhs.jaxfluids_heat"):                     # the stage modules (imported inside functions)
    f = resolve(extra)
    if f and f.endswith(".py"):
        queue.append(f)
    else:
        walk_fail.append("stage module %s does not resolve" % extra)
tree_base = {}                                                 # every .py of the stamped tree by name (in-tree hits)
for d, _ds, fs in os.walk(os.path.join(SI_, "experiments")):
    for fn in fs:
        if fn.endswith(".py"):
            tree_base.setdefault(fn[:-3], []).append(os.path.join(d, fn))
outside_listed, outside_unlisted, changed, unresolved = set(), set(), set(), {}
while queue:
    f = queue.pop()
    k = norm(f)
    if k in seen:
        continue
    seen.add(k)
    inside = k.startswith(norm(SI) + os.sep) or (os.path.normcase(os.path.abspath(f)).startswith(
        os.path.normcase(os.path.abspath(SI_)) + os.sep) and not k.startswith(norm(MROOT) + os.sep))
    if not inside and is_repo(f):
        if k in man:
            outside_listed.add(f)
            if man[k][0] != sha(f):
                changed.add(f)
        else:
            outside_unlisted.add(f)
    for nm in names_of(f):
        if isinstance(nm, tuple):                              # a relative import's file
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
unres_intree = {n: tree_base[n] for n in unresolved if n in tree_base}
unres_listed = {n: by_base[n] for n in unresolved if n in by_base and n not in tree_base}
unres_unlisted = {n: sorted(v) for n, v in unresolved.items() if n not in by_base and n not in tree_base and
                  n not in KNOWN_UNUSED}
# the runtime-listed candidates are walked and sha-checked too (every same-name file: ambiguous names reported)
for n, rels in unres_listed.items():
    for rel in rels:
        queue.append(os.path.join(MROOT, rel))
while queue:
    f = queue.pop()
    k = norm(f)
    if k in seen:
        continue
    seen.add(k)
    inside = k.startswith(norm(SI) + os.sep) or (os.path.normcase(os.path.abspath(f)).startswith(
        os.path.normcase(os.path.abspath(SI_)) + os.sep) and not k.startswith(norm(MROOT) + os.sep))
    if not inside and is_repo(f):
        if k in man:
            outside_listed.add(f)
            if man[k][0] != sha(f):
                changed.add(f)
        else:
            outside_unlisted.add(f)
    for nm in names_of(f):
        if isinstance(nm, tuple):
            queue.append(nm[1])
            continue
        r = resolve(nm)
        if r is not None and r.endswith(".py") and is_repo(r):
            queue.append(r)
print("== import walk: %d repository files reached; outside the stamped tree: %d listed, %d UNLISTED, %d CHANGED" % (
    len(seen), len(outside_listed), len(outside_unlisted), len(changed)))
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
NL = chr(10)
if "--list-outside" in sys.argv:
    with open(sys.argv[sys.argv.index("--list-outside") + 1], "w", encoding="utf-8", newline=NL) as fh:
        for f in sorted(outside_listed | outside_unlisted):
            fh.write(("%s  %s" + NL) % (sha(f), os.path.relpath(os.path.abspath(f), os.environ["N2P_MAIN_ROOT"]).replace(os.sep, "/")))
sys.exit(2 if walk_fail else (1 if (outside_unlisted or changed or unres_unlisted) else 0))
