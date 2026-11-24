"""test_v2_jax_order.py -- MACHINE CHECK for the import-order class (job 30227300: every C0 worker and B_fdspot died on
s5_run's `assert "jax" not in sys.modules`, because v2_train.worker / v2_stageb.fd_spot imported jax BEFORE the lock6
case build).  Static (ast): in every function of this folder that calls case_scheme(...) or BL.run(...), no statement
before that call imports jax, jax.*, v2_ops3d or v2_net (the modules that pull jax in), unless v2_train.pre_jax_solver()
(the s5_run chain, imported the solver's own way) was called before that import.  Runtime: case_scheme refuses
(RuntimeError) when jax is already in sys.modules, instead of dying deep in s5_run.  (d) second occurrence (job
30271409: nnj's assert, imported lazily inside the in-loop twin run): every no-jax-assert module in the static import
closure of the lock run must be in v2_train.PRE_JAX.
    python -B test_v2_jax_order.py"""
import ast
import glob
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
JAXY = ("jax", "v2_ops3d", "v2_net")
NF = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def builds(node):
    if isinstance(node, ast.Call):
        f = node.func
        nm = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
        base = f.value.id if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) else ""
        return nm == "case_scheme" or (nm == "run" and base == "BL")
    return False


def jaxy(node):
    names = []
    if isinstance(node, ast.Import):
        names = [a.name for a in node.names]
    elif isinstance(node, ast.ImportFrom):
        names = [node.module or ""]
    return any(n == m or n.startswith(m + ".") for n in names for m in JAXY)


def violations(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name == "case_scheme":
            continue
        nodes = sorted((n for n in ast.walk(fn) if hasattr(n, "lineno")), key=lambda n: (n.lineno, n.col_offset))
        first = next((n.lineno for n in nodes if builds(n)), None)
        if first is None:
            continue
        pre = next((n.lineno for n in nodes if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", ""))
                    == "pre_jax_solver"), None)               # the s5_run chain imported first: jax may follow it
        bad = [n.lineno for n in nodes if jaxy(n) and n.lineno < first and (pre is None or n.lineno < pre)]
        if bad:
            out.append("%s:%s: jax-pulling import at line(s) %s before the case build at line %d"
                       % (os.path.basename(path), fn.name, bad, first))
    return out


S5 = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(S5))
ENTRY = ("bn_lock_run", "v2_stageb", "v2_train", "v2_passes", "v2_net", "v2_eval")
NOJAX = re.compile(r"""assert\s+["']jax["']\s+not\s+in\s+sys\.modules""")
SKIP = (".git", "env", "legacy", "__pycache__")


def _files():
    files = {}
    for r, ds, fs in os.walk(REPO):
        ds[:] = [d for d in ds if d not in SKIP]
        for f in fs:
            if f.endswith(".py"):
                files.setdefault(f[:-3], []).append(os.path.join(r, f))
    return files


def _imps(path):
    """static imports of a file: import X / from X import Y (lazy ones included) and importlib.import_module(C) with C a
    string literal or a module-level string constant (e31ctx.RUNNER)"""
    try:
        t = ast.parse(open(path, encoding="utf-8", errors="replace").read())
    except SyntaxError:
        return set()
    consts = {n.targets[0].id: n.value.value for n in t.body if isinstance(n, ast.Assign) and len(n.targets) == 1
              and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Constant)
              and isinstance(n.value.value, str)}
    out = set()
    for n in ast.walk(t):
        if isinstance(n, ast.Import):
            for x in n.names:
                out |= {x.name.split(".")[0], x.name.split(".")[-1]}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            out |= {n.module.split(".")[0], n.module.split(".")[-1]} | {x.name for x in n.names}
        elif isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) == "import_module" \
                and n.args:
            a = n.args[0]
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                out.add(a.value.split(".")[-1])
            elif isinstance(a, ast.Name) and a.id in consts:
                out.add(consts[a.id].split(".")[-1])
    return out


def closure(start, files):
    seen, stack = set(), list(start)
    while stack:
        m = stack.pop()
        if m in seen or m not in files:
            continue
        seen.add(m)
        for path in files[m]:
            stack += [x for x in _imps(path) if x in files and x not in seen]
    return seen


def asserting(mods, files):
    return sorted(m for m in mods if any(NOJAX.search(open(path, encoding="utf-8", errors="replace").read())
                                         for path in files[m]))


def assert_modules_reached(pre=None):
    """(need, covered): the no-jax-assert modules in the static import closure of ENTRY (repo-wide, lazy and
    import_module imports followed) and those in the closure of the pre-imported list `pre` (v2_train.PRE_JAX)"""
    files = _files()
    need = asserting(closure(ENTRY, files), files)
    covered = asserting(closure(pre or (), files), files)
    return need, covered


def main():
    files = sorted(glob.glob(os.path.join(HERE, "*.py")))
    v = [x for p in files if not os.path.basename(p).startswith("test_") for x in violations(p)]
    for x in v:
        print("  " + x)
    check("no jax import before a case build in %d files: %d violation(s)" % (len(files), len(v)), not v)
    probe = ("def worker(a, cfg):\n    import jax\n    sch = case_scheme(cfg, 'c', 'r')\n")
    tmp = os.path.join(HERE, "_probe_jax_order.py")
    open(tmp, "w").write(probe)
    try:
        caught = bool(violations(tmp))
    finally:
        os.remove(tmp)
    check("self-test: the 30227300 pattern (import jax; case_scheme) is caught", caught)
    # (d) job 30271409 (second occurrence of the class): the static import closure of the lock run and of this folder's
    # modules; every reached module that asserts jax is not yet imported must be in v2_train.PRE_JAX (imported by
    # pre_jax_solver before the net loads jax).  The 30271409 list (s5_run only, via ltj) fails this check (nnj missing).
    import v2_train as T
    need, cov = assert_modules_reached(T.PRE_JAX)
    check("(d) the no-jax-assert modules of the lock run %s are all covered by importing PRE_JAX %s first (covers %s)"
          % (need, list(T.PRE_JAX), cov), set(need) <= set(cov) and "nnj" in need)
    _, cov_old = assert_modules_reached(("s5_run",))
    check("(d) self-test: the 30271409 list ('s5_run',) leaves %s uncovered" % sorted(set(need) - set(cov_old)),
          "nnj" in set(need) - set(cov_old))
    had = "jax" in sys.modules
    sys.modules.setdefault("jax", type(sys)("jax"))
    try:
        T.case_scheme({}, "TGVk0p2_64", "/nonexistent")
        refused = False
    except RuntimeError:
        refused = True
    finally:
        if not had:
            del sys.modules["jax"]
    check("case_scheme refuses when jax is already imported", refused)
    print("%d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
