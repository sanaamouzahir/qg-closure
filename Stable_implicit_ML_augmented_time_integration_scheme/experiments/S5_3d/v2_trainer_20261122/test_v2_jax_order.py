"""test_v2_jax_order.py -- MACHINE CHECK for the import-order class (job 30227300: every C0 worker and B_fdspot died on
s5_run's `assert "jax" not in sys.modules`, because v2_train.worker / v2_stageb.fd_spot imported jax BEFORE the lock6
case build).  Static (ast): in every function of this folder that calls case_scheme(...) or BL.run(...), no statement
before that call imports jax, jax.*, v2_ops3d or v2_net (the modules that pull jax in), unless v2_train.pre_jax_solver()
(the s5_run chain, imported the solver's own way) was called before that import.  Runtime: case_scheme refuses
(RuntimeError) when jax is already in sys.modules, instead of dying deep in s5_run.
    python -B test_v2_jax_order.py"""
import ast
import glob
import os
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
    import v2_train as T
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
