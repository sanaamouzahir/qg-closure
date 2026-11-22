"""test_tree_root_first.py -- MACHINE CHECK for the sys.path class (2nd occurrence: stage A' first, then job 30085633, whose
eq_job.py APPENDED the stamped tree root so 'integrators' bound to the home tree (no hermlocked) -> ImportError).
Static (ast, no imports): every JOB ENTRY script (a .py with `if __name__ == "__main__"`) under experiments/S5_3d that puts
the tree root on sys.path must INSERT it at index 0; `sys.path.append(<root>)`, `sys.path.insert(k != 0, <root>)` or
`sys.path.extend([... <root> ...])` is a violation.  <root> = a name in ROOT_NAMES (SI, ROOT, TREE, SI_ROOT, S5_CODE_ROOT,
CODE_ROOT) or any expression that contains one of them / os.environ['S5_CODE_ROOT'].
    python -B test_tree_root_first.py [--only <dir>]     (exit 1 on any violation; the list is printed)"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
ROOT_NAMES = {"SI", "ROOT", "TREE", "SI_ROOT", "S5_CODE_ROOT", "CODE_ROOT"}


def mentions_root(node):
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id in ROOT_NAMES:
            return True
        if isinstance(n, ast.Constant) and n.value == "S5_CODE_ROOT":
            return True
    return False


def is_entry(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name) and \
                n.test.left.id == "__name__":
            return True
    return False


def violations(path):
    try:
        src = open(path, encoding="utf-8").read()
        tree = ast.parse(src)
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return []
    if not is_entry(tree):
        return []
    out = []
    for n in ast.walk(tree):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
            continue
        f = n.func
        if not (isinstance(f.value, ast.Attribute) and f.value.attr == "path" and isinstance(f.value.value, ast.Name)
                and f.value.value.id == "sys"):
            continue
        if f.attr == "append" and n.args and mentions_root(n.args[0]):
            out.append((n.lineno, "sys.path.append(<tree root>)"))
        elif f.attr == "extend" and n.args and mentions_root(n.args[0]):
            out.append((n.lineno, "sys.path.extend(<tree root>)"))
        elif f.attr == "insert" and len(n.args) == 2 and mentions_root(n.args[1]):
            k = n.args[0]
            if not (isinstance(k, ast.Constant) and k.value == 0):
                out.append((n.lineno, "sys.path.insert(%s, <tree root>)" % ast.unparse(k)))
    return out


def scan(top):
    bad = []
    for d, _dirs, files in os.walk(top):
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(d, f)
                for ln, why in violations(p):
                    bad.append((os.path.relpath(p, S5), ln, why))
    return sorted(bad)


def self_test():
    """the rule catches the 30085633 pattern and accepts the fix"""
    old = 'import sys\nSI = "x"\nif SI not in sys.path:\n    sys.path.append(SI)\nif __name__ == "__main__":\n    pass\n'
    new = 'import sys\nSI = "x"\nsys.path.insert(0, SI)\nif __name__ == "__main__":\n    pass\n'
    lib = 'import sys\nsys.path.append(SI)\n'               # not an entry script: not checked
    import tempfile
    res = []
    with tempfile.TemporaryDirectory() as td:
        for name, txt in (("old.py", old), ("new.py", new), ("lib.py", lib)):
            open(os.path.join(td, name), "w").write(txt)
            res.append(len(violations(os.path.join(td, name))))
    return res == [1, 0, 0]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    top = argv[argv.index("--only") + 1] if "--only" in argv else S5
    st = self_test()
    print("%s self-test: the 30085633 pattern is caught, the fix and non-entry modules pass" % ("PASS" if st else "FAIL"))
    bad = scan(top)
    for b in bad:
        print("VIOLATION %s:%d %s" % b)
    print("%s tree root first on sys.path in every job entry script under %s: %d violations" % (
        "PASS" if not bad else "FAIL", os.path.relpath(top, S5) if top != S5 else "experiments/S5_3d", len(bad)))
    return 0 if (st and not bad) else 1


if __name__ == "__main__":
    sys.exit(main())
