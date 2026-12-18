"""test_kh2d_all_oneproc.py -- machine check (18 Dec, 33614779): herm_hermes installs a case's transport law
process-globally and refuses a second case in the same process ("transport already installed with C1").  So in
hm_kh2d_all no loop over cases (a for loop over CASES / G_CASES) may build a case in its own process: no PA.build,
g8_case, make_integ or _march call inside such a loop; per-case work goes to a subprocess (phase gatecase), and
gatecase binds exactly one case (a.case) and has no case loop.  NEGATIVE TEST first: the check must fire on
fixtures/bad_oneproc_fixture.py.  Stdlib only (ast).  Exit 0 = ok."""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILDERS = ("build", "g8_case", "make_integ", "_march", "build_case")
CASE_SETS = ("CASES", "G_CASES", "CASES.items()", "CASES.keys()", "list(CASES)", "tuple(CASES)", "sorted(CASES)")


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def check(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    bad = []
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for fn in fns.values():
        for loop in [n for n in ast.walk(fn) if isinstance(n, ast.For)]:
            it = ast.unparse(loop.iter)
            if it not in CASE_SETS:                     # a loop over the case set (rungs of ONE case are fine)
                continue
            for c in [n for n in ast.walk(loop) if isinstance(n, ast.Call)]:
                if _name(c.func) in BUILDERS:
                    bad.append("%s line %d: %s() inside a loop over %s (one process, several cases)"
                               % (fn.name, c.lineno, _name(c.func), it))
    gc = fns.get("gatecase")
    if gc is None:
        bad.append("no gatecase phase")
    else:
        src = ast.unparse(gc)
        if "a.case" not in src:
            bad.append("gatecase does not bind its single case from a.case")
        if any(isinstance(n, ast.For) and ast.unparse(n.iter) in CASE_SETS for n in ast.walk(gc)):
            bad.append("gatecase loops over cases")
    if "gate" in fns and '"gatecase"' not in ast.unparse(fns["gate"]).replace("'", '"'):
        bad.append("gate does not launch the per-case subprocess")
    return bad


def main():
    neg = check(os.path.join(HERE, "fixtures", "bad_oneproc_fixture.py"))
    print("negative test (bad_oneproc_fixture.py):", "FIRES (%d)" % len(neg) if neg else "SILENT")
    real = check(os.path.join(HERE, "hm_kh2d_all.py"))
    print("test_kh2d_all_oneproc (hm_kh2d_all):", "OK" if not real else "FAIL")
    for m in real:
        print("  " + m)
    return 0 if neg and not real else 1


if __name__ == "__main__":
    sys.exit(main())
