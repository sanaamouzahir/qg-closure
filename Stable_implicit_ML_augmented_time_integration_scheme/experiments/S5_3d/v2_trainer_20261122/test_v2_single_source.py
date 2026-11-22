"""test_v2_single_source.py -- MACHINE CHECK (main, 22 Nov): the v2 run-time loop is eq_passes' (single source).
Static (ast): v2_passes.py must import eq_passes, must NOT define any top-level function or class whose name exists at
top level in eq_passes.py, and must not contain a pass loop of its own (no 'for it in range(' and no '_Reject(').
    python -B test_v2_single_source.py"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EQ = os.path.join(os.path.dirname(HERE), "eqerr_20261122", "eq_passes.py")


def names(path):
    t = ast.parse(open(path, encoding="utf-8").read())
    return {n.name for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}, t


def main():
    eqn, _ = names(EQ)
    src = open(os.path.join(HERE, "v2_passes.py"), encoding="utf-8").read()
    v2n, t = names(os.path.join(HERE, "v2_passes.py"))
    dup = sorted(eqn & v2n)
    imp = any(isinstance(n, (ast.Import, ast.ImportFrom)) and "eq_passes" in ast.dump(n) for n in ast.walk(t))
    loop = ("for it in range(" in src) or ("_Reject(" in src)
    nf = 0
    for name, ok in (("v2_passes imports eq_passes", imp), ("no eq_passes name re-defined %s" % dup, not dup),
                     ("no pass loop of its own", not loop)):
        print("%s %s" % ("PASS" if ok else "FAIL", name))
        nf += not ok
    print("%d failed" % nf)
    return nf


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
