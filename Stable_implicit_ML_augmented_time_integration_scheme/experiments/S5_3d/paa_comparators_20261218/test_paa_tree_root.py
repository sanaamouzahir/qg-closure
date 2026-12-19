"""test_paa_tree_root.py -- job 33650012 (18 Dec): pa_ark must import `integrators` from the deployed tree even when a
stale `integrators` package (the venv's jax_fvm_parent.pth home copy, no ark4.py) sits on the path ahead of it.
Uses the real pa_ark.py and the real tree (no jax).  Run with S5_CODE_ROOT = a checkout of the deployed tree:
    python -I test_paa_tree_root.py"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SROOT = os.environ.get("S5_CODE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OK = []


def check(name, cond, info=""):
    OK.append((name, bool(cond)))
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, info))


def run(code, stale):
    # the stale copy goes FIRST on sys.path, as a .pth entry would put it ahead of the tree in a fresh interpreter
    pre = "import sys, os; sys.path[:0] = [%r, %r]\n" % (stale, HERE)
    e = dict(os.environ, S5_CODE_ROOT=SROOT, PAA_JOB="2", PAB_CUT="")
    r = subprocess.run([sys.executable, "-I", "-c", pre + code], cwd=HERE, env=e, capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


with tempfile.TemporaryDirectory() as stale:
    os.makedirs(os.path.join(stale, "integrators", "baseline"))
    open(os.path.join(stale, "integrators", "__init__.py"), "w").write("STALE = True\n")
    open(os.path.join(stale, "integrators", "baseline", "__init__.py"), "w").write("")
    open(os.path.join(stale, "integrators", "baseline", "ark3.py"), "w").write("STALE = True\n")

    # 0 the failure reproduces without pa_ark: the stale copy wins, ark4 is missing
    rc, out, err = run("from integrators.baseline import ark4\n", stale)
    check("stale copy ahead of the tree -> ImportError ark4 (the 33650012 failure)", rc != 0 and "ark4" in err, err[-200:])

    # 1 importing pa_ark puts the tree first: integrators, ark3, ark4 all resolve inside SROOT
    rc, out, err = run("""
import pa_ark as A
import integrators
from integrators.baseline import ark3, ark4
print(json.dumps(dict(i=integrators.__file__, a3=ark3.__file__, a4=ark4.__file__, stale=hasattr(ark3, 'STALE'))))
""".replace("import pa_ark", "import json\nimport pa_ark"), stale)
    d = json.loads(out.splitlines()[-1]) if rc == 0 and out else {}
    root = os.path.realpath(SROOT)
    inside = lambda p: bool(p) and os.path.realpath(p).startswith(root + os.sep)
    check("after import pa_ark: integrators from the tree", inside(d.get("i")), (d, err[-300:]))
    check("after import pa_ark: ark3 from the tree (not the stale copy)", inside(d.get("a3")) and not d.get("stale"), d)
    check("after import pa_ark: ark4 importable from the tree", inside(d.get("a4")), d)

    # 2 the guard: integrators already bound to the stale copy before pa_ark loads -> pa_ark refuses (SystemExit)
    rc, out, err = run("import integrators\nimport pa_ark\n", stale)
    check("integrators pre-bound to a non-tree copy -> pa_ark STOP", rc != 0 and "STOP integrators" in err, err[-200:])

print("\n%d / %d passed" % (sum(v for _, v in OK), len(OK)))
sys.exit(0 if all(v for _, v in OK) else 1)
