"""sp_import_check.py -- import-only check of every child entry the step-probe / stage-2 jobs launch (no compute, no
device: JAX_PLATFORMS=cpu, nothing called but module top levels and the lean-job import chain).

For each child script: a fresh subprocess sets the paths exactly as the child's launcher does (sp_v2_chain / tg2_chain
module top level + the child's own top level, loaded as a module, NOT as __main__), loads the lean-job chain
(cs_case._stack) when the child reaches ljc, then imports every module named by an import statement ANYWHERE in the
child and in the tree modules it imports (function-level imports included, two levels deep).  A name that does not
resolve is reported with the file and line that imports it.

    python -B sp_import_check.py --tree S5_ROOT [--out report.json]
"""
import argparse
import ast
import json
import os
import subprocess
import sys

CHILD = r'''
import ast, importlib, importlib.util, json, os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")
tree, launcher, script, stack = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
res = dict(script=os.path.basename(script), launcher=os.path.basename(launcher), ok=True, missing=[], errors=[])
def load(path, name):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m
try:
    sys.path.insert(0, os.path.dirname(launcher))
    load(launcher, "_launcher_under_check")
    sys.path.insert(0, os.path.dirname(script))
    load(script, "_child_under_check")
except Exception as ex:
    res["ok"] = False
    res["errors"].append("top level: %s: %s" % (type(ex).__name__, ex))
if stack:
    try:
        import cs_case as CC
        CC._stack()
        CC.ljc._jax()
    except Exception as ex:
        res["ok"] = False
        res["errors"].append("lean-job chain (cs_case._stack + ljc._jax, the rho / setup child's first calls): %s: %s"
                             % (type(ex).__name__, ex))
def names(path):
    out = []
    try:
        t = ast.parse(open(path, encoding="utf-8").read())
    except Exception:
        return out
    for n in ast.walk(t):
        if isinstance(n, ast.Import):
            out += [(a.name, n.lineno) for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            out.append((n.module, n.lineno))
    return out
seen, todo, depth = set(), [(script, 0)], 2
while todo:
    path, d = todo.pop()
    for nm, ln in names(path):
        if (nm, path) in seen:
            continue
        seen.add((nm, path))
        try:
            m = importlib.import_module(nm)
        except Exception as ex:
            res["ok"] = False
            res["missing"].append(dict(name=nm, file=os.path.relpath(path, tree), line=ln,
                                       error="%s: %s" % (type(ex).__name__, str(ex)[:200])))
            continue
        f = getattr(m, "__file__", None) or ""
        if d < depth and f.startswith(tree) and f.endswith(".py"):
            todo.append((f, d + 1))
print("IMPORTCHECK " + json.dumps(res))
'''

GATE_DIRS = ("herm_step_probe_20261208/", "lean_two_jobs/code/", "nn2_inloop1/cs16/", "big1_tgv2d_20261203/",
             "nn2_inloop1/benign_v1/", "v2_trainer_20261122/")

ENTRIES = [
    ("sp_v2_chain.py", "sp_v2_rho.py", True),
    ("sp_v2_chain.py", "sp_tg_run.py", False),
    ("sp_v2_chain.py", "sp_v2_job.py", False),
    ("sp_v2_chain.py", "sp_tg_job.py", False),
    ("sp_v2_chain.py", "../nn2_inloop1/cs16/cs_case.py", True),
    ("sp_tg256_chain.py", "sp_tg_run.py", False),
    ("s2_job.py", "s2_gen.py", False),
    ("s2_job.py", "s2_records.py", False),
    ("s2_job.py", "s2_job.py", False),
    ("sp_v2_chain.py", "s2_gen.py", False),          # stage 2 on the v2 cases: gen children through sp_v2_chain entry
    ("s2_job.py", "s2_cases_from_v2.py", False),
    ("sp_v2_chain.py", "../v2_trainer_20261122/v2_stageb.py", False),   # the gen module the v2 gates run (2-D / 3-D)
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--only", nargs="*", default=None, help="check only these child scripts (basenames)")
    ap.add_argument("--gate", action="store_true", help="rc 1 only on top-level / chain errors (the static name list is reported, not blocking: function-level imports "
                                                          "rely on run-time path setup)")
    a = ap.parse_args(argv)
    here = os.path.join(a.tree, "experiments", "S5_3d", "herm_step_probe_20261208")
    rows = []
    for launcher, script, stack in ENTRIES:
        if a.only and os.path.basename(script) not in a.only:
            continue
        lp, sp = os.path.normpath(os.path.join(here, launcher)), os.path.normpath(os.path.join(here, script))
        if not os.path.isfile(sp):
            rows.append(dict(script=script, ok=False, errors=["file absent"]))
            continue
        env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1")
        p = subprocess.run([a.python, "-B", "-c", CHILD, a.tree, lp, sp, "1" if stack else "0"], cwd=a.tree, env=env,
                           capture_output=True, text=True, timeout=300)
        line = [x for x in p.stdout.splitlines() if x.startswith("IMPORTCHECK ")]
        r = json.loads(line[-1][12:]) if line else dict(script=script, ok=False,
                                                         errors=["no report; rc %s; %s" % (p.returncode, p.stderr[-800:])])
        rows.append(r)
        print("%-40s %s  missing %d  errors %s" % (script, "OK  " if r["ok"] else "FAIL", len(r.get("missing", [])),
                                                    r.get("errors")), flush=True)
        for m in r.get("missing", []):
            print("    %s (%s:%s) %s" % (m["name"], m["file"], m["line"], m["error"]), flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rows, fh, indent=1)
    if not a.gate:
        return 0 if all(r["ok"] for r in rows) else 1
    bad = []
    for r in rows:
        bad += ["%s: %s" % (r.get("script"), e) for e in r.get("errors", [])]

    print("IMPORT GATE %s: %d blocking (%s)" % ("OK" if not bad else "FAIL", len(bad), "; ".join(bad[:10])), flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
