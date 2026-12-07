"""test_lk_tree.py -- job 30414884 regression (the exit-rule-off arm imported `integrators` from the HOME checkout put on
sys.path by the venv's .pth): with a DECOY `integrators` package FIRST on PYTHONPATH,
  (a) a child launched through `lk_chain.py entry` resolves integrators / integrators.scheme from THIS tree;
  (b) importing lk_herm_arm (its module top) puts this tree first: integrators from this tree;
  (c) tree_check flags the decoy when the guard is bypassed (plain import with the decoy first);
  (d) the resume audit (lk_job.resumeaudit) passes when only RESUME_ALLOWED files differ and no late phase ran, and
      refuses on any other changed file, on a late phase, and on a wrong LK_RESUME_FROM (the old pin kept, never deleted).
Light: plain python children (no jax).
    python -B test_lk_tree.py"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-12s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def decoy():
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "integrators", "scheme"))
    open(os.path.join(d, "integrators", "__init__.py"), "w").write("DECOY = True\n")
    open(os.path.join(d, "integrators", "scheme", "__init__.py"), "w").write("DECOY = True\n")
    return d


def child(code_or_script, env, args=()):
    cmd = [sys.executable, "-B"] + ([code_or_script] + list(args) if code_or_script.endswith(".py") else
                                    ["-c", code_or_script])
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300, cwd=tempfile.gettempdir())
    return r.returncode, r.stdout, r.stderr


def t_paths():
    dec = decoy()
    env = dict(os.environ, PYTHONPATH=dec + os.pathsep + os.environ.get("PYTHONPATH", ""), S5_CODE_ROOT=SI)
    env.pop("JAX_ENABLE_X64", None)
    probe = os.path.join(tempfile.mkdtemp(), "probe_tree.py")
    open(probe, "w").write("import integrators, integrators.scheme\nprint('TREE', integrators.__file__, "
                           "integrators.scheme.__file__)\n")
    rc, out, err = child(os.path.join(HERE, "lk_chain.py"), env, ["entry", probe])
    line = [x for x in out.splitlines() if x.startswith("TREE")]
    root = os.path.realpath(SI)
    ok_a = rc == 0 and line and all(os.path.realpath(p).startswith(root + os.sep) for p in line[0].split()[1:])
    check("entry", ok_a, rc=rc, line=line, err=err[-300:] if not ok_a else "")
    code = ("import sys; sys.path.insert(0, %r); import lk_herm_arm, integrators; print('TREE', integrators.__file__)"
            % HERE)
    rc, out, err = child(code, env)
    line = [x for x in out.splitlines() if x.startswith("TREE")]
    ok_b = rc == 0 and line and os.path.realpath(line[0].split()[1]).startswith(root + os.sep)
    check("herm_arm", ok_b, rc=rc, line=line, err=err[-300:] if not ok_b else "")
    code = ("import sys; sys.path.insert(0, %r); import integrators, integrators.scheme; import lk_chain as L; "
            "print('BAD', L.tree_check(require=('integrators',)))" % HERE)
    rc, out, err = child(code, env)
    line = [x for x in out.splitlines() if x.startswith("BAD")]
    ok_c = rc == 0 and line and os.path.basename(dec) in line[0]
    check("decoy_seen", ok_c, rc=rc, line=[x[:160] for x in line])


def t_resume():
    import lk_job as J
    base = tempfile.mkdtemp()
    tree = os.path.join(base, "tree")
    lst = [x.strip() for x in open(os.path.join(HERE, "lk_chain_code_files.txt")) if x.strip() and not x.startswith("#")]
    for f in lst:                                               # a copy of the code list's files = the "new" tree
        dst = os.path.join(tree, *f.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(SI, *f.split("/")), dst)

    def run(old_changes, late=False, want="OLD"):
        out = tempfile.mkdtemp()
        for d in ("done", "checks"):
            os.makedirs(os.path.join(out, d))
        with open(os.path.join(out, "CODE_SHA256_lk.txt"), "w") as fh:
            for f in lst:
                h = J.sha(os.path.join(tree, *f.split("/")))
                fh.write("%s  %s\n" % ("0" * 64 if f in old_changes else h, f))
        open(os.path.join(out, "TREE_lk.txt"), "w").write("OLD\n")
        for ph in ("gate", "stage", "build", "plan") + (("smoke",) if late else ()):
            json.dump(dict(ok=True), open(os.path.join(out, "done", "phase_%s.json" % ph), "w"))
        os.environ.update(LK_TREE="NEW", S5_CODE_ROOT=tree, LK_RESUME_FROM=want)
        rc = J.resumeaudit(argparse.Namespace(out=out, grid=256), None)
        kept = os.path.isfile(os.path.join(out, "CODE_SHA256_lk.txt.OLD")) if rc == 0 else os.path.isfile(
            os.path.join(out, "CODE_SHA256_lk.txt"))
        return rc, kept
    allowed = list(J.RESUME_ALLOWED)
    r_ok = run(allowed)
    r_other = run(allowed + ["experiments/S5_3d/lean_two_jobs/code/ljc.py"])
    r_late = run(allowed, late=True)
    r_want = run(allowed, want="SOMETHING_ELSE")
    for k in ("LK_TREE", "S5_CODE_ROOT", "LK_RESUME_FROM"):
        os.environ.pop(k, None)
    check("resume", r_ok == (0, True) and r_other[0] == 2 and r_late[0] == 2 and r_want[0] == 2 and
          all(x[1] for x in (r_other, r_late, r_want)),
          allowed_only=r_ok, other_file=r_other, late_phase=r_late, wrong_pin=r_want)


def main():
    for t in (t_paths, t_resume):
        try:
            t()
        except Exception as ex:                                       # noqa: BLE001
            import traceback
            check(t.__name__[2:], False, error="%s: %s" % (type(ex).__name__, ex), tb=traceback.format_exc()[-600:])
    bad = [k for k, v in RES.items() if not v["ok"]]
    print("test_lk_tree: %d checks, failed %s" % (len(RES), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
