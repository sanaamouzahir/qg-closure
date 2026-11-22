"""test_eq_job_paths.py -- regression for job 30085633 (ImportError: 'hermlocked' from the HOME tree's integrators): with a
decoy 'integrators' package (no hermlocked) placed earlier on PYTHONPATH, importing eq_job must bind integrators,
rhem3 and hermlocked to THIS tree.  python -B test_eq_job_paths.py"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def main():
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "integrators", "scheme"))
        for f in ("integrators/__init__.py", "integrators/scheme/__init__.py"):
            open(os.path.join(td, f), "w").close()
        env = dict(os.environ, PYTHONPATH=td)
        code = ("import sys; sys.path.insert(0, %r); sys.path.insert(0, %r); import eq_job, integrators;"
                "from integrators.scheme import hermlocked as HL; import eq_passes as EP;"
                "print(integrators.__file__); print(HL.__file__); print(EP.R3.__file__)") % (td, HERE)
        r = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=300)
        out = r.stdout.strip().splitlines()
        ok = r.returncode == 0 and len(out) == 3 and all(os.path.normcase(os.path.abspath(x)).startswith(
            os.path.normcase(os.path.abspath(SI))) for x in out)
        print("%s eq_job binds integrators to this tree over a decoy on the path: %s %s" % (
            "PASS" if ok else "FAIL", out, r.stderr[-300:]))
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
