"""nkg_stamp.py -- write the sha256 gate lines of nk_guess.slurm (between '#SHA-BEGIN' and '#SHA-END') from the files as
they are now, then run the lane's dry-run checks (experiments/S5_3d/code/dryrun_jobs.check) on that script.
Run after any change to a gated file, before the commit / deploy:   python -B experiments/S5_3d/nk_guess/code/nkg_stamp.py"""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
NKG = os.path.dirname(CODE)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(NKG)))
SLURM = os.path.join(NKG, "nk_guess.slurm")
GATED = ["experiments/S5_3d/nk_guess/code/nk_guess.py", "experiments/S5_3d/nk_pilot/code/nk_pilot.py",
         "integrators/scheme/rhem3_nk.py", "integrators/scheme/rhem3.py", "integrators/scheme/march3.py",
         "integrators/scheme/rhem2.py", "integrators/tools/ledger3d.py", "integrators/rhs/jaxfluids_heat.py",
         "integrators/baseline/rk3.py", "experiments/S5_3d/code/s5_run.py", "experiments/S5_3d/code/e31ctx.py",
         "experiments/S5_3d/code/kcache.py", "integrators/weights/rhem3_Q23.json", "integrators/weights/rhem2_E3.json",
         "integrators/weights/SHA256.txt", "ml3d/features3d.py", "ml3d/models3d.py", "ml3d/fit3d.py",
         "ml3d/fields3d.py", "ml3d/__init__.py"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def stamp():
    lines = open(SLURM, encoding="utf-8").read().split("\n")
    i, j = lines.index("#SHA-BEGIN (nk_guess/code/nkg_stamp.py)"), lines.index("#SHA-END")
    lines[i + 1:j] = ["chk $D/%s %s" % (g, sha(os.path.join(ROOT, g))) for g in GATED]
    open(SLURM, "w", encoding="utf-8", newline="\n").write("\n".join(lines))


if __name__ == "__main__":
    stamp()
    print("== nk_guess.slurm: %d gated files stamped" % len(GATED))
    sys.path.insert(0, os.path.join(ROOT, "experiments", "S5_3d", "code"))
    import dryrun_jobs as DR
    ok = True
    for name, good, msg in DR.check(SLURM):
        ok &= bool(good)
        print("   %-4s %s%s" % ("ok" if good else "FAIL", name, ("  (%s)" % msg) if msg else ""))
    print("== ALL PASS" if ok else "== FAILURES ABOVE")
    sys.exit(0 if ok else 1)
