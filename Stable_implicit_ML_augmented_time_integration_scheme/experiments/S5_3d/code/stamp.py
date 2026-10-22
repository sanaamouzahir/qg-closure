"""stamp.py -- write the sha256 gate lines of the S5 slurm files (between '#SHA-BEGIN' and '#SHA-END') from the files as
they are now.  Run after any change to a gated file, before the deploy:   python -B code/stamp.py"""
import hashlib
import os

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
ROOT = os.path.dirname(os.path.dirname(S5))
GATED = ["experiments/S5_3d/code/s5_run.py", "integrators/scheme/rhem3.py", "integrators/scheme/march3.py",
         "integrators/scheme/rhem2.py", "integrators/tools/ledger3d.py", "integrators/rhs/jaxfluids_heat.py",
         "integrators/baseline/rk3.py", "integrators/baseline/ark3.py", "integrators/tests/gpu/identity_3d.py",
         "integrators/weights/rhem3_Q23.json", "integrators/weights/rhem2_E3.json", "integrators/weights/SHA256.txt"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def stamp(slurm):
    lines = open(slurm, encoding="utf-8").read().split("\n")
    i, j = lines.index("#SHA-BEGIN (code/stamp.py)"), lines.index("#SHA-END")
    new = ["chk $D/%s %s" % (g, sha(os.path.join(ROOT, g))) for g in GATED]
    lines[i + 1:j] = new
    open(slurm, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    return new


if __name__ == "__main__":
    for s in ("s5_rhem3.slurm", "s5_comparators.slurm"):
        out = stamp(os.path.join(S5, s))
        print("== %s: %d gated files stamped" % (s, len(out)))
