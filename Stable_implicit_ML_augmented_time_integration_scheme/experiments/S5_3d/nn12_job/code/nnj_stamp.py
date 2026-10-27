"""nnj_stamp.py -- write the sha256 gate lines of nnj.slurm (between '#SHA-BEGIN' and '#SHA-END') from the files as they are
now.  Run after any change to a gated file, before the commit / deploy:
    python -B experiments/S5_3d/nn12_job/code/nnj_stamp.py"""
import hashlib
import os

CODE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.dirname(CODE)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(JOB)))
SLURM = os.path.join(JOB, "nnj.slurm")
GATED = ["experiments/S5_3d/nn12_job/code/nnj.py", "experiments/S5_3d/nn12_job/code/nnj_table.py",
         "experiments/S5_3d/nn12_job/code/nnj_plots.py", "ml3d/nn12.py", "ml3d/nn12_train.py",
         "integrators/scheme/rhem3.py", "integrators/scheme/march3.py", "integrators/scheme/rhem2.py",
         "integrators/tools/ledger3d.py", "integrators/rhs/jaxfluids_heat.py", "integrators/baseline/rk3.py",
         "integrators/baseline/ark3.py", "experiments/S5_3d/code/s5_run.py", "experiments/S5_3d/code/e31ctx.py",
         "experiments/S5_3d/code/kcache.py", "integrators/weights/rhem3_Q23.json", "integrators/weights/rhem2_E3.json",
         "integrators/weights/SHA256.txt", "ml3d/features3d.py", "ml3d/models3d.py", "ml3d/fields3d.py",
         "ml3d/__init__.py"]
BEGIN = "#SHA-BEGIN (nn12_job/code/nnj_stamp.py)"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    lines = open(SLURM, encoding="utf-8").read().split("\n")
    i, j = lines.index(BEGIN), lines.index("#SHA-END")
    lines[i + 1:j] = ["chk $D/%s %s" % (g, sha(os.path.join(ROOT, g))) for g in GATED]
    open(SLURM, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    for g in GATED:
        b = open(os.path.join(ROOT, g), "rb").read()
        assert b"\r" not in b, ("CR byte in", g)
    print("stamped %d gates into %s" % (len(GATED), SLURM))


if __name__ == "__main__":
    main()
