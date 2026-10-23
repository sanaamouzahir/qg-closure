"""stamp.py -- write the sha256 gate lines of the S5 slurm files (between '#SHA-BEGIN' and '#SHA-END') from the files as
they are now.  Run after any change to a gated file, before the deploy:   python -B code/stamp.py"""
import hashlib
import os

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
ROOT = os.path.dirname(os.path.dirname(S5))
GATED = ["experiments/S5_3d/code/s5_run.py", "integrators/scheme/rhem3.py", "integrators/scheme/march3.py",
         "integrators/scheme/rhem2.py", "integrators/tools/ledger3d.py", "integrators/rhs/jaxfluids_heat.py",
         "integrators/baseline/rk3.py", "integrators/baseline/ark3.py", "integrators/tests/gpu/identity_3d.py", "experiments/S5_3d/code/e31ctx.py",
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


COST_EXTRA = ["experiments/S5_3d/code/s5_cost.py", "experiments/S5_3d/code/ctx16.py", "integrators/tools/cost3d.py",
              "integrators/tools/prices3d.py", "integrators/tests/test_price_keys3d.py", "ml3d/nnprice.py",
              "ml3d/models3d.py", "ml3d/features3d.py", "ml3d/fields3d.py",
              "experiments/S5_3d/code/envsnap.py"]


def stamp_list(slurm, files):
    global GATED
    keep = GATED
    GATED = files
    try:
        return stamp(slurm)
    finally:
        GATED = keep


PROBE_EXTRA = ["experiments/S5_3d/code/s5_probe.py", "experiments/S5_3d/code/kcache.py", "experiments/S5_3d/code/jaxstats.py",
               "experiments/S5_3d/code/envsnap.py", "ml3d/stepslog.py"]

WS_EXTRA = ["experiments/S5_3d/code/ws_run.py", "experiments/S5_3d/code/kcache.py", "experiments/S5_3d/code/jaxstats.py",
            "experiments/S5_3d/code/envsnap.py"]

if __name__ == "__main__":
    for s, extra in (("s5_rhem3.slurm", []), ("s5_comparators.slurm", []), ("s5_cost.slurm", COST_EXTRA),
                     ("s5_diag.slurm", []), ("s5_probe.slurm", PROBE_EXTRA), ("ws_warmstart.slurm", WS_EXTRA)):
        out = stamp_list(os.path.join(S5, s), GATED + extra)
        print("== %s: %d gated files stamped" % (s, len(out)))
