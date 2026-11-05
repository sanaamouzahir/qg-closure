"""lrf_stamp.py -- write the sha256 gate lines of ../lrf.slurm (between '#SHA-BEGIN (long_rk3_flow/code/lrf_stamp.py)'
and '#SHA-END') from the files as committed: the sha is taken of the bytes with CR removed (the tree is LF-pinned by
.gitattributes; deploy.sh ships the committed LF bytes).  Gated: this study's code + every in-tree module of the number
path (s5_run -> e31ctx / kcache, rk3, jaxfluids_heat -> rhem2, ml3d fields) + the main-tree chain manifest.
    python -B lrf_stamp.py            restamp
    python -B lrf_stamp.py --check    exit 1 when a gate line differs"""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
SLURM = os.path.join(STUDY, "lrf.slurm")
BEGIN, END = "#SHA-BEGIN (long_rk3_flow/code/lrf_stamp.py)", "#SHA-END"
GATED = ["experiments/S5_3d/long_rk3_flow/code/lrf.py",
         "experiments/S5_3d/long_rk3_flow/code/lrf_ops.py",
         "experiments/S5_3d/long_rk3_flow/code/lrf_plots.py",
         "experiments/S5_3d/code/s5_run.py",
         "experiments/S5_3d/code/e31ctx.py",
         "experiments/S5_3d/code/kcache.py",
         "integrators/baseline/rk3.py",
         "integrators/rhs/jaxfluids_heat.py",
         "integrators/scheme/rhem2.py",
         "ml3d/__init__.py",
         "ml3d/fields3d.py",
         "ml3d/features3d.py",
         "experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256"]


def sha(rel):
    with open(os.path.join(SI, rel), "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r", b"")).hexdigest()


def lines():
    return ["chk $D/%s %s" % (g, sha(g)) for g in GATED]


def main(argv):
    with open(SLURM, "rb") as fh:
        L = fh.read().replace(b"\r", b"").decode("utf-8").split("\n")
    i, j = L.index(BEGIN), L.index(END)
    want = lines()
    if "--check" in argv:
        ok = L[i + 1:j] == want
        print("== lrf.slurm: %s" % ("%d gates ok" % len(want) if ok else "gates differ from the files"))
        return 0 if ok else 1
    L[i + 1:j] = want
    with open(SLURM, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("== lrf.slurm: %d gated files stamped" % len(want))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
