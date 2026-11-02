"""fbs_stamp.py -- write the sha256 gate lines (between '#SHA-BEGIN (fallback_study/code/fbs_stamp.py)' and '#SHA-END')
of fbs.slurm from the files as they are now (L017: every file the job runs or reads is gated).  The list = the cost
study's gated files (c3d_stamp.GATED: c3d.py, the scheme, the ledger / prices / cost tools, the nets' code, the contexts)
+ this study's files.
    python -B fbs_stamp.py            restamp
    python -B fbs_stamp.py --check    exit 1 when a gate line differs from the file on disk"""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
sys.path.insert(0, os.path.join(os.path.dirname(STUDY), "cost_like_1d", "code"))
import c3d_stamp as CS  # noqa: E402  (pure python: hashlib / os / sys)

SLURMS = ("fbs.slurm",)
BEGIN, END = "#SHA-BEGIN (fallback_study/code/fbs_stamp.py)", "#SHA-END"
OWN = ["experiments/S5_3d/fallback_study/code/fbs.py", "experiments/S5_3d/fallback_study/code/fbs_report.py",
       "experiments/S5_3d/fallback_study/code/fbs_stages.sh"]
SKIP = ("experiments/S5_3d/cost_like_1d/code/c3d_stages.sh", "experiments/S5_3d/cost_like_1d/code/c3d_reuse_stages.sh",
        "experiments/S5_3d/cost_like_1d/code/c3d_highq_stages.sh", "experiments/S5_3d/cost_like_1d/code/c3d_gaps.py",
        "experiments/S5_3d/cost_like_1d/code/c3d_recost.py")          # the cost study's own stages: not run here
GATED = [g for g in CS.GATED if g not in SKIP] + OWN


def sha(rel):
    with open(os.path.join(SI, rel), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def lines():
    return ["chk $D/%s %s" % (g, sha(g)) for g in GATED]


def main(argv):
    check = "--check" in argv
    want = lines()
    bad = 0
    for s in SLURMS:
        p = os.path.join(STUDY, s)
        L = open(p, encoding="utf-8").read().split("\n")
        i, j = L.index(BEGIN), L.index(END)
        if check:
            if L[i + 1:j] != want:
                print("== %s: gates differ from the files" % s)
                bad = 1
            else:
                print("== %s: %d gates ok" % (s, len(want)))
            continue
        L[i + 1:j] = want
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(L))
        print("== %s: %d gated files stamped" % (s, len(want)))
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
