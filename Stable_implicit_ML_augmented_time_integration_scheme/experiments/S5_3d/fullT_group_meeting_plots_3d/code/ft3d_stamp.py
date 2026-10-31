"""ft3d_stamp.py -- write the sha256 gate lines (between '#SHA-BEGIN (fullT_group_meeting_plots_3d/code/ft3d_stamp.py)' and
'#SHA-END') of ft3d.slurm from the files as they are now (L017: every file the job runs or reads is gated).  The gated set
= the cost lane's gated set (cost_like_1d/code/c3d_stamp.GATED, the same code path) + this study's files.
    python -B ft3d_stamp.py            restamp
    python -B ft3d_stamp.py --check    exit 1 when a gate line differs from the file on disk"""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
sys.path.insert(0, os.path.join(os.path.dirname(STUDY), "cost_like_1d", "code"))
import c3d_stamp as CS  # noqa: E402

SLURMS = ("ft3d.slurm",)
BEGIN, END = "#SHA-BEGIN (fullT_group_meeting_plots_3d/code/ft3d_stamp.py)", "#SHA-END"
OWN = ["experiments/S5_3d/fullT_group_meeting_plots_3d/code/ft3d.py",
       "experiments/S5_3d/fullT_group_meeting_plots_3d/code/ft3d_plots.py",
       "experiments/S5_3d/fullT_group_meeting_plots_3d/code/ft3d_stages.sh"]
GATED = OWN + [g for g in CS.GATED if g not in OWN]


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
