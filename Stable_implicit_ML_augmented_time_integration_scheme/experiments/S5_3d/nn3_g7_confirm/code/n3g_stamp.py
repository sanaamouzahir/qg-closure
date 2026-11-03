"""n3g_stamp.py -- write the sha256 gate lines (between '#SHA-BEGIN (nn3_g7_confirm/code/n3g_stamp.py)' and '#SHA-END') of
n3g.slurm from the files as they are now (L017).  The list = this study's files + the reused drivers (ft3d.py, the NaN
guard nn13_scheme.py, features / models) + the cost lane's gated set (c3d_stamp.GATED, minus its stage scripts).
    python -B n3g_stamp.py            restamp
    python -B n3g_stamp.py --check    exit 1 when a gate line differs from the file on disk"""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
sys.path.insert(0, os.path.join(os.path.dirname(STUDY), "cost_like_1d", "code"))
import c3d_stamp as CS  # noqa: E402

SLURMS = ("n3g.slurm",)
BEGIN, END = "#SHA-BEGIN (nn3_g7_confirm/code/n3g_stamp.py)", "#SHA-END"
_S = "experiments/S5_3d/nn3_g7_confirm/code/"
OWN = [_S + "n3g.py", _S + "n3g_stages.sh", _S + "n3g_estdata.sha256", _S + "n3g_mainchain.sha256",
       _S + "n3g_mainall.sha256", _S + "n3g_importwalk.py",
       "experiments/S5_3d/fullT_group_meeting_plots_3d/code/ft3d.py", "ml3d/g7/nn13_scheme.py"]
SKIP = ("experiments/S5_3d/cost_like_1d/code/c3d_stages.sh", "experiments/S5_3d/cost_like_1d/code/c3d_reuse_stages.sh",
        "experiments/S5_3d/cost_like_1d/code/c3d_highq_stages.sh")
GATED = OWN + [g for g in CS.GATED if g not in SKIP and g not in OWN]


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
