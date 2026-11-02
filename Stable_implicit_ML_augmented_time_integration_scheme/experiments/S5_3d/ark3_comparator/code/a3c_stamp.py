"""a3c_stamp.py -- write the sha256 gate lines (between '#SHA-BEGIN (ark3_comparator/code/a3c_stamp.py)' and '#SHA-END') of
a3c.slurm from the files as they are now (L017: every file the job runs or reads is gated).  The list = the cost lane's
gated set (c3d_stamp.GATED: c3d.py, c3d_report.py, the scheme, ledger / prices / cost tools, nets, contexts), minus its
stage scripts this job never sources, + the full-T driver ft3d.py (its wiring and costing are reused), the fallback study's
fbs.py (pair_item), and this study's files.
    python -B a3c_stamp.py            restamp
    python -B a3c_stamp.py --check    exit 1 when a gate line differs from the file on disk"""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
sys.path.insert(0, os.path.join(os.path.dirname(STUDY), "cost_like_1d", "code"))
import c3d_stamp as CS  # noqa: E402

SLURMS = ("a3c.slurm",)
BEGIN, END = "#SHA-BEGIN (ark3_comparator/code/a3c_stamp.py)", "#SHA-END"
OWN = ["experiments/S5_3d/ark3_comparator/code/a3c.py", "experiments/S5_3d/ark3_comparator/code/a3c_report.py",
       "experiments/S5_3d/ark3_comparator/code/a3c_stages.sh", "experiments/S5_3d/ark3_comparator/code/a3c_metrics.py",
       "experiments/S5_3d/ark3_comparator/code/a3c_hunits.py",
       "experiments/S5_3d/conduction_sweep/code/cond3d.py", "experiments/S5_3d/conduction_sweep/code/cond3d_report.py",
       "experiments/S5_3d/fullT_group_meeting_plots_3d/code/ft3d.py",
       "experiments/S5_3d/fallback_study/code/fbs.py"]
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
