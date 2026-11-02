"""nn1u_stamp.py -- write the sha256 gate lines (between #SHA-BEGIN and #SHA-END) of the u0-direct NN1 job slurm
(nn1u_job.slurm) from the files as they are now (L017).  Run after any change to a gated file:
    python -B experiments/S5_3d/g7port/job/nn1u_stamp.py          (--check: verify only; exit 1 on a mismatch or a CR byte)
It writes ONLY nn1u_job.slurm: the NN2 slurms (g7_stamp.py) and the NN1/NN3 slurms (nn13_stamp.py) are never touched, so the
running jobs' gates stay byte-identical.  Gate list = the NN2 scheme / data-lane / families / case files of g7_stamp.GATED
(without g7port_stages.sh, not run here) + the u0-direct NN1 code and the modules it imports."""
import os
import sys

JOB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, JOB)
import g7_stamp as G  # noqa: E402  (GATED, sha, ROOT: read only)

SLURMS = ["nn1u_job.slurm"]
BEGIN = "#SHA-BEGIN (g7port/job/nn1u_stamp.py)"
GATED = ["experiments/S5_3d/g7port/job/nn1u_stages.sh"] + [g for g in G.GATED if not g.endswith("g7port_stages.sh")] + [
    "ml3d/nn1u.py", "ml3d/g7/nn1u_scheme.py", "ml3d/g7/nn1u_data.py", "ml3d/g7/nn1u_train.py", "ml3d/g7/nn1u_validate.py",
    "ml3d/nn12.py", "ml3d/models3d.py", "ml3d/g7/famfilter.py"]


def lines_now():
    return ["chk $D/%s %s" % (g, G.sha(os.path.join(G.ROOT, g))) for g in GATED]


def main(check=False):
    bad = 0
    for g in GATED + ["experiments/S5_3d/g7port/job/" + s for s in SLURMS]:
        with open(os.path.join(G.ROOT, g), "rb") as fh:
            if g.endswith((".py", ".sh", ".slurm")) and b"\r" in fh.read():
                print("CR byte in", g)
                bad += 1
    want = lines_now()
    for s in SLURMS:
        p = os.path.join(JOB, s)
        with open(p, encoding="utf-8") as fh:
            L = fh.read().split("\n")
        i, j = L.index(BEGIN), L.index("#SHA-END")
        if check:
            if L[i + 1:j] != want:
                print("STALE gates in", s)
                bad += 1
            continue
        L[i + 1:j] = want
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(L))
        print("stamped %d gates into %s" % (len(want), s))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
