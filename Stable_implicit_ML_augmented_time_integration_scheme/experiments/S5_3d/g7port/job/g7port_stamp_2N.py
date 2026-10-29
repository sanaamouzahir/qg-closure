"""g7port_stamp_2N.py -- write the sha256 gate lines (between #SHA-BEGIN and #SHA-END) of g7port_job2N_newton_loop.slurm
from the files as they are now: every file Job 2 gates (g7_stamp.GATED, read only: Job 2's list, which already covers
data.py, families.py and validate.py, the files of the in-loop draw of LOG.md section 36) + this job's own stage script.
Run after any change to a gated file, before the commit / deploy:
    python -B experiments/S5_3d/g7port/job/g7port_stamp_2N.py           (write)
    python -B experiments/S5_3d/g7port/job/g7port_stamp_2N.py --check   (verify; exit 1 on a stale gate or a CR byte)
A separate stamper so that g7_stamp.py (Job 1 / Job 2 / smokes, and the draw lane's) is not touched."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g7_stamp as S  # noqa: E402

SLURM = "g7port_job2N_newton_loop.slurm"
BEGIN = "#SHA-BEGIN (g7port/job/g7port_stamp_2N.py)"
OWN = ["experiments/S5_3d/g7port/job/g7port_stages_2N.sh"]


def gated():
    return list(S.GATED) + [g for g in OWN if g not in S.GATED]


def lines_now():
    return ["chk $D/%s %s" % (g, S.sha(os.path.join(S.ROOT, g))) for g in gated()]


def main(check=False):
    bad = 0
    for g in gated() + ["experiments/S5_3d/g7port/job/" + SLURM]:
        with open(os.path.join(S.ROOT, g), "rb") as fh:
            if g.endswith((".py", ".sh", ".slurm")) and b"\r" in fh.read():
                print("CR byte in", g)
                bad += 1
    p = os.path.join(S.JOB, SLURM)
    with open(p, encoding="utf-8") as fh:
        L = fh.read().split("\n")
    i, j = L.index(BEGIN), L.index("#SHA-END")
    want = lines_now()
    if check:
        if L[i + 1:j] != want:
            print("STALE gates in", SLURM)
            bad += 1
        return 1 if bad else 0
    L[i + 1:j] = want
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("stamped %d gates into %s" % (len(want), SLURM))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
