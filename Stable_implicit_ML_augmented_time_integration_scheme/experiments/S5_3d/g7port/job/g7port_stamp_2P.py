"""g7port_stamp_2P.py -- the sha gates of g7port_job2P_picard_loop.slurm (Job 2P, the Picard in-loop job; spec
NN2_3d_inloop_highq_draw_spec.md v2/v3): every file of g7_stamp.GATED (the files Job 2 gates, read from g7_stamp.py, not
copied) plus the Job 2P stage script.  Kept apart from g7_stamp.py (another lane's file).

    python g7port_stamp_2P.py           rewrite the #SHA-BEGIN ... #SHA-END block of the slurm
    python g7port_stamp_2P.py --check   exit 1 when a gate is stale or a script has a CR byte
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g7_stamp as S  # noqa: E402

SLURM = "g7port_job2P_picard_loop.slurm"
BEGIN = "#SHA-BEGIN (g7port/job/g7port_stamp_2P.py)"
EXTRA_2P = ["experiments/S5_3d/g7port/job/g7port_stages_2P.sh"]


def gated():
    return list(S.GATED) + EXTRA_2P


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
        else:
            print("%d gates of %s current" % (len(want), SLURM))
        return 1 if bad else 0
    L[i + 1:j] = want
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("stamped %d gates into %s" % (len(want), SLURM))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
