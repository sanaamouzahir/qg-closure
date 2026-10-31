"""g7port_stamp_2PS.py -- the sha gates of g7port_job2PS_picard_noslab.slurm (Job 2PS, the Picard in-loop retraining
without the slab, Sanaa 30 Oct): every file of g7_stamp.GATED (read from g7_stamp.py, not copied) plus the family
filter module and the Job 2PS stage script.  Writes only that slurm (Job 2P's gates stay byte-identical).

    python g7port_stamp_2PS.py           rewrite the #SHA-BEGIN ... #SHA-END block of the slurm
    python g7port_stamp_2PS.py --check   exit 1 when a gate is stale or a script has a CR byte
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g7_stamp as S  # noqa: E402

SLURM = "g7port_job2PS_picard_noslab.slurm"
BEGIN = "#SHA-BEGIN (g7port/job/g7port_stamp_2PS.py)"
EXTRA_2P = ["ml3d/g7/famfilter.py", "experiments/S5_3d/g7port/job/g7port_stages_2PS.sh"]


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
