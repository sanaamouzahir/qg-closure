"""bn_stamp.py -- write the sha256 gate lines (between '#SHA-BEGIN (beat_ark3_night/code/bn_stamp.py)' and '#SHA-END') of
bn.slurm from the files as they are now (L017).  The list = this study's files + the fused solve (integrators/rhs/
pair_solve.py) + every file hfa.slurm gates (halves_fullT_vs_ark3/code/hfa_stamp.GATED: hfa, the reused drivers, the cost
lane's gated set incl. rhem3 / ledger3d / jaxfluids_heat / ark3).  Restamp after every commit-bound change, check against
the COMMITTED (LF) bytes (the 3 Nov CRLF lesson).
    python -B bn_stamp.py            restamp
    python -B bn_stamp.py --check    exit 1 when a gate line differs from the file on disk"""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
sys.path.insert(0, os.path.join(os.path.dirname(STUDY), "halves_fullT_vs_ark3", "code"))
import hfa_stamp as HS  # noqa: E402

SLURMS = ("bn.slurm",)
BEGIN, END = "#SHA-BEGIN (beat_ark3_night/code/bn_stamp.py)", "#SHA-END"
OWN = ["experiments/S5_3d/beat_ark3_night/code/bn.py", "experiments/S5_3d/beat_ark3_night/code/bn_probe.py",
       "experiments/S5_3d/beat_ark3_night/code/bn_report.py", "experiments/S5_3d/beat_ark3_night/code/bn_stages.sh",
       "integrators/rhs/pair_solve.py"]
GATED = OWN + [g for g in HS.GATED if g not in OWN]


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
