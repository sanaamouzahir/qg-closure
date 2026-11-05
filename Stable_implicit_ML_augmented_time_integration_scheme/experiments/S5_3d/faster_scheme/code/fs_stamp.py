"""fs_stamp.py -- write the sha256 gate lines (between '#SHA-BEGIN (faster_scheme/code/fs_stamp.py)' and '#SHA-END') of
fs.slurm from the files as they are now (L017).  The list = this study's files + every file g10.slurm gates
(g10_stamp.GATED: g10, hfr, the night job's files, hfa_stamp.GATED incl. rhem3 / ledger3d / nnj / jaxfluids_heat / ark3).
Restamp after every commit-bound change; check against the COMMITTED (LF) bytes.
    python -B fs_stamp.py            restamp
    python -B fs_stamp.py --check    exit 1 when a gate line differs from the file on disk"""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
sys.path.insert(0, os.path.join(os.path.dirname(STUDY), "g10_fullrun", "code"))
import g10_stamp as GS  # noqa: E402

SLURMS = ("fs.slurm",)
BEGIN, END = "#SHA-BEGIN (faster_scheme/code/fs_stamp.py)", "#SHA-END"
OWN = ["experiments/S5_3d/faster_scheme/code/fs.py", "experiments/S5_3d/faster_scheme/code/fs_report.py",
       "experiments/S5_3d/faster_scheme/code/fs_stages.sh"]
GATED = OWN + [g for g in GS.GATED if g not in OWN]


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
