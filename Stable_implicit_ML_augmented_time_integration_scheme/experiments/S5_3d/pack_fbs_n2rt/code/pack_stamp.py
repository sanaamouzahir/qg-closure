"""pack_stamp.py -- write the sha256 gate lines (between '#SHA-BEGIN (pack_fbs_n2rt/code/pack_stamp.py)' and '#SHA-END')
of ../pack.slurm from the files as they are now (L017: every file the job runs or reads is gated).
    python -B pack_stamp.py            restamp
    python -B pack_stamp.py --check    exit 1 when a gate line differs from the file on disk"""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SLURM = os.path.join(STUDY, "pack.slurm")
BEGIN, END = "#SHA-BEGIN (pack_fbs_n2rt/code/pack_stamp.py)", "#SHA-END"
GATED = ["code/pack_parts.sh", "code/pack_parts.tsv"]       # relative to the pack dir ($HERE in pack.slurm)


def sha(rel):
    with open(os.path.join(STUDY, rel), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main(argv):
    want = ["chk $HERE/%s %s" % (g, sha(g)) for g in GATED]
    L = open(SLURM, encoding="utf-8", newline="").read().split("\n")
    i, j = L.index(BEGIN), L.index(END)
    if "--check" in argv:
        ok = L[i + 1:j] == want
        print("== pack.slurm: %s" % ("%d gates ok" % len(want) if ok else "gates differ from the files"))
        return 0 if ok else 1
    L[i + 1:j] = want
    with open(SLURM, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("== pack.slurm: %d gated files stamped" % len(want))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
