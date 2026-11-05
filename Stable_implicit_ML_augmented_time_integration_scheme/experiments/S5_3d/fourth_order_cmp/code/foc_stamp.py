"""foc_stamp.py -- write the sha256 gate lines (between '#SHA-BEGIN (fourth_order_cmp/code/foc_stamp.py)' and '#SHA-END')
of foc.slurm: this study's files + the two new baseline schemes + every file lowq.slurm gates (lowq_stamp.GATED, which
holds g10_stamp.GATED: g10 + hfr + bn + hfa + rhem3 + ...) + lowq.py itself.  The sha256 is of the COMMITTED bytes when
the file is tracked at HEAD (lowq_stamp.blob's rule: a reused file must equal HEAD; CR bytes refused), this study's own
files from disk before the commit.  Restamp, commit, then --check.
    python -B foc_stamp.py            restamp
    python -B foc_stamp.py --check    exit 1 when a gate line differs from the committed bytes (or a file has CR)"""
import hashlib
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
sys.path.insert(0, os.path.join(os.path.dirname(STUDY), "lowq_g10", "code"))
import lowq_stamp as LS  # noqa: E402

SLURM = "foc.slurm"
BEGIN, END = "#SHA-BEGIN (fourth_order_cmp/code/foc_stamp.py)", "#SHA-END"
OWN = ["experiments/S5_3d/fourth_order_cmp/code/foc.py", "experiments/S5_3d/fourth_order_cmp/code/foc_report.py",
       "experiments/S5_3d/fourth_order_cmp/code/foc_stages.sh", "integrators/baseline/rk4.py",
       "integrators/baseline/ark4.py", "integrators/tests/test_rk4_ark4.py"]
REUSED = ["experiments/S5_3d/lowq_g10/code/lowq.py"] + [g for g in LS.GATED if g not in OWN]
GATED = OWN + [g for g in REUSED if g not in OWN]
SI_REL = LS.SI_REL


def blob(rel):
    p = os.path.abspath(os.path.join(SI, rel))
    if os.name == "nt" and not p.startswith("\\\\?\\"):
        p = "\\\\?\\" + p.replace("/", "\\")
    disk = open(p, "rb").read()
    if b"\r" in disk:
        raise SystemExit("REFUSED: %s carries CR bytes on disk" % rel)
    try:
        head = subprocess.run(["git", "show", "HEAD:%s/%s" % (SI_REL, rel)], cwd=SI, capture_output=True,
                              check=True).stdout
    except subprocess.CalledProcessError:
        head = None
    if rel in OWN and "--check" not in sys.argv:
        return disk
    if head is None:
        raise SystemExit("REFUSED: %s is not tracked at HEAD" % rel)
    if head != disk:
        raise SystemExit("REFUSED: %s differs from its committed bytes at HEAD" % rel)
    return head


def lines():
    return ["chk $D/%s %s" % (g, hashlib.sha256(blob(g)).hexdigest()) for g in GATED]


def main(argv):
    check = "--check" in argv
    want = lines()
    p = os.path.join(STUDY, SLURM)
    L = open(p, "rb").read().decode("utf-8").split("\n")
    i, j = L.index(BEGIN), L.index(END)
    if check:
        if L[i + 1:j] != want:
            print("== %s: gates differ from the files" % SLURM)
            return 1
        print("== %s: %d gates ok" % (SLURM, len(want)))
        return 0
    L[i + 1:j] = want
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("== %s: %d gated files stamped" % (SLURM, len(want)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
