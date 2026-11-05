"""lowq_stamp.py -- write the sha256 gate lines (between '#SHA-BEGIN (lowq_g10/code/lowq_stamp.py)' and '#SHA-END') of
lowq.slurm: this study's files + every file g10.slurm gates (g10_stamp.GATED: g10 + hfr + bn + hfa + rhem3 + ...).
The sha256 is of the COMMITTED bytes when the file is tracked at HEAD (git show HEAD:<path>; the CRLF lesson of 4 Nov),
else of the file on disk, which must then carry no CR byte (refused otherwise).  Restamp, commit, then --check.
    python -B lowq_stamp.py            restamp
    python -B lowq_stamp.py --check    exit 1 when a gate line differs from the committed bytes (or a file has CR)"""
import hashlib
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
sys.path.insert(0, os.path.join(os.path.dirname(STUDY), "g10_fullrun", "code"))
import g10_stamp as GS  # noqa: E402

SLURM = "lowq.slurm"
BEGIN, END = "#SHA-BEGIN (lowq_g10/code/lowq_stamp.py)", "#SHA-END"
OWN = ["experiments/S5_3d/lowq_g10/code/lowq.py", "experiments/S5_3d/lowq_g10/code/lowq_report.py",
       "experiments/S5_3d/lowq_g10/code/lowq_stages.sh", "experiments/S5_3d/g10_fullrun/code/g10_report.py",
       "experiments/S5_3d/g10_fullrun/code/g10.py"]
GATED = OWN + [g for g in GS.GATED if g not in OWN]
SI_REL = "Stable_implicit_ML_augmented_time_integration_scheme"


def blob(rel):
    """the bytes to gate: a reused file must equal its committed bytes at HEAD (else REFUSED: uncommitted change or a
    CRLF working copy); this study's own files are read from disk and must carry no CR byte (they are committed with
    exactly these bytes; `--check` after the commit compares against HEAD for every file)"""
    p = os.path.abspath(os.path.join(SI, rel))
    if os.name == "nt" and not p.startswith("\\\\?\\"):     # Windows MAX_PATH (the P3 case setups): long-path prefix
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


def sha(rel):
    return hashlib.sha256(blob(rel)).hexdigest()


def lines():
    return ["chk $D/%s %s" % (g, sha(g)) for g in GATED]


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
