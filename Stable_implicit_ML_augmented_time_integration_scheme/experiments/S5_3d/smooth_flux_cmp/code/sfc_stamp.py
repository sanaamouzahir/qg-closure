"""sfc_stamp.py -- write the sha256 gate lines (between '#SHA-BEGIN (smooth_flux_cmp/code/sfc_stamp.py)' and '#SHA-END')
of sfc.slurm: this study's files + every file foc.slurm gates (foc_stamp.GATED: foc + RK4 / ARK4 + lowq + g10 + hfr + bn
+ hfa + rhem3 + ...).  foc_stamp's rule: a REUSED file must equal its committed bytes at HEAD (CR bytes refused); this
study's own files are read from disk before the commit.  Restamp, commit, then --check.
    python -B sfc_stamp.py            restamp
    python -B sfc_stamp.py --check    exit 1 when a gate line differs from the committed bytes (or a file has CR)"""
import hashlib
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
sys.path.insert(0, os.path.join(os.path.dirname(STUDY), "fourth_order_cmp", "code"))
import foc_stamp as FS  # noqa: E402

SLURM = "sfc.slurm"
BEGIN, END = "#SHA-BEGIN (smooth_flux_cmp/code/sfc_stamp.py)", "#SHA-END"
OWN = ["experiments/S5_3d/smooth_flux_cmp/code/sfc.py", "experiments/S5_3d/smooth_flux_cmp/code/sfc_report.py",
       "experiments/S5_3d/smooth_flux_cmp/code/sfc_stages.sh"]
REUSED = [g for g in FS.GATED if g not in OWN]
GATED = OWN + REUSED
SI_REL = FS.SI_REL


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
    seen, out = set(), []
    for g in GATED:
        if g not in seen:
            seen.add(g)
            out.append("chk $D/%s %s" % (g, hashlib.sha256(blob(g)).hexdigest()))
    return out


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
