"""nn13_stamp.py -- write the sha256 gate lines (between #SHA-BEGIN and #SHA-END) of the NN1 / NN3 job slurms (SLURMS) from
the files as they are now (L017).  Run after any change to a gated file:   python -B experiments/S5_3d/g7port/job/nn13_stamp.py
--check: verify instead of writing (exit 1 on a mismatch or a CR byte).
It writes ONLY the nn13 slurms: the NN2 slurms (g7port_job1_data / g7port_job2_train / the smokes) and g7_stamp.py are never
touched, so the gates of the NN2 jobs stay byte-identical (spec NN1_NN3_3d_g7port_spec.md section 0).  The gate list = the
NN2 gates of g7_stamp.GATED (the same scheme, data lane, families and case files), without g7port_stages.sh (not run here),
plus the NN1 / NN3 code."""
import os
import sys

JOB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, JOB)
import g7_stamp as G  # noqa: E402  (GATED, sha, ROOT, BEGIN: read only)

SLURMS = ["nn13_job3_oof.slurm", "nn13_job4_inloop.slurm"]
BEGIN = "#SHA-BEGIN (g7port/job/nn13_stamp.py)"
GATED = ["experiments/S5_3d/g7port/job/nn13_stages.sh"] + [g for g in G.GATED if not g.endswith("g7port_stages.sh")] + [
    "ml3d/g7/nn13_scheme.py", "ml3d/g7/nn13_data.py", "ml3d/g7/nn13_train.py", "ml3d/g7/nn13_validate.py",
    "ml3d/g7/init_n3_mlp9_seed0.npz", "ml3d/nn12.py", "ml3d/nn12_train.py", "ml3d/models3d.py", "ml3d/fit3d.py"]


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
