"""vmt0_stamp.py -- write the sha256 gate lines of ../vmt0_body.sh (between '#SHA-BEGIN (vmt0_stamp.py)' and
'#SHA-END') from the files as committed (CR removed; the tree is LF-pinned).  Gated: this study's code, the long run's
code it imports (lrf.py, lrf_ops.py), every in-tree module of the long run's number path (= lrf_stamp.py's list), the
main-tree chain manifest, and the three case setup JSONs the initial conditions are rebuilt from.
    python -B vmt0_stamp.py            restamp
    python -B vmt0_stamp.py --check    exit 1 when a gate line differs"""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
BODY = os.path.join(STUDY, "vmt0_body.sh")
BEGIN, END = "#SHA-BEGIN (vmt0_stamp.py)", "#SHA-END"
P = "experiments/S5_3d/plots_vorticity_samples/code/"
sys.path.insert(0, CODE)
import ic_t0  # noqa: E402

GATED = [P + f for f in ("ic_t0.py", "vortpre.py", "vortfull_movies.py", "vorticity_movies.py", "vorticity_samples.py",
                         "test_vortfull.py")] + [
    "experiments/S5_3d/long_rk3_flow/code/lrf.py",
    "experiments/S5_3d/long_rk3_flow/code/lrf_ops.py",
    "experiments/S5_3d/code/s5_run.py",
    "experiments/S5_3d/code/e31ctx.py",
    "experiments/S5_3d/code/kcache.py",
    "integrators/baseline/rk3.py",
    "integrators/rhs/jaxfluids_heat.py",
    "integrators/scheme/rhem2.py",
    "ml3d/__init__.py",
    "ml3d/fields3d.py",
    "ml3d/features3d.py",
    "experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256"] + [
    "experiments/" + ic_t0.SETUP[c] for c in ("KHr_64", "TGVL_64", "Q1a_64")]


def sha(rel):
    p = os.path.abspath(os.path.join(SI, rel))
    if os.name == "nt":                                   # laptop: worktree paths can exceed MAX_PATH
        p = "\\\\?\\" + p.replace("/", "\\")
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r", b"")).hexdigest()


def main(argv):
    want = ["chk $D/%s %s" % (g, sha(g)) for g in GATED]
    with open(BODY, "rb") as fh:
        L = fh.read().replace(b"\r", b"").decode("utf-8").split("\n")
    i, j = L.index(BEGIN), L.index(END)
    if "--check" in argv:
        ok = L[i + 1:j] == want
        print("== vmt0_body.sh: %s" % ("%d gates ok" % len(want) if ok else "gates differ from the files"))
        return 0 if ok else 1
    L[i + 1:j] = want
    with open(BODY, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("== vmt0_body.sh: %d gated files stamped" % len(want))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
