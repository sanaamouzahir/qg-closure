"""cs4.py -- the KH re-build job of the conduction sweep (17 Nov ruling): cs.py's build phase for the KH cases only,
in the SAME run folder as the running main job, without touching it:
  * every task id prefixed 'kh2_' (its own rc / final markers; the main job's given-up KH markers are left alone, so
    the main scheduler never relaunches them under the old relative guard);
  * the case build through cs_spinguard2.py (the ABSOLUTE high-k guard) with --wait-rc = the main job's rc file of the
    same setup task (never two spin-ups of one case at once); resume from the newest checkpoint under the v2 step;
  * reference / prices / samples / q probe / V2 table: cs.py's commands unchanged (outputs shared: a task whose
    output is already complete is skipped by its done check).
    python -B cs4.py build --out RUN [--cases ...]      (default: KH 0.0101 0.0502 0.075)"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import cs  # noqa: E402

KH_REBUILD = ("KHk0p0101_64", "KHk0p0502_64", "KHk0p075_64")
PFX = "kh2_"


def tasks(out, cases):
    T = cs.build_tasks(out, cases, int(os.environ.get("CS_QSTEPS", "3")))
    for t in T:
        if t.id.startswith("setup:"):
            c = t.id.split(":", 1)[1]
            t.cmd = [cs.PY, "-B", os.path.join(CODE, "cs_spinguard2.py"), "setup", "--case", c, "--root",
                     cs.paths(out)["cases"], "--wait-rc", os.path.join(out, "done", "setup:%s.rc" % c)]
        t.id = PFX + t.id
        t.deps = [PFX + d for d in t.deps]
    return T


def build(a):
    cases = a.cases or list(KH_REBUILD)
    rc = cs.run_dag(a.out, tasks(a.out, cases), int(os.environ.get("CS_NPROC", "10")), "kh2 build")
    done_s = [c for c in cases if cs._samples_done(a.out, c)]
    TT = cs.table_tasks(a.out, done_s)
    for t in TT:
        t.id, t.deps = PFX + t.id, []
    rc = max(rc, cs.run_dag(a.out, TT, 1, "kh2 tables (alone)"))
    import subprocess
    subprocess.call([cs.PY, "-B", os.path.join(CODE, "cs_qsum.py"), "--root",
                     os.path.join(cs.paths(a.out)["qprobe"], "HERM"), "--out", os.path.join(a.out, "report", "qprobe.csv"),
                     "--md", os.path.join(a.out, "report", "qprobe.md")])
    return rc


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", nargs="*", default=None)
    a = ap.parse_args(argv)
    return build(a)


if __name__ == "__main__":
    sys.exit(main())
