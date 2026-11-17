"""cs5.py -- cs4.py (unchanged) with the KH V2 TABLES gated on the END of the main job (coordinator 17 Nov): the main
job's table code (cs.py / wp_table.py) cannot honour a lock without being edited, so this job computes a KH table only
after the main job is gone from squeue (CS_MAIN_JOB) -- never two table processes on one case.  A table whose final
json is already complete (written atomically by wp_table: temp file + os.replace) is skipped by its done check.
    python -B cs5.py build --out RUN [--cases ...]        env CS_MAIN_JOB (the main job id)"""
import os
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import cs  # noqa: E402
import cs4  # noqa: E402

POLL_S, WAIT_MAX_S = 60, 5 * 3600


def main_job_gone(job, squeue=None):
    """True when `squeue -h -j JOB` lists nothing (the job ended); False while listed or squeue cannot tell"""
    if not job:
        return True
    try:
        out = (squeue or (lambda j: subprocess.run(["squeue", "-h", "-j", str(j), "-o", "%i"], capture_output=True,
                                                   text=True, timeout=60)))(job)
    except Exception:                                   # noqa: BLE001  cannot tell -> wait
        return False
    if getattr(out, "returncode", 0) != 0 and "Invalid job id" in (getattr(out, "stderr", "") or ""):
        return True                                     # purged from the controller: ended
    return getattr(out, "returncode", 0) == 0 and not (getattr(out, "stdout", "") or "").strip()


def build(a):
    cases = a.cases or list(cs4.KH_REBUILD)
    rc = cs.run_dag(a.out, cs4.tasks(a.out, cases), int(os.environ.get("CS_NPROC", "10")), "kh2 build")
    job = os.environ.get("CS_MAIN_JOB")
    t0 = time.time()
    while not main_job_gone(job):
        if time.time() - t0 > WAIT_MAX_S:
            cs.say("kh2 tables: the main job %s is still listed after %d s: tables NOT run (rerun later)" % (job, WAIT_MAX_S))
            return max(rc, 1)
        cs.say("kh2 tables: waiting for the main job %s to end (table gate)" % job)
        time.sleep(POLL_S)
    done_s = [c for c in cases if cs._samples_done(a.out, c)]
    TT = cs.table_tasks(a.out, done_s)
    for t in TT:
        t.id, t.deps = cs4.PFX + t.id, []
    rc = max(rc, cs.run_dag(a.out, TT, 1, "kh2 tables (alone, after the main job)"))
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
