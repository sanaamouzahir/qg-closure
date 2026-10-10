"""E28 T2/T3 job queue: runs job lines as subprocesses, at most --workers at a time (each process single-threaded:
OMP/OPENBLAS/MKL_NUM_THREADS = 1).  Resumable: finished jobs are appended to results/T2/logs/queue_done_<tag>.txt and
skipped on restart; each job is itself resumable at cell granularity.
Usage: python t2_queue.py <jobfile> [--workers 2] [--tag name]
Job file: one job per line, the arguments of a python script in code/ (e.g. "t2_march.py wave_rest_h30 F1"); '#' comments.
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t2_common as TC  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobfile"); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--tag", default="q")
    a = ap.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    donef = os.path.join(TC.LOGD, "queue_done_%s.txt" % a.tag)
    logf = os.path.join(TC.LOGD, "queue_%s.log" % a.tag)
    done = set(open(donef).read().split("\n")) if os.path.exists(donef) else set()
    jobs = [l.strip() for l in open(a.jobfile) if l.strip() and not l.strip().startswith("#")]
    jobs = [j for j in jobs if j not in done]
    running = {}
    tries = {}

    def say(msg):
        with open(logf, "a") as fh:
            fh.write("%s %s\n" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg))
    say("start: %d jobs pending, %d workers" % (len(jobs), a.workers))
    while jobs or running:
        while jobs and len(running) < a.workers:
            try:                                     # RAM rule: >= 1.5 GB free before launching
                fr = float(subprocess.run(["powershell", "-NoProfile", "-Command",
                                           "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                                          capture_output=True, text=True, timeout=60).stdout.strip()) / 1048576.0
            except Exception:
                fr = None
            if fr is not None and fr < 1.5:
                say("free RAM %.2f GB < 1.5 GB: waiting" % fr)
                time.sleep(60)
                break
            j = jobs.pop(0)
            jl = os.path.join(TC.LOGD, "joblock_%s.lock" % j.replace(" ", "__").replace(".py", "")[:90])
            if os.path.exists(jl) and time.time() - os.path.getmtime(jl) < 12 * 3600:
                say("skip (job lock held by another queue): %s" % j)
                continue
            open(jl, "w").write(a.tag)
            out = open(os.path.join(TC.LOGD, "job_%s.log" % j.replace(" ", "__").replace(".py", "")[:80]), "a")
            p = subprocess.Popen([sys.executable, "-W", "ignore"] + j.split(), cwd=HERE, env=env, stdout=out,
                                 stderr=subprocess.STDOUT)
            running[p] = (j, out, time.time(), jl)
            say("launch: %s (pid %d)" % (j, p.pid))
        time.sleep(5)
        for p in list(running):
            if p.poll() is not None:
                j, out, t0, jl = running.pop(p)
                out.close()
                if os.path.exists(jl):
                    os.remove(jl)
                say("exit %d after %.0f s: %s" % (p.returncode, time.time() - t0, j))
                if p.returncode == 0:
                    with open(donef, "a") as fh:
                        fh.write(j + "\n")
                else:                                   # transient crashes seen (exit 0xC000070A, no traceback): retry
                    tries[j] = tries.get(j, 0) + 1
                    if tries[j] <= 2:
                        jobs.append(j)
                        say("requeued (try %d): %s" % (tries[j] + 1, j))
    say("queue empty")


if __name__ == "__main__":
    main()
