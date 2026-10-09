"""Run several PART_C scripts sequentially inside ONE semaphore slot (each in its own python process).
Usage: python run_many.py <listfile in results/C, one "<script> <args>" per line>   (each output -> results/C/log_<script>_<i>.txt)"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results", "C")
CMDS = [l.strip() for l in open(os.path.join(RES, sys.argv[1])) if l.strip() and not l.startswith('#')]
for i, cmd in enumerate(CMDS):
    parts = cmd.split()
    tag = "_".join([os.path.splitext(parts[0])[0]] + parts[1:3]).replace("/", "-").replace(":", "-").replace(",", "-")[:80]
    t0 = time.time()
    with open(os.path.join(RES, "log_%s.txt" % tag), "w") as fh:
        rc = subprocess.call([sys.executable, os.path.join(HERE, parts[0])] + parts[1:], stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
    print("%s rc=%s %.0f s : %s" % (time.strftime("%H:%M:%S"), rc, time.time() - t0, cmd), flush=True)
