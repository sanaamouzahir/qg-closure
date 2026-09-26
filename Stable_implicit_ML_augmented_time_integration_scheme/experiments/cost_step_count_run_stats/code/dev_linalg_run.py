"""Sub-agent 3 dev runner (no jax in this process): runs e2_worker.py once per group, each in a FRESH subprocess
(decision 8), sequentially, with E2_RESULTS_DIR=results_dev_linalg (never the production store).

    sbatch -J e2_s3_dev -t 01:30:00 run_py_gpu.slurm dev_linalg_run.py --grid 64 '<gid>' ['<gid>@128' ...]
A '<gid>@N' argument overrides --grid for that group.
"""
import argparse
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--grid", type=int, default=64)
ap.add_argument("--results", default="results_dev_linalg")
ap.add_argument("gids", nargs="+")
a = ap.parse_args()
assert a.results != "results", "dev runs never write the production store"
env = dict(os.environ, E2_RESULTS_DIR=a.results)
here = os.path.dirname(os.path.abspath(__file__))
for arg in a.gids:
    gid, _, n = arg.partition("@")
    grid = int(n) if n else a.grid
    t0 = time.time()
    print("\n#### group %s  (grid %d)  %s" % (gid, grid, time.strftime("%H:%M:%S")), flush=True)
    r = subprocess.run([sys.executable, os.path.join(here, "e2_worker.py"), "--group", gid,
                        "--grid-override", str(grid)], env=env, cwd=here)
    print("#### group %s exit %d  wall %.1f s" % (gid, r.returncode, time.time() - t0), flush=True)
