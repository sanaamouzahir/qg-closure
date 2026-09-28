"""E4 one-time setup (pure python, no jax: login node).  python e4_setup.py
Creates POOL /orcd/pool/005/sanaamz/E4/states and the symlink states -> POOL (decision 1: bulky state files on POOL),
the results/logs folders, and the L4 output choice (e4_select_outputs.py).  Idempotent; never deletes anything.
"""
import os
import sys

from e4_paths import POOL, STATES_DIR, RESULTS_DIR, SLURM_LOGS, LAUNCHES, SETUP_DIR

os.makedirs(os.path.join(POOL, "states"), exist_ok=True)
if os.path.islink(STATES_DIR):
    assert os.path.realpath(STATES_DIR) == os.path.realpath(os.path.join(POOL, "states")), os.path.realpath(STATES_DIR)
elif os.path.exists(STATES_DIR):
    sys.exit("states/ exists and is not the POOL symlink; refusing")
else:
    os.symlink(os.path.join(POOL, "states"), STATES_DIR)
for L in LAUNCHES:
    os.makedirs(os.path.join(RESULTS_DIR, L), exist_ok=True)
os.makedirs(os.path.join(SLURM_LOGS, "workers"), exist_ok=True)
os.makedirs(SETUP_DIR, exist_ok=True)
print("== states ->", os.path.realpath(STATES_DIR))
import e4_select_outputs  # noqa: E402
sys.exit(e4_select_outputs.main())
