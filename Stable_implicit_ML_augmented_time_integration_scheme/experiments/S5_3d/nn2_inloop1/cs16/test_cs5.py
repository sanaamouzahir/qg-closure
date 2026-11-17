"""test_cs5.py -- the table gate of cs5.py (no jax, no squeue: a fake squeue)."""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cs5  # noqa: E402

R = lambda rc, out, err="": types.SimpleNamespace(returncode=rc, stdout=out, stderr=err)   # noqa: E731
assert cs5.main_job_gone("29429010", lambda j: R(0, "29429010\n")) is False               # still listed
assert cs5.main_job_gone("29429010", lambda j: R(0, "")) is True                          # ended
assert cs5.main_job_gone("29429010", lambda j: R(1, "", "slurm_load_jobs error: Invalid job id specified")) is True
assert cs5.main_job_gone("29429010", lambda j: R(1, "", "connection refused")) is False    # cannot tell -> wait
assert cs5.main_job_gone(None) is True
print("ok test_cs5: 5 checks")
