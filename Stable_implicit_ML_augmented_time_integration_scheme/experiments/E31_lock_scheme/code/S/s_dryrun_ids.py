"""Dry-run queue ids through e31_run.run_entry's OWN option validation (laptop, no jax): everything in run_entry up to
claim() executes (parse, option set, E36 sec-1.1 / +lin rule, one starter, conv/hermite checks, hermite coefficients);
claim() is replaced by a sentinel that stops before any GPU, file or claim side effect.
    python code/S/s_dryrun_ids.py <queue file> [...]"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("E31_LANE", "S")
import e31_run as R  # noqa: E402


class Reached(Exception):
    pass


def _claim(eid):
    raise Reached(eid)


R.done = lambda eid: False
R.claim = _claim
R.attempts_bump = lambda *a, **k: (_ for _ in ()).throw(AssertionError("attempts_bump reached before claim"))
R.write = lambda *a, **k: (_ for _ in ()).throw(AssertionError("write reached before claim: %r" % (a[:1],)))
n = bad = 0
for fn in sys.argv[1:]:
    for line in open(fn):
        eid = line.strip()
        if not eid or eid.startswith("#"):
            continue
        n += 1
        try:
            R.run_entry(eid)
            bad += 1
            print("NO SENTINEL (returned before claim):", eid)
        except Reached:
            pass
        except Exception as ex:
            bad += 1
            print("REFUSED:", eid, type(ex).__name__, str(ex)[:200])
print("dry-run: %d ids, %d refused / anomalous" % (n, bad))
sys.exit(1 if bad else 0)
