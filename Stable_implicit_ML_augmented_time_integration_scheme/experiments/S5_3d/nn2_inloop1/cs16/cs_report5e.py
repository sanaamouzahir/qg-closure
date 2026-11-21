"""cs_report5e.py -- cs_report5d.py (unchanged) with the 'pricing-only' rc 6 test widened (job 29530959: the rc 6 runs'
cost_problems also hold "step pricing error: PricingError: axpy_slope: non-positive slope ..." and "feq_step not finite on
n of n steps", so cs_report5c's test missed them and 34 completed Eref runs were reported as not completed).  A run with
rc 6 and kind 'completed' is pricing-only when EVERY cost problem is about the in-run price (cost / pricing / feq / axpy /
refused / not finite).  Everything else as cs_report5d.
    python -B cs_report5e.py report --plan P --out TREE --census C"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cs_report5c as R5  # noqa: E402
import cs_report5d as R5D  # noqa: E402

TOKENS = ("cost", "pricing", "feq", "axpy", "refused", "not finite")


def pricing_only(sm):
    if not sm or sm.get("rc") != 6 or sm.get("kind") != "completed":
        return False
    return all(any(t in str(p).lower() for t in TOKENS) for p in (sm.get("cost_problems") or []))


R5.pricing_only = pricing_only

if __name__ == "__main__":
    sys.exit(R5D.main())
