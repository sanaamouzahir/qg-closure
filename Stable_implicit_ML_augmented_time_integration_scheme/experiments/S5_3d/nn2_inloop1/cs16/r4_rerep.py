"""r4_rerep.py -- the rules4 report stage again (no jax), with r4_report5d.py (additive fixes of 18 Nov: rc-6 runs whose
in-run price failed with a PricingError counted completed; hermes_pricing_effect None-safe) in place of cs_report5c.py,
on every tree (A1..A4, B_floor, B_eref), then r4_report.py.  Nothing is rerun; the run folders are only read.
    python -B r4_rerep.py --run RUN --r4 R4"""
import argparse
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--r4", required=True)
    a = ap.parse_args(argv)
    py, rc = sys.executable, 0
    census = os.path.join(a.run, "inputs", "empty_census.csv")
    for t in ("A1", "A2", "A3", "A4", "B_floor", "B_eref"):
        d = os.path.join(a.r4, t)
        r = subprocess.call([py, "-B", os.path.join(CODE, "r4_report5d.py"), "report", "--plan",
                             os.path.join(d, "plan.json"), "--out", d, "--census", census])
        print("[r4_rerep] %s: r4_report5d rc %d" % (t, r), flush=True)
        rc = max(rc, 1 if r else 0)
    r = subprocess.call([py, "-B", os.path.join(CODE, "r4_report.py"), "--run", a.run, "--r4", a.r4])
    print("[r4_rerep] r4_report rc %d" % r, flush=True)
    return max(rc, r)


if __name__ == "__main__":
    sys.exit(main())
