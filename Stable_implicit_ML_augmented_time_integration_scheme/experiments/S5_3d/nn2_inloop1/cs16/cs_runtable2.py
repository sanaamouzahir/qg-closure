"""cs_runtable2.py -- wp16's per-run table (wp_runtable.build, unchanged) on the cases of TREE/plan.json.  cs_runtable.py
called wp_runtable.main, which does not exist (the module's entry is build(out) under __main__; job 29530959 rc 1).
    python -B cs_runtable2.py --out TREE"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wp16"))
import wp_runtable as W  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    out = argv[argv.index("--out") + 1]
    W.CASES = tuple(json.load(open(os.path.join(out, "plan.json")))["flows"])
    return W.build(out)


if __name__ == "__main__":
    sys.exit(main())
