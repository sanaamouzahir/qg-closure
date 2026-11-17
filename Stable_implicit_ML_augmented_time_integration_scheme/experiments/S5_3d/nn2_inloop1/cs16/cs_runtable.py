"""cs_runtable.py -- wp16's per-run table (wp_runtable.py, unchanged) on the conduction-sweep cases of RUN/plan.json:
report/runs_table_<case>.csv / .md (piece-level acc / rej, passes mean / max / total, q_k and rho median / max, net
calls, gate skips, deepest halving, eps both norms; costs read from runs_all.csv).
    python -B cs_runtable.py --out RUN"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wp16"))
import wp_runtable as W  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    out = argv[argv.index("--out") + 1]
    W.CASES = tuple(json.load(open(os.path.join(out, "plan.json")))["flows"])
    return W.main(argv)


if __name__ == "__main__":
    sys.exit(main())
