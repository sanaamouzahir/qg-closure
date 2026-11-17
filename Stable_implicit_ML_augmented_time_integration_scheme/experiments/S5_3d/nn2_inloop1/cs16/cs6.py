"""cs6.py -- STAGE 2 of the conduction sweep (Sanaa's GO 17 Nov): HERM (g10p) and HERMES (the net named by the job's
environment, WP_NET_ZM / WP_NET_ZM_SHA256 -- round-5 champion by default; a later HERMES-only rerun with another net
sets CS_ARMS=HERMES and its own net, the HERM runs are reused) on the ladder of RUN/ladder.json, then the V2 tables
(cs.py's rule), then the report.  Thin: cs.py's run / table machinery unchanged; wp16's report chain unchanged.
  runs     every (arm in CS_ARMS, case, N) of ladder.json, cs.py's packing (longest first, caps), wp_solver records
           (row, summary, passes / steps / solves / pieces / solves_k CSVs), --no-save --no-eps
  tables   cs.tables (V2: the stage-1 main tables at 3 dts; wp_report agree; per-rung tables when the fits disagree)
  report   wp_report5b (V2 per case, measured net price + projection = HEADLINE, arithmetic beside, UNRELIABLE) ->
           wp_report6 (Pareto lower envelope, half-decades, both norms, HERMES / HERM) -> cs_runtable (wp16 runs table
           per case) -> cs_optcheck (HERMES options vs the wp16 HERMES row) -> cs_report (kappa0 tables, endpoints,
           out-of-training flags)
    python -B cs6.py runs|tables --out RUN"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import cs  # noqa: E402


def arms():
    return tuple(x for x in (os.environ.get("CS_ARMS") or "HERM HERMES").split() if x in ("HERM", "HERMES"))


_rt0 = cs.run_tasks


def run_tasks(out):
    T = _rt0(out)                                       # writes plan.json with BOTH arms (the report reads both)
    keep = arms()
    return [t for t in T if t.id.split("_", 1)[0] in keep]


cs.run_tasks = run_tasks


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("runs", "tables"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cs.say("stage 2: arms %s, net %s (sha %s)" % (arms(), os.environ.get("WP_NET_ZM"), os.environ.get("WP_NET_ZM_SHA256")))
    return cs.runs(a) if a.cmd == "runs" else cs.tables(a)


if __name__ == "__main__":
    sys.exit(main())
