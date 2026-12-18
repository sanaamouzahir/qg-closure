"""pab_run.py -- pa_run.py (paper_anchored_herm_20261206, UNCHANGED) with family B cut in memory (pab_spec, PAB_CUT=1):
the same phases, children and records; only pa_spec's B values and pa_run.tasks' rung count change.  Children re-enter
THIS file (pa_run.__file__ is pointed here) so every child carries the same cut.
    <jax py> -B pab_run.py <pa_run args>          (S5_CODE_ROOT = the deployed tree)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PA = os.path.join(os.environ["S5_CODE_ROOT"], "experiments", "S5_3d", "paper_anchored_herm_20261206")
for _d in (PA, HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
if os.environ.get("PAB_CUT") != "1":
    raise SystemExit("pab_run: PAB_CUT=1 required (otherwise run pa_run.py itself)")
import pa_spec as P  # noqa: E402
import pab_spec as B  # noqa: E402
B.apply(P)
import pa_run as R  # noqa: E402

assert R.T_END == B.T_END, (R.T_END, B.T_END)
R.__file__ = os.path.abspath(__file__)          # children (pool, smoke, resume test) re-enter here, with the cut


def tasks(part):
    """pa_run.tasks with the case's own rung count (pa_run: range(4))"""
    out = []
    for cid in R.part_cases(part):
        if cid in P.HERM_CASES:
            out += ["herm:%s:%d" % (cid, i) for i in range(B.n_rungs(P, P.case(cid)["fam"]))]
        out += ["ref:%s:h" % cid, "ref:%s:h2" % cid]
    return out


R.tasks = tasks

if __name__ == "__main__":
    sys.exit(R.main())
