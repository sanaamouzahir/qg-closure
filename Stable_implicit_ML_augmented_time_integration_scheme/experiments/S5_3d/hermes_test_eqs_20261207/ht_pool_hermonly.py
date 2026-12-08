"""ht_pool_hermonly.py -- Sanaa 7 Dec ("submit ASAP"): job 1's HERM arm + the RK3 reference legs that stay as planned, NOW,
before the HERMES side is finished.  ht_pool runs UNCHANGED; only its task list is filtered in memory:
  kept   arm HERM (C0 CFL 0.65 rung, U ladder, R ladder) and REF legs of R (RK3, as planned)
  dropped  every HERMES task (N2C / N2W: a later job), U's RK3 legs (U's reference is a HERM self-reference: a later job)
Same RUN layout (RUN/arm_HERM, RUN/ref...), so the later HERMES job writes beside it in its own RUN.
    <py> ht_pool_hermonly.py <ht_pool arguments>"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ht_pool as HP  # noqa: E402

_ALL0 = HP.all_tasks


def keep(arm, task):
    cid = task.split(":")[1]
    if arm == "HERM":
        return True
    return arm == "REF" and cid.startswith("R")


def all_tasks(job, smoke):
    return [t for t in _ALL0(job, smoke) if keep(t[1], t[2])]


HP.all_tasks = all_tasks

if __name__ == "__main__":
    sys.exit(HP.main())
