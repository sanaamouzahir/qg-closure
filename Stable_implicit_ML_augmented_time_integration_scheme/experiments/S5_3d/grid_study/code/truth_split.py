"""truth_split.py -- the truth campaign (truth_campaign.py, UNCHANGED) on a SUBSET of its tasks, selected by grid size.

Sanaa 12 Nov 2026: the one-H200 truth job (28832605, all 36 tasks) is split into two submissions:
  --split small : every 64^3 and 128^3 task (30)  -> ONE L40S (mit_normal_gpu), layout 'single' with L40S memory caps
  --split big   : the six 256^3 tasks              -> H200s (mit_preemptable), layout 'lanes', one 256^3 chain per GPU
How: truth_cases.campaign (the one task list that tasks() / plan() / dry() / run() read) is wrapped IN THIS PROCESS by a
filter on N; nothing on disk is edited.  Child processes import the unwrapped modules: truth_run.py names a run from the
FULL list (so the run names are those of the full campaign), and the dry's fresh 'plan' builds all 36 schedules.
'small' only: the 'single' layout's memory caps (calibrated for one H200, 141 GB) are replaced by L40S caps (46068 MiB
card): 128^3 0.20 (9.7 GB; 6.67 GB measured on an L40S, 7.26 GB on an H200, + recorders), 64^3 0.04 (1.9 GB; 0.85 GB
measured with recorders); budget 0.76 of the card for the caps (3 x 128^3 + 4 x 64^3 at most) + ~0.5 GB CUDA context per
process (7 x 0.5 = 3.5 GB) = 0.83 of the card, under the 0.90 limit (10 % margin).
    python -B truth_split.py {run,dry,plan} --split small|big --out OUT [any truth_campaign.py option]
    python -B truth_split.py check [--priorities P1,P2,P3]   (no jax: the subsets are disjoint, their union = the full list)
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import truth_cases as TC                                                   # noqa: E402
import truth_campaign as CAMP                                              # noqa: E402

SPLITS = {"small": lambda r: r["N"] < 256, "big": lambda r: r["N"] >= 256}
EXPECT = {"small": 30, "big": 6}                                           # for P1,P2,P3 (the 36-task campaign)
L40S_FRAC = {64: 0.04, 128: 0.20, 256: 0.90}                               # 256 never used by 'small' (no 256 task)
L40S_BUDGET = 0.76
L40S_K = 7
_FULL = TC.campaign


def subset(split, priorities):
    return [r for r in _FULL(priorities) if SPLITS[split](r)]


FAILED_MARK = "failed_deterministic.json"    # 12 Nov: a run directory with this record is a recorded failure, never re-run
_STATE = CAMP.state


def state(out, t):
    """truth_campaign.state + one extra outcome: 'failed_det' when the run directory holds FAILED_MARK (launch() then
    skips the task with rc 3, a recorded outcome, exactly like a guard-stopped run)"""
    s = _STATE(out, t)
    if s == "todo" and os.path.exists(os.path.join(CAMP.run_dir_of(out, t["name"]), FAILED_MARK)):
        return "failed_det"
    return s


def select(split):
    """wrap truth_cases.campaign in this process; 'small' also gets the L40S memory caps"""
    keep = SPLITS[split]

    def campaign(priorities=("P1",)):
        return [r for r in _FULL(priorities) if keep(r)]
    TC.campaign = campaign
    CAMP.state = state
    if split == "small":
        CAMP.SINGLE_FRAC = dict(L40S_FRAC)
        CAMP.SINGLE_BUDGET = L40S_BUDGET
        CAMP.SINGLE_K = L40S_K


def check(priorities):
    full = [r["name"] for r in _FULL(priorities)]
    sub = {s: [r["name"] for r in subset(s, priorities)] for s in SPLITS}
    bad = []
    if len(set(full)) != len(full):
        bad.append("duplicate names in the full list")
    if set(sub["small"]) & set(sub["big"]):
        bad.append("overlap: %s" % sorted(set(sub["small"]) & set(sub["big"])))
    if sorted(sub["small"] + sub["big"]) != sorted(full):
        bad.append("union != full list (lost: %s)" % sorted(set(full) - set(sub["small"]) - set(sub["big"])))
    for s in SPLITS:
        Ns = sorted(set(r["N"] for r in subset(s, priorities)))
        print("== %-5s %2d tasks, grids %s" % (s, len(sub[s]), Ns))
        for n in sub[s]:
            print("   %s %s" % (s, n))
        if tuple(priorities) == ("P1", "P2", "P3") and len(sub[s]) != EXPECT[s]:
            bad.append("%s has %d tasks, expected %d" % (s, len(sub[s]), EXPECT[s]))
    print("== full %d = small %d + big %d" % (len(full), len(sub["small"]), len(sub["big"])))
    for m in bad:
        print("CHECK FAIL: " + m)
    print("CHECK %s" % ("PASS" if not bad else "FAIL"))
    return 0 if not bad else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "check":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--priorities", default="P1,P2,P3")
        a = ap.parse_args(argv)
        return check(tuple(a.priorities.split(",")))
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--split", choices=sorted(SPLITS), required=True)
    a, rest = ap.parse_known_args(argv)
    select(a.split)
    print("[truth_split] split %s: %s; caps %s budget %g K %d" % (
        a.split, "N < 256" if a.split == "small" else "N >= 256", CAMP.SINGLE_FRAC, CAMP.SINGLE_BUDGET, CAMP.SINGLE_K),
        flush=True)
    return CAMP.main(rest)


if __name__ == "__main__":
    sys.exit(main())
