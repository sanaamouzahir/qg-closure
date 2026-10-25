"""gnd_stamp.py -- write the sha256 gate lines of cam.slurm (between '#SHA-BEGIN' and '#SHA-END') from the files as they
are now, check that every scheme / recorder / net file shared with job 26659970 (nk_guess.slurm) has the SAME bytes (the
new data and the old data must come from identical code), then run the lane's dry-run checks on cam.slurm.
Run after any change to a gated file, before the commit / deploy:
    python -B experiments/S5_3d/full_campaign_four_test_cases/code/full_stamp.py"""
import hashlib
import os
import re
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
GNDD = os.path.dirname(CODE)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(GNDD)))
SLURM = os.path.join(GNDD, os.environ.get("FULL_SLURM", "full.slurm"))
PREV = os.path.join(ROOT, "experiments", "S5_3d", "nk_guess", "nk_guess.slurm")
OWN = ["experiments/S5_3d/full_campaign_four_test_cases/code/full.py",
       "experiments/S5_3d/full_campaign_four_test_cases/code/full128.py",
       "experiments/S5_3d/full_campaign_four_test_cases/code/full_plots.py",
       "experiments/S5_3d/cost_at_matched_accuracy/code/cam.py",
       "experiments/S5_3d/cost_at_matched_accuracy/code/plots_cam.py",
       "experiments/S5_3d/warm_start_and_learned_estimate/code/plots_wle.py",
       "experiments/S5_3d/warm_start_and_learned_estimate/code/wle.py", "integrators/baseline/ark3.py"]
SHARED = ["experiments/S5_3d/nk_pilot/code/nk_pilot.py", "integrators/scheme/rhem3.py", "integrators/scheme/march3.py",
          "integrators/scheme/rhem2.py", "integrators/tools/ledger3d.py", "integrators/rhs/jaxfluids_heat.py",
          "integrators/baseline/rk3.py", "experiments/S5_3d/code/s5_run.py", "experiments/S5_3d/code/e31ctx.py",
          "experiments/S5_3d/code/kcache.py", "integrators/weights/rhem3_Q23.json", "integrators/weights/rhem2_E3.json",
          "integrators/weights/SHA256.txt", "ml3d/features3d.py", "ml3d/models3d.py", "ml3d/fit3d.py",
          "ml3d/fields3d.py", "ml3d/__init__.py"]
BEGIN = "#SHA-BEGIN (full_campaign_four_test_cases/code/full_stamp.py)"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def same_as_previous_job():
    """[(path, now, job 26659970)] for every shared file whose bytes differ from the previous job's gate"""
    prev = dict(re.findall(r"^chk \$D/(\S+) ([0-9a-f]{64})$", open(PREV, encoding="utf-8").read(), flags=re.M))
    bad = []
    for g in SHARED:
        now = sha(os.path.join(ROOT, g))
        if g not in prev or prev[g] != now:
            bad.append((g, now, prev.get(g)))
    return bad


def stamp():
    lines = open(SLURM, encoding="utf-8").read().split("\n")
    i, j = lines.index(BEGIN), lines.index("#SHA-END")
    lines[i + 1:j] = ["chk $D/%s %s" % (g, sha(os.path.join(ROOT, g))) for g in OWN + SHARED]
    open(SLURM, "w", encoding="utf-8", newline="\n").write("\n".join(lines))


if __name__ == "__main__":
    bad = same_as_previous_job()
    for g, now, was in bad:
        print("== DIFFERS from job 26659970: %s now %s, then %s" % (g, now[:12], (was or "absent")[:12]))
    if bad:
        print("== STOP: the new data would not come from the code of the old data")
        sys.exit(2)
    print("== %d shared files byte-identical to job 26659970's gates" % len(SHARED))
    stamp()
    print("== cam.slurm: %d gated files stamped" % (len(OWN) + len(SHARED)))
    sys.path.insert(0, os.path.join(ROOT, "experiments", "S5_3d", "code"))
    import dryrun_jobs as DR
    ok = True
    for name, good, msg in DR.check(SLURM):
        ok &= bool(good)
        print("   %-4s %s%s" % ("ok" if good else "FAIL", name, ("  (%s)" % msg) if msg else ""))
    print("== ALL PASS" if ok else "== FAILURES ABOVE")
    sys.exit(0 if ok else 1)
