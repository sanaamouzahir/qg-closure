"""test_kh2d_g10_fresh.py -- machine check (18 Dec, 33614009): a G10 rerun must start from an empty working dir.
hm_kh2d_run.gate10 works in $RUN/gate10_v2 and its children return at once on an existing end.json, so a rerun on a new
tree in the old dir fails every cell in ~70 s ("rc U 0 I 0 (want 75)").  Check: in every KH 2-D slurm, the block that
launches gate10 moves $RUN/gate10_v2 aside (mv, never rm) BEFORE the gate10 step.  NEGATIVE TEST first: the check must
fire on fixtures/bad_g10_stale.slurm.  Stdlib only.  Exit 0 = ok."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SLURMS = ("hm_kh2d.slurm", "hm_kh2d_all.slurm")


def check(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    bad = []
    for i, ln in enumerate(lines):
        if " gate10 --out " in ln and "step gate10" in ln:
            j = max(k for k in range(i + 1) if lines[k].startswith("if ! g10ok"))
            blk = lines[j:i]
            if not any("mv $RUN/gate10_v2 " in x for x in blk):
                bad.append("line %d: gate10 launched without moving $RUN/gate10_v2 aside first" % (i + 1))
            if any("rm " in x for x in blk):
                bad.append("line %d: the G10 block deletes (rm) instead of moving" % (i + 1))
    if not any(" gate10 --out " in x for x in lines):
        bad.append("no gate10 launch found")
    return bad


def main():
    neg = check(os.path.join(HERE, "fixtures", "bad_g10_stale.slurm"))
    print("negative test (bad_g10_stale.slurm):", "FIRES" if neg else "SILENT")
    fails = [] if neg else ["negative test silent"]
    for s in SLURMS:
        b = check(os.path.join(HERE, s))
        print("  %-20s %s" % (s, "OK" if not b else "FAIL %s" % b))
        fails += b
    print("test_kh2d_g10_fresh:", "OK" if not fails else "FAIL")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
