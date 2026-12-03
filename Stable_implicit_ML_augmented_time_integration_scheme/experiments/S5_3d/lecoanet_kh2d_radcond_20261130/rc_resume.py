"""rc_resume.py -- continue ONE radiative-conduction RUN on a new tree (Sanaa 3 Dec 2026, rc fix5 ruling 4: "one new code
version with the fixes, and continue this SAME RUN on it").  rc_job.slurm refuses a RUN whose TREE_rc.txt != RC_TREE;
it calls this script only when BOTH trees are named: RC_CONTINUE_FROM = the RUN's TREE_rc.txt commit, RC_CONTINUE_TO =
RC_TREE.  Standard library only (runs before the job's environment is sourced).
The audit (lk_job.resumeaudit's rule, for the rc code list):
  * --old == RUN/TREE_rc.txt, --new == the first line of <root>/COMMIT.txt ('commit <new>'), old != new;
  * every file of the NEW rc_code_files.txt is hashed under <root> and compared with RUN/CODE_SHA256_rc.txt (the old
    pin); the changed / added / removed files must all be in ALLOWED (each with its reason), else REFUSED (exit 2);
  * recorded in RUN/checks/tree_continue_<old8>_<new8>.json (both trees, every file old / new sha, the changed set
    and reasons, the phases already finished on the old tree, the ruling, job, utc) and one line in RUN/TREES_rc.txt;
  * the old pins are RENAMED (never deleted) to TREE_rc.txt.<old8> / CODE_SHA256_rc.txt.<old8>; new TREE_rc.txt and
    CODE_SHA256_rc.txt are written (the slurm's own `sha256sum -c` then checks the deployed tree against them).
    python -I -B rc_resume.py --run RUN --root S5_CODE_ROOT --old <full sha> --new <full sha>
Exit 0 ok; 2 refused (nothing renamed or written except the record)."""
import argparse
import hashlib
import json
import os
import sys
import time

RCREL = "experiments/S5_3d/lecoanet_kh2d_radcond_20261130"
ALLOWED = {
    RCREL + "/rc_job.py": "rc fix5 (b) hermext / armext / rkfallback tasks run through rc_job.py; (c) RK3 / RK4 cold fallback "
                          "dropped from the plan (ruling 3)",
    RCREL + "/rc_chain.py": "rc fix5 (a) registers rc_arith on wp_table (POST hook); case build and numerics unchanged",
    RCREL + "/rc_arith.py": "rc fix5 (a) NEW: the arith net price 'unavailable' on a non-positive axpy slope",
    RCREL + "/rc_resume.py": "rc fix5 (d) NEW: this audit",
    RCREL + "/rc_job.slurm": "rc fix5 (d) RC_CONTINUE_FROM / RC_CONTINUE_TO -> rc_resume.py",
    RCREL + "/rc_code_files.txt": "rc fix5: rc_arith.py and rc_resume.py added to the pinned list",
}
RULING = ("Sanaa 3 Dec 2026 ~11:50 (job 31385907 cancelled): one new code version with the fixes (arith slope, "
          "self-call routing, RK3 / RK4 cold fallbacks dropped, this rule); continue this SAME RUN on it, both trees recorded")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_manifest(p):
    out = {}
    with open(p) as fh:
        for ln in fh:
            if ln.strip():
                h, f = ln.rstrip("\n").split(None, 1)
                out[f.strip().lstrip("*")] = h
    return out


def code_list(root):
    with open(os.path.join(root, *RCREL.split("/"), "rc_code_files.txt")) as fh:
        return [x.strip() for x in fh if x.strip() and not x.startswith("#")]


def audit(run, root, old, new):
    """(ok, record, new manifest lines); nothing written"""
    why = []
    pin_p = os.path.join(run, "TREE_rc.txt")
    pin = open(pin_p).read().strip() if os.path.isfile(pin_p) else None
    cm_p = os.path.join(root, "COMMIT.txt")
    commit = open(cm_p).readline().strip() if os.path.isfile(cm_p) else None
    if not (old and pin == old):
        why.append("RC_CONTINUE_FROM %r != the RUN's TREE_rc.txt %r" % (old, pin))
    if not (new and commit == "commit %s" % new):
        why.append("RC_CONTINUE_TO %r != the deployed tree %r (%s)" % (new, commit, cm_p))
    if old and new and old == new:
        why.append("old == new: nothing to continue")
    man_p = os.path.join(run, "CODE_SHA256_rc.txt")
    oldman = read_manifest(man_p) if os.path.isfile(man_p) else {}
    if not oldman:
        why.append("no old pin %s" % man_p)
    lst = code_list(root)
    rows, lines = [], []
    for f in sorted(set(lst) | set(oldman)):
        p = os.path.join(root, *f.split("/"))
        h = sha(p) if os.path.isfile(p) else None
        rows.append(dict(file=f, old=oldman.get(f), new=h, same=(h is not None and h == oldman.get(f)),
                         in_new_list=f in lst, in_old_pin=f in oldman))
    for f in lst:
        p = os.path.join(root, *f.split("/"))
        if not os.path.isfile(p):
            why.append("listed file missing under the new tree: %s" % f)
        else:
            lines.append("%s  %s\n" % (sha(p), f))
    changed = [r["file"] for r in rows if not r["same"]]
    bad = [f for f in changed if f not in ALLOWED]
    if bad:
        why.append("changed outside the declared set: %s" % bad)
    dd = os.path.join(run, "done")
    done_ph = sorted(f[6:-5] for f in (os.listdir(dd) if os.path.isdir(dd) else [])
                     if f.startswith("phase_") and f.endswith(".json") and _ok(os.path.join(dd, f)))
    rec = dict(run=run, root=root, old_tree=old, new_tree=new, run_pin=pin, deployed_commit=commit, ruling=RULING,
               allowed=ALLOWED, files=rows, changed=changed, changed_reasons={f: ALLOWED.get(f) for f in changed},
               n_same=sum(1 for r in rows if r["same"]), phases_finished_on_old_tree=done_ph,
               job=os.environ.get("SLURM_JOB_ID"), segment=os.environ.get("SLURM_RESTART_COUNT"),
               utc=time.strftime("%FT%TZ", time.gmtime()), ok=not why, why=why)
    return (not why), rec, lines


def _ok(p):
    try:
        return bool(json.load(open(p)).get("ok"))
    except (OSError, ValueError):
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    a = ap.parse_args(argv)
    ok, rec, lines = audit(a.run, a.root, a.old.strip(), a.new.strip())
    o8, n8 = (a.old.strip() or "x")[:8], (a.new.strip() or "x")[:8]
    for nm in ("TREE_rc.txt", "CODE_SHA256_rc.txt"):
        if ok and os.path.exists(os.path.join(a.run, "%s.%s" % (nm, o8))):
            ok = False
            rec["why"].append("%s.%s exists already (never overwritten)" % (nm, o8))
    rec["ok"] = ok
    os.makedirs(os.path.join(a.run, "checks"), exist_ok=True)
    rp = os.path.join(a.run, "checks", "tree_continue_%s_%s.json" % (o8, n8))
    with open(rp + ".tmp", "w") as fh:
        json.dump(rec, fh, indent=1)
    os.replace(rp + ".tmp", rp)
    if not ok:
        print("[rc_resume] REFUSED: %s (%s)" % (rec["why"], rp), flush=True)
        return 2
    for nm in ("CODE_SHA256_rc.txt", "TREE_rc.txt"):
        os.rename(os.path.join(a.run, nm), os.path.join(a.run, "%s.%s" % (nm, o8)))
    with open(os.path.join(a.run, "CODE_SHA256_rc.txt"), "w") as fh:
        fh.writelines(lines)
    with open(os.path.join(a.run, "TREE_rc.txt"), "w") as fh:
        fh.write(a.new.strip() + "\n")
    with open(os.path.join(a.run, "TREES_rc.txt"), "a") as fh:
        fh.write("%s job %s seg %s: continued %s -> %s; changed %s; record %s\n" % (
            rec["utc"], rec["job"], rec["segment"], a.old.strip(), a.new.strip(), rec["changed"], rp))
    print("[rc_resume] OK: %s -> %s; %d files byte-identical, changed %s (declared); old pins kept as *.%s; %s" % (
        o8, n8, rec["n_same"], rec["changed"], o8, rp), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
