"""ht_resume.py -- a DECLARED, AUDITED resume of an ht job RUN onto a new tree (lk_job.resumeaudit's pattern), used by
ht_job1 / ht_job2.slurm when HT_RESUME_FROM is set and the RUN's tree pin differs from HT_TREE.  Pure python (no jax).
  refuse unless  HT_RESUME_FROM == RUN/TREE_ht.txt (the old pin), HT_TREE and S5_CODE_ROOT set;
                 every file of the NEW code list (ht_code_files.txt under S5_CODE_ROOT) is byte-identical (sha256) to the
                 RUN's CODE_SHA256_ht.txt, except the files declared in RESUME_ALLOWED (with their reasons);
                 no task folder or result is touched: the task markers (end.json / fail.json / ckpt.json of every task)
                 are fingerprinted before and after the audit and must be equal
  on success     the old manifest and pin are KEPT beside (renamed *.<old8>, never deleted), the new ones written, and the
                 record RUN/checks/resume_<old8>_<new8>.json; on refusal the record is written and nothing else changes
    python ht_resume.py audit --run RUN            (env HT_RESUME_FROM, HT_TREE, S5_CODE_ROOT)   exit 0 ok, 2 refused"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
D = "experiments/S5_3d/hermes_test_eqs_20261207/"
# the files a resume may change, and why (Sanaa 8 Dec: job 1 run order C0, then R, then U)
RESUME_ALLOWED = {
    D + "ht_pool.py": "HT_ORDER run order (c0:r:u); queue() -- the pool order only, no numerics",
    D + "ht_job1.slurm": "the resume-audit hook (HT_RESUME_FROM) + HT_ORDER pass-through",
    D + "ht_job2.slurm": "the resume-audit hook (HT_RESUME_FROM)",
    D + "ht_resume.py": "this audit (new file)",
    D + "ht_code_files.txt": "lists ht_resume.py",
    D + "test_ht_fam.py": "tests of the order and of this audit (never run by the jobs)",
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(tmp, p)


def markers(run):
    """{task dir: {marker: sha256}} of every task's end.json / fail.json / ckpt.json (results are never touched)"""
    out = {}
    for pat in ("*/runs/*/*/end.json", "*/runs/*/*/fail.json", "*/runs/*/*/ckpt.json"):
        for p in glob.glob(os.path.join(run, pat)):
            out[os.path.relpath(p, run).replace(os.sep, "/")] = sha(p)
    return out


def audit(run, allowed=None):
    allowed = RESUME_ALLOWED if allowed is None else allowed
    old = open(os.path.join(run, "TREE_ht.txt")).read().strip()
    new = os.environ.get("HT_TREE")
    root = os.environ.get("S5_CODE_ROOT")
    want = os.environ.get("HT_RESUME_FROM")
    rec = dict(old_tree=old, new_tree=new, resume_from=want, root=root, allowed=allowed,
               utc=time.strftime("%FT%TZ", time.gmtime()), job=os.environ.get("SLURM_JOB_ID"))
    why = []
    if not (want and old == want and new and root):
        why.append("HT_RESUME_FROM %r != TREE_ht.txt %r (or HT_TREE / S5_CODE_ROOT unset)" % (want, old))
    root = root or SI
    m0 = markers(run)
    oldman = {}
    for ln in open(os.path.join(run, "CODE_SHA256_ht.txt")):
        if ln.strip():
            h, f = ln.split(None, 1)
            oldman[f.strip().lstrip("*")] = h
    lst = [x.strip() for x in open(os.path.join(root, *(D + "ht_code_files.txt").split("/")))
           if x.strip() and not x.startswith("#")]
    rows = []
    for f in sorted(set(lst) | set(oldman)):
        p = os.path.join(root, *f.split("/"))
        h = sha(p) if os.path.isfile(p) else None
        rows.append(dict(file=f, old=oldman.get(f), new=h, same=(h == oldman.get(f)), in_new_list=f in lst))
    changed = [r["file"] for r in rows if not r["same"]]
    bad = [f for f in changed if f not in allowed]
    if bad:
        why.append("changed outside the declared set: %s" % bad)
    m1 = markers(run)
    if m0 != m1:
        why.append("task markers changed during the audit")
    rec.update(files=rows, changed=changed, changed_reasons={f: allowed.get(f) for f in changed},
               n_identical=sum(1 for r in rows if r["same"]), task_markers=len(m1), ok=not why, why=why)
    wjson(os.path.join(run, "checks", "resume_%s_%s.json" % ((old or "x")[:8], (new or "x")[:8])), rec)
    if why:
        print("[ht_resume] REFUSED %s" % why, flush=True)
        return 2
    for nm in ("CODE_SHA256_ht.txt", "TREE_ht.txt"):
        os.replace(os.path.join(run, nm), os.path.join(run, "%s.%s" % (nm, old[:8])))
    with open(os.path.join(run, "CODE_SHA256_ht.txt"), "w", newline="\n") as fh:
        for f in lst:
            fh.write("%s  %s\n" % (sha(os.path.join(root, *f.split("/"))), f))
    with open(os.path.join(run, "TREE_ht.txt"), "w", newline="\n") as fh:
        fh.write(new + "\n")
    print("[ht_resume] OK: %d files byte-identical, changed %s (declared); %d task markers untouched; old pin kept as "
          "*.%s" % (rec["n_identical"], changed, len(m1), old[:8]), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("audit",))
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    return audit(a.run)


if __name__ == "__main__":
    sys.exit(main())
