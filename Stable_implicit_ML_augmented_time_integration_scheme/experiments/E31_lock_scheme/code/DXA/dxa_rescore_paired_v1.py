"""E31 DXA paired-cell rescore, version 1 (ORCD CPU job; pure numpy via e31_rescore.py; no jax, no GPU).  Opus judge
2026-10-16.  Scores the 22 grid-check cells on the OTHER grid of each pair (KHr_128, B2_128, H1_64, Q1a_64, HOT_128)
against their own same-grid RK3 h/4 references, now that both reference chains finished (25946268 DS, 25946269 +
25953686 DH, remaining 0).  Same id list as the 2026-10-15 00:05 READY note (LOG line 'sbatch -J e31_DXArsc').
Why: the grid check has dx differences but no paired time errors; these give "same physical dt, both grids" errors.
Not blocking for the grid-check verdict (report/GRIDCHECK_VERDICT_20261016.md); strengthens it.

Gate: refuses (exit 2, nothing run) unless the deployed e31_rescore.py / e31_run.py / DXA/dxa_state.py have the
shas below.  Writes only results/R/rescore/OURS__<id>.json (new files; none exist for these ids) via e31_rescore.py,
plus results/R/dxa/rescore_paired_v1.json (provenance: shas, job id, which ids produced a file, which had no states).
    python DXA/dxa_rescore_paired_v1.py        (run from code/, like every E31 CPU job)
"""
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
E31 = os.path.dirname(CODE)
SHAS = {
    os.path.join(CODE, "e31_rescore.py"): "0fd740186010db0e097ccb4d07b0a4904b3a756dc187ca7e2087d2973729361d",
    os.path.join(CODE, "e31_run.py"): "dfcedb819ab38ef4d8fff9d9e7a01f09dce8960e88a1ea7e5fc6b8769d8dd991",
    os.path.join(HERE, "dxa_state.py"): "831f41d8c0dbdecaf96a02f27b526918ea496c03296de5b5919404ca395759c9",
}
IDS = [
    "OURS__KHr_128__x1__base+e36", "OURS__KHr_128__x75__base+e36", "OURS__KHr_128__x100__base+e36",
    "OURS__KHr_128__x150__base+e36", "OURS__KHr_128__x200__base+e36", "OURS__KHr_128__x308__base+e36",
    "OURS__B2_128__x1__base+e36+lin", "OURS__B2_128__x2__base+e36+lin", "OURS__B2_128__x4__base+e36+lin",
    "OURS__B2_128__x10__base+e36+lin",
    "OURS__H1_64__x1__base+e36", "OURS__H1_64__x653__ext+e36", "OURS__H1_64__x754__ext+e36",
    "OURS__Q1a_64__x1__base+e36+lin", "OURS__Q1a_64__x5__base+e36+lin", "OURS__Q1a_64__x12__base+e36+lin",
    "OURS__Q1a_64__x100__ext+e36+lin", "OURS__Q1a_64__x135__ext+e36+lin",
    "OURS__HOT_128__x200__base+e36", "OURS__HOT_128__x2450__base+e36", "OURS__HOT_128__x9800__base+e36",
    "OURS__HOT_128__x12000__base+e36",
]
assert len(IDS) == 22 and len(set(IDS)) == 22


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def main():
    got = {os.path.relpath(p, CODE): (sha(p) if os.path.exists(p) else None) for p in SHAS}
    bad = [k for k, p in zip(got, SHAS) if got[k] != SHAS[p]]
    if bad:
        print("DXA RESCORE PAIRED v1 REFUSED: sha mismatch %s (got %s)" % (bad, got))
        return 2
    rs = os.path.join(E31, "results", "R", "rescore")
    pre = {i: os.path.exists(os.path.join(rs, i + ".json")) for i in IDS}
    t0 = time.time()
    cp = subprocess.run([sys.executable, os.path.join(CODE, "e31_rescore.py"), "R"] + IDS, cwd=CODE)
    post = {i: os.path.exists(os.path.join(rs, i + ".json")) for i in IDS}
    rec = {"version": "dxa_rescore_paired_v1", "job": os.environ.get("SLURM_JOB_ID"),
           "started_unix": t0, "wall_s": time.time() - t0, "rc_e31_rescore": cp.returncode, "shas": got,
           "ids": IDS, "existed_before": [i for i in IDS if pre[i]], "written": [i for i in IDS if post[i]],
           "no_file": [i for i in IDS if not post[i]],
           "note": "no_file = no saved states for that cell (expected for failed_start cells: HOT_128 x2450/x9800/"
                   "x12000, B2_128 x10); any other id in no_file is a STOP for the judge"}
    out = os.path.join(E31, "results", "R", "dxa", "rescore_paired_v1.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    os.replace(out + ".tmp", out)
    print("== DXA RESCORE PAIRED v1 rc=%d written %d/22 no_file %s" % (cp.returncode, len(rec["written"]),
                                                                       rec["no_file"]))
    return 0 if cp.returncode == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
