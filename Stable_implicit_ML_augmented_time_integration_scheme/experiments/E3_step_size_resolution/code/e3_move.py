"""Move E3's bulky outputs from HOME to POOL (coordinator order 2026-09-27: HOME quota exceeded).

    python e3_move.py [--dry-run]        (CPU Slurm job; log to POOL)

src = ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E3_step_size_resolution/runs
dst = /orcd/pool/005/sanaamz/E3/runs
1. copy every file of src to dst (same relative path, shutil.copy2), sha256 of source and copy compared per file;
2. only if EVERY file matched: remove the source files, remove the emptied source directories, and replace src by a
   symlink src -> dst (future E3 outputs then land on POOL through the same code paths);
3. manifest (relpath, bytes, sha256) written to dst/../MOVE_MANIFEST_runs.tsv and a summary json.
Nothing outside src is touched; a mismatch leaves src intact and exits 3.  Symlinks inside src are copied as links.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

HOME_E3 = os.path.expanduser("~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E3_step_size_resolution")
SRC = os.path.join(HOME_E3, "runs")
POOL_E3 = "/orcd/pool/005/sanaamz/E3"
DST = os.path.join(POOL_E3, "runs")


def sha(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            b = fh.read(bs)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    assert os.path.isdir(SRC) and not os.path.islink(SRC), "src is not a real directory (already moved?)"
    os.makedirs(DST, exist_ok=True)
    rows, bad, nbytes = [], [], 0
    for root, dirs, files in os.walk(SRC):
        rel = os.path.relpath(root, SRC)
        os.makedirs(os.path.join(DST, rel), exist_ok=True)
        for f in files:
            s = os.path.join(root, f)
            d = os.path.join(DST, rel, f)
            if os.path.islink(s):
                if not os.path.lexists(d):
                    os.symlink(os.readlink(s), d)
                rows.append((os.path.join(rel, f), -1, "symlink:" + os.readlink(s)))
                continue
            if not a.dry_run:
                shutil.copy2(s, d)
            hs = sha(s)
            hd = sha(d) if not a.dry_run else hs
            n = os.path.getsize(s)
            nbytes += n
            rows.append((os.path.join(rel, f), n, hs))
            if hs != hd:
                bad.append(os.path.join(rel, f))
    man = os.path.join(POOL_E3, "MOVE_MANIFEST_runs.tsv")
    with open(man, "w") as fh:
        fh.write("relpath\tbytes\tsha256\n")
        for r in rows:
            fh.write("%s\t%d\t%s\n" % r)
    summ = {"src": SRC, "dst": DST, "n_files": len(rows), "bytes": nbytes, "mismatches": bad, "dry_run": a.dry_run,
            "copy_verify_s": time.time() - t0}
    print("== E3 move: %d files, %.2f GB, mismatches %d" % (len(rows), nbytes / 1e9, len(bad)), flush=True)
    if bad or a.dry_run:
        json.dump(summ, open(os.path.join(POOL_E3, "MOVE_SUMMARY_runs.json"), "w"), indent=1)
        sys.exit(3 if bad else 0)
    # all verified: remove sources, then the emptied directories, then link
    for root, dirs, files in os.walk(SRC, topdown=False):
        for f in files:
            os.remove(os.path.join(root, f))
        for dd in dirs:
            p = os.path.join(root, dd)
            if os.path.islink(p):
                os.remove(p)
            else:
                os.rmdir(p)
    os.rmdir(SRC)
    os.symlink(DST, SRC)
    assert os.path.realpath(SRC) == os.path.realpath(DST)
    summ["linked"] = True
    summ["total_s"] = time.time() - t0
    json.dump(summ, open(os.path.join(POOL_E3, "MOVE_SUMMARY_runs.json"), "w"), indent=1)
    print("== E3 move done: %s -> %s (symlink), %.0f s" % (SRC, DST, summ["total_s"]), flush=True)


if __name__ == "__main__":
    main()
