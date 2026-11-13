"""tables_bundle.py -- every table and record of the truth (convergence) campaign in ONE uncompressed tar for the laptop,
with INDEX.csv (file, run, grid, dt, kind, bytes, sha256) and SHA256SUMS.  Sanaa 13 Nov 2026: tables and records only;
NO field_*.npy states, NO checkpoints (work/ckpt.npy, work/ckpt_spectra*.npz), NO pictures (*.png and png/ folders).
Reads only; writes the tar + its index next to each other.
    python -B tables_bundle.py --out DIR --map small_post=PATH --map big_post=PATH --map merged_post=PATH \
                               --map runs_small=PATH --map runs_big=PATH
Each --map NAME=PATH puts PATH's tree under NAME/ in the bundle.  Symbolic links are not followed (the merged root is
never mapped: its links point at the run folders already mapped).
"""
import argparse
import csv
import hashlib
import os
import re
import sys
import tarfile

SKIP_DIRS = {"png"}


def skip(rel, name):
    if name.endswith(".png") or name.startswith("field_") and name.endswith(".npy"):
        return True
    parts = rel.replace("\\", "/").split("/")
    if any(p in SKIP_DIRS for p in parts[:-1]):
        return True
    if "work" in parts[:-1] and (name == "ckpt.npy" or name.startswith("ckpt_spectra") or name.endswith(".tmp.npz")):
        return True
    return False


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def kind_of(name, rel):
    n = name.lower()
    for k, pat in (("time_error", r"^time_error"), ("pairwise", r"^pairwise"), ("richardson", r"^richardson"),
                   ("fields_diff", r"^fields_diff"), ("spectral_ratio", r"^spectral_ratio"),
                   ("spectral_cutoff", r"^spectral_cutoff"), ("spectra_common", r"^spectra_common"),
                   ("spectra_check", r"^spectra_recompute"), ("scalars", r"^scalars"), ("spectra", r"^spectra\.npz$"),
                   ("solves", r"^solves"), ("run_info", r"^run_info"), ("run_records", r"^run_records"),
                   ("runs_status", r"^runs_status"), ("result", r"^result\.json$"), ("manifest", r"manifest"),
                   ("population", r"^population"), ("windows", r"^windows"), ("roots", r"^roots"),
                   ("t0_vs_stored", r"^t0_vs_stored"), ("steps", r"^steps\.npz$"), ("predictions", r"^predictions"),
                   ("k_resolved", r"^k_resolved"), ("params", r"^params_"), ("truth_info", r"^truth_info"),
                   ("truth_done", r"^truth_done"), ("failed_marker", r"failed_deterministic"),
                   ("tier2_decision", r"^tier2"), ("tier3_static", r"^tier3"), ("guard", r"^guard"),
                   ("where_pointer", r"\.where\.json$"), ("log", r"\.log$")):
        if re.search(pat, n):
            return k
    if "/steps/" in "/" + rel.replace("\\", "/"):
        return "steps_chunk"
    if "/work/" in "/" + rel.replace("\\", "/"):
        return "checkpoint_record" if n.endswith(".json") else "setup"
    return os.path.splitext(n)[1].lstrip(".") or "other"


def run_grid_dt(top, rel, name):
    parts = rel.replace("\\", "/").split("/")
    run = ""
    if top.startswith("runs_"):
        run = parts[0]
        if run.startswith("_gs_") and len(parts) > 1:
            run = run[4:]
        elif run == "logs":
            run = re.sub(r"\.log$", "", name)
        elif run.endswith(".where.json"):
            run = run[:-len(".where.json")]
    else:
        run = "post:" + (parts[0] if len(parts) > 1 else "all")
    m = re.search(r"_N(\d+)", run) or re.search(r"_N?(\d+)(?:_|\.)", name) or re.search(r"N(\d+)", name)
    grid = m.group(1) if m else ""
    d = re.search(r"_dtx([0-9p]+)", run)
    dt = ("dt x %s" % d.group(1).replace("p", ".")) if d else ""
    if "_f0p" in run:
        dt += " (window fraction %s)" % re.search(r"_f(\d+p\d+)", run).group(1).replace("p", ".")
    return run, grid, dt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--map", action="append", required=True)
    ap.add_argument("--name", default="truth_convergence_tables")
    ap.add_argument("--exclude", default=None, help="regex on the bundle path: matching files are left out (e.g. runs a "
                    "job is still writing)")
    a = ap.parse_args(argv)
    exc = re.compile(a.exclude) if a.exclude else None
    os.makedirs(a.out, exist_ok=True)
    rows, skipped = [], {}
    tpath = os.path.join(a.out, a.name + ".tar")
    with tarfile.open(tpath + ".part", "w", format=tarfile.PAX_FORMAT) as tf:
        for m in a.map:
            top, src = m.split("=", 1)
            if not os.path.isdir(src):
                print("missing map %s -> %s" % (top, src))
                continue
            for dp, dns, fns in os.walk(src, followlinks=False):
                dns.sort()
                for fn in sorted(fns):
                    p = os.path.join(dp, fn)
                    rel = os.path.relpath(p, src)
                    if os.path.islink(p) or not os.path.isfile(p):
                        continue
                    if skip(rel, fn):
                        k = "png" if fn.endswith(".png") else ("field_state" if fn.startswith("field_") else "checkpoint")
                        skipped[k] = skipped.get(k, 0) + 1
                        continue
                    arc = top + "/" + rel.replace("\\", "/")
                    if exc is not None and exc.search(arc):
                        skipped["excluded_running"] = skipped.get("excluded_running", 0) + 1
                        continue
                    h = sha(p)
                    tf.add(p, arcname=arc, recursive=False)
                    run, grid, dt = run_grid_dt(top, rel, fn)
                    rows.append(dict(file=arc, run=run, grid=grid, dt=dt, kind=kind_of(fn, rel), bytes=os.path.getsize(p),
                                     sha256=h))
    os.replace(tpath + ".part", tpath)
    with open(os.path.join(a.out, "INDEX.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "run", "grid", "dt", "kind", "bytes", "sha256"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as fh:
        for r in rows:
            fh.write("%s  %s\n" % (r["sha256"], r["file"]))
    with open(os.path.join(a.out, "SKIPPED.txt"), "w") as fh:
        for k, v in sorted(skipped.items()):
            fh.write("%s %d\n" % (k, v))
    print("bundle %s: %d files, %.3f GB; skipped %s; tar sha256 %s" % (
        tpath, len(rows), sum(r["bytes"] for r in rows) / 1e9, skipped, sha(tpath)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
