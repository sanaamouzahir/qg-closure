"""P3: MOVE finished runs' big data folders from HOME to ORCD POOL and symlink them back (no jax; CPU job only).

Coordinator order 2026-09-26 (Sanaa's standing authorization for this project: moves only, never deletes):
per <run>/<sub> (sub in --subs, default output snapshots):
  1. skip if <run>/<sub> is already a symlink (idempotent re-run); refuse if the destination exists and is non-empty
  2. COPY  <run>/<sub> -> <pool>/<case>__<run>/<sub>   (shutil.copytree, copy2: data + mtimes; symlinks kept as links)
  3. VERIFY every file: same relative path set, same size, same sha256 (full hash of every file, both sides);
     plus every .npy header readable (np.load mmap) and every .h5 openable with h5py, on the DESTINATION
  4. only if 3 passes: remove the SOURCE tree (shutil.rmtree) -- the destination copy stays
  5. SYMLINK <run>/<sub> -> destination; re-hash one file through the link
A manifest (relative path, size, sha256) is written to <pool>/<case>__<run>/<sub>.manifest.json BEFORE step 4 and
the job log prints every file with its checksum.  Any failure leaves the source untouched and stops that run.
Runs listed in --busy (working dirs of running jobs) are skipped.
Usage: python move_to_pool.py --cases-root <P3>/cases --pool /orcd/pool/005/sanaamz/P3 --runs <case>/runs/<run> ...
"""
import argparse, hashlib, json, os, shutil, sys, time
import numpy as np
import h5py


def sha256(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            b = fh.read(bs)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def listing(root):
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            if os.path.islink(p):
                continue
            out[os.path.relpath(p, root)] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-root", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--subs", nargs="+", default=["output", "snapshots"])
    ap.add_argument("--busy", default="", help="colon-separated working dirs of running jobs")
    ap.add_argument("--name", default=None, help="destination folder name for a single run (default <case>__<run>)")
    a = ap.parse_args()
    busy = [b for b in a.busy.split(":") if b]
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "runs": []}
    rc = 0
    for rel in a.runs:
        run = os.path.join(a.cases_root, rel)
        case, runname = rel.split("/runs/")
        rec = {"run": rel, "subs": []}
        report["runs"].append(rec)
        if any(os.path.realpath(b).startswith(os.path.realpath(run)) for b in busy):
            rec["skipped"] = "a running job works in this run"; print(f"== SKIP {rel}: busy", flush=True); continue
        for sub in a.subs:
            src = os.path.join(run, sub)
            dst = os.path.join(a.pool, a.name or f"{case}__{runname}", sub)
            s = {"sub": sub, "src": src, "dst": dst}
            rec["subs"].append(s)
            if os.path.islink(src):
                s["status"] = f"already a symlink -> {os.readlink(src)}"; print(f"== {rel}/{sub}: {s['status']}"); continue
            if not os.path.isdir(src):
                s["status"] = "absent"; print(f"== {rel}/{sub}: absent"); continue
            if os.path.exists(dst) and os.listdir(dst):
                s["status"] = "FAIL destination exists and is non-empty (nothing done)"; rc = 1
                print(f"== FAIL {rel}/{sub}: {dst} exists and is non-empty", flush=True); continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                os.rmdir(dst)                                  # empty dir only (os.rmdir refuses non-empty)
            t0 = time.time()
            shutil.copytree(src, dst, symlinks=True, copy_function=shutil.copy2)
            ls, ld = listing(src), listing(dst)
            ok = set(ls) == set(ld)
            man, bad = [], []
            for r in sorted(ls):
                a_sz, b_sz = os.path.getsize(ls[r]), os.path.getsize(ld[r]) if r in ld else -1
                ha = sha256(ls[r]); hb = sha256(ld[r]) if r in ld else None
                man.append({"path": r, "size": a_sz, "sha256": ha})
                print(f"   {sub}/{r} size={a_sz} sha256={ha} {'OK' if (a_sz == b_sz and ha == hb) else 'MISMATCH'}",
                      flush=True)
                if not (a_sz == b_sz and ha == hb):
                    bad.append(r)
            hdr_bad = []
            for r, p in ld.items():
                try:
                    if r.endswith(".npy"):
                        np.load(p, mmap_mode="r").shape
                    elif r.endswith(".h5"):
                        with h5py.File(p, "r") as h:
                            list(h.keys())
                except Exception as e:                        # noqa: BLE001
                    hdr_bad.append(f"{r}: {type(e).__name__}")
            s.update(n_files=len(ls), bytes=sum(m["size"] for m in man), copy_s=time.time() - t0,
                     path_sets_equal=ok, n_mismatch=len(bad), header_failures=hdr_bad)
            json.dump({"src": src, "dst": dst, "files": man}, open(dst + ".manifest.json", "w"), indent=1)
            if not ok or bad or hdr_bad:
                s["status"] = "FAIL verification (source untouched; destination copy left for inspection)"; rc = 1
                print(f"== FAIL {rel}/{sub}: sets_equal={ok} mismatches={bad[:5]} headers={hdr_bad[:5]}", flush=True)
                continue
            shutil.rmtree(src)
            os.symlink(dst, src)
            probe = sorted(ls)[0] if ls else None
            s["link_rehash_ok"] = (sha256(os.path.join(src, probe)) == man[0]["sha256"]) if probe else None
            s["status"] = "moved"
            print(f"== MOVED {rel}/{sub}: {s['n_files']} files, {s['bytes'] / 1e9:.3f} GB, all sha256 equal, headers ok, "
                  f"symlinked (re-hash through link {s['link_rehash_ok']})", flush=True)
    report["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    report["moved_GB"] = sum(s.get("bytes", 0) for r in report["runs"] for s in r["subs"] if s.get("status") == "moved") / 1e9
    out = os.path.join(a.pool, f"move_report_{os.environ.get('SLURM_JOB_ID', 'local')}.json")
    json.dump(report, open(out, "w"), indent=1)
    print(f"== MOVE REPORT {out}  moved {report['moved_GB']:.3f} GB  rc={rc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
