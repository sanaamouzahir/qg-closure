"""P3: check that a run's output/ and snapshots/ symlinks (to ORCD POOL) work for every consumer (compute node, no jax).

For each of <run>/output and <run>/snapshots: must be a symlink to a directory under the expected POOL root; write,
fsync, read back and compare a probe file THROUGH the link (<link>/.pool_probe_<job>.txt, left in place; it matches no
consumer glob).  Then build a throw-away tree <run>/pool_globtest -> POOL/pool_globtest with the exact layout of a
chained run (output/<case>/domain/data_*.h5 and output/<case>-1/domain/data_*.h5 as empty files, snapshots/cons_t*.npy)
and confirm that the SAME glob patterns the consumers use see the files through the directory symlinks:
  run_chain.all_h5 / dedupe_restart_h5 / diagnostics.find_h5_dir : glob(<run>/output/*/domain/data_*.h5)
  runplots paths.h5_files                                         : glob(<run>/output/**/domain/data_*.h5, recursive)
  diagnostics / compare_grid snapshots                            : glob(<run>/snapshots/cons_t*.npy)
and runplots' own paths.h5_files() imported from tools/runplots (the real function, not a copy).
The glob-test tree is left in place under POOL (nothing is deleted).  Writes <run>/tables/pool_check.json; exit 0 iff
every check passes.   Usage (cwd = <run>/code): python pool_check.py --pool-root /orcd/pool/005/sanaamz/P3/<name>
"""
import argparse, glob, json, os, socket, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-root", required=True)
    ap.add_argument("--runplots", required=True, help="tools/ dir that contains the runplots package")
    a = ap.parse_args()
    job = os.environ.get("SLURM_JOB_ID", "local")
    pool = os.path.realpath(a.pool_root)
    res = {"host": socket.gethostname(), "job": job, "pool_root": pool, "checks": []}

    def chk(name, ok, info=None):
        res["checks"].append({"check": name, "pass": bool(ok), "info": info})
        print(f"== POOL {'PASS' if ok else 'FAIL'} {name} {info if info is not None else ''}", flush=True)

    for sub in ("output", "snapshots"):
        link = os.path.join(RUN_ROOT, sub)
        tgt = os.path.realpath(link)
        chk(f"{sub} is a symlink", os.path.islink(link), os.readlink(link) if os.path.islink(link) else None)
        chk(f"{sub} resolves to a directory under POOL", os.path.isdir(tgt) and os.path.commonpath([tgt, pool]) == pool,
            tgt)
        probe = os.path.join(link, f".pool_probe_{job}.txt")
        payload = f"p3 pool probe job {job} host {res['host']}\n"
        with open(probe, "w") as fh:
            fh.write(payload); fh.flush(); os.fsync(fh.fileno())
        chk(f"{sub}: write+read through the link", open(probe).read() == payload
            and os.path.exists(os.path.join(tgt, os.path.basename(probe))), probe)
    # glob semantics through directory symlinks, on a throw-away tree with the chained-run layout
    gt_pool = os.path.join(pool, "pool_globtest")
    gt = os.path.join(RUN_ROOT, "pool_globtest")
    os.makedirs(os.path.join(gt_pool, "real_output", "caseA", "domain"), exist_ok=True)
    os.makedirs(os.path.join(gt_pool, "real_output", "caseA-1", "domain"), exist_ok=True)
    os.makedirs(os.path.join(gt_pool, "real_snapshots"), exist_ok=True)
    for d, f in (("caseA", "data_0.0000000000.h5"), ("caseA", "data_0.0250000000.h5"), ("caseA-1", "data_0.0250000000.h5")):
        open(os.path.join(gt_pool, "real_output", d, "domain", f), "a").close()
    open(os.path.join(gt_pool, "real_snapshots", "cons_t0.000000.npy"), "a").close()
    os.makedirs(gt, exist_ok=True)
    for sub in ("output", "snapshots"):
        ln = os.path.join(gt, sub)
        if not os.path.lexists(ln):
            os.symlink(os.path.join(gt_pool, f"real_{sub}"), ln)
    g1 = sorted(glob.glob(os.path.join(gt, "output", "*", "domain", "data_*.h5")))
    g2 = sorted(glob.glob(os.path.join(gt, "output", "**", "domain", "data_*.h5"), recursive=True))
    g3 = sorted(glob.glob(os.path.join(gt, "snapshots", "cons_t*.npy")))
    chk("glob output/*/domain/data_*.h5 through the symlink (run_chain, dedupe, diagnostics)", len(g1) == 3, len(g1))
    chk("glob output/**/domain/data_*.h5 recursive through the symlink (runplots pattern)", len(g2) == 3, len(g2))
    chk("glob snapshots/cons_t*.npy through the symlink", len(g3) == 1, len(g3))
    sys.path.insert(0, a.runplots)
    try:
        from runplots import paths as rp_paths
        fs = rp_paths.h5_files(gt)
        chk("runplots.paths.h5_files(run) through the symlink (real function)", len(fs) == 3, len(fs))
    except Exception as e:                                   # noqa: BLE001
        chk("runplots.paths.h5_files import/call", False, f"{type(e).__name__}: {e}")
    res["all_pass"] = all(c["pass"] for c in res["checks"])
    os.makedirs(os.path.join(RUN_ROOT, "tables"), exist_ok=True)
    json.dump(res, open(os.path.join(RUN_ROOT, "tables", "pool_check.json"), "w"), indent=1)
    print(f"== POOL all_pass={res['all_pass']}", flush=True)
    sys.exit(0 if res["all_pass"] else 1)


if __name__ == "__main__":
    main()
