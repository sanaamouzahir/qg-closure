"""Environment snapshot of one Slurm job (start and end), written by the job script:

    python -B code/envsnap.py --campaign C --tag start|end [--root R]   ->  R/logs/C/env_<jobid>_<tag>.json

Contents: node, job id, partition, timestamps; nvidia-smi (model, clocks, temperature, memory used / total, driver);
jax, jaxlib and jax-fluids versions and the jax-fluids commit (pip direct_url or the source tree's git HEAD, read-only);
XLA_FLAGS and the other XLA / JAX environment variables; the deployed tree's commit (DEPLOY_COMMIT.txt shipped by
deploy.sh) and the sha256 of every code file used (integrators/, ml3d/, experiments/S5_3d/code/: *.py, *.json, *.txt),
checked against DEPLOY_MANIFEST.sha256 where present.  Cheap: one nvidia-smi call, version lookups, hashing ~100 small
files; no GPU work (peak GPU memory is a per-process number: each case process writes it in its own summary).
jax is imported only inside main (never at --help).
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5DIR = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5DIR))


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as ex:                                  # noqa: BLE001
        return "unavailable: %s" % ex


def gpu():
    q = "name,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,memory.used,memory.total,driver_version,power.draw"
    out = _run(["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader"])
    rows = []
    for ln in out.splitlines():
        v = [x.strip() for x in ln.split(",")]
        rows.append(dict(zip(q.split(","), v)) if len(v) == len(q.split(",")) else {"raw": ln})
    return rows or out


def versions():
    out = {"python": platform.python_version()}
    try:
        from importlib import metadata as md
    except ImportError:
        md = None
    for pkg in ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda13-plugin", "jaxfluids", "jax-fluids", "numpy"):
        try:
            out[pkg] = md.version(pkg) if md else None
            du = md.distribution(pkg).read_text("direct_url.json") if md else None
            if du:
                out[pkg + "_direct_url"] = json.loads(du)
        except Exception:                                    # noqa: BLE001
            pass
    try:
        import jaxfluids
        src = os.path.dirname(os.path.abspath(jaxfluids.__file__))
        out["jaxfluids_path"] = src
        head = _run(["git", "-C", src, "rev-parse", "HEAD"])          # read-only
        out["jaxfluids_commit"] = head if len(head) == 40 else None
    except Exception as ex:                                  # noqa: BLE001
        out["jaxfluids_error"] = str(ex)[:200]
    return out


def code_hashes():
    files = []
    for pat in ("integrators/**/*.py", "integrators/**/*.json", "integrators/**/*.txt", "ml3d/**/*.py",
                "experiments/S5_3d/code/*.py", "experiments/S5_3d/*.slurm"):
        files += glob.glob(os.path.join(SI, pat), recursive=True)
    out = {}
    for f in sorted(set(files)):
        if "__pycache__" in f:
            continue
        rel = os.path.relpath(f, SI).replace(os.sep, "/")
        out[rel] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    man, mismatch = {}, []
    mp = os.path.join(SI, "DEPLOY_MANIFEST.sha256")
    if os.path.isfile(mp):
        for ln in open(mp):
            h, _, f = ln.strip().partition(" ")
            man[f.lstrip("*").strip()] = h
        mismatch = sorted(f for f, h in out.items() if f in man and man[f] != h)
    commit = None
    cp = os.path.join(SI, "DEPLOY_COMMIT.txt")
    if os.path.isfile(cp):
        commit = dict(ln.strip().split(" ", 1) for ln in open(cp) if " " in ln.strip())
    return out, {"deploy": commit, "manifest_files": len(man), "differs_from_manifest": mismatch}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--tag", required=True, choices=("start", "end"))
    ap.add_argument("--root", default=S5DIR)
    a = ap.parse_args(argv)
    job = os.environ.get("SLURM_JOB_ID", "nojob")
    hashes, dep = code_hashes()
    snap = {"tag": a.tag, "utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "node": platform.node(),
            "job_id": job, "job_name": os.environ.get("SLURM_JOB_NAME"),
            "partition": os.environ.get("SLURM_JOB_PARTITION"), "gpu": gpu(), "versions": versions(),
            "env": {k: v for k, v in os.environ.items() if k.startswith(("XLA_", "JAX_", "CUDA_VISIBLE", "S5_"))},
            "deployed": dep, "code_sha256": hashes}
    d = os.path.join(a.root, "logs", a.campaign)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "env_%s_%s.json" % (job, a.tag))
    tmp = "%s.tmp.%d" % (p, os.getpid())
    with open(tmp, "w") as fh:
        json.dump(snap, fh, indent=1)
    os.replace(tmp, p)
    print("== env snapshot %s (%d code files, deployed commit %s, %d differ from the manifest)" % (
        p, len(hashes), (dep["deploy"] or {}).get("commit"), len(dep["differs_from_manifest"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
