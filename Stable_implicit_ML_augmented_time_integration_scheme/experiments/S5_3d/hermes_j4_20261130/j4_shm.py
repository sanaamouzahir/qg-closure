"""j4_shm.py -- F2 / F3 of TO_LANE_012 A2: the records of the FIT cases (fit and V steps, first and later) held in the
node's RAM for the whole job, shared by every training process, and the frozen stencil's W x stored once per record.

  build   x19.npy (n, 19, ...) float32 = an exact copy of the memmap rows; t32.npy (n, 5, ...) float32 (t = e / max|d_k|;
          the trainer forms e = t max|d_k| in float32 either way); map.json {rid: row}; DONE.  A memory check first:
          bytes needed (records + one W x per --wx-keys) against min(MemAvailable, the job's memory limit) minus
          --reserve-gb for the processes; if it does not fit NOTHING is written but NOT_USED.json (rc 3): F2 is then
          not used and the report says so.  An existing copy that covers the wanted records is kept.
  wx      wx_<key>.npy (n, 5, ...) float32 = W x of the closed-form fit <key> (j4_cf W/<key>.npz) for every stored
          record, computed on the card by the trainer's own float32 map (j4_model.lin_apply): no training step
          evaluates the stencil again (16.6 ms per record).
/dev/shm belongs to the node: the job script removes the folder when the job ends or is requeued.
    python j4_shm.py build --shm DIR --src RUN=first ... [--reserve-gb 48] [--wx-keys 1] [--workers 8]
    python j4_shm.py wx --shm DIR --src ... --cf CFDIR --key LIN5"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_data as JD  # noqa: E402


def say(m):
    JC.say("j4_shm", m)


def mem_available():
    """(bytes available, how): min of MemAvailable and the job's memory limit (SLURM_MEM_PER_NODE, MB)"""
    av, how = None, []
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                av = int(ln.split()[1]) * 1024
                how.append("MemAvailable %.1f GB" % (av / 1e9))
    except OSError:
        pass
    lim = os.environ.get("SLURM_MEM_PER_NODE")
    if lim:
        lb = int(lim) * 1024 * 1024
        how.append("job limit %.1f GB" % (lb / 1e9))
        av = lb if av is None else min(av, lb)
    return av, "; ".join(how)


def wanted(sources, max_records=0):
    recs = JD.load(sources, JC.FIT5)
    if max_records and len(recs) > max_records:
        recs = [recs[i] for i in np.linspace(0, len(recs) - 1, max_records).astype(int).tolist()]
    return recs


def build(a):
    sources = JD.parse_sources(a.src)
    recs = wanted(sources, a.max_records)
    mp = os.path.join(a.shm, "map.json")
    if os.path.exists(os.path.join(a.shm, "DONE")):
        have = json.load(open(mp))["rows"]
        if all(r["rid"] in have for r in recs):
            say("copy exists and covers the %d records" % len(recs))
            return 0
        say("copy exists but misses records: rebuilt")
        shutil.rmtree(a.shm)
    x0, _ = JD.D.fetch(sources, recs[:1])
    shp = x0.shape[2:]
    cell = int(np.prod(shp))
    need = len(recs) * cell * 4 * (19 + 5 + 5 * a.wx_keys)
    av, how = mem_available()
    par = os.path.dirname(os.path.abspath(a.shm))
    os.makedirs(par, exist_ok=True)
    free = shutil.disk_usage(par).free
    fits = (av is None or need <= av - a.reserve_gb * 1e9) and need <= free
    info = dict(records=len(recs), bytes=need, gb=need / 1e9, available=how, shm_free_gb=free / 1e9,
                reserve_gb=a.reserve_gb, fits=bool(fits), dir=a.shm)
    say("F2 size report: %d records, %.1f GB needed (records + %d W x); %s; %s free %.1f GB; reserve %.0f GB -> %s" % (
        len(recs), need / 1e9, a.wx_keys, how, par, free / 1e9, a.reserve_gb, "fits" if fits else "does NOT fit"))
    if not fits:
        os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
        JC.wjson(a.report, dict(info, used=False))
        return 3
    os.makedirs(a.shm, exist_ok=True)
    X = np.lib.format.open_memmap(os.path.join(a.shm, "x19.npy"), "w+", np.float32, (len(recs), 19) + shp)
    T = np.lib.format.open_memmap(os.path.join(a.shm, "t32.npy"), "w+", np.float32, (len(recs), 5) + shp)
    t0 = time.time()

    def one(i):
        x, t = JD.D.fetch(sources, [recs[i]])
        X[i] = x[0]
        T[i] = t[0].astype(np.float32)
        return i
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, a.workers)) as ex:
        for j, _ in enumerate(ex.map(one, range(len(recs)))):
            if j % 500 == 0:
                say("copied %d / %d (%.0f s)" % (j, len(recs), time.time() - t0))
    X.flush()
    T.flush()
    JC.wjson(mp, dict(rows={r["rid"]: i for i, r in enumerate(recs)}, sources=a.src))
    open(os.path.join(a.shm, "DONE"), "w").write(time.strftime("%c") + "\n")
    JC.wjson(a.report, dict(info, used=True, copy_s=time.time() - t0))
    say("done in %.0f s" % (time.time() - t0))
    return 0


def wx(a):
    import j4_model as M
    out = os.path.join(a.shm, "wx_%s.npy" % a.key)
    if os.path.exists(out + ".ok"):
        say("W x of %s exists" % a.key)
        return 0
    rows = json.load(open(os.path.join(a.shm, "map.json")))["rows"]
    X = np.load(os.path.join(a.shm, "x19.npy"), mmap_mode="r")
    W, sig, offs, sha = M.load_w(a.cf, a.key)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    f = jax.jit(lambda W_, x: M.lin_apply(W_, x, offs))
    Wj = jnp.asarray(W, jnp.float32)
    O = np.lib.format.open_memmap(out, "w+", np.float32, (X.shape[0], 5) + X.shape[2:])
    t0 = time.time()
    for i in range(0, X.shape[0], 8):
        O[i:i + 8] = np.asarray(f(Wj, jnp.asarray(np.asarray(X[i:i + 8, :10], np.float32))))
    O.flush()
    JC.wjson(out + ".ok", dict(key=a.key, sha256_W=sha, n=len(rows), wall_s=time.time() - t0))
    say("W x of %s: %d records in %.0f s" % (a.key, X.shape[0], time.time() - t0))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("build", "wx"))
    p.add_argument("--shm", required=True)
    p.add_argument("--src", action="append", required=True)
    p.add_argument("--cf")
    p.add_argument("--key")
    p.add_argument("--report", default=None)
    p.add_argument("--reserve-gb", type=float, default=48.0)
    p.add_argument("--wx-keys", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-records", type=int, default=0)
    a = p.parse_args(argv)
    if a.report is None:
        a.report = os.path.join(a.shm + "_report.json")
    return build(a) if a.cmd == "build" else wx(a)


if __name__ == "__main__":
    sys.exit(main())
