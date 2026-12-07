"""test_lk_refreduce.py -- the offline reduction of LOCAL Zenodo-layout files (lk_refreduce), light (numpy + h5py):
small synthetic files in the Dedalus layout (scales/x, scales/z, scales/sim_time with two records; tasks/c, tasks/rho
(2, Mx, Mz)), a band-limited dye on the 3/2 grid 192 x 384 (|m_x| < 64, |m_z| < 128), times 2 and 4, grids 16 and 32
  reduce    ok; the record at sim_time == t picked (not the +0.05 one); npz keys c_t2_N16 .. c_t4_N32; json sha256 == npz
  sampling  the sampled dye == the analytic series at our cell centres (float32 rounding)
  direct    the independent direct-grid check applies (192 / 16, 384 / 32 even) and is <= 1e-6
  entropy   S == rho (-c ln c) summed on the native grid, recomputed here
  md5       a wrong md5 pin refuses (ok False, no npz written); a missing file refuses
  refdata   lk_refdata.check() on the written pair is ok and S_ref / load read it back
    <py with numpy, h5py> -B test_lk_refreduce.py DIR"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-8s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def series(rng):
    kx, kz = rng.integers(-63, 64, 10), rng.integers(-127, 128, 10)
    a, ph = rng.uniform(0.02, 0.05, 10), rng.uniform(0, 2 * np.pi, 10)
    return lambda X, Z: 0.5 + sum(a[i] * np.cos(2 * np.pi * (kx[i] * X + kz[i] * Z / 2.0) + ph[i]) for i in range(10))


def write(path, t, f):
    import h5py
    xf, zf = np.arange(192) / 192.0, 2.0 * np.arange(384) / 384.0
    X, Z = np.meshgrid(xf, zf, indexing="ij")
    c = np.stack([f(X, Z), f(X, Z) + 0.3])                 # record 1 (t + 0.05) differs: picking it would fail
    rho = np.stack([1.0 + 0.1 * np.cos(2 * np.pi * X), 2.0 + 0 * X])
    with h5py.File(path, "w") as h:
        s = h.create_group("scales")
        s["x"], s["z"], s["sim_time"] = xf, zf, np.array([float(t), t + 0.05])
        g = h.create_group("tasks")
        g["c"], g["rho"] = c, rho
    return c[0], rho[0]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    import lk_refreduce as RR
    import lk_dye as D
    d = sys.argv[1]
    zd, out = os.path.join(d, "zen"), os.path.join(d, "ref")
    os.makedirs(zd, exist_ok=True)
    rng = np.random.default_rng(7)
    fs, raw = {}, {}
    for t in (2, 4):
        fs[t] = series(rng)
        raw[t] = write(os.path.join(zd, "5_2048_1_%d.h5" % t), t, fs[t])
    pins = {"5_2048_1_%d.h5" % t: md5(os.path.join(zd, "5_2048_1_%d.h5" % t)) for t in (2, 4)}
    rec = RR.reduce_local(zd, out, pins, times=(2, 4), grids=(16, 32))
    npz = os.path.join(out, RR.NAME + ".npz")
    z = np.load(npz)
    check("reduce", rec["ok"] and sorted(z.files) == ["c_t2_N16", "c_t2_N32", "c_t4_N16", "c_t4_N32"] and
          rec["npz"]["sha256"] == hashlib.sha256(open(npz, "rb").read()).hexdigest() and
          all(rec["times"][str(t)]["index"] == 0 for t in (2, 4)), keys=sorted(z.files))
    worst = 0.0
    for t in (2, 4):
        for N in (16, 32):
            x, y = (np.arange(N) + 0.5) / N, (np.arange(2 * N) + 0.5) / N
            X, Y = np.meshgrid(x, y, indexing="ij")
            worst = max(worst, float(np.max(np.abs(z["c_t%d_N%d" % (t, N)] - fs[t](X, Y)))))
    check("sampling", worst < 1e-6, worst=worst)
    dc = [(t, N, rec["times"][str(t)]["grids"][str(N)]) for t in (2, 4) for N in (16, 32)]
    check("direct", all(g["applicable"] and g["ok"] and g["direct_l2_float32"] <= 1e-6 for _t, _N, g in dc),
          l2=[(t, N, "%.1e" % g["direct_l2_float32"]) for t, N, g in dc])
    c2, r2 = raw[2]
    S2 = D.entropy(np, r2, c2, (1.0 / 192) * (2.0 / 384))[0]
    check("entropy", abs(rec["S"]["2.0"] - S2) < 1e-14 * abs(S2) + 1e-16, S=rec["S"]["2.0"], want=S2)
    bad = dict(pins, **{"5_2048_1_4.h5": "0" * 32})
    rb = RR.reduce_local(zd, os.path.join(d, "ref_bad"), bad, times=(2, 4), grids=(16,))
    rm = RR.reduce_local(zd, os.path.join(d, "ref_miss"), pins, times=(2, 6), grids=(16,))
    check("md5", (not rb["ok"]) and "npz" not in rb and not os.path.isfile(os.path.join(d, "ref_bad", RR.NAME + ".npz"))
          and not rm["ok"], bad=rb["md5"]["5_2048_1_4.h5"]["ok"], missing=rm["md5"].get("5_2048_1_6.h5"))
    os.environ["LK_REFDATA_DIR"] = out
    os.environ.pop("LK_TEST_REFDATA", None)
    import lk_refdata as RD
    c = RD.check()
    check("refdata", c["ok"] and RD.S_ref(2.0) == rec["S"]["2.0"] and RD.load(16, 2.0)["c"].shape == (16, 32),
          sha=c.get("sha256"))
    badn = [k for k, v in RES.items() if not v["ok"]]
    print("test_lk_refreduce: %d checks, failed %s" % (len(RES), badn))
    return 0 if not badn else 1


if __name__ == "__main__":
    sys.exit(main())
