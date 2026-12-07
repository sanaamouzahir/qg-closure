"""lk_refreduce.py -- the paper's reference reduced from LOCAL copies of the Zenodo 5803759 files (main's ruling 24 Nov:
the four files are put on ORCD scratch ONCE by main; the job reads them, it never downloads).  No network module is
imported (test_lk_nonet); run by lk_valid's stage phase on the compute node when the reduced file is absent.
For each t in TIMES, file 5_2048_1_<t>.h5 (Re 1e5, drho 0, Dedalus 2048 on the 3/2 grid 3072 x 6144):
  md5       the whole file against the record's md5 pinned in lk_refdata.REF_MD5 (a mismatch refuses)
  record    the index whose scales/sim_time == t (to 1e-9); tasks/c and tasks/rho at it; scales/x, scales/z
  S         int rho (-c ln c) dV on the native grid (paper Eq. 5); dye mass; c min / max
  c_t<t>_N<N>  the dye at our N x 2N cell centres (N = 256, 512) by lk_fsample.to_grid (exact Fourier sampling), float32
  direct    the INDEPENDENT check: when the stored grid starts at 0 and 3072 / N, 6144 / (2N) are even integers our
            centres ARE stored grid points: the stored values read there directly, the paper's L2 (Fig. 3 norm) between
            the two samplings must be <= DIRECT_TOL (1e-6; the P1 bars are 4e-4 .. 2e-2), else refused
Output: OUT/D2048_dye_N256_N512.npz + OUT/D2048_dye_N256_N512.json (sha256 of the npz, S per t, the checks, the md5s).
    python -B lk_refreduce.py --zenodo-dir DIR --out OUT"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GRIDS = (256, 512)
TIMES = (2, 4, 6, 8)
DIRECT_TOL = 1e-6
NAME = "D2048_dye_N256_N512"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def reduce_one(np, h5py, path, t, grids=GRIDS):
    import lk_dye as D
    import lk_fsample as FS
    with h5py.File(path, "r") as h:
        st = h["scales"]["sim_time"][()]
        hit = np.nonzero(np.abs(st - t) < 1e-9)[0]
        if not hit.size:
            raise ValueError("%s: no record at sim_time %g (%s)" % (path, t, list(st)))
        i = int(hit[0])
        xf, zf = h["scales"]["x"][()], h["scales"]["z"][()]
        c = h["tasks"]["c"][i]
        rho = h["tasks"]["rho"][i]
    Lx, Lz = 1.0, 2.0
    dxf, dzf = Lx / xf.size, Lz / zf.size
    uniform = bool(np.allclose(np.diff(xf), dxf) and np.allclose(np.diff(zf), dzf))
    S, cmin, cmax = D.entropy(np, rho, c, dxf * dzf)
    r = dict(index=i, sim_time=float(st[i]), fine=[int(xf.size), int(zf.size)], x0=float(xf[0]), z0=float(zf[0]),
             uniform=uniform, S=S, c_min=cmin, c_max=cmax, dye_mass=float(np.sum(rho * c) * dxf * dzf),
             mass=float(np.sum(rho) * dxf * dzf), grids={})
    del rho
    arrs = {}
    for N in grids:
        g = FS.to_grid(np, c, xf, zf, N)
        arrs["c_t%d_N%d" % (t, N)] = g.astype(np.float32)
        chk = {}
        sx, sz = xf.size / float(N), zf.size / float(2 * N)
        if uniform and xf[0] == 0.0 and zf[0] == 0.0 and sx == int(sx) and sz == int(sz) and int(sx) % 2 == 0 and \
                int(sz) % 2 == 0:
            direct = c[int(sx) // 2::int(sx), int(sz) // 2::int(sz)]
            dA = (Lx / N) * (Lz / (2 * N))
            chk.update(direct_l2=D.l2(np, g, direct, dA),
                       direct_l2_float32=D.l2(np, g.astype(np.float32).astype(np.float64), direct, dA),
                       direct_max=float(np.max(np.abs(g - direct))), applicable=True)
            chk["ok"] = bool(chk["direct_l2_float32"] <= DIRECT_TOL)
        else:
            chk.update(applicable=False, ok=False,
                       why="stored grid offset / ratio: our centres are not stored points (x0 %r z0 %r, %g, %g)" % (
                           float(xf[0]), float(zf[0]), sx, sz))
        r["grids"][str(N)] = chk
    return arrs, r


def reduce_local(zdir, out, md5_pins, times=TIMES, grids=GRIDS):
    import numpy as np
    import h5py
    os.makedirs(out, exist_ok=True)
    arrs, rec, ok = {}, dict(times={}, md5={}), True
    for t in times:
        f = "5_2048_1_%d.h5" % t
        p = os.path.join(zdir, f)
        if not os.path.isfile(p):
            rec["md5"][f] = dict(ok=False, why="missing %s" % p)
            ok = False
            continue
        got = md5(p)
        rec["md5"][f] = dict(want=md5_pins.get(f), got=got, ok=(got == md5_pins.get(f)), size=os.path.getsize(p))
        if not rec["md5"][f]["ok"]:
            ok = False
            continue
        t0 = time.time()
        a, r = reduce_one(np, h5py, p, t, grids)
        arrs.update(a)
        r["wall_s"] = time.time() - t0
        rec["times"][str(t)] = r
        ok = ok and all(g["ok"] for g in r["grids"].values())
    if ok:
        p = os.path.join(out, NAME + ".npz")
        np.savez_compressed(p + ".tmp.npz", **arrs)
        os.replace(p + ".tmp.npz", p)
        rec["npz"] = dict(path=p, sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(), bytes=os.path.getsize(p),
                          keys=sorted(arrs), dtype="float32")
    rec.update(ok=ok, made=time.strftime("%FT%TZ", time.gmtime()), zenodo_dir=zdir, direct_tol=DIRECT_TOL,
               S={str(float(t)): rec["times"][str(t)]["S"] for t in times if str(t) in rec["times"]})
    j = os.path.join(out, NAME + ".json")
    with open(j + ".tmp", "w") as fh:
        json.dump(rec, fh, indent=1)
    os.replace(j + ".tmp", j)
    return rec


def main(argv=None):
    import lk_refdata as RD
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rec = reduce_local(a.zenodo_dir, a.out, RD.REF_MD5)
    print(json.dumps(dict(ok=rec["ok"], md5=rec["md5"], S=rec.get("S"), npz=rec.get("npz")), indent=1))
    return 0 if rec["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
