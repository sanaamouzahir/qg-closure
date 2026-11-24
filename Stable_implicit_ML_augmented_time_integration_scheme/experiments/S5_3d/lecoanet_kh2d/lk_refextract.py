"""lk_refextract.py -- OFFLINE (laptop, once) reduction of the paper's reference to the hardcoded phase-V data
(lk_refdata.py + refdata/D2048_dye_N256_N512.npz).  Never run by a job.  Partial reads only: HTTP range requests of the
Zenodo 5803759 files 5_2048_1_<t>.h5 (Re 1e5, drho 0, Dedalus 2048), datasets scales/*, tasks/c and tasks/rho at the
record whose sim_time == t.  The fetched 8 MiB blocks are cached ON DISK (CACHE_DIR, so the chunked datasets' scattered
reads never re-download a block and memory stays small) and the cache is DELETED after each file; nothing else is kept
but the outputs.
Per t in (2, 4, 6, 8):
  S         = int rho (-c ln c) dV on the native 3072 x 6144 grid (paper Eq. 5), dye mass, c min / max
  c_t<t>_N<N>  the dye at our N x 2N cell centres (N = 256, 512) by lk_ref.to_grid (exact Fourier sampling), float32
  check     INDEPENDENT of to_grid: when the stored grid starts at 0 and 3072 / N, 6144 / (2N) are even integers, our
            centres (i + 1/2) / N ARE stored grid points (index (i + 1/2) 3072 / N): the stored values read directly
            there; the paper's L2 (Fig. 3 norm) between the two samplings is recorded and must be <= 1e-6 (the P1 bars
            are 4e-4 .. 2e-2)
    python -I lk_refextract.py OUT_DIR          (needs numpy + h5py; writes OUT_DIR/D2048_dye_N256_N512.npz + .json)"""
import ctypes
import hashlib
import io
import json
import os
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lk_dye as D  # noqa: E402
import lk_phys as PH  # noqa: E402
import lk_ref as R  # noqa: E402

GRIDS = (256, 512)
TIMES = (2, 4, 6, 8)
MIN_FREE_GB = float(os.environ.get("LK_REFX_MIN_GB", "1.5"))   # the process peak is ~0.8 GB (one 151 MB field + two FFT buffers)
CACHE_DIR = os.environ.get("LK_REFX_CACHE") or os.path.join(os.environ.get("TEMP", "/tmp"), "lk_refx_cache")
URL = "https://zenodo.org/api/records/5803759/files/%s/content"


def avail_gb():
    try:
        class M(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("t", "a", "tp", "ap", "tv", "av", "ae")]
        m = M()
        m.dwLength = ctypes.sizeof(M)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.a / 2 ** 30
    except Exception:  # noqa: BLE001
        return None


class RangeFile(io.RawIOBase):
    B, KEEP = 8 << 20, 6

    def __init__(self, url, cache_dir):
        self.url, self.pos, self.cache, self.nreq, self.nbytes = url, 0, {}, 0, 0
        self.cdir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "research-client"}),
                                   timeout=60)
        self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, wh=0):
        self.pos = off if wh == 0 else (self.pos + off if wh == 1 else self.size + off)
        return self.pos

    def _blk(self, i):
        if i not in self.cache:
            while len(self.cache) >= self.KEEP:
                self.cache.pop(next(iter(self.cache)))
            fp = os.path.join(self.cdir, "blk_%06d" % i)
            if os.path.isfile(fp):
                self.cache[i] = open(fp, "rb").read()
                return self.cache[i]
            a, b = i * self.B, min(self.size, (i + 1) * self.B) - 1
            for k in range(10):
                try:
                    req = urllib.request.Request(self.url, headers={"Range": "bytes=%d-%d" % (a, b),
                                                                    "User-Agent": "research-client"})
                    self.cache[i] = urllib.request.urlopen(req, timeout=120).read()
                    break
                except Exception as ex:  # noqa: BLE001
                    print("retry block %d: %s" % (i, ex), flush=True)
                    time.sleep(10)
            self.nreq += 1
            self.nbytes += len(self.cache[i])
            with open(fp + ".tmp", "wb") as fh:
                fh.write(self.cache[i])
            os.replace(fp + ".tmp", fp)
            if self.nreq % 20 == 0:
                print("  %d blocks fetched (%.0f MB)" % (self.nreq, self.nbytes / 2 ** 20), flush=True)
        return self.cache[i]

    def readinto(self, buf):
        n, out = len(buf), bytearray()
        while len(out) < n and self.pos < self.size:
            i, o = divmod(self.pos, self.B)
            d = self._blk(i)[o:o + n - len(out)]
            out += d
            self.pos += len(d)
        buf[:len(out)] = out
        return len(out)


def main():
    import h5py
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    arrs, rec = {}, {}
    for t in TIMES:
        a = avail_gb()
        if a is not None and a < MIN_FREE_GB:
            print("STOP: %.2f GB free < %.1f GB (wait and rerun)" % (a, MIN_FREE_GB), flush=True)
            return 3
        f = "5_2048_1_%d.h5" % t
        t0 = time.time()
        cdir = os.path.join(CACHE_DIR, f)
        rf = RangeFile(URL % f, cdir)
        with h5py.File(rf, "r") as h:
            st = h["scales"]["sim_time"][()]
            i = int(np.nonzero(np.abs(st - t) < 1e-9)[0][0])
            xf, zf = h["scales"]["x"][()], h["scales"]["z"][()]
            tasks = sorted(h["tasks"].keys())
            c = h["tasks"]["c"][i]
            rho = h["tasks"]["rho"][i]
        dxf, dzf = 1.0 / xf.size, 2.0 / zf.size
        S, cmin, cmax = D.entropy(np, rho, c, dxf * dzf)
        r = dict(file=f, md5_zenodo_record=PH.REF_FILES[f], index=i, sim_time=float(st[i]), tasks=tasks,
                 fine=[int(xf.size), int(zf.size)], x0=float(xf[0]), z0=float(zf[0]),
                 uniform=bool(np.allclose(np.diff(xf), dxf) and np.allclose(np.diff(zf), dzf)), S=S, c_min=cmin,
                 c_max=cmax, dye_mass=float(np.sum(rho * c) * dxf * dzf), mass=float(np.sum(rho) * dxf * dzf),
                 c_sha256=hashlib.sha256(np.ascontiguousarray(c).tobytes()).hexdigest(), range_requests=rf.nreq,
                 bytes_read=rf.nbytes, grids={})
        del rho
        for N in GRIDS:
            g = R.to_grid(np, c, xf, zf, N)
            arrs["c_t%d_N%d" % (t, N)] = g.astype(np.float32)
            chk = dict(S_sampled_unit_rho=D.entropy(np, np.ones_like(g), g, (1.0 / N) ** 2)[0])
            sx, sz = xf.size / float(N), zf.size / float(2 * N)
            if r["uniform"] and xf[0] == 0.0 and zf[0] == 0.0 and sx == int(sx) and sz == int(sz) and \
                    int(sx) % 2 == 0 and int(sz) % 2 == 0:
                direct = c[int(sx) // 2::int(sx), int(sz) // 2::int(sz)]
                chk.update(direct_read_l2=D.l2(np, g, direct, (1.0 / N) * (1.0 / N)),
                           direct_read_l2_float32=D.l2(np, g.astype(np.float32).astype(np.float64), direct,
                                                       (1.0 / N) * (1.0 / N)),
                           direct_read_max=float(np.max(np.abs(g - direct))))
            else:
                chk["direct_read"] = "not applicable (stored grid offset / ratio)"
            r["grids"][str(N)] = chk
        del c
        import shutil
        shutil.rmtree(cdir)                                   # the raw blocks of this file: deleted (ruling)
        r["cache_deleted"] = not os.path.exists(cdir)
        r["wall_s"] = time.time() - t0
        rec[str(t)] = r
        print(json.dumps({k: v for k, v in r.items() if k not in ("tasks",)}), flush=True)
    p = os.path.join(out, "D2048_dye_N256_N512.npz")
    np.savez_compressed(p, **arrs)
    rec["_npz"] = dict(file=os.path.basename(p), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(),
                       bytes=os.path.getsize(p), keys=sorted(arrs), dtype="float32",
                       made=time.strftime("%FT%TZ", time.gmtime()), source="Zenodo 5803759 via HTTP range reads")
    json.dump(rec, open(os.path.join(out, "D2048_dye_N256_N512.json"), "w"), indent=1)
    print("DONE %s" % json.dumps(rec["_npz"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
