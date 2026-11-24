"""offline (laptop) reduction of the Zenodo 5803759 D2048 drho-0 files to what phase V needs: per t in (2, 4, 6, 8):
the dye c (and rho) read for the record at sim_time == t by HTTP range requests (no full download), S and dye mass on
the native grid, c sampled exactly at our 256 / 512 cell centres (lk_ref.to_grid)."""
import io, json, sys, time, urllib.request, hashlib
import numpy as np
import h5py
sys.path.insert(0, sys.argv[1])          # lecoanet_kh2d folder
import lk_ref as R, lk_dye as D, lk_phys as PH
OUT = sys.argv[2]
class RangeFile(io.RawIOBase):
    B = 8 << 20
    def __init__(s, url):
        s.url, s.pos, s.cache, s.nreq = url, 0, {}, 0
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "research-client"}), timeout=60)
        s.size = int(r.headers["Content-Length"])
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.pos
    def seek(s, off, wh=0):
        s.pos = off if wh == 0 else (s.pos + off if wh == 1 else s.size + off); return s.pos
    def _blk(s, i):
        if i not in s.cache:
            if len(s.cache) > 64: s.cache.pop(next(iter(s.cache)))
            a, b = i * s.B, min(s.size, (i + 1) * s.B) - 1
            for k in range(10):
                try:
                    req = urllib.request.Request(s.url, headers={"Range": "bytes=%d-%d" % (a, b), "User-Agent": "research-client"})
                    s.cache[i] = urllib.request.urlopen(req, timeout=120).read(); break
                except Exception as ex:
                    print("retry", i, ex, flush=True); time.sleep(10)
            s.nreq += 1
        return s.cache[i]
    def readinto(s, buf):
        n = len(buf); out = bytearray()
        while len(out) < n and s.pos < s.size:
            i, o = divmod(s.pos, s.B); d = s._blk(i)[o:o + n - len(out)]; out += d; s.pos += len(d)
        buf[:len(out)] = out; return len(out)
rec = {}
for t in (2, 4, 6, 8):
    f = "5_2048_1_%d.h5" % t
    t0 = time.time()
    with h5py.File(RangeFile(PH.ZENODO % f), "r") as h:
        st = h["scales"]["sim_time"][()]
        i = int(np.nonzero(np.abs(st - t) < 1e-9)[0][0])
        xf, zf = h["scales"]["x"][()], h["scales"]["z"][()]
        tasks = sorted(h["tasks"].keys())
        c = h["tasks"]["c"][i]; rho = h["tasks"]["rho"][i]
    dxf, dzf = 1.0 / xf.size, 2.0 / zf.size
    S, cmin, cmax = D.entropy(np, rho, c, dxf * dzf)
    r = dict(file=f, md5_record=PH.REF_FILES[f], index=i, sim_time=float(st[i]), tasks=tasks, fine=[int(xf.size), int(zf.size)],
             x0=float(xf[0]), z0=float(zf[0]), x_uniform=bool(np.allclose(np.diff(xf), dxf)), z_uniform=bool(np.allclose(np.diff(zf), dzf)),
             S=S, c_min=cmin, c_max=cmax, dye_mass=float(np.sum(rho * c) * dxf * dzf), mass=float(np.sum(rho) * dxf * dzf),
             c_sha256=hashlib.sha256(np.ascontiguousarray(c).tobytes()).hexdigest(), grids={})
    for N in (256, 512):
        g = R.to_grid(np, c, xf, zf, N)
        np.save("%s/c_t%d_N%d.npy" % (OUT, t, N), g)
        r["grids"][str(N)] = dict(S_sampled=D.entropy(np, R.to_grid(np, rho, xf, zf, N), g, (1.0 / N) ** 2)[0])
    r["wall_s"] = time.time() - t0
    rec[str(t)] = r
    print(json.dumps({k: v for k, v in r.items() if k != "grids"}), flush=True)
    json.dump(rec, open(OUT + "/extract.json", "w"), indent=1)
print("DONE")
