"""lk_ref.py -- the paper's reference data (Zenodo 5803759, Lecoanet et al. 2016; Re 1e5, drho 0, Dedalus 2048 x 4096,
snapshots t = 2, 4, 6, 8; files 5_2048_1_<t>.h5) fetched into scratch and reduced to what phase V compares.
CPU only (numpy + h5py), never on the login node: run by lk_dl.slurm (a small CPU job), resumable, md5-checked.
  fetch    curl -L -C - (resume) each file into $LK_REF, md5 against the Zenodo record (lk_phys.REF_FILES); a bad md5 is
           moved aside (kept, renamed .bad_<stamp>) and fetched again once; the result in $LK_REF/fetch.json
  layout   the HDF5 layout (groups, datasets, shapes, the scales) of each file -> $LK_REF/layout.json (no assumption is
           made silently: the field names are matched by FIELDS below, and the match is recorded)
  prep     per file / time t: the record whose sim_time == t (to 1e-9); from the Dedalus grid (stored on the 3/2
           dealiased grid: x 3072, z 6144 for the 2048 x 4096 modes -- read from scales/x, scales/z) to the cell centres
           of each of our grids N x 2N (x_i = (i + 1/2)/N, y_j = (j + 1/2)/N), EXACTLY: the stored samples are
           Fourier-transformed (no aliasing: 3072 >= 2048 modes), each mode gets the phase of the target offset, the
           spectrum is folded modulo the target count (the alias sum of SAMPLING a band-limited series at coarser points:
           point values, not a truncation) and inverse-transformed.  Saved: c, u (x velocity), w (z velocity -> our y),
           rho, T on each grid as float64 npz; the entropy S = int rho (-c ln c) dV and the dye mass on the native grid
           (trapezoid = rectangle sum on a periodic uniform grid); c min / max.  -> $LK_REF/prep/ + prep.json
    python -B lk_ref.py fetch|layout|prep --ref DIR [--grids 256 512 1024]"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lk_phys as PH  # noqa: E402

# candidate names of each field in the Dedalus 'tasks' group (matched case-insensitively, first hit wins; recorded)
FIELDS = {"c": ("c", "dye", "s", "C"), "u": ("u", "ux", "vx", "u_x"), "w": ("w", "uz", "vz", "u_z", "v"),
          "rho": ("rho", "density", "r"), "T": ("T", "temp", "temperature")}


def say(m):
    print("[lk_ref %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fetch(ref):
    os.makedirs(ref, exist_ok=True)
    res = {}
    for f, want in sorted(PH.REF_FILES.items()):
        p = os.path.join(ref, f)
        rec = dict(url=PH.ZENODO % f, want_md5=want, attempts=[])
        for attempt in range(2):
            if not (os.path.isfile(p) and os.path.getsize(p) == PH.REF_SIZE):
                cmd = ["curl", "-sS", "-L", "--retry", "8", "--retry-delay", "20", "--connect-timeout", "60",
                       "-A", "research-client", "-C", "-", "-o", p, PH.ZENODO % f]
                rc = subprocess.call(cmd)
                rec["attempts"].append(dict(rc=rc, size=os.path.getsize(p) if os.path.isfile(p) else None))
            got = md5(p) if os.path.isfile(p) else None
            rec["md5"] = got
            if got == want:
                break
            if os.path.isfile(p):
                bad = "%s.bad_%s" % (p, time.strftime("%Y%m%dT%H%M%S"))
                os.rename(p, bad)                                    # kept, never deleted
                rec.setdefault("moved_aside", []).append(bad)
        rec["ok"] = rec.get("md5") == want
        res[f] = rec
        say("%s: %s" % (f, "md5 OK" if rec["ok"] else "FAILED %s" % rec))
    ok = all(r["ok"] for r in res.values())
    wjson(os.path.join(ref, "fetch.json"), dict(files=res, ok=ok, utc=time.strftime("%FT%TZ", time.gmtime())))
    return 0 if ok else 2


def _match(names):
    out = {}
    low = {n.lower(): n for n in names}
    for k, cands in FIELDS.items():
        for c in cands:
            if c.lower() in low:
                out[k] = low[c.lower()]
                break
    return out


def layout(ref):
    import h5py
    res = {}
    for f in sorted(PH.REF_FILES):
        p = os.path.join(ref, f)
        with h5py.File(p, "r") as h:
            tasks = sorted(h["tasks"].keys())
            sc = {k: (list(h["scales"][k].shape) if hasattr(h["scales"][k], "shape") else "group")
                  for k in h["scales"].keys()}
            res[f] = dict(tasks={k: list(h["tasks"][k].shape) for k in tasks}, scales=sc,
                          sim_time=[float(x) for x in h["scales"]["sim_time"][()]], match=_match(tasks),
                          x0=float(h["scales"]["x"][0]) if "x" in h["scales"] else None,
                          z0=float(h["scales"]["z"][0]) if "z" in h["scales"] else None)
    def has_all(v):
        m = v["match"]
        vec = "u" in m and len(v["tasks"][m["u"]]) == 4             # a velocity VECTOR (t, comp, x, z): w = its last
        return all(k in m for k in ("c", "rho", "u")) and ("w" in m or vec)
    ok = all(has_all(v) for v in res.values())
    wjson(os.path.join(ref, "layout.json"), dict(files=res, ok=ok, fields=FIELDS,
                                                 rule="c, rho, u required; w a dataset or u a vector (u[0], u[-1])"))
    say("layout: %s" % {f: (v["tasks"], v["sim_time"], v["match"]) for f, v in res.items()})
    return 0 if ok else 2


def sample_axis(np, F, axis, coords_fine, L, n_target):
    """F = the FFT (unnormalised, numpy order) along `axis` of samples at coords_fine (uniform, spacing L / M); returns
    the band-limited series SAMPLED at the n_target cell centres (j + 1/2) L / n_target, still transformed along the
    other axes (call per axis; the last call is followed by the inverse along the remaining ones)"""
    M = F.shape[axis]
    m = np.fft.fftfreq(M, 1.0 / M)                                         # integer mode numbers, numpy order
    x0 = float(coords_fine[0])
    shift = np.exp(2j * np.pi * m * (0.5 * L / n_target - x0) / L)         # target offset relative to the fine x0
    sh = [1] * F.ndim
    sh[axis] = M
    G = F * shift.reshape(sh) / M                                          # 1/M: the forward FFT's scale
    # fold modulo n_target: sum over modes congruent to each target mode (the alias sum of point sampling)
    idx = np.mod(m.astype(np.int64), n_target)
    out_shape = list(F.shape)
    out_shape[axis] = n_target
    out = np.zeros(out_shape, dtype=complex)
    for r in range(n_target):
        sel = np.nonzero(idx == r)[0]
        if sel.size:
            out_idx = [slice(None)] * F.ndim
            out_idx[axis] = r
            out[tuple(out_idx)] = np.take(G, sel, axis=axis).sum(axis=axis)
    return out


def to_grid(np, a, xf, zf, N):
    """the 2-D field a (x, z) on the fine grid (xf, zf) -> point values at our N x 2N cell centres"""
    F = np.fft.fft2(a)
    G = sample_axis(np, F, 0, xf, PH.PAPER["Lx"], N)
    G = sample_axis(np, G, 1, zf, PH.PAPER["Ly"], 2 * N)
    return np.real(np.fft.ifft2(G) * (N * 2 * N))


def prep(ref, grids):
    import h5py
    import numpy as np
    sys.path.insert(0, HERE)
    import lk_dye as D
    lay = json.load(open(os.path.join(ref, "layout.json")))
    out_dir = os.path.join(ref, "prep")
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    for t in PH.T_OUT:
        f = "5_2048_1_%d.h5" % int(t)
        L = lay["files"][f]
        it = [i for i, s in enumerate(L["sim_time"]) if abs(s - t) < 1e-9]
        if not it:
            res[str(t)] = dict(ok=False, why="no record at sim_time %g in %s (%s)" % (t, f, L["sim_time"]))
            continue
        i = it[0]
        with h5py.File(os.path.join(ref, f), "r") as h:
            xf, zf = h["scales"]["x"][()], h["scales"]["z"][()]
            fl = {k: h["tasks"][v][i] for k, v in L["match"].items()}
        if fl["u"].ndim == 3:                                          # velocity stored as a vector (comp, x, z)
            fl["w"], fl["u"] = fl["u"][-1], fl["u"][0]
        dxf, dzf = PH.PAPER["Lx"] / xf.size, PH.PAPER["Ly"] / zf.size
        uni = bool(np.allclose(np.diff(xf), dxf, rtol=1e-9, atol=0) and np.allclose(np.diff(zf), dzf, rtol=1e-9, atol=0))
        S, cmin, cmax = D.entropy(np, fl["rho"], fl["c"], dxf * dzf)
        rec = dict(file=f, index=i, sim_time=L["sim_time"][i], fine=[int(xf.size), int(zf.size)], uniform=uni,
                   x0=float(xf[0]), z0=float(zf[0]), S=S, c_min=cmin, c_max=cmax,
                   dye_mass=float(np.sum(fl["rho"] * fl["c"]) * dxf * dzf), grids={})
        for N in grids:
            g = {k: to_grid(np, v, xf, zf, N) for k, v in fl.items()}
            p = os.path.join(out_dir, "D2048_t%d_N%d.npz" % (int(t), N))
            tmp = p + ".tmp.%d.npz" % os.getpid()
            np.savez(tmp, **g)
            os.replace(tmp, p)
            Sg = D.entropy(np, g["rho"], g["c"], (1.0 / N) ** 2)[0]
            rec["grids"][str(N)] = dict(path=p, S_sampled=Sg, sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())
        rec["ok"] = uni
        res[str(t)] = rec
        say("t %g: S %.6f (c in [%.3g, %.3g]), fine %s, uniform %s" % (t, S, cmin, cmax, rec["fine"], uni))
    ok = all(v.get("ok") for v in res.values()) and len(res) == len(PH.T_OUT)
    wjson(os.path.join(ref, "prep.json"), dict(times=res, ok=ok, grids=list(grids),
                                               rule="Fourier sampling of the band-limited Dedalus series at our cell "
                                                    "centres (fold modulo the target count); S on the native grid"))
    return 0 if ok else 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fetch", "layout", "prep"))
    ap.add_argument("--ref", required=True)
    ap.add_argument("--grids", type=int, nargs="+", default=list(PH.GRIDS_V))
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        return fetch(a.ref)
    if a.cmd == "layout":
        return layout(a.ref)
    return prep(a.ref, a.grids)


if __name__ == "__main__":
    sys.exit(main())
