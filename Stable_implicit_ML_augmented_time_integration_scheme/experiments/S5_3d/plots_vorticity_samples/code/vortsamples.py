"""SAMPLES of the fixed renderer (10 Nov, for Sanaa's check before any new run): stills and ~10 s clips from saved states
that ALREADY exist.  No simulation.

    python -B vortsamples.py RUN_LRF PRE_ROOT OUT [--workers N] [--cases TGVL_64,Q1a_64,KHr_64,H1_64,HOT_64] [--no-clip]

Per case, the frames the movie would use: the pre-window run (PRE_ROOT/<case>, t = 0 -> window start, its frames before
t0) when it exists, then every frame of the long run (RUN_LRF/<case>).  Per frame, from the saved state itself:
  t, N (steps from the segment's own start), dt (pre-run: meta frame_extras dt of that frame; long run: meta dt), and the
  acoustic CFL = max(|u| + c) dt / dx (vorticity_samples.wave_speed_max: nnj.py's acfl formula) AT THAT FRAME.  Cross-
  check: the stored scalars.jsonl acfl_wave of the same step (same formula, computed in the run) -> max relative diff.
Colour range = the movie rule over ALL frames of the case (mid-planes AND box faces): vorticity symmetric max |omega_z|,
temperature [min T, max T].  Fields: vorticity; heaters and the hot bump also temperature.
Stills: t = 0 (cases with a pre-run), window start, the frame nearest the time mid-point, the end.
Clip (unless --no-clip): 210 frames evenly spaced over the movie's frames, 21 fps (= 10 s).
OUT/<Name>/<Name>_<field>_<tag>_t<t>.png, OUT/<Name>/<Name>_<field>_clip10s.mp4, OUT/summary_samples.json."""
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vorticity_samples as vs  # noqa: E402
import vorticity_movies as vm  # noqa: E402

HEAT = ("Q1a_64", "H1_64", "HOT_64")


def scalars(path):
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                out[int(d["step"])] = d
    return out


def frames_of(case, lrf, pre):
    """[(path, run-dict-overrides)] in movie order"""
    ri, _ = vm.CASES[case]
    base = vs.RUNS_LATE[ri]
    out = []
    pdir = os.path.join(pre, case)
    if os.path.exists(os.path.join(pdir, "DONE.json")):
        meta = json.load(open(os.path.join(pdir, "meta.json")))
        nsteps, dt = int(json.load(open(os.path.join(pdir, "DONE.json")))["nsteps"]), float(meta["dt"])
        fx = {int(e["step"]): e for e in meta.get("frame_extras", [])}
        rows = scalars(os.path.join(pdir, "scalars.jsonl"))
        for s in range(0, nsteps, int(meta["frame_every"])):
            dts = float(fx[s]["dt"]) if s in fx and "dt" in fx[s] else dt
            out.append((os.path.join(pdir, "frames", "u_%07d.npy" % s),
                        dict(N=s, t=s * dt, t0=0.0, dt=dts, M=dts / base["h"], seg="pre",
                             stored_acfl=rows.get(s, {}).get("acfl_wave"))))
    cdir = os.path.join(lrf, case)
    meta = json.load(open(os.path.join(cdir, "meta.json")))
    for k, v in meta.get("gas", {}).items():
        if k in ("gamma", "R"):
            assert abs(float(v) - {"gamma": vs.GAMMA, "R": vs.R_GAS}[k]) < 1e-12, (case, k, v)
    steps, _ = vm.frame_list(cdir, 10 ** 9)
    ts = vm.times(cdir, meta, steps)
    rows = scalars(os.path.join(cdir, "scalars.jsonl"))
    for s, t in zip(steps, ts):
        out.append((os.path.join(cdir, "frames", "u_%07d.npy" % s),
                    dict(N=s, t=t, t0=float(meta["t0"]), dt=float(meta["dt"]), M=float(meta["dt"]) / base["h"],
                         seg="long", stored_acfl=rows.get(s, {}).get("acfl_wave"))))
    return base, out


def _load(args):
    path, dt, fields = args
    U = np.asarray(np.load(path), dtype=np.float64)
    assert U.shape == (5, vs.N_GRID, vs.N_GRID, vs.N_GRID) and np.isfinite(U).all(), path
    return vs.acoustic_cfl(U, dt), {f: vs.views(U, f) for f in fields}


def _render(args):
    run, mids, faces, out, field, lim = args
    vs.render_slices(run, *mids, out, faces=faces, field=field, lim=lim)
    return out


def main():
    lrf, pre, oroot = sys.argv[1], sys.argv[2], sys.argv[3]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
    cases = (sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv
             else ["TGVL_64", "Q1a_64", "KHr_64", "H1_64", "HOT_64"])
    clip = "--no-clip" not in sys.argv
    ff = shutil.which("ffmpeg")
    assert ff or not clip, "ffmpeg not on PATH"
    summ = {}
    with mp.Pool(workers) as pool:
        for case in cases:
            base, fr = frames_of(case, lrf, pre)
            name = base["name"].replace(" ", "-")
            fields = ["wz", "T"] if case in HEAT else ["wz"]
            res = pool.map(_load, [(p, o["dt"], fields) for p, o in fr], chunksize=4)
            cfl = np.array([r[0] for r in res])
            stored = np.array([np.nan if o["stored_acfl"] is None else float(o["stored_acfl"]) for _, o in fr])
            ok = np.isfinite(stored)
            reld = float(np.max(np.abs(cfl[ok] / stored[ok] - 1.0))) if ok.any() else None
            tt = np.array([o["t"] for _, o in fr])
            assert np.all(np.diff(tt) > 0), "frame times not increasing"
            npre = sum(1 for _, o in fr if o["seg"] == "pre")
            k_mid = int(np.argmin(np.abs(tt - 0.5 * (tt[0] + tt[-1]))))
            picks = ([(0, "t0")] if npre else []) + [(npre, "window_start"), (k_mid, "middle"), (len(fr) - 1, "end")]
            cdir = os.path.join(oroot, name)
            os.makedirs(cdir, exist_ok=True)
            runs = [dict(base, **{k: v for k, v in o.items() if k not in ("seg", "stored_acfl")}, acfl=float(c),
                         cfl_label="acoustic CFL") for (_, o), c in zip(fr, cfl)]
            cs = dict(frames=len(fr), frames_pre=npre, cfl_first=float(cfl[0]), cfl_min=float(cfl.min()),
                      cfl_max=float(cfl.max()), cfl_window_start=float(cfl[npre]), cfl_end=float(cfl[-1]),
                      cfl_vs_stored_max_rel_diff=reld, cfl_vs_stored_n=int(ok.sum()), fields={})
            for f in fields:
                lim = vs.scale_of([a for r in res for a in (r[1][f][0] + r[1][f][1])], f)
                tag = vs.FIELDS[f]["tag"]
                jobs = [(runs[k], res[k][1][f][0], res[k][1][f][1],
                         os.path.join(cdir, "%s_%s_%s_t%s.png" % (name, tag, lab, "%.4g" % tt[k])), f, lim)
                        for k, lab in picks]
                pool.map(_render, jobs)
                ent = dict(lim=lim, stills=[dict(tag=lab, frame=k, t=float(tt[k]), N=runs[k]["N"], dt=runs[k]["dt"],
                                                 acfl=runs[k]["acfl"], file=os.path.basename(j[3]))
                                            for (k, lab), j in zip(picks, jobs)])
                if clip:
                    idx = np.unique(np.round(np.linspace(0, len(fr) - 1, min(210, len(fr)))).astype(int))
                    fdir = os.path.join(oroot, "_clipframes", name, tag)
                    os.makedirs(fdir, exist_ok=True)
                    pool.map(_render, [(runs[k], res[k][1][f][0], res[k][1][f][1],
                                        os.path.join(fdir, "frame_%05d.png" % i), f, lim) for i, k in enumerate(idx)],
                             chunksize=2)
                    mp4 = os.path.join(cdir, "%s_%s_clip10s.mp4" % (name, tag))
                    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "21", "-i",
                                    os.path.join(fdir, "frame_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                    "-crf", "18", "-preset", "medium", "-r", "21", "-movflags", "+faststart", mp4],
                                   check=True)
                    ent["clip"] = dict(file=os.path.basename(mp4), frames=len(idx), fps=21,
                                       t_first=float(tt[idx[0]]), t_last=float(tt[idx[-1]]))
                cs["fields"][tag] = ent
            summ[case] = cs
            print(case, json.dumps({k: v for k, v in cs.items() if k != "fields"}), flush=True)
    shutil.rmtree(os.path.join(oroot, "_clipframes"), ignore_errors=True)
    with open(os.path.join(oroot, "summary_samples.json"), "w") as f:
        json.dump(summ, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
