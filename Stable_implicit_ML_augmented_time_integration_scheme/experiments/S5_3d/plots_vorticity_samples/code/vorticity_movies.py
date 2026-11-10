"""Movie version of the approved vorticity sample figures (vorticity_samples.py --late): one MP4 per long SSP-RK3 run,
every frame drawn in exactly the approved layout (three omega_z mid-plane slices, the box with the planes, equations,
parameters, max acoustic CFL box), plus three stills (first saved state, saved state nearest T/2, last saved state).

    python vorticity_movies.py RUN_LRF OUT_ROOT [--workers N] [--max-frames 1500]

RUN_LRF  = .../long_rk3_flow/run_lrf (holds <case>/frames/u_<step>.npy, <case>/meta.json, <case>/scalars.jsonl).
OUT_ROOT gets frames/<Case>/frame_#####.png (intermediate) and final/<Case>/{<Case>...mp4, stills/*.png}.

Per frame: t is the run's own scalars.jsonl t at that step (checked against t0 + step*dt), N = that step; every other
canvas number is the approved still's (vorticity_samples.RUNS_LATE: dt, h_RK3, dt/h_RK3, t0, max acoustic CFL over the
whole run).  Colour scale: FIXED per movie, symmetric, vmax = max |omega_z| over the three mid-plane slices of ALL
frames used; the stills use the same vmax.  Frame rate as the 5 Nov flow videos: 21 fps, 31.5 fps for the two heaters.
ffmpeg: the one on PATH (ORCD env_plots/bin/ffmpeg).
"""
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vorticity_samples as vs  # noqa: E402

CASES = {  # run dir -> (RUNS_LATE index, fps)
    "KHr_64": (0, 21.0), "TGVL_64": (1, 21.0), "H1_64": (2, 31.5), "Q1a_64": (3, 31.5), "HOT_64": (4, 21.0)}


def frame_list(cdir, max_frames):
    steps = sorted(int(f[2:-4]) for f in os.listdir(os.path.join(cdir, "frames")) if f.startswith("u_") and f.endswith(".npy"))
    n = len(steps)
    if n > max_frames:   # even subsample, always keeping the first and the last
        idx = np.unique(np.round(np.linspace(0, n - 1, max_frames)).astype(int))
        steps = [steps[i] for i in idx]
    return steps, n


def times(cdir, meta, steps):
    tt = {}
    with open(os.path.join(cdir, "scalars.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            tt[int(d["step"])] = float(d["t"])
    out = []
    for s in steps:
        t_lin = meta["t0"] + s * meta["dt"]
        t = tt.get(s, t_lin)
        assert abs(t - t_lin) <= 1e-9 * max(1.0, abs(t_lin)) + 1e-3 * meta["dt"], (s, t, t_lin)
        out.append(t)
    return out


def _slices(args):
    path, = args
    U = np.asarray(np.load(path), dtype=np.float64)
    assert U.shape == (5, vs.N_GRID, vs.N_GRID, vs.N_GRID) and np.isfinite(U).all(), path
    return vs.mid_slices(U)


def _render(args):
    run, sl, out, vmax = args
    vs.render_slices(run, sl[0], sl[1], sl[2], out, vmax=vmax)
    return out


def main():
    root, oroot = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
    max_frames = int(sys.argv[sys.argv.index("--max-frames") + 1]) if "--max-frames" in sys.argv else 1500
    only = sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv else list(CASES)
    ff = shutil.which("ffmpeg")
    assert ff, "ffmpeg not on PATH"
    summary = {}
    with mp.Pool(workers) as pool:
        for case in only:
            ri, fps = CASES[case]
            base = vs.RUNS_LATE[ri]
            cdir = os.path.join(root, case)
            meta = json.load(open(os.path.join(cdir, "meta.json")))
            assert abs(meta["dt"] - base["dt"]) < 1e-15 * max(1, base["dt"]) + 1e-20 and abs(meta["t0"] - base["t0"]) < 1e-12
            steps, n_saved = frame_list(cdir, max_frames)
            ts = times(cdir, meta, steps)
            assert steps[-1] == base["N"] and abs(ts[-1] - base["t"]) < 1e-9, (steps[-1], ts[-1], base["t"])
            name = base["name"].replace(" ", "-")
            fdir = os.path.join(oroot, "frames", name)
            cfin = os.path.join(oroot, "final", name)
            sdir = os.path.join(cfin, "stills")
            for d in (fdir, sdir):
                os.makedirs(d, exist_ok=True)
            paths = [(os.path.join(cdir, "frames", "u_%07d.npy" % s),) for s in steps]
            sl = pool.map(_slices, paths, chunksize=4)
            fmax = np.array([max(np.abs(a).max() for a in x) for x in sl])
            vmax = float(fmax.max())
            runs = [dict(base, N=s, t=t) for s, t in zip(steps, ts)]
            jobs = [(r, x, os.path.join(fdir, "frame_%05d.png" % i), vmax) for i, (r, x) in enumerate(zip(runs, sl))]
            pool.map(_render, jobs, chunksize=2)
            mp4 = os.path.join(cfin, "%s_vorticity_slices_and_box_movie_RK3.mp4" % name)
            cmd = [ff, "-y", "-loglevel", "error", "-framerate", "%g" % fps, "-i", os.path.join(fdir, "frame_%05d.png"),
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", "-r", "%g" % fps,
                   "-movflags", "+faststart", mp4]
            subprocess.run(cmd, check=True)
            t_mid = 0.5 * (ts[0] + ts[-1])
            k_mid = int(np.argmin(np.abs(np.array(ts) - t_mid)))
            stills = []
            for k, tag in ((0, "start"), (k_mid, "middle"), (len(ts) - 1, "end")):
                sp = os.path.join(sdir, "%s_vorticity_slices_and_box_%s_t%s_RK3.png" % (name, tag, "%.4g" % ts[k]))
                shutil.copyfile(jobs[k][2], sp)
                stills.append(dict(tag=tag, step=steps[k], t=ts[k], file=os.path.basename(sp)))
            summary[case] = dict(name=name, frames_used=len(steps), frames_saved=n_saved, fps=fps,
                                 duration_s=len(steps) / fps, vmax=vmax, vmax_rule="max |omega_z| over 3 mid-plane slices, all frames",
                                 per_frame_max_quantiles={q: float(np.quantile(fmax, q)) for q in (0.0, 0.5, 0.9, 0.99, 1.0)},
                                 argmax_frame=int(fmax.argmax()), argmax_t=ts[int(fmax.argmax())],
                                 stills=stills, mp4=os.path.basename(mp4))
            print(json.dumps(summary[case]), flush=True)
    with open(os.path.join(oroot, "final", "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
